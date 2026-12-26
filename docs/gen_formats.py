"""Generate the public format reference from serialized fields and producer docstrings."""

from __future__ import annotations

import ast
import collections
import dataclasses
import functools
import importlib
import inspect
import operator
import pathlib
import re
import types
import typing
from collections.abc import Iterable
from typing import Any

import pydantic

from agent6.providers import provider_types
from agent6.sessions import journal_types
from agent6.viewmodel.session import view as state_view

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src/agent6"
_OUT = _ROOT / "docs/formats.md"


def module_path(module: str) -> pathlib.Path:
    """Return the tree's file for a dotted module name, wherever agent6 is imported from."""
    return _SRC / (module.removeprefix("agent6.").replace(".", "/") + ".py")


class FormatError(Exception):
    """A serialized field has no documented meaning or a producer cannot be read."""


@dataclasses.dataclass(frozen=True, slots=True)
class Field:
    """One serialized key, its declared type when available, and its source meaning."""

    name: str
    kind: str
    meaning: str


def descriptions(doc: str) -> dict[str, str]:
    """Return Google-style Attributes from a producer's docstring."""
    result: dict[str, str] = {}
    active = False
    key = ""
    for line in inspect.cleandoc(doc).splitlines():
        if line == "Attributes:":
            active = True
        elif active and line and not line.startswith(" "):
            active = False
        elif active and (match := re.match(r"    ([\w.\[\]*]+): (.*)", line)):
            key, text = match.groups()
            result[key] = text
        elif active and key and line.strip():
            result[key] += " " + line.strip()
    return result


def _meaning(docs: dict[str, str], name: str, source: str) -> str:
    if meaning := docs.get(name):
        return meaning
    raise FormatError(f"{source}: undocumented serialized field {name}")


def _node(path: pathlib.Path, symbol: str) -> ast.FunctionDef | ast.ClassDef:
    tree: ast.AST = ast.parse(path.read_text(encoding="utf-8"))
    for part in symbol.split("."):
        found = next(
            (
                n
                for n in ast.iter_child_nodes(tree)
                if isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name == part
            ),
            None,
        )
        if found is None:
            raise FormatError(f"{path}: no producer {symbol}")
        tree = found
    if not isinstance(tree, ast.FunctionDef | ast.ClassDef):
        raise FormatError(f"{path}: not a producer {symbol}")
    return tree


def _pairs(node: ast.AST) -> Iterable[tuple[str, ast.expr]]:
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values, strict=True):
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                yield key.value, value
            elif key is None:
                yield from _pairs(value)


def _bindings(node: ast.AST) -> dict[str, ast.expr]:
    result: dict[str, ast.expr] = {}
    for child in ast.walk(node):
        if isinstance(child, ast.Assign):
            for target in child.targets:
                if isinstance(target, ast.Name):
                    result[target.id] = child.value
        elif (
            isinstance(child, ast.AnnAssign)
            and isinstance(child.target, ast.Name)
            and child.value is not None
        ):
            result[child.target.id] = child.value
    return result


def _literal(
    node: ast.AST,
    prefix: str = "",
    bindings: dict[str, ast.expr] | None = None,
    seen: frozenset[str] = frozenset(),
) -> Iterable[str]:
    if isinstance(node, ast.Name) and bindings and node.id in bindings and node.id not in seen:
        yield from _literal(bindings[node.id], prefix, bindings, seen | {node.id})
    elif isinstance(node, ast.ListComp):
        yield from _literal(node.elt, prefix + "[]", bindings, seen)
    elif isinstance(node, ast.IfExp):
        yield from _literal(node.body, prefix, bindings, seen)
        yield from _literal(node.orelse, prefix, bindings, seen)
    else:
        for key, value in _pairs(node):
            name = f"{prefix}.{key}" if prefix else key
            yield name
            yield from _literal(value, name, bindings, seen)


def _target(node: ast.AST) -> tuple[str, str]:
    if isinstance(node, ast.Name):
        return node.id, ""
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        root, prefix = _target(node.value)
        if isinstance(node.slice.value, str):
            return root, f"{prefix}.{node.slice.value}".lstrip(".")
    return "", ""


def _keys(node: ast.AST, variable: str) -> Iterable[str]:
    """Yield keys written to one output variable, or those of the returned dictionaries."""
    if not variable:
        for child in ast.walk(node):
            if isinstance(child, ast.Return) and child.value is not None:
                yield from _literal(child.value, bindings=_bindings(node))
        return
    for child in ast.walk(node):
        targets: list[ast.expr] = []
        value: ast.expr | None = None
        if isinstance(child, ast.Assign):
            targets, value = child.targets, child.value
        elif isinstance(child, ast.AnnAssign):
            targets = [child.target]
            value = child.value
        for target in targets:
            for part in target.elts if isinstance(target, ast.Tuple) else [target]:
                root, name = _target(part)
                if root != variable:
                    continue
                if name:
                    yield name
                if value is not None:
                    yield from _literal(value, name, _bindings(node))


def _open_spreads(node: ast.AST, owner: type[Any]) -> None:
    """Replace each spread `**self.part.method()` in a method with the keys that it adds.

    Args:
        node: The method, changed in place.
        owner: The method's class, whose annotation of the part names the class to read.
    """
    for mapping in (n for n in ast.walk(node) if isinstance(n, ast.Dict)):
        for i, (key, value) in enumerate(zip(mapping.keys, mapping.values, strict=True)):
            if key is not None or not isinstance(value, ast.Call):
                continue
            _, part, method = ast.unparse(value.func).split(".")
            cls = typing.get_type_hints(owner)[part]
            source = _node(module_path(cls.__module__), f"{cls.__name__}.{method}")
            returned = next(n.value for n in ast.walk(source) if isinstance(n, ast.Return))
            variable = returned.id if isinstance(returned, ast.Name) else ""
            names = dict.fromkeys(_keys(source, variable))
            mapping.values[i] = ast.Dict(
                [ast.Constant(name) for name in names], [ast.Constant(None) for _ in names]
            )


def dictionary_fields(path: pathlib.Path, symbol: str, variable: str = "") -> tuple[Field, ...]:
    """Return dictionary keys from a producer, with meanings from its Attributes section."""
    node = _node(path, symbol)
    docs = descriptions(ast.get_docstring(node) or "")
    scope: dict[str, Any] = {}
    if path.is_relative_to(_SRC):
        dotted = str(path.relative_to(_SRC)).removesuffix(".py").replace("/", ".")
        scope = vars(importlib.import_module(f"agent6.{dotted}"))
    if (owner := scope.get(symbol.rpartition(".")[0])) is not None:
        _open_spreads(node, owner)
    names = dict.fromkeys(_keys(node, variable))
    for candidate in ast.walk(node):
        if isinstance(candidate, ast.FunctionDef) and isinstance(candidate.returns, ast.Name):
            annotation = scope.get(candidate.returns.id)
            if typing.is_typeddict(annotation):
                hints = typing.get_type_hints(annotation)
                return tuple(
                    Field(n, _type_text(hints[n]), _meaning(docs, n, str(path))) for n in names
                )
    return tuple(Field(n, "JSON", _meaning(docs, n, f"{path}:{symbol}")) for n in names)


def composed_fields(cls: type[Any], producers: tuple[Producer, ...]) -> tuple[Field, ...]:
    """Return a serialized model with the builder's additions and removals applied."""
    fields = {f.name: f for f in model_fields(cls)}
    if cls.__name__ == "SessionState":
        fields = {name: fields[name] for name in state_view.PUBLIC_STATE_FIELDS}
    for producer in producers:
        fields.update(
            (f.name, f)
            for f in dictionary_fields(producer.path, producer.symbol, producer.variable)
        )
        for node in ast.walk(_node(producer.path, producer.symbol)):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and ast.unparse(node.func.value) == producer.variable
                and node.func.attr == "pop"
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                fields.pop(str(node.args[0].value), None)
    return tuple(fields.values())


def _types(annotation: Any) -> Iterable[type[Any]]:
    if typing.get_origin(annotation):
        for arg in typing.get_args(annotation):
            yield from _types(arg)
    elif isinstance(annotation, type) and (
        dataclasses.is_dataclass(annotation) or issubclass(annotation, pydantic.BaseModel)
    ):
        yield annotation


def model_fields(cls: type[Any]) -> tuple[Field, ...]:
    """Return fields from the dataclass or model actually used by serialization."""
    docs = descriptions(inspect.getdoc(cls) or "")
    hints = typing.get_type_hints(cls)
    if issubclass(cls, pydantic.BaseModel):
        fields = cls.model_fields
        for name, info in fields.items():
            if info.description:
                docs[name] = info.description
        names = list(fields)
    elif typing.is_typeddict(cls):
        names = list(hints)
    else:
        names = [f.name for f in dataclasses.fields(cls)]
    return tuple(
        Field(name, _type_text(hints[name]), _meaning(docs, name, cls.__qualname__))
        for name in names
    )


def _type_text(value: Any) -> str:
    text = str(value).replace("typing.", "")
    text = re.sub(r"<class '([^']+)'>", r"\1", text)
    # Python 3.13 prints `pathlib._local.Path`; 3.12 and 3.14 print `pathlib.Path`.
    text = re.sub(r"\b(\w+)\._local\.", r"\1.", text)
    text = re.sub(r"agent6\.[\w.]+\.([A-Z]\w*)", r"\1", text)
    return _optional_as_union(text)


def _optional_as_union(text: str) -> str:
    """Spell every `Optional[X]` as `X | None`, nested ones included, as Python 3.14 prints it.

    Args:
        text: A type's text.

    Returns:
        The text with no `Optional[` left.
    """
    while (start := text.find("Optional[")) >= 0:
        depth, end = 0, start + len("Optional[")
        for end in range(start + len("Optional["), len(text)):
            depth += {"[": 1, "]": -1}.get(text[end], 0)
            if depth < 0:
                break
        inner = text[start + len("Optional[") : end]
        text = f"{text[:start]}{inner} | None{text[end + 1 :]}"
    return text


def _list(fields: Iterable[Field]) -> str:
    return "\n".join(f"- `{f.name}` (`{f.kind}`): {f.meaning}" for f in fields)


@dataclasses.dataclass(frozen=True, slots=True)
class Producer:
    """Identify an output builder, not a duplicate field schema.

    `caption` prints the builder's summary line, and `note` follows it before the list.
    """

    module: str
    symbol: str
    surface: str
    variable: str = ""
    caption: bool = True
    note: str = ""

    @property
    def path(self) -> pathlib.Path:
        """Return the producer module path."""
        return module_path(self.module)

    def render(self) -> str:
        """Return the surface's entry: its caption, its note and the keys this builder writes."""
        caption = ""
        if self.caption:
            doc = ast.get_docstring(_node(self.path, self.symbol)) or ""
            caption = doc.split("\n\n")[0].replace("\n", " ") + "\n\n"
        note = f"{self.note}\n\n" if self.note else ""
        fields = dictionary_fields(self.path, self.symbol, self.variable)
        return f"### {self.surface}\n\n{caption}{note}{_list(fields)}"


# These entries select producers; field names, types and meanings come from their code.
CLI = (
    Producer("viewmodel.listing", "summary_row", "`sessions list --json` row"),
    Producer("viewmodel.listing", "row_json", "`sessions list --json` group fields", "out"),
    Producer("ui.cli.sessions_show", "_cmd_status", "`sessions show --json`"),
    Producer(
        "viewmodel.review",
        "as_dict",
        "`sessions findings --json` review fields",
        "result",
        note="The other fields are those of [ReviewView](#reviewview), without `panels`.\n"
        "`findings` leaves out a finding that the panel which last observed it folded into another "
        "one, and without `--all` each finding that is not open.",
    ),
    Producer(
        "viewmodel.review",
        "as_dict",
        "`sessions findings --json` finding fields",
        "row",
        caption=False,
        note="The other fields are those of [FindingView](#findingview), without `repeat_label`.\n"
        "An observation has a `repeat_label` where its panel labelled the finding.",
    ),
    Producer(
        "viewmodel.receipt",
        "as_dict",
        "`sessions receipt --json`",
        "payload",
        caption=False,
        note="The other fields are those of [ReceiptView](#receiptview).",
    ),
    Producer("viewmodel.config_view", "_leaf_json", "`config show --json` setting"),
    Producer(
        "ui.cli.memory_cmds",
        "_json_record",
        "`memory list --json` and `memory show --json` fact",
        caption=False,
        note="`memory list --json` prints an array of facts, `memory show --json` one fact.",
    ),
    Producer(
        "ui.cli.prompt_cmds",
        "_as_json",
        "`prompt show --json`",
        caption=False,
        note="The command prints one object: the first model call of a start here, without a task.",
    ),
)
TRANSCRIPT = Producer(
    "providers.provider_types",
    "TranscriptAttempt.write",
    "`sessions transcript --json` record",
    "payload",
)
SUMMARY = Producer("budget_summary", "format_summary", "Token + cost summary")
SESSION = (
    Producer("viewmodel.session.view", "session_state_as_dict", "`attach --json` snapshot", "d"),
    Producer(
        "viewmodel.session.view",
        "session_state_as_dict",
        "`attach --json` approval and commit fields",
        "row",
    ),
    Producer("viewmodel.wire", "branch_facts", "`attach --json` branch fields", "out"),
    Producer("viewmodel.wire", "manifest_header", "`attach --json` header fields", "header"),
    Producer("viewmodel.wire", "session_snapshot", "`/api/session/<id>` snapshot", "snap"),
)
BUDGET = Producer("viewmodel.session.view", "budget_dict", "`budget` rendered fields", "d")
MACHINE = (
    Producer(
        "viewmodel.machine.state", "machine_state_as_dict", "`attach --json` machine snapshot", "d"
    ),
    Producer("viewmodel.wire", "machine_snapshot", "`/api/machine/<name>` snapshot", "d"),
)
ENVELOPE = Producer(
    "sessions.event_log", "EventSink.emit", "`logs.jsonl` event envelope", "payload"
)
NOTIFY = (
    Producer("app.notify_hook", "fire", "Every event"),
    Producer("app.notify_hook", "attention", "`session.waiting`"),
    Producer("app.notify_hook", "session_end", "`session.stop`"),
    Producer(
        "app.machine.host_preflight",
        "build_machine_notify_hook",
        "`machine.notify` and `machine.end`",
    ),
)
MODELS = (
    ("ui.cli.ps_cmd", "_Row"),
    ("viewmodel.session.records", "SessionState"),
    ("viewmodel.machine.state", "MachineState"),
    ("viewmodel.review", "MergeReviewGuard"),
    ("viewmodel.receipt", "ReceiptView"),
    ("viewmodel.cache_usage", "CacheUsage"),
    ("viewmodel.cache_usage", "SummaryAttempt"),
    ("viewmodel.children", "ChildView"),
    ("viewmodel.children", "DispatchView"),
)
# A record whose heading is not its class's name, by dotted path.
RECORD_SURFACES = {"ui.cli.ps_cmd._Row": "`agent6 ps` JSON row"}


def _hook_names(node: ast.AST) -> Iterable[str]:
    for call in ast.walk(node):
        if isinstance(call, ast.Call):
            yield from (k.arg for k in call.keywords if k.arg and k.arg.startswith("AGENT6_"))


def _notify() -> str:
    sections = ["## Notify hook environment"]
    named: set[str] = set()
    for producer in NOTIFY:
        node = _node(producer.path, producer.symbol)
        docs = descriptions(ast.get_docstring(node) or "")
        names = dict.fromkeys(_hook_names(node))
        named.update(names)
        source = f"{producer.path}:{producer.symbol}"
        sections.append(
            f"### {producer.surface}\n\n"
            + _list(Field(n, "str", _meaning(docs, n, source)) for n in names)
        )
    for path in {p.path for p in NOTIFY}:
        if missed := set(_hook_names(ast.parse(path.read_text(encoding="utf-8")))) - named:
            raise FormatError(f"{path}: hook variables outside a producer: {sorted(missed)}")
    return "\n\n".join(sections)


def _models() -> list[type[Any]]:
    """Return the public records and every record they nest, in walk order."""
    queue = [getattr(importlib.import_module(f"agent6.{mod}"), name) for mod, name in MODELS]
    result: list[type[Any]] = []
    for cls in queue:
        if cls in result:
            continue
        result.append(cls)
        for annotation in typing.get_type_hints(cls).values():
            queue.extend(t for t in _types(annotation) if t not in result)
    return result


def _model_section(cls: type[Any]) -> str:
    meaning = (inspect.getdoc(cls) or "").split("\n\n")[0].replace("\n", " ")
    record = f"{cls.__module__.removeprefix('agent6.')}.{cls.__name__}"
    surface = RECORD_SURFACES.get(record, cls.__name__)
    return f"### {surface}\n\n{meaning}\n\n{_list(model_fields(cls))}"


def _shared(records: Iterable[list[Field]]) -> dict[str, Field]:
    """Return, by name, the field two or more records describe the same way.

    A name with several such meanings keeps its most common one.

    Args:
        records: Each record's fields.

    Returns:
        The shared fields by name, their kinds without `optional`.
    """
    counts = collections.Counter(
        Field(f.name, f.kind.removesuffix(", optional"), f.meaning)
        for fields in records
        for f in fields
    )
    shared: dict[str, Field] = {}
    for field, count in counts.most_common():
        if count > 1:
            shared.setdefault(field.name, field)
    return dict(sorted(shared.items()))


def _journal() -> str:
    events = [
        (event_type, record, _record_fields(record, ""))
        for event_type, record in sorted(journal_types.EVENT_TYPES.items())
    ]
    shared = _shared(fields for _, _, fields in events)
    parts = [_JOURNAL, ENVELOPE.render()]
    if shared:
        parts.append(
            "### Shared fields\n\nTwo or more events describe each field below the same way.\n"
            "An event lists the ones it carries on its `Shared fields:` line, where `(optional)` "
            "marks a field that may be absent or null.\n\n" + _list(shared.values())
        )
    lines: list[str] = []
    entries: list[str] = []
    for event_type, record, fields in events:
        meaning = (inspect.getdoc(record) or "").split("\n\n")[0].replace("\n", " ")
        common = [
            f
            for f in fields
            if shared.get(f.name) == Field(f.name, f.kind.removesuffix(", optional"), f.meaning)
        ]
        names = ", ".join(
            f"`{f.name}`" + (" (optional)" if f.kind.endswith(", optional") else "") for f in common
        )
        carried = f"Shared fields: {names}." if common else ""
        if own := [f for f in fields if f not in common]:
            entry = (f"### {event_type}\n{meaning}", carried, _list(own))
            entries.append("\n\n".join(filter(None, entry)))
        else:
            lines.append(f"- `{event_type}`: {meaning} {carried}".rstrip())
    if lines:
        parts.append("### Events without fields of their own\n\n" + "\n".join(lines))
    return "\n\n".join(parts + entries)


# The JSON kind a record field's annotation declares, as the page names it.
_RECORD_KINDS = {
    "Origins": "object",
    "str": "str",
    "int": "int",
    "float": "float",
    "bool": "bool",
    "collections.abc.Sequence[Any]": "list",
    "dict[str, Any]": "object",
    "dict[str, int]": "object",
    "tuple[str, ...]": "list",
}


def _record_fields(record: type[Any], prefix: str) -> list[Field]:
    """Return a record's rows, a nested record's fields under dotted names."""
    if dataclasses.is_dataclass(record):
        return [dataclasses.replace(f, name=prefix + f.name) for f in model_fields(record)]
    rows: list[Field] = []
    docs = descriptions(inspect.getdoc(record) or "")
    for name, info in record.model_fields.items():
        optional = "" if info.is_required() else ", optional"
        nested, kind, joint = _nested_record(info.annotation)
        rows.append(
            Field(
                prefix + name,
                kind + optional,
                info.description or _meaning(docs, name, record.__qualname__),
            )
        )
        if nested is not None:
            rows.extend(_record_fields(nested, f"{prefix}{name}{joint}"))
    return rows


def _nested_record(annotation: Any) -> tuple[type[Any] | None, str, str]:
    """Return the record an annotation nests, its JSON kind, and the joint to its field names."""
    for record in _types(annotation):
        text = _type_text(annotation)
        if text.startswith(("collections.abc.Sequence", "tuple[")):
            return record, "list", "[]."
        return record, "object", ".<key>." if text.startswith("dict[") else "."
    return None, _record_kind(annotation), "."


def _unconstrained(annotation: Any) -> Any:
    """Return an annotation without its `Annotated` constraints, a union member's included."""
    if typing.get_origin(annotation) is typing.Annotated:
        return typing.get_args(annotation)[0]
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        return functools.reduce(operator.or_, map(_unconstrained, typing.get_args(annotation)))
    return annotation


def _record_kind(annotation: Any) -> str:
    annotation = _unconstrained(annotation)
    if typing.get_origin(annotation) is typing.Literal:
        return _type_text(annotation)
    members = [member for member in typing.get_args(annotation) if member is not types.NoneType]
    if members and all(typing.get_origin(member) is typing.Literal for member in members):
        # A union of literals reads as the one literal it equals.
        values = [value for member in members for value in typing.get_args(member)]
        return f"Literal[{', '.join(map(repr, values))}]"
    text = _type_text(annotation)
    base = text.replace(" | None", "")
    if " | " in base:
        return " or ".join(
            "null" if part == "None" else _RECORD_KINDS[part] for part in text.split(" | ")
        )
    return _RECORD_KINDS[base]


_HEADER = """<!-- Generated by docs/gen_formats.py; do not edit by hand.
Edit the producers' docstrings or descriptions, then run:
    uv run python docs/gen_formats.py
Pinned by tests/unit/test_formats_doc.py. -->

# Formats

`JSON` means a dictionary builder has no narrower declared field type.
Python tuples serialize as JSON arrays, `None` as `null`, and paths as strings.
Durations ending in `_s` use seconds and `window_minutes` counts minutes.
Plan movement is in percentage points, not a percentage of the remaining allowance.
Nested dictionary keys use dots and array items use `[]`.
`<key>` stands for each key of a dictionary keyed by identifier.

## Support levels

These levels describe serialized formats, not Python imports.

- **Public:** CLI `--json` rows, the `logs.jsonl` event envelope, [Config TOML](config.md) and \
[`.asm.toml` machine files](state-machines.md).
- **Durable but private:** state agent6 retains for resume, replay and diagnostics, not an \
integration API.
- **Disposable:** caches, live coordination files, and telemetry export cursors have no \
format-compatibility or migration guarantee.

The web API serves agent6's own pages and can change in any release.

Formats are not stable until 1.0.
From 1.0, changes will be backwards compatible, and deprecations will carry a warning for a \
period before removal.

[Session state on disk](architecture.md#session-state-on-disk) lists the files each session keeps.\
"""
_JOURNAL = """## Journal

**Support: public.**

`logs.jsonl` contains one JSON object per line.
A torn last line is dropped the next time the journal opens for appending.
The journal records describe current writers; historical reads tolerate unknown events.
Optional event fields may be absent or null.
Integer values also satisfy a record's `float` field, but booleans do not.

In a [review target](#reviewtarget), `snapshot_ref` defaults to `""` on historical records.
Without the ref, the compared trees may be unavailable.
See [review retention](architecture.md#a-review) for the ref's lifetime.\
"""


def build_markdown() -> str:
    """Return the page without starting a server or reading a user's state."""
    session_cls = importlib.import_module("agent6.viewmodel.session.records").SessionState
    machine_cls = importlib.import_module("agent6.viewmodel.machine.state").MachineState
    summary = descriptions(ast.get_docstring(_node(SUMMARY.path, SUMMARY.symbol)) or "")
    transcript = dictionary_fields(TRANSCRIPT.path, TRANSCRIPT.symbol, TRANSCRIPT.variable)
    usage = (
        dataclasses.replace(f, name=f"usage.{f.name}")
        for f in model_fields(provider_types.ProviderUsage)
    )
    sections = [
        _HEADER,
        "## CLI JSON\n\n**Support: public.**\n\n"
        "`sessions list --json` emits row objects with group fields.\n"
        "`sessions show --json` emits one object.\n"
        "`ps --json` emits an array of [rows](#agent6-ps-json-row), including nested children.\n\n"
        "**Child dispatch rows:** `sessions list --json`, `sessions show --json`, `attach --json` "
        "and `sessions receipt --json` include [ChildView](#childview) rows.\n"
        "In `sessions list --json`, listing fields take precedence where a child also has a "
        "listing row.\n"
        "In these rows `children[].status` is the child's own state.\n"
        "Read `children[].end` for how the child ended and `children[].merge` for what its "
        "parent did with its work; each is null until the parent records it.\n"
        "A child that a dead parent never started has the `end` that the parent's next resume "
        "will record.\n"
        "Child rows in `ps --json` and `/api/hub` have no `end` or `merge` field.",
        *(p.render() for p in CLI),
        f"### {TRANSCRIPT.surface}\n\n**Support: durable but private.**\n\n"
        "The command prints an array with one record per model attempt.\n\n"
        + _list((*transcript, *usage)),
        f"## CLI text\n\n### {SUMMARY.surface}\n\n"
        "The end-of-run summary groups usage by provider/model route.\n"
        "The journal's `budget.update` event carries the cumulative totals.\n"
        "The run-end block also prints session-wide worker cache use from `CacheUsage`, "
        "shared with the receipt; see [Session receipts](usage.md#review-and-findings).\n\n"
        + _list(Field(name, "text", meaning) for name, meaning in summary.items()),
        "## Session snapshots\n\n**Support: public.**\n\n"
        "`attach --json`, `/api/session/<id>` and `/api/draft/<name>` read `SessionState` "
        "with the serializer's replacements and header fields below.\n"
        "The serializer removes `task_label` and renders `log_tail` as strings.\n"
        "Each approval has `head` and `payload` fields and each commit has a `label`.",
        _list(composed_fields(session_cls, SESSION[:1] + SESSION[2:])),
        SESSION[1].render(),
        BUDGET.render(),
        "## Machine snapshots\n\n**Support: public.**\n\n"
        "A machine's `attach --json` and `/api/machine/<name>` read `MachineState` "
        "with the computed fields below.",
        _list(composed_fields(machine_cls, MACHINE)),
        _journal(),
        _notify(),
        "## Typed records\n\n**Support: public.**\n\n"
        "Properties are absent unless a serializer adds them explicitly.",
        *(
            _model_section(cls)
            for cls in _models()
            if cls.__name__ not in {"SessionState", "MachineState", "TaskLabel", "LogLine"}
        ),
    ]
    return "\n\n".join(sections) + "\n"


if __name__ == "__main__":
    _OUT.write_text(build_markdown(), encoding="utf-8")
    print(f"gen_formats: wrote {_OUT}")
