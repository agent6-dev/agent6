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
from agent6.sessions import journal_types, retention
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
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
        for kw in node.keywords:
            if kw.arg:
                yield kw.arg, kw.value
    elif isinstance(node, ast.IfExp):
        yield from _pairs(node.body)
        yield from _pairs(node.orelse)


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
    elif isinstance(node, ast.Tuple):
        for part in node.elts:
            yield from _literal(part, prefix, bindings, seen)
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


def _responses(node: ast.AST, variable: str) -> Iterable[str]:
    """Yield keys from returned or sent dictionary literals."""
    bindings = _bindings(node)
    methods = {"append"} if variable else {"dumps", "send", "send_json"}
    for child in ast.walk(node):
        if not variable and isinstance(child, ast.Return) and child.value is not None:
            value = child.value
            if isinstance(value, ast.Tuple):
                for part in value.elts:
                    yield from _literal(part, bindings=bindings)
            else:
                yield from _literal(value, bindings=bindings)
        if not isinstance(child, ast.Call):
            continue
        if isinstance(child.func, ast.Attribute) and child.func.attr in methods:
            index = 0
        elif not variable and isinstance(child.func, ast.Name) and child.func.id == "ok_or_err":
            index = 2  # ok_or_err(handler, ok, payload, err)
        else:
            continue
        if len(child.args) > index:
            yield from _literal(child.args[index], bindings=bindings)


def _keys(node: ast.AST, variable: str) -> Iterable[str]:
    """Yield keys written to one output variable."""
    if not variable or variable == "@append":
        yield from _responses(node, variable)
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


def dictionary_fields(
    path: pathlib.Path, symbol: str, variable: str = "", branch: str = ""
) -> tuple[Field, ...]:
    """Return dictionary keys from a producer, with meanings from its Attributes section."""
    node = _node(path, symbol)
    docs = descriptions(ast.get_docstring(node) or "")
    body: ast.AST = node
    if branch:
        body = next(
            n
            for n in ast.walk(node)
            if isinstance(n, ast.If)
            and any(isinstance(v, ast.Constant) and v.value == branch for v in ast.walk(n.test))
        )
        body = ast.Module(body=body.body, type_ignores=[])
    if path.is_relative_to(_SRC):
        module = importlib.import_module(
            "agent6." + str(path.relative_to(_SRC)).removesuffix(".py").replace("/", ".")
        )
        for candidate in ast.walk(node):
            if isinstance(candidate, ast.FunctionDef) and isinstance(candidate.returns, ast.Name):
                annotation = vars(module).get(candidate.returns.id)
                if typing.is_typeddict(annotation):
                    hints = typing.get_type_hints(annotation)
                    names = dict.fromkeys(_keys(body, variable))
                    return tuple(
                        Field(n, _type_text(hints[n]), _meaning(docs, n, str(path))) for n in names
                    )
    names = dict.fromkeys(_keys(body, variable))
    return tuple(Field(n, "JSON", _meaning(docs, n, f"{path}:{symbol}")) for n in names)


def composed_fields(cls: type[Any], producers: tuple[Producer, ...]) -> tuple[Field, ...]:
    """Return a serialized model with the builder's additions and removals applied."""
    fields = {f.name: f for f in model_fields(cls)}
    if cls.__name__ == "SessionState":
        fields = {name: fields[name] for name in state_view.PUBLIC_STATE_FIELDS}
    for producer in producers:
        fields.update(
            (f.name, f)
            for f in dictionary_fields(
                producer.path, producer.symbol, producer.variable, producer.branch
            )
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
    """Identify an output builder, not a duplicate field schema."""

    module: str
    symbol: str
    surface: str
    variable: str = ""
    branch: str = ""
    caption: bool = True

    @property
    def path(self) -> pathlib.Path:
        """Return the producer module path."""
        return module_path(self.module)

    def render(self) -> str:
        """Return a table of the keys this builder writes."""
        caption = ""
        if self.caption and not self.branch:
            doc = ast.get_docstring(_node(self.path, self.symbol)) or ""
            caption = doc.split("\n\n")[0].replace("\n", " ") + "\n\n"
        fields = dictionary_fields(self.path, self.symbol, self.variable, self.branch)
        return f"### {self.surface}\n\n{caption}Source: `{self.module}.{self.symbol}`.\n\n" + _list(
            fields
        )


# These entries select producers; field names, types and meanings come from their code.
CLI = (
    Producer("viewmodel.listing", "summary_row", "`sessions list --json` row"),
    Producer("viewmodel.listing", "row_json", "`sessions list --json` group fields", "out"),
    Producer("ui.cli.sessions_show", "_cmd_status", "`sessions show --json`"),
)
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
WEB = (
    Producer(
        "ui.web.sse", "stream_session.send_frame", "`/api/session/<id>/events` frame fields", "d"
    ),
    Producer(
        "ui.web.sse", "stream_machine", "`/api/machine/<name>/events` snapshot frame", "payload"
    ),
    Producer("ui.web.sse", "stream_machine", "`/api/machine/<name>/events` frames", caption=False),
    Producer("ui.web.sse", "_with_idle_age", "`/api/machine/<name>/events` reasoning age", "fresh"),
    Producer(
        "ui.web.server_get",
        "route",
        "`/api/server_metadata` payload",
        branch="/api/server_metadata",
    ),
    Producer(
        "ui.web.server_get",
        "route",
        "`/api/config/entry_tables` payload",
        branch="/api/config/entry_tables",
    ),
    Producer(
        "ui.web.server_get",
        "route",
        "`/api/config/completion/<key>` payload",
        branch="/api/config/completion/",
    ),
    Producer("ui.web.server_post", "login", "`/api/login` result"),
    Producer("ui.web.server", "_Handler._send_sign_in_required", "Web API sign-in refusal"),
    Producer("ui.web.server_post", "ok_or_err", "Web POST result envelope"),
    Producer("ui.web.server_post", "post_merge", "`POST /api/session/<id>/merge` result"),
    Producer("ui.web.server_post", "post_stop", "`POST /api/session/<id>/stop` result"),
    Producer("ui.web.server_post", "route_post", "Web POST result fields", caption=False),
    Producer("ui.web.server_post", "route_composer_post", "Composer POST result fields"),
    Producer("ui.web.actions", "fork_run", "`/api/session/<id>/fork` result"),
    Producer("ui.web.actions", "undo_session", "`/api/session/<id>/undo` result"),
    Producer("ui.web.actions", "review_run", "`/api/session/<id>/review` result"),
    Producer("ui.web.model", "hub_payload", "`/api/hub` payload"),
    Producer("ui.web.question_sets", "payload", "`/api/questions` payload"),
    Producer("ui.web.question_sets", "_question_set", "`/api/questions` set", "row"),
    Producer("ui.web.model", "_machine_row", "`/api/hub` machine row", "entry", caption=False),
    Producer("ui.web.model", "list_machine_files", "`/api/hub` machine-file rows", caption=False),
    Producer("ui.web.model", "model_routes_payload", "`/api/model_routes` payload"),
    Producer("ui.web.model", "merge_preview_payload", "`GET /api/session/<id>/merge` payload"),
    Producer(
        "ui.web.model", "resume_defaults_payload", "`/api/session/<id>/resume_defaults` payload"
    ),
    Producer("ui.web.model", "conversation_payload", "`/api/session/<id>/conversation` payload"),
    Producer(
        "ui.web.model", "recent_conversation", "`/api/session/<id>/conversation?recent=1` payload"
    ),
    Producer(
        "ui.web.model", "conversation_items", "`/api/session/<id>/conversation` item", "entry"
    ),
    Producer("ui.web.model", "restate_payload", "`/api/session/<id>/restate` payload"),
    Producer(
        "ui.web.actions",
        "question_draft_payload",
        "`GET /api/session/<id>/draft` and `/api/machine/<name>/draft` payload",
    ),
    Producer(
        "ui.web.model", "machine_conversation_payload", "`/api/machine/<name>/conversation` payload"
    ),
    Producer(
        "ui.web.model",
        "machine_reasoning_snapshot",
        "`/api/machine/<name>/reasoning` fields",
        "snap",
    ),
    Producer("ui.web.model", "_diff_payload", "`/api/session/<id>/diff` payload"),
    Producer("viewmodel.config_view", "_leaf_json", "`/api/config` setting"),
    Producer("ui.web.model", "config_payload", "`/api/config` editing fields", "setting"),
    Producer("ui.web.files_edit", "_snapshot", "`/api/files/text` snapshot", caption=False),
    Producer("ui.web.files_preview", "Store.open", "`/api/files/preview` opened page"),
    Producer("ui.web.git_model", "_ref_row", "`/api/git/refs` ref row"),
    Producer("ui.web.git_model", "_file_row", "Git changed-file row", caption=False),
    Producer("ui.web.git_model", "_log_row", "`/api/git/graph` commit row", caption=False),
    Producer("ui.web.git_model", "_decorations", "`/api/git/graph` ref decoration", "@append"),
    Producer("ui.web.git_model", "_endpoint", "`/api/git/compare` endpoint"),
    Producer("ui.web.git_model", "refs_payload", "`/api/git/refs` payload"),
    Producer("ui.web.git_model", "graph_payload", "`/api/git/graph` payload"),
    Producer("ui.web.git_model", "commit_payload", "`/api/git/commit/<rev>` payload"),
    Producer("ui.web.git_model", "compare_payload", "`/api/git/compare` payload"),
    Producer("ui.web.git_model", "worktree_payload", "`/api/git/worktree` payload"),
    Producer("ui.web.git_model", "diff_payload", "`/api/git/diff` payload"),
    Producer("ui.web.git_model", "search_payload", "`/api/git/search` payload"),
    Producer("ui.web.git_model", "grep_payload", "`/api/git/grep` payload"),
    Producer("ui.web.git_model", "tree_payload", "`/api/git/tree` payload"),
    Producer("ui.web.git_model", "text_payload", "`/api/git/text` payload"),
    Producer("ui.web.git_model", "blame_payload", "`/api/git/blame` payload"),
    Producer("ui.web.review_routes", "comparison", "`/api/git/findings` payload"),
    Producer(
        "ui.web.review_routes",
        "comparison",
        "`/api/git/findings` finding",
        "@append",
        caption=False,
    ),
    Producer("ui.web.review_routes", "panel", "`/api/reviews/<panel_id>` payload"),
    Producer("ui.web.review_routes", "_diff", "`/api/reviews/<panel_id>/diff` payload"),
    Producer("ui.web.review_routes", "_file", "`/api/reviews/<panel_id>/file` payload"),
    Producer("viewmodel.review", "as_dict", "`/api/session/<id>/findings` review fields", "result"),
    Producer(
        "viewmodel.review",
        "as_dict",
        "`/api/session/<id>/findings` finding fields",
        "row",
        caption=False,
    ),
    Producer(
        "viewmodel.receipt",
        "as_dict",
        "`/api/session/<id>/receipt` fields",
        "payload",
        caption=False,
    ),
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
    ("ui.web.files_edit", "FileTextBody"),
    ("ui.web.files_preview", "OpenPreviewBody"),
    ("ui.web.files_preview", "PreviewKeyBody"),
    ("app.parallel.launch", "ChildLaunch"),
    ("sessions.completion", "CompletionRecord"),
    ("sessions.child_dispatch", "DispatchRecord"),
    ("sessions.manifest", "SessionManifest"),
    ("sessions.ipc", "StopRequest"),
    ("ui.cli.ps_cmd", "_Row"),
    ("viewmodel.session.records", "SessionState"),
    ("viewmodel.machine.state", "MachineState"),
    ("viewmodel.review", "MergeReviewGuard"),
    ("viewmodel.receipt", "ReceiptView"),
    ("viewmodel.cache_usage", "CacheUsage"),
    ("viewmodel.cache_usage", "SummaryAttempt"),
    ("viewmodel.children", "ChildView"),
    ("viewmodel.children", "DispatchView"),
    ("review_records", "FindingAction"),
    ("app.review.actions", "ActionResult"),
    ("vcs.git.files", "BlameLine"),
    ("vcs.git.files", "TreeFile"),
)


# `manifest.json` is durable but private, and agent6 keeps the three child records for itself; a
# record one nests stays public when a public root reaches it.
PRIVATE_MODELS = (
    ("app.parallel.launch", "ChildLaunch"),
    ("sessions.child_dispatch", "DispatchRecord"),
    ("sessions.completion", "CompletionRecord"),
    ("sessions.manifest", "SessionManifest"),
    ("sessions.ipc", "StopRequest"),
)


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
            f"### {producer.surface}\n\nSource: `{producer.module}.{producer.symbol}`.\n\n"
            + _list(Field(n, "str", _meaning(docs, n, source)) for n in names)
        )
    for path in {p.path for p in NOTIFY}:
        if missed := set(_hook_names(ast.parse(path.read_text(encoding="utf-8")))) - named:
            raise FormatError(f"{path}: hook variables outside a producer: {sorted(missed)}")
    return "\n\n".join(sections)


def _roots(models: Iterable[tuple[str, str]]) -> list[type[Any]]:
    return [getattr(importlib.import_module(f"agent6.{mod}"), name) for mod, name in models]


def _walk(queue: list[type[Any]]) -> list[type[Any]]:
    """Return the records and every record they nest, in walk order."""
    result: list[type[Any]] = []
    for cls in queue:
        if cls in result:
            continue
        result.append(cls)
        for annotation in typing.get_type_hints(cls).values():
            queue.extend(t for t in _types(annotation) if t not in result)
    return result


def _bodies() -> list[type[Any]]:
    bodies = importlib.import_module("agent6.ui.web.server_bodies")
    return [cls for name, cls in vars(bodies).items() if name.endswith("Body") and name != "Body"]


def _models() -> list[type[Any]]:
    return _walk(_roots(MODELS) + _bodies())


def _private_models() -> set[type[Any]]:
    public = _roots(m for m in MODELS if m not in PRIVATE_MODELS) + _bodies()
    return set(_walk(_roots(PRIVATE_MODELS))) - set(_walk(public))


def _model_section(cls: type[Any], private: bool) -> str:
    meaning = (inspect.getdoc(cls) or "").split("\n\n")[0].replace("\n", " ")
    if private:
        meaning = f"**Support: durable but private.** {meaning}"
    surface = cls.__name__
    if cls.__module__ == "agent6.ui.cli.ps_cmd" and surface == "_Row":
        surface = "`agent6 ps` JSON row"
    caption = (
        ""
        if surface in {"SteerBody", "ApproveBody", "MachineCreateBody", "LoginBody", "MergeBody"}
        else f"{meaning}\n\n"
    )
    return (
        f"### {surface}\n\n{caption}"
        f"Source: `{cls.__module__.removeprefix('agent6.')}.{cls.__name__}`.\n\n"
        + _list(model_fields(cls))
    )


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
    parts = [
        Producer(
            "sessions.event_log", "EventSink.emit", "`logs.jsonl` event envelope", "payload"
        ).render()
    ]
    if shared:
        parts.append(
            "### Shared fields\n\nTwo or more events describe each field below the same way.\n"
            "An event lists the ones it carries on its `Shared fields:` line, where `(optional)` "
            "marks a field that may be absent or null.\n\n" + _list(shared.values())
        )
    for event_type, record, fields in events:
        meaning = (inspect.getdoc(record) or "").split("\n\n")[0].replace("\n", " ")
        common = [
            f
            for f in fields
            if shared.get(f.name) == Field(f.name, f.kind.removesuffix(", optional"), f.meaning)
        ]
        own = [f for f in fields if f not in common]
        section = f"### {event_type}\n\n{meaning}"
        if common:
            names = (
                f"`{f.name}`" + (" (optional)" if f.kind.endswith(", optional") else "")
                for f in common
            )
            section += f"\n\nShared fields: {', '.join(names)}."
        if own:
            section += f"\n\n{_list(own)}"
        parts.append(section)
    return "\n\n".join(parts)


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
    members = typing.get_args(annotation)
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

A `Source:` line names the producer by its dotted path under `src/agent6/`.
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

[Session state on disk](architecture.md#session-state-on-disk) lists the files each session keeps.

## Journal

**Support: public.**

`logs.jsonl` contains one JSON object per line.
A torn last line is dropped the next time the journal opens for appending.
The journal records describe current writers; historical reads tolerate unknown events.
Optional event fields may be absent or null.
Integer values also satisfy a record's `float` field, but booleans do not.

In a [review target](#reviewtarget), `snapshot_ref` defaults to `""` on historical records.
Without the ref, the compared trees may be unavailable.
See [review retention](architecture.md#a-review) for the ref's lifetime.

"""


def _sources(producers: tuple[Producer, ...]) -> str:
    names = dict.fromkeys(f"`{p.module}.{p.symbol}`" for p in producers)
    return f"Sources: {', '.join(names)}."


def build_markdown() -> str:
    """Return the page without starting a server or reading a user's state."""
    sections = [
        _HEADER,
        _journal(),
        "## Execution stop\n\n**Support: durable but private.**\n\n"
        "The first line of `worker.pid` holds the pid and start time used to check liveness.\n"
        "The second line names the `execution_id` that a stop targets.\n"
        "A worker with only the first line takes no stop request.\n"
        "A third line `shared` rules out signalling a process that hosts other executions.\n"
        "`stop.request` is a [StopRequest](#stoprequest) JSON object.\nOnly the execution "
        "named by `execution` honours it.\n"
        "`background-stop.request` is a JSON object with `execution` and `ids`, the array of "
        "background command and queued child ids awaiting a stop in that execution.\n"
        "The worker removes the file when no requests remain or the execution ends.\n",
        "## Provider transcripts\n\n**Support: durable but private.**\n\n"
        "`transcripts/<timestamp>-<seq>.json` holds one record per model attempt.\n"
        "The sequence is padded to six digits in the filename.\n"
        "The record is written with the redacted request before the send, with "
        '`outcome: "incomplete"`, and rewritten in place when the attempt ends: `completed`, '
        "`failed`, `interrupted` (a steer) or `aborted` (a stop or a cancellation).\n"
        "A record stays `incomplete` while the call runs, and after a process ended before the "
        "attempt did; it does not say whether the provider received or billed the request.\n"
        "`sessions transcript` marks every attempt that did not complete.\n"
        "`model_call_id` joins a transcript to its logical call; `request_id` joins it to "
        "its `provider.request` event.\n"
        "Retries share the call id and have separate request ids.\n"
        "Older transcripts may omit these ids and `outcome`.\n"
        "Secret-bearing request and response headers are redacted, and their credential values "
        "of at least eight characters are scrubbed wherever they appear in the record.\n"
        "[Attachment payloads are omitted](security.md#media-retention) and replaced with "
        "metadata, so these files cannot replay the attachment bytes.\n"
        "Each session keeps an `objects/` store: one file per distinct JSON value, named by the "
        "SHA-256 of its canonical JSON (`sort_keys=True`, compact separators) after redaction "
        "and media omission.\n"
        'A transcript\'s request holds a reference, `{"$object": "<sha256 hex>"}`, in place of '
        "each message (a Responses `input` item) and of its `system`, `instructions` and "
        "`tools` values; a numbered checkpoint references its messages the same way.\n"
        "A `tool.result` of an edit or a patch references each file's text before and after "
        "the call in `changes`.\n"
        "An object is written before any record that references it, the pre-send record "
        "included, so an unchanged retry writes nothing new.\n"
        "`loop_state.json` and `turn_in_flight.json` stay full: they are recovery state.\n"
        "Readers materialize references, accept older full records, and raise "
        "`ObjectStoreError` naming a missing object and its record; `sessions transcript "
        "--json` prints materialized records.\n\n"
        "### Artifact pruning\n\n"
        "`sessions prune --history --older-than DAYS` removes `transcripts/`, `checkpoints/`, "
        "`objects/` and `outputs/` together from finished sessions whose last execution ended "
        "more than DAYS ago.\n"
        "It writes `pruned.json` first so an interrupted prune cannot reuse a sequence.\n"
        "The manifest, journal, receipt, recovery state and graph store stay.\n"
        "After a prune the journal's `changes` name removed objects, so a reader shows no "
        "diff.\n"
        "`sessions transcript` reports the prune, a fork at a removed checkpoint refuses with "
        "the same notice, and a resumed session continues its transcript sequence above the "
        "saved one.\n"
        "Nothing is deleted automatically and nothing is compressed.\n\n"
        + _list(model_fields(retention.Pruned))
        + "\n\n### Attempt record\n\n"
        + "Source: `providers.provider_types.TranscriptAttempt.write`.\n\n"
        + _list(
            dictionary_fields(
                module_path("providers.provider_types"), "TranscriptAttempt.write", "payload"
            )
            + tuple(
                Field(f"usage.{field.name}", field.kind, field.meaning)
                for field in model_fields(provider_types.ProviderUsage)
            )
        ),
        "## CLI JSON\n\n**Support: public.**",
    ]
    sections.append(
        "`sessions list --json` emits `summary_row` objects with `row_json` additions.\n"
        "`sessions show --json` emits one `_cmd_status` object.\n"
        "`ps --json` emits an array of `_Row` records, including nested children.\n\n"
        "**Child dispatch rows:** `sessions list --json`, `sessions show --json`, `attach --json` "
        "and `sessions receipt --json` include [ChildView](#childview) rows.\n"
        "In `sessions list --json`, listing fields take precedence where a child also has a "
        "listing row.\n"
        "The web session snapshot (`/api/session/<id>`), its event stream and "
        "`/api/session/<id>/receipt` carry the same child fields.\n"
        "In these rows `children[].status` is the child's own state.\n"
        "Read `children[].end` for how the child ended and `children[].merge` for what its "
        "parent did with its work; each is null until the parent records it.\n"
        "A child that a dead parent never started has the `end` that the parent's next resume "
        "will record.\n"
        "Child rows in `ps --json` and `/api/hub` have no `end` or `merge` field."
    )
    sections.extend(p.render() for p in CLI)
    summary = _node(module_path("budget_summary"), "format_summary")
    sections.append(
        "## CLI text\n\n### Token + cost summary\n\n"
        "The end-of-run summary groups usage by provider/model route.\n"
        "The journal's `budget.update` event carries the cumulative totals above.\n"
        "The run-end block also prints session-wide worker cache use from `CacheUsage`, "
        "shared with the receipt; see [Session receipts](usage.md#review-and-findings).\n\n"
        "Source: `budget_summary.format_summary`.\n\n"
        + _list(
            Field(name, "text", meaning)
            for name, meaning in descriptions(ast.get_docstring(summary) or "").items()
        )
    )
    sections.append("## Session snapshots\n\n**Support: public.**")
    sections.append(
        "`attach --json`, `/api/session/<id>` and `/api/draft/<name>` read `SessionState` "
        "with the serializer's replacements and header fields below.\n"
        "The serializer removes `task_label` and renders `log_tail` as strings.\n"
        "Each approval has `head` and `payload` fields and each commit has a `label`."
    )
    session_cls = importlib.import_module("agent6.viewmodel.session.records").SessionState
    sections.append(_list(composed_fields(session_cls, SESSION[:1] + SESSION[2:])))
    sections.append(_sources(SESSION))
    sections.append(SESSION[1].render())
    sections.append(BUDGET.render())
    sections.append("## Machine snapshots\n\n**Support: public.**")
    sections.append(
        "A machine's `attach --json` and `/api/machine/<name>` read `MachineState` "
        "with the computed fields below."
    )
    machine_cls = importlib.import_module("agent6.viewmodel.machine.state").MachineState
    sections.append(_list(composed_fields(machine_cls, MACHINE)))
    sections.append(_sources(MACHINE))
    sections.append(_notify())
    sections.append("## Web API\n\n**Support: public.**")
    sections.append(
        "Conditional keys can be absent.\n"
        "Request bodies use the typed `Body` records below.\n"
        "Git blob responses carry bytes rather than JSON."
    )
    sections.extend(p.render() for p in WEB)
    write_entries = importlib.import_module("agent6.config.write_entries")
    reviewer = importlib.import_module("agent6.config.harness_config").ReviewerConfig
    sections.append(
        "### Reviewer choices\n\n"
        "`/api/config/reviewer_choices` returns the enum choices from "
        "`config.write_entries.reviewer_choices`, keyed by reviewer field.\n\n"
        + _list(
            Field(name, "list[str]", reviewer.model_fields[name].description or "")
            for name in write_entries.reviewer_choices()
        )
    )
    sections.append("## Typed records\n\n**Support: public**, unless a record says otherwise.")
    sections.append(
        "`SessionManifest` is the private, durable `manifest.json` record.\n"
        "`HarnessStamp.gate` separates the pinned command and source from execution availability.\n"
        "`ComparisonStamp` holds group facts on the parent.\n"
        "`PlacementStamp` links each child to it.\n"
        "Properties are absent unless a serializer adds them explicitly."
    )
    private = _private_models()
    sections.extend(
        _model_section(cls, cls in private)
        for cls in _models()
        if cls.__name__ not in {"SessionState", "MachineState", "TaskLabel", "LogLine"}
    )
    return "\n\n".join(sections).rstrip() + "\n"


if __name__ == "__main__":
    _OUT.write_text(build_markdown(), encoding="utf-8")
    print(f"gen_formats: wrote {_OUT}")
