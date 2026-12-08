# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The one config write cycle every editor uses.

A writer holds the config lock, refuses line surgery on a file that does not parse, edits the
file's text through the surgery in `io`, validates the written value standalone and the
merged config with that text in the file's place, and writes the file only then. It raises
`OperatorError` when the edit cannot be attempted and returns an error string when the edit
is refused; a refused edit writes nothing.
"""

from __future__ import annotations

import contextlib
import dataclasses
import difflib
import pathlib
import shlex
import tomllib
from collections.abc import Generator, Sequence
from typing import Annotated, Any, Literal, get_args, get_origin

import pydantic
import pydantic.fields
import pydantic_core

from agent6 import errors as agent6_errors
from agent6 import paths, portable
from agent6.config import (
    harness_config,
    io,
    layer,
    layer_data,
    layer_presets,
    provider_config,
    validation,
)
from agent6.config import model as config_model


def resolved_write_path(target: pathlib.Path) -> pathlib.Path:
    """Resolve a symlinked config path to the file a write must open.

    `atomic_write` publishes by rename, which would replace a dotfiles-managed symlink with
    a plain file. The link is followed only to a target the real operator owns, so a `sudo`
    write cannot be redirected into a root-owned file; every writer resolves here.

    Args:
        target: The config path.

    Returns:
        The path itself, or the link's target.

    Raises:
        OperatorError: The target, or the nearest existing directory of a target yet to be
            created, is unreadable or owned by another user.
    """
    if not target.is_symlink():
        return target
    resolved = target.resolve()
    owner = paths.effective_user().uid
    # A dotfiles link often precedes its file; the ownership check moves to the nearest dir.
    checked = resolved
    while not checked.exists() and checked != checked.parent:
        checked = checked.parent
    try:
        checked_uid = checked.stat().st_uid
    except OSError as exc:
        raise agent6_errors.OperatorError(
            f"config symlink {target} -> {resolved} is unreadable: {exc}"
        ) from exc
    if checked_uid != owner:
        whose = "" if checked == resolved else f" (its directory {checked})"
        raise agent6_errors.OperatorError(
            f"config {target} is a symlink to {resolved}{whose}, owned by uid {checked_uid},"
            f" not you (uid {owner}); agent6 will not write through it"
        )
    return resolved


def _write_target(repo_root: pathlib.Path, *, to_repo: bool) -> pathlib.Path:
    """Return the layer's config file, resolved.

    Args:
        repo_root: The repo.
        to_repo: The repo layer instead of the global one.

    Returns:
        The file to write.
    """
    return resolved_write_path(
        paths.repo_config_path(repo_root) if to_repo else paths.global_config_path()
    )


def _prepare_write_target(repo_root: pathlib.Path, *, to_repo: bool) -> pathlib.Path:
    """Return the layer's config file with its directory created for the real operator.

    Under `sudo` the handover is at creation, so a killed write never strands a root-owned
    dir a later non-root write cannot create its temp file in.

    Args:
        repo_root: The repo.
        to_repo: The repo layer instead of the global one.

    Returns:
        The file to write.
    """
    target = _write_target(repo_root, to_repo=to_repo)
    paths.mkdir_for_real_user(target.parent)
    return target


@contextlib.contextmanager
def writing_config(target: pathlib.Path) -> Generator[bool]:
    """Hold the config write lock, handing the file back to the real operator on every exit.

    Under `sudo` every publish creates the file as root, so the handover is unconditional.

    Args:
        target: The config file.

    Yields:
        Whether the lock is held.
    """
    with portable.locked_file(target) as held:
        try:
            yield held
        finally:
            paths.chown_to_real_user(target)


def editable_text(target: pathlib.Path) -> str:
    """Return a config file's text for line surgery, "" for a file yet to be created.

    Args:
        target: The config file.

    Returns:
        The text.

    Raises:
        ConfigError: The file does not parse, so no surgery is attempted on it.
        OperatorError: The file cannot be read.
    """
    if not target.is_file():
        return ""
    text = agent6_errors.read_operator_file(target)
    io.read_toml_file(target)
    return text


def merged_config_error(repo_root: pathlib.Path, *, allow_pack: bool = False) -> str | None:
    """Return the merged config's load error as it sits on disk, or None.

    `write_validated` tells an edit's breakage from an older one elsewhere by it.

    Args:
        repo_root: The repo.
        allow_pack: Allow config reads while replacing a workspace pack.

    Returns:
        The error message, or None when the config loads.
    """
    try:
        layer.load_effective(repo_root, (), allow_pack=allow_pack)
    except validation.ConfigError as exc:
        return str(exc)
    return None


# Derived: a hand-listed copy would leave a new entry type validated by nothing.
PROVIDER_MEMBERS: tuple[type[pydantic.BaseModel], ...] = get_args(
    get_args(provider_config.ProviderEntry)[0]
)


def provider_field_error(key: str, leaf: str, value: object) -> str | None:
    """Validate a `providers.<name>.<leaf>` write against the union members directly.

    A minimal standalone dict lacks the entry's discriminator, so each member is tried with
    its own `backend` seeded; a partial entry stays writable.

    Args:
        key: The dotted key, for the message.
        leaf: The field name.
        value: The value.

    Returns:
        An error for a leaf no member has (with a did-you-mean) or a value every owning
        member rejects, every member's complaint de-duplicated; None when a member accepts it.
    """
    if leaf == "backend":
        backends = sorted(get_args(m.model_fields[leaf].annotation)[0] for m in PROVIDER_MEMBERS)
        return None if value in backends else f"{key}: expected one of {', '.join(backends)}"
    fields = sorted({f for m in PROVIDER_MEMBERS for f in m.model_fields})
    if leaf not in fields:
        close = difflib.get_close_matches(leaf, fields, n=2)
        hint = f". Did you mean {' or '.join(repr(c) for c in close)}?" if close else ""
        return f"unknown provider key {key!r}{hint} (see `agent6 config show`)"
    errors: list[str] = []
    for member in PROVIDER_MEMBERS:
        if leaf not in member.model_fields:
            continue
        fmt = get_args(member.model_fields["backend"].annotation)[0]
        try:
            member.model_validate({"backend": fmt, leaf: value})
            return None
        except pydantic.ValidationError as exc:
            issues = exc.errors()
            leaf_errs = [e["msg"] for e in issues if e["loc"] and e["loc"][0] == leaf]
            if leaf_errs:
                errors.append(leaf_errs[0])
            elif all(e["loc"] for e in issues):
                return None  # only a missing sibling: this member takes the value
            # A root complaint (a required base_url) says nothing about the leaf.
    if not errors:
        return None
    seen = list(dict.fromkeys(errors))
    return f"{key}: {' / '.join(seen)}"


def unknown_key_error(
    key: str,
    repo_root: pathlib.Path,
    *,
    eff: layer_data.EffectiveConfig | None = None,
    allow_pack: bool = False,
) -> str:
    """Return the message for a key the schema forbids, with a did-you-mean.

    Args:
        key: The dotted key.
        repo_root: The repo whose effective leaves are the did-you-mean pool.
        eff: An effective config to take the pool from instead, when the caller holds one
            whose `--config` or `--machine-file` layers add keys.
        allow_pack: Allow config reads while replacing a workspace pack.

    Returns:
        The message; the pool falls back to the schema defaults when the merged config no
        longer loads.
    """
    if key == "harness.metric" or key.startswith("harness.metric."):
        return f"unknown config key {key!r}: {validation.REMOVED_METRIC}"
    try:
        pool = layer.leaf_keys(
            eff if eff is not None else layer.load_effective(repo_root, (), allow_pack=allow_pack)
        )
    except validation.ConfigError:
        pool = sorted(layer_data.flatten_leaves(config_model.Config().model_dump(mode="python")))
    close = difflib.get_close_matches(key, pool, n=2)
    hint = f". Did you mean {' or '.join(repr(c) for c in close)}?" if close else ""
    return f"unknown config key {key!r}{hint} (see `agent6 config show`)"


def _section_leaves(doc: dict[str, Any], key: str) -> dict[str, Any]:
    """Return the scalar leaves of a key's own section as the document holds them.

    A cross-leaf rule is a `model_validator` on the section, so the standalone check needs
    the siblings; a nested table validates on its own and is dropped.

    Args:
        doc: The parsed file.
        key: The dotted key.

    Returns:
        The siblings by name; {} when the section is absent.
    """
    parts = io.split_key(key)[:-1]
    cur: Any = doc
    for part in parts:
        if not isinstance(cur, dict) or part not in cur:
            return {}
        cur = cur[part]
    if not isinstance(cur, dict):
        return {}
    return {k: v for k, v in cur.items() if not isinstance(v, dict)}


def _provider_key_refusal(key: str, value: object = None) -> str | None:
    """Return a provider-name refusal before a dotted-key write loses name boundaries."""
    parts = io.split_key(key)
    if parts[0] == "presets":
        parts = parts[2:]
    if not parts or parts[0] != "providers":
        return None
    if len(parts) >= 2:
        return provider_config.provider_name_refusal(parts[1]) or None
    if isinstance(value, dict):
        for name in value:
            if refusal := provider_config.provider_name_refusal(name):
                return refusal
    return None


def written_value_error(
    key: str,
    value: object,
    *,
    repo_root: pathlib.Path,
    section: dict[str, Any] | None = None,
    to_repo: bool = False,
    allow_pack: bool = False,
) -> str | None:
    """Validate a written `key = value` on its own, independent of the layer merge.

    A higher layer can mask an invalid value in the merge, so it would land in the file and
    explode where the mask is absent. The one owner every writer uses.

    Args:
        key: The dotted key.
        value: The value written.
        repo_root: The repo, for the did-you-mean pool.
        section: The section's sibling leaves, so a rule spanning two keys sees them.
        to_repo: The write targets the repo layer, so a command in the error keeps `--repo`.
        allow_pack: Allow config reads while replacing a workspace pack.

    Returns:
        An error at the key, under it, or at a parent of it; None when the value is
        acceptable or the only complaint is a missing child, which means the written
        container is partial and the merged validation still catches a genuine absence.
    """
    parts = io.split_key(key)
    key = io.render_key(parts)
    if parts[0] == "presets":
        # The schema forbids the table itself; a preset's leaf validates as the Config leaf.
        if len(parts) > 2:
            return written_value_error(
                io.render_key(parts[2:]),
                value,
                repo_root=repo_root,
                section=section,
                to_repo=to_repo,
                allow_pack=allow_pack,
            )
        return None
    if parts[0] == "providers" and len(parts) == 3:
        return _provider_key_refusal(key) or provider_field_error(key, parts[2], value)
    nested: dict[str, object] = {}
    cur = nested
    for part in parts[:-1]:
        child: dict[str, object] = dict(section or {}) if part == parts[-2] else {}
        cur[part] = child
        cur = child
    cur[parts[-1]] = value
    try:
        config_model.Config.model_validate(nested)
    except pydantic.ValidationError as exc:
        for err in exc.errors():
            message = _error_about(
                err, key, value, repo_root, to_repo=to_repo, allow_pack=allow_pack
            )
            if message is not None:
                return message
    except validation.ConfigError as exc:
        return str(exc)
    return None


def _error_about(
    err: pydantic_core.ErrorDetails,
    key: str,
    value: object,
    repo_root: pathlib.Path,
    *,
    to_repo: bool,
    allow_pack: bool,
) -> str | None:
    """Render one validation error as a message about the key.

    Args:
        err: The error.
        key: The dotted key written.
        value: The value written.
        repo_root: The repo, for the did-you-mean pool.
        to_repo: The write targets the repo layer, so a command in the message keeps `--repo`.
        allow_pack: Allow config reads while replacing a workspace pack.

    Returns:
        The message, or None.
    """
    loc = io.render_key(str(x) for x in err["loc"])
    if err["type"] == "extra_forbidden" and (loc == key or key.startswith(loc + ".")):
        # An unknown top-level section errors at the section, not the leaf.
        return unknown_key_error(key, repo_root, allow_pack=allow_pack)
    if err["type"] == "value_error" and "." not in loc and key.startswith(loc + "."):
        # A section rule is reported at the section; only a top-level one, since a name-keyed
        # entry is written a leaf at a time and its whole-entry rules would reject each write.
        return f"{key}: {err['msg']}"
    if loc != key and not loc.startswith(key + "."):
        return None
    if err["type"] == "missing":
        # The written container is partial; the merged validation catches a genuine absence.
        return None
    if err["type"] in ("bool_parsing", "bool_type"):
        detail = f"expected true or false, got {value!r}"
    elif err["type"] in ("tuple_type", "list_type"):
        target = f"--repo {key}" if to_repo else key
        detail = f'expected a list: config set {target} \'["a", "b"]\', or config add {target} a'
    else:
        detail = err["msg"]
    return f"{key}: {detail}"


def write_validated(
    repo_root: pathlib.Path,
    target: pathlib.Path,
    text: str,
    *,
    written: Sequence[tuple[str, object]] = (),
    to_repo: bool = False,
    allow_pack: bool = False,
) -> str | None:
    """Write an edit's text to a config file when the edit validates; a refusal writes nothing.

    A config that was already invalid takes the edit, or a stale value in an unedited layer
    would refuse every write; `agent6 config fix` removes it. The caller holds
    `writing_config` from its read of the file.

    Args:
        repo_root: The repo.
        target: The file edited.
        text: The file's text with the edit applied.
        written: The `(key, value)` pairs the edit wrote, each validated against the section
            as the text holds it, so a value a higher layer masks in the merge is caught here.
        to_repo: The target is the repo layer, so a command in the error keeps `--repo`.
        allow_pack: Allow config reads while replacing a workspace pack.

    Returns:
        The error when the edit would break the config, else None.
    """
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        return f"{target}: invalid TOML: {exc}"
    for wkey, wvalue in written:
        value_err = written_value_error(
            wkey,
            wvalue,
            repo_root=repo_root,
            section=_section_leaves(doc, wkey),
            to_repo=to_repo,
            allow_pack=allow_pack,
        )
        # A section rule can fire over a sibling that was already wrong; the value alone
        # settles whose fault it is, and the merged check below keeps a pre-broken config.
        if value_err is not None and (
            written_value_error(wkey, wvalue, repo_root=repo_root, allow_pack=allow_pack)
            is not None
        ):
            return value_err
    try:
        layer.load_effective(
            repo_root, (), allow_pack=allow_pack, candidate=layer_data.Candidate(target, doc)
        )
    except validation.ConfigError as exc:
        # A config broken before this edit is not this edit's to refuse.
        if merged_config_error(repo_root, allow_pack=allow_pack) is None:
            return str(exc) + _whole_table_hint(exc, written, to_repo=to_repo)
    portable.atomic_write(target, text)
    return None


def _whole_table_hint(
    exc: validation.ConfigError, written: Sequence[tuple[str, object]], *, to_repo: bool
) -> str:
    """Return the line naming the one write that sets a table's required fields together.

    A table with required fields cannot be built one leaf at a time: each
    write alone fails validation.

    Args:
        exc: The merged config's load error.
        written: The `(key, value)` pairs the edit wrote.
        to_repo: The target is the repo layer, so the command keeps `--repo`.

    Returns:
        The hint, starting with a newline, or "" when no written table misses a field.
    """
    cause = exc.__cause__
    if not isinstance(cause, pydantic.ValidationError):
        return ""
    missing: dict[str, list[str]] = {}
    for issue in cause.errors():
        if issue["type"] == "missing":
            *table, field = provider_config.file_key(issue["loc"])
            missing.setdefault(io.render_key(table), []).append(field)
    written_parts = [io.split_key(key) for key, _ in written]
    for parts in written_parts:
        table = io.render_key(parts[:-1])
        if table in missing:
            wrote = [p[-1] for p in written_parts if p[:-1] == parts[:-1]]
            fields = ", ".join(f"{io.toml_key(name)} = ..." for name in (*wrote, *missing[table]))
            flag = " --repo" if to_repo else ""
            return (
                "\nset the table's fields in one write: "
                f"`agent6 config set{flag} {table} '{{ {fields} }}'`"
            )
    return ""


def _models_at(
    model: type[pydantic.BaseModel], part: str
) -> tuple[type[pydantic.BaseModel], ...] | None:
    """Return the models a field resolves to under a model.

    A name-keyed table (`providers`, `mcp.servers`) resolves through its value type; an
    optional section (`models.worker`) is a section, since written as a leaf it would
    collide with its own `[table]`.

    Args:
        model: The parent model.
        part: The field name.

    Returns:
        The member models, or None when the field is a leaf or unknown.
    """
    field = model.model_fields.get(part)
    if field is None:
        return None
    annotation = field.annotation
    if get_origin(annotation) is dict:
        value = get_args(annotation)[1]
        # A map whose entries may be scalars (a header map) is one leaf, edited per entry.
        return _model_members(value) if _only_models(value) else None
    return _model_members(annotation) or None


def _only_models(annotation: object) -> bool:
    """Return whether every member an annotation can hold is a BaseModel."""
    if isinstance(annotation, type):
        return issubclass(annotation, pydantic.BaseModel)
    args = get_args(annotation)
    if get_origin(annotation) is Annotated:
        return _only_models(args[0])
    return bool(args) and all(_only_models(arg) for arg in args)


def _model_members(annotation: object) -> tuple[type[pydantic.BaseModel], ...]:
    """Return every BaseModel in an annotation, unwrapping `Annotated` and unions.

    Args:
        annotation: The field annotation.

    Returns:
        The models, in declaration order.
    """
    if isinstance(annotation, type) and issubclass(annotation, pydantic.BaseModel):
        return (annotation,)
    args = get_args(annotation)
    return tuple(m for arg in args for m in _model_members(arg))


def names_a_section(dotted_key: str) -> bool:
    """Return whether a dotted key names a `[table]` in the schema rather than a leaf.

    A section is written leaf by leaf so its siblings survive; a dict-typed leaf
    (`providers.<name>.extra_body`) is one value. A name-keyed table is a section at both
    levels: written whole, `providers` would replace every provider the operator has.

    Args:
        dotted_key: The key.

    Returns:
        True for a section.
    """
    models: tuple[type[pydantic.BaseModel], ...] = (config_model.Config,)
    keyed = False  # the previous part was a name-keyed table, so this part is a name
    for part in io.split_key(dotted_key):
        if keyed:
            keyed = False
            continue
        resolved = [m for model in models for m in (_models_at(model, part) or ())]
        if not resolved:
            return False
        keyed = any(
            get_origin(model.model_fields[part].annotation) is dict
            for model in models
            if part in model.model_fields
        )
        models = tuple(resolved)
    return True


def _seed_builtin_preset(
    repo_root: pathlib.Path, text: str, key: str, *, path: pathlib.Path
) -> str:
    """Copy a built-in preset's values into the text before the first write under its name.

    A `[presets.<name>]` table replaces the built-in of that name wholesale, so a write that
    created the table with one leaf would drop the rest of the built-in.

    Args:
        repo_root: The repo, whose layers may already hold the table.
        text: The text of the file being written.
        key: The dotted key being written.
        path: The file, named in a refusal.

    Returns:
        The text, with the built-in's leaves when the key starts its table.
    """
    parts = io.split_key(key)
    if len(parts) < 3 or parts[0] != "presets" or parts[1] not in layer_presets.BUILTIN_PRESETS:
        return text
    if preset_layer(repo_root, parts[1]) is not None:
        return text
    for leaf, value in layer_data.flatten_leaves(layer_presets.BUILTIN_PRESETS[parts[1]]).items():
        seeded = io.render_key(("presets", parts[1], *io.split_key(leaf)))
        text = io.upsert_leaf_text(text, seeded, value, path=path)
    return text


def set_config_value(
    repo_root: pathlib.Path, dotted_key: str, raw_value: str, *, to_repo: bool = False
) -> str | None:
    """Set one leaf in the global or repo config.

    A section's own value (`config set compaction '{ a = 1, b = 2 }'`) is written per leaf so
    its siblings and comments survive; a dict-typed leaf is one value and is replaced.

    Args:
        repo_root: The repo.
        dotted_key: The key.
        raw_value: The value as a CLI would pass it, parsed like `config set`.
        to_repo: The repo layer instead of the global one.

    Returns:
        The error when the edit would leave an invalid config, else None.

    Raises:
        ConfigError: The target does not parse, the surgery refuses the key, or a section
            value is empty.
        OperatorError: The target cannot be written.
    """
    parsed = io.parse_cli_value(raw_value)
    if refusal := _provider_key_refusal(dotted_key, parsed):
        return refusal
    target = _prepare_write_target(repo_root, to_repo=to_repo)
    with writing_config(target):
        text = _seed_builtin_preset(repo_root, editable_text(target), dotted_key, path=target)
        if isinstance(parsed, dict) and names_a_section(dotted_key):
            if not parsed:
                raise validation.ConfigError(
                    f"{dotted_key} = {{}} sets nothing; name the leaves to set"
                )
            section = io.split_key(dotted_key)
            written = [(io.render_key((*section, leaf)), val) for leaf, val in parsed.items()]
            try:
                for key, val in written:
                    text = io.upsert_leaf_text(text, key, val, path=target)
            except validation.ConfigError as exc:
                return str(exc)
        else:
            text = io.upsert_leaf_text(text, dotted_key, parsed, path=target)
            written = [(dotted_key, parsed)]
        return write_validated(repo_root, target, text, written=written, to_repo=to_repo)


def set_config_table(
    repo_root: pathlib.Path,
    table: str,
    fields: dict[str, io.ConfigLeafValue],
    *,
    to_repo: bool = False,
) -> str | None:
    """Insert or replace a whole `[table]` block.

    Args:
        repo_root: The repo.
        table: The table name.
        fields: The leaves; a None value is omitted.
        to_repo: The repo layer instead of the global one.

    Returns:
        The error when the edit would leave an invalid config, else None.

    Raises:
        ConfigError: The target does not parse, or a value has no TOML form.
        OperatorError: The target cannot be written.
    """
    return _write_fields(repo_root, table, fields, to_repo=to_repo, whole=True)


def _write_fields(
    repo_root: pathlib.Path,
    table: str,
    fields: dict[str, io.ConfigLeafValue],
    *,
    to_repo: bool,
    whole: bool,
) -> str | None:
    """Edit one `[table]` under the config lock and validate each leaf the edit writes.

    Args:
        repo_root: The repo.
        table: The table name.
        fields: The leaves; a None value is omitted.
        to_repo: The repo layer instead of the global one.
        whole: Replace the table's block; False upserts each leaf beside its siblings.

    Returns:
        The error when the edit would leave an invalid config, else None.
    """
    if refusal := _provider_key_refusal(table, fields):
        return refusal
    target = _prepare_write_target(repo_root, to_repo=to_repo)
    with writing_config(target):
        text = _seed_builtin_preset(repo_root, editable_text(target), table, path=target)
        # Per leaf: a whole-table pair would hide every leaf-level error.
        written = [
            (io.render_key((*io.split_key(table), k)), v)
            for k, v in fields.items()
            if v is not None
        ]
        if whole:
            text = io.upsert_table_text(text, table, fields)
        else:
            for key, val in written:
                text = io.upsert_leaf_text(text, key, val, path=target)
        return write_validated(repo_root, target, text, written=written)


@dataclasses.dataclass(frozen=True, slots=True)
class EntryTable:
    """A config table of named entries a form adds whole and removes whole.

    Attributes:
        path: The table's dotted key.
        label: The entry's name in a form or menu.
        fields: The leaves the add form offers, in order.
        leaf: The entry is one leaf whose value is the single form field, not a subtable.
    """

    path: str
    label: str
    fields: tuple[str, ...]
    leaf: bool = False


ENTRY_TABLES: tuple[EntryTable, ...] = (
    EntryTable("providers", "provider", ("backend", "deployment", "base_url", "api_key_env")),
    EntryTable(
        "mcp.servers",
        "MCP server",
        ("command", "url", "token_env", "oauth_client_id", "enabled", "approve"),
    ),
    EntryTable("skills.state", "skill", ("state",), leaf=True),
)


def _is_argv(table: EntryTable, field: str) -> bool:
    """Return whether a form field is an argv, so its line is split with shell quoting."""
    return any(validation.is_argv_field(info) for info in _entry_fields(table, field))


def _entry_fields(table: EntryTable, field: str) -> tuple[pydantic.fields.FieldInfo, ...]:
    """Return a form field's schema across the entry's model members.

    Args:
        table: The entry table.
        field: The form field.

    Returns:
        The member fields, or the mapping field for a scalar entry such as a skill state.
    """
    models: tuple[type[pydantic.BaseModel], ...] = (config_model.Config,)
    for part in io.split_key(table.path):
        resolved = tuple(m for model in models for m in (_models_at(model, part) or ()))
        if not resolved:
            return tuple(model.model_fields[part] for model in models)
        models = resolved
    return tuple(model.model_fields[field] for model in models if field in model.model_fields)


def _field_choices(annotation: Any) -> list[str]:
    """Return literal and boolean choices, including inside optional fields."""
    if annotation is bool:
        return ["true", "false"]
    if get_origin(annotation) is Literal:
        return [str(value) for value in get_args(annotation)]
    return [value for arg in get_args(annotation) for value in _field_choices(arg)]


def entry_choices(table: EntryTable) -> dict[str, list[str]]:
    """Return each fixed-choice form field's values from the entry schema.

    Args:
        table: The entry table.

    Returns:
        Literal choices and boolean choices (`true` and `false`), in declaration order.
    """
    choices: dict[str, list[str]] = {}
    for field in table.fields:
        values: list[str] = []
        for info in _entry_fields(table, field):
            values.extend(_field_choices(info.annotation))
        if values:
            choices[field] = list(dict.fromkeys(values))
    return choices


def entry_field_description(table: EntryTable, field: str) -> str:
    """Return a form field's description from the entry schema.

    Args:
        table: The entry table.
        field: The form field.

    Returns:
        The first member's description, or an empty string when absent.
    """
    return next((info.description or "" for info in _entry_fields(table, field)), "")


REVIEWER_FIELDS = ("focus", "model", "effort", "temperature")


def reviewer_choices() -> dict[str, list[str]]:
    """Return the reviewer form's fixed choices from the schema."""
    return {
        name: choices
        for name, field in harness_config.ReviewerConfig.model_fields.items()
        if (choices := _field_choices(field.annotation))
    }


def add_reviewer(
    repo_root: pathlib.Path, fields: dict[str, str], *, to_repo: bool = False, preset: str = ""
) -> str | None:
    """Append a reviewer to the chosen layer's effective roster.

    Args:
        repo_root: The repo.
        fields: Form values; focus is required and blank optional fields are omitted.
        to_repo: The repo resolution instead of defaults plus the global config.
        preset: The selected preset; the roster shown under it grows and is written to its
            `[presets.<name>]` table.

    Returns:
        The input or validation error, else None.

    Raises:
        ConfigError: The config cannot be loaded or the writer refuses the key.
        OperatorError: The target cannot be written.
    """
    if not fields.get("focus", "").strip():
        return "reviewer focus is required"
    values = {
        field: io.parse_cli_value(raw.strip()) if field == "temperature" else raw.strip()
        for field, raw in fields.items()
        if raw.strip()
    }
    target = _prepare_write_target(repo_root, to_repo=to_repo)
    with writing_config(target):
        eff = layer.load_effective(repo_root) if to_repo or preset else layer.load_global_only()
        roster = [entry.model_dump(exclude_none=True) for entry in eff.config.review.reviewers]
        roster.append(values)
        return set_config_value(
            repo_root,
            preset_key(preset, "review.reviewers"),
            io.format_toml_value(roster),
            to_repo=to_repo,
        )


@dataclasses.dataclass(frozen=True, slots=True)
class ReviewerSnapshot:
    """The reviewer roster confirmed for removal.

    Attributes:
        roster: The ordered entries in the roster to edit.
        source: The config source shown when confirming.
    """

    roster: tuple[harness_config.ReviewerConfig, ...]
    source: str


def preset_remove_layer(repo_root: pathlib.Path, preset: str) -> str:
    """Return the removal layer for a selected preset.

    Args:
        repo_root: The repository.
        preset: The selected preset's name.

    Returns:
        `repo` if the repo defines the preset table, otherwise `global`.
    """
    tables = io.read_toml_file(paths.repo_config_path(repo_root)).get("presets")
    return "repo" if isinstance(tables, dict) and preset in tables else "global"


def remove_reviewer(
    repo_root: pathlib.Path,
    index: int,
    *,
    to_repo: bool = False,
    preset: str = "",
    expected: ReviewerSnapshot | None = None,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> str | None:
    """Remove a zero-based position, writing an explicit empty list after the last reviewer.

    Args:
        repo_root: The repo.
        index: The reviewer's zero-based position, never its focus.
        to_repo: The repo resolution instead of defaults plus the global config.
        preset: The selected preset; the roster shown under it shrinks and is written to
            its `[presets.<name>]` table.
        expected: The confirmed roster and source for a conditional removal.
        config_paths: The editor's `--config` files.

    Returns:
        The input or validation error, else None.

    Raises:
        ConfigError: The config cannot be loaded or the writer refuses the key.
        OperatorError: The target cannot be written.
    """
    key = preset_key(preset, "review.reviewers")
    target = _prepare_write_target(repo_root, to_repo=to_repo)
    with writing_config(target) as held:
        eff = (
            layer.load_effective(repo_root, config_paths if preset else ())
            if to_repo or preset
            else layer.load_global_only()
        )
        roster = [entry.model_dump(exclude_none=True) for entry in eff.config.review.reviewers]
        if expected is not None:
            if not held:
                return "Could not lock the config. Nothing was removed."
            shown = eff if preset else layer.load_effective(repo_root, config_paths)
            if (
                selected_preset(shown) != preset
                or shown.sources.get("review.reviewers", "default") != expected.source
                or (
                    preset
                    and preset_remove_layer(repo_root, preset) != ("repo" if to_repo else "global")
                )
            ):
                return "The preset or config layer changed. Nothing was removed."
            saved = io.read_toml_leaf(io.read_toml_file(target), key)
            if eff.config.review.reviewers != expected.roster or (
                saved is not None and saved != roster
            ):
                return "The reviewer roster does not match the confirmation. Nothing was removed."
        if not 0 <= index < len(roster):
            return f"reviewer index {index} is out of range (roster has {len(roster)} reviewers)"
        del roster[index]
        return set_config_value(
            repo_root,
            key,
            io.format_toml_value(roster),
            to_repo=to_repo,
        )


def add_entry(
    repo_root: pathlib.Path,
    table: EntryTable,
    name: str,
    fields: dict[str, str],
    *,
    to_repo: bool = False,
    preset: str = "",
) -> str | None:
    """Add or update a named entry, preserving fields left blank.

    Args:
        repo_root: The repo.
        table: The entry table.
        name: The entry name, stripped; blank is refused.
        fields: Form values; a command line is split into argv with shell quoting.
        to_repo: The repo layer instead of the global one.
        preset: The selected preset; the entry lands under `[presets.<name>]`.

    Returns:
        The input or write error, else None.

    Raises:
        ConfigError: The target does not parse or the surgery refuses a leaf.
        OperatorError: The target cannot be written.
    """
    name = name.strip()
    if table.path == "providers" and (refusal := provider_config.provider_name_refusal(name)):
        return refusal
    if not name:
        return f"{table.label} name is required"
    choices = entry_choices(table)
    values: dict[str, io.ConfigLeafValue] = {}
    for field, raw in fields.items():
        value = raw.strip()
        if not value:
            continue
        if _is_argv(table, field):
            try:
                values[field] = shlex.split(value)
            except ValueError as exc:
                return f"{field}: {exc}"
        elif choices.get(field) == ["true", "false"] and value in ("true", "false"):
            values[field] = value == "true"
        else:
            values[field] = value
    if table.leaf:
        return set_config_leaves(
            repo_root,
            preset_key(preset, table.path),
            {name: values.get(table.fields[0])},
            to_repo=to_repo,
        )
    key = preset_key(preset, io.render_key((*io.split_key(table.path), name)))
    return set_config_leaves(repo_root, key, values, to_repo=to_repo)


def remove_entry(
    repo_root: pathlib.Path,
    table: EntryTable,
    name: str,
    *,
    to_repo: bool = False,
    preset: str = "",
) -> UnsetResult:
    """Remove a whole named entry from the chosen layer.

    Args:
        repo_root: The repo.
        table: The entry table.
        name: The entry name.
        to_repo: The repo layer instead of the global one.
        preset: The selected preset; the entry is read under `[presets.<name>]`.

    Returns:
        Whether the entry was present and any validation error.
    """
    if table.path == "providers" and (refusal := provider_config.provider_name_refusal(name)):
        return UnsetResult(removed=False, error=refusal)
    key = preset_key(preset, io.render_key((*io.split_key(table.path), name)))
    unset = unset_config_value if table.leaf else unset_config_table
    return unset(repo_root, key, to_repo=to_repo)


def preset_key(preset: str, key: str) -> str:
    """Return the key an edit under the selected preset writes: `presets.<name>.<key>`.

    The `[agent6]` table, which holds the selector, and the preset tables never nest:
    `agent6.*` and `presets.*` are written as given.

    Args:
        preset: The selected preset; "" writes the key itself.
        key: The dotted config key.

    Returns:
        The key to write.
    """
    parts = io.split_key(key)
    if not preset or parts[0] in ("agent6", "presets"):
        return key
    return io.render_key(("presets", preset, *parts))


def selected_preset(eff: layer_data.EffectiveConfig) -> str:
    """Return the preset the config pages edit: the effective `agent6.preset`, "" for `none`.

    Args:
        eff: The effective config a page shows.

    Returns:
        The preset whose `[presets.<name>]` table a page write lands in, or "" for the
        global and repo config themselves.
    """
    name = eff.config.agent6.preset
    return "" if name == "none" else name


def preset_layer(repo_root: pathlib.Path, name: str) -> bool | None:
    """Return whether `[presets.<name>]` is in the repo config (True) or the global one (False).

    Args:
        repo_root: The repo.
        name: The preset name.

    Returns:
        The repo layer when both hold it; None when neither does (a built-in, or no table).
    """
    for to_repo in (True, False):
        target = _write_target(repo_root, to_repo=to_repo)
        tables = io.read_toml_file(target).get("presets") if target.is_file() else None
        if isinstance(tables, dict) and name in tables:
            return to_repo
    return None


def add_preset(repo_root: pathlib.Path, name: str, *, to_repo: bool = False) -> str | None:
    """Create an empty `[presets.<name>]` table in the chosen layer and select it there.

    An existing table is kept; `agent6.preset = "<name>"` is written either way.

    Args:
        repo_root: The repo.
        name: The preset name, stripped; blank and the reserved `none` are refused.
        to_repo: The repo layer instead of the global one.

    Returns:
        The input or write error, else None.

    Raises:
        ConfigError: The target does not parse.
        OperatorError: The target cannot be written.
    """
    name = name.strip()
    if not name:
        return "preset name is required"
    if name == "none":
        return '"none" is reserved for selecting no preset'
    if preset_layer(repo_root, name) is not to_repo:
        err = set_config_table(repo_root, io.render_key(("presets", name)), {}, to_repo=to_repo)
        if err:
            return err
    return set_config_value(repo_root, "agent6.preset", io.format_toml_value(name), to_repo=to_repo)


def remove_preset(repo_root: pathlib.Path, name: str) -> UnsetResult:
    """Remove `[presets.<name>]` from both layers and unset every `agent6.preset` naming it.

    The selectors go first, so no layer is left selecting a table that is gone; a selected
    built-in, which has no table, is deselected the same way.

    Args:
        repo_root: The repo.
        name: The preset name.

    Returns:
        Whether a table or a selector was present, and the first validation error.
    """
    removed = False
    for to_repo in (True, False):
        target = _write_target(repo_root, to_repo=to_repo)
        if target.is_file() and layer_data.own_selector(io.read_toml_file(target)) == name:
            reset = unset_config_value(repo_root, "agent6.preset", to_repo=to_repo)
            if reset.error:
                return reset
            removed = removed or reset.removed
    for to_repo in (True, False):
        result = unset_config_table(repo_root, io.render_key(("presets", name)), to_repo=to_repo)
        if result.error:
            return result
        removed = removed or result.removed
    return UnsetResult(removed=removed)


def entry_of(key: str) -> tuple[EntryTable, str] | None:
    """Return the named entry a config leaf belongs to, or None.

    Args:
        key: The dotted leaf key.

    Returns:
        The entry table and name, including for a leaf in an entry's subtable.
    """
    parts = io.split_key(key)
    for table in ENTRY_TABLES:
        prefix = io.split_key(table.path)
        if parts[: len(prefix)] == prefix:
            tail = parts[len(prefix) :]
            if len(tail) == 1 if table.leaf else len(tail) > 1:
                return table, tail[0]
    return None


# The well-known names `agent6 connect` and the add-provider form land on the right host;
# `_default_base_url` knows only api.openai.com for the `openai` format.
PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "anthropic": {"backend": "anthropic"},
    "chatgpt": {"backend": "chatgpt"},
    "claude": {"backend": "claude_code"},
    "openai": {"backend": "responses", "base_url": "https://api.openai.com/v1"},
    "openrouter": {"backend": "openai", "base_url": "https://openrouter.ai/api/v1"},
    "ollama": {"backend": "openai", "base_url": "http://localhost:11434/v1"},
}


def set_config_leaves(
    repo_root: pathlib.Path,
    table: str,
    fields: dict[str, io.ConfigLeafValue],
    *,
    to_repo: bool = False,
) -> str | None:
    """Upsert individual `[table]` leaves, preserving sibling keys and comments.

    The update counterpart of `set_config_table`; one validation and one write cover every leaf.

    Args:
        repo_root: The repo.
        table: The table name.
        fields: The leaves; a None value is omitted.
        to_repo: The repo layer instead of the global one.

    Returns:
        The error when the edit would leave an invalid config, else None.

    Raises:
        ConfigError: The target does not parse, or the surgery refuses a leaf.
        OperatorError: The target cannot be written.
    """
    return _write_fields(repo_root, table, fields, to_repo=to_repo, whole=False)


@dataclasses.dataclass(frozen=True, slots=True)
class UnsetResult:
    """How an unset ended.

    Attributes:
        removed: Whether the entry was in the file.
        error: Why the removal was refused, which leaves the entry in the file; else None.
    """

    removed: bool
    error: str | None = None


def unset_config_table(
    repo_root: pathlib.Path,
    table: str,
    *,
    to_repo: bool = False,
    target: pathlib.Path | None = None,
) -> UnsetResult:
    """Remove a whole `[table]` with its subtables.

    For a name-keyed entry that is only valid whole: dropping one key of a
    `[mcp.servers.<name>]` leaves an invalid config, so the entry goes as a unit.

    Args:
        repo_root: The repo.
        table: The table name.
        to_repo: The repo layer instead of the global one.
        target: An exact file to repair, including a machine overlay; None uses the layer.

    Returns:
        Whether the table was present, and the error if removing it would break the config.

    Raises:
        ConfigError: The target does not parse.
        OperatorError: The target cannot be written.
    """
    if target is None and (refusal := _provider_key_refusal(table)):
        return UnsetResult(removed=False, error=refusal)
    target = (
        resolved_write_path(target)
        if target is not None
        else _write_target(repo_root, to_repo=to_repo)
    )
    if not target.is_file():
        return UnsetResult(removed=False)
    with writing_config(target):
        text = io.remove_table_text(editable_text(target), table)
        if text is None:
            return UnsetResult(removed=False)
        return UnsetResult(removed=True, error=write_validated(repo_root, target, text))


def unset_config_value(
    repo_root: pathlib.Path,
    dotted_key: str,
    *,
    to_repo: bool = False,
    target: pathlib.Path | None = None,
) -> UnsetResult:
    """Remove one leaf, so it reverts to the next layer or the built-in default.

    Args:
        repo_root: The repo.
        dotted_key: The key.
        to_repo: The repo layer instead of the global one.
        target: An exact file to repair, including a machine overlay; None uses the layer.

    Returns:
        Whether the leaf was set in the file, and the error if removing it would break the
        config.

    Raises:
        ConfigError: The target does not parse, or the key's ancestor is not a plain table.
        OperatorError: The target cannot be written.
    """
    if target is None and (refusal := _provider_key_refusal(dotted_key)):
        return UnsetResult(removed=False, error=refusal)
    target = (
        resolved_write_path(target)
        if target is not None
        else _write_target(repo_root, to_repo=to_repo)
    )
    if not target.is_file():
        return UnsetResult(removed=False)
    with writing_config(target):
        text = io.remove_leaf_text(editable_text(target), dotted_key, path=target)
        if text is None:
            return UnsetResult(removed=False)
        return UnsetResult(removed=True, error=write_validated(repo_root, target, text))
