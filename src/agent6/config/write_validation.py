# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Validate config edits before writing them atomically."""

from __future__ import annotations

import difflib
import functools
import pathlib
import tomllib
from collections.abc import Callable, Sequence
from typing import Annotated, get_args, get_origin

import pydantic
import pydantic_core

from agent6 import errors, json_shape, portable
from agent6.config import (
    harness_config,
    io,
    layer,
    layer_data,
    model_roles,
    provider_config,
    validation,
)
from agent6.config import model as config_model


def merged_config_error(
    repo_root: pathlib.Path,
    explicit_paths: tuple[pathlib.Path, ...] = (),
    *,
    allow_pack: bool = False,
) -> str | None:
    """Return the merged config's load error as it sits on disk, or None.

    `write_validated` tells an edit's breakage from an older one elsewhere by it.

    Args:
        repo_root: The repo.
        explicit_paths: The `--config FILE` layers in command-line order.
        allow_pack: Allow config reads while replacing a workspace pack.

    Returns:
        The error message, or None when the config loads.
    """
    try:
        layer.load_effective(repo_root, explicit_paths, allow_pack=allow_pack)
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
    complaints: list[str] = []
    for member in PROVIDER_MEMBERS:
        if leaf not in member.model_fields:
            continue
        fmt = get_args(member.model_fields["backend"].annotation)[0]
        try:
            member.model_validate({"backend": fmt, leaf: value})
            return None
        except pydantic.ValidationError as exc:
            issues = exc.errors()
            of_leaf = [e for e in issues if e["loc"] and e["loc"][0] == leaf]
            if of_leaf:
                complaints.append(errors.issue_words(of_leaf[0]))
            elif all(e["loc"] for e in issues):
                return None  # only a missing sibling: this member takes the value
            # A root complaint (a required base_url) says nothing about the leaf.
    if not complaints:
        return None
    seen = list(dict.fromkeys(complaints))
    return f"{key}: {' / '.join(seen)}"


def unknown_key_error(
    key: str,
    repo_root: pathlib.Path,
    *,
    eff: layer_data.EffectiveConfig | None = None,
    allow_pack: bool = False,
) -> str:
    """Return the message for a key the schema forbids: what replaced it, or a did-you-mean.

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
    parts = io.split_key(key)
    named = io.render_key(parts[2:]) if parts[0] == "presets" else key
    for old, instead in config_model.REPLACED_KEYS.items():
        if f"{named}.".startswith(f"{old}."):
            return f"unknown config key {key!r}: {instead}"
    try:
        pool = layer.leaf_keys(
            eff if eff is not None else layer.load_effective(repo_root, (), allow_pack=allow_pack)
        )
    except validation.ConfigError:
        pool = sorted(layer_data.flatten_leaves(config_model.Config().model_dump(mode="python")))
    close = difflib.get_close_matches(key, pool, n=2)
    hint = f". Did you mean {' or '.join(repr(c) for c in close)}?" if close else ""
    return f"unknown config key {key!r}{hint} (see `agent6 config show`)"


def section_leaves(doc: dict[str, object], key: str) -> dict[str, object]:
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
    cur: object = doc
    for part in parts:
        if not json_shape.is_object(cur) or part not in cur:
            return {}
        cur = cur[part]
    if not json_shape.is_object(cur):
        return {}
    return {k: v for k, v in cur.items() if not json_shape.is_object(v)}


def _names_written(table: str, key: str, value: object) -> list[str]:
    """Return the entry names of a table a dotted key and its value set, in a preset or not."""
    parts = io.split_key(key)
    if parts[0] == "presets":
        parts = parts[2:]
    if parts[:1] != [table]:
        return []
    return parts[1:2] or (list(value) if json_shape.is_object(value) else [])


def provider_key_refusal(key: str, value: object = None) -> str | None:
    """Return a provider-name refusal before a dotted-key write loses name boundaries."""
    names = _names_written("providers", key, value)
    return next((why for n in names if (why := provider_config.provider_name_refusal(n))), None)


def set_key_refusal(key: str, value: object = None) -> str | None:
    """Return the refusal of a provider's or a role's name a write sets.

    An unset takes a badly named entry away, so only a set asks here.

    Args:
        key: The dotted key.
        value: The value; its keys are the names when the key is the table itself.

    Returns:
        The refusal alone, or None.
    """
    names = _names_written("models", key, value)
    return provider_key_refusal(key, value) or next(
        (why for n in names if (why := provider_config.role_name_refusal(n))), None
    )


def _nested(
    parts: list[str], value: object, section: dict[str, object] | None = None
) -> dict[str, object]:
    """Return a table that holds a value at a key, beside the sibling leaves of its section."""
    nested: dict[str, object] = {}
    cur = nested
    for part in parts[:-1]:
        child: dict[str, object] = dict(section or {}) if part == parts[-2] else {}
        cur[part] = child
        cur = child
    cur[parts[-1]] = value
    return nested


def _preset_error(parts: list[str], value: object, check: Callable[..., str | None]) -> str | None:
    """Validate a value written to a preset, to a key in one or to the table of all presets.

    Args:
        parts: The parts of the key.
        value: The value.
        check: `written_value_error` with the write's settings.

    Returns:
        The refusal, or None.
    """
    body = _nested(parts[2:], value) if len(parts) > 2 else value
    if not json_shape.is_object(body):
        return f"{io.render_key(parts)}: must be a table, got {type(body).__name__}"
    if len(parts) > 1 and layer_data.own_selector(body) is not None:
        selector = io.render_key((*parts[:2], "agent6", "preset"))
        return f"{selector}: a preset cannot name another preset"
    # The schema forbids the table itself; a preset's key validates as the Config key.
    if len(parts) > 2:
        return check(io.render_key(parts[2:]), value, whole_preset=json_shape.is_object(value))
    return _keys_error(parts, body, functools.partial(check, section=None, whole_preset=True))


def _keys_error(
    parts: list[str], table: dict[str, object], check: Callable[[str, object], str | None]
) -> str | None:
    """Return the first refusal of a table's keys, each checked as if it was written alone.

    Args:
        parts: The parts of the table's key.
        table: The table.
        check: `written_value_error` with the write's settings.

    Returns:
        The refusal in the words the key alone gets, or None.
    """
    for name, value in table.items():
        key = io.render_key((*parts, name))
        if refusal := set_key_refusal(key, value) or check(key, value):
            return refusal
    return None


def _partial_entry(
    err: pydantic_core.ErrorDetails, nested: dict[str, object]
) -> tuple[list[str], dict[str, object]] | None:
    """Return the provider or the MCP server that an error refuses for what another layer can hold.

    Args:
        err: The error.
        nested: The table that was validated.

    Returns:
        The parts of its key and its leaves; None for an error at a key, at an unknown table, in
        another section, or at a server that has its `command` or its `url`.
    """
    at: list[str] = []
    table: object = nested
    for part in map(str, err["loc"]):
        if json_shape.is_object(table) and part in table:
            at.append(part)
            table = table[part]
        elif part not in get_args(provider_config.Backend):  # the branch of the union: no key
            return None
    if not json_shape.is_object(table):
        return None
    unstarted = at[:-1] == ["mcp", "servers"] and not table.keys() & {"command", "url"}
    if at[:-1] != ["providers"] and not unstarted:
        return None
    # Another layer can complete a section of the entry, such as `oauth`, as well.
    return at, {
        k: v
        for k, v in table.items()
        if not (json_shape.is_object(v) and names_a_section(io.render_key((*at, k))))
    }


def written_value_error(
    key: str,
    value: object,
    *,
    repo_root: pathlib.Path,
    section: dict[str, object] | None = None,
    to_repo: bool = False,
    allow_pack: bool = False,
    whole_preset: bool = False,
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
        whole_preset: The value is a table of a preset, or in one. Another layer can complete a
            provider or an MCP server in it, so one refused as a whole is judged by its leaves.

    Returns:
        An error at the key, under it, or at a parent of it; None when the value is
        acceptable or the only complaint is a missing child, which means the written
        container is partial and the merged validation still catches a genuine absence.
    """
    parts = io.split_key(key)
    key = io.render_key(parts)
    check = functools.partial(
        written_value_error, repo_root=repo_root, to_repo=to_repo, allow_pack=allow_pack
    )
    if parts[0] == "presets":
        return _preset_error(parts, value, functools.partial(check, section=section))
    if parts[0] == "providers" and len(parts) == 3:
        return provider_key_refusal(key) or provider_field_error(key, parts[2], value)
    nested = _nested(parts, value, section)
    try:
        config_model.Config.model_validate(nested, context=validation.PART)
    except pydantic.ValidationError as exc:
        for err in exc.errors():
            if whole_preset and (entry := _partial_entry(err, nested)):
                message = _keys_error(*entry, check)
            else:
                message = error_about(
                    err, key, value, repo_root, to_repo=to_repo, allow_pack=allow_pack
                )
            if message is not None:
                return message
    except validation.ConfigError as exc:
        return str(exc)
    return None


def error_about(
    err: pydantic_core.ErrorDetails,
    key: str,
    value: object,
    repo_root: pathlib.Path,
    *,
    to_repo: bool,
    allow_pack: bool,
) -> str | None:
    """Render one validation error as a message about the key, or the key in a table written to it.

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
        return f"{key}: {errors.issue_words(err)}"
    if loc != key and not loc.startswith(key + "."):
        return None
    if err["type"] == "missing":
        # The written container is partial; the merged validation catches a genuine absence.
        return None
    for part in err["loc"][len(io.split_key(key)) :]:
        if not (validation.is_input_dict(value) and part in value):
            break  # a place in a list, or the branch of a union: no key
        key, value = io.render_key((*io.split_key(key), str(part))), value[part]
    if err["type"] in ("bool_parsing", "bool_type"):
        detail = f"expected true or false, got {value!r}"
    elif err["type"] in ("tuple_type", "list_type"):
        target = f"--repo {key}" if to_repo else key
        detail = f'expected a list: config set {target} \'["a", "b"]\', or config add {target} a'
    else:
        detail = errors.issue_words(err)
    return f"{key}: {detail}"


def _whole_presets_load(
    repo_root: pathlib.Path,
    key: str,
    value: object,
    candidate: layer_data.Candidate,
    *,
    allow_pack: bool,
) -> bool:
    """Return whether each preset that a written table holds, or is in, loads over the layers.

    A preset can lack the other key of a rule over two: another layer holds it.

    Args:
        repo_root: The repo.
        key: The dotted key written.
        value: The value written.
        candidate: The file with the edit applied.
        allow_pack: Allow config reads while replacing a workspace pack.

    Returns:
        Whether each preset loads once it is selected; False for a single key in a preset, for a
        value that is no table, or for a write to any other table.
    """
    parts = io.split_key(key)
    if parts[0] != "presets" or not json_shape.is_object(value):
        return False
    try:
        layers = layer_data.discover_layers(
            repo_root, (), allow_pack=allow_pack, candidate=candidate
        )
        # The file's presets again, on top: a higher file's body would hide a refused key.
        own = layer_data.Layer("flag", candidate.path, {"presets": candidate.data["presets"]})
        for name in parts[1:2] or value:
            layer.resolve_layers([*layers, own], preset=name)
    except validation.ConfigError:
        return False
    return True


def write_validated(
    repo_root: pathlib.Path,
    target: pathlib.Path,
    text: str,
    *,
    written: Sequence[tuple[str, object]] = (),
    to_repo: bool = False,
    allow_pack: bool = False,
    explicit_paths: tuple[pathlib.Path, ...] = (),
    before_write: Callable[[], None] | None = None,
) -> str | None:
    """Write an edit's text to a config file when the edit validates; a refusal writes nothing.

    A config that was already invalid takes the edit, or a stale value in an unedited layer
    would refuse every write; `agent6 config fix` removes it. The table an edit completes must
    load under the `--config` layers, which can hold a part of it. A `--config` file whose routes
    want several providers takes them one edit at a time. The caller holds `writing_config` from
    its read of the file.

    Args:
        repo_root: The repo.
        target: The file edited.
        text: The file's text with the edit applied.
        written: The `(key, value)` pairs the edit wrote, each validated against the section
            as the text holds it, so a value a higher layer masks in the merge is caught here.
        to_repo: The target is the repo layer, so a command in the error keeps `--repo`.
        allow_pack: Allow config reads while replacing a workspace pack.
        explicit_paths: The `--config FILE` layers the edited files must load under too.
        before_write: Called once the edit validates, before the file changes; what it raises
            leaves the file as it was.

    Returns:
        The error when the edit would break the config, else None.
    """
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        return f"{target}: invalid TOML: {exc}"
    candidate = layer_data.Candidate(target, doc)
    for wkey, wvalue in written:
        value_err = written_value_error(
            wkey,
            wvalue,
            repo_root=repo_root,
            section=section_leaves(doc, wkey),
            to_repo=to_repo,
            allow_pack=allow_pack,
        )
        # A section rule can fire over a sibling that was already wrong; the value alone
        # settles whose fault it is, and the merged check below keeps a pre-broken config.
        if (
            value_err is not None
            and written_value_error(wkey, wvalue, repo_root=repo_root, allow_pack=allow_pack)
            is not None
            and not _whole_presets_load(repo_root, wkey, wvalue, candidate, allow_pack=allow_pack)
        ):
            return for_target(value_err, to_repo=to_repo)
    files_load = True
    for explicit in dict.fromkeys(((), explicit_paths)):
        try:
            layer.load_effective(repo_root, explicit, allow_pack=allow_pack, candidate=candidate)
        except validation.ConfigError as exc:
            completes = bool(explicit) and files_load and names_written_table(exc, written)
            # A config broken before this edit is not this edit's to refuse.
            broken = bool(explicit) and wants_another_provider(exc, written)
            broken |= merged_config_error(repo_root, explicit, allow_pack=allow_pack) is not None
            if completes or not broken:
                error = str(exc) + whole_table_hint(exc, written, to_repo=to_repo)
                return for_target(error, to_repo=to_repo)
            files_load = False
    if before_write is not None:
        before_write()
    portable.atomic_write(target, text)
    return None


def wants_another_provider(
    exc: validation.ConfigError, written: Sequence[tuple[str, object]]
) -> bool:
    """Return whether a config that loaded fails only for routes whose provider it never held.

    With no provider at all a load checks no route, so the first provider an edit adds uncovers
    each route to another one.

    Args:
        exc: The load error with the edit.
        written: The `(key, value)` pairs the edit wrote.

    Returns:
        True when the edit wrote provider entries alone and every error is at a route.
    """
    cause = exc.__cause__
    if not isinstance(cause, pydantic.ValidationError) or not written:
        return False
    if any(io.split_key(key)[0] != "providers" for key, _ in written):
        return False
    # A reviewer's route is refused at the root.
    return all(
        not (loc := issue["loc"]) or (loc[0] == "models" and loc[-1] == "model")
        for issue in cause.errors()
    )


def for_target(error: str, *, to_repo: bool) -> str:
    """Return a refused write's error, a validator's own command with `--repo` when it had it."""
    command = harness_config.SET_BOTH_THRESHOLDS
    aimed = command.replace("config set", "config set --repo") if to_repo else command
    return error.replace(command, aimed)


def names_written_table(exc: validation.ConfigError, written: Sequence[tuple[str, object]]) -> bool:
    """Return whether a load error is at or under a table the edit wrote a leaf of."""
    cause = exc.__cause__
    if not isinstance(cause, pydantic.ValidationError):
        return False
    tables = [io.split_key(key)[:-1] for key, _ in written]
    keys = [provider_config.file_key(issue["loc"]) for issue in cause.errors()]
    return any(key[: len(table)] == table for key in keys for table in tables)


def whole_table_hint(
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


def models_at(
    model: type[pydantic.BaseModel], part: str
) -> tuple[type[pydantic.BaseModel], ...] | None:
    """Return the models a field resolves to under a model.

    A name-keyed table (`providers`, `mcp.servers`) resolves through its value type; an
    optional section (`models.worker`, an added role) is a section, since written as a leaf
    it would collide with its own `[table]`.

    Args:
        model: The parent model.
        part: The field name.

    Returns:
        The member models, or None when the field is a leaf or unknown.
    """
    field = model_roles.schema_field(model, part)
    if field is None:
        return None
    annotation = field.annotation
    if get_origin(annotation) is dict:
        value = get_args(annotation)[1]
        # A map whose entries may be scalars (a header map) is one leaf, edited per entry.
        return model_members(value) if only_models(value) else None
    return model_members(annotation) or None


def only_models(annotation: object) -> bool:
    """Return whether every member an annotation can hold is a BaseModel."""
    if isinstance(annotation, type):
        return issubclass(annotation, pydantic.BaseModel)
    args = get_args(annotation)
    if get_origin(annotation) is Annotated:
        return only_models(args[0])
    return bool(args) and all(only_models(arg) for arg in args)


def model_members(annotation: object) -> tuple[type[pydantic.BaseModel], ...]:
    """Return every BaseModel in an annotation, unwrapping `Annotated` and unions.

    Args:
        annotation: The field annotation.

    Returns:
        The models, in declaration order.
    """
    if isinstance(annotation, type) and issubclass(annotation, pydantic.BaseModel):
        return (annotation,)
    args = get_args(annotation)
    return tuple(m for arg in args for m in model_members(arg))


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
        resolved = [m for model in models for m in (models_at(model, part) or ())]
        if not resolved:
            return False
        keyed = any(
            get_origin(model.model_fields[part].annotation) is dict
            for model in models
            if part in model.model_fields
        )
        models = tuple(resolved)
    return True
