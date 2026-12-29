# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The `agent6 config` subcommands: show, fill, fix, path, presets, get, set, unset, add, remove."""

from __future__ import annotations

import math
import pathlib
import sys
import tempfile
import tomllib

from agent6 import errors, json_shape, paths, portable
from agent6.app import confine
from agent6.app.machine import state_configs
from agent6.config import (
    io,
    layer,
    layer_data,
    layer_presets,
    notices,
    validation,
    write,
    write_validation,
)
from agent6.config import model as config_model
from agent6.machine import schema as machine_schema
from agent6.machine import semantics
from agent6.sandbox import detect
from agent6.ui.cli import common
from agent6.viewmodel import config_view


def _require_machine_file(machine: pathlib.Path | None) -> None:
    """Refuse a missing machine file instead of treating it as empty.

    Args:
        machine: The `--machine-file` path, None when none is named.

    Raises:
        OperatorError: The file does not exist.
    """
    if machine is not None and not machine.is_file():
        raise errors.OperatorError(
            f'no such machine file: {machine}; create one with `agent6 machine create "TASK"`'
        )


def _read_machine_overlay(machine: pathlib.Path | None) -> dict[str, object] | None:
    """Read a machine file's `[config]` overlay.

    Args:
        machine: The `--machine-file` path.

    Returns:
        The overlay; None when no file is named.

    Raises:
        OperatorError: The file is missing or sets an operator-only key.
    """
    if machine is None:
        return None
    _require_machine_file(machine)
    overlay = io.read_toml_file(machine).get("config", {})
    if not json_shape.is_object(overlay):
        return {}
    if problem := machine_schema.protected_overlay_error(overlay):
        raise errors.OperatorError(problem)
    return overlay


def _effective_with_overlay(
    config_paths: tuple[pathlib.Path, ...], machine: pathlib.Path | None
) -> layer_data.EffectiveConfig:
    """Return the effective config, with a machine file's `[config]` overlay on top when named."""
    overlay = _read_machine_overlay(machine)
    if overlay is None:
        return layer.load_effective(pathlib.Path.cwd(), config_paths)
    return layer.load_effective_with_overlay(
        pathlib.Path.cwd(), overlay, explicit_paths=config_paths
    )


def _cmd_config_show(
    config_paths: tuple[pathlib.Path, ...],
    *,
    as_json: bool,
    keys: list[str] | None = None,
    descriptions: bool = False,
    machine: pathlib.Path | None = None,
) -> int:
    """Print the effective config, every leaf with its origin, or the asked-for keys in full.

    Args:
        config_paths: The invocation's `--config`.
        as_json: Print JSON.
        keys: Leaves or section prefixes to show untruncated, with their descriptions.
        descriptions: Print each leaf's description.
        machine: A machine file whose `[config]` overlay goes on top.

    Returns:
        The exit code.
    """
    eff = _effective_with_overlay(config_paths, machine)
    resolved = confine.resolved_config_values(eff.config, pathlib.Path.cwd())
    if keys:
        # An asked-for key is the one place a description can never bury the values.
        try:
            detail = config_view.render_key_detail(
                eff, keys, resolved=resolved, color=sys.stdout.isatty(), as_json=as_json
            )
        except KeyError as exc:
            common.error(_config_key_error(str(exc.args[0]), eff))
            return 2
        print(detail, end="")
        return 0
    text = config_view.render_show(
        eff,
        as_json=as_json,
        resolved=resolved,
        color=sys.stdout.isatty(),
        descriptions=descriptions,
    )
    print(text, end="")
    return 0


def _cmd_config_path() -> int:
    """Print every file and directory agent6 reads or writes, resolved.

    Returns:
        0.
    """
    user = paths.effective_user()
    rows: list[tuple[str, pathlib.Path, bool]] = [
        ("global config", paths.global_config_path(user), True),
        ("repo config", paths.repo_config_path(pathlib.Path.cwd()), True),
        ("secrets", paths.secrets_path(user), True),
        ("config dir", paths.global_config_path(user).parent, False),
        ("state (all repos)", paths.state_base(user), False),
        ("state (this repo)", paths.state_dir(pathlib.Path.cwd()), False),
        ("skills", paths.data_dir(user) / "skills", False),
        ("cache", paths.cache_dir(user), False),
    ]
    width = max(len(label) for label, _p, _f in rows)
    for label, p, is_file in rows:
        present = p.is_file() if is_file else p.is_dir()
        print(f"{label:<{width}}: {p}{'' if present else '  (not present)'}")
    return 0


def _cmd_config_presets(config_paths: tuple[pathlib.Path, ...] = ()) -> int:
    """Print every known preset with the overrides it applies, the selected one marked.

    Args:
        config_paths: The invocation's `--config`.

    Returns:
        The exit code.
    """
    cat = layer_presets.preset_catalog(pathlib.Path.cwd(), config_paths)
    if cat.selected != "none":
        print(f"agent6.preset = {cat.selected}  [{cat.source}]")
    else:
        print(f"agent6.preset = none  [{cat.source}] (no preset selected)")
    for info in cat.presets:
        tag = "built-in" if info.origin == "built-in" else f"user, {info.origin} config"
        if info.replaces_builtin:
            tag += ", replaces the built-in"
        sel = "  (selected)" if info.name == cat.selected else ""
        print(f"\n{info.name}  [{tag}]{sel}")
        leaves = layer_data.flatten_leaves(info.overrides)
        if not leaves:
            print("  (plain defaults, no overrides)")
        for key, val in leaves.items():
            # A preset is validated once selected, so it can hold a table that is no setting.
            print(f"  {key} = {config_view.format_leaf(key, val, mask_unknown=True)}")
    return 0


def _open_target(target: pathlib.Path) -> None:
    """Create the config dir and hand it back to the real operator before any write under sudo."""
    paths.mkdir_for_real_user(target.parent)


def _cmd_config_fill(*, force: bool) -> int:
    """Write the defaults plus the global layer into the global config file.

    Never the repo layer and never a preset's effects.

    Args:
        force: Overwrite an existing file.

    Returns:
        The exit code.
    """
    target = write.resolved_write_path(paths.global_config_path())
    _open_target(target)
    # Read and publish under the lock: a read before it would lose a concurrent `config set`.
    with write.writing_config(target):
        text = layer.filled_global(pathlib.Path.cwd())
        if target.is_file() and not force:
            common.error(f"{target} already exists. Re-run with --force to overwrite.")
            return 2
        portable.atomic_write(target, text)
    print(f"Wrote fully-resolved config to {target}")
    return 0


def _config_write_target(*, repo: bool, machine: pathlib.Path | None) -> tuple[pathlib.Path, str]:
    """Return the file and the dotted-key prefix a config write targets.

    Args:
        repo: Write the in-repo config.
        machine: Write this machine file's `[config]` overlay, under the `config.` prefix.

    Returns:
        The file and the prefix.

    Raises:
        OperatorError: Both targets were named, or the machine file is missing or sets an
            operator-only key.
    """
    if machine is not None:
        if repo:
            raise errors.OperatorError("use either --repo or --machine-file, not both")
        _read_machine_overlay(machine)
        return write.resolved_write_path(machine), "config."
    if repo:
        return write.resolved_write_path(paths.repo_config_path(pathlib.Path.cwd())), ""
    return write.resolved_write_path(paths.global_config_path()), ""


def _reject_machine_protected(key: str, machine: pathlib.Path | None) -> str | None:
    """Return the error for an operator-only key in a machine overlay, by the loader's own rule."""
    if machine is None:
        return None
    return machine_schema.protected_overlay_key_error(io.render_key(io.split_key(key)))


def _check_machine(text: str) -> None:
    """Load the text as a machine spec.

    Args:
        text: The machine file's text.

    Raises:
        MachineError: The spec is incomplete or invalid.
    """
    with tempfile.NamedTemporaryFile("w", suffix=".asm.toml", delete=True, encoding="utf-8") as tf:
        tf.write(text)
        tf.flush()
        semantics.load_machine(pathlib.Path(tf.name))


def _machine_is_valid(text: str) -> bool:
    """Return whether the text parses as a complete, valid machine spec."""
    try:
        _check_machine(text)
    except machine_schema.MachineError:
        return False
    return True


def _leaf_problems(text: str) -> str:
    """Return a config validation error's `leaf: message` lines, the shape every writer prints."""
    leaves = [ln.strip()[2:] for ln in text.splitlines() if ln.strip().startswith("- ")]
    return "\n".join(leaves) if leaves else text


def _overlay_problems(
    overlay: dict[str, object], config_paths: tuple[pathlib.Path, ...]
) -> dict[str, str]:
    """Return the problem `machine check` reports per sandbox key of a machine's `[config]`.

    Args:
        overlay: The `[config]` table.
        config_paths: The invocation's `--config`, part of the operator's ceiling.

    Returns:
        The problem per key the overlay widens; empty when this host cannot provide an
        explicit `sandbox.isolation` level, which `machine check` reports.

    Raises:
        ConfigError: A layer does not load.
    """
    cwd, env = pathlib.Path.cwd(), detect.probed_environment()
    operator = layer.load_effective(cwd, config_paths).config
    machine = layer.load_effective_with_overlay(cwd, overlay, explicit_paths=config_paths).config
    try:
        return state_configs.config_widening(
            operator,
            detect.resolve_isolation(operator.sandbox.isolation, env),
            machine,
            detect.resolve_isolation(machine.sandbox.isolation, env),
        )
    except detect.IsolationUnavailableError:
        return {}


def _added_widening(
    prior_text: str, overlay: dict[str, object], config_paths: tuple[pathlib.Path, ...]
) -> str | None:
    """Return the sandbox and budget refusals added by a machine config edit.

    Compared before and after the edit, so no spelling of the key slips past, and a widening
    the file already held is left for `machine check`.

    Args:
        prior_text: The file before the edit.
        overlay: The `[config]` table as the edit leaves it.
        config_paths: The invocation's `--config`, part of the operator's ceiling.

    Returns:
        The refusals, one per line; None when the edit added no widening.

    Raises:
        ConfigError: A layer does not load.
    """
    after = _overlay_problems(overlay, config_paths)
    if not after:
        return None
    try:
        prior = tomllib.loads(prior_text).get("config", {})
        before: dict[str, str] = _overlay_problems(
            prior if json_shape.is_object(prior) else {}, config_paths
        )
    except (tomllib.TOMLDecodeError, validation.ConfigError):
        before = {}
    added = [
        f"the machine's [config] sets {problem}"
        for leaf, problem in after.items()
        if before.get(leaf) != problem
    ]
    return "\n".join(added) or None


def _write_machine(
    target: pathlib.Path,
    prior_text: str,
    text: str,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> str | None:
    """Write an overlay edit's text to a machine file when it validates; a refusal writes nothing.

    Refuses only an edit that makes a valid machine invalid, or adds a `sandbox` value wider
    than the operator's config; a machine already invalid is left for the author to finish.

    Args:
        target: The machine file.
        prior_text: The file before the edit.
        text: The file's text with the edit applied.
        config_paths: The invocation's `--config`, part of the operator's ceiling.

    Returns:
        The error to print, or None.
    """
    try:
        data = tomllib.loads(text)
        overlay = data.get("config", {})
        overlay = overlay if json_shape.is_object(overlay) else {}
        layer.load_effective_with_overlay(pathlib.Path.cwd(), overlay, explicit_paths=config_paths)
        if "states" in data and _machine_is_valid(prior_text):
            _check_machine(text)
        err = _added_widening(prior_text, overlay, config_paths)
    except tomllib.TOMLDecodeError as exc:
        err = f"{target}: invalid TOML: {exc}"
    except validation.ConfigError as exc:
        err = _leaf_problems(str(exc))
    except machine_schema.MachineError as exc:
        err = "; ".join(exc.problems)
    if err is None:
        portable.atomic_write(target, text)
    return err


def _warn_if_still_broken() -> None:
    """Warn when the config still fails to load after a kept write, naming the layer."""
    if (after := write_validation.merged_config_error(pathlib.Path.cwd())) is not None:
        common.warn(
            "the config is still invalid because of a value this edit did not"
            f" write; fix that one on its own:\n{after}"
        )


def _cmd_config_get(
    config_paths: tuple[pathlib.Path, ...], key: str, *, machine: pathlib.Path | None
) -> int:
    """Print effective leaf values and their layers, expanding a mapping into entries.

    Args:
        config_paths: The invocation's `--config`.
        key: The dotted leaf.
        machine: A machine file whose overlay goes on top.

    Returns:
        The exit code.
    """
    key = io.render_key(io.split_key(key))
    eff = _effective_with_overlay(config_paths, machine)
    schema = config_view.field_schema(type(eff.config), io.split_key(key))
    keys = [key]
    if (
        schema is not None
        and schema.py_type == "table"
        and not write_validation.names_a_section(key)
    ):
        keys = [leaf for leaf in layer.leaf_keys(eff) if leaf.startswith(key + ".")] or keys
    for leaf in keys:
        shown = _value_and_origin(eff, leaf)
        if shown is None:
            common.error(_config_key_error(key, eff))
            return 2
        print(f"{leaf} = {shown}")
    return 0


def _value_and_origin(eff: layer_data.EffectiveConfig, leaf: str) -> str | None:
    """Return a leaf's value and the layer that set it, as `config get` prints them.

    Args:
        eff: The effective config.
        leaf: The dotted leaf.

    Returns:
        The value, then its layer in brackets (`"auto"  [default]`); None for no leaf.
    """
    found = layer.effective_leaf(eff, leaf)
    if found is None:
        return None
    value, source = found
    origin = layer_data.source_text(leaf, layer_data.source_key(eff.config, leaf), source)
    return f"{config_view.format_leaf(leaf, value)}  [{origin}]"


def _cmd_config_set(
    key: str,
    value: str,
    *,
    repo: bool,
    machine: pathlib.Path | None,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> int:
    """Set a leaf or table in the target file.

    Args:
        key: The dotted leaf or table.
        value: The value as typed.
        repo: Write the repo config.
        machine: Write this machine file's overlay.
        config_paths: The invocation's `--config`, for the shadow note.

    Returns:
        The exit code.
    """
    key = io.render_key(io.split_key(key))
    if err := _reject_machine_protected(key, machine):
        common.error(f"{err}")
        return 2
    target, prefix = _config_write_target(repo=repo, machine=machine)
    parsed = io.parse_cli_value(value)
    if machine is None:
        err = write.set_config_value(pathlib.Path.cwd(), key, value, to_repo=repo)
    else:
        with write.writing_config(target):
            prior = write.editable_text(target)
            text = io.upsert_leaf_text(prior, prefix + key, parsed, path=target)
            err = _write_machine(target, prior, text, config_paths)
    if err:
        common.error(f"{err}")
        return 2
    if machine is None:
        _warn_if_still_broken()
    message = f"Set {key} = {io.format_toml_value(parsed)} in {target}"
    if machine is None:
        keys = (
            [io.render_key((*io.split_key(key), leaf)) for leaf in parsed]
            if json_shape.is_object(parsed) and write_validation.names_a_section(key)
            else [key]
        )
        message = notices.write_message(
            pathlib.Path.cwd(), keys, message, to_repo=repo, config_paths=config_paths
        )
    print(message)
    return 0


def _config_key_error(key: str, eff: layer_data.EffectiveConfig) -> str:
    """Return the error for a key that is a table or unknown, with its did-you-mean."""
    if any(candidate.startswith(key + ".") for candidate in layer.leaf_keys(eff)):
        return f"{key!r} is a table, not a key; its keys: `agent6 config show {key}`."
    return write_validation.unknown_key_error(key, pathlib.Path.cwd(), eff=eff)


def _not_a_leaf(
    key: str, config_paths: tuple[pathlib.Path, ...], machine: pathlib.Path | None
) -> str:
    """Return why the key cannot be unset; an MCP server table names the verb that removes it."""
    try:
        eff = _effective_with_overlay(config_paths, machine)
    except validation.ConfigError:
        return f"{key!r} is not a config key (see `agent6 config show`)."
    parts = io.split_key(key)
    name = parts[-1]
    if parts[:-1] == ["mcp", "servers"] and name in eff.config.mcp.servers:
        return f"{key!r} is an MCP server entry; remove it with `agent6 mcp remove {name}`."
    return _config_key_error(key, eff)


def _cmd_config_unset(
    key: str,
    *,
    repo: bool,
    machine: pathlib.Path | None,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> int:
    """Remove a leaf, so it reverts to the next layer or the built-in default.

    Args:
        key: The dotted leaf.
        repo: Edit the in-repo config.
        machine: Edit this machine file's overlay.
        config_paths: The invocation's `--config`.

    Returns:
        The exit code.
    """
    key = io.render_key(io.split_key(key))
    if err := _reject_machine_protected(key, machine):
        common.error(f"{err}")
        return 2
    # An unset repairs a config that no longer loads, so a failing validation must not block it.
    holder = ""
    try:
        eff = _effective_with_overlay(config_paths, machine)
        schema = config_view.field_schema(type(eff.config), io.split_key(key))
        found = layer.effective_leaf(eff, key)
        known_leaf = found is not None or (
            schema is not None
            and schema.py_type == "table"
            and not write_validation.names_a_section(key)
        )
        held = layer_data.source_key(eff.config, key)
        if found is not None and held != key and found[1] != "default":
            holder = layer_data.source_text(key, held, found[1])
    except validation.ConfigError:
        known_leaf = True
    if not known_leaf:
        common.error(f"{_not_a_leaf(key, config_paths, machine)}")
        return 2
    target, prefix = _config_write_target(repo=repo, machine=machine)
    if not target.is_file():
        common.error(f"{target} does not exist; nothing to unset.")
        return 2
    if machine is None:
        res = write.unset_config_value(pathlib.Path.cwd(), key, to_repo=repo)
        removed, err = res.removed, res.error
    else:
        with write.writing_config(target):
            prior = write.editable_text(target)
            text = io.remove_leaf_text(prior, prefix + key, path=target)
            removed = text is not None
            err = _write_machine(target, prior, text) if text is not None else None
    if err:
        common.error(f"unsetting {key} would leave an invalid config:\n{err}")
        return 2
    if not removed:
        where = f"its value comes from {holder}" if holder else "nothing to unset"
        print(f"{key} is not set in {target}; {where}.")
        return 0
    if machine is None:
        _warn_if_still_broken()
    message = f"Unset {key} in {target}"
    if machine is None:
        message = notices.write_message(
            pathlib.Path.cwd(), [key], message, to_repo=repo, config_paths=config_paths
        )
    print(message)
    return 0


def _config_list_edit(
    key: str,
    value: str,
    *,
    repo: bool,
    machine: pathlib.Path | None,
    add: bool,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> int:
    """Add to or remove from a list leaf in the target file.

    Args:
        key: The dotted leaf.
        value: The entry.
        repo: Edit the in-repo config.
        machine: Edit this machine file's overlay.
        add: Add the entry; False removes it.
        config_paths: The invocation's `--config`, part of the ceiling on a machine overlay.

    Returns:
        The exit code.
    """
    key = io.render_key(io.split_key(key))
    if err := _reject_machine_protected(key, machine):
        common.error(f"{err}")
        return 2
    target, prefix = _config_write_target(repo=repo, machine=machine)
    _open_target(target)
    # The lock spans from the read: two concurrent adds would otherwise drop one element.
    with write.writing_config(target):
        current = io.read_toml_leaf(io.read_toml_file(target), prefix + key)
        if current is None:
            # A new override starts from the value it overrides, not [].
            try:
                base = (
                    layer.load_effective(pathlib.Path.cwd(), ())
                    if repo or machine is not None
                    else layer.load_global_only()
                )
                inherited = layer.effective_leaf(base, key)
            except validation.ConfigError:
                inherited = None
            current = inherited[0] if inherited is not None else None
        if current is None or current == "auto":
            # No list is written yet: the first element starts one if the setting's type is a list.
            parts = io.split_key(key)
            setting = parts[2:] if parts[0] == "presets" else parts
            schema = config_view.field_schema(config_model.Config, setting) if setting else None
            if schema is None or schema.py_type == "list":  # the write refuses an unknown key
                current = ()
        if not json_shape.is_sequence(current):
            common.error(f"{key} is not a list field in {target}.")
            return 2
        parsed = io.parse_cli_value(value)
        items = list(current)
        if (parsed in items) == add:
            print(f"{io.format_toml_value(parsed)} {'already' if add else 'not'} in {key}.")
            return 0
        items = [*items, parsed] if add else [x for x in items if x != parsed]
        prior = write.editable_text(target)
        text = io.upsert_leaf_text(prior, prefix + key, items, path=target)
        if machine is None:
            err = write_validation.write_validated(
                pathlib.Path.cwd(), target, text, written=[(key, items)], to_repo=repo
            )
        else:
            err = _write_machine(target, prior, text, config_paths)
        if err:
            common.error(f"{value!r} is not valid for {key}:\n{err}")
            return 2
    if machine is None:
        _warn_if_still_broken()
    verb, prep = ("Added", "to") if add else ("Removed", "from")
    print(f"{verb} {io.format_toml_value(parsed)} {prep} {key} in {target}")
    return 0


def _entry_is_stale(entry: layer.InvalidEntry) -> bool:
    """Return whether the entry's key no longer holds the value the unlocked diagnosis read."""
    try:
        data = io.read_toml_file(entry.path)
    except validation.ConfigError:
        return True  # unreadable now: left to the loud paths
    # nan != nan, so a still-present nan would read as replaced on every pass and never be removed.
    return not _equal_tolerating_nan(io.read_toml_leaf(data, entry.file_key), entry.value)


def _equal_tolerating_nan(a: object, b: object) -> bool:
    """Return structural equality with NaN equal to NaN, recursing through dicts and lists."""
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    if json_shape.is_object(a) and json_shape.is_object(b):
        return a.keys() == b.keys() and all(_equal_tolerating_nan(a[k], b[k]) for k in a)
    if json_shape.is_array(a) and json_shape.is_array(b):
        return len(a) == len(b) and all(
            _equal_tolerating_nan(x, y) for x, y in zip(a, b, strict=True)
        )
    return a == b


def _print_removed(removed: list[layer.InvalidEntry], machine: pathlib.Path | None) -> None:
    """Print each dropped entry and where it lived, then the value a known key returns to.

    Args:
        removed: The dropped entries.
        machine: The machine file whose overlay was fixed, or None.
    """
    if not removed:
        return
    try:
        eff = _effective_with_overlay((), machine)
    except validation.ConfigError:
        eff = None  # Still invalid: no value is in force to name.
    for entry in removed:
        if entry.is_table:
            print(f"Removed [{entry.leaf}] (whole table)  [{entry.layer}: {entry.path}]")
            continue
        shown = config_view.format_leaf(entry.leaf, entry.value)
        now = _value_and_origin(eff, entry.leaf) if eff is not None else None
        print(
            f"Removed {entry.leaf} = {shown}  [{entry.layer}: {entry.path}]"
            + (f"; now {now}" if now else "")
        )


def _report_by_hand(diag: layer.ConfigDiagnosis) -> None:
    """Print the errors `config fix` leaves for the operator to edit."""
    if diag.held:
        notes: list[str] = []
        for e in diag.held:
            notes.append(f"  - {e.leaf}: {e.message}  [{e.layer}: {e.path}]")
            if unset := layer_data.provider_unset_hint(e.file_key, e.layer):
                notes.append(f"    fix: {unset}")
        common.error(
            "config still invalid (a provider entry names a credential and where to send it,"
            " so config fix drops nothing from it); edit the entry by hand:\n" + "\n".join(notes)
        )
    if diag.blocked:
        common.error(
            f"config still invalid (not an auto-removable entry); fix it by hand:\n{diag.blocked}"
        )


def _cmd_config_fix(*, machine: pathlib.Path | None) -> int:
    """Drop every invalid entry from the config, printing what it was and where it lived.

    Removing one entry can reveal another it shadowed, so the diagnosis repeats until
    the config is clean or nothing droppable remains. An entry the line surgery
    cannot reach is reported, never counted as removed.

    Args:
        machine: Fix this machine file's overlay instead.

    Returns:
        The exit code.
    """
    repo_root = pathlib.Path.cwd()
    _read_machine_overlay(machine)
    removed: list[layer.InvalidEntry] = []
    stuck: list[layer.InvalidEntry] = []
    diag = layer.find_invalid_entries(repo_root, machine=machine)
    while diag.removable:
        progressed = False
        for entry in diag.removable:
            # The surgery publishes by rename, so it edits the file a link resolves to.
            target = write.resolved_write_path(entry.path)
            # Diagnosis ran unlocked, so a concurrent writer may have fixed this key since.
            with portable.locked_file(target):
                if _entry_is_stale(entry):
                    continue
                try:
                    result = write.unset_config_value(repo_root, entry.file_key, target=target)
                    if result.error:
                        common.error(result.error)
                        return 2
                    ok = result.removed
                except validation.ConfigError:
                    # A leaf inside an inline table or dotted key: the surgery cannot carve it out.
                    ok = False
            if not ok:
                stuck.append(entry)
                continue
            progressed = True
            removed.append(entry)
        if not progressed:
            # Nothing this pass could delete; re-diagnosing the same set would loop forever.
            break
        stuck = []
        diag = layer.find_invalid_entries(repo_root, machine=machine)
    _print_removed(removed, machine)
    if diag.held or diag.blocked:
        _report_by_hand(diag)
        return 2
    if stuck:
        names = "\n".join(
            f"  {e.leaf} = {config_view.format_leaf(e.leaf, e.value)}  [{e.layer}: {e.path}]"
            for e in stuck
        )
        common.error(
            "config still invalid (flagged entries could not be auto-removed);"
            f" fix by hand:\n{names}"
        )
        return 2
    # Measured before claimed: a no-progress break lands here with the config still refused.
    final = layer.find_invalid_entries(repo_root, machine=machine)
    if final.removable or final.held or final.blocked:
        common.error(
            "config still invalid (flagged entries changed under the lock"
            " this pass); re-run `agent6 config fix` or fix by hand."
        )
        return 2
    if not removed:
        print("Config is valid; nothing to fix.")
        return 0
    n = len(removed)
    print(f"Fixed the config: dropped {n} invalid entr{'y' if n == 1 else 'ies'}.")
    return 0
