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
import pathlib
from collections.abc import Callable, Generator

from agent6 import errors as agent6_errors
from agent6 import json_shape, paths, portable
from agent6.config import io, layer_data, layer_presets, validation, write_validation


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
    if refusal := write_validation.set_key_refusal(dotted_key, parsed):
        return refusal
    target = _prepare_write_target(repo_root, to_repo=to_repo)
    with writing_config(target):
        text = _seed_builtin_preset(repo_root, editable_text(target), dotted_key, path=target)
        if json_shape.is_object(parsed) and write_validation.names_a_section(dotted_key):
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
        return write_validation.write_validated(
            repo_root, target, text, written=written, to_repo=to_repo
        )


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
    explicit_paths: tuple[pathlib.Path, ...] = (),
    before_write: Callable[[], None] | None = None,
) -> str | None:
    """Edit one `[table]` under the config lock and validate each leaf the edit writes.

    Args:
        repo_root: The repo.
        table: The table name.
        fields: The leaves; a None value is omitted.
        to_repo: The repo layer instead of the global one.
        whole: Replace the table's block; False upserts each leaf beside its siblings.
        explicit_paths: The `--config FILE` layers the edited files must load under too.
        before_write: Called once the edit validates, before the file changes.

    Returns:
        The error when the edit would leave an invalid config, else None.
    """
    if refusal := write_validation.set_key_refusal(table, fields):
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
        return write_validation.write_validated(
            repo_root,
            target,
            text,
            written=written,
            to_repo=to_repo,
            explicit_paths=explicit_paths,
            before_write=before_write,
        )


def preset_remove_layer(repo_root: pathlib.Path, preset: str) -> str:
    """Return the removal layer for a selected preset.

    Args:
        repo_root: The repository.
        preset: The selected preset's name.

    Returns:
        `repo` if the repo defines the preset table, otherwise `global`.
    """
    tables = io.read_toml_file(paths.repo_config_path(repo_root)).get("presets")
    return "repo" if json_shape.is_object(tables) and preset in tables else "global"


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
        if json_shape.is_object(tables) and name in tables:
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


def set_config_leaves(
    repo_root: pathlib.Path,
    table: str,
    fields: dict[str, io.ConfigLeafValue],
    *,
    to_repo: bool = False,
    explicit_paths: tuple[pathlib.Path, ...] = (),
    before_write: Callable[[], None] | None = None,
) -> str | None:
    """Upsert individual `[table]` leaves, preserving sibling keys and comments.

    The update counterpart of `set_config_table`; one validation and one write cover every leaf.

    Args:
        repo_root: The repo.
        table: The table name.
        fields: The leaves; a None value is omitted.
        to_repo: The repo layer instead of the global one.
        explicit_paths: The `--config FILE` layers the edited files must load under too.
        before_write: Called once the edit validates, before the file changes; what it raises
            leaves the file as it was.

    Returns:
        The error when the edit would leave an invalid config, else None.

    Raises:
        ConfigError: The target does not parse, or the surgery refuses a leaf.
        OperatorError: The target cannot be written.
    """
    return _write_fields(
        repo_root,
        table,
        fields,
        to_repo=to_repo,
        whole=False,
        explicit_paths=explicit_paths,
        before_write=before_write,
    )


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
    before_write: Callable[[], None] | None = None,
) -> UnsetResult:
    """Remove a whole `[table]` with its subtables.

    For a name-keyed entry that is only valid whole: dropping one key of a
    `[mcp.servers.<name>]` leaves an invalid config, so the entry goes as a unit.

    Args:
        repo_root: The repo.
        table: The table name.
        to_repo: The repo layer instead of the global one.
        target: An exact file to repair, including a machine overlay; None uses the layer.
        before_write: Called once the removal is sure to be accepted, before the file changes;
            what it raises leaves the file as it was.

    Returns:
        Whether the table was present, and the error if removing it would break the config.

    Raises:
        ConfigError: The target does not parse.
        OperatorError: The target cannot be written.
    """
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
        return UnsetResult(
            removed=True,
            error=write_validation.write_validated(
                repo_root, target, text, to_repo=to_repo, before_write=before_write
            ),
        )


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
        return UnsetResult(
            removed=True,
            error=write_validation.write_validated(repo_root, target, text, to_repo=to_repo),
        )
