# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Describe and edit named config entries and the ordered reviewer roster."""

from __future__ import annotations

import dataclasses
import pathlib
import shlex
from typing import Any, Literal, get_args, get_origin

import pydantic
import pydantic.fields

from agent6.config import (
    harness_config,
    io,
    layer,
    provider_config,
    validation,
    write,
    write_validation,
)
from agent6.config import model as config_model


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
    EntryTable(
        "providers",
        "provider",
        ("backend", "deployment", "base_url", "auth_style", "api_key_env", "token_command"),
    ),
    EntryTable(
        "mcp.servers",
        "MCP server",
        ("command", "url", "token_env", "oauth_client_id", "enabled", "approve"),
    ),
    EntryTable("skills.state", "skill", ("state",), leaf=True),
)


def is_argv(table: EntryTable, field: str) -> bool:
    """Return whether a form field is an argv, so its line is split with shell quoting."""
    return any(validation.is_argv_field(info) for info in entry_fields(table, field))


def entry_fields(table: EntryTable, field: str) -> tuple[pydantic.fields.FieldInfo, ...]:
    """Return a form field's schema across the entry's model members.

    Args:
        table: The entry table.
        field: The form field.

    Returns:
        The member fields, or the mapping field for a scalar entry such as a skill state.
    """
    models: tuple[type[pydantic.BaseModel], ...] = (config_model.Config,)
    for part in io.split_key(table.path):
        resolved = tuple(
            m for model in models for m in (write_validation.models_at(model, part) or ())
        )
        if not resolved:
            return tuple(model.model_fields[part] for model in models)
        models = resolved
    return tuple(model.model_fields[field] for model in models if field in model.model_fields)


def field_choices(annotation: Any) -> list[str]:
    """Return literal and boolean choices, including inside optional fields."""
    if annotation is bool:
        return ["true", "false"]
    if get_origin(annotation) is Literal:
        return [str(value) for value in get_args(annotation)]
    return [value for arg in get_args(annotation) for value in field_choices(arg)]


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
        for info in entry_fields(table, field):
            values.extend(field_choices(info.annotation))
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
    return next((info.description or "" for info in entry_fields(table, field)), "")


REVIEWER_FIELDS = ("focus", "model", "effort", "temperature")


def reviewer_choices() -> dict[str, list[str]]:
    """Return the reviewer form's fixed choices from the schema."""
    return {
        name: choices
        for name, field in harness_config.ReviewerConfig.model_fields.items()
        if (choices := field_choices(field.annotation))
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
    target = write._prepare_write_target(repo_root, to_repo=to_repo)
    with write.writing_config(target):
        eff = layer.load_effective(repo_root) if to_repo or preset else layer.load_global_only()
        roster = [entry.model_dump(exclude_none=True) for entry in eff.config.review.reviewers]
        roster.append(values)
        return write.set_config_value(
            repo_root,
            write.preset_key(preset, "review.reviewers"),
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
    key = write.preset_key(preset, "review.reviewers")
    target = write._prepare_write_target(repo_root, to_repo=to_repo)
    with write.writing_config(target) as held:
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
                write.selected_preset(shown) != preset
                or shown.sources.get("review.reviewers", "default") != expected.source
                or (
                    preset
                    and write.preset_remove_layer(repo_root, preset)
                    != ("repo" if to_repo else "global")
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
        return write.set_config_value(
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
        if is_argv(table, field):
            try:
                values[field] = shlex.split(value)
            except ValueError as exc:
                return f"{field}: {exc}"
        elif choices.get(field) == ["true", "false"] and value in ("true", "false"):
            values[field] = value == "true"
        else:
            values[field] = value
    if table.leaf:
        return write.set_config_leaves(
            repo_root,
            write.preset_key(preset, table.path),
            {name: values.get(table.fields[0])},
            to_repo=to_repo,
        )
    key = write.preset_key(preset, io.render_key((*io.split_key(table.path), name)))
    return write.set_config_leaves(repo_root, key, values, to_repo=to_repo)


def remove_entry(
    repo_root: pathlib.Path,
    table: EntryTable,
    name: str,
    *,
    to_repo: bool = False,
    preset: str = "",
) -> write.UnsetResult:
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
        return write.UnsetResult(removed=False, error=refusal)
    key = write.preset_key(preset, io.render_key((*io.split_key(table.path), name)))
    unset = write.unset_config_value if table.leaf else write.unset_config_table
    return unset(repo_root, key, to_repo=to_repo)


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
