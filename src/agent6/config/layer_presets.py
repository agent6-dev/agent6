# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Resolve config presets and list their names, bodies and origins."""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
from collections.abc import Iterable
from typing import Literal

from agent6 import json_shape, kinds
from agent6.config import layer_data, validation
from agent6.config import model as config_model

# The generated config table prints each note.
BUILTIN_PRESET_NOTES: dict[str, str] = {
    "no_review": "turns off automatic review",
    "review": "three reviewers that can block the finish",
    "deep_review": "five reviewers that can block the finish",
}


BUILTIN_PRESETS: dict[str, dict[str, object]] = {
    "no_review": {
        "review": {"when": "never"},
    },
    "review": {
        "review": {
            "when": "finish",
            # The reviewers share one model, so a model quorum above one is unreachable.
            "block_on": "any",
            "reviewers": [{"focus": "security"}, {"focus": "correctness"}, {"focus": "tests"}],
            "concurrency": 3,
        },
    },
    "deep_review": {
        "review": {
            "when": "finish",
            "block_on": "any",
            "reviewers": [
                {"focus": "security"},
                {"focus": "correctness"},
                {"focus": "tests"},
                {"focus": "edge-cases"},
                {"focus": "over-engineering"},
            ],
            "concurrency": 5,
        },
    },
}


def _preset_table(name: str, value: object) -> dict[str, object]:
    if not json_shape.is_object(value):
        raise validation.ConfigError(
            f"[presets.{name}] must be a table, got {type(value).__name__}"
        )
    return value


def resolve_preset(name: str, user_presets: dict[str, object]) -> dict[str, object]:
    """Return the overrides a preset applies.

    A user preset replaces a built-in of the same name wholesale.

    Args:
        name: The preset name; "none" selects nothing.
        user_presets: The `[presets.*]` tables, merged.

    Returns:
        The nested config dict; {} for "none".

    Raises:
        ConfigError: The name is unknown, or the user table is not a table or holds a
            selector.
    """
    config_model.preset_name(name)
    if name == "none":
        return {}
    if name in user_presets:
        prof = _preset_table(name, user_presets[name])
        if layer_data.own_selector(prof) is not None:
            raise validation.ConfigError(
                f"[presets.{name}] sets agent6.preset, and a preset cannot name another"
                f" preset; delete the key under [presets.{name}.agent6]."
            )
        return prof
    if name in BUILTIN_PRESETS:
        return BUILTIN_PRESETS[name]
    raise validation.ConfigError(
        f"unknown preset {name!r}. Known presets: {_known_names(user_presets)}."
    )


def _known_names(user_presets: dict[str, object]) -> str:
    """Return the names a refusal lists, sorted."""
    return ", ".join(sorted({"none", *BUILTIN_PRESETS, *user_presets}))


def preset_names(layers: Iterable[layer_data.Layer]) -> list[str]:
    """Return the preset names a chooser offers.

    Args:
        layers: The layers whose `[presets.*]` tables add to the built-ins.

    Returns:
        The names, sorted and de-duplicated.
    """
    names: set[str] = {"none", *BUILTIN_PRESETS}
    for layer in layers:
        prof = layer.data.get("presets")
        if json_shape.is_object(prof):
            names.update(prof.keys())
    return sorted(names)


def available_preset_names(
    repo_root: pathlib.Path, explicit_paths: tuple[pathlib.Path, ...] = ()
) -> list[str]:
    """Return the preset names over the repo's discovered layers.

    A config-read failure degrades to the built-ins alone, so a chooser never blocks on a
    bad config.

    Args:
        repo_root: The repo.
        explicit_paths: The `--config FILE` layers in command-line order.

    Returns:
        The names, sorted.
    """
    layers: list[layer_data.Layer] = []
    with contextlib.suppress(Exception):
        layers = layer_data.discover_layers(repo_root, explicit_paths)
    return preset_names(layers)


@dataclasses.dataclass(frozen=True, slots=True)
class PresetInfo:
    """One preset as `config presets` shows it.

    Attributes:
        name: The preset name.
        overrides: The nested config dict it applies; {} applies no overrides.
        origin: `built-in`, `global`, `repo` or `global+repo`.
        replaces_builtin: A user preset with a built-in's name replaces it whole.
    """

    name: str
    overrides: dict[str, object]
    origin: str
    replaces_builtin: bool


@dataclasses.dataclass(frozen=True, slots=True)
class PresetCatalog:
    """Everything `config presets` lists.

    Attributes:
        presets: The built-ins in definition order, then the user's, sorted.
        selected: The selected preset's name; "none" selects no preset.
        source: `repo`, `global` or `default`.
    """

    presets: tuple[PresetInfo, ...]
    selected: str
    source: str


def preset_catalog(
    repo_root: pathlib.Path, explicit_paths: tuple[pathlib.Path, ...] = ()
) -> PresetCatalog:
    """Build the `config presets` listing.

    A user table replaces a same-named built-in, so only the effective body is reported.
    An audit surface, so unlike `available_preset_names` a broken config raises.

    Args:
        repo_root: The repo.
        explicit_paths: The `--config FILE` layers in command-line order.

    Returns:
        The catalog.

    Raises:
        ConfigError: A layer is unreadable, a preset name is unknown or reserved, or a body
            is not a table.
    """
    layers = layer_data.discover_layers(repo_root, explicit_paths)
    _, user = strip_presets(layers)
    origins: dict[str, str] = {}
    for layer in layers:
        prof = layer.data.get("presets")
        if not json_shape.is_object(prof):
            continue
        for name, body in prof.items():
            _preset_table(name, body)
            origins[name] = f"{origins[name]}+{layer.name}" if name in origins else layer.name
    selected = select_preset(layers, "")
    resolve_preset(selected.name, user)
    builtins = tuple(
        PresetInfo(name, _preset_table(name, user[name]), origins[name], replaces_builtin=True)
        if name in user
        else PresetInfo(name, body, "built-in", replaces_builtin=False)
        for name, body in BUILTIN_PRESETS.items()
    )
    customs = tuple(
        PresetInfo(name, _preset_table(name, user[name]), origins[name], replaces_builtin=False)
        for name in sorted(user)
        if name not in BUILTIN_PRESETS
    )
    return PresetCatalog((*builtins, *customs), selected.name, selected.source)


def own_preset(layer: layer_data.Layer) -> str:
    """Return a layer's own `agent6.preset`, or "".

    Args:
        layer: The layer.

    Returns:
        The preset name the layer itself sets; "" when it sets none.

    Raises:
        ConfigError: The value is empty or not a string.
    """
    raw = layer_data.own_selector(layer.data)
    if raw is None:
        return ""
    if not isinstance(raw, str):
        shape = "a table" if validation.is_input_dict(raw) else f"a {type(raw).__name__}"
        target = "--repo " if layer.name == "repo" else ""
        raise validation.ConfigError(
            f"`agent6.preset` in the {layer.name} config must be a preset name"
            f' string (e.g. agent6.preset = "review"), got {shape};'
            f" set it with `agent6 config set {target}agent6.preset <name>`."
        )
    return config_model.preset_name(raw)


def select_preset(
    cleaned: list[layer_data.Layer], preset: str | kinds.RankedPreset
) -> kinds.RankedPreset:
    """Pick the selected preset, most specific source first, never stacking.

    Args:
        cleaned: The layers with their `[presets.*]` tables stripped.
        preset: The `--preset` flag, or the preset that a session's record holds; "" for the
            layers' own choice.

    Returns:
        The record's preset, else the flag's, else the repo layer's own `agent6.preset`, else the
        global layer's, else `none` from `default`.

    Raises:
        ConfigError: A layer's `agent6.preset` is not a string.
    """
    if isinstance(preset, kinds.RankedPreset):
        return preset
    if preset:
        return kinds.RankedPreset(preset, "flag")
    by_name = {layer.name: layer for layer in cleaned}
    sources: tuple[Literal["repo", "global"], ...] = ("repo", "global")
    for source in sources:
        layer = by_name.get(source)
        if layer is not None and (name := own_preset(layer)):
            return kinds.RankedPreset(name, source)
    return kinds.NO_PRESET


def insert_preset(
    cleaned: list[layer_data.Layer], preset: layer_data.Layer, source: kinds.PresetSource
) -> list[layer_data.Layer]:
    """Splice the preset layer in at the position its source dictates.

    Args:
        cleaned: The layers with their `[presets.*]` tables stripped.
        preset: The preset layer.
        source: `default` puts it below every layer, `global` right above that layer, `repo` and
            `flag` right above the repo layer; a layer that is absent keeps its place.

    Returns:
        The layers with the preset inserted.
    """
    below: dict[kinds.PresetSource, tuple[layer_data.LayerName, ...]] = {
        "default": (),
        "global": ("global",),
        "repo": ("global", "repo"),
        "flag": ("global", "repo"),
    }
    at = sum(layer.name in below[source] for layer in cleaned)
    return [*cleaned[:at], preset, *cleaned[at:]]


def strip_presets(
    layers: list[layer_data.Layer],
) -> tuple[list[layer_data.Layer], dict[str, object]]:
    """Strip the `[presets.*]` tables out of the layers and merge them.

    Presets are meta-config the Config schema forbids, so every path that validates a layer
    strips them first.

    Args:
        layers: The layers.

    Returns:
        The stripped layers, and the user presets merged low to high.

    Raises:
        ConfigError: A layer defines the reserved `[presets.none]` table.
    """
    cleaned: list[layer_data.Layer] = []
    user_presets: dict[str, object] = {}
    for layer in layers:
        data = dict(layer.data)
        prof = data.pop("presets", None)
        if json_shape.is_object(prof):
            if "none" in prof:
                raise validation.ConfigError(
                    '[presets.none] is refused: "none" is reserved for selecting no preset.'
                )
            user_presets = layer_data.deep_merge(user_presets, prof)
        cleaned.append(dataclasses.replace(layer, data=data))
    return cleaned, user_presets


def apply_preset(
    layers: list[layer_data.Layer], preset: str | kinds.RankedPreset
) -> tuple[list[layer_data.Layer], kinds.RankedPreset]:
    """Strip the `[presets]` tables and splice the selected preset in above its selector.

    The precedence, lowest first: default, global, a global-selected preset, repo, a
    repo-selected preset, a `--preset` preset, `--config FILE`, the machine overlay.

    Args:
        layers: The layers.
        preset: The `--preset` flag, or the preset that a session's record holds; "" for the
            layers' own choice.

    Returns:
        The layers ready to merge, whose `agent6.preset` names the applied preset; and that
        preset.

    Raises:
        RecordedChoiceError: No layer defines the record's preset.
        ConfigError: The selected preset is unknown, or a preset value is malformed.
    """
    cleaned, user_presets = strip_presets(layers)
    applied = select_preset(cleaned, preset)
    name = applied.name
    if isinstance(preset, kinds.RankedPreset) and name not in (
        {"none", *BUILTIN_PRESETS, *user_presets}
    ):
        why = (
            f'the session runs under the preset "{name}", and the config has no such preset'
            f" (presets: {_known_names(user_presets)})."
        )
        table = f"[presets.{name}] to the config."
        raise validation.RecordedChoiceError(
            f"{why} Pass --preset NAME (none for no preset), or add {table}",
            fork=f"{why} Add {table}",
        )
    overrides = resolve_preset(name, user_presets)
    if preset:
        cleaned.append(layer_data.Layer("flag", None, {"agent6": {"preset": name}}))
    if not overrides:
        return cleaned, applied
    fragments: list[layer_data.Layer] = []
    for lyr in layers:
        table = lyr.data.get("presets", {})
        definition = table.get(name) if json_shape.is_object(table) else None
        if json_shape.is_object(definition):
            fragments.append(layer_data.Layer(lyr.name, lyr.path, definition))
    _, origins = layer_data.merge_layers(fragments)
    by_source = {lyr.source: lyr for lyr in fragments}
    definitions = {leaf: by_source[origin] for leaf, origin in origins.items()}
    selected = layer_data.Layer("preset", None, overrides, definitions=definitions)
    return insert_preset(cleaned, selected, applied.source), applied
