# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Discover config layers, merge their values and attribute each leaf."""

from __future__ import annotations

import dataclasses
import pathlib
import shlex
import tomllib
from collections.abc import Callable, Mapping
from typing import Any, Literal, TypeIs

import pydantic

from agent6 import json_shape, kinds, paths
from agent6.config import io, model_roles, provider_config, validation
from agent6.config import model as config_model

LayerName = Literal["default", "preset", "global", "repo", "flag", "machine", "state"]


@dataclasses.dataclass(frozen=True, slots=True)
class Layer:
    """One config source.

    Attributes:
        name: The layer name.
        path: The file it was read from; None for a preset or an in-memory overlay.
        data: The raw parsed table.
        definitions: For a selected user preset, the file layer that defined each leaf.
        unsaved: The leaves an edit about to be written holds and the file does not yet.
    """

    name: LayerName
    path: pathlib.Path | None
    data: dict[str, Any]
    definitions: dict[str, Layer] = dataclasses.field(default_factory=dict)
    unsaved: frozenset[str] = frozenset()

    @property
    def source(self) -> str:
        """Identify the layer, including the path for command-line files."""
        return f"flag ({self.path})" if self.name == "flag" and self.path else self.name

    @property
    def described(self) -> str:
        """Name the layer as a sentence does: `the repo config`, `--config FILE`, `the preset`."""
        if self.name == "flag":
            return f"--config {self.path}"
        if self.name in ("global", "repo"):
            return f"the {self.name} config"
        return f"the {self.name}" if self.name == "preset" else f"the {self.name} overlay"


@dataclasses.dataclass(frozen=True, slots=True)
class EffectiveConfig:
    """One load: the validated config with the provenance of every leaf.

    Attributes:
        config: The validated config.
        sources: The layer name that set each dotted leaf.
        layers: The layers that contributed, in precedence order.
        presets: The preset names this load knew, built-ins and `[presets.*]` tables, sorted.
        applied_sources: Sources of runtime overrides for reporting, not permission checks.
        effort_source: What set the effort of the session's driver; "" for the key of its role.
        preset: The preset this load applied, with what named it.
        undriven: The config of a session's load before its driver stood in the place of the
            mode's own role; None for a load that placed no driver.
    """

    config: config_model.Config
    sources: dict[str, str]
    layers: tuple[Layer, ...]
    presets: tuple[str, ...] = ()
    applied_sources: dict[str, str] = dataclasses.field(default_factory=dict)
    effort_source: str = ""
    preset: kinds.RankedPreset = kinds.NO_PRESET
    undriven: config_model.Config | None = None

    @property
    def roster_sources(self) -> dict[str, str]:
        """What set each leaf as the configured roles hold it.

        A flag's or a record's pick stands on the keys of the session's own role, which a reviewer
        can name too; `effort_source` says what set the driver's effort.
        """
        picked = {
            leaf
            for leaf, source in self.applied_sources.items()
            if io.split_key(leaf)[0] == "models" and source in ("execution", "flag")
        }
        applied = {leaf: s for leaf, s in self.applied_sources.items() if leaf not in picked}
        return {**self.sources, **applied}

    def origin(self, leaf: str) -> Layer | None:
        """Return the layer that supplied the effective leaf, including a preset definition.

        Args:
            leaf: An effective setting's dotted key.

        Returns:
            The defining layer, or None for a default.
        """
        source = self.sources.get(leaf)
        winning = next((lyr for lyr in reversed(self.layers) if lyr.source == source), None)
        if winning is None or not winning.definitions:
            return winning
        leaf = source_key(self.config, leaf)
        if defined := winning.definitions.get(leaf):
            return defined
        # A mapping-valued setting takes its origin from the highest contributing file.
        sources = {
            lyr.source for key, lyr in winning.definitions.items() if key.startswith(leaf + ".")
        }
        return next((lyr for lyr in reversed(self.layers) if lyr.source in sources), winning)

    @property
    def explicit_leaves(self) -> frozenset[str]:
        """The leaves a config layer set: a demand to honor or refuse, not a default to degrade."""
        return frozenset(leaf for leaf, layer in self.sources.items() if layer != "default")


@dataclasses.dataclass(frozen=True, slots=True)
class Candidate:
    """A config file as an edit would write it, which a load reads in place of the file.

    Attributes:
        path: The file.
        data: The parsed table the edit's text holds.
    """

    path: pathlib.Path
    data: dict[str, object]


def read_toml(path: pathlib.Path) -> dict[str, object]:
    """Parse a config file.

    Args:
        path: The file.

    Returns:
        The parsed table.

    Raises:
        ConfigError: The file is not valid TOML or cannot be read (a root-owned file after a
            sudo run, a directory at the path): the operator's file, so a refusal and never a
            crash report.
    """
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise validation.ConfigError(f"Config file is not valid TOML ({path}): {exc}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise validation.ConfigError(f"Config file cannot be read ({path}): {exc}") from exc


def own_selector(data: Mapping[str, object]) -> object:
    """Return a raw config table's own `agent6.preset`, or None when it sets none.

    Args:
        data: The raw table.

    Returns:
        The value as written, of whatever type.
    """
    table = data.get("agent6")
    return table.get("preset") if validation.is_input_dict(table) else None


def forbid_layer_preset(layer_name: str, data: Mapping[str, object]) -> None:
    """Refuse `agent6.preset` in a layer that cannot select a preset.

    Only the global and repo configs and `--preset` select one; merged in from elsewhere the
    key would show as effective while never applying, and honoring it would let a machine
    overlay pick a preset that loosens the sandbox.

    Args:
        layer_name: The layer, for the message.
        data: The layer's raw table.

    Raises:
        ConfigError: The table holds `agent6.preset`.
    """
    if own_selector(data) is not None:
        raise validation.ConfigError(
            f"`agent6.preset` selects a config preset only from the global/repo"
            f" config or the --preset flag, not the {layer_name} config; set it in the global"
            " or repo config (or pass `--preset` to run, resume or plan)."
        )


def discover_layers(
    repo_root: pathlib.Path,
    explicit_paths: tuple[pathlib.Path, ...],
    *,
    allow_pack: bool = False,
    candidate: Candidate | None = None,
) -> list[Layer]:
    """Read the config files that exist, in precedence order.

    Args:
        repo_root: The repo whose state-dir config is the `repo` layer.
        explicit_paths: The `--config FILE` layers in command-line order.
        allow_pack: Allow config reads while replacing a workspace pack.
        candidate: A global or repo config an edit is about to write, read in place of its file.

    Returns:
        The layers, lowest precedence first.

    Raises:
        ConfigError: A file is unreadable or invalid, a file in `explicit_paths` is
            missing, or one carries `agent6.preset`.
    """
    layers: list[Layer] = []
    files: tuple[tuple[LayerName, pathlib.Path], ...] = (
        ("global", paths.global_config_path()),
        ("repo", paths.repo_config_path(repo_root, allow_pack=allow_pack)),
    )
    for name, path in files:
        if candidate is not None and path.resolve() == candidate.path.resolve():
            held = flatten_leaves(read_toml(path)) if path.is_file() else {}
            edited = flatten_leaves(candidate.data).items()
            unsaved = frozenset(k for k, v in edited if k not in held or held[k] != v)
            layers.append(Layer(name, path, candidate.data, unsaved=unsaved))
        elif path.is_file():
            layers.append(Layer(name, path, read_toml(path)))
    for explicit_path in explicit_paths:
        if not explicit_path.is_file():
            raise validation.ConfigError(f"--config file not found: {explicit_path}")
        data = read_toml(explicit_path)
        forbid_layer_preset("--config", data)
        layers.append(Layer("flag", explicit_path, data))
    return layers


def format_changed(val: object, existing: object) -> bool:
    """Return whether an override replaces the existing dict whole instead of merging.

    The one rule the merge and the provenance walk share: a provider entry whose `backend`
    changes between layers replaces, or the lower layer's format-specific keys would survive
    as an `extra_forbidden` error under the new format.

    Args:
        val: The overriding value.
        existing: The value beneath it.

    Returns:
        True when both are dicts whose `backend` differs.
    """
    return (
        validation.is_input_dict(val)
        and validation.is_input_dict(existing)
        and "backend" in val
        and "backend" in existing
        and val.get("backend") != existing.get("backend")
    )


def deep_merge[K](base: Mapping[K, object], override: Mapping[K, object]) -> dict[K, object]:
    """Merge an override into a base, recursing into dicts unless `format_changed`.

    Args:
        base: The lower-precedence table.
        override: The higher-precedence table.

    Returns:
        A new merged table; neither input is modified.
    """
    out = dict(base)
    for key, val in override.items():
        existing = out.get(key)
        if validation.is_input_dict(val) and validation.is_input_dict(existing):
            out[key] = val if format_changed(val, existing) else deep_merge(existing, val)
        else:
            out[key] = val
    return out


def merge_layers(layers: list[Layer]) -> tuple[dict[str, object], dict[str, str]]:
    """Deep-merge the layers and stamp per-leaf provenance in the same walk.

    One walk, so the two never diverge: on a wholesale replace the stale sub-provenance dies
    with the subtree before the winner's leaves are stamped.

    Args:
        layers: The layers, lowest precedence first.

    Returns:
        The merged table, and the layer name that set each dotted leaf.
    """
    merged: dict[str, object] = {}
    sources: dict[str, str] = {}

    def walk[K](
        base: dict[K, object],
        override: dict[K, object],
        layer_name: str,
        prefix: tuple[object, ...],
    ) -> dict[K, object]:
        out = dict(base)
        for key, val in override.items():
            path = io.render_key((*prefix, key))
            existing = out.get(key)
            if (
                validation.is_input_dict(val)
                and validation.is_input_dict(existing)
                and not format_changed(val, existing)
            ):
                out[key] = walk(existing, val, layer_name, (*prefix, key))
            else:
                for stale in [k for k in sources if k == path or k.startswith(f"{path}.")]:
                    del sources[stale]
                out[key] = val
                if validation.is_input_dict(val) and val:
                    for leaf in flatten_leaves(val, prefix=(*prefix, key)):
                        sources[leaf] = layer_name
                else:
                    sources[path] = layer_name
        return out

    for layer in layers:
        merged = walk(merged, layer.data, layer.source, ())
    return merged, sources


def flatten_leaves[K](data: dict[K, object], prefix: tuple[object, ...] = ()) -> dict[str, object]:
    """Flatten nested dicts to dotted leaf paths.

    A list, an array of tables included, is one leaf.

    Args:
        data: The nested table.
        prefix: The literal components above every path.

    Returns:
        The leaves by dotted path.
    """
    out: dict[str, object] = {}
    for key, val in data.items():
        path = io.render_key((*prefix, key))
        if validation.is_input_dict(val) and val:
            out.update(flatten_leaves(val, prefix=(*prefix, key)))
        else:
            out[path] = val
    return out


def _is_tuple(value: object) -> TypeIs[tuple[object, ...]]:
    return isinstance(value, tuple)


def config_leaves(config: config_model.Config) -> dict[str, object]:
    """Flatten a validated config to dotted leaves.

    A role holds every field, each unset one resolved from `models.default`.
    A name-keyed section of models (`providers`) is traversed.
    Other mappings yield one leaf per entry, keeping each entry's value whole.
    An empty mapping stays one leaf.

    Args:
        config: The validated config.

    Returns:
        The leaves by dotted path.
    """
    out: dict[str, object] = {}

    def walk(model: pydantic.BaseModel, prefix: tuple[str, ...]) -> None:
        serialized: dict[str, object] = model.model_dump()
        for name, dumped in serialized.items():
            value: object = getattr(model, name)
            parts = (*prefix, name)
            path = io.render_key(parts)
            if isinstance(value, model_roles.ModelsConfig):
                for role in value.roles:
                    walk(value.effective(role), (*parts, role))
            elif isinstance(value, pydantic.BaseModel):
                walk(value, parts)
            elif json_shape.is_object(value) and value:
                for key, entry in value.items():
                    if isinstance(entry, pydantic.BaseModel):
                        walk(entry, (*parts, key))
                    else:
                        out[io.render_key((*parts, key))] = entry
            elif _is_tuple(value):
                out[path] = tuple(
                    entry.model_dump(exclude_none=True)
                    if isinstance(entry, pydantic.BaseModel)
                    else entry
                    for entry in value
                )
            else:
                out[path] = dumped

    walk(config, ())
    return out


def source_key(config: config_model.Config, leaf: str) -> str:
    """Return the key that holds a leaf's value: a role's unset field names `models.default`.

    Args:
        config: The validated config.
        leaf: The effective dotted leaf.

    Returns:
        The key to change for this leaf's value; the leaf itself unless it is inherited.
    """
    parts = io.split_key(leaf)
    if len(parts) == 3 and parts[0] == "models" and parts[1] in config.models.roles:
        return io.render_key(("models", config.models.source_role(parts[1], parts[2]), parts[2]))
    return leaf


def source_text(leaf: str, key: str, layer: str) -> str:
    """Return where a leaf's value comes from, as every surface prints it.

    Args:
        leaf: The dotted leaf shown.
        key: The key that holds its value (`source_key`).
        layer: The layer that set that key, as the surface names it.

    Returns:
        The layer, after the holding key when that is another key a layer set:
        `models.default.effort (global)`.
    """
    return f"{key} ({layer})" if key != leaf and layer != "default" else layer


def in_providers(leaf: str) -> bool:
    """Return whether a dotted leaf lies in `[providers]`, where `config fix` drops nothing.

    An entry names a credential and where to send it: what a drop leaves can send the
    credential to the default endpoint.

    Args:
        leaf: The dotted leaf, within a layer or a preset's body.

    Returns:
        True for `providers` and every key under it.
    """
    return io.split_key(leaf)[:1] == ["providers"]


def is_refused_role(leaf: str) -> bool:
    """Return whether a dotted leaf is a role whose name is refused, whatever its value.

    Args:
        leaf: The dotted leaf, within a layer or a preset's body.

    Returns:
        True for `models.<name>` with a name `role_name_refusal` refuses.
    """
    parts = io.split_key(leaf)
    return (
        parts[0] == "models"
        and len(parts) == 2
        and bool(provider_config.role_name_refusal(parts[1]))
    )


def provider_unset_hint(leaf: str, layer: LayerName) -> str | None:
    """Return the manual unset command for a renamed provider key in a writable layer."""
    if layer not in ("global", "repo"):
        return None
    parts = io.split_key(leaf)
    if len(parts) != 3 or parts[0] != "providers" or parts[2] != "api_format":
        return None
    target = "--repo " if layer == "repo" else ""
    return f"agent6 config unset {target}{shlex.quote(leaf)}"


def leaf_fix_hint(
    layers: list[Layer], source_of_leaf: dict[str, str]
) -> Callable[[str, str], str | None]:
    """Build the locator `validate_config` appends to each error line.

    Args:
        layers: The layers.
        source_of_leaf: The layer name that set each dotted leaf.

    Returns:
        A function from (dotted leaf, pydantic error type) to a line naming the layer that
        set it or the list around it, with the file and the fix command when the layer has one
        (an unknown key or table and a refused role name point at `agent6 config fix`, or at the
        file inside a provider entry or a list, where that command drops no key); for a table,
        the highest file that writes a key of it; None for a built-in default or an unsaved edit.
    """
    by_name = {layer.source: layer for layer in layers}
    # A file outranks a preset or an overlay, which no command edits.
    rank = {layer.source: (layer.path is not None, at) for at, layer in enumerate(layers)}

    def locate(leaf: str, error_type: str) -> str | None:
        refused_whole = error_type == "extra_forbidden" or is_refused_role(leaf)
        no_backend = error_type == "union_tag_not_found"
        if error_type == "union_tag_invalid":
            leaf = f"{leaf}.backend"  # pydantic reports the unknown value at the entry
        # An error in a list is found by the list's key, one of a whole table by a key it holds.
        found = [
            k
            for k in source_of_leaf
            if f"{leaf}.".startswith(f"{k}.")
            or ((refused_whole or no_backend) and k.startswith(f"{leaf}."))
        ]
        key = max(found, key=lambda k: rank[source_of_leaf[k]], default="")
        layer = by_name.get(source_of_leaf.get(key, ""))
        if layer is None or key in layer.unsaved:
            # A refused edit's own value: no file holds it, so the error names none.
            return None
        if layer.path is None:
            # A preset's override or a file-less machine overlay: no single file to point at.
            return f"    set by the {layer.name} layer"
        by_hand = layer.name == "flag"
        if refused_whole:
            by_hand |= leaf.startswith(f"{key}.") or in_providers(key)
        elif no_backend:
            key = f"{leaf}.backend"
            by_hand |= bool(provider_config.provider_name_refusal(io.split_key(leaf)[1]))
        if unset := provider_unset_hint(key, layer.name):
            fix = unset
        elif by_hand:
            fix = f"edit {layer.path}"
        elif refused_whole:
            fix = "agent6 config fix"
        else:
            option = "--repo " if layer.name == "repo" else ""
            if (
                error_type == "value_error"
                and key.startswith("models.")
                and key.endswith(".temperature")
            ):
                fix = f"agent6 config unset {option}{shlex.quote(key)}"
            else:
                fix = f"agent6 config set {option}{key} <value>"
        return f"    set in the {layer.name} config: {layer.path}\n    fix: {fix}"

    return locate


def effective_from_layers(
    layers: list[Layer],
    *,
    source: str,
    presets: list[str],
    preset: kinds.RankedPreset = kinds.NO_PRESET,
) -> EffectiveConfig:
    """Merge the layers, validate, and attribute every effective leaf to its layer.

    Args:
        layers: The layers, lowest precedence first.
        source: The name validation errors report.
        presets: The preset names this load knew.
        preset: The preset spliced into the layers.

    Returns:
        The effective config.

    Raises:
        ConfigError: The merged config fails validation.
    """
    merged, source_of_leaf = merge_layers(layers)
    config = config_model.validate_config(
        merged, source=source, locate=leaf_fix_hint(layers, source_of_leaf)
    )
    effective_leaves = config_leaves(config)
    layer_order = [layer.source for layer in layers]

    def source_for(leaf: str) -> str:
        leaf = source_key(config, leaf)
        contributors = {
            source
            for path, source in source_of_leaf.items()
            if path == leaf or path.startswith(f"{leaf}.")
        }
        return next((name for name in reversed(layer_order) if name in contributors), "default")

    sources = {leaf: source_for(leaf) for leaf in effective_leaves}
    return EffectiveConfig(
        config=config,
        sources=sources,
        layers=tuple(layers),
        presets=tuple(presets),
        preset=preset,
    )
