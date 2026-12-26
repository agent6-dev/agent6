# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Layered config resolution and per-leaf provenance.

The layers, lowest precedence first: `default` (the model's defaults), `global`
(`$XDG_CONFIG_HOME/agent6/config.toml`), `repo` (`<state-base>/<repo-id>/config.toml`),
`flag` (`--config FILE`), `machine` (a machine's `[config]` overlay) and `state` (one
state's `config` table). The raw tables are
deep-merged in that order and validated once; every leaf remembers the layer that set it.
A selected preset is spliced in above its selecting layer, per `layer_presets.apply_preset`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
from collections.abc import Sequence
from typing import TypeGuard

import pydantic

from agent6 import errors, json_shape, kinds, paths
from agent6.config import io, layer_data, layer_presets, provider_config, validation
from agent6.config import model as config_model


def load_effective(
    repo_root: pathlib.Path,
    explicit_paths: tuple[pathlib.Path, ...] = (),
    *,
    preset: str | kinds.RankedPreset = "",
    allow_pack: bool = False,
    candidate: layer_data.Candidate | None = None,
) -> layer_data.EffectiveConfig:
    """Load the effective config of a repo.

    Args:
        repo_root: The repo.
        explicit_paths: The `--config FILE` layers in command-line order.
        preset: The `--preset` flag, or the preset that a session's record holds; "" for the
            config's own choice.
        allow_pack: Allow config reads while replacing a workspace pack.
        candidate: A global or repo config an edit is about to write, read in place of its file.

    Returns:
        The effective config.

    Raises:
        RecordedChoiceError: No layer defines the record's preset.
        ConfigError: A layer is unreadable or the merged config is invalid.
    """
    layers = layer_data.discover_layers(
        repo_root, explicit_paths, allow_pack=allow_pack, candidate=candidate
    )
    return resolve_layers(layers, preset=preset)


def shadowing_layer(
    eff: layer_data.EffectiveConfig, leaf: str, target: layer_data.LayerName
) -> layer_data.Layer | None:
    """Return the layer above the target that sets a leaf, or None.

    A write to the target changes what a run reads only when no layer above it sets the leaf.
    A target file that does not exist yet sits where it would load: a global one under every
    layer, a repo one above the global layer and the preset that layer selected.

    Args:
        eff: The loaded config.
        leaf: The dotted leaf.
        target: The layer a write lands in, `global` or `repo`.

    Returns:
        The layer whose value a run reads over the target's; None when the leaf is a table or
        the target's own value, a lower layer's or the default is in force.
    """
    found = effective_leaf(eff, leaf)
    source = found[1] if found is not None else None
    if source is None:
        return None
    names = [lyr.name for lyr in eff.layers]
    if target in names:
        above = eff.layers[names.index(target) + 1 :]
    elif target == "global":
        above = eff.layers
    else:
        above = eff.layers[len([n for n in names[:2] if n in ("global", "preset")]) :]
    return next((lyr for lyr in above if lyr.source == source), None)


def load_global_only() -> layer_data.EffectiveConfig:
    """Load the defaults plus the global config: what an edit of the global file starts from.

    A repo value would follow the operator to every other repo, and a preset's would stay in
    force once the preset is deselected.

    Returns:
        The effective config with no repo layer and no preset applied.

    Raises:
        ConfigError: The global config is unreadable or invalid.
    """
    gpath = paths.global_config_path()
    layers = (
        [layer_data.Layer("global", gpath, layer_data.read_toml(gpath))] if gpath.is_file() else []
    )
    cleaned, _ = layer_presets.strip_presets(layers)
    return layer_data.effective_from_layers(
        cleaned, source="(global config)", presets=layer_presets.preset_names(layers)
    )


def load_effective_with_overlay(
    repo_root: pathlib.Path,
    overlay: dict[str, object],
    *,
    explicit_paths: tuple[pathlib.Path, ...] = (),
    state_overlay: dict[str, object] | None = None,
) -> layer_data.EffectiveConfig:
    """Load the effective config with a machine's overlays as the highest layers.

    Args:
        repo_root: The repo.
        overlay: The machine's `[config]` table; its leaves are attributed to `machine`.
        explicit_paths: The `--config FILE` layers, which sit under the overlays.
        state_overlay: One state's `config` table, above the machine's; its leaves are
            attributed to `state`.

    Returns:
        The effective config.

    Raises:
        ConfigError: A layer is unreadable, an overlay selects a preset, or the merged
            config is invalid.
    """
    return resolve_layers(
        layer_data.discover_layers(repo_root, explicit_paths),
        overlay=overlay,
        state_overlay=state_overlay,
    )


def resolve_layers(
    layers: list[layer_data.Layer],
    *,
    preset: str | kinds.RankedPreset = "",
    overlay: dict[str, object] | None = None,
    state_overlay: dict[str, object] | None = None,
) -> layer_data.EffectiveConfig:
    """Resolve already-read layers with the selected preset and optional machine overlays.

    Args:
        layers: The operator's file layers in precedence order.
        preset: The `--preset` flag, or the preset that a session's record holds, or "".
        overlay: The machine's `[config]` table, or None without a machine.
        state_overlay: One state's `config` table above the machine's.

    Returns:
        The validated config and its leaf sources.

    Raises:
        ConfigError: A layer, preset or overlay is invalid.
    """
    if overlay:
        layer_data.forbid_layer_preset("machine overlay", overlay)
        layers = [*layers, layer_data.Layer("machine", None, overlay)]
    if state_overlay:
        layer_data.forbid_layer_preset("state overlay", state_overlay)
        layers = [*layers, layer_data.Layer("state", None, state_overlay)]
    presets = layer_presets.preset_names(layers)
    layers, applied = layer_presets.apply_preset(layers, preset)
    source = (
        "(merged config layers + machine overlay)"
        if overlay is not None
        else "(merged config layers)"
    )
    return layer_data.effective_from_layers(layers, source=source, presets=presets, preset=applied)


@dataclasses.dataclass(frozen=True, slots=True)
class InvalidEntry:
    """One invalid config leaf in a file, and where it lives.

    Attributes:
        leaf: The dotted config leaf, or a table name.
        value: The offending value, read back from the file.
        layer: `global`, `repo` or `machine`.
        path: The file to edit.
        file_key: The dotted key within that file: the leaf, or `config.<leaf>` in a machine
            overlay.
        is_table: The whole `[leaf]` table is dropped, not one leaf.
        error_type: The pydantic error type, which tells an unknown table from a partial one.
        message: What the validation says, from `errors.issue_words`.
    """

    leaf: str
    value: object
    layer: layer_data.LayerName
    path: pathlib.Path
    file_key: str
    is_table: bool = False
    error_type: str = ""
    message: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class ConfigDiagnosis:
    """The `config fix` diagnosis of the on-disk config.

    Attributes:
        removable: The invalid leaves that map to a file and can be dropped.
        blocked: A message for what fix cannot drop, or None; all empty means valid.
        held: The invalid leaves in `[providers]`: reported, never dropped.
    """

    removable: tuple[InvalidEntry, ...]
    blocked: str | None
    held: tuple[InvalidEntry, ...] = ()


def _fix_scope_layers(
    repo_root: pathlib.Path, machine: pathlib.Path | None
) -> list[layer_data.Layer]:
    """Return the layers `config fix` repairs, with presets applied as in a real load.

    Args:
        repo_root: The repo.
        machine: A machine file whose `[config]` overlay tops the layers, or None.

    Returns:
        The layers ready to merge.

    Raises:
        ConfigError: A layer is unreadable, or the overlay selects a preset.
    """
    layers = layer_data.discover_layers(repo_root, ())
    if machine is not None:
        overlay = io.read_toml_file(machine).get("config", {})
        if json_shape.is_object(overlay) and overlay:
            layer_data.forbid_layer_preset("machine overlay", overlay)
            layers = [*layers, layer_data.Layer("machine", machine, overlay)]
    return layer_presets.apply_preset(layers, "")[0]


def _merge_with_origin(
    layers: list[layer_data.Layer],
) -> tuple[dict[str, object], dict[str, layer_data.Layer]]:
    """Deep-merge the layers and map each dotted leaf to the layer that set it.

    Args:
        layers: The layers, lowest precedence first.

    Returns:
        The merged table, and the layer of each leaf.
    """
    merged, sources = layer_data.merge_layers(layers)
    by_name = {layer.source: layer for layer in layers}
    return merged, {leaf: by_name[name] for leaf, name in sources.items() if name in by_name}


def _removable_for(
    loc: str, origin: dict[str, layer_data.Layer]
) -> tuple[str, layer_data.Layer, bool] | None:
    """Return what to drop for a validation error at a location.

    Three shapes: the location is a file leaf; it is under a file leaf (the longest present
    prefix); or it is an ancestor table of file leaves, an unknown whole table reported at
    the table (`[cli]` at `cli` while the file holds `cli.input`), dropped whole.

    Args:
        loc: The error's dotted location.
        origin: The layer of each dotted leaf.

    Returns:
        `(file_key, layer, is_table)`, or None when no config file is at fault.
    """
    parts = io.split_key(loc) if loc else []
    for i in range(len(parts), 0, -1):
        cand = io.render_key(parts[:i])
        if cand in origin:
            return cand, origin[cand], False
    prefix = f"{loc}." if loc else ""
    child = next((k for k in origin if prefix and k.startswith(prefix)), None)
    if child is not None:
        return loc, origin[child], True  # an extra whole table -> drop the table
    return None


def _diagnose_errors(
    exc: pydantic.ValidationError, origin: dict[str, layer_data.Layer], *, only_layer: str | None
) -> ConfigDiagnosis:
    """Turn validation errors into droppable entries and a note for the rest.

    Args:
        exc: The validation error.
        origin: The layer of each dotted leaf.
        only_layer: When set, an error in any other layer is reported, not dropped.

    Returns:
        The diagnosis; an error from a default or a preset, or in a known key's list of two or
        more items, is blocked, and one in `[providers]` is held.
    """
    removable: list[InvalidEntry] = []
    held: list[InvalidEntry] = []
    blocked: list[str] = []
    seen: set[str] = set()
    for issue in exc.errors():
        loc = io.render_key(provider_config.file_key(issue["loc"]))
        text = errors.issue_words(issue)
        note = f"  - {loc or '<root>'}: {text}"
        match = _removable_for(loc, origin)
        if match is None:
            blocked.append(note)
            continue
        key, layer, is_table = match
        items = io.read_toml_leaf(layer.data, key)
        known = not (issue["type"] == "extra_forbidden" and key == loc)
        # A list is one leaf. Even a lone reviewer loses its focus if we drop the temperature.
        removed_temperature = key == "review.reviewers" and loc.endswith(".temperature")
        if (
            known
            and layer.path is not None
            and json_shape.is_array(items)
            and (len(items) > 1 or removed_temperature)
        ):
            blocked.append(f"{note}  [{layer.name}: {layer.path}]")
            continue
        if key in seen:
            continue
        seen.add(key)
        if layer.path is None or (only_layer is not None and layer.name != only_layer):
            blocked.append(note)
            continue
        file_key = io.render_key(("config", *io.split_key(key))) if layer.name == "machine" else key
        value = io.read_toml_leaf(io.read_toml_file(layer.path), file_key)
        (held if layer_data.in_providers(key) else removable).append(
            InvalidEntry(
                leaf=key,
                value=value,
                layer=layer.name,
                path=layer.path,
                file_key=file_key,
                is_table=is_table,
                error_type=issue["type"],
                message=text,
            )
        )
    return ConfigDiagnosis(tuple(removable), "\n".join(blocked) if blocked else None, tuple(held))


def _diagnose_layers(
    layers: list[layer_data.Layer], *, only_layer: str | None, context: str | None = None
) -> ConfigDiagnosis:
    """Validate a layer prefix and locate its invalid entries.

    Args:
        layers: The layers, lowest precedence first.
        only_layer: When set, an error in any other layer is reported, not dropped.
        context: `validation.PART` when the layers are not the whole config.

    Returns:
        The diagnosis; a `ConfigError` from validation is blocked with its message.
    """
    merged, origin = _merge_with_origin(layers)
    try:
        config_model.Config.model_validate(merged, context=context)
    except validation.ConfigError as exc:
        return ConfigDiagnosis((), str(exc))
    except pydantic.ValidationError as exc:
        return _diagnose_errors(exc, origin, only_layer=only_layer)
    return ConfigDiagnosis((), None)


def _masked_or_last(entry: InvalidEntry, later: list[layer_data.Layer]) -> bool:
    """Return whether a later layer sets a layer prefix's invalid leaf, or no layer follows.

    A leaf no later layer sets is judged on the whole merge, where a later layer may satisfy
    a rule over several keys.

    Args:
        entry: An invalid entry of the prefix.
        later: The layers after the prefix.

    Returns:
        True when the entry counts at this prefix.
    """
    return not later or entry.leaf in _merge_with_origin(later)[1]


def _diagnose_presets(repo_root: pathlib.Path) -> ConfigDiagnosis:
    """Diagnose every user preset, selected or not.

    Each layer prefix is validated so a repo override cannot hide a stale value in the
    global preset. A partial table may be completed by the next layer or the selecting
    config, so only an unknown table and a refused role name count among the whole-table errors.
    A key counts only where the preset fails with the config files' own tables under it.

    Args:
        repo_root: The repo.

    Returns:
        The first preset's diagnosis that holds a droppable entry, else a clean one.

    Raises:
        ConfigError: A layer is unreadable.
    """
    by_name: dict[str, list[layer_data.Layer]] = {}
    files = layer_data.discover_layers(repo_root, ())
    # `strip_presets` refuses `[presets.none]`, which the check of the whole config reports.
    below = [
        dataclasses.replace(layer, data={k: v for k, v in layer.data.items() if k != "presets"})
        for layer in files
    ]
    for layer in files:
        presets = layer.data.get("presets")
        if not json_shape.is_object(presets):
            continue
        for name, body in presets.items():
            if not json_shape.is_object(body):
                if layer.path is None:  # layer_data.discover_layers always attaches file paths
                    continue
                return ConfigDiagnosis(
                    (
                        InvalidEntry(
                            leaf=io.render_key(("presets", name)),
                            value=body,
                            layer=layer.name,
                            path=layer.path,
                            file_key=io.render_key(("presets", name)),
                            error_type="dict_type",
                        ),
                    ),
                    None,
                )
            by_name.setdefault(name, []).append(layer_data.Layer(layer.name, layer.path, body))
    for name, layers in by_name.items():
        for end in range(1, len(layers) + 1):
            diagnosis = _diagnose_layers(layers[:end], only_layer=None, context=validation.PART)
            placed = _diagnose_layers(
                [*below, *layers[:end]], only_layer=None, context=validation.PART
            )
            failing = {entry.leaf for entry in (*placed.removable, *placed.held)}
            leaves, held = (
                tuple(
                    _in_preset(name, entry)
                    for entry in entries
                    if entry.leaf in failing
                    and (
                        not entry.is_table
                        or entry.error_type == "extra_forbidden"
                        or layer_data.is_refused_role(entry.leaf)
                    )
                    and _masked_or_last(entry, layers[end:])
                )
                for entries in (diagnosis.removable, diagnosis.held)
            )
            if leaves or held:
                return ConfigDiagnosis(leaves, diagnosis.blocked, held)
    return ConfigDiagnosis((), None)


def _in_preset(name: str, entry: InvalidEntry) -> InvalidEntry:
    """Return a preset body's invalid entry keyed as the file holds it.

    Args:
        name: The preset.
        entry: The entry, keyed within the preset's body.

    Returns:
        The entry under `presets.<name>`.
    """
    file_key = io.render_key(("presets", name, *io.split_key(entry.file_key)))
    return dataclasses.replace(
        entry,
        leaf=io.render_key(("presets", name, *io.split_key(entry.leaf))),
        value=io.read_toml_leaf(io.read_toml_file(entry.path), file_key),
        file_key=file_key,
    )


def find_invalid_entries(
    repo_root: pathlib.Path, *, machine: pathlib.Path | None = None
) -> ConfigDiagnosis:
    """Diagnose the on-disk config for `agent6 config fix`.

    Each file-layer prefix is checked before the selected preset is inserted: a preset may
    complete a partial table, but must not hide a stale scalar in the file that selected it.

    Args:
        repo_root: The repo.
        machine: When set, only its `[config]` overlay entries are droppable; a global or
            repo problem the merge surfaces is reported, not touched.

    Returns:
        The diagnosis; an unknown preset name, unreadable TOML, or a value only a default or
        preset carries is blocked with its message.
    """
    only = "machine" if machine is not None else None
    try:
        if machine is None:
            preset_diagnosis = _diagnose_presets(repo_root)
            if preset_diagnosis.removable or preset_diagnosis.held:
                return preset_diagnosis
            cleaned, _ = layer_presets.strip_presets(layer_data.discover_layers(repo_root, ()))
            for end in range(1, len(cleaned) + 1):
                diagnosis = _diagnose_layers(
                    cleaned[:end], only_layer=None, context=validation.PART
                )
                leaves, held = (
                    tuple(
                        entry
                        for entry in entries
                        if not entry.is_table and _masked_or_last(entry, cleaned[end:])
                    )
                    for entries in (diagnosis.removable, diagnosis.held)
                )
                if leaves or held:
                    return ConfigDiagnosis(leaves, None, held)
        layers = _fix_scope_layers(repo_root, machine)
    except validation.ConfigError as exc:
        return ConfigDiagnosis((), str(exc))
    return _diagnose_layers(layers, only_layer=only)


def leaf_keys(eff: layer_data.EffectiveConfig) -> list[str]:
    """Return every dotted leaf path of the effective config, sorted.

    Args:
        eff: The effective config.

    Returns:
        The paths.
    """
    return sorted(layer_data.config_leaves(eff.config))


def effective_leaf(eff: layer_data.EffectiveConfig, dotted_key: str) -> tuple[object, str] | None:
    """Return a leaf's value and the layer that set it, as `config show` reports them.

    Args:
        eff: The effective config.
        dotted_key: The leaf, or `presets.<name>.<leaf>` for a preset's own value.

    Returns:
        `(value, source)`, the source `default` when no layer set it and `unset` for a preset
        leaf no layer authored; None when the key is not a leaf.
    """
    leaves = layer_data.config_leaves(eff.config)
    parts = io.split_key(dotted_key)
    dotted_key = io.render_key(parts)
    if parts[0] == "presets" and len(parts) > 2:
        # A preset leaf may name a role or provider absent from the effective config.
        name, leaf = parts[1], io.render_key(parts[2:])
        for layer in reversed(eff.layers):
            table = _file_presets(layer.path).get(name)
            if (
                json_shape.is_object(table)
                and (value := io.read_toml_leaf(table, leaf)) is not None
            ):
                return value, f"preset {name} ({layer.name})"
        if leaf in leaves:
            return None, "unset"
        return None
    if dotted_key in leaves:
        return leaves[dotted_key], eff.sources.get(dotted_key, "default")
    nested = layer_data.flatten_leaves(eff.config.model_dump(mode="python"))
    if dotted_key not in nested:
        return None
    _, sources = layer_data.merge_layers(list(eff.layers))
    return nested[dotted_key], sources.get(dotted_key, "default")


def _emit_table[K](path: str, data: dict[K, object], lines: list[str]) -> None:
    """Emit one TOML table, recursing into its subtables and arrays of tables.

    A None value is skipped: an unset optional field materializes as absent.

    Args:
        path: The table's dotted name.
        data: The table.
        lines: The output, appended to.
    """
    scalars: dict[K, object] = {}
    subtables: dict[K, dict[object, object]] = {}
    arraytables: dict[K, Sequence[dict[object, object]]] = {}
    parts = io.split_key(path) if path else []
    in_body = len(parts) >= 3 and parts[0] == "providers" and parts[2] == "extra_body"
    for key, value in data.items():
        if validation.is_input_dict(value):
            if value or path == "models":  # an added role's empty table is a role
                subtables[key] = value
            elif in_body:
                # An empty JSON object is a request value, not an unused config section.
                scalars[key] = value
        elif _is_table_array(value):
            arraytables[key] = value
        elif value is not None:
            scalars[key] = value
    # A pure parent table ([providers], [models]) stays implicit: no empty header.
    is_leaf = not subtables and not arraytables
    if scalars or is_leaf:
        lines.append(f"[{path}]")
        for key, value in scalars.items():
            lines.append(f"{io.toml_key(key)} = {io.format_toml_value(value)}")
        lines.append("")
    for key, sub in subtables.items():
        _emit_table(io.render_key((*parts, key)), sub, lines)
    for key, arr in arraytables.items():
        _emit_array(io.render_key((*parts, key)), arr, lines)


def _emit_array(path: str, tables: Sequence[dict[object, object]], lines: list[str]) -> None:
    for table in tables:
        lines.append(f"[[{path}]]")
        for key, value in table.items():
            if value is not None:
                lines.append(f"{io.toml_key(key)} = {io.format_toml_value(value)}")
        lines.append("")


def _is_table_array(value: object) -> TypeGuard[Sequence[dict[object, object]]]:
    """Return whether the value is a non-empty list or tuple of dicts."""
    return (
        json_shape.is_sequence(value)
        and len(value) > 0
        and all(validation.is_input_dict(v) for v in value)
    )


def materialize(
    config: config_model.Config,
    *,
    explicit_leaves: frozenset[str] | None = None,
) -> str:
    """Render the resolved config as a `--config` file, optionally omitting unset defaults.

    Args:
        config: The validated config.
        explicit_leaves: Write these dotted leaves and values differing from `Config()`.
            None writes every value.

    Returns:
        The TOML text, without `agent6.preset`: a `--config FILE` layer refuses one.
    """
    data: dict[str, object] = config.model_dump(mode="python")
    if explicit_leaves is not None:
        defaults = layer_data.config_leaves(config_model.Config())
        selected = {
            leaf
            for leaf, value in layer_data.config_leaves(config).items()
            if leaf in explicit_leaves
            or leaf not in defaults
            or value != defaults[leaf]
            # The dump holds a role's field only where it is set, over `models.default`'s.
            or leaf.startswith("models.")
        }

        def select_leaves(table: dict[str, object], prefix: str = "") -> dict[str, object]:
            out: dict[str, object] = {}
            for key, value in table.items():
                path = f"{prefix}{io.toml_key(key)}"
                if path in selected:
                    out[key] = value
                elif json_shape.is_object(value) and (sub := select_leaves(value, f"{path}.")):
                    out[key] = sub
            return out

        data = select_leaves(data)
    if json_shape.is_object(settings := data.get("agent6")):
        settings.pop("preset", None)
    return _document("# agent6 effective config.", data)


def filled_global(repo_root: pathlib.Path) -> str:
    """Render the global config with each key it leaves unset at its default: `config fill`.

    The preset the file selects takes part in the check alone: a value of it would stay in
    force once the preset is deselected.

    Args:
        repo_root: The repo, whose config can define the preset the global one selects.

    Returns:
        The TOML text, with the file's own selector and `[presets.*]` tables.

    Raises:
        ConfigError: A layer is unreadable, or the global config does not load with its preset.
    """
    layers = layer_data.discover_layers(repo_root, ())
    own = dict(next((lyr.data for lyr in layers if lyr.name == "global"), {}))
    # The repo config lends its presets and no value of its own.
    lent = [
        lyr
        if lyr.name == "global"
        else dataclasses.replace(lyr, data={"presets": lyr.data.get("presets")})
        for lyr in layers
    ]
    layer_data.effective_from_layers(
        layer_presets.apply_preset(lent, "")[0], source="(global config)", presets=[]
    )
    presets = own.pop("presets", None)
    return _document(
        "# agent6 effective config, materialized by `agent6 config fill`.",
        _over_defaults(own),
        presets if json_shape.is_object(presets) else {},
    )


def _over_defaults(own: dict[str, object]) -> dict[str, object]:
    """Return a file's values over the defaults, each top-level table validated alone.

    A table that is valid only with the preset keeps what was typed over the table's defaults.

    Args:
        own: The file's tables, without its presets.

    Returns:
        Every table of the config.
    """
    filled = layer_data.deep_merge(config_model.Config().model_dump(mode="python"), own)
    for name, field in config_model.Config.model_fields.items():
        table: pydantic.TypeAdapter[object] = pydantic.TypeAdapter(field.annotation)
        with contextlib.suppress(pydantic.ValidationError):
            filled[name] = table.dump_python(table.validate_python(own.get(name, {})))
    return filled


def _document(title: str, data: dict[str, object], presets: dict[str, object] | None = None) -> str:
    """Return config tables as a TOML file: the tables by name, then the `[presets.*]` tables."""
    lines = [title, "# Every value below is explicit; edit freely.", ""]
    for section in sorted(data):
        value = data[section]
        if json_shape.is_object(value):
            if not value:
                continue
            _emit_table(section, value, lines)
        elif _is_table_array(value):
            _emit_array(section, value, lines)
    if presets:
        _emit_table("presets", presets, lines)
    return "\n".join(lines).rstrip("\n") + "\n"


def _file_presets(path: pathlib.Path | None) -> dict[str, object]:
    """Return the `[presets.*]` tables a file defines itself.

    Args:
        path: The file, or None.

    Returns:
        The tables by name; {} when the file is absent or defines none.
    """
    if path is None or not path.is_file():
        return {}
    presets = layer_data.read_toml(path).get("presets")
    return presets if json_shape.is_object(presets) else {}
