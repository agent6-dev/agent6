"""Serialize resolved child models and load them without lower-layer model inheritance."""

from __future__ import annotations

import dataclasses
import pathlib

from agent6 import json_shape, kinds
from agent6.config import harness_config, layer, layer_data, layer_presets, validation
from agent6.config import model as config_model


def build(cfg: config_model.Config, *, explicit_leaves: frozenset[str]) -> str:
    """Materialize resolved roles, keeping only the route in `models.default`.

    Args:
        cfg: The parent's effective config.
        explicit_leaves: The parent's explicit settings, including resets to defaults.

    Returns:
        The snapshot's TOML text.
    """
    roles: dict[str, harness_config.RoleModel] = {}
    for role in cfg.models.baseline.roles:
        resolved = cfg.models.baseline.resolve(role)
        if resolved is None:
            continue
        if role == "default":
            roles[role] = harness_config.RoleModel(provider=resolved.provider, model=resolved.model)
            continue
        # Each field set: `models.default` holds only the route, so an unset one would be lost.
        fields = harness_config.RoleModel.model_fields
        roles[role] = resolved.model_copy(update={name: getattr(resolved, name) for name in fields})
    snapshot = cfg.model_copy(update={"models": cfg.models.baseline.model_copy(update=roles)})
    return layer.materialize(snapshot, explicit_leaves=explicit_leaves)


def marked_path(config_paths: tuple[pathlib.Path, ...], snapshot: pathlib.Path) -> pathlib.Path:
    """Require the child's sole `--config` to be the snapshot its envelope names.

    Args:
        config_paths: The child command's config paths.
        snapshot: The snapshot the child's envelope names.

    Returns:
        The snapshot path as the command gave it.

    Raises:
        ConfigError: The command's config paths are not that one file.
    """
    if len(config_paths) != 1 or config_paths[0].resolve() != snapshot.resolve():
        raise validation.ConfigError(
            "internal child snapshot requires the child's sole --config to be the snapshot its"
            " envelope names"
        )
    return config_paths[0]


def load(
    repo_root: pathlib.Path, path: pathlib.Path, *, preset: str = ""
) -> layer_data.EffectiveConfig:
    """Replace models with the snapshot after the preset; merge everything else normally.

    Args:
        repo_root: The child's workspace.
        path: The explicitly identified snapshot file.
        preset: The preset the parent ran with, applied in place of the one the child's layers
            select; "" (a launch file without the key) keeps that selection.

    Returns:
        The validated config and provenance, with discarded model sources removed.

    Raises:
        ConfigError: A layer or the snapshot is malformed.
    """
    layers = layer_data.discover_layers(repo_root, (path,))
    models = layers[-1].data.get("models")
    if (
        not json_shape.is_object(models)
        or not models.keys() >= set(kinds.BUILTIN_ROLES)
        or any(
            not json_shape.is_object(entry)
            or not entry.get("model")
            or (role == "default" and set(entry) != {"model"})
            for role, entry in models.items()
        )
    ):
        raise validation.ConfigError(
            "internal child snapshot must contain every resolved model role and only the"
            " route in models.default"
        )
    presets = layer_presets.preset_names(layers)
    if preset and preset not in presets:
        # A file the clone lacks defined it, and the snapshot holds the values it set.
        layers, _ = layer_presets.strip_presets(layers)
        layers.append(layer_data.Layer("flag", None, {"agent6": {"preset": preset}}))
        applied = kinds.RankedPreset(preset, "flag")
    else:
        selectors = [layer_data.own_selector(lyr.data) for lyr in reversed(layers)]
        own = next((name for name in selectors if name is not None), "none")
        # A layer of the child that names the parent's preset ranks it, as it does in the parent.
        layers, applied = layer_presets.apply_preset(layers, "" if own == preset else preset)
    layers = [
        source
        if source.name == "flag" and source.path == path
        else dataclasses.replace(
            source, data={k: v for k, v in source.data.items() if k != "models"}
        )
        for source in layers
    ]
    return layer_data.effective_from_layers(
        layers, source="(internal child snapshot)", presets=presets, preset=applied
    )
