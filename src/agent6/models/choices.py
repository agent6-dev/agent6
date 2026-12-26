# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The values a config leaf can take when the schema alone cannot say.

The config editors, web completion routes and Tab completion share the same model
IDs and `/parallel` selectors.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import Any

from agent6 import kinds
from agent6.config import (
    io,
    layer,
    layer_data,
    layer_presets,
    provider_config,
    secret_store,
    validation,
)
from agent6.config import model as config_model
from agent6.models import cache
from agent6.sessions import manifest as sessions_manifest


def provider_model_choices(
    cfg: config_model.Config, provider: str, *, on_error: Callable[[str], None] | None = None
) -> list[str]:
    """Return the model ids a provider serves: the roles' models plus its listing.

    The listing is cache-first, refreshed live when stale. A broken secrets file degrades
    to a keyless attempt; the authoritative SecretsError fires at run setup. An
    unconfigured provider yields its cache alone.

    Args:
        cfg: The effective config.
        provider: The provider's config name.
        on_error: Receives a live listing failure when the caller displays one.

    Returns:
        The ids, sorted.
    """
    out: set[str] = set()
    for role in cfg.models.roles:
        rm = cfg.models.resolve(role)
        if rm is not None and rm.provider == provider:
            out.add(rm.model)
    entry = cfg.providers.get(provider)
    if entry is None:
        out.update(cache.cached_models(provider))
    else:
        try:
            secrets: dict[str, Any] = secret_store.load_secrets()
        except secret_store.SecretsError:
            secrets = {}
        api_key = secret_store.resolve_api_key(
            provider, getattr(entry, "api_key_env", None), secrets=secrets
        )
        out.update(cache.list_models(provider, entry, api_key, on_error=on_error))
    return sorted(out)


def route_choices(cfg: config_model.Config) -> list[str]:
    """Return every `provider/model` a run can be pointed at.

    Cache-only, so a picker never waits on the network; `agent6 model <role> <provider>`
    refreshes a listing.

    Args:
        cfg: The effective config.

    Returns:
        Each configured provider's cached ids plus the roles' models, sorted.
    """
    out: set[str] = set()
    for name in cfg.providers:
        out.update(f"{name}/{m}" for m in cache.cached_models(name))
    for role in cfg.models.roles:
        rm = cfg.models.resolve(role)
        if rm is not None and rm.provider in cfg.providers:
            out.add(f"{rm.provider}/{rm.model}")
    return sorted(out)


def selector_choices(cfg: config_model.Config) -> list[str]:
    """Return what a session's or a child's selector can name: every role, then every route.

    Args:
        cfg: The effective config.

    Returns:
        The roles, sorted, then `route_choices`, which contacts no provider.
    """
    return [*cfg.models.roles, *route_choices(cfg)]


def route_for(cfg: config_model.Config, mode: str) -> str:
    """Return the `provider/model` a session of a mode runs under, or "" when unset.

    Args:
        cfg: The effective config.
        mode: The session mode; its role resolves with the default fallback.

    Returns:
        The route, or "".
    """
    rm = cfg.models.resolve(kinds.session_kind(mode).role)
    return f"{rm.provider}/{rm.model}" if rm is not None else ""


def available_routes(cwd: pathlib.Path, config_paths: tuple[pathlib.Path, ...]) -> list[str]:
    """Return `route_choices` for the config a hub at a directory runs under.

    Args:
        cwd: The hub's directory.
        config_paths: The `--config` files in command-line order.

    Returns:
        The routes, or [] on any config error.
    """
    try:
        cfg = layer.load_effective(cwd, config_paths).config
    except validation.ConfigError:
        return []
    return route_choices(cfg)


def default_preset(cwd: pathlib.Path, config_paths: tuple[pathlib.Path, ...]) -> str:
    """Return the preset the config at a directory selects.

    Args:
        cwd: The hub's directory.
        config_paths: The `--config` files in command-line order.

    Returns:
        The selected preset, "none" for no preset, or "" on any config error.
    """
    try:
        return layer_presets.preset_catalog(cwd, config_paths).selected
    except validation.ConfigError:
        return ""


def default_route(
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
    mode: str,
    preset: str | kinds.RankedPreset,
) -> str:
    """Return the route a session of a mode runs under a preset from the config alone.

    Args:
        cwd: The hub's directory.
        config_paths: The `--config` files in command-line order.
        mode: The session mode.
        preset: The picked or recorded preset to load under; "" for the config's choice.

    Returns:
        The route, or "" on any config error or an unset role.
    """
    try:
        cfg = layer.load_effective(cwd, config_paths, preset=preset).config
    except validation.ConfigError:
        return ""
    return route_for(cfg, mode)


def cap_label(cwd: pathlib.Path, config_paths: tuple[pathlib.Path, ...], preset: str) -> str:
    """Return the USD cap and its source when no flag overrides the cap.

    Args:
        cwd: The hub's directory.
        config_paths: The `--config` files in command-line order.
        preset: The picked preset, or "" for the config's choice.

    Returns:
        The amount and winning layer, or "config error" if the config cannot load.
    """
    try:
        effective = layer.load_effective(cwd, config_paths, preset=preset)
    except validation.ConfigError:
        return "config error"
    cap = effective.config.budget.max_usd
    amount = "unlimited" if cap == -1 else str(cap).removesuffix(".0")
    source = effective.sources["budget.max_usd"]
    origin = "--config" if source.startswith("flag (") else source
    return f"{amount} ({origin})"


def session_route(
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
    mode: str,
    session_dir: pathlib.Path | None,
) -> str:
    """Return the route a session's next execution runs when no flag names one.

    Args:
        cwd: The session's directory.
        config_paths: The `--config` files in command-line order.
        mode: The session mode.
        session_dir: The session's record; None before its first execution.

    Returns:
        The route the record holds, which a resume replays, else the config's route for the
        mode; "" on any config error or an unset role.
    """
    replayed: str | kinds.RankedPreset = ""
    if session_dir is not None:
        try:
            manifest = sessions_manifest.read_manifest(session_dir)
        except sessions_manifest.ManifestError:
            pass
        else:
            if (driver := manifest.models.driver) is not None:
                return f"{driver.provider}/{driver.model}"
            replayed = manifest.harness.ranked_preset
    return default_route(cwd, config_paths, mode, replayed)


def default_label(name: str, *, recorded: bool = False) -> str:
    """Return the label of a picker's no-flag entry, such as `no_review (config default)`.

    Args:
        name: What the entry runs under; "" reads as `none`.
        recorded: A resume replays the run's recorded choice.

    Returns:
        The label.
    """
    return f"{name or 'none'} ({'as recorded' if recorded else 'config default'})"


def resume_defaults(
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
    session_dir: pathlib.Path,
    *,
    preset: str = "",
) -> tuple[str, str]:
    """Return the (preset, model) labels of a resume row's no-flag entries.

    The recorded model and preset are replayed; an unreadable manifest names the config's choices.

    Args:
        cwd: The hub's directory.
        config_paths: The `--config` files in command-line order.
        session_dir: The session to resume.
        preset: The preset picked in the row, or "".

    Returns:
        The preset label and the model label.
    """
    try:
        manifest = sessions_manifest.read_manifest(session_dir)
        mode: str = manifest.session_mode()
    except sessions_manifest.ManifestError:
        recorded, driver, mode = None, None, "run"
    else:
        recorded, driver = manifest.harness.ranked_preset, manifest.models.driver
    route = (
        f"{driver.provider}/{driver.model}"
        if driver is not None
        else default_route(cwd, config_paths, mode, preset or recorded or "")
    )
    return (
        default_label(recorded.name, recorded=True)
        if recorded is not None
        else default_label(default_preset(cwd, config_paths)),
        default_label(route, recorded=driver is not None),
    )


def model_picker_role(key: str) -> str | None:
    """Return the role whose model a config key sets, or None for any other key.

    The one rule every config editor reads: `models.<role>.model` opens the model picker for
    that role, a role the key would add included.

    Args:
        key: The dotted config key.

    Returns:
        The role, or None.
    """
    parts = io.split_key(key)
    if len(parts) != 3 or parts[0] != "models" or parts[2] != "model":
        return None
    return None if provider_config.role_name_refusal(parts[1]) else parts[1]


def config_value_choices(eff: layer_data.EffectiveConfig, key: str) -> list[str]:
    """Return what a chooser offers for an open-text config leaf.

    Enum leaves carry their choices in the config view.

    Args:
        eff: The effective config.
        key: The leaf, or the pseudo-key `parallel.models` for `/parallel` completion.

    Returns:
        Qualified model routes for a role's model, the selectors for `parallel.models`, else [].
    """
    if key == "parallel.models":
        return selector_choices(eff.config)
    if model_picker_role(key) is not None:
        return sorted(
            f"{provider}/{model}"
            for provider in eff.config.providers
            for model in provider_model_choices(eff.config, provider)
        )
    return []
