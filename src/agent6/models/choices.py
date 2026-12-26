# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The values a config leaf can take when the schema alone cannot say, and the pickers' rows.

The config editors, web completion routes and Tab completion share the same model
IDs and `/parallel` selectors.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Callable
from typing import Any, get_args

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
from agent6.models import cache, registry
from agent6.sessions import manifest as sessions_manifest


@dataclasses.dataclass(frozen=True, slots=True)
class Row:
    """One row of a composer's picker.

    Attributes:
        value: What a pick of the row gives its flag; "" on the row that adds no flag.
        label: What the list shows.
    """

    value: str
    label: str


@dataclasses.dataclass(frozen=True, slots=True)
class Picks:
    """What the pickers of one place give the next execution's flags; "" adds no flag.

    Attributes:
        preset: The preset.
        model: The role or the `provider/model`.
        effort: The reasoning effort.
    """

    preset: str = ""
    model: str = ""
    effort: str = ""

    @property
    def effort_flag(self) -> kinds.EffortSetting | None:
        """The effort as `--effort` hands it on; None for no pick."""
        levels: tuple[kinds.EffortSetting, ...] = get_args(kinds.EffortSetting)
        return next((level for level in levels if level == self.effort), None)

    def over(self, other: Picks) -> Picks:
        """Return these picks, with the other ones where these hold none."""
        return Picks(
            self.preset or other.preset, self.model or other.model, self.effort or other.effort
        )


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


def role_route(cfg: config_model.Config, role: str) -> str:
    """Return the `provider/model` a role runs, or "" when neither it nor the default names one."""
    rm = cfg.models.resolve(role)
    return f"{rm.provider}/{rm.model}" if rm is not None else ""


def added_roles(cfg: config_model.Config) -> dict[str, str]:
    """Return the `provider/model` of each role the operator added, by role, sorted."""
    added = (role for role in cfg.models.roles if role not in kinds.BUILTIN_ROLES)
    return {role: role_route(cfg, role) for role in added}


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


def default_label(name: str, *, recorded: bool = False) -> str:
    """Return the label of a picker's no-flag entry, such as `no_review (config default)`.

    Args:
        name: What the entry runs under; "" reads as `none`.
        recorded: A resume replays the run's recorded choice.

    Returns:
        The label.
    """
    return f"{name or 'none'} ({'as recorded' if recorded else 'config default'})"


def _resumed(session_dir: pathlib.Path | None) -> sessions_manifest.SessionManifest | None:
    """Return the record a resume replays; None for a new session and for one no resume reads."""
    if session_dir is None:
        return None
    try:
        record = sessions_manifest.read_manifest(session_dir)
        record.session_mode()
    except sessions_manifest.ManifestError:
        return None
    return record


def _next_config(
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
    preset: str,
    record: sessions_manifest.SessionManifest | None,
) -> config_model.Config | None:
    """Return the config a next execution loads, under the picked preset or the recorded one.

    Args:
        cwd: The session's directory.
        config_paths: The `--config` files in command-line order.
        preset: The picked preset, or "".
        record: The record it replays; None for a new session.

    Returns:
        The config, or None when it does not load.
    """
    under = preset or (record.harness.ranked_preset if record is not None else "")
    try:
        return layer.load_effective(cwd, config_paths, preset=under).config
    except validation.ConfigError:
        return None


def resume_preset_label(
    cwd: pathlib.Path, config_paths: tuple[pathlib.Path, ...], session_dir: pathlib.Path | None
) -> str:
    """Return the label of the preset entry that adds no flag.

    The recorded preset is replayed; an unreadable manifest names the config's choice.

    Args:
        cwd: The hub's directory.
        config_paths: The `--config` files in command-line order.
        session_dir: The session to resume; None for a new one.

    Returns:
        The label.
    """
    if (record := _resumed(session_dir)) is not None:
        return default_label(record.harness.preset, recorded=True)
    return default_label(default_preset(cwd, config_paths))


def model_rows(
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
    *,
    mode: str = "run",
    preset: str = "",
    picked: str = "",
    session_dir: pathlib.Path | None = None,
) -> list[Row]:
    """Return the `model` picker's rows for a new session or a resume.

    Args:
        cwd: The hub's directory.
        config_paths: The `--config` files in command-line order.
        mode: The mode of a new session; a resume keeps the recorded one.
        preset: The picked preset; "" for the recorded one, else the config's.
        picked: The picked role or `provider/model`. One that the config can run joins the rows
            that lack it: a built-in role, or a model that no listing names.
        session_dir: The session to resume; None for a new one.

    Returns:
        What runs without a flag, then the roles the operator added, then every `provider/model`.
        A config that does not load leaves the first row alone.
    """
    record = _resumed(session_dir)
    cfg = _next_config(cwd, config_paths, preset, record)
    first = Row("", _model_default(cfg, record, mode))
    if cfg is None:
        return [first]
    roles, routes = added_roles(cfg), set(route_choices(cfg))
    if picked in cfg.models.roles:
        roles[picked] = role_route(cfg, picked)
    elif "/" in picked and picked.partition("/")[0] in cfg.providers:
        routes.add(picked)
    return [
        first,
        *(Row(role, f"{role} ({route or 'none'})") for role, route in sorted(roles.items())),
        *(Row(route, route) for route in sorted(routes)),
    ]


def _driver_route(
    cfg: config_model.Config | None, record: sessions_manifest.SessionManifest | None, mode: str
) -> str:
    """Return the `provider/model` an execution runs when no flag names one.

    Args:
        cfg: The config it loads; None when that does not load.
        record: The record it replays; None for a new session.
        mode: The mode of a new session.

    Returns:
        The recorded route, else the config's for the mode, or "" when neither names one.
    """
    if record is not None and (driver := record.models.driver) is not None:
        return f"{driver.provider}/{driver.model}"
    role = kinds.session_kind(record.mode if record is not None else mode).role
    return role_route(cfg, role) if cfg is not None else ""


def model_values(
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
    *,
    mode: str,
    session_dir: pathlib.Path | None,
    picked: str = "",
) -> tuple[str, dict[str, str]]:
    """Return the model a session's next execution runs, and what can be picked in its place.

    Args:
        cwd: The session's directory.
        config_paths: The `--config` files in command-line order.
        mode: The mode of a session without a record.
        session_dir: The session's record; None before its first execution.
        picked: The role or route picked for the next execution, or "".

    Returns:
        What runs: the pick, else the recorded role when that is not the mode's own, else the
        recorded route, else the config's; "" when none names a model. Then a description of each
        value to pick: the model of each role the operator added, then "" for each route. What
        runs is always one of them; a role the config lacks reads `not in the config`. A recorded
        role that ran another model than the config now gives it reads `MODEL, as recorded`.
    """
    record = _resumed(session_dir)
    cfg = _next_config(cwd, config_paths, "", record)
    ran = record is not None and record.models.driver is not None
    route = _driver_route(cfg, record, mode)
    current = picked or (record.picked_role if record is not None and ran else "") or route
    roles = added_roles(cfg) if cfg is not None else {}
    routes = set(route_choices(cfg)) if cfg is not None else set[str]()
    if "/" in current:
        routes.add(current)
    elif current and current not in roles:
        held = cfg is None or current in cfg.models.roles
        named = role_route(cfg, current) if cfg is not None and held else route
        roles[current] = named if held else "not in the config"
    if not picked and roles.get(current, route) not in (route, "not in the config"):
        roles[current] = f"{route}, as recorded"
    return current, dict(sorted(roles.items())) | dict.fromkeys(sorted(routes), "")


def _replayed_effort(
    record: sessions_manifest.SessionManifest | None, picked: str
) -> kinds.EffortSetting | None:
    """Return the recorded effort that the next execution replays, None where it takes another."""
    return record.recorded_driver.effort if record is not None and not picked else None


def recorded_effort(session_dir: pathlib.Path | None, *, picked: str = "") -> str:
    """Return the effort a session's next execution replays.

    Args:
        session_dir: The session's record; None before its first execution.
        picked: The role or route picked for the next execution, or "".

    Returns:
        The effort, "" when none is recorded or a model is picked.
    """
    return _replayed_effort(_resumed(session_dir), picked) or ""


def _model_default(
    cfg: config_model.Config | None, record: sessions_manifest.SessionManifest | None, mode: str
) -> str:
    """Return the label of the `model` row that adds no flag.

    Args:
        cfg: The effective config; None when it does not load.
        record: The record a resume replays; None for a new session.
        mode: The mode of a new session.

    Returns:
        The recorded model, behind the recorded role when that is not the mode's own; without a
        recorded model, the config's.
    """
    route = _driver_route(cfg, record, mode)
    if record is None or record.models.driver is None:
        return default_label(route)
    if not (role := record.picked_role):
        return default_label(route, recorded=True)
    if cfg is not None and role not in cfg.models.roles:
        return f"{role} (not in the config)"
    return f"{role} ({route}, as recorded)"


def effort_rows(
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
    *,
    mode: str = "run",
    preset: str = "",
    model: str = "",
    session_dir: pathlib.Path | None = None,
) -> list[Row]:
    """Return the `effort` picker's rows for a new session or a resume.

    Args:
        cwd: The hub's directory.
        config_paths: The `--config` files in command-line order.
        mode: The mode of a new session; a resume keeps the recorded one.
        preset: The picked preset; "" for the recorded one, else the config's.
        model: The picked role or `provider/model`, which picks the effort anew; "" for none.
        session_dir: The session to resume; None for a new one.

    Returns:
        The effort that runs without a flag, then every effort a flag takes. A config that does
        not load leaves the first row alone.
    """
    record = _resumed(session_dir)
    cfg = _next_config(cwd, config_paths, preset, record)
    first = Row("", _effort_default(cfg, record, mode, model))
    levels = get_args(kinds.EffortSetting) if cfg is not None else ()
    return [first, *(Row(level, level) for level in levels)]


def _effort_default(
    cfg: config_model.Config | None,
    record: sessions_manifest.SessionManifest | None,
    mode: str,
    model: str,
) -> str:
    """Return the label of the `effort` row that adds no flag.

    Args:
        cfg: The effective config; None when it does not load.
        record: The record a resume replays; None for a new session.
        mode: The mode of a new session.
        model: The picked role or `provider/model`, or "".

    Returns:
        The recorded effort while no model is picked; else what the config resolves for the pick,
        the record or the mode, `auto` where agent6 sends none and `none` where nothing resolves.
    """
    if (effort := _replayed_effort(record, model)) is not None:
        return default_label(effort, recorded=True)
    own = kinds.session_kind(record.mode if record is not None else mode).role
    driver = record.recorded_driver if record is not None else kinds.SessionDriver(own)
    try:
        if cfg is None:
            return default_label("")
        if model:
            driver = cfg.selected_driver(own, model)
        runs = cfg.with_session_driver(own, driver)
    except validation.ConfigError:
        return default_label("")
    return default_label(registry.model_effort(runs, runs.models.resolve(own)) or "auto")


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
        key: The leaf, or a pseudo-key: `parallel.models` for `/parallel` completion,
            `review.reviewers.model` for the model of a reviewer to add.

    Returns:
        Qualified model routes for a role's model, after the roles the operator added for a
        reviewer's; the selectors for `parallel.models`; else [].
    """
    if key == "parallel.models":
        return selector_choices(eff.config)
    reviewer = key == "review.reviewers.model"
    if not reviewer and model_picker_role(key) is None:
        return []
    routes = sorted(
        f"{provider}/{model}"
        for provider in eff.config.providers
        for model in provider_model_choices(eff.config, provider)
    )
    return [*added_roles(eff.config), *routes] if reviewer else routes
