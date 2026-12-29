# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The `Config` model: TOML to pydantic at the trust boundary.

Every field has a default and the security-sensitive ones default safe; push, `--force`
and history rewrites have no knob at all. A provider and key, which a run cannot guess,
are checked by `Config.require_runnable` rather than at load, so `config show` always works.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import tomllib
from collections.abc import Callable
from typing import Annotated, Any, Literal, get_args, override

import pydantic

from agent6 import child_env, directive, errors, kinds
from agent6.config import (
    container_config,
    git_config,
    harness_config,
    io,
    model_roles,
    provider_config,
    sandbox_config,
    surface_config,
    validation,
)
from agent6.mcp import redaction
from agent6.providers import wire

_EFFORTS: tuple[kinds.EffortSetting, ...] = get_args(kinds.EffortSetting)


def effort_prefix_refusal(
    selector: str, *, typed: str = "--model", effort: str = "--effort"
) -> str:
    """Return the refusal of a session's selector that has an effort before a colon.

    Args:
        selector: The selector as typed.
        typed: The flag or the command that took it.
        effort: What sets the effort beside it; "" where nothing does.

    Returns:
        The refusal, or "" for a selector without an effort.
    """
    if directive.split_selector(selector.strip())[0] not in _EFFORTS:
        return ""
    way_out = f"; set the effort with {effort}" if effort else ""
    return f"{selector!r}: {typed} takes a role or provider/model{way_out}"


def preset_name(name: str) -> str:
    """Refuse an empty preset selector.

    Args:
        name: The selected name.

    Returns:
        The non-empty name.

    Raises:
        ConfigError: The selector is empty.
    """
    if not name:
        raise validation.ConfigError('preset must not be empty; use "none" to select no preset.')
    return name


class Agent6Section(pydantic.BaseModel):
    """The `[agent6]` table."""

    model_config = validation.MODEL_CONFIG

    config_version: int = pydantic.Field(
        ge=1,
        le=1,
        default=1,
        description="Config schema version; only `1` is accepted.",
    )
    # The injection order and stacking rules live in config.layer_presets.apply_preset.
    preset: Annotated[str, pydantic.AfterValidator(preset_name)] = pydantic.Field(
        default="none",
        description=(
            "The preset this layer selects: `none` (no preset, and lookup stops here), a built-in "
            "(`no_review`, `review`, `deep_review`) or a `[presets.<name>]` table; applies above "
            "the layer that selects it; a more specific layer, `--config FILE` or a flag still "
            "wins; presets never stack"
        ),
    )


class Config(pydantic.BaseModel):
    """The validated effective config, one immutable object per load.

    Frozen at the attribute level only; every derived config goes through a `with_*` copier,
    never in-place mutation.
    """

    model_config = validation.MODEL_CONFIG

    agent6: Agent6Section = pydantic.Field(default_factory=Agent6Section)
    providers: dict[str, provider_config.ProviderEntry] = pydantic.Field(
        default_factory=dict,
        description=(
            "provider endpoints by name (`[providers.<name>]`), referenced by `[models.*]` "
            "roles; names: one or more ASCII letters, digits, `-` or `_`; written by `agent6 "
            "connect`"
        ),
    )
    models: model_roles.ModelsConfig = pydantic.Field(default_factory=model_roles.ModelsConfig)
    sandbox: sandbox_config.SandboxConfig = pydantic.Field(
        default_factory=sandbox_config.SandboxConfig
    )
    container: container_config.ContainerConfig = pydantic.Field(
        default_factory=container_config.ContainerConfig
    )
    git: git_config.GitConfig = pydantic.Field(default_factory=git_config.GitConfig)
    harness: harness_config.HarnessConfig = pydantic.Field(
        default_factory=harness_config.HarnessConfig
    )
    review: harness_config.ReviewConfig = pydantic.Field(
        default_factory=harness_config.ReviewConfig
    )
    compaction: harness_config.CompactionConfig = pydantic.Field(
        default_factory=harness_config.CompactionConfig
    )
    skills: surface_config.SkillsConfig = pydantic.Field(
        default_factory=surface_config.SkillsConfig
    )
    budget: harness_config.BudgetConfig = pydantic.Field(
        default_factory=harness_config.BudgetConfig
    )
    machine: surface_config.MachineConfig = pydantic.Field(
        default_factory=surface_config.MachineConfig
    )
    notify: surface_config.NotifyConfig = pydantic.Field(
        default_factory=surface_config.NotifyConfig
    )
    mcp: sandbox_config.MCPConfig = pydantic.Field(default_factory=sandbox_config.MCPConfig)
    web: surface_config.WebConfig = pydantic.Field(default_factory=surface_config.WebConfig)
    telemetry: surface_config.TelemetryConfig = pydantic.Field(
        default_factory=surface_config.TelemetryConfig
    )

    @pydantic.field_validator("providers", mode="before")
    @classmethod
    def _refuse_old_backend_key(cls, entries: object) -> object:
        """Refuse the old discriminator with the replacement line.

        Args:
            entries: The raw provider table.

        Returns:
            The table unchanged.

        Raises:
            pydantic.ValidationError: Each entry's old key, at that key.
        """
        if validation.is_input_dict(entries):
            validation.refuse_at_keys(
                cls.__name__,
                (
                    (
                        (name, "api_format"),
                        entry["api_format"],
                        f"[providers.{name}] api_format was renamed: backend ="
                        f" {io.format_toml_value(entry['api_format'], dates=True)}",
                    )
                    for name, entry in entries.items()
                    if validation.is_input_dict(entry) and "api_format" in entry
                ),
            )
        return entries

    @pydantic.field_validator("notify", mode="before")
    @classmethod
    def _refuse_old_notify_key(cls, table: object) -> object:
        """Refuse the renamed hook key with the replacement line.

        Args:
            table: The raw `[notify]` table.

        Returns:
            The table unchanged.

        Raises:
            pydantic.ValidationError: The table holds `on_complete`, refused at that key.
        """
        if validation.is_input_dict(table) and "on_complete" in table:
            old = table["on_complete"]
            replacement = io.format_toml_value(old, dates=True)
            why = f"[notify] on_complete was renamed: on_event = {replacement}"
            validation.refuse_at_keys(cls.__name__, [(("on_complete",), old, why)])
        return table

    @pydantic.field_validator("machine", mode="before")
    @classmethod
    def _refuse_moved_machine_notify(cls, table: object) -> object:
        """Refuse the moved `[machine.notify]` table, naming its one replacement.

        Args:
            table: The raw `[machine]` table.

        Returns:
            The table unchanged.

        Raises:
            pydantic.ValidationError: The table holds `notify`, refused at that key.
        """
        if validation.is_input_dict(table) and "notify" in table:
            why = (
                "[machine.notify] moved: set [notify] on_event, the one hook for every notification"
            )
            validation.refuse_at_keys(cls.__name__, [(("notify",), table["notify"], why)])
        return table

    @pydantic.field_validator("providers")
    @classmethod
    def _valid_provider_names(
        cls, entries: dict[str, provider_config.ProviderEntry]
    ) -> dict[str, provider_config.ProviderEntry]:
        """Refuse names the config editors cannot write as one bare key.

        Args:
            entries: The provider entries by name.

        Returns:
            The entries unchanged.

        Raises:
            pydantic.ValidationError: Each name that is empty or not a TOML bare key, at its key.
        """
        refusals = (
            ((name,), entry, why)
            for name, entry in entries.items()
            if (why := provider_config.provider_name_refusal(name))
        )
        validation.refuse_at_keys(cls.__name__, refusals)
        return entries

    @override
    def model_post_init(self, context: Any, /) -> None:
        """Register this config's provider-key variable names with `child_env`.

        A child spawned outside the jail never inherits one, whichever entry point built the
        config.

        Args:
            context: Pydantic's validation context, unused.
        """
        child_env.register_provider_keys(self.provider_key_env_names())

    def provider_key_env_names(self) -> frozenset[str]:
        """Return the `api_key_env` names the configured providers resolve keys from.

        Returns:
            The names; a Claude Code entry holds no key.
        """
        return frozenset(
            e.api_key_env
            for e in self.providers.values()
            if not isinstance(e, provider_config.ClaudeCodeProviderEntry) and e.api_key_env
        )

    @pydantic.model_validator(mode="after")
    def _cross_validate_provider_routing(self, info: pydantic.ValidationInfo) -> Config:
        """Refuse a route naming a provider absent from a non-empty `[providers]`.

        An empty or partial config is valid at load; `require_runnable` checks completeness.

        Args:
            info: Its context is `validation.PART` for a part of a config, whose routes, reviewers
                and judges can name a role or a provider that another part holds.

        Returns:
            The model unchanged.

        Raises:
            ValueError: A reviewer naming an unknown role or an unknown provider.
            pydantic.ValidationError: A role's route naming an unknown provider, refused at its
                `model`; an invalid judge selector, a judge route whose backend has no field for
                the reviewer's temperature, or an oversized judge roster, refused at
                `harness.parallel.judges`.
        """
        known = ", ".join(sorted(self.providers)) or "(none)"

        def unknown(key: str, rm: harness_config.RoleModel) -> str:
            return (
                f"{key} = {f'{rm.provider}/{rm.model}'!r} but"
                f" [providers.{rm.provider}] is not configured."
                f" Known providers: {known}."
            )

        whole = info.context != validation.PART
        routed = whole and bool(self.providers)
        configured = self.models.configured().items() if routed else ()
        validation.refuse_at_keys(
            type(self).__name__,
            [
                (
                    ("models", role, "model"),
                    f"{rm.provider}/{rm.model}",
                    unknown(f"models.{role}.model", rm),
                )
                for role, rm in configured
                if rm.provider not in self.providers
            ],
        )
        for index, entry in enumerate(self.review.reviewers):
            key = f"review.reviewers.{index}.model"
            # At the root: the reviewers array is one entry in the file, so dropping
            # one model would drop every reviewer.
            if whole and entry.role not in self.models.roles:
                raise ValueError(f"{key}: {self._no_such_role(entry.role)}")
            rm = self.models.resolve_reviewer(entry)
            if routed and rm is not None and rm.provider not in self.providers:
                raise ValueError(unknown(key, rm))
        try:
            for selector, _ in self.harness.parallel.judge_counts():
                if whole and selector not in self.models.roles:
                    self._selected_route(selector)  # refuses an effort prefix child_settings takes
                    # Ranking resolves the judge as a child, with the reviewer's temperature.
                    self.child_settings(selector, own="reviewer")
        except validation.ConfigError as exc:
            judges = ("harness", "parallel", "judges")
            validation.refuse_at_keys(
                type(self).__name__, [(judges, self.harness.parallel.judges, str(exc))]
            )
        return self

    @pydantic.model_validator(mode="after")
    def _check_temperatures(self) -> Config:
        """Refuse unsupported temperatures at the keys that supply them.

        Returns:
            The model unchanged.
        """
        refusals: list[validation.Refusal] = []
        for role, entry in self.models.roles.items():
            rm = self.models.resolve(role)
            if rm is None or entry is None:
                continue
            source = self.models.source_role(role, "temperature")
            if refusal := self._temperature_refusal(
                rm.provider, rm.temperature, rm.level, ("models", source), f"models.{role}"
            ):
                refusals.append(refusal)
        for index, entry in enumerate(self.review.reviewers):
            rm = self.models.resolve_reviewer(entry)
            if rm is None:
                continue
            source = self.models.source_role(entry.role, "temperature")
            if refusal := self._temperature_refusal(
                rm.provider,
                rm.temperature,
                rm.level,
                ("models", source),
                f"review.reviewers.{index}",
            ):
                refusals.append(refusal)
        validation.refuse_at_keys(type(self).__name__, refusals)
        return self

    def _temperature_refusal(
        self,
        provider: str,
        value: float | None,
        effort: kinds.EffortLevel | None,
        holder: tuple[str | int, ...],
        target: str,
    ) -> validation.Refusal | None:
        if value is None or provider not in self.providers:
            return None
        entry = self.providers[provider]
        backend = entry.backend
        path = (*holder, "temperature")
        source = f'{".".join(map(str, path))} = {value} reaches {target} on backend "{backend}"'
        if "temperature" not in kinds.SETTING_WIRE_PATHS.get(backend, {}):
            why = (
                f"{source}, which has no temperature field; remove it, or set it only on roles "
                "whose provider takes it"
            )
            return path, value, why
        if entry.backend == "anthropic" and effort not in (None, "off"):
            taken = wire.taken_settings(backend, entry.extra_body)
            if taken.isdisjoint(("effort", "temperature")):
                why = f'{source}, where effort = "{effort}" enables thinking. Remove temperature.'
                return path, value, why
        return None

    @pydantic.model_validator(mode="after")
    def _model_git_control_needs_git_writes(self) -> Config:
        """Refuse `git.control = "model"` beside `protect_git = "on"`: the model must write .git.

        Returns:
            The model unchanged.

        Raises:
            pydantic.ValidationError: Both are set, refused at `git.control`.
        """
        if self.git.control == "model" and self.sandbox.protect_git == "on":
            why = (
                'git.control = "model" needs the model to write .git;'
                ' set sandbox.protect_git = "auto" or "off" (or keep control = "agent6").'
            )
            control = (("git", "control"), self.git.control, why)
            validation.refuse_at_keys(type(self).__name__, [control])
        return self

    @property
    def protects_git(self) -> bool:
        """Whether `.git` is kept from the model: `on`, or `auto` unless the model controls git."""
        word = self.sandbox.protect_git
        return word == "on" or (word == "auto" and self.git.control != "model")

    def offers_web_search(self, mode: str) -> bool:
        """Return whether the mode's own turns offer the provider's hosted web search.

        Args:
            mode: The session mode.

        Returns:
            True for run and ask when the worker's provider entry sets `web_search`.
        """
        worker = self.models.resolve("worker") if mode in ("run", "ask") else None
        entry = self.providers.get(worker.provider) if worker is not None else None
        return entry is not None and entry.web_search

    @pydantic.model_validator(mode="after")
    def _env_lists_exclude_provider_keys(self) -> Config:
        """Refuse a `pass_env` or `machine.allowed_env` naming a provider's `api_key_env`.

        The invariant lives here so a direct config edit cannot bypass it; `mcp add`
        pre-checks the same rule for an earlier refusal.

        Returns:
            The model unchanged.

        Raises:
            pydantic.ValidationError: A list names a provider key, refused at that list's key.
        """
        keys = self.provider_key_env_names()
        lists: list[tuple[tuple[str, ...], tuple[str, ...], str]] = [
            (("mcp", "servers", name, "pass_env"), srv.pass_env, "an MCP server")
            for name, srv in self.mcp.servers.items()
        ]
        lists.append((("machine", "allowed_env"), self.machine.allowed_env, "a machine's tool"))
        lists.append((("notify", "pass_env"), self.notify.pass_env, "the notify hook"))
        lists.append((("sandbox", "pass_env"), self.sandbox.pass_env, "a sandboxed command"))
        refusals: list[validation.Refusal] = []
        for path, names, who in lists:
            where = f"[{'.'.join(path[:-1])}].{path[-1]}"
            if leaked := sorted(keys.intersection(names)):
                variables = "env var" if len(leaked) == 1 else "env vars"
                why = (
                    f"{where} names provider API key {variables} {', '.join(leaked)};"
                    f" agent6 never passes a provider key to {who}."
                )
                refusals.append((path, names, why))
        validation.refuse_at_keys(type(self).__name__, refusals)
        return self

    @pydantic.model_validator(mode="after")
    def _check_review_model_quorum(self) -> Config:
        """Refuse a blocking threshold the resolved reviewer routes cannot reach.

        Returns:
            The validated config.

        Raises:
            ValueError: Too few distinct provider/model routes can block.
        """
        if self.review.block_on == "model_quorum":
            roster = self.review.reviewers or (harness_config.ReviewerConfig(focus="security"),)
            resolved = [self.models.resolve_reviewer(entry) for entry in roster]
            routes = {(rm.provider, rm.model) for rm in resolved if rm is not None}
            required = self.review.min_blocking_models
            if len(routes) < required:
                raise ValueError(
                    f"review.block_on='model_quorum' with min_blocking_models={required} "
                    f"needs >= {required} distinct provider/model routes; resolved {len(routes)}. "
                    "Set review.reviewers to distinct routes, or use block_on='any'."
                )
        return self

    def with_budget_overrides(
        self,
        *,
        max_usd: float | None = None,
        max_tokens_fallback: int | None = None,
        max_plan_points: float | None = None,
    ) -> Config:
        """Return a copy with the per-run budget flags applied.

        Args:
            max_usd: The `--max-usd` value, or None to keep the config's.
            max_tokens_fallback: The `--max-tokens-fallback` value, or None.
            max_plan_points: The `--max-plan-points` value, or None.

        Returns:
            The config with the given caps; self when none is given.
        """
        if max_usd is None and max_tokens_fallback is None and max_plan_points is None:
            return self
        data = self.model_dump(mode="python")
        budget = data.setdefault("budget", {})
        if max_usd is not None:
            budget["max_usd"] = max_usd
        if max_tokens_fallback is not None:
            budget["max_tokens_fallback"] = max_tokens_fallback
        if max_plan_points is not None:
            budget["max_plan_points"] = max_plan_points
        return self._validated_copy(data)

    def model_route(self, spec: str) -> kinds.ModelRoute:
        """Resolve a provider/model selector at its first slash.

        Args:
            spec: The selector as typed.

        Returns:
            The configured provider and model id.

        Raises:
            ConfigError: The selector lacks a provider or model, or the provider is unknown.
        """
        try:
            route = validation.model_route(spec.strip())
        except ValueError as exc:
            raise validation.ConfigError(
                f"{spec!r}: name the provider as provider/model{self._provider_choices()}."
            ) from exc
        if route.provider not in self.providers:
            raise validation.ConfigError(
                f"{spec!r}: unknown provider {route.provider!r}{self._provider_choices()}."
            )
        return route

    def _provider_choices(self) -> str:
        """Return the end of a selector's refusal: the providers to name, or how to add one."""
        if not self.providers:
            return ": none is configured, run `agent6 connect`"
        return f" (configured providers: {', '.join(sorted(self.providers))})"

    def _selected_route(self, selector: str) -> kinds.ModelRoute:
        """Resolve a session's, a child's or a judge's selector that is no role of this config.

        Args:
            selector: The selector without an effort: a word with a slash is a route.

        Returns:
            The configured provider and model id.

        Raises:
            ConfigError: A word without a slash, which names no role, or an unusable route.
        """
        if "/" in selector:
            return self.model_route(selector)
        raise validation.ConfigError(self._no_such_role(selector))

    def _no_such_role(self, word: str) -> str:
        """Return the refusal of a word that names no role, which lists the roles that exist."""
        # As typed, except for a character no terminal shows.
        typed = json.dumps(word, ensure_ascii=not word.isprintable())
        return (
            f"{typed}: no such role (roles: {', '.join(self.models.roles)}); name a model as"
            f" provider/model{self._provider_choices()}"
        )

    def role_settings(self, role: str) -> kinds.ModelSettings:
        """Return a role's resolved settings together.

        Args:
            role: The role.

        Returns:
            The settings.

        Raises:
            ConfigError: The role resolves to no route.
        """
        resolved = self.models.resolve(role)
        if resolved is None:
            raise validation.ConfigError(
                f"models.{role}: no model route; set models.default.model or models.{role}.model."
            )
        return resolved.settings

    def child_settings(
        self, selector: str | None, *, own: kinds.BuiltinRole = "worker"
    ) -> kinds.ModelSettings | None:
        """Resolve one child selector, the grammar `run --parallel`, `/parallel` and the tool share.

        Args:
            selector: None or "" for the worker's own settings, unchanged; a role of this
                config, built in or added, for that role's settings together; a word with a
                slash for a `provider/model` route run with the own role's other settings. A
                model named like a role is written `provider/reviewer`. Prefix either selector
                with `EFFORT:` to replace just the effort, `auto:` for the backend's choice.
            own: The role a `provider/model` runs as: the reviewer for a judge.

        Returns:
            The child's complete settings, or None for the worker's own.

        Raises:
            ConfigError: The prefix is invalid, a word names no role, no route resolves, or the
                route cannot take the own role's temperature.
        """
        text = (selector or "").strip()
        if not text:
            return None
        prefix, name = directive.split_selector(text)
        # Select a fixed literal: the Claude Code backend uses it as an argv element.
        effort = next((word for word in _EFFORTS if word == prefix), None)
        if prefix is not None and (
            effort is None or not name or name.isdecimal() or ":" in name.partition("/")[0]
        ):
            raise validation.ConfigError(
                f"{text!r}: use EFFORT:role or EFFORT:provider/model, not a prefixed count."
                f" EFFORT: {', '.join(_EFFORTS)}"
            )
        if name in self.models.roles:
            settings = self.role_settings(name)
            source = self.models.source_role(name, "temperature")
        else:
            route = self._selected_route(name)
            source = self.models.source_role(own, "temperature")
            settings = dataclasses.replace(self.models.effective(own).settings, route=route)
        return self._checked_settings(settings, effort, source, text)

    def child_role(self, selector: str | None, *, own: kinds.BuiltinRole = "worker") -> str:
        """Return the role whose keys `child_settings` reads for a selector.

        Args:
            selector: The child's selector; None or "" for the worker's own settings.
            own: The role a `provider/model` runs as.

        Returns:
            The role it names, without an effort before the colon; for `worker`, a
            `provider/model` and no selector, the role that drives this config's own role.
        """
        _, name = directive.split_selector((selector or "").strip())
        return self.models.driver_role(name if name in self.models.roles else own)

    def _checked_settings(
        self,
        settings: kinds.ModelSettings,
        effort: kinds.EffortSetting | None,
        source: str,
        target: str,
    ) -> kinds.ModelSettings:
        """Return the settings at an effort, once their backend takes the temperature.

        Args:
            settings: The resolved settings.
            effort: The effort in place of theirs; None keeps theirs.
            source: The role that supplies the temperature.
            target: What the refusal says the temperature reaches.

        Returns:
            The complete settings.

        Raises:
            ConfigError: The route cannot take the temperature.
        """
        if effort is not None:
            settings = dataclasses.replace(settings, effort=None if effort == "auto" else effort)
        route, temperature = settings.route, settings.temperature
        if refusal := self._temperature_refusal(
            route.provider, temperature, settings.effort, ("models", source), target
        ):
            raise validation.ConfigError(refusal[2])
        return settings

    def selected_driver(
        self, own: kinds.BuiltinRole, selector: str, *, effort_flag: bool = True
    ) -> kinds.SessionDriver:
        """Resolve a `--model` selector to what drives the session or the review of one.

        Args:
            own: The role that drives the session's mode, or the reviewer.
            selector: A role of this config, built in or added; or a word with a slash for a
                `provider/model` that the own role runs. A model named like a role is written
                `provider/reviewer`.
            effort_flag: Whether the command also takes `--effort`, which the refusal names.

        Returns:
            The named role on its own model, or the own role on the route.

        Raises:
            ConfigError: An effort before a colon, a word that names no role, or an unusable
                route.
        """
        if refusal := effort_prefix_refusal(selector, effort="--effort" if effort_flag else ""):
            raise validation.ConfigError(refusal)
        name = selector.strip()
        if name in self.models.roles:
            return kinds.SessionDriver(name)
        return kinds.SessionDriver(own, self._selected_route(name))

    def with_session_driver(self, own: kinds.BuiltinRole, driver: kinds.SessionDriver) -> Config:
        """Return a copy that a session's driver runs; its other roles stay as they are.

        Args:
            own: The role that drives the session's mode.
            driver: The role whose ten keys it takes, and the model and the effort in place of
                the role's.

        Returns:
            The config with the own role's entry replaced.

        Raises:
            RecordedChoiceError: The config has no such role.
            ConfigError: No route resolves, or the route cannot take the role's temperature.
        """
        if driver.role == own:
            cfg = self.with_model_route(own, driver.route) if driver.route else self
            return cfg.with_model_effort(own, driver.effort) if driver.effort else cfg
        if driver.role not in self.models.roles:
            raise validation.RecordedChoiceError(
                f'the session runs as the role "{driver.role}", and the config has no such role'
                f" (roles: {', '.join(self.models.roles)}). Pass --model SELECTOR, or add the"
                f" role: agent6 model {driver.role} PROVIDER/MODEL"
            )
        settings = self.role_settings(driver.role)
        if driver.route is not None:
            settings = dataclasses.replace(settings, route=driver.route)
        source = self.models.source_role(driver.role, "temperature")
        settings = self._checked_settings(settings, driver.effort, source, driver.role)
        return self.with_model_settings(own, settings, driver_role=driver.role)

    def with_model_settings(
        self,
        role: kinds.BuiltinRole,
        settings: kinds.ModelSettings | None,
        *,
        driver_role: str = "",
    ) -> Config:
        """Return a copy whose role runs the settings as selected, inheriting nothing.

        Args:
            role: The role.
            settings: The settings to run; None keeps the role as it is.
            driver_role: The role that names those settings; "" for the role itself.

        Returns:
            The config with the role's entry replaced, or self for None.
        """
        if settings is None:
            return self
        models = self.models.with_driver(role, settings, driver_role=driver_role or role)
        return self.model_copy(update={"models": models})

    def _validated_copy(self, data: dict[str, Any]) -> Config:
        """Validate non-model changes against the roster's defaults.

        Args:
            data: A config dump with changes outside `models`.

        Returns:
            The validated copy with the same driver.
        """
        if self.models is self.models.baseline:
            return Config.model_validate(data)
        data["models"] = self.models.baseline
        return Config.model_validate(data).model_copy(update={"models": self.models})

    def with_model_route(self, role: kinds.BuiltinRole, route: kinds.ModelRoute) -> Config:
        """Return a copy whose role runs a route, keeping the role's effort and temperature.

        Args:
            role: The role.
            route: The provider and model.

        Returns:
            The config with the role rerouted.

        Raises:
            ConfigError: The rerouted config fails validation.
        """
        return self._with_role_leaf(role, "model", f"{route.provider}/{route.model}")

    def with_model_effort(self, role: kinds.BuiltinRole, effort: kinds.EffortSetting) -> Config:
        """Return a copy whose role runs at an effort, keeping the role's route and temperature.

        Args:
            role: The role.
            effort: The reasoning effort.

        Returns:
            The config with the role's effort set.

        Raises:
            ConfigError: The config with the new effort fails validation.
        """
        return self._with_role_leaf(role, "effort", effort)

    def _with_role_leaf(self, role: kinds.BuiltinRole, leaf: str, value: str) -> Config:
        """Return a copy with one leaf of a role's entry set; its unset leaves still inherit."""
        base = getattr(self.models, role)
        entry = base.model_dump(mode="python", exclude_unset=True) if base is not None else {}
        entry[leaf] = value
        data = self.model_dump(mode="python")
        data.setdefault("models", {})[role] = entry
        return validate_config(data, source=f"(config with models.{role}.{leaf} = {value!r})")

    def with_sandbox_overrides(
        self,
        *,
        disable_sandbox: bool = False,
        auto_approve: bool = False,
        no_commands: bool = False,
    ) -> Config:
        """Return a copy with the per-invocation sandbox flags applied.

        Every flag is operator-supplied; the model reaches none of them.

        Args:
            disable_sandbox: Force `sandbox.isolation = "none"`.
            auto_approve: Turn `run_commands` `ask` and `auto` into `allow` and every MCP
                server's `approve` too; a configured `deny` stays, since a flag never grants
                what the standing policy denied.
            no_commands: Pin `run_commands` to `deny`; tightening needs no permission.

        Returns:
            The config with the flags applied; self when none is set.
        """
        if not disable_sandbox and not auto_approve and not no_commands:
            return self
        data = self.model_dump(mode="python")
        sandbox = data.setdefault("sandbox", {})
        if disable_sandbox:
            sandbox["isolation"] = "none"
        if auto_approve and self.sandbox.run_commands != "deny":
            sandbox["run_commands"] = "allow"
        if auto_approve:
            for server in data.get("mcp", {}).get("servers", {}).values():
                server["approve"] = "allow"
        if no_commands:
            sandbox["run_commands"] = "deny"
        return self._validated_copy(data)

    def with_git_auto_init(self) -> Config:
        """Return a copy whose `git.auto_init` is true: `--git-init`, for one start."""
        if self.git.auto_init:
            return self
        return self.model_copy(update={"git": self.git.model_copy(update={"auto_init": True})})

    def with_verify_command(self, argv: tuple[str, ...]) -> Config:
        """Return a copy whose `harness.verify.command` is the argv, `()` for a gateless run.

        Runs never write config: the operator is shown what was picked and can pin it.

        Args:
            argv: The gate command.

        Returns:
            The config with the gate set.
        """
        data = self.model_dump(mode="python")
        data["harness"]["verify"]["command"] = list(argv)
        return self._validated_copy(data)

    def with_setup_command(self, argv: tuple[str, ...] | Literal["auto"]) -> Config:
        """Return a copy whose `git.worktree.setup_command` is the argv AGENTS.md states.

        Args:
            argv: The setup command, or `auto` to carry a start's unresolved value.

        Returns:
            The config with the setup command set.
        """
        data = self.model_dump(mode="python")
        data["git"]["worktree"]["setup_command"] = argv if argv == "auto" else list(argv)
        return self._validated_copy(data)

    def cleartext_credential_endpoints(
        self, *, with_headers: frozenset[str] = frozenset()
    ) -> tuple[str, ...]:
        """Return the endpoints that send a credential over plain http off loopback.

        Args:
            with_headers: Names of MCP servers with private headers.

        Returns:
            `[table] url` labels for the run-entry warning: every provider, and each MCP server
            a run starts.
        """
        out: list[str] = []
        for name, entry in sorted(self.providers.items()):
            if (
                not isinstance(entry, provider_config.ClaudeCodeProviderEntry)
                and sandbox_config.is_cleartext_url(entry.base_url)
                and entry.auth_style != "none"
                and not sandbox_config.is_loopback_url(entry.base_url)
            ):
                out.append(f"[providers.{name}] {entry.base_url}")
        for name, srv in sorted(self.mcp.enabled_servers.items()):
            if (
                (srv.token_env or name in with_headers)
                and sandbox_config.is_cleartext_url(srv.url)
                and not sandbox_config.is_loopback_url(srv.url)
            ):
                out.append(f"[mcp.servers.{name}] {redaction.display_url(srv.url)}")
        return tuple(out)

    def with_mcp_approval_clamped(self) -> Config:
        """Return a copy with each configured server's `approve` set to `ask`."""
        if not any(server.approve == "allow" for server in self.mcp.servers.values()):
            return self
        data = self.model_dump(mode="python")
        for server in data["mcp"]["servers"].values():
            server["approve"] = "ask"
        return self._validated_copy(data)

    def with_run_commands_clamped(self) -> Config:
        """Clamp `sandbox.run_commands` from `allow` or `auto` to `ask` for an interactive mode.

        Ask and plan run with the operator present, often outside a repo, so nothing runs
        unwatched; `deny` stays, since a run never loosens a boundary the operator set.

        Returns:
            The clamped config; self when nothing changes.
        """
        if self.sandbox.run_commands not in ("allow", "auto"):
            return self
        data = self.model_dump(mode="python")
        data.setdefault("sandbox", {})["run_commands"] = "ask"
        return self._validated_copy(data)

    def with_workspace_unprotected(self) -> Config:
        """Return a copy whose `sandbox.protect_workspace` is `off`: a setup command has to write.

        Returns:
            The config of an execution whose commands can write its workspace.
        """
        data = self.model_dump(mode="python")
        data.setdefault("sandbox", {})["protect_workspace"] = "off"
        return self._validated_copy(data)

    def with_hidden_in_checkout(self, origin: pathlib.Path, checkout: pathlib.Path) -> Config:
        """Hide each `sandbox.hide_paths` entry under origin at its path under checkout too.

        A worktree holds its own copy of every tracked file, so an entry named by its path
        in the originating repository hides nothing there on its own.

        Args:
            origin: The repository the entries name.
            checkout: The worktree whose copies are hidden as well.

        Returns:
            The widened config; self when no entry lies under origin.
        """
        origin, checkout = origin.resolve(), checkout.resolve()
        added = [
            str(checkout / resolved.relative_to(origin))
            for resolved in (pathlib.Path(entry).resolve() for entry in self.sandbox.hide_paths)
            if resolved != origin and resolved.is_relative_to(origin)
        ]
        if not added:
            return self
        data = self.model_dump(mode="python")
        data.setdefault("sandbox", {})["hide_paths"] = list(
            dict.fromkeys((*self.sandbox.hide_paths, *added))
        )
        return self._validated_copy(data)

    def require_runnable(self, role: kinds.BuiltinRole = "worker") -> None:
        """Refuse unless the role can run: a provider exists and the role resolves onto one.

        Each message names the command that fixes the gap, or the key of the role that runs. A
        verify command is not required; `agent6.tools.verify_infer` infers one.

        Args:
            role: The role the command uses.

        Raises:
            ConfigError: No provider, no model for the role, or the model's provider is
                unknown.
        """
        if not self.providers:
            raise validation.ConfigError(
                "No providers configured. Run `agent6 connect` to add one"
                " (stored in your global config), or add a [providers.*]"
                " block to the per-repo config."
            )
        if self.models.default is None or not self.models.default.model:
            legacy = (
                " [models.worker] is an optional override, not the default;"
                " rename [models.worker] to [models.default] to keep it as the baseline."
                if self.models.worker is not None and self.models.worker.model
                else ""
            )
            raise validation.ConfigError(
                "No models.default.model configured. Run `agent6 model default PROVIDER/MODEL`"
                ' or add a [models.default] block with model = "PROVIDER/MODEL".' + legacy
            )
        rm = self.models.resolve(role)
        assert rm is not None  # default supplies every role's route
        if rm.provider not in self.providers:
            known = ", ".join(sorted(self.providers)) or "(none)"
            raise validation.ConfigError(
                f"models.{self.models.driver_role(role)}.model ="
                f" {f'{rm.provider}/{rm.model}'!r} but [providers.{rm.provider}]"
                f" is not configured. Known providers: {known}."
            )


# pydantic's own message for a missing discriminator names neither the key nor its values.
_MISSING_BACKEND = (
    'set backend = "anthropic", "openai", "chatgpt", "responses" or "claude_code"'
    " (see docs/config.md)"
)


_REMOVED_INFER = (
    'removed config key; harness.verify.command = "auto" infers the gate, [] runs gateless'
)
_REMOVED_SETTLED = (
    "removed config key; a run ends when the model finishes, when you stop it, or at a limit"
)
# A key an earlier release accepted, and what to write instead.
REPLACED_KEYS = {
    "compaction.summarise_at_chars": "renamed config key; use compaction.summarize_at_chars",
    "compaction.task_checkoff": "moved config key; use models.default.task_checkoff",
    "context": (
        "rename the context table to [compaction]; keep its keys and values, but for"
        " summarise_at_chars use compaction.summarize_at_chars and for task_checkoff use"
        " models.default.task_checkoff"
    ),
    "git.auto_prune": "renamed config key; use git.auto_delete_branch",
    "git.commit.checkpoint": "moved config key; use git.commit.checkpoint_message",
    "git.commit.squash": "moved config key; use git.commit.squash_message",
    "harness.memory_advisory": (
        "removed config key; a passing verify sends no reminder to save a memory"
    ),
    "harness.metric": validation.REMOVED_METRIC,
    "harness.parallel.max_children": "renamed config key; use harness.parallel.concurrency",
    "harness.parallel.max_lanes": "renamed config key; use harness.parallel.concurrency",
    "harness.prompt.decompose": "moved config key; use models.default.decompose",
    "harness.settled_notice_after_turns": (
        "moved config key; use models.default.settled_notice_after_turns"
    ),
    "harness.settled_stop_after": _REMOVED_SETTLED,
    "harness.stagnation_notice_after_s": (
        "moved config key; use models.default.stagnation_notice_after_s"
    ),
    "harness.task_finish_retries": "moved config key; use models.default.task_finish_retries",
    "harness.task_stuck_notice_after_turns": (
        "moved config key; use models.default.task_stuck_notice_after_turns"
    ),
    "harness.verify.infer": _REMOVED_INFER,
    "harness.verify.when": "moved config key; use models.default.verify",
    "harness.verify_at_start": "moved config key; use harness.verify.at_start",
    "harness.verify_command": "moved config key; use harness.verify.command",
    "harness.verify_infer": _REMOVED_INFER,
    "harness.verify_retries": "moved config key; use harness.verify.retries",
    "harness.verify_settled_stop_after": _REMOVED_SETTLED,
    "harness.verify_timeout_s": "moved config key; use harness.verify.timeout_s",
    "harness.verify_when": "moved config key; use models.default.verify",
    "machine.pass_env": "renamed config key; use machine.allowed_env",
    "machine.snapshot_keep": "renamed config key; use machine.keep_snapshots",
    "machine.state_log_keep": "renamed config key; use machine.keep_state_logs",
    "parallel": "moved config table; use [harness.parallel]",
    "preset": "moved config key; use agent6.preset",
    "prompt": "moved config table; use [harness.prompt]",
    "review.max_review_rejections": "renamed config key; use review.max_rejections",
    "review.repo_max_turns": "renamed config key; use review.max_turns",
    "review.scope": (
        "removed config key; every reviewer reads the repository with the tools its run has"
    ),
    "review.trigger": (
        'renamed config key; use review.when ("never", "verify_fail", "finish" or "periodic")'
    ),
    "sandbox.fetch_approved_hosts": "renamed config key; use sandbox.hosts",
    "workspace": "moved config table; use [git.worktree]",
}


def _format_validation_error(
    err: pydantic.ValidationError,
    source: str,
    locate: Callable[[str, str], str | None] | None = None,
) -> str:
    """Render a validation error as one line per issue, with the locator's hint under each.

    Args:
        err: The validation error.
        source: The name of what was validated.
        locate: A function from (dotted leaf, error type) to a hint line, or None.

    Returns:
        The message.
    """
    lines = [f"Config validation failed: {source}"]
    for issue in err.errors():
        loc = io.render_key(provider_config.file_key(issue["loc"]))
        msg = errors.issue_words(issue)
        if issue["type"] == "union_tag_not_found" and loc.startswith("providers."):
            msg = _MISSING_BACKEND
        elif issue["type"] == "extra_forbidden" and loc in REPLACED_KEYS:
            msg = REPLACED_KEYS[loc]
        lines.append(f"  - {loc or '<root>'}: {msg}")
        # An error of the whole config has no key to locate.
        if loc and locate is not None and (where := locate(loc, issue["type"])):
            lines.append(where)
    return "\n".join(lines)


def validate_config(
    raw: dict[str, object],
    *,
    source: str = "<config>",
    locate: Callable[[str, str], str | None] | None = None,
) -> Config:
    """Validate a parsed, possibly layer-merged, config table.

    `load_config` and the layered loader share it, so both surface identical errors.

    Args:
        raw: The table.
        source: The name errors report.
        locate: A function from (dotted leaf, pydantic error type) to a hint naming the
            file and the fix, appended under the error line; or None.

    Returns:
        The validated config.

    Raises:
        ConfigError: Validation failed; the message points at each field.
    """
    try:
        return Config.model_validate(raw)
    except pydantic.ValidationError as exc:
        raise validation.ConfigError(_format_validation_error(exc, source, locate)) from exc


def load_config(path: pathlib.Path) -> Config:
    """Load and validate one TOML config file.

    Args:
        path: The file.

    Returns:
        The validated config.

    Raises:
        ConfigError: The file is missing, unreadable, not TOML, or invalid.
    """
    if not path.is_file():
        raise validation.ConfigError(f"Config file not found: {path}")
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise validation.ConfigError(f"Config file is not valid TOML ({path}): {exc}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise validation.ConfigError(f"Config file cannot be read ({path}): {exc}") from exc
    return validate_config(raw, source=str(path))
