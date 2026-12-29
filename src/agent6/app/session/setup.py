# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Set up what the run and resume lifecycles share.

Sandbox environment detection, the provider-key preflight, the per-invocation budget and
sandbox overrides, and MCP server startup.
"""

from __future__ import annotations

import argparse
import dataclasses
import pathlib
from collections.abc import Iterable
from typing import Any

import pydantic

from agent6 import budget as agent6_budget
from agent6 import child_env, errors, kinds
from agent6.app import reporter as app_reporter
from agent6.app.parallel import launch as child_launch
from agent6.app.session import mcp_roster
from agent6.config import (
    child_snapshot,
    io,
    layer,
    layer_data,
    mcp_secrets,
    provider_config,
    sandbox_config,
    secret_store,
    validation,
)
from agent6.config import model as config_model
from agent6.harness import run_chain
from agent6.models import cache, pricing
from agent6.providers import claude_code, oauth, oauth_mcp, provider_types
from agent6.sandbox import detect, jail_network
from agent6.sessions import event_log, journal_tools
from agent6.tools import (
    git_jail,
    host_gate,
    mcp_catalog,
    mcp_client,
    mcp_http,
    policy,
    target_policy,
)
from agent6.vcs.git import policy as git_policy


def budget_tracker(
    cfg: config_model.Config, *, max_usd: float | None = None
) -> agent6_budget.BudgetTracker:
    """Return a run's meter from `[budget]`; a `--max-usd` flag overrides the cap."""
    return agent6_budget.BudgetTracker(
        max_usd=cfg.budget.max_usd if max_usd is None else max_usd,
        max_plan_points=cfg.budget.max_plan_points,
        providers=cfg.providers,
        allow_plan_overage=cfg.budget.allow_plan_overage,
        max_tokens_fallback=cfg.budget.max_tokens_fallback,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class BudgetOverrides:
    """Hold the per-run budget overrides the `--max-*` flags set.

    Attributes:
        max_usd: The dollar cap.
        max_tokens_fallback: The token cap for an unpriced model.
        max_plan_points: The plan-window cap.
    """

    max_usd: float | None = None
    max_tokens_fallback: int | None = None
    max_plan_points: float | None = None

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> BudgetOverrides:
        """Return the overrides a parsed argv sets."""
        return cls(
            max_usd=getattr(args, "max_usd", None),
            max_tokens_fallback=getattr(args, "max_tokens_fallback", None),
            max_plan_points=getattr(args, "max_plan_points", None),
        )

    def apply(self, cfg: config_model.Config) -> config_model.Config:
        """Return the config with these overrides applied.

        Args:
            cfg: The loaded config.

        Returns:
            The config with each set flag's cap.

        Raises:
            ConfigError: A flag's value fails validation, named by the flag the operator typed.
        """
        try:
            return cfg.with_budget_overrides(
                max_usd=self.max_usd,
                max_tokens_fallback=self.max_tokens_fallback,
                max_plan_points=self.max_plan_points,
            )
        except pydantic.ValidationError as exc:
            raise validation.ConfigError(self._flag_error(exc)) from exc

    def argv(self) -> list[str]:
        """Return these overrides as the flags that set them, for a detached resume to carry."""
        out: list[str] = []
        if self.max_usd is not None:
            out += ["--max-usd", str(self.max_usd)]
        if self.max_tokens_fallback is not None:
            out += ["--max-tokens-fallback", str(self.max_tokens_fallback)]
        if self.max_plan_points is not None:
            out += ["--max-plan-points", str(self.max_plan_points)]
        return out

    def _flag_error(self, exc: pydantic.ValidationError) -> str:
        """Return the validation errors worded by flag."""
        flags = {
            "max_usd": "--max-usd",
            "max_tokens_fallback": "--max-tokens-fallback",
            "max_plan_points": "--max-plan-points",
        }
        parts: list[str] = []
        for err in exc.errors():
            field = str(err["loc"][-1]) if err["loc"] else ""
            parts.append(f"{flags.get(field, field)}: {errors.issue_words(err)}")
        return "; ".join(parts)


def override_flags(budget: BudgetOverrides | None, sandbox: SandboxOverrides | None) -> list[str]:
    """Return a detached resume's flags; its role and its model come from the session's record."""
    return [*(budget.argv() if budget else []), *(sandbox.argv() if sandbox else [])]


def route_text(model: str | kinds.SessionDriver | None) -> str:
    """Return the `provider/model` a `--model` typed or a record holds; "" for a role's own."""
    if isinstance(model, kinds.SessionDriver):
        return model.route.spec if model.route is not None else ""
    return model if model and "/" in model else ""


@dataclasses.dataclass(frozen=True, slots=True)
class SandboxOverrides:
    """Hold the per-invocation sandbox and approval overrides the flags set.

    The sandbox env setter is read in `detect.resolve_isolation`, where it also reaches machine
    subprocesses, so `from_args` reads only the flags. Flags and env are LLM-unreachable.

    Attributes:
        disable_sandbox: `--disable-sandbox`, run unconfined.
        auto_approve: `--auto-approve`, approve every jailed command.
        no_commands: `--no-commands`, withhold the command tools.
    """

    disable_sandbox: bool = False
    auto_approve: bool = False
    no_commands: bool = False

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> SandboxOverrides:
        """Return the overrides a parsed argv sets."""
        return cls(
            disable_sandbox=bool(getattr(args, "disable_sandbox", False)),
            auto_approve=bool(getattr(args, "auto_approve", False)),
            no_commands=bool(getattr(args, "no_commands", False)),
        )

    def argv(self) -> list[str]:
        """Return these overrides as the flags that set them."""
        flags = (
            ("--disable-sandbox", self.disable_sandbox),
            ("--auto-approve", self.auto_approve),
            ("--no-commands", self.no_commands),
        )
        return [flag for flag, on in flags if on]

    def apply(self, cfg: config_model.Config) -> config_model.Config:
        """Return the config with these overrides applied."""
        return cfg.with_sandbox_overrides(
            disable_sandbox=self.disable_sandbox,
            auto_approve=self.auto_approve,
            no_commands=self.no_commands,
        )


def git_ops_policy(cfg: config_model.Config) -> git_policy.GitPolicy:
    """Return the policy agent6's own git operations run under with this config.

    Args:
        cfg: The resolved config.

    Returns:
        The backend, hook and driver policy, jail opener and commit overrides for reflogs.
    """
    return git_policy.GitPolicy(
        cfg.git.run_repo_hooks,
        cfg.git.run_repo_drivers,
        cfg.git.backend,
        git_jail.opener(cfg),
        ref_identity=run_chain.commit_identity(cfg.git.commit, None),
    )


def apply_git_ops_policy(cfg: config_model.Config) -> None:
    """Set how agent6's own git ops run and treat repo-controlled host code.

    One call per entry point, so git_ops itself stays config-free. Repo hooks and content
    drivers are repo-controlled host code, off by default. The provider keys stay out of git's
    environment by construction: every `Config` registers its names with `child_env`.

    Args:
        cfg: The resolved config.
    """
    git_policy.set_policy(git_ops_policy(cfg))


def defer_git_ops_policy(cwd: pathlib.Path, config_paths: tuple[pathlib.Path, ...]) -> None:
    """Give a command the git policy of its config, loaded on its first git operation.

    A command that runs no git never reads the config.

    Args:
        cwd: The directory the command runs in.
        config_paths: The `--config FILE` layers.
    """
    git_policy.defer_policy(
        lambda: git_ops_policy(
            # `pack` and `unpack` run git beside a pack; the pack rule is each command's own.
            layer.load_effective(cwd, config_paths, allow_pack=True).config
        )
    )


def session_config(
    cfg: config_model.Config,
    mode: str,
    overrides: SandboxOverrides | None = None,
    *,
    sets_up: bool = False,
) -> config_model.Config:
    """Return the effective config for a session of the mode.

    The interactive-mode clamp catches a standing `run_commands = "allow"` or `"auto"` nobody is
    watching, where a command can write the workspace; the operator's flags land last, so an
    explicit `--auto-approve` stays in force and `--no-commands` still pins "deny".
    Called again on its own result, it changes only what `sets_up` decides.

    Args:
        cfg: The loaded config.
        mode: The session mode.
        overrides: The operator's sandbox and approval flags.
        sets_up: Whether the execution has a worktree setup command to run.

    Returns:
        The config with the mode's clamp, then the flags, applied.
    """
    clamped = _mode_clamped(cfg, mode, overrides, sets_up=sets_up)
    return clamped if overrides is None else overrides.apply(clamped)


def _mode_clamped(
    cfg: config_model.Config,
    mode: str,
    overrides: SandboxOverrides | None,
    *,
    sets_up: bool = False,
) -> config_model.Config:
    """Return the config with the mode's clamp, before the flags land.

    The clamp is decided before the start selects its level, so the level is read as the flags
    leave it: `--disable-sandbox` is `none`. A level the host cannot provide protects nothing,
    so the clamp stays and the start refuses at the step that selects the level.
    One jail serves every command of an execution, and a setup command has to write the worktree:
    where one is to run, `protect_workspace = "auto"` becomes `off` for the whole execution.

    Args:
        cfg: The loaded config.
        mode: The session mode.
        overrides: The operator's sandbox and approval flags.
        sets_up: Whether the execution has a worktree setup command to run.

    Returns:
        The config with the mode's approval rules for servers and commands.
    """
    kind = kinds.session_kind(mode)
    # A read-only command workspace does not limit a server's external effects.
    if kind.mcp == "guarded":
        cfg = cfg.with_mcp_approval_clamped()
    if not kind.clamps_commands:
        return cfg
    flagged = cfg if overrides is None else overrides.apply(cfg)
    level = policy.startup_isolation(flagged.sandbox.isolation)
    if target_policy.workspace_protected(flagged, level, mode):
        if not sets_up or cfg.sandbox.protect_workspace != "auto":
            return cfg
        cfg = cfg.with_workspace_unprotected()
    return cfg.with_run_commands_clamped()


def loaded_config(
    effective: layer_data.EffectiveConfig | None, cfg: config_model.Config
) -> config_model.Config:
    """Return a session's config as the layers set it, before its driver and a mode's clamp.

    Args:
        effective: A session's load, whose `undriven` config holds the layers' word.
        cfg: The config of a start that carries no load: its own word.

    Returns:
        The config, whose `sandbox.run_commands` a refusal names where the clamp replaced it.
    """
    loaded = effective.undriven if effective is not None else None
    return loaded or cfg


def session_driver(
    cfg: config_model.Config,
    role: kinds.BuiltinRole,
    model: str | kinds.SessionDriver | None,
    effort: kinds.EffortPick | None,
) -> kinds.SessionDriver:
    """Return what drives a session: the `--model` pick or the record, at the `--effort` pick.

    Args:
        cfg: The loaded config.
        role: The role that drives the session's mode.
        model: A typed selector, which picks the effort anew; or a record's driver.
        effort: The effort in place of the driver's; `inherit` takes the one of its role, None
            keeps it.

    Returns:
        The driver; the mode's own role when nothing was picked or recorded.

    Raises:
        ConfigError: The selector names no role and no usable route.
    """
    if isinstance(model, kinds.SessionDriver):
        driver = model
    else:
        driver = cfg.selected_driver(role, model) if model else kinds.SessionDriver(role)
    if effort is None:
        return driver
    if effort == "inherit":
        return dataclasses.replace(driver, effort=None, effort_source="")
    return dataclasses.replace(driver, effort=effort, effort_source="flag")


def with_driver(
    cfg: config_model.Config,
    role: kinds.BuiltinRole,
    launch: child_launch.ChildLaunch | None,
    model: str | kinds.SessionDriver | None,
    effort: kinds.EffortPick | None,
) -> tuple[config_model.Config, dict[str, str], str]:
    """Put what drives the session in the place of its mode's role.

    Args:
        cfg: The loaded config.
        role: The role that drives the session's mode.
        launch: A child's launch file, whose settings stand over the model and the effort.
        model: A typed selector, or a record's driver.
        effort: The reasoning effort in place of the driver's; `inherit` for the one of its role.

    Returns:
        The config, what set each key of the role that its own layers did not, and what set the
        driver's effort: "" for the key of its role.

    Raises:
        ConfigError: The selector or the driver cannot run.
    """
    leaves = [f"models.{role}.{leaf}" for leaf in cfg.models.effective(role).model_dump()]
    if launch is not None:
        cfg = cfg.with_model_settings(role, launch.settings, driver_role=launch.driver_role)
        return cfg, dict.fromkeys(leaves, "launch"), "launch"
    driver = session_driver(cfg, role, model, effort)
    picked = "execution" if isinstance(model, kinds.SessionDriver) else "flag"
    sources: dict[str, str] = {}
    if driver.role != role:
        sources = dict.fromkeys(leaves, picked)
    elif driver.route is not None:
        sources[f"models.{role}.model"] = picked
    if driver.effort is not None:
        sources[f"models.{role}.effort"] = "flag" if effort else picked
    return cfg.with_session_driver(role, driver), sources, driver.effort_source


def load_session_config(
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
    *,
    mode: str,
    _child_config: layer_data.EffectiveConfig | None = None,
    preset: str | kinds.RankedPreset = "",
    budget_overrides: BudgetOverrides | None = None,
    sandbox_overrides: SandboxOverrides | None = None,
    model: str | kinds.SessionDriver | None = None,
    effort: kinds.EffortPick | None = None,
    git_init: bool = False,
    sets_git_policy: bool = True,
) -> layer_data.EffectiveConfig:
    """Load the config a session starts or resumes under, the same way at every entry point.

    Args:
        cwd: The workspace.
        config_paths: The `--config` files the effective config is read under.
        mode: The session mode.
        _child_config: The snapshot the continuing child's Git preflight used.
        preset: The `--preset` flag, or a record's preset at its rank; a child applies its launch
            file's instead.
        budget_overrides: The `--max-*` flags.
        sandbox_overrides: The sandbox and approval flags, landing last.
        model: A typed `--model` selector, parsed once here, or a record's driver applied as is.
        effort: The reasoning effort this execution runs at; `inherit` takes the role's from the
            config, and None keeps the one of the record, of the picked role or of the config.
        git_init: The `--git-init` flag, which sets `git.auto_init` for this start.
        sets_git_policy: Whether this process's git operations run under the config from here on;
            False for a check of the flags alone.

    Returns:
        The effective config, checked runnable for the mode's role.

    Raises:
        ConfigError: The layers do not load, a flag fails validation, or the role cannot run.
        RecordedChoiceError: The config has no preset or no role of the record's name.
    """
    envelope = child_launch.read()
    sources: dict[str, str] = {}
    if envelope is not None:
        path = child_snapshot.marked_path(config_paths, envelope.config)
        # A continuation reuses the snapshot its Git preflight checked.
        effective = _child_config or child_snapshot.load(cwd, path, preset=envelope.preset)
        # A child's flag layers are the snapshot and the preset of its launch: nobody typed them.
        launched = {lyr.source for lyr in effective.layers if lyr.name == "flag"}
        sources.update(
            (leaf, "launch") for leaf, source in effective.sources.items() if source in launched
        )
    else:
        effective = layer.load_effective(cwd, config_paths, preset=preset)
        if isinstance(preset, kinds.RankedPreset):
            sources["agent6.preset"] = "execution"
    cfg = effective.config
    if sets_git_policy:
        apply_git_ops_policy(cfg)
    if budget_overrides is not None:
        cfg = budget_overrides.apply(cfg)
        sources.update(
            (f"budget.{key}", "flag")
            for key, value in dataclasses.asdict(budget_overrides).items()
            if value is not None
        )
    if git_init:
        cfg = cfg.with_git_auto_init()
        sources["git.auto_init"] = "flag"
    role = kinds.session_kind(mode).role
    undriven = cfg
    cfg, driven, effort_source = with_driver(cfg, role, envelope, model, effort)
    sources.update(driven)
    clamped = _mode_clamped(cfg, mode, sandbox_overrides)
    if clamped.sandbox.run_commands != cfg.sandbox.run_commands:
        sources["sandbox.run_commands"] = "mode"
    sources.update(
        (io.render_key(("mcp", "servers", name, "approve")), "mode")
        for name, server in clamped.mcp.servers.items()
        if server.approve != cfg.mcp.servers[name].approve
    )
    cfg = clamped
    if sandbox_overrides:
        cfg = sandbox_overrides.apply(clamped)
        if sandbox_overrides.disable_sandbox:
            sources["sandbox.isolation"] = "flag"
        if sandbox_overrides.no_commands or (
            sandbox_overrides.auto_approve and clamped.sandbox.run_commands != "deny"
        ):
            sources["sandbox.run_commands"] = "flag"
        if sandbox_overrides.auto_approve:
            for name in cfg.mcp.servers:
                sources[io.render_key(("mcp", "servers", name, "approve"))] = "flag"
    # A missing default calls for advice about the file, not a worker created by --model.
    runnable = cfg if cfg.models.resolve("default") else effective.config
    runnable.require_runnable(role)
    return dataclasses.replace(
        effective,
        config=cfg,
        applied_sources=sources,
        effort_source=effort_source,
        undriven=undriven,
    )


def check_provider_keys(
    cfg: config_model.Config, extra_providers: Iterable[str] = ()
) -> str | None:
    """Return why a provider the run can reach cannot run, else None.

    Every provider the run can statically reach is checked: the configured roles, the review
    reviewers, and a machine's per-state pins, so a route found mid-run cannot fail after spend has
    started.

    Args:
        cfg: The resolved config.
        extra_providers: A machine's per-state pins.

    Returns:
        The refusal, or None when every provider can run.
    """
    try:
        secrets = secret_store.load_secrets()
    except secret_store.SecretsError as exc:
        return str(exc)
    needed = {rm.provider for rm in cfg.models.configured().values()}
    needed.update(
        rm.provider
        for entry in cfg.review.reviewers
        if (rm := cfg.models.resolve_reviewer(entry)) is not None
    )
    needed.update(p for p in extra_providers if p)
    if absent := sorted(needed - cfg.providers.keys()):
        return (
            f"no [providers.{absent[0]}] entry, but a model route references it"
            " (a role, a reviewer, or a machine state pin). Add the provider"
            " or fix the reference."
        )
    for name in sorted(needed):
        if (err := _provider_refusal(name, cfg.providers[name], secrets)) is not None:
            return err
    price_lists = {
        entry.price_list_fallback
        for name in needed
        if isinstance(entry := cfg.providers[name], provider_config.PricedProviderEntry)
    }
    for url in sorted(price_lists - {""}):
        # A public list: fetched without a key and cached under its host.
        cache.list_models(*pricing.price_list_source(url), None)
    return None


def sign_in_refusal(
    name: str,
    entry: (
        provider_config.ChatGPTProviderEntry
        | provider_config.AnthropicProviderEntry
        | provider_config.OpenAIProviderEntry
        | provider_config.ResponsesProviderEntry
    ),
    secrets: dict[str, Any] | None = None,
) -> str | None:
    """Return why a provider's stored sign-in cannot run, or None.

    Args:
        name: The provider's name under `[providers]`.
        entry: A ChatGPT entry, or one whose `oauth` table is set.
        secrets: The loaded secrets file; None reads it.

    Returns:
        The refusal naming `agent6 connect <name>`, or None when the stored sign-in
        matches the provider settings and its account claim.
    """
    try:
        oauth.load_bound_grant(name, entry, secrets=secrets)
    except (provider_types.ProviderError, secret_store.SecretsError) as exc:
        return str(exc)
    return None


def _provider_refusal(
    name: str, entry: provider_config.ProviderEntry, secrets: dict[str, Any]
) -> str | None:
    """Return why one routed provider cannot run, or None.

    A runnable HTTP provider refreshes its model listing for completion, context and pricing.

    Args:
        name: The provider's name under `[providers]`.
        entry: The provider's config block.
        secrets: The loaded secrets file.

    Returns:
        The refusal, or None when the provider can run.
    """
    if isinstance(entry, provider_config.ClaudeCodeProviderEntry):
        err = claude_code.login_status(entry.binary)
        return f"[providers.{name}]: {err}" if err is not None else None
    if isinstance(entry, provider_config.ChatGPTProviderEntry) or entry.oauth is not None:
        if (err := sign_in_refusal(name, entry, secrets)) is not None:
            return err
        cache.list_models(name, entry, None)  # through the stored sign-in
        return None
    key = secret_store.resolve_api_key(name, entry.api_key_env, secrets=secrets)
    if (err := key_refusal(name, entry, key)) is not None:
        return err
    cache.list_models(name, entry, key or None)
    return None


def key_refusal(
    name: str,
    entry: provider_config.AnthropicProviderEntry
    | provider_config.OpenAIProviderEntry
    | provider_config.ResponsesProviderEntry,
    key: str | None,
) -> str | None:
    """Return why a provider without a sign-in cannot run on the key it resolved, or None.

    Args:
        name: The provider's name under `[providers]`.
        entry: The provider's config block.
        key: The key `secret_store.resolve_api_key` returned for it.

    Returns:
        The refusal for an Anthropic entry, or one naming `api_key_env`, with no key, no
        `token_command` and an `auth_style` other than `none`; else None.
    """
    if key or entry.token_command or entry.auth_style == "none":
        return None
    if isinstance(entry, provider_config.AnthropicProviderEntry):
        variable = f" or set the {entry.api_key_env} env var" if entry.api_key_env else ""
        return f"no API key for [providers.{name}] (Anthropic). Run `agent6 connect`{variable}."
    if entry.api_key_env:
        # An endpoint that takes no key names no variable.
        return (
            f"no API key for [providers.{name}]: its api_key_env, {entry.api_key_env}, is"
            " not set. Set it, run `agent6 connect`, or remove api_key_env when the"
            " endpoint takes no key."
        )
    return None


def wants_session_network(cfg: config_model.Config, isolation: kinds.IsolationLevel) -> bool:
    """Return whether the run needs its own network: any child would join one.

    Asked once before anything spawns, since the network exists before its first member. Only
    `full` can provide one.

    Args:
        cfg: The resolved config.
        isolation: The resolved isolation level.

    Returns:
        True on `full` when `sandbox.network` is not `host`, or when a server a run starts
        has a `session` network.
    """
    if isolation != "full":
        return False
    if cfg.sandbox.network != "host":
        return True
    return any(srv.effective_network == "session" for srv in cfg.mcp.enabled_servers.values())


def open_session_network(
    cfg: config_model.Config,
    isolation: kinds.IsolationLevel,
    noted: host_gate.Noted,
    session_dir: pathlib.Path | None,
) -> jail_network.SessionNetwork:
    """Open the run's session network; under `listed`, with the listed-hosts proxy as its door.

    Args:
        cfg: The resolved config.
        isolation: The resolved isolation level.
        noted: Where the door's refusals go.
        session_dir: Where the session's answers live, which the door reads; None passes the
            list alone.

    Returns:
        The network.

    Raises:
        JailUnavailableError: The network or its door could not be made.
    """
    if target_policy.resolve_network(cfg, isolation) != "listed":
        return jail_network.SessionNetwork.open()
    return jail_network.SessionNetwork.open(door=host_gate.door(cfg.sandbox, noted, session_dir))


def mcp_server_grants(
    cfg: config_model.Config, root: pathlib.Path, srv: sandbox_config.MCPServerEntry, name: str = ""
) -> policy.Grants:
    """Return the run's path grants plus one server's own, resolved by the one rule.

    Args:
        cfg: The resolved config.
        root: The workspace.
        srv: The server's config block.
        name: The server's name, for the key a dropped grant is reported under.

    Returns:
        The grants a spawned server is bound with, and those left out.
    """
    sandbox = srv.sandbox
    reads = sandbox.extra_read_paths if sandbox else ()
    writes = sandbox.extra_write_paths if sandbox else ()
    return policy.resolve_grants(cfg, root, server=(name, reads, writes))


def mcp_server_policy(
    cfg: config_model.Config,
    root: pathlib.Path,
    isolation: kinds.IsolationLevel,
    srv: sandbox_config.MCPServerEntry,
    *,
    env: tuple[tuple[str, str], ...] = (),
    readonly: bool = False,
) -> kinds.JailPolicy | None:
    """Return the sandbox for one spawned server, or None when agent6 does not jail it.

    The `jail_policy` a command gets plus the server's additive grants. Its env is the curated
    set, never the desktop addresses: the session bus reaches an unconfined `systemd --user`.

    Args:
        cfg: The resolved config.
        root: The workspace.
        isolation: The isolation level.
        srv: The server's config block.
        env: Literal values for this process only.
        readonly: Bind the workspace read-only from process start.

    Returns:
        The policy, or None for a `url` or `unconfined` server.
    """
    if not srv.jailed:
        return None
    # auto and none both mean a network of its own; preflight owns the warn-or-refuse difference.
    configured = srv.effective_network
    network: kinds.NetworkMode = "none" if configured == "auto" else configured
    # A server on the run's network finds the door there, as a command does.
    if network == "session" and target_policy.resolve_network(cfg, isolation) == "listed":
        network = "listed"
    # The policy sets these two with setdefault. The editor cannot override either default.
    extra = {k: v for k, v in env if k not in ("PYTHONDONTWRITEBYTECODE", "UV_NO_SYNC")}
    return policy.jail_policy(
        root,
        cfg,
        isolation,
        srv.command,
        # The server's paths with the run's, resolved once: the server is spawned once.
        grants=mcp_server_grants(cfg, root, srv),
        extra_protect_paths=(root,) if readonly else (),
        network=network,
        env_base=child_env.curated_env(passthrough=srv.pass_env, extra=extra, desktop=False),
    )


def mcp_server_spec(
    cfg: config_model.Config,
    root: pathlib.Path,
    isolation: kinds.IsolationLevel,
    name: str,
    srv: sandbox_config.MCPServerEntry,
    *,
    origin: mcp_client.MCPOrigin = "config",
    mode: kinds.SessionMode = "run",
    env: tuple[tuple[str, str], ...] = (),
    headers: tuple[tuple[str, str], ...] = (),
    readonly: bool = False,
    adding: bool = False,
) -> mcp_client.MCPServerSpec:
    """Return what starting the server takes; every surface spawns it the same way.

    Args:
        cfg: The resolved config.
        root: The workspace.
        isolation: The isolation level.
        name: The server's name.
        srv: The server's config block.
        origin: Only a configured server can use the operator's credentials.
        mode: The session mode, which can require a read-only workspace.
        env: The editor's literal values for this process.
        headers: The editor's HTTP fields for this endpoint.
        readonly: Bind the workspace read-only, for the `check mcp` and `mcp add` probes.
        adding: Never give an `mcp add` candidate the configured server's private fields.

    Returns:
        The spec the manager starts the server from. A configured `url` server carries the
        operator's sign-in, unless it has `token_env` or is plain http off this machine.
    """
    refusal = ""
    if not srv.url and kinds.session_kind(mode).protects_mcp_workspace(isolation):
        readonly = True
        if not srv.jailed:
            refusal = (
                f"mcp.servers.{name}.sandbox.unconfined = true: {mode} under full requires a"
                " read-only workspace for this server"
            )
    private = mcp_secrets.Fields()
    if not refusal and origin == "config" and not adding:
        try:
            private = mcp_secrets.load(cfg, name)
            env = private.env
        except secret_store.SecretsError as exc:
            refusal = str(exc)
    http = None
    if srv.url and origin == "editor":
        http = mcp_http.HttpTransport(name=name, url=srv.url, editor_headers=headers)
    elif srv.url:
        signs_in = not srv.token_env and (
            not sandbox_config.is_cleartext_url(srv.url) or sandbox_config.is_loopback_url(srv.url)
        )
        http = mcp_http.HttpTransport(
            name=name,
            url=srv.url,
            token_env=srv.token_env,
            private_headers=private.headers,
            http_trust_env=srv.http_trust_env,
            credential=(
                oauth_mcp.OAuthCredential(
                    name, srv.url, srv.oauth_client_id, private_headers=bool(private.headers)
                )
                if signs_in
                else None
            ),
        )
    policy = mcp_server_policy(cfg, root, isolation, srv, env=env, readonly=readonly)
    if policy is not None and env and origin == "config":
        actual = dict(policy.env)
        for key, value in env:
            if actual.get(key) != value:
                refusal = f"[mcp.servers.{name}.env] in secrets.toml: the sandbox sets {key!r}"
                break
    return mcp_client.MCPServerSpec(
        name=name,
        origin=origin,
        approve=srv.approve,
        tools=srv.tools,
        command=srv.command,
        protocol_version=srv.protocol_version,
        startup_timeout_s=srv.startup_timeout_s,
        call_timeout_s=srv.call_timeout_s,
        pass_env=srv.pass_env,
        env=env,
        refusal=refusal,
        policy=policy,
        http=http,
    )


def no_jail_cause(cfg: config_model.Config, env: detect.Environment) -> str:
    """Return why this host resolved to isolation `none`."""
    if detect.sandbox_disabled_by_env():
        return "AGENT6_DISABLE_SANDBOX=1 is set"
    if cfg.sandbox.isolation in ("none", "container"):
        return f"sandbox.isolation = {cfg.sandbox.isolation}"
    return detect.degrade_reason(env) or "this host has no jail"


def start_mcp_manager_if_enabled(
    cfg: config_model.Config,
    root: pathlib.Path,
    isolation: kinds.IsolationLevel,
    *,
    mode: kinds.SessionMode = "run",
    editor_servers: tuple[mcp_roster.EditorEntry, ...] = (),
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
    events: event_log.EventSink | None = None,
    session_net: jail_network.SessionNetwork | None = None,
) -> mcp_client.MCPManager | None:
    """Spawn every enabled MCP server; a server that fails is skipped and its tools absent.

    Args:
        cfg: The resolved config.
        root: The workspace.
        isolation: The isolation level.
        mode: The session mode.
        editor_servers: The front-end's servers for this execution.
        reporter: Where a failed server is logged.
        events: The run's event sink; a skipped server becomes an `mcp.server_unavailable`
            event there and a server's skipped tools one `mcp.tools_skipped` event, since
            stderr is a log pane under an editor.
        session_net: The session's network namespace, when one exists.

    Returns:
        The manager, or None when a run starts no server.
    """
    kind = kinds.session_kind(mode)
    if kind.mcp == "off":
        return None
    roster = mcp_roster.build(cfg, editor_servers if kind.mcp == "all" else ())
    for skip in roster.skips:
        reporter.err(f"[mcp] {skip.error}")
        if events is not None:
            events.emit(journal_tools.McpServerUnavailable(server=skip.name, error=skip.error))
    if not roster.starts:
        return None
    configs = [
        mcp_server_spec(
            cfg,
            root,
            isolation,
            s.name,
            s.entry,
            mode=mode,
            origin=s.origin,
            env=s.env,
            headers=s.headers,
        )
        for s in roster.starts
    ]
    _warn_servers_that_keep_the_network(roster, isolation, reporter=reporter)
    if not kind.protects_mcp_workspace(isolation):
        _warn_servers_outside_the_jail(roster, isolation, reporter=reporter)
    manager = mcp_client.MCPManager.start(configs, logger=reporter.err, session_net=session_net)
    if events is not None:
        for failure in manager.failures:
            events.emit(
                journal_tools.McpServerUnavailable(server=failure.name, error=failure.error)
            )
        for server, skips in manager.skipped().items():
            shown = skips[: mcp_catalog.SKIPS_SHOWN]
            events.emit(
                journal_tools.McpToolsSkipped(
                    server=server,
                    count=len(skips),
                    tools=tuple(
                        journal_tools.McpSkippedTool(tool=s.tool_name, reason=s.reason)
                        for s in shown
                    ),
                )
            )
    return manager


def _warn_servers_outside_the_jail(
    roster: mcp_roster.Roster, isolation: kinds.IsolationLevel, *, reporter: app_reporter.Reporter
) -> None:
    """Warn per server that `unconfined = true` starts outside the jail, naming the cost.

    The server works in the workspace, which jailed commands write.

    Args:
        roster: The servers selected for startup.
        isolation: The resolved isolation level; `none` jails nothing, and its start says so.
        reporter: Where the warnings go.
    """
    if isolation == "none":
        return
    for server in sorted(roster.starts, key=lambda s: s.name):
        sandbox = server.entry.sandbox
        if sandbox is not None and sandbox.unconfined:
            name = server.name
            reporter.warn(
                f"MCP server {name!r} runs on this host with your rights, outside the jail"
                f" (mcp.servers.{name}.sandbox.unconfined = true). It works in this workspace,"
                " where a jailed command can change what it reads and runs, so the jail does not"
                " bound a session that can call it."
            )


def _warn_servers_that_keep_the_network(
    roster: mcp_roster.Roster, isolation: kinds.IsolationLevel, *, reporter: app_reporter.Reporter
) -> None:
    """Warn per jailed server whose `network = "auto"` degrades to the host's network.

    An explicit `none` or `session` refused before this.

    Args:
        roster: The servers selected for startup.
        isolation: The resolved isolation level; nothing degrades on `full`.
        reporter: Where the warnings go.
    """
    if isolation == "full":
        return
    for server in sorted(roster.starts, key=lambda s: s.name):
        name, srv = server.name, server.entry
        if srv.jailed and srv.effective_network == "auto":
            warning = (
                f"MCP server {name!r} uses the host network, including 127.0.0.1 and the cloud"
                " metadata address 169.254.169.254. Keeping it off the host network requires"
                f" sandbox.isolation = 'full', but this host resolved to {isolation!r}."
            )
            if server.origin == "config":
                warning += (
                    " Under 'partial', set its sandbox.network = 'none' to refuse the run instead."
                )
            reporter.warn(warning)
