# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Resolve one config per machine state, each overlay's sandbox bounded by the operator's.

The operator's layers alone (defaults, global, repo, preset, `--config FILE`) are the ceiling.
The machine's `[config]` and a state's `config` may set `sandbox` keys no wider than it, so
the machine narrows for every state and a state sets its own value back up to the operator's.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import shlex
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

from agent6 import json_shape, kinds, net_safety
from agent6.app import confine
from agent6.config import io, layer, layer_data, sandbox_config, validation
from agent6.config import model as config_model
from agent6.machine import schema
from agent6.sandbox import detect
from agent6.tools import policy as tools_policy
from agent6.tools import target_policy


class ConfigWidenedError(validation.ConfigError):
    """A machine config exceeds an operator bound.

    A key set wider than the operator's config, or a grant the machine cannot bind safely: one
    that goes through a link the user can change, or one below a region another state writes.

    Attributes:
        problems: One line per key or grant, each naming its table, the values and the remedy.
    """

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("\n".join(problems))


@dataclasses.dataclass(frozen=True, slots=True)
class StateConfig:
    """The config one state runs under.

    Attributes:
        config: The operator's layers, the machine's `[config]` and the state's `config`
            merged, with the invocation's sandbox flags applied last.
        isolation: The isolation level the state's jail runs at.
        effective: The layers that supplied the config before invocation flags.
    """

    config: config_model.Config
    isolation: kinds.IsolationLevel
    effective: layer_data.EffectiveConfig | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class MachineConfigs:
    """Every config a machine run reads.

    Attributes:
        operator: The operator's layers alone: the ceiling, and where the allowlists are
            read.
        machine: The machine-level config: what the supervisor reads once, and the config
            of a state with no `config` table.
        states: The config of each agent and tool state, by name.
    """

    operator: StateConfig
    machine: StateConfig
    states: Mapping[str, StateConfig]


@dataclasses.dataclass(frozen=True, slots=True)
class OperatorLayers:
    """The file layers overlays merge over and the ceiling those files set alone."""

    layers: list[layer_data.Layer]
    effective: layer_data.EffectiveConfig

    @classmethod
    def load(cls, cwd: pathlib.Path, config_paths: tuple[pathlib.Path, ...]) -> OperatorLayers:
        """Read the operator's layers for one listing.

        Args:
            cwd: The repository whose config applies.
            config_paths: The `--config FILE` layers in order.

        Returns:
            The operator's layers and the config they resolve to.
        """
        layers = layer_data.discover_layers(cwd, config_paths)
        return cls(layers, layer.resolve_layers(layers))


@dataclasses.dataclass(frozen=True, slots=True)
class _Side:
    """One side of a bound: a config and the isolation level it resolves to."""

    config: config_model.Config
    isolation: kinds.IsolationLevel

    @property
    def sandbox(self) -> sandbox_config.SandboxConfig:
        """The side's `[sandbox]` table."""
        return self.config.sandbox

    @property
    def network(self) -> kinds.NetworkMode:
        """The network a jailed child of this side joins on this host."""
        return target_policy.resolve_network(self.config, self.isolation)

    @property
    def run_commands(self) -> kinds.RunCommands:
        """The command permission of this side on this host, its `auto` resolved."""
        return target_policy.resolve_run_commands(self.config, self.isolation)


def _covered(path: str, trees: Iterable[str]) -> bool:
    """Return whether a path is at or below one of the trees, each by its real path.

    Real paths, so a symlink inside a tree that points outside it is not covered.

    Args:
        path: An overlay's grant.
        trees: The operator's grants.

    Returns:
        True when it is.
    """
    real = pathlib.Path(os.path.realpath(pathlib.Path(path).expanduser()))
    return any(
        real.is_relative_to(os.path.realpath(pathlib.Path(tree).expanduser())) for tree in trees
    )


def _spelled_under(path: str, trees: Iterable[str]) -> bool:
    """Return whether a path is, as spelled, one of the trees or below one.

    A hidden path is masked where it is spelled, so a link to it elsewhere hides nothing.

    Args:
        path: One of the operator's hidden paths.
        trees: The overlay's hidden paths.

    Returns:
        True when it is.
    """
    spelled = pathlib.PurePath(os.path.normpath(path))
    return any(spelled.is_relative_to(os.path.normpath(tree)) for tree in trees)


_ISOLATION_RANK = {"none": 0, "partial": 1, "full": 2}
_NETWORK_RANK = {"none": 0, "session": 1, "listed": 2, "host": 3}
_RUN_COMMANDS_RANK = {"deny": 0, "ask": 1, "allow": 2}
_HOSTS_UNLISTED_RANK = {"deny": 0, "ask": 1}
# `protect_git` and `protect_workspace`.
_PROTECT_RANK = {"off": 0, "auto": 1, "on": 2}
_HOME_RANK = {"host": 0, "cache": 1, "auto": 2, "tmp": 3}

# Per scalar sandbox key: whether the overlay's value is no wider than the operator's. A key
# with no rule here or in `_COVERS` must equal the operator's value.
_WITHIN: dict[str, Callable[[_Side, _Side], bool]] = {
    "isolation": lambda op, st: _ISOLATION_RANK[st.isolation] >= _ISOLATION_RANK[op.isolation],
    "network": lambda op, st: _NETWORK_RANK[st.network] <= _NETWORK_RANK[op.network],
    "run_commands": lambda op, st: (
        _RUN_COMMANDS_RANK[st.run_commands] <= _RUN_COMMANDS_RANK[op.run_commands]
    ),
    "hosts_unlisted": lambda op, st: (
        _HOSTS_UNLISTED_RANK[st.sandbox.hosts_unlisted]
        <= _HOSTS_UNLISTED_RANK[op.sandbox.hosts_unlisted]
    ),
    "protect_git": lambda op, st: (
        _PROTECT_RANK[st.sandbox.protect_git] >= _PROTECT_RANK[op.sandbox.protect_git]
    ),
    "protect_workspace": lambda op, st: (
        _PROTECT_RANK[st.sandbox.protect_workspace] >= _PROTECT_RANK[op.sandbox.protect_workspace]
    ),
    "home": lambda op, st: _HOME_RANK[st.sandbox.home] >= _HOME_RANK[op.sandbox.home],
    "memory_limit_mib": lambda op, st: (
        op.sandbox.memory_limit_mib == -1
        or 0 < st.sandbox.memory_limit_mib <= op.sandbox.memory_limit_mib
    ),
}

# Per list sandbox key: whether a sandbox covers one entry. An overlay's grant is within the
# bound when the operator's sandbox covers each of its entries. `hide_paths` runs the other
# way, since hiding more is narrower: the overlay's sandbox covers each of the operator's.
_COVERS: dict[str, Callable[[sandbox_config.SandboxConfig, str], bool]] = {
    # Keep a suffix's leading dot so an exact host cannot cover it.
    "hosts": lambda sandbox, entry: net_safety.is_listed(entry, sandbox.hosts),
    # A read or write grant lets commands run what it holds, as a tool folder does.
    "tool_paths": lambda sandbox, path: _covered(
        path, (*sandbox.tool_paths, *sandbox.extra_read_paths, *sandbox.extra_write_paths)
    ),
    # Write implies read, so a read entry may sit under the write list.
    "extra_read_paths": lambda sandbox, path: _covered(
        path, (*sandbox.extra_read_paths, *sandbox.extra_write_paths)
    ),
    "extra_write_paths": lambda sandbox, path: _covered(path, sandbox.extra_write_paths),
    # A device is one node: the operator's own entry, whatever its spelling.
    "extra_device_paths": lambda sandbox, path: (
        os.path.normpath(path) in {os.path.normpath(p) for p in sandbox.extra_device_paths}
    ),
    "hide_paths": lambda sandbox, path: _spelled_under(path, sandbox.hide_paths),
}


def _grant(verb: str, leaf: str, values: Iterable[str]) -> str:
    """Return the remedy for a key the operator grants: one config command per value.

    Args:
        verb: The `agent6 config` verb: `set` for a scalar key, `add` for list entries.
        leaf: The dotted config key.
        values: The values to grant, spelled as `agent6 config` takes them.

    Returns:
        The remedy, unfinished: the caller appends where to drop it from.
    """
    commands = ", ".join(
        f"`agent6 config {verb} --repo {leaf} {shlex.quote(value)}`" for value in values
    )
    return (
        f"Grant it in your own config ({commands}, or `agent6 --config FILE machine run` for"
        " this machine alone), or drop it"
    )


def config_widening(
    operator: config_model.Config,
    operator_isolation: kinds.IsolationLevel,
    state: config_model.Config,
    state_isolation: kinds.IsolationLevel,
) -> dict[str, str]:
    """Return the problem with each sandbox or budget key a config sets wider than the operator's.

    Each problem gives both values as TOML and the remedy: the config command that grants
    the value, or for `hide_paths` the entries the overlay has to keep. `protect_git` is
    compared by what it resolves to: an overlay's `git.control = "model"` turns `auto` off.
    `run_commands` is too: an overlay's `auto` is `allow` or `ask` at its own isolation.

    Args:
        operator: The operator's config, the ceiling.
        operator_isolation: The isolation level it resolves to on this host.
        state: The config with the overlays applied.
        state_isolation: The isolation level it resolves to on this host.

    Returns:
        The problems by key, in the model's field order; empty when the config is within
        bounds.
    """
    op, st = _Side(operator, operator_isolation), _Side(state, state_isolation)
    problems: dict[str, str] = {}
    for leaf in sandbox_config.SandboxConfig.model_fields:
        ours, theirs = getattr(op.sandbox, leaf), getattr(st.sandbox, leaf)
        if theirs == ours:
            continue
        shown = io.format_toml_value(theirs)
        remedy = _grant("set", f"sandbox.{leaf}", [theirs if isinstance(theirs, str) else shown])
        if covers := _COVERS.get(leaf):
            hide = leaf == "hide_paths"
            bound, entries = (st.sandbox, ours) if hide else (op.sandbox, theirs)
            outside = [entry for entry in entries if not covers(bound, entry)]
            if not outside:
                continue
            kept = ", ".join(io.format_toml_value(entry) for entry in outside)
            remedy = (
                f"Keep {kept} in that list, or drop the key"
                if hide
                else _grant("add", f"sandbox.{leaf}", outside)
            )
        elif (within := _WITHIN.get(leaf)) is not None and within(op, st):
            continue
        problems[f"sandbox.{leaf}"] = (
            f"sandbox.{leaf} = {shown}, wider than your config's {io.format_toml_value(ours)}."
            f" {remedy} from the machine file."
        )
    if (
        "sandbox.protect_git" not in problems
        and op.config.protects_git
        and not st.config.protects_git
    ):
        # The same word on both sides, resolved off by the overlay's git.control.
        problems["sandbox.protect_git"] = (
            f"git.control = {io.format_toml_value(st.config.git.control)} resolves"
            f" sandbox.protect_git = {io.format_toml_value(st.sandbox.protect_git)} to off, wider"
            " than your config's on. Grant it in your own config (`agent6 config set --repo"
            " git.control model`, or `agent6 --config FILE machine run` for this machine alone),"
            " or drop it from the machine file."
        )
    for leaf in ("max_usd", "max_tokens_fallback", "max_plan_points"):
        ceiling = getattr(operator.budget, leaf)
        value = getattr(state.budget, leaf)
        if ceiling != -1 and (value == -1 or value > ceiling):
            key = f"budget.{leaf}"
            remedy = _grant("set", key, [str(value)])
            problems[key] = (
                f"{key} = {value}, wider than your config's {ceiling}."
                f" {remedy} from the machine file."
            )
    return problems


def _load_overlay(
    spec: schema.MachineSpec,
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
    state_overlay: dict[str, object] | None,
    where: str,
    operator_layers: OperatorLayers | None = None,
) -> layer_data.EffectiveConfig:
    """Merge the machine's `[config]`, and a state's table if given, over the layers and validate.

    Args:
        spec: The machine.
        cwd: The repository whose config layers apply.
        config_paths: The `--config FILE` layers.
        state_overlay: One state's `config` table, or None for the machine's alone.
        where: The table's label, which starts the message of a refusal.
        operator_layers: The operator's layers if already read.

    Returns:
        The effective config.

    Raises:
        ConfigError: A layer or an overlay is invalid.
    """
    try:
        if operator_layers is None:
            return layer.load_effective_with_overlay(
                cwd, spec.config, explicit_paths=config_paths, state_overlay=state_overlay
            )
        if not spec.config and not state_overlay:
            return operator_layers.effective
        return layer.resolve_layers(
            operator_layers.layers, overlay=spec.config, state_overlay=state_overlay
        )
    except validation.ConfigError as exc:
        raise validation.ConfigError(f"{where}: {exc}") from exc


def overlay_error(
    spec: schema.MachineSpec, cwd: pathlib.Path, config_paths: tuple[pathlib.Path, ...]
) -> str | None:
    """Return why a start refuses the machine's or a state's `[config]`, or None.

    The tables are loaded as `resolve_configs` loads them, in its order, so the reason is the
    one a start gives. The bounds a start also checks, the operator's ceiling among them,
    are left to `resolve_configs`.

    Args:
        spec: The machine.
        cwd: The repository whose config layers apply.
        config_paths: The `--config FILE` layers.

    Returns:
        The first refusal, or None.
    """
    tables: list[tuple[dict[str, object] | None, str]] = [(None, "the machine's [config]")]
    tables.extend(
        (dict(state.config), f"[states.{name}.config]")
        for name, state in spec.states.items()
        if isinstance(state, (schema.AgentState, schema.ToolState)) and state.config
    )
    for table, where in tables:
        try:
            _load_overlay(spec, cwd, config_paths, table, where)
        except validation.ConfigError as exc:
            return str(exc)
    return None


def resolve_configs(
    spec: schema.MachineSpec,
    cwd: pathlib.Path,
    env: detect.Environment,
    *,
    config_paths: tuple[pathlib.Path, ...] = (),
    operator_layers: OperatorLayers | None = None,
    disable_sandbox: bool = False,
    auto_approve: bool = False,
    no_commands: bool = False,
) -> MachineConfigs:
    """Resolve the operator's config, the machine's and each state's, and check the bounds.

    The three flags apply in every resolved config, so each agent state's overlay and each
    tool state's policy carry them; the supervisor's own environment stays as it was.

    Args:
        spec: The machine.
        cwd: The repository whose config layers apply.
        env: The detected host environment.
        config_paths: The `--config FILE` layers, part of the operator's ceiling.
        operator_layers: The layers and ceiling shared by files in one listing.
        disable_sandbox: The invocation's `--disable-sandbox`.
        auto_approve: The invocation's `--auto-approve`.
        no_commands: The invocation's `--no-commands`.

    Returns:
        The configs.

    Raises:
        ConfigError: A layer or an overlay is invalid; the message names the overlay.
        ConfigWidenedError: An overlay sets a sandbox or budget key wider than the operator's; it
            carries every table's problems.
        IsolationUnavailableError: An explicit isolation level is unavailable on this host, or
            the machine's config or a state's sets `container`.
    """

    def with_flags(cfg: config_model.Config) -> config_model.Config:
        return cfg.with_sandbox_overrides(
            disable_sandbox=disable_sandbox, auto_approve=auto_approve, no_commands=no_commands
        )

    operator_eff = (
        operator_layers.effective
        if operator_layers is not None
        else layer.load_effective(cwd, config_paths)
    )
    operator = operator_eff.config
    operator_isolation = detect.resolve_isolation(with_flags(operator).sandbox.isolation, env)

    def one(
        state_overlay: dict[str, object] | None, where: str
    ) -> tuple[StateConfig, dict[str, str]]:
        eff = _load_overlay(spec, cwd, config_paths, state_overlay, where, operator_layers)
        cfg = with_flags(eff.config)
        isolation = detect.resolve_isolation(cfg.sandbox.isolation, env)
        resolved = StateConfig(cfg, isolation, eff)
        return resolved, config_widening(operator, operator_isolation, eff.config, isolation)

    machine, machine_wide = one(None, "the machine's [config]")
    widened = [f"the machine's [config] sets {problem}" for problem in machine_wide.values()]
    states: dict[str, StateConfig] = {}
    for name, state in spec.states.items():
        if not isinstance(state, (schema.AgentState, schema.ToolState)):
            continue
        if not state.config:
            states[name] = machine
            continue
        where = f"[states.{name}.config]"
        overlay: dict[str, object] = dict(state.config)
        states[name], wide = one(overlay, where)
        own = {
            f"{table}.{leaf}"
            for table, values in overlay.items()
            if json_shape.is_object(values)
            for leaf in values
        }
        # A key the state's table leaves alone carries the machine's value, reported there.
        widened.extend(
            f"{where} sets {problem}"
            for leaf, problem in wide.items()
            if leaf in own or machine_wide.get(leaf) != problem
        )
    if widened:
        raise ConfigWidenedError(widened)
    if any(sc.config.sandbox.isolation == "container" for sc in (machine, *states.values())):
        raise detect.IsolationUnavailableError(
            "sandbox.isolation = 'container' is for runs: a machine's states run their commands"
            " on this host. Set sandbox.isolation to a local level for machines, or"
            f" {confine.RUN_INSIDE_CONTAINER}."
        )
    for name, resolved in states.items():
        state = spec.states[name]
        if (
            isinstance(state, schema.AgentState)
            and state.mode == "run"
            and not resolved.config.git.commit_per_turn
        ):
            raise validation.ConfigError(
                f"state {name!r}: mode = 'run' requires git.commit_per_turn = true;"
                " the committed chain is the only path out of a clone."
            )
    configs = MachineConfigs(
        StateConfig(with_flags(operator), operator_isolation, operator_eff),
        machine,
        states,
    )
    if unsafe := unsafe_grants(configs, cwd):
        raise ConfigWidenedError(unsafe)
    return configs


def label_of(configs: MachineConfigs, name: str) -> str:
    """Return the label a refusal names a state's config by, "" where it is the machine's."""
    return "" if configs.states[name] is configs.machine else f"[states.{name}.config]: "


def labelled_configs(configs: MachineConfigs) -> Iterator[tuple[str, StateConfig]]:
    """Yield each distinct config the run uses with the label a refusal names it by.

    Args:
        configs: The run's resolved configs.

    Yields:
        The label and the config, in order: the operator's and the machine's with no label,
        then each state config other than the machine's under its `label_of`.
    """
    yield "", configs.operator
    yield "", configs.machine
    for name, resolved in configs.states.items():
        if label := label_of(configs, name):
            yield label, resolved


def shared_write_regions(configs: MachineConfigs, cwd: pathlib.Path) -> tuple[pathlib.Path, ...]:
    """Return the regions any state of the machine may write.

    The machine and state configs supply the resolved write grants, not the operator ceiling.
    A state off `full` writes the host's `/tmp` too; a `full` state's `/tmp` is private,
    yet its grants there are bound from the host.

    Args:
        configs: The run's resolved configs.
        cwd: The repository.

    Returns:
        The resolved paths.
    """
    active = (configs.machine, *configs.states.values())
    regions = {
        real for sc in active for _path, real in tools_policy.resolve_grants(sc.config, cwd).write
    }
    if any(sc.isolation != "full" for sc in active):
        regions.add(tools_policy.HOST_TMP)
    return tuple(sorted(regions))


def unsafe_grants(configs: MachineConfigs, cwd: pathlib.Path) -> list[str]:
    """Return one line per state grant the machine cannot bind safely.

    A run refuses an entry that goes through a link the user can change, and drops a grant
    inside a region its commands write with a warning at its start; a machine runs unattended,
    so it refuses both before any state runs.

    Args:
        configs: The run's resolved configs.
        cwd: The repository.

    Returns:
        The lines, each labelled with the table that holds the grant; empty when every grant stands.
    """
    shared = shared_write_regions(configs, cwd)
    return [
        f"{label}{unsafe.line()}"
        for label, resolved in labelled_configs(configs)
        if resolved is not configs.operator
        for grants in (tools_policy.resolve_grants(resolved.config, cwd, shared_writes=shared),)
        for unsafe in (*grants.stopped, *grants.dropped)
    ]


def agent_config(
    config: config_model.Config,
    *,
    effort: str | None = None,
    remaining_usd: float | None = None,
    max_plan_points: float | None = None,
) -> config_model.Config:
    """Return a copy with a machine agent's effort and spend caps applied.

    Args:
        config: The resolved config for this state.
        effort: The worker's effort, or None to keep the config's.
        remaining_usd: The machine's unspent budget, or None when uncapped.
        max_plan_points: The `budget.max_plan_points` cap, or None to keep the config's.

    Returns:
        The config, revalidated.
    """
    data = config.model_dump(mode="python")
    if effort is not None:
        worker: dict[str, Any] | None = data.setdefault("models", {}).get("worker")
        if worker is None:
            worker = {}
            data["models"]["worker"] = worker
        worker["effort"] = effort
    caps = (config.budget.max_usd, remaining_usd)
    data.setdefault("budget", {})["max_usd"] = min(
        (cap for cap in caps if cap is not None and cap != -1), default=-1.0
    )
    if max_plan_points is not None:
        data.setdefault("budget", {})["max_plan_points"] = max_plan_points
    return config_model.Config.model_validate(data)
