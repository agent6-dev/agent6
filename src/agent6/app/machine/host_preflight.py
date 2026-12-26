# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Check a machine on the host before `machine run` or `create` drives it.

Refuses a state's `pass_env` the operator did not allow and a `scripts/` grant the run cannot
hold, resolves the machine's read-only protect paths, and builds the operator notify hook. The
hook runs through `finalize.run_notify_hook`, the one runner both notify hooks share.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable, Mapping, Sequence

from agent6 import kinds
from agent6.app import confine, notify_hook
from agent6.app import reporter as app_reporter
from agent6.app.machine import state_configs
from agent6.config import model as config_model
from agent6.machine import schema
from agent6.tools import policy as tools_policy


def machine_pass_env_refusal(
    cfg: config_model.Config, states: Mapping[str, schema.StateSpec]
) -> str | None:
    """Return the refusal naming every tool state asking for a disallowed variable, else None.

    Args:
        cfg: The operator's config: the allowlist is its `[machine].pass_env`, from the global
            or repo config or a `--config FILE` layer, never the machine's file.
        states: The machine's states, by name.

    Returns:
        The refusal, or None when the allowlist covers every variable asked for.
    """
    allowed = set(cfg.machine.pass_env)
    asks = [
        f"[states.{name}] asks for {', '.join(n for n in state.pass_env if n not in allowed)}"
        for name, state in states.items()
        if isinstance(state, schema.ToolState) and any(n not in allowed for n in state.pass_env)
    ]
    if not asks:
        return None
    return (
        f"{'; '.join(asks)}. [machine].pass_env does not allow these environment"
        " variables; list them there, in the global or repo config or a `--config FILE`"
        " layer (never a machine overlay), to pass them."
    )


def scripts_grant_refusal(
    scripts: pathlib.Path,
    configs: state_configs.MachineConfigs,
    states: Mapping[str, schema.StateSpec],
    cwd: pathlib.Path,
    shared_writes: tuple[pathlib.Path, ...],
    policies: Sequence[kinds.JailPolicy],
) -> str | None:
    """Return why the tool states cannot read a bundle's `scripts/` outside the repository.

    The grant is read-only, so it holds only while no state can write the folder through
    another grant; and it obeys `sandbox.hide_paths`, as every grant does.

    Args:
        scripts: The resolved `scripts/` of a bundle outside the repository.
        configs: The run's resolved configs.
        states: The machine's states, by name.
        cwd: The repository.
        shared_writes: The resolved regions any state of the machine may write by config.
        policies: The jail policy each state that runs commands gets; their read-write paths
            add what the run grants, such as a persistent HOME and the instance's `data/`.

    Returns:
        The refusal, or None when every tool state may read the folder.
    """
    granted = {p.resolve() for policy in policies for p in policy.extra_rw_paths}
    for region in (*shared_writes, *sorted(granted - set(shared_writes))):
        if scripts.is_relative_to(region) or region.is_relative_to(scripts):
            if region == tools_policy.HOST_TMP:
                remedy = (
                    "Move the machine out of /tmp, or set sandbox.isolation = 'full', which"
                    " gives each state its own /tmp."
                )
            elif region in shared_writes:
                remedy = "Move the machine, or drop the sandbox.extra_write_paths entry."
            else:
                remedy = "Move the machine out of that folder."
            return (
                f"{scripts} (the machine's scripts folder) overlaps {region}, which a state of"
                " this machine can write, so a tool state could run a script that another"
                f" state rewrote. {remedy}"
            )
    for name, state in states.items():
        if isinstance(state, schema.ToolState):
            resolved = configs.states[name]
            refusal = confine.check_hide_paths_support(
                resolved.config,
                resolved.isolation,
                cwd,
                extra_reads=((scripts, "the machine's scripts folder"),),
            )
            if refusal is not None:
                return refusal
    return None


def machine_protect_paths(
    machine_path: pathlib.Path, cwd: pathlib.Path, config_paths: tuple[pathlib.Path, ...] = ()
) -> tuple[pathlib.Path, ...]:
    """Return the machine file, its `scripts/` bundle and the `--config` files, read-only in jails.

    The `--config` files are part of the operator's ceiling, so a state must not rewrite them.

    Args:
        machine_path: The machine file.
        cwd: The working directory the jails mount.
        config_paths: The `--config` files.

    Returns:
        Those that exist under `cwd`, resolved.
    """
    cwd_r = cwd.resolve()
    out: list[pathlib.Path] = []
    for p in (machine_path, machine_path.parent / "scripts", *config_paths):
        rp = p.resolve()
        if rp.exists() and rp.is_relative_to(cwd_r):
            out.append(rp)
    return tuple(out)


def build_machine_notify_hook(
    cfg: config_model.Config,
    machine_id: str,
    root: pathlib.Path,
    *,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> Callable[[str, str, str, str], None] | None:
    """Return the operator hook fired on `machine.notify` and `machine.end`, or None.

    The argv is `[notify].on_event`, the one hook every notification runs.

    Args:
        cfg: The machine's resolved config.
        machine_id: The hook's `AGENT6_MACHINE_ID`.
        root: The instance dir, passed as `AGENT6_MACHINE_DIR`.
        reporter: Receives the hook's notices on stderr; stdout is the machine's run output.

    Returns:
        The hook, called with the event (`notify` or `end`), the state, the message and the
        level; None when `on_event` is empty.

    Attributes:
        AGENT6_MACHINE_ID: The declared machine name.
        AGENT6_MACHINE_DIR: The absolute path of the instance dir.
        AGENT6_MACHINE_STATE: The state that emitted the event.
    """
    if not cfg.notify.on_event:
        return None

    def fire(kind: str, state: str, message: str, level: str) -> None:
        notify_hook.fire(
            cfg.notify,
            f"machine.{kind}",
            message=message,
            level=level,
            note=reporter.note,
            AGENT6_MACHINE_ID=machine_id,
            AGENT6_MACHINE_DIR=str(root),
            AGENT6_MACHINE_STATE=state,
        )

    return fire
