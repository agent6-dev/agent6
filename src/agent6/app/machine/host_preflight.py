# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Check a machine on the host before `machine run` or `create` drives it.

Refuses a state's `pass_env` the operator did not allow, a `scripts/` grant the run cannot hold
and a hidden path in the instance's `data/`. Resolves the machine's read-only protect paths, warns
where a command could put other machine files in their place, and builds the operator notify hook.
The hook runs through `finalize.run_notify_hook`, the one runner both notify hooks share.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable, Iterable, Mapping, Sequence

from agent6 import kinds
from agent6.app import confine, notify_hook
from agent6.app import reporter as app_reporter
from agent6.app.machine import state_configs
from agent6.app.parallel import launch
from agent6.config import model as config_model
from agent6.machine import schema
from agent6.tools import policy as tools_policy


def machine_pass_env_refusal(
    cfg: config_model.Config, states: Mapping[str, schema.StateSpec]
) -> str | None:
    """Return the refusal naming every tool state asking for a disallowed variable, else None.

    Args:
        cfg: The operator's config: the allowlist is its `[machine].allowed_env`, from the global
            or repo config or a `--config FILE` layer, never the machine's file.
        states: The machine's states, by name.

    Returns:
        The refusal, or None when the allowlist covers every variable asked for.
    """
    allowed = set(cfg.machine.allowed_env)
    asks = [
        f"[states.{name}] asks for {', '.join(n for n in state.pass_env if n not in allowed)}"
        for name, state in states.items()
        if isinstance(state, schema.ToolState) and any(n not in allowed for n in state.pass_env)
    ]
    if not asks:
        return None
    return (
        f"{'; '.join(asks)}. [machine].allowed_env does not allow these environment"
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


def hidden_data_refusal(
    data: pathlib.Path,
    states: Mapping[str, schema.StateSpec],
    configs: state_configs.MachineConfigs,
) -> str | None:
    """Return the refusal for a hidden path in the data folder that tool states are given, or None.

    The launcher binds the folder again after the masks at `full`, and `partial` has no masks.

    Args:
        data: The instance's data folder.
        states: The machine's states, by name.
        configs: The run's resolved configs.

    Returns:
        The refusal for the first entry of a jailed tool state that is the folder or in it. An
        entry that holds the folder is not one: the folder is granted out of it.
    """
    for name, state in states.items():
        resolved = configs.states[name] if isinstance(state, schema.ToolState) else None
        if resolved is None or resolved.isolation == "none":
            continue
        for entry in resolved.config.sandbox.hide_paths:
            if pathlib.Path(entry).resolve().is_relative_to(data.resolve()):
                return (
                    f"sandbox.hide_paths lists {entry!r}, which overlaps {str(data)!r} (the"
                    " machine's data folder). A tool state's command gets that folder whole, so"
                    " nothing in it stays hidden. Drop the entry, or keep what it names outside"
                    " that folder."
                )
    return None


# How a text names the repository of a machine whose states work in clones of it.
_CLONED = "the repository that this machine's states clone"


def _writing(states: Mapping[str, schema.StateSpec]) -> tuple[str, ...]:
    """Return the names of the `tool` and `mode = "run"` states, whose commands write."""
    return tuple(
        name
        for name, state in states.items()
        if isinstance(state, schema.ToolState)
        or (isinstance(state, schema.AgentState) and state.mode == "run")
    )


def _in_clones(states: Mapping[str, schema.StateSpec]) -> bool:
    """Return whether the states work in clones: a `mode = "run"` state makes every one do so."""
    return any(isinstance(states[name], schema.AgentState) for name in _writing(states))


def cloned_repository_refusal(
    cwd: pathlib.Path,
    states: Mapping[str, schema.StateSpec],
    configs: state_configs.MachineConfigs,
) -> str | None:
    """Return the refusal for a write grant on the repository the states clone.

    Args:
        cwd: The working directory, the machine's workspace.
        states: The machine's states, by name.
        configs: The run's resolved configs.

    Returns:
        The refusal of the first state whose own `protect_git = "on"` cannot hold; else None.
    """
    for name in _writing(states) if _in_clones(states) else ():
        own = configs.states[name]
        refusal = confine.repository_refusal(
            own.config, own.isolation, cwd, launch.repository(cwd), _CLONED
        )
        if refusal is not None:
            return refusal
    return None


def _files(
    machine_path: pathlib.Path, config_paths: tuple[pathlib.Path, ...]
) -> tuple[pathlib.Path, ...]:
    return (machine_path, machine_path.parent / "scripts", *config_paths)


def machine_protect_paths(
    machine_path: pathlib.Path, cwd: pathlib.Path, config_paths: tuple[pathlib.Path, ...] = ()
) -> tuple[pathlib.Path, ...]:
    """Return the machine file, its `scripts/` bundle and the `--config` files, read-only in jails.

    The `--config` files are part of the operator's ceiling, so a state must not rewrite them.
    `protected_at` gives what a state's level keeps of them.

    Args:
        machine_path: The machine file.
        cwd: The working directory the jails mount.
        config_paths: The `--config` files.

    Returns:
        Those that exist under `cwd`, resolved.
    """
    cwd_r = cwd.resolve()
    out: list[pathlib.Path] = []
    for p in _files(machine_path, config_paths):
        rp = p.resolve()
        if rp.exists() and rp.is_relative_to(cwd_r):
            out.append(rp)
    return tuple(out)


def protected_at(
    isolation: kinds.IsolationLevel, protect_paths: Iterable[pathlib.Path], cwd: pathlib.Path
) -> tuple[pathlib.Path, ...]:
    """Return what a state's jail binds read-only and its edit tools refuse to write.

    A mount pins its own name and no folder above it, so at `full` a file in a subfolder is kept
    by the whole folder directly below `cwd` that holds it.

    Args:
        isolation: The state's isolation level.
        protect_paths: The machine's files, from `machine_protect_paths`.
        cwd: The working directory they were resolved in.

    Returns:
        At `full` each file directly in `cwd` and each such folder, once; else the files.
    """
    if isolation != "full":
        return tuple(protect_paths)
    root = cwd.resolve()
    kept = (root.joinpath(*path.relative_to(root).parts[:1]) for path in protect_paths)
    return tuple(dict.fromkeys(kept))


def movable_warnings(
    machine_path: pathlib.Path,
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
    states: Mapping[str, schema.StateSpec],
    configs: state_configs.MachineConfigs,
) -> tuple[str, ...]:
    """Return the warnings where commands could write the repository or put other files in place.

    Args:
        machine_path: The machine file, as named.
        cwd: The working directory, the machine's workspace.
        config_paths: The `--config` files, as named.
        states: The machine's states, by name.
        configs: The run's resolved configs.

    Returns:
        For states that work in clones, one warning per write grant that covers the source
        repository or targets its git directory or a path inside it. Then one per grant that lets
        commands move the workspace, and one per link that they can change on the way to a file:
        none unless the workspace holds a file of the machine, under its name or its resolved one,
        and a `tool` or `mode = "run"` state resolves to `full`.
    """
    root = cwd.resolve()
    lines: list[str] = []
    for name in _writing(states) if _in_clones(states) else ():
        own = configs.states[name]
        lines += confine.repository_warnings(
            own.config, own.isolation, cwd, launch.repository(cwd), _CLONED
        )
    names = [cwd / path for path in _files(machine_path, config_paths)]
    if not any(path.is_relative_to(root) for name in names for path in (name, name.resolve())):
        return tuple(dict.fromkeys(lines))
    kept = protected_at("full", machine_protect_paths(machine_path, cwd, config_paths), cwd)
    for name in _writing(states):
        if configs.states[name].isolation != "full":
            continue
        cfg = configs.states[name].config
        jails = confine.jail_writes(cfg, cwd)
        lines += [
            f"jailed commands can rename {folder}, which holds this machine's workspace {root},"
            f" because it sits inside {grant.path} ({grant.key}). A command could then put other"
            " machine files in its place. Grant the folders below"
            f" {grant.path} that commands write."
            for folder, grant in confine.folder_moves(root, jails)
        ]
        writable = {grant.real for jail in jails for grant in jail}
        pinned = confine.pinned_paths(cfg, cwd, kept)
        links = (confine.changeable_link(path, writable, pinned) for path in names)
        lines += [
            f"jailed commands can change the link {link.link} -> {link.target}, which leads to this"
            " machine's files. A command could then put other machine files in its place. Replace"
            f" the link with the {'file' if link.target.is_file() else 'folder'} it leads to."
            for link in links
            if link is not None
        ]
    return tuple(dict.fromkeys(lines))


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
