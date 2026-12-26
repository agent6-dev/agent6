# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Resolve local execution controls without probing or granting transport access."""

from __future__ import annotations

import sys
from typing import Literal

from agent6 import kinds
from agent6.config import model as config_model
from agent6.sandbox import detect, jail_launcher


def jail_home_kind(
    config: config_model.Config, isolation: kinds.IsolationLevel
) -> Literal["tmp", "cache", "host"]:
    """Return which HOME a command gets: `auto` is each level's own.

    `tmp` is `full`'s private tmpfs, `cache` is `partial`'s persistent directory, `host` is
    the operator's own HOME where nothing confines the command.

    Args:
        config: The run's config.
        isolation: The resolved isolation level.

    Returns:
        `tmp`, `cache` or `host`.
    """
    word = config.sandbox.home
    if word != "auto":
        return word
    if isolation == "full":
        return "tmp"
    return "cache" if isolation == "partial" else "host"


def resolve_network(
    config: config_model.Config,
    isolation: kinds.IsolationLevel | None,
    *,
    override: kinds.NetworkMode | None = None,
) -> kinds.NetworkMode:
    """Return the network a child gets.

    Clamped to what the level can provide: only `full` has namespaces, so everywhere else the
    child shares this process's network and the policy says so (preflight has refused an
    explicit setting it cannot honour and warned about an automatic one).

    Args:
        config: The run's config.
        isolation: The resolved isolation level; None where it is not resolved, which no
            namespace is known to bound.
        override: A caller's own answer; an MCP server's reachability is the operator's
            per-server choice.

    Returns:
        "host" outside `full`, else the override when given, else `sandbox.network` when it is
        "host" or "listed", else "session".
    """
    if isolation != "full":
        return "host"
    if override is not None:
        return override
    network = config.sandbox.network
    return network if network in ("host", "listed") else "session"


def resolve_run_commands(
    config: config_model.Config, isolation: kinds.IsolationLevel | None
) -> kinds.RunCommands:
    """Return the command permission a run uses: `auto` is `allow` where the jail bounds a command.

    The jail bounds a command's files and its network under `full` isolation with a network
    other than the host's. Everywhere else `auto` asks: below `full`, in a container, on the
    host network, and where the level is not known.

    Args:
        config: The run's config.
        isolation: The resolved isolation level; None where it cannot be resolved.

    Returns:
        `sandbox.run_commands`, its `auto` resolved to "allow" or "ask".
    """
    word = config.sandbox.run_commands
    if word != "auto":
        return word
    bounded = (
        isolation == "full"
        and config.sandbox.isolation != "container"
        and resolve_network(config, isolation) != "host"
    )
    return "allow" if bounded else "ask"


def workspace_protected(
    config: config_model.Config, isolation: kinds.IsolationLevel | None, mode: str
) -> bool:
    """Return whether the session's jailed commands get the whole workspace read-only.

    The jail, the mode's clamp, the headless refusal and the prompt all read this answer. Only
    `full` has the mount namespace that binds the workspace read-only, and only the modes that
    clamp commands (`ask` and `plan`) take the bind: every other mode writes its workspace.

    Args:
        config: The run's config.
        isolation: The resolved isolation level; None where it cannot be resolved.
        mode: The session mode.

    Returns:
        True for an `ask` or a `plan` under `full` isolation, outside a container, unless
        `sandbox.protect_workspace` is "off".
    """
    return (
        kinds.session_kind(mode).clamps_commands
        and isolation == "full"
        and config.sandbox.isolation != "container"
        and config.sandbox.protect_workspace != "off"
    )


def fetch_refusal(
    config: config_model.Config, isolation: kinds.IsolationLevel | None
) -> str | None:
    """Return why the model does not get `fetch`: commands have the network, or no host can pass.

    Args:
        config: The run's config.
        isolation: The resolved isolation level; None where it is not resolved.

    Returns:
        The reason, or None when the model gets `fetch`.
    """
    # `fetch` is redundant when a jailed command already has the network.
    if resolve_network(config, isolation) == "host":
        return "not available (a jailed command has the network)"
    sandbox = config.sandbox
    if not sandbox.hosts and sandbox.hosts_unlisted == "deny":
        return 'not available (sandbox.hosts is empty and sandbox.hosts_unlisted is "deny")'
    return None


def host_git_warning() -> str:
    """Describe where agent6 runs git, independently of the command target.

    Returns:
        The warning on macOS, empty elsewhere.
    """
    if sys.platform == "darwin":
        return "agent6's own git runs on the macOS host, outside any jail."
    return ""


def effective_controls(
    config: config_model.Config, isolation: kinds.IsolationLevel
) -> tuple[kinds.EffectiveControl, ...]:
    """Describe every local sandbox leaf without starting or probing a launcher.

    Resolution is not a successful enforcement probe. Path rows describe the grant policy,
    not the existence of each configured path; startup diagnostics retain skipped grants.

    Args:
        config: The configured sandbox leaves.
        isolation: The resolved local isolation level.

    Returns:
        One immutable row per sandbox leaf.
    """
    sb = config.sandbox
    full, confined = isolation == "full", isolation != "none"
    file_owner: kinds.EnforcementOwner = "agent6" if confined else "host file tools"
    rows: list[kinds.EffectiveControl] = []

    def row(
        name: str,
        effective: kinds.ControlValue,
        behaviour: str,
        owner: kinds.EnforcementOwner = "agent6",
        reason: str = "",
    ) -> None:
        rows.append(
            kinds.EffectiveControl(
                leaf=f"sandbox.{name}",
                configured=getattr(sb, name),
                effective=effective,
                behaviour=behaviour,
                owner=owner,
                reason=reason,
            )
        )

    row(
        "isolation",
        isolation,
        {
            "full": "namespaces, seccomp and supported Landlock",
            "partial": "Landlock and seccomp, no namespaces",
            "none": f"{detect.MACOS_NO_SANDBOX}. {detect.MACOS_ACCESS}"
            if sys.platform == "darwin"
            else "no command confinement",
        }[isolation],
        "agent6" if confined else "unsupported",
        reason="" if confined else host_git_warning(),
    )
    row(
        "network",
        resolve_network(config, isolation),
        "host network"
        if not full or sb.network == "host"
        else "run-private network, https to listed hosts through the proxy"
        if sb.network == "listed"
        else "run-private network",
        "agent6" if full else "unsupported",
        f"{'listed' if sb.network == 'listed' else 'session'} networking requires full isolation"
        if not full and sb.network != "host"
        else "",
    )
    row("home", jail_home_kind(config, isolation), "command HOME selection")
    row(
        "protect_git",
        "on" if full and config.protects_git else "off",
        "read-only command mount and file-tool protection"
        if full and config.protects_git
        else "file-tool protection only"
        if config.protects_git
        else "protection disabled",
        "agent6" if full or not config.protects_git else "host file tools",
        "command-side git protection requires full isolation"
        if not full and config.protects_git
        else "",
    )
    protects_workspace = sb.protect_workspace != "off"
    row(
        "protect_workspace",
        "on" if full and protects_workspace else "off",
        "read-only workspace for commands in ask and plan modes"
        if full and protects_workspace
        else "protection disabled",
        "agent6" if full or not protects_workspace else "unsupported",
        "command-side workspace protection requires full isolation"
        if not full and protects_workspace
        else "",
    )
    row(
        "run_commands",
        resolve_run_commands(config, isolation),
        "command permission; session approvals may change it",
    )
    row(
        "pass_env",
        sb.pass_env if confined else (),
        "commands receive the named variables when set"
        if confined
        else "commands inherit agent6's environment",
    )
    fetch_offered = full and sb.network != "host"
    row(
        "hosts",
        sb.hosts,
        "listed hosts bypass fetch approval; jailed commands reach them over https"
        if fetch_offered and sb.network == "listed"
        else "listed hosts bypass fetch approval"
        if fetch_offered
        else "fetch withheld on host networking",
    )
    row(
        "hosts_unlisted",
        sb.hosts_unlisted,
        "fetch withheld on host networking"
        if not fetch_offered
        else "fetch asks about other hosts"
        if sb.hosts_unlisted == "ask"
        else "fetch refuses other hosts"
        if sb.hosts
        else "fetch withheld: no host is listed",
    )
    if refusal := jail_launcher.local_memory_refusal(sb.memory_limit_mib):
        row("memory_limit_mib", "unsupported", "local memory cap refused", "unsupported", refusal)
    else:
        row(
            "memory_limit_mib",
            sb.memory_limit_mib,
            "per-process RLIMIT_DATA in MiB" if sb.memory_limit_mib > 0 else "no memory cap",
        )
    row(
        "tool_paths",
        sb.tool_paths,
        "read-only folders of programs for commands"
        if confined
        else "not used; commands are unconfined",
        "agent6" if confined else "unsupported",
    )
    for name in ("extra_read_paths", "extra_write_paths"):
        row(
            name,
            getattr(sb, name),
            "resolved grants for commands and host file tools"
            if confined
            else "host file-tool grants only; commands are unconfined",
            file_owner,
        )
    row(
        "extra_device_paths",
        sb.extra_device_paths,
        "device binds and Landlock grants"
        if full
        else "Landlock device grants"
        if confined
        else "no command device restriction",
        "agent6" if confined else "unsupported",
    )
    row(
        "hide_paths",
        sb.hide_paths,
        "command masks and host file-tool denials"
        if full
        else "host file-tool denials; exposed command grants refuse"
        if confined
        else "host file-tool denials only; commands are unconfined",
        file_owner,
    )
    return tuple(sorted(rows, key=lambda control: control.leaf))


def container_controls(config: config_model.Config) -> tuple[kinds.EffectiveControl, ...]:
    """Describe every sandbox leaf as a container run resolves it, without probing.

    The runtime and the container's mounts bound commands; agent6 enforces only what the
    launcher applies inside (the memory cap) and what the host file tools apply (grants and
    hidden paths). An explicit setting a container cannot honor refuses at startup.

    Args:
        config: The configured sandbox leaves, with `sandbox.isolation = "container"`.

    Returns:
        One immutable row per sandbox leaf.
    """
    sb = config.sandbox
    rows: list[kinds.EffectiveControl] = []

    def row(
        name: str,
        effective: kinds.ControlValue,
        behaviour: str,
        owner: kinds.EnforcementOwner,
        reason: str = "",
        probe: kinds.ProbeState = "resolved",
    ) -> None:
        rows.append(
            kinds.EffectiveControl(
                leaf=f"sandbox.{name}",
                configured=getattr(sb, name),
                effective=effective,
                behaviour=behaviour,
                owner=owner,
                probe=probe,
                reason=reason,
            )
        )

    row(
        "isolation",
        "container",
        "commands run inside the selected container",
        "container",
        reason=host_git_warning(),
    )
    row(
        "network",
        "container",
        "the container's network",
        "container",
        f"{sb.network} networking requires full isolation"
        if sb.network in ("session", "listed")
        else "",
        probe="not probed",
    )
    row("home", "host", "the container user's HOME, inherited", "container")
    row(
        "protect_git",
        "off",
        "file-tool protection only" if config.protects_git else "protection disabled",
        "host file tools" if config.protects_git else "agent6",
        "command-side git protection is unsupported in a container" if config.protects_git else "",
    )
    row(
        "protect_workspace",
        "off",
        "protection disabled",
        "agent6" if sb.protect_workspace == "off" else "unsupported",
        "command-side workspace protection is unsupported in a container"
        if sb.protect_workspace != "off"
        else "",
    )
    row(
        "run_commands",
        resolve_run_commands(config, "none"),
        "command permission; session approvals may change it",
        "agent6",
    )
    row("pass_env", (), "not applied; commands use the container's environment", "container")
    for name in ("hosts", "hosts_unlisted"):
        row(
            name,
            getattr(sb, name),
            "fetch withheld; a command inside has the container's network",
            "container",
        )
    row(
        "memory_limit_mib",
        sb.memory_limit_mib,
        "per-process RLIMIT_DATA in MiB, applied by the launcher inside"
        if sb.memory_limit_mib > 0
        else "no memory cap",
        "agent6",
    )
    row("tool_paths", sb.tool_paths, "not used; commands see the container's mounts", "container")
    for name in ("extra_read_paths", "extra_write_paths"):
        row(
            name,
            getattr(sb, name),
            "host file-tool grants only; commands see the container's mounts",
            "host file tools",
        )
    row(
        "extra_device_paths",
        sb.extra_device_paths,
        "not mounted by agent6; the container's devices apply",
        "container",
        "device grants create no container mounts" if sb.extra_device_paths else "",
    )
    row(
        "hide_paths",
        sb.hide_paths,
        "host file-tool denials; a path a container mount exposes refuses at startup",
        "host file tools",
    )
    return tuple(sorted(rows, key=lambda control: control.leaf))
