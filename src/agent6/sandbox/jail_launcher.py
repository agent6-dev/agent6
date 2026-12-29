# SPDX-License-Identifier: Apache-2.0
"""Find the jail launcher and prepare its policy and child setup."""

from __future__ import annotations

import ctypes
import errno
import fcntl
import os
import pathlib
import resource
import shutil
import signal
import sys
import termios
from collections.abc import Callable
from typing import Any, NoReturn

from agent6 import kinds, paths

# Loaded at import, never between fork and exec: a post-fork dlopen can deadlock on malloc.
LIBC: ctypes.CDLL | None = ctypes.CDLL(None, use_errno=True) if sys.platform == "linux" else None


def die_with_parent(parent_pid: int, sig: int = signal.SIGTERM) -> Callable[[], None]:
    """Return a `preexec_fn` tying the child's life to its parent through PDEATHSIG.

    The kernel delivers the signal on any parent death, SIGKILL included; the
    re-check closes the window where the parent died before the prctl landed. A
    no-op off Linux. Launcher spawns tie with SIGKILL, machine children with SIGTERM.

    Args:
        parent_pid: The parent whose death ends the child.
        sig: The signal the kernel delivers.

    Returns:
        The function to run in the child before exec.
    """

    def _setup() -> None:
        if LIBC is None:
            return
        LIBC.prctl(1, sig)  # PR_SET_PDEATHSIG
        if os.getppid() != parent_pid:
            os._exit(128 + sig)

    return _setup


def tied_to_agent(controlling_terminal: bool) -> Callable[[], None]:
    """Return the `preexec_fn` that ties a child to this process.

    Args:
        controlling_terminal: Make the terminal on stdin the child's new session's
            controlling terminal, so its signals and job control reach the foreground group.

    Returns:
        The function to run in the child before exec.
    """
    tie = die_with_parent(os.getpid(), sig=signal.SIGKILL)

    def _setup() -> None:
        tie()
        if controlling_terminal:
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)

    return _setup


def unconfined_command(
    memory_limit_mib: int, *, controlling_terminal: bool = False
) -> Callable[[], None]:
    """Return the `preexec_fn` of a command that no launcher starts.

    It does what the launcher does for its commands: the tie, the memory cap, and SIGINT and
    SIGQUIT at their default, since exec keeps a signal ignored that agent6's parent ignores.

    Args:
        memory_limit_mib: The RLIMIT_DATA cap in MiB; -1 is no cap.
        controlling_terminal: As `tied_to_agent` takes it.

    Returns:
        The function to run in the child before exec.
    """
    tie = tied_to_agent(controlling_terminal)
    cap = memory_cap(memory_limit_mib)

    def _setup() -> None:
        tie()
        cap()
        for signum in (signal.SIGINT, signal.SIGQUIT):
            signal.signal(signum, signal.SIG_DFL)

    return _setup


# The launcher hides its /proc entry from the command and runs with an empty environment, so its
# environ cannot leak the operator's provider key.
# The launcher reads nothing from its environment; the policy arrives on stdin.
LAUNCHER_ENV: dict[str, str] = {}


class JailUnavailableError(Exception):
    """The launcher is missing, refused to set up, or left something running."""


class JailBinaryError(JailUnavailableError):
    """The launcher binary is missing or the kernel refuses to execute it.

    Says nothing about the host's namespaces.
    """


def lossy_text(v: object) -> str:
    """Return child or launcher output as text, decoding bytes lossily.

    Command output is not guaranteed UTF-8; a lossy result beats a dropped stream.

    Args:
        v: Bytes, a str, or None from a drained pipe.

    Returns:
        The text; "" for anything but bytes or str.
    """
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    return v if isinstance(v, str) else ""


# The operator's override, checked before the bundled binary.
ENV_VAR = "AGENT6_JAIL_BIN"


def macos_supervisor() -> pathlib.Path | None:
    """Return the local command supervisor's path on macOS, None on other hosts."""
    if sys.platform != "darwin":
        return None
    if override := os.environ.get(ENV_VAR):
        # A bare filename is a path too. Never search PATH for a supervisor.
        return pathlib.Path(override).absolute()
    return pathlib.Path(__file__).resolve().parent / "_bin" / "agent6-launcher"


def macos_supervisor_failure(binary: pathlib.Path, reason: str) -> str:
    """Return the selected executable and the remedy for a failed start or handshake."""
    return (
        f"macOS command supervisor at {binary}: {reason}."
        f" Install the native agent6-launcher or set {ENV_VAR} to a macOS build."
    )


def locate_jail_binary() -> pathlib.Path | None:
    """Return the Linux jail binary: the override, else the bundled one, else PATH.

    No source-tree fallback: the build hook compiles the crate into `sandbox/_bin/`
    on every install, editable ones included. Point `AGENT6_JAIL_BIN` at a
    `cargo build` output while iterating on the crate.

    Returns:
        The binary's path, or None when none is found.
    """
    override = os.environ.get(ENV_VAR)
    if override:
        p = pathlib.Path(override)
        return p if p.is_file() else None
    bundled = pathlib.Path(__file__).resolve().parent / "_bin" / "agent6-jail"
    if bundled.is_file():
        return bundled
    found = shutil.which("agent6-jail")
    return pathlib.Path(found) if found else None


def policy_spec(policy: kinds.JailPolicy) -> dict[str, Any]:
    """Return the launcher's policy spec, JSON-shaped; the caller encodes it.

    An absent `mode` is the launcher's "once"; the exec and serve callers add theirs.
    At `full` and `partial` the launcher follows no link, so the workspace and the protected
    paths are resolved here. At `none` it resolves the workspace, which can be a container's.

    Args:
        policy: The jail policy.

    Returns:
        Each policy field under its launcher key; `hide_paths` also holds agent6's private dirs.
    """
    # A `.git` link and the folder it leads to are one mount.
    protected = dict.fromkeys(str(p.resolve()) for p in policy.extra_protect_paths)
    return {
        "isolation": policy.isolation,
        "cwd": str(policy.cwd if policy.isolation == "none" else policy.cwd.resolve()),
        "argv": list(policy.argv),
        "env": [list(pair) for pair in policy.env],
        # The door is the agent process's: to the launcher a `listed` child is a `session` one.
        "network": "session" if policy.network == "listed" else policy.network,
        "extra_ro_paths": [str(p) for p in policy.extra_ro_paths],
        "extra_rw_paths": [str(p) for p in policy.extra_rw_paths],
        "grant_sources": [[str(path), str(real)] for path, real in policy.grant_sources],
        "home": dict(policy.env).get("HOME", ""),
        "home_links": [[str(place), str(path)] for place, path in policy.home_links],
        "extra_device_paths": [str(p) for p in policy.extra_device_paths],
        "extra_protect_paths": list(protected),
        "tool_paths": [str(p) for p in policy.tool_paths],
        # The builtin private set is unioned at this one choke point, so no policy can omit it:
        # secrets and state never enter the jail even under a $HOME-wide grant.
        "hide_paths": sorted({str(p) for p in paths.hidden_paths(policy.hide_paths)}),
        "timeout_s": policy.timeout_s,
        # The launcher's wire key keeps the old suffix.
        "memory_limit_mib": max(0, policy.memory_limit_mib),
    }


def local_memory_refusal(memory_limit_mib: int) -> str | None:
    """Return the refusal for a memory cap this host cannot enforce on local commands."""
    if sys.platform == "darwin" and memory_limit_mib > 0:
        return (
            f"agent6 cannot enforce a {memory_limit_mib} MiB per-process cap"
            " on local macOS commands."
            " Set sandbox.memory_limit_mib = -1 for no cap or run commands on Linux."
        )
    return None


def memory_cap(memory_limit_mib: int) -> Callable[[], None]:
    """Return a `preexec_fn` setting the child's RLIMIT_DATA, as the launcher does under `none`.

    Args:
        memory_limit_mib: The cap in MiB; -1 is no cap.

    Returns:
        The function to run in the child before exec.

    Raises:
        JailUnavailableError: This host cannot enforce the requested cap.
    """
    if refusal := local_memory_refusal(memory_limit_mib):
        raise JailUnavailableError(refusal)

    def _setup() -> None:
        if memory_limit_mib > 0:
            limit = memory_limit_mib << 20
            resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))

    return _setup


def require_jail_binary() -> pathlib.Path:
    """Return the launcher binary.

    Returns:
        The path `locate_jail_binary` found.

    Raises:
        JailBinaryError: No binary was found; the message names the remedies.
    """
    binary = locate_jail_binary()
    if binary is None:
        raise JailBinaryError(
            "agent6-jail binary not found. Install agent6 from a built wheel,"
            " run `uv sync --reinstall-package agent6` in a source checkout with cargo on PATH,"
            f" or set {ENV_VAR} to a `cargo build` output."
        )
    return binary


def raise_for_exec_failure(binary: pathlib.Path, exc: OSError) -> NoReturn:
    """Re-raise the launcher's spawn failure, as the binary's refusal when it is one.

    Args:
        binary: The launcher that failed to start.
        exc: The spawn's OSError.

    Raises:
        JailBinaryError: The kernel refused to execute the binary (ENOEXEC: a build
            for another architecture; EACCES: no exec bit).
        OSError: Any other spawn failure (fork or descriptor pressure), unchanged.
    """
    if exc.errno not in (errno.ENOEXEC, errno.EACCES):
        raise exc
    raise JailBinaryError(
        f"agent6-jail at {binary} cannot be executed: {exc.strerror}."
        " Reinstall the bundled binary with `uv sync --reinstall-package agent6`,"
        f" or point {ENV_VAR} at a build for this host."
    ) from exc
