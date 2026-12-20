# SPDX-License-Identifier: Apache-2.0
"""Track live launchers and reap children left by a command."""

from __future__ import annotations

import contextlib
import ctypes
import os
import pathlib
import signal
import threading
import time

from agent6 import kinds
from agent6.sandbox import jail_launcher

# Escapee reaping, after a one-off launch or a spawn under `partial` and a spawn under `none`.
# `partial` has no PID namespace: a setsid() child survives the launcher's killpg and reparents
# to init, so the agent is a subreaper and kills what lands on it once the command returns.
# Under `full` the command's PID namespace has an init tied to the launcher, and the kernel ends
# every process in it when that init exits, so nothing alive lands on the agent. A `full` launch
# sweeps only in an agent that is a subreaper: it adopts the dead init of a launcher it killed.
# A run's commands go through the launcher's supervisor instead, where each job's worker is the
# subreaper that ends what its command left. A process is the command's only if it appeared
# during the call and sits outside the agent's session; the launcher runs in its own, so a
# same-session child (git) is never swept.
PR_SET_CHILD_SUBREAPER = 36
subreaper = threading.Event()
SWEEP_DEADLINE_S = 5.0
sweep_lock = threading.Lock()
live_launchers: set[int] = set()
# Children started on purpose in their own session (a `/btw` ask, a child, the claude_code
# provider's child): they look exactly like an escapee, so every such spawn registers here.
own_detached: set[int] = set()


def become_subreaper() -> None:
    """Make this process a subreaper, once.

    Raises:
        JailUnavailableError: The prctl failed; a command could then outlive its call.
    """
    if subreaper.is_set():
        return
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.restype = ctypes.c_int
    if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise jail_launcher.JailUnavailableError(
            f"prctl(PR_SET_CHILD_SUBREAPER) failed: {os.strerror(err)}."
            " Without it a sandboxed command could leave a process running after it returns."
        )
    subreaper.set()


def children_before(isolation: kinds.IsolationLevel) -> frozenset[int] | None:
    """Return this process's children before a launch, or None when the launch sweeps nothing.

    Args:
        isolation: The launch's level.

    Returns:
        The snapshot; None under `full` in a process that is no subreaper.
    """
    if isolation == "full" and not subreaper.is_set():
        return None
    return frozenset(own_children())


def keep_out_of_the_sweep(pid: int) -> None:
    """Mark a pid as a child agent6 started deliberately, not an escapee.

    Called right after a detached spawn; each sweep drops the pids that are no longer
    children, so a recycled pid is never spared.

    Args:
        pid: The child, started in a session of its own.
    """
    own_detached.add(pid)


def own_children() -> dict[int, int]:
    """Return this process's children as `{pid: session id}`, right now.

    Read as bytes: comm is whatever a process named itself, so one hostile name
    must not break the scan.

    Returns:
        The children found. Empty without /proc: the sweep is a Linux mechanism, and an
        error here would leave a running background command untracked.
    """
    me = str(os.getpid()).encode()
    found: dict[int, int] = {}
    try:
        entries = list(pathlib.Path("/proc").iterdir())
    except OSError:
        return found
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_bytes()
        except OSError:
            continue
        # comm can hold spaces and parens; after its closing one: state, ppid, pgrp, session.
        fields = stat[stat.rfind(b")") + 1 :].split()
        if len(fields) > 3 and fields[1] == me:
            found[int(entry.name)] = int(fields[3])
    return found


def forget_launcher(pid: int) -> None:
    """Drop a finished launcher from the set the sweep spares."""
    with sweep_lock:
        live_launchers.discard(pid)


def signal_group(pid: int, sig: int = signal.SIGKILL) -> None:
    """Signal a pid's process group, or the pid alone when it leads none or we are in it.

    A pgid is a leader's pid, reusable once that leader is reaped: one that is not
    the pid belongs to a leader we do not hold, and under sudo a recycled one would
    kill an unrelated group as root. The sweep holds its launchers unreaped, so
    their pgids cannot recycle; a stop's window is its identity check to the signal.

    Args:
        pid: The target.
        sig: The signal.
    """
    if pid == os.getpid():
        return
    with contextlib.suppress(OSError):
        pgid = os.getpgid(pid)
        if pgid == pid and pgid != os.getpgrp():
            os.killpg(pid, sig)
        else:
            os.kill(pid, sig)


def kill_escapees(exclude: frozenset[int]) -> frozenset[int]:
    """Kill what the command left behind.

    Args:
        exclude: Pids that are not the command's.

    Returns:
        The pids still alive at the deadline.
    """
    our_session = os.getsid(0)
    deadline = time.monotonic() + SWEEP_DEADLINE_S
    with sweep_lock:
        while True:
            children = own_children()
            # A spared pid that is no longer a child would spare the next process to get it.
            live_launchers.intersection_update(children)
            own_detached.intersection_update(children)
            escapees = {
                pid
                for pid, session in children.items()
                if session != our_session
                and pid not in exclude
                and pid not in live_launchers
                and pid not in own_detached
            }
            if not escapees:
                return frozenset()
            for pid in escapees:
                signal_group(pid)
                with contextlib.suppress(OSError):
                    # WNOHANG: a child in uninterruptible sleep must not hold the sweep lock.
                    os.waitpid(pid, os.WNOHANG)
            if time.monotonic() >= deadline:
                return frozenset(escapees)
            time.sleep(0.01)  # killing one layer reparents the next here


def survivors_message(pids: frozenset[int]) -> str:
    """Return the error text for pids a sweep could not kill."""
    return (
        f"could not kill everything the command left running (pids {sorted(pids)});"
        " a process would have outlived this run."
    )
