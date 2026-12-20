# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Launch the Linux jail or the unconfined macOS supervisor.

A `JailPolicy` goes to the launcher as JSON; the child's stdout, stderr and exit
code come back in its output. A missing launcher raises `JailUnavailableError`;
only a policy whose isolation is `none` runs as a plain subprocess.
"""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import functools
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from typing import IO

from agent6 import child_env, kinds
from agent6.sandbox import jail_launcher, jail_network

_LAUNCHER_GRACE_S = 5.0


def _run_unsandboxed(policy: kinds.JailPolicy) -> kinds.CommandResult:
    """Run the policy's argv as a plain subprocess, with no confinement.

    The `none` isolation. The parent environment minus git's repository location, overlaid with
    the policy's, minus agent6's provider keys (`child_env.unjailed_env`). The
    sandbox-only knobs (network, paths) have no effect here; the memory cap and
    the timeout apply as they do in the launcher.

    Args:
        policy: The policy; only argv, cwd, env, memory cap and timeout apply.

    Returns:
        The command's result; a timeout is rc 124, as in the jail.
    """
    env = child_env.unjailed_env(dict(policy.env))
    start = time.monotonic()
    # Bytes, decoded lossily: text=True would raise out of communicate() on a non-UTF-8 byte.
    try:
        proc = subprocess.run(
            list(policy.argv),
            cwd=str(policy.cwd),
            env=env,
            capture_output=True,
            check=False,
            preexec_fn=jail_launcher.tied_to_agent(False, policy.memory_limit_mib),
            # <= 0 is no wall-clock kill (`agent6 exec`, a command whose check-in replaces it).
            timeout=policy.timeout_s if policy.timeout_s > 0 else None,
        )
    except subprocess.TimeoutExpired as exc:
        return kinds.CommandResult(
            argv=tuple(policy.argv),
            returncode=124,
            stdout=jail_launcher.lossy_text(exc.stdout),
            stderr=jail_launcher.lossy_text(exc.stderr),
            duration_s=time.monotonic() - start,
            timed_out=True,
        )
    duration = time.monotonic() - start
    return kinds.CommandResult(
        argv=tuple(policy.argv),
        returncode=proc.returncode,
        stdout=jail_launcher.lossy_text(proc.stdout),
        stderr=jail_launcher.lossy_text(proc.stderr),
        duration_s=duration,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class NamespaceProbe:
    """The full-jail trial's verdict and failure text."""

    works: bool
    failure: str | None = None


# Every procfs has it, with no kernel option; a jail whose own /proc did not mount has none.
_PROC_PROBE = ("/usr/bin/cat", "/proc/self/status")
_NO_PROC = (
    "the jail has no /proc of its own (cat /proc/self/status exited 1), as in a container that"
    " masks /proc paths: Docker's `--security-opt systempaths=unconfined` or Podman's"
    " `--security-opt 'unmask=/proc/*'` lets the jail mount it"
)


@functools.lru_cache(maxsize=1)
def namespaces_work() -> NamespaceProbe:
    """Return whether the jail binary can run `full` `sandbox.isolation` on this host.

    The authoritative probe: `detect.probe_userns_supported` under-reports on an
    AppArmor-restricted host whose profile grants userns to the jail binary but not
    to `/usr/bin/unshare`. The jail's own /proc is part of `full`: a run's jail session
    reads it. Cached for the process lifetime.

    Returns:
        Whether a `full` jail read /proc/self/status, with the failure text when it did not.

    Raises:
        JailBinaryError: The kernel cannot execute the binary; that says nothing about
            namespaces, so the callers refuse with it.
    """
    if not pathlib.Path(_PROC_PROBE[0]).exists():
        return NamespaceProbe(False, f"{_PROC_PROBE[0]} is missing")
    probe_cwd = pathlib.Path(tempfile.gettempdir())
    try:
        res = run_in_jail(
            kinds.JailPolicy(
                cwd=probe_cwd,
                argv=_PROC_PROBE,
                isolation="full",
                network="none",
                timeout_s=10.0,
            )
        )
    except jail_launcher.JailBinaryError:
        raise
    except jail_launcher.JailUnavailableError as exc:
        return NamespaceProbe(False, str(exc))
    if res.returncode == 0:
        return NamespaceProbe(True)
    # cat ran and could not open the file; an exec failure (127) or the deadline (124) is not that.
    if res.returncode == 1:
        return NamespaceProbe(False, _NO_PROC)
    return NamespaceProbe(False, res.stderr.strip() or f"exited {res.returncode}")


def spawn_launcher(
    binary: pathlib.Path,
    args: Sequence[str],
    *,
    stdin: int | IO[bytes] | None,
    stdout: int | IO[bytes] | None,
    stderr: int | IO[bytes] | None,
    pass_fds: Sequence[int] = (),
    die_with_agent: bool = True,
    controlling_terminal: bool = False,
) -> subprocess.Popen[bytes]:
    """Start the launcher in its own session and register it live for the escapee sweep.

    Its own session makes a hang one killpg away, pidns-init and grandchildren
    included; the sweep lock keeps the sweep from seeing it half-registered.

    Args:
        binary: The launcher.
        args: Its flags.
        stdin: The launcher's stdin.
        stdout: The launcher's stdout.
        stderr: The launcher's stderr.
        pass_fds: Descriptors the launcher inherits.
        die_with_agent: Tie the launcher to this process; a background job stays untied.
        controlling_terminal: Make the terminal on stdin the launcher's controlling terminal.

    Returns:
        The launcher process.

    Raises:
        JailBinaryError: The kernel refused to execute the binary.
    """
    try:
        with sweep_lock:
            proc = subprocess.Popen(
                [str(binary), *args],
                stdin=stdin,
                stdout=stdout,
                stderr=stderr,
                pass_fds=pass_fds,
                start_new_session=True,
                preexec_fn=(  # noqa: PLW1509
                    jail_launcher.tied_to_agent(controlling_terminal) if die_with_agent else None
                ),
                env=jail_launcher.LAUNCHER_ENV,
            )
            live_launchers.add(proc.pid)
    except OSError as exc:
        # Popen names the executable on exec failure, not on fork or pipe failure.
        if sys.platform == "darwin" and exc.filename is not None:
            raise jail_launcher.JailBinaryError(
                jail_launcher.macos_supervisor_failure(binary, exc.strerror or str(exc))
            ) from exc
        jail_launcher.raise_for_exec_failure(binary, exc)
    return proc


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
_PR_SET_CHILD_SUBREAPER = 36
_subreaper = threading.Event()
_SWEEP_DEADLINE_S = 5.0
sweep_lock = threading.Lock()
live_launchers: set[int] = set()
# Children started on purpose in their own session (a `/btw` ask, a child, the claude_code
# provider's child): they look exactly like an escapee, so every such spawn registers here.
_own_detached: set[int] = set()


def become_subreaper() -> None:
    """Make this process a subreaper, once.

    Raises:
        JailUnavailableError: The prctl failed; a command could then outlive its call.
    """
    if _subreaper.is_set():
        return
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.restype = ctypes.c_int
    if libc.prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise jail_launcher.JailUnavailableError(
            f"prctl(PR_SET_CHILD_SUBREAPER) failed: {os.strerror(err)}."
            " Without it a sandboxed command could leave a process running after it returns."
        )
    _subreaper.set()


def _children_before(isolation: kinds.IsolationLevel) -> frozenset[int] | None:
    """Return this process's children before a launch, or None when the launch sweeps nothing.

    Args:
        isolation: The launch's level.

    Returns:
        The snapshot; None under `full` in a process that is no subreaper.
    """
    if isolation == "full" and not _subreaper.is_set():
        return None
    return frozenset(own_children())


def keep_out_of_the_sweep(pid: int) -> None:
    """Mark a pid as a child agent6 started deliberately, not an escapee.

    Called right after a detached spawn; each sweep drops the pids that are no longer
    children, so a recycled pid is never spared.

    Args:
        pid: The child, started in a session of its own.
    """
    _own_detached.add(pid)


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
    deadline = time.monotonic() + _SWEEP_DEADLINE_S
    with sweep_lock:
        while True:
            children = own_children()
            # A spared pid that is no longer a child would spare the next process to get it.
            live_launchers.intersection_update(children)
            _own_detached.intersection_update(children)
            escapees = {
                pid
                for pid, session in children.items()
                if session != our_session
                and pid not in exclude
                and pid not in live_launchers
                and pid not in _own_detached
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


class JailedProcess:
    """A jailed child agent6 talks to for a whole session, such as an MCP server.

    `close` bounds the child's lifetime: it signals the launcher's group, reaps it,
    then sweeps the escapees that reparented onto the agent, since outside a PID
    namespace signalling the launcher pid alone leaves a setsid child running.
    Under `full` it sweeps only in a subreaper, to reap the launcher's dead init.

    Attributes:
        popen: The launcher process.
        stdin: The child's stdin, as the Popen holds it.
        stdout: The child's stdout.
        stderr: The child's stderr.
    """

    def __init__(self, proc: subprocess.Popen[bytes], before: frozenset[int] | None) -> None:
        self.popen = proc
        self.stdin = proc.stdin
        self.stdout = proc.stdout
        self.stderr = proc.stderr
        # The own-children snapshot from before the launch; None when the close sweeps nothing.
        self._before = before

    def close(self) -> frozenset[int]:
        """End the child, its group and its escapees; best-effort and idempotent.

        Returns:
            The pids the sweep could not kill; the caller says so.
        """
        proc = self.popen
        if proc.stdin is not None:
            # On its own thread: the flush, or a write blocked on another thread, waits forever on
            # a child that stopped reading. The signals below end the child and so the write.
            closer = threading.Thread(target=_close_quietly, args=(proc.stdin,), daemon=True)
            closer.start()
            closer.join(timeout=_STDIN_CLOSE_WAIT_S)
        if proc.poll() is None:
            # Its own group leader and held unreaped, so its pgid is its pid and cannot recycle.
            with contextlib.suppress(OSError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    os.killpg(proc.pid, signal.SIGKILL)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=1.0)
        forget_launcher(proc.pid)
        if self._before is None:
            return frozenset()
        return kill_escapees(self._before | {proc.pid})


# How long a teardown waits for the child's stdin to close before it signals the child.
_STDIN_CLOSE_WAIT_S = 1.0


def _close_quietly(stream: IO[bytes]) -> None:
    """Close a pipe to a child, ignoring the child being gone."""
    with contextlib.suppress(OSError):
        stream.close()


def spawn_in_jail(
    policy: kinds.JailPolicy,
    *,
    stdin: int | None = None,
    stdout: int | None = None,
    stderr: int | None = None,
    session_net: jail_network.SessionNetwork | None = None,
    controlling_terminal: bool = False,
) -> JailedProcess:
    """Start the policy's argv in the sandbox and return a handle to talk to it.

    The transport for a child agent6 talks to for the whole session (an MCP server
    on a JSON-RPC pipe), with the same policy, launcher and layers as `run_in_jail`.
    The child's stdio is the caller's, straight through every layer, so the policy
    travels on a separate descriptor the launcher reads and closes before the
    child exists. `isolation = "none"` spawns the command directly.

    Args:
        policy: The jail policy.
        stdin: The child's stdin.
        stdout: The child's stdout.
        stderr: The child's stderr.
        session_net: The run's session network, when one exists.
        controlling_terminal: Make the terminal on stdin the controlling terminal of the
            child's session, with the command in its foreground group.

    Returns:
        The handle; its `close` bounds the child's lifetime.

    Raises:
        JailBinaryError: The launcher is missing or cannot be executed.
        JailUnavailableError: The memory cap is unsupported or a required network is missing.
    """
    argv = list(policy.argv)
    # Any later child of this process not in the snapshot escaped the server; close sweeps it.
    before = _children_before(policy.isolation)
    if policy.isolation == "none":
        with sweep_lock:
            proc = subprocess.Popen(
                argv,
                stdin=stdin,
                stdout=stdout,
                stderr=stderr,
                env=dict(policy.env),
                cwd=policy.cwd,
                start_new_session=True,
                preexec_fn=jail_launcher.tied_to_agent(  # noqa: PLW1509
                    controlling_terminal, policy.memory_limit_mib
                ),
            )
            # In its own session, so unregistered a sibling handle's close would sweep it.
            live_launchers.add(proc.pid)
        return JailedProcess(proc, before)
    binary = jail_launcher.require_jail_binary()
    spec = jail_launcher.policy_spec(policy)
    spec["mode"] = "exec"
    if policy.isolation == "partial":
        become_subreaper()
    # pass_fds keeps the descriptor's number in the child, so the launcher is told the real one.
    join_args, join_fds = jail_network.network_join_args(policy, session_net)
    policy_r, policy_w = os.pipe()
    try:
        proc = spawn_launcher(
            binary,
            ["--policy-fd", str(policy_r), *join_args],
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            pass_fds=(policy_r, *join_fds),
            controlling_terminal=controlling_terminal,
        )
    except BaseException:
        os.close(policy_w)
        raise
    finally:
        # Held here, the read end would keep the launcher from ever seeing EOF.
        os.close(policy_r)
    # After the spawn: a policy larger than the pipe buffer would block until the reader exists.
    with os.fdopen(policy_w, "wb") as handle:
        handle.write((json.dumps(spec) + "\n").encode())
    return JailedProcess(proc, before)


def run_in_jail(
    policy: kinds.JailPolicy, *, session_net: jail_network.SessionNetwork | None = None
) -> kinds.CommandResult:
    """Run the policy's argv inside the sandbox and collect its result.

    The `none` isolation runs the command as a plain subprocess: the one place an
    LLM-influenced argv runs without the jail, so agent6 works where the kernel
    sandbox does not exist. `auto` reaches it only on a host with no confinement
    mechanism; an explicit `none`, `--disable-sandbox` or
    `AGENT6_DISABLE_SANDBOX=1` selects it anywhere, and the CLI warns
    before any such run. Both real levels go through the Rust launcher.

    Args:
        policy: The jail policy.
        session_net: The run's session network, when one exists.

    Returns:
        The command's result; a timeout is rc 124, an unexecutable argv rc 127.

    Raises:
        JailUnavailableError: The memory cap is unsupported, the launcher is missing,
            setup failed or a process the command left behind could not be killed.
    """
    if policy.isolation == "none":
        return _run_unsandboxed(policy)
    binary = jail_launcher.require_jail_binary()
    join_args, join_fds = jail_network.network_join_args(policy, session_net)
    spec = json.dumps(jail_launcher.policy_spec(policy))
    start = time.monotonic()
    if policy.isolation == "partial":
        become_subreaper()
    # Any later child of this process not in the snapshot escaped the command.
    before = _children_before(policy.isolation)
    launcher = spawn_launcher(
        binary,
        join_args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=join_fds,
    )
    survivors: frozenset[int] = frozenset()
    try:
        result = _launcher_result(launcher, policy, spec, start, binary)
    finally:
        if launcher.poll() is None:
            # Abandoned mid-command: its own group leader and held unreaped, so its pgid is its pid.
            try:
                os.killpg(launcher.pid, signal.SIGKILL)
            except OSError:
                launcher.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                launcher.communicate(timeout=_LAUNCHER_GRACE_S)
        forget_launcher(launcher.pid)
        if before is not None:
            survivors = kill_escapees(before | {launcher.pid})
    if survivors:
        raise jail_launcher.JailUnavailableError(survivors_message(survivors))
    return result


def survivors_message(pids: frozenset[int]) -> str:
    """Return the error text for pids a sweep could not kill."""
    return (
        f"could not kill everything the command left running (pids {sorted(pids)});"
        " a process would have outlived this run."
    )


def _exec_error(program: str, diagnostic: str) -> str:
    """Format a spawn failure from either launcher path.

    Args:
        program: The command's first argument.
        diagnostic: The launcher's error text.

    Returns:
        The program name and the reported cause.
    """
    reason = diagnostic.removeprefix("agent6-jail: ").removeprefix("child execution failed: ")
    return f"{program}: execution failed: {reason}"


def _launcher_result(
    launcher: subprocess.Popen[bytes],
    policy: kinds.JailPolicy,
    spec: str,
    start: float,
    binary: pathlib.Path,
) -> kinds.CommandResult:
    """Feed the launcher its spec and read the command's result back.

    Args:
        launcher: The spawned launcher.
        policy: The policy it runs.
        spec: The encoded policy.
        start: When the command started, for the duration.
        binary: The launcher's path, for the error text.

    Returns:
        The command's result; a launcher timeout is rc 124, an unexecutable argv rc 127.

    Raises:
        JailUnavailableError: The launcher failed setup or wrote no result.
    """
    # The launcher enforces the command's deadline; this bounds only its teardown after it.
    wait_s = policy.timeout_s + _LAUNCHER_GRACE_S if policy.timeout_s > 0 else None
    try:
        raw_out, raw_err = launcher.communicate(input=spec.encode(), timeout=wait_s)
    except subprocess.TimeoutExpired as exc:
        try:
            os.killpg(launcher.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            launcher.kill()
        try:
            raw_out, raw_err = launcher.communicate(timeout=_LAUNCHER_GRACE_S)
        except subprocess.TimeoutExpired:
            raw_out, raw_err = b"", b""
        return kinds.CommandResult(
            argv=tuple(policy.argv),
            returncode=124,
            stdout=jail_launcher.lossy_text(raw_out) or jail_launcher.lossy_text(exc.stdout),
            stderr=jail_launcher.lossy_text(raw_err) or jail_launcher.lossy_text(exc.stderr),
            duration_s=time.monotonic() - start,
            timed_out=True,
        )
    proc = subprocess.CompletedProcess(
        args=[str(binary)],
        returncode=launcher.returncode,
        stdout=jail_launcher.lossy_text(raw_out),
        stderr=jail_launcher.lossy_text(raw_err),
    )
    duration = time.monotonic() - start
    # A non-zero launcher is a setup failure, except a child that could not be executed: that
    # is an ordinary 127, so the model fixes its argv instead of concluding the sandbox is broken.
    if proc.returncode != 0:
        stderr = proc.stderr.strip()
        if "child execution failed" in stderr:
            return kinds.CommandResult(
                argv=tuple(policy.argv),
                returncode=127,
                stdout="",
                stderr=_exec_error(policy.argv[0], stderr),
                duration_s=duration,
                exec_failed=True,
            )
        raise jail_launcher.JailUnavailableError(
            f"agent6-jail launcher exited {proc.returncode}: {stderr}"
        )
    try:
        result_json = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise jail_launcher.JailUnavailableError(
            f"agent6-jail produced unparseable output: {proc.stdout!r}"
        ) from exc
    return _with_launcher_warnings(
        result_from_json(result_json, tuple(policy.argv), duration), proc.stderr
    )


def _with_launcher_warnings(
    result: kinds.CommandResult, launcher_stderr: str
) -> kinds.CommandResult:
    """Return the result with the launcher's own diagnostics appended to its stderr.

    Read on success too; a degraded but working jail is the case they exist for.

    Args:
        result: The command's result.
        launcher_stderr: The jail's reports on itself, such as a skipped grant.

    Returns:
        The result with the diagnostics appended.
    """
    warnings = launcher_stderr.strip()
    if not warnings:
        return result
    return dataclasses.replace(
        result, stderr=f"{result.stderr}\n{warnings}".strip(), launcher_stderr=warnings
    )


def result_from_json(
    result_json: dict[str, object], argv: tuple[str, ...], duration: float
) -> kinds.CommandResult:
    """Return the launcher's result object as a CommandResult.

    Args:
        result_json: The decoded result line; only `returncode` is required.
        argv: The command the launcher ran.
        duration: How long the command took in seconds, as the caller timed it.

    Returns:
        The result. An `exec_failed` result gets the same wording as the one-shot path's
        127, so the model reads one message however its run is jailed.
    """
    failed_exec = bool(result_json.get("exec_failed", False))
    stderr = str(result_json.get("stderr", ""))
    return kinds.CommandResult(
        argv=argv,
        returncode=int(str(result_json["returncode"])),
        stdout=str(result_json.get("stdout", "")),
        stderr=_exec_error(argv[0], stderr) if failed_exec else stderr,
        duration_s=duration,
        exec_failed=failed_exec,
        timed_out=result_json.get("timed_out") is True,
    )
