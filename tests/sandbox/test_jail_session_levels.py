# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""One serving launcher at every isolation level, `none` included.

On Linux every level uses private job subreapers; cleanup does not depend on PID namespaces.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import json
import os
import pathlib
import re
import signal
import subprocess
import time
from typing import cast

import pytest

from agent6 import host_path, kinds
from agent6.app.session import runtime
from agent6.config import model as config_model
from agent6.sandbox import jail, jail_jobs, jail_launcher, jail_session, jail_spawn
from tests import jail_cases
from tests.unit import test_child_start as child_start

# `partial` grants the host's /tmp whole: an ungranted folder lies on this disk.
operator_disk = child_start.operator_disk

# `partial` and `none` need no namespaces; the `full` case is marked per-test.
_NO_NAMESPACE_LEVELS = (jail_cases.PARTIAL, "none")


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_commands_find_a_checkout_virtualenv_first(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: kinds.IsolationLevel
) -> None:
    (tmp_path / ".git").mkdir()
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o755)
    monkeypatch.setenv("PATH", f"{python.parent}:/usr/bin:/bin")
    host_path.drop_workspace(tmp_path)
    assert os.environ["PATH"] == "/usr/bin:/bin"
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": isolation, "network": "host"}}
    )
    access = runtime.prepare_local_execution(cfg, tmp_path, isolation)
    try:
        result = access.session.run(("/bin/sh", "-c", "command -v python"), env=access.policy.env)
        assert isinstance(result, kinds.CommandResult) and result.stdout.strip() == str(python)
    finally:
        access.close()


@jail_cases.needs_partial
def test_a_virtualenv_the_sandbox_does_not_show_stays_off_a_partial_commands_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, operator_disk: pathlib.Path
) -> None:
    """Under `partial`, `python3` resolved to a virtualenv outside every grant.

    That virtualenv's own interpreter cannot read its `pyvenv.cfg` there, and Python stops at
    startup. The link here leads to the system's interpreter, which a grant covers.
    """
    system = pathlib.Path("/usr/bin/python3")
    if not system.is_file():
        pytest.skip("needs /usr/bin/python3")
    venv = operator_disk / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python3").symlink_to(system)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    monkeypatch.setenv("PATH", f"{venv / 'bin'}:/usr/bin:/bin")
    host_path.drop_workspace(repo)
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "partial", "network": "host"}}
    )
    access = runtime.prepare_local_execution(cfg, repo, "partial")
    try:
        result = access.session.run(("/bin/sh", "-c", "command -v python3"), env=access.policy.env)
        assert isinstance(result, kinds.CommandResult) and result.stdout == f"{system}\n", result
    finally:
        access.close()


def _session(cwd: pathlib.Path, isolation: kinds.IsolationLevel) -> jail_session.JailSession:
    return jail_session.JailSession.open(
        kinds.JailPolicy(
            cwd=cwd, argv=("true",), isolation=isolation, network="host", timeout_s=30.0
        )
    )


def _ignores_ctrl_c(pid: int) -> bool:
    """Return whether a process ignores SIGINT or SIGQUIT."""
    status = pathlib.Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    mask = re.search(r"^SigIgn:\s*([0-9a-f]+)$", status, re.MULTILINE)
    assert mask is not None, status
    return bool(int(mask[1], 16) & (1 << signal.SIGINT - 1 | 1 << signal.SIGQUIT - 1))


@jail_cases.needs_procfs
@pytest.mark.parametrize("isolation", jail_cases.LOCAL)
def test_a_command_takes_ctrl_c_where_agent6_was_started_with_it_ignored(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest, isolation: kinds.IsolationLevel
) -> None:
    """A command kept SIGINT and SIGQUIT ignored where agent6's own parent ignores them.

    The launcher keeps what it inherited: only the commands start at the default.
    """
    for signum in (signal.SIGINT, signal.SIGQUIT):
        before = signal.signal(signum, signal.SIG_IGN)
        request.addfinalizer(functools.partial(signal.signal, signum, before))
    policy = kinds.JailPolicy(
        cwd=tmp_path, argv=("cat",), isolation=isolation, network="host", timeout_s=30.0
    )
    pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.DEVNULL}
    session = _session(tmp_path, isolation)
    request.addfinalizer(session.close)
    for name in ("INT", "QUIT"):
        # The shell that survives its own signal says so.
        argv = ("sh", "-c", f"ulimit -c 0; kill -{name} $$; echo ignored")
        said = dataclasses.replace(policy, argv=argv)
        assert jail.run_in_jail(said).stdout == "", name
        served = session.run(argv)
        assert isinstance(served, kinds.CommandResult) and served.stdout == "", name
        child = jail.spawn_in_jail(said, **pipes)
        request.addfinalizer(child.close)
        assert child.popen.stdout is not None and child.popen.stdout.read() == b"", name
    child = jail.spawn_in_jail(policy, **pipes)
    request.addfinalizer(child.close)
    # Without a launcher the child is the command itself.
    assert _ignores_ctrl_c(child.popen.pid) is (isolation != "none")


def _running(pid: int) -> bool:
    """Live, not merely present.

    `os.kill(pid, 0)` succeeds for a zombie, so a swept grandchild that nothing reaped yet
    reads as alive to a signal probe.
    """
    try:
        state = pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state != "Z"


def _read_pid(marker: pathlib.Path) -> int:
    # The shell creates the file before writing the pid.
    deadline = time.monotonic() + 5
    while not (marker.exists() and (pid := marker.read_text().strip())):
        assert time.monotonic() < deadline, f"command never wrote {marker}"
        time.sleep(0.02)
    return int(pid)


@pytest.mark.parametrize("isolation", _NO_NAMESPACE_LEVELS)
def test_a_session_serves_commands_without_namespaces(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    session = _session(tmp_path, isolation)
    try:
        res = session.run(("/bin/sh", "-c", "echo out; echo err >&2; exit 3"))
    finally:
        session.close()
    assert isinstance(res, kinds.CommandResult), "a run with no check-in always completes"
    assert res.returncode == 3
    assert res.stdout.strip() == "out"
    assert "err" in res.stderr


@pytest.mark.parametrize("seconds", [1e300, 1e19])
@pytest.mark.parametrize("field", ["timeout_s", "checkin_s"])
@pytest.mark.parametrize("isolation", _NO_NAMESPACE_LEVELS)
def test_a_deadline_past_its_range_is_a_failed_start(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, field: str, seconds: float
) -> None:
    """A deadline past the clock's range ends as a failed start, not a supervisor abort.

    1e19 seconds fits a `Duration` but not an `Instant`: the worker started the command, then
    panicked adding the deadline, and a release build aborted with the command running.
    """
    session = _session(tmp_path, isolation)
    try:
        res = session.run(
            ("/bin/touch", "ran"),
            timeout_s=seconds if field == "timeout_s" else 30.0,
            checkin_s=seconds if field == "checkin_s" else 0.0,
        )
        assert isinstance(res, kinds.CommandResult)
        assert (res.returncode, res.exec_failed) == (127, True)
        assert f"{field} is out of range: {seconds:.0e}".replace("e+", "e") in res.stderr
        after = session.run(("/bin/true",))
        assert isinstance(after, kinds.CommandResult) and after.returncode == 0
    finally:
        assert session.close() == ""
    assert not (tmp_path / "ran").exists()


def _zombies(parent: int) -> list[int]:
    """Return the children of `parent` that have ended and wait to be reaped."""
    ended = []
    for task in pathlib.Path(f"/proc/{parent}/task").iterdir():
        for pid in (task / "children").read_text(encoding="ascii").split():
            try:
                stat = pathlib.Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
            except OSError:
                continue
            if stat.rsplit(")", 1)[1].split()[0] == "Z":
                ended.append(int(pid))
    return ended


@pytest.mark.parametrize("isolation", _NO_NAMESPACE_LEVELS)
def test_a_job_worker_reaps_the_orphans_it_adopts_while_its_command_runs(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """A job's worker held each orphan it adopted as a zombie until the job was stopped.

    A long session's background workers held hundreds, each a pid slot against the user's
    process limit. Each orphan here outlives its parent for a moment; one calls `setsid` first.
    """
    session = _session(tmp_path, isolation)
    orphans = "for i in $(seq 20); do (sleep 0.1 &); done; (setsid sleep 0.1 &)"
    script = f"echo $PPID > worker; {orphans}; sleep 30"
    handle = session.start_background(("/bin/sh", "-c", script))
    try:
        record = tmp_path / "worker"
        deadline = time.monotonic() + 10
        while not (record.exists() and record.read_text(encoding="ascii").strip()):
            assert time.monotonic() < deadline, "the command did not start"
            time.sleep(0.05)
        worker = int(record.read_text(encoding="ascii"))
        # The orphans end after 0.1 s; the worker reaps what ended at least once a second.
        time.sleep(2)
        assert _zombies(worker) == []
        assert session.status_background(handle).running
    finally:
        session.stop_background(handle)
        assert session.close() == ""


@pytest.mark.parametrize("isolation", _NO_NAMESPACE_LEVELS)
def test_backgrounding_works_without_a_pid_namespace(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """The launcher accepts a background request outside `full`."""
    session = _session(tmp_path, isolation)
    try:
        pid = session.start_background(("/bin/sh", "-c", "sleep 60"))
        assert session.status_background(pid).running
        session.stop_background(pid)
        assert not session.status_background(pid).running
    finally:
        session.close()


@pytest.mark.parametrize("isolation", _NO_NAMESPACE_LEVELS)
@jail_cases.needs_procfs
def test_a_backgrounded_command_dies_with_the_session(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """Without a PID namespace the launcher sweeps the pids it started when its channel closes.

    `full`'s PID namespace does this by construction; otherwise a server would outlive the
    run that started it.
    """
    session = _session(tmp_path, isolation)
    marker = tmp_path / "command.pid"
    session.start_background(("/bin/sh", "-c", f"echo $$ > {marker}; exec sleep 60"))
    pid = _read_pid(marker)
    assert _running(pid)
    session.close()
    time.sleep(1.0)
    still = _running(pid)
    if still:  # never leave one behind, even on failure
        os.kill(pid, signal.SIGKILL)
    assert not still


@pytest.mark.parametrize("isolation", _NO_NAMESPACE_LEVELS)
@jail_cases.needs_subreaper
def test_a_setsid_escapee_does_not_outlive_its_command(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """The session sweeps a `setsid` child on the levels with no PID namespace.

    It leaves the command's process group, so the launcher's killpg misses it.
    """
    session = _session(tmp_path, isolation)
    marker = tmp_path / "escapee.pid"
    try:
        session.run(("/bin/sh", "-c", f"setsid sh -c 'echo $$ > {marker}; sleep 60' & sleep 0.4"))
        assert marker.exists(), "the escapee never started; the test proves nothing"
        pid = int(marker.read_text().strip())
        still = _running(pid)
        if still:
            os.kill(pid, signal.SIGKILL)
        assert not still
    finally:
        session.close()


@pytest.mark.parametrize("isolation", _NO_NAMESPACE_LEVELS)
@jail_cases.needs_subreaper
def test_a_backgrounded_setsid_daemon_dies_with_the_session(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """A background command's `setsid` child does not survive the run under `partial` or `none`.

    It leaves the group the launcher tracks and outlives every per-command sweep. With no PID
    namespace nothing else bounds it, and it keeps the host's network.
    """
    session = _session(tmp_path, isolation)
    marker = tmp_path / "daemon.pid"
    session.start_background(
        ("/bin/sh", "-c", f"setsid sh -c 'echo $$ > {marker}; sleep 60' & sleep 0.4")
    )
    pid = _read_pid(marker)
    assert _running(pid)

    session.close()

    time.sleep(1.0)
    still = _running(pid)
    if still:  # never leave one behind, even on failure
        os.kill(pid, signal.SIGKILL)
    assert not still


@pytest.mark.parametrize("isolation", _NO_NAMESPACE_LEVELS)
@jail_cases.needs_subreaper
def test_a_backgrounded_setsid_daemon_dies_at_its_stop(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """A background stop kills detached descendants without waiting for session close."""
    session = _session(tmp_path, isolation)
    marker = tmp_path / "daemon.pid"
    try:
        job = jail_jobs.SessionJob(
            session,
            session.start_background(
                ("/bin/sh", "-c", f"setsid sh -c 'echo $$ > {marker}; sleep 60' & sleep 0.4")
            ),
            tmp_path,
        )
        daemon = _read_pid(marker)
        assert _running(daemon)
        assert job.stop() == ""
        time.sleep(0.5)
        still = _running(daemon)
        if still:  # never leave one behind, even on failure
            os.kill(daemon, signal.SIGKILL)
        assert not still
    finally:
        session.close()


def _alive_in_jail(session: jail_session.JailSession, pid: int) -> bool:
    """Whether the namespace-local pid still runs, asked from inside.

    A zombie reads as gone, as `_running` reads one outside.
    """
    res = session.run(("/bin/sh", "-c", f"cut -d' ' -f3 /proc/{pid}/stat 2>/dev/null"))
    assert isinstance(res, kinds.CommandResult)
    return res.returncode == 0 and res.stdout.strip() not in ("", "Z")


@pytest.mark.needs_namespaces
@pytest.mark.parametrize("older_first", [False, True])
def test_a_full_stop_sweeps_its_daemon_inside_the_namespace(
    tmp_path: pathlib.Path, older_first: bool
) -> None:
    """A stop kills its detached descendants and spares a sibling job, in either stop order."""

    def daemonising(marker: str) -> tuple[str, ...]:
        inner = f'setsid sh -c "echo \\$\\$ > {marker}; sleep 60" &'
        return ("/bin/sh", "-c", f"sh -c '{inner}'; sleep 60")

    session = _session(tmp_path, "full")
    m1, m2 = tmp_path / "d1.pid", tmp_path / "d2.pid"
    try:
        job1 = jail_jobs.SessionJob(
            session, session.start_background(daemonising(str(m1))), tmp_path / "j1"
        )
        d1 = _read_pid(m1)
        job2 = jail_jobs.SessionJob(
            session, session.start_background(daemonising(str(m2))), tmp_path / "j2"
        )
        d2 = _read_pid(m2)
        assert _alive_in_jail(session, d1) and _alive_in_jail(session, d2)
        first, second = (job1, job2) if older_first else (job2, job1)
        d_first, d_second = (d1, d2) if older_first else (d2, d1)
        assert first.stop() == ""
        assert _alive_in_jail(session, d_second), "the sibling's daemon was swept"
        assert not _alive_in_jail(session, d_first), "the daemon outlived its command's stop"
        assert second.stop() == ""
        assert not _alive_in_jail(session, d_second)
    finally:
        session.close()


@pytest.mark.needs_namespaces
def test_a_full_stop_leaves_an_older_commands_late_child_alone(tmp_path: pathlib.Path) -> None:
    """The sweep takes only what reparented onto the launcher, signalling a group via its leader.

    An older command's own late child stays under it; a group kill on that child's pgid
    would take the older command down with it.
    """
    session = _session(tmp_path, "full")
    late = tmp_path / "late.pid"
    try:
        older = jail_jobs.SessionJob(
            session,
            session.start_background(
                (
                    "/bin/sh",
                    "-c",
                    f"while [ ! -f go ]; do sleep 0.02; done; sleep 60 & echo $! > {late}; wait",
                )
            ),
            tmp_path / "j1",
        )
        younger = jail_jobs.SessionJob(
            session,
            session.start_background(("/bin/sh", "-c", "sleep 60")),
            tmp_path / "j2",
        )
        (tmp_path / "go").touch()
        pid = _read_pid(late)
        assert younger.stop() == ""
        assert older.status().running, "the older command died with the younger's stop"
        assert _alive_in_jail(session, pid)
        assert older.stop() == ""
    finally:
        session.close()


@pytest.mark.needs_namespaces
def test_a_full_stop_sweeps_past_a_sibling_that_exited(tmp_path: pathlib.Path) -> None:
    """A sibling that exited cannot hide a late descendant from its owning job."""
    session = _session(tmp_path, "full")
    marker = tmp_path / "d.pid"
    inner = f'setsid sh -c "echo \\$\\$ > {marker}; sleep 60" &'
    try:
        older = jail_jobs.SessionJob(
            session,
            session.start_background(
                (
                    "/bin/sh",
                    "-c",
                    f"while [ ! -f go ]; do sleep 0.02; done; sh -c '{inner}'; sleep 60",
                )
            ),
            tmp_path / "j1",
        )
        handle = session.start_background(("/bin/true",))
        deadline = time.monotonic() + 5
        while session.status_background(handle).running:
            assert time.monotonic() < deadline, "the sibling never exited"
            time.sleep(0.02)
        (tmp_path / "go").touch()
        daemon = _read_pid(marker)
        assert _alive_in_jail(session, daemon)
        assert older.stop() == ""
        assert not _alive_in_jail(session, daemon), "the daemon outlived its command's stop"
    finally:
        session.close()


@pytest.mark.needs_namespaces
def test_a_full_stop_sweeps_a_daemons_own_setsid_child(tmp_path: pathlib.Path) -> None:
    """Sweep passes repeat until one finds nothing.

    A daemon's own `setsid` child is still under the daemon at the first pass and reparents
    only once the daemon is dead.
    """
    session = _session(tmp_path, "full")
    d, g = tmp_path / "d.pid", tmp_path / "g.pid"
    script = tmp_path / "daemon.sh"
    script.write_text(f"setsid sh -c 'echo $$ > {g}; sleep 60' &\necho $$ > {d}\nsleep 60\n")
    try:
        handle = session.start_background(
            ("/bin/sh", "-c", f"sh -c 'setsid sh {script} &'; sleep 60")
        )
        job = jail_jobs.SessionJob(session, handle, tmp_path / "j")
        daemon, grandchild = _read_pid(d), _read_pid(g)
        assert _alive_in_jail(session, daemon) and _alive_in_jail(session, grandchild)
        assert job.stop() == ""
        assert not _alive_in_jail(session, daemon)
        assert not _alive_in_jail(session, grandchild), "the daemon's child outlived the stop"
    finally:
        session.close()


def test_a_repeat_stop_after_the_launcher_died_keeps_the_recorded_exit(
    tmp_path: pathlib.Path,
) -> None:
    """Losing the supervisor before cleanup cannot erase a previously observed exit code."""
    import os
    import signal

    session = _session(tmp_path, "none")
    try:
        job = jail_jobs.SessionJob(
            session, session.start_background(("/bin/true",)), tmp_path / "j"
        )
        deadline = time.monotonic() + 5
        while job.status().running and time.monotonic() < deadline:
            time.sleep(0.05)
        assert job.status().returncode == 0
        os.kill(session._proc.pid, signal.SIGKILL)
        session._proc.wait(timeout=5)
        assert "jail session" in job.stop()
        assert job.status().returncode == 0
    finally:
        session.close()


@pytest.mark.parametrize("isolation", _NO_NAMESPACE_LEVELS)
@pytest.mark.parametrize("older_first", [False, True])
@jail_cases.needs_subreaper
def test_a_stop_spares_a_sibling_background_commands_daemon(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, older_first: bool
) -> None:
    """Each private job subreaper cleans only its own descendants, in either stop order."""

    def daemonising(marker: pathlib.Path) -> tuple[str, ...]:
        # The intermediate exits while the command itself keeps running.
        inner = f'setsid sh -c "echo \\$\\$ > {marker}; sleep 60" &'
        return ("/bin/sh", "-c", f"sh -c '{inner}'; sleep 60")

    session = _session(tmp_path, isolation)
    m1, m2 = tmp_path / "d1.pid", tmp_path / "d2.pid"
    d1 = d2 = 0
    try:
        job1 = jail_jobs.SessionJob(
            session, session.start_background(daemonising(m1)), tmp_path / "j1"
        )
        d1 = _read_pid(m1)
        job2 = jail_jobs.SessionJob(
            session, session.start_background(daemonising(m2)), tmp_path / "j2"
        )
        d2 = _read_pid(m2)
        assert _running(d1) and _running(d2)
        first, second = (job1, job2) if older_first else (job2, job1)
        d_first, d_second = (d1, d2) if older_first else (d2, d1)
        assert first.stop() == ""
        time.sleep(0.5)
        assert _running(d_second), "the sibling's daemon was swept by another command's stop"
        assert not _running(d_first)
        assert second.stop() == ""
        time.sleep(0.5)
        assert not _running(d_second)
    finally:
        session.close()
        for pid in (d1, d2):
            if pid and _running(pid):
                os.kill(pid, signal.SIGKILL)


def test_the_unconfined_level_says_so_on_startup(tmp_path: pathlib.Path) -> None:
    """`none` reaches the launcher, so "the launcher ran" does not imply confinement.

    It is loud instead: the caller surfaces this as `jail.degraded`.
    """
    session = _session(tmp_path, "none")
    try:
        assert "UNCONFINED" in session.startup_stderr
    finally:
        session.close()


@jail_cases.needs_partial
def test_a_confined_level_stays_silent_on_startup(tmp_path: pathlib.Path) -> None:
    """The unconfined warning must not fire for a level that does confine."""
    session = _session(tmp_path, "partial")
    try:
        assert "UNCONFINED" not in session.startup_stderr
    finally:
        session.close()


# --- handing a still-running command back ------------------------------------


def _serve_raw(cwd: pathlib.Path) -> subprocess.Popen[bytes]:
    """A serving launcher driven directly, with the check-in request written by hand."""
    proc = subprocess.Popen(
        [str(jail_cases.local_supervisor())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    spec = {
        "cwd": str(cwd),
        "argv": ["true"],
        "isolation": "none",
        "mode": "serve",
        "memory_limit_mib": 0,
    }
    proc.stdin.write((json.dumps(spec) + "\n").encode())
    proc.stdin.flush()
    ready = json.loads(proc.stdout.readline())
    assert ready["ready"] and ready["protocol"] == 5 and ready["spawn"] is False
    assert len(ready["instance"]) == 32
    return proc


_REQUEST_IDS = itertools.count(1)


def _ask(proc: subprocess.Popen[bytes], request: dict[str, object]) -> dict[str, object]:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write((json.dumps({**request, "id": next(_REQUEST_IDS)}) + "\n").encode())
    proc.stdin.flush()
    return json.loads(proc.stdout.readline())


def test_a_command_outliving_the_checkin_is_handed_back_not_killed(tmp_path: pathlib.Path) -> None:
    """A check-in hands a long command back with its output so far, split by stream.

    Whether it is stuck or working is a judgement for whoever can make one, and the log keeps
    filling after the hand-back. The two early lines are asserted as a set, not a sequence:
    two writes microseconds apart arrive on two drain threads, so their relative order is not
    guaranteed (the same limit a shared `2>&1` fd has); output produced a second later lands
    after both, which is the property the log is for.
    """
    go = tmp_path / "go"
    proc = _serve_raw(tmp_path)
    try:
        answer = _ask(
            proc,
            {
                "kind": "run",
                "argv": [
                    "/bin/sh",
                    "-c",
                    # Gated rather than timed: the hand-back must land after the
                    # early output and before the late output, whatever the host
                    # is doing.
                    f"echo out1; echo err1 >&2; while [ ! -f {go} ]; do sleep 0.05; done;"
                    " echo out2; sleep 20",
                ],
                "timeout_s": 0,
                "checkin_s": 1.0,
                "memory_limit_mib": 0,
            },
        )
        assert answer["backgrounded"] is True
        # Per-stream renders, so these are exact however the two interleaved.
        assert answer["stdout"] == "out1\n"
        assert answer["stderr"] == "err1\n"
        handle = answer["handle"]
        assert isinstance(handle, str)
        assert _ask(proc, {"kind": "status", "handle": handle})["running"]
        assert "log" not in answer

        go.touch()
        deadline = time.monotonic() + 10.0
        lines: list[str] = []
        while time.monotonic() < deadline:
            capture = _ask(proc, {"kind": "read", "handle": handle, "offset": 0, "limit": 65536})
            lines = bytes(cast(list[int], capture["data"])).decode().split()
            if "out2" in lines:
                break
            time.sleep(0.05)
        assert set(lines) == {"out1", "err1", "out2"}, "the log stopped filling"
        assert lines[-1] == "out2", "output written after the hand-back landed out of order"

        # The launcher keeps serving, and the handed-back handle is pollable.
        assert (
            _ask(
                proc,
                {
                    "kind": "run",
                    "argv": ["/bin/echo", "next"],
                    "timeout_s": 10,
                    "memory_limit_mib": 0,
                },
            )["stdout"]
            == "next\n"
        )
        assert _ask(proc, {"kind": "status", "handle": handle})["running"] is True
        assert _ask(proc, {"kind": "stop", "handle": handle})["stopped"] is True
    finally:
        assert proc.stdin is not None
        proc.stdin.close()
        proc.wait(timeout=10)


def test_a_non_positive_timeout_never_kills(tmp_path: pathlib.Path) -> None:
    """A positive wall-clock timeout still kills alongside the check-in.

    An operator gate that sets a number keeps its meaning.
    """
    proc = _serve_raw(tmp_path)
    try:
        unbounded = _ask(
            proc,
            {
                "kind": "run",
                "argv": ["/bin/sh", "-c", "sleep 1; echo survived"],
                "timeout_s": 0,
                "memory_limit_mib": 0,
            },
        )
        assert unbounded["returncode"] == 0
        assert unbounded["stdout"] == "survived\n"
        killed = _ask(
            proc,
            {
                "kind": "run",
                "argv": ["/bin/sh", "-c", "sleep 10"],
                "timeout_s": 0.5,
                "memory_limit_mib": 0,
            },
        )
        assert killed["returncode"] == 124
    finally:
        assert proc.stdin is not None
        proc.stdin.close()
        proc.wait(timeout=10)


@pytest.mark.parametrize("isolation", [jail_cases.FULL, *_NO_NAMESPACE_LEVELS])
@jail_cases.needs_memory_cap
def test_the_memory_limit_reads_back_on_every_path(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """A one-shot run, a session's run and a spawn each apply `memory_limit_mib` as RLIMIT_DATA."""

    def policy(*argv: str) -> kinds.JailPolicy:
        return kinds.JailPolicy(
            cwd=tmp_path,
            argv=argv,
            isolation=isolation,
            network="none",
            timeout_s=30.0,
            memory_limit_mib=64,
        )

    read_back = ("/bin/sh", "-c", "ulimit -d")
    assert jail.run_in_jail(policy(*read_back)).stdout == "65536\n"
    session = jail_session.JailSession.open(policy())
    try:
        assert session.run(read_back).stdout == "65536\n"
    finally:
        session.close()
    spawner = jail_spawn.Spawner.open(policy())
    try:
        proc = spawner.spawn(read_back, env=(), cwd=tmp_path)
        assert proc.communicate(timeout=30) == (b"65536\n", b"")
    finally:
        spawner.close()


@pytest.mark.parametrize("mode", ["once", "serve"])
def test_a_policy_without_the_memory_limit_is_refused(tmp_path: pathlib.Path, mode: str) -> None:
    """A policy that omits `memory_limit_mib` is refused; a default would mean no cap unsaid."""
    spec = jail_launcher.policy_spec(
        kinds.JailPolicy(cwd=tmp_path, argv=("/bin/touch", "ran"), isolation="none", network="none")
    )
    del spec["memory_limit_mib"]
    result = subprocess.run(
        [str(jail_cases.local_supervisor())],
        input=(json.dumps({**spec, "mode": mode}) + "\n").encode(),
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 2, result
    assert b"missing field `memory_limit_mib`" in result.stderr
    assert not result.stdout
    assert not (tmp_path / "ran").exists()


def test_a_run_request_without_the_memory_limit_ends_the_session(tmp_path: pathlib.Path) -> None:
    """A run request that omits `memory_limit_mib` is refused, and the supervisor exits with it."""
    proc = _serve_raw(tmp_path)
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    try:
        request = {"kind": "run", "id": next(_REQUEST_IDS), "argv": ["/bin/touch", "ran"]}
        proc.stdin.write((json.dumps(request) + "\n").encode())
        proc.stdin.flush()
        assert proc.stdout.readline() == b""
        assert proc.wait(timeout=10) == 2
        assert b"serve: missing field `memory_limit_mib`" in proc.stderr.read()
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)
    assert not (tmp_path / "ran").exists()
