# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`stop_session`: the one stop behind every surface."""

from __future__ import annotations

import json
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time

import pytest

from agent6 import kinds
from agent6.app import stop
from agent6.sandbox import jail_sweep
from agent6.sessions import ipc, ipc_steer, process
from agent6.sessions import shells as session_shells
from agent6.tools import background
from agent6.viewmodel import listing

_ANSWERING_WORKER = """
import json, sys, time
from pathlib import Path
d = Path(sys.argv[1])
while not (d / "stop.request").exists():
    time.sleep(0.05)
end = {"type": "session.stop", "reason": "steer_abort", "verification": "unverified"}
with (d / "logs.jsonl").open("a") as fh:
    fh.write(json.dumps(end) + "\\n")
"""

_DEAF_WORKER = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"

_GROUP_STOPPER = """
import sys
from pathlib import Path
from agent6.app.stop import stop_session
out = stop_session(Path(sys.argv[1]), wait_s=0.0, grace_s=0.1)
Path(sys.argv[2]).write_text(out.how)
"""

_GROUP_WORKER = """
import os, subprocess, sys, time
from pathlib import Path
from agent6.sessions import process
d = Path(sys.argv[1])
process.write_worker_pid(d, os.getpid())
subprocess.Popen([sys.executable, "-c", sys.argv[3], str(d), sys.argv[2]])
while True:
    time.sleep(1)
"""


def _live_run(tmp_path: pathlib.Path, name: str) -> pathlib.Path:
    d = tmp_path / "sessions" / "runs" / name
    d.mkdir(parents=True)
    (d / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "session_id": name, "user_task": "t"}) + "\n",
        encoding="utf-8",
    )
    return d


def _spawn(script: str, *args: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen([sys.executable, "-c", script, *args], start_new_session=True)


def _gone(proc: subprocess.Popen[bytes], within_s: float = 3.0) -> bool:
    try:
        proc.wait(timeout=within_s)
    except subprocess.TimeoutExpired:
        return False
    return True


def test_after_turn_writes_the_marker_alone(tmp_path: pathlib.Path) -> None:
    d = _live_run(tmp_path, "step-run-AAAAAA")
    process.write_worker_pid(d, os.getpid())
    out = stop.stop_session(d, after_turn=True)
    assert (out.ok, out.how) == (True, "after_turn") and "after its current turn" in out.message
    assert (d / ipc.STOP_REQUEST_FILE).exists() and not (d / ipc_steer.STEER_ANSWER_FILE).exists()
    assert not bool(
        (request := ipc.read_stop_request(d)) and request.now
    )  # the step's running command is left to finish


@pytest.mark.parametrize("stale", [True, False])
def test_resuming_after_failed_setup_leaves_the_stop_alone(
    tmp_path: pathlib.Path, stale: bool
) -> None:
    """The sweep must not remove a stop or manufacture a steer."""
    d = _live_run(tmp_path, "setup-run-AAAAAA")
    process.write_worker_pid(d, os.getpid())
    assert stop.stop_session(d, request_only=True).ok

    ipc_steer.clear_pending_answers(
        d, started_at=time.time() + (60 if stale else -60), keep_steer=True
    )

    assert ipc.worker_stop(d)()
    assert not ipc_steer.steer_request_pending(d)
    assert ipc_steer.take_steer_answer(d) is None


def test_request_only_writes_only_the_stop_without_waiting_or_signalling(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request-only stop aborts model calls and hands commands back without touching workers."""
    d = _live_run(tmp_path, "hand-run-AAAAAA")
    worker = _spawn(_DEAF_WORKER)
    process.write_worker_pid(d, worker.pid)

    def _wait(*_a: object, **_kw: object) -> bool:
        pytest.fail("a request-only stop must not wait for the worker")

    def _signal(_pid: int, _sig: signal.Signals) -> None:
        pytest.fail("a request-only stop must not signal a process")

    monkeypatch.setattr(stop, "_ended_within", _wait)
    monkeypatch.setattr(jail_sweep, "signal_group", _signal)
    try:
        out = stop.stop_session(d, request_only=True)
        assert (out.ok, out.how) == (True, "requested")
        assert "stop requested" in out.message
        assert bool((request := ipc.read_stop_request(d)) and request.now)
        assert not ipc_steer.steer_answer_written(d) and not ipc_steer.steer_request_pending(d)
        assert worker.poll() is None
    finally:
        worker.kill()
        worker.wait()


def test_a_run_that_answers_stops_and_is_not_killed(tmp_path: pathlib.Path) -> None:
    """On the cooperative path the worker reads the stop and ends the run itself."""
    d = _live_run(tmp_path, "kind-run-AAAAAA")
    proc = _spawn(_ANSWERING_WORKER, str(d))
    process.write_worker_pid(d, proc.pid)
    try:
        out = stop.stop_session(d, wait_s=5.0, grace_s=0.5)
        assert (out.ok, out.how) == (True, "stopped"), out
        assert not ipc_steer.steer_answer_written(d)
        assert not ipc_steer.steer_request_pending(d) and bool(
            (request := ipc.read_stop_request(d)) and request.now
        )
        assert _gone(proc)
    finally:
        proc.kill()


def test_a_run_parked_on_an_approval_reads_the_stop(tmp_path: pathlib.Path) -> None:
    d = _live_run(tmp_path, "approval-run-AAAAAA")
    with (d / "logs.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "type": "approval.prompt",
                    "prompt_id": "approval-1",
                    "tool": "run_command",
                    "ts": time.time(),
                }
            )
            + "\n"
        )
    worker = _spawn(_ANSWERING_WORKER, str(d))
    process.write_worker_pid(d, worker.pid)
    try:
        out = stop.stop_session(d, wait_s=5.0, grace_s=0.1)
        assert (out.ok, out.how) == (True, "stopped")
        assert _gone(worker)
    finally:
        worker.kill()


def test_a_worker_that_does_not_answer_is_killed_with_its_host_commands(
    tmp_path: pathlib.Path,
) -> None:
    """When nothing reads the requests, the worker and its commands get SIGTERM, then SIGKILL."""
    d = _live_run(tmp_path, "deaf-run-AAAAAA")
    (d / "loop_state.json").write_text("{}", encoding="utf-8")  # a turn ran: resumable
    worker = _spawn("import time; time.sleep(60)")
    process.write_worker_pid(d, worker.pid)
    polite = _spawn("import time; time.sleep(60)")
    deaf = _spawn(_DEAF_WORKER)
    for name, proc in (("bg1", polite), ("bg2", deaf)):
        shell = d / "shells" / name
        shell.mkdir(parents=True)
        (shell / "meta.json").write_text(
            json.dumps(
                {
                    "id": name,
                    "command": "sleep 60",
                    "pid": proc.pid,
                    "pid_start": process.pid_record(proc.pid).partition(" ")[2],
                }
            ),
            encoding="utf-8",
        )
    started = time.monotonic()
    try:
        out = stop.stop_session(d, wait_s=0.3, grace_s=0.5)
        assert (out.ok, out.how) == (True, "killed"), out
        assert "2 background commands" in out.message and "resume continues it" in out.message
        assert _gone(worker) and _gone(polite) and _gone(deaf)
        assert time.monotonic() - started < 5.0
    finally:
        for proc in (worker, polite, deaf):
            proc.kill()


def test_a_started_shell_records_no_host_signal_authority(tmp_path: pathlib.Path) -> None:
    shells = background.BackgroundShells(tmp_path / "shells")

    def policy_for(argv: tuple[str, ...], rw: tuple[pathlib.Path, ...]) -> kinds.JailPolicy:
        return kinds.JailPolicy(
            cwd=tmp_path,
            argv=argv,
            isolation="none",
            extra_rw_paths=rw,
            timeout_s=60.0,
        )

    try:
        view = shells.start(("/bin/sh", "-c", "sleep 60"), policy_for)
        meta = json.loads((tmp_path / "shells" / view.id / "meta.json").read_text(encoding="utf-8"))
        assert "pid" not in meta and "pid_start" not in meta
        assert session_shells.shell_host_processes(tmp_path / "shells") == []
    finally:
        shells.stop_all()


@pytest.mark.parametrize(("pid", "start"), [(True, "123"), (0, "123"), (1, 123)])
def test_invalid_shell_identities_never_reach_the_liveness_check(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, pid: object, start: object
) -> None:
    """A JSON true must not probe PID 1, even on a host where PID 1 is inaccessible."""

    def unexpected_probe(identity: process.ProcessIdentity) -> bool:
        pytest.fail(f"probed {identity!r}")

    monkeypatch.setattr(process, "process_is_alive", unexpected_probe)
    shell = tmp_path / "shells" / "bg1"
    shell.mkdir(parents=True)
    (shell / "meta.json").write_text(json.dumps({"pid": pid, "pid_start": start}))
    assert session_shells.shell_host_processes(tmp_path / "shells") == []


def test_a_gone_shell_pid_is_ignored(tmp_path: pathlib.Path) -> None:
    proc = _spawn("import time; time.sleep(60)")
    pid_start = process.pid_record(proc.pid).partition(" ")[2]
    shell = tmp_path / "shells" / "bg1"
    shell.mkdir(parents=True)
    (shell / "meta.json").write_text(
        json.dumps({"id": "bg1", "command": "sleep 60", "pid": proc.pid, "pid_start": pid_start}),
        encoding="utf-8",
    )
    proc.terminate()
    proc.wait(timeout=3.0)
    assert session_shells.shell_host_processes(tmp_path / "shells") == []


def test_a_namespace_local_shell_has_no_host_target(tmp_path: pathlib.Path) -> None:
    shell = tmp_path / "shells" / "bg1"
    shell.mkdir(parents=True)
    (shell / "meta.json").write_text(
        json.dumps({"id": "bg1", "command": "sleep 60", "pid": None, "pid_start": None}),
        encoding="utf-8",
    )
    assert session_shells.shell_host_processes(tmp_path / "shells") == []


def test_a_stop_does_not_kill_a_worker_from_a_new_resume(tmp_path: pathlib.Path) -> None:
    """The worker that received the request can end before the wait polls it.

    A new resume is a different process even though it owns the same session dir.
    """
    from agent6.app import stop as stop_mod

    d = _live_run(tmp_path, "resumed-run-AAAAAA")
    first = _spawn("import time; time.sleep(60)")
    replacement = _spawn("import time; time.sleep(60)")
    process.write_worker_pid(d, first.pid)
    answer: list[stop.StopOutcome] = []
    original_poll = stop_mod._POLL_S
    stop_mod._POLL_S = 0.3
    stopper = threading.Thread(
        target=lambda: answer.append(stop.stop_session(d, wait_s=0.5, grace_s=0.1))
    )
    try:
        stopper.start()
        deadline = time.monotonic() + 3.0
        while not (d / ipc.STOP_REQUEST_FILE).exists():
            assert time.monotonic() < deadline, "the stop request did not land"
            time.sleep(0.01)
        first.terminate()
        first.wait(timeout=3.0)
        process.write_worker_pid(d, replacement.pid)
        stopper.join(timeout=3.0)
        assert not stopper.is_alive()
        assert replacement.poll() is None, "the stop killed the replacement worker"
        assert answer and answer[0].how == "stopped"
    finally:
        stop_mod._POLL_S = original_poll
        for proc in (first, replacement):
            proc.kill()
            proc.wait()


def test_a_recycled_worker_pid_is_not_signalled(tmp_path: pathlib.Path) -> None:
    d = _live_run(tmp_path, "recycled-worker-run-AAAAAA")
    unrelated = _spawn("import time; time.sleep(60)")
    process.write_worker_pid(d, unrelated.pid)
    recorded = process.pid_record(unrelated.pid).partition(" ")[2]
    (d / "worker.pid").write_text(f"{unrelated.pid} old:{recorded}", encoding="utf-8")
    try:
        out = stop.stop_session(d, wait_s=0.0, grace_s=0.1)
        assert (out.ok, out.how) == (False, "not_live")
        assert unrelated.poll() is None
        assert not (d / ipc.STOP_REQUEST_FILE).exists()
    finally:
        unrelated.kill()
        unrelated.wait()


def test_a_recycled_shell_pid_is_not_signalled(tmp_path: pathlib.Path) -> None:
    """A shell record identifies the process the run started, not a later one with its pid."""
    d = _live_run(tmp_path, "recycled-shell-run-AAAAAA")
    worker = _spawn(_DEAF_WORKER)
    unrelated = _spawn("import time; time.sleep(60)")
    original_start = f"old:{process.pid_record(unrelated.pid).partition(' ')[2]}"
    process.write_worker_pid(d, worker.pid)
    shell = d / "shells" / "bg1"
    shell.mkdir(parents=True)
    (shell / "meta.json").write_text(
        json.dumps(
            {
                "id": "bg1",
                "command": "sleep 60",
                "pid": unrelated.pid,
                "pid_start": original_start,
            }
        ),
        encoding="utf-8",
    )
    try:
        out = stop.stop_session(d, wait_s=0.0, grace_s=0.1)
        assert out.how == "killed"
        assert unrelated.poll() is None, "the stop signalled a process that did not start the shell"
        assert "background command" not in out.message
    finally:
        for proc in (worker, unrelated):
            proc.kill()
            proc.wait()


def test_a_stop_never_signals_its_own_process_group(tmp_path: pathlib.Path) -> None:
    """A stop can share a process group with the worker it targets.

    The worker must die without the group signal taking the stopping process with it.
    """
    d = _live_run(tmp_path, "shared-group-run-AAAAAA")
    result = tmp_path / "stop.out"
    worker = _spawn(_GROUP_WORKER, str(d), str(result), _GROUP_STOPPER)
    try:
        # Two interpreters start before the result lands; a loaded box takes seconds for that.
        deadline = time.monotonic() + 30.0
        while not result.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert result.read_text(encoding="utf-8") == "killed"
        assert worker.wait(timeout=15.0) == -15
    finally:
        worker.kill()
        worker.wait()


def test_a_stop_that_finds_nothing_to_signal_says_so(tmp_path: pathlib.Path) -> None:
    """When the recorded worker is this process, the outcome says nothing was left to signal."""
    d = _live_run(tmp_path, "self-run-AAAAAA")
    process.write_worker_pid(d, os.getpid())
    out = stop.stop_session(d, wait_s=0.0, grace_s=0.1)
    assert (out.ok, out.how) == (True, "dead"), out
    assert "it reads dead" in out.message
    assert "nothing of it is left to signal" in out.message and "killed" not in out.message


def test_a_session_that_is_not_live_is_refused_with_its_state(tmp_path: pathlib.Path) -> None:
    d = _live_run(tmp_path, "done-run-AAAAAA")
    with (d / "logs.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {"type": "session.stop", "reason": "finish_session", "verification": "passed"}
            )
            + "\n"
        )
    out = stop.stop_session(d)
    assert (out.ok, out.how) == (False, "not_live")
    assert "is already passed" in out.message and "nothing to stop" in out.message
    assert (
        not (d / ipc.STOP_REQUEST_FILE).exists() and not (d / ipc_steer.STEER_ANSWER_FILE).exists()
    )


def test_a_runs_own_stop_markers_land_before_its_children_are_stopped(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The parent reads its stop as its children end; one written after they ended is never read.

    Stopped children first, the parent ranked them and ended `children_ranked` at exit 0.
    """
    parent, child = tmp_path / "fan", tmp_path / "fan-l1"
    for d in (parent, child):
        d.mkdir()
        process.write_worker_pid(d, os.getpid())

    def _live(_d: pathlib.Path) -> bool:
        return True

    def _children(d: pathlib.Path) -> dict[pathlib.Path, process.WorkerIdentity]:
        worker = process.read_live_worker_identity(child)
        assert worker is not None
        return {child: worker} if d == parent else {}

    monkeypatch.setattr(listing, "session_is_live", _live)
    monkeypatch.setattr(stop, "_live_children", _children)
    pending_when_child_stopped: list[bool] = []
    real = ipc.request_stop

    def _recording(session_dir: pathlib.Path, **kw: object) -> ipc.StopRequest | None:
        if session_dir == child:
            pending_when_child_stopped.append(ipc.read_stop_request(parent) is not None)
        return real(session_dir, **kw)  # pyrefly: ignore[bad-argument-type]

    monkeypatch.setattr(ipc, "request_stop", _recording)
    out = stop.stop_session(parent, request_only=True)
    assert out.ok and out.how == "requested"
    assert pending_when_child_stopped == [True]


def _live_child(tmp_path: pathlib.Path, name: str, parent: str) -> pathlib.Path:
    """A live child whose manifest names its parent, as a spawned child's does from birth."""
    d = _live_run(tmp_path, name)
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": name,
                "mode": "run",
                "user_task": "t",
                "parallel": {"group": parent, "number": 1, "parent": parent},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    process.write_worker_pid(d, os.getpid())
    return d


def test_an_ordinary_parents_stop_reaches_its_children_by_lineage(tmp_path: pathlib.Path) -> None:
    """A `/parallel` parent is a plain run: its live children stop with it, none ranked."""
    parent = _live_run(tmp_path, "co-run-AAAAAA")
    process.write_worker_pid(parent, os.getpid())
    child = _live_child(tmp_path, "co-run-AAAAAA-p1-l1", "co-run-AAAAAA")
    out = stop.stop_session(parent, request_only=True)
    assert (out.ok, out.how) == (True, "requested")
    assert "with its 1 live child" in out.message and "ranked" not in out.message
    assert bool(
        (request := ipc.read_stop_request(child)) and request.now
    ) and not ipc_steer.steer_answer_written(child)


def test_a_dead_parents_live_children_are_still_stopped(tmp_path: pathlib.Path) -> None:
    """A parent that already ended leaves no orphan: its live children are stopped by lineage."""
    parent = _live_run(tmp_path, "gone-run-AAAAAA")
    with (parent / "logs.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "session.stop", "reason": "finish_session"}) + "\n")
    child = _live_child(tmp_path, "gone-run-AAAAAA-p1-l1", "gone-run-AAAAAA")
    out = stop.stop_session(parent, request_only=True)
    assert (out.ok, out.how) == (True, "children_stopped"), out
    assert "1 live child" in out.message and "stopped" in out.message
    assert bool((request := ipc.read_stop_request(child)) and request.now)
    # Nothing live and no children: the refusal stands.
    alone = _live_run(tmp_path, "alone-run-AAAAAA")
    with (alone / "logs.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "session.stop", "reason": "finish_session"}) + "\n")
    assert stop.stop_session(alone).how == "not_live"
