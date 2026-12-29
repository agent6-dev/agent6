# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for the file-based approval bridge."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import threading
import time

import pytest

from agent6.sessions import ipc as sessions_ipc
from agent6.sessions import ipc_approvals, ipc_questions, ipc_steer, process


def test_no_tui_pid_means_not_live(tmp_path: pathlib.Path) -> None:
    assert process.frontend_is_live(tmp_path) is False


def test_dead_pid_is_not_live(tmp_path: pathlib.Path) -> None:
    # PID 1 is init; signal-0 to it from a non-root process raises PermissionError
    # which we treat as "not us" -> dead. PID 0 is invalid -> ProcessLookupError.
    # almost certainly not allocated
    process.register_frontend(tmp_path, 999999999)
    assert process.frontend_is_live(tmp_path) is False


def test_own_pid_is_live(tmp_path: pathlib.Path) -> None:
    process.register_frontend(tmp_path, os.getpid())
    assert process.frontend_is_live(tmp_path) is True
    process.unregister_frontend(tmp_path, os.getpid())
    assert process.frontend_is_live(tmp_path) is False


def test_read_answer_returns_none_when_no_tui_and_no_answer(tmp_path: pathlib.Path) -> None:
    assert ipc_approvals.read_answer(tmp_path, "abc", timeout_s=2.0, dead_grace_s=0.0) is None


def test_read_answer_picks_up_written_answer(tmp_path: pathlib.Path) -> None:
    process.register_frontend(tmp_path, os.getpid())

    def writer() -> None:
        time.sleep(0.2)
        ipc_approvals.write_answer(tmp_path, "abc", "yes")

    t = threading.Thread(target=writer, daemon=True)
    t.start()
    result = ipc_approvals.read_answer(tmp_path, "abc", timeout_s=2.0, poll_s=0.05)
    t.join(timeout=1)
    assert result == "yes"


def test_write_answer_no_round_trips(tmp_path: pathlib.Path) -> None:
    process.register_frontend(tmp_path, os.getpid())
    assert ipc_approvals.write_answer(tmp_path, "x", "no") is True
    assert ipc_approvals.read_answer(tmp_path, "x", timeout_s=1.0) == "no"


def test_the_first_answer_stands(tmp_path: pathlib.Path) -> None:
    """The second of two surfaces answering one prompt is refused; the worker reads the first."""
    process.register_frontend(tmp_path, os.getpid())
    assert ipc_approvals.write_answer(tmp_path, "approval-1", "yes") is True
    assert ipc_approvals.write_answer(tmp_path, "approval-1", "no") is False
    assert ipc_approvals.read_answer(tmp_path, "approval-1", timeout_s=1.0) == "yes"
    assert ipc_questions.write_question_answers(tmp_path, "question-1", ["8080"]) is True
    assert ipc_questions.write_question_answers(tmp_path, "question-1", ["9090"]) is False
    assert ipc_questions.read_question_answers(tmp_path, "question-1", timeout_s=1.0) == ("8080",)
    assert not [p for p in (tmp_path / "approvals").iterdir() if p.name.startswith(".")]


def test_a_failed_answer_write_leaves_no_staging_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write that fails before the link raises and takes its staging file with it."""
    import os

    def full(fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", full)
    with pytest.raises(OSError):
        ipc_approvals.write_answer(tmp_path, "approval-1", "yes")
    assert list((tmp_path / "approvals").iterdir()) == []


# --- liveness grace: a transient front-end drop must not deny the prompt ------


def test_read_answer_survives_transient_frontend_drop(tmp_path: pathlib.Path) -> None:
    # The front-end is dead at poll time (an SSE drop / page reload) but comes
    # back within the grace window and answers: the answer must be returned, not
    # an instant headless None.
    # dead pid: the gate reads not-live
    process.register_frontend(tmp_path, 999999999)

    def revive_and_answer() -> None:
        time.sleep(0.2)
        process.register_frontend(tmp_path, os.getpid())
        ipc_approvals.write_answer(tmp_path, "g1", "yes")

    t = threading.Thread(target=revive_and_answer, daemon=True)
    t.start()
    result = ipc_approvals.read_answer(tmp_path, "g1", timeout_s=5.0, poll_s=0.05, dead_grace_s=2.0)
    t.join(timeout=2)
    assert result == "yes"


def test_read_answer_falls_back_after_grace_expires(tmp_path: pathlib.Path) -> None:
    # A front-end that stays dead past the grace window falls back headless
    # (None) well before the answer timeout.
    process.register_frontend(tmp_path, 999999999)
    start = time.monotonic()
    result = ipc_approvals.read_answer(
        tmp_path, "g2", timeout_s=30.0, poll_s=0.05, dead_grace_s=0.3
    )
    elapsed = time.monotonic() - start
    assert result is None
    assert 0.3 <= elapsed < 5.0  # grace elapsed, timeout not


def test_stop_interrupts_a_live_frontend_answer_poll(tmp_path: pathlib.Path) -> None:
    """A Stop must end a parked prompt without waiting for its answer timeout."""
    process.register_frontend(tmp_path, os.getpid())

    def stop() -> None:
        time.sleep(0.05)
        sessions_ipc.request_stop(tmp_path, "turn")

    thread = threading.Thread(target=stop)
    thread.start()
    started = time.monotonic()
    stop_reader = sessions_ipc.StopReader(tmp_path, "turn")
    reply = sessions_ipc.await_frontend_reply(
        tmp_path,
        lambda: ipc_approvals.read_answer(
            tmp_path, "g3", timeout_s=1.0, poll_s=0.01, interrupted=stop_reader.interrupted
        ),
        interrupted=stop_reader.interrupted,
    )
    elapsed = time.monotonic() - started
    thread.join()

    assert reply is None
    assert elapsed < 0.5


def test_read_question_answer_survives_transient_frontend_drop(tmp_path: pathlib.Path) -> None:
    process.register_frontend(tmp_path, 999999999)

    def revive_and_answer() -> None:
        time.sleep(0.2)
        process.register_frontend(tmp_path, os.getpid())
        ipc_questions.write_question_answers(tmp_path, "q1", ["picked"])

    t = threading.Thread(target=revive_and_answer, daemon=True)
    t.start()
    result = ipc_questions.read_question_answers(
        tmp_path, "q1", timeout_s=5.0, poll_s=0.05, dead_grace_s=2.0
    )
    t.join(timeout=2)
    assert result == ("picked",)


# --- atomic answer writes: the 0.2s poll must never consume a torn file -------


def test_answer_writes_leave_no_tmp_and_are_never_torn(tmp_path: pathlib.Path) -> None:
    # write_* goes tmp+fsync+rename: a poller keyed on existence can only ever
    # read the complete text (a plain write_text exposes an empty file first,
    # which read_answer would consume as deny / "").
    payload = "y" * 65536
    # The answer file holds json.dumps([payload]) now, so the complete on-disk
    # content the poller must only ever see is that JSON list, not the bare string.
    expected = json.dumps([payload])
    target = tmp_path / "questions" / "q9.answer"
    stop = threading.Event()
    torn: list[str] = []

    def poller() -> None:
        while not stop.is_set():
            try:
                txt = target.read_text(encoding="utf-8")
            except FileNotFoundError:
                continue
            if txt != expected:
                torn.append(txt)
                return

    t = threading.Thread(target=poller, daemon=True)
    t.start()
    for _ in range(100):
        ipc_questions.write_question_answers(tmp_path, "q9", [payload])
        target.unlink(missing_ok=True)
    stop.set()
    t.join(timeout=5)
    assert torn == []
    assert not list((tmp_path / "questions").glob("*.tmp"))
    ipc_approvals.write_answer(tmp_path, "a9", "yes")
    assert not list((tmp_path / "approvals").glob("*.tmp"))
    ipc_steer.write_steer_answer(tmp_path, "steer text")
    assert not list(tmp_path.glob("*.tmp"))
    assert (tmp_path / "steer.answer").read_text(encoding="utf-8") == "steer text"


def test_answer_landing_during_dead_verdict_is_consumed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The final consume honors an answer written between the last read and the dead verdict."""

    def write_then_dead(_live: pathlib.Path) -> bool:
        ipc_approvals.write_answer(tmp_path, "abc", "yes")
        return False

    monkeypatch.setattr(process, "frontend_is_live", write_then_dead)
    assert (
        ipc_approvals.read_answer(tmp_path, "abc", timeout_s=5.0, poll_s=0.01, dead_grace_s=0.0)
        == "yes"
    )
    assert not (tmp_path / "approvals" / "abc.answer").exists()


def test_answer_landing_at_deadline_is_consumed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An answer landing during the final sleep before the deadline is honored, not dropped."""
    from agent6.sessions import ipc

    process.register_frontend(tmp_path, os.getpid())

    class _Clock:
        def __init__(self) -> None:
            self.now = 0.0

        def monotonic(self) -> float:
            return self.now

        def sleep(self, s: float) -> None:
            self.now += s
            ipc_approvals.write_answer(tmp_path, "abc", "yes")

    monkeypatch.setattr(ipc, "time", _Clock())
    assert ipc_approvals.read_answer(tmp_path, "abc", timeout_s=0.05, poll_s=0.1) == "yes"
    assert not (tmp_path / "approvals" / "abc.answer").exists()


@pytest.mark.skipif(not pathlib.Path("/proc/self/stat").exists(), reason="needs /proc (Linux)")
def test_worker_pid_recycled_pid_reads_dead(tmp_path: pathlib.Path) -> None:
    """worker.pid proves identity through the recorded kernel start time, not the number alone.

    A recycled pid made a SIGKILL'd run read running forever, blocking resume.
    """
    process.write_worker_pid(tmp_path, os.getpid())
    assert process.worker_is_alive(tmp_path) is True
    pid_s, start, execution = (tmp_path / "worker.pid").read_text(encoding="utf-8").split()
    # Same pid, different process: simulate the recycle by shifting the
    # recorded start time.
    (tmp_path / "worker.pid").write_text(f"{pid_s} {int(start) - 7}\n{execution}", encoding="utf-8")
    assert process.read_worker_pid(tmp_path) == os.getpid()
    assert process.worker_is_alive(tmp_path) is False


def test_worker_pid_without_start_time_probes_pid_only(tmp_path: pathlib.Path) -> None:
    """A record with no start time degrades to the plain pid probe."""
    (tmp_path / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    assert process.worker_is_alive(tmp_path) is True
    (tmp_path / "worker.pid").write_text("999999999", encoding="utf-8")
    assert process.worker_is_alive(tmp_path) is False


def test_ps_start_time_reports_self_and_rejects_dead() -> None:
    assert process._ps_field(os.getpid(), "lstart")
    assert process._ps_field(999999999, "lstart") == ""


def test_worker_pid_identity_via_ps_where_proc_is_absent(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without /proc, `ps -o lstart=` supplies the identity; its spaces split the record once."""
    monkeypatch.setattr(process, "_HAS_PROC", False)
    process.write_worker_pid(tmp_path, os.getpid())
    record = (tmp_path / "worker.pid").read_text(encoding="utf-8")
    assert len(record.split(maxsplit=1)) == 2  # pid + a spaced lstart identity
    assert process.read_worker_pid(tmp_path) == os.getpid()
    assert process.worker_is_alive(tmp_path) is True
    # Same pid, different start time = a recycled pid: reads dead.
    (tmp_path / "worker.pid").write_text(f"{os.getpid()} Sun Jan  4 00:00:00 1970\nturn")
    assert process.worker_is_alive(tmp_path) is False


@pytest.mark.parametrize("has_proc", [process._HAS_PROC, False], ids=["host", "ps"])
def test_a_workers_parent_is_the_process_that_started_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, has_proc: bool
) -> None:
    """A closing terminal UI tells the sessions it has started from the ones it only lists."""
    monkeypatch.setattr(process, "_HAS_PROC", has_proc)
    assert process.worker_parent_pid(tmp_path) is None  # no worker
    process.write_worker_pid(tmp_path, os.getpid())
    assert process.worker_parent_pid(tmp_path) == os.getppid()
    worker = subprocess.Popen(["sleep", "60"])
    process.write_worker_pid(tmp_path, worker.pid)
    assert process.worker_parent_pid(tmp_path) == os.getpid()
    worker.kill()
    worker.wait()
    assert process.worker_parent_pid(tmp_path) is None  # a dead one
