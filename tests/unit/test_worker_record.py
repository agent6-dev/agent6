# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A worker recorded without an execution is live but takes no stop request."""

from __future__ import annotations

import json
import os
import pathlib
import shlex
import subprocess
import sys
from unittest import mock

import pytest

from agent6 import paths
from agent6.app import stop
from agent6.sandbox import jail_sweep
from agent6.sessions import ipc, ipc_steer, layout, process
from agent6.ui import spawn
from agent6.ui.cli import entry, ps_cmd
from agent6.ui.web import actions
from agent6.viewmodel import tail


@pytest.fixture
def session(tmp_path: pathlib.Path) -> layout.SessionLayout:
    run = layout.SessionLayout(paths.state_dir(tmp_path), "busy-run-AAAAAA")
    run.ensure()
    run.logs_path.write_text('{"type":"session.start","mode":"run","user_task":"t"}\n')
    (run.session_dir / process.WORKER_PID_FILE).write_text(process.pid_record(os.getpid()))
    return run


@pytest.mark.parametrize("suffix", [b"", b"\n\nshared", b"\nturn\nunknown", b"\n\xff"])
def test_first_line_identifies_a_live_worker(session: layout.SessionLayout, suffix: bytes) -> None:
    record = session.session_dir / process.WORKER_PID_FILE
    contents = process.pid_record(os.getpid()).encode() + suffix
    record.write_bytes(contents)
    worker = process.read_live_worker_identity(session.session_dir)
    assert worker is not None
    assert worker.process[0] == os.getpid()
    assert worker.execution is None and not worker.shared
    assert record.read_bytes() == contents


@pytest.mark.parametrize("pending_stop", [False, True])
def test_ps_lists_a_worker_without_an_execution(
    session: layout.SessionLayout, capsys: pytest.CaptureFixture[str], pending_stop: bool
) -> None:
    if pending_stop:
        (session.session_dir / ipc.STOP_REQUEST_FILE).write_text(
            '{"now":false,"by":"","live_children":[]}'
        )
    assert ps_cmd.cmd_ps(as_json=True) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [(r["id"], r["status"], r["pid"]) for r in rows] == [
        (session.session_id, "running", os.getpid())
    ]


def test_resume_refuses_a_second_worker(
    session: layout.SessionLayout, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse_spawn(*args: object, **kwargs: object) -> None:
        pytest.fail("resume tried to launch a second worker")

    monkeypatch.setattr(spawn, "spawn_detached_resume", refuse_spawn)
    assert actions.resume_run(tmp_path, session.session_id) == (
        False,
        "the session is still live; steer it instead",
    )


@pytest.mark.parametrize("terminal", [False, True])
@pytest.mark.parametrize("has_execution", [False, True])
def test_attach_says_what_it_reads_and_offers_stop_only_for_a_recorded_execution(
    session: layout.SessionLayout,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    terminal: bool,
    has_execution: bool,
) -> None:
    """A line typed at an attached terminal was shown and read by nobody, and nothing said so.

    The command the banner names in its place steers the session.
    """
    if has_execution:
        process.write_worker_pid(session.session_dir, os.getpid())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: terminal)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: terminal)
    with mock.patch.object(tail, "tail_events", side_effect=KeyboardInterrupt):
        assert entry.main(["attach", session.session_id]) == 0
    banner = capsys.readouterr().err
    name = session.session_id
    says = f"attached to {name}. Ctrl-C detaches" if terminal else f"following {name}. Ctrl-C exits"
    stop = f"; agent6 stop {name} stops it" if has_execution else ""
    steer = f'agent6 steer {name} "TEXT"'
    unread = f" Nothing else typed here is read: {steer} steers it." if terminal else ""
    assert f"[agent6] {says}{stop}.{unread}\n" in banner
    if terminal:
        assert entry.main(shlex.split(steer)[1:]) == 0
        assert ipc_steer.take_steer_answer(session.session_dir) == "TEXT"


def test_stop_refuses_a_worker_without_an_execution(
    session: layout.SessionLayout,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def refuse_signal(pid: int, sig: int) -> None:
        pytest.fail(f"stop sent signal {sig} to pid {pid}")

    monkeypatch.setattr(jail_sweep, "signal_group", refuse_signal)
    refusal = (
        f"{session.session_id}: the record for worker pid {os.getpid()} names no execution,"
        " so the worker takes no stop request and ends from its own terminal or by a signal"
        " to that pid"
    )
    monkeypatch.chdir(tmp_path)
    assert entry.main(["stop", session.session_id]) == 1
    assert capsys.readouterr().err == f"[agent6] {refusal}.\n"
    outcome = stop.stop_session(session.session_dir, execution="another-turn", request_only=True)
    assert not outcome.ok and outcome.how == "failed" and outcome.message == refusal
    assert not ipc_steer.submit_steer(session.session_dir, "abort")
    assert ipc.read_stop_request(session.session_dir) is None


def test_parent_stop_skips_a_child_without_an_execution(session: layout.SessionLayout) -> None:
    parent = layout.SessionLayout(session.state_dir, "parent-run")
    parent.ensure()
    session.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": session.session_id,
                "mode": "run",
                "user_task": "t",
                "parallel": {"group": "parent-run", "number": 1, "parent": "parent-run"},
            }
        )
    )
    with subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE
    ) as child:
        (session.session_dir / process.WORKER_PID_FILE).write_text(process.pid_record(child.pid))
        outcome = stop.stop_session(parent.session_dir, wait_s=0, grace_s=0)
        assert not outcome.ok and outcome.how == "failed"
        assert session.session_id in outcome.message and str(child.pid) in outcome.message
        assert ipc.read_stop_request(session.session_dir) is None
    assert child.returncode == 0
