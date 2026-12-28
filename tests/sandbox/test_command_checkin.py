# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A model's command is handed back rather than killed at its check-in.

A wall-clock timeout has to answer a question it cannot: whether a command that
has run twenty minutes is stuck or working. `[harness].command_checkin_s`
replaces the kill with a hand-back, so the judgement goes to the model (or the
operator), and the command keeps running either way.

The operator's gate (`run_verify_command`) is deliberately NOT part of this: the
loop needs a verdict from it, not a handle.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import os
import pathlib
import select
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Generator
from typing import Any

import pytest

from agent6 import kinds
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.sandbox import jail_session
from agent6.sessions import event_log, ipc, ipc_steer, process
from agent6.tools import command_tools, dispatch, results
from tests import jail_cases


def _dispatcher(
    tmp_path: pathlib.Path, checkin: float, *, roster: bool = True
) -> dispatch.ToolDispatcher:
    root = tmp_path / "repo"
    root.mkdir(exist_ok=True)
    session_dir = tmp_path / "session"
    session_dir.mkdir(exist_ok=True)
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"run_commands": "allow"},
            "harness": {"command_checkin_s": checkin},
        }
    )
    return dispatch.ToolDispatcher(
        root=root,
        config=cfg,
        isolation="none",
        session_dir=session_dir if roster else None,
        events=event_log.EventSink(session_dir / "logs.jsonl"),
        command_access=session_runtime.prepare_local_execution(cfg, root, "none"),
    )


def _run(d: dispatch.ToolDispatcher, script: str) -> dict[str, Any]:
    return d.dispatch("run_command", {"argv": ["/bin/sh", "-c", script]}).to_wire()


def test_a_command_that_finishes_is_an_ordinary_result(tmp_path: pathlib.Path) -> None:
    d = _dispatcher(tmp_path, checkin=30.0)
    try:
        out = _run(d, "echo fast; exit 2")
    finally:
        d.close()
    assert out["returncode"] == 2
    assert out["stdout"] == "fast\n"
    assert "still_running" not in out
    assert "background_id" not in out


def test_a_command_outliving_the_checkin_comes_back_as_a_background_job(
    tmp_path: pathlib.Path,
) -> None:
    """One ExecResult shape either way: `returncode` null and a `background_id` naming the command.

    Nothing has to branch on "a result or a handle".
    """
    d = _dispatcher(tmp_path, checkin=0.5)
    try:
        started = time.monotonic()
        out = _run(d, "echo starting; sleep 30; echo never")
        elapsed = time.monotonic() - started

        assert out["returncode"] is None
        assert out["still_running"] is True
        assert out["background_id"] == "bg1"
        # The check-in ended the wait, not the operator.
        assert "moved_by_operator" not in out
        # The output from before the hand-back comes back with it.
        assert out["stdout"] == "starting\n"
        assert elapsed < 10, "the hand-back waited for the command instead of returning"

        # It really is still running, and it is an ordinary background job now.
        read = d.dispatch("read_background", {"id": "bg1"}).to_wire()
        assert read["still_running"] is True
        assert "starting" in str(read["output"])
        stopped = d.dispatch("stop_background", {"id": "bg1"}).to_wire()
        assert "stopped" in str(stopped["shells"])
    finally:
        d.close()


def test_a_read_or_stop_of_one_command_lists_only_that_command(tmp_path: pathlib.Path) -> None:
    """Each read or stop of one command carried the row of every command the run had started.

    A long run paid for its whole roster on every call: 104 rows after eight hours.
    """
    d = _dispatcher(tmp_path, checkin=30.0)
    try:
        for word in ("one", "two"):
            d.dispatch("run_command", {"argv": ["sh", "-c", f"echo {word}"], "background": True})

        read = d.dispatch("read_background", {"id": "bg2", "wait_s": 10}).to_wire()
        stopped = d.dispatch("stop_background", {"id": "bg1"}).to_wire()
        roster = d.dispatch("read_background", {}).to_wire()
    finally:
        d.close()
    assert read["background_id"] == "bg2" and "shells" not in read
    assert "two" in read["output"]
    assert [line.split("]")[0] for line in stopped["shells"]] == ["[bg1"]
    assert [line.split("]")[0] for line in roster["shells"]] == ["[bg1", "[bg2"]


def test_a_zero_checkin_waits_for_the_command(tmp_path: pathlib.Path) -> None:
    """`0` disables the hand-back.

    Correct when a human is watching and can interrupt, and the path a run with no background
    roster falls back to.
    """
    d = _dispatcher(tmp_path, checkin=0.0)
    try:
        out = _run(d, "sleep 1; echo waited")
    finally:
        d.close()
    assert out["returncode"] == 0
    assert out["stdout"] == "waited\n"
    assert "background_id" not in out


def test_the_verify_gate_is_never_handed_back(tmp_path: pathlib.Path) -> None:
    """The operator's gate returns a verdict; a handle would leave the loop nothing to decide on."""
    root = tmp_path / "repo"
    root.mkdir(exist_ok=True)
    session_dir = tmp_path / "session"
    session_dir.mkdir(exist_ok=True)
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"run_commands": "allow"},
            "harness": {
                "command_checkin_s": 0.5,
                "verify": {
                    "command": ["/bin/sh", "-c", "sleep 2; echo verified"],
                    "timeout_s": 30.0,
                },
            },
        }
    )
    session_setup.apply_git_ops_policy(cfg)
    d = dispatch.ToolDispatcher(
        root=root,
        config=cfg,
        isolation="none",
        session_dir=session_dir,
        command_access=session_runtime.prepare_local_execution(cfg, root, "none"),
    )
    try:
        out = d.dispatch("run_verify_command", {}).to_wire()
    finally:
        d.close()
    assert out["returncode"] == 0
    assert "verified" in out["stdout"]
    assert "background_id" not in out


@pytest.mark.parametrize("checkin", [0.5, 0.0])
@jail_cases.needs_procfs
def test_nothing_a_handed_back_command_started_outlives_the_run(
    tmp_path: pathlib.Path, checkin: float
) -> None:
    """Teardown stops the roster, so a handed-back command dies with the run like any other."""
    d = _dispatcher(tmp_path, checkin=checkin)
    marker = tmp_path / "pid"
    try:
        _run(d, f"echo $$ > {marker}; sleep 0.2")
    finally:
        d.close()
    assert marker.exists()
    pid = int(marker.read_text().strip())
    try:
        state = pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[0]
    except (OSError, IndexError):
        state = "gone"
    assert state in ("gone", "Z")


# --- one exec tool -----------------------------------------------------------


def test_background_true_returns_the_same_shape_immediately(tmp_path: pathlib.Path) -> None:
    """`background: true` is a check-in of zero: one parameter, not a second tool and shape."""
    d = _dispatcher(tmp_path, checkin=900.0)
    try:
        out = d.dispatch(
            "run_command", {"argv": ["/bin/sh", "-c", "echo up; sleep 30"], "background": True}
        ).to_wire()
        assert out["returncode"] is None
        assert out["still_running"] is True
        assert out["background_id"] == "bg1"
        # The command has only just started, so poll briefly for its first
        # line rather than assuming it has already reached the log.
        deadline = time.monotonic() + 5.0
        output = ""
        while time.monotonic() < deadline and "up" not in output:
            output = str(
                d.dispatch("read_background", {"id": "bg1", "wait_s": 0}).to_wire()["output"]
            )
            if "up" not in output:
                time.sleep(0.1)
        assert "up" in output
        d.dispatch("stop_background", {"id": "bg1"})
    finally:
        d.close()


def test_the_background_flag_replaced_the_second_tool(tmp_path: pathlib.Path) -> None:
    """One exec tool plus read + kill, matching what models are trained on."""
    d = _dispatcher(tmp_path, checkin=900.0)
    try:
        names = d.available_tool_names()
        assert "run_background" not in names
        assert {"run_command", "read_background", "stop_background"} <= set(names)
    finally:
        d.close()


@pytest.mark.parametrize("mode", ["ask", "plan", "reviewer"])
def test_a_mode_that_runs_commands_owns_background_commands(
    tmp_path: pathlib.Path, mode: kinds.SessionMode
) -> None:
    """Running a command and backgrounding one are one capability, in every mode that has it."""
    root = tmp_path / "repo"
    root.mkdir(exist_ok=True)
    session_dir = tmp_path / "session"
    session_dir.mkdir(exist_ok=True)
    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": "allow"}})
    d = dispatch.ToolDispatcher(
        root=root,
        config=cfg,
        isolation="none",
        mode=mode,
        session_dir=session_dir,
        command_access=session_runtime.prepare_local_execution(cfg, root, "none"),
    )
    try:
        assert {"read_background", "stop_background"} <= set(d.available_tool_names())
        started = d.dispatch("run_command", {"argv": ["/bin/echo", "hi"], "background": True})
        handle = started.to_wire()["background_id"]
        read = d.dispatch("read_background", {"id": handle, "wait_s": 10})
        assert "hi" in json.dumps(read.to_wire())
    finally:
        d.close()


def test_an_operator_stop_cuts_a_wait_short(tmp_path: pathlib.Path) -> None:
    """A Stop pressed during a check-in wait ends the wait.

    Stop is a marker file polled at a turn boundary, and a tool call in flight reaches no
    boundary; unread, a Stop sits for the whole wait (measured: the full 10s of a 10s wait,
    and the default wait is 900).
    """
    d = _dispatcher(tmp_path, checkin=900.0)
    session_dir = tmp_path / "session"
    try:
        d.dispatch("run_command", {"argv": ["/bin/sh", "-c", "sleep 60"], "background": True})
        ipc.request_stop(session_dir, d.execution_id)
        started = time.monotonic()
        d.dispatch("read_background", {"id": "bg1", "wait_s": 10})
        waited = time.monotonic() - started
        assert waited < 3.0, f"the stop was ignored for {waited:.1f}s of a 10s wait"
        d.dispatch("stop_background", {"id": "bg1"})
    finally:
        d.close()


def test_a_wait_still_waits_when_nobody_asked_to_stop(tmp_path: pathlib.Path) -> None:
    """The negative control: without a stop marker the wait runs to the command's end."""
    d = _dispatcher(tmp_path, checkin=900.0)
    try:
        d.dispatch("run_command", {"argv": ["/bin/sh", "-c", "sleep 2"], "background": True})
        started = time.monotonic()
        d.dispatch("read_background", {"id": "bg1", "wait_s": 30})
        waited = time.monotonic() - started
        assert 1.0 < waited < 15.0, f"waited {waited:.1f}s; expected to wait for the ~2s command"
    finally:
        d.close()


@pytest.mark.parametrize("now", [False, True])
def test_a_pending_steer_ends_a_command_wait_without_consuming_it(
    tmp_path: pathlib.Path, now: bool
) -> None:
    """A steer returns the output so far and leaves the command and instruction intact."""
    d = _dispatcher(tmp_path, checkin=900.0)
    session_dir = tmp_path / "session"
    try:
        d.dispatch(
            "run_command",
            {"argv": ["/bin/sh", "-c", "echo ready; sleep 30"], "background": True},
        )
        deadline = time.monotonic() + 5.0
        while (
            "ready"
            not in d.dispatch("read_background", {"id": "bg1", "wait_s": 0}).to_wire()["output"]
        ):
            assert time.monotonic() < deadline, "the command did not print its output"
            time.sleep(0.01)
        ipc_steer.submit_steer(session_dir, "inspect the output", now=now)

        started = time.monotonic()
        answer = d.dispatch("read_background", {"id": "bg1", "wait_s": 4}).to_wire()

        assert time.monotonic() - started < 2.0, "the pending steer did not end the 4s wait"
        assert answer["output"] == "ready" and answer["still_running"] is True
        assert ipc_steer.steer_request_pending(session_dir)
        assert ipc_steer.steer_interrupt_pending(session_dir) is now
        assert ipc_steer.read_steer_answer(session_dir) == "inspect the output"
    finally:
        d.close()


@pytest.mark.parametrize("stop", ["stop now", "child stop"])
def test_an_immediate_stop_ends_a_running_command_at_once(
    tmp_path: pathlib.Path, stop: str
) -> None:
    """An immediate stop ends a foreground command without leaving a live handle in its result.

    `agent6 stop` writes the abort steer; a group stops its children at the marker's `now` urgency.
    """
    d = _dispatcher(tmp_path, checkin=900.0)
    session_dir = tmp_path / "session"
    try:
        if stop == "stop now":
            process.write_worker_pid(session_dir, os.getpid(), d.execution_id)
            assert ipc_steer.submit_steer(session_dir, "abort", now=True)
        else:
            ipc.request_stop(session_dir, d.execution_id, now=True)
        started = time.monotonic()
        out = _run(d, "sleep 30")
        waited = time.monotonic() - started
        assert waited < 5.0, f"the stop was ignored for {waited:.1f}s of a 900s check-in"
        assert out["stopped_by_operator"] is True and out["returncode"] != 0
        assert "still_running" not in out and "background_id" not in out
        read = d.dispatch("read_background", {"id": "bg1", "wait_s": 0}).to_wire()
        assert read["state"] == "stopped" and read["still_running"] is False
    finally:
        d.close()


def test_a_stop_after_the_step_lets_the_command_finish(tmp_path: pathlib.Path) -> None:
    """The stop marker alone leaves a running command to finish and return its own result.

    `stop --after-turn` handed the turn's command back as a background job on the first poll, and
    the end of the execution then killed it: the step the operator asked to let finish was cut.
    """
    d = _dispatcher(tmp_path, checkin=900.0)
    session_dir = tmp_path / "session"
    try:
        ipc.request_stop(session_dir, d.execution_id)
        out = _run(d, "sleep 1; echo done")
        assert out["returncode"] == 0
        assert "done" in out["stdout"]
        assert "background_id" not in out and "still_running" not in out
    finally:
        d.close()


def test_a_command_runs_to_the_end_when_nobody_asked_to_stop(tmp_path: pathlib.Path) -> None:
    """The negative control: no marker, so the same command returns its own result and no handle."""
    d = _dispatcher(tmp_path, checkin=900.0)
    try:
        started = time.monotonic()
        out = _run(d, "sleep 2; echo done")
        waited = time.monotonic() - started
        assert out["returncode"] == 0
        # A finished command carries no handle at all, not an empty one.
        assert "background_id" not in out and "still_running" not in out
        assert "done" in out["stdout"]
        assert waited > 1.5, f"returned in {waited:.1f}s; the command sleeps 2"
    finally:
        d.close()


def test_a_plan_command_is_handed_back_at_the_check_in(tmp_path: pathlib.Path) -> None:
    """Plan and ask hold `read_background` and `stop_background`, so a long command hands back."""
    root = tmp_path / "repo"
    root.mkdir(exist_ok=True)
    session_dir = tmp_path / "session"
    session_dir.mkdir(exist_ok=True)
    cfg = config_model.Config.model_validate(
        {"sandbox": {"run_commands": "allow"}, "harness": {"command_checkin_s": 0.3}}
    )
    d = dispatch.ToolDispatcher(
        root=root,
        config=cfg,
        isolation="none",
        session_dir=session_dir,
        command_access=session_runtime.prepare_local_execution(cfg, root, "none"),
        mode="plan",
    )
    try:
        out = _run(d, "sleep 1; echo done")
        assert out["still_running"] is True and out["returncode"] is None
        read = d.dispatch("read_background", {"id": out["background_id"], "wait_s": 10})
        assert "done" in json.dumps(read.to_wire())
    finally:
        d.close()


@contextlib.contextmanager
def _supervisor(
    cwd: pathlib.Path, isolation: kinds.IsolationLevel = "none"
) -> Generator[subprocess.Popen[bytes]]:
    """Drive the real launcher using only its standard streams."""
    proc = subprocess.Popen(
        [str(jail_cases.local_supervisor())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        _send(
            proc,
            {
                "cwd": str(cwd),
                "argv": [],
                "isolation": isolation,
                "mode": "serve",
                "memory_limit_mib": 0,
            },
        )
        _answer(proc)  # Readiness is pinned separately; cancellation must fail on its own.
        yield proc
    finally:
        assert proc.stdin is not None
        proc.stdin.close()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=3)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                pipe.close()


def _send(proc: subprocess.Popen[bytes], frame: dict[str, object]) -> None:
    assert proc.stdin is not None
    proc.stdin.write((json.dumps(frame) + "\n").encode())
    proc.stdin.flush()


def _answer(proc: subprocess.Popen[bytes]) -> dict[str, Any]:
    assert proc.stdout is not None
    deadline = time.monotonic() + 5
    line = bytearray()
    while True:
        remaining = deadline - time.monotonic()
        assert remaining > 0 and select.select([proc.stdout], [], [], remaining)[0], (
            "supervisor did not answer within 5s"
        )
        chunk = os.read(proc.stdout.fileno(), 65536)
        assert chunk, "supervisor closed the response channel before a complete frame"
        line.extend(chunk)
        if b"\n" in chunk:
            return json.loads(line)


def test_the_response_deadline_includes_the_final_newline() -> None:
    """A readable partial response must not turn the helper's deadline into an unbounded read."""
    script = (
        "import sys,time; sys.stdout.write('{\"id\":1'); sys.stdout.flush(); "
        "time.sleep(6); print('}', flush=True)"
    )
    with subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE) as proc:
        try:
            with pytest.raises(AssertionError, match="supervisor did not answer within 5s"):
                _answer(proc)
        finally:
            proc.kill()
            proc.wait(timeout=5)


@pytest.mark.parametrize("isolation", jail_cases.LOCAL)
@pytest.mark.parametrize("handback", [False, True])
def test_command_channel_cancel_precedes_the_checkin(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, handback: bool
) -> None:
    """Cancellation needs no inherited fd and stops when hand-back is unavailable."""
    with _supervisor(tmp_path, isolation) as proc:
        _send(
            proc,
            {
                "kind": "run",
                "id": 1,
                "argv": ["sleep", "30"],
                "timeout_s": 20,
                "checkin_s": 900 if handback else 0,
                "memory_limit_mib": 0,
            },
        )
        started = time.monotonic()
        _send(proc, {"kind": "cancel", "id": 1})
        answer = _answer(proc)
        assert time.monotonic() - started < 5
        assert answer["id"] == 1
        if handback:
            assert answer["backgrounded"] is True
            _send(proc, {"kind": "stop", "id": 2, "handle": answer["handle"]})
            assert _answer(proc)["stopped"] is True
        else:
            assert answer["returncode"] == 137 and not answer.get("backgrounded")


@pytest.mark.parametrize("delay", [0.0, 0.08, 0.2])
def test_completion_racing_cancel_cannot_cancel_the_next_request(
    tmp_path: pathlib.Path, delay: float
) -> None:
    """An old ID is harmless whether cancellation or completion wins."""
    with _supervisor(tmp_path) as proc:
        _send(
            proc,
            {
                "kind": "run",
                "id": 1,
                "argv": ["sh", "-c", "sleep 0.08; exit 7"],
                "memory_limit_mib": 0,
            },
        )
        time.sleep(delay)
        _send(proc, {"kind": "cancel", "id": 1})
        answer = _answer(proc)
        assert answer["id"] == 1 and answer["returncode"] in (7, 137)
        _send(proc, {"kind": "cancel", "id": 1})
        _send(
            proc,
            {
                "kind": "run",
                "id": 2,
                "argv": ["sh", "-c", "sleep 0.3; echo next"],
                "memory_limit_mib": 0,
            },
        )
        _send(proc, {"kind": "cancel", "id": 1})
        after = _answer(proc)
        assert after["id"] == 2 and after["returncode"] == 0
        assert after["stdout"] == "next\n"


@pytest.mark.parametrize("isolation", jail_cases.LOCAL)
def test_incomplete_cancellation_does_not_block_command_polling(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """An unfinished frame preserves the command's timeout and the next request's framing."""
    with _supervisor(tmp_path, isolation) as proc:
        run = {
            "kind": "run",
            "id": 1,
            "argv": ["sleep", "30"],
            "timeout_s": 1,
            "memory_limit_mib": 0,
        }
        assert proc.stdin is not None
        # The partial frame must already be on the channel when the command times out.
        proc.stdin.write(json.dumps(run).encode() + b'\n{"kind":"cancel","id":')
        proc.stdin.flush()
        answer = _answer(proc)
        assert answer["id"] == 1 and answer["timed_out"] and answer["returncode"] == 124
        proc.stdin.write(b"1}\n")
        _send(proc, {"kind": "run", "id": 2, "argv": ["echo", "next"], "memory_limit_mib": 0})
        after = _answer(proc)
        assert after["id"] == 2 and after["returncode"] == 0 and after["stdout"] == "next\n"


@pytest.mark.parametrize("isolation", jail_cases.LOCAL)
@pytest.mark.parametrize(
    ("frame", "close_input", "error"),
    [
        pytest.param(b"", True, None, id="eof"),
        pytest.param(b'{"kind":"cancel","id":', True, b"EOF in protocol frame", id="partial-eof"),
        pytest.param(b'{"kind":oops}\n', False, b"expected value", id="malformed"),
    ],
)
@jail_cases.needs_procfs
def test_invalid_input_stops_a_foreground_command_without_waiting_for_its_deadline(
    tmp_path: pathlib.Path,
    isolation: kinds.IsolationLevel,
    frame: bytes,
    close_input: bool,
    error: bytes | None,
) -> None:
    """The active request handles EOF and malformed frames and reaps its command."""
    marker = tmp_path / "started"
    with _supervisor(tmp_path, isolation) as proc:
        _send(
            proc,
            {
                "kind": "run",
                "id": 1,
                "argv": ["sh", "-c", f"echo $$ > {marker}; exec sleep 30"],
                "memory_limit_mib": 0,
            },
        )
        deadline = time.monotonic() + 3
        while not marker.exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert marker.exists(), "foreground command never started"
        assert proc.stdin is not None
        proc.stdin.write(frame)
        proc.stdin.flush()
        if close_input:
            proc.stdin.close()
        proc.wait(timeout=5)
        assert proc.returncode == (2 if error else 0)
        if error:
            assert proc.stderr is not None
            assert error in proc.stderr.read()
        if isolation != "full":
            pid = int(marker.read_text())
            assert not pathlib.Path(f"/proc/{pid}").exists(), "command was not reaped"


def test_output_flooding_does_not_block_cancellation(tmp_path: pathlib.Path) -> None:
    """Command output never owns the supervisor's control stream."""
    flood = (
        "import os, pathlib\n"
        "while True:\n"
        "    os.write(1, b'x' * 131072)\n"
        "    os.write(2, b'y' * 131072)\n"
        "    pathlib.Path('streaming').touch()\n"
    )
    with _supervisor(tmp_path) as proc:
        _send(
            proc,
            {"kind": "run", "id": 1, "argv": [sys.executable, "-c", flood], "memory_limit_mib": 0},
        )
        deadline = time.monotonic() + 5
        while not (tmp_path / "streaming").exists():
            assert proc.poll() is None and time.monotonic() < deadline, "no output on both streams"
            time.sleep(0.01)
        started = time.monotonic()
        _send(proc, {"kind": "cancel", "id": 1})
        answer = _answer(proc)
        assert time.monotonic() - started < 5
        assert answer["id"] == 1 and answer["returncode"] == 137
        assert len(answer["stdout"]) < 9 * 1024 * 1024
        assert len(answer["stderr"]) < 9 * 1024 * 1024


def test_session_stop_without_handback_is_immediate(tmp_path: pathlib.Path) -> None:
    """Python sends cancellation even when the request cannot become a background job."""
    session = jail_session.JailSession.open(
        kinds.JailPolicy(cwd=tmp_path, argv=(), isolation="none")
    )
    try:
        started = time.monotonic()
        answer = session.run(("sleep", "10"), timeout_s=3, interrupted=lambda: True)
        assert time.monotonic() - started < 2
        assert isinstance(answer, kinds.CommandResult) and answer.returncode == 137
    finally:
        session.close()


def test_supervisor_bounds_request_frames(tmp_path: pathlib.Path) -> None:
    """The launcher rejects an oversized frame before parsing or executing it."""
    with _supervisor(tmp_path) as proc:
        with contextlib.suppress(BrokenPipeError):
            _send(
                proc,
                {"kind": "run", "id": 1, "argv": ["echo", "x" * 1048576], "memory_limit_mib": 0},
            )
        proc.wait(timeout=5)
        assert proc.stderr is not None
        assert b"frame exceeds" in proc.stderr.read()
        assert proc.returncode == 2


@pytest.mark.parametrize("end", ["exit", "stop", "close"])
def test_background_request_moves_the_same_process(tmp_path: pathlib.Path, end: str) -> None:
    """Only the foreground wait ends, leaving the live command and its capture with the run."""
    d = _dispatcher(tmp_path, checkin=900)
    directory = tmp_path / "session"
    process.write_worker_pid(directory, os.getpid(), d.execution_id)
    repo = tmp_path / "repo"
    script = (
        "echo before; echo warning >&2; echo $$ >> started; "
        "while [ ! -f release ]; do sleep 0.05; done; echo after; exit 2"
    )
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            run = pool.submit(_run, d, script)
            try:
                deadline = time.monotonic() + 5
                while not (repo / "started").exists():
                    assert time.monotonic() < deadline and not run.done()
                    time.sleep(0.01)
                target = ipc.foreground_target(directory)
                assert target == f"{d.execution_id}:1"
                assert not ipc.request_background(directory, "old:1")
                assert ipc.request_background(directory, target)
                assert not ipc.request_background(directory, target)
                out = run.result(timeout=5)
            finally:
                if not run.done():
                    (repo / "release").touch()
        assert out["background_id"] == "bg1" and out["still_running"] is True
        assert out["moved_by_operator"] is True
        assert out["returncode"] is None and 0 < out["duration_s"] < 10
        assert out["stdout"] == "before\n" and out["stderr"] == "warning\n"
        assert ipc.foreground_target(directory) is None
        assert not ipc.request_background(directory, target)
        read = d.dispatch("read_background", {"id": "bg1", "wait_s": 0}).to_wire()
        assert "before" in read["output"] and "after" not in read["output"]
        assert len(d.dispatch("read_background", {}).to_wire()["shells"]) == 1
        if end == "exit":
            (repo / "release").touch()
            read = d.dispatch("read_background", {"id": "bg1", "wait_s": 5}).to_wire()
            assert "after" in read["output"] and read["returncode"] == 2
        elif end == "stop":
            assert "stopped" in str(d.dispatch("stop_background", {"id": "bg1"}).to_wire())
    finally:
        d.close()
    pid = int((repo / "started").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    rows = [json.loads(line) for line in (directory / "logs.jsonl").read_text().splitlines()]
    (moved,) = [r for r in rows if r["type"] == "command.backgrounded"]
    (ended,) = [r for r in rows if r["type"] == "command.ended"]
    assert moved["background_id"] == ended["background_id"] == "bg1"
    assert moved["handle"].endswith(":1") and moved["elapsed_s"] == out["duration_s"]
    assert ended["state"] == ("exited" if end == "exit" else "stopped")


def _run_within(
    d: dispatch.ToolDispatcher,
    directory: pathlib.Path,
    script: str,
    during: Callable[[], object] | None = None,
) -> dict[str, Any]:
    """Return a command's result, or fail when it has none after 10 s.

    A wait that goes on is ended with an immediate stop, so a failing test costs seconds.

    Args:
        d: The dispatcher of a worker registered in `directory`.
        directory: The session directory.
        script: The shell script of the command.
        during: Called once the command's wait is on offer; None calls nothing.

    Returns:
        The result's wire dict.
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        run = pool.submit(_run, d, script)
        try:
            if during is not None:
                deadline = time.monotonic() + 5
                while ipc.foreground_target(directory) is None:
                    assert time.monotonic() < deadline and not run.done()
                    time.sleep(0.01)
                during()
            return run.result(timeout=10)
        finally:
            if not run.done():
                ipc.request_stop(directory, d.execution_id, now=True)


@pytest.mark.parametrize("filed", ["during the command", "before the command"])
def test_an_urgent_instruction_moves_the_command_to_the_background(
    tmp_path: pathlib.Path, filed: str
) -> None:
    """`/now TEXT` sent while a command ran waited for the command, up to the check-in.

    The instruction stays unread, so a command that starts with it in the slot is handed back
    at its first poll.
    """
    d = _dispatcher(tmp_path, checkin=900)
    directory = tmp_path / "session"
    process.write_worker_pid(directory, os.getpid(), d.execution_id)

    def steer() -> None:
        assert ipc_steer.submit_steer(directory, "focus on the parser", now=True)

    try:
        if filed == "before the command":
            steer()
            out = _run_within(d, directory, "sleep 60")
        else:
            out = _run_within(d, directory, "sleep 60", steer)
        assert out["returncode"] is None and out["still_running"] is True
        assert out["background_id"] == "bg1" and out["moved_by_operator"] is True
        assert out["duration_s"] < 10
        # The wait ended, and nothing took the instruction or its urgency.
        assert ipc_steer.slot_instruction(directory) == "focus on the parser"
        assert ipc_steer.steer_interrupt_pending(directory)
        assert ipc.foreground_target(directory) is None
        again = _run_within(d, directory, "sleep 60")
        assert again["background_id"] == "bg2" and again["moved_by_operator"] is True
        assert again["duration_s"] < 10
        # Both commands run on.
        assert d.running_commands() == 2
    finally:
        d.close()
    rows = [json.loads(line) for line in (directory / "logs.jsonl").read_text().splitlines()]
    moved = [r["background_id"] for r in rows if r["type"] == "command.backgrounded"]
    assert moved == ["bg1", "bg2"]


@pytest.mark.parametrize(
    ("text", "now"),
    [("focus on the parser", False), ("detach", True)],
    ids=["plain instruction", "urgent verb"],
)
def test_only_an_urgent_instruction_ends_a_command_wait(
    tmp_path: pathlib.Path, text: str, now: bool
) -> None:
    """A plain steer waits for the command, and so does a verb, whatever its urgency."""
    d = _dispatcher(tmp_path, checkin=900)
    directory = tmp_path / "session"
    process.write_worker_pid(directory, os.getpid(), d.execution_id)
    try:
        assert ipc_steer.submit_steer(directory, text, now=now)
        assert ipc_steer.steer_interrupt_pending(directory) is now
        out = _run_within(d, directory, "sleep 1; echo done")
        assert out["returncode"] == 0 and out["stdout"] == "done\n"
        assert "background_id" not in out and "moved_by_operator" not in out
        assert d.running_commands() == 0
    finally:
        d.close()


@pytest.mark.parametrize("stopped", ["before the command", "after the hand-back"])
def test_an_immediate_stop_wins_over_an_urgent_instruction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, stopped: str
) -> None:
    """A stop beside an urgent instruction ends the command: its result names no move, no handle."""
    d = _dispatcher(tmp_path, checkin=900)
    directory = tmp_path / "session"
    run = jail_session.JailSession.run

    def then_stop(session: jail_session.JailSession, *args: Any, **kwargs: Any) -> Any:
        answer = run(session, *args, **kwargs)
        ipc.request_stop(directory, d.execution_id, now=True)
        return answer

    try:
        assert ipc_steer.submit_steer(directory, "focus on the parser", now=True)
        if stopped == "before the command":
            ipc.request_stop(directory, d.execution_id, now=True)
        else:
            monkeypatch.setattr(jail_session.JailSession, "run", then_stop)
        result = d.dispatch("run_command", {"argv": ["/bin/sh", "-c", "sleep 30"]})
        assert isinstance(result, results.ExecResult)
        assert result.stopped_by_operator and not result.moved_by_operator
        assert result.duration_s < 10
        out = result.to_wire()
        assert out["stopped_by_operator"] is True and "background_id" not in out
        assert d.running_commands() == 0
    finally:
        d.close()


@pytest.mark.parametrize("winner", ["stop", "timer", "completion"])
def test_background_request_racing_the_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, winner: str
) -> None:
    """A request between the launcher's answer and adoption never reaches the next call."""
    d = _dispatcher(tmp_path, checkin=0.2)
    directory = tmp_path / "session"
    process.write_worker_pid(directory, os.getpid(), d.execution_id)
    run = jail_session.JailSession.run

    def race(session: jail_session.JailSession, *args: Any, **kwargs: Any) -> Any:
        answer = run(session, *args, **kwargs)
        target = ipc.foreground_target(directory)
        assert target is not None and ipc.request_background(directory, target)
        if winner == "stop":
            ipc.request_stop(directory, d.execution_id, now=True)
        return answer

    try:
        with monkeypatch.context() as m:
            m.setattr(jail_session.JailSession, "run", race)
            out = _run(d, "exit 2" if winner == "completion" else "sleep 30")
        assert ipc.foreground_target(directory) is None
        if winner == "stop":
            assert out["stopped_by_operator"] and "background_id" not in out
        else:
            if winner == "completion":
                assert out["returncode"] == 2 and "background_id" not in out
            else:
                assert out["background_id"] == "bg1" and d.running_commands() == 1
            assert _run(d, "echo next")["stdout"] == "next\n"
            # That call had no request: only its withdrawal takes its target off offer.
            assert ipc.foreground_target(directory) is None
    finally:
        d.close()


@pytest.mark.parametrize("case", ["approval", "detached", "no roster", "zero"])
def test_background_request_requires_a_convertible_wait(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """The worker publishes no target before approval or on either nonconvertible path."""
    d = _dispatcher(tmp_path, checkin=0 if case == "zero" else 900, roster=case != "no roster")
    directory = tmp_path / "session"
    process.write_worker_pid(directory, os.getpid(), d.execution_id)
    owner, name = {
        "approval": (d, "_approve_command"),
        "detached": (command_tools, "start_detached"),
    }.get(case, (command_tools, "run_argv_in_jail"))
    original = getattr(owner, name)
    checked = False

    def check(*args: Any, **kwargs: Any) -> Any:
        nonlocal checked
        assert ipc.foreground_target(directory) is None
        assert not ipc.request_background(directory, f"{d.execution_id}:1")
        checked = True
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, check)
    try:
        d.dispatch("run_command", {"argv": ["true"], "background": case == "detached"})
        assert checked
        # No ended command leaves a target on offer: the `approval` case withdrew the one it had.
        assert ipc.foreground_target(directory) is None
    finally:
        d.close()
