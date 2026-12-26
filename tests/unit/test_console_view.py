# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""ConsoleView: the live CLI stream shows tools and never a blank response block."""

from __future__ import annotations

import datetime
import io
import time
import types
from collections.abc import Callable
from typing import Any, override
from unittest import mock

import pytest

from agent6.ui.cli import console_render


def _render(events: list[dict[str, object]]) -> str:
    buf = io.StringIO()
    view = console_render.ConsoleView(buf, color=False)
    for event in events:
        view.feed(event)
    return buf.getvalue()


def test_interrupted_stop_shows_its_recorded_reason() -> None:
    """A signal left a bare stopped line, followed by a second line naming a resume."""
    rendered = _render([{"type": "session.stop", "reason": "interrupted"}])
    assert "stopped  interrupted" in rendered


def test_commit_shows_the_recorded_error_instead_of_a_line_count() -> None:
    """A checkpoint with an unreadable patch still counts as a commit."""
    row: dict[str, object] = {
        "type": "diff.updated",
        "sha": "abc1234",
        "patch": "",
        "error": "bad object\x1b[2J",
    }
    output = _render([row])
    assert "abc1234 · bad object" in output and "0 lines" not in output and "\x1b" not in output


def _now_iso(offset_s: float = 0.0) -> str:
    return datetime.datetime.fromtimestamp(time.time() - offset_s, datetime.UTC).isoformat()


def test_a_fresh_prompt_or_end_sends_a_desktop_notice(monkeypatch: pytest.MonkeyPatch) -> None:
    """A prompt opening and the end notify the desktop; a replayed old row is history."""
    sent: list[tuple[str, str]] = []

    def record(title: str, body: str = "") -> bool:
        sent.append((title, body))
        return True

    monkeypatch.setattr(console_render.notify, "desktop_notify", record)
    _render(
        [
            {"type": "session.start", "user_task": "t", "ts": _now_iso()},
            {
                "type": "approval.prompt",
                "id": "approval-1",
                "prompt": "run tests?",
                "ts": _now_iso(),
            },
            {
                "type": "question.prompt",
                "id": "question-1",
                "questions": [{"question": "Which port?", "options": []}],
                "wait": True,
                "ts": _now_iso(),
            },
            # Yesterday's prompt, fed by an attach that catches up on the log: not news.
            {"type": "approval.prompt", "id": "approval-0", "prompt": "old", "ts": _now_iso(86400)},
            {
                "type": "session.stop",
                "verification": "passed",
                "reason": "finish_session",
                "ts": _now_iso(),
            },
        ]
    )
    assert sent == [
        ("agent6: run needs you", "run tests?"),
        ("agent6: run needs you", "Which port?"),
        ("agent6: run passed", ""),
    ]


@pytest.mark.parametrize("reason", ["finish_session", "gate_red_at_base"])
def test_the_desktop_notice_names_the_same_timeout_as_the_stream(reason: str) -> None:
    """The stop carries no timeout. The preceding gate supplies it."""
    with mock.patch.object(console_render.notify, "desktop_notify") as send:
        out = _render(
            [
                {"type": "verify.end", "outcome": "timed_out", "exit_code": 124, "timeout_s": 3},
                {
                    "type": "session.stop",
                    "verification": "unverified",
                    "reason": reason,
                    "ts": _now_iso(),
                },
            ]
        )
    assert "finished · gate timed out" in out
    send.assert_called_once_with("agent6: run finished", "gate timed out")


def test_reasoning_tool_call_and_result_all_render() -> None:
    out = _render(
        [
            {"type": "session.start", "user_task": "fix the failing test"},
            {"type": "model.call", "actor": "worker"},
            {"type": "model.thinking_delta", "actor": "worker", "text": "let me read the file"},
            {"type": "model.result", "actor": "worker"},
            {"type": "tool.call", "name": "read_file", "args_preview": {"path": "a.py"}},
            {"type": "tool.result", "name": "read_file", "ok": True, "summary": "12 bytes"},
            {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
        ]
    )
    assert "fix the failing test" in out
    assert "let me read the file" in out  # reasoning shown
    assert "→ read_file" in out and "a.py" in out  # the tool call, invisible before
    assert "└" in out and "12 bytes" in out  # its result
    assert "passed" in out


def test_non_streamed_role_result_renders_once() -> None:
    """Settled prose on model.result renders once, with or without delta events before it."""
    settled: dict[str, object] = {
        "type": "model.result",
        "actor": "worker",
        "text": "the settled answer",
    }
    out = _render([{"type": "model.call", "actor": "worker"}, settled])
    assert out.count("the settled answer") == 1

    streamed = _render(
        [
            {"type": "model.call", "actor": "worker"},
            {"type": "model.text_delta", "actor": "worker", "text": "the settled answer"},
            settled,
        ]
    )
    assert streamed.count("the settled answer") == 1


def test_whitespace_only_text_prints_no_empty_block() -> None:
    # Only whitespace text streams before the tool call, so no "worker: response" bar prints.
    out = _render(
        [
            {"type": "model.call", "actor": "worker"},
            {"type": "model.text_delta", "actor": "worker", "text": "  \n "},
            {"type": "model.result", "actor": "worker"},
            {"type": "tool.call", "name": "apply_edit", "args_preview": {}},
            {"type": "tool.result", "name": "apply_edit", "ok": True, "summary": "ok"},
        ]
    )
    assert "worker: response" not in out
    non_empty = [ln for ln in out.splitlines() if ln.strip()]
    assert non_empty and non_empty[0].strip().startswith("→ apply_edit")


def test_failed_tool_shows_its_output_tail() -> None:
    out = _render(
        [
            {"type": "tool.call", "name": "run_command", "args_preview": {"command": "ls /nope"}},
            {
                "type": "tool.result",
                "name": "run_command",
                "ok": False,
                "summary": "exit=2",
                "stderr_tail": "ls: /nope: No such file or directory",
            },
        ]
    )
    assert "→ run_command" in out
    assert "No such file" in out


def test_a_red_gates_end_line_is_bold_red_as_its_verify_line() -> None:
    """A red gate's end line read bold yellow under its bold red verify line."""
    buf = io.StringIO()
    view = console_render.ConsoleView(buf, color=True)
    for event in [
        {"type": "verify.start", "verify_id": "v1", "command": ["pytest", "-q"]},
        {
            "type": "verify.end",
            "verify_id": "v1",
            "command": ["pytest", "-q"],
            "exit_code": 1,
            "outcome": "failed",
            "duration_s": 0.4,
        },
        {"type": "session.stop", "reason": "finish_session", "verification": "failed"},
    ]:
        view.feed(event)
    red = "\033[1m\033[31m"
    assert red + "verify: ✗ exit 1" in buf.getvalue()
    assert red + "● finished · gate red" in buf.getvalue()


def test_steer_request_closes_open_dim_block() -> None:
    # The open dim thinking block is reset before the pause message, so it does not inherit the dim.
    buf = io.StringIO()
    view = console_render.ConsoleView(buf, color=True)
    view.feed({"type": "model.thinking_delta", "text": "pondering the fix"})
    assert not buf.getvalue().endswith("\033[0m\n")  # block still open
    view.feed({"type": "steer.signalled", "source": "sigint"})
    assert buf.getvalue().endswith("\033[0m\n")  # closed + reset before the message prints


def _graph_event(nodes: dict[str, Any], cursor: str | None = None) -> dict[str, object]:
    return {"type": "graph.update", "nodes": nodes, "cursor": cursor}


def test_plan_block_prints_when_the_dag_is_seeded() -> None:
    nodes: dict[str, Any] = {
        "01A": {
            "title": "root task",
            "status": "in_progress",
            "parent_id": None,
            "children": ["01B", "01C"],
        },
        "01B": {"title": "survey", "status": "passed", "parent_id": "01A", "children": []},
        "01C": {"title": "implement", "status": "pending", "parent_id": "01A", "children": []},
    }
    out = _render([_graph_event(nodes, cursor="01C")])
    assert "plan (3 tasks)" in out
    assert "root task" in out and "survey" in out and "implement" in out
    # Nesting: children are indented under the root.
    assert "  ✓ survey" in out


def test_plan_block_reprints_only_when_the_dag_grows() -> None:
    n1: dict[str, Any] = {
        "01A": {"title": "root", "status": "pending", "parent_id": None, "children": ["01B"]},
        "01B": {"title": "a", "status": "pending", "parent_id": "01A", "children": []},
    }
    n2 = dict(n1)  # same set of tasks -> no reprint
    n3: dict[str, Any] = {
        **n1,
        "01C": {"title": "b", "status": "pending", "parent_id": "01A", "children": []},
    }
    n1["01A"]["children"] = ["01B"]
    n3["01A"]["children"] = ["01B", "01C"]
    out = _render([_graph_event(n1), _graph_event(n2), _graph_event(n3)])
    assert out.count("plan (2 tasks)") == 1  # seeded once
    assert out.count("plan (3 tasks)") == 1  # reprinted when it grew, not on the no-op update


def test_single_root_task_is_not_a_plan_block() -> None:
    # A plain run seeds one root task; that is not a decomposition worth a block.
    out = _render(
        [
            _graph_event(
                {"01A": {"title": "t", "status": "in_progress", "parent_id": None, "children": []}}
            )
        ]
    )
    assert "plan (" not in out


class _FakeTTY:
    """A tty-like sink: isatty() True so ConsoleView starts its heartbeat thread."""

    def __init__(self) -> None:
        self.chunks: list[str] = []

    def write(self, s: str) -> int:
        self.chunks.append(s)
        return len(s)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return True

    def getvalue(self) -> str:
        return "".join(self.chunks)


@pytest.fixture(autouse=True)
def _fast_heartbeat(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(console_render, "_HEARTBEAT_TICK_S", 0.01)
    monkeypatch.setattr(console_render, "_STALL_AFTER_S", 0.02)


def _wait_until(ready: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 3.0
    while not ready():
        assert time.monotonic() < deadline, "heartbeat did not tick"
        time.sleep(0.005)


def test_cli_heartbeat_shows_working_when_the_stream_stalls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn that goes silent mid-flight shows a ticking working line."""
    monkeypatch.setattr(console_render, "_MID_BLOCK_STALL_S", 0.02)
    out = _FakeTTY()
    view = console_render.ConsoleView(out, color=False)  # pyrefly: ignore[bad-argument-type]
    try:
        view.feed({"type": "model.call", "actor": "worker", "model": "m"})
        view.feed({"type": "model.text_delta", "text": "Let me investigate"})
        _wait_until(lambda: "working…" in out.getvalue())
        assert "working…" in out.getvalue()
        # Output resuming clears the spinner (\r + erase) and shows the new text.
        view.feed({"type": "model.text_delta", "text": " the theme system"})
        assert "the theme system" in out.getvalue()
        assert "\x1b[2K" in out.getvalue()  # the spinner line was erased
    finally:
        view.close()


@pytest.mark.parametrize("event", ["session.start", "session.resume"])
def test_cli_heartbeat_shows_working_after_a_start_and_after_a_resume(event: str) -> None:
    """The working line shows before the first model call, and a resume showed none."""
    out = _FakeTTY()
    view = console_render.ConsoleView(out, color=False)  # pyrefly: ignore[bad-argument-type]
    try:
        view.feed({"type": event})
        _wait_until(lambda: "working…" in out.getvalue())
    finally:
        view.close()


class _CountingTTY(_FakeTTY):
    def __init__(self) -> None:
        super().__init__()
        self.flushes = 0

    @override
    def flush(self) -> None:
        self.flushes += 1


def test_the_heartbeat_flushes_a_partial_line_while_output_flows() -> None:
    """The heartbeat's tick flushes a partial streamed line during a short stall.

    `_raw` coalesces flushes and leaves a line's tail in the buffer until the spinner's threshold.
    """
    out = _CountingTTY()
    view = console_render.ConsoleView(out, color=False)  # pyrefly: ignore[bad-argument-type]
    try:
        view.feed({"type": "model.call", "actor": "worker", "model": "m"})
        view.feed({"type": "model.text_delta", "text": "partial"})
        before = out.flushes
        _wait_until(lambda: out.flushes > before)
        assert out.flushes > before, "the heartbeat flushed nothing while output flowed"
        assert "working…" not in out.getvalue()
    finally:
        view.close()


def test_cli_heartbeat_does_not_split_a_streaming_block_at_short_gaps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A few-seconds gap in a flowing prose block draws no spinner.

    A spinner there closes the block and splits a streamed word in two.
    """
    now = 1.0
    monkeypatch.setattr(
        console_render, "time", types.SimpleNamespace(monotonic=lambda: now, time=time.time)
    )
    out = _CountingTTY()
    view = console_render.ConsoleView(out, color=False)  # pyrefly: ignore[bad-argument-type]
    try:
        view.feed({"type": "model.call", "actor": "worker", "model": "m"})
        view.feed({"type": "model.text_delta", "text": "writing to tests/test"})
        with view._lock:
            now += 0.1  # past the between-blocks threshold, below the mid-block threshold
            before = out.flushes
        _wait_until(lambda: out.flushes > before)
        view.feed({"type": "model.text_delta", "text": "_calc.py now"})
        got = out.getvalue()
        assert "working…" not in got  # no spinner mid-block at a short gap
        assert "tests/test_calc.py" in got  # the streamed path stayed whole
    finally:
        view.close()


def test_cli_heartbeat_spins_during_a_long_tool_run() -> None:
    """The heartbeat spins during a long tool run between model.result and the next model.call."""
    out = _FakeTTY()
    view = console_render.ConsoleView(out, color=False)  # pyrefly: ignore[bad-argument-type]
    try:
        view.feed({"type": "model.call", "actor": "worker", "model": "m"})
        view.feed({"type": "model.result", "actor": "worker"})  # turn done...
        # ...now a tool.call starts a long jail command (no result yet).
        view.feed({"type": "tool.call", "name": "run_verify_command", "args_preview": {}})
        _wait_until(lambda: "working…" in out.getvalue())
        assert "working…" in out.getvalue()  # spins through the command, not frozen
    finally:
        view.close()


def test_the_working_line_counts_down_to_the_next_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The line read `working… Ns` while no call ran, for up to 30 s between two attempts."""
    now = 1000.0
    clock = types.SimpleNamespace(monotonic=lambda: now, time=lambda: now)
    monkeypatch.setattr(console_render, "time", clock)
    out = _CountingTTY()
    view = console_render.ConsoleView(out, color=False)  # pyrefly: ignore[bad-argument-type]
    retry = {"type": "provider.retry", "attempt": 1, "error": "after 0 s: refused", "ts": 1000}

    def reads(at: float, line: str) -> None:
        """Wait until the line drawn at a time, without its spinner, is this one."""
        nonlocal now
        with view._lock:
            now = at
            del out.chunks[:]
        _wait_until(lambda: out.getvalue().rpartition("\x1b[2K")[2][2:] == line)

    try:
        view.feed({"type": "model.call", "actor": "worker", "model": "m", "ts": 990})
        view.feed({**retry, "delay_s": 30.0})
        # A child's row is no attempt: the wait goes on.
        view.feed({"type": "parallel.child_activity", "activity": "x", "child": "k", "ts": 1000})
        reads(1002.5, "retrying in 28s")
        reads(1029.5, "retrying in 1s  (Ctrl-C to steer or stop)")
        reads(1030.0, "working… 30s  (Ctrl-C to steer or stop)")
        reads(1031.0, "working… 31s  (Ctrl-C to steer or stop)")
        view.feed({**retry, "attempt": 2, "ts": 1031, "delay_s": 30.0})
        reads(1040.0, "retrying in 21s")
        view.feed({"type": "provider.request", "actor": "worker", "ts": 1040})
        reads(1043.0, "working… 3s")
        view.feed({**retry, "attempt": 3, "ts": 1043})  # a journal that holds no delay
        reads(1045.0, "working… 2s")
        view.feed({**retry, "attempt": 4, "ts": 1045, "delay_s": 30.0})
        reads(1050.0, "retrying in 25s")
        view.feed({"type": "session.stop", "reason": "steer_abort"})  # a fresh ts sends a notice
        with view._lock:
            now = 1055.0
            del out.chunks[:]
            before = out.flushes
        _wait_until(lambda: out.flushes > before + 1)
        assert not out.getvalue()  # a stopped run draws no line
    finally:
        view.close()


def test_cli_heartbeat_silent_on_a_non_tty() -> None:
    """No spinner thread or bytes when the sink is not a terminal."""
    buf = io.StringIO()
    view = console_render.ConsoleView(buf, color=False)
    view.feed({"type": "model.call", "actor": "worker", "model": "m"})
    assert view._heartbeat is None
    assert "working…" not in buf.getvalue()
    view.close()


def test_notice_clears_the_spinner_before_printing() -> None:
    """A harness notice clears the spinner line first and writes to the same stream."""
    out = _FakeTTY()
    view = console_render.ConsoleView(out, color=False)  # pyrefly: ignore[bad-argument-type]
    try:
        view.feed({"type": "model.call", "actor": "worker", "model": "m"})
        _wait_until(lambda: "working…" in out.getvalue())
        assert "working…" in out.getvalue()
        view.notice("[agent6]   auto-commit: abc123")
        v = out.getvalue()
        assert "auto-commit: abc123" in v
        assert "\x1b[2K" in v  # the spinner line was erased before the notice
    finally:
        view.close()


def test_pause_suspends_the_heartbeat_spinner() -> None:
    """console_view.pause() stops the spinner around a /dev/tty prompt and resumes after it."""
    out = _FakeTTY()
    view = console_render.ConsoleView(out, color=False)  # pyrefly: ignore[bad-argument-type]
    try:
        view.feed({"type": "tool.call", "name": "ask_user", "args_preview": {}})
        _wait_until(lambda: "working…" in out.getvalue())
        assert "working…" in out.getvalue()
        with view.pause():
            marker = len(out.chunks)  # after pause() cleared the spinner line
            time.sleep(0.1)  # the prompt owns the terminal for several ticks
            assert "working" not in "".join(out.chunks[marker:])  # no spinner redraws
        resume = len(out.chunks)
        _wait_until(lambda: "working" in "".join(out.chunks[resume:]))
        assert "working" in "".join(out.chunks[resume:])
    finally:
        view.close()


def test_replayed_history_does_not_reset_the_idle_timer() -> None:
    """Replayed history anchors the idle timer on each event's own ts, not its arrival time."""
    import time

    out = _FakeTTY()
    view = console_render.ConsoleView(out, color=False)  # pyrefly: ignore[bad-argument-type]
    try:
        wedged_at = time.time() - 2400
        view.feed({"type": "model.call", "actor": "worker", "model": "m", "ts": wedged_at - 1})
        view.feed({"type": "tool.call", "name": "run_command", "args_preview": {}, "ts": wedged_at})
        idle = time.monotonic() - view._last_output_at
        assert idle >= 2399, f"replay reset the idle timer to {idle:.1f}s"
        # A ts-less (live, foreign) event keeps the arrival behaviour.
        view.feed({"type": "tool.result", "name": "run_command", "ok": True, "summary": "ok"})
        idle = time.monotonic() - view._last_output_at
        assert idle < 5
    finally:
        view.close()


def test_streamed_model_text_cannot_reach_the_terminal_with_controls() -> None:
    """Streamed model text is scrubbed of control sequences before it reaches the terminal.

    A split sequence cannot reassemble: the opener's piece loses its tail, and the continuation
    prints as inert text.
    """
    out = _FakeTTY()
    view = console_render.ConsoleView(out, color=False)  # pyrefly: ignore[bad-argument-type]
    try:
        view.feed({"type": "model.call", "actor": "worker", "model": "m"})
        view.feed({"type": "model.text_delta", "text": "safe \x1b]52;c;cGF5"})
        view.feed({"type": "model.text_delta", "text": "bG9hZA==\x07 more"})
        got = out.getvalue()
        assert "\x1b]52" not in got and "\x07" not in got
        assert "safe" in got and "more" in got
    finally:
        view.close()


def test_the_policy_line_is_read_when_the_task_prints() -> None:
    """The policy line is read when the task prints, after the gate is inferred and pinned."""
    buf = io.StringIO()
    facts = ["kimi · isolation full · run_commands ask · no verify gate"]
    view = console_render.ConsoleView(buf, color=False, policy=lambda: facts[0])
    facts[0] = "kimi · isolation full · run_commands ask · gate ./verify.sh (inferred)"
    view.feed({"type": "session.start", "user_task": "add mul"})
    view.close()
    assert "./verify.sh (inferred)" in buf.getvalue()
    assert "no verify gate" not in buf.getvalue()


def test_the_task_headline_is_the_first_line_clipped() -> None:
    """The headline is the first user-authored line, clipped, as every other surface shows it."""
    out = _render(
        [
            {
                "type": "session.start",
                "user_task": (
                    "Execute the prepared plan: validate inputs\n\n# Plan\n\n1. add\n2. test"
                ),
            },
        ]
    )
    assert "Execute the prepared plan: validate inputs" in out
    assert "# Plan" not in out and "1. add" not in out


def test_the_console_renders_the_shared_task_headline_once() -> None:
    """The console renders the fold's opening item once, and an ask's end line as a run's."""
    out = _render(
        [
            {"type": "session.start", "ts": 100, "mode": "ask", "user_task": "why?"},
            {"type": "tool.call", "name": "read_file", "args_preview": {"path": "a"}},
            {"type": "tool.result", "name": "read_file", "ok": True, "summary": "1 byte"},
            {"type": "budget.update", "usd_total": 0.11},
            {"type": "session.stop", "ts": 511, "reason": "answered", "verification": "unverified"},
        ]
    )
    assert "0pt + $0.11 · 411s · 1 tool call · 0 commits" in out
    assert out.count("why?") == 1
    # The headline sits at the margin; everything the run did is indented under it.
    assert [ln for ln in out.splitlines() if "why?" in ln] == ["● why?"]


def test_the_cli_prints_a_tool_once_when_it_settles() -> None:
    """The CLI prints a tool once when it settles, head and result together."""
    out = _render(
        [
            {"type": "tool.call", "name": "read_file", "args_preview": {"path": "a.py"}},
            {"type": "tool.result", "name": "read_file", "ok": True, "summary": "12 bytes"},
        ]
    )
    assert out.count("→ read_file") == 1
    assert "running" not in out


def test_a_provider_retry_says_so_instead_of_resetting_the_clock() -> None:
    """A provider retry says so instead of restarting the 'working… Ns' counter unexplained."""
    out = _render(
        [
            {
                "type": "provider.retry",
                "attempt": 2,
                "error": "HTTP error calling https://api.example/v1: connection refused",
            }
        ]
    )
    assert "provider error, retrying (attempt 2 failed)" in out
    assert "connection refused" in out


def test_a_streamed_answer_is_not_repeated_on_the_answered_line() -> None:
    """On a terminal `ask` printed its answer three times: streamed, in `● answered`, on stdout."""
    out = _render(
        [
            {"type": "session.start", "user_task": "name the class", "mode": "ask"},
            {"type": "model.call", "actor": "worker"},
            {"type": "model.text_delta", "actor": "worker", "text": "CoreTest"},
            {"type": "model.result", "actor": "worker", "text": "CoreTest"},
            {
                "type": "session.stop",
                "verification": "passed",
                "reason": "answered",
                "summary": "CoreTest",
            },
        ]
    )
    assert out.count("CoreTest") == 1 and "answered" in out
    # Unstreamed (no terminal), the worker's result line carries the answer, and only it.
    out = _render(
        [
            {"type": "session.start", "user_task": "name the class", "mode": "ask"},
            {"type": "model.call", "actor": "worker"},
            {"type": "model.result", "actor": "worker", "text": "CoreTest"},
            {
                "type": "session.stop",
                "verification": "passed",
                "reason": "answered",
                "summary": "CoreTest",
            },
        ]
    )
    assert out.count("CoreTest") == 1


def test_terminal_questions_in_a_replayed_console_show_invisible_characters() -> None:
    """Both the queued question and its tool preview echoed a raw bidi override."""
    questions = [{"question": "A\u202eB?", "options": ["p\u200bg"]}]
    out = _render(
        [
            {"type": "tool.call", "name": "ask_user", "args": {"questions": questions}},
            {"type": "question.prompt", "id": "q1", "questions": questions, "wait": False},
            {"type": "tool.result", "name": "ask_user", "ok": True},
            {"type": "question.answer", "id": "q1", "source": "late", "answers": ["p\u200bg"]},
        ]
    )
    assert r"A\u202eB? (options: p\u200bg)" in out
    assert "\u202e" not in out and "\u200b" not in out and r"\\u" not in out


def test_a_queued_question_prints_its_text_and_how_to_answer() -> None:
    """A question the model queued is announced on the console with the ways to answer it."""
    buf = io.StringIO()
    view = console_render.ConsoleView(buf, color=False, session_id="brave-oak-AAAAAA")
    view.feed({"type": "session.start", "user_task": "t"})
    view.feed(
        {
            "type": "question.prompt",
            "id": "question-2",
            "questions": [{"question": "Which DB?", "options": ["pg", "sqlite"]}],
            "wait": False,
        }
    )
    out = buf.getvalue()
    assert "question-2 queued" in out and "Which DB? (options: pg, sqlite)" in out
    assert "agent6 answer --question question-2 brave-oak-AAAAAA TEXT" in out and "/answer" in out
    buf.truncate(0)
    view.feed({"type": "question.prompt", "id": "question-3", "questions": [{"question": "a?"}]})
    assert "queued" not in buf.getvalue()
