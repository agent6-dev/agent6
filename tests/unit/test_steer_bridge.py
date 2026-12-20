# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Steering a run that has no controlling terminal (detached spawn).

Regression: make_steer_state used to return a null steer without /dev/tty, so
a run spawned from the TUI hub or the web UI never polled steer.request and
every front-end steer was silently dropped.
"""

from __future__ import annotations

import builtins
import pathlib
import types
from unittest import mock

import pytest

from agent6 import portable
from agent6.harness import operator_bridge, provider_call, run_chain
from agent6.sessions import event_log
from agent6.sessions import ipc as sessions_ipc
from agent6.ui import steer as ui_steer
from agent6.ui.cli import steer_tty


def test_prompt_consumes_bridged_answer(tmp_path: pathlib.Path) -> None:
    steer = ui_steer.file_bridge_steer(tmp_path)
    assert steer.requested() is False
    sessions_ipc.write_steer_answer(tmp_path, "focus on the tests")
    sessions_ipc.request_steer(tmp_path)
    assert steer.requested() is True
    # The ruled default: a plain steer waits for the turn boundary (aborting
    # the in-flight call wastes the streamed tokens); only the `now` urgency
    # (`steer --now`) interrupts.
    assert steer.interrupt() is False
    assert steer.prompt() == "focus on the tests"
    steer.clear()
    assert steer.requested() is False

    sessions_ipc.write_steer_answer(tmp_path, "wrap up")
    sessions_ipc.request_steer(tmp_path, now=True)
    assert steer.requested() is True
    assert steer.interrupt() is True
    assert steer.prompt() == "wrap up"
    steer.clear()


def test_prompt_without_answer_clears_request(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A dead/abandoned front-end yields None; the request marker must go with
    # it or the next loop boundary re-triggers another blocking read forever.
    def no_answer(session_dir: pathlib.Path) -> str | None:
        return None

    monkeypatch.setattr("agent6.sessions.ipc.read_steer_answer", no_answer)
    sessions_ipc.request_steer(tmp_path)
    steer = ui_steer.file_bridge_steer(tmp_path)
    assert steer.prompt() is None
    assert sessions_ipc.steer_request_pending(tmp_path) is False


def test_make_steer_state_without_tty_uses_bridge(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_open = builtins.open

    def fake_open(file: object, *args: object, **kwargs: object):
        if file == "/dev/tty":
            raise OSError("no controlling terminal")
        return real_open(file, *args, **kwargs)  # pyrefly: ignore[no-matching-overload]

    monkeypatch.setattr("builtins.open", fake_open)
    events = event_log.EventSink(tmp_path / "logs.jsonl")
    steer = steer_tty.make_steer_state(events, tmp_path)
    # Without /dev/tty, a pending request still reads as requested.
    sessions_ipc.request_steer(tmp_path)
    assert steer.requested() is True


def test_steer_answer_is_abort_peeks_without_consuming(tmp_path: pathlib.Path) -> None:
    """The non-blocking stop peek is True only for abort or stop and never consumes the answer."""
    assert not sessions_ipc.steer_answer_is_abort(tmp_path)  # no answer file yet
    sessions_ipc.write_steer_answer(tmp_path, "focus on the parser")
    assert not sessions_ipc.steer_answer_is_abort(tmp_path)  # a steering instruction is not a stop
    sessions_ipc.write_steer_answer(tmp_path, "stop")
    # Even "stop" is a steer instruction, not a stop -- the Stop button writes
    # "abort", and the between-turn boundary stops only on "abort". Consistency.
    assert not sessions_ipc.steer_answer_is_abort(tmp_path)
    sessions_ipc.write_steer_answer(tmp_path, "  ABORT  ")
    assert sessions_ipc.steer_answer_is_abort(
        tmp_path
    )  # exactly the Stop contract, case/space-insensitive
    assert (tmp_path / "steer.answer").exists()  # peek did not consume it
    # A non-UTF-8 answer must read as "no abort", never raise -- a raising peek
    # would kill the streaming watchdog thread (and its idle-hang detection).
    (tmp_path / "steer.answer").write_bytes(b"\xff\xfe not utf8")
    assert not sessions_ipc.steer_answer_is_abort(tmp_path)


def _silent_banner(text: str) -> None:
    """tty_message stand-in: keep test output off the developer's terminal."""


def test_sigint_escalates_boundary_interrupt_stop(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C's stages: pause at the next boundary, interrupt the in-flight call, stop."""
    import signal

    monkeypatch.setattr("agent6.ui.cli.steer_tty.tty_message", _silent_banner)
    events = event_log.EventSink(tmp_path / "logs.jsonl")
    steer = steer_tty.install_steer_sigint(events, tmp_path)
    try:
        assert steer.requested() is False
        signal.raise_signal(signal.SIGINT)  # 1st: graceful pause
        assert steer.requested() is True
        assert steer.interrupt() is False
        signal.raise_signal(signal.SIGINT)  # 2nd: abort the in-flight call
        assert steer.interrupt() is True
        with pytest.raises(KeyboardInterrupt):  # 3rd: stop the run
            signal.raise_signal(signal.SIGINT)
        steer.clear()
        assert steer.requested() is False
        assert steer.interrupt() is False
    finally:
        steer.restore()


def test_sigint_at_the_pause_prompt_stops(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At the pause prompt a Ctrl-C stops the run outright, whatever the stage.

    The banner promised it, and there is nothing in flight to interrupt.
    """
    import signal

    monkeypatch.setattr("agent6.ui.cli.steer_tty.tty_message", _silent_banner)
    monkeypatch.setattr("agent6.ui.cli.menu_input.menu_capable", lambda: False)

    def prompt_hit_by_ctrl_c(text: str, **_kw: object) -> str | None:
        signal.raise_signal(signal.SIGINT)
        return ""

    monkeypatch.setattr("agent6.ui.cli.steer_tty.tty_prompt", prompt_hit_by_ctrl_c)
    events = event_log.EventSink(tmp_path / "logs.jsonl")
    steer = steer_tty.install_steer_sigint(events, tmp_path)
    try:
        signal.raise_signal(signal.SIGINT)  # stage 1: the boundary pause
        with pytest.raises(KeyboardInterrupt):
            steer.prompt()
    finally:
        steer.restore()


def test_a_seeded_steer_is_the_answer_on_the_terminal_too(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The terminal steer path consumes an answer seeded before the loop's first boundary.

    `resume --steer` and the end-of-session follow-up seed it; the path consumed only a live
    front-end's answer and asked again for the text the operator had just typed.
    """
    monkeypatch.setattr("agent6.ui.cli.menu_input.menu_capable", lambda: True)

    def no_menu(session_dir: pathlib.Path, **_kw: object) -> str | None:
        pytest.fail("the menu opened over a seeded steer")

    monkeypatch.setattr("agent6.ui.cli.steer_menu.pause_menu", no_menu)
    events = event_log.EventSink(tmp_path / "logs.jsonl")
    sessions_ipc.submit_steer(tmp_path, "also add a test that mul(2, 0) == 0")
    steer = steer_tty.install_steer_sigint(events, tmp_path)
    try:
        assert steer.requested()
        assert steer.prompt() == "also add a test that mul(2, 0) == 0"
        steer.clear()
    finally:
        steer.restore()
    assert not (tmp_path / "steer.answer").exists()


def test_prompt_pauses_the_console_spinner(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pause menu runs inside ConsoleView.pause(), out of the spinner's line-erase."""
    import contextlib
    from collections.abc import Generator
    from typing import cast

    from agent6.ui.cli import console_render

    calls: list[str] = []

    class FakeView:
        @contextlib.contextmanager
        def pause(self) -> Generator[None]:
            calls.append("pause")
            yield
            calls.append("resume")

    monkeypatch.setattr("agent6.ui.cli.menu_input.menu_capable", lambda: True)

    def fake_menu(session_dir: pathlib.Path, **_kw: object) -> str | None:
        calls.append("prompt")
        return "steer text"

    monkeypatch.setattr("agent6.ui.cli.steer_menu.pause_menu", fake_menu)
    events = event_log.EventSink(tmp_path / "logs.jsonl")
    steer = steer_tty.install_steer_sigint(
        events, tmp_path, cast(console_render.ConsoleView, FakeView())
    )
    try:
        assert steer.prompt() == "steer text"
    finally:
        steer.restore()
    assert calls == ["pause", "prompt", "resume"]


def test_reset_stage_disarms_without_touching_the_markers(tmp_path: pathlib.Path) -> None:
    """reset_stage zeroes only the SIGINT stage; the steer marker files stay.

    A stage armed in one execution leaked into the next (a phantom pause menu, stage 2
    aborting the first call); resume --steer seeds the next execution through the markers.
    """
    import signal

    events = mock.MagicMock()
    steer = steer_tty.install_steer_sigint(events, tmp_path)
    try:
        handler = signal.getsignal(signal.SIGINT)
        assert callable(handler)
        handler(signal.SIGINT, None)  # 1st Ctrl-C arms stage 1
        assert steer.requested()
        steer.reset_stage()
        assert not steer.requested()  # the armed stage is gone
        # A front-end marker steer is the OTHER requested() source and must
        # survive an execution boundary (a web steer typed near execution end reaches the
        # next execution); reset_stage leaves both files alone.
        sessions_ipc.write_steer_answer(tmp_path, "carry on")
        sessions_ipc.request_steer(tmp_path)
        steer.reset_stage()
        assert (tmp_path / "steer.answer").exists()
        assert sessions_ipc.steer_request_pending(tmp_path)
        assert steer.requested()  # marker-driven, by design
    finally:
        steer.restore()


def test_workflow_run_resets_the_steer_stage_at_execution_entry() -> None:
    """Each run() starts with no armed Ctrl-C, reset at its very top.

    The ask REPL re-enters run() per follow-up under one installed handler.
    """
    import contextlib

    from agent6.harness import loop

    resets: list[bool] = []

    def spy() -> None:
        resets.append(True)

    wf = loop.Harness(
        chain=run_chain.RunChain(pathlib.Path("/tmp")),
        config=mock.MagicMock(),
        provider=mock.MagicMock(),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        mode="ask",
        bridge=operator_bridge.OperatorBridge(steer_reset=spy),
    )
    for expected in (1, 2):
        with contextlib.suppress(Exception):  # mocks explode later in the execution
            wf.run("q")
        assert len(resets) == expected


def test_the_turn_boundary_settles_background_commands(tmp_path: pathlib.Path) -> None:
    """The between-turn boundary observes background commands once per turn.

    An ending reaches disk when someone observes it; a model that never asked again left
    `/shells`, which reads off disk, reporting maybe-running for the rest of the run.
    """
    from agent6.harness import loop
    from agent6.providers import provider_types

    repo = tmp_path / "repo"
    repo.mkdir()
    provider = mock.MagicMock()
    provider.call.return_value = provider_types.ProviderResponse(
        text="done",
        tool_uses=(),
        stop_reason="end_turn",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": [{"type": "text", "text": "done"}]},
    )
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    wf = loop.Harness(
        chain=run_chain.RunChain(repo),
        config=mock.MagicMock(
            budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
            harness=mock.MagicMock(
                standing_patience=-1,
                went_quiet_max_nudges=4,
                loop_guard_kill_threshold=10,
                stagnation_notice_after_s=300.0,
                verify=mock.MagicMock(command=(), when="never", at_start=True, retries=2),
                prompt=mock.MagicMock(system_prompt_file=""),
            ),
        ),
        provider=provider,
        dispatcher=dispatcher,
        logger=lambda _msg: None,
        call=provider_call.CallSettings(retry_count=0, retry_delay_s=0.0),
        max_turns=3,
    )
    wf.run("do something")
    assert dispatcher.settle_background.called, "no turn boundary observed the background commands"


def test_compact_request_carries_focus(tmp_path: pathlib.Path) -> None:
    """The compact marker body is the optional summary focus: "" is plain, None is no request."""
    assert sessions_ipc.read_compact_request(tmp_path) is None
    (tmp_path / "manifest.json").write_text("{}")
    sessions_ipc.request_compact(tmp_path)
    assert sessions_ipc.read_compact_request(tmp_path) == ""
    sessions_ipc.request_compact(tmp_path, focus="weigh the auth decisions")
    assert sessions_ipc.read_compact_request(tmp_path) == "weigh the auth decisions"
    sessions_ipc.clear_compact_request(tmp_path)
    assert sessions_ipc.read_compact_request(tmp_path) is None


def test_compact_request_reports_a_failed_write(tmp_path: pathlib.Path) -> None:
    """A marker that could not be written must read as a failure.

    The write was wrapped in suppress(OSError) while every front-end reported "compaction requested"
    unconditionally, so a read-only or full state dir looked like success and nothing ever
    compacted.
    """
    assert sessions_ipc.request_compact(tmp_path) is True
    # A session dir that is really a file: the publish cannot succeed.
    blocked = tmp_path / "not-a-dir"
    blocked.write_text("x", encoding="utf-8")
    assert sessions_ipc.request_compact(blocked) is False
    assert sessions_ipc.read_compact_request(blocked) is None


def test_an_urgent_steer_request_publishes_atomically(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loop must never consume an urgent marker before its `now` body lands."""
    from agent6.sessions import ipc

    calls: list[tuple[pathlib.Path, str]] = []
    real = portable.atomic_write

    def spy(path: pathlib.Path, data: str) -> None:
        calls.append((path, data))
        real(path, data)

    monkeypatch.setattr(portable, "atomic_write", spy)
    ipc.request_steer(tmp_path, now=True)

    assert (tmp_path / "steer.request", "now") in calls
    assert ipc.steer_interrupt_pending(tmp_path)


def test_compact_request_publishes_atomically(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """request_compact publishes via tmp+rename (portable.atomic_write).

    The run polls read_compact_request every boundary, so a plain write_text exposes an empty or
    partial focus the run then consumes, and clear_compact_request deletes the real one before it
    is ever read.
    """
    from agent6.sessions import ipc

    calls: list[tuple[pathlib.Path, str]] = []
    real = portable.atomic_write

    def spy(path: pathlib.Path, data: str) -> None:
        calls.append((path, data))
        real(path, data)

    monkeypatch.setattr(portable, "atomic_write", spy)
    (tmp_path / "manifest.json").write_text("{}")
    ipc.request_compact(tmp_path, focus="pin the auth decisions")
    assert (tmp_path / "compact.request", "pin the auth decisions") in calls
    assert ipc.read_compact_request(tmp_path) == "pin the auth decisions"


def test_the_fallback_pause_prompt_takes_a_steer_written_while_it_waits(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plain prompt reads the steer file while it waits, like the menu.

    A front-end's steer ends the prompt and is the answer, not a line the operator never typed.
    """
    monkeypatch.setattr("agent6.ui.cli.steer_tty.tty_message", _silent_banner)
    monkeypatch.setattr("agent6.ui.cli.menu_input.menu_capable", lambda: False)

    def prompt_superseded(text: str, **kw: object) -> str | None:
        until = kw.get("until")
        assert callable(until) and not until()
        sessions_ipc.submit_steer(tmp_path, "from the web")
        assert until()  # the prompt would now end
        return None

    monkeypatch.setattr("agent6.ui.cli.steer_tty.tty_prompt", prompt_superseded)
    events = event_log.EventSink(tmp_path / "logs.jsonl")
    steer = steer_tty.install_steer_sigint(events, tmp_path)
    try:
        import signal

        signal.raise_signal(signal.SIGINT)  # stage 1: the boundary pause
        assert steer.prompt() == "from the web"
        steer.clear()
    finally:
        steer.restore()


@pytest.mark.parametrize("terminal", [True, False])
def test_sigterm_stops_the_run_outright(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, terminal: bool
) -> None:
    """`timeout`, CI and `agent6 stop`'s kill send SIGTERM: the run stops as a third Ctrl-C does.

    The default action killed the process at exit 143 with no `session.stop`, so every listing
    read the run as stale; a run with no terminal, the unattended case, had no handler at all.
    """
    import signal

    from agent6.ui import steer as ui_steer

    monkeypatch.setattr("agent6.ui.cli.steer_tty.tty_message", _silent_banner)
    events = event_log.EventSink(tmp_path / "logs.jsonl")
    before = signal.getsignal(signal.SIGTERM)
    steer = (
        steer_tty.install_steer_sigint(events, tmp_path)
        if terminal
        else ui_steer.file_bridge_steer(tmp_path)
    )
    try:
        with pytest.raises(KeyboardInterrupt):
            signal.raise_signal(signal.SIGTERM)
    finally:
        steer.restore()
    assert signal.getsignal(signal.SIGTERM) == before
