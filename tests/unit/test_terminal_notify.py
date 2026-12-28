# SPDX-License-Identifier: Apache-2.0
"""Only the foreground command reports the terminal, through the operator's one hook."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import pathlib
import sys
import time
from collections.abc import Callable

import pytest

from agent6 import paths
from agent6.app import notify_hook
from agent6.app.session import prepare
from agent6.config import layer
from agent6.sessions import event_log, journal, journal_model, journal_operator, layout
from agent6.tools import schema
from agent6.ui import notify
from agent6.ui.cli import entry, interact, menu_input, plan_watch, run, session_prompt, steer_tty
from tests import launch_env
from tests.unit import test_ask_followup, test_interactive_repl, test_watch_frontend


def hook(tmp_path: pathlib.Path, *, enabled: bool = True, hold: bool = False) -> pathlib.Path:
    """Write a hook that treats every invocation as a notification, like a desktop hook."""
    path = tmp_path / "hook.toml"
    script = (
        'printf "%s|%s|%s|%s|%s\\n" "$AGENT6_NOTIFY_EVENT" "$AGENT6_SESSION_ID" '
        '"$AGENT6_SESSION_DIR" "$AGENT6_NOTIFY_LEVEL" "$AGENT6_NOTIFY_MESSAGE" >> "$1"'
    )
    if hold:
        script += "; while [ ! -f go ]; do sleep 0.01; done"
    argv = ["sh", "-c", script, "record", str(tmp_path / "calls")]
    path.write_text(
        f"[notify]\non_event = {json.dumps(argv)}\n"
        + ("terminal_events = true\n" if enabled else "")
    )
    return path


def calls(tmp_path: pathlib.Path, count: int = 0) -> list[str]:
    """Read complete calls, waiting for a particular transition before driving the next."""
    path = tmp_path / "calls"
    until = time.monotonic() + 5
    while True:
        rows = path.read_text().splitlines() if path.exists() else []
        if len(rows) >= count or time.monotonic() >= until:
            return rows
        time.sleep(0.01)


def row(event: str, directory: pathlib.Path | None = None) -> str:
    """The recording of a state event has neither a prompt nor a reason."""
    return f"terminal.{event}|{directory.name if directory else ''}|{directory or ''}|info|"


def foreground(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the command the foreground process group, even under test capture."""
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdin, "fileno", lambda: 0)

    def group(_fd: int) -> int:
        return os.getpgrp()

    monkeypatch.setattr(os, "tcgetpgrp", group)


def command(
    monkeypatch: pytest.MonkeyPatch,
    cfg: pathlib.Path,
    body: Callable[[argparse.Namespace], int],
    *flags: str,
) -> int:
    """Drive a foreground handler through the real lifetime and config layer."""
    foreground(monkeypatch)
    monkeypatch.chdir(cfg.parent)
    monkeypatch.setitem(entry._DISPATCH, "run", body)
    return entry.main(["--config", str(cfg), "run", *flags, "task"])


def _turn(number: int) -> journal_model.BudgetTurn:
    return journal_model.BudgetTurn(
        turn=number, input_tokens=5, output_tokens=0, cache_read_tokens=0, cost_usd=0
    )


def _start() -> journal.SessionStart:
    return journal.SessionStart(
        session_id="work", execution_id="one", mode="run", user_task="secret task"
    )


def test_console_reports_only_changes_and_releases_after_the_last_instruction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn is working before a response, and only the last blocking answer clears a wait."""
    directory = tmp_path / "work"
    directory.mkdir()
    expected: list[str] = []

    def expect(event: str) -> None:
        expected.append(row(event, directory))
        assert calls(tmp_path, len(expected)) == expected

    def drive(args: argparse.Namespace) -> int:
        front = run.session_frontend(args.config)
        sink = event_log.EventSink(directory / layout.LOGS_NAME)
        front.attach_console_view(sink, "run")
        try:
            sink.emit(_start())
            expect("working")
            sink.emit(_turn(1))
            sink.emit(
                journal_operator.ApprovalPrompt(id="a", prompt="allow cmd?", answers=("yes", "no"))
            )
            expect("blocked")
            sink.emit(journal_operator.ApprovalAnswer(id="a", approved=True, source="stdin"))
            expect("working")
            sink.emit(_turn(2))
            for qid, wait in (("queued", False), ("one", True), ("two", True)):
                sink.emit(
                    journal_operator.QuestionPrompt(
                        id=qid, questions=[{"question": "text?"}], wait=wait
                    )
                )
            expect("blocked")
            for qid in ("one", "queued", "two"):
                sink.emit(
                    journal_operator.QuestionAnswer(
                        id=qid, answers=["secret answer"], source="stdin", unseen=False
                    )
                )
            expect("working")
            sink.emit(journal.LoopParked(turn=2, reason="waiting"))
            expect("idle")
            sink.emit(journal.LoopParkedResumed(turn=2))
            expect("working")
            sink.emit(journal.SessionStop(execution_id="one", reason="finish_session", last_turn=2))
            lines = iter(["another instruction", "/exit"])

            def answer(_prompt: str) -> str:
                expect("idle")
                return next(lines)

            def resume(*_args: object, **_kwargs: object) -> int:
                sink.emit(
                    journal.SessionResume(
                        session_id="work",
                        user_task="task",
                        steer="more",
                        mode="run",
                        turn=2,
                        messages=3,
                        execution_id="two",
                    )
                )
                expect("working")
                sink.emit(_turn(3))
                return 0

            monkeypatch.setattr(session_prompt.resume, "_cmd_resume", resume)
            monkeypatch.setattr(session_prompt, "follow_up_on_offer", pathlib.Path.is_dir)
            return session_prompt.end_of_session_prompt(
                rc=0, session_id="work", session_dir=directory, ask=answer
            )
        finally:
            front.close_console_view()

    assert command(monkeypatch, hook(tmp_path), drive) == 0
    assert calls(tmp_path) == [*expected, row("exit", directory)]


@pytest.mark.parametrize("prompt", ["commit", "pause"])
def test_in_run_prompts_report_idle_until_the_run_continues(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, prompt: str
) -> None:
    """Neither the commit prompt nor the pause menu waits for a new turn to report work."""
    record = layout.SessionLayout(paths.state_dir(tmp_path), "work")
    record.session_dir.mkdir(parents=True)
    expected = [row(event, record.session_dir) for event in ("working", "idle", "working", "exit")]

    def answer(*_args: object, **_kwargs: object) -> str:
        assert calls(tmp_path, 2) == expected[:2]
        return ""

    def drive(args: argparse.Namespace) -> int:
        front = run.session_frontend(args.config)
        sink = event_log.EventSink(record.logs_path)
        front.attach_console_view(sink, "run")
        try:
            sink.emit(_start())
            assert calls(tmp_path, 1) == expected[:1]
            if prompt == "commit":
                monkeypatch.setattr("builtins.input", answer)
                commit = front.build_repl_hook(
                    tmp_path, test_interactive_repl._budget(), "work", None
                )
                assert commit(1, "abc") == "continue"
            else:
                monkeypatch.setattr(menu_input, "menu_capable", lambda: True)
                monkeypatch.setattr(menu_input, "read_line", answer)
                state = steer_tty.install_steer_sigint(sink, record.session_dir)
                try:
                    assert state.prompt() == ""
                finally:
                    state.restore()
            assert calls(tmp_path, 3) == expected[:3]
        finally:
            front.close_console_view()
        return 0

    assert command(monkeypatch, hook(tmp_path), drive, "-i") == 0
    assert calls(tmp_path) == expected


def test_a_preflight_question_before_the_console_view_can_block(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first question can predate the console subscriber and the first turn."""
    record = layout.SessionLayout(tmp_path, "work")
    record.session_dir.mkdir(parents=True)

    def answer(*_args: object, **_kwargs: object) -> tuple[str]:
        assert calls(tmp_path, 1) == [row("blocked", record.session_dir)]
        return ("yes",)

    def drive(args: argparse.Namespace) -> int:
        front = run.session_frontend(args.config)
        channels = prepare.operator_channels(record, front)
        channels.prompts.ask((schema.UserQuestion(question="continue?"),))
        assert calls(tmp_path, 2)[-1] == row("working", record.session_dir)
        front.attach_console_view(channels.events, "run")
        try:
            channels.events.emit(_start())
        finally:
            front.close_console_view()
        return 0

    monkeypatch.setattr(interact.portable, "has_controlling_tty", lambda: True)
    monkeypatch.setattr(interact, "default_stdin_questioner", answer)
    assert command(monkeypatch, hook(tmp_path), drive) == 0
    assert calls(tmp_path) == [
        row(event, record.session_dir) for event in ("blocked", "working", "exit")
    ]


@pytest.mark.parametrize("enabled", [False, True])
def test_a_hook_receives_new_calls_only_on_opt_in(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    """The queued question stays an ordinary wait notification, never a terminal block."""
    cfg = hook(tmp_path, enabled=enabled)
    settings = layer.load_effective(tmp_path, (cfg,)).config.notify

    def drive(_args: argparse.Namespace) -> int:
        notify_hook.attention(
            settings, session_id=tmp_path.name, session_dir=tmp_path, launch=None, note=pytest.fail
        )(
            {
                "type": "question.prompt",
                "id": "q",
                "wait": False,
                "questions": [{"question": "port?"}],
            }
        )
        notify_hook.session_end(
            settings,
            session_id=tmp_path.name,
            session_dir=tmp_path,
            ok=True,
            reason="done",
            verification="passed",
            note=pytest.fail,
        )
        notify.idle(tmp_path)
        return 0

    assert command(monkeypatch, cfg, drive) == 0
    expected = [
        f"session.waiting|{tmp_path.name}|{tmp_path}|info|queued question: port?",
        f"session.stop|{tmp_path.name}|{tmp_path}|ok|done",
    ]
    if enabled:
        expected.extend([row("idle", tmp_path), row("exit", tmp_path)])
    assert calls(tmp_path) == expected


@pytest.mark.parametrize("terminal", [False, True])
def test_attach_takes_over_at_the_live_prompt_and_skips_replay(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, terminal: bool
) -> None:
    """Only the interactive front-end reports, once for the whole prefix."""
    log = tmp_path / layout.LOGS_NAME
    test_watch_frontend._write_log(
        log,
        [
            {"type": "session.start"},
            {"type": "question.prompt", "id": "answered"},
            {"type": "question.answer", "id": "answered"},
            {"type": "session.stop"},
            {"type": "approval.prompt", "id": "current", "prompt": "allow?"},
        ],
    )

    def drive(_args: argparse.Namespace) -> int:
        front = plan_watch._CliFrontEnd(tmp_path, test_watch_frontend._view(), terminal=terminal)
        front.open_prompts_at_attach(log)
        test_watch_frontend._follow(front, log)
        if terminal:
            assert calls(tmp_path, 1) == [row("blocked", tmp_path)]
        front.react({"type": "approval.answer", "id": "current"})
        return 0

    assert command(monkeypatch, hook(tmp_path), drive) == 0
    expected = (
        [row(event, tmp_path) for event in ("blocked", "working", "exit")] if terminal else []
    )
    assert calls(tmp_path) == expected


@pytest.mark.parametrize("marker", ["AGENT6_CHILD", "AGENT6_STREAM_TO_LOG"])
def test_a_worker_cannot_claim_or_release_a_terminal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, marker: str
) -> None:
    """Even inheriting the terminal and config does not give its worker the pane."""
    monkeypatch.setenv(marker, "1")

    def drive(_args: argparse.Namespace) -> int:
        notify.idle(tmp_path)
        return 0

    assert command(monkeypatch, hook(tmp_path), drive) == 0
    assert not calls(tmp_path)


def test_a_background_job_cannot_claim_or_release_a_terminal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job can inherit a TTY while another process group owns it."""

    def other_group(_fd: int) -> int:
        return os.getpgrp() + 1

    foreground(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, "tcgetpgrp", other_group)
    with notify.foreground((hook(tmp_path),)):
        notify.idle(tmp_path)
    assert not calls(tmp_path)


def test_an_interrupted_command_drains_only_the_latest_state_before_exit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stuck hook neither stalls the UI nor lets a pending update overtake release."""
    cfg = hook(tmp_path, hold=True)
    release = tmp_path / "go"

    def drive(_args: argparse.Namespace) -> int:
        notify.idle(tmp_path / "first")
        assert calls(tmp_path, 1) == [row("idle", tmp_path / "first")]
        notify.idle(tmp_path / "skipped")
        notify.idle(tmp_path / "last")
        release.touch()
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        command(monkeypatch, cfg, drive)
    assert calls(tmp_path) == [
        row("idle", tmp_path / "first"),
        row("idle", tmp_path / "last"),
        row("exit", tmp_path / "last"),
    ]


@pytest.mark.parametrize(
    "argv,why",
    [
        (["/no/such/hook"], "failed"),
        (["sh", "-c", "echo bad; exit 3"], "exited 3"),
        (["sleep", "5"], "timed out"),
    ],
)
def test_terminal_hook_failures_change_neither_stdout_nor_the_result(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    argv: list[str],
    why: str,
) -> None:
    """Only stderr reports failures, including a timeout during release."""
    cfg = tmp_path / "hook.toml"
    cfg.write_text(
        f"[notify]\non_event = {json.dumps(argv)}\nterminal_events = true\ntimeout_s = 0.25\n"
    )

    def drive(_args: argparse.Namespace) -> int:
        notify.idle()
        return 7

    assert command(monkeypatch, cfg, drive) == 7
    captured = capfd.readouterr()
    assert captured.out == ""
    assert captured.err.count("notify.on_event") == 2 and captured.err.count(why) == 2


def test_a_timed_out_terminal_script_leaves_no_pending_call(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Killing only the script would let the last program it ran report after release."""
    lock = tmp_path / "held"
    stop = tmp_path / "stop"
    script = tmp_path / "hook"
    script.write_text(
        'if [ "$AGENT6_NOTIFY_EVENT" = terminal.exit ]; then exit 0; fi\n'
        '"$1" -c \'import fcntl,pathlib,time\n'
        'f=open("held", "w")\n'
        "fcntl.flock(f,fcntl.LOCK_EX)\n"
        'while not pathlib.Path("stop").exists(): time.sleep(0.01)\n'
        "'\nexit 0\n"
    )
    argv = ["sh", str(script), sys.executable]
    cfg = tmp_path / "timeout.toml"
    cfg.write_text(
        f"[notify]\non_event = {json.dumps(argv)}\nterminal_events = true\ntimeout_s = 1\n"
    )

    def drive(_args: argparse.Namespace) -> int:
        notify.idle(tmp_path)
        return 0

    try:
        assert command(monkeypatch, cfg, drive) == 0
        with lock.open() as fh:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        stop.touch()


@pytest.mark.needs_pty
@pytest.mark.filterwarnings(
    "ignore:This process.*is multi-threaded, use of fork:DeprecationWarning"
)
def test_one_ask_terminal_spans_the_follow_up_and_reset(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A follow-up reuses the session and a reset clears it without releasing the terminal."""
    with launch_env.scripted_provider(["first", "more", "second"]) as (url, _requests):
        asks = test_ask_followup._prepare(tmp_path, monkeypatch, url)
        terminal = test_ask_followup._Terminal(
            "--config", str(hook(tmp_path)), "ask", "-i", "--session-id", "first"
        )
        for count, message in [
            (1, "question"),
            (3, "follow up"),
            (5, "/reset"),
            (6, "new question"),
            (8, "/exit"),
        ]:
            calls(tmp_path, count)
            terminal.answer(message)
        assert terminal.close() == 0, terminal.text()
    first = asks / "first"
    (other,) = [d for d in asks.iterdir() if d != first]
    assert calls(tmp_path) == [
        row("idle"),
        row("working", first),
        row("idle", first),
        row("working", first),
        row("idle", first),
        row("idle"),
        row("working", other),
        row("idle", other),
        row("exit", other),
    ]
