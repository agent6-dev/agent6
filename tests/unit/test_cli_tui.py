# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The run_command approver bridge and the TUI auto-spawn gating.

The harness reads the `approvals/<id>.answer` files the TUI writes and spawns the dashboard.
"""

from __future__ import annotations

import io
import json
import os
import pathlib
import re
import threading
import time
from collections.abc import Callable
from typing import Any, override

import pytest

from agent6 import portable
from agent6.sessions import event_log, ipc, ipc_approvals, ipc_questions, process
from agent6.tools import operator_prompts, schema
from agent6.ui import keymap, steer
from agent6.ui.cli import interact, live, steer_tty
from agent6.viewmodel.session import state as session_state
from tests import view_env


def _events_of(log: pathlib.Path, type_: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in log.read_text(encoding="utf-8").splitlines():
        obj = json.loads(line)
        if obj.get("type") == type_:
            out.append(obj)
    return out


def _prompts(
    session_dir: pathlib.Path,
    events: event_log.EventSink,
    steer_cell: list[steer.SteerState | None] | None = None,
) -> operator_prompts.OperatorPrompts:
    """The gate over the CLI's own approver and questioner, the pairing a run wires.

    Journaling into events.
    """
    return operator_prompts.OperatorPrompts(
        approver=interact.build_approver(session_dir, None, steer_cell),
        questioner=interact.build_questioner(session_dir),
        journal=events.emit,
        session_dir=session_dir,
    )


def _live(_d: object) -> bool:
    return True


def _dead(_d: object) -> bool:
    return False


def _when_called(
    monkeypatch: pytest.MonkeyPatch, module: object, name: str, act: Callable[[], object]
) -> None:
    """Run `act` on a thread once `module.name` is next called; the call itself runs unchanged.

    An answer written before `OperatorPrompts.approve` clears its slot is deleted and the wait
    never ends, so an answering thread starts from the wait the test pins.

    Args:
        monkeypatch: The patcher.
        module: The module holding the function.
        name: The function's name.
        act: What the thread does.
    """
    entered = threading.Event()
    real = getattr(module, name)

    def observed(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        return real(*args, **kwargs)

    def go() -> None:
        entered.wait(timeout=10)
        act()

    monkeypatch.setattr(module, name, observed)
    threading.Thread(target=go, daemon=True).start()


def _allow(session_dir: pathlib.Path) -> None:
    """Allow the approval the journal holds open, as a front-end does."""
    prompt = session_state.open_approval(session_dir)
    assert prompt is not None
    ipc_approvals.write_answer(session_dir, prompt.id, "yes")


def _ans_yes(_d: object, _pid: object, **_k: object) -> str:
    return "yes"


def _ans_none(_d: object, _pid: object, **_k: object) -> str | None:
    return None


def _stdin_no(_p: object, _choices: object, **_k: object) -> str:
    return "no"


def _stdin_yes(_p: object, _choices: object, **_k: object) -> str:
    return "yes"


def _stdin_forbidden(_p: object, **_k: object) -> str:
    pytest.fail("stdin approver must not be used")


def _stdin_session(_p: object, _choices: object, **_k: object) -> str:
    return "session"


def test_approver_uses_tui_answer_when_live(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "logs.jsonl"
    events = event_log.EventSink(log)
    monkeypatch.setattr(process, "frontend_is_live", _live)
    monkeypatch.setattr(ipc_approvals, "read_answer", _ans_yes)
    monkeypatch.setattr(interact, "default_stdin_approver", _stdin_forbidden)
    approve = _prompts(tmp_path, events).approve
    assert approve("run `ls`?", scope=ipc_approvals.COMMAND_SCOPE).approved is True
    assert _events_of(log, "approval.prompt")
    ans = _events_of(log, "approval.answer")[0]
    assert ans["approved"] is True
    assert ans["source"] == "frontend"


def test_approver_does_not_consume_an_answer_written_before_the_prompt(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A premature approve pre-writes the next approval's answer; the gate clears the slot first.
    import functools

    log = tmp_path / "logs.jsonl"
    events = event_log.EventSink(log)
    monkeypatch.setattr(process, "frontend_is_live", _live)
    monkeypatch.setattr(
        ipc_approvals,
        "read_answer",
        functools.partial(ipc_approvals.read_answer, timeout_s=0.4, poll_s=0.05),
    )
    monkeypatch.setattr(portable, "has_controlling_tty", _tty)  # foreground stdin path
    monkeypatch.setattr(interact, "default_stdin_approver", _stdin_no)
    approve = _prompts(tmp_path, events).approve
    ahead = f"{approve('run `ls`?').id.removesuffix('1')}2"
    ipc_approvals.write_answer(tmp_path, ahead, "yes")  # the premature POST
    # The premature "yes" is cleared; read_answer times out and falls back to stdin, which denies.
    answer = approve("run `curl evil`?", scope=ipc_approvals.COMMAND_SCOPE)
    assert (answer.id, answer.approved, answer.source) == (ahead, False, "stdin")


def test_approver_consumes_an_answer_written_after_the_prompt(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The legitimate path: the front-end writes the answer once the run polls for it.
    import functools

    log = tmp_path / "logs.jsonl"
    events = event_log.EventSink(log)
    monkeypatch.setattr(process, "frontend_is_live", _live)
    monkeypatch.setattr(
        ipc_approvals,
        "read_answer",
        functools.partial(ipc_approvals.read_answer, timeout_s=3.0, poll_s=0.05),
    )
    monkeypatch.setattr(interact, "default_stdin_approver", _stdin_no)
    _when_called(
        monkeypatch,
        ipc_approvals,
        "read_answer",
        lambda: _allow(tmp_path),
    )
    approve = _prompts(tmp_path, events).approve
    assert approve("run `ls`?", scope=ipc_approvals.COMMAND_SCOPE).approved is True
    assert _events_of(log, "approval.answer")[0]["source"] == "frontend"


def _tty(_: object = None) -> bool:
    return True  # simulate a controlling terminal (foreground stdin path)


def test_approver_falls_back_to_stdin_without_tui(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "logs.jsonl"
    events = event_log.EventSink(log)
    monkeypatch.setattr(process, "frontend_is_live", _dead)
    monkeypatch.setattr(portable, "has_controlling_tty", _tty)  # foreground
    monkeypatch.setattr(interact, "default_stdin_approver", _stdin_no)
    approve = _prompts(tmp_path, events).approve
    assert approve("x", scope=ipc_approvals.COMMAND_SCOPE).approved is False
    assert _events_of(log, "approval.answer")[0]["source"] == "stdin"


def test_approver_headless_no_frontend_waits_not_denies(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No terminal, no away-mode, nothing attached: the run waits for a front-end, never denies.
    log = tmp_path / "logs.jsonl"
    events = event_log.EventSink(log)
    # The real frontend_is_live: nothing is attached at approve() time, so the wait path runs.
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: False)  # headless
    monkeypatch.setattr(interact, "default_stdin_approver", _stdin_forbidden)  # never stdin

    def attach_and_answer() -> None:
        process.register_frontend(tmp_path, os.getpid())
        _allow(tmp_path)

    _when_called(monkeypatch, ipc, "await_frontend_reply", attach_and_answer)
    approve = _prompts(tmp_path, events).approve
    assert approve("rm -rf build", scope=ipc_approvals.COMMAND_SCOPE).approved is True
    assert _events_of(log, "approval.answer")[0]["source"] == "await-frontend"


def test_approver_session_allows_every_later_command(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # "allow session" approves this command and every later one across the run.
    log = tmp_path / "logs.jsonl"
    events = event_log.EventSink(log)
    monkeypatch.setattr(process, "frontend_is_live", _dead)
    monkeypatch.setattr(portable, "has_controlling_tty", _tty)  # foreground
    monkeypatch.setattr(interact, "default_stdin_approver", _stdin_session)
    approve = _prompts(tmp_path, events).approve
    assert approve("first?", scope=ipc_approvals.COMMAND_SCOPE).approved is True
    # A second prompt never reaches the stdin approver: the session marker auto-passes.
    monkeypatch.setattr(interact, "default_stdin_approver", _stdin_forbidden)
    assert approve("second?", scope=ipc_approvals.COMMAND_SCOPE).approved is True
    assert _events_of(log, "approval.answer")[-1]["source"] == "session"


def test_approver_tui_timeout_falls_back_to_stdin(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "logs.jsonl"
    events = event_log.EventSink(log)
    monkeypatch.setattr(process, "frontend_is_live", _live)
    monkeypatch.setattr(ipc_approvals, "read_answer", _ans_none)  # TUI died / timed out
    monkeypatch.setattr(portable, "has_controlling_tty", _tty)  # foreground
    monkeypatch.setattr(interact, "default_stdin_approver", _stdin_yes)
    approve = _prompts(tmp_path, events).approve
    assert approve("x", scope=ipc_approvals.COMMAND_SCOPE).approved is True
    assert _events_of(log, "approval.answer")[0]["source"] == "stdin"


class _FakeStdout(io.StringIO):
    def __init__(self, *, tty: bool) -> None:
        super().__init__()
        self._tty = tty

    @override
    def isatty(self) -> bool:
        return self._tty


def _yes() -> bool:
    return True


def _no() -> bool:
    return False


def test_should_spawn_tui_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    def should(**kw: Any) -> bool:
        return live.should_spawn_tui(**kw)

    monkeypatch.setattr(live, "_tui_available", _yes)
    for stream in ("stdin", "stdout", "stderr"):
        monkeypatch.setattr(live.sys, stream, _FakeStdout(tty=True))
    # Headless by default: no --tui -> never spawn.
    assert should(tui=False, interactive=False, mode="run") is False
    # --tui on a TTY with textual + run mode -> spawn.
    assert should(tui=True, interactive=False, mode="run") is True
    # --tui asked for but can't honour -> warn and stay headless.
    assert should(tui=True, interactive=True, mode="run") is False
    # A planning run opens the same view; an ask stays text, its answer being the deliverable.
    assert should(tui=True, interactive=False, mode="plan") is True
    assert should(tui=True, interactive=False, mode="ask") is False
    # textual not installed.
    monkeypatch.setattr(live, "_tui_available", _no)
    assert should(tui=True, interactive=False, mode="run") is False
    # non-TTY (benches / CI / pipes): a dashboard nobody can see, or leave, never opens.
    monkeypatch.setattr(live, "_tui_available", _yes)
    for stream in ("stdin", "stdout", "stderr"):
        with monkeypatch.context() as redirected:
            redirected.setattr(live.sys, stream, _FakeStdout(tty=False))
            assert should(tui=True, interactive=False, mode="run") is False, stream


@pytest.mark.parametrize("terminal", [False, True])
def test_console_stream(monkeypatch: pytest.MonkeyPatch, terminal: bool) -> None:
    """A view shows each session, whatever stderr is, but one that another surface shows."""
    monkeypatch.setattr(live.sys, "stderr", _FakeStdout(tty=terminal))
    monkeypatch.delenv("AGENT6_STREAM_TO_LOG", raising=False)
    assert live.console_stream(tui_enabled=False) is True
    assert live.console_stream(tui_enabled=True) is False  # the TUI renders the deltas

    # A hub or a parent reads the run through its journal.
    monkeypatch.setenv("AGENT6_STREAM_TO_LOG", "1")
    assert live.console_stream(tui_enabled=False) is False
    assert live.console_stream(tui_enabled=True) is False


def test_tui_session_disabled_is_noop(tmp_path: pathlib.Path) -> None:
    # enabled=False must not spawn anything or touch stdout.
    with view_env.tui_session(tmp_path, enabled=False, config_paths=()):
        pass
    assert not (tmp_path / "tui_console.log").exists()


def test_spawned_away_default_sets_wait_from_env(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A front-end launcher sets AGENT6_DETACHED_AWAY so a terminal-less run waits for a viewer.
    from agent6.app import frontend

    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "wait")
    frontend.apply_spawned_away_default(tmp_path, (ipc_approvals.COMMAND_SCOPE,))
    assert ipc_approvals.away_mode(tmp_path) == "wait"


def test_spawned_away_default_approve_reuses_session_allow(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AGENT6_DETACHED_AWAY=approve maps to the session-allow marker.

    Like the interactive detach prompt.

    away.mode's vocabulary is deny|wait; "approve" written there falls into the wait branch.
    """
    from agent6.app import frontend

    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "approve")
    frontend.apply_spawned_away_default(tmp_path, (ipc_approvals.COMMAND_SCOPE,))
    assert ipc_approvals.session_allow_set(tmp_path, ipc_approvals.COMMAND_SCOPE) is True
    assert ipc_approvals.away_mode(tmp_path) == ""  # approve is never stored in away.mode


def test_set_away_mode_rejects_values_outside_its_vocabulary(tmp_path: pathlib.Path) -> None:
    # away.mode's contract is deny|wait; anything else fails at the writer.

    with pytest.raises(ValueError, match="deny"):
        ipc_approvals.set_away_mode(tmp_path, "approve")


def test_spawned_away_default_is_noop_without_env(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A pure headless run keeps its non-hanging default, so CI never blocks on a question.
    from agent6.app import frontend

    monkeypatch.delenv("AGENT6_DETACHED_AWAY", raising=False)
    frontend.apply_spawned_away_default(tmp_path, (ipc_approvals.COMMAND_SCOPE,))
    assert ipc_approvals.away_mode(tmp_path) == ""


def test_approver_away_deny_auto_denies(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Detach chose "deny all": every run_command is denied without prompting.

    log = tmp_path / "logs.jsonl"
    events = event_log.EventSink(log)
    monkeypatch.setattr(interact, "default_stdin_approver", _stdin_forbidden)  # must NOT prompt
    ipc_approvals.set_away_mode(tmp_path, "deny")
    approve = _prompts(tmp_path, events).approve
    assert approve("rm -rf /", scope=ipc_approvals.COMMAND_SCOPE).approved is False
    assert _events_of(log, "approval.answer")[0]["source"] == "away-deny"


def test_approver_live_front_end_wins_over_away_mode(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A live front-end is always asked in its own UI; away-mode governs only the unattended window.

    log = tmp_path / "logs.jsonl"
    events = event_log.EventSink(log)
    monkeypatch.setattr(process, "frontend_is_live", _live)  # a front-end is attached
    monkeypatch.setattr(ipc_approvals, "read_answer", _ans_yes)  # and it approved
    monkeypatch.setattr(interact, "default_stdin_approver", _stdin_forbidden)  # no stdin fall
    ipc_approvals.set_away_mode(tmp_path, "deny")  # would deny if the front-end did NOT win
    approve = _prompts(tmp_path, events).approve
    assert (
        approve("ls", scope=ipc_approvals.COMMAND_SCOPE).approved is True
    )  # the attached front-end approved despite away=deny
    assert _events_of(log, "approval.answer")[0]["source"] == "frontend"


def test_approver_away_wait_blocks_for_a_front_end_when_none_attached(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # away="wait" with nothing attached blocks until a front-end attaches and answers.
    log = tmp_path / "logs.jsonl"
    events = event_log.EventSink(log)
    monkeypatch.setattr(interact, "default_stdin_approver", _stdin_forbidden)  # never stdin
    ipc_approvals.set_away_mode(tmp_path, "wait")

    def attach_and_answer() -> None:
        process.register_frontend(tmp_path, os.getpid())
        _allow(tmp_path)

    _when_called(monkeypatch, ipc, "await_frontend_reply", attach_and_answer)
    approve = _prompts(tmp_path, events).approve
    assert approve("ls", scope=ipc_approvals.COMMAND_SCOPE).approved is True
    assert _events_of(log, "approval.answer")[0]["source"] == "await-frontend"


def test_a_stop_request_ends_an_away_wait(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop request breaks an away-wait.

    The questioner returns empty answers and the run parks or denies.

    A run blocked before its start has no turn for `stop --after-turn` to stop after.
    """
    import time

    log = tmp_path / "logs.jsonl"
    events = event_log.EventSink(log)
    monkeypatch.setattr(interact, "default_stdin_approver", _stdin_forbidden)
    ipc_approvals.set_away_mode(tmp_path, "wait")

    process.write_worker_pid(tmp_path, os.getpid(), "turn")

    def stop_it() -> None:
        time.sleep(0.3)
        ipc.request_stop(tmp_path, "turn")

    threading.Thread(target=stop_it, daemon=True).start()
    ask = _prompts(tmp_path, events).ask
    started = time.monotonic()
    answer = ask((schema.UserQuestion(question="stash?", options=("stash", "cancel")),))
    assert answer.answers == ("",) and answer.status == "unanswered"
    assert time.monotonic() - started < 10


def test_spawned_away_default_does_not_overwrite_the_operators_choice(
    tmp_path: pathlib.Path,
) -> None:
    """The spawned away default never overwrites the operator's explicit detach choice.

    A `deny` chosen on detach stays `deny` under AGENT6_DETACHED_AWAY=wait.
    """
    import os

    from agent6.app import frontend

    session_dir = tmp_path / "run"
    session_dir.mkdir()
    ipc_approvals.set_away_mode(session_dir, "deny")  # the operator's detach answer
    old = os.environ.get("AGENT6_DETACHED_AWAY")
    os.environ["AGENT6_DETACHED_AWAY"] = "wait"  # what the spawned resume carries
    try:
        frontend.apply_spawned_away_default(session_dir, (ipc_approvals.COMMAND_SCOPE,))
        assert ipc_approvals.away_mode(session_dir) == "deny"
        # With nothing chosen, the launcher's default still applies.
        other = tmp_path / "other"
        other.mkdir()
        frontend.apply_spawned_away_default(other, (ipc_approvals.COMMAND_SCOPE,))
        assert ipc_approvals.away_mode(other) == "wait"
    finally:
        if old is None:
            del os.environ["AGENT6_DETACHED_AWAY"]
        else:
            os.environ["AGENT6_DETACHED_AWAY"] = old


def test_approver_wait_consumes_a_claimless_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The approver wait consumes an answer written with no front-end claim.

    The web UI writes answers without ever registering a claim.
    """
    log = tmp_path / "logs.jsonl"
    events = event_log.EventSink(log)
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: False)
    monkeypatch.setattr(interact, "default_stdin_approver", _stdin_forbidden)

    process.write_worker_pid(tmp_path, os.getpid(), "turn")

    _when_called(  # no register_frontend
        monkeypatch,
        ipc,
        "await_frontend_reply",
        lambda: _allow(tmp_path),
    )
    # A wait loop that never reads a claim-less answer fails fast instead of hanging the suite.
    watchdog = threading.Timer(15, lambda: ipc.request_stop(tmp_path, "turn", now=True))
    watchdog.daemon = True
    watchdog.start()
    try:
        approve = _prompts(tmp_path, events).approve
        assert approve("run_verify_command", scope=ipc_approvals.COMMAND_SCOPE).approved is True
        assert _events_of(log, "approval.answer")[0]["source"] == "await-frontend"
    finally:
        watchdog.cancel()
        watchdog.join()


def test_stdin_approver_renders_the_command_on_its_own_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stdin approver renders the command indented on its own lines.

    A blank line precedes the answer line.
    """
    from agent6.ui.cli import interact

    seen: list[str] = []
    plains: list[object] = []

    def _capture(rendered: str, **kw: object) -> str:
        seen.append(rendered)
        plains.append(kw.get("plain"))
        return "y"

    monkeypatch.setattr(steer_tty, "tty_prompt", _capture)
    scoped = keymap.offered(ipc_approvals.SCOPE_ANSWERS)
    assert interact.default_stdin_approver("Allow run_command: git log --stat -5", scoped) == "yes"
    rendered = seen[0]
    plain = re.sub(r"\x1b\[[0-9;]*m", "", rendered)
    assert plain.startswith("? Allow run_command:\n\n    git log --stat -5\n\n  [y/N/a/d]")
    # The console vocabulary: a bold yellow ? marks the question.
    assert "\x1b[1m\x1b[33m?" in rendered
    # The stdin fallback (stdout may be a pipe) gets the same text unstyled.
    assert plains[0] == plain
    line = "runs under isolation full · network listed"
    assert (
        interact.default_stdin_approver(
            "Allow run_command: \x1b[8mpwd\x1b[0m", scoped, policy_line=line
        )
        == "yes"
    )
    plain = re.sub(r"\x1b\[[0-9;]*m", "", seen[1])
    assert plains[1] == plain
    assert "\x1b[8m" not in seen[1]
    assert plain.count(line) == 1
    assert f"    pwd\n\n  {line}\n  [y/N/a/d]" in plain
    # A prompt without the "<head>: <payload>" shape keeps the one-line form.
    seen.clear()
    interact.default_stdin_approver("Proceed?", keymap.YES_NO)
    assert seen[0] == "Proceed? [y/N]: "


def test_approval_with_a_pause_armed_opens_the_menu_after_the_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An approval prompt with a pause armed says so and opens the pause menu after the answer.

    An operator prompt counts as a Ctrl-C boundary; the menu's action seeds the next boundary's
    steer.
    """
    from agent6.ui.cli import interact

    events = event_log.EventSink(tmp_path / "logs.jsonl")
    notices: list[str] = []
    calls: list[str] = []

    def _steer(armed: bool) -> steer.SteerState:
        return steer.SteerState(
            requested=lambda: armed,
            clear=lambda: None,
            prompt=lambda: None,
            restore=lambda: None,
            interrupt=lambda: False,
            reset_stage=lambda: None,
            armed=lambda: armed,
            prompt_now=lambda: calls.append("menu"),
        )

    def _not_live(_d: pathlib.Path) -> bool:
        return False

    def _no_away(_d: pathlib.Path) -> str | None:
        return None

    def _approve_yes(_p: str, _choices: object, **_k: object) -> str:
        return "yes"

    monkeypatch.setattr(process, "frontend_is_live", _not_live)
    monkeypatch.setattr(ipc_approvals, "away_mode", _no_away)
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: True)
    monkeypatch.setattr(steer_tty, "tty_message", notices.append)
    monkeypatch.setattr(interact, "default_stdin_approver", _approve_yes)

    approve = _prompts(tmp_path, events, [_steer(True)]).approve
    assert approve("Allow run_command: ls", scope="command").approved is True
    assert calls == ["menu"]
    assert any("pause armed" in n for n in notices)

    calls.clear()
    notices.clear()
    approve = _prompts(tmp_path, events, [_steer(False)]).approve
    assert approve("Allow run_command: ls", scope="command").approved is True
    assert calls == [] and notices == []


def _armed_prompts(
    session_dir: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
    menu: Callable[[], None],
) -> operator_prompts.OperatorPrompts:
    """The gate of a run with a pause armed, its terminal giving the answer, then the menu."""

    def _answers(_p: str, _choices: object, **_k: object) -> str:
        return answer

    monkeypatch.setattr(process, "frontend_is_live", _dead)
    monkeypatch.setattr(portable, "has_controlling_tty", _tty)
    monkeypatch.setattr(steer_tty, "tty_message", lambda _t: None)  # pyrefly: ignore[implicit-any-lambda]
    monkeypatch.setattr(interact, "default_stdin_approver", _answers)
    armed = steer.SteerState(
        requested=lambda: True,
        clear=lambda: None,
        prompt=lambda: None,
        restore=lambda: None,
        interrupt=lambda: False,
        reset_stage=lambda: None,
        armed=lambda: True,
        prompt_now=menu,
    )
    return _prompts(session_dir, event_log.EventSink(session_dir / "logs.jsonl"), [armed])


@pytest.mark.parametrize("answer", ["yes", "session"])
def test_the_answer_is_journaled_before_the_pause_menu_opens(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    """Every surface listed the answered approval as open for as long as the menu waited."""
    log = tmp_path / "logs.jsonl"
    found: list[tuple[str, str, bool | None]] = []
    standing: list[str] = []

    def _menu() -> None:
        rows = map(json.loads, log.read_text(encoding="utf-8").splitlines())
        found.extend((row["type"], row["id"], row.get("approved")) for row in rows)
        standing.append(ipc_approvals.standing_answer(tmp_path, "command"))

    prompts = _armed_prompts(tmp_path, monkeypatch, answer, _menu)
    given = prompts.approve("Allow run_command: ls", scope="command")
    assert given.approved is True
    assert found == [("approval.prompt", given.id, None), ("approval.answer", given.id, True)]
    assert standing == ["session" if answer == "session" else ""]


def test_a_ctrl_c_in_the_pause_menu_leaves_the_answer_in_the_journal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Ctrl-C in the menu stops the run; the approval was answered before it."""

    def _menu() -> None:
        raise KeyboardInterrupt

    prompts = _armed_prompts(tmp_path, monkeypatch, "yes", _menu)
    with pytest.raises(KeyboardInterrupt):
        prompts.approve("Allow run_command: ls", scope="command")
    (row,) = _events_of(tmp_path / "logs.jsonl", "approval.answer")
    assert row["approved"] is True


def test_the_time_in_the_pause_menu_counts_as_waited(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loop's wall clock leaves out the menu an approval opens, as it does the approval."""
    prompts = _armed_prompts(tmp_path, monkeypatch, "yes", lambda: time.sleep(0.05))
    assert prompts.approve("Allow run_command: ls", scope="command").approved is True
    assert prompts.waited_s >= 0.05


def test_the_prompts_pause_a_console_view_attached_after_they_were_built(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The approver and questioner read the console view at prompt time, not at build time.

    The lifecycle builds the gate before the execution attaches the view; a view captured at build
    time pauses nothing, and the heartbeat's line-erase wipes the tty prompt.
    """
    from agent6.ui.cli import console_render, run

    paused: list[console_render.ConsoleView] = []
    real_pause = console_render.ConsoleView.pause

    def _pause(self: console_render.ConsoleView) -> Any:
        paused.append(self)
        return real_pause(self)

    monkeypatch.setattr(console_render.ConsoleView, "pause", _pause)
    monkeypatch.setattr(process, "frontend_is_live", _dead)
    monkeypatch.setattr(portable, "has_controlling_tty", _tty)
    monkeypatch.setattr(interact, "default_stdin_approver", _stdin_yes)

    def _first(_q: tuple[schema.UserQuestion, ...], **_k: object) -> tuple[str, ...]:
        return ("a",)

    monkeypatch.setattr(interact, "default_stdin_questioner", _first)
    fe = run.session_frontend()
    events = event_log.EventSink(tmp_path / "logs.jsonl")
    prompts = operator_prompts.OperatorPrompts(
        approver=fe.build_approver(tmp_path),
        questioner=fe.build_questioner(tmp_path),
        journal=events.emit,
        session_dir=tmp_path,
    )
    # The execution attaches the view after the gate exists.
    fe.attach_console_view(events, "run")
    try:
        assert (
            prompts.approve("Allow run_command: ls", scope=ipc_approvals.COMMAND_SCOPE).approved
            is True
        )
        assert prompts.ask(
            (schema.UserQuestion(question="pick?", options=("a", "b")),)
        ).answers == ("a",)
    finally:
        fe.close_console_view()
    assert len(paused) == 2, "both prompts pause the view the execution attached"


def test_a_dashboard_that_dies_before_the_run_ends_is_reported(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dashboard gone before the run ends is reported with where the output went.

    The run's console output is redirected to tui_console.log while the dashboard owns the terminal;
    an interrupt takes both down together and says nothing.
    """
    import subprocess
    import types

    session_dir = tmp_path / "sess"
    session_dir.mkdir()

    class _Dead:
        returncode = 3

        def poll(self) -> int:
            return 3

        def wait(self, timeout: float | None = None) -> int:
            return 3

    def spawn_dead(argv: list[str], **kwargs: Any) -> _Dead:
        return _Dead()

    monkeypatch.setattr(
        live,
        "subprocess",
        types.SimpleNamespace(Popen=spawn_dead, TimeoutExpired=subprocess.TimeoutExpired),
    )
    with view_env.tui_session(session_dir, enabled=True, config_paths=()):
        print("run chatter")
    err = capsys.readouterr().err
    assert "dashboard exited with code 3 before the run ended" in err
    assert str(session_dir / "tui_console.log") in err
    assert (session_dir / "tui_console.log").read_text(encoding="utf-8") == "run chatter\n"

    class _Left(_Dead):
        returncode = 0

        @override
        def poll(self) -> int:
            return 0

        @override
        def wait(self, timeout: float | None = None) -> int:
            return 0

    def spawn_left(argv: list[str], **kwargs: Any) -> _Left:
        return _Left()

    monkeypatch.setattr(live.subprocess, "Popen", spawn_left)
    with view_env.tui_session(session_dir, enabled=True, config_paths=()):
        pass
    assert "the dashboard closed before the run ended" in capsys.readouterr().err

    monkeypatch.setattr(live.subprocess, "Popen", spawn_dead)
    with (
        pytest.raises(KeyboardInterrupt),
        view_env.tui_session(session_dir, enabled=True, config_paths=()),
    ):
        raise KeyboardInterrupt
    assert "dashboard" not in capsys.readouterr().err


def test_tui_session_degrades_when_console_log_cannot_open(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unopenable tui_console.log degrades to a TUI-less run, like a spawn failure."""
    import subprocess
    import types

    session_dir = tmp_path / "sess"
    session_dir.mkdir()
    (session_dir / "tui_console.log").mkdir()  # open("w") fails

    spawned: list[list[str]] = []

    def fake_popen(argv: list[str], **kwargs: Any) -> object:
        spawned.append(argv)  # a spawn before the failing open would be orphaned
        return object()

    monkeypatch.setattr(
        live,
        "subprocess",
        types.SimpleNamespace(Popen=fake_popen, TimeoutExpired=subprocess.TimeoutExpired),
    )
    ran = False
    with view_env.tui_session(session_dir, enabled=True, config_paths=()):
        ran = True
    assert ran, "the run must continue TUI-less, not abort"
    assert spawned == [], "the log opens before the spawn, so there is nothing to orphan"
    assert "could not start TUI" in capsys.readouterr().err


def test_ctrl_c_kills_a_dashboard_that_ignores_graceful_shutdown(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C kills a dashboard that ignores SIGINT and SIGTERM before the parent returns."""
    import subprocess

    session_dir = tmp_path / "sess"
    session_dir.mkdir()
    actions: list[str] = []

    class _Wedged:
        returncode: None = None
        waits = 0

        def poll(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            self.waits += 1
            if self.waits == 1:
                raise KeyboardInterrupt
            if self.waits < 4:
                raise subprocess.TimeoutExpired("tui", timeout or 0)
            return 0

        def send_signal(self, sig: int) -> None:
            actions.append(f"signal:{sig}")

        def terminate(self) -> None:
            actions.append("terminate")

        def kill(self) -> None:
            actions.append("kill")

    def spawn_wedged(_argv: list[str], **_kwargs: Any) -> _Wedged:
        return _Wedged()

    monkeypatch.setattr(live.subprocess, "Popen", spawn_wedged)
    process.register_frontend(session_dir, os.getpid())  # the dashboard holds its claim

    with view_env.tui_session(session_dir, enabled=True, config_paths=()):
        pass

    assert actions == [f"signal:{live.signal.SIGINT}", "terminate", "kill"]


def test_tui_session_restores_the_console_when_a_second_ctrl_c_lands(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A second Ctrl-C, landing in the wait for the dashboard, still restores the console."""
    import subprocess
    import sys
    import types

    session_dir = tmp_path / "sess"
    session_dir.mkdir()

    class _Stubborn:
        returncode = 0

        def poll(self) -> int | None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            raise KeyboardInterrupt  # the operator's Ctrl-C, and again in the teardown

        def send_signal(self, sig: int) -> None:
            return None

    def spawn(argv: list[str], **kwargs: Any) -> _Stubborn:
        return _Stubborn()

    monkeypatch.setattr(
        live,
        "subprocess",
        types.SimpleNamespace(Popen=spawn, TimeoutExpired=subprocess.TimeoutExpired),
    )
    process.register_frontend(session_dir, os.getpid())  # the dashboard holds its claim
    before = (sys.stdout, sys.stderr)
    with view_env.tui_session(session_dir, enabled=True, config_paths=()):
        pass

    assert (sys.stdout, sys.stderr) == before
    assert capsys.readouterr().err == "\n[agent6] run had ended; its result stands\n"


def _question() -> tuple[schema.UserQuestion, ...]:
    return (schema.UserQuestion(question="which?", options=("a", "b")),)


def test_the_questioner_waits_for_a_later_front_end_when_nothing_is_set(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No terminal, no front-end, no away mode: a waiting question waits for a front-end."""
    log = tmp_path / "logs.jsonl"
    events = event_log.EventSink(log)
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: False)
    monkeypatch.setattr(interact, "default_stdin_questioner", _stdin_forbidden)

    def attach_and_answer() -> None:
        process.register_frontend(tmp_path, os.getpid())
        ipc_questions.write_question_answers(tmp_path, "question-1", ["b"])

    _when_called(monkeypatch, ipc, "await_frontend_reply", attach_and_answer)
    answer = _prompts(tmp_path, events).ask(_question())
    assert answer.status == "answered" and answer.answers == ("b",)
    assert _events_of(log, "question.answer")[0]["source"] == "frontend"


def test_the_questioner_returns_unanswered_at_once_under_away_deny(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Away mode deny: the operator set the run not to wait, and the result says so."""
    log = tmp_path / "logs.jsonl"
    events = event_log.EventSink(log)
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: False)
    monkeypatch.setattr(interact, "default_stdin_questioner", _stdin_forbidden)
    ipc_approvals.set_away_mode(tmp_path, "deny")
    answer = _prompts(tmp_path, events).ask(_question())
    assert answer.status == "unanswered" and answer.answers == ("",)
    assert answer.note == "no front-end attached; away mode deny: not queued, no answer"
    row = _events_of(log, "question.answer")[0]
    assert row["source"] == "away-deny" and row["unseen"] is True
