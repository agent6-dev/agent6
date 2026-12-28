# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""tty_prompt talks to the controlling terminal (the getpass-style open).

A pty.fork child proves the /dev/tty path end to end: the prompt text lands on
the terminal and the typed reply comes back. This was broken since birth
(``open("/dev/tty", "r+")`` needs a seekable stream), so every prompt silently
used the stdin fallback, and ask_user -- which must never consume piped stdin --
always returned empty answers, even in a foreground interactive run.
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import pty
import re
import select
import signal
import subprocess
import sys
import termios
import time
from collections.abc import Callable
from typing import Any

import pytest

from agent6 import portable
from agent6.app import frontend, preflight
from agent6.app.parallel import relay as child_watch
from agent6.config import model as config_model
from agent6.sessions import (
    event_log,
    ipc_approvals,
    ipc_questions,
    ipc_steer,
    journal,
    journal_operator,
    process,
)
from agent6.sessions import ipc as sessions_ipc
from agent6.tools import dispatch, fetch, operator_prompts, schema, tool_errors
from agent6.ui.cli import entry, interact, menu_input, steer_tty
from agent6.viewmodel.session import state as session_state

pytestmark = pytest.mark.filterwarnings(
    "ignore:This process.*is multi-threaded, use of fork:DeprecationWarning"
)


def _drive_pty(child: Any, expect: bytes, reply: bytes) -> int:
    """Fork the child under a fresh pty, wait for the text, type the reply, return its exit code."""
    pid, master = pty.fork()
    if pid == 0:  # pragma: no cover - child process
        os._exit(child())
    buf = b""
    deadline = time.monotonic() + 15
    try:
        while expect not in buf and time.monotonic() < deadline:
            ready = select.select([master], [], [], 0.5)[0]
            if not ready:
                continue
            try:
                buf += os.read(master, 4096)
            except OSError:
                break
        assert expect in buf, f"prompt never appeared on the pty: {buf[-500:]!r}"
        os.write(master, reply)
        _, status = os.waitpid(pid, 0)
        return os.waitstatus_to_exitcode(status)
    finally:
        os.close(master)


@pytest.mark.needs_dev_tty
def test_tty_prompt_round_trips_on_the_controlling_terminal() -> None:
    def child() -> int:
        from agent6.ui.cli import steer_tty

        ans = steer_tty.tty_prompt("PICK> ", fall_back_to_stdin=False)
        return 0 if ans == "two" else 13

    assert _drive_pty(child, b"PICK>", b"two\n") == 0


@pytest.mark.needs_dev_tty
def test_tty_prompt_discards_type_ahead() -> None:
    # Text typed before the prompt existed must not be consumed as its answer:
    # a "/detach" typed during the "pausing after this turn" window once rode
    # into the next run_command [y/N/a] approval and silently denied it (and a
    # buffered "y" would have silently approved).
    def child() -> int:
        import time

        from agent6.ui.cli import steer_tty

        time.sleep(0.5)  # let the parent stuff type-ahead into the pty first
        ans = steer_tty.tty_prompt("APPROVE> ", fall_back_to_stdin=False)
        return 0 if ans == "y" else 13

    pid, master = pty.fork()
    if pid == 0:  # pragma: no cover - child process
        os._exit(child())
    buf = b""
    deadline = time.monotonic() + 15
    try:
        os.write(master, b"/detach\n")  # type-ahead, before any prompt exists
        while b"APPROVE>" not in buf and time.monotonic() < deadline:
            ready = select.select([master], [], [], 0.5)[0]
            if not ready:
                continue
            try:
                buf += os.read(master, 4096)
            except OSError:
                break
        assert b"APPROVE>" in buf, f"prompt never appeared: {buf[-500:]!r}"
        os.write(master, b"y\n")
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0, "type-ahead was consumed as the answer"
    finally:
        os.close(master)


@pytest.mark.needs_dev_tty
def test_ask_one_stdin_prompts_and_maps_a_digit_to_its_option() -> None:
    def child() -> int:

        ans = interact.ask_one_stdin(
            schema.UserQuestion(question="Which theme?", options=("alpha", "beta"))
        )
        return 0 if ans == "beta" else 13

    assert _drive_pty(child, b"2) beta", b"2\n") == 0


def _reap(pid: int, deadline: float) -> int | None:
    """Return the child's exit code, or kill it at the deadline and return None."""
    while time.monotonic() < deadline:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            return os.waitstatus_to_exitcode(status)
        time.sleep(0.05)
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    return None


def _read_until(master: int, marker: bytes, buf: bytes, deadline: float) -> bytes:
    """Read the pty until the marker shows or the deadline passes; return everything read."""
    while marker not in buf and time.monotonic() < deadline:
        if select.select([master], [], [], 0.5)[0]:
            try:
                buf += os.read(master, 4096)
            except OSError:
                break
    return buf


@pytest.mark.needs_dev_tty
def test_the_terminal_dialog_offers_the_draft_and_enter_keeps_it(tmp_path: pathlib.Path) -> None:
    """A question with a drafted answer shows it, and an empty line answers with it."""
    ipc_questions.write_question_draft(tmp_path, "question-1", ["drafted"])

    def child() -> int:
        answers = interact.default_stdin_questioner(
            (schema.UserQuestion(question="Which port?"),),
            session_dir=tmp_path,
            question_id="question-1",
        )
        return 0 if answers == ("drafted",) else 13

    assert _drive_pty(child, b"draft: drafted (Enter keeps it)", b"\n") == 0


@pytest.mark.needs_dev_tty
def test_ctrl_c_in_the_terminal_dialog_keeps_what_was_entered(tmp_path: pathlib.Path) -> None:
    """Ctrl-C midway keeps the answers given as the draft, says so, and still interrupts."""
    ipc_questions.write_question_draft(tmp_path, "question-1", ["", "kept"])

    def child() -> int:
        # tach's pytest plugin holds a native SIGINT handler that swallows Ctrl-C.
        signal.signal(signal.SIGINT, signal.default_int_handler)
        questions = (
            schema.UserQuestion(question="first?"),
            schema.UserQuestion(question="second?"),
        )
        try:
            interact.default_stdin_questioner(
                questions, session_dir=tmp_path, question_id="question-1"
            )
        except KeyboardInterrupt:
            drafted = ipc_questions.read_question_draft(tmp_path, "question-1", 2)
            return 0 if drafted == ("typed", "kept") else 14
        return 13

    pid, master = pty.fork()
    if pid == 0:  # pragma: no cover - child process
        os._exit(child())
    deadline = time.monotonic() + 15
    try:
        buf = _read_until(master, b"first?", b"", deadline)
        assert b"first?" in buf, f"the dialog never asked: {buf[-500:]!r}"
        os.write(master, b"typed\n")
        buf = _read_until(master, b"draft: kept", buf, deadline)
        assert b"draft: kept" in buf, f"the second question showed no draft: {buf[-500:]!r}"
        os.write(master, b"\x03")
        buf = _read_until(master, b"draft saved", buf, deadline)
        assert b"[agent6] question-1: draft saved" in buf, buf[-800:]
    finally:
        code = _reap(pid, deadline)
        os.close(master)
    assert code == 0, buf[-800:]


@pytest.mark.needs_dev_tty
@pytest.mark.parametrize("many", [False, True], ids=["one", "set"])
def test_every_answer_empty_asks_once_and_no_starts_over(many: bool) -> None:
    """A bare Enter on every question sent empty answers with nothing asked first."""
    questions = (schema.UserQuestion(question="Which port?"),)
    if many:
        questions += (schema.UserQuestion(question="Why?"),)
    ask = b"Send empty answers? [y/N]: " if many else b"Send an empty answer? [y/N]: "
    # Enter on each question and on a set's review, then the ask: Enter (no), then y.
    rounds = [b"Which port?", *([b"Why?", b"Enter to send"] if many else [])]
    steps = [*((marker, b"\n") for marker in rounds), (ask, b"\n")]
    steps += [*((marker, b"\n") for marker in rounds), (ask, b"y\n")]

    def child() -> int:
        answers = interact.default_stdin_questioner(questions)
        return 0 if answers == ("",) * len(questions) else 13

    pid, master = pty.fork()
    if pid == 0:  # pragma: no cover - child process
        os._exit(child())
    deadline = time.monotonic() + 15
    buf, seen = b"", 0
    try:
        for marker, reply in steps:
            while buf.find(marker, seen) < 0 and time.monotonic() < deadline:
                if select.select([master], [], [], 0.5)[0]:
                    try:
                        buf += os.read(master, 4096)
                    except OSError:
                        break
            at = buf.find(marker, seen)
            assert at >= 0, f"never saw {marker!r} after: {buf[seen:][-500:]!r}"
            seen = at + len(marker)
            os.write(master, reply)
    finally:
        code = _reap(pid, deadline)
        os.close(master)
    assert code == 0, buf[-800:]
    assert buf.count(ask) == 2, buf[-800:]


def test_stdin_questioner_returns_none_without_a_terminal() -> None:
    # A new session has no controlling terminal, the true headless case; run it
    # in a subprocess so an interactively-run pytest (which HAS a /dev/tty)
    # cannot block on a real prompt.
    code = (
        "from agent6.ui.cli.interact import default_stdin_questioner\n"
        "from agent6.tools.schema import UserQuestion\n"
        "q = (UserQuestion(question='anyone there?'),)\n"
        "raise SystemExit(0 if default_stdin_questioner(q) is None else 13)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        start_new_session=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode()[-500:]


def test_an_unanswered_question_is_named_where_the_run_reports(tmp_path: pathlib.Path) -> None:
    """Under away deny the notice carries the question and its options, not only the fact."""
    code = (
        "import pathlib, sys\n"
        "from agent6.sessions import ipc_approvals\n"
        "from agent6.tools import operator_prompts, schema\n"
        "from agent6.ui.cli import interact\n"
        "ipc_approvals.set_away_mode(pathlib.Path(sys.argv[1]), 'deny')\n"
        "q = (schema.UserQuestion(question='tabs or spaces?', options=('tabs', 'spaces')),)\n"
        "request = operator_prompts.QuestionRequest(id='q1', questions=q, call_id=None)\n"
        "interact.build_questioner(pathlib.Path(sys.argv[1]))(request)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        start_new_session=True,
        check=False,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr[-500:]
    assert "q1 unanswered (away-deny)" in proc.stderr
    assert "tabs or spaces? (options: tabs, spaces)" in proc.stderr


class _Events:
    def emit(self, event: journal.Event) -> None:
        pass


def _no_terminal(monkeypatch: pytest.MonkeyPatch, *, away: str) -> list[str]:
    """A run with no controlling terminal under the away mode; returns what `/dev/tty` got."""
    tty_lines: list[str] = []
    monkeypatch.setattr(steer_tty, "tty_message", tty_lines.append)

    def _away(_d: object) -> str:
        return away

    def _no_tty() -> bool:
        return False

    monkeypatch.setattr(ipc_approvals, "away_mode", _away)
    monkeypatch.setattr(portable, "has_controlling_tty", _no_tty)
    return tty_lines


def _untagged(text: str) -> str:
    """Return the text with the execution's tag left out of each approval id."""
    return re.sub(r"\bapproval-[0-9a-f]{8}-", "approval-", text)


def _approve(session_dir: pathlib.Path) -> bool:
    return (
        operator_prompts.OperatorPrompts(
            approver=interact.build_approver(session_dir),
            journal=_Events().emit,
            session_dir=session_dir,
        )
        .approve("Allow run_command: ls -l", scope=ipc_approvals.COMMAND_SCOPE)
        .approved
    )


def test_a_headless_park_names_the_prompt_and_the_attach_command_on_stderr(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run with no terminal says on stderr what it waits on, and that it was answered.

    The park line named no prompt and the answer printed nothing, so the stream a headless run
    is read through never heard of either.
    """
    tty_lines = _no_terminal(monkeypatch, away="wait")

    def _reply(_d: object, _r: object, *, interrupted: Callable[[], bool]) -> str:
        assert not interrupted()
        return "yes"

    monkeypatch.setattr(sessions_ipc, "await_frontend_reply", _reply)

    assert _approve(tmp_path) is True

    err = _untagged(capsys.readouterr().err).splitlines()
    assert err == [
        f"[agent6] waiting on approval-1 ([session {tmp_path.name}] run_command: ls -l);"
        f" answer it with: agent6 attach {tmp_path.name}",
        "[agent6] approval-1 approved (await-frontend)",
    ]
    assert tty_lines == []


@pytest.mark.parametrize("relayed", [False, True], ids=["session", "reviewer"])
def test_a_headless_fetch_wait_names_the_requester_and_target(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    relayed: bool,
) -> None:
    """The waiting line shows the fetch payload from the root or relayed approval."""
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: False)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "approve")
    cfg = config_model.Config()
    frontend.settle_away_mode(tmp_path, cfg, can_ask=False)

    def decline_fetch(event: journal.Event) -> None:
        if isinstance(event, journal_operator.ApprovalPrompt):
            ipc_approvals.write_answer(tmp_path, event.id, "no")

    prompts = operator_prompts.OperatorPrompts(
        approver=interact.build_approver(tmp_path), session_dir=tmp_path, journal=decline_fetch
    )
    path = "/guide/" + ("p" * 300 if relayed else "index")
    url = f"https://docs.example:8443{path}?token=private#fragment"
    if relayed:
        child = tmp_path / "run-p1-l1"
        event_log.EventSink(child / "logs.jsonl").emit(
            journal_operator.ApprovalPrompt(
                id="approval-1",
                prompt=f"Allow fetch: {fetch.check_url(url).prompt()}",
                answers=ipc_approvals.SCOPE_ANSWERS,
                scope="host.docs.example",
            )
        )
        process.write_worker_pid(child, os.getpid())
        child_watch.ChildWatch(prompts, tmp_path)(child, "reviewer 1 run-p1-l1", "waiting")
        requester = "[reviewer 1 run-p1-l1]"
    else:
        with pytest.raises(tool_errors.ToolDeniedError, match="fetch not approved"):
            dispatch.ToolDispatcher(
                root=tmp_path, config=cfg, isolation="full", prompts=prompts
            ).dispatch("fetch", {"url": url})
        requester = f"[session {tmp_path.name}]"

    waiting, answer = _untagged(capsys.readouterr().err).splitlines()
    preview = (
        "docs.example:8443 /guide/" + "p" * 94 + "…"
        if relayed
        else "docs.example:8443 /guide/index?token=private"
    )
    assert waiting == (
        f"[agent6] waiting on approval-1 ({requester} fetch: {preview});"
        f" answer it with: agent6 attach {tmp_path.name}"
    )
    assert answer == "[agent6] approval-1 denied (await-frontend)"


def test_a_headless_park_behind_a_live_front_end_prints_too(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A headless run a front-end answers prints the same two lines; it printed nothing."""
    _no_terminal(monkeypatch, away="")

    def _live(_d: object) -> bool:
        return True

    def _answer(_d: object, _id: object, **_k: object) -> str:
        return "no"

    monkeypatch.setattr(process, "frontend_is_live", _live)
    monkeypatch.setattr(ipc_approvals, "read_answer", _answer)

    assert _approve(tmp_path) is False

    err = _untagged(capsys.readouterr().err).splitlines()
    assert len(err) == 2
    assert f"waiting on approval-1 ([session {tmp_path.name}] run_command: ls -l)" in err[0]
    assert err[1] == "[agent6] approval-1 denied (frontend)"


@pytest.mark.parametrize(
    ("scope", "prompt", "label"),
    [
        (
            "mcp.docs",
            'Allow mcp__docs__search: {"term": "blue"}',
            'mcp__docs__search: {"term": "blue"}',
        ),
        (
            ipc_approvals.COMMAND_SCOPE,
            "Allow run_command: echo logs/check",
            "run_command: echo logs/check",
        ),
        (
            ipc_approvals.COMMAND_SCOPE,
            "Allow run_command: echo \x1b[31mred\x1b[0m\nnext",
            "run_command: echo red…",
        ),
    ],
    ids=["mcp-arguments", "command-arguments", "one-line"],
)
def test_a_headless_wait_previews_the_approval_payload(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scope: str,
    prompt: str,
    label: str,
) -> None:
    """The notice uses the first line of the payload the prompt asks about."""
    _no_terminal(monkeypatch, away="wait")
    request = operator_prompts.ApprovalRequest(
        id="approval-1", prompt=prompt, scope=scope, answers=ipc_approvals.SCOPE_ANSWERS, call_id=1
    )
    assert ipc_approvals.write_answer(tmp_path, request.id, "no")
    assert interact.build_approver(tmp_path)(request).answer == "no"
    waiting, _answer = capsys.readouterr().err.splitlines()
    assert waiting == (
        f"[agent6] waiting on approval-1 ([session {tmp_path.name}] {label});"
        f" answer it with: agent6 attach {tmp_path.name}"
    )


def test_a_headless_away_deny_prints_its_source(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A headless run that denies by its away mode says so; the deny printed nothing."""
    _no_terminal(monkeypatch, away="deny")

    assert _approve(tmp_path) is False

    err = _untagged(capsys.readouterr().err)
    assert err.splitlines() == ["[agent6] approval-1 denied (away-deny)"]


def test_a_headless_question_park_says_where_to_answer_and_that_it_was(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run parked on ask_user says on stderr where to answer, then that it was answered.

    It printed nothing at the answer.
    """
    tty_lines = _no_terminal(monkeypatch, away="wait")

    def _reply(
        _d: object, _r: object, *, interrupted: Callable[[], bool]
    ) -> ipc_questions.QuestionReply:
        assert not interrupted()
        return ipc_questions.QuestionReply(("yes",))

    monkeypatch.setattr(sessions_ipc, "await_frontend_reply", _reply)
    ask = operator_prompts.OperatorPrompts(
        questioner=interact.build_questioner(tmp_path),
        journal=_Events().emit,
        session_dir=tmp_path,
    ).ask

    ask((schema.UserQuestion(question="pick?", options=("a", "b")),))

    err = capsys.readouterr().err.splitlines()
    assert err == [
        f"[agent6] waiting on question-1; answer it with: agent6 attach {tmp_path.name}"
        f" (or: agent6 answer {tmp_path.name} TEXT)",
        "[agent6] question-1 answered (frontend)",
    ]
    assert tty_lines == []


@pytest.mark.needs_dev_tty
def test_tty_prompt_ends_once_until_holds(tmp_path: pathlib.Path) -> None:
    """A prompt answered by another route ends with None, and the partial line is discarded."""
    flag = tmp_path / "answered"

    def child() -> int:
        from agent6.ui.cli import steer_tty

        ans = steer_tty.tty_prompt("PICK> ", fall_back_to_stdin=False, until=flag.exists)
        if ans is not None:
            return 13
        # The half-typed "tw" must not ride into the next prompt as its answer.
        nxt = steer_tty.tty_prompt("NEXT> ", fall_back_to_stdin=False)
        return 0 if nxt == "ok" else 14

    pid, master = pty.fork()
    if pid == 0:  # pragma: no cover - child process
        os._exit(child())
    buf = b""
    deadline = time.monotonic() + 15
    try:
        while b"PICK>" not in buf and time.monotonic() < deadline:
            ready = select.select([master], [], [], 0.5)[0]
            if ready:
                buf += os.read(master, 4096)
        assert b"PICK>" in buf, f"prompt never appeared: {buf[-500:]!r}"
        os.write(master, b"tw")  # a partial line, no newline
        time.sleep(0.3)
        flag.write_text("1", encoding="utf-8")
        while b"NEXT>" not in buf and time.monotonic() < deadline:
            ready = select.select([master], [], [], 0.5)[0]
            if ready:
                buf += os.read(master, 4096)
        assert b"NEXT>" in buf, f"second prompt never appeared: {buf[-500:]!r}"
        os.write(master, b"ok\n")
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0, buf[-500:]
    finally:
        os.close(master)


@pytest.mark.needs_dev_tty
def test_a_filed_answer_ends_the_terminal_prompt(tmp_path: pathlib.Path) -> None:
    """A foreground run blocked on its terminal takes an answer written over the file bridge.

    The approval and the question both read it and the journal names the source; every other
    reviewer's "answered" was a lie while the run waited on the terminal.
    """
    session_dir = tmp_path / "run"
    session_dir.mkdir()

    def child() -> int:
        emitted: list[dict[str, Any]] = []
        events = event_log.EventSink(session_dir / "logs.jsonl")

        def _emit(event: journal.Event, /) -> None:
            events.emit(event)
            if event.TYPE.endswith(".answer"):
                emitted.append(event.model_dump(mode="json", exclude_unset=True))

        prompts = operator_prompts.OperatorPrompts(
            approver=interact.build_approver(session_dir),
            questioner=interact.build_questioner(session_dir),
            journal=_emit,
            session_dir=session_dir,
        )
        approved = prompts.approve("Allow run_command: ls", scope="command").approved
        answers = prompts.ask((schema.UserQuestion(question="port?"),)).answers
        if not approved or answers != ("9090",):
            return 13
        return 0 if all(f.get("source") == "frontend" for f in emitted) else 14

    pid, master = pty.fork()
    if pid == 0:  # pragma: no cover - child process
        os._exit(child())
    buf = b""
    deadline = time.monotonic() + 15
    try:
        while b"[y/N/a/d]" not in buf and time.monotonic() < deadline:
            ready = select.select([master], [], [], 0.5)[0]
            if ready:
                buf += os.read(master, 4096)
        assert b"[y/N/a/d]" in buf, f"approval never prompted: {buf[-500:]!r}"
        asked = session_state.open_approval(session_dir)
        assert asked is not None
        ipc_approvals.write_answer(session_dir, asked.id, "yes")
        while b"port?" not in buf and time.monotonic() < deadline:
            ready = select.select([master], [], [], 0.5)[0]
            if ready:
                buf += os.read(master, 4096)
        assert b"port?" in buf, f"question never prompted: {buf[-500:]!r}"
        ipc_questions.write_question_answers(session_dir, "question-1", ["9090"])
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0, buf[-800:]
        assert b"answered elsewhere" in buf
    finally:
        os.close(master)


def _type_at_prompts(
    child: Callable[[], int], *exchange: tuple[bytes, bytes | Callable[[], object]]
) -> tuple[int | None, bytes]:
    """Run the child on a pty that stands in for /dev/tty, and answer each text once it shows.

    Args:
        child: Runs in the fork; its return value is the exit code.
        exchange: Each text to wait for past the last one, with the bytes to type or the call
            to make then.

    Returns:
        The child's exit code, None once killed at the deadline, and what the terminal showed.
    """
    pid, master = pty.fork()
    if pid == 0:  # pragma: no cover - child process
        code = 1
        try:
            steer_tty.TTY_PATH = os.ttyname(0)
            code = child()
        finally:
            os._exit(code)
    deadline = time.monotonic() + 15
    shown, seen = b"", 0
    try:
        for marker, reply in exchange:
            while shown.find(marker, seen) < 0 and time.monotonic() < deadline:
                if select.select([master], [], [], 0.5)[0]:
                    try:
                        shown += os.read(master, 4096)
                    except OSError:
                        break
            at = shown.find(marker, seen)
            assert at >= 0, f"never saw {marker!r} after: {shown[seen:][-500:]!r}"
            seen = at + len(marker)
            if isinstance(reply, bytes):
                os.write(master, reply)
            else:
                reply()
        shown = _read_until(master, b"\0", shown, deadline)  # to the child's exit
    finally:
        code = _reap(pid, deadline)
        os.close(master)
    return code, shown


@pytest.mark.needs_pty
def test_left_edits_the_question_and_up_recalls_it_not_the_secret(tmp_path: pathlib.Path) -> None:
    """The arrow keys put escape bytes in the question instead of editing and recalling it."""

    def child() -> int:
        # A fresh interpreter has neither pytest's streams nor its imports.
        script = (
            "import pathlib, sys\n"
            "from agent6.ui.cli import common, session_prompt\n"
            "assert 'readline' not in sys.modules\n"
            "history = []\n"
            "first = session_prompt._read_question(history, session_dir=None)\n"
            "assert common.read_secret('Key: ') == 'hidden'\n"
            "second = session_prompt._read_question(history, session_dir=pathlib.Path.cwd())\n"
            "assert 'readline' not in sys.modules\n"
            "print('answers:', repr((first, second)))\n"
        )
        env = dict(os.environ, HOME=str(tmp_path), TERM="xterm")
        os.execle(sys.executable, sys.executable, "-c", script, env)

    code, shown = _type_at_prompts(
        child, (b"ask> ", b"ac\x1b[Db\n"), (b"Key: ", b"hidden\n"), (b"ask> ", b"\x1b[A\n")
    )
    assert code == 0, shown
    assert b"answers: ('abc', 'abc')" in shown
    assert b"hidden" not in shown


@pytest.mark.needs_pty
def test_a_terminal_without_readline_still_takes_a_line() -> None:
    """A Python built without readline can still prompt on a terminal."""

    def child() -> int:
        script = (
            "import sys\n"
            "sys.modules['readline'] = None\n"
            "from agent6.ui.cli import common\n"
            "assert common.read_line('Name: ') == 'example'\n"
        )
        os.execl(sys.executable, sys.executable, "-c", script)

    code, shown = _type_at_prompts(child, (b"Name: ", b"example\n"))
    assert code == 0, shown


def test_a_pipe_does_not_load_readline() -> None:
    """Both message prompts still read a pipe without an editor or terminal controls."""
    script = (
        "import sys\n"
        "from agent6.ui.cli import session_prompt\n"
        "assert session_prompt.ask_prompt((), None) == 0\n"
        "assert session_prompt.end_of_session_prompt(rc=0, session_id='X') == 0\n"
        "assert input() == 'last'\n"
        "assert 'readline' not in sys.modules\n"
    )
    shown = subprocess.check_output(
        [sys.executable, "-c", script], input=b" /exit \n /exit \nlast\n", timeout=60
    )
    assert b"ask> " in shown and b"next (/exit to finish): " in shown and b"\x1b" not in shown


@pytest.mark.needs_pty
@pytest.mark.parametrize(
    ("reply", "want"),
    [
        (b"\x1b[200~  one\r\ntwo\rthree  \x1b[201~\r", "one\ntwo\nthree"),
        (b"\x1b[200~a\x03b\x04c\x1a\x1b[201~\r", "abc"),
        (b"\x03", "interrupted"),
        (b"\x04", None),
    ],
    ids=["paste", "controls", "interrupt", "eof"],
)
def test_pause_brackets_paste_only_while_reading(
    tmp_path: pathlib.Path, reply: bytes, want: str | None
) -> None:
    """The terminal translated CR and sent signals before the editor could read the paste."""

    def child() -> int:
        sys.stdin, sys.stdout, sys.stderr = open(0), open(1, "w"), open(2, "w")  # noqa: SIM115
        cooked = termios.tcgetattr(0)
        state = steer_tty.install_steer_sigint(
            event_log.EventSink(tmp_path / "logs.jsonl"), tmp_path
        )
        try:
            answer = state.prompt()
        except KeyboardInterrupt:
            answer = "interrupted"
        print("answer:", repr(answer))
        return 0 if termios.tcgetattr(0) == cooked else 1

    code, shown = _type_at_prompts(child, (b"[agent6] paused: ", reply))
    assert code == 0, shown
    assert shown.count(b"\x1b[?2004h") == shown.count(b"\x1b[?2004l") == 1, shown
    assert b"\x1b[?2004lanswer: " + repr(want).encode() in shown


_LINE_FLAGS = ("ICANON", "ECHO", "ISIG")
_RAW = dict.fromkeys(_LINE_FLAGS, False)
_COOKED = dict.fromkeys(_LINE_FLAGS, True)
# The reader's row once `helo` and Left are typed at `ask> `: the cursor stands on the `o`.
_HELO_ROW = b"\r\x1b[Jask> helo\r\x1b[8C"


def _line_flags(fd: int) -> dict[str, bool]:
    """Return whether the terminal has each of the flags the reader's mode turns off."""
    lflag = termios.tcgetattr(fd)[3]
    return {name: bool(lflag & getattr(termios, name)) for name in _LINE_FLAGS}


def _process_state(pid: int) -> str:
    """Return the state letter `/proc` gives a process, `T` once a signal stopped it; "" if gone."""
    try:
        stat = pathlib.Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return ""
    return stat.rpartition(") ")[2][:1]


def _shell_with_a_job(read: Callable[[], int], report: pathlib.Path) -> int:
    """Play the shell of a `pty.fork` child: run the reader as a job and continue it once stopped.

    The job is a process group of its own in the terminal's foreground: a parent that only
    waits for the reader, as `uv run` waits for agent6, and the reader. The session's leader
    is no member of it, so the kernel lets it stop.

    Args:
        read: Runs the reader on the terminal; its return value is the reader's exit code.
        report: Receives `stops`, how many times the parent stopped; `states`, the `/proc`
            state of the parent and of the reader, and `flags`, the terminal's, both read at
            the last stop, or after 10 s without a stop or an exit; `exit`, the parent's exit
            code, None when it had to be killed; `restored`, whether the terminal had the
            mode it had before the job once the parent exited.

    Returns:
        0.
    """
    # Behind the job, a shell's calls that change the terminal raise SIGTTOU.
    signal.signal(signal.SIGTTOU, signal.SIG_IGN)
    cooked = termios.tcgetattr(0)
    # The shell's own mode differs from the mode the job started in.
    own = [*cooked[:3], cooked[3] ^ termios.ECHOCTL, *cooked[4:]]
    pid_r, pid_w = os.pipe()
    parent = os.fork()
    if parent == 0:
        code = 1
        try:
            os.setpgid(0, 0)
            os.tcsetpgrp(0, os.getpgrp())
            signal.signal(signal.SIGTTOU, signal.SIG_DFL)
            reader = os.fork()
            if reader == 0:
                try:
                    # pytest's capture replaced the streams; the terminal is on fds 0 and 1.
                    sys.stdin = open(0, closefd=False)  # noqa: SIM115
                    sys.stdout = open(1, "w", closefd=False)  # noqa: SIM115
                    code = read()
                finally:
                    os._exit(code)
            os.write(pid_w, f"{reader}\n".encode())
            _, status = os.waitpid(reader, 0)  # no WUNTRACED: a stopped reader is not seen
            code = 0 if os.waitstatus_to_exitcode(status) == 0 else 13
        finally:
            os._exit(code)
    os.close(pid_w)
    seen: dict[str, Any] = dict.fromkeys(("states", "flags", "exit", "restored"), None)
    seen["stops"] = 0
    deadline = time.monotonic() + 10
    try:
        assert select.select([pid_r], [], [], 10)[0], "the parent never started the reader"
        reader = int(os.read(pid_r, 32))

        def look() -> None:
            seen["states"] = [_process_state(parent), _process_state(reader)]
            seen["flags"] = _line_flags(0)

        while seen["exit"] is None and time.monotonic() < deadline:
            done, status = os.waitpid(parent, os.WUNTRACED | os.WNOHANG)
            if not done:
                time.sleep(0.01)
            elif os.WIFSTOPPED(status):
                # One signal reaches the whole group, and each process stops in its own time.
                while _process_state(reader) != "T" and time.monotonic() < deadline:
                    time.sleep(0.01)
                seen["stops"] += 1
                look()
                # A shell takes the terminal and sets its own mode; `fg` hands the terminal back.
                os.tcsetpgrp(0, os.getpgrp())
                termios.tcsetattr(0, termios.TCSADRAIN, own)
                os.tcsetpgrp(0, parent)
                os.killpg(parent, signal.SIGCONT)
            else:
                seen["exit"] = os.waitstatus_to_exitcode(status)
                seen["restored"] = termios.tcgetattr(0) == cooked
        if seen["exit"] is None and not seen["stops"]:
            look()
    finally:
        if seen["exit"] is None:
            os.killpg(parent, signal.SIGKILL)
            os.waitpid(parent, 0)
        report.write_text(json.dumps(seen), encoding="utf-8")
    return 0


def _type_at_a_job(
    read: Callable[[], int], report: pathlib.Path, *steps: tuple[bytes, bytes]
) -> tuple[dict[str, Any], list[dict[str, bool]], bytes]:
    """Type at a reader that `_shell_with_a_job` runs, and return what each side saw.

    Args:
        read: Runs the reader on the terminal; its return value is the reader's exit code.
        report: Where the shell writes its report.
        steps: Each text to wait for, with the bytes to type once it shows.

    Returns:
        The shell's report, the terminal's flags as each text showed, and what the terminal
        showed until the shell exited.
    """
    pid, master = pty.fork()
    if pid == 0:  # pragma: no cover - child process
        code = 1
        try:
            code = _shell_with_a_job(read, report)
        finally:
            os._exit(code)
    deadline = time.monotonic() + 15
    shown = b""
    flags: list[dict[str, bool]] = []
    try:
        for marker, keys in steps:
            shown = _read_until(master, marker, shown, deadline)
            if marker not in shown:
                break
            flags.append(_line_flags(master))
            os.write(master, keys)
        shown = _read_until(master, b"\0", shown, deadline)  # to the shell's exit
    finally:
        _reap(pid, deadline)
        os.close(master)
    assert report.exists(), f"the shell left no report: {shown!r}"
    return json.loads(report.read_text(encoding="utf-8")), flags, shown


@pytest.mark.needs_pty
@pytest.mark.skipif(
    not pathlib.Path("/proc/self/stat").exists(), reason="reads each process's state from /proc"
)
def test_ctrl_z_at_a_message_prompt_stops_the_whole_job_and_the_line_survives(
    tmp_path: pathlib.Path,
) -> None:
    """Ctrl-Z stopped the reader alone with its raw mode set, so the shell never came back."""

    def read() -> int:
        signal.signal(signal.SIGTSTP, signal.SIG_DFL)
        print("answer:", repr(menu_input.read_line("ask> ", {}, [])), flush=True)
        return 0

    report, flags, shown = _type_at_a_job(
        read,
        tmp_path / "shell.json",
        (b"ask> ", b"helo\x1b[D"),
        (_HELO_ROW, b"\x1a"),
        # The reader closes its row before the stop, and opens and redraws it once continued.
        (b"\n\x1b[J\x1b[?2004l\x1b[?2004h" + _HELO_ROW, b"l\r"),
    )

    stopped = {"stops": 1, "states": ["T", "T"], "flags": _COOKED}
    assert report == {**stopped, "exit": 0, "restored": True}, shown
    assert flags == [_RAW, _RAW, _RAW], shown
    assert b"answer: 'hello'" in shown, shown


@pytest.mark.needs_pty
def test_ctrl_z_calls_an_installed_handler_and_stops_nothing(tmp_path: pathlib.Path) -> None:
    """Stopping the job where a run's handler prints its status would suspend the live run."""

    def read() -> int:
        at_the_call: list[dict[str, bool]] = []

        def status(_signum: int, _frame: object) -> None:
            at_the_call.append(_line_flags(0))
            os.write(1, b"status\n")

        signal.signal(signal.SIGTSTP, status)
        print("answer:", repr(menu_input.read_line("ask> ", {}, [])), flush=True)
        return 0 if at_the_call == [_RAW] else 13

    report, flags, shown = _type_at_a_job(
        read,
        tmp_path / "shell.json",
        (b"ask> ", b"helo\x1b[D"),
        (_HELO_ROW, b"\x1a"),
        (b"status\r\n" + _HELO_ROW, b"\r"),
    )

    never = {"stops": 0, "states": None, "flags": None}
    assert report == {**never, "exit": 0, "restored": True}, shown
    assert flags == [_RAW, _RAW, _RAW], shown
    assert b"answer: 'helo'" in shown, shown
    assert shown.count(b"\x1b[?2004h") == shown.count(b"\x1b[?2004l") == 1, shown


@pytest.mark.needs_pty
@pytest.mark.parametrize("menu", [True, False], ids=["menu", "plain"])
@pytest.mark.parametrize("damaged", ["now", "", "{}"], ids=["word", "empty", "object"])
def test_a_damaged_stop_request_ends_the_pause_prompt_with_its_own_error(
    tmp_path: pathlib.Path, menu: bool, damaged: str
) -> None:
    """The plain pause prompt took a damaged stop.request for a terminal that went away.

    The run went on to end as `unexpected StopError ... report it`, as it did from the menu.
    """
    session = tmp_path / "run"
    session.mkdir()
    target = session / sessions_ipc.STOP_REQUEST_FILE

    def child() -> int:
        # The pty, past the capture: the menu needs a terminal and the error must show on it.
        sys.stdin, sys.stdout, sys.stderr = open(0), open(1, "w"), open(2, "w")  # noqa: SIM115
        process.write_worker_pid(session, os.getpid(), execution="e1")
        if not menu:
            menu_input.menu_capable = lambda: False
        cooked = termios.tcgetattr(0)
        state = steer_tty.install_steer_sigint(event_log.EventSink(session / "logs.jsonl"), session)
        # A prompt that returns swallowed the record: only the error ends this wait.
        code = entry.run_guarded(lambda: 13 if state.prompt() is None else 14)
        return 0 if code == 1 and termios.tcgetattr(0) == cooked else code or 15

    code, shown = _type_at_prompts(
        child, (b"[agent6] paused: ", lambda: target.write_text(damaged))
    )
    assert code == 0, shown
    assert (b"Enter=continue" if menu else b"[enter] continue") in shown
    text = shown.replace(b"\r\n", b"\n")
    assert f"ERROR: {target}: ".encode() in text, shown
    assert text.rstrip().endswith(b"\nRemove the file, then resume."), shown
    assert b"unexpected" not in shown
    assert target.read_text() == damaged


_SCOPED_SUFFIX = b"[y/N/a/d]  (a = allow all for this session, d = deny all for this session): "


def _ask_for_a_command(session_dir: pathlib.Path) -> int:
    """Put one command approval to the terminal; the exit code is 0 when it was approved."""
    prompts = operator_prompts.OperatorPrompts(
        approver=interact.build_approver(session_dir),
        journal=event_log.EventSink(session_dir / "logs.jsonl").emit,
        session_dir=session_dir,
    )
    return (
        0
        if prompts.approve("Allow run_command: ls", scope=ipc_approvals.COMMAND_SCOPE).approved
        else 13
    )


@pytest.mark.needs_pty
@pytest.mark.parametrize(
    ("last", "code"),
    [(b"y\n", 0), (b"\n", 13), (b"\x04", 13)],
    ids=["y", "empty-line", "end-of-input"],
)
def test_an_approval_asks_again_at_a_line_it_did_not_offer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, last: bytes, code: int
) -> None:
    """`use cat instead please` at an approval denied the command as if it were a no."""
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: True)
    again = b"  \x1b[2mgive one option: " + _SCOPED_SUFFIX + b"\x1b[0m"

    ended, shown = _type_at_prompts(
        lambda: _ask_for_a_command(tmp_path),
        (_SCOPED_SUFFIX, b"use cat instead please\n"),
        (again, b"yolo\n"),
        (again, last),
    )

    assert ended == code, shown
    assert shown.count(b"give one option") == 2, shown
    rows = [json.loads(line) for line in (tmp_path / "logs.jsonl").read_text().splitlines()]
    assert [row["type"] for row in rows] == ["approval.prompt", "approval.answer"]
    assert (rows[1]["approved"], rows[1]["standing"]) == (code == 0, False)
    assert "cat instead" not in json.dumps(rows)


@pytest.mark.needs_pty
@pytest.mark.parametrize(
    ("stopped", "code", "source"), [(False, 0, "frontend"), (True, 13, "stdin")]
)
def test_a_repeated_approval_ends_as_the_first_one_does(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    stopped: bool,
    code: int,
    source: str,
) -> None:
    """An answer from another surface, or a stop, ends the prompt that was asked again."""
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: True)
    process.write_worker_pid(tmp_path, os.getpid(), execution="e1")

    def end_it() -> None:
        if stopped:
            sessions_ipc.request_stop(tmp_path, "e1", now=True)
            return
        asked = session_state.open_approval(tmp_path)
        assert asked is not None
        assert ipc_approvals.write_answer(tmp_path, asked.id, "yes")

    ended, shown = _type_at_prompts(
        lambda: _ask_for_a_command(tmp_path),
        (_SCOPED_SUFFIX, b"what does it do?\n"),
        (b"give one option: " + _SCOPED_SUFFIX, end_it),
    )

    assert ended == code, shown
    assert (b"answered elsewhere" in shown) is not stopped, shown
    rows = [json.loads(line) for line in (tmp_path / "logs.jsonl").read_text().splitlines()]
    assert rows[-1]["type"] == "approval.answer" and rows[-1]["source"] == source


@pytest.mark.parametrize("typed", ["what?\n", "what?"], ids=["line", "no-newline"])
def test_a_closed_stdin_ends_an_approval_asked_again(typed: str) -> None:
    """With no terminal to open, the prompt reads stdin: its end answers, and nothing loops."""
    code = (
        "from agent6.ui import keymap\n"
        "from agent6.ui.cli import interact\n"
        "choices = keymap.offered(('yes', 'session', 'no', 'session-deny'))\n"
        "answer = interact.default_stdin_approver('Allow run_command: ls', choices)\n"
        "raise SystemExit(0 if answer is None else 13)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        input=typed,
        capture_output=True,
        start_new_session=True,
        check=False,
        text=True,
        timeout=60,
    )
    suffix = _SCOPED_SUFFIX.decode()
    assert proc.returncode == 0, proc.stderr[-500:]
    assert proc.stdout == f"? Allow run_command:\n\n    ls\n\n  {suffix}  give one option: {suffix}"


@pytest.mark.needs_pty
def test_a_question_takes_the_text_an_approval_asks_again_at() -> None:
    """An `ask_user` question with options still takes free text as its answer."""

    def child() -> int:
        question = schema.UserQuestion(question="Which theme?", options=("alpha", "beta"))
        return 0 if interact.default_stdin_questioner((question,)) == ("neither",) else 13

    code, shown = _type_at_prompts(child, (b"2) beta", b"neither\n"))
    assert code == 0 and b"give one option" not in shown, shown


@pytest.mark.needs_pty
def test_a_number_picks_when_the_uncommitted_changes_question_asks_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The question asked again lists the same numbered choices on the terminal."""
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: True)

    def child() -> int:
        prompts = operator_prompts.OperatorPrompts(
            questioner=interact.build_questioner(tmp_path), session_dir=tmp_path
        )
        choice = preflight.ask_dirty_tree_choice(
            lambda question: prompts.ask((question,)).answers[0],
            preflight.dirty_tree_question(["a.py"]),
        )
        return 0 if choice == "include" else 13

    options = b"  1) stash\r\n  2) include\r\n  3) cancel\r\n> "
    code, shown = _type_at_prompts(
        child, (options, b"stahs\n"), (b"\ngive one option:\r\n" + options, b"2\n")
    )
    assert code == 0, shown


@pytest.mark.needs_pty
def test_the_empty_answer_question_asks_again_at_another_word() -> None:
    """`yse` at `Send an empty answer? [y/N]` started the question over, as a no does."""

    def child() -> int:
        question = schema.UserQuestion(question="Which port?")
        return 0 if interact.default_stdin_questioner((question,)) == ("",) else 13

    code, shown = _type_at_prompts(
        child,
        (b"Which port?", b"\n"),
        (b"Send an empty answer? [y/N]: ", b"yse\n"),
        (b"\ngive one option: [y/N]: ", b"y\n"),
    )
    assert code == 0 and shown.count(b"Which port?") == 1, shown


@pytest.mark.needs_pty
@pytest.mark.parametrize(
    ("last", "away", "allowed"),
    [
        (b"a\n", "", True),
        (b"approve all\n", "", True),
        (b"d\n", "deny", False),
        (b"Deny all\n", "deny", False),
        (b"w\n", "wait", False),
        (b"wait\n", "wait", False),
        (b"\n", "wait", False),
    ],
    ids=["approve", "approve-label", "deny", "deny-label", "wait", "wait-label", "empty-line"],
)
def test_the_detach_menu_asks_again_with_its_own_line(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    last: bytes,
    away: str,
    allowed: bool,
) -> None:
    """A mistyped away mode at a detach was recorded as `wait`, and a shown label asked again."""
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: True)
    options = b"[w]ait for a reattached front-end / [a]pprove all / [d]eny all? [w]: "

    def child() -> int:
        interact.prompt_detach_away_mode(tmp_path, (ipc_approvals.COMMAND_SCOPE,))
        return 0

    code, shown = _type_at_prompts(
        child, (b"  While away: " + options, b"dney\n"), (b"\n  give one option: " + options, last)
    )

    assert code == 0, shown
    assert ipc_approvals.away_mode(tmp_path) == away
    assert ipc_approvals.session_allow_set(tmp_path, ipc_approvals.COMMAND_SCOPE) is allowed


@pytest.mark.needs_dev_tty
def test_the_pause_menu_takes_a_steer_written_while_it_is_open(tmp_path: pathlib.Path) -> None:
    """The Ctrl-C pause menu polls the steer file and takes a front-end's steer."""
    session_dir = tmp_path / "run"
    session_dir.mkdir()

    def child() -> int:
        # pytest's capture replaced sys.stdin/stdout; the pty is on fds 0-2.
        sys.stdin = open(0, closefd=False)  # noqa: SIM115
        sys.stdout = open(1, "w", closefd=False)  # noqa: SIM115
        from agent6.ui.cli import steer_menu

        return 0 if steer_menu.pause_menu(session_dir) == "from the web" else 13

    pid, master = pty.fork()
    if pid == 0:  # pragma: no cover - child process
        os._exit(child())
    buf = b""
    deadline = time.monotonic() + 15

    def drain_until(marker: bytes) -> None:
        nonlocal buf
        while marker not in buf and time.monotonic() < deadline:
            ready = select.select([master], [], [], 0.5)[0]
            if ready:
                try:
                    buf += os.read(master, 4096)
                except OSError:
                    return

    try:
        drain_until(b"paused:")
        assert b"paused:" in buf, f"the menu never opened: {buf[-500:]!r}"
        os.write(master, b"half a")  # the operator was mid-word
        time.sleep(0.3)
        ipc_steer.submit_steer(session_dir, "from the web")
        drain_until(b"steer arrived")
        if b"steer arrived" not in buf:
            os.kill(pid, 9)  # the menu never looked at the file: do not hang
        _, status = os.waitpid(pid, 0)
        assert b"steer arrived" in buf, f"the menu kept waiting on the keyboard: {buf[-800:]!r}"
        assert os.waitstatus_to_exitcode(status) == 0, buf[-800:]
    finally:
        os.close(master)


@pytest.mark.needs_dev_tty
def test_detach_away_mode_asks_on_the_terminal_with_stdin_redirected(
    tmp_path: pathlib.Path,
) -> None:
    """A foreground run with stdin redirected still asks the away-mode question on /dev/tty.

    Gated on `sys.stdin.isatty()`, the detach recorded `wait` in silence.
    """

    def child() -> int:

        os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
        assert not sys.stdin.isatty()
        interact.prompt_detach_away_mode(tmp_path, (ipc_approvals.COMMAND_SCOPE,))
        if ipc_approvals.away_mode(tmp_path) != "" or not ipc_approvals.session_allow_set(
            tmp_path, ipc_approvals.COMMAND_SCOPE
        ):
            return 13  # the answer typed at the prompt was not recorded
        return 0

    assert _drive_pty(child, b"While away", b"a\n") == 0


@pytest.mark.needs_pty
@pytest.mark.parametrize("question", [False, True])
def test_ctrl_c_stops_at_a_run_prompt(tmp_path: pathlib.Path, question: bool) -> None:
    """The run's SIGINT ladder hid the prompt and left the terminal read blocked."""
    pid, master = pty.fork()
    if pid == 0:  # pragma: no cover - child process
        steer_tty.TTY_PATH = os.ttyname(0)
        events = event_log.EventSink(tmp_path / "logs.jsonl")
        steer_tty.install_steer_sigint(events, tmp_path)
        try:
            if question:
                interact.default_stdin_questioner(
                    (schema.UserQuestion(question="port?"),), until=lambda: False
                )
            else:
                from agent6.ui import keymap

                interact.default_stdin_approver(
                    "Allow run_command: ls", keymap.YES_NO, until=lambda: False
                )
        except KeyboardInterrupt:
            os._exit(0)
        os._exit(13)
    deadline = time.monotonic() + 15
    try:
        marker = b"port?" if question else b"[y/N]"
        buf = _read_until(master, marker, b"", deadline)
        assert marker in buf, buf
        os.write(master, b"\x03")
        buf = _read_until(master, b"pausing after", buf, deadline)
        assert b"pausing after" not in buf, buf
    finally:
        code = _reap(pid, deadline)
        os.close(master)
    assert code == 0, buf


# A command that runs until the test touches `release` in its folder.
_UNTIL_RELEASED = "while [ ! -f release ]; do sleep 0.05; done"


def _pause_a_command(
    tmp_path: pathlib.Path,
    menu: bool,
    script: str,
    *exchange: tuple[bytes, bytes | Callable[[], object]],
) -> tuple[int | None, bytes, dict[str, Any]]:
    """Run a command under the real Ctrl-C handler on a pty, press Ctrl-C, then play the exchange.

    Args:
        tmp_path: Holds the `repo` the command runs in and the `session` that runs it.
        menu: Whether the pause opens the menu; False opens the plain prompt.
        script: The shell script of the command.
        exchange: What `_type_at_prompts` answers from the first pause prompt on.

    Returns:
        The child's exit code, None once killed at the deadline; what the terminal showed; the
        command's `result` with what the steer state then says of `requested` and `interrupt`,
        empty when the command never returned.
    """
    from tests.sandbox import test_command_checkin

    session = tmp_path / "session"
    record = tmp_path / "ended.json"

    def child() -> int:
        sys.stdin, sys.stdout, sys.stderr = open(0), open(1, "w"), open(2, "w")  # noqa: SIM115
        dispatcher = test_command_checkin._dispatcher(tmp_path, checkin=900)
        process.write_worker_pid(session, os.getpid(), dispatcher.execution_id)
        if not menu:
            menu_input.menu_capable = lambda: False
        state = steer_tty.install_steer_sigint(event_log.EventSink(session / "logs.jsonl"), session)
        dispatcher.command_pause = state.command_pause
        try:
            print("starting wait", flush=True)
            result = test_command_checkin._run(dispatcher, script)
            ended = {
                "result": result,
                "requested": state.requested(),
                "interrupt": state.interrupt(),
            }
            record.write_text(json.dumps(ended), encoding="utf-8")
            return 0
        finally:
            state.restore()
            dispatcher.close()

    def started() -> None:
        deadline = time.monotonic() + 5
        while not sessions_ipc.foreground_target(session):
            assert time.monotonic() < deadline
            time.sleep(0.01)

    code, shown = _type_at_prompts(child, (b"starting", started), (b" wait", b"\x03"), *exchange)
    return code, shown, json.loads(record.read_text(encoding="utf-8")) if record.exists() else {}


def _pause_again(
    session: pathlib.Path,
) -> tuple[tuple[bytes, bytes | Callable[[], object]], ...]:
    """Return the exchange that opens the pause again once the first menu's action is filed.

    The next reply waits past the prompt's 0.2 s poll, as a person at the keyboard does: a
    prompt that takes the filed action for a new steer has closed by then.
    """

    def filed() -> None:
        deadline = time.monotonic() + 5
        while not ipc_steer.steer_request_pending(session):
            assert time.monotonic() < deadline
            time.sleep(0.01)

    return (
        (b"", filed),
        (b"", b"\x03"),
        (b"pausing the command wait", b""),
        (b"[agent6] paused: ", lambda: time.sleep(0.6)),
    )


@pytest.mark.needs_pty
@pytest.mark.parametrize("menu", [True, False])
def test_background_from_ctrl_c_during_a_command(tmp_path: pathlib.Path, menu: bool) -> None:
    """The foreground wait must reach the real terminal before the command checks in."""
    code, shown, ended = _pause_a_command(
        tmp_path, menu, "sleep 60", (b"[agent6] paused: ", b"/background\r")
    )
    assert code == 0, shown
    assert b"Background requested for the running command." in shown
    assert ended["result"]["background_id"] == "bg1"
    assert not ended["requested"] and not ended["interrupt"]


_STEER_MOVES = "[agent6] your steer moves the running command to the background"


@pytest.mark.needs_pty
@pytest.mark.parametrize("menu", [True, False], ids=["menu", "plain"])
def test_now_typed_at_the_pause_of_a_command_moves_the_command(
    tmp_path: pathlib.Path, menu: bool
) -> None:
    """`/now TEXT` typed while a command ran lost its urgency and waited, up to the check-in."""
    session = tmp_path / "session"
    # The helper kills the child at its deadline: a wait that goes on ends as None.
    code, shown, ended = _pause_a_command(
        tmp_path, menu, "sleep 60", (b"[agent6] paused: ", b"/now focus on the parser\r")
    )
    assert code == 0, shown
    result = ended["result"]
    assert result["background_id"] == "bg1" and result["moved_by_operator"] is True
    assert result["duration_s"] < 10
    # The text waits for the model without its word, and the marker keeps its urgency.
    slot = session / ipc_steer.STEER_ANSWER_FILE
    assert slot.read_text(encoding="utf-8") == "focus on the parser"
    assert ended["requested"] and ended["interrupt"]
    assert shown.count(f"{_STEER_MOVES}\r\n".encode()) == 1
    assert b"waits for the running command" not in shown


@pytest.mark.needs_pty
def test_now_at_a_command_pause_keeps_its_confirmation_out_of_redirected_stdout(
    tmp_path: pathlib.Path,
) -> None:
    """The plain prompt read `/now` on the terminal but sent the confirmation to the file."""
    output = tmp_path / "answer"

    def child() -> int:
        sys.stdin = open(0)  # noqa: SIM115
        state = steer_tty.install_steer_sigint(
            event_log.EventSink(tmp_path / "logs.jsonl"), tmp_path
        )
        try:
            with output.open("w", encoding="utf-8") as out, contextlib.redirect_stdout(out):
                signal.raise_signal(signal.SIGINT)
                state.command_pause()
        finally:
            state.restore()
        return 0

    code, shown = _type_at_prompts(child, (b"[agent6] paused: ", b"/now focus on the parser\r"))
    assert code == 0, shown
    assert output.read_text(encoding="utf-8") == "", shown
    assert shown.count(f"{_STEER_MOVES}\r\n".encode()) == 1, shown


@pytest.mark.needs_pty
@pytest.mark.parametrize("menu", [True, False], ids=["menu", "plain"])
@pytest.mark.parametrize("second", ["background", "enter", "text", "stop"])
def test_the_pause_menu_of_a_command_stays_open_over_a_filed_action(
    tmp_path: pathlib.Path, menu: bool, second: str
) -> None:
    """The next Ctrl-C of the same command opened a menu that closed by itself within 0.2 s.

    It took the action the first menu had filed for a steer from a front-end, so neither
    `/background` nor `/stop` could be typed.
    """
    session = tmp_path / "session"
    typed: dict[str, bytes | Callable[[], object]] = {
        "background": b"/background\r",
        "enter": b"\r",
        "text": b"then the lexer\r",
        # A stop from another surface ends the menu, and the filed action stays where it is.
        "stop": lambda: ipc_steer.submit_steer(session, "abort"),
    }
    code, shown, ended = _pause_a_command(
        tmp_path,
        menu,
        "sleep 60" if second in ("background", "stop") else _UNTIL_RELEASED,
        (b"[agent6] paused: ", b"focus on the parser\r"),
        *_pause_again(session),
        (b"", typed[second]),
        (b"", (tmp_path / "repo" / "release").touch),
    )
    assert code == 0, shown
    assert b"a steer arrived from a front-end" not in shown
    slot = session / ipc_steer.STEER_ANSWER_FILE
    assert slot.read_text(encoding="utf-8") == "focus on the parser"
    assert ipc_steer.steer_request_pending(session)
    # A second action goes behind the first, as a steer sent while one waits does.
    assert [steer.text for steer in ipc_steer.queued_steers(session)] == (
        ["then the lexer"] if second == "text" else []
    )
    # How the command ended: handed back, stopped by the operator, or run to its end.
    ends = {
        "background": ("bg1", None, False),
        "enter": (None, None, True),
        "text": (None, None, True),
        "stop": (None, True, False),
    }
    result = ended["result"]
    how = result.get("background_id"), result.get("stopped_by_operator"), result["returncode"] == 0
    assert how == ends[second]


@pytest.mark.needs_pty
@pytest.mark.parametrize("menu", [True, False], ids=["menu", "plain"])
@pytest.mark.parametrize(
    ("typed", "verb"), [(b"/detach", "detach"), (b"/exit", "exit"), (b"/undo", "/undo")]
)
def test_a_verb_at_the_second_pause_keeps_the_first_instruction(
    tmp_path: pathlib.Path, menu: bool, typed: bytes, verb: str
) -> None:
    """A verb at the second pause of a command erased the first pause's instruction."""
    session = tmp_path / "session"
    code, shown, _ended = _pause_a_command(
        tmp_path,
        menu,
        _UNTIL_RELEASED,
        (b"[agent6] paused: ", b"focus on the parser\r"),
        *_pause_again(session),
        (b"", typed + b"\r"),
        (b"", (tmp_path / "repo" / "release").touch),
    )
    assert code == 0, shown
    assert ipc_steer.steer_request_pending(session)
    assert ipc_steer.peek_steer_answer(session) == verb
    assert [steer.text for steer in ipc_steer.queued_steers(session)] == ["focus on the parser"]


@pytest.mark.needs_pty
@pytest.mark.parametrize("menu", [True, False], ids=["menu", "plain"])
@pytest.mark.parametrize("urgent", ["check the lexer", "focus on the parser"], ids=["new", "same"])
def test_a_steer_that_takes_the_slot_ends_the_menu_open_over_a_filed_action(
    tmp_path: pathlib.Path, menu: bool, urgent: str
) -> None:
    """The menu must take an urgent steer even when it repeats the filed instruction."""
    session = tmp_path / "session"
    code, shown, ended = _pause_a_command(
        tmp_path,
        menu,
        "sleep 60",
        (b"[agent6] paused: ", b"focus on the parser\r"),
        *_pause_again(session),
        (b"", lambda: ipc_steer.submit_steer(session, urgent, now=True)),
        (b"a steer arrived from a front-end; taking it", b""),
    )
    assert code == 0, shown
    # The steer that took the slot is urgent, so it also moves the command to the background.
    assert ended["result"]["background_id"] == "bg1" and ended["result"]["moved_by_operator"]
    # The typed text got the line of a steer that waits, the urgent steer the line of its move.
    assert shown.count(b"waits for the running command") == 1
    assert shown.count(f"{_STEER_MOVES}\r\n".encode()) == 1
    slot = session / ipc_steer.STEER_ANSWER_FILE
    assert slot.read_text(encoding="utf-8") == urgent
    assert ipc_steer.steer_interrupt_pending(session)
    assert [steer.text for steer in ipc_steer.queued_steers(session)] == ["focus on the parser"]


_STEER_WAITS = (
    "[agent6] your steer waits for the running command;"
    " Ctrl-C, then /background or /stop, acts sooner"
)


@pytest.mark.needs_pty
@pytest.mark.parametrize("menu", [True, False], ids=["menu", "plain"])
@pytest.mark.parametrize(
    ("typed", "line", "filed"),
    [
        ("focus on the parser", _STEER_WAITS, "focus on the parser"),
        ("/detach", "[agent6] /detach waits for the running command", "detach"),
    ],
    ids=["text", "detach"],
)
def test_an_action_filed_during_a_command_says_that_it_waits(
    tmp_path: pathlib.Path, menu: bool, typed: str, line: str, filed: str
) -> None:
    """An action typed at the pause of a command waited in silence, up to the check-in."""
    session = tmp_path / "session"
    code, shown, ended = _pause_a_command(
        tmp_path,
        menu,
        _UNTIL_RELEASED,
        (b"[agent6] paused: ", f"{typed}\r".encode()),
        # The command ends only after the line shows, so the line shows while it runs.
        (f"{line}\r\n".encode(), (tmp_path / "repo" / "release").touch),
    )
    assert code == 0, shown
    assert ended["result"]["returncode"] == 0
    assert (session / ipc_steer.STEER_ANSWER_FILE).read_text(encoding="utf-8") == filed
    assert shown.count(b"waits for the running command") == 1


@pytest.mark.parametrize(
    ("typed", "during_command", "said", "urgent"),
    [
        # The menu files an urgent steer itself, with the line of its move.
        ("/now focus on the parser", True, [f"{_STEER_MOVES}\n"], True),
        # A verb is no instruction, with or without the word.
        ("/now detach", True, ["[agent6] /detach waits for the running command\n"], False),
        ("/undo", True, ["[agent6] /undo waits for the running command\n"], False),
        ("", True, [], False),
        ("/stop", True, [], False),
        ("/background", True, [], False),
        # The menu after an approval's answer files its action without a line or an urgency.
        ("focus on the parser", False, [], False),
        ("/now focus on the parser", False, [], False),
        ("/detach", False, [], False),
    ],
)
def test_only_an_action_that_waits_for_a_command_gets_the_line(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    typed: str,
    during_command: bool,
    said: list[str],
    urgent: bool,
) -> None:
    """Only an action that waits gets the waiting line. An urgent steer gets its own line."""
    lines: list[str] = []

    def answer(_text: str, **_kw: object) -> str:
        return typed

    monkeypatch.setattr(steer_tty, "tty_message", lines.append)
    monkeypatch.setattr(steer_tty, "tty_prompt", answer)
    monkeypatch.setattr(menu_input, "menu_capable", lambda: False)
    state = steer_tty.install_steer_sigint(event_log.EventSink(tmp_path / "logs.jsonl"), tmp_path)
    try:
        ctrl_c = signal.getsignal(signal.SIGINT)
        assert callable(ctrl_c)
        ctrl_c(signal.SIGINT, None)
        lines.clear()  # the handler's own line
        if during_command:
            state.command_pause()
        else:
            state.prompt_now()
    finally:
        state.restore()
    assert lines == said
    assert ipc_steer.steer_interrupt_pending(tmp_path) is urgent


@pytest.mark.needs_pty
@pytest.mark.parametrize("menu", [True, False], ids=["menu", "plain"])
def test_exit_at_the_pause_of_a_command_stops_the_command(
    tmp_path: pathlib.Path, menu: bool
) -> None:
    """`/exit` typed while a command ran waited for the command, up to the check-in."""
    session = tmp_path / "session"
    # The helper kills the child at its deadline: a wait that goes on ends as None.
    code, shown, ended = _pause_a_command(
        tmp_path, menu, "sleep 60", (b"[agent6] paused: ", b"/exit\r")
    )
    assert code == 0, shown
    assert ended["result"].get("stopped_by_operator") is True
    assert ended["result"]["duration_s"] < 10
    # The stop ends the command, and the `exit` beside it tells the loop how to end.
    stop = sessions_ipc.read_stop_request(session)
    assert stop is not None and stop.now
    assert (session / ipc_steer.STEER_ANSWER_FILE).read_text(encoding="utf-8") == "exit"
    assert b"waits for the running command" not in shown


def test_exit_at_the_pause_of_a_command_says_that_its_stop_was_not_written(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without its stop the exit waits for the command, as it did in silence."""
    lines: list[str] = []

    def answer(_text: str, **_kw: object) -> str:
        return "/exit"

    monkeypatch.setattr(steer_tty, "tty_message", lines.append)
    monkeypatch.setattr(steer_tty, "tty_prompt", answer)
    monkeypatch.setattr(menu_input, "menu_capable", lambda: False)
    state = steer_tty.install_steer_sigint(event_log.EventSink(tmp_path / "logs.jsonl"), tmp_path)
    try:
        ctrl_c = signal.getsignal(signal.SIGINT)
        assert callable(ctrl_c)
        ctrl_c(signal.SIGINT, None)
        lines.clear()  # the handler's own line
        # No worker is registered here, so no execution takes the stop.
        state.command_pause()
    finally:
        state.restore()
    assert lines == [
        f"[agent6] could not write the stop request for {tmp_path.name}\n",
        "[agent6] /exit waits for the running command\n",
    ]
    assert (tmp_path / ipc_steer.STEER_ANSWER_FILE).read_text(encoding="utf-8") == "exit"
