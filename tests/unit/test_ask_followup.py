# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Follow-ups at the terminal's `ask>` and `next` prompts, read off the provider's wire."""

from __future__ import annotations

import json
import os
import pathlib
import pty
import select
import sys
import time
from typing import Any

import pytest

from agent6 import directive, paths
from agent6.sessions import ipc
from agent6.sessions import layout as sessions_layout
from agent6.ui import spawn
from agent6.ui.cli import entry
from tests import child_env, launch_env, provider_endpoint
from tests.unit import test_tty_prompt

pytestmark = [
    pytest.mark.needs_pty,
    pytest.mark.filterwarnings(
        "ignore:This process.*is multi-threaded, use of fork:DeprecationWarning"
    ),
]

# Wait for a new read, not a redraw of the prompt we just answered.
_EDITOR = b"\x1b[?2004h\r\x1b[J"
_PROMPT = _EDITOR + b"ask> "
_NEXT = _EDITOR + b"next (/exit to finish): "


class _Terminal:
    """One `agent6` command on its own pty: wait for a prompt, type a line, read the rest."""

    def __init__(self, *args: str) -> None:
        self.shown = b""
        self._deadline = time.monotonic() + 90
        self._pid, self._master = pty.fork()
        if self._pid == 0:  # pragma: no cover - the child process
            if not pathlib.Path("/dev/tty").exists():
                # A jail can expose the pty slave without the /dev/tty alias.
                script = (
                    "import os; from agent6 import portable; "
                    "from agent6.ui.cli import entry, steer_tty; "
                    "steer_tty.TTY_PATH = os.ttyname(0); "
                    "portable.has_controlling_tty = lambda: os.tcgetpgrp(0) == os.getpgrp(); "
                    "raise SystemExit(entry.cli_main())"
                )
                os.execv(sys.executable, [sys.executable, "-c", script, *args])
            exe = spawn.agent6_exe()
            os.execv(exe, [exe, *args])

    def _read(self) -> bool:
        """Add what the terminal shows next; False once the command closed it."""
        if not select.select([self._master], [], [], 0.5)[0]:
            return True
        try:
            chunk = os.read(self._master, 4096)
        except OSError:
            return False
        self.shown += chunk
        return bool(chunk)

    def answer(self, line: str, prompt: bytes = _PROMPT) -> None:
        """Type one line at the next such prompt the terminal shows."""
        start = len(self.shown)
        while prompt not in self.shown[start:] and time.monotonic() < self._deadline:
            if not self._read():
                break
        if prompt not in self.shown[start:]:
            self._deadline = 0.0  # the command is not at its prompt: end it now
            self.close()
            pytest.fail(f"no {prompt!r} for {line!r}:\n{self.text()}")
        os.write(self._master, (line + "\n").encode())

    def close(self) -> int | None:
        """Return the command's exit code, None when it had to be killed at the deadline."""
        while time.monotonic() < self._deadline and self._read():
            pass
        try:
            return test_tty_prompt._reap(self._pid, self._deadline)
        finally:
            os.close(self._master)

    def text(self) -> str:
        """Return what the terminal showed so far."""
        return self.shown.decode(errors="replace")


def _prepare(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, url: str) -> pathlib.Path:
    """Enter a scratch directory under a scratch HOME whose config names the stub provider."""
    home = tmp_path / "home"
    work = tmp_path / "work"
    work.mkdir(parents=True)
    (work / "notes.txt").write_text("alpha\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(home / ".local" / "state"))
    monkeypatch.setenv("AGENT6_ALLOW_ROOT", "1")
    config = home / ".config" / "agent6" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_text(
        f'[providers.stub]\nbackend = "openai"\nbase_url = "{url}"\nauth_style = "none"\n'
        '[models.default]\nmodel = "stub/m"\n'
        '[sandbox]\nisolation = "none"\nrun_commands = "deny"\n'
        '[review]\nwhen = "never"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(work)
    return paths.state_dir(work) / "sessions" / "asks"


def _commit_the_notes(work: pathlib.Path) -> None:
    """Make the scratch directory a repository whose one commit holds its file."""
    child_env.git(work, "init", "-q", "-b", "main")
    child_env.git(work, "config", "user.email", "t@example.com")
    child_env.git(work, "config", "user.name", "t")
    child_env.git(work, "add", "notes.txt")
    child_env.git(work, "commit", "-qm", "base")


def _rows(session_dir: pathlib.Path) -> list[dict[str, Any]]:
    """Return the session's journal rows."""
    log = session_dir / sessions_layout.LOGS_NAME
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def _types(session_dir: pathlib.Path, *wanted: str) -> list[str]:
    """Return the session's journal row types among `wanted`, in order."""
    return [row["type"] for row in _rows(session_dir) if row["type"] in wanted]


def _position(messages: list[dict[str, Any]], role: str, holds: str) -> int:
    """Return the index of the one message of a role whose JSON holds the text."""
    (found,) = (
        index
        for index, message in enumerate(messages)
        if message["role"] == role and holds in json.dumps(message)
    )
    return found


@pytest.mark.parametrize("ask", [True, False], ids=["ask", "next"])
def test_tab_previews_only_this_prompts_commands(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, ask: bool
) -> None:
    """Tab at a follow-up used the Python build's editor instead of the command menu."""
    with launch_env.scripted_provider(["One." if ask else launch_env.FINISH]) as (url, calls):
        _prepare(tmp_path, monkeypatch, url)
        _commit_the_notes(tmp_path / "work")
        terminal = (
            _Terminal("ask", "-i", "Read the notes") if ask else _Terminal("run", "Read the notes")
        )
        terminal.answer("\t\x15/exit", _PROMPT if ask else _NEXT)
        assert terminal.close() == 0, terminal.text()

    assert len(calls) == 1
    shown = terminal.text()
    assert ("\n  /cost " if ask else "\n  /parallel ") in shown
    assert ("\n  /parallel " if ask else "\n  /cost ") not in shown
    assert "\n  /shells " not in shown


@pytest.mark.parametrize("ask", [True, False], ids=["ask", "next"])
def test_a_paste_reaches_the_provider_as_one_message(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, ask: bool
) -> None:
    """Each line of a paste started an execution of its own."""
    with launch_env.scripted_provider(["One." if ask else launch_env.FINISH] * 4) as (url, calls):
        _prepare(tmp_path, monkeypatch, url)
        _commit_the_notes(tmp_path / "work")
        terminal = _Terminal("ask", "-i") if ask else _Terminal("run", "Read the notes")
        prompt = _PROMPT if ask else _NEXT
        terminal.answer("\x1b[200~   one\r\n  two\nthree   \x1b[201~", prompt)
        terminal.answer("/exit", prompt)
        spent = len(calls)
        assert terminal.close() == 0, terminal.text()

    assert spent == len(calls) == (1 if ask else 2)
    sent = json.dumps(calls[-1]["messages"])
    assert r"one\n  two\nthree" in sent and "   one" not in sent and "three   " not in sent
    assert "one↵  two↵three" in terminal.text()


def test_a_follow_up_sends_the_first_questions_turns_as_messages(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A follow-up pasted the earlier questions and answers into one new task as text.

    The second question's request holds the first question's own messages: the question, the
    tool call, the tool's result and the answer.
    """
    read = ("read_file", {"path": "notes.txt"})
    replies = [read, "The note says alpha.", "It has one line."]
    with launch_env.scripted_provider(replies) as (url, calls):
        asks = _prepare(tmp_path, monkeypatch, url)
        terminal = _Terminal("ask", "-i", "What does notes.txt say?")
        terminal.answer("How many lines does it have?")
        terminal.answer("/exit")
        assert terminal.close() == 0, terminal.text()

    assert len(calls) == 3, terminal.text()
    messages = calls[2]["messages"]
    assert "conversation-so-far" not in json.dumps(messages)
    order = [
        _position(messages, "user", "What does notes.txt say?"),
        _position(messages, "assistant", "read_file"),
        _position(messages, "tool", "alpha"),
        _position(messages, "assistant", "The note says alpha."),
        _position(messages, "user", "How many lines does it have?"),
    ]
    assert order == sorted(order)
    (session,) = asks.iterdir()
    assert _types(session, "session.start", "session.resume") == [
        "session.start",
        "session.resume",
    ]
    transcript = (session / "transcript.md").read_text(encoding="utf-8")
    assert [line for line in transcript.splitlines() if line.startswith("#")] == [
        "# agent6 ask",
        "## Question",
        "## Answer",
        "## Question (continued)",
        "## Answer",
    ]


def test_a_refused_question_ends_on_the_providers_whole_reason(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The end block cut the reason at 200 characters: `… and to minimize t`."""
    reason = (
        '"thinking.type.disabled" is not supported for this model. Use "thinking.type.adaptive"'
        ' and to minimize thinking, set "output_config.effort" to "low".'
    )
    error = {"type": "invalid_request_error", "message": reason}
    with provider_endpoint.serve({"type": "error", "error": error}, status=400) as (url, _calls):
        _prepare(tmp_path, monkeypatch, url)
        terminal = _Terminal("ask", "What does notes.txt say?")
        assert terminal.close() == 1, terminal.text()

    shown = terminal.text()
    assert shown.count(json.dumps(reason)) == 1, shown
    assert "LOOP:" not in shown  # the log line with the whole text stays off a live terminal


def test_next_returns_after_follow_ups_that_fail(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A follow-up's provider error, spent budget, red gate or stop closed the `next` prompt.

    So did Ctrl-C before its first turn.
    """
    read = ("read_file", {"path": "notes.txt"})
    session = "fails-AAAAAA"

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        said = json.dumps(body["messages"])
        if "stop here" in said:
            assert ipc.request_live_stop(runs / session, now=True)
        elif "break the gate" in said:
            (tmp_path / "work" / "notes.txt").unlink(missing_ok=True)
        elif "spend it all" in said:
            return read
        elif "lose the provider" in said:
            return 400
        return launch_env.FINISH

    with launch_env.scripted_provider(reply_for=reply, cost_usd=0.02) as (url, _calls):
        runs = _prepare(tmp_path, monkeypatch, url).parent / "runs"
        _commit_the_notes(tmp_path / "work")
        config = paths.global_config_path()
        policy = (
            config.read_text(encoding="utf-8")
            .replace('run_commands = "deny"', 'run_commands = "allow"')
            .replace('model = "stub/m"\n', 'model = "stub/m"\nverify = "finish"\n')
        )
        gate = '[harness.verify]\ncommand = ["test", "-f", "notes.txt"]\n'
        config.write_text(policy + gate, encoding="utf-8")
        terminal = _Terminal("run", "--session-id", session, "--max-usd", "0.05", "Read the notes")
        start = b"Continue? [y/N]: "
        terminal.answer("y", start)  # commands run with no sandbox
        terminal.answer("never starts", _NEXT)
        terminal.answer("\x03", start)  # Ctrl-C
        for line in ("lose the provider", "spend it all", "break the gate", "stop here"):
            terminal.answer(line, _NEXT)
            terminal.answer("y", start)
        terminal.answer("/exit", _NEXT)
        code = terminal.close()

    rows = _rows(runs / session)
    assert [row["reason"] for row in rows if row["type"] == "session.stop"] == [
        "finish_session",
        "provider_error",
        "budget_exhausted",
        "finish_session",
        "steer_abort",
    ], terminal.text()
    assert [row.get("verification") for row in rows if row["type"] == "session.stop"][3] == "failed"
    assert code == 130, terminal.text()
    # The provider's and the budget's sentence each stand once at their execution's end.
    assert terminal.text().count("provider error at turn ") == 1, terminal.text()
    assert terminal.text().count(" (at turn ") == 1, terminal.text()


def test_a_question_after_undo_resumes_the_fork(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After `/undo` each follow-up was refused until `/reset`: the prompt kept the undone session.

    The next question continues the fork, and a second `/undo` takes back that question.
    """
    replies = ["Answer one.", "Answer two.", "Answer three.", "Answer four."]
    with launch_env.scripted_provider(replies) as (url, calls):
        asks = _prepare(tmp_path, monkeypatch, url)
        _commit_the_notes(tmp_path / "work")
        terminal = _Terminal("ask", "-i", "--session-id", "root", "question one")
        for line in ("question two", "/undo", "question three", "/undo", "question four", "/exit"):
            terminal.answer(line)
        assert terminal.close() == 0, terminal.text()

    shown = terminal.text()
    assert "REFUSING" not in shown, shown
    asked = ["question one", "question two", "question three", "question four"]
    sent = [json.dumps(call["messages"]) for call in calls]
    assert [[text for text in asked if text in body] for body in sent] == [
        ["question one"],
        ["question one", "question two"],
        ["question one", "question three"],
        ["question one", "question four"],
    ], shown
    root = asks / "root"
    (fork,) = (row["new_session_id"] for row in _rows(root) if row["type"] == "session.undone")
    (last,) = (
        row["new_session_id"] for row in _rows(asks / fork) if row["type"] == "session.undone"
    )
    assert _rows(asks / last)[-1]["reason"] != "undone"
    assert {path.name for path in asks.iterdir()} == {"root", fork, last}


def test_an_undo_outside_a_repository_is_refused_without_a_model_call(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/undo` in an ask with no repository printed a git error, and the model was then called."""
    with launch_env.scripted_provider(["One.", "Two.", "Three."]) as (url, calls):
        asks = _prepare(tmp_path, monkeypatch, url)
        terminal = _Terminal("ask", "-i", "--session-id", "root", "question one")
        for line in ("question two", "/undo"):
            terminal.answer(line)
        terminal.answer("/exit")
        assert terminal.close() == 2, terminal.text()

    shown = terminal.text()
    assert len(calls) == 2, shown
    assert shown.count(f"REFUSING: {tmp_path / 'work'} is not a git repository.\r\n") == 1, shown
    assert "fatal:" not in shown and "could not be committed" not in shown, shown
    # The session stands as its last answer left it.
    assert _types(asks / "root", "session.resume", "session.undone") == ["session.resume"]
    stops = [row["reason"] for row in _rows(asks / "root") if row["type"] == "session.stop"]
    assert stops == ["answered", "answered"]
    assert [path.name for path in asks.iterdir()] == ["root"]


def test_next_asks_again_after_a_declined_undo(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An `/undo` with nothing to take back resumed the run and called the model."""
    with launch_env.scripted_provider([launch_env.FINISH] * 3) as (url, calls):
        runs = _prepare(tmp_path, monkeypatch, url).parent / "runs"
        _commit_the_notes(tmp_path / "work")
        terminal = _Terminal("run", "--session-id", "root", "Read the notes")
        terminal.answer("/undo", _NEXT)
        spent = len(calls)
        terminal.answer("/exit", _NEXT)
        assert terminal.close() == 0, terminal.text()

    shown = terminal.text()
    assert "nothing to undo: root is at its opening message." in shown, shown
    assert len(calls) == spent == 1, shown
    assert _types(runs / "root", "session.resume") == []


def test_a_follow_up_takes_what_the_command_page_lists_for_ask(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The page left out that `ask>` pins, undoes, runs a skill and refuses composer commands.

    Each command the registry lists for `ask -i` is typed at a follow-up and acts, and each one
    it refuses there names its reason and costs no model call.
    """
    rows = [row for row in directive.COMMANDS if "ask -i" in row.accepts]
    refused = [row.name for row in directive.COMMANDS if "ask -i" in row.refuses]
    typed = {
        "/model": "/model",
        "/effort": "/effort",
        "/preset": "/preset",
        "/pin": "/pin keep it short",
        "/review": "/review HEAD",
        "/<skill>": "/tidy the notes",
        "/undo": "/undo",
    }
    at_the_prompt = ["/cost", "/reset", "/exit", "/quit"]
    assert sorted(row.name for row in rows) == sorted([*typed, *at_the_prompt])
    assert set(refused) == {
        row.name for row in directive.COMMANDS if {"next", "plan/ask"} & row.refuses
    } - {"/pin", "/undo"}
    with launch_env.scripted_provider(["An answer."]) as (url, calls):
        asks = _prepare(tmp_path, monkeypatch, url)
        _commit_the_notes(tmp_path / "work")
        skill = paths.data_dir() / "skills" / "tidy" / "SKILL.md"
        skill.parent.mkdir(parents=True)
        header = "---\nname: tidy\ndescription: Use when testing.\n---\n"
        skill.write_text(f"{header}\nTidy up.\n", encoding="utf-8")
        terminal = _Terminal("ask", "-i", "--session-id", "root", "question one")
        for name in refused:
            terminal.answer(f"{name} words")
        terminal.answer("/cost")
        spent = len(calls)
        for line in typed.values():
            terminal.answer(line)
        terminal.answer("/reset")
        terminal.answer("/exit")
        assert terminal.close() == 0, terminal.text()

    shown = terminal.text()
    assert spent == 1, shown
    assert [name for name in refused if f"ERROR: {name} is a composer command" not in shown] == []
    acted = _types(asks / "root", "pin.added", "steer.skill", "session.undone")
    assert acted == ["pin.added", "steer.skill", "session.undone"], shown
    assert "Review: /review HEAD" in json.dumps([call["messages"] for call in calls]), shown
    # Each word alone shows its value and starts nothing.
    assert all(f"[agent6] {name}: " in shown for name in ("model", "effort", "preset")), shown
    assert "Token + cost summary:" in shown and "the next question starts a new session" in shown


def test_reset_starts_a_new_session_for_the_next_question(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/reset` kept the session id, so the next question wrote a second start on one journal.

    The question after `/reset` starts a session of its own, and its request holds none of
    the earlier turns.
    """
    with launch_env.scripted_provider(["First answer.", "Second answer."]) as (url, calls):
        asks = _prepare(tmp_path, monkeypatch, url)
        terminal = _Terminal("ask", "-i")
        terminal.answer("first question")
        terminal.answer("/reset")
        terminal.answer("second question")
        terminal.answer("/exit")
        assert terminal.close() == 0, terminal.text()

    assert len(calls) == 2, terminal.text()
    sent = json.dumps(calls[1]["messages"])
    assert "second question" in sent
    assert "first question" not in sent and "First answer." not in sent
    started: list[str] = []
    for session in asks.iterdir():
        rows = [row for row in _rows(session) if row["type"].startswith("session.")]
        assert [row["type"] for row in rows] == ["session.start", "session.stop"]
        assert rows[0]["session_id"] == session.name
        started.append(rows[0]["user_task"])
    assert sorted(started) == ["first question", "second question"], terminal.text()


def test_two_questions_are_two_executions_with_their_own_allowance(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One tracker served every question, and each question's turns restarted at 1.

    The second question overwrote the first question's checkpoint, and a cap the first
    question nearly used up ended the prompt after the second.
    """
    with launch_env.scripted_provider(["First answer.", "Second answer."], cost_usd=0.02) as (
        url,
        calls,
    ):
        session = _prepare(tmp_path, monkeypatch, url) / "spend"
        terminal = _Terminal(
            "ask", "-i", "--session-id", "spend", "--max-usd", "0.03", "first question"
        )
        terminal.answer("/cost")
        checkpoints = session / "checkpoints"
        first = {path.name: path.read_bytes() for path in checkpoints.iterdir()}
        terminal.answer("second question")
        terminal.answer("/cost")
        terminal.answer("/exit")
        assert terminal.close() == 0, terminal.text()

    shown = terminal.text()
    assert len(calls) == 2, shown
    assert "budget exhausted" not in shown
    # Each question's end and each `/cost` print that question's own $0.02 against the cap.
    assert shown.count("cost=$0.02 of $0.03") == 4, shown
    assert shown.count("$0.04") == 1 and "RUN TOTAL (all 2 executions): $0.04" in shown, shown
    rows = _rows(session)
    assert _types(session, "session.start", "session.resume") == [
        "session.start",
        "session.resume",
    ]
    (resume,) = (row for row in rows if row["type"] == "session.resume")
    assert resume["turn"] == 2
    assert [row["last_turn"] for row in rows if row["type"] == "session.stop"] == [1, 2]
    assert list(first) == ["0001.json"]
    assert (checkpoints / "0001.json").read_bytes() == first["0001.json"]
    assert sorted(path.name for path in checkpoints.iterdir()) == ["0001.json", "0002.json"]
    capsys.readouterr()
    assert entry.main(["sessions", "show", "spend"]) == 0
    status = capsys.readouterr().out
    assert "(latest execution)  usage $0.04 (all 2 executions)" in status, status
