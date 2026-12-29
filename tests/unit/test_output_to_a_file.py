# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A command whose output goes to a file or a pipe writes the conversation a terminal shows.

It wrote the loop's own log, and not one word of the model.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import pathlib
import pty
import re
import subprocess
import threading
import time
from collections.abc import Callable, Generator, Sequence
from typing import Any

import pytest

from agent6 import paths
from agent6.ui import spawn
from agent6.viewmodel import format
from tests import child_env, launch_env
from tests.unit import test_ask_followup

pytestmark = pytest.mark.filterwarnings(
    "ignore:This process.*is multi-threaded, use of fork:DeprecationWarning"
)

_READ: launch_env.Reply = launch_env.Reasoned(
    "The note answers it.\nSo I read it.", ("read_file", {"path": "notes.txt"})
)
_ANSWER = "The note says alpha.\n\nIt has one line."
_ANSWERED: launch_env.Reply = launch_env.Reasoned("I think A.\nThen B.", _ANSWER)
_FINISH: launch_env.Reply = ("finish_session", {"summary": "Read the note."})
# Each command with its session's replies: a tool call, prose of several lines, a run's finish.
_REPLIES: dict[str, tuple[launch_env.Reply, ...]] = {
    "run": (_READ, _ANSWERED, _FINISH),
    "plan": (_READ, _ANSWERED),
    "ask": (_READ, _ANSWERED),
}
# `ask` keeps standard output for its answer.
_VIEW_STREAM = {"run": "stdout", "plan": "stdout", "ask": "stderr"}
_TASK = "What does notes.txt say?"
_CALL = "  → read_file  notes.txt"
# What a view shows of the two turns that reason; a blank line keeps the view's gutter.
_READING = f"  · The note answers it.\n    So I read it.\n{_CALL}\n"
_ANSWERING = "  · I think A.\n    Then B.\n  The note says alpha.\n  \n  It has one line.\n"
_LOG = "LOOP: LOAD_CONTEXT"
_MACHINE = """\
machine = "reader"
version = 1
initial = "look"

[budget]
max_transitions = 2

[schemas.reading]
found = "bool"

[vars.agent]
reading = { type = "reading" }

[states.look]
kind = "agent"
mode = "read_only"
prompt = "What does notes.txt say?"
output = "reading"
timeout_s = 60
on = { ok = "done", failed = "done", budget_exhausted = "done", timeout = "done" }

[states.done]
kind = "terminal"
status = "ok"
reason = "read"
"""
_ENDING = "OK: reader ended in 'done' after 1 transition (read); spent $? (in=2 tok, out=2 tok)\n"
_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


@contextlib.contextmanager
def _served(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    replies: Sequence[launch_env.Reply],
    before_reply: Callable[[dict[str, Any]], None] | None = None,
) -> Generator[list[dict[str, Any]]]:
    """Answer each command run in a scratch repository with the same replies, turn by turn.

    A call that offers no tools is a side call, and gets a line of text. Yields the requests.
    """

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        if not body.get("tools"):
            return "A side call's words."
        turn = sum(message["role"] == "assistant" for message in body["messages"])
        return replies[min(turn, len(replies) - 1)]

    with launch_env.scripted_provider(reply_for=reply, before_reply=before_reply) as (url, calls):
        test_ask_followup._prepare(tmp_path, monkeypatch, url)
        test_ask_followup._commit_the_notes(tmp_path / "work")
        for name in ("AGENT6_DEBUG", "AGENT6_STREAM_TO_LOG"):
            monkeypatch.delenv(name, raising=False)
        yield calls


@contextlib.contextmanager
def _machine(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, path: str = "notes.txt"
) -> Generator[list[str]]:
    """Commit a machine of one read-only agent state; yield the arguments that run it afresh.

    The state reads the file at `path` and finishes, with reasoning before each call.
    """
    finish = ("finish_session", {"summary": "Read the note.", "result": {"found": True}})
    replies = (
        launch_env.Reasoned("The note answers it.\nSo I read it.", ("read_file", {"path": path})),
        launch_env.Reasoned("I think A.\nThen B.", finish),
    )
    with _served(tmp_path, monkeypatch, replies):
        work = tmp_path / "work"
        (work / "reader.asm.toml").write_text(_MACHINE, encoding="utf-8")
        child_env.git(work, "add", "reader.asm.toml")
        child_env.git(work, "commit", "-qm", "machine")
        yield ["machine", "run", "--restart", "reader.asm.toml"]


def _to_files(*args: str, code: int = 0) -> dict[str, str]:
    """Return what the command writes to each standard stream when neither is a terminal."""
    done = subprocess.run(
        [spawn.agent6_exe(), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=90,
        start_new_session=True,
        check=False,
    )
    assert done.returncode == code, done
    return {"stdout": done.stdout, "stderr": done.stderr}


def _stderr_on_a_terminal(*args: str) -> dict[str, str]:
    """Return what the command writes to each stream when standard error alone is a terminal."""
    master, slave = pty.openpty()
    done = subprocess.run(
        [spawn.agent6_exe(), *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=slave,
        text=True,
        timeout=90,
        start_new_session=True,
        check=True,
    )
    os.close(slave)
    shown = b""
    with contextlib.suppress(OSError):  # the terminal's other side is closed
        while chunk := os.read(master, 65536):
            shown += chunk
    os.close(master)
    return {"stdout": done.stdout, "stderr": shown.decode()}


def _on_a_terminal(command: str) -> str:
    """Return what the command shows with all three standard streams on a terminal."""
    terminal = test_ask_followup._Terminal(command, _TASK)
    if command != "ask":
        terminal.answer("/exit", prompt=b"next (/exit to finish): ")
    assert terminal.close() == 0, terminal.text()
    return terminal.text()


def _plain(shown: str) -> list[str]:
    """Return the lines without colours, the spinner, durations and trailing blanks."""
    text = re.sub(rf"\r[{format.SPINNER_FRAMES}] [^\r\n]*", "", _ESCAPE.sub("", shown))
    lines = text.replace("\r", "").splitlines()
    return [re.sub(r"\b\d+(\.\d+)?s\b", "Ns", line.rstrip()) for line in lines]


def _conversation(shown: str) -> list[str]:
    """Return the lines from the task's to the counts under the end line."""
    lines = _plain(shown)
    start = next(i for i, line in enumerate(lines) if line.startswith("● "))
    end = next(i for i, line in enumerate(lines) if line.startswith("  ● "))
    return lines[start : end + 2]


type Recording = Callable[[str], dict[str, str]]


@pytest.fixture(scope="module")
def recording(tmp_path_factory: pytest.TempPathFactory) -> Recording:
    """Keep only the streams, not the provider or the session, for the terminal comparison."""

    @functools.cache
    def record(command: str) -> dict[str, str]:
        with (
            pytest.MonkeyPatch.context() as patch,
            _served(tmp_path_factory.mktemp("file"), patch, _REPLIES[command]) as calls,
        ):
            written = _to_files(command, _TASK)
        assert [call.get("stream") for call in calls] == [True] * len(_REPLIES[command])
        return written

    return record


@pytest.mark.parametrize("command", list(_REPLIES))
def test_a_session_in_a_file_streams_and_shows_its_reasoning(
    recording: Recording, command: str
) -> None:
    """It asked for whole replies, and their reasoning reached no journal row and no view."""
    written = recording(command)
    view = written[_VIEW_STREAM[command]]
    lines = view.splitlines()
    for turn in (_READING, _ANSWERING):
        assert turn in view
        assert [line for line in turn.splitlines() if line.strip() and lines.count(line) != 1] == []
    for text in written.values():
        assert "\x1b" not in text and "\r" not in text and "LOOP:" not in text
    other = written["stderr" if command != "ask" else "stdout"]
    assert _CALL not in other
    if command == "ask":
        assert other == f"{_ANSWER}\n"


def test_a_helpers_summary_in_such_a_session_asks_for_a_whole_reply(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the worker streams: a side call's words are nobody's conversation."""
    helper = "claude-haiku-4-5"  # its window is known, which a helper's summary needs
    with _served(tmp_path, monkeypatch, (_READ, _READ, _ANSWERED)) as calls:
        with paths.global_config_path().open("a", encoding="utf-8") as config:
            config.write(
                f'[models.helper]\nmodel = "stub/{helper}"\n[compaction]\nsummarizer = "helper"\n'
                "drop_at_chars = 1\nsummarize_at_chars = 2\nkeep_recent_chars = 0\n"
            )
        written = _to_files("ask", _TASK)
    assert written["stdout"] == f"{_ANSWER}\n"
    assert {(call["model"], call.get("stream")) for call in calls} == {("m", True), (helper, None)}


@pytest.mark.needs_pty
@pytest.mark.parametrize("command", list(_REPLIES))
def test_a_file_gets_the_conversation_a_terminal_shows(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, command: str, recording: Recording
) -> None:
    """The same session reads the same on a terminal and in a file, plain in the file."""
    conversation = _conversation(recording(command)[_VIEW_STREAM[command]])
    with _served(tmp_path, monkeypatch, _REPLIES[command]):
        shown = _on_a_terminal(command)
    assert conversation == _conversation(shown)
    assert conversation[0] == f"● {_TASK}" and _CALL in conversation
    assert "  The note says alpha." in conversation and "  It has one line." in conversation
    assert "  · I think A." in conversation and "    Then B." in conversation


@pytest.mark.parametrize("command", list(_REPLIES))
def test_each_line_is_in_the_file_while_the_session_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """Held back in a buffer, the lines of a live session read as a dead one."""
    read = threading.Event()

    def hold(body: dict[str, Any]) -> None:
        if any(message["role"] == "assistant" for message in body["messages"]):
            read.wait(60)

    files = {name: tmp_path / name for name in ("stdout", "stderr")}
    with (
        _served(tmp_path, monkeypatch, _REPLIES[command], before_reply=hold),
        files["stdout"].open("wb") as out,
        files["stderr"].open("wb") as err,
    ):
        session = subprocess.Popen(
            [spawn.agent6_exe(), command, _TASK],
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        try:
            view, deadline = files[_VIEW_STREAM[command]], time.monotonic() + 60
            while _CALL not in view.read_text(encoding="utf-8") and time.monotonic() < deadline:
                assert session.poll() is None, view.read_text(encoding="utf-8")
                time.sleep(0.05)
            live = view.read_text(encoding="utf-8")
            assert session.poll() is None
            assert f"● {_TASK}\n" in live and f"{_CALL}\n" in live and "alpha" in live
        finally:
            read.set()
            code = session.wait(timeout=60)
    assert code == 0


@pytest.mark.needs_pty
@pytest.mark.parametrize("command", ["run", "ask"])
def test_debug_adds_the_loops_log_on_a_terminal_and_in_a_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    with _served(tmp_path, monkeypatch, _REPLIES[command]):
        monkeypatch.setenv("AGENT6_DEBUG", "1")
        shown = _on_a_terminal(command)
        written = _to_files(command, _TASK)[_VIEW_STREAM[command]]
    logs = [[line for line in _plain(text) if "LOOP:" in line] for text in (shown, written)]
    assert logs[0] == logs[1] and any(_LOG in line for line in logs[1])
    assert _CALL in _plain(shown) and _CALL in _plain(written)


@pytest.mark.parametrize("command", ["run", "ask"])
def test_a_session_that_another_surface_watches_keeps_the_log(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """A background run and a child are read through their journal: their output is the log."""
    with _served(tmp_path, monkeypatch, _REPLIES[command]):
        monkeypatch.setenv("AGENT6_STREAM_TO_LOG", "1")
        written = _to_files(command, _TASK)
    assert _LOG in written[_VIEW_STREAM[command]]
    assert not any(_CALL in text for text in written.values())


@pytest.mark.needs_pty
def test_a_view_on_a_terminal_stays_on_standard_error(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Standard output goes to a file; the view goes there only when standard error does too."""
    with _served(tmp_path, monkeypatch, _REPLIES["run"]):
        shown = _stderr_on_a_terminal("run", _TASK)
    assert _CALL in _conversation(shown["stderr"])
    assert _CALL not in shown["stdout"] and "Token + cost summary:" in shown["stdout"]


def test_a_session_of_one_answer_closes_on_that_answer_and_its_total(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It closed on the answer a second time, and on four lines of counts for one route."""
    closing = "The parser is fine; nothing to change."
    with _served(tmp_path, monkeypatch, (closing,)):
        lines = _plain(_to_files("plan", _TASK)["stdout"])
    assert lines[lines.index(f"  {closing}") + 1 :] == [
        "",
        "  ● finished · no finish call",
        "  0pt + $? · Ns · 0 tool calls · 0 commits",
        "",
        "Token + cost summary:",
        "  stub/m: in=1 out=1 cache_r=0 cache_w=0 calls=1 $? (unknown price)",
        "  Total: in=1 out=1 cost~$? (unmetered: 2/2,000,000 fallback tokens)"
        " (some calls unpriced)",
    ]


@pytest.mark.needs_pty
def test_a_session_written_to_a_file_sends_no_desktop_notice(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nobody looks at the terminal of a job in a file; a session on a terminal sends one."""
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "notify-send").write_text('#!/bin/sh\necho "$@" >> "$NOTICES"\n', encoding="utf-8")
    (tools / "notify-send").chmod(0o755)
    quiet, told = tmp_path / "quiet", tmp_path / "told"
    with _served(tmp_path, monkeypatch, _REPLIES["run"]):
        monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.setenv("NOTICES", str(quiet))
        _to_files("run", _TASK)
        monkeypatch.setenv("NOTICES", str(told))
        _on_a_terminal("run")
        deadline = time.monotonic() + 30
        while not told.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
    assert " finished" in told.read_text(encoding="utf-8")
    assert not quiet.exists()


@pytest.mark.parametrize("unbuffered", ["", "1"])
def test_a_run_ends_when_the_reader_of_its_output_leaves(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, unbuffered: str
) -> None:
    """`agent6 run ... | head` ends as interrupted; unseen, it went on calling the model.

    A listener's error never reaches the run, so the loop's log line is what meets the pipe.
    An unbuffered stream raises at the write, so the loop's flush has nothing to raise.
    """
    monkeypatch.setenv("PYTHONUNBUFFERED", unbuffered)
    left = threading.Event()

    def hold(_body: dict[str, Any]) -> None:
        left.wait(60)

    # No notice comes between these turns, which would meet the pipe by itself.
    with _served(tmp_path, monkeypatch, (_READ, _FINISH), before_reply=hold):
        session = subprocess.Popen(
            [spawn.agent6_exe(), "run", _TASK],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            start_new_session=True,
        )
        assert session.stdout is not None
        try:
            while not session.stdout.readline().startswith("● "):
                assert session.poll() is None
            session.stdout.close()
        finally:
            left.set()
            code = session.wait(timeout=60)
    (record,) = (paths.state_dir(tmp_path / "work") / "sessions" / "runs").iterdir()
    ends = [row for row in test_ask_followup._rows(record) if row["type"] == "session.stop"]
    assert (code, [end["reason"] for end in ends]) == (141, ["interrupted"])


@pytest.mark.parametrize("command", ["run", "ask"])
def test_a_failed_session_says_its_reason_once_on_the_views_stream(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """The log and the end block each said why the provider refused the call."""
    with _served(tmp_path, monkeypatch, (401,)):
        written = _to_files(command, _TASK, code=1)
    reason = "provider error at turn 1 (HTTP 401)"
    assert written[_VIEW_STREAM[command]].count(reason) == 1
    assert written[_VIEW_STREAM[command]].count("  ● failed · provider error") == 1
    # An ask's standard output says why it holds no answer.
    other = written["stderr" if command == "run" else "stdout"]
    assert other.count(reason) == (command == "ask")


@pytest.mark.needs_pty
def test_a_machine_in_files_shows_its_agent_state_before_its_ending(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The conversation of an agent state was in neither file; a terminal has it on stderr."""
    with _machine(tmp_path, monkeypatch) as argv:
        shown = _stderr_on_a_terminal(*argv)
        written = _to_files(*argv)
    assert shown["stdout"] == _ENDING
    # The loop's log shares the terminal's stream, and stays on standard error in a file.
    talk = [line for line in _conversation(shown["stderr"]) if not line.startswith("[agent6] ")]
    out, log = _plain(written["stdout"]), _plain(written["stderr"])
    assert _conversation(written["stdout"]) == talk and out[-1] == _ENDING.rstrip()
    assert _READING in written["stdout"] and "  · I think A.\n    Then B.\n" in written["stdout"]
    assert [line for line in talk if line and (out.count(line), log.count(line)) != (1, 0)] == []
    assert any(_LOG in line for line in log) and _LOG not in written["stdout"]
    for text in written.values():
        assert "\x1b" not in text and "\r" not in text


@pytest.mark.needs_pty
def test_a_machine_state_shows_no_control_sequence_of_the_model(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A path the model named wrote the operator's clipboard: no scrubber was on its output."""
    with _machine(tmp_path, monkeypatch, "no\x1b]52;c;ZXZpbA==\x07tes.txt") as argv:
        shown = _stderr_on_a_terminal(*argv)["stderr"]
        written = _to_files(*argv)["stdout"]
    for text in (shown, written):
        assert "read_file" in text and "notes.txt" in text and "ZXZpbA" not in text
    assert "\x1b" not in written


@pytest.mark.parametrize("gone", ["reader", "space"])
def test_the_output_of_a_machine_never_decides_a_states_result(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, gone: str
) -> None:
    """Python exits with 120 when its last flush fails, and the machine read that as an error."""
    if gone == "space" and not pathlib.Path("/dev/full").exists():
        pytest.skip("no /dev/full node here to stand in for a full disk")
    reader, out = (None, os.open("/dev/full", os.O_WRONLY)) if gone == "space" else os.pipe()
    if reader is not None:
        os.close(reader)
    with _machine(tmp_path, monkeypatch) as argv:
        subprocess.run(
            [spawn.agent6_exe(), *argv],
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            timeout=90,
            check=False,
        )
    os.close(out)
    journal = paths.state_dir(tmp_path / "work") / "machines" / "reader" / "journal.jsonl"
    rows = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    steps = [(row["state"], row["label"]) for row in rows if row["type"] == "step"]
    assert steps == [("look", "ok")]
