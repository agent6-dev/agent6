# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A command whose output goes to a file or a pipe writes the conversation a terminal shows.

It wrote the loop's own log, and not one word of the model.
"""

from __future__ import annotations

import contextlib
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
from tests import launch_env
from tests.unit import test_ask_followup

pytestmark = pytest.mark.filterwarnings(
    "ignore:This process.*is multi-threaded, use of fork:DeprecationWarning"
)

_READ: launch_env.Reply = ("read_file", {"path": "notes.txt"})
_ANSWER = "The note says alpha.\n\nIt has one line."
_FINISH: launch_env.Reply = ("finish_session", {"summary": "Read the note."})
# Each command with its session's replies: a tool call, prose of several lines, a run's finish.
_REPLIES: dict[str, tuple[launch_env.Reply, ...]] = {
    "run": (_READ, _ANSWER, _FINISH),
    "plan": (_READ, _ANSWER),
    "ask": (_READ, _ANSWER),
}
# `ask` keeps standard output for its answer.
_VIEW_STREAM = {"run": "stdout", "plan": "stdout", "ask": "stderr"}
_TASK = "What does notes.txt say?"
_CALL = "  → read_file  notes.txt"
_LOG = "LOOP: LOAD_CONTEXT"
_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


@contextlib.contextmanager
def _served(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    replies: Sequence[launch_env.Reply],
    before_reply: Callable[[dict[str, Any]], None] | None = None,
) -> Generator[None]:
    """Answer each command run in a scratch repository with the same replies, turn by turn."""

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        turn = sum(message["role"] == "assistant" for message in body["messages"])
        return replies[min(turn, len(replies) - 1)]

    with launch_env.scripted_provider(reply_for=reply, before_reply=before_reply) as (url, _calls):
        test_ask_followup._prepare(tmp_path, monkeypatch, url)
        test_ask_followup._commit_the_notes(tmp_path / "work")
        for name in ("AGENT6_DEBUG", "AGENT6_FORCE_STREAM", "AGENT6_STREAM_TO_LOG"):
            monkeypatch.delenv(name, raising=False)
        yield


def _to_files(command: str, code: int = 0) -> dict[str, str]:
    """Return what the command writes to each standard stream when neither is a terminal."""
    done = subprocess.run(
        [spawn.agent6_exe(), command, _TASK],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=90,
        start_new_session=True,
        check=False,
    )
    assert done.returncode == code, done
    return {"stdout": done.stdout, "stderr": done.stderr}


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


@pytest.mark.needs_pty
@pytest.mark.parametrize("command", list(_REPLIES))
def test_a_file_gets_the_conversation_a_terminal_shows(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """The same session reads the same on a terminal and in a file, plain in the file."""
    with _served(tmp_path, monkeypatch, _REPLIES[command]):
        shown = _on_a_terminal(command)
        written = _to_files(command)
    view = written[_VIEW_STREAM[command]]
    conversation = _conversation(view)
    assert conversation == _conversation(shown)
    assert conversation[0] == f"● {_TASK}" and _CALL in conversation
    assert "  The note says alpha." in conversation and "  It has one line." in conversation
    for text in written.values():
        assert "\x1b" not in text and "\r" not in text and "LOOP:" not in text
    other = written["stderr" if command != "ask" else "stdout"]
    assert _CALL not in other
    if command == "ask":
        assert other == f"{_ANSWER}\n"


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
        written = _to_files(command)[_VIEW_STREAM[command]]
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
        written = _to_files(command)
    assert _LOG in written[_VIEW_STREAM[command]]
    assert not any(_CALL in text for text in written.values())


@pytest.mark.parametrize("why", ["forced stream", "terminal"])
def test_a_view_that_streams_stays_on_standard_error(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    """Standard output goes to a file; the view follows the log there only where nothing streams."""
    with _served(tmp_path, monkeypatch, _REPLIES["run"]):
        if why == "forced stream":
            monkeypatch.setenv("AGENT6_FORCE_STREAM", "1")
            written = _to_files("run")
        else:
            master, slave = pty.openpty()
            done = subprocess.run(
                [spawn.agent6_exe(), "run", _TASK],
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
            written = {"stdout": done.stdout, "stderr": shown.decode()}
    assert _CALL in _conversation(written["stderr"])
    assert _CALL not in written["stdout"] and "Token + cost summary:" in written["stdout"]


def test_a_session_of_one_answer_closes_on_that_answer_and_its_total(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It closed on the answer a second time, and on four lines of counts for one route."""
    closing = "The parser is fine; nothing to change."
    with _served(tmp_path, monkeypatch, (closing,)):
        lines = _plain(_to_files("plan")["stdout"])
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


def test_a_session_written_to_a_file_sends_no_desktop_notice(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nobody looks at the terminal of a job in a file; a forced stream sends one, as it did."""
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "notify-send").write_text('#!/bin/sh\necho "$@" >> "$NOTICES"\n', encoding="utf-8")
    (tools / "notify-send").chmod(0o755)
    quiet, told = tmp_path / "quiet", tmp_path / "told"
    with _served(tmp_path, monkeypatch, _REPLIES["run"]):
        monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.setenv("NOTICES", str(quiet))
        _to_files("run")
        monkeypatch.setenv("NOTICES", str(told))
        monkeypatch.setenv("AGENT6_FORCE_STREAM", "1")
        _to_files("run")
        deadline = time.monotonic() + 30
        while not told.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
    assert " finished" in told.read_text(encoding="utf-8")
    assert not quiet.exists()


def test_a_run_ends_when_the_reader_of_its_output_leaves(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`agent6 run ... | head` ends as interrupted; unseen, it went on calling the model.

    A listener's error never reaches the run, so the loop's log line is what meets the pipe.
    """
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
        written = _to_files(command, code=1)
    reason = "provider error at turn 1 (HTTP 401)"
    assert written[_VIEW_STREAM[command]].count(reason) == 1
    assert written[_VIEW_STREAM[command]].count("  ● failed · provider error") == 1
    # An ask's standard output says why it holds no answer.
    other = written["stderr" if command == "run" else "stdout"]
    assert other.count(reason) == (command == "ask")
