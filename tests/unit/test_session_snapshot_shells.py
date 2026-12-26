# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The session snapshot carries the background-shell roster the CLI `/shells` prints."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

from agent6.ui.cli import steer_menu
from agent6.viewmodel import wire


def test_session_snapshot_carries_the_shell_roster(tmp_path: pathlib.Path) -> None:
    d = tmp_path / "s1"
    shell = d / "shells" / "bg-1"
    shell.mkdir(parents=True)
    (shell / "meta.json").write_text(json.dumps({"command": "make -j"}), encoding="utf-8")
    assert wire.session_snapshot(d)["shells"] == [
        "[bg-1] still running (or the run that owns it ended): make -j"
    ]
    (shell / "result.json").write_text('{"stopped": true}\n', encoding="utf-8")
    assert wire.session_snapshot(d)["shells"] == ["[bg-1] stopped: make -j"]


@pytest.mark.parametrize(
    ("state", "error", "line"),
    [
        ("stopped", "", "[bg1] stopped: sleep 60"),
        ("stopped", "pid 42 survived", "[bg1] stopped: sleep 60 -- pid 42 survived"),
        ("exited", "", "[bg1] exited 137: sleep 60"),
        (None, "", "[bg1] exited 137: sleep 60"),
    ],
    ids=["stopped", "stopped with an error", "exited", "no row"],
)
def test_a_stopped_command_reads_stopped_where_the_journal_says_so(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    state: str | None,
    error: str,
    line: str,
) -> None:
    """`result.json` holds only the exit code of a stop, so a stopped command read `exited 137`."""
    shell = tmp_path / "shells" / "bg1"
    shell.mkdir(parents=True)
    (shell / "meta.json").write_text(json.dumps({"command": "sleep 60"}), encoding="utf-8")
    result = {"returncode": 137, "error": error, "capture_error": ""}
    (shell / "result.json").write_text(json.dumps(result), encoding="utf-8")
    end: dict[str, Any] = {"exit_code": 137, "duration_s": 3.0, "detail": error}
    rows = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "command.ended", "background_id": "bg1", "state": state, **end},
    ]
    journal = "".join(json.dumps(row) + "\n" for row in (rows if state else rows[:1]))
    (tmp_path / "logs.jsonl").write_text(journal, encoding="utf-8")

    assert wire.session_snapshot(tmp_path)["shells"] == [line]
    lines = iter(["/shells", "/continue"])
    assert steer_menu.pause_menu(tmp_path, input_fn=lambda _prompt: next(lines)) == ""
    assert f"  {line}\n" in capsys.readouterr().out


def test_session_snapshot_without_shells_is_an_empty_roster(tmp_path: pathlib.Path) -> None:
    d = tmp_path / "s2"
    d.mkdir()
    assert wire.session_snapshot(d)["shells"] == []
