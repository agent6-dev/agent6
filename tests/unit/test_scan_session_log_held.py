# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`scan_session_log` folds a journal that no longer changes once in a process."""

from __future__ import annotations

import json
import pathlib

import pytest

from agent6.viewmodel import listing
from agent6.viewmodel.session import log as session_log


def _journal(path: pathlib.Path, verification: str) -> pathlib.Path:
    events = [
        {"type": "session.start", "mode": "run", "user_task": "a task"},
        {"type": "session.stop", "reason": "finish_session", "verification": verification},
    ]
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return path


@pytest.fixture
def folds(monkeypatch: pytest.MonkeyPatch) -> list[pathlib.Path]:
    """Record each fold of a journal, and hold every journal that exists as a quiet one."""
    seen: list[pathlib.Path] = []
    fold = session_log._fold_session_log

    def counted(logs: pathlib.Path) -> session_log.LogScan:
        seen.append(logs)
        return fold(logs)

    monkeypatch.setattr(session_log, "_fold_session_log", counted)
    monkeypatch.setattr(session_log, "_QUIET_NS", 0)
    session_log._held.clear()
    return seen


def test_a_quiet_journal_is_folded_once(tmp_path: pathlib.Path, folds: list[pathlib.Path]) -> None:
    """Each refresh of a session list parsed the whole journal of every finished session."""
    (tmp_path / "manifest.json").write_text(
        json.dumps({"version": 0, "session_id": tmp_path.name, "mode": "run", "user_task": "t"}),
        encoding="utf-8",
    )
    logs = _journal(tmp_path / "logs.jsonl", "passed")
    first = listing.summarize_session_dir(tmp_path)
    assert listing.summarize_session_dir(tmp_path) == first
    assert session_log.scan_session_log(logs) is session_log.scan_session_log(logs)
    assert folds == [logs]


def test_a_journal_that_grew_is_folded_again(
    tmp_path: pathlib.Path, folds: list[pathlib.Path]
) -> None:
    """A resumed session appends to the journal that a list has already read."""
    logs = _journal(tmp_path / "logs.jsonl", "passed")
    assert session_log.scan_session_log(logs).finished
    with logs.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "session.resume", "steer": "more"}) + "\n")
    assert not session_log.scan_session_log(logs).finished
    assert folds == [logs, logs]


def test_a_journal_written_just_now_is_folded_each_time(tmp_path: pathlib.Path) -> None:
    """A write of the same size inside one tick of the file system's clock names the same file."""
    session_log._held.clear()
    logs = _journal(tmp_path / "logs.jsonl", "passed")
    assert session_log.scan_session_log(logs).verification == "passed"
    _journal(logs, "failed")
    assert session_log.scan_session_log(logs).verification == "failed"
    assert not session_log._held


def test_a_missing_journal_is_a_scan_without_a_start(tmp_path: pathlib.Path) -> None:
    """A session folder without a journal is listed, not refused."""
    assert not session_log.scan_session_log(tmp_path / "logs.jsonl").saw_start
