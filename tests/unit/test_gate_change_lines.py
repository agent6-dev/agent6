# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A change of the verify gate during a session is a line in every conversation view."""

from __future__ import annotations

from typing import Any

import pytest

from agent6.app import execution_harness
from agent6.sessions import journal, journal_gates
from agent6.viewmodel import transcript


def _row(event: journal.Event) -> dict[str, Any]:
    """Return an event as its journal row."""
    return {"type": event.TYPE, **event.model_dump(mode="json")}


def _shown(row: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return a row's lines in the fold of the terminal UI, the web and ACP, and in the log."""
    fold = transcript.TranscriptFold()
    markers = [item.body for item in fold.feed(row) if item.kind == "marker"]
    logged: list[str] = []
    execution_harness.headless_marker(row, log=logged.append)
    return markers, logged


@pytest.mark.parametrize(
    ("event", "line"),
    [
        (
            journal_gates.VerifyInferred(
                command=["sh", "verify.sh", "a b"], source="verify.sh", adopted_at=3
            ),
            "verify gate adopted from verify.sh: sh verify.sh 'a b'",
        ),
        (
            journal_gates.VerifyInferred(
                command=[],
                source="unadopted",
                adopted_at=4,
                dropped=["pytest", "-q"],
                why="pytest is not installed",
            ),
            "WARNING: verify gate dropped (pytest is not installed): pytest -q",
        ),
        (
            journal_gates.VerifyScoped(paths=["tests/test_a.py"], turn=2),
            "WARNING: verify gate overran; it now runs 1 test file",
        ),
        (
            journal_gates.VerifyScoped(paths=["a.py", "b.py", "c.py"], turn=2),
            "WARNING: verify gate overran; it now runs 3 test files",
        ),
        (
            journal_gates.VerifySwapped(was=[], now=["pytest", "-q"]),
            "verify gate changed on resume: was none, now pytest -q",
        ),
        (
            journal_gates.VerifySwapped(was=["make", "check"], now=[]),
            "verify gate changed on resume: was make check, now none",
        ),
    ],
    ids=["adopted", "dropped", "one path", "three paths", "gate added", "gate removed"],
)
def test_a_change_of_the_gate_is_one_line_on_every_surface(event: journal.Event, line: str) -> None:
    """The rows were in the journal, and no conversation view had a line for them."""
    assert _shown(_row(event)) == ([line], [f"[agent6] {line}"])


def test_a_dropped_row_of_an_older_journal_reads_without_its_command() -> None:
    """A row written before the two fields holds neither the argv nor the reason."""
    row: dict[str, Any] = {
        "type": "verify.inferred",
        "command": [],
        "source": "unadopted",
        "adopted_at": 4,
    }
    line = "WARNING: verify gate dropped"
    assert _shown(row) == ([line], [f"[agent6] {line}"])


def test_the_gate_of_a_start_prints_no_line() -> None:
    """An inferred gate without a turn is the start's, which the settings line shows."""
    for event in (
        journal_gates.VerifyInferred(command=["pytest"], source="AGENTS.md"),
        journal_gates.VerifyInferred(command=[], source="disabled"),
    ):
        assert _shown(_row(event)) == ([], [])
