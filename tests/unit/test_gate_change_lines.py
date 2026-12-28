# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A change of the verify gate during a session is a line in every conversation view."""

from __future__ import annotations

import pathlib
import subprocess
from typing import Any

import pytest

from agent6 import paths
from agent6.app import execution_harness
from agent6.sessions import event_log, journal, journal_gates
from agent6.viewmodel import transcript
from tests.unit import test_driver_change as drivers
from tests.unit import test_session_role as roles
from tests.unit.test_driver_change import Endpoint, endpoint  # noqa: F401  # fixture
from tests.unit.test_session_role import repo  # noqa: F401  # fixture


def _row(event: journal.Event) -> dict[str, Any]:
    """Return an event as its journal row."""
    return {"type": event.TYPE, **event.model_dump(mode="json", exclude_unset=True)}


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
            journal_gates.VerifyResolved(
                command=["sh", "verify.sh", "a b"], source="verify.sh", turn=3
            ),
            "verify gate adopted from verify.sh: sh verify.sh 'a b'",
        ),
        (
            journal_gates.VerifyResolved(
                command=[],
                source="unadopted",
                turn=4,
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


def test_a_drop_without_details_prints_only_the_warning() -> None:
    """The argv and reason are optional on a gate resolution."""
    row: dict[str, Any] = {
        "type": "verify.resolved",
        "command": [],
        "source": "unadopted",
        "turn": 4,
    }
    line = "WARNING: verify gate dropped"
    assert _shown(row) == ([line], [f"[agent6] {line}"])


def test_the_gate_of_a_start_prints_no_line() -> None:
    """An inferred gate without a turn is the start's, which the settings line shows."""
    for event in (
        journal_gates.VerifyResolved(command=["pytest"], source="AGENTS.md"),
        journal_gates.VerifyResolved(command=[], source="disabled"),
        journal_gates.VerifyResolved(command=[], source="none"),
    ):
        assert _shown(_row(event)) == ([], [])


_GATE = "## Verify command\n\n```bash\n{}\n```\n"
_STEP = tuple[str, dict[str, Any]]


def _configure(endpoint: Endpoint, command: str | None) -> None:  # noqa: F811
    """Set the gate of the next execution; None leaves it to be inferred."""
    endpoint.write()
    config = paths.global_config_path()
    gate = f"command = {command}" if command is not None else "timeout_s = 60.0"
    text = config.read_text().replace("[harness.verify]\ncommand = []", f"[harness.verify]\n{gate}")
    text = text.replace('run_commands = "deny"', 'run_commands = "allow"')
    config.write_text(text.replace("[models.default]\n", '[models.default]\nverify = "finish"\n'))


def _creates(path: str, text: str) -> _STEP:
    return ("apply_edit", {"path": path, "new_string": text})


def _resolutions() -> list[dict[str, Any]]:
    return [event_log.payload(row) for row in drivers.journal() if row["type"] == "verify.resolved"]


def _lines(capsys: pytest.CaptureFixture[str]) -> tuple[list[str], list[str]]:
    """Return the gate's lines in the conversation, and those that the run printed."""
    fold = transcript.TranscriptFold()
    items = [item for row in drivers.journal() for item in fold.feed(row)]
    markers = [i.body for i in items if i.kind == "marker" and "verify gate" in i.body]
    words = tuple(f"verify gate {word}" for word in ("adopted", "dropped", "overran", "changed"))
    said = drivers.said(capsys).splitlines()
    printed = [line for line in said if any(word in line for word in words)]
    return markers, printed


def _agree(found: tuple[list[str], list[str]], *lines: str) -> None:
    markers, printed = found
    assert markers == list(lines)
    for line in lines:
        assert any(line in shown for shown in printed), (line, printed)


def test_a_run_that_writes_its_gate_says_that_it_adopted_it(
    endpoint: Endpoint,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure(endpoint, None)
    step = _creates("AGENTS.md", _GATE.format("true"))
    endpoint.script.extend([lambda _r: step, lambda _r: ("read_file", {"path": "."})])
    drivers.run()
    assert _resolutions() == [
        {"command": [], "source": "none"},
        {"command": ["true"], "source": "AGENTS.md", "turn": 1},
    ]
    _agree(_lines(capsys), "verify gate adopted from AGENTS.md: true")


def test_a_resume_with_another_gate_says_what_changed(
    endpoint: Endpoint,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One added and one removed, each at the resume that changed it."""
    _configure(endpoint, "[]")
    drivers.run()
    assert _lines(capsys) == ([], [])
    for command, line in (
        ('["true"]', "verify gate changed on resume: was none, now true"),
        ("[]", "verify gate changed on resume: was true, now none"),
    ):
        _configure(endpoint, command)
        roles.cli("resume", "s-AAAAAA", "--steer", "Go on")
        markers, printed = _lines(capsys)
        _agree((markers[-1:], printed), line)
    assert _resolutions() == [{"command": [], "source": "disabled"}]


def test_a_start_with_an_inferred_gate_prints_none_of_the_lines(
    endpoint: Endpoint,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The settings line of the start names that gate."""
    _configure(endpoint, None)
    pathlib.Path("AGENTS.md").write_text(_GATE.format("true"))
    for argv in (["add", "AGENTS.md"], ["commit", "-qm", "gate"]):
        subprocess.run(["git", *argv], check=True)
    drivers.run()
    assert _resolutions() == [{"command": ["true"], "source": "AGENTS.md"}]
    markers, printed = _lines(capsys)
    assert (markers, printed) == ([], [])
