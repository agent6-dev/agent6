# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A change of model or effort is recorded as a resume with the same flags is, and said once."""

from __future__ import annotations

from typing import Any

import pytest

from agent6.sessions import ipc_requests
from agent6.viewmodel import receipt, telemetry, transcript
from agent6.viewmodel.session import log as session_log
from tests.unit import test_session_role as roles
from tests.unit.test_driver_change import (  # noqa: F401  # fixtures
    Endpoint,
    built,
    endpoint,
    journal,
    picking,
    run,
    said,
)
from tests.unit.test_session_role import repo  # noqa: F401  # fixture

_LINE = "now anthropic/claude-opus-5-6 (deep), effort high (was anthropic/claude-base, effort auto)"
_COLD = "Cold start: route changed from anthropic/claude-base to anthropic/claude-opus-5-6;"


def _settings(session_id: str) -> list[dict[str, Any]]:
    """Return a session's `execution.settings` rows."""
    return [row for row in journal(session_id) if row["type"] == "execution.settings"]


def test_a_change_writes_one_row_and_the_settings_of_its_execution_again(
    endpoint: Endpoint,  # noqa: F811
) -> None:
    """The journal holds what changed, and the settings that hold from there on."""
    endpoint.script.append(picking("s-AAAAAA", {"model": "deep"}))
    assert run("s-AAAAAA") == 0
    assert run("s-BBBBBB") == 0
    assert roles.cli("resume", "s-BBBBBB", "--steer", "Go on", "--model", "deep") == 0
    (row,) = [row for row in journal("s-AAAAAA") if row["type"] == "driver.set"]
    changed = {key: row[key] for key in ("role", "provider", "model", "effort", "was")}
    assert changed == {
        "role": "deep",
        "provider": "anthropic",
        "model": "claude-opus-5-6",
        "effort": "high",
        "was": {"role": "worker", "provider": "anthropic", "model": "claude-base", "effort": None},
    }
    first, after = _settings("s-AAAAAA")
    assert first["execution_id"] == after["execution_id"]
    assert first["settings"] != after["settings"]
    # A resume with the flag records the same settings, each with the same source.
    assert after["settings"] == _settings("s-BBBBBB")[-1]["settings"]
    sources = {row["key"]: row["source"] for row in after["settings"]}
    assert sources["models.worker.model"] == "flag"
    assert [row for row in journal("s-BBBBBB") if row["type"] == "driver.set"] == []


def test_a_picked_effort_reads_flag_as_its_source(endpoint: Endpoint) -> None:  # noqa: F811
    """The manifest and the settings say what set the effort, as after `resume --effort`."""
    endpoint.script.append(picking("s-AAAAAA", {"effort": "high"}))
    assert run("s-AAAAAA") == 0
    driver = roles.record("s-AAAAAA").models.driver
    assert driver is not None
    assert (driver.effort, driver.effort_source) == ("high", "flag")
    sources = {row["key"]: row["source"] for row in _settings("s-AAAAAA")[-1]["settings"]}
    assert sources["models.worker.effort"] == "flag"
    (row,) = [row for row in journal("s-AAAAAA") if row["type"] == "driver.set"]
    assert (row["effort"], row["was"]["effort"], row["model"]) == ("high", None, "claude-base")


def test_a_refused_or_unchanged_pick_writes_no_row(endpoint: Endpoint) -> None:  # noqa: F811
    """Only a change that was applied is in the journal as one."""
    endpoint.script.append(picking("s-AAAAAA", {"model": "tiny"}))
    endpoint.script.append(picking("s-AAAAAA", {"model": "anthropic/claude-base"}))
    assert run("s-AAAAAA") == 0
    assert [row for row in journal("s-AAAAAA") if row["type"] == "driver.set"] == []
    assert len(_settings("s-AAAAAA")) == 1


def test_every_reader_takes_the_later_settings_of_an_execution(
    endpoint: Endpoint,  # noqa: F811
) -> None:
    """A snapshot, the receipt and the telemetry fold read two settings rows of one execution."""
    endpoint.script.append(picking("s-AAAAAA", {"model": "deep"}))
    assert run("s-AAAAAA") == 0
    rows = journal("s-AAAAAA")
    scan = session_log.scan_session_log(roles.directory("s-AAAAAA") / "logs.jsonl")
    first, after = scan.settings
    now = {row.key: row.value for row in after.settings}
    assert now["models.worker.model"] == "anthropic/claude-opus-5-6"
    headings = [line for line in receipt.settings_lines(scan.settings) if line[:1] != " "]
    assert headings == [
        f"Settings for {first.execution_id}:",
        f"Settings for {first.execution_id}, after a change of model or effort:",
    ]
    fold = telemetry.TelemetryFold("s-AAAAAA")
    logged = [
        record
        for row in rows
        for record in fold.feed(row).logs
        if record.body == "Execution settings"
    ]
    assert len(logged) == 2
    # The fold exports the role's effort, which the picked role set.
    key = "models.worker.effort"
    assert key in str(logged[-1].attributes) and key not in str(logged[0].attributes)


def test_the_change_and_its_cold_start_are_one_line_each_on_every_surface(
    endpoint: Endpoint,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The headless log and the fold of the terminal UI, the web and ACP print the same lines."""
    endpoint.script.append(picking("s-AAAAAA", {"model": "deep"}))
    assert run("s-AAAAAA") == 0
    printed = said(capsys)
    assert printed.count(_LINE) == 1 and _COLD in printed
    assert printed.index(_LINE) < printed.index(_COLD)
    fold = transcript.TranscriptFold()
    markers = [
        item.body for row in journal("s-AAAAAA") for item in fold.feed(row) if item.kind == "marker"
    ]
    lines = [body for body in markers if body == _LINE or body.startswith(_COLD)]
    assert [line[: len(_COLD)] for line in lines] == [_LINE[: len(_COLD)], _COLD]
    assert markers.count(_LINE) == 1


def test_a_role_of_the_modes_own_stands_without_parentheses(endpoint: Endpoint) -> None:  # noqa: F811
    """The line names a role only when it is not the mode's own, as the note of a resume does."""
    endpoint.script.append(picking("s-AAAAAA", {"model": "small"}))
    endpoint.script.append(picking("s-AAAAAA", {"model": "worker"}))
    assert run("s-AAAAAA") == 0
    fold = transcript.TranscriptFold()
    bodies = [
        item.body
        for row in journal("s-AAAAAA")
        for item in fold.feed(row)
        if item.kind == "marker" and item.body.startswith("now ")
    ]
    assert bodies == [
        "now chatgpt/gpt-6.1-terra (small), effort low (was anthropic/claude-base, effort auto)",
        "now anthropic/claude-base, effort auto (was chatgpt/gpt-6.1-terra (small), effort low)",
    ]
    assert ipc_requests.take_driver_pick(roles.directory("s-AAAAAA")) is None
