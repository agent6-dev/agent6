# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Machine journals and their retained worker logs share a telemetry trace."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

from agent6.viewmodel import telemetry, telemetry_records


def journal() -> list[dict[str, Any]]:
    path = pathlib.Path(__file__).parent / "data" / "golden_journal.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def worker() -> list[dict[str, Any]]:
    return [
        {"type": "session.start", "ts": "2026-07-16T00:00:03+00:00", "execution_id": "worker"},
        {
            "type": "model.call",
            "ts": "2026-07-16T00:00:03+00:00",
            "model_call_id": "c",
            "model": "m",
            "provider": "p",
        },
        {
            "type": "model.result",
            "ts": "2026-07-16T00:00:04+00:00",
            "model_call_id": "c",
            "input_tokens": 1000,
            "output_tokens": 200,
        },
        {
            "type": "budget.update",
            "ts": "2026-07-16T00:00:04+00:00",
            "usd_total": 0.25,
            "usd_own_calls": 0.25,
            "usd_partial": False,
        },
        {
            "type": "session.stop",
            "ts": "2026-07-16T00:00:04+00:00",
            "reason": "finish_session",
            "verification": "passed",
        },
    ]


def folded() -> tuple[
    telemetry.TelemetryFold, list[telemetry_records.Span], list[telemetry_records.LogRecord]
]:
    fold = telemetry.TelemetryFold("demo", journal_id="test-journal")
    spans: list[telemetry_records.Span] = []
    logs: list[telemetry_records.LogRecord] = []
    for event in journal():
        emitted = fold.feed(event)
        spans.extend(emitted.spans)
        logs.extend(emitted.logs)
    spans.extend(fold.close().spans)
    return fold, spans, logs


def test_machine_states_waits_and_spend_survive_without_worker_logs() -> None:
    """A machine journal alone preserves every state visit, wait and booked spend."""
    fold, spans, logs = folded()
    assert [dict(s.attributes)["agent6.machine.state"] for s in spans] == [
        "scan",
        "branch",
        "poll",
        "review",
        "stop_ok",
    ]
    assert len({s.span_id for s in spans}) == 5
    assert len({s.trace_id for s in spans}) == 1
    assert all(s.parent_span_id == "" for s in spans)
    assert spans == folded()[1]
    assert [(s.end_ns - s.start_ns) / 1e9 for s in spans] == [1, 1, 1, 1, 2]
    (wait,) = logs
    assert wait.body == "machine wait signal" and wait.span_id == spans[2].span_id
    assert "operator" not in json.dumps(wait.attributes)
    counts = fold.metrics().counters
    assert counts[("agent6_sessions_total", ())] == 1
    assert counts[("agent6_cost_usd_total", ())] == 0.25
    assert sum(n for (name, _), n in counts.items() if name == "agent6_tokens_total") == 1200
    assert counts[("agent6_tool_calls_total", (("outcome", "ok"), ("tool", "run_command")))] == 1


def test_a_machine_state_has_a_status_only_when_it_failed() -> None:
    """A clean tool state, agent state and end read `ok`; a failed one stays an error."""
    assert [s.status for s in folded()[1]] == ["unset"] * 5
    fold = telemetry.TelemetryFold("demo", journal_id="test-journal")
    spans: list[telemetry_records.Span] = []
    for event in journal():
        fact = event.get("fact", {})
        if fact.get("kind") == "tool":
            fact["exit_code"] = 1
        elif fact.get("kind") == "agent":
            fact["outcome"] = "failed"
        elif event["type"] == "machine.end":
            event["status"] = "failed"
        spans.extend(fold.feed(event).spans)
    assert [s.status for s in spans] == ["error", "unset", "unset", "error", "error"]


@pytest.mark.parametrize(
    ("code", "timed_out", "error_type"),
    [(0, False, None), (1, False, "1"), (124, True, "124")],
    ids=["exit 0", "exit 1", "timed out"],
)
def test_a_machines_command_carries_its_exit_code(
    code: int, timed_out: bool, error_type: str | None
) -> None:
    """A tool state that exited 1 was an error with neither the code nor a type."""
    rows = journal()
    rows[1]["fact"].update(exit_code=code, timed_out=timed_out)
    fold = telemetry.TelemetryFold("demo", journal_id="test-journal")
    (span,) = (span for row in rows[:2] for span in fold.feed(row).spans)
    fields = dict(span.attributes)
    assert span.status == ("error" if error_type else "unset")
    assert (fields["process.exit.code"], fields.get("error.type")) == (code, error_type)
    outcome = "error" if error_type else "ok"
    assert fold.metrics().counters == {
        ("agent6_sessions_total", ()): 1,
        ("agent6_tool_calls_total", (("outcome", outcome), ("tool", "run_command"))): 1,
    }


@pytest.mark.parametrize(
    ("end", "error_type"),
    [({"status": "ok"}, None), ({"status": "failed"}, "failed"), ({}, "_OTHER")],
    ids=["ok", "failed", "no status"],
)
def test_each_failed_machine_state_names_its_kind_of_error_and_no_other_does(
    end: dict[str, str], error_type: str | None
) -> None:
    """A failed agent state, a failed end and a timeout that exited 0 were errors of no type."""
    facts: list[tuple[dict[str, Any], str | None]] = [
        ({"kind": "tool", "exit_code": 0, "timed_out": False}, None),
        ({"kind": "tool", "exit_code": 1, "timed_out": False}, "1"),
        ({"kind": "tool", "exit_code": 124, "timed_out": True}, "124"),
        ({"kind": "tool", "exit_code": 0, "timed_out": True}, "timed_out"),
        ({"kind": "tool"}, "_OTHER"),
        ({"kind": "branch", "clause_index": 0}, None),
        ({"kind": "wait", "woke_by": "tick"}, None),
        ({"kind": "agent", "outcome": "ok"}, None),
        ({"kind": "agent", "outcome": "failed"}, "failed"),
        ({"kind": "agent", "outcome": "budget_exhausted"}, "budget_exhausted"),
        ({"kind": "agent", "outcome": "timeout"}, "timeout"),
        ({"kind": "agent"}, "_OTHER"),
    ]
    rows: list[dict[str, Any]] = [
        {"type": "machine.begin"},
        *({"type": "step", "seq": seq, "fact": fact} for seq, (fact, _) in enumerate(facts)),
        {"type": "machine.end", "transitions": len(facts), **end},
    ]
    fold = telemetry.TelemetryFold("demo", journal_id="test-journal")
    spans = [span for row in rows for span in fold.feed(row).spans]
    types = [*(kind for _, kind in facts), error_type]
    assert [dict(span.attributes).get("error.type") for span in spans] == types
    assert [span.status for span in spans] == ["error" if kind else "unset" for kind in types]


def test_a_pruned_worker_does_not_turn_a_mixed_machine_total_into_call_cost() -> None:
    fold = telemetry.TelemetryFold("demo", journal_id="test-journal")
    for event in journal():
        if event.get("fact", {}).get("kind") == "agent":
            del event["fact"]["usd_own_calls"]
        fold.feed(event)
    fold.close()
    counts = fold.metrics().counters
    assert ("agent6_cost_usd_total", ()) not in counts
    assert sum(n for (name, _), n in counts.items() if name == "agent6_tokens_total") == 1200
