# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The telemetry projection: spans, metrics and logs from one journal, metadata-only by default."""

from __future__ import annotations

import datetime
import json
import pathlib
from typing import Any

import pytest

from agent6 import review_records
from agent6.config import model as config_model
from agent6.harness.review import panel as review_panel
from agent6.sessions import journal, journal_model, journal_tools
from agent6.viewmodel import events as viewmodel_events
from agent6.viewmodel import (
    execution_settings,
    telemetry,
    telemetry_metrics,
    telemetry_records,
)
from tests import review_helpers

_T0 = datetime.datetime(2026, 10, 25, 10, 0, tzinfo=datetime.UTC)


def _ts(seconds: float) -> str:
    return (_T0 + datetime.timedelta(seconds=seconds)).isoformat()


def _journal() -> list[dict[str, Any]]:
    """One execution: a model call, a gated tool, a red gate, a blocking panel, an end."""
    start, panel = review_helpers.panel_rows(block=1)
    return [
        {
            "type": "session.start",
            "ts": _ts(0),
            "mode": "run",
            "user_task": "SECRET TASK",
            "execution_id": "e1",
        },
        {"type": "budget.turn", "ts": _ts(1), "turn": 1},
        {
            "type": "model.call",
            "ts": _ts(1),
            "actor": "worker",
            "model": "m",
            "provider": "p",
            "model_call_id": "c1",
        },
        {
            "type": "model.result",
            "ts": _ts(3),
            "actor": "worker",
            "model": "m",
            "provider": "p",
            "model_call_id": "c1",
            "ok": True,
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_tokens": 2,
            "cache_write_tokens": 0,
            "stop_reason": "tool_use",
        },
        {
            "type": "tool.call",
            "ts": _ts(3),
            "name": "run_command",
            "args_preview": {"argv": ["rm", "-rf", "build"]},
            "call_id": 1,
        },
        {"type": "approval.prompt", "ts": _ts(3), "id": "a1", "prompt": "Run rm?", "call_id": 1},
        {"type": "approval.answer", "ts": _ts(9), "id": "a1", "approved": True, "source": "tui"},
        {
            "type": "tool.result",
            "ts": _ts(10),
            "name": "run_command",
            "ok": True,
            "summary": "exit=0 in 0.1s",
            "call_id": 1,
            "exit_code": 0,
        },
        {"type": "verify.start", "ts": _ts(10), "verify_id": "v1", "command": ["pytest"]},
        {
            "type": "verify.end",
            "ts": _ts(40),
            "verify_id": "v1",
            "command": ["pytest"],
            "exit_code": 1,
            "duration_s": 30.0,
            "tree_before": "t",
            "tree_after": "t",
            "scoped": False,
        },
        {"type": "budget.turn", "ts": _ts(41), "turn": 2},
        {**start, "ts": _ts(42)},
        {**panel, "ts": _ts(45)},
        {
            "type": "budget.update",
            "ts": _ts(50),
            "usd_total": 0.25,
            "usd_own_calls": 0.25,
            "usd_partial": False,
            "plan_observed_points": 3,
            "plan_used_percent": 12,
        },
        {
            "type": "session.stop",
            "ts": _ts(60),
            "reason": "finish_session",
            "last_turn": 2,
            "verification": "failed",
            "tree": "t",
        },
    ]


def _run(
    rows: list[dict[str, Any]], *, capture: telemetry.Capture = "metadata"
) -> tuple[
    telemetry.TelemetryFold, list[telemetry_records.Span], list[telemetry_records.LogRecord]
]:
    fold = telemetry.TelemetryFold("run-AAAAAA", capture=capture)
    spans: list[telemetry_records.Span] = []
    logs: list[telemetry_records.LogRecord] = []
    for row in rows:
        emitted = fold.feed(row)
        spans.extend(emitted.spans)
        logs.extend(emitted.logs)
    closing = fold.close()
    spans.extend(closing.spans)
    return fold, spans, logs


def _review_version(rows: list[dict[str, Any]]) -> int:
    from agent6.viewmodel import review

    view = review.ReviewView()
    for row in rows:
        view = review.apply_event(view, row)
    return view.version


def _op(span: telemetry_records.Span) -> str:
    """Return the span's name; a GenAI span's operation, without its model or tool."""
    return span.name.split(" ", 1)[0]


def _by_name(spans: list[telemetry_records.Span]) -> dict[str, telemetry_records.Span]:
    return {_op(span): span for span in spans}


def _attr(span: telemetry_records.Span | telemetry_records.LogRecord, key: str) -> object:
    return dict(span.attributes).get(key)


def _counter(fold: telemetry.TelemetryFold, name: str, **labels: object) -> float:
    key = (name, tuple(sorted(labels.items())))
    return fold.metrics().counters.get(key, 0.0)  # pyrefly: ignore[no-matching-overload]


def test_a_journal_folds_into_a_deterministic_span_tree() -> None:
    """Each unit of work is a span under its turn; the ids derive from the journal."""
    _fold1, spans, _logs = _run(_journal())
    _fold2, again, _ = _run(_journal())
    assert spans == again
    turns = [s for s in spans if s.name == telemetry_records.SPAN_TURN]
    assert [_attr(t, "agent6.turn") for t in turns] == [1, 2]
    named = _by_name(spans)
    execution = named[telemetry_records.OPERATION_INVOKE_AGENT]
    assert len(execution.trace_id) == 32 and len(execution.span_id) == 16
    assert execution.parent_span_id == "" and {s.trace_id for s in spans} == {execution.trace_id}
    assert all(t.parent_span_id == execution.span_id for t in turns)
    turn_one, turn_two = (t.span_id for t in turns)
    assert named[telemetry_records.OPERATION_CHAT].parent_span_id == turn_one
    assert named[telemetry_records.OPERATION_EXECUTE_TOOL].parent_span_id == turn_one
    assert (
        named[telemetry_records.SPAN_WAIT].parent_span_id
        == named[telemetry_records.OPERATION_EXECUTE_TOOL].span_id
    )
    assert named[telemetry_records.SPAN_VERIFY].parent_span_id == turn_one
    assert named[telemetry_records.SPAN_REVIEW].parent_span_id == turn_two
    assert named[telemetry_records.OPERATION_CHAT].kind == "client"
    assert (
        named[telemetry_records.OPERATION_CHAT].status,
        named[telemetry_records.OPERATION_EXECUTE_TOOL].status,
    ) == (
        "unset",
        "unset",
    )
    assert (
        named[telemetry_records.SPAN_VERIFY].status,
        named[telemetry_records.SPAN_REVIEW].status,
    ) == (
        "error",
        "error",
    )
    assert execution.status == "error" and _attr(execution, "agent6.verification") == "failed"
    assert execution.start_ns == telemetry_records.event_ns(_ts(0))
    assert execution.end_ns == telemetry_records.event_ns(_ts(60))
    assert (
        named[telemetry_records.SPAN_WAIT].end_ns - named[telemetry_records.SPAN_WAIT].start_ns
        == 6_000_000_000
    )
    assert _attr(named[telemetry_records.OPERATION_CHAT], "gen_ai.usage.output_tokens") == 5
    assert _attr(named[telemetry_records.SPAN_VERIFY], "agent6.verify.outcome") == "failed"
    assert _attr(named[telemetry_records.SPAN_REVIEW], "agent6.panel.blocked") is True
    assert _fold1.first_ns == telemetry_records.event_ns(_ts(0))


def test_a_span_that_ends_without_an_error_leaves_its_status_unset() -> None:
    """Every span of a green run read `ok`; the severities of its log records stay INFO."""
    _start, panel = review_helpers.panel_rows()
    rows = _journal()
    for row in rows:
        if row["type"] == "verify.end":
            row["exit_code"] = 0
        elif row["type"] == "review.panel":
            row.update({**panel, "ts": row["ts"]})
        elif row["type"] == "session.stop":
            row["verification"] = "passed"
    _fold, spans, logs = _run(rows)
    assert {_op(span) for span in spans} == {
        telemetry_records.OPERATION_CHAT,
        telemetry_records.OPERATION_EXECUTE_TOOL,
        telemetry_records.OPERATION_INVOKE_AGENT,
        telemetry_records.SPAN_REVIEW,
        telemetry_records.SPAN_TURN,
        telemetry_records.SPAN_VERIFY,
        telemetry_records.SPAN_WAIT,
    }
    assert {span.status for span in spans} == {"unset"}
    assert {log.severity for log in logs} == {"INFO"}


def test_panel_telemetry_counts_distinct_blocking_routes() -> None:
    """Three blocking reviewers on two routes export two routes, not reviewers or findings."""
    finding = review_records.Finding(
        severity="block",
        title="Unsafe input",
        location=review_records.ReviewLocation(
            path="foo.py", side="head", start_line=1, end_line=1
        ),
    )
    result = review_panel.aggregate_verdicts(
        [
            review_records.ReviewVerdict(
                reviewer_index=index,
                focus="security",
                model_route=route,
                findings=(finding,),
            )
            for index, route in enumerate(("m@p1", "m@p1", "m@p2"))
        ],
        review_panel.ReviewContext(diff="--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-old\n+new\n"),
        block_on="model_quorum",
        min_blocking_models=2,
        panel_id="p",
    )
    assert result.blocking_model_count == 2 and len(result.merged_findings) == 1
    rows = _journal()
    for row in rows:
        if row["type"] == "review.panel":
            row["blocking_model_count"] = result.blocking_model_count
    _fold, spans, _logs = _run(rows)
    panel = _by_name(spans)[telemetry_records.SPAN_REVIEW]
    assert _attr(panel, "agent6.panel.blocking_routes") == 2
    assert "agent6.panel.block_findings" not in dict(panel.attributes)


def test_metadata_capture_carries_no_task_arguments_or_commands() -> None:
    """The default export names outcomes and ids, never the task, the argv or the gate command."""
    _fold, spans, logs = _run(_journal())
    text = json.dumps([s.attributes for s in spans] + [(log.body, log.attributes) for log in logs])
    assert "SECRET" not in text and '"rm"' not in text and "pytest" not in text
    assert "agent6.task" not in text and "agent6.tool.args" not in text


def test_content_capture_adds_only_the_capped_excerpts() -> None:
    long_task = "x" * (telemetry_records.CONTENT_CHARS + 50)
    rows = _journal()
    rows[0] = {**rows[0], "user_task": long_task}
    _fold, spans, _logs = _run(rows, capture="content")
    named = _by_name(spans)
    task = _attr(named[telemetry_records.OPERATION_INVOKE_AGENT], "agent6.task")
    assert (
        isinstance(task, str)
        and len(task) == telemetry_records.CONTENT_CHARS
        and task.endswith("…")
    )
    assert "rm" in str(_attr(named[telemetry_records.OPERATION_EXECUTE_TOOL], "agent6.tool.args"))
    assert _attr(named[telemetry_records.OPERATION_EXECUTE_TOOL], "process.exit.code") == 0
    assert _attr(named[telemetry_records.SPAN_VERIFY], "agent6.verify.command") == "pytest"


def test_the_metrics_count_what_the_journal_records() -> None:
    fold, _spans, _logs = _run(_journal())
    assert _counter(fold, "agent6_sessions_total") == 1
    assert _counter(fold, "agent6_executions_total") == 1
    assert _counter(fold, "agent6_tokens_total", model="m", provider="p", type="input") == 10
    assert _counter(fold, "agent6_tokens_total", model="m", provider="p", type="output") == 5
    assert _counter(fold, "agent6_tokens_total", model="m", provider="p", type="cache_read") == 2
    assert _counter(fold, "agent6_tokens_total", model="m", provider="p", type="cache_write") == 0
    assert _counter(fold, "agent6_model_calls_total", model="m", outcome="ok", provider="p") == 1
    assert _counter(fold, "agent6_tool_calls_total", outcome="ok", tool="run_command") == 1
    assert _counter(fold, "agent6_approvals_total", decision="approved", source="tui") == 1
    assert _counter(fold, "agent6_verify_attempts_total", outcome="failed") == 1
    assert _counter(fold, "agent6_findings_total", severity="block") == 1
    assert _counter(fold, "agent6_cost_usd_total") == 0.25
    assert _counter(fold, "agent6_plan_observed_points_total") == 3
    assert (
        _counter(
            fold, "agent6_execution_ends_total", reason="finish_session", verification="failed"
        )
        == 1
    )
    snapshot = fold.metrics()
    assert snapshot.gauges[("agent6_plan_used_ratio", (("provider", "unknown"),))].value == 0.12
    assert snapshot.gauges[("agent6_cost_partial", ())].value == 0.0
    assert snapshot.gauges[("agent6_open_findings", (("severity", "block"),))].value == 1
    verify = snapshot.histograms[("agent6_verify_duration_seconds", ())]
    assert verify.count == 1 and verify.total == 30.0
    assert verify.counts[verify.bounds.index(30.0)] == 1 and sum(verify.counts) == 1
    wait = snapshot.histograms[("agent6_operator_wait_duration_seconds", (("kind", "approval"),))]
    assert wait.count == 1 and wait.total == 6.0


def test_significant_events_become_log_records_on_their_spans() -> None:
    _fold, spans, logs = _run(_journal())
    named = _by_name(spans)
    bodies = {log.body: log for log in logs}
    assert bodies["verify failed"].severity == "ERROR"
    assert bodies["verify failed"].span_id == named[telemetry_records.SPAN_VERIFY].span_id
    assert bodies["review panel blocked"].severity == "WARN"
    assert bodies["approval approved"].span_id == named[telemetry_records.SPAN_WAIT].span_id
    ended = bodies["execution ended: finish_session, gate failed"]
    assert (
        ended.severity == "ERROR"
        and ended.span_id == named[telemetry_records.OPERATION_INVOKE_AGENT].span_id
    )
    assert all(
        log.trace_id == named[telemetry_records.OPERATION_INVOKE_AGENT].trace_id for log in logs
    )


@pytest.mark.parametrize(
    ("reason", "verification", "status", "severity"),
    [
        ("provider_error", "unverified", "error", "ERROR"),
        ("budget_exhausted", "unverified", "unset", "WARN"),
        ("budget_exhausted", "passed", "unset", "WARN"),
        ("budget_exhausted", "failed", "error", "ERROR"),
        ("max_turns", "unverified", "unset", "WARN"),
        ("max_turns", "passed", "unset", "WARN"),
        ("max_turns", "failed", "error", "ERROR"),
        ("crashed", None, "error", "ERROR"),
        ("interrupted", "unverified", "unset", "WARN"),
        ("finish_session", "passed", "unset", "INFO"),
        ("finish_session", "failed", "error", "ERROR"),
        ("finish_session", "unverified", "unset", "INFO"),
        ("answered", "not_applicable", "unset", "INFO"),
        ("finish_planning", "not_applicable", "unset", "INFO"),
        ("silent_finish", "not_applicable", "unset", "INFO"),
        ("silent_finish", "passed", "unset", "INFO"),
        ("undone", None, "unset", "INFO"),
        ("", "unverified", "unset", "INFO"),  # its label is "unknown", which is no failure
    ],
)
def test_an_executions_end_reads_as_its_status_word(
    reason: str, verification: str | None, status: str, severity: str
) -> None:
    """A provider error's end was an unset span and a warning; an answered ask's was a warning.

    A session that ended at its own ceiling was an error; with a red gate it still is one.
    """
    rows: list[dict[str, Any]] = [
        {"type": "session.start", "ts": _ts(0), "execution_id": "e"},
        {"type": "session.stop", "ts": _ts(1), "reason": reason, "verification": verification},
    ]
    _fold, (root,), (ended,) = _run(rows)
    assert (root.status, ended.severity) == (status, severity)


@pytest.mark.parametrize(
    ("reason", "verification", "error_type"),
    [
        ("finish_session", "passed", None),
        ("interrupted", "unverified", None),
        ("finish_session", "failed", "failed"),
        ("finish_session", "timed_out", "timed_out"),
        ("budget_exhausted", "passed", None),
        ("budget_exhausted", "failed", "failed"),
        ("max_turns", "unverified", None),
        ("max_turns", "failed", "failed"),
        ("provider_error", "unverified", "provider_error"),
        ("provider_error", "failed", "provider_error"),
    ],
)
def test_each_error_span_names_its_kind_of_error_and_no_other_span_does(
    reason: str, verification: str, error_type: str | None
) -> None:
    """A gate that did not pass, a blocked panel and a failed execution were errors of no type."""
    rows: list[dict[str, Any]] = [
        {"type": "session.start", "execution_id": "e"},
        {"type": "budget.turn", "turn": 1},
        {"type": "approval.prompt", "id": "a"},
        {"type": "approval.answer", "id": "a", "approved": False, "source": "tui"},
    ]
    for key, ok in (("c1", True), ("c2", False)):
        call = {"model_call_id": key, "model": "m", "provider": "p"}
        rows += [{"type": "model.call", **call}, {"type": "model.result", **call, "ok": ok}]
    commands: tuple[dict[str, Any], ...] = (
        {"ok": True, "exit_code": 0},
        {"ok": True, "exit_code": 2},
        {"ok": True, "exit_code": 143, "stopped_by_operator": True},
        {"ok": False},
    )
    for call_id, result in enumerate(commands):
        call = {"name": "run_command", "call_id": call_id}
        rows += [{"type": "tool.call", **call}, {"type": "tool.result", **call, **result}]
    gates = {
        "passed": 0,
        "failed": 1,
        "timed_out": 124,
        "interrupted": -2,
        "unavailable": 127,
        "denied": None,
    }
    for outcome, code in gates.items():
        attempt = {"verify_id": outcome, "outcome": outcome, "exit_code": code}
        rows += [{"type": "verify.start", **attempt}, {"type": "verify.end", **attempt}]
    rows += [*review_helpers.panel_rows(), *review_helpers.panel_rows(block=1)]
    rows.append({"type": "tool.call", "name": "read_file", "call_id": "left open"})
    rows.append({"type": "session.stop", "reason": reason, "verification": verification})
    _fold, spans, _logs = _run([{**row, "ts": _ts(i)} for i, row in enumerate(rows)])
    assert [(_op(span), span.status, _attr(span, "error.type")) for span in spans] == [
        ("agent6.wait", "unset", None),
        ("chat", "unset", None),
        ("chat", "error", "_OTHER"),
        ("execute_tool", "unset", None),
        ("execute_tool", "error", "2"),
        ("execute_tool", "unset", None),
        ("execute_tool", "error", "_OTHER"),
        ("agent6.verify", "unset", None),
        ("agent6.verify", "error", "failed"),
        ("agent6.verify", "error", "timed_out"),
        ("agent6.verify", "error", "interrupted"),
        ("agent6.verify", "error", "unavailable"),
        ("agent6.verify", "error", "denied"),
        ("agent6.review_panel", "unset", None),
        ("agent6.review_panel", "error", "blocked"),
        ("execute_tool", "unset", None),
        ("agent6.turn", "unset", None),
        ("invoke_agent", "error" if error_type else "unset", error_type),
    ]


@pytest.mark.parametrize(
    ("key", "severity"),
    [("models.worker.verify", "WARN"), ("models.planner.verify", "INFO")],
)
def test_an_unverified_finish_exits_by_the_worker_setting_of_its_own_execution(
    key: str, severity: str
) -> None:
    """Another role's setting, or an earlier execution's, would log the wrong severity."""
    setting = {"key": key, "value": "finish", "source": "global"}
    stop = {"type": "session.stop", "reason": "finish_session", "verification": "unverified"}
    rows: list[dict[str, Any]] = [
        {"type": "session.start", "mode": "run", "execution_id": "e1"},
        {"type": "execution.settings", "settings": [setting]},
        stop,
        {"type": "session.resume", "mode": "run", "execution_id": "e2"},
        {"type": "execution.settings", "settings": []},
        stop,
    ]
    _fold, _spans, logs = _run([{**row, "ts": _ts(i)} for i, row in enumerate(rows)])
    ends = [log.severity for log in logs if log.body.startswith("execution ended")]
    assert ends == [severity, "INFO"]


def test_an_end_is_logged_before_its_edits_read_uncommitted() -> None:
    """The journal says that edits are stranded only after the end, and no record waits for it."""
    rows: list[dict[str, Any]] = [
        {"type": "session.start", "execution_id": "e"},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        {"type": "session.stranded"},
    ]
    _fold, _spans, logs = _run([{**row, "ts": _ts(i)} for i, row in enumerate(rows)])
    assert [(log.severity, log.body) for log in logs] == [
        ("INFO", "execution ended: finish_session, gate passed"),
        ("WARN", "edits left uncommitted"),
    ]


def test_a_failed_executions_error_type_is_its_bounded_end_reason() -> None:
    """The raw reason as the type would give a collector a value for each reason ever journaled."""
    rows: list[dict[str, Any]] = []
    for i in range(telemetry_metrics.LABEL_VALUES + 1):
        rows.append({"type": "session.resume", "ts": _ts(i), "execution_id": f"e{i}"})
        rows.append({"type": "session.stop", "ts": _ts(i), "reason": f"failure_{i}"})
    _fold, spans, _logs = _run(rows)
    types = [_attr(span, "error.type") for span in spans]
    assert types == [_attr(span, "agent6.end.reason") for span in spans]
    assert (types[0], types[-1]) == ("failure_0", "other")


def test_what_follows_an_end_still_folds_against_it() -> None:
    """The settled budget reading, the stranded notice and a disposition land after session.stop."""
    start, panel = review_helpers.panel_rows(block=1)
    rows = [
        *_journal(),
        {
            "type": "budget.update",
            "ts": _ts(61),
            "usd_total": 0.40,
            "usd_own_calls": 0.40,
            "plan_observed_points": 5,
        },
        {"type": "session.stranded", "ts": _ts(62)},
        {
            "type": "review.finding.resolved",
            "ts": _ts(300),
            "finding_id": "f0",
            "request_id": "r1",
            "source": "cli",
            "version": _review_version(_journal()) + 1,
            "resolution": {"disposition": "wont_fix", "reason": "known"},
        },
        {"type": "budget.turn", "ts": _ts(301), "turn": 3},  # nothing after an end opens work
    ]
    fold, spans, logs = _run(rows)
    assert _counter(fold, "agent6_cost_usd_total") == 0.40
    assert _counter(fold, "agent6_plan_observed_points_total") == 5
    root = _by_name(spans)[telemetry_records.OPERATION_INVOKE_AGENT]
    bodies = {log.body: log for log in logs}
    assert bodies["edits left uncommitted"].span_id == root.span_id
    resolved = bodies["finding resolved"]
    assert resolved.span_id == root.span_id and _attr(resolved, "agent6.disposition") == "wont_fix"
    assert fold.metrics().gauges[("agent6_open_findings", (("severity", "block"),))].value == 0
    assert [s.name for s in spans].count(telemetry_records.SPAN_TURN) == 2
    assert start["type"] == "review.start" and panel["type"] == "review.panel"


def test_each_providers_plan_reading_is_its_own_series() -> None:
    """A budget row carries one provider's reading; unlabelled, the last row hid the other's."""
    rows: list[dict[str, Any]] = [
        {"type": "session.start", "ts": _ts(0), "execution_id": "e"},
        *(
            {
                "type": "budget.update",
                "ts": _ts(second),
                "usd_total": 0.0,
                "usd_own_calls": 0.0,
                "account": {"provider": provider, "used_percent": used},
            }
            for second, (provider, used) in enumerate((("a", 10), ("b", 70), ("a", 40)), start=1)
        ),
    ]
    fold, _spans, _logs = _run(rows)
    gauges = fold.metrics().gauges
    assert gauges[("agent6_plan_used_ratio", (("provider", "a"),))].value == 0.4
    assert gauges[("agent6_plan_used_ratio", (("provider", "b"),))].value == 0.7


def test_a_budget_row_without_the_unpriced_flag_leaves_the_reading() -> None:
    """A row that did not state the flag cleared the session's unpriced-spend reading."""
    rows: list[dict[str, Any]] = [
        {"type": "session.start", "ts": _ts(0), "execution_id": "e"},
        {"type": "budget.update", "ts": _ts(1), "usd_total": 0.1, "usd_partial": True},
        {"type": "budget.update", "ts": _ts(2), "usd_total": 0.2},
    ]
    fold, _spans, _logs = _run(rows)
    partial = fold.metrics().gauges[("agent6_cost_partial", ())]
    assert (partial.value, partial.at_ns) == (1.0, telemetry_records.event_ns(_ts(1)))


def test_the_ask_repls_repeated_starts_share_one_cumulative_tracker() -> None:
    """A second `session.start` on one journal restarts nothing: only a resume banks the spend."""
    rows = [
        {"type": "session.start", "ts": _ts(0), "mode": "ask", "execution_id": "q1"},
        {"type": "budget.update", "ts": _ts(1), "usd_total": 0.10, "usd_own_calls": 0.10},
        {"type": "session.stop", "ts": _ts(2), "reason": "answered"},
        {"type": "session.start", "ts": _ts(3), "mode": "ask", "execution_id": "q2"},
        {"type": "budget.update", "ts": _ts(4), "usd_total": 0.15, "usd_own_calls": 0.15},
        {"type": "session.stop", "ts": _ts(5), "reason": "answered"},
    ]
    fold, spans, _logs = _run(rows)
    assert _counter(fold, "agent6_cost_usd_total") == 0.15
    assert len({s.trace_id for s in spans}) == 2


def test_a_resume_opens_a_second_trace_and_restarts_the_spend_baseline() -> None:
    """Creation, resume and end events fold into one session with two executions."""
    rows = [
        *_journal(),
        {"type": "session.resume", "ts": _ts(100), "execution_id": "e2", "turn": 2},
        {
            "type": "budget.update",
            "ts": _ts(110),
            "usd_total": 0.10,
            "usd_own_calls": 0.10,
            "usd_partial": True,
        },
        {
            "type": "session.stop",
            "ts": _ts(120),
            "reason": "finish_session",
            "verification": "passed",
        },
    ]
    fold, spans, _logs = _run(rows)
    executions = [s for s in spans if s.name == telemetry_records.OPERATION_INVOKE_AGENT]
    assert len({s.trace_id for s in executions}) == 2
    assert [s.status for s in executions] == ["error", "unset"]
    assert _attr(executions[1], "agent6.execution.kind") == "resume"
    assert _attr(executions[1], "agent6.mode") == "run"
    assert _counter(fold, "agent6_cost_usd_total") == 0.35
    assert fold.metrics().gauges[("agent6_cost_partial", ())].value == 1.0
    assert _counter(fold, "agent6_executions_total") == 2
    assert _counter(fold, "agent6_sessions_total") == 1


def test_work_still_open_at_the_end_or_the_close_reads_incomplete() -> None:
    """An unanswered tool at the end, and a journal that stops mid-turn, keep real bounds."""
    rows = _journal()
    ended = [row for row in rows if row["type"] not in ("tool.result", "approval.answer")]
    _fold, spans, _logs = _run(ended)
    named = _by_name(spans)
    assert _attr(named[telemetry_records.OPERATION_EXECUTE_TOOL], "agent6.incomplete") is True
    assert named[telemetry_records.OPERATION_EXECUTE_TOOL].status == "unset"
    assert named[telemetry_records.OPERATION_EXECUTE_TOOL].end_ns == telemetry_records.event_ns(
        _ts(60)
    )
    assert _attr(named[telemetry_records.SPAN_WAIT], "agent6.incomplete") is True
    crashed = rows[:5]  # ends after the tool call
    _fold, spans, _logs = _run(crashed)
    named = _by_name(spans)
    assert _attr(named[telemetry_records.OPERATION_INVOKE_AGENT], "agent6.incomplete") is True
    assert named[telemetry_records.OPERATION_INVOKE_AGENT].status == "unset"
    assert named[telemetry_records.OPERATION_INVOKE_AGENT].end_ns == telemetry_records.event_ns(
        _ts(3)
    )
    assert _attr(named[telemetry_records.SPAN_TURN], "agent6.incomplete") is True
    fold, spans, _logs = _run(_journal())
    assert (
        fold.close() == telemetry_records.Emitted()
    )  # an ended execution has nothing to close twice


def test_turn_zero_and_a_failed_tool_read_as_the_journal_means_them() -> None:
    """The harness's pre-turn work opens no turn span; a failed dispatch counts as an error."""
    rows = [
        {"type": "session.start", "ts": _ts(0), "execution_id": "e"},
        {"type": "verify.requested", "ts": _ts(1), "turn": 0},
        {"type": "tool.call", "ts": _ts(2), "name": "read_file", "call_id": 1, "turn": 1},
        {"type": "tool.result", "ts": _ts(3), "name": "read_file", "ok": False, "call_id": 1},
        {
            "type": "session.stop",
            "ts": _ts(4),
            "reason": "finish_session",
            "verification": "passed",
        },
    ]
    fold, spans, _logs = _run(rows)
    assert [_attr(s, "agent6.turn") for s in spans if s.name == telemetry_records.SPAN_TURN] == [1]
    assert _counter(fold, "agent6_tool_calls_total", outcome="error", tool="read_file") == 1


@pytest.mark.parametrize(
    ("result", "status", "error_type", "outcome"),
    [
        ({"ok": True, "exit_code": 0}, "unset", None, "ok"),
        ({"ok": True, "exit_code": 1}, "error", "1", "error"),
        ({"ok": True, "exit_code": 1, "stopped_by_operator": True}, "unset", None, "ok"),
        ({"ok": False}, "error", "_OTHER", "error"),
        ({"ok": True, "exit_code": None, "background_id": "bg1"}, "unset", None, "ok"),
    ],
    ids=["exit 0", "exit 1", "stopped by the operator", "refused", "handed back"],
)
def test_a_command_that_exits_non_zero_is_an_error(
    result: dict[str, Any], status: str, error_type: str | None, outcome: str
) -> None:
    """A failed command was no error: the row's `ok` says only that the handler returned."""
    rows: list[dict[str, Any]] = [
        {"type": "session.start", "ts": _ts(0), "execution_id": "e"},
        {"type": "tool.call", "ts": _ts(1), "name": "run_command", "call_id": 1},
        {"type": "tool.result", "ts": _ts(2), "name": "run_command", "call_id": 1, **result},
        {"type": "session.stop", "ts": _ts(3), "reason": "finish_session"},
    ]
    fold, spans, _logs = _run(rows)
    span = _by_name(spans)[telemetry_records.OPERATION_EXECUTE_TOOL]
    assert (span.status, _attr(span, "error.type")) == (status, error_type)
    assert _attr(span, "process.exit.code") == result.get("exit_code")
    assert _attr(span, "agent6.ok") is result["ok"]
    assert _counter(fold, "agent6_tool_calls_total", outcome=outcome, tool="run_command") == 1


def _backgrounded() -> list[dict[str, Any]]:
    """One turn whose command, called at second 2, was handed back as `bg1` at second 12."""
    call = {"name": "run_command", "call_id": 1}
    return [
        {"type": "session.start", "ts": _ts(0), "execution_id": "e"},
        {"type": "budget.turn", "ts": _ts(1), "turn": 1},
        {"type": "tool.call", "ts": _ts(2), **call},
        {"type": "command.backgrounded", "ts": _ts(12), "background_id": "bg1"},
        {"type": "tool.result", "ts": _ts(12), **call, "ok": True, "background_id": "bg1"},
    ]


@pytest.mark.parametrize("after_stop", [False, True])
@pytest.mark.parametrize(
    ("state", "exit_code", "duration_s", "status", "attributes"),
    [
        ("exited", 0, 18.0, "unset", {"process.exit.code": 0}),
        ("exited", 1, 18.0, "error", {"process.exit.code": 1, "error.type": "1"}),
        ("stopped", 137, 18.0, "unset", {"process.exit.code": 137}),
        ("died", None, 18.0, "error", {"error.type": "died"}),
        (
            "exited",
            0,
            None,
            "unset",
            {"process.exit.code": 0, "agent6.background.watched": False},
        ),
    ],
    ids=["exit 0", "exit 1", "stopped", "died", "seen late"],
)
def test_a_background_command_is_a_span_from_its_call_to_its_end(
    state: str,
    exit_code: int | None,
    duration_s: float | None,
    status: str,
    attributes: dict[str, object],
    after_stop: bool,
) -> None:
    """A background test run that failed left no error; closing the run ends its last jobs."""
    end = {
        "type": "command.ended",
        "ts": _ts(20),
        "background_id": "bg1",
        "state": state,
        "exit_code": exit_code,
        "duration_s": duration_s,
        "detail": "",
    }
    stop = {"type": "session.stop", "ts": _ts(19 if after_stop else 21), "reason": "answered"}
    rows = [*_backgrounded(), *([stop, end] if after_stop else [end, stop])]
    _fold, spans, logs = _run(rows)
    named = _by_name(spans)
    root, job = (
        named[telemetry_records.OPERATION_INVOKE_AGENT],
        named[telemetry_records.SPAN_BACKGROUND_COMMAND],
    )
    assert dict(job.attributes) == {
        "agent6.background.id": "bg1",
        "agent6.background.state": state,
        **attributes,
    }
    assert job.status == status
    assert (job.trace_id, job.parent_span_id) == (root.trace_id, root.span_id)
    assert (job.start_ns, job.end_ns) == tuple(
        telemetry_records.event_ns(_ts(second)) for second in (2, 20)
    )
    assert len({span.span_id for span in spans}) == len(spans) == 4
    assert not any(_attr(span, "agent6.incomplete") for span in spans)
    assert root.end_ns == telemetry_records.event_ns(stop["ts"])
    assert [log.body for log in logs] == ["execution ended: answered, gate unverified"]
    assert _run(rows)[1] == spans


@pytest.mark.parametrize("stopped", [True, False])
def test_a_background_command_without_a_recorded_end_closes_incomplete(stopped: bool) -> None:
    """A killed agent6 records no end of its jobs, also when the execution had ended."""
    rows = [
        *_backgrounded(),
        *([{"type": "session.stop", "ts": _ts(19), "reason": "answered"}] if stopped else []),
        {"type": "budget.update", "ts": _ts(20), "usd_total": 0.0},
    ]
    fold, spans, _logs = _run(rows)
    named = _by_name(spans)
    job = named[telemetry_records.SPAN_BACKGROUND_COMMAND]
    assert dict(job.attributes) == {"agent6.background.id": "bg1", "agent6.incomplete": True}
    assert job.status == "unset" and job.end_ns == telemetry_records.event_ns(_ts(20))
    root = named[telemetry_records.OPERATION_INVOKE_AGENT]
    assert _attr(root, "agent6.incomplete") is (None if stopped else True)
    assert len(spans) == 4 and fold.close() == telemetry_records.Emitted()
    # The next execution closes what the one before it left, and an unknown job's end is no span.
    late = {"type": "command.ended", "ts": _ts(31), "background_id": "bg1", "state": "exited"}
    resume = {"type": "session.resume", "ts": _ts(30), "execution_id": "e2"}
    _fold, resumed, _logs = _run([*rows, resume, late])
    (job,) = [s for s in resumed if s.name == telemetry_records.SPAN_BACKGROUND_COMMAND]
    assert _attr(job, "agent6.incomplete") is True
    assert job.end_ns == telemetry_records.event_ns(_ts(30))


@pytest.mark.parametrize("recorded", [True, False, "True", "False", None])
@pytest.mark.parametrize("kind", ["model", "tool"])
def test_a_result_is_ok_where_the_views_read_it_as_ok(kind: str, recorded: object) -> None:
    """A tool result whose `ok` was missing or the text "False" counted as a success."""
    result = {
        "type": f"{kind}.result",
        "ts": _ts(2),
        **({} if recorded is None else {"ok": recorded}),
    }
    rows: list[dict[str, Any]] = [
        {"type": "session.start", "ts": _ts(0), "execution_id": "e"},
        {"type": f"{kind}.call", "ts": _ts(1)},
        result,
    ]
    view = viewmodel_events.parse_event(result)
    assert isinstance(view, journal_model.ModelResult | journal_tools.ToolResult)
    fold, spans, _logs = _run(rows)
    span = next(s for s in spans if _attr(s, "agent6.ok") is not None)
    assert _attr(span, "agent6.ok") is view.ok
    assert span.status == ("unset" if view.ok else "error")
    counted = [
        dict(labels)["outcome"]
        for name, labels in fold.metrics().counters
        if name == f"agent6_{kind}_calls_total"
    ]
    assert counted == ["ok" if view.ok else "error"]


def test_a_journal_without_pairing_ids_pairs_only_what_is_certain() -> None:
    """Without `model_call_id` and `call_id`, one open call pairs with a result; two do not."""
    golden = pathlib.Path(__file__).parent / "data" / "golden_session_logs.jsonl"
    rows: list[dict[str, Any]] = []
    for line in golden.read_text(encoding="utf-8").splitlines():
        try:
            parsed = json.loads(line)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            rows.append(parsed)
    fold, spans, _logs = _run(rows)
    calls = [s for s in spans if _op(s) == telemetry_records.OPERATION_CHAT]
    assert len(calls) == 2 and all(_attr(s, "agent6.ok") is not None for s in calls)
    tools = [s for s in spans if _op(s) == telemetry_records.OPERATION_EXECUTE_TOOL]
    assert len(tools) == 4 and all(_attr(s, "agent6.incomplete") is None for s in tools)
    concurrent = [
        {"type": "session.start", "ts": _ts(0), "execution_id": "e"},
        {"type": "model.call", "ts": _ts(1), "actor": "reviewer:a", "model": "m", "provider": "p"},
        {"type": "model.call", "ts": _ts(1), "actor": "reviewer:b", "model": "m", "provider": "p"},
        {
            "type": "model.result",
            "ts": _ts(2),
            "actor": "reviewer:b",
            "ok": True,
            "input_tokens": 7,
        },
        {
            "type": "session.stop",
            "ts": _ts(3),
            "reason": "finish_session",
            "verification": "passed",
        },
    ]
    fold, spans, _logs = _run(concurrent)
    calls = [s for s in spans if _op(s) == telemetry_records.OPERATION_CHAT]
    assert all(_attr(s, "agent6.incomplete") is True for s in calls)
    unattributed = _counter(
        fold, "agent6_tokens_total", model="unattributed", provider="unattributed", type="input"
    )
    assert unattributed == 7


def test_free_labels_stop_at_the_bound() -> None:
    rows: list[dict[str, Any]] = [{"type": "session.start", "ts": _ts(0), "execution_id": "e"}]
    for i in range(telemetry_metrics.LABEL_VALUES + 5):
        rows.append(
            {
                "type": "model.call",
                "ts": _ts(i),
                "actor": "worker",
                "model": f"m{i}",
                "provider": "p",
                "model_call_id": f"c{i}",
            }
        )
        rows.append(
            {
                "type": "model.result",
                "ts": _ts(i),
                "model_call_id": f"c{i}",
                "ok": True,
                "input_tokens": 1,
            }
        )
    fold, _spans, _logs = _run(rows)
    models = {
        dict(key[1])["model"]
        for key in fold.metrics().counters
        if key[0] == "agent6_model_calls_total"
    }
    assert len(models) == telemetry_metrics.LABEL_VALUES + 1 and "other" in models
    assert (
        _counter(fold, "agent6_model_calls_total", model="other", outcome="ok", provider="p") == 5
    )


def test_merged_snapshots_add_counts_and_keep_the_newest_reading() -> None:
    """A reading's time picks the winner, not the snapshot's place in the merge."""
    reading = telemetry_metrics.Reading
    one = telemetry_metrics.MetricsSnapshot(
        {("agent6_sessions_total", ()): 1.0},
        {
            ("agent6_plan_used_ratio", (("provider", "a"),)): reading(0.1, 30),
            ("agent6_plan_used_ratio", (("provider", "b"),)): reading(0.7, 10),
            ("agent6_open_findings", (("severity", "block"),)): reading(1, 10),
        },
        {
            ("agent6_verify_duration_seconds", ()): telemetry_metrics.Histogram(
                (1.0,), (1, 0), 0.5, 1
            )
        },
    )
    two = telemetry_metrics.MetricsSnapshot(
        {("agent6_sessions_total", ()): 1.0},
        {
            ("agent6_plan_used_ratio", (("provider", "a"),)): reading(0.4, 20),
            ("agent6_plan_used_ratio", (("provider", "b"),)): reading(0.2, 20),
            ("agent6_open_findings", (("severity", "block"),)): reading(2, 20),
        },
        {
            ("agent6_verify_duration_seconds", ()): telemetry_metrics.Histogram(
                (1.0,), (0, 1), 9.0, 1
            )
        },
    )
    merged = telemetry_metrics.merge_snapshots([one, two])
    assert merged.counters[("agent6_sessions_total", ())] == 2.0
    assert merged.gauges[("agent6_plan_used_ratio", (("provider", "a"),))] == reading(0.1, 30)
    assert merged.gauges[("agent6_plan_used_ratio", (("provider", "b"),))] == reading(0.2, 20)
    assert merged.gauges[("agent6_open_findings", (("severity", "block"),))] == reading(3, 20)
    histogram = merged.histograms[("agent6_verify_duration_seconds", ())]
    assert (histogram.counts, histogram.total, histogram.count) == ((1, 1), 9.5, 2)


def test_a_reading_older_than_the_one_held_leaves_the_session_gauge() -> None:
    """A session's out-of-order reading replaced its newer one before the merge compared times."""
    meter = telemetry_metrics.Meter()
    meter.gauge("agent6_plan_used_ratio", 0.7, 30, provider="p")
    meter.gauge("agent6_plan_used_ratio", 0.1, 10, provider="p")
    meter.gauge("agent6_open_findings", 3, 30, severity="block")
    meter.gauge("agent6_open_findings", 1, 10, severity="block")
    gauges = meter.snapshot().gauges
    reading = telemetry_metrics.Reading
    assert gauges[("agent6_plan_used_ratio", (("provider", "p"),))] == reading(0.7, 30)
    assert gauges[("agent6_open_findings", (("severity", "block"),))] == reading(1, 10)


def test_event_ns_keeps_microseconds_exactly() -> None:
    assert (
        telemetry_records.event_ns("2026-10-25T10:00:00.123456+00:00") == 1_792_922_400_123_456_000
    )
    assert telemetry_records.event_ns("2026-10-25T10:00:00") == telemetry_records.event_ns(
        "2026-10-25T10:00:00+00:00"
    )
    assert telemetry_records.event_ns(1.5) == 1_500_000_000
    assert (
        telemetry_records.event_ns("yesterday") is None and telemetry_records.event_ns(True) is None
    )


def test_attempts_count_their_own_tokens_under_one_model_call_span() -> None:
    """Two attempts of one call make one span; each attempt counts once, the result not again."""
    rows = _journal()
    call = next(row for row in rows if row["type"] == "model.call")
    result = next(row for row in rows if row["type"] == "model.result")
    at = rows.index(result)
    identity = {k: call[k] for k in ("actor", "model", "provider", "model_call_id")}
    attempts = [
        {
            "type": "model.attempt",
            "ts": result["ts"],
            **identity,
            "attempt": 1,
            "ok": False,
            "input_tokens": 10,
            "output_tokens": 0,
            "error": "busy",
        },
        {
            "type": "model.attempt",
            "ts": result["ts"],
            **identity,
            "attempt": 2,
            "ok": True,
            "input_tokens": 10,
            "output_tokens": 5,
        },
    ]
    rows[at:at] = attempts
    fold, spans, _logs = _run(rows)
    named = _by_name(spans)
    assert _counter(fold, "agent6_tokens_total", model="m", provider="p", type="input") == 20
    assert _counter(fold, "agent6_tokens_total", model="m", provider="p", type="output") == 5
    assert _counter(fold, "agent6_model_calls_total", model="m", outcome="ok", provider="p") == 1
    assert _attr(named[telemetry_records.OPERATION_CHAT], "agent6.attempts") == 2
    assert sum(_op(span) == telemetry_records.OPERATION_CHAT for span in spans) == 1


def test_execution_model_and_tool_spans_follow_the_genai_conventions() -> None:
    """Spans are named `invoke_agent`, `chat {model}` and `execute_tool {tool}`, as the spec does.

    The convention's input count takes the cached tokens in; the journal's is the fresh part.
    """
    rows: list[dict[str, Any]] = [
        {"type": "session.start", "ts": _ts(0), "execution_id": "e"},
        {
            "type": "model.call",
            "ts": _ts(1),
            "actor": "worker",
            "model": "m",
            "provider": "p",
            "model_call_id": "c1",
        },
        {
            "type": "model.result",
            "ts": _ts(2),
            "actor": "worker",
            "ok": True,
            "model_call_id": "c1",
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_tokens": 30,
            "cache_write_tokens": 2,
            "stop_reason": "tool_use",
            "served_model": "m-2026-10-01",
        },
        {
            "type": "tool.call",
            "ts": _ts(3),
            "name": "read_file",
            "call_id": 1,
            "provider_tool_call_id": "call_abc",
        },
        {"type": "tool.result", "ts": _ts(4), "name": "read_file", "call_id": 1, "ok": True},
        {"type": "tool.call", "ts": _ts(4), "name": "apply_edit", "call_id": 2},
        {"type": "tool.result", "ts": _ts(5), "name": "apply_edit", "call_id": 2, "ok": False},
        {
            "type": "model.call",
            "ts": _ts(5),
            "actor": "worker",
            "model": "m",
            "provider": "p",
            "model_call_id": "c2",
        },
        {
            "type": "model.result",
            "ts": _ts(6),
            "actor": "worker",
            "ok": False,
            "model_call_id": "c2",
        },
        {"type": "session.stop", "ts": _ts(7), "reason": "provider_error"},
    ]
    _fold, spans, logs = _run(rows)
    (root,) = (s for s in spans if s.name == "invoke_agent")
    ok_call, failed_call = (s for s in spans if s.name == "chat m")
    (tool,) = (s for s in spans if s.name == "execute_tool read_file")
    (failed_tool,) = (s for s in spans if s.name == "execute_tool apply_edit")
    assert (root.kind, ok_call.kind, tool.kind) == ("internal", "client", "internal")
    assert dict(root.attributes) == {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.conversation.id": "run-AAAAAA",
        "agent6.session.id": "run-AAAAAA",
        "agent6.execution.id": "e",
        "agent6.execution.kind": "start",
        "agent6.end.reason": "provider_error",
        "agent6.verification": "unverified",
        "error.type": "provider_error",
    }
    assert dict(ok_call.attributes) == {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "p",
        "gen_ai.request.model": "m",
        "gen_ai.conversation.id": "run-AAAAAA",
        "agent6.provider": "p",
        "agent6.actor": "worker",
        "agent6.ok": True,
        "gen_ai.usage.input_tokens": 42,
        "gen_ai.usage.output_tokens": 5,
        "gen_ai.usage.cache_read.input_tokens": 30,
        "gen_ai.usage.cache_write.input_tokens": 2,
        "gen_ai.response.finish_reasons": ("tool_use",),
        "gen_ai.response.model": "m-2026-10-01",
    }
    assert dict(tool.attributes) == {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": "read_file",
        "gen_ai.tool.call.id": "call_abc",
        "agent6.ok": True,
    }
    assert (failed_tool.status, _attr(failed_tool, "error.type")) == ("error", "_OTHER")
    assert _attr(failed_call, "error.type") == "_OTHER"
    assert _attr(failed_call, "gen_ai.usage.input_tokens") is None
    assert _attr(failed_call, "gen_ai.response.model") is None
    (failure,) = (log for log in logs if log.body == "model call failed")
    assert dict(failure.attributes) == {
        "gen_ai.request.model": "m",
        "gen_ai.provider.name": "p",
        "agent6.provider": "p",
    }


def _failed_call(entry: dict[str, Any] | None) -> list[dict[str, Any]]:
    """One failed call through provider `p`, after the settings row its config entry records."""
    settings: list[dict[str, Any]] = []
    if entry is not None:
        config = config_model.Config.model_validate({"providers": {"p": entry}})
        observed = execution_settings.observations(config, None)
        event = journal.ExecutionSettings(execution_id="e", settings=observed)
        settings = [{"type": event.TYPE, "ts": _ts(0), **event.model_dump(mode="json")}]
    call = {"model": "m", "provider": "p", "model_call_id": "c"}
    return [
        *settings,
        {"type": "model.call", "ts": _ts(1), "actor": "worker", **call},
        {"type": "model.result", "ts": _ts(2), "model_call_id": "c", "ok": False},
    ]


_AZURE = {"backend": "openai", "deployment": "azure", "extra_query": {"api-version": "1"}}
_VERTEX = {"backend": "anthropic", "deployment": "vertex"}


@pytest.mark.parametrize(
    ("entry", "name"),
    [
        ({"backend": "claude_code"}, "anthropic"),
        ({"backend": "anthropic"}, "anthropic"),
        ({"backend": "openai", "base_url": "https://api.anthropic.com/v1"}, "anthropic"),
        ({"backend": "chatgpt"}, "openai"),
        ({"backend": "openai"}, "openai"),
        ({"backend": "responses", "base_url": "https://api.openai.com/v1"}, "openai"),
        (
            {**_AZURE, "base_url": "https://r.openai.azure.com/openai/deployments"},
            "azure.ai.openai",
        ),
        ({**_AZURE, "base_url": "https://api.openai.com/v1"}, "azure.ai.openai"),
        ({**_VERTEX, "base_url": "https://aiplatform.googleapis.com/v1"}, "gcp.vertex_ai"),
        ({**_VERTEX, "base_url": "https://api.anthropic.com/v1"}, "gcp.vertex_ai"),
        (
            {
                "backend": "anthropic",
                "base_url": "https://bedrock-runtime.eu-west-1.amazonaws.com/anthropic/v1",
            },
            "aws.bedrock",
        ),
        ({"backend": "anthropic", "base_url": "https://gateway.example/v1"}, "p"),
        ({"backend": "openai", "base_url": "https://openrouter.ai/api/v1"}, "p"),
        ({"backend": "openai", "base_url": "http://localhost:11434/v1"}, "p"),
        (None, "p"),
    ],
    ids=[
        "claude_code",
        "anthropic",
        "anthropic's openai endpoint",
        "chatgpt",
        "openai",
        "openai responses",
        "azure",
        "azure outranks the host",
        "vertex",
        "vertex outranks the host",
        "bedrock",
        "gateway",
        "openrouter",
        "ollama",
        "no settings row",
    ],
)
def test_a_model_call_names_its_provider_as_the_convention_does(
    entry: dict[str, Any] | None, name: str
) -> None:
    """`gen_ai.provider.name` held the configured name; `agent6.provider` and the label keep it."""
    start = {"type": "session.start", "ts": _ts(0), "execution_id": "e"}
    fold, spans, logs = _run([start, *_failed_call(entry)])
    call = _by_name(spans)[telemetry_records.OPERATION_CHAT]
    (failure,) = (log for log in logs if log.body == "model call failed")
    for record in (call, failure):
        assert _attr(record, "gen_ai.provider.name") == name
        assert _attr(record, "agent6.provider") == "p"
    failed = _counter(fold, "agent6_model_calls_total", model="m", outcome="error", provider="p")
    assert failed == 1


def test_a_resume_names_a_provider_from_its_own_settings() -> None:
    """An entry can change between executions, so an earlier execution's rows name nothing."""
    rows = [
        {"type": "session.start", "ts": _ts(0), "execution_id": "e1"},
        *_failed_call({"backend": "claude_code"}),
        {"type": "session.resume", "ts": _ts(3), "execution_id": "e2"},
        *_failed_call(None),
        {"type": "session.resume", "ts": _ts(4), "execution_id": "e3"},
        *_failed_call({"backend": "chatgpt"}),
    ]
    _fold, spans, _logs = _run(rows)
    calls = [s for s in spans if _op(s) == telemetry_records.OPERATION_CHAT]
    names = [_attr(call, "gen_ai.provider.name") for call in calls]
    assert names == ["anthropic", "p", "openai"]


def test_an_old_mixed_total_is_not_attributed_to_the_sessions_calls() -> None:
    fold, _, _ = _run(
        [
            {"type": "session.start", "ts": _ts(0), "execution_id": "e"},
            {"type": "budget.update", "ts": _ts(1), "usd_total": 9, "usd_settled_children": 2},
            {"type": "budget.update", "ts": _ts(2), "usd_total": 20, "usd_own_calls": 0.25},
        ]
    )
    assert _counter(fold, "agent6_cost_usd_total") == 0.25
