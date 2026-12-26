# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A child's execution shares the trace of the execution that launched it."""

from __future__ import annotations

import dataclasses
from typing import Any

from agent6.viewmodel import telemetry, telemetry_records
from tests.unit import test_telemetry_fold as fold_tests

_PARENT = ("run-p", "p1")
_CHILD = ("run-p-p1-l1", "c1")
_REVIEWER = ("run-p-p1-l1-p1-l1", "r1")


@dataclasses.dataclass(frozen=True)
class _Exported:
    """What one execution's journal rows completed; `root` is its `invoke_agent` span."""

    spans: list[telemetry_records.Span]
    logs: list[telemetry_records.LogRecord]

    @property
    def root(self) -> telemetry_records.Span:
        (root,) = [s for s in self.spans if s.name == telemetry_records.OPERATION_INVOKE_AGENT]
        return root

    @property
    def launched_by(self) -> tuple[object, object]:
        named = dict(self.root.attributes)
        return named.get("agent6.parent.session.id"), named.get("agent6.parent.execution.id")


def _export(
    session_id: str, *executions: tuple[str, tuple[tuple[str, str], ...]], stopped: bool = True
) -> list[_Exported]:
    """Fold one session's executions, each with the (session, execution) ids above it."""
    fold = telemetry.TelemetryFold(session_id)
    emitted: list[telemetry_records.Emitted] = []
    call = {"name": "read_file", "call_id": 1}
    for number, (execution_id, above) in enumerate(executions):
        start: dict[str, Any] = {
            "type": "session.resume" if number else "session.start",
            "ts": fold_tests._ts(100 * number),
            "execution_id": execution_id,
        }
        if above:
            start["ancestors"] = [{"session_id": s, "execution_id": e} for s, e in above]
        rows = [
            start,
            {"type": "budget.turn", "turn": 1},
            {"type": "tool.call", **call},
            {"type": "tool.result", "ok": True, **call},
            {"type": "verify.end", "exit_code": 0},
            {"type": "session.stop", "reason": "answered"},
        ]
        emitted += [fold.feed(row) for row in (rows if stopped else rows[:-1])]
    emitted.append(fold.close())
    spans = [span for one in emitted for span in one.spans]
    logs = [log for one in emitted for log in one.logs]
    # An execution's spans end with its root, also where the next start or the close ends them.
    ends = [n for n, s in enumerate(spans, 1) if s.name == telemetry_records.OPERATION_INVOKE_AGENT]
    share = len(logs) // len(ends)
    return [
        _Exported(spans[begin:end], logs[n * share : (n + 1) * share])
        for n, (begin, end) in enumerate(zip([0, *ends], ends, strict=False))
    ]


def test_a_child_and_its_reviewer_join_the_trace_of_the_top_execution() -> None:
    """Each had a trace of its own, so a parent's trace showed none of the work it gave away."""
    (parent,) = _export(_PARENT[0], (_PARENT[1], ()))
    (child,) = _export(_CHILD[0], (_CHILD[1], (_PARENT,)))
    (reviewer,) = _export(_REVIEWER[0], (_REVIEWER[1], (_PARENT, _CHILD)))
    family = (parent, child, reviewer)
    records = [record for one in family for record in (*one.spans, *one.logs)]
    assert {record.trace_id for record in records} == {parent.root.trace_id}
    assert [one.root.parent_span_id for one in family] == [
        "",
        parent.root.span_id,
        child.root.span_id,
    ]
    assert [one.launched_by for one in family] == [(None, None), _PARENT, _CHILD]
    # The ids derive from each session's own execution: in one trace they still differ.
    ids = [span.span_id for one in family for span in one.spans]
    assert len(set(ids)) == len(ids) == 9
    for one in family:
        turn = next(s for s in one.spans if s.name == telemetry_records.SPAN_TURN)
        tool = next(s for s in one.spans if s.name.startswith("execute_tool"))
        assert (turn.parent_span_id, tool.parent_span_id) == (one.root.span_id, turn.span_id)
        assert one.logs[-1].span_id == one.root.span_id


def test_each_execution_of_a_child_hangs_under_the_execution_that_launched_it() -> None:
    """A continuation names the parent's new execution; an operator's resume names none."""
    parents = _export(_PARENT[0], ("p1", ()), ("p2", ()))
    executions = (("c1", (("run-p", "p1"),)), ("c2", (("run-p", "p2"),)), ("c3", ()))
    for stopped in (True, False):  # where nothing stopped them, the next start closes their spans
        started, continued, resumed = _export(_CHILD[0], *executions, stopped=stopped)
        for child, parent in ((started, parents[0]), (continued, parents[1])):
            assert {s.trace_id for s in (*child.spans, *child.logs)} == {parent.root.trace_id}
            assert child.root.parent_span_id == parent.root.span_id
        assert started.launched_by == ("run-p", "p1") and continued.launched_by == ("run-p", "p2")
        (own,) = {s.trace_id for s in (*resumed.spans, *resumed.logs)}
        assert own not in {parent.root.trace_id for parent in parents}
        assert resumed.root.parent_span_id == "" and resumed.launched_by == (None, None)
        (alone,) = _export(_CHILD[0], ("c3", ()))
        assert alone.root.span_id == resumed.root.span_id and alone.root.trace_id == own


def test_a_machine_worker_keeps_its_state_as_its_parent() -> None:
    """Its journal names no execution above it, since no execution launched it."""
    state = telemetry_records.SpanContext("a" * 32, "b" * 16)
    fold = telemetry.TelemetryFold("machine:m:0001-draft", parent=state)
    rows = (
        {"type": "session.start", "ts": fold_tests._ts(0), "execution_id": "e"},
        {"type": "tool.call", "name": "read_file", "call_id": 1},
        {"type": "session.stop", "reason": "answered"},
    )
    spans = [span for row in rows for span in fold.feed(row).spans]
    tool, root = spans
    assert {span.trace_id for span in spans} == {state.trace_id}
    assert (root.parent_span_id, tool.parent_span_id) == (state.span_id, root.span_id)
