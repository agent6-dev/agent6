# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Project a session journal onto telemetry records: spans, metrics and log records.

The projection is pure and metadata-only by default: outcomes, counts, timings and the
journal's own ids, never task text, arguments, outputs or diffs. `capture = "content"` adds
the capped excerpts `TelemetryConfig.capture` lists and nothing else. The records and the
open work live in `telemetry_records`, the metrics in `telemetry_metrics`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, ClassVar, Literal

from agent6 import evidence, json_shape
from agent6.config import provider_config
from agent6.viewmodel import events as viewmodel_events
from agent6.viewmodel import (
    execution_settings,
    review,
    telemetry_machine,
    telemetry_metrics,
    telemetry_records,
)
from agent6.viewmodel.session import status as session_status

Capture = Literal["metadata", "content"]
_TOKEN_TYPES = (
    ("input", "input_tokens"),
    ("output", "output_tokens"),
    ("cache_read", "cache_read_tokens"),
    ("cache_write", "cache_write_tokens"),
)
# The convention's usage attributes; its input count takes the cached tokens in.
_USAGE_ATTRIBUTES = (
    ("output_tokens", "gen_ai.usage.output_tokens"),
    ("cache_read_tokens", "gen_ai.usage.cache_read.input_tokens"),
    ("cache_write_tokens", "gen_ai.usage.cache_write.input_tokens"),
)
_PROMPT_FIELDS = ("input_tokens", "cache_read_tokens", "cache_write_tokens")
_FINDING_ACTIONS = ("review.finding.resolved", "review.finding.reopened")
# What still folds once an execution has ended: the settled budget, its background commands' ends,
# the stranded notice and the review dispositions; everything else belongs to the next execution.
_AFTER_END = frozenset({"budget.update", "command.ended", "session.stranded"})


def _route(span: telemetry_records.OpenSpan | None) -> tuple[str, str]:
    """Return the model and provider an open call's span names, for a row that leaves them out."""
    if span is None:
        return "unattributed", "unattributed"
    return str(span.attributes["gen_ai.request.model"]), str(span.attributes["agent6.provider"])


def _ancestors(event: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Return the session and execution ids of the executions above a start row's, top first."""
    rows = event.get("ancestors")
    if not json_shape.is_array(rows):
        return []
    return [
        (str(row.get("session_id", "")), str(row.get("execution_id", "")))
        for row in rows
        if json_shape.is_object(row)
    ]


def tool_label(name: str) -> str:
    """Return the tool label: the built-in name, or `mcp` for any MCP server's tool."""
    return "mcp" if name.startswith("mcp__") else name


class TelemetryFold:
    """Fold one session's journal, in order, into telemetry records.

    `feed` takes each event as it lands and returns the spans and log records it completed;
    `metrics` returns the cumulative snapshot; `close` ends whatever is still open, marked
    incomplete, so a crashed worker's work keeps its real duration bound. An ended execution
    stays current for the settled budget reading, the ends of its background commands, the
    stranded notice and the review dispositions that follow its end.

    Args:
        session_id: The session the journal belongs to.
        journal_id: The cursor's journal identity, required for a machine journal.
        capture: `metadata`, or `content` for the capped excerpts.
        parent: The machine state a worker belongs to; None for a session, whose start row names
            the executions above it, if any.
    """

    def __init__(
        self,
        session_id: str,
        *,
        journal_id: str = "",
        capture: Capture = "metadata",
        parent: telemetry_records.SpanContext | None = None,
    ) -> None:
        self.session_id = session_id
        self._journal_id = journal_id
        self.capture = capture
        self._parent = parent
        self._machine: telemetry_machine.MachineFold | None = None
        self.meter = telemetry_metrics.Meter()
        self.first_ns: int | None = None
        self._execution: telemetry_records.Execution | None = None
        self._executions = 0
        self._mode = ""
        self._last_ns = 0
        self._review = review.ReviewView()
        self._findings: set[str] = set()
        # The budget readings are cumulative per tracker: a resume banks the prior spend and
        # restarts them; the repeated starts of a log an earlier ask REPL wrote share one tracker.
        self._usd_seen = 0.0
        self._plan_seen = 0.0

    # --- the public surface ---------------------------------------------------

    def feed(self, event: Mapping[str, Any]) -> telemetry_records.Emitted:
        """Fold one journal event.

        Args:
            event: The event, envelope included.

        Returns:
            The spans and log records the event completed.
        """
        kind = event.get("type")
        if not isinstance(kind, str):
            return telemetry_records.Emitted()
        ns = telemetry_records.event_ns(event.get("ts"))
        if ns is not None:
            self._last_ns = ns
            if self.first_ns is None or ns < self.first_ns:
                self.first_ns = ns
        now = self._last_ns
        if kind == "machine.begin":
            self._machine = telemetry_machine.MachineFold(self.session_id, self._journal_id)
        if self._machine is not None:
            return self._machine.feed(event, now)
        spans: list[telemetry_records.Span] = []
        logs: list[telemetry_records.LogRecord] = []
        if kind in ("session.start", "session.resume"):
            spans.extend(self._start_execution(event, now))
        if kind.startswith("review."):
            logs.extend(self._findings_update(event, now))
        execution = self._execution
        if execution is None or (execution.ended and kind not in _AFTER_END):
            return telemetry_records.Emitted(tuple(spans), tuple(logs))
        turn = telemetry_records.as_int(event.get("turn", event.get("iteration")))
        # A turn only advances; turn 0 is the harness's own work before the first turn.
        if turn is not None and turn >= 1 and turn > (execution.turn_number or 0):
            spans.extend(self._turn(execution, turn, now))
        handler = self._HANDLERS.get(kind)
        if handler is not None:
            handler(self, telemetry_records.Step(execution, event, now, spans, logs))
        return telemetry_records.Emitted(tuple(spans), tuple(logs))

    def close(self, at_ns: int | None = None) -> telemetry_records.Emitted:
        """End every open span as incomplete, at the given time or the last event's.

        Args:
            at_ns: The end time; None takes the last event's.

        Returns:
            The spans closed; for an execution that ended, its background commands without an end.
        """
        execution = self._execution
        self._execution = None
        if execution is None:
            return telemetry_records.Emitted()
        now = at_ns if at_ns is not None else self._last_ns
        spans = [execution.end(s, now, incomplete=True) for s in execution.open_spans()]
        return telemetry_records.Emitted(tuple(spans), ())

    def metrics(
        self, *, workers: Mapping[int, telemetry_metrics.MetricsSnapshot] | None = None
    ) -> telemetry_metrics.MetricsSnapshot:
        """Return cumulative metrics, including a machine's retained worker readings."""
        if self._machine is not None:
            return self._machine.metrics(workers or {})
        return self.meter.snapshot()

    # --- executions and turns -------------------------------------------------

    def _start_execution(self, event: Mapping[str, Any], now: int) -> list[telemetry_records.Span]:
        spans = list(self.close(now).spans)
        if self._executions == 0:
            self.meter.count("agent6_sessions_total")
        self._executions += 1
        execution_id = str(event.get("execution_id") or f"execution:{self._executions}")
        own = telemetry_records.execution_context(self.session_id, execution_id)
        parent = self._parent
        mode = event.get("mode")
        if isinstance(mode, str) and mode:
            self._mode = mode
        kind = "start" if event["type"] == "session.start" else "resume"
        if kind == "resume":
            self._usd_seen = 0.0
            self._plan_seen = 0.0
        fields: dict[str, telemetry_records.AttributeValue] = {
            "gen_ai.operation.name": telemetry_records.OPERATION_INVOKE_AGENT,
            "gen_ai.conversation.id": self.session_id,
            "agent6.session.id": self.session_id,
            "agent6.execution.id": execution_id,
            "agent6.execution.kind": kind,
        }
        if self._mode:
            fields["agent6.mode"] = self._mode
        if above := _ancestors(event):
            fields["agent6.parent.session.id"], fields["agent6.parent.execution.id"] = above[-1]
            parent = telemetry_records.SpanContext(
                telemetry_records.execution_context(*above[0]).trace_id,
                telemetry_records.execution_context(*above[-1]).span_id,
            )
        if self.capture == "content":
            if event.get("user_task"):
                fields["agent6.task"] = telemetry_records.excerpt(event["user_task"])
            if event.get("steer"):
                fields["agent6.steer"] = telemetry_records.excerpt(event["steer"])
        root = telemetry_records.OpenSpan(
            own.span_id,
            parent.span_id if parent is not None else "",
            telemetry_records.OPERATION_INVOKE_AGENT,
            now,
            "internal",
            fields,
        )
        trace_id = parent.trace_id if parent is not None else own.trace_id
        self._execution = telemetry_records.Execution(own.trace_id, trace_id, root)
        self.meter.count("agent6_executions_total")
        return spans

    def _turn(
        self, execution: telemetry_records.Execution, turn: int, now: int
    ) -> list[telemetry_records.Span]:
        spans: list[telemetry_records.Span] = []
        if execution.turn is not None:
            spans.append(execution.end(execution.turn, now))
        execution.turn = telemetry_records.OpenSpan(
            execution.span_id(f"turn:{turn}"),
            execution.span.span_id,
            telemetry_records.SPAN_TURN,
            now,
            attributes={"agent6.turn": turn},
        )
        execution.turn_number = turn
        return spans

    # --- model calls ------------------------------------------------------------

    def _model_call(self, step: telemetry_records.Step) -> None:
        execution, event = step.execution, step.event
        execution.sequence += 1
        key = str(event.get("model_call_id") or f"seq:{execution.sequence}")
        reviewer = telemetry_records.as_int(event.get("reviewer_index"))
        parent = execution.parent()
        if reviewer is not None and execution.panels:
            parent = next(reversed(execution.panels.values())).span_id
        model = str(event.get("model", ""))
        provider = str(event.get("provider", ""))
        entry = f"providers.{provider}"
        actor = str(event.get("actor", ""))
        if actor.startswith("reviewer:"):
            actor = "reviewer" if self.capture == "metadata" else telemetry_records.excerpt(actor)
        fields: dict[str, telemetry_records.AttributeValue] = {
            "gen_ai.operation.name": telemetry_records.OPERATION_CHAT,
            "gen_ai.provider.name": provider_config.genai_provider_name(
                provider,
                backend=execution.settings.get(f"{entry}.backend", ""),
                base_url=execution.settings.get(f"{entry}.base_url", ""),
                # `direct` is the default, so the journal has no row for it.
                deployment=execution.settings.get(f"{entry}.deployment", "direct"),
            ),
            "gen_ai.request.model": model,
            "gen_ai.conversation.id": self.session_id,
            "agent6.provider": provider,
            "agent6.actor": actor,
        }
        if reviewer is not None:
            fields["agent6.reviewer"] = reviewer
        span_id = execution.span_id(f"call:{key}")
        name = f"{telemetry_records.OPERATION_CHAT} {model}".rstrip()
        execution.calls[key] = telemetry_records.OpenSpan(
            span_id, parent, name, step.now, "client", fields
        )

    def _open_call(
        self, execution: telemetry_records.Execution, event: Mapping[str, Any]
    ) -> telemetry_records.OpenSpan | None:
        """Return the open model-call span a model event belongs to, or None."""
        key = str(event.get("model_call_id") or "")
        span = execution.calls.get(key)
        if span is None and not key and len(execution.calls) == 1:
            span = next(iter(execution.calls.values()))  # one open call: the pairing is certain
        return span

    def _count_tokens(
        self, event: Mapping[str, Any], span: telemetry_records.OpenSpan | None
    ) -> tuple[str, str]:
        """Count the row's tokens on the meters.

        Args:
            event: The model event.
            span: The call's open span, whose labels fill in what the row leaves out.

        Returns:
            The model and provider labels.
        """
        known_model, known_provider = _route(span)
        model = self.meter.label("model", event.get("model") or known_model)
        provider = self.meter.label("provider", event.get("provider") or known_provider)
        for kind, field in _TOKEN_TYPES:
            tokens = telemetry_records.as_int(event.get(field)) or 0
            if tokens:
                self.meter.count(
                    "agent6_tokens_total", tokens, type=kind, model=model, provider=provider
                )
        return model, provider

    def _model_attempt(self, step: telemetry_records.Step) -> None:
        execution, event = step.execution, step.event
        span = self._open_call(execution, event)
        self._count_tokens(event, span)
        if span is not None:
            attempts = telemetry_records.as_int(span.attributes.get("agent6.attempts")) or 0
            span.attributes["agent6.attempts"] = attempts + 1

    def _model_result(self, step: telemetry_records.Step) -> None:
        execution, event = step.execution, step.event
        span = self._open_call(execution, event)
        ok = event.get("ok") is not False
        if span is not None and "agent6.attempts" in span.attributes:
            # The attempts counted their own usage; the result repeats the last one's.
            known_model, known_provider = _route(span)
            model = self.meter.label("model", event.get("model") or known_model)
            provider = self.meter.label("provider", event.get("provider") or known_provider)
        else:
            model, provider = self._count_tokens(event, span)
        outcome = "ok" if ok else "error"
        self.meter.count(
            "agent6_model_calls_total", outcome=outcome, model=model, provider=provider
        )
        if span is None:
            return
        span.attributes["agent6.ok"] = ok
        prompt = [telemetry_records.as_int(event.get(field)) for field in _PROMPT_FIELDS]
        if any(part is not None for part in prompt):
            # The journal's input is the fresh part; the convention's takes the cached tokens in.
            span.attributes["gen_ai.usage.input_tokens"] = sum(part or 0 for part in prompt)
        for field, name in _USAGE_ATTRIBUTES:
            if (value := telemetry_records.as_int(event.get(field))) is not None:
                span.attributes[name] = value
        if event.get("stop_reason"):
            span.attributes["gen_ai.response.finish_reasons"] = (str(event["stop_reason"]),)
        if event.get("served_model"):
            span.attributes["gen_ai.response.model"] = str(event["served_model"])
        if not ok and self.capture == "content" and event.get("error"):
            span.attributes["agent6.model.error"] = telemetry_records.excerpt(event["error"])
        error_type = "" if ok else telemetry_records.ERROR_TYPE_OTHER
        step.spans.append(execution.end(span, step.now, error_type=error_type))
        if not ok:
            fields = {
                "gen_ai.request.model": model,
                "gen_ai.provider.name": span.attributes["gen_ai.provider.name"],
                "agent6.provider": provider,
            }
            step.logs.append(
                execution.log(step.now, "ERROR", "model call failed", fields, span.span_id)
            )

    # --- tools -----------------------------------------------------------------------

    def _tool_call(self, step: telemetry_records.Step) -> None:
        execution, event = step.execution, step.event
        execution.sequence += 1
        call_id = event.get("call_id")
        key = str(call_id) if call_id is not None else f"seq:{execution.sequence}"
        tool = str(event.get("name", ""))
        fields: dict[str, telemetry_records.AttributeValue] = {
            "gen_ai.operation.name": telemetry_records.OPERATION_EXECUTE_TOOL,
            "gen_ai.tool.name": tool,
        }
        if provider_id := event.get("provider_tool_call_id"):
            fields["gen_ai.tool.call.id"] = str(provider_id)
        if self.capture == "content" and (args := viewmodel_events.call_args(event)):
            fields["agent6.tool.args"] = telemetry_records.excerpt(args)
        span_id = execution.span_id(f"tool:{key}")
        name = f"{telemetry_records.OPERATION_EXECUTE_TOOL} {tool}".rstrip()
        execution.tools[key] = telemetry_records.OpenSpan(
            span_id, execution.parent(), name, step.now, attributes=fields
        )

    def _tool_result(self, step: telemetry_records.Step) -> None:
        execution, event = step.execution, step.event
        call_id = event.get("call_id")
        key = str(call_id) if call_id is not None else ""
        span = execution.tools.get(key)
        if span is None and not key and len(execution.tools) == 1:
            span = next(iter(execution.tools.values()))
        ok = viewmodel_events.tool_result_ok(event.get("ok"))
        code = telemetry_records.as_int(event.get("exit_code"))
        # `ok` says that the handler returned; a command's own failure is its exit code.
        error_type = "" if ok else telemetry_records.ERROR_TYPE_OTHER
        if code and event.get("stopped_by_operator") is not True:
            error_type = str(code)
        tool = self.meter.label("tool", tool_label(str(event.get("name", ""))))
        outcome = "error" if error_type else "ok"
        self.meter.count("agent6_tool_calls_total", tool=tool, outcome=outcome)
        if span is None:
            return
        span.attributes["agent6.ok"] = ok
        if code is not None:
            span.attributes["process.exit.code"] = code
        step.spans.append(execution.end(span, step.now, error_type=error_type))
        if background_id := event.get("background_id"):
            job = str(background_id)
            execution.jobs[job] = telemetry_records.OpenSpan(
                execution.span_id(f"background:{job}"),
                execution.span.span_id,
                telemetry_records.SPAN_BACKGROUND_COMMAND,
                span.start_ns,
                attributes={"agent6.background.id": job},
            )

    def _command_ended(self, step: telemetry_records.Step) -> None:
        execution, event = step.execution, step.event
        span = execution.jobs.get(str(event.get("background_id", "")))
        if span is None:
            return
        state = str(event.get("state", ""))
        code = telemetry_records.as_int(event.get("exit_code"))
        span.attributes["agent6.background.state"] = state
        if code is not None:
            span.attributes["process.exit.code"] = code
        if event.get("duration_s") is None:
            span.attributes["agent6.background.watched"] = False
        error_type = ""
        if state == "died":
            error_type = state
        elif code and state != "stopped":
            error_type = str(code)
        step.spans.append(execution.end(span, step.now, error_type=error_type))

    # --- verification ------------------------------------------------------------

    def _verify_start(self, step: telemetry_records.Step) -> None:
        execution, event = step.execution, step.event
        execution.sequence += 1
        key = str(event.get("verify_id") or f"seq:{execution.sequence}")
        fields: dict[str, telemetry_records.AttributeValue] = {
            "agent6.verify.id": key,
            "agent6.verify.scoped": event.get("scoped") is True,
        }
        if self.capture == "content" and event.get("command"):
            fields["agent6.verify.command"] = telemetry_records.excerpt(
                " ".join(str(p) for p in event["command"])
            )
        span_id = execution.span_id(f"verify:{key}")
        execution.verifies[key] = telemetry_records.OpenSpan(
            span_id, execution.parent(), telemetry_records.SPAN_VERIFY, step.now, attributes=fields
        )

    def _verify_end(self, step: telemetry_records.Step) -> None:
        execution, event, now = step.execution, step.event, step.now
        key = str(event.get("verify_id") or "")
        span = execution.verifies.get(key)
        if span is None and not key and len(execution.verifies) == 1:
            span = next(iter(execution.verifies.values()))
        outcome = evidence.outcome(event)
        self.meter.count("agent6_verify_attempts_total", outcome=outcome)
        if (seconds := telemetry_records.as_number(event.get("duration_s"))) is not None:
            self.meter.observe("agent6_verify_duration_seconds", seconds)
        fields: dict[str, telemetry_records.AttributeValue | None] = {
            "agent6.verify.outcome": outcome,
            "agent6.verify.exit_code": telemetry_records.as_int(event.get("exit_code")),
        }
        severity: telemetry_records.Severity = "INFO" if outcome == "passed" else "ERROR"
        span_id = span.span_id if span is not None else ""
        step.logs.append(execution.log(now, severity, f"verify {outcome}", fields, span_id))
        if span is None:
            return
        span.attributes["agent6.verify.outcome"] = outcome
        if (code := telemetry_records.as_int(event.get("exit_code"))) is not None:
            span.attributes["agent6.verify.exit_code"] = code
        error_type = "" if outcome == "passed" else outcome
        step.spans.append(execution.end(span, now, error_type=error_type))

    # --- review ----------------------------------------------------------------------

    def _review_start(self, step: telemetry_records.Step) -> None:
        execution, event = step.execution, step.event
        key = str(event.get("panel_id") or f"seq:{execution.sequence}")
        reviewers = event.get("reviewers")
        fields: dict[str, telemetry_records.AttributeValue] = {
            "agent6.panel.id": key,
            "agent6.panel.trigger": str(event.get("trigger", "")),
            "agent6.panel.reviewers": len(reviewers) if json_shape.is_array(reviewers) else 0,
        }
        span_id = execution.span_id(f"panel:{key}")
        execution.panels[key] = telemetry_records.OpenSpan(
            span_id, execution.parent(), telemetry_records.SPAN_REVIEW, step.now, attributes=fields
        )

    def _review_verdict(self, step: telemetry_records.Step) -> None:
        execution, event = step.execution, step.event
        panel = execution.panels.get(str(event.get("panel_id") or ""))
        report = next(
            (
                r
                for p in self._review.panels
                if p.panel_id == event.get("panel_id")
                for r in p.reviewers
                if r.reviewer_index == event.get("reviewer_index")
            ),
            None,
        )
        if report is None:
            return
        fields: dict[str, telemetry_records.AttributeValue | None] = {
            "agent6.reviewer": report.reviewer_index,
            "agent6.verdict": report.verdict,
            "agent6.findings": len(report.findings),
        }
        severity: telemetry_records.Severity = "WARN" if report.verdict == "block" else "INFO"
        body = f"reviewer {report.verdict}"
        span_id = panel.span_id if panel is not None else ""
        step.logs.append(execution.log(step.now, severity, body, fields, span_id))

    def _review_panel(self, step: telemetry_records.Step) -> None:
        execution, event, now = step.execution, step.event, step.now
        key = str(event.get("panel_id") or "")
        panel = execution.panels.get(key)
        if panel is None:
            return
        blocked = event.get("blocked") is True
        completion = str(event.get("completion", "complete"))
        panel.attributes["agent6.panel.blocked"] = blocked
        panel.attributes["agent6.panel.completion"] = completion
        if (count := telemetry_records.as_int(event.get("blocking_model_count"))) is not None:
            panel.attributes["agent6.panel.blocking_routes"] = count
        step.spans.append(execution.end(panel, now, error_type="blocked" if blocked else ""))
        body = "review panel blocked" if blocked else f"review panel {completion}"
        severity: telemetry_records.Severity = "WARN" if blocked else "INFO"
        step.logs.append(
            execution.log(now, severity, body, {"agent6.panel.id": key}, panel.span_id)
        )

    def _review_reused(self, step: telemetry_records.Step) -> None:
        execution, event, now = step.execution, step.event, step.now
        fields: dict[str, telemetry_records.AttributeValue | None] = {
            "agent6.panel.id": str(event.get("panel_id") or "") or None,
            "agent6.panel.reused": str(event.get("reused_panel_id") or "") or None,
        }
        step.logs.append(execution.log(now, "INFO", "review reused", fields, ""))

    def _review_skipped(self, step: telemetry_records.Step) -> None:
        execution, event, now = step.execution, step.event, step.now
        key = str(event.get("panel_id") or "")
        panel = execution.panels.get(key)
        fields: dict[str, telemetry_records.AttributeValue | None] = {
            "agent6.panel.id": key or None
        }
        if self.capture == "content" and event.get("reason"):
            fields["agent6.detail"] = telemetry_records.excerpt(event["reason"])
        span_id = panel.span_id if panel is not None else ""
        step.logs.append(execution.log(now, "WARN", "review skipped", fields, span_id))
        if panel is not None:
            panel.attributes["agent6.panel.completion"] = "skipped"
            step.spans.append(execution.end(panel, now))

    def _findings_update(
        self, event: Mapping[str, Any], now: int
    ) -> list[telemetry_records.LogRecord]:
        """Fold a review event into the finding counts; an applied disposition becomes a log record.

        Dispositions arrive from the operator's surfaces after the run ends, so this runs
        with or without a live execution and hangs the record on the last execution's root.

        Args:
            event: The review event.
            now: Its time.

        Returns:
            The log record of a disposition the review fold took; nothing otherwise.
        """
        before = self._review
        self._review = review.apply_event(before, event)
        view = self._review
        for finding in view.findings:
            if finding.finding_id not in self._findings:
                self._findings.add(finding.finding_id)
                severity = finding.observations[-1].finding.severity
                self.meter.count("agent6_findings_total", severity=severity)
        for severity in ("block", "warn", "nit"):
            open_count = float(getattr(view.open_counts, severity))
            self.meter.gauge("agent6_open_findings", open_count, now, severity=severity)
        execution = self._execution
        kind = event.get("type")
        refused = view.read_failure is not None and view.read_failure != before.read_failure
        if execution is None or kind not in _FINDING_ACTIONS or refused:
            return []
        finding_id = str(event.get("finding_id", ""))
        fields: dict[str, telemetry_records.AttributeValue | None] = {
            "agent6.finding.id": finding_id,
            "agent6.source": str(event.get("source", "")) or None,
        }
        resolution = event.get("resolution")
        if kind == _FINDING_ACTIONS[0] and json_shape.is_object(resolution):
            fields["agent6.disposition"] = str(resolution.get("disposition", ""))
        if self.capture == "content":
            match = next((f for f in view.findings if f.finding_id == finding_id), None)
            if match is not None:
                report = match.observations[-1].finding
                fields["agent6.finding"] = telemetry_records.excerpt(
                    f"{report.location}: {report.title}"
                )
        body = "finding resolved" if kind == _FINDING_ACTIONS[0] else "finding reopened"
        span_id = execution.span.span_id if execution.ended else ""
        return [execution.log(now, "INFO", body, fields, span_id)]

    # --- operator waits -------------------------------------------------------------

    def _prompt(self, step: telemetry_records.Step) -> None:
        execution, event = step.execution, step.event
        kind = "approval" if event["type"] == "approval.prompt" else "question"
        key = f"{kind}:{event.get('id', '')}"
        parent = execution.parent()
        call_id = event.get("call_id")
        if call_id is not None and str(call_id) in execution.tools:
            parent = execution.tools[str(call_id)].span_id
        span_id = execution.span_id(f"wait:{key}")
        execution.waits[key] = telemetry_records.OpenSpan(
            span_id,
            parent,
            telemetry_records.SPAN_WAIT,
            step.now,
            attributes={"agent6.wait.kind": kind},
        )

    def _answer(self, step: telemetry_records.Step) -> None:
        execution, event, now = step.execution, step.event, step.now
        kind = "approval" if event["type"] == "approval.answer" else "question"
        span = execution.waits.get(f"{kind}:{event.get('id', '')}")
        source = self.meter.label("source", event.get("source"))
        span_id = span.span_id if span is not None else ""
        if kind == "approval":
            decision = "approved" if event.get("approved") is True else "denied"
            self.meter.count("agent6_approvals_total", decision=decision, source=source)
            fields = {"agent6.source": source}
            step.logs.append(execution.log(now, "INFO", f"approval {decision}", fields, span_id))
        if span is None:
            return
        span.attributes["agent6.source"] = source
        if kind == "approval":
            span.attributes["agent6.approved"] = event.get("approved") is True
        else:
            span.attributes["agent6.unseen"] = event.get("unseen") is True
        waited = max(0, now - span.start_ns) / 1_000_000_000
        self.meter.observe("agent6_operator_wait_duration_seconds", waited, kind=kind)
        step.spans.append(execution.end(span, now))

    # --- budget, degradation and the end ----------------------------------------------

    def _budget_update(self, step: telemetry_records.Step) -> None:
        event, now = step.event, step.now
        usd = telemetry_records.as_number(event.get("usd_own_calls"))
        if usd is not None and usd > self._usd_seen:
            self.meter.count("agent6_cost_usd_total", usd - self._usd_seen)
            self._usd_seen = usd
        if isinstance(partial := event.get("usd_partial"), bool):
            self.meter.gauge("agent6_cost_partial", float(partial), now)
        plan = telemetry_records.as_number(
            event.get("plan_observed_points", event.get("plan_consumed"))  # the older key
        )
        if plan is not None and plan > self._plan_seen:
            self.meter.count("agent6_plan_observed_points_total", plan - self._plan_seen)
            self._plan_seen = plan
        account = event.get("account")
        reading: Mapping[str, object] = account if json_shape.is_object(account) else {}
        used_raw = reading.get("used_percent")
        if used_raw is None:
            used_raw = event.get("plan_used_percent")  # the older flat key
        if (used := telemetry_records.as_number(used_raw)) is not None:
            provider = self.meter.label("provider", reading.get("provider"))
            # A budget row repeats the session's latest reading, which can be older than the row.
            observed = reading.get("observed_ns")
            at = observed if isinstance(observed, int) and observed > 0 else now
            self.meter.gauge("agent6_plan_used_ratio", used / 100.0, at, provider=provider)

    def _jail_degraded(self, step: telemetry_records.Step) -> None:
        fields: dict[str, telemetry_records.AttributeValue | None] = {}
        if self.capture == "content" and step.event.get("detail"):
            fields["agent6.detail"] = telemetry_records.excerpt(step.event["detail"])
        step.logs.append(step.execution.log(step.now, "WARN", "jail degraded", fields))

    def _session_end(self, step: telemetry_records.Step) -> None:
        execution, event, now = step.execution, step.event, step.now
        if execution.ended:
            return
        reason = self.meter.label("reason", event.get("reason"))
        verification = str(event.get("verification") or "unverified")
        for group in execution.groups():
            if group is execution.jobs:
                continue  # the run's close stops them next, and a later row ends each
            for span in list(group.values()):
                step.spans.append(execution.end(span, now, incomplete=True))
        if execution.turn is not None:
            step.spans.append(execution.end(execution.turn, now))
        root = execution.span
        root.attributes["agent6.end.reason"] = reason
        root.attributes["agent6.verification"] = verification
        if (last_turn := telemetry_records.as_int(event.get("last_turn"))) is not None:
            root.attributes["agent6.turns"] = last_turn
        if event.get("scoped") is True:
            root.attributes["agent6.verify.scoped"] = True
        # The raw reason: the label reads "unknown" for none and "other" past its bound.
        stop_reason = str(event.get("reason") or "")
        gate = viewmodel_events.verification_word(event.get("verification"))
        word, _detail = session_status.status_word(
            finished=True, verification=gate, stop_reason=stop_reason
        )
        error_type = ""
        if word == "failed":
            error_type = reason
        elif verification in ("failed", "timed_out"):
            error_type = verification
        self.meter.count("agent6_execution_ends_total", reason=reason, verification=verification)
        exit_code = session_status.exit_code(
            verification=gate or "unverified",
            stop_reason=stop_reason,
            # Only a run is gated, and the worker drives it. The default, `never`, has no row.
            harness_gate=execution.settings.get("models.worker.verify", "never") != "never",
        )
        severity: telemetry_records.Severity = "WARN"
        if exit_code == 0:
            severity = "INFO"
        elif error_type:
            severity = "ERROR"
        fields = {"agent6.end.reason": reason, "agent6.verification": verification}
        body = f"execution ended: {reason}, gate {verification}"
        step.logs.append(execution.log(now, severity, body, fields, root.span_id))
        step.spans.append(execution.end(root, now, error_type=error_type))
        execution.ended = True

    def _settings(self, step: telemetry_records.Step) -> None:
        rows = step.event.get("settings")
        if json_shape.is_array(rows):
            step.execution.settings = {
                str(row.get("key")): str(row.get("value"))
                for row in rows
                if json_shape.is_object(row)
            }
            step.logs.append(
                step.execution.log(
                    step.now,
                    "INFO",
                    "Execution settings",
                    {"agent6.settings": json.dumps(execution_settings.export_settings(rows))},
                    step.execution.span.span_id,
                )
            )

    def _stranded(self, step: telemetry_records.Step) -> None:
        execution = step.execution
        log = execution.log(step.now, "WARN", "edits left uncommitted", {}, execution.span.span_id)
        step.logs.append(log)

    _HANDLERS: ClassVar = {
        "execution.settings": _settings,
        "model.attempt": _model_attempt,
        "model.call": _model_call,
        "model.result": _model_result,
        "tool.call": _tool_call,
        "tool.result": _tool_result,
        "verify.start": _verify_start,
        "verify.end": _verify_end,
        "review.start": _review_start,
        "review.verdict": _review_verdict,
        "review.panel": _review_panel,
        "review.reused": _review_reused,
        "review.skipped": _review_skipped,
        "approval.prompt": _prompt,
        "question.prompt": _prompt,
        "approval.answer": _answer,
        "question.answer": _answer,
        "budget.update": _budget_update,
        "command.ended": _command_ended,
        "jail.degraded": _jail_degraded,
        "session.stop": _session_end,
        "session.stranded": _stranded,
    }
