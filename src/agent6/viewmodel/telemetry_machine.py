# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Project machine transitions and booked spend without reading files."""

from __future__ import annotations

from collections.abc import Mapping

from agent6.viewmodel import telemetry_metrics, telemetry_records


def state_parent(session_id: str, journal_id: str, seq: int) -> telemetry_records.SpanContext:
    """Return the trace and state span ids shared by a machine and its worker journals."""
    trace = telemetry_records.hex_id(f"agent6:machine:{session_id}:{journal_id}", 32)
    return telemetry_records.SpanContext(
        trace, telemetry_records.hex_id(f"{trace}:state:{seq}", 16)
    )


def _error_type(kind: object, fact: Mapping[str, object]) -> str:
    """Return the kind of error a visit ended in, "" for none.

    Args:
        kind: The fact's kind, or `machine.end`.
        fact: The visit's fact, or the end event.

    Returns:
        A command's non-zero exit code, else the journal's own word, else the fallback.
    """
    if kind == "tool":
        code = telemetry_records.as_int(fact.get("exit_code"))
        if code:
            return str(code)
        if fact.get("timed_out") is True:
            return "timed_out"
        return "" if code == 0 else telemetry_records.ERROR_TYPE_OTHER
    if kind not in ("agent", "machine.end"):
        return ""
    word = fact.get("outcome" if kind == "agent" else "status")
    return "" if word == "ok" else str(word or telemetry_records.ERROR_TYPE_OTHER)


class MachineFold:
    """Fold completed state visits; a parked state waits for its journaled transition."""

    def __init__(self, session_id: str, journal_id: str) -> None:
        self.session_id = session_id
        self.journal_id = journal_id
        self.meter = telemetry_metrics.Meter()
        self._start_ns = 0
        self._spend: dict[int, telemetry_metrics.Meter] = {}
        self._partial_ns: int | None = None  # the newest booked spend that was partly unpriced

    def feed(self, event: Mapping[str, object], now: int) -> telemetry_records.Emitted:
        """Return a completed state span and any wait record, recording applicable metrics."""
        kind = event.get("type")
        if kind == "machine.begin":
            self._start_ns = now
            self.meter.count("agent6_sessions_total")
            return telemetry_records.Emitted()
        seq = telemetry_records.as_int(event.get("seq", event.get("transitions")))
        if seq is None:
            return telemetry_records.Emitted()
        raw = event.get("fact", {}) if kind == "step" else event
        if not isinstance(raw, dict):
            return telemetry_records.Emitted()
        fact: Mapping[str, object] = raw
        if kind in ("step", "attempt.spend", "machine.end"):
            self._book(seq, fact, now)
        if kind not in ("step", "machine.end"):
            return telemetry_records.Emitted()
        context = state_parent(self.session_id, self.journal_id, seq)
        fields: dict[str, telemetry_records.AttributeValue | None] = {
            "agent6.session.id": self.session_id,
            "agent6.machine.state": str(event.get("state", "")),
            "agent6.machine.seq": seq,
        }
        logs: tuple[telemetry_records.LogRecord, ...] = ()
        fact_kind = fact.get("kind")
        error_type = _error_type(fact_kind or kind, fact)
        if kind == "machine.end":
            fields["agent6.machine.status"] = str(event.get("status", ""))
        else:
            fields["agent6.machine.kind"] = str(fact_kind or "")
            fields["agent6.machine.label"] = str(event.get("label", ""))
            fields["agent6.machine.goto"] = str(event.get("goto", ""))
        if fact_kind == "tool":
            fields["process.exit.code"] = telemetry_records.as_int(fact.get("exit_code"))
            outcome = "error" if error_type else "ok"
            self.meter.count("agent6_tool_calls_total", tool="run_command", outcome=outcome)
        elif fact_kind == "wait":
            woke_by = str(fact.get("woke_by", ""))
            fields["agent6.wait.woke_by"] = woke_by
            logs = (
                telemetry_records.LogRecord(
                    now,
                    "INFO",
                    f"machine wait {woke_by}",
                    telemetry_records.attributes(fields),
                    context.trace_id,
                    context.span_id,
                ),
            )
            if woke_by == "signal":
                self.meter.observe(
                    "agent6_operator_wait_duration_seconds",
                    max(0, now - self._start_ns) / 1e9,
                    kind="machine",
                )
        fields["error.type"] = error_type or None
        span = telemetry_records.Span(
            context.trace_id,
            context.span_id,
            "",
            telemetry_records.SPAN_MACHINE_STATE,
            "internal",
            self._start_ns,
            max(self._start_ns, now),
            telemetry_records.attributes(fields),
        )
        self._start_ns = now
        return telemetry_records.Emitted((span,), logs)

    def _book(self, seq: int, fact: Mapping[str, object], now: int) -> None:
        meter = self._spend.setdefault(seq, telemetry_metrics.Meter())
        for name, field, labels in (
            ("agent6_cost_usd_total", "usd_own_calls", dict[str, str]()),
            ("agent6_tokens_total", "input_tokens", {"type": "input"}),
            ("agent6_tokens_total", "output_tokens", {"type": "output"}),
        ):
            amount = telemetry_records.as_number(fact.get(field)) or 0.0
            if amount > 0:
                meter.count(name, amount, **labels)
        if fact.get("usd_partial") is True:
            self._partial_ns = now

    def metrics(
        self, workers: Mapping[int, telemetry_metrics.MetricsSnapshot]
    ) -> telemetry_metrics.MetricsSnapshot:
        """Return worker readings plus spend missing from pruned or interrupted logs."""
        missing = telemetry_metrics.Meter()
        for seq, meter in self._spend.items():
            booked = meter.snapshot()
            worker = workers.get(seq)
            for (name, labels), amount in booked.counters.items():
                seen = (
                    sum(
                        value
                        for (metric, dimensions), value in worker.counters.items()
                        if metric == name and all(pair in dimensions for pair in labels)
                    )
                    if worker is not None
                    else 0.0
                )
                if amount > seen:
                    fields = dict(labels)
                    if name == "agent6_tokens_total":
                        fields.update(model="unattributed", provider="unattributed")
                    missing.count(name, amount - seen, **fields)
        if self._partial_ns is not None:
            missing.gauge("agent6_cost_partial", 1.0, self._partial_ns)
        return telemetry_metrics.merge_snapshots(
            [self.meter.snapshot(), *workers.values(), missing.snapshot()]
        )
