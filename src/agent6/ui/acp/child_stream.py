# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Show a child's journal in the editor that owns its parent."""

from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import Any

from agent6 import child_records, token_usage
from agent6.app import reporter
from agent6.app.parallel import child_runtime, children, relay
from agent6.config import model as config_model
from agent6.sessions import event_log, journal_model
from agent6.ui import spawn
from agent6.viewmodel import events, transcript
from agent6.viewmodel.session import status as session_status


def parent_spawner(
    cfg: config_model.Config,
    explicit_leaves: frozenset[str],
    cwd: pathlib.Path,
    state_dir: pathlib.Path,
    mode: str,
    session_id: str,
    execution_id: str,
    max_usd: float | None,
    auto_approve: bool,
    parent_events: event_log.EventSink,
    watch: relay.ChildWatch,
    *,
    say: Callable[[str], None],
) -> children.GroupSpawner | None:
    """Observe the guarded spawner without changing its budget or approval watch.

    Args:
        cfg: The parent config.
        explicit_leaves: The settings the operator set explicitly.
        cwd: The parent checkout.
        state_dir: The repository state directory.
        mode: The parent mode.
        session_id: The parent run id.
        execution_id: The parent's current execution.
        max_usd: The spend ceiling.
        auto_approve: The operator's approval override.
        parent_events: The parent execution's journal.
        watch: The parent's budget and approval watch.
        say: Send a notice to the parent's client.

    Returns:
        The observed spawner, or None when this session cannot dispatch children.
    """

    def observe(spec: child_records.ChildSpec) -> Callable[[dict[str, Any]], None]:
        fold = transcript.TranscriptFold()
        label = f"{spec.number_label} {spec.session_id}"

        def report(row: dict[str, Any]) -> None:
            kind = row.get("type")
            if kind == "model.call":
                say(f"{label}: calling {row.get('provider')}/{row.get('model')}")
            elif kind == "budget.update":
                usage = events.parse_event(row)
                if isinstance(usage, journal_model.BudgetUpdate):
                    tokens = token_usage.TokenBreakdown(
                        token_usage.TokenCounts(usage.input_total, usage.output_total),
                        token_usage.TokenCounts(
                            usage.input_settled_children, usage.output_settled_children
                        ),
                    ).total
                    spend = session_status.usage_cell(
                        usage.usd_total,
                        partial=bool(usage.usd_partial),
                        plan_observed_points=usage.plan_observed_points or 0.0,
                        plan_used_percent=usage.account.used_percent if usage.account else 0.0,
                    )
                    say(f"{label}: execution total: tokens {tokens.label()} · {spend}")
            for item in fold.feed(row):
                # The parent's own activity reports each steer and end.
                if kind in ("session.stop", "steer.injected", "steer.parent"):
                    continue
                detail = " ".join(filter(None, (item.name, item.arg, item.detail, item.body)))
                action = "failed" if item.ok is False else item.kind
                say(f"{label}: {action}: {' '.join(detail.splitlines())}")

        return report

    return children.build_parent_spawner(
        cfg,
        cwd,
        state_dir,
        explicit_leaves=explicit_leaves,
        mode=mode,
        session_id=session_id,
        execution_id=execution_id,
        runtime=child_runtime.ChildRuntime(spawn=spawn.spawn_child, observe=observe),
        max_usd=max_usd,
        auto_approve=auto_approve,
        watch=watch,
        parent_events=parent_events,
        reporter=reporter.Reporter(out=say, err=say, receipt=say),
    )
