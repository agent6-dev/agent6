# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Run a panel's reviewers through a run's dispatcher, and record them.

A panel is record-only: its reviewers run on a retained target, block their caller until the
last reviewer returns, and merge nothing.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
from typing import TYPE_CHECKING

from agent6 import child_records, directive
from agent6.harness.parallel import admission
from agent6.sessions import child_dispatch

if TYPE_CHECKING:
    from agent6.harness.parallel import dispatch as parallel_dispatch


def dispatch_panel(  # noqa: PLR0911  # one return per refusal
    dispatcher: parallel_dispatch.ParallelDispatcher,
    children: list[child_records.ChildTask],
    *,
    panel_id: str,
    at: str,
    turn: int = 0,
    concurrency: int | None = None,
) -> child_records.DispatchResult:
    """Reserve a harness-owned roster and submit its reviewers through the child executor.

    The retained target is supplied by the harness; no checkpoint or merge changes it.
    The run shares its places with work and judges.

    Args:
        dispatcher: The run's dispatcher, whose spawner, budget and record dir the panel uses.
        children: The complete roster of bounded conversations with resolved reviewer settings.
        panel_id: The harness's stable panel/batch id.
        at: The retained immutable target commit.
        turn: The owning worker's completed turn.
        concurrency: The policy's concurrency cap; None uses harness.parallel.max_children.

    Returns:
        The reviewer outcomes, or a refusal before launch.
    """
    if not dispatcher.authority.panels or dispatcher.child_spawner is None:
        return refusal(dispatcher, "harness panel scheduling is unavailable in this execution.")
    if (
        dispatcher.session_dir is None
        or not at
        or not panel_id
        or not panel_id.replace("-", "").isalnum()
    ):
        return refusal(
            dispatcher, "a panel needs a session dir, retained target and safe panel id."
        )
    if not children or any(child.contract is None for child in children):
        return refusal(dispatcher, "a panel dispatches reviewers only.")
    group = f"r{panel_id}"
    identity = f"{dispatcher.session_id}-{group}"
    if child_dispatch.record_path(dispatcher.session_dir, identity).exists():
        return refusal(
            dispatcher, "the panel batch already has a dispatch record; reconcile it instead."
        )
    admission.fill(dispatcher)
    if dispatcher.closed:
        return refusal(dispatcher, f"{dispatcher.closed}; nothing dispatched.")
    if len(children) > directive.MAX_CHILDREN_PER_REQUEST:
        return refusal(
            dispatcher, f"a panel accepts at most {directive.MAX_CHILDREN_PER_REQUEST} reviewers."
        )
    try:
        children = admission.resolve(dispatcher, children)
    except child_records.SelectionError as exc:
        return refusal(dispatcher, str(exc))
    record = child_dispatch.DispatchRecord(
        identity=identity,
        source="panel",
        merge_policy="record_only",
        owner=dispatcher.execution_id,
        turn=turn,
        base=at,
        children=admission.reserve(dispatcher, identity, children),
    )
    try:
        dispatcher.write(record)
    except OSError as exc:
        return refusal(
            dispatcher, f"could not persist the panel dispatch ({exc}); nothing dispatched."
        )
    panel = admission.enqueue(dispatcher, record, children, width=concurrency)
    admission.admit(dispatcher, panel)
    while panel.pending():
        concurrent.futures.wait(
            dispatcher.unended(), timeout=0.5, return_when=concurrent.futures.FIRST_COMPLETED
        )
        admission.fill(dispatcher)
    del dispatcher.open[identity]
    return _outcome(dispatcher, panel)


def _outcome(
    dispatcher: parallel_dispatch.ParallelDispatcher, panel: admission.OpenDispatch
) -> child_records.DispatchResult:
    """Return one place per reviewer, including the abstentions of missing reviewers."""
    results: list[child_records.ChildResult] = []
    missing: dict[str, child_records.ReturnedChild] = {}
    errors: list[str] = []
    for child in panel.children:
        try:
            result = child.result.result()
        except Exception as exc:
            errors.append(f"watch failed: {str(exc) or type(exc).__name__}")
            continue
        if result.end.status == "never_started":
            # Preserve the individual cause without journaling a returned session.
            missing[child.session_id] = child_records.ReturnedChild("", result.end, None)
        else:
            results.append(result)
    completed = dispatcher.complete(panel.record, results)
    if errors or missing:
        returned = {c.session_id: c for c in completed.children if c}
        returned.update(missing)
        return dataclasses.replace(
            completed,
            message="; ".join(errors) or completed.message,
            children=tuple(returned.get(c.session_id) for c in panel.record.children),
        )
    return completed


def refusal(
    dispatcher: parallel_dispatch.ParallelDispatcher, msg: str
) -> child_records.DispatchResult:
    """Return the result of a panel refused before any reviewer ran, logged once."""
    dispatcher.log(f"PARALLEL: {msg}")
    return child_records.DispatchResult("", False, (), f"[parallel] {msg}")
