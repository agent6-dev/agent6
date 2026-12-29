# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Every session's children: its children by lineage and what its dispatch records say of them.

The dispatch record names the children even when one never started. Older runs without
a dispatch record find their children by the parent named in each child's manifest.
"""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
import time
from collections.abc import Mapping

from agent6 import child_records, json_shape, llm_json, terminal
from agent6.sessions import child_dispatch, completion, layout, lineage, process
from agent6.sessions import manifest as sessions_manifest
from agent6.viewmodel import format, listing, merges
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import status as session_status


@dataclasses.dataclass(frozen=True, slots=True)
class ChildView:
    """One child of a session, as the surfaces show it.

    Attributes:
        session_id: The child's session id.
        number: Its number in its group.
        group: The group it was dispatched in.
        source: Who dispatched it: operator, model or panel; "" when no record says.
        task: Its task text; "" when unknown.
        model: Its selector, None for the worker's own settings.
        route: The `provider/model` its manifest records, or its dispatch until a manifest does;
            "" when neither names one.
        status: The child's own session or launch status; `never started` when its end says
            so. `unreported` means the child's status is unknown, even when its merge failed.
        status_label: One line with the child's status and reason, then what stopped it and what
            its parent did with its work, or the branch a later merge put the work on. For
            unmerged work whose ref only the parent's own clone holds, it ends with that clone.
        end: How its latest execution ended, as its parent recorded it; None until then. A child
            that a dead parent never started has the end the parent's next resume will record.
            `ref` is "" once the repository has no such ref, unless `status_label` names the
            clone that holds it.
        merge: What its parent did with its work; None until the merge step handled it.
        merged_into_parent: The parent session whose chain received the merge, "" without a merge.
        error: A launch, verdict, end or merge diagnostic, or an empty string.
        spend_usd: The cumulative child spend, None while queued.
        usd_partial: Whether unpriced calls make the spend a lower bound; with no spend, the
            spend is unknown (`$?`), as for an ended child whose usage was never settled.
        settled: Whether the parent charged its usage; False while it is unknown.
        launched: Whether the child has a session to inspect, including a live preflight worker.
        current_tool: The tool running now, or an empty string.
        turn: Its latest recorded turn, or None before one.
        tokens: Input, cache and output tokens in its current execution, or None if unreported.
        elapsed_s: Seconds since the child started, frozen at its last event when it ends.
        commits: Its measured commits beyond its start, None when unknown.
        verdict_order: A reviewer's order of attempts, best first.
        verdict_summary: The summary from the reviewer's verdict.
        holds_task: The id of the task this child holds, or None.
        effort: The recorded effort and its source, or "" when unavailable.
    """

    session_id: str
    number: int
    group: str
    source: str
    task: str
    model: str | None
    route: str = ""
    status: str = "not started"
    status_label: str = "not started"
    end: child_records.ChildEnd | None = None
    merge: child_records.ChildMerge | None = None
    error: str = ""
    spend_usd: float | None = 0.0
    usd_partial: bool = False
    settled: bool = False
    launched: bool = False
    current_tool: str = ""
    turn: int | None = None
    tokens: int | None = None
    elapsed_s: int | None = None
    commits: int | None = None
    verdict_order: tuple[str, ...] = ()
    verdict_summary: str = ""
    merged_into_parent: str = ""
    holds_task: str | None = None
    effort: str = ""

    @property
    def model_text(self) -> str:
        """Show what the operator or model requested beside what the child recorded."""
        text = self.route or self.model or ""
        if self.model and self.route and self.model != self.route:
            text += f" ({self.model})"
        if self.effort:
            text += f" effort {self.effort}"
        return text

    def with_status(self, word: str, reason: format.StatusReason = "") -> ChildView:
        """Return the row with its session or launch status and the reason in words."""
        return dataclasses.replace(
            self, status=word, status_label=" ".join(format.status_label(word, reason).split())
        )

    @property
    def number_label(self) -> str:
        """Return the attempt or reviewer number, independent of the model selector."""
        return child_records.number_label(self.number, reviewer=self.source == "panel")

    @property
    def commit_count_text(self) -> str:
        """Return the measured count for the roster, or no label without a measurement."""
        if self.commits is None:
            return ""
        return f"{self.commits} commit{'' if self.commits == 1 else 's'} beyond start"

    @property
    def group_label(self) -> str:
        """Name the attempt or reviewer in the group that numbered it."""
        return f"{self.group} {self.number_label}"


@dataclasses.dataclass(frozen=True, slots=True)
class DispatchView:
    """One dispatch record, as the surfaces show it.

    Attributes:
        identity: The group id.
        source: Who dispatched it.
        state: The record's state, or `unreadable`.
        turn: The turn it was dispatched after.
        base: The chain tip the children were cut from.
        message: The delivered result, or why the record could not be read.
        children: Its children, in child order.
    """

    identity: str
    source: str
    state: str
    turn: int
    base: str
    message: str
    children: tuple[ChildView, ...]


def dispatches_of(
    session_dir: pathlib.Path, *, branch_tips: Mapping[str, str] | None = None, only: str = ""
) -> tuple[DispatchView, ...]:
    """Return a session's dispatch records in dispatch order, the unreadable ones last.

    With no live worker to start or hear a child, a record reads as the next resume writes it.

    Args:
        session_dir: The session's dir.
        branch_tips: The repository's run refs, which show whether a child's ref is still there
            and its merge stamp still covers it; None takes the records' word for both.
        only: The one child to view, its siblings' journals unread; "" for them all.

    Returns:
        The views; none for a session without records.
    """
    directory = child_dispatch.records_dir(session_dir)
    if not directory.is_dir():
        return ()
    state_dir = layout.layout_of(session_dir).state_dir
    parent_live = process.worker_is_alive(session_dir)
    # A child's work goes into the checkout its parent works in: a clone's refs are its own.
    own = _read_manifest(session_dir)
    worktree = own.worktree if own is not None else None
    clone = worktree if worktree is not None and (worktree / ".git").is_dir() else None
    views: list[DispatchView] = []
    unreadable: list[DispatchView] = []
    records: list[child_dispatch.DispatchRecord] = []
    for path in directory.glob("*.json"):
        try:
            records.append(child_dispatch.read_record(path))
        except child_dispatch.DispatchRecordError as exc:
            unreadable.append(DispatchView(path.stem, "", "unreadable", 0, "", str(exc), ()))
    records.sort(key=lambda r: child_dispatch.order_key(r.identity, r.turn))
    unreadable.sort(key=lambda v: child_dispatch.order_key(v.identity, None))
    parent_stopped: bool | None = None
    for recorded in records:
        record = recorded
        # Panel children are recorded in the reviewer bucket.
        bucket = layout.bucket_dir(
            state_dir, layout.EVIDENCE_BUCKET if record.source == "panel" else "runs"
        )
        if not parent_live:
            record = _after_parent(record, bucket)
        if record.state == "settling" and parent_stopped is None:
            scan = session_log.scan_session_log(session_dir / layout.LOGS_NAME)
            parent_stopped = scan.stop_reason in session_status.OPERATOR_STOPS
        views.append(
            DispatchView(
                identity=record.identity,
                source=record.source,
                state=record.state,
                turn=record.turn,
                base=record.base,
                message=record.message,
                children=tuple(
                    _recorded_child(
                        record,
                        child,
                        session_dir.name,
                        bucket,
                        parent_live=parent_live,
                        interrupted=record.state == "settling" and bool(parent_stopped),
                        branch_tips=branch_tips,
                        clone=clone,
                    )
                    for child in record.children
                    if not only or child.session_id == only
                ),
            )
        )
    return (*views, *unreadable)


def _after_parent(
    record: child_dispatch.DispatchRecord, bucket: pathlib.Path
) -> child_dispatch.DispatchRecord:
    """Return the record of a dead parent as its next resume writes it."""
    record = record.interrupted()
    return record.interrupted(
        {
            sid
            for sid in record.launching
            if layout.is_safe_session_id(sid) and _never_ran(bucket / sid)
        }
    )


def _never_ran(child_dir: pathlib.Path) -> bool:
    """Return whether the child has no worker and a journal without a sign that it ran."""
    try:
        return not (
            process.worker_is_alive(child_dir) or session_log.ran(child_dir / layout.LOGS_NAME)
        )
    except OSError:
        return False  # an unreadable journal does not show that it never ran


def children_of(
    session_dir: pathlib.Path,
    dispatches: tuple[DispatchView, ...] | None = None,
    *,
    branch_tips: Mapping[str, str] | None = None,
) -> tuple[ChildView, ...]:
    """Return a session's children: from its records, else from its children's lineage.

    Args:
        session_dir: The session's dir.
        dispatches: Its dispatches when already read.
        branch_tips: The repository's run refs for `dispatches_of`, when this reads them.

    Returns:
        The children in dispatch then child order; none for a session with neither.
    """
    records = dispatches
    if records is None:
        records = dispatches_of(session_dir, branch_tips=branch_tips)
    recorded = tuple(child for view in records for child in view.children)
    if recorded:
        return recorded
    children = (
        _session_child(
            ChildView(directory.name, 0, session_dir.name, "", "", None),
            directory,
            _read_manifest(directory),
        )
        for directory in lineage.children_of(session_dir)
    )
    return tuple(sorted(children, key=lambda child: (child.group, child.number, child.session_id)))


def reported_start(child: child_dispatch.ChildRecord, scan: session_log.LogScan) -> bool:
    """Return whether this execution has started, ignoring any earlier continuation."""
    previous = child.continuation.sequence if child.continuation is not None else 0
    return scan.saw_start and scan.executions > previous


def _read_manifest(child_dir: pathlib.Path) -> sessions_manifest.SessionManifest | None:
    """Return the child's manifest, or None without a readable one."""
    with contextlib.suppress(sessions_manifest.ManifestError):
        return sessions_manifest.read_manifest(child_dir)
    return None


def _session_child(
    row: ChildView,
    child_dir: pathlib.Path,
    manifest: sessions_manifest.SessionManifest | None,
    child: child_dispatch.ChildRecord | None = None,
    *,
    awaited: bool = True,
) -> ChildView:
    commits = None if row.source == "panel" else child_dispatch.read_commit_count(child_dir, child)
    driver = manifest.models.driver if manifest is not None else None
    row = dataclasses.replace(
        row,
        commits=commits,
        route=format.format_model_route(driver) or row.route,
        effort=format.format_model_effort(driver),
    )
    if listing.is_session_husk(child_dir):
        return row
    scan = session_log.scan_session_log(child_dir / layout.LOGS_NAME)
    # Stopped in its setup, a child journals its stop and no start: that stop is its status.
    unstarted = child is not None and not reported_start(child, scan)
    unstarted = unstarted and not (scan.finished and not scan.saw_start)
    # A child whose parent and worker are both gone is not starting: its journal has its status.
    if child is not None and unstarted and (awaited or child.end is not None):
        return dataclasses.replace(
            row.with_status("starting"), launched=process.worker_is_alive(child_dir)
        )
    status, reason = session_status.status_for_session_dir(child_dir, scan.status_facts())
    live = status in session_status.LIVE_STATUS_WORDS
    end = time.time() if live else scan.end_ep or scan.last_ep
    usage = scan.budget.tracker
    counts = (
        usage.input_tokens,
        usage.output_tokens,
        usage.cache_read_tokens,
        usage.cache_write_tokens,
    )
    if not row.source and manifest is not None and manifest.parallel is not None:
        row = dataclasses.replace(
            row,
            group=manifest.parallel.group or row.group,
            number=manifest.parallel.number,
            source="panel" if child_dir.parent.name == layout.EVIDENCE_BUCKET else "",
            task=scan.task_label.task or manifest.user_task,
        )
    row = dataclasses.replace(
        row.with_status(status, reason),
        launched=True,
        current_tool=scan.current_tool if live else "",
        turn=scan.turn,
        elapsed_s=max(0, int(end - scan.start_ep))
        if end is not None and scan.start_ep is not None
        else None,
        tokens=sum(n for n in counts if n is not None)
        if any(n is not None for n in counts)
        else None,
        spend_usd=scan.budget.usd_so_far,
        usd_partial=scan.budget.session.usd_partial,
    )
    # Until the parent records the end, only the child's journal says what stopped it.
    if row.status_label == "stopped" and scan.stopped_by and (child is None or child.end is None):
        row = dataclasses.replace(row, status_label=child_records.STOP_WORDS[scan.stopped_by])
    if child is not None and row.source == "panel":
        try:
            verdict = completion.read_completion(child_dir)
        except completion.CompletionError as exc:
            row = dataclasses.replace(row, error=str(exc))
        else:
            obj = (
                llm_json.extract_json(verdict.text, prefer=("order", "findings"))
                if verdict and verdict.stop_reason != "reply_cut"
                else None
            )
            if obj is not None:
                order = obj.get("order")
                row = dataclasses.replace(
                    row,
                    verdict_order=format.string_tuple(order) if json_shape.is_array(order) else (),
                    verdict_summary=str(obj.get("summary") or ""),
                )
    return row


def _recorded_child(
    record: child_dispatch.DispatchRecord,
    child: child_dispatch.ChildRecord,
    parent: str,
    bucket: pathlib.Path,
    *,
    parent_live: bool,
    interrupted: bool,
    branch_tips: Mapping[str, str] | None,
    clone: pathlib.Path | None,
) -> ChildView:
    row = ChildView(
        child.session_id,
        child.number,
        record.identity,
        record.source,
        child.task,
        child.model,
        route=child.settings.route.spec if child.settings else "",
        holds_task=record.node_id if child.session_id in record.holders else None,
    )
    if not layout.is_safe_session_id(child.session_id):
        return dataclasses.replace(row.with_status("failed"), error="invalid child session id")
    if child.queued:
        # A continuation can already have a journal, but it belongs to the previous execution.
        return dataclasses.replace(row.with_status("queued"), spend_usd=None)
    child_dir = bucket / child.session_id
    manifest = _read_manifest(child_dir)
    awaited = parent_live or process.worker_is_alive(child_dir)
    row = _session_child(row, child_dir, manifest, child, awaited=awaited)
    usage = child.usage
    if usage is not None:
        row = dataclasses.replace(
            row,
            spend_usd=usage.usd,
            usd_partial=usage.usd_partial,
            settled=child.settled,
        )
    elif child.end is not None:
        # The live scan's figure is not what it spent: unknown, or nothing if it never started.
        unknown = child.end.status != "never_started"
        row = dataclasses.replace(row, spend_usd=0.0, usd_partial=unknown)
    if child.end is not None:
        checkout = None
        # An earlier execution's stamp does not cover work that never started or did not import.
        if manifest and child.end.status != "never_started" and not child.import_error:
            checkout = merges.merged_into_checkout(manifest, branch_tips)
        row = _ended_child(row, record, child, child.end, parent, checkout, interrupted=interrupted)
        return _with_ref_place(row, checkout, branch_tips=branch_tips, clone=clone)
    if record.state == "complete" and not row.launched:
        # Submitted to a launch that failed: the group's message says what happened.
        return dataclasses.replace(row.with_status("unreported"), error=record.message)
    if not row.launched and not awaited:
        return row.with_status("unreported")
    if child.submitted and not row.launched:
        row = row.with_status("starting")
    elif record.state == "running" and not row.launched and record.source != "panel":
        row = row.with_status("unreported" if child.reported else "starting")
    return row


def _with_ref_place(
    row: ChildView,
    checkout: str | None,
    *,
    branch_tips: Mapping[str, str] | None,
    clone: pathlib.Path | None,
) -> ChildView:
    """Return an ended child's row with its ref only where a reader can find it.

    Args:
        row: The row, with its end and merge.
        checkout: The branch its own merge stamp names, or None.
        branch_tips: The repository's run refs, or None when they were not read.
        clone: The parent's own clone, or None when it has none.

    Returns:
        The row as it is for a ref the repository holds, or where nothing says which one does.
        Unmerged work in the clone alone has a label that names the clone. Any other ref is
        blank: it is gone, or it holds merged work or a reviewer's checkout.
    """
    end, merge = row.end, row.merge
    if end is None or not end.ref or end.ref in (branch_tips or ()):
        return row
    if clone is None and branch_tips is None:
        return row
    settled = merge is not None and merge.status in ("merged", "no_changes")
    if clone is None or checkout or settled or row.source == "panel":
        return dataclasses.replace(row, end=dataclasses.replace(end, ref=""))
    place = f"ref in its parent's worktree {terminal.printable_name(str(clone))}"
    return dataclasses.replace(row, status_label=f"{row.status_label} · {place}")


def _ended_child(
    row: ChildView,
    record: child_dispatch.DispatchRecord,
    child: child_dispatch.ChildRecord,
    end: child_records.ChildEnd,
    parent: str,
    checkout: str | None,
    *,
    interrupted: bool,
) -> ChildView:
    merge = child.merge
    if end.status == "never_started":
        row = row.with_status("never started")
    elif not row.launched:
        # The parent holds its end; the child's own record is gone.
        row = row.with_status("unreported")
    label, error = _outcome(row, end, merge, parent, record.place(child.session_id), checkout)
    unmerged = merge is None and not checkout and end.status == "finished"
    if interrupted and unmerged and end.ref and end.commits != 0:
        label += " · not merged: parent stopped"
    if child.import_error:
        # The error names no path: the row says where the clone is, unless its label does.
        named = child_records.kept_clone_words(end.kept_clone) in label
        error = child_records.error_with_clone(child.import_error, "" if named else end.kept_clone)
    if child.continue_error:
        error = "; ".join(filter(None, (error, f"cannot continue: {child.continue_error}")))
    return dataclasses.replace(
        row,
        status_label=" ".join(label.split()),
        end=end,
        merge=merge,
        merged_into_parent=parent if merge is not None and merge.status == "merged" else "",
        error=error,
        current_tool="",
    )


def _outcome(
    row: ChildView,
    end: child_records.ChildEnd,
    merge: child_records.ChildMerge | None,
    parent: str,
    rank: str,
    checkout: str | None,
) -> tuple[str, str]:
    """Return a row's label and error from the child's status, its end and its merge.

    Args:
        row: The row with the child's own status.
        end: How it ended.
        merge: What its parent did with its work; None before the merge step.
        parent: The parent's session id.
        rank: Its place in its task's ranking; "" when it was not ranked.
        checkout: The branch its own merge stamp names, shown in place of its parent's merge.

    Returns:
        The label: the child's status, what stopped it, then the merge of a child that left a
        result, with its place. The error: why it never started or left no result, or why its
        merge failed.
    """
    label = row.status_label
    if end.stopped_by:
        stop = child_records.STOP_WORDS[end.stopped_by]
        # The cause's phrase says the bare `stopped` itself.
        label = stop if label == "stopped" else f"{label} · {stop}"
    error = row.error if end.has_result else end.error or row.error
    if checkout:
        kept = child_records.kept_clone_words(end.kept_clone)
        return f"{label} · {format.checkout_merge_label(checkout)}{kept}", error
    if end.status == "stopped" and (merge is None or merge.status in ("no_changes", "retained")):
        work = child_records.stopped_work("retained" if end.ref else "", end.kept_clone)
        return f"{label} · {work}", error
    if merge is None:
        return label, error
    if merge.status == "merged":
        label += f" · {format.parent_merge_label(parent, merge.sha)}"
    elif end.has_result:
        label += f" · {merge.status.replace('_', ' ')}"
        if rank and merge.status in ("retained", "no_changes"):
            label += f" ({rank})"
    if merge.status == "conflict":
        error = merge.conflict_words
    elif merge.status == "failed":
        error = merge.error
    return label, error
