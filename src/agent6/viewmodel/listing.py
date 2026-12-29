# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Scan session dirs into the listing rows every front-end's hub shows.

Directory discovery and row assembly share the journal scanner and status helpers,
so the CLI, TUI and web listings cannot disagree.
"""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
from collections.abc import Callable, Collection, Container, Iterable, Mapping, Sequence
from typing import NotRequired, TypedDict

from agent6 import errors, kinds, paths
from agent6.sessions import child_dispatch, ipc_questions, ipc_steer, layout, process
from agent6.sessions import manifest as sessions_manifest
from agent6.vcs.git import ref_read, tree_read
from agent6.viewmodel import comparison, events, format, merges, review
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import status as session_status


def session_mtime(session_dir: pathlib.Path) -> float:
    """Return the last recorded event time, or the manifest start time without events."""
    last_ep = session_log.last_event_epoch(session_dir / layout.LOGS_NAME)
    if last_ep is not None:
        return last_ep
    with contextlib.suppress(sessions_manifest.ManifestError):
        if started := events.event_epoch(sessions_manifest.read_manifest(session_dir).start_ts):
            return started
    # Legacy state without recorded times has only filesystem metadata.
    for candidate in (
        session_dir / layout.LOGS_NAME,
        session_dir / sessions_manifest.MANIFEST_NAME,
        session_dir,
    ):
        with contextlib.suppress(OSError):
            return candidate.stat().st_mtime
    return 0.0


def session_dirs(
    state_dir: pathlib.Path, buckets: Iterable[str] = layout.HUB_BUCKETS
) -> list[pathlib.Path]:
    """Return every session dir a listing shows, newest first by last activity, then by id.

    Args:
        state_dir: The repo's state dir.
        buckets: The bucket names under `sessions/` to walk; the hub's by default.

    Returns:
        The session dirs, husks skipped.
    """
    dirs = listed_dirs(state_dir, buckets)
    dirs.sort(key=lambda d: (-session_mtime(d), d.name))
    return dirs


def listed_dirs(
    state_dir: pathlib.Path, buckets: Iterable[str] = layout.HUB_BUCKETS
) -> list[pathlib.Path]:
    """Return every session dir a listing shows, in no order: the sort reads each journal's tail.

    Args:
        state_dir: The repo's state dir.
        buckets: The bucket names under `sessions/` to walk; the hub's by default.

    Returns:
        The session dirs, husks skipped.
    """
    dirs: list[pathlib.Path] = []
    for name in buckets:
        bucket = layout.bucket_dir(state_dir, name)
        if bucket.is_dir():
            dirs.extend(p for p in bucket.iterdir() if p.is_dir() and not is_session_husk(p))
    return dirs


def newest_session_dir(buckets: Iterable[pathlib.Path]) -> pathlib.Path | None:
    """Return the most recently active session dir across the given bucket dirs.

    Husks are skipped: a crash-orphaned dir is newer than the real runs, and returning
    it would point a bare `attach` at a phantom no listing shows.

    Args:
        buckets: The bucket dirs in scope; a missing one is skipped.

    Returns:
        The newest session dir by last activity, or None when no bucket holds one.
    """
    runs: list[pathlib.Path] = []
    for bucket in buckets:
        if bucket.is_dir():
            runs.extend(p for p in bucket.iterdir() if p.is_dir() and not is_session_husk(p))
    dirs = sorted(runs, key=session_mtime, reverse=True)
    return dirs[0] if dirs else None


def is_session_husk(session_dir: pathlib.Path) -> bool:
    """Return whether a session dir never started: no manifest, no log, no live worker.

    A dir with a live worker is a just-launched run in its pre-manifest preflight
    window and stays listed as "starting". Listings skip husks, and an id lookup must
    not let one shadow a real run of the same id in another bucket.

    Args:
        session_dir: The session's state dir.

    Returns:
        True when the dir has none of the three.
    """
    return not layout.session_has_record(session_dir) and not process.worker_is_alive(session_dir)


@dataclasses.dataclass(frozen=True, slots=True)
class SessionSummary:
    """One listing row: everything a hub or `sessions list` needs, uncolored.

    Attributes:
        session_id: The session's id.
        mode: "run", "plan", "ask", "reviewer", "machine" (a draft) or "?".
        task_label: The original task and latest continuation, before display clipping.
        status: The status word (created, starting, running, waiting, dead, passed,
            answered, planned, finished, stopped, undone, failed).
        detail: The detail beside the word: the end reason when failed, what it waits
            on when waiting, or a pending stop after the step.
        stop_reason: The last `session.stop` reason word; "" while the session runs.
        cost_usd: The cumulative spend across executions.
        usd_partial: `cost_usd` is a lower bound: some execution had unpriced spend.
        last_activity: The last-activity time as epoch seconds.
        merge: The parent-chain merge and the unmerged mark from the run refs.
        verification: The gate verdict from the gate facts, not the status word: the
            compare table and the judge read it.
        parent: The session that dispatched this child, the row it nests under.
        queued: The reservations without a session of their own.
        number: The child number within its group.
        plan_observed_points: The plan movement observed over the session, in points.
        plan_cap: The plan's points cap, `[budget].max_plan_points`.
        plan_used_percent: The account's reading; 0 unless a plan provider answered.
        model: The manifest's provider/model route for this execution.
        role: The role whose keys that model runs with; "" when no driver was recorded.
        worktree: The linked worktree the run works in, "" for a run in the checkout.
        worktree_missing: The refusal when the recorded worktree is absent in this home.
        branch: The run's branch while the caller's branch-tips snapshot holds it; "" without
            a snapshot, a branch or a commit on it.
        base_sha: The commit the run started from, as the manifest recorded it; "" when it
            started with no commit, or unknown.
        source_tip: The last commit the run made or merged from a child; "" before one.
        retained_ref: The imported model-owned ref when present in the tips snapshot.
        open_findings: The open grounded findings by severity, from the journal's review fold.
    """

    session_id: str
    mode: str
    task_label: session_status.TaskLabel
    status: str
    detail: format.StatusReason
    cost_usd: float
    usd_partial: bool
    last_activity: float
    stop_reason: str = ""
    merge: merges.MergeState = dataclasses.field(default_factory=merges.MergeState)
    verification: kinds.Verification | None = None
    parent: str = ""
    queued: tuple[child_dispatch.ChildRecord, ...] = ()
    number: int | None = None
    plan_observed_points: float = 0.0
    plan_cap: float = 0.0
    plan_used_percent: float = 0.0
    model: str = ""
    role: str = ""
    worktree: str = ""
    worktree_missing: str = ""
    branch: str = ""
    base_sha: str = ""
    source_tip: str = ""
    retained_ref: str = ""
    open_findings: review.SeverityCounts = dataclasses.field(default_factory=review.SeverityCounts)

    @property
    def unmerged(self) -> bool:
        """Whether the run holds work outside its recorded merges."""
        return self.merge.unmerged

    @property
    def usage_cell(self) -> str:
        """The session's cost as `usage_cell` spells it."""
        if self.status == "queued":
            return ""
        return session_status.usage_cell(
            self.cost_usd,
            partial=self.usd_partial,
            plan_observed_points=self.plan_observed_points,
            plan_used_percent=self.plan_used_percent,
        )

    def status_cell(self, *, narrow: bool = False) -> str:
        """Return the status with its reason, its merge mark and the open findings.

        Args:
            narrow: Leave out the reason and the findings, which a narrow table has no room for.

        Returns:
            `passed · unmerged · open findings: 1 block`.
        """
        label = self.merge.status_label(self.mode, self.status, "" if narrow else self.detail)
        note = "" if narrow else self.merge_note()
        return f"{label} · {note}" if note else label

    def status_cells(self, *, narrow: bool = False) -> tuple[str, ...]:
        """Return the status cell, then what is left of it as one whole part after another goes.

        The open findings go first, then what follows a colon in the reason, the reason from its
        end, the merge mark and the mode; the status word stays.

        Args:
            narrow: Start without the reason and the findings.

        Returns:
            The cells, each a part shorter than the one before.
        """
        word = format.listing_status_label(self.mode, self.status).split(" · ")
        mark = self.status_cell(narrow=True).split(" · ")[len(word) :]
        label = self.merge.status_label(self.mode, self.status, self.detail).split(" · ")
        reason = label[len(word) : len(word) if narrow else len(label) - len(mark)]
        notes = [note.partition(": ")[0] for note in reason]
        shorter = [[*word, *notes[:n], *mark] for n in range(len(notes), -1, -1)]
        parts = [[*word, *reason, *mark], *shorter, word, word[-1:]]
        cells = (self.status_cell(narrow=narrow), *(" · ".join(p) for p in parts))
        return tuple(dict.fromkeys(cells))

    def id_cell(self, *, winner: bool, column: bool = False) -> str:
        """Return the id cell every listing shows: the id, then the winner and worktree marks.

        Args:
            winner: The session won its group's comparison.
            column: The cell stands in a table's column, which has no room for the sentence on a
                missing worktree: a mark stands for it.

        Returns:
            The cell.
        """
        cell = f"{self.session_id} {format.WINNER_GLYPH}" if winner else self.session_id
        if not self.worktree:
            return cell
        if not self.worktree_missing:
            return f"{cell} {format.WORKTREE_MARK}"
        return f"{cell} {format.WORKTREE_GONE_MARK if column else f'({self.worktree_missing})'}"

    def merge_note(self) -> str:
        """Return what stands before a clean merge, the words every listing shows.

        Returns:
            `open findings: 2 block, 1 warn`; "" with none open.
        """
        counts = dataclasses.asdict(self.open_findings)
        found = ", ".join(f"{n} {severity}" for severity, n in counts.items() if n)
        return f"open findings: {found}" if found else ""


@dataclasses.dataclass(frozen=True, slots=True)
class ListingRow:
    """One listing row: a session and the children nested under it, rows themselves."""

    summary: SessionSummary
    children: tuple[ListingRow, ...] = ()

    @property
    def group_last_activity(self) -> float:
        """The row's last activity: its own or a child's, whichever is later."""
        return max(
            (self.summary.last_activity, *(child.group_last_activity for child in self.children))
        )


def nested_rows(summaries: Iterable[SessionSummary]) -> list[ListingRow]:
    """Nest each child under its listed parent; rows sort newest activity first, then by id.

    Args:
        summaries: The sessions to list.

    Returns:
        The rows, every session appearing once: a child whose parent is not listed
        stays a row of its own; children keep child order under their parent.
    """
    items = [s for s in summaries if not is_reviewer_record(s)]
    # A queued continuation shadows its old session until launch or cancellation.
    # Only a live parent launches a queued child, so an ended parent's reservations list nothing.
    reservations = {
        c.session_id: SessionSummary(
            c.session_id,
            "run",
            session_status.TaskLabel(c.task),
            "queued",
            "",
            0,
            False,
            0,
            parent=s.session_id,
            number=c.number,
            model=c.settings.route.spec if c.settings else c.model or "",
        )
        for s in items
        if s.status in session_status.LIVE_STATUS_WORDS
        for c in s.queued
        if layout.is_safe_session_id(c.session_id) and c.session_id != s.session_id
    }
    items = [s for s in items if s.session_id not in reservations]
    items.extend(reservations.values())
    by_id = {s.session_id: s for s in items}
    by_parent: dict[str, list[SessionSummary]] = {}
    for s in items:
        if s.parent and s.parent in by_id and s.parent != s.session_id:
            by_parent.setdefault(s.parent, []).append(s)
    placed: set[str] = set()

    def row(s: SessionSummary) -> ListingRow:
        placed.add(s.session_id)
        children = sorted(by_parent.get(s.session_id, ()), key=_child_order)
        return ListingRow(s, tuple(row(ln) for ln in children if ln.session_id not in placed))

    roots = [s for s in items if not (s.parent in by_id and s.parent != s.session_id)]
    rows = [row(s) for s in roots]
    # A parent chain that loops reaches no root: its sessions are rows.
    rows.extend(row(s) for s in items if s.session_id not in placed)
    rows.sort(key=lambda r: (-r.group_last_activity, r.summary.session_id))
    return rows


@dataclasses.dataclass(frozen=True, slots=True)
class SamePathRuns:
    """Runs with shared paths and the dispatch records missing from the rank exclusions."""

    shared: dict[str, tuple[str, ...]]
    unreadable: tuple[str, ...]


def same_path_runs(
    cwd: pathlib.Path, session_dir: pathlib.Path, base: str, tip: str
) -> SamePathRuns:
    """Return the other ended, unmerged runs that changed paths a run changed.

    A merge reports them: each one's own merge now meets the work this run merged.
    An attempt the run ranked out is an alternative to that work, and is left out.

    Args:
        cwd: The repository.
        session_dir: The run's directory; the run is left out of the answer.
        base: The commit it started from; "" when it started with no commit.
        tip: Its tip.

    Returns:
        The shared paths by run, newest activity first, and any unreadable dispatch ids.
    """

    def changed(old: str, new: str) -> frozenset[str]:
        try:
            base = old or tree_read.empty_tree(cwd)
            return frozenset(tree_read.tree_diff_paths(cwd, base, new))
        except errors.GitError:
            return frozenset()

    mine = changed(base, tip)
    tips = ref_read.run_ref_tips(cwd)
    left_out = {session_dir.name}
    unreadable: list[str] = []
    for path in sorted(child_dispatch.records_dir(session_dir).glob("*.json")):
        try:
            record = child_dispatch.read_record(path)
        except child_dispatch.DispatchRecordError:
            unreadable.append(path.stem)
            continue
        left_out.update(
            child.session_id for child in record.children if record.outranked(child.session_id)
        )
    others = [
        s
        for d in session_dirs(paths.state_dir(cwd), layout.SESSION_BUCKETS)
        if d.name not in left_out
        and (s := summarize_session_dir(d, branch_tips=tips, repo=cwd)).unmerged
        and s.status in format.ENDED_WORDS
        and s.source_tip
    ]
    others.sort(key=lambda s: s.last_activity, reverse=True)
    shared_paths = {
        s.session_id: tuple(sorted(shared))
        for s in others
        if (shared := mine & changed(s.base_sha, s.source_tip))
    }
    return SamePathRuns(shared_paths, tuple(unreadable))


def rows_for(
    cwd: pathlib.Path,
    dirs: Collection[pathlib.Path],
    *,
    warn: Callable[[str], None] | None = None,
) -> tuple[list[ListingRow], set[str]]:
    """Return the listing rows of a repository's session dirs and the group winners' ids.

    Only the unmerged marks need agent6's git: where it cannot run in the checkout's jail,
    no row carries one.

    Args:
        cwd: The repository.
        dirs: The session dirs to list, as `session_dirs` returns them.
        warn: Told why the rows carry no unmerged mark; None tells no one.

    Returns:
        The nested rows, newest activity first, and the ids of the compare winners.
    """
    tips: dict[str, str] | None = None
    if dirs:
        try:
            tips = ref_read.run_ref_tips(cwd)
        except errors.GitJailUnavailableError as exc:
            if warn is not None:
                warn(f"The list leaves out the unmerged marks: {exc}")
    winners = {d.name for d in dirs if comparison.is_winner(d)}
    rows = nested_rows(summarize_session_dir(d, branch_tips=tips, repo=cwd) for d in dirs)
    return rows, winners


def is_reviewer_record(summary: SessionSummary) -> bool:
    """Return whether a session is a reviewer its parent dispatched.

    The parent's dispatch roster lists reviewers; they have no top-level work row.

    Args:
        summary: The session.

    Returns:
        True for a dispatched session of the `reviewer` kind.
    """
    return bool(summary.parent) and summary.mode == "reviewer"


def _child_order(child: SessionSummary) -> tuple[int, str]:
    """Return the sort key placing children in child order, then by id."""
    return (child.number or 0, child.session_id)


def children_of(
    state_dir: pathlib.Path, parent: str, *, branch_tips: Mapping[str, str] | None = None
) -> list[SessionSummary]:
    """Return the children whose manifests name a parent, in child order.

    Args:
        state_dir: The repo's state dir.
        parent: The dispatching session's id.
        branch_tips: The caller's branch-tips snapshot; with it each child carries its
            unmerged mark.

    Returns:
        The children's summaries.
    """
    children = [
        s
        for d in session_dirs(state_dir)
        if (s := summarize_session_dir(d, branch_tips=branch_tips)).parent == parent
        and not is_reviewer_record(s)
    ]
    return sorted(children, key=_child_order)


class SummaryRow(TypedDict):
    """The listing payload, with meanings on its builders."""

    session_id: str
    mode: str
    task: str
    task_line: str
    continued_task: str
    status: str
    status_detail: str
    stop_reason: str
    status_label: str
    status_level: str
    last_activity: float
    when: str
    cost_usd: float | None
    usd_partial: bool
    plan_observed_points: float
    plan_cap: float
    usage: str
    model: str
    role: str
    id_cell: str
    unmerged: bool
    retained_ref: str | None
    verification: kinds.Verification | None
    winner: bool
    number: int | None
    parent: str
    worktree: str | None
    branch: str | None
    open_findings: dict[str, int]
    merge_note: str
    children: list[SummaryRow]
    group_last_activity: NotRequired[float]


def row_json(row: ListingRow, *, winners: Container[str]) -> SummaryRow:
    """Return a listing row and its nested children as JSON.

    Attributes:
        group_last_activity: The group's latest activity time in epoch seconds.
        when: The rendered group activity time.

    Args:
        row: The row.
        winners: The ids of the compare winners.

    Returns:
        The `summary_row` dict with group activity and a rendered `when`.
    """
    out = summary_row(
        row.summary,
        winner=row.summary.session_id in winners,
        children=[row_json(ln, winners=winners) for ln in row.children],
    )
    if row.children:
        out["group_last_activity"] = row.group_last_activity
    out["when"] = format.format_when(row.group_last_activity) if row.group_last_activity else ""
    return out


def summary_row(
    s: SessionSummary,
    *,
    winner: bool = False,
    children: Sequence[SummaryRow] = (),
) -> SummaryRow:
    """Return one listing row as JSON, the shape `sessions list --json` and `/api/hub` share.

    Attributes:
        session_id: The session identifier.
        mode: The session mode.
        task: The operator's words, whole.
        task_line: The task clipped to 200 characters, then a newline and `continued: <steer>`,
            clipped the same way, when a resume steer exists.
        continued_task: The latest resume steer, whole; empty without a continuation.
        status: The lifecycle status word.
        status_detail: The detail explaining the status.
        stop_reason: The last journaled end reason, or an empty string while running.
        status_label: The rendered status with mode and unmerged marks.
        status_level: The status presentation level.
        last_activity: The last activity time in epoch seconds.
        when: The rendered last activity time.
        cost_usd: The session's cumulative spend in USD.
        usd_partial: Whether unpriced usage makes spend a lower bound.
        plan_observed_points: The plan movement observed over the session, in points.
        plan_cap: The subscription points cap.
        usage: The rendered usage cell: plan points, dollars, or both.
        model: The resolved provider/model route.
        role: The role the session runs as, or an empty string when no driver was recorded.
        id_cell: The session identifier with winner and worktree marks.
        unmerged: Whether the run has agent6-owned work outside its recorded merges.
        retained_ref: The retained model-owned ref, or null without one.
        verification: The gate verdict, or null without a verdict.
        number: The child number, or null outside a group.
        parent: The session that dispatched this child.
        worktree: The linked worktree path, or null in the operator's checkout.
        branch: The run's branch while it exists, or null.
        open_findings: The open grounded findings by severity: `block`, `warn`, `nit`.
        merge_note: The rendered open findings; "" with none open.

        winner: Whether this child won its comparison.
        children: Nested listing rows for this parent's children.

    Args:
        s: The row's summary.
        winner: The row is its group's compare winner.
        children: The nested child rows, as `row_json` builds them.

    Returns:
        The row, with the status cell rendered as `status_label` and `status_level` so a client
        needs no copy of the status maps, and `task_line` with an optional continuation line.
    """
    return {
        "session_id": s.session_id,
        "mode": s.mode,
        "task": s.task_label.task,
        "task_line": s.task_label.line(),
        "continued_task": s.task_label.continued_task,
        "status": s.status,
        "status_detail": str(s.detail),
        "stop_reason": s.stop_reason,
        "status_label": s.merge.status_label(s.mode, s.status, s.detail),
        "status_level": format.status_level(s.status),
        "last_activity": s.last_activity,
        "when": format.format_when(s.last_activity) if s.last_activity else "",
        "cost_usd": None if s.status == "queued" else s.cost_usd,
        "usd_partial": s.usd_partial,
        "plan_observed_points": s.plan_observed_points,
        "plan_cap": s.plan_cap,
        "usage": s.usage_cell,
        "model": s.model,
        "role": s.role,
        "id_cell": s.id_cell(winner=winner),
        "unmerged": s.unmerged,
        "retained_ref": s.retained_ref or None,
        "verification": s.verification,
        "winner": winner,
        "number": s.number,
        "parent": s.parent,
        "worktree": s.worktree or None,
        "branch": s.branch or None,
        "open_findings": dataclasses.asdict(s.open_findings),
        "merge_note": s.merge_note(),
        "children": list(children),
    }


def session_is_live(session_dir: pathlib.Path) -> bool:
    """Return whether anything will read what the operator writes to this session.

    Derived from the status word, so a surface cannot disagree with the label it shows.

    Args:
        session_dir: The session's state dir.

    Returns:
        True while the status word is in `LIVE_STATUS_WORDS`.
    """
    logs = session_dir / layout.LOGS_NAME
    facts = (
        session_log.scan_session_log(logs).status_facts()
        if logs.is_file()
        else session_status.StatusFacts()
    )
    return (
        session_status.status_for_session_dir(session_dir, facts)[0]
        in session_status.LIVE_STATUS_WORDS
    )


def needs_new_work(
    *,
    finished: bool,
    stop_reason: str,
    verification: kinds.Verification | None,
    session_dir: pathlib.Path | None = None,
) -> bool:
    """Return whether a bare resume of a run in this state would have nothing to do.

    The one predicate behind the resume refusal, the web composer's hint and the
    wire's `needs_new_work`. A bare resume of such a run spends a call, answers in
    prose, records a silent_finish and leaves a passed run reading as failed.

    Args:
        finished: A session.stop was seen.
        stop_reason: The session.stop reason word.
        verification: The final verification word, or None when unknown.
        session_dir: Where to check for waiting input. A fork takes none from its source.

    Returns:
        True only for a `finish_session` end over a tree the gate certified green or
        that no gate judged, with no answer or instruction waiting.
    """
    if (
        not finished
        or stop_reason != "finish_session"
        or verification not in ("passed", "not_applicable")
    ):
        return False
    return session_dir is None or not (
        ipc_questions.saved_question_answers(session_dir)
        or ipc_steer.slot_instruction(session_dir)
        or ipc_steer.queued_steers(session_dir)
    )


def finished_needs_new_work(session_dir: pathlib.Path) -> bool:
    """Return `needs_new_work` over the run's log and dir, for a verb that holds only the dir."""
    scan = session_log.scan_session_log(session_dir / layout.LOGS_NAME)
    return needs_new_work(
        finished=scan.finished,
        stop_reason=scan.stop_reason,
        verification=scan.verification,
        session_dir=session_dir,
    )


def unreadable_reason(session_dir: pathlib.Path, exc: sessions_manifest.ManifestError) -> str:
    """Return why a session whose manifest did not read refuses the actions that need it.

    Resume, fork and merge read it first, so a record in a manifest version this agent6 does
    not read, or a broken one, refuses each; a manifest not written yet refuses nothing here.

    Args:
        session_dir: The session's state dir.
        exc: The read's error.

    Returns:
        `unreadable manifest: <cause>`, or "" when the file does not exist.
    """
    if not (session_dir / sessions_manifest.MANIFEST_NAME).exists():
        return ""
    return f"unreadable manifest: {exc}"


def manifest_resume_blocker(manifest: sessions_manifest.SessionManifest, session_id: str) -> str:
    """Return why a session's manifest refuses direct resume, or "".

    A child's tree is no checkout's once its clone is gone, and a worktree run whose worktree
    is gone continues through `fork`.

    Args:
        manifest: The session's manifest.
        session_id: The session's id.

    Returns:
        The reason, naming the `agent6 fork` command when one continues the run, or "".
    """
    if manifest.parallel is not None:
        return (
            f"{session_id} is a child of {manifest.parallel.parent}; its parent can continue"
            " it with steer_child after it stops. Direct child resume is unavailable;"
            f' `agent6 fork {session_id} --steer "..."` starts independent work.'
        )
    return sessions_manifest.worktree_blocker(manifest.worktree)


def resume_blocker(session_dir: pathlib.Path) -> str:
    """Return why the session's state cannot be resumed at all, or "".

    A manifest that cannot be read refuses first, as `agent6 resume` reads it first; a parent
    has no loop, a child's tree is no checkout's once its clone is gone, a worktree run whose
    worktree is gone continues through `fork`, and a run that never reached a turn has no
    snapshot.

    Args:
        session_dir: The session's state dir.

    Returns:
        The reason, naming the `agent6 fork` command when one continues the run; "" when
        no such state blocker applies.
    """
    try:
        m = sessions_manifest.read_manifest(session_dir)
    except sessions_manifest.ManifestError as exc:
        if unreadable := unreadable_reason(session_dir, exc):
            return unreadable
    else:
        if blocker := manifest_resume_blocker(m, session_dir.name):
            return blocker
    if not (session_dir / "loop_state.json").is_file():
        return "no resume snapshot; start the task again"
    return ""


def live_sessions_in_checkout(state_dir: pathlib.Path) -> tuple[str, ...]:
    """Return the ids of the live sessions working in the repository's own checkout.

    A worktree run, a fork and a child work elsewhere and are left out; a session
    whose manifest cannot be read counts, since nothing says it works elsewhere.

    Args:
        state_dir: The repository's state dir.

    Returns:
        The session ids, in listing order.
    """
    live: list[str] = []
    for session_dir in session_dirs(state_dir):
        if not process.worker_is_alive(session_dir):
            continue
        manifest: sessions_manifest.SessionManifest | None = None
        with contextlib.suppress(sessions_manifest.ManifestError):
            manifest = sessions_manifest.read_manifest(session_dir)
        if manifest is None or (manifest.worktree is None and manifest.parallel is None):
            live.append(session_dir.name)
    return tuple(live)


def undone_refusal(session_id: str, scan: session_log.LogScan) -> str:
    """Return the refusal resume, merge and undo share for a run `/undo` took back.

    Args:
        session_id: The run's id.
        scan: The scan of its journal.

    Returns:
        The refusal, then the `agent6 resume` command for the fork that continues the run;
        "" when its last end is no undo.
    """
    if not scan.finished or scan.stop_reason != "undone":
        return ""
    return (
        f"session {session_id!r} was taken back by /undo; its continuation is {scan.undone_to}:\n"
        f'    agent6 resume {scan.undone_to} --steer "<the message, edited>"'
    )


def needs_new_work_refusal(session_id: str) -> str:
    """Return the refusal `agent6 resume` and the web composer share for a finished run."""
    return (
        f"session {session_id!r} already finished (the agent called finish_session)."
        " Give it new work with:\n"
        f'    agent6 resume {session_id} --steer "<what to do next>"'
    )


def existing_branch(
    manifest: sessions_manifest.SessionManifest | None, branch_tips: Mapping[str, str] | None
) -> str:
    """Return the run's branch while the tips snapshot holds it, else "".

    The manifest names the branch at run start and git creates it at the first commit, so
    a run that never committed has none to review or merge.

    Args:
        manifest: The run's manifest, or None when unreadable.
        branch_tips: The caller's `ref_read.run_ref_tips` snapshot, or None without one.

    Returns:
        The branch name, or "" without a manifest, a snapshot, a branch or a commit on it.
    """
    if manifest is None or branch_tips is None or not manifest.run_branch:
        return ""
    return manifest.run_branch if manifest.run_branch in branch_tips else ""


def summarize_session_dir(
    session_dir: pathlib.Path,
    *,
    branch_tips: Mapping[str, str] | None = None,
    repo: pathlib.Path | None = None,
    whole_reason: bool = False,
) -> SessionSummary:
    """Fold a session dir's journal and manifest into one listing row.

    The journal owns the original task and resume steer; the manifest is a fallback
    only before the journal records a task.

    Args:
        session_dir: The session's state dir.
        repo: The repository for checking a parent merge against current child refs.
        branch_tips: The caller's `ref_read.run_ref_tips` snapshot; with it the row says
            whether the chain or branch still holds commits no merge stamped, without
            it `unmerged` stays False (no mark, never a wrong one).
        whole_reason: Keep the whole reason of a manifest that cannot be read.

    Returns:
        The row.
    """
    logs = session_dir / layout.LOGS_NAME
    scan = session_log.scan_session_log(logs) if logs.is_file() else session_log.LogScan()
    manifest: sessions_manifest.SessionManifest | None = None
    with contextlib.suppress(sessions_manifest.ManifestError):
        manifest = sessions_manifest.read_manifest(session_dir)
    mode, label = scan.mode, scan.task_label
    if manifest is not None:
        if not label.task:
            label = label.fallback(manifest.user_task, manifest.continued_task)
        if mode == "?":
            mode = manifest.mode or mode
    if mode == "?" and not label.task:
        label = session_status.TaskLabel("(no logs)")
    word, reason = session_status.status_for_session_dir(
        session_dir, scan.status_facts(), whole_reason=whole_reason
    )
    lineage = manifest.parallel if manifest is not None else None
    missing = sessions_manifest.worktree_blocker(manifest.worktree) if manifest else ""
    # Prune removes a merged session's worktree: nothing is missing then.
    pruned = bool(missing) and manifest is not None and manifest.merged is not None
    held = ref_read.chain_ref_for(session_dir.name)
    waiting: list[child_dispatch.ChildRecord] = []
    for path in child_dispatch.records_dir(session_dir).glob("*.json"):
        with contextlib.suppress(child_dispatch.DispatchRecordError):
            record = child_dispatch.read_record(path)
            if record.source != "panel":
                waiting.extend(c for c in record.children if c.queued)
    return SessionSummary(
        queued=tuple(waiting),
        session_id=session_dir.name,
        retained_ref=held
        if manifest and manifest.git_control == "model" and held in (branch_tips or {})
        else "",
        mode=mode,
        task_label=label,
        status=word,
        detail=reason,
        stop_reason=scan.stop_reason if scan.finished else "",
        merge=merges.read_merge_state(session_dir, manifest, word, branch_tips, repo),
        cost_usd=scan.budget.usd_so_far,
        usd_partial=scan.budget.session.usd_partial,
        last_activity=scan.last_ep if scan.last_ep is not None else session_mtime(session_dir),
        verification=scan.verification,
        parent=lineage.parent if lineage is not None else "",
        number=lineage.number if lineage is not None else None,
        plan_observed_points=scan.budget.session.plan_observed_points,
        plan_cap=scan.budget.tracker.plan_cap or 0.0,
        plan_used_percent=scan.budget.account.used_percent if scan.budget.account else 0.0,
        model=format.format_model_route(manifest.models.driver) if manifest is not None else "",
        role=manifest.driver_role if manifest is not None and manifest.models.driver else "",
        worktree=""
        if pruned or manifest is None or not manifest.worktree
        else str(manifest.worktree),
        worktree_missing="" if pruned else missing,
        branch=existing_branch(manifest, branch_tips),
        base_sha=manifest.base_sha if manifest is not None else "",
        source_tip=scan.source_tip or "",
        open_findings=scan.review.open_counts,
    )
