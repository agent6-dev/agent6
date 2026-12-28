# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 sessions show`: one-shot liveness and progress of a session from its dir.

Reads worker.pid, the log scan and the manifest's branch facts; text or `--json`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import pathlib
import time
from typing import Any, TypedDict

from agent6 import child_records, kinds, terminal
from agent6.app import fork_worktrees, merge, resume_record
from agent6.app.parallel import trees as child_trees
from agent6.config import layer, validation
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.sessions import process
from agent6.ui.cli import common, sessions_children
from agent6.vcs.git import ref_read
from agent6.viewmodel import (
    comparison,
    execution_settings,
    format,
    listing,
    merges,
    receipt,
    review,
    tail,
    transcript,
    wire,
)
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import patches, status
from agent6.viewmodel.session import view as state_view


def _fmt_dur(seconds: float | None) -> str:
    """Return seconds as a short duration, or "?" for None."""
    if seconds is None:
        return "-"
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}min {s % 60}s"
    return f"{s // 3600}h {(s % 3600) // 60}min"


def _print_lineage(manifest: sessions_manifest.SessionManifest, *, resume: str | None) -> None:
    """Print the session `--from` seeded this one from, and a fork's lineage and worktree.

    Args:
        manifest: The session's manifest.
        resume: What the `resume:` row said; None without the row.
    """
    if manifest.source_session_id:
        print(f"seeded from: {manifest.source_session_id}")
    lineage = format.format_lineage(
        manifest.forked_from_session_id, manifest.forked_from_turn, manifest.forked_from_sha
    )
    if lineage:
        print(f"forked from: {lineage}")
    if manifest.worktree is not None:
        missing = sessions_manifest.worktree_blocker(manifest.worktree)
        if not missing:
            print(f"worktree:   {manifest.worktree}")
        elif missing != resume:
            print(missing)


def _print_parallel_compare(
    manifest: sessions_manifest.SessionManifest, session_dir: pathlib.Path
) -> None:
    """Print a child's place in its group; a no-op for any other run.

    The parent it nests under, then the compare outcome once there is one: its place,
    whether it won, judged or mechanical, and the judge's rationale.

    Args:
        manifest: The run's manifest.
        session_dir: The run's directory, used to read its parent.
    """
    if (lineage := manifest.parallel) is not None:
        place = child_records.number_label(lineage.number, reviewer=manifest.mode == "reviewer")
        print(f"child of:    {lineage.parent} ({place} of group {lineage.group})")
    formatted = format.format_compare(
        manifest.placement, comparison.session_comparison(session_dir)
    )
    if formatted is None:
        return
    headline, rationale = formatted
    print(f"compare:    {headline}")
    if rationale:
        print(f"  judge: {rationale}")


def _status_state(
    row: listing.SessionSummary, scan: session_log.LogScan, *, last_age: float | None
) -> tuple[str, str, str]:
    """Return the run's state as `(status, label, detail)`.

    The text render joins them; `--json` emits all three, so a script never parses prose.

    Args:
        row: The listing's fold of this run.
        scan: The log scan.
        last_age: Seconds since the last event, when there is one.

    Returns:
        The listing's word and label, then what to do or why the word applies.
    """
    word, reason = row.status, row.detail
    label = row.merge.status_label(row.mode, row.status, row.detail)
    if word == "unreadable":
        # The record, not the journal, decides: a newer or corrupt manifest names itself.
        return word, label, str(reason)
    if scan.finished:
        if scan.stop_reason == "provider_error":
            return word, label, status.provider_error_detail(scan.end_summary, scan.provider_error)
        if scan.end_summary:
            # The `ended:` line carries the run's own sentence; the raw reason would repeat it.
            return word, label, ""
        # The raw end reason is the diagnostic, unless the label already carries it.
        end = (
            ""
            if scan.stop_reason == word or isinstance(reason, format.StopCode)
            else scan.stop_reason
        )
        return word, label, end
    detail = {
        "waiting": "needs answer; attach to respond",
        "dead": format.dead_run_note("dead", "")[0],
        "parked": f"{reason}; resume to start" if reason else "resume to start",
        # A log holding preflight events from a worker that died launching is "never started".
        "created": "no events yet" if scan.last_type is None else "never started",
    }.get(word, "")
    if word == "running" and last_age is not None and last_age > 120:
        detail = _IN_FLIGHT.get(scan.last_type or "", "long step")
    return word, label, detail


# The status words of a session that stopped short of its end, which `agent6 resume` continues.
_RESUMABLE = frozenset({"dead", "stopped", "failed"})

# What a long-running step is doing, by the event the journal recorded last.
_IN_FLIGHT = {
    "verify.start": "verify command running",
    "tool.call": "tool call running",
    "model.call": "provider call in flight",
    "model.text_delta": "provider call in flight",
    "model.thinking_delta": "provider call in flight",
}


def _pid_note(pid: int | None, *, alive: bool, finished: bool) -> str:
    """Return the status line's worker suffix: alive, recycled, or not running."""
    if alive:
        return f"  (worker pid {pid} alive)"
    if pid is None or finished:
        return ""
    # Liveness matches the recorded start time, so a recycled pid reads dead, not "not running".
    return (
        f"  (worker pid {pid} was recycled)"
        if process.pid_alive(pid)
        else f"  (worker pid {pid} not running)"
    )


# What the run's last end said the gate made of the final tree.
_VERIFY_LINES = {
    "passed": "green on the final tree",
    "failed": "red on the final tree",
    "timed_out": "timed out on the final tree",
    "unverified": "not verified: no verify covered the final tree",
    "not_applicable": "no gate",
}


def _print_end_facts(
    scan: session_log.LogScan,
    session_id: str,
    *,
    gated: bool,
    resume: str | None,
    attempts: tuple[str, ...],
) -> None:
    """Print unanswered questions, the gate's word and an unfinished run's resume command.

    Args:
        scan: The log scan.
        session_id: The session.
        gated: The session is a run, the one mode a gate judges.
        resume: "" when the session stopped short of its end and a bare resume continues it,
            why a resume would refuse when it stopped short but cannot, None for an end that
            needs no resume.
        attempts: The transcript's verification attempts without their labels.
    """
    failed = scan.stop_reason == "setup_command_failed"
    setup = scan.setup_output
    if scan.finished and scan.end_summary:
        ended = terminal.scrub_terminal_controls(scan.end_summary)
        if failed:
            # The diagnostic is the sentence, then the output: each prints once.
            ended, _, setup = ended.partition("\n")
        # The run's own end sentence, on one clean line.
        print(f"ended:      {' '.join(ended.split())}")
    if setup:
        # A setup that worked is one line; a failed one keeps its output, the diagnostic.
        lines = [line.strip() for line in setup.splitlines()] if failed else [setup.splitlines()[0]]
        shown = "\n            ".join(lines)
        print(f"setup:      {shown.removeprefix('setup command: ')}")
    if n := scan.unattended_questions:
        # Answered empty by the harness in this execution; a resume starts the count again.
        print(f"questions:  {n} unanswered: agent6 sessions transcript {session_id}")
    # An end with no word (a crash, a log written before the field) prints no line.
    if gated and (verify := _VERIFY_LINES.get(scan.gate_word())):
        if scan.verify_scoped and scan.verification == "passed":
            verify += " (scoped gate)"
        if scan.child_verification:
            verify += f" ({scan.child_verification.label})"
        if scan.baseline_ok is not None:
            verify += f" ({'green' if scan.baseline_ok else 'red'} before the run)"
        print(f"verify:     {verify}")
    elif attempts:
        print("verify:")
    for attempt in attempts:
        print("            " + attempt.replace("\n", "\n" + " " * 12))
    if resume == "":
        print(f"resume with:  agent6 resume {session_id}")
    elif resume is not None:
        print(f"resume:     {resume}")


def _usage_line(scan: session_log.LogScan) -> str:
    """Return the run's tokens and cost line.

    Token counters and the points against the cap are per execution and the cost is banked
    across executions, so a resumed run says which is which.

    Args:
        scan: The run's log scan.

    Returns:
        `in` and `out`, the cached side when the journal recorded it, the hosted web
        searches when any ran, the plan movement a percent-metered execution observed against
        its cap, then the usage as the listing's cell spells it unless it would repeat that
        movement.
    """
    run = scan.budget.tracker
    tokens = f"in={run.input_tokens or 0} out={run.output_tokens or 0}"
    if run.cache_read_tokens is not None or run.cache_write_tokens is not None:
        tokens += f" cache_r={run.cache_read_tokens or 0}"
        tokens += f" cache_w={run.cache_write_tokens or 0}"
    if run.web_searches:
        tokens += f" searches={run.web_searches}"
    if run.plan_cap is not None and run.plan_cap > 0:
        tokens += f" plan moved={run.plan_observed_points:g}/{run.plan_cap:g}pt"
        if scan.executions == 1 and scan.usage_cell == f"{run.plan_observed_points:g}pt":
            return tokens  # the cell would repeat the points just printed
    execution_s = " (latest execution)" if scan.executions > 1 else ""
    executions_s = f" (all {scan.executions} executions)" if scan.executions > 1 else ""
    return f"{tokens}{execution_s}  usage {scan.usage_cell}{executions_s}"


class StatusJSON(TypedDict):
    """The status payload, with meanings on the command."""

    session_id: str
    mode: str | None
    task: str
    continued_task: str
    task_line: str
    model: str
    role: str
    models: dict[str, Any]
    preset: str | None
    status: str
    status_label: str
    status_detail: str
    end_summary: str | None
    alive: bool
    pid: int | None
    turn: int | None
    last_event: str | None
    last_event_age_s: float | None
    elapsed_s: float | None
    stop_reason: str | None
    baseline_ok: bool | None
    verification: kinds.Verification | None
    child_verification: dict[str, Any] | None
    budget: dict[str, Any]
    unattended_questions: int
    setup_output: str | None
    environment_evidence: dict[str, Any]
    settings: list[dict[str, Any]]
    source_session_id: str | None
    forked_from_session_id: str | None
    forked_from_turn: int | None
    forked_from_sha: str | None
    worktree: str | None
    placement: dict[str, Any] | None
    comparison: dict[str, Any] | None
    parallel: dict[str, Any] | None
    parked: dict[str, Any] | None
    children: list[dict[str, Any]]
    run_branch: str | None
    base_branch: str | None
    merged_into_checkout: str | None
    retained_ref: str | None
    merged_into_parent: str | None
    parent_merge_sha: str | None
    pins: list[str]


def _cmd_status(
    session_id: str, *, as_json: bool = False, config_paths: tuple[pathlib.Path, ...] = ()
) -> int:
    """Print a one-shot liveness and progress summary for a run.

    Answered from the session dir alone: worker.pid probed with signal 0, so liveness is known
    even while the worker is blocked in a long provider call, plus the last event, the
    turn and the elapsed time from logs.jsonl. `agent6 attach` is the live follower.

    Attributes:
        mode: The session mode.
        task: The operator's words, whole.
        continued_task: The latest resume steer, whole; empty without a continuation.
        task_line: The task clipped to 200 characters, then a newline and `continued: <steer>`,
            clipped the same way, when a resume steer exists.
        model: The resolved provider/model route, or ? when unknown.
        role: The role the session runs as, or an empty string when no driver was recorded.
        models: The recorded driver, reviewer, helper and reviewers, with effort and origin.
        preset: The launch preset, or null when absent.
        status: The lifecycle status word shared with listings.
        status_label: The rendered status with mode and unmerged marks.
        status_detail: The diagnostic or next action explaining the status; for `unreadable`,
            why the manifest cannot be read.
        end_summary: The journaled closing sentence, or null when absent.
        alive: Whether the recorded worker identity is alive.
        pid: The recorded worker process identifier, or null when unreadable.
        turn: The latest turn number, or null before a turn.
        last_event: The latest event name, or null without a log.
        last_event_age_s: Seconds since the latest event, or null when unknown.
        elapsed_s: Seconds from the first start to the last event or current time.
        stop_reason: The journaled end reason, or null while unfinished.
        baseline_ok: Whether baseline verification passed, or null when unrecorded.
        verification: The final gate word, or null when unrecorded.
        child_verification: The child attempt covering the final tree, or null.
        budget: The BudgetView with its rendered `usd_text` and `plan_text`, as `attach --json`
            carries it.
        unattended_questions: This execution's questions that nobody answered.
        setup_output: Retained setup output, or null when absent.
        settings: The non-default settings recorded at each execution start.
        environment_evidence: Recorded targets, setup and lifecycle observations.
        source_session_id: The source session used by run --from, or null.
        forked_from_session_id: The session the fork was cut from, or null.
        forked_from_turn: The fork's source turn, or null.
        forked_from_sha: The fork's source commit, or null.
        worktree: The linked worktree path, or null.
        placement: The child's rank and group id, or null outside a compared child.
        comparison: The group record on its parent, or null for other sessions.
        parallel: The child's group, number and parent, or null outside a child.
        parked: The record of a session that waits for its start, or null.
        children: ChildView rows in dispatch order. Lineage-only groups keep their listing fields.
        run_branch: The existing run branch, or null.
        base_branch: The base branch, or null when unknown.
        merged_into_checkout: The checkout branch, or null without a covering merge stamp.
        retained_ref: The retained model-owned ref, or null without one.
        merged_into_parent: The parent whose chain received this child, or null without a merge.
        parent_merge_sha: The recorded parent-chain merge commit, or null.
        pins: The operator's active pinned instructions.

        session_id: The session identifier.

    Args:
        session_id: The session, or "" for the newest.
        as_json: Print one JSON object.
        config_paths: The `--config` files in command-line order, if any.

    Returns:
        The exit code; 2 when the session cannot be resolved.
    """
    layout = common.resolve_target(session_id)
    if layout is None:
        return 2
    target = layout.session_dir

    loaded: sessions_manifest.SessionManifest | None = None
    with contextlib.suppress(sessions_manifest.ManifestError):
        loaded = sessions_manifest.read_manifest(target)
    # A missing manifest still renders, its model as "?".
    manifest = loaded or sessions_manifest.SessionManifest()

    scan = (
        session_log.scan_session_log(layout.logs_path)
        if layout.logs_path.is_file()
        else session_log.LogScan()
    )
    # The journal's mode stands in for a missing manifest's.
    journal_mode = scan.mode if scan.mode != "?" else None
    mode_display = loaded.mode if loaded is not None else journal_mode

    pid = process.read_worker_pid(target)
    alive = process.worker_is_alive(target)
    last_age = (time.time() - scan.last_ep) if scan.last_ep is not None else None
    # A live run is still elapsing; a finished or dead one stopped at its last event.
    elapsed = (
        ((time.time() if alive and not scan.finished else scan.last_ep) - scan.start_ep)
        if scan.last_ep is not None and scan.start_ep is not None
        else None
    )

    model = format.format_model_route(manifest.models.driver) or "?"
    changes = _changes(
        target,
        manifest,
        undone=scan.finished and scan.stop_reason == "undone",
        uncommitted=_uncommitted(target, manifest, scan.source_tip or ""),
        offer=not alive and not _review_refuses(scan.review.merge_guard, config_paths),
    )
    repo = pathlib.Path.cwd()
    tips = ref_read.run_ref_tips(repo)
    summary = listing.summarize_session_dir(target, branch_tips=tips, repo=repo, whole_reason=True)
    children = sessions_children.read_children(target, tips=tips)
    status, status_label, status_detail = _status_state(summary, scan, last_age=last_age)
    # The cell of an unreadable record holds the whole detail already.
    state = summary.status_cell() + (
        f" ({status_detail})" if status_detail and status != "unreadable" else ""
    )

    def status_json() -> StatusJSON:
        """Return the public status payload."""
        return {
            "session_id": target.name,
            "mode": mode_display,
            "task": summary.task_label.task,
            "continued_task": summary.task_label.continued_task,
            "task_line": summary.task_label.line(),
            "model": model,
            "role": summary.role,
            "models": manifest.models.model_dump(mode="json"),
            "preset": manifest.harness.preset or None,
            "status": status,
            "status_label": status_label,
            "status_detail": status_detail,
            "end_summary": scan.end_summary or None,
            "alive": alive,
            "pid": pid,
            "turn": scan.turn,
            "last_event": scan.last_type,
            "last_event_age_s": round(last_age, 1) if last_age is not None else None,
            "elapsed_s": round(elapsed, 1) if elapsed is not None else None,
            "stop_reason": scan.stop_reason if scan.finished else None,
            "baseline_ok": scan.baseline_ok,
            "verification": scan.verification or None,
            "child_verification": (
                scan.child_verification.model_dump(mode="json") if scan.child_verification else None
            ),
            "budget": state_view.budget_dict(scan.budget),
            "unattended_questions": scan.unattended_questions,
            "setup_output": scan.setup_output or None,
            "environment_evidence": receipt.environment_dict(scan),
            "settings": [r.model_dump(mode="json") for r in scan.settings],
            "source_session_id": manifest.source_session_id,
            "forked_from_session_id": manifest.forked_from_session_id,
            "forked_from_turn": manifest.forked_from_turn,
            "forked_from_sha": manifest.forked_from_sha,
            "worktree": str(manifest.worktree) if manifest.worktree else None,
            "placement": manifest.placement.model_dump(mode="json") if manifest.placement else None,
            "comparison": manifest.comparison.model_dump(mode="json")
            if manifest.comparison
            else None,
            "parallel": manifest.parallel.model_dump(mode="json") if manifest.parallel else None,
            "parked": manifest.parked.model_dump(mode="json") if manifest.parked else None,
            "children": [child.as_dict() for child in children],
            "run_branch": wire.existing_run_branch(manifest, pathlib.Path.cwd()) or None,
            "base_branch": manifest.base_branch or None,
            "merged_into_checkout": changes.merged_into_checkout or None,
            "retained_ref": summary.retained_ref or None,
            "merged_into_parent": summary.merge.merged_into_parent,
            "parent_merge_sha": summary.merge.parent_merge_sha,
            "pins": list(scan.pins),
        }

    if as_json:
        print(json.dumps(status_json()))
        return 0

    pid_note = _pid_note(pid, alive=alive, finished=scan.finished)
    print(f"session:    {target.name}  (mode={mode_display or '?'})")
    print(f"status:     {state}{pid_note}")
    print(f"turn:       {scan.turn if scan.turn is not None else '-'}")
    print(
        f"last event: {scan.last_type or '-'}"
        f"{f'  ({_fmt_dur(last_age)} ago)' if last_age is not None else ''}"
    )
    # First start to last event: the time between executions is in it.
    spans = f" (wall, {scan.executions} executions)" if scan.executions > 1 else ""
    print(f"elapsed:    {_fmt_dur(elapsed)}{spans}")
    print(f"usage:      {_usage_line(scan)}")
    resume = listing.resume_blocker(target) if status in _RESUMABLE else None
    _print_end_facts(
        scan,
        target.name,
        gated=mode_display == "run",
        resume=resume,
        attempts=tuple(
            item.body.removeprefix("verify: ")
            for item in transcript.fold_transcript(
                list(tail.tail_events(layout.logs_path, follow=False)), worker_dead=not alive
            )
            if item.kind == "verify"
        ),
    )
    changes.print_merge(
        summary.merge, received_children=any(c.view.merged_into_parent for c in children)
    )
    for prefix, task in [
        ("task:       ", summary.task_label.task),
        *(
            ("            continued: ", words)
            for words in (
                [
                    str(event.get("text", ""))
                    for event in tail.tail_events(layout.logs_path, follow=False)
                    if event.get("type") == "steer.injected"
                ]
                or [summary.task_label.continued_task]
            )
            if words
        ),
    ]:
        print(prefix + _indented(task))
    _print_lineage(manifest, resume=resume)
    _print_parallel_compare(manifest, target)
    sessions_children.print_children(children)
    kind = kinds.SESSION_KINDS.get(loaded.mode) if loaded is not None else None
    settings = (
        execution_settings.summary(scan.settings[-1].settings, kind.role if kind else "")
        if scan.settings
        else ""
    )
    print(
        terminal.scrub_terminal_controls(
            f"model:      {format.format_driver(model, manifest.picked_role)}"
            + (f"\npreset:     {manifest.harness.preset}" if manifest.harness.preset else "")
            + "\n"
            + receipt.environment_summary(scan, live=alive and not scan.finished)
            + (f"\nsettings:   {settings}" if settings else "")
        )
    )
    if mode_display == "plan" and (target / "plan.md").is_file():
        print(f"plan:       agent6 plan show {target.name}")
    _print_given(scan.pins, manifest.parked)
    _print_listening_ports(target)
    _print_task_tree(target)
    return 0


def _indented(text: str) -> str:
    """Return text with its further lines under the column that the rows' values start in."""
    return text.replace("\n", "\n" + " " * 12)


def _print_given(pins: tuple[str, ...], parked: sessions_manifest.ParkedStamp | None) -> None:
    """Print the pins, and for a parked session the goal and the parallel tasks of its start.

    Args:
        pins: The pins in the journal, which a parked session does not have yet.
        parked: What a parked session waits to start with; None for any other.
    """
    for i, pin in enumerate(parked.pins if parked is not None else pins):
        print(f"{'pins:' if i == 0 else '':<12}{pin}")
    if parked is None:
        return
    if parked.standing:
        print(f"standing:   {_indented(parked.standing)}")
    for entry in parked.parallel:
        # The task of a `--parallel` start holds the text of `--skill` and `--from` too.
        words = parked.operator_task if entry.task == parked.task else None
        print(f"parallel:   {entry.spec or '1'} -- {_indented(words or entry.task)}")


@dataclasses.dataclass(frozen=True, slots=True)
class _Changes:
    """Where the run's work lives, as the text row and the checkout destination.

    Attributes:
        line: The text row, or "" when there is nothing to report.
        merged_into_checkout: The covering merge stamp's destination, else "".
    """

    line: str
    merged_into_checkout: str

    def print_merge(self, merge: merges.MergeState, *, received_children: bool) -> None:
        """Print the checkout merge separately from the parent's chain merge.

        Args:
            merge: The session's merge state.
            received_children: The run received a merge from one of its children.
        """
        parent = merge.merged_into_parent
        if parent:
            print(f"parent merge: {format.parent_merge_label(parent, merge.parent_merge_sha)}")
        if not parent and not received_children:
            if self.line:
                print(f"changes:    {self.line}")
        elif self.merged_into_checkout:
            print(f"checkout:   {self.line}")
        elif parent and not merge.unmerged:
            print(
                "checkout:   no direct merge recorded for this tip; "
                f"see agent6 sessions show {parent}"
            )
        else:
            detail = f"; {self.line}" if self.line else ""
            print(f"checkout:   no merge recorded for this tip{detail}")


def _uncommitted(
    session_dir: pathlib.Path, manifest: sessions_manifest.SessionManifest, source_tip: str
) -> str:
    """Return what keeps the files of a child that no commit holds, or "" for none.

    Args:
        session_dir: The session's directory.
        manifest: Its manifest, which names a child's parent.
        source_tip: The last commit its own journal records; "" when it records none.

    Returns:
        How many files, and the ref that keeps them.
    """
    if manifest.parallel is None or not manifest.parallel.parent:
        return ""
    cwd = pathlib.Path.cwd()
    # The operator can commit on a child's branch, or delete it: its journal knows its own tip.
    tip = source_tip or wire.commits_ref(manifest, cwd)
    count, tree = child_trees.uncommitted(cwd, session_dir, tip)
    return f"{child_records.uncommitted_words(count)} ({tree})" if count else ""


def _review_refuses(guard: review.MergeReviewGuard, config_paths: tuple[pathlib.Path, ...]) -> bool:
    """Return whether the review record refuses a merge under the config as it is now.

    A config that does not load refuses nothing here: the merge names what is wrong with it.

    Args:
        guard: The open block findings and the evidence that cannot be read.
        config_paths: The `--config` files in command-line order, if any.

    Returns:
        Whether `agent6 sessions merge` refuses for the review.
    """
    with contextlib.suppress(validation.ConfigError):
        cfg = layer.load_effective(pathlib.Path.cwd(), config_paths).config
        return bool(merge.review_refusal(guard, cfg.review.block_on))
    return False


def _changes(
    session_dir: pathlib.Path,
    manifest: sessions_manifest.SessionManifest,
    *,
    undone: bool,
    uncommitted: str,
    offer: bool,
) -> _Changes:
    """Return where the run's work lives, checked against git as the end-of-run footer does.

    Merged into the checkout, on the run branch awaiting `sessions merge`, on the hidden chain
    ref alone (no branch, the commits kept), measured in the child but not seen here, only in
    the session's worktree, nowhere (no commit was made), or taken back by `/undo`.

    Args:
        session_dir: The session's directory, named for its id.
        manifest: Its manifest.
        undone: `/undo` took the work back, so no merge is offered.
        uncommitted: What keeps the work no commit holds; "" when there is none.
        offer: Whether the session can be merged now, so the row names the command.

    Returns:
        The text row and the checkout destination, each empty when absent.
    """

    def changes(line: str, merged_into_checkout: str = "") -> _Changes:
        row = "; ".join(part for part in (line, lost, uncommitted) if part)
        return _Changes(row, merged_into_checkout)

    session_id = session_dir.name
    run_branch = manifest.run_branch or ""
    cwd = pathlib.Path.cwd()
    uncopied = None if undone else fork_worktrees.uncopied_commits(cwd, session_dir, manifest)
    lost = uncopied.text if uncopied else ""
    if manifest.git_control == "model":
        ref = wire.commits_ref(manifest, cwd)
        return changes(f"work is on {ref}" if ref else "")
    if undone:
        return changes(f"{run_branch} (taken back by /undo)" if run_branch else "")
    stamp = resume_record.covering_stamp(cwd, manifest)
    if stamp is not None:
        line = format.format_branch(run_branch, manifest.base_branch, stamp.into)
        return changes(line or stamp.description(), stamp.into)
    if not run_branch:
        return changes("")
    chain = ref_read.chain_ref_for(session_id)
    branch_kept = ref_read.branch_exists(cwd, run_branch)
    tip = (
        ref_read.branch_tip_sha(cwd, run_branch) if branch_kept else ref_read.chain_tip(cwd, chain)
    )
    if tip is None or tip == manifest.base_sha:
        # A fork cut before its source's first commit sits on the base with no commit of its own.
        note = patches.child_commit_note(cwd, session_dir, manifest)
        held = lost or uncommitted
        return changes("" if held else note or "none (the session made no commit)")
    where = (
        format.format_branch(run_branch, manifest.base_branch, "")
        if branch_kept
        else f"{chain} (no branch {run_branch}; the commits are kept)"
    )
    command = merge.merge_command(session_id, manifest.base_branch)
    return changes(f"{where}; merge with: {command}" if offer and not lost else where)


def _print_listening_ports(session_dir: pathlib.Path) -> None:
    """Print what the run is serving, and how to reach it.

    A run's commands share a network with no way in from outside, so a dev server the agent
    started is invisible here, its port included; the line names the command that opens it.

    Args:
        session_dir: The run's dir.
    """
    ports = process.listening_ports(session_dir)
    if not ports:
        return
    listed = ", ".join(str(p) for p in ports)
    print(f"serving:    {listed} (inside the session)")
    print(f"            open one: agent6 forward {session_dir.name} {ports[0]}")


def _print_task_tree(session_dir: pathlib.Path) -> None:
    """Print the run's task tree when it decomposed into subtasks; a single root is skipped."""
    from agent6.graph import storage  # noqa: PLC0415
    from agent6.ui.cli import task_tree  # noqa: PLC0415

    nodes, unread = storage.load_with_holds(sessions_layout.layout_of(session_dir))
    if len(nodes) <= 1:
        return
    lines = task_tree.task_tree_lines({nid: nodes[nid].model_dump() for nid in sorted(nodes)})
    if lines:
        print("\ntasks:")
        for line in [*lines, *([unread] if unread else [])]:
            print(f"  {line}")
