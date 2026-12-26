"""Derive testing, review and reversal evidence without running commands from a receipt."""

from __future__ import annotations

import dataclasses
import math
import pathlib
import shlex
from typing import Any, Literal

import pydantic

from agent6 import budget_usage, errors, evidence, terminal, token_usage
from agent6.sessions import journal, manifest
from agent6.vcs import commit_graph
from agent6.vcs.git import ref_read
from agent6.viewmodel import cache_usage as vm_cache_usage
from agent6.viewmodel import children as vm_children
from agent6.viewmodel import merges
from agent6.viewmodel import review as review_view
from agent6.viewmodel.session import log as session_log


@dataclasses.dataclass(frozen=True, slots=True)
class RevertPlan:
    """Explain reversal from recorded git facts without executing it.

    Attributes:
        kind: The reversal method supported by the recorded evidence.
        commits: The commits to reverse in order.
        mainline: The merge parent to keep, or null when not needed.
        explanation: The evidence supporting the plan or requiring manual inspection.
    """

    kind: Literal["not_recorded", "squash", "tasks", "merge", "ff_only", "manual"]
    commits: tuple[str, ...] = ()
    mainline: int | None = None
    explanation: str = "cannot determine a safe revert"


def revert_plan(root: pathlib.Path, stamp: manifest.MergeStamp | None) -> RevertPlan:
    """Derive reversal guidance from a merge stamp and existing commit objects.

    Args:
        root: The repository containing the merged objects.
        stamp: The recorded merge, if any.

    Returns:
        A verified plan or an explanation of the missing evidence.
    """
    if stamp is None:
        return RevertPlan(
            "not_recorded", explanation="no merge recorded; cannot determine a safe revert"
        )
    if stamp.sha == manifest.NO_MERGE_COMMIT:
        return RevertPlan(
            "manual",
            explanation=(
                "The recorded merge added no commit; "
                "cannot determine a safe revert of this session alone."
            ),
        )
    if stamp.via:
        return RevertPlan(
            "manual",
            explanation=(
                "This session merged through another session; "
                "cannot determine a safe revert of this session alone."
            ),
        )
    # Null alone means not recorded: "" is a target that had no commit before the merge.
    if not stamp.method or stamp.target_before is None:
        return RevertPlan("manual")
    before = stamp.target_before
    plan = RevertPlan(
        "manual",
        explanation=(
            "The recorded target-parent relationship could not be verified; "
            "cannot determine a safe revert."
        ),
    )
    try:
        parents = commit_graph.parents(root, stamp.sha)
        if before:
            commit_graph.parents(root, before)
        if stamp.method == "squash" and parents == ((before,) if before else ()):
            plan = RevertPlan(
                "squash", (stamp.sha,), explanation="Revert the recorded squash commit."
            )
        elif stamp.method == "merge" and len(parents) == 2 and parents.count(before) == 1:
            plan = RevertPlan(
                "merge",
                (stamp.sha,),
                parents.index(before) + 1,
                "Keep the verified target parent when reverting the merge commit.",
            )
        elif stamp.method in ("tasks", "ff_only") and (
            not before or ref_read.is_ancestor(root, before, stamp.sha)
        ):
            # Both add a straight line of single-parent commits on the target; the oldest of
            # a line that made the target's first commit has no parent.
            commits = commit_graph.merged_commits(root, before, stamp.sha)
            straight = [1] * len(commits)
            if not before:
                straight[-1:] = [0]
            if commits and [len(commit_graph.parents(root, c)) for c in commits] == straight:
                plan = RevertPlan(
                    stamp.method,
                    commits,
                    explanation="Revert merged commits in reverse topological order.",
                )
            else:
                plan = RevertPlan(
                    "manual",
                    explanation=(
                        "The fast-forward contains merges or no new commits; "
                        "cannot determine a safe revert without an explicit plan."
                    ),
                )
    except (errors.GitError, OSError):
        plan = RevertPlan(
            "manual",
            explanation=(
                "Recorded git objects are missing or unreadable; cannot determine a safe revert."
            ),
        )
    return plan


@dataclasses.dataclass(frozen=True, slots=True)
class ReceiptView:
    """Keep a session's evidence derived from its journal and manifest.

    Attributes:
        session_id: The session identifier.
        execution_id: The last execution identifier, or null when unrecorded.
        source_tip: The last checkpoint commit or merged child's commit, or null when unrecorded.
        end_tree: The final observed tree, or null when unrecorded.
        verifications: The recorded VerificationEvidence attempts.
        final_verify_id: The attempt covering the final tree, or null when absent.
        child_verification: The full pass a child recorded on the final tree, when used.
        review: The review evidence compared against the final tree.
        revert: The reversal plan derived from recorded merge facts.
        evidence_notes: Diagnostics for absent or unreadable evidence.
        merged: The MergeStamp, or null without a recorded merge.
        targets: The recorded execution targets, without runtime queries.
        settings: The non-default settings observed at each execution start.
        setups: Every recorded setup result.
        jobs: Job-settlement observations.
        environments: Environment lifecycle observations.
        acquisitions: The container leases the run's executions acquired.
        children: The session's children, from its dispatch records or its children's lineage.
        cache_usage: Session-wide worker cache use and post-compaction input.
        model_tokens: Session-wide fresh input and output, split by parent and children.
    """

    session_id: str
    execution_id: str | None
    source_tip: str | None
    end_tree: str | None
    verifications: tuple[evidence.VerificationEvidence, ...]
    final_verify_id: str | None
    review: review_view.ReviewView
    revert: RevertPlan
    evidence_notes: tuple[str, ...]
    merged: manifest.MergeStamp | None = None
    targets: tuple[evidence.ExecutionTargetEvidence, ...] = ()
    setups: tuple[evidence.SetupEvidence, ...] = ()
    jobs: tuple[evidence.JobsObservation, ...] = ()
    environments: tuple[evidence.EnvironmentObservation, ...] = ()
    acquisitions: tuple[evidence.AcquisitionObservation, ...] = ()
    children: tuple[vm_children.ChildView, ...] = ()
    cache_usage: vm_cache_usage.CacheUsage = dataclasses.field(
        default_factory=vm_cache_usage.CacheUsage
    )
    child_verification: journal.ChildVerification | None = None
    model_tokens: token_usage.TokenBreakdown = dataclasses.field(
        default_factory=token_usage.TokenBreakdown
    )

    settings: tuple[journal.ExecutionSettings, ...] = ()


def read_receipt(session_dir: pathlib.Path, root: pathlib.Path) -> ReceiptView:
    """Read evidence without calling a provider or running verification.

    Args:
        session_dir: The saved session directory.
        root: The repository containing the recorded git objects.

    Returns:
        A receipt with explicit notes for unreadable or absent evidence.
    """
    notes: list[str] = []
    try:
        saved = manifest.read_manifest(session_dir)
    except manifest.ManifestError as exc:
        saved = manifest.SessionManifest()
        notes.append(f"Manifest unreadable: {exc}")
    fold = session_log.scan_session_log(session_dir / "logs.jsonl")
    notes.extend(fold.evidence_notes)
    if not fold.verifications and not fold.child_verification:
        notes.append("No verification recorded.")
    review = fold.review
    if fold.end_tree and fold.review.panels and fold.review.panels[-1].target:
        target = fold.review.panels[-1].target
        review = fold.review.for_comparison(
            dataclasses.replace(target, head_tree=fold.end_tree, paths=())
        )
    source_tip = fold.source_tip or (saved.merged.tip if saved.merged else None)
    return ReceiptView(
        session_dir.name,
        fold.execution_id,
        source_tip,
        fold.end_tree or None,
        tuple(fold.verifications),
        fold.final_verify_id,
        review,
        revert_plan(root, saved.merged),
        tuple(notes),
        saved.merged,
        fold.targets,
        fold.setups,
        fold.jobs,
        fold.environments,
        fold.acquisitions,
        _read_children(session_dir, root),
        fold.cache_usage,
        fold.child_verification,
        fold.budget.model_tokens,
        fold.settings,
    )


def _read_children(
    session_dir: pathlib.Path, root: pathlib.Path
) -> tuple[vm_children.ChildView, ...]:
    """Return the session's children, asking git only about a ref that a child's end names."""
    rows = vm_children.children_of(session_dir)
    if any(child.end is not None and child.end.ref for child in rows):
        rows = vm_children.children_of(session_dir, branch_tips=merges.read_branch_tips(root))
    return rows


def as_dict(view: ReceiptView) -> dict[str, Any]:
    """Return the JSON-safe receipt fields.

    Attributes:
        revert_request: A proposed task for preparing a reversal, not a command to execute.
        revert_commands: The `git revert` lines of `text`, in order.
        text: The shared receipt rendering without retained output bodies.

    Args:
        view: The derived receipt.

    Returns:
        Its structured wire form, with the shared rendering (output bodies left out) as `text`.
    """
    payload: dict[str, object] = pydantic.TypeAdapter(ReceiptView).dump_python(view, mode="json")
    payload["revert_request"] = revert_request(view)
    payload["revert_commands"] = revert_commands(view)
    payload["text"] = render(view, include_output=False)
    return payload


def _record_identity(target_id: str | None, execution_id: str | None) -> str:
    parts = []
    if target_id:
        parts.append(f"Environment: {terminal.escape_unprintable(target_id)}")
    if execution_id:
        label = "execution" if parts else "Execution"
        parts.append(f"{label}: {terminal.escape_unprintable(execution_id)}")
    return "; ".join(parts)


def verification_summary(record: evidence.VerificationEvidence) -> str:
    """Describe an attempt's command, tree, scope and capture limits.

    Args:
        record: One observed verification attempt.

    Returns:
        A plain-text summary without output bodies.
    """
    scope = "scoped" if record.scoped else "full gate"
    baseline = "baseline; " if record.baseline else ""
    code = f"exit {record.exit_code}, " if record.exit_code is not None else ""
    reason = f"Reason: {record.reason}\n" if record.reason else ""
    capture = [
        f"{name} truncated"
        for name, cut in (("stdout", record.stdout_truncated), ("stderr", record.stderr_truncated))
        if cut
    ]
    if record.stdout_truncated is None or record.stderr_truncated is None:
        capture.append("capture completeness unknown")
    output = "\nOutput: " + "; ".join(capture) if capture else ""
    identity = _record_identity(record.target_id, record.execution_id)
    if identity:
        identity += "\n"
    return (
        f"{record.verify_id or 'unrecorded id'}: {baseline}{record.outcome}, {code}{scope}\n"
        f"{reason}"
        f"Command: {shlex.join(record.command)}\n"
        f"{identity}"
        f"Tested tree: {record.tree_before or 'unknown'}; after: {record.tree_after or 'unknown'}\n"
        f"Selected paths: {', '.join(record.selected_paths) or 'none'}\n"
        f"Duration: {record.duration_s:.2f}s; timeout: {record.timeout_s:g}s{output}"
    )


def revert_commands(view: ReceiptView) -> list[str]:
    """Return the `git revert` commands the plan names, in order.

    Args:
        view: The derived receipt.

    Returns:
        One command per commit to reverse; none without a plan.
    """
    mainline = f" -m {view.revert.mainline}" if view.revert.mainline else ""
    return [f"git revert{mainline} {commit}" for commit in view.revert.commits]


def revert_request(view: ReceiptView) -> str:
    """Return a task for existing steering or new-work controls, not a command to execute.

    Args:
        view: The inspected receipt.

    Returns:
        The proposed task, which asks the worker to inspect and verify a reversal.
    """
    lines = [f"Prepare a reversal of the merged change from session {view.session_id}."]
    if stamp := view.merged:
        before = "not recorded" if stamp.target_before is None else stamp.target_before
        lines.extend(
            (
                f"Recorded merge method: {stamp.method or 'not recorded'}",
                f"Target: {stamp.into or 'not recorded'}",
                f"Target before merge: {before or 'no commit'}",
                f"Merged commit: {stamp.sha or 'not recorded'}",
                f"Source tip: {stamp.tip or 'not recorded'}",
            )
        )
        if stamp.via:
            lines.append(f"Included through session: {stamp.via}")
    if view.revert.kind in ("manual", "not_recorded"):
        lines.append(f"No safe plan determined: {view.revert.explanation}")
    else:
        lines.append("Commits to revert in order: " + ", ".join(view.revert.commits))
        if view.revert.mainline:
            lines.append(f"Mainline: {view.revert.mainline}")
        lines.append(view.revert.explanation)
    lines.extend(
        (
            "Check the current target and these recorded git facts before editing.",
            "Preserve unrelated changes and run the configured verification.",
            "Do not assume the original checks certify the reversal.",
        )
    )
    return "\n".join(lines)


def settings_lines(records: tuple[journal.ExecutionSettings, ...]) -> list[str]:
    """Render the settings observed at each execution start.

    Args:
        records: The settings records in journal order.

    Returns:
        One section per execution with the source beside each value.
    """
    lines: list[str] = []
    seen: set[str] = set()
    for record in records:
        # An execution writes its settings again after a change of its driver.
        again = ", after a change of model or effort" if record.execution_id in seen else ""
        seen.add(record.execution_id)
        lines.append(f"Settings for {record.execution_id}{again}:")
        if not record.settings:
            lines.append("  No non-default settings.")
        for row in record.settings:
            where = f"{row.source}, {row.file}" if row.file else row.source
            lines.append(f"  {row.key} = {row.value} ({where})")
    return lines


def environment_dict(view: ReceiptView | session_log.LogScan) -> dict[str, Any]:
    """Return the shared environment evidence for session inspection surfaces."""
    return {
        "targets": [evidence.TARGET.dump_python(v, mode="json") for v in view.targets],
        "setups": [evidence.SETUP.dump_python(v, mode="json") for v in view.setups],
        "jobs": [evidence.JOBS.dump_python(v, mode="json") for v in view.jobs],
        "environments": [
            evidence.ENVIRONMENT.dump_python(v, mode="json") for v in view.environments
        ],
        "acquisitions": [
            evidence.ACQUISITION.dump_python(v, mode="json") for v in view.acquisitions
        ],
        "text": environment_summary(view),
    }


def environment_summary(view: ReceiptView | session_log.LogScan, *, live: bool = False) -> str:
    """Render target, setup and lifecycle facts from the shared journal fold.

    Args:
        view: The shared session or receipt fold.
        live: The session's worker is running, so its end has recorded nothing yet.

    Returns:
        Stored observations as plain text.
    """
    lines: list[str] = []
    for stamp in view.targets:
        lines.extend(evidence.target_lines(stamp.target_id, stamp.target))
        if stamp.execution_id:
            lines.append(f"Execution: {terminal.escape_unprintable(stamp.execution_id)}")
    if not view.targets:
        lines.append("Environment: not recorded")
    # With no environment recorded, that line already covers a missing end.
    names_missing_end = live or bool(view.targets)
    for held in view.acquisitions:
        line = f"Container acquired as {held.role} ({terminal.escape_unprintable(held.reason)})"
        if held.execution_id:
            line += f"; execution: {terminal.escape_unprintable(held.execution_id)}"
        if held.started and held.start_s is not None:
            line += f"; started by this run in {held.start_s:.0f}s"
        lines.append(line)
    for setup in view.setups:
        command = terminal.escape_unprintable(shlex.join(setup.command))
        line = f"Setup: {command}; {evidence.result_label(setup.exit_code, 'unavailable')}"
        identity = _record_identity(setup.target_id, setup.execution_id)
        lines.append(f"{line}; {identity}" if identity else line)
    for jobs in view.jobs:
        label = (
            "Run jobs settled"
            if jobs.outcome == "settled"
            else "Could not confirm all run commands stopped"
        )
        lines.append(_observation_line(label, jobs.target_id, jobs.reason))
    if names_missing_end and not view.jobs:
        lines.append(
            "Run jobs not settled: the session is live"
            if live
            else "No record that the session's commands stopped"
        )
    for env in view.environments:
        label = {
            "left_running": "Environment left running",
            "stopped": "Environment stopped",
            "unknown": "Could not confirm whether the environment stopped",
            "not_applicable": "Environment" if env.reason else "Environment lifecycle not managed",
        }[env.outcome]
        lines.append(_observation_line(label, env.target_id, env.reason))
    if names_missing_end and not view.environments:
        lines.append(
            "Environment lifecycle not recorded: the session is live"
            if live
            else "No record of whether the environment stopped"
        )
    return "\n".join(lines)


def _observation_line(label: str, target_id: str | None, reason: str) -> str:
    target = f" (target {terminal.escape_unprintable(target_id)})" if target_id else ""
    detail = f": {terminal.escape_unprintable(reason)}" if reason else ""
    return f"{label}{target}{detail}"


def children_section(views: tuple[vm_children.ChildView, ...]) -> list[str]:
    """Return the receipt's `Children` lines: one per child, then the spend they add to the total.

    Args:
        views: The session's attempts and reviewers, in dispatch order.

    Returns:
        The lines; none for a session without children.
    """
    if not views:
        return []
    lines = ["", "Children"]
    for child in views:
        label = f"{child.group_label}: {child.session_id}"
        if child.model:
            label += f" ({child.model})"
        what = child.status_label
        retained = child.merge is not None and child.merge.status == "retained"
        if retained and child.end is not None and child.end.ref:
            what += f"; ref: {child.end.ref}"
        if child.error:
            what += f": {' '.join(child.error.split())}"
        spend = (
            f", {budget_usage.format_usd(child.spend_usd, partial=child.usd_partial)}"
            if child.settled and child.spend_usd is not None
            else ""
        )
        lines.append(f"{label}: {what}{spend}")
    settled = math.fsum(
        child.spend_usd for child in views if child.settled and child.spend_usd is not None
    )
    if settled:
        # The parent's total already holds this: a reader adds nothing.
        partial = any(child.usd_partial for child in views if child.settled)
        lines.append(
            f"spend includes the children's {budget_usage.format_usd(settled, partial=partial)}"
        )
    return lines


def render(view: ReceiptView, *, include_output: bool = True) -> str:
    """Render the shared receipt without interpreting model prose as test evidence.

    Args:
        view: The derived receipt.
        include_output: Whether to include the retained stdout and stderr bodies.

    Returns:
        Testing, review, children and reversal sections as plain text.
    """
    final = next(
        (
            v
            for v in reversed(view.verifications)
            if v.verify_id and v.verify_id == view.final_verify_id
        ),
        None,
    )
    child = view.child_verification
    certified = child is not None or (final is not None and final.certifies(view.end_tree))
    word = "Final tree passed" if certified else "Final tree not certified"
    if certified and final is not None and final.scoped:
        word += " (scoped only)"
    if child:
        word += f" ({child.label})"
    lines = [f"Receipt {view.session_id}"]
    if view.execution_id and not any(
        stamp.execution_id == view.execution_id for stamp in (*view.targets, *view.settings)
    ):
        lines.append(f"Execution: {view.execution_id}")
    lines += [
        f"Source tip: {view.source_tip or 'unknown'}",
        environment_summary(view),
        *settings_lines(view.settings),
        "Model tokens (all executions):",
        *view.model_tokens.lines(
            unknown=sum(
                1
                for c in view.children
                if c.end is not None and c.end.status != "never_started" and not c.settled
            )
        ),
        *view.cache_usage.lines(),
        *view.cache_usage.idle_notices,
        "",
        "Testing (output cap: 2000 characters per stream)",
        f"{word}: {view.end_tree or 'unknown'}",
    ]
    for record in view.verifications:
        lines.append(verification_summary(record))
        if include_output:
            lines.extend((f"stdout:\n{record.stdout_tail}", f"stderr:\n{record.stderr_tail}"))
    if child:
        lines.append(f"Child attempt: {child.verify_id}; command: {shlex.join(child.command)}")
    lines.extend(view.evidence_notes)
    lines.extend(
        (
            "",
            "Review",
            f"Review: {view.review.summary}",
            f"Open findings: {view.review.open_counts.block} block, "
            f"{view.review.open_counts.warn} warn, {view.review.open_counts.nit} nit",
        )
    )
    for panel in view.review.panels:
        target = panel.target
        if panel.completion == "skipped":
            lines.append(
                f"Panel {panel.panel_id}: skipped: {review_view.skip_reason_text(panel.reason)}"
            )
            continue
        lines.append(
            f"Panel {panel.panel_id}: {panel.completion}; "
            f"reviewed head {target.head_tree if target else 'unknown'}"
            + (f"; {panel.reason}" if panel.result and panel.reason else "")
        )
        if target:
            lines[-1] += f"; base tree {terminal.escape_unprintable(target.base_tree)}"
        for reviewer in panel.reviewers:
            if not reviewer.session_id:
                continue
            spend = next(
                (
                    f", {budget_usage.format_usd(child.spend_usd, partial=child.usd_partial)}"
                    for child in view.children
                    if child.session_id == reviewer.session_id
                    and child.settled
                    and child.spend_usd is not None
                ),
                "",
            )
            lines.append(
                f"Reviewer {reviewer.reviewer_index + 1} ({reviewer.focus}):"
                f" {reviewer.session_id}{spend}"
            )
    if view.review.read_failure:
        lines.append(view.review.read_failure)
    lines.extend(children_section(view.children))
    lines.extend(("", "How to revert", view.revert.explanation))
    commands = revert_commands(view)
    lines.extend(["These commands are not run.", *commands] if commands else [])
    return "\n".join(lines)
