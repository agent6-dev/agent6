# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Aggregate the review panel's verdicts with executable grounding.

Only findings on the reviewed diff are kept. Only new block findings count toward the gate.
"""

from __future__ import annotations

import dataclasses
from typing import Literal

from agent6 import kinds, review_records
from agent6.prompts import notices
from agent6.vcs import review

ReviewBlockOn = Literal["none", "any", "model_quorum", "all"]


def rules_message(rules: review_records.ReviewRules) -> str:
    """Return the whole base-tree rule text or the absence notice."""
    return "REVIEW RULES (base tree):\n" + (rules.text or "No base rules exist.")


@dataclasses.dataclass(frozen=True, slots=True)
class ReviewContext:
    """What every reviewer is shown, and what the aggregator grounds findings against.

    Attributes:
        task: The run's task.
        rules: The complete base-tree rules and their sources.
        diff: The immutable delta from the run base to the chain commit.
        verification: The gate's result; None when none ran.
        verify_output: The gate's output.
        focus: The reviewer's focus text.
        prior_findings: Findings already injected, for dedup; they never re-count.
    """

    task: str = ""
    rules: review_records.ReviewRules = dataclasses.field(
        default_factory=review_records.ReviewRules
    )
    diff: str = ""
    verification: kinds.Verification | None = None
    verify_output: str = ""
    focus: str = ""
    prior_findings: tuple[review_records.Finding, ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class PanelResult:
    """The panel's aggregated result.

    Attributes:
        panel_id: The panel's id.
        block_on: The gating rule applied.
        blocked: Whether the panel rejects the work.
        merged_findings: The grounded findings across reviewers, deduplicated, blocks first.
        per_reviewer: Each reviewer's grounded verdict.
        blocking_model_count: Distinct blocking provider/model routes counted toward the gate.
        abstaining_reviewer_count: Reviewers that failed.
        skipped_reason: Why the panel did not run, or None.
    """

    panel_id: str
    block_on: ReviewBlockOn
    blocked: bool
    merged_findings: tuple[review_records.Finding, ...]
    per_reviewer: tuple[review_records.ReviewVerdict, ...]
    blocking_model_count: int
    abstaining_reviewer_count: int
    skipped_reason: str | None = None


def panel_is_inconclusive(result: PanelResult) -> bool:
    """Return whether every reviewer abstained, so nothing was reviewed.

    The one owner the CLI verdict and the in-loop critique both ask, so neither reads an
    all-abstain panel as a pass.

    Args:
        result: The panel result.

    Returns:
        Whether every reviewer abstained.
    """
    return 0 < result.abstaining_reviewer_count == len(result.per_reviewer)


def inconclusive_note(result: PanelResult) -> str:
    """Return the human line for an all-abstain panel."""
    return (
        f"review inconclusive: all {result.abstaining_reviewer_count} reviewers abstained;"
        " nothing was reviewed"
    )


# A critique rides into the worker's next turn beside the tool results, findings first.
REVIEW_NOTICE_BYTES = 4_000


def review_notice(text: str) -> str:
    """Return a complete review notice within the byte limit, marking any cut."""
    room = REVIEW_NOTICE_BYTES - len(notices.render(notices.Topic.REVIEW, ""))
    if notices.body_bytes(text) > room:
        size = len(text.encode())
        marker = "\n[review: {} more bytes cut]"
        head = notices.head(text, room - len(marker.format(size)))
        text = head + marker.format(size - len(head.encode()))
    return notices.render(notices.Topic.REVIEW, text)


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """Return whether two inclusive spans share a line."""
    return a[0] <= b[1] and b[0] <= a[1]


def is_grounded(location: review_records.ReviewLocation, hunks: review.Hunks) -> bool:
    """Return whether the location overlaps a hunk on its specified side.

    A file-level location grounds on a touched path on that side.

    Args:
        location: The cited path, side and optional line range.
        hunks: The diff's hunks by repository path and side.

    Returns:
        Whether the location grounds.
    """
    key = (location.path, location.side)
    if location.start_line is None or location.end_line is None:
        return key in hunks
    span = (location.start_line, location.end_line)
    return any(
        target is not None and _overlaps(span, target)
        for h in hunks.get(key, ())
        for target in (h.old if location.side == "base" else h.new,)
    )


_SEV_ORDER = {"block": 0, "warn": 1, "nit": 2}


def _decide(
    block_on: ReviewBlockOn,
    blocking_model_count: int,
    min_blocking_models: int,
    *,
    n_reviewers_blocking: int,
    n_total: int,
) -> bool:
    """Apply the gating rule.

    Args:
        block_on: The rule.
        blocking_model_count: Distinct blocking provider/model routes.
        min_blocking_models: The distinct blocking routes `model_quorum` needs.
        n_reviewers_blocking: Reviewers with a surviving non-prior block.
        n_total: Reviewers that reviewed.

    Returns:
        Whether the panel blocks.
    """
    if block_on == "none" or not n_total:
        return False
    if block_on == "any":
        return blocking_model_count >= 1
    if block_on == "model_quorum":
        return blocking_model_count >= max(1, min_blocking_models)
    if block_on == "all":
        return n_reviewers_blocking == n_total
    return False  # pragma: no cover - exhaustive


def aggregate_verdicts(
    per_reviewer: list[review_records.ReviewVerdict],
    ctx: ReviewContext,
    *,
    block_on: ReviewBlockOn,
    min_blocking_models: int,
    panel_id: str,
) -> PanelResult:
    """Fold per-reviewer verdicts into one panel result with executable grounding.

    A finding whose citation is outside the diff is dropped.
    An already-injected block neither re-surfaces nor counts toward the gate.
    `none` never blocks; `any` blocks on any surviving block. `model_quorum` needs
    `min_blocking_models` distinct provider/model routes to block. `all` needs every reviewer
    to block; an abstention is not a block.

    Args:
        per_reviewer: The reviewers' verdicts.
        ctx: The review context.
        block_on: The gating rule.
        min_blocking_models: The distinct blocking routes `model_quorum` needs.
        panel_id: The panel's id.

    Returns:
        The panel result.
    """
    hunks = review.diff_hunks(ctx.diff)
    prior_keys = {review_records.finding_key(f) for f in ctx.prior_findings}

    grounded_reviewers: list[review_records.ReviewVerdict] = []
    blocking_models: set[str] = set()  # distinct routes with >=1 surviving non-prior block
    abstaining_reviewer_count = n_reviewers_blocking = 0
    for v in per_reviewer:
        if v.error is not None:
            abstaining_reviewer_count += 1
            grounded_reviewers.append(dataclasses.replace(v, findings=()))
            continue
        gv = dataclasses.replace(
            v, findings=tuple(f for f in v.findings if is_grounded(f.location, hunks))
        )
        grounded_reviewers.append(gv)
        if any(
            f.severity == "block" and review_records.finding_key(f) not in prior_keys
            for f in gv.findings
        ):
            blocking_models.add(v.model_route)
            n_reviewers_blocking += 1

    # Merge and dedup the grounded findings, dropping those already injected.
    grouped = review_records.group_findings(grounded_reviewers)
    merged_findings = tuple(
        sorted(
            (f for key, (f, _) in grouped.items() if key not in prior_keys),
            key=lambda f: (_SEV_ORDER[f.severity], str(f.location)),
        )
    )

    blocking_model_count = len(blocking_models)  # distinct blocking provider/model routes
    blocked = _decide(
        block_on,
        blocking_model_count,
        min_blocking_models,
        n_reviewers_blocking=n_reviewers_blocking,
        n_total=len(grounded_reviewers),
    )

    return PanelResult(
        panel_id=panel_id,
        block_on=block_on,
        blocked=blocked,
        merged_findings=merged_findings,
        per_reviewer=tuple(grounded_reviewers),
        blocking_model_count=blocking_model_count,
        abstaining_reviewer_count=abstaining_reviewer_count,
    )


def findings_within(
    findings: tuple[review_records.Finding, ...], budget: int, labels: dict[str, str] | None = None
) -> tuple[review_records.Finding, ...]:
    """Fit findings in the worker's notice.

    Args:
        findings: New findings, blocks first.
        budget: Bytes available for their text.
        labels: Reviewer counts by finding key when grouping is on.

    Returns:
        Whole findings, or the first finding with a marked cut in its suggestion.
    """
    for n in range(len(findings), 0, -1):
        if notices.body_bytes(render_findings(findings[:n], labels)) <= budget:
            return findings[:n]
    if findings and (patch := findings[0].suggestion):
        marker = "\n[suggestion cut; full text in the recorded finding]"
        marked = findings[0].model_copy(update={"suggestion": marker})
        room = budget - notices.body_bytes(render_findings((marked,), labels))
        if room >= 0:
            head = notices.head(patch, room)
            return (marked.model_copy(update={"suggestion": head + marker}),)
    return ()


def render_findings(
    findings: tuple[review_records.Finding, ...], labels: dict[str, str] | None = None
) -> str:
    """Return merged findings as text for the worker or the CLI, "" when empty."""
    if not findings:
        return ""
    lines = []
    for f in findings:
        label = labels.get(review_records.finding_key(f), "") if labels else ""
        lines.append(f"- [{f.severity}] ({f.location}) {f.title}{label}")
        if f.detail.strip():
            lines.append(f"    {f.detail.strip()}")
        if f.suggestion:
            lines.append(f"    Suggestion: {f.suggestion}")
    return "\n".join(lines)


__all__ = [
    "PanelResult",
    "ReviewBlockOn",
    "ReviewContext",
    "aggregate_verdicts",
    "findings_within",
    "is_grounded",
    "render_findings",
]
