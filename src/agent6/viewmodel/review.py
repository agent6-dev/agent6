"""Fold review evidence and operator history for every session reader.

`FindingView.line_origin` reads the latest observation; `as_dict` includes it in the wire form.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Mapping
from typing import Any, Literal, get_args

import pydantic

from agent6 import errors, json_shape, review_records, terminal
from agent6.sessions import event_log
from agent6.viewmodel import events

Completion = Literal["unknown", "running", "complete", "inconclusive", "skipped", "reused"]
Freshness = Literal["unknown", "current", "stale"]
# The completions whose verdict covers the panel's trees.
_COVERING: frozenset[str] = frozenset({"complete", "reused"})


class ReviewReadError(Exception):
    """Structured review evidence contradicts the session's recorded state."""


class ActionRecord(pydantic.BaseModel):
    """Validate the journal fields retained in a finding's action history.

    Attributes:
        type: The journaled action event name.
        finding_id: The target finding identifier.
        request_id: The caller's idempotency identifier.
        source: The front-end that requested the action, or null when unrecorded.
        version: The resulting review version, or null when unrecorded.
        resolution: The recorded conclusion, or null.
        reason: The operator's explanation, or null.
        target: The reviewed target associated with the action, or null.
        action: The requested action kind, or null when unrecorded.
        execution_id: The execution that handled the action, or null.
        error: The action failure diagnostic, or null.
    """

    model_config = pydantic.ConfigDict(frozen=True)

    type: str
    finding_id: review_records.Identifier
    request_id: review_records.Identifier
    source: Literal["cli", "tui", "web", "acp"] | None = None
    version: int | None = pydantic.Field(default=None, ge=1, strict=True)
    resolution: review_records.FindingResolution | None = None
    reason: review_records.Reason | None = None
    target: review_records.ReviewTarget | None = None
    action: str | None = None
    execution_id: str | None = None
    error: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class FindingView:
    """Keep a finding's observations and operator history independently of panel verdicts.

    Attributes:
        finding_id: The durable finding identifier.
        observations: The finding's observations in journal order.
        status: Whether the finding is open or resolved.
        resolution: The operator's conclusion, or null while open.
        actions: The finding's recorded operator actions.
        anchor_state: Whether the location matches the displayed comparison.
        fix_state: The latest fix delivery state.
        opened_at: The first observation time in epoch seconds, or null when unrecorded.
        repeat_label: The latest count label, empty when ungrouped or None when folded.
    """

    finding_id: str
    observations: tuple[review_records.FindingObservation, ...]
    status: Literal["open", "resolved"] = "open"
    resolution: review_records.FindingResolution | None = None
    actions: tuple[ActionRecord, ...] = ()
    anchor_state: Literal["unknown", "current", "outdated"] = "unknown"
    fix_state: Literal["none", "delivery_unknown", "submitted", "failed"] = "none"
    # When the first panel recorded it, as epoch seconds; None for a row without a time.
    opened_at: float | None = None
    repeat_label: str | None = ""

    @property
    def title(self) -> str:
        """Return the latest title with this panel's reviewer count, if grouped."""
        return self.observations[-1].finding.title + (self.repeat_label or "")

    @property
    def line_origin(self) -> review_records.LineOrigin:
        """Return the latest observation's evidence without discarding earlier attribution."""
        return self.observations[-1].line_origin


def _finding_order(finding: FindingView) -> tuple[bool, int, str, int, str]:
    """Return the sort key of a listed finding; a finding on a whole file precedes its lines."""
    report = finding.observations[-1].finding
    severity = get_args(review_records.Severity).index(report.severity)
    line = report.location.start_line or 0
    return finding.status != "open", severity, report.location.path, line, finding.finding_id


@dataclasses.dataclass(frozen=True, slots=True)
class PanelView:
    """Keep a panel's roster, grounded verdicts and completion evidence.

    Attributes:
        panel_id: The panel identifier.
        execution_id: The execution that requested the panel.
        target: The recorded comparison target, or null.
        roster: The resolved reviewer assignments.
        reviewers: The recorded verdicts from individual reviewers.
        result: The completed panel result, or null while unavailable.
        completion: The panel's completion state.
        reason: The explanation for a skipped or incomplete panel, or null.
        rule_sources: The base-tree rule sources supplied to the panel.
        rules_complete: Whether all rule sources were supplied, or null when unrecorded.
        rules_reason: The explanation for missing rules, or null.
    """

    panel_id: str
    execution_id: str
    target: review_records.ReviewTarget | None = None
    roster: tuple[review_records.ReviewerAssignment, ...] = ()
    reviewers: tuple[review_records.ReviewVerdict, ...] = ()
    result: review_records.ReviewPanel | None = None
    completion: Completion = "running"
    reason: str | None = None
    rule_sources: tuple[review_records.RuleSource, ...] = ()
    rules_complete: bool | None = None
    rules_reason: str | None = None


# What a panel's skip reason means, for the receipt and the findings card.
SKIP_REASONS: dict[str, str] = {
    "budget": "the budget is spent",
    "min_remaining_budget_fraction": (
        "the remaining budget is below review.min_remaining_budget_fraction"
    ),
    "no_diff": "nothing changed since the base",
    "no_target": "no commit or tree to review",
    "target_unreadable": "the target could not be read",
}


def skip_reason_text(reason: str | None) -> str:
    """Return a skip reason in the operator's words; an unlisted reason reads as recorded."""
    if not reason:
        return "no reason recorded"
    return SKIP_REASONS.get(reason, reason)


@dataclasses.dataclass(frozen=True, slots=True)
class SeverityCounts:
    """Count open findings by their grounded severity.

    Attributes:
        block: The number of open grounded block findings.
        warn: The number of open grounded warning findings.
        nit: The number of open grounded nit findings.
    """

    block: int = 0
    warn: int = 0
    nit: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class MergeReviewGuard:
    """Report open grounded blocks and unreadable evidence without enforcing a merge.

    Attributes:
        open_block_ids: The IDs of open grounded block findings.
        read_failure: The evidence-read diagnostic that blocks a merge, or null.
    """

    open_block_ids: tuple[str, ...] = ()
    read_failure: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class ReviewView:
    """Fold durable review evidence in journal append order.

    Attributes:
        panels: Recorded review panels in append order.
        findings: Findings with their observations and action history.
        version: The concurrency version for finding actions.
        open_counts: Counts of open grounded findings by severity.
        completion: The latest panel's completion state.
        freshness: Whether the evidence matches the compared trees and paths.
        legacy_notice: The notice for review data without structured evidence.
        read_failure: The evidence-read diagnostic, or null.
        comparison: The target used to determine freshness, or null.
        event_ids: The durable event identifiers already folded.
    """

    panels: tuple[PanelView, ...] = ()
    findings: tuple[FindingView, ...] = ()
    version: int = 0
    open_counts: SeverityCounts = dataclasses.field(default_factory=SeverityCounts)
    completion: Completion = "unknown"
    freshness: Freshness = "unknown"
    legacy_notice: str = ""
    read_failure: str | None = None
    comparison: review_records.ReviewTarget | None = None
    event_ids: tuple[str, ...] = ()

    @property
    def listed_findings(self) -> tuple[FindingView, ...]:
        """Return the findings that the panel that last observed them did not fold.

        Open ones come first, then the worst severity, then the path, the line and the id.
        """
        return tuple(
            sorted((f for f in self.findings if f.repeat_label is not None), key=_finding_order)
        )

    def in_review(self, execution_id: str | None) -> bool:
        """Return whether this execution's latest panel is still running."""
        return (
            self.completion == "running"
            and bool(self.panels)
            and self.panels[-1].execution_id == execution_id
        )

    @property
    def summary(self) -> str:
        """Return the review state without mistaking absent panels for unreadable evidence."""
        if self.read_failure or self.legacy_notice:
            return "unknown · freshness: unknown"
        if not self.panels:
            return "no panel ran"
        if self.completion == "skipped":
            skipped = next(p for p in reversed(self.panels) if p.completion == "skipped")
            return f"skipped: {skip_reason_text(skipped.reason)}"
        if self.completion == "inconclusive" and self.panels[-1].reason:
            return f"inconclusive: {self.panels[-1].reason} · freshness: {self.freshness}"
        return f"{self.completion} · freshness: {self.freshness}"

    @property
    def rule_sources(self) -> tuple[review_records.RuleSource, ...]:
        """Return the latest panel's recorded rule sources."""
        return self.panels[-1].rule_sources if self.panels else ()

    @property
    def rules_complete(self) -> bool | None:
        """Return rule completeness, or None when no source metadata was recorded."""
        return self.panels[-1].rules_complete if self.panels else None

    @property
    def merge_guard(self) -> MergeReviewGuard:
        """Return the merge facts without treating missing or stale review as a block."""
        return MergeReviewGuard(
            tuple(
                f.finding_id
                for f in self.findings
                if f.status == "open" and f.observations[-1].finding.severity == "block"
            ),
            self.read_failure,
        )

    def for_comparison(self, target: review_records.ReviewTarget) -> ReviewView:
        """Return freshness and anchor states for the requested trees and path coverage."""
        freshness: Freshness = "unknown"
        if self.panels and self.completion in _COVERING and not self.read_failure:
            last = self.panels[-1]
            if last.target is not None and last.completion in _COVERING:
                covers = not last.target.paths or (
                    bool(target.paths) and set(target.paths) <= set(last.target.paths)
                )
                same = (
                    last.target.base_tree == target.base_tree
                    and last.target.head_tree == target.head_tree
                    and covers
                )
                freshness = "current" if same else "stale"
        panels = {p.panel_id: p for p in self.panels}
        findings: list[FindingView] = []
        for finding in self.findings:
            observation = finding.observations[-1]
            reviewed = panels[observation.panel_id].target
            anchor: Literal["unknown", "current", "outdated"] = "unknown"
            if reviewed is not None:
                same_tree = (
                    reviewed.base_tree == target.base_tree
                    if observation.finding.location.side == "base"
                    else reviewed.head_tree == target.head_tree
                )
                anchor = "current" if same_tree else "outdated"
            findings.append(dataclasses.replace(finding, anchor_state=anchor))
        return dataclasses.replace(
            self, comparison=target, freshness=freshness, findings=tuple(findings)
        )


class _Start(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(frozen=True)

    panel_id: review_records.Identifier
    execution_id: review_records.Identifier
    target: review_records.ReviewTarget
    reviewers: tuple[review_records.ReviewerAssignment, ...]
    rule_sources: tuple[review_records.RuleSource, ...] = ()
    rules_complete: bool | None = None
    rules_reason: str | None = None


class _Reused(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(frozen=True)

    panel_id: review_records.Identifier
    execution_id: review_records.Identifier
    reused_panel_id: review_records.Identifier
    target: review_records.ReviewTarget


class _Skipped(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(frozen=True)

    panel_id: review_records.Identifier
    execution_id: review_records.Identifier
    reason: review_records.Identifier


_PANEL_EVENTS = frozenset(
    {
        "review.start",
        "review.verdict",
        "review.panel",
        "review.skipped",
        "review.reused",
    }
)
_ACTION_EVENTS = frozenset(
    {
        "review.finding.resolved",
        "review.finding.reopened",
        "review.fix.requested",
        "review.fix.submitted",
        "review.fix.failed",
    }
)


def _replace_panel(view: ReviewView, panel: PanelView) -> ReviewView:
    old = next((p for p in view.panels if p.panel_id == panel.panel_id), None)
    if old is not None and (
        old.execution_id != panel.execution_id
        or (old.target is not None and old.target != panel.target)
    ):
        raise ReviewReadError("panel identity or target changed")
    panels = tuple(panel if p.panel_id == panel.panel_id else p for p in view.panels)
    if old is None:
        panels += (panel,)
    return dataclasses.replace(view, panels=panels, completion=panel.completion)


def _observe(
    view: ReviewView, record: review_records.ReviewPanel, seen_at: float | None
) -> ReviewView:
    findings = {f.finding_id: f for f in view.findings}
    ids: set[str] = set()
    labels = record.repeat_merge.labels() if record.repeat_merge else {}
    for observation in record.findings:
        if observation.panel_id != record.panel_id or observation.finding_id in ids:
            raise ReviewReadError("finding observation has a conflicting panel or duplicate ID")
        ids.add(observation.finding_id)
        label = labels.get(observation.finding_id, "")
        prior = findings.get(observation.finding_id)
        if prior is None:
            findings[observation.finding_id] = FindingView(
                observation.finding_id, (observation,), opened_at=seen_at, repeat_label=label
            )
        else:
            if review_records.finding_key(
                prior.observations[-1].finding
            ) != review_records.finding_key(observation.finding):
                raise ReviewReadError("finding ID has conflicting content or location")
            findings[observation.finding_id] = dataclasses.replace(
                prior, observations=(*prior.observations, observation), repeat_label=label
            )
    return dataclasses.replace(view, findings=tuple(findings.values()))


def _panel_event(view: ReviewView, event: Mapping[str, Any]) -> ReviewView:
    kind = event["type"]
    old = next((p for p in view.panels if p.panel_id == event.get("panel_id")), None)
    if kind == "review.start":
        start = _Start.model_validate(event)
        panel = PanelView(
            start.panel_id,
            start.execution_id,
            start.target,
            start.reviewers,
            rule_sources=start.rule_sources,
            rules_complete=start.rules_complete,
            rules_reason=start.rules_reason,
        )
    elif kind == "review.skipped":
        skipped = _Skipped.model_validate(event)
        panel = dataclasses.replace(
            old or PanelView(skipped.panel_id, skipped.execution_id),
            completion="skipped",
            reason=skipped.reason,
        )
    elif kind == "review.reused":
        reused = _Reused.model_validate(event)
        prior = next((p for p in view.panels if p.panel_id == reused.reused_panel_id), None)
        if prior is None or prior.target != reused.target:
            raise ReviewReadError("reused panel is unknown or reviewed other trees")
        panel = dataclasses.replace(
            prior,
            panel_id=reused.panel_id,
            execution_id=reused.execution_id,
            reviewers=(),
            result=None,
            completion="reused",
            reason=f"panel {prior.panel_id[:12]} reviewed the same trees",
        )
    elif kind == "review.verdict":
        if old is None:
            raise ReviewReadError("reviewer has no panel start")
        verdict = pydantic.TypeAdapter(review_records.ReviewVerdict).validate_python(event)
        if any(v.reviewer_index == verdict.reviewer_index for v in old.reviewers):
            raise ReviewReadError("panel repeats a reviewer index")
        panel = dataclasses.replace(old, reviewers=(*old.reviewers, verdict))
    else:
        record = review_records.ReviewPanel.model_validate(event_log.payload(event))
        if old is not None and old.result is not None:
            raise ReviewReadError("panel has more than one completion record")
        view = _observe(view, record, events.event_epoch(event.get("ts")))
        panel = dataclasses.replace(
            old or PanelView(record.panel_id, record.execution_id, record.target),
            result=record,
            completion=record.completion,
            reason=review_records._start_failures(old.reviewers if old else ()) or None,
        )
        if panel.target != record.target or panel.execution_id != record.execution_id:
            raise ReviewReadError("panel completion differs from its start")
    if panel.target is not None and not (panel.target.base_tree and panel.target.head_tree):
        raise ReviewReadError("review target is missing a tree ID")
    return _replace_panel(view, panel)


def _transition(
    view: ReviewView, finding: FindingView, action: ActionRecord, kind: str
) -> FindingView:
    if kind == "resolved":
        resolution = action.resolution
        if resolution is None:
            raise ReviewReadError("resolve is missing its resolution and reason")
        if resolution.disposition == "duplicate" and (
            resolution.duplicate_of == finding.finding_id
            or resolution.duplicate_of not in {f.finding_id for f in view.findings}
        ):
            raise ReviewReadError("duplicate resolution must name another finding in this session")
        finding = dataclasses.replace(finding, status="resolved", resolution=resolution)
    elif kind == "reopened":
        if action.reason is None:
            raise ReviewReadError("reopen is missing its reason")
        finding = dataclasses.replace(finding, status="open", resolution=None)
    elif kind == "requested":
        if action.target is None or not action.action:
            raise ReviewReadError("Fix request is missing its target or delivery action")
        finding = dataclasses.replace(finding, fix_state="delivery_unknown")
    else:
        if not any(
            a.type == "review.fix.requested" and a.request_id == action.request_id
            for a in finding.actions
        ):
            raise ReviewReadError("Fix delivery has no matching request")
        if kind == "failed" and not action.error:
            raise ReviewReadError("failed Fix delivery is missing its error")
        finding = dataclasses.replace(
            finding, fix_state="failed" if kind == "failed" else "submitted"
        )
    return finding


def _action_event(view: ReviewView, event: Mapping[str, Any]) -> ReviewView:
    action = ActionRecord.model_validate(event)
    if action.resolution is not None:
        action = action.model_copy(update={"reason": action.resolution.reason})
    finding = next((f for f in view.findings if f.finding_id == action.finding_id), None)
    if finding is None:
        raise ReviewReadError("action names an unknown finding")
    for previous in finding.actions:
        if previous.request_id == action.request_id and previous.type == action.type:
            if previous != action:
                raise ReviewReadError("request ID has conflicting action records")
            return view
    kind = action.type.rsplit(".", 1)[-1]
    if kind in {"resolved", "reopened", "requested"} and action.source is None:
        raise ReviewReadError("operator action is missing its source")
    if kind in {"resolved", "reopened"} and action.version != view.version + 1:
        raise ReviewReadError("disposition has a conflicting review-state version")
    finding = _transition(view, finding, action, kind)
    finding = dataclasses.replace(finding, actions=(*finding.actions, action))
    return dataclasses.replace(
        view,
        findings=tuple(finding if f.finding_id == finding.finding_id else f for f in view.findings),
    )


def apply_event(view: ReviewView, event: Mapping[str, Any]) -> ReviewView:
    """Return the shared live and journal-scan review fold for one appended event."""
    kind = event.get("type")
    if kind not in _PANEL_EVENTS and kind not in _ACTION_EVENTS:
        return view
    event_id = event.get("event_id")
    if isinstance(event_id, str) and event_id in view.event_ids:
        return view
    try:
        if kind in _PANEL_EVENTS and "panel_id" not in event and "target" not in event:
            result = dataclasses.replace(
                view,
                completion="unknown",
                freshness="unknown",
                legacy_notice="Legacy review counts contain no finding evidence.",
            )
        elif kind in _PANEL_EVENTS:
            result = _panel_event(view, event)
        else:
            result = _action_event(view, event)
    except (pydantic.ValidationError, ReviewReadError) as exc:
        broken = isinstance(exc, pydantic.ValidationError)
        why = errors.validation_words(exc) if broken else str(exc)
        result = dataclasses.replace(
            view,
            read_failure=view.read_failure or why,
            completion="unknown",
            freshness="unknown",
        )
    if result is view:
        return view
    counts = {
        severity: sum(
            f.status == "open" and f.observations[-1].finding.severity == severity
            for f in result.findings
        )
        for severity in ("block", "warn", "nit")
    }
    result = dataclasses.replace(
        result,
        version=view.version + 1,
        open_counts=SeverityCounts(**counts),
        event_ids=(*view.event_ids, event_id) if isinstance(event_id, str) else view.event_ids,
    )
    return result.for_comparison(result.comparison) if result.comparison is not None else result


def panel_text(panel: review_records.ReviewPanel, reason: str | None = None) -> str:
    """Render a panel's completion and worker-finish policy.

    Args:
        panel: The recorded panel result.
        reason: The launch failures recorded with its verdicts.

    Returns:
        One fact per line, with a twelve-character panel id.
    """
    heading = f"Panel {panel.panel_id[:12]}: {panel.completion}"
    if reason:
        heading += f"; {reason}"
    if not (panel.blocked or panel.disarmed):
        return heading
    rule = {
        "none": "nothing",
        "any": "any blocking reviewer",
        "all": "every reviewer blocking",
        "model_quorum": "a quorum of distinct models",
    }[panel.block_on]
    lines = [heading, f"Blocks on {rule}."]
    if panel.blocked:
        lines.append("Worker finish: rejected.")
    if panel.disarmed:
        lines.append("Rejection cap: reached.")
    return "\n".join(lines)


def _panel_fate_text(kind: str, event: Mapping[str, Any]) -> str:
    """Return the notice for a panel that did not sit: skipped with its reason, or reused."""
    if kind == "review.skipped":
        skipped = _Skipped.model_validate(event)
        return f"Review {skipped.panel_id[:12]} skipped: {skipped.reason}"
    reused = _Reused.model_validate(event)
    return (
        f"Review {reused.panel_id[:12]} reused panel {reused.reused_panel_id[:12]}:"
        " the reviewed trees are unchanged"
    )


def _report_text(finding: review_records.Finding, label: str) -> str:
    return f"{finding.severity} · {finding.location}\n{finding.title}{label}\n{finding.detail}" + (
        f"\nSuggestion: {finding.suggestion}" if finding.suggestion else ""
    )


@dataclasses.dataclass(frozen=True, slots=True)
class Notice:
    """Keep finding ID ranges separate from identical text in a report or reason."""

    text: str = ""
    finding_spans: tuple[tuple[int, int], ...] = ()

    def with_finding(self, prefix: str, finding_id: str, suffix: str) -> Notice:
        """Return the notice with a labelled finding appended and its ID marked."""
        start = len(self.text) + len(prefix)
        spans = self.finding_spans
        if finding_id and "\n" not in finding_id:
            spans = (*spans, (start, start + len(finding_id)))
        return Notice(self.text + prefix + finding_id + suffix, spans)


def _panel_notices(panel: review_records.ReviewPanel, reason: str | None) -> tuple[Notice, ...]:
    lines = [Notice(panel_text(panel, reason))]
    merge = panel.repeat_merge
    labels = merge.labels() if merge else {}
    if merge and merge.skipped:
        lines.append(Notice(f"Repeat grouping skipped: {merge.skipped}"))
    by_id = {o.finding_id: o.finding for o in panel.findings}
    groups = {g.kept: g.folded for g in merge.groups} if merge else {}
    for fid, finding in by_id.items():
        if (label := labels.get(fid, "")) is None:
            continue
        line = Notice().with_finding("Finding ", fid, f" · {_report_text(finding, label)}")
        for folded in groups.get(fid, ()):
            if folded in by_id:
                line = line.with_finding(
                    "\nAlso reported: ", folded, f" · {_report_text(by_id[folded], '')}"
                )
        lines.append(line)
    return tuple(lines)


def _action_notice(action: ActionRecord) -> Notice:
    kind = action.type
    if kind == "review.finding.resolved" and action.resolution is not None:
        resolution = action.resolution
        suffix = f" resolved as {resolution.disposition}"
        if resolution.duplicate_of:
            notice = Notice().with_finding("Finding ", action.finding_id, suffix)
            return notice.with_finding(
                " (duplicate of ", resolution.duplicate_of, f"): {resolution.reason}"
            )
        suffix += f": {resolution.reason}"
    elif kind == "review.finding.reopened":
        suffix = f" reopened: {action.reason}"
    else:
        detail = {
            "review.fix.requested": (
                "Fix requested; delivery unknown until submission is recorded"
            ),
            "review.fix.submitted": "steer submitted; finding stays open",
            "review.fix.failed": f"Fix delivery failed: {action.error}",
        }.get(kind, "incomplete disposition record")
        suffix = f": {detail}"
    return Notice().with_finding("Finding ", action.finding_id, suffix)


def notices(event: Mapping[str, Any], *, reason: str | None = None) -> tuple[Notice, ...]:
    """Render review evidence and dispositions as shared transcript notices.

    Args:
        event: The journal event to render.
        reason: The panel's launch failures, if any.

    Returns:
        Notices, or none for events without an operator-facing result.
    """
    kind = event.get("type")
    try:
        if kind == "review.panel":
            if "target" not in event:
                return (Notice("Review has legacy count-only evidence; findings are unavailable."),)
            panel = review_records.ReviewPanel.model_validate(event_log.payload(event))
            return _panel_notices(panel, reason)
        if kind in ("review.skipped", "review.reused"):
            return (Notice(_panel_fate_text(kind, event)),)
        if kind not in _ACTION_EVENTS:
            return ()
        return (_action_notice(ActionRecord.model_validate(event)),)
    except pydantic.ValidationError as exc:
        return (Notice(f"Cannot read review notice: {errors.validation_words(exc)}"),)


def _serialized_rows(value: object) -> Iterator[dict[str, object]]:
    """Yield the serialized findings or observations for annotation in place.

    Args:
        value: The serialized field.

    Yields:
        Each record in order.

    Raises:
        ReviewReadError: The serialized field is not an array of objects.
    """
    if not json_shape.is_array(value):
        raise ReviewReadError("Expected an array of review records")
    for row in value:
        if not json_shape.is_object(row):
            raise ReviewReadError("Expected a review record object")
        yield row


def as_dict(view: ReviewView) -> dict[str, Any]:
    """Return JSON-ready evidence, including nested boundary models and merge facts.

    Attributes:
        summary: The shared review label, distinguishing absent panels from unreadable evidence.
        merge_guard: The open-block and unreadable-evidence merge facts.
        rule_sources: The latest panel's recorded rule sources.
        rules_complete: Whether all rule sources were supplied, or null when unrecorded.
        line_origin: The latest observation's attribution evidence, added to each finding.

    Args:
        view: The folded review evidence.

    Returns:
        The JSON-safe review with computed merge and attribution facts.
    """
    result: dict[str, object] = pydantic.TypeAdapter(ReviewView).dump_python(view, mode="json")
    result["summary"] = view.summary
    result["merge_guard"] = dataclasses.asdict(view.merge_guard)
    labels = {
        p.panel_id: p.result.repeat_merge.labels()
        for p in view.panels
        if p.result and p.result.repeat_merge
    }
    for row, finding in zip(_serialized_rows(result["findings"]), view.findings, strict=True):
        row.pop("repeat_label")
        for obs in _serialized_rows(row["observations"]):
            panel_labels = labels.get(str(obs["panel_id"]), {})
            if finding.finding_id in panel_labels:
                obs["repeat_label"] = panel_labels[finding.finding_id]
        row["line_origin"] = finding.line_origin.model_dump(mode="json")
    result["rule_sources"] = [dataclasses.asdict(source) for source in view.rule_sources]
    result["rules_complete"] = view.rules_complete
    return result


def rules_notice(event: Mapping[str, Any] | PanelView) -> str | None:
    """Render recorded rule sources for text surfaces.

    Args:
        event: A review start event or folded panel.

    Returns:
        Recorded sources or a read failure, otherwise None.
    """
    try:
        start = event if isinstance(event, PanelView) else _Start.model_validate(event)
    except pydantic.ValidationError as exc:
        return f"Review rules unavailable: {errors.validation_words(exc)}"
    if not start.rule_sources and start.rules_complete is not False and not start.rules_reason:
        return None
    if start.rules_complete is None:
        status = "rule sources not recorded"
    else:
        status = "rules complete" if start.rules_complete else "rules incomplete"
    lines = [f"Panel {start.panel_id[:12]}: {status}"]
    if start.rules_reason:
        lines.append(terminal.printable_name(start.rules_reason))
    for source in start.rule_sources:
        name = terminal.printable_name(source.path)
        lines.append(f"{name}: blob {source.blob_id}, {source.supplied_bytes} bytes")
    return "\n".join(lines)
