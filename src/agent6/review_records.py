"""Define immutable review evidence and validate review boundary payloads."""

from __future__ import annotations

import dataclasses
import json
import pathlib
from collections.abc import Iterable
from typing import Annotated, Literal, Self, override

import pydantic

Severity = Literal["block", "warn", "nit"]
SUGGESTION_CHARS = 2_000
Reason = Annotated[
    str, pydantic.StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]
Identifier = Annotated[str, pydantic.StringConstraints(strip_whitespace=True, min_length=1)]


@dataclasses.dataclass(frozen=True, slots=True)
class RuleSource:
    """Identify one base-tree rule blob supplied whole to the reviewer.

    Attributes:
        path: The rule file's path in the base tree.
        blob_id: The immutable rule blob identifier.
        supplied_bytes: The number of rule bytes supplied to reviewers.
    """

    path: str
    blob_id: str
    supplied_bytes: int


@dataclasses.dataclass(frozen=True, slots=True)
class ReviewRules:
    """Hold the complete rule text, or a refusal with no text supplied."""

    sources: tuple[RuleSource, ...] = ()
    text: str = ""
    complete: bool = True
    reason: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class ReviewTarget:
    """Identify the immutable trees and path coverage of a review.

    Attributes:
        base_commit: The base commit, or null for a tree-only comparison.
        base_tree: The immutable base tree identifier.
        head_commit: The head commit, or null for a working-tree snapshot.
        head_tree: The immutable head tree identifier.
        snapshot_commit: The commit retaining the reviewed tree.
        paths: The reviewed path scope, empty for all paths.
        source: Whether the comparison came from revisions or the working tree.
        hidden_paths: Paths withheld from the review.
        snapshot_ref: The session-owned hidden ref retaining the comparison; empty on old records.
    """

    base_commit: str | None
    base_tree: str
    head_commit: str | None
    head_tree: str
    snapshot_commit: str
    paths: tuple[str, ...]
    source: Literal["revisions", "worktree"]
    hidden_paths: tuple[str, ...] = ()
    snapshot_ref: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class ReviewBinding:
    """Bind a completion to the parent-assigned panel, reviewer and immutable target.

    Attributes:
        panel_id: The parent-assigned panel identity.
        reviewer_index: The zero-based roster position.
        target: The exact retained comparison.
    """

    panel_id: str
    reviewer_index: int
    target: ReviewTarget


class ReviewLocation(pydantic.BaseModel):
    """Name a repository-relative path on one side, with an optional inclusive line range.

    Attributes:
        path: The repository-relative path.
        side: The base or head side of the comparison.
        start_line: The inclusive one-based start line, or null for a file-level finding.
        end_line: The inclusive one-based end line, or null for a file-level finding.
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    path: str
    side: Literal["base", "head"]
    start_line: int | None = pydantic.Field(default=None, gt=0, strict=True)
    end_line: int | None = pydantic.Field(default=None, gt=0, strict=True)

    @pydantic.field_validator("path")
    @classmethod
    def _relative_path(cls, value: str) -> str:
        path = pathlib.PurePosixPath(value)
        if (
            not value
            or path == pathlib.PurePosixPath()
            or path.is_absolute()
            or pathlib.PureWindowsPath(value).drive
            or ".." in path.parts
            or "\\" in value
            or any(ord(c) < 32 or ord(c) == 127 for c in value)
        ):
            raise ValueError("review path must stay within the repository")
        return path.as_posix()

    @pydantic.model_validator(mode="after")
    def _inclusive_range(self) -> Self:
        if (self.start_line is None) != (self.end_line is None):
            raise ValueError("review lines must both be set or both be unset")
        if (
            self.start_line is not None
            and self.end_line is not None
            and self.end_line < self.start_line
        ):
            raise ValueError("review end_line must not precede start_line")
        return self

    @override
    def __str__(self) -> str:
        suffix = " (base)" if self.side == "base" else ""
        if self.start_line is None:
            return f"{self.path}{suffix}"
        end = f"-{self.end_line}" if self.end_line != self.start_line else ""
        return f"{self.path}:{self.start_line}{end}{suffix}"


class Finding(pydantic.BaseModel):
    """Hold one review finding at a structured location.

    Attributes:
        severity: The grounded block, warn or nit severity.
        title: The short finding title.
        detail: The supporting explanation and evidence.
        location: The path, side and optional line range.
        suggestion: An optional fix as text or a patch, up to 2,000 characters.
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    severity: Severity
    title: str = pydantic.Field(max_length=200)
    detail: str = pydantic.Field(default="", max_length=1000)
    location: ReviewLocation
    suggestion: str | None = pydantic.Field(default=None, max_length=SUGGESTION_CHARS)


class ReviewerReply(pydantic.BaseModel):
    """Validate the summary and findings returned by a reviewer."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    summary: str
    findings: tuple[Finding, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class ReviewVerdict:
    """Hold one reviewer's findings or the reason it abstained.

    Attributes:
        reviewer_index: The reviewer's zero-based position in the roster.
        focus: The reviewer's assigned review focus.
        model_route: The provider/model route that reviewed.
        findings: The grounded findings from this reviewer.
        summary: The reviewer's closing summary.
        error: The failure diagnostic for an abstention, or null.
        session_id: The reviewer's session, empty without a session or in legacy verdicts.
    """

    reviewer_index: int
    focus: str
    model_route: str
    findings: tuple[Finding, ...]
    summary: str = ""
    error: str | None = None
    session_id: str = ""

    @property
    def verdict(self) -> Literal["pass", "block", "abstain"]:
        """Return the outcome of the findings this record holds."""
        if self.error is not None:
            return "abstain"
        return "block" if any(f.severity == "block" for f in self.findings) else "pass"


def _start_failures(verdicts: Iterable[ReviewVerdict]) -> str:
    """Count launch refusals, not watches or failed sessions.

    Args:
        verdicts: The panel's recorded verdicts in roster order.

    Returns:
        One line with the count and reasons, empty without launch failures.
    """
    reasons: dict[str, int] = {}
    for verdict in verdicts:
        if verdict.session_id or not verdict.error:
            continue
        status, _, cause = verdict.error.partition(": ")
        if status == "never started":
            reason = cause or "no reason recorded"
            reasons[reason] = reasons.get(reason, 0) + 1
    if not reasons:
        return ""
    count = sum(reasons.values())
    parts: list[str] = []
    for reason, n in reasons.items():
        text = reason if reason.isprintable() else json.dumps(reason)
        parts.append(text if len(reasons) == 1 else f"{n} reviewer{'' if n == 1 else 's'}: {text}")
    return f"{count} reviewer{'' if count == 1 else 's'} did not start: " + "; ".join(parts)


class LineOrigin(pydantic.BaseModel):
    """Record byte-level evidence without dating a defect or changing its severity.

    Attributes:
        kind: Whether the lines are pre-existing, changed or of unknown origin.
        reason: The explanation for the attribution result.
        base_location: The mapped base range for pre-existing lines, or null.
        commits: Attribution commits for pre-existing lines.
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    kind: Literal["pre_existing", "changed", "unknown"] = "unknown"
    reason: str = "Historical observations contain no line-origin evidence."
    base_location: ReviewLocation | None = None
    commits: tuple[Identifier, ...] = ()

    @pydantic.model_validator(mode="after")
    def _evidence(self) -> Self:
        if self.kind == "pre_existing":
            if (
                self.base_location is None
                or self.base_location.side != "base"
                or self.base_location.start_line is None
                or not self.commits
            ):
                raise ValueError("pre-existing lines require a base range and attribution commits")
        elif self.base_location is not None or self.commits:
            raise ValueError("only pre-existing lines carry base attribution")
        return self


@dataclasses.dataclass(frozen=True, slots=True)
class FindingObservation:
    """Associate a finding with its panel and the reviewers that reported it.

    Attributes:
        finding_id: The finding identifier shared across observations.
        panel_id: The panel that recorded this observation.
        finding: The grounded finding text and location.
        reviewer_indexes: The zero-based reviewers that reported the finding.
        line_origin: The line-attribution evidence for this observation.
    """

    finding_id: str
    panel_id: str
    finding: Finding
    reviewer_indexes: tuple[int, ...]
    line_origin: LineOrigin = dataclasses.field(default_factory=LineOrigin)


class ReviewerAssignment(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Identify the resolved route and settings of one reviewer.

    Attributes:
        reviewer_index: The reviewer's zero-based position in the roster.
        model_route: The resolved provider/model route.
        focus: The reviewer's assigned review focus.
        temperature: The configured sampling temperature, or null for the provider default.
        effort: The resolved reasoning effort, or null for the provider default.
        max_turns: The reply limit in the reviewer's prompt.
    """

    reviewer_index: int
    model_route: str
    focus: str
    temperature: float | None = None
    effort: str | None = None
    max_turns: int | None = None


class RepeatGroup(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Group matching reports in a panel.

    Attributes:
        kept: The finding ID the panel shows.
        folded: The other IDs in the group.
        reviewer_count: The number of distinct roster entries that reported the defect.
    """

    kept: str
    folded: tuple[str, ...]
    reviewer_count: int = pydantic.Field(ge=1)

    @property
    def label(self) -> str:
        """Return the panel-local attribution beside the finding."""
        return f" ({self.reviewer_count} reviewer{'s' if self.reviewer_count != 1 else ''})"


class RepeatMerge(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Record one panel's grouping decision.

    Attributes:
        groups: One group per kept finding, including singletons.
        skipped: The reason the original findings stand, empty on success.
    """

    groups: tuple[RepeatGroup, ...] = ()
    skipped: str = ""

    def labels(self) -> dict[str, str | None]:
        """Return a label for each kept ID and None for each folded ID."""
        labels: dict[str, str | None] = {g.kept: g.label for g in self.groups}
        labels.update((fid, None) for g in self.groups for fid in g.folded)
        return labels


class ReviewPanel(pydantic.BaseModel):
    """Validate a completed panel's durable evidence, including its worker feedback.

    The journal's `review.panel` event is this record; a row validates with its envelope
    stripped (`event_log.payload`).
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    panel_id: Identifier = pydantic.Field(description="The durable panel identifier.")
    execution_id: Identifier = pydantic.Field(description="The execution that requested the panel.")
    turn: int = pydantic.Field(description="The turn that triggered the panel.")
    trigger: str = pydantic.Field(description="The review trigger.")
    target: ReviewTarget = pydantic.Field(description="The immutable reviewed comparison.")
    roster: tuple[ReviewerAssignment, ...] = pydantic.Field(
        default=(),
        description="The reviewers that sat; empty on a record written before rosters were kept.",
    )
    findings: tuple[FindingObservation, ...] = pydantic.Field(
        description="The panel's grounded finding observations."
    )
    repeat_merge: RepeatMerge | None = pydantic.Field(
        default=None, description="This panel's report groups, absent when grouping is off."
    )
    injected_finding_ids: tuple[str, ...] = pydantic.Field(
        description="Findings supplied to the worker as feedback."
    )
    block_on: Literal["none", "any", "all", "model_quorum"] = pydantic.Field(
        description="The configured worker-finish blocking rule."
    )
    raw_blocked: bool = pydantic.Field(
        description="Whether the panel met the blocking rule before disarming."
    )
    blocked: bool = pydantic.Field(description="Whether the panel blocks worker completion.")
    disarmed: bool = pydantic.Field(
        description="Whether the review gate's rejection cap disarmed the block."
    )
    blocking_model_count: int = pydantic.Field(
        ge=0, description="The number of distinct blocking provider/model routes."
    )
    abstaining_reviewer_count: int = pydantic.Field(
        ge=0, description="The number of abstaining reviewers."
    )
    completion: Literal["complete", "inconclusive"] = pydantic.Field(
        description="Whether the panel completed conclusively."
    )


def finding_key(finding: Finding) -> str:
    """Return the key for a defect, independent of its suggested fix."""
    return finding.model_copy(
        update={
            "title": finding.title.strip(),
            "detail": finding.detail.strip(),
        }
    ).model_dump_json(exclude={"suggestion"})


def group_findings(verdicts: Iterable[ReviewVerdict]) -> dict[str, tuple[Finding, list[int]]]:
    """Group observations of the same defect.

    Args:
        verdicts: Grounded reports in roster order.

    Returns:
        Each defect's representative and reviewer indexes, preferring the first suggested fix.
    """
    grouped: dict[str, tuple[Finding, list[int]]] = {}
    for verdict in verdicts:
        for finding in verdict.findings:
            key = finding_key(finding)
            kept, reviewers = grouped.setdefault(key, (finding, []))
            if not kept.suggestion and finding.suggestion:
                grouped[key] = (finding, reviewers)
            if verdict.reviewer_index not in reviewers:
                reviewers.append(verdict.reviewer_index)
    return grouped


class FindingResolution(pydantic.BaseModel):
    """Record the operator's conclusion without inferring verification success.

    The action handler must check that a duplicate names another finding in the same session.

    Attributes:
        disposition: The operator's conclusion about the finding.
        reason: The operator's explanation.
        duplicate_of: The other finding for a duplicate resolution, or null.
        commit: The associated correction commit, or null.
        verify_id: The associated verification attempt, or null.
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    disposition: Literal[
        "fixed", "false_positive", "intentional", "wont_fix", "duplicate", "pre_existing"
    ]
    reason: Reason
    duplicate_of: Identifier | None = None
    commit: str | None = None
    verify_id: str | None = None

    @pydantic.model_validator(mode="after")
    def _duplicate_target(self) -> Self:
        if self.disposition == "duplicate" and self.duplicate_of is None:
            raise ValueError("duplicate resolution requires another finding ID")
        return self


class FindingAction(pydantic.BaseModel):
    """Validate an operator request against a known review-state version.

    Attributes:
        request_id: The caller's identifier for idempotent action delivery.
        expected_version: The review version the caller read.
        action: The action kind supplied by the route rather than the HTTP body.
        resolution: The conclusion for a resolve action, or null.
        reason: The explanation for a reopen action, or null.
        resume: Whether the operator approved resuming a stopped session to fix the finding.
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    request_id: Identifier
    expected_version: int = pydantic.Field(ge=0, strict=True)
    action: Literal["fix", "resolve", "reopen"]
    resolution: FindingResolution | None = None
    reason: Reason | None = None
    resume: bool = False

    @pydantic.model_validator(mode="after")
    def _required_reason(self) -> Self:
        if self.action == "resolve" and self.resolution is None:
            raise ValueError("resolve requires a resolution with a reason")
        if self.action == "reopen" and self.reason is None:
            raise ValueError("reopen requires a reason")
        return self
