# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Define the frozen records that writers pass to `EventSink.emit`.

The sink stamps the envelope (`ts`, `type`, `event_id`) and omits unset fields.
A sequence field serializes as a JSON list. The formats page lists every record in `journal_types`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar, Literal

import pydantic

from agent6 import child_records, kinds, operator_input, review_records


class Event(pydantic.BaseModel):
    """One journal event; `TYPE` is the row's `type`."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")
    TYPE: ClassVar[str] = ""


class CheckpointCommitted(Event):
    """The turn produced a checkpoint commit."""

    TYPE: ClassVar[str] = "checkpoint.committed"
    turn: int = pydantic.Field(description="The execution's turn number.")
    sha: str = pydantic.Field(description="The commit identifier, possibly abbreviated.")
    subject: str = pydantic.Field(description="The checkpoint commit's subject.")
    task_id: str | None = pydantic.Field(default=None, description="Task identifier.")


class CheckpointFailed(Event):
    """The checkpoint commit, or a worktree read, failed."""

    TYPE: ClassVar[str] = "checkpoint.failed"
    turn: int = pydantic.Field(description="The execution's turn number.")
    error: str = pydantic.Field(description="The failure diagnostic.")
    worktree_status: str = pydantic.Field(description="Git status when the commit failed.")
    commit_subject: str = pydantic.Field(
        description="The attempted commit subject; empty when the worktree read failed."
    )


class CheckpointLeftOut(Event):
    """A checkpoint left ignored or untracked edits outside its commit."""

    TYPE: ClassVar[str] = "checkpoint.left_out"
    turn: int = pydantic.Field(description="The execution's turn number.")
    ignored: tuple[str, ...] = pydantic.Field(
        description="Ignored edits left outside the checkpoint.",
    )
    untracked: tuple[str, ...] = pydantic.Field(
        description="Untracked edits left outside the checkpoint.",
    )


class CommandBackgrounded(Event):
    """A command was handed back as a background job."""

    TYPE: ClassVar[str] = "command.backgrounded"
    background_id: str = pydantic.Field(description="Background job identifier.")
    handle: str = pydantic.Field(description="Launcher-instance-scoped job handle.")
    elapsed_s: float = pydantic.Field(description="Elapsed command time in seconds at handback.")


class DiffUpdated(Event):
    """The chain gained a commit. Its patch is empty if git could not read it."""

    TYPE: ClassVar[str] = "diff.updated"
    MAX_CHARS: ClassVar[int] = 8000
    sha: str = pydantic.Field(description="The commit identifier, possibly abbreviated.")
    patch: str = pydantic.Field(description="The commit's patch, capped at 8000 characters.")
    truncated: bool | None = pydantic.Field(
        default=None, description="Whether the patch was cut. Older records omit this field."
    )
    error: str = pydantic.Field(
        default="",
        description="Why git could not read the patch, empty on success or in older records.",
    )


class EnvironmentAcquired(Event):
    """The run holds its container: as the owner whose start made it appear, or as a borrower."""

    TYPE: ClassVar[str] = "environment.acquired"
    execution_id: str | None = pydantic.Field(default=None, description="Execution identifier.")
    lifecycle_ref: str = pydantic.Field(
        description="The lease key, the one the target's lifecycle_ref names."
    )
    role: str = pydantic.Field(description="owner or borrower.")
    reason: str = pydantic.Field(
        description="Why the run holds that role, in the operator's words."
    )
    started: bool = pydantic.Field(
        description="Whether this run's start command made the container appear."
    )
    start_s: float | None = pydantic.Field(
        default=None,
        description="How long the start command took in seconds; null when none ran.",
    )


class EnvironmentStarting(Event):
    """The run's `[container].start` command is running; a container follows, or the run refuses."""

    TYPE: ClassVar[str] = "environment.starting"
    execution_id: str | None = pydantic.Field(default=None, description="Execution identifier.")
    command: tuple[str, ...] = pydantic.Field(description="The start command's argv.")


class ExecutionEnvironment(Event):
    """An environment lifecycle observation, independent of job settlement."""

    TYPE: ClassVar[str] = "execution.environment"
    execution_id: str | None = pydantic.Field(default=None, description="Execution identifier.")
    target_id: str | None = pydantic.Field(default=None, description="Recorded target reference.")
    outcome: str = pydantic.Field(description="left_running, stopped, unknown or not_applicable.")
    reason: str = pydantic.Field(description="The observation's reason, not stop authority.")


class ExecutionJobs(Event):
    """The command owner observed job settlement or could not confirm it."""

    TYPE: ClassVar[str] = "execution.jobs"
    execution_id: str | None = pydantic.Field(default=None, description="Execution identifier.")
    target_id: str | None = pydantic.Field(default=None, description="Recorded target reference.")
    outcome: str = pydantic.Field(description="settled or unknown.")
    reason: str = pydantic.Field(description="Why settlement is unknown, empty when confirmed.")


class ExecutionTarget(Event):
    """Immutable target facts recorded before workspace commands."""

    TYPE: ClassVar[str] = "execution.target"
    execution_id: str | None = pydantic.Field(default=None, description="Execution identifier.")
    target_id: str = pydantic.Field(
        description="Host-issued evidence reference, not launcher identity.",
    )
    target: kinds.ExecutionTargetStamp = pydantic.Field(
        description="ExecutionTargetStamp facts; null fields stay unobserved.",
    )


class FinishRefusedChildren(Event):
    """The run could not finish while a child task was pending."""

    TYPE: ClassVar[str] = "finish.refused.children"
    turn: int = pydantic.Field(description="The execution's turn number.")
    children: tuple[str, ...] = pydantic.Field(
        description="The session ids of the children whose task was pending.",
    )
    trigger: str = pydantic.Field(description="The action that triggered the gate or panel.")


class FinishRefusedContract(Event):
    """The finish payload did not satisfy the machine's result contract."""

    TYPE: ClassVar[str] = "finish.refused.contract"
    turn: int = pydantic.Field(description="The execution's turn number.")
    problems: tuple[str, ...] = pydantic.Field(
        description="Violations of the machine's finish contract.",
    )


class FinishRefusedMetric(Event):
    """A metric run's early finish was returned to the model."""

    TYPE: ClassVar[str] = "finish.refused.metric"
    turn: int = pydantic.Field(description="The execution's turn number.")
    nudges_used: int = pydantic.Field(description="Number of notices issued for this condition.")
    budget_remaining: float | None = pydantic.Field(
        default=None,
        description="Remaining budget fraction; null without a finite cap.",
    )
    trigger: str | None = pydantic.Field(
        default=None,
        description="The action that triggered the gate or panel.",
    )


class FinishRefusedReview(Event):
    """The review panel rejected the declared finish."""

    TYPE: ClassVar[str] = "finish.refused.review"
    turn: int = pydantic.Field(description="The execution's turn number.")
    ending: str = pydantic.Field(description="The declared finish being reviewed.")


class FinishRefusedTasks(Event):
    """A finish with open subtasks was returned to the model."""

    TYPE: ClassVar[str] = "finish.refused.tasks"
    turn: int = pydantic.Field(description="The execution's turn number.")
    nudges_used: int = pydantic.Field(description="Number of notices issued for this condition.")
    trigger: str = pydantic.Field(description="The action that triggered the gate or panel.")


class FinishRefusedVerify(Event):
    """A finish without green verification was returned to the model."""

    TYPE: ClassVar[str] = "finish.refused.verify"
    turn: int = pydantic.Field(description="The execution's turn number.")
    nudges_used: int = pydantic.Field(description="Number of notices issued for this condition.")
    trigger: str = pydantic.Field(description="The action that triggered the gate or panel.")


class JailDegraded(Event):
    """The sandbox started weaker than requested or left surviving processes."""

    TYPE: ClassVar[str] = "jail.degraded"
    detail: str = pydantic.Field(
        description="The sandbox degradation or surviving-process diagnostic.",
    )


class JailToolUnreachable(Event):
    """A tool found on the host could not run inside the sandbox."""

    TYPE: ClassVar[str] = "jail.tool_unreachable"
    binary: str = pydantic.Field(description="The unreachable executable's name.")


class LoopNote(Event):
    """A progress note in the session log."""

    TYPE: ClassVar[str] = "loop.note"
    text: str = pydantic.Field(description="The event's text.")


class LoopParked(Event):
    """A standing run parked at a turn boundary."""

    TYPE: ClassVar[str] = "loop.parked"
    turn: int = pydantic.Field(description="The execution's turn number.")
    reason: str = pydantic.Field(description="The reason for the outcome.")


class LoopParkedResumed(Event):
    """A parked run received work or an operator request."""

    TYPE: ClassVar[str] = "loop.parked.resumed"
    turn: int = pydantic.Field(description="The execution's turn number.")


class McpServerUnavailable(Event):
    """An MCP server was rejected or failed to start."""

    TYPE: ClassVar[str] = "mcp.server_unavailable"
    server: str = pydantic.Field(
        description="MCP server name or, for a rejected editor entry, its position in `mcpServers`."
    )
    error: str = pydantic.Field(description="The failure diagnostic.")


class McpSkippedTool(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Name one listed MCP tool that is not offered to the model."""

    tool: str = pydantic.Field(description="The tool name the server listed; empty when none.")
    reason: str = pydantic.Field(description="Why the tool is not offered.")


class McpToolsSkipped(Event):
    """A started MCP server listed tools that are not offered to the model."""

    TYPE: ClassVar[str] = "mcp.tools_skipped"
    server: str = pydantic.Field(
        description="MCP server name or, for a rejected editor entry, its position in `mcpServers`."
    )
    count: int = pydantic.Field(description="How many listed tools are not offered.")
    tools: tuple[McpSkippedTool, ...] = pydantic.Field(
        description="The first 20 of them, in listing order."
    )


class AttachmentMetadata(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Identify an attachment without its binary content."""

    source_path: str = pydantic.Field(description="The path the tool call requested.")
    media_type: str = pydantic.Field(description="The attachment's media type.")
    byte_size: int = pydantic.Field(description="The size of the original bytes.")
    sha256: str = pydantic.Field(description="The SHA-256 digest of the original bytes.")
    payload_omitted: Literal[True] = pydantic.Field(
        description="Marks that the journal holds no payload."
    )


class MediaRefused(Event):
    """An attachment was refused by its tool or model route."""

    TYPE: ClassVar[str] = "media.refused"
    provider_tool_call_id: str = pydantic.Field(
        description="The provider's tool-use identifier; empty for an image the operator sent."
    )
    reason: str = pydantic.Field(description="The reason for the outcome.")
    route: str | None = pydantic.Field(
        default=None,
        description="The model route that refused the attachment.",
    )
    text: str | None = pydantic.Field(default=None, description="The event's text.")
    attachment: AttachmentMetadata | None = pydantic.Field(
        default=None,
        description="Attachment metadata without its binary content.",
    )


class MetricAutoCall(Event):
    """An automatic metric sample started."""

    TYPE: ClassVar[str] = "metric.auto_call"
    turn: int = pydantic.Field(description="The execution's turn number.")
    sha: str = pydantic.Field(description="The commit identifier, possibly abbreviated.")


class MetricAutoFailed(Event):
    """An automatic metric sample failed."""

    TYPE: ClassVar[str] = "metric.auto_failed"
    turn: int = pydantic.Field(description="The execution's turn number.")
    error: str = pydantic.Field(description="The failure diagnostic.")


class MetricCeilingReached(Event):
    """A plateau at or past the metric target triggered a stop."""

    TYPE: ClassVar[str] = "metric.ceiling_reached"
    turn: int = pydantic.Field(description="The execution's turn number.")


class MetricEnd(Event):
    """The metric command finished."""

    TYPE: ClassVar[str] = "metric.end"
    command: tuple[str, ...] = pydantic.Field(description="Command argv.")
    exit_code: int | None = pydantic.Field(
        default=None,
        description="Command exit code; null if no exit was observed.",
    )
    duration_s: float = pydantic.Field(description="Command duration in seconds.")
    stdout_tail: str = pydantic.Field(description="Capped standard-output tail.")
    stderr_tail: str = pydantic.Field(description="Capped standard-error tail.")
    score: float | None = pydantic.Field(
        default=None,
        description="Parsed metric score; null when unavailable.",
    )


class MetricSet(Event):
    """The operator set, replaced or retired the run's metric."""

    TYPE: ClassVar[str] = "metric.set"
    revision: int = pydantic.Field(ge=1, description="The metric revision a checkpoint refers to.")
    spec: str | None = pydantic.Field(description="The operator's metric spec, or null for off.")


class MetricSample(Event):
    """A metric sample was recorded."""

    TYPE: ClassVar[str] = "metric.sample"
    turn: int = pydantic.Field(description="The execution's turn number.")
    label: str = pydantic.Field(description="Metric sample label.")
    score: float | None = pydantic.Field(
        default=None,
        description="Parsed metric score; null when unavailable.",
    )
    exit_code: int | None = pydantic.Field(
        default=None,
        description="Command exit code; null when unavailable.",
    )
    sha: str = pydantic.Field(description="The commit identifier, possibly abbreviated.")


class MetricStart(Event):
    """The metric command started."""

    TYPE: ClassVar[str] = "metric.start"
    command: tuple[str, ...] = pydantic.Field(description="Command argv.")


class OutputWriteFailed(Event):
    """A tool result or verify notice could not save its output or its copy for commands."""

    TYPE: ClassVar[str] = "output.write_failed"
    provider_tool_call_id: str = pydantic.Field(
        description="The provider's tool-use identifier; empty for a harness verify notice."
    )
    path: str = pydantic.Field(
        description=(
            "The file agent6 tried to write: the saved output or its copy for commands;"
            " empty without a session folder."
        )
    )
    error: str = pydantic.Field(description="The failure diagnostic.")


class PackQuarantined(Event):
    """An ending operation left a `.agent6/pack.json` that `agent6 pack` did not write."""

    TYPE: ClassVar[str] = "pack.quarantined"
    path: str = pydantic.Field(description="The `pack.json` found.")
    renamed: str | None = pydantic.Field(
        default=None,
        description="Its new path; null when it was left where it is.",
    )
    warning: str = pydantic.Field(description="The warning the operator was given.")


class ReviewFindingReopened(Event):
    """An operator reopened a finding."""

    TYPE: ClassVar[str] = "review.finding.reopened"
    finding_id: str = pydantic.Field(description="Finding identifier.")
    request_id: str = pydantic.Field(
        description="Request identifier used to correlate or deduplicate work.",
    )
    source: str = pydantic.Field(description="Where the request or result came from.")
    version: int = pydantic.Field(description="Review-state version after the action.")
    reason: str = pydantic.Field(description="The reason for the outcome.")


class ReviewFindingResolved(Event):
    """An operator recorded a finding's disposition."""

    TYPE: ClassVar[str] = "review.finding.resolved"
    finding_id: str = pydantic.Field(description="Finding identifier.")
    request_id: str = pydantic.Field(
        description="Request identifier used to correlate or deduplicate work.",
    )
    source: str = pydantic.Field(description="Where the request or result came from.")
    version: int = pydantic.Field(description="Review-state version after the action.")
    resolution: review_records.FindingResolution = pydantic.Field(
        description="The finding's disposition and supporting reason.",
    )


class ReviewFixFailed(Event):
    """A finding's fix request could not be delivered."""

    TYPE: ClassVar[str] = "review.fix.failed"
    finding_id: str = pydantic.Field(description="Finding identifier.")
    request_id: str = pydantic.Field(
        description="Request identifier used to correlate or deduplicate work.",
    )
    source: str = pydantic.Field(description="Where the request or result came from.")
    version: int = pydantic.Field(description="Review-state version after the action.")
    error: str = pydantic.Field(description="The failure diagnostic.")


class ReviewFixRequested(Event):
    """An operator requested a fix for a finding."""

    TYPE: ClassVar[str] = "review.fix.requested"
    finding_id: str = pydantic.Field(description="Finding identifier.")
    request_id: str = pydantic.Field(
        description="Request identifier used to correlate or deduplicate work.",
    )
    source: str = pydantic.Field(description="Where the request or result came from.")
    version: int = pydantic.Field(description="Review-state version after the action.")
    target: review_records.ReviewTarget = pydantic.Field(
        description=(
            "The immutable trees and path coverage of the panel that last reported the finding."
        ),
    )
    action: str = pydantic.Field(description="Fix delivery action: live-steer or resume.")


class ReviewFixSubmitted(Event):
    """A finding's fix request reached an execution."""

    TYPE: ClassVar[str] = "review.fix.submitted"
    finding_id: str = pydantic.Field(description="Finding identifier.")
    request_id: str = pydantic.Field(
        description="Request identifier used to correlate or deduplicate work.",
    )
    source: str = pydantic.Field(description="Where the request or result came from.")
    version: int = pydantic.Field(description="Review-state version after the action.")
    execution_id: str = pydantic.Field(description="Execution identifier.")


class ReviewPanel(Event, review_records.ReviewPanel):
    """A review panel completed and recorded its evidence and blocking decision."""

    TYPE: ClassVar[str] = "review.panel"


class ReviewRejectionCapReached(Event):
    """The review gate reached its rejection limit."""

    TYPE: ClassVar[str] = "review.rejection_cap_reached"
    turn: int = pydantic.Field(description="The execution's turn number.")
    rejections: int = pydantic.Field(description="Number of review rejections.")


class ReviewReused(Event):
    """A complete panel over the same trees, paths, reviewers and rule stood in for a new one."""

    TYPE: ClassVar[str] = "review.reused"
    panel_id: str = pydantic.Field(description="Review panel identifier.")
    execution_id: str = pydantic.Field(description="Execution identifier.")
    turn: int = pydantic.Field(description="The execution's turn number.")
    trigger: str = pydantic.Field(description="The action that triggered the gate or panel.")
    reused_panel_id: str = pydantic.Field(description="The complete panel whose verdict stood in.")
    target: review_records.ReviewTarget = pydantic.Field(
        description="The immutable review target both panels share.",
    )
    findings: int = pydantic.Field(description="How many findings the reused panel recorded.")


class ReviewSkipped(Event):
    """A review panel could not run."""

    TYPE: ClassVar[str] = "review.skipped"
    panel_id: str = pydantic.Field(description="Review panel identifier.")
    execution_id: str = pydantic.Field(description="Execution identifier.")
    turn: int | None = pydantic.Field(default=None, description="The execution's turn number.")
    trigger: str | None = pydantic.Field(
        default=None,
        description="The action that triggered the gate or panel.",
    )
    reason: str = pydantic.Field(description="The reason for the outcome.")
    error: str | None = pydantic.Field(default=None, description="The failure diagnostic.")
    remaining: float | None = pydantic.Field(default=None, description="Remaining budget fraction.")


class ReviewStart(Event):
    """A review panel began over an immutable target."""

    TYPE: ClassVar[str] = "review.start"
    panel_id: str = pydantic.Field(description="Review panel identifier.")
    execution_id: str = pydantic.Field(description="Execution identifier.")
    turn: int = pydantic.Field(description="The execution's turn number.")
    trigger: str = pydantic.Field(description="The action that triggered the gate or panel.")
    target: review_records.ReviewTarget = pydantic.Field(
        description="The immutable trees and path coverage the panel reviews.",
    )
    rule_sources: tuple[review_records.RuleSource, ...] = pydantic.Field(
        description="Base-tree rule files supplied to the panel.",
    )
    rules_complete: bool = pydantic.Field(description="Whether every required rule was supplied.")
    rules_reason: str | None = pydantic.Field(
        default=None,
        description="Why rule collection was incomplete; null when complete.",
    )
    reviewers: tuple[review_records.ReviewerAssignment, ...] = pydantic.Field(
        description="The resolved reviewer configurations."
    )


class ReviewVerdict(Event):
    """A reviewer reported grounded findings or abstained with an error."""

    TYPE: ClassVar[str] = "review.verdict"
    panel_id: str = pydantic.Field(description="Review panel identifier.")
    execution_id: str = pydantic.Field(description="Execution identifier.")
    turn: int | None = pydantic.Field(default=None, description="The execution's turn number.")
    trigger: str | None = pydantic.Field(
        default=None,
        description="The action that triggered the gate or panel.",
    )
    reviewer_index: int = pydantic.Field(description="Zero-based reviewer index.")
    focus: str = pydantic.Field(description="The requested summary or review focus.")
    model_route: str = pydantic.Field(description="The reviewer's configured model route.")
    findings: tuple[review_records.Finding, ...] = pydantic.Field(
        description="Grounded findings or panel observations."
    )
    summary: str = pydantic.Field(description="The result or outcome in words.")
    error: str | None = pydantic.Field(default=None, description="The failure diagnostic.")
    session_id: str = pydantic.Field(
        default="", description="The reviewer's session, when assigned."
    )


class SessionResume(Event):
    """Emitted at the start of every resumed execution."""

    TYPE: ClassVar[str] = "session.resume"
    worker_pid: int | None = pydantic.Field(
        default=None, description="Pid that reported the resume."
    )
    session_id: str = pydantic.Field(description="Session identifier.")
    user_task: str = pydantic.Field(description="The displayed task text.")
    steer: str = pydantic.Field(description="The instruction supplied when resuming.")
    mode: str = pydantic.Field(description="The execution mode.")
    turn: int = pydantic.Field(description="The execution's turn number.")
    messages: int = pydantic.Field(description="Number of conversation messages.")
    execution_id: str = pydantic.Field(description="Execution identifier.")


class SessionResumeInterrupted(Event):
    """Resume found tool calls that never returned and will not be rerun."""

    TYPE: ClassVar[str] = "session.resume.interrupted"
    turn: int = pydantic.Field(description="The execution's turn number.")
    tools: tuple[str, ...] = pydantic.Field(
        description="Interrupted tool calls that will not be rerun.",
    )


class SessionStart(Event):
    """Emitted when the session is created, and at each later question of an `ask` REPL."""

    TYPE: ClassVar[str] = "session.start"
    worker_pid: int | None = pydantic.Field(
        default=None, description="Pid that reported the start."
    )
    task_source: str = pydantic.Field(default="", description="Who supplied the task, when known.")
    session_id: str | None = pydantic.Field(default=None, description="Session identifier.")
    user_task: str = pydantic.Field(description="The displayed task text.")
    mode: str = pydantic.Field(description="The execution mode.")
    execution_id: str = pydantic.Field(description="Execution identifier.")
    images: tuple[operator_input.ImageRef, ...] = pydantic.Field(
        default=(), description="The images the operator sent with the task."
    )
    message_id: str | None = pydantic.Field(
        default=None, description="The id the front-end that took the task gave it, if any."
    )


class SettingObservation(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Keep one non-default setting as evidence, never as config."""

    key: str = pydantic.Field(description="The dotted config key.")
    value: str | float | int | bool | None = pydantic.Field(
        description="The value as `agent6 config show` prints it; *** where that masks it."
    )
    source: str = pydantic.Field(description="The winning layer, preset, flag or runtime policy.")
    file: str | None = pydantic.Field(default=None, description="The defining config file, if any.")


class ExecutionSettings(Event):
    """Record the non-default settings of one execution."""

    TYPE: ClassVar[str] = "execution.settings"
    execution_id: str = pydantic.Field(description="The execution whose settings were observed.")
    settings: tuple[SettingObservation, ...] = pydantic.Field(description="The observed settings.")


class ChildVerification(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Identify the child's full gate pass covering the parent's final tree."""

    session_id: str = pydantic.Field(min_length=1, description="The child that ran the gate.")
    verify_id: str = pydantic.Field(
        min_length=1, description="The attempt id in the child's journal."
    )
    tree: str = pydantic.Field(min_length=1, description="The git tree the child verified.")
    command: tuple[str, ...] = pydantic.Field(
        min_length=1, description="The full verify command that passed."
    )

    @property
    def label(self) -> str:
        """Name the session that ran the gate."""
        return f"verified by child {self.session_id}"

    @classmethod
    def from_stop(cls, event: dict[str, Any]) -> ChildVerification | None:
        """Read a child proof only for the passed tree it names.

        Args:
            event: A session.stop row.

        Returns:
            Its proof, or None when absent or damaged.
        """
        if event.get("verification") != "passed" or not event.get("child_verification"):
            return None
        try:
            proof = cls.model_validate(event["child_verification"])
        except pydantic.ValidationError:
            return None
        return proof if proof.tree == event.get("tree") else None


class SessionStop(Event):
    """The execution stopped, with its reason; the session stays resumable."""

    TYPE: ClassVar[str] = "session.stop"
    execution_id: str = pydantic.Field(description="Execution identifier; empty when unknown.")
    reason: str = pydantic.Field(description="The reason for the outcome.")
    stopped_by: child_records.StoppedBy = pydantic.Field(
        default="",
        description="What stopped a child: its parent, its deadline, the run's budget or the"
        " end of the execution that started it.",
    )
    turns: int = pydantic.Field(
        description="Number of execution turns, or turns spent on one task.",
    )
    summary: str | None = pydantic.Field(
        default=None,
        description="The result or outcome in words.",
    )
    verification: str | None = pydantic.Field(
        default=None,
        description="Final verification state: passed, failed, unverified or not_applicable.",
    )
    scoped: bool | None = pydantic.Field(
        default=None,
        description="Whether verification ran only the selected nearby tests.",
    )
    final_verify_id: str | None = pydantic.Field(
        default=None,
        description="The session's final verification attempt identifier.",
    )
    child_verification: ChildVerification | None = pydantic.Field(
        default=None,
        description="The child's full gate pass covering this tree, when used instead.",
    )
    index_tree: str | None = pydantic.Field(
        default=None, description="The staged tree at a model-controlled stop, when available."
    )
    tree: str | None = pydantic.Field(
        default=None,
        description="The final working-tree content identifier.",
    )
    tool: str | None = pydantic.Field(default=None, description="The repeated tool's name.")
    streak: int | None = pydantic.Field(
        default=None,
        description="Number of consecutive matching turns or calls.",
    )


class SessionStranded(Event):
    """A finished run left edits uncommitted and made no commit."""

    TYPE: ClassVar[str] = "session.stranded"


class SessionUndone(Event):
    """Undo forked the run before its last operator message."""

    TYPE: ClassVar[str] = "session.undone"
    new_session_id: str = pydantic.Field(description="Identifier of the undo fork.")
    undone_text: str = pydantic.Field(description="The operator message taken back.")


class ToolCall(Event):
    """A tool was dispatched, including calls that a guard rejects."""

    TYPE: ClassVar[str] = "tool.call"
    name: str = pydantic.Field(description="Tool or skill name.")
    args_preview: dict[str, Any] = pydantic.Field(
        description="The arguments with long values clipped, or a skill's argument text.",
    )
    call_id: int | None = pydantic.Field(
        default=None,
        description=(
            "The tool call correlated with this event; null in a journal written before ids."
        ),
    )
    execution_id: str | None = pydantic.Field(
        default=None,
        description="The dispatching execution; null in a journal written before ids.",
    )
    model_call_id: str | None = pydantic.Field(
        default=None,
        description="The model call whose response made the call; null for a harness-run tool.",
    )
    panel_id: str | None = pydantic.Field(default=None, description="Review panel identifier.")
    reviewer_index: int | None = pydantic.Field(
        default=None,
        description="The reviewer's roster position; null outside a reviewer.",
    )
    provider_tool_call_id: str | None = pydantic.Field(
        default=None,
        description="The provider's tool-use id for the block; null for a harness-run tool.",
    )
    turn: int | None = pydantic.Field(
        default=None,
        description="The execution's turn number; null for a harness-run tool.",
    )


class ToolResult(Event):
    """A dispatched tool returned its result or refusal."""

    TYPE: ClassVar[str] = "tool.result"
    name: str = pydantic.Field(description="Tool or skill name.")
    ok: bool = pydantic.Field(
        description="Whether the handler returned a result; a command's failure is its exit_code.",
    )
    summary: str = pydantic.Field(description="The result or outcome in words.")
    call_id: int | None = pydantic.Field(
        default=None,
        description=(
            "The tool call correlated with this event; null in a journal written before ids."
        ),
    )
    execution_id: str | None = pydantic.Field(
        default=None,
        description="The dispatching execution; null in a journal written before ids.",
    )
    model_call_id: str | None = pydantic.Field(
        default=None,
        description="The model call whose response made the call; null for a harness-run tool.",
    )
    panel_id: str | None = pydantic.Field(default=None, description="Review panel identifier.")
    reviewer_index: int | None = pydantic.Field(
        default=None,
        description="The reviewer's roster position; null outside a reviewer.",
    )
    provider_tool_call_id: str | None = pydantic.Field(
        default=None,
        description="The provider's tool-use id for the block; null for a harness-run tool.",
    )
    turn: int | None = pydantic.Field(
        default=None,
        description="The execution's turn number; null for a harness-run tool.",
    )
    exit_code: int | None = pydantic.Field(
        default=None,
        description="A command's exit code; null while it runs in the background or when unknown.",
    )
    duration_s: float | None = pydantic.Field(
        default=None,
        description="A command's wall-clock seconds until the result.",
    )
    timed_out: bool | None = pydantic.Field(
        default=None,
        description="Whether the runner ended the command at its deadline.",
    )
    exec_failed: bool | None = pydantic.Field(
        default=None,
        description="Whether the command could not be started.",
    )
    background_id: str | None = pydantic.Field(
        default=None,
        description="The background job the command continues as, when handed back.",
    )
    paths: tuple[str, ...] | None = pydantic.Field(
        default=None,
        description="Affected repository-relative paths.",
    )
    changes: Sequence[Any] | None = pydantic.Field(
        default=None,
        description=(
            "Each file an edit or patch wrote: its `path` (workspace-relative, or absolute "
            "outside the workspace), and `before` and `after` as references to the `objects/` "
            "values holding its text. `before` is null for a created file and `after` for a "
            "deleted one. Absent when the texts exceed 64 KiB together, and in a journal "
            "written before the field."
        ),
    )
    stdout_tail: str | None = pydantic.Field(
        default=None,
        description="Capped standard-output tail.",
    )
    stderr_tail: str | None = pydantic.Field(
        default=None,
        description="Capped standard-error tail.",
    )
    stdout_truncated: bool | None = pydantic.Field(
        default=None,
        description="Whether stdout_tail is a cut of the output; null when its end is unknown.",
    )
    stderr_truncated: bool | None = pydantic.Field(
        default=None,
        description="Whether stderr_tail is a cut of the output; null when its end is unknown.",
    )
    stopped_by_operator: bool | None = pydantic.Field(
        default=None,
        description="Whether an immediate operator stop ended the command.",
    )
    network: tuple[str, ...] | None = pydantic.Field(
        default=None,
        description=(
            "The connections the run's proxy refused since the previous command result, one "
            "line each as the model reads it; absent when none."
        ),
    )
    attachment: AttachmentMetadata | None = pydantic.Field(
        default=None,
        description="Attachment metadata without its binary content.",
    )
    head_tail: str | None = pydantic.Field(
        default=None,
        description="A read preview or attachment summary.",
    )
    lines_total: int | None = pydantic.Field(
        default=None,
        description="Total lines in the file read.",
    )


class VerifyBaseline(Event):
    """The baseline verification attempt finished."""

    TYPE: ClassVar[str] = "verify.baseline"
    ok: bool = pydantic.Field(description="Whether the operation succeeded.")
    turn: int = pydantic.Field(description="The execution's turn number.")
    verify_id: str | None = pydantic.Field(
        default=None,
        description="Verification attempt identifier.",
    )


class VerifyEnd(Event):
    """A verification attempt finished with evidence about the observed tree."""

    TYPE: ClassVar[str] = "verify.end"
    verify_id: str | None = pydantic.Field(
        default=None,
        description="Verification attempt identifier.",
    )
    execution_id: str | None = pydantic.Field(default=None, description="Execution identifier.")
    target_id: str | None = pydantic.Field(
        default=None,
        description="Recorded execution-target reference.",
    )
    command: tuple[str, ...] = pydantic.Field(description="Command argv.")
    tree_before: str | None = pydantic.Field(
        default=None,
        description="Content identifier observed before verification.",
    )
    tree_after: str | None = pydantic.Field(
        default=None,
        description="Content identifier observed after verification.",
    )
    scoped: bool = pydantic.Field(
        description="Whether verification ran only the selected nearby tests.",
    )
    selected_paths: tuple[str, ...] = pydantic.Field(
        description="Paths selected for scoped verification.",
    )
    outcome: str = pydantic.Field(description="The operation's outcome.")
    exit_code: int | None = pydantic.Field(
        default=None,
        description="Command exit code; null if no exit was observed.",
    )
    duration_s: float = pydantic.Field(description="Command duration in seconds.")
    timeout_s: float = pydantic.Field(description="Verification wall-clock limit in seconds.")
    stdout_tail: str = pydantic.Field(description="Capped standard-output tail.")
    stderr_tail: str = pydantic.Field(description="Capped standard-error tail.")
    stdout_truncated: bool | None = pydantic.Field(
        default=None,
        description="Whether standard-output capture was truncated; null when unknown.",
    )
    stderr_truncated: bool | None = pydantic.Field(
        default=None,
        description="Whether standard-error capture was truncated; null when unknown.",
    )
    baseline: bool = pydantic.Field(description="Whether the attempt measured the baseline tree.")
    reason: str = pydantic.Field(description="The reason for the outcome.")


class VerifyInferred(Event):
    """The verify command was inferred, restored, adopted or disabled."""

    TYPE: ClassVar[str] = "verify.inferred"
    command: tuple[str, ...] = pydantic.Field(
        description="Resolved verify argv; empty when no command is adopted.",
    )
    source: str = pydantic.Field(description="Where the request or result came from.")
    adopted_at: int | None = pydantic.Field(
        default=None,
        description="Turn where the gate was adopted, restored or dropped.",
    )


class VerifyRequested(Event):
    """The harness requested verification."""

    TYPE: ClassVar[str] = "verify.requested"
    reason: str = pydantic.Field(description="Why the harness requested verification.")
    turn: int = pydantic.Field(description="The execution's turn number.")


class VerifyScoped(Event):
    """Verification was narrowed to tests near the changed files."""

    TYPE: ClassVar[str] = "verify.scoped"
    paths: tuple[str, ...] = pydantic.Field(description="Affected repository-relative paths.")
    turn: int = pydantic.Field(description="The execution's turn number.")


class VerifyStart(Event):
    """A verification attempt started."""

    TYPE: ClassVar[str] = "verify.start"
    approval_required: bool | None = pydantic.Field(
        default=None,
        description="Whether the attempt needs approval.",
    )
    call_id: int | None = pydantic.Field(
        default=None,
        description="The model tool call, absent for a harness gate.",
    )
    verify_id: str | None = pydantic.Field(
        default=None,
        description="Verification attempt identifier.",
    )
    execution_id: str | None = pydantic.Field(default=None, description="Execution identifier.")
    target_id: str | None = pydantic.Field(
        default=None,
        description="Recorded execution-target reference.",
    )
    tree_before: str | None = pydantic.Field(
        default=None,
        description="Content identifier observed before verification.",
    )
    command: tuple[str, ...] = pydantic.Field(description="Command argv.")
    scoped: bool = pydantic.Field(
        description="Whether verification ran only the selected nearby tests.",
    )
    selected_paths: tuple[str, ...] = pydantic.Field(
        description="Paths selected for scoped verification.",
    )
    timeout_s: float = pydantic.Field(description="Verification wall-clock limit in seconds.")


class VerifySwapped(Event):
    """Resume replaced the saved verify command."""

    TYPE: ClassVar[str] = "verify.swapped"
    was: tuple[str, ...] = pydantic.Field(description="Saved verification argv.")
    now: tuple[str, ...] = pydantic.Field(description="Replacement verification argv.")


class VerifyTestOnlyGreen(Event):
    """Verification passed after changes confined to tests."""

    TYPE: ClassVar[str] = "verify.test_only_green"
    turn: int = pydantic.Field(description="The execution's turn number.")
    paths: tuple[str, ...] = pydantic.Field(description="Affected repository-relative paths.")


class WorktreeSetup(Event):
    """The worktree's setup command finished."""

    TYPE: ClassVar[str] = "worktree.setup"
    execution_id: str | None = pydantic.Field(default=None, description="Execution identifier.")
    target_id: str | None = pydantic.Field(
        default=None,
        description="Recorded execution-target reference.",
    )
    command: tuple[str, ...] = pydantic.Field(description="Command argv.")
    exit_code: int | None = pydantic.Field(
        default=None,
        description="Command exit code; null if no exit was observed.",
    )
    duration_s: float = pydantic.Field(description="Command duration in seconds.")
    exec_failed: bool = pydantic.Field(
        description="Whether the setup command could not be executed.",
    )
    stdout_tail: str = pydantic.Field(description="Capped standard-output tail.")
    stderr_tail: str = pydantic.Field(description="Capped standard-error tail.")
