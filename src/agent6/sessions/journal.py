# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The journal's vocabulary: one frozen record per event type.

A writer constructs a record and hands it to `EventSink.emit`, which stamps the envelope
(`ts`, `type`, `event_id`); a field left unset is left out of the row. The formats page lists
every record here. A sequence field serializes as a JSON list.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar, Literal

import pydantic

from agent6 import child_records, credit_usage, kinds, operator_input, review_records
from agent6.graph import models


class Event(pydantic.BaseModel):
    """One journal event; `TYPE` is the row's `type`."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")
    TYPE: ClassVar[str] = ""


class AccountWindow(pydantic.BaseModel):
    """One rate-limit window of a subscription account."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    name: str = pydantic.Field(
        description="The backend's label: primary, secondary, or a per-model family."
    )
    used_percent: float = pydantic.Field(description="Percent of the included allowance used.")
    window_minutes: int = pydantic.Field(
        description="The window's length; 0 when the backend gave none."
    )
    resets_at: float = pydantic.Field(description="When the window resets, as epoch seconds.")


class AccountReading(pydantic.BaseModel):
    """The latest reading of a subscription account: an observation of the account, not the run."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    provider: str = pydantic.Field(description="The provider entry whose account was read.")
    used_percent: float = pydantic.Field(description="The binding window's used percent.")
    resets_at: float = pydantic.Field(
        description="When the binding window resets, as epoch seconds; 0 when unknown."
    )
    windows: Sequence[AccountWindow] = pydantic.Field(
        description="Every window the backend reported, the primary first."
    )
    credits_has: bool = pydantic.Field(description="Whether the account holds purchased credits.")
    credits_unlimited: bool = pydantic.Field(description="Whether the credits are unlimited.")
    credits_balance: str = pydantic.Field(
        description="The credit balance as the backend sent it; empty when none."
    )
    observed_ns: int = pydantic.Field(
        default=0,
        description=(
            "When agent6 received the reading, in Unix nanoseconds;"
            " 0 in a journal written before the reading carried its time."
        ),
    )


class AgentsMdLoaded(Event):
    """A path tool's touch gave the run an AGENTS.md from below its start folder."""

    TYPE: ClassVar[str] = "agents_md.loaded"
    path: str = pydantic.Field(description="The AGENTS.md, relative to the git root.")
    size_bytes: int = pydantic.Field(description="Its size in bytes of UTF-8.")
    whole: bool = pydantic.Field(
        description=(
            "Whether its text rode the tool result; false when it did not fit under the"
            " tool-result cap and only its path and size did."
        )
    )


class ApprovalAnswer(Event):
    """The operator answered an approval request."""

    TYPE: ClassVar[str] = "approval.answer"
    id: str = pydantic.Field(description="Approval prompt identifier.")
    approved: bool = pydantic.Field(description="Whether the request was approved.")
    standing: bool = pydantic.Field(
        default=False,
        description=(
            'Whether the answer covers the scope\'s later calls ("allow all", "deny all"),'
            ' or every unlisted host\'s ("deny unlisted").'
        ),
    )
    source: str = pydantic.Field(description="Where the request or result came from.")
    call_id: int | None = pydantic.Field(
        default=None,
        description="The tool call the answer gates; null for a verify the harness runs.",
    )


class ApprovalPrompt(Event):
    """A command is waiting for the operator's approval."""

    TYPE: ClassVar[str] = "approval.prompt"
    id: str = pydantic.Field(description="Approval prompt identifier.")
    prompt: str = pydantic.Field(description="The words presented to the operator.")
    answers: tuple[str, ...] = pydantic.Field(
        description=(
            "The answers offered, in order: yes, session, no, session-deny or, on a host's"
            " ask, deny-unlisted; any other answer denies."
        ),
    )
    scope: str | None = pydantic.Field(
        default=None,
        description=(
            "What a standing answer covers: command, mcp.<server>, host.<name>, or host for a"
            " literal address, which only deny-unlisted covers; null for none."
        ),
    )
    call_id: int | None = pydantic.Field(
        default=None,
        description="The tool call correlated with this event.",
    )


class BtwAnswered(Event):
    """A side question received an answer."""

    TYPE: ClassVar[str] = "btw.answered"
    btw_id: str = pydantic.Field(description="Side-question identifier.")
    block: str = pydantic.Field(description="The rendered question and answer block.")


class BtwOpened(Event):
    """The operator opened a side question."""

    TYPE: ClassVar[str] = "btw.opened"
    btw_id: str = pydantic.Field(description="Side-question identifier.")
    question: str = pydantic.Field(description="The question presented to the operator.")


class BudgetTurn(Event):
    """A turn's usage heartbeat before its model call."""

    TYPE: ClassVar[str] = "budget.turn"
    turn: int = pydantic.Field(description="The execution's turn number.")
    input_tokens: int = pydantic.Field(description="Input tokens consumed so far.")
    output_tokens: int = pydantic.Field(description="Output token count.")
    cache_read_tokens: int = pydantic.Field(description="Cached input tokens consumed so far.")
    cost_usd: float = pydantic.Field(description="USD cap reading before this turn's call.")


class BudgetUpdate(Event):
    """The tracker's accounting, caps and account reading since the session's start or resume."""

    TYPE: ClassVar[str] = "budget.update"
    settled_children: tuple[str, ...] = pydantic.Field(
        default=(), description="Child session IDs included in this tracker's cumulative spend."
    )
    usd_own_calls: float | None = pydantic.Field(
        default=None,
        description="Cost of this tracker's priced calls, excluding children and credits.",
    )
    usd_observed_credits: float = pydantic.Field(
        default=0.0,
        description="Credit declines charged to this cap, counted by account and parent execution.",
    )
    credit_readings: tuple[credit_usage.Reading, ...] = pydantic.Field(
        default=(),
        description="Balances observed in the subtree. A retried append can repeat a reading.",
    )
    credit_origins: credit_usage.Origins = pydantic.Field(
        default_factory=dict,
        description=(
            "For each account, zero-based `credit_readings` indexes map recovered readings to "
            "their execution numbers (start is 1). Unmarked readings belong to this row's "
            "execution. A single number identifies the series used for the whole account."
        ),
    )
    usd_total: float = pydantic.Field(
        description="USD cap reading: own calls, settled children and observed credit declines.",
    )
    input_total: int | None = pydantic.Field(
        default=None, description="This tracker's own fresh input tokens."
    )
    output_total: int | None = pydantic.Field(
        default=None, description="This tracker's own output tokens."
    )
    input_settled_children: int | None = pydantic.Field(
        default=None, description="Fresh input tokens charged through child settlement."
    )
    output_settled_children: int | None = pydantic.Field(
        default=None, description="Output tokens charged through child settlement."
    )
    cache_read_total: int | None = pydantic.Field(
        default=None,
        description="Cumulative cached input tokens.",
    )
    cache_write_total: int | None = pydantic.Field(
        default=None,
        description="Cumulative cache-write tokens.",
    )
    usd_partial: bool | None = pydantic.Field(
        default=None,
        description="Whether unpriced usage makes spend a lower bound.",
    )
    usd_cap: float | None = pydantic.Field(
        default=None,
        description="Spend cap in USD; -1 means unlimited.",
    )
    usd_running_children: float = pydantic.Field(
        default=0.0,
        description=(
            "Running children's USD excluding observed credit declines. Inside the cap, "
            "but outside `usd_total` until settlement."
        ),
    )
    usd_settled_children: float = pydantic.Field(
        default=0.0,
        description="Settled children's USD outside the credit series; inside `usd_total`.",
    )
    tokens_unmetered: int | None = pydantic.Field(
        default=None,
        description="Tokens with no known price.",
    )
    tokens_running_children: int = pydantic.Field(
        default=0,
        description="Unpriced tokens of the children still running; outside `tokens_unmetered`.",
    )
    tokens_fallback_cap: int | None = pydantic.Field(
        default=None,
        description="Token cap used for unpriced usage.",
    )
    plan_observed_points: float | None = pydantic.Field(
        default=None,
        description=(
            "The largest observed plan movement in points across providers and windows; "
            "account-wide, so includes other consumers."
        ),
    )
    plan_cap: float | None = pydantic.Field(default=None, description="Subscription points cap.")
    account: AccountReading | None = pydantic.Field(
        default=None,
        description="The latest subscription account reading; null before a plan call runs.",
    )
    web_searches: int = pydantic.Field(
        default=0,
        description="Hosted web searches the provider billed on this tracker's own calls.",
    )

    @property
    def credits(self) -> credit_usage.Batch:
        """The balance observations with their journal-local origins."""
        return credit_usage.Batch(self.credit_readings, self.credit_origins)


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


class CompactCleared(Event):
    """The conversation restarted without a summary."""

    TYPE: ClassVar[str] = "compact.cleared"
    reason: Literal["operator", "task"] = pydantic.Field(description="What triggered the clear.")
    task_id: str = pydantic.Field(description="The triggering task, empty for an operator clear.")
    dropped_messages: int = pydantic.Field(description="Number of messages replaced.")
    dropped_chars: int = pydantic.Field(description="Characters in the replaced messages.")
    kept_messages: int = pydantic.Field(description="Number of messages replayed after the notice.")


class CompactDeduped(Event):
    """Repeated tool results were removed from context."""

    TYPE: ClassVar[str] = "compact.deduped"
    count: int = pydantic.Field(description="Number of affected entries or notices.")
    calls: tuple[str, ...] = pydantic.Field(description="The affected tool call identities.")


class CompactDropped(Event):
    """Tool results were elided from context."""

    TYPE: ClassVar[str] = "compact.dropped"
    count: int = pydantic.Field(description="Number of affected entries or notices.")
    calls: tuple[str, ...] = pydantic.Field(description="The affected tool call identities.")


class CompactGistCall(Event):
    """The model was asked to summarize files for context."""

    TYPE: ClassVar[str] = "compact.gist.call"
    files: int = pydantic.Field(description="Number of files to summarize.")


class CompactGistDone(Event):
    """File summaries were created or demoted during compaction."""

    TYPE: ClassVar[str] = "compact.gist.done"
    gisted: int = pydantic.Field(description="Number of file summaries created.")
    demoted: int = pydantic.Field(
        description="Number of summaries replaced by smaller placeholders.",
    )
    paths: tuple[str, ...] = pydantic.Field(description="Affected repository-relative paths.")
    demoted_paths: tuple[str, ...] = pydantic.Field(
        description="Paths whose summaries were demoted."
    )


class CompactGistFailed(Event):
    """The file-summary call failed."""

    TYPE: ClassVar[str] = "compact.gist.failed"
    error: str = pydantic.Field(description="The failure diagnostic.")


class CompactRefused(Event):
    """The harness refused a requested restart."""

    TYPE: ClassVar[str] = "compact.refused"
    reason: str = pydantic.Field(description="The reason for the outcome.")


class CompactRequested(Event):
    """The operator requested a context restart."""

    TYPE: ClassVar[str] = "compact.requested"
    focus: str = pydantic.Field(description="The requested summary or review focus.")


class CompactRestored(Event):
    """A resumed context restored its elision and summary counts."""

    TYPE: ClassVar[str] = "compact.restored"
    elided: int = pydantic.Field(description="Number of restored elision markers.")
    gists: int = pydantic.Field(description="Number of restored file summaries.")


class CompactSummarizeCall(Event):
    """The model was asked to summarize the conversation."""

    TYPE: ClassVar[str] = "compact.summarize.call"
    writer: Literal["worker", "helper", "endpoint"] = pydantic.Field(
        default="helper", description="The summary writer."
    )
    fallback_reason: str = pydantic.Field(
        default="", description="Why the helper wrote the summary instead."
    )
    model_call_id: str = pydantic.Field(default="", description="The summary attempt identity.")
    messages: int = pydantic.Field(description="Number of conversation messages.")


SummaryReason = Literal["size", "requested", "idle", "cold_start", "too_long"]


class CompactSummarizeDone(Event):
    """A summary replaced the conversation history."""

    TYPE: ClassVar[str] = "compact.summarize.done"
    reason: SummaryReason | Literal[""] = pydantic.Field(
        default="", description="What triggered the restart, empty when not recorded."
    )
    gap_s: float | None = pydantic.Field(
        default=None, description="Seconds from the worker request start to the idle summary call."
    )
    writer: Literal["worker", "helper", "endpoint"] = pydantic.Field(
        default="helper", description="The summary writer."
    )
    fallback_reason: str = pydantic.Field(
        default="", description="Why the helper wrote the summary instead."
    )
    summary_chars: int = pydantic.Field(description="Length of the summary in characters.")
    summary: str = pydantic.Field(description="The result or outcome in words.")
    kept_messages: int = pydantic.Field(
        description="Number of recent messages kept after the summary.",
    )


ColdStartAction = kinds.ColdStart | Literal["endpoint", "summary_failed"]


class CompactColdStart(Event):
    """The history decision before a cold resume's first worker call."""

    TYPE: ClassVar[str] = "compact.cold_start"
    reason: Literal["route_changed", "idle"] = pydantic.Field(description="The rule that fired.")
    previous_route: str = pydantic.Field(
        description="Last ordinary request's provider/model, or empty if unknown."
    )
    route: str = pydantic.Field(description="The resumed provider/model.")
    gap_s: float | None = pydantic.Field(description="Seconds since that request, null if unknown.")
    idle_compact_s: float = pydantic.Field(description="The resumed provider's idle limit, or -1.")
    mode: kinds.ColdStart = pydantic.Field(description="The configured cold-start mode.")
    action: ColdStartAction = pydantic.Field(description="What happened to the history.")
    chars_not_sent: int = pydantic.Field(
        description="Net conversation characters removed by the cold-start step, or zero."
    )
    message: str = pydantic.Field(description="The start line shown to the operator.")


class CompactIdleCacheCold(Event):
    """The worker read less than half its idle summary input from cache."""

    TYPE: ClassVar[str] = "compact.idle.cache_cold"
    setting: str = pydantic.Field(description="The provider's idle limit key.")
    idle_compact_s: float = pydantic.Field(description="The configured limit in seconds.")
    gap_s: float = pydantic.Field(description="Seconds since the worker request began.")
    uncached_tokens: int = pydantic.Field(description="Fresh plus cache-write input tokens.")
    cached_tokens: int = pydantic.Field(description="Input tokens read from the cache.")
    message: str = pydantic.Field(description="The notice printed in the log and receipt.")


class CompactSummarizeFailed(Event):
    """The conversation-summary call failed."""

    TYPE: ClassVar[str] = "compact.summarize.failed"
    writer: Literal["worker", "helper", "endpoint"] = pydantic.Field(
        default="helper", description="The summary writer."
    )
    error: str = pydantic.Field(description="The failure diagnostic.")


class CompactTooLong(Event):
    """The provider refused the length of the worker's request."""

    TYPE: ClassVar[str] = "compact.too_long"
    error: str = pydantic.Field(description="The provider's diagnostic.")
    compacted: bool = pydantic.Field(description="The provider refused the shortened request.")


class CompactThinkingDropped(Event):
    """Reasoning text was removed from context."""

    TYPE: ClassVar[str] = "compact.thinking_dropped"
    messages: int = pydantic.Field(description="Number of conversation messages.")
    chars: int = pydantic.Field(description="Text length in characters.")


class DecisionRecorded(Event):
    """An operator ruling was recorded in decisions.md."""

    TYPE: ClassVar[str] = "decision.recorded"
    question: str = pydantic.Field(description="The question presented to the operator.")
    answer: str = pydantic.Field(description="The operator's answer.")


class DecisionUnrecorded(Event):
    """An operator ruling could not be recorded or was missing at finish."""

    TYPE: ClassVar[str] = "decision.unrecorded"
    error: str | None = pydantic.Field(default=None, description="The failure diagnostic.")
    missing: int | None = pydantic.Field(
        default=None,
        description="Number of operator rulings missing at finish.",
    )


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


class GraphNode(pydantic.BaseModel, frozen=True, extra="forbid"):
    """One task node, projected to the fields the live viewers render."""

    title: str = pydantic.Field(description="The task, one line.")
    rationale: str = pydantic.Field(default="", description="Why the task exists.")
    status: models.NodeStatus = pydantic.Field(description="The node's status.")
    parent_id: str | None = pydantic.Field(description="The parent's id; null for the root.")
    children: tuple[str, ...] = pydantic.Field(description="The child ids, in execution order.")
    created_by: str = pydantic.Field(default="", description="The actor that added it.")
    standing: bool = pydantic.Field(
        default=False, description="Whether it is the never-passing fallback node."
    )
    held_by: tuple[str, ...] = pydantic.Field(
        default=(), description="The ids of the children holding the task."
    )
    queued: tuple[str, ...] = pydantic.Field(
        default=(), description="The holders waiting for a place."
    )
    notes: str = pydantic.Field(default="", description="Appended prose.")
    awaiting_mark: bool = pydantic.Field(
        default=False, description="Whether a child returned and the task waits for its parent."
    )


class GraphUpdate(Event):
    """The task graph and its current focus."""

    TYPE: ClassVar[str] = "graph.update"
    nodes: dict[str, GraphNode] = pydantic.Field(description="Task nodes keyed by identifier.")
    cursor: str | None = pydantic.Field(
        default=None,
        description="Current task identifier; null when none is selected.",
    )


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


class ModelAttempt(Event):
    """One request attempt of a model call ended; the ending attempt's model.result follows."""

    TYPE: ClassVar[str] = "model.attempt"
    execution_id: str | None = pydantic.Field(
        default=None,
        description="The execution the call ran in; null for a call outside one.",
    )
    panel_id: str | None = pydantic.Field(default=None, description="Review panel identifier.")
    actor: str = pydantic.Field(
        description="The calling role, optionally followed by a colon and detail."
    )
    model: str = pydantic.Field(description="Model identifier.")
    requested_service_tier: str | None = pydantic.Field(
        default=None, description="Processing tier sent on the wire, when requested."
    )
    served_service_tier: str | None = pydantic.Field(
        default=None, description="Processing tier the endpoint reported."
    )
    served_model: str | None = pydantic.Field(
        default=None, description="Model that served this attempt, when reported."
    )
    provider: str = pydantic.Field(description="Configured provider name.")
    model_call_id: str = pydantic.Field(
        description="Identifier pairing the attempt with its model call.",
    )
    reviewer_index: int | None = pydantic.Field(
        default=None,
        description="Zero-based reviewer index.",
    )
    attempt: int = pydantic.Field(description="The attempt's number within the call, from 1.")
    request_id: str | None = pydantic.Field(
        default=None,
        description="The HTTP attempt's id, as provider.request and the transcript name it.",
    )
    ok: bool = pydantic.Field(description="Whether the attempt returned a response.")
    process_reply: bool = pydantic.Field(
        default=False, description="The process emitted text or reasoning before this failure."
    )
    input_tokens: int | None = pydantic.Field(
        default=None,
        description="Input tokens the attempt used.",
    )
    output_tokens: int | None = pydantic.Field(
        default=None,
        description="Output tokens the attempt used.",
    )
    cache_read_tokens: int | None = pydantic.Field(
        default=None,
        description="Cached input tokens the attempt used.",
    )
    cache_write_tokens: int | None = pydantic.Field(
        default=None,
        description="Cache-write tokens the attempt used.",
    )
    cost_usd: float | None = pydantic.Field(
        default=None,
        description="Provider-reported USD cost; zero means free, absent means unreported.",
    )
    stop_reason: str | None = pydantic.Field(
        default=None,
        description="The provider's response stop reason.",
    )
    error: str | None = pydantic.Field(default=None, description="The failure diagnostic.")


class ModelCall(Event):
    """An actor started a model call."""

    TYPE: ClassVar[str] = "model.call"
    execution_id: str | None = pydantic.Field(
        default=None,
        description="The execution the call ran in; null for a call outside one.",
    )
    panel_id: str | None = pydantic.Field(default=None, description="Review panel identifier.")
    actor: str = pydantic.Field(
        description="The calling role, optionally followed by a colon and detail."
    )
    model: str = pydantic.Field(description="Model identifier.")
    provider: str = pydantic.Field(description="Configured provider name.")
    model_call_id: str = pydantic.Field(
        description="Identifier pairing the model call with its result.",
    )
    reviewer_index: int | None = pydantic.Field(
        default=None,
        description="Zero-based reviewer index.",
    )


class ModelReasoningStarvation(Event):
    """Reasoning consumed a response without usable output."""

    TYPE: ClassVar[str] = "model.reasoning_starvation"
    turn: int = pydantic.Field(description="The execution's turn number.")
    reasoning_chars: int = pydantic.Field(description="Reasoning output length in characters.")
    output_tokens: int = pydantic.Field(description="Output token count.")
    stop_reason: str | None = pydantic.Field(
        default=None,
        description="The provider's response stop reason.",
    )


class ModelResult(Event):
    """A model call returned or failed, once per logical call, with its last attempt's usage."""

    TYPE: ClassVar[str] = "model.result"
    thinking_blocks_dropped: int = pydantic.Field(
        default=0, description="Thinking blocks the endpoint dropped."
    )
    tool_results_cleared: int = pydantic.Field(
        default=0, description="Tool results the endpoint cleared."
    )
    execution_id: str | None = pydantic.Field(
        default=None,
        description="The execution the call ran in; null for a call outside one.",
    )
    panel_id: str | None = pydantic.Field(default=None, description="Review panel identifier.")
    actor: str = pydantic.Field(
        description="The calling role, optionally followed by a colon and detail."
    )
    model: str = pydantic.Field(description="Model identifier.")
    requested_service_tier: str | None = pydantic.Field(
        default=None, description="Processing tier sent on the wire, when requested."
    )
    served_service_tier: str | None = pydantic.Field(
        default=None, description="Processing tier the endpoint reported."
    )
    served_model: str | None = pydantic.Field(
        default=None, description="Model that served this attempt, when reported."
    )
    provider: str = pydantic.Field(description="Configured provider name.")
    model_call_id: str = pydantic.Field(
        description="Identifier pairing the model call with its result.",
    )
    reviewer_index: int | None = pydantic.Field(
        default=None,
        description="Zero-based reviewer index.",
    )
    ok: bool = pydantic.Field(description="Whether the operation succeeded.")
    text: str | None = pydantic.Field(default=None, description="The event's text.")
    input_tokens: int | None = pydantic.Field(
        default=None,
        description="Input tokens used by this model call.",
    )
    output_tokens: int | None = pydantic.Field(
        default=None,
        description="Output tokens used by this model call.",
    )
    cache_read_tokens: int | None = pydantic.Field(
        default=None,
        description="Cached input tokens used by this model call.",
    )
    cache_write_tokens: int | None = pydantic.Field(
        default=None,
        description="Cache-write tokens used by this model call.",
    )
    cost_usd: float | None = pydantic.Field(
        default=None,
        description="Provider-reported USD cost; zero means free, absent means unreported.",
    )
    stop_reason: str | None = pydantic.Field(
        default=None,
        description="The provider's response stop reason.",
    )
    error: str | None = pydantic.Field(default=None, description="The failure diagnostic.")


class ModelTextDelta(Event):
    """A piece of assistant text streamed."""

    TYPE: ClassVar[str] = "model.text_delta"
    actor: str = pydantic.Field(
        description="The calling role, optionally followed by a colon and detail."
    )
    text: str = pydantic.Field(description="The event's text.")
    execution_id: str | None = pydantic.Field(
        default=None,
        description="The execution the call ran in; null for a call outside one.",
    )
    model_call_id: str | None = pydantic.Field(
        default=None,
        description="The model call streaming the piece; null in a journal written before ids.",
    )
    panel_id: str | None = pydantic.Field(default=None, description="Review panel identifier.")
    reviewer_index: int | None = pydantic.Field(
        default=None,
        description="The reviewer's roster position; null outside a reviewer.",
    )


class ModelThinkingDelta(Event):
    """A piece of assistant reasoning streamed."""

    TYPE: ClassVar[str] = "model.thinking_delta"
    actor: str = pydantic.Field(
        description="The calling role, optionally followed by a colon and detail."
    )
    text: str = pydantic.Field(description="The event's text.")
    execution_id: str | None = pydantic.Field(
        default=None,
        description="The execution the call ran in; null for a call outside one.",
    )
    model_call_id: str | None = pydantic.Field(
        default=None,
        description="The model call streaming the piece; null in a journal written before ids.",
    )
    panel_id: str | None = pydantic.Field(default=None, description="Review panel identifier.")
    reviewer_index: int | None = pydantic.Field(
        default=None,
        description="The reviewer's roster position; null outside a reviewer.",
    )


class ModelWebSearch(Event):
    """The provider's hosted web search ran inside a model call."""

    TYPE: ClassVar[str] = "model.web_search"
    execution_id: str | None = pydantic.Field(
        default=None,
        description="The execution the call ran in; null for a call outside one.",
    )
    panel_id: str | None = pydantic.Field(default=None, description="Review panel identifier.")
    actor: str = pydantic.Field(
        description="The calling role, optionally followed by a colon and detail."
    )
    model: str = pydantic.Field(description="Model identifier.")
    provider: str = pydantic.Field(description="Configured provider name.")
    model_call_id: str = pydantic.Field(
        description="The model call whose response holds the search.",
    )
    reviewer_index: int | None = pydantic.Field(
        default=None,
        description="Zero-based reviewer index.",
    )
    search_id: str = pydantic.Field(description="The provider's identifier for the search.")
    query: str = pydantic.Field(
        description="The query the model sent; empty when the response names none."
    )
    status: str = pydantic.Field(
        description=(
            "`completed`, or the provider's word for another outcome; empty when unreported."
        ),
    )
    urls: tuple[str, ...] = pydantic.Field(
        default=(),
        description=(
            "The result URLs on Messages; on Responses, the URLs the response cites after "
            "the search."
        ),
    )


class NudgeLoopGuard(Event):
    """Repeated identical tool calls triggered a warning."""

    TYPE: ClassVar[str] = "nudge.loop_guard"
    turn: int = pydantic.Field(description="The execution's turn number.")
    tool: str = pydantic.Field(description="The repeated tool's name.")
    streak: int = pydantic.Field(description="Number of consecutive matching turns or calls.")


class NudgeMetricPlateau(Event):
    """A metric plateau prompted another attempt."""

    TYPE: ClassVar[str] = "nudge.metric_plateau"
    turn: int = pydantic.Field(description="The execution's turn number.")
    nudges_used: int = pydantic.Field(description="Number of notices issued for this condition.")
    budget_remaining: float | None = pydantic.Field(
        default=None,
        description="Remaining budget fraction; null without a finite cap.",
    )


class NudgeNoProgress(Event):
    """Repeated turns without progress prompted a warning."""

    TYPE: ClassVar[str] = "nudge.no_progress"
    turn: int = pydantic.Field(description="The execution's turn number.")
    streak: int = pydantic.Field(description="Number of consecutive matching turns or calls.")
    level: int = pydantic.Field(description="The warning's escalation level.")


class NudgePlanFinish(Event):
    """The model was asked to finish its plan within the remaining budget."""

    TYPE: ClassVar[str] = "nudge.plan_finish"
    turn: int = pydantic.Field(description="The execution's turn number.")
    budget_remaining: float | None = pydantic.Field(
        default=None,
        description="Remaining budget fraction; null without a finite cap.",
    )


class NudgeQuestion(Event):
    """A silent finish ended on a question and was returned to the model."""

    TYPE: ClassVar[str] = "nudge.question"
    turn: int = pydantic.Field(description="The execution's turn number.")


class NudgeSilentNoWork(Event):
    """A silent finish without work was returned to the model."""

    TYPE: ClassVar[str] = "nudge.silent_no_work"
    turn: int = pydantic.Field(description="The execution's turn number.")
    nudges_used: int = pydantic.Field(description="Number of notices issued for this condition.")


class NudgeStagnation(Event):
    """Elapsed time without edits or verification prompted a warning."""

    TYPE: ClassVar[str] = "nudge.stagnation"
    turn: int = pydantic.Field(description="The execution's turn number.")
    elapsed_s: int = pydantic.Field(description="Elapsed seconds without edits or verification.")


class NudgeTaskStuck(Event):
    """Time on one task prompted a change of approach."""

    TYPE: ClassVar[str] = "nudge.task_stuck"
    task_id: str = pydantic.Field(description="Task identifier.")
    turns: int = pydantic.Field(
        description="Number of execution turns, or turns spent on one task.",
    )
    nudges_used: int = pydantic.Field(description="Number of notices issued for this condition.")


class NudgeToolError(Event):
    """Repeated tool errors prompted a warning."""

    TYPE: ClassVar[str] = "nudge.tool_error"
    turn: int = pydantic.Field(description="The execution's turn number.")
    streak: int = pydantic.Field(description="Number of consecutive matching turns or calls.")
    level: int = pydantic.Field(description="The warning's escalation level.")


class NudgeVerifyBroken(Event):
    """An unusable verify command prompted a correction request."""

    TYPE: ClassVar[str] = "nudge.verify_broken"
    turn: int = pydantic.Field(description="The execution's turn number.")


class NudgeVerifySettled(Event):
    """Repeated green verification without edits prompted a finish request."""

    TYPE: ClassVar[str] = "nudge.verify_settled"
    turn: int = pydantic.Field(description="The execution's turn number.")
    idle: int = pydantic.Field(description="Consecutive settled turns.")


class NudgeWentQuiet(Event):
    """A response without tool calls prompted the model to continue."""

    TYPE: ClassVar[str] = "nudge.went_quiet"
    turn: int = pydantic.Field(description="The execution's turn number.")
    nudges_used: int = pydantic.Field(description="Number of notices issued for this condition.")
    nudges_max: int = pydantic.Field(description="Maximum notices allowed for this condition.")
    output_tokens: int = pydantic.Field(description="Output token count.")


class OperatorPresence(Event):
    """The operator's observed attachment state changed."""

    TYPE: ClassVar[str] = "operator.presence"
    presence: str = pydantic.Field(description="The observed operator attachment and away state.")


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


class RankedCandidate(pydantic.BaseModel, frozen=True, extra="forbid"):
    """One candidate of a ranked parallel group."""

    session_id: str = pydantic.Field(description="The candidate's session id.")
    verify: str = pydantic.Field(description="The candidate's verification result, or `unknown`.")
    cost_usd: float = pydantic.Field(description="The candidate's spend in USD.")
    cost: str = pydantic.Field(
        default="", description="The listings' cost cell: dollars, plan points or both."
    )


class ParallelCompared(Event):
    """Parallel candidates were ranked."""

    TYPE: ClassVar[str] = "parallel.compared"
    group: str = pydantic.Field(description="Parallel dispatch group identifier.")
    ranked_by: str = pydantic.Field(description="The method used to rank the candidates.")
    rationale: str = pydantic.Field(description="The ranking explanation.")
    ranking: tuple[RankedCandidate, ...] = pydantic.Field(
        description="Candidates in ranked order with their verify and cost readings.",
    )
    judge_cost_usd: float = pydantic.Field(description="Ranking judge spend in USD.")
    judge_cost_partial: bool = pydantic.Field(
        description="Whether the judge spend is a lower bound.",
    )


class ParallelDispatched(Event):
    """Parallel children were dispatched."""

    TYPE: ClassVar[str] = "parallel.dispatched"
    group: str = pydantic.Field(description="Parallel dispatch group identifier.")
    children: int = pydantic.Field(description="Number of children in the group.")
    tasks: tuple[str, ...] = pydantic.Field(
        description=(
            "Task previews (up to 200 characters each, `…` marking a cut): one per work group or"
            " reviewer."
        ),
    )
    source: str = pydantic.Field(
        default="operator",
        description="Who dispatched: operator (a steer), model (the tool) or panel.",
    )


class ParallelFailed(Event):
    """Parallel child dispatch or execution failed."""

    TYPE: ClassVar[str] = "parallel.failed"
    group: str = pydantic.Field(description="Parallel dispatch group identifier.")
    children: Sequence[Any] | None = pydantic.Field(
        default=None,
        description=(
            "The `parallel.returned` rows of the children that never started or left no"
            " result, or whose merge conflicted or failed; absent when the dispatch itself"
            " failed."
        ),
    )
    error: str | None = pydantic.Field(default=None, description="The failure diagnostic.")


class ParallelChildActivity(Event):
    """A child queued, started, ended or received a steer."""

    TYPE: ClassVar[str] = "parallel.child_activity"
    child: str = pydantic.Field(description="The child's session id.")
    activity: Literal[
        "queued", "started", "finished", "failed", "stopped", "never_started", "steered"
    ] = pydantic.Field(description="What happened to the child.")
    detail: str = pydantic.Field(default="", description="The steer, summary or failure reason.")


class ParallelChildContinued(Event):
    """A parent started another execution of its child."""

    TYPE: ClassVar[str] = "parallel.child_continued"
    group: str = pydantic.Field(description="The child's dispatch group.")
    child: str = pydantic.Field(description="The continued child's session id.")
    sequence: int = pydantic.Field(description="The child's continuation number, starting at 1.")


class ParallelChildMerged(Event):
    """An explicit request to merge a child completed."""

    TYPE: ClassVar[str] = "parallel.child_merged"
    group: str = pydantic.Field(description="The child's dispatch group.")
    child: str = pydantic.Field(description="The requested child's session id.")
    status: str = pydantic.Field(
        description="The requested merge's outcome: `merged`, `conflict` or `failed`."
    )
    ref: str = pydantic.Field(description="The ref that holds the child's work.")
    sha: str = pydantic.Field(description="The merge commit, or empty when nothing merged.")
    conflicts: tuple[str, ...] = pydantic.Field(
        default=(), description="The files in conflict; empty unless it conflicted."
    )
    error: str = pydantic.Field(
        default="", description="Why the merge failed or was refused; empty otherwise."
    )


class ParallelReturned(Event):
    """A dispatch ended, whether or not any child work merged."""

    TYPE: ClassVar[str] = "parallel.returned"
    group: str = pydantic.Field(description="Parallel dispatch group identifier.")
    children: Sequence[Any] = pydantic.Field(
        description=(
            "Each child in dispatch order: its `session_id`, its `end` (`status`, `stopped_by`,"
            " `error`, `ref`, `commits`, `context`) and its `merge` (`status`, `sha`,"
            " `conflicts`, `error`), each null when not recorded. Empty when the launch"
            " yielded no results."
        ),
    )
    source: str = pydantic.Field(
        default="operator",
        description="Who dispatched: operator (a steer), model (the tool) or panel.",
    )


class PinAdded(Event):
    """An operator instruction was pinned in context."""

    TYPE: ClassVar[str] = "pin.added"
    text: str = pydantic.Field(description="The event's text.")
    chars: int = pydantic.Field(description="Text length in characters.")
    count: int = pydantic.Field(description="Total pinned instructions.")


class PinRefused(Event):
    """An instruction exceeded the pinned-context limit."""

    TYPE: ClassVar[str] = "pin.refused"
    chars: int = pydantic.Field(description="Text length in characters.")
    limit: int = pydantic.Field(description="Pinned instruction character limit.")


class PinRestored(Event):
    """A resumed or forked execution restored pinned instructions."""

    TYPE: ClassVar[str] = "pin.restored"
    pins: tuple[str, ...] = pydantic.Field(description="The full list of pinned instructions.")
    count: int = pydantic.Field(description="Total pinned instructions.")


class PlanReadFailed(Event):
    """The plan could not be read."""

    TYPE: ClassVar[str] = "plan.read_failed"
    path: str = pydantic.Field(description="The plan's file path.")
    error: str = pydantic.Field(description="The failure diagnostic.")


class PlanReread(Event):
    """The plan was read back into context."""

    TYPE: ClassVar[str] = "plan.reread"
    path: str = pydantic.Field(description="The plan's file path.")
    bytes: int = pydantic.Field(description="UTF-8 text length in bytes.")


class PlanWriteFailed(Event):
    """The plan could not be written."""

    TYPE: ClassVar[str] = "plan.write_failed"
    path: str = pydantic.Field(description="The plan's file path.")
    error: str = pydantic.Field(description="The failure diagnostic.")


class PlanWritten(Event):
    """The plan was written to disk."""

    TYPE: ClassVar[str] = "plan.written"
    path: str = pydantic.Field(description="The plan's file path.")
    bytes: int = pydantic.Field(description="UTF-8 text length in bytes.")


class ProviderAuth(Event):
    """A provider credential refresh, exchange or recovery finished."""

    TYPE: ClassVar[str] = "provider.auth"
    provider: str = pydantic.Field(description="Configured provider name.")
    kind: str = pydantic.Field(description="The request or authentication operation kind.")
    outcome: str = pydantic.Field(description="The operation's outcome.")


class ProviderEmptyToolCallRetry(Event):
    """A provider response with empty tool calls was retried."""

    TYPE: ClassVar[str] = "provider.empty_tool_call_retry"
    attempt: int = pydantic.Field(description="Retry attempt number.")
    stop_reason: str = pydantic.Field(description="The provider's response stop reason.")


class ProviderFatal(Event):
    """A non-retryable provider error stopped the call."""

    TYPE: ClassVar[str] = "provider.fatal"
    status_code: int | None = pydantic.Field(
        default=None,
        description="HTTP status code when available.",
    )
    error: str = pydantic.Field(description="The failure diagnostic.")


class ProviderRequest(Event):
    """An HTTP attempt was made for a model call."""

    TYPE: ClassVar[str] = "provider.request"
    execution_id: str | None = pydantic.Field(
        default=None,
        description="The execution the call ran in; null for a call outside one.",
    )
    actor: str = pydantic.Field(
        description="The calling role, optionally followed by a colon and detail."
    )
    provider: str = pydantic.Field(description="Configured provider name.")
    model: str = pydantic.Field(description="Model identifier.")
    model_call_id: str = pydantic.Field(
        description="The logical model call that made this request.",
    )
    panel_id: str | None = pydantic.Field(default=None, description="Review panel identifier.")
    reviewer_index: int | None = pydantic.Field(
        default=None,
        description="Zero-based reviewer index.",
    )
    request_id: str = pydantic.Field(
        description="HTTP attempt identifier, also stored at the transcript's top level.",
    )
    target: str = pydantic.Field(
        description="The provider request class: `inference` for a model call's request.",
    )


class ProviderRetry(Event):
    """A provider error prompted another attempt."""

    TYPE: ClassVar[str] = "provider.retry"
    attempt: int = pydantic.Field(description="Retry attempt number.")
    error: str = pydantic.Field(description="The failure diagnostic.")


class QuestionAnswer(Event):
    """The operator answered questions or nobody could answer."""

    TYPE: ClassVar[str] = "question.answer"
    id: str = pydantic.Field(description="Question prompt identifier.")
    answers: tuple[str, ...] = pydantic.Field(
        description="Answers aligned with the requested questions.",
    )
    source: str = pydantic.Field(description="Where the request or result came from.")
    unseen: bool = pydantic.Field(
        description="Whether nobody could answer and no question remains queued.",
    )


class QuestionDelivered(Event):
    """Queued answers were delivered to the model."""

    TYPE: ClassVar[str] = "question.delivered"
    ids: tuple[str, ...] = pydantic.Field(description="Identifiers of the delivered questions.")


class QuestionPrompt(Event):
    """Questions were presented to the operator."""

    TYPE: ClassVar[str] = "question.prompt"
    id: str = pydantic.Field(description="Question prompt identifier.")
    questions: Sequence[Any] = pydantic.Field(description="The questions presented.")
    call_id: int | None = pydantic.Field(
        default=None,
        description="The tool call correlated with this event.",
    )
    wait: bool = pydantic.Field(description="Whether the call waits for answers.")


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


class SkillsWarning(Event):
    """A skill declaration produced a warning."""

    TYPE: ClassVar[str] = "skills.warning"
    warning: str = pydantic.Field(description="The skill diagnostic.")


class StandingResumed(Event):
    """A standing goal resumed after absorbing a soft stop."""

    TYPE: ClassVar[str] = "standing.resumed"
    reason: str = pydantic.Field(description="The reason for the outcome.")
    task_id: str = pydantic.Field(description="Task identifier.")
    turn: int = pydantic.Field(description="The execution's turn number.")


class StandingSet(Event):
    """The operator set a standing goal."""

    TYPE: ClassVar[str] = "standing.set"
    task_id: str = pydantic.Field(description="Task identifier.")
    title: str = pydantic.Field(description="Task or standing-goal text.")


class SteerDetached(Event):
    """The operator's steer stopped the run for background resume."""

    TYPE: ClassVar[str] = "steer.detached"


class SteerExited(Event):
    """The operator's steer ended the run and left the terminal."""

    TYPE: ClassVar[str] = "steer.exited"


class SteerFeedback(Event):
    """A steer directive returned feedback without invoking the model."""

    TYPE: ClassVar[str] = "steer.feedback"
    text: str = pydantic.Field(description="The feedback for the operator.")


class SteerInjected(Event):
    """An operator instruction was injected into context."""

    TYPE: ClassVar[str] = "steer.injected"
    chars: int = pydantic.Field(description="Text length in characters.")
    text: str = pydantic.Field(description="The event's text.")
    images: tuple[operator_input.ImageRef, ...] = pydantic.Field(
        default=(), description="The images the operator sent with the instruction."
    )
    message_id: str | None = pydantic.Field(
        default=None, description="The id the front-end that took the instruction gave it, if any."
    )


class SteerFromParent(Event):
    """An instruction the session's parent sent with `steer_child` was injected into context."""

    TYPE: ClassVar[str] = "steer.parent"
    chars: int = pydantic.Field(description="Text length in characters.")
    text: str = pydantic.Field(description="The parent's instruction.")


class SteerRequested(Event):
    """The loop reached an operator steer request."""

    TYPE: ClassVar[str] = "steer.requested"
    turn: int = pydantic.Field(description="The execution's turn number.")


class SteerSignalled(Event):
    """Ctrl-C requested an operator steer during the run."""

    TYPE: ClassVar[str] = "steer.signalled"
    source: str = pydantic.Field(description="Where the request or result came from.")


class SteerSkill(Event):
    """An operator steer invoked a skill."""

    TYPE: ClassVar[str] = "steer.skill"
    name: str = pydantic.Field(description="Tool or skill name.")
    args: str = pydantic.Field(
        description="Tool argument preview, or the skill invocation's argument text.",
    )


class SteerUndo(Event):
    """The operator's steer requested an undo fork."""

    TYPE: ClassVar[str] = "steer.undo"


class TaskQueued(Event):
    """The operator queued a task."""

    TYPE: ClassVar[str] = "task.queued"
    task_id: str = pydantic.Field(description="Task identifier.")
    title: str = pydantic.Field(description="Task or standing-goal text.")


class TaskRequestRefused(Event):
    """An operator task-graph request could not be applied."""

    TYPE: ClassVar[str] = "task.request_refused"
    kind: str = pydantic.Field(description="The request or authentication operation kind.")
    text: str = pydantic.Field(description="The event's text.")
    error: str = pydantic.Field(description="The failure diagnostic.")


class TaskRetired(Event):
    """The operator retired a task."""

    TYPE: ClassVar[str] = "task.retired"
    task_id: str = pydantic.Field(description="Task identifier.")
    title: str = pydantic.Field(description="Task or standing-goal text.")


class TaskSurfaced(Event):
    """A task became the current focus."""

    TYPE: ClassVar[str] = "task.surfaced"
    task_id: str = pydantic.Field(description="Task identifier.")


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


# Every record by its row type, in type order.


EVENT_TYPES: dict[str, type[Event]] = {
    "agents_md.loaded": AgentsMdLoaded,
    "approval.answer": ApprovalAnswer,
    "approval.prompt": ApprovalPrompt,
    "btw.answered": BtwAnswered,
    "btw.opened": BtwOpened,
    "budget.turn": BudgetTurn,
    "budget.update": BudgetUpdate,
    "checkpoint.committed": CheckpointCommitted,
    "checkpoint.failed": CheckpointFailed,
    "checkpoint.left_out": CheckpointLeftOut,
    "command.backgrounded": CommandBackgrounded,
    "compact.cleared": CompactCleared,
    "compact.cold_start": CompactColdStart,
    "compact.deduped": CompactDeduped,
    "compact.dropped": CompactDropped,
    "compact.gist.call": CompactGistCall,
    "compact.gist.done": CompactGistDone,
    "compact.gist.failed": CompactGistFailed,
    "compact.idle.cache_cold": CompactIdleCacheCold,
    "compact.refused": CompactRefused,
    "compact.requested": CompactRequested,
    "compact.restored": CompactRestored,
    "compact.summarize.call": CompactSummarizeCall,
    "compact.summarize.done": CompactSummarizeDone,
    "compact.summarize.failed": CompactSummarizeFailed,
    "compact.thinking_dropped": CompactThinkingDropped,
    "compact.too_long": CompactTooLong,
    "decision.recorded": DecisionRecorded,
    "decision.unrecorded": DecisionUnrecorded,
    "diff.updated": DiffUpdated,
    "environment.acquired": EnvironmentAcquired,
    "environment.starting": EnvironmentStarting,
    "execution.environment": ExecutionEnvironment,
    "execution.jobs": ExecutionJobs,
    "execution.settings": ExecutionSettings,
    "execution.target": ExecutionTarget,
    "finish.refused.children": FinishRefusedChildren,
    "finish.refused.contract": FinishRefusedContract,
    "finish.refused.metric": FinishRefusedMetric,
    "finish.refused.review": FinishRefusedReview,
    "finish.refused.tasks": FinishRefusedTasks,
    "finish.refused.verify": FinishRefusedVerify,
    "graph.update": GraphUpdate,
    "jail.degraded": JailDegraded,
    "jail.tool_unreachable": JailToolUnreachable,
    "loop.note": LoopNote,
    "loop.parked": LoopParked,
    "loop.parked.resumed": LoopParkedResumed,
    "mcp.server_unavailable": McpServerUnavailable,
    "mcp.tools_skipped": McpToolsSkipped,
    "media.refused": MediaRefused,
    "metric.auto_call": MetricAutoCall,
    "metric.auto_failed": MetricAutoFailed,
    "metric.ceiling_reached": MetricCeilingReached,
    "metric.end": MetricEnd,
    "metric.sample": MetricSample,
    "metric.set": MetricSet,
    "metric.start": MetricStart,
    "model.attempt": ModelAttempt,
    "model.call": ModelCall,
    "model.reasoning_starvation": ModelReasoningStarvation,
    "model.result": ModelResult,
    "model.text_delta": ModelTextDelta,
    "model.thinking_delta": ModelThinkingDelta,
    "model.web_search": ModelWebSearch,
    "nudge.loop_guard": NudgeLoopGuard,
    "nudge.metric_plateau": NudgeMetricPlateau,
    "nudge.no_progress": NudgeNoProgress,
    "nudge.plan_finish": NudgePlanFinish,
    "nudge.question": NudgeQuestion,
    "nudge.silent_no_work": NudgeSilentNoWork,
    "nudge.stagnation": NudgeStagnation,
    "nudge.task_stuck": NudgeTaskStuck,
    "nudge.tool_error": NudgeToolError,
    "nudge.verify_broken": NudgeVerifyBroken,
    "nudge.verify_settled": NudgeVerifySettled,
    "nudge.went_quiet": NudgeWentQuiet,
    "operator.presence": OperatorPresence,
    "output.write_failed": OutputWriteFailed,
    "pack.quarantined": PackQuarantined,
    "parallel.child_activity": ParallelChildActivity,
    "parallel.child_continued": ParallelChildContinued,
    "parallel.child_merged": ParallelChildMerged,
    "parallel.compared": ParallelCompared,
    "parallel.dispatched": ParallelDispatched,
    "parallel.failed": ParallelFailed,
    "parallel.returned": ParallelReturned,
    "pin.added": PinAdded,
    "pin.refused": PinRefused,
    "pin.restored": PinRestored,
    "plan.read_failed": PlanReadFailed,
    "plan.reread": PlanReread,
    "plan.write_failed": PlanWriteFailed,
    "plan.written": PlanWritten,
    "provider.auth": ProviderAuth,
    "provider.empty_tool_call_retry": ProviderEmptyToolCallRetry,
    "provider.fatal": ProviderFatal,
    "provider.request": ProviderRequest,
    "provider.retry": ProviderRetry,
    "question.answer": QuestionAnswer,
    "question.delivered": QuestionDelivered,
    "question.prompt": QuestionPrompt,
    "review.finding.reopened": ReviewFindingReopened,
    "review.finding.resolved": ReviewFindingResolved,
    "review.fix.failed": ReviewFixFailed,
    "review.fix.requested": ReviewFixRequested,
    "review.fix.submitted": ReviewFixSubmitted,
    "review.panel": ReviewPanel,
    "review.rejection_cap_reached": ReviewRejectionCapReached,
    "review.reused": ReviewReused,
    "review.skipped": ReviewSkipped,
    "review.start": ReviewStart,
    "review.verdict": ReviewVerdict,
    "session.resume": SessionResume,
    "session.resume.interrupted": SessionResumeInterrupted,
    "session.start": SessionStart,
    "session.stop": SessionStop,
    "session.stranded": SessionStranded,
    "session.undone": SessionUndone,
    "skills.warning": SkillsWarning,
    "standing.resumed": StandingResumed,
    "standing.set": StandingSet,
    "steer.detached": SteerDetached,
    "steer.exited": SteerExited,
    "steer.feedback": SteerFeedback,
    "steer.injected": SteerInjected,
    "steer.parent": SteerFromParent,
    "steer.requested": SteerRequested,
    "steer.signalled": SteerSignalled,
    "steer.skill": SteerSkill,
    "steer.undo": SteerUndo,
    "task.queued": TaskQueued,
    "task.request_refused": TaskRequestRefused,
    "task.retired": TaskRetired,
    "task.surfaced": TaskSurfaced,
    "tool.call": ToolCall,
    "tool.result": ToolResult,
    "verify.baseline": VerifyBaseline,
    "verify.end": VerifyEnd,
    "verify.inferred": VerifyInferred,
    "verify.requested": VerifyRequested,
    "verify.scoped": VerifyScoped,
    "verify.start": VerifyStart,
    "verify.swapped": VerifySwapped,
    "verify.test_only_green": VerifyTestOnlyGreen,
    "worktree.setup": WorktreeSetup,
}

# A fresh run emits session.start; a resumed execution emits only session.resume.
SESSION_START_EVENTS = frozenset({SessionResume.TYPE, SessionStart.TYPE})
