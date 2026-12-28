"""Record conversation context, compaction and nudges in the session journal."""

from __future__ import annotations

from typing import ClassVar, Literal

import pydantic

from agent6 import kinds
from agent6.sessions import journal


class AgentsMdLoaded(journal.Event):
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


class CompactCleared(journal.Event):
    """The conversation restarted without a summary."""

    TYPE: ClassVar[str] = "compact.cleared"
    reason: Literal["operator", "task"] = pydantic.Field(description="What triggered the clear.")
    task_id: str = pydantic.Field(description="The triggering task, empty for an operator clear.")
    dropped_messages: int = pydantic.Field(description="Number of messages replaced.")
    dropped_chars: int = pydantic.Field(description="Characters in the replaced messages.")
    kept_messages: int = pydantic.Field(description="Number of messages replayed after the notice.")


class CompactSizing(pydantic.BaseModel, frozen=True, extra="forbid"):
    """The numbers of one compaction decision, as they stood before the history changed."""

    request_chars: int = pydantic.Field(
        description=(
            "Characters agent6 counted: system prompt, tool definitions and the whole history."
        )
    )
    tool_result_chars: int = pydantic.Field(
        description="Characters of tool results that count toward the drop limit."
    )
    prompt_tokens: int | None = pydantic.Field(
        description=("The provider's token count for the last prompt, or null if no count applies.")
    )
    window_tokens: int | None = pydantic.Field(
        description="The model's context window; null when unknown."
    )
    window_source: kinds.WindowSource | Literal[""] = pydantic.Field(
        description=(
            "Where the window came from: the provider's model list, agent6's table, or the list at"
            " `price_list_fallback`; empty when unknown."
        )
    )
    chars_per_token: float = pydantic.Field(description="The ratio the automatic limits used.")
    ratio_call_id: str = pydantic.Field(
        description="Call ID for the ratio, empty for the default of 4 characters per token."
    )
    ratio_chars: int = pydantic.Field(
        description="Characters counted for that call's request, or zero."
    )
    ratio_tokens: int = pydantic.Field(
        description="Prompt tokens the provider counted for that call, or zero."
    )
    limits_source: kinds.LimitsFrom = pydantic.Field(
        description=(
            "Where the limits came from: the config, the model's window, or the fixed values."
        )
    )
    drop_at_chars: int = pydantic.Field(description="The drop limit in force.")
    summarize_at_chars: int = pydantic.Field(description="The summary limit in force.")
    keep_recent_chars: int = pydantic.Field(
        description="The character limit in force for retained turns."
    )


class CompactDeduped(journal.Event):
    """Repeated tool results were removed from context."""

    TYPE: ClassVar[str] = "compact.deduped"
    count: int = pydantic.Field(description="Number of affected entries or notices.")
    calls: tuple[str, ...] = pydantic.Field(description="The affected tool call identities.")
    sizing: CompactSizing | None = pydantic.Field(
        default=None, description="Decision inputs and limits, null in older records."
    )


class CompactDropped(journal.Event):
    """Tool results were elided from context."""

    TYPE: ClassVar[str] = "compact.dropped"
    count: int = pydantic.Field(description="Number of affected entries or notices.")
    calls: tuple[str, ...] = pydantic.Field(description="The affected tool call identities.")
    sizing: CompactSizing | None = pydantic.Field(
        default=None, description="Decision inputs and limits, null in older records."
    )


class CompactGistCall(journal.Event):
    """The model was asked to summarize files for context."""

    TYPE: ClassVar[str] = "compact.gist.call"
    files: int = pydantic.Field(description="Number of files to summarize.")


class CompactGistDone(journal.Event):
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


class CompactGistFailed(journal.Event):
    """The file-summary call failed."""

    TYPE: ClassVar[str] = "compact.gist.failed"
    error: str = pydantic.Field(description="The failure diagnostic.")


class CompactRefused(journal.Event):
    """The harness refused a requested restart."""

    TYPE: ClassVar[str] = "compact.refused"
    reason: str = pydantic.Field(description="The reason for the outcome.")


class CompactRequested(journal.Event):
    """The operator requested a context restart."""

    TYPE: ClassVar[str] = "compact.requested"
    focus: str = pydantic.Field(description="The requested summary or review focus.")


class CompactRestored(journal.Event):
    """A resumed context restored its elision and summary counts."""

    TYPE: ClassVar[str] = "compact.restored"
    elided: int = pydantic.Field(description="Number of restored elision markers.")
    gists: int = pydantic.Field(description="Number of restored file summaries.")


SummaryReason = Literal["size", "requested", "idle", "cold_start", "too_long"]


class CompactSummarizeCall(journal.Event):
    """The model was asked to summarize the conversation."""

    TYPE: ClassVar[str] = "compact.summarize.call"
    reason: SummaryReason | Literal[""] = pydantic.Field(
        default="", description="What triggered the summary, empty when not recorded."
    )
    writer: Literal["worker", "helper", "endpoint"] = pydantic.Field(
        default="helper", description="The summary writer."
    )
    fallback_reason: str = pydantic.Field(
        default="", description="Why the helper wrote the summary instead."
    )
    model_call_id: str = pydantic.Field(default="", description="The summary attempt identity.")
    messages: int = pydantic.Field(description="Number of conversation messages.")
    sizing: CompactSizing | None = pydantic.Field(
        default=None, description="Decision inputs and limits, null in older records."
    )


class CompactSummarizeDone(journal.Event):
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


class CompactColdStart(journal.Event):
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


class CompactIdleCacheCold(journal.Event):
    """The worker read less than half its idle summary input from cache."""

    TYPE: ClassVar[str] = "compact.idle.cache_cold"
    setting: str = pydantic.Field(description="The provider's idle limit key.")
    idle_compact_s: float = pydantic.Field(description="The configured limit in seconds.")
    gap_s: float = pydantic.Field(description="Seconds since the worker request began.")
    uncached_tokens: int = pydantic.Field(description="Fresh plus cache-write input tokens.")
    cached_tokens: int = pydantic.Field(description="Input tokens read from the cache.")
    message: str = pydantic.Field(description="The notice printed in the log and receipt.")


class CompactSummarizeFailed(journal.Event):
    """The conversation-summary call failed."""

    TYPE: ClassVar[str] = "compact.summarize.failed"
    writer: Literal["worker", "helper", "endpoint"] = pydantic.Field(
        default="helper", description="The summary writer."
    )
    error: str = pydantic.Field(description="The failure diagnostic.")


class CompactTooLong(journal.Event):
    """The provider refused the length of the worker's request."""

    TYPE: ClassVar[str] = "compact.too_long"
    error: str = pydantic.Field(description="The provider's diagnostic.")
    compacted: bool = pydantic.Field(description="The provider refused the shortened request.")
    sizing: CompactSizing | None = pydantic.Field(
        default=None, description="Decision inputs and limits, null in older records."
    )


class CompactThinkingDropped(journal.Event):
    """Reasoning text was removed from context."""

    TYPE: ClassVar[str] = "compact.thinking_dropped"
    messages: int = pydantic.Field(description="Number of conversation messages.")
    chars: int = pydantic.Field(description="Text length in characters.")


class NudgeLoopGuard(journal.Event):
    """Repeated identical tool calls triggered a warning."""

    TYPE: ClassVar[str] = "nudge.loop_guard"
    turn: int = pydantic.Field(description="The session's turn number.")
    tool: str = pydantic.Field(description="The repeated tool's name.")
    streak: int = pydantic.Field(description="Number of consecutive matching turns or calls.")


class NudgeMetricPlateau(journal.Event):
    """A metric plateau prompted another attempt."""

    TYPE: ClassVar[str] = "nudge.metric_plateau"
    turn: int = pydantic.Field(description="The session's turn number.")
    nudges_used: int = pydantic.Field(description="Number of notices issued for this condition.")
    budget_remaining: float | None = pydantic.Field(
        default=None,
        description="Remaining budget fraction; null without a finite cap.",
    )


class NudgeNoProgress(journal.Event):
    """Repeated turns without progress prompted a warning."""

    TYPE: ClassVar[str] = "nudge.no_progress"
    turn: int = pydantic.Field(description="The session's turn number.")
    streak: int = pydantic.Field(description="Number of consecutive matching turns or calls.")
    level: int = pydantic.Field(description="The warning's escalation level.")


class NudgePlanFinish(journal.Event):
    """The model was asked to finish its plan within the remaining budget."""

    TYPE: ClassVar[str] = "nudge.plan_finish"
    turn: int = pydantic.Field(description="The session's turn number.")
    budget_remaining: float | None = pydantic.Field(
        default=None,
        description="Remaining budget fraction; null without a finite cap.",
    )


class NudgeQuestion(journal.Event):
    """A silent finish ended on a question and was returned to the model."""

    TYPE: ClassVar[str] = "nudge.question"
    turn: int = pydantic.Field(description="The session's turn number.")


class NudgeSilentNoWork(journal.Event):
    """A silent finish without work was returned to the model."""

    TYPE: ClassVar[str] = "nudge.silent_no_work"
    turn: int = pydantic.Field(description="The session's turn number.")
    nudges_used: int = pydantic.Field(description="Number of notices issued for this condition.")


class NudgeStagnation(journal.Event):
    """Elapsed time without edits or verification prompted a warning."""

    TYPE: ClassVar[str] = "nudge.stagnation"
    turn: int = pydantic.Field(description="The session's turn number.")
    elapsed_s: int = pydantic.Field(description="Elapsed seconds without edits or verification.")


class NudgeTaskStuck(journal.Event):
    """Time on one task prompted a change of approach."""

    TYPE: ClassVar[str] = "nudge.task_stuck"
    task_id: str = pydantic.Field(description="Task identifier.")
    turns: int = pydantic.Field(description="Number of consecutive turns on the task.")
    nudges_used: int = pydantic.Field(description="Number of notices issued for this condition.")


class NudgeToolError(journal.Event):
    """Repeated tool errors prompted a warning."""

    TYPE: ClassVar[str] = "nudge.tool_error"
    turn: int = pydantic.Field(description="The session's turn number.")
    streak: int = pydantic.Field(description="Number of consecutive matching turns or calls.")
    level: int = pydantic.Field(description="The warning's escalation level.")


class NudgeVerifyBroken(journal.Event):
    """An unusable verify command prompted a correction request."""

    TYPE: ClassVar[str] = "nudge.verify_broken"
    turn: int = pydantic.Field(description="The session's turn number.")


class NudgeVerifySettled(journal.Event):
    """Repeated green verification without edits prompted a finish request."""

    TYPE: ClassVar[str] = "nudge.verify_settled"
    turn: int = pydantic.Field(description="The session's turn number.")
    idle: int = pydantic.Field(description="Consecutive settled turns.")


class NudgeWentQuiet(journal.Event):
    """agent6 asked the model to continue after a response with no complete tool call."""

    TYPE: ClassVar[str] = "nudge.went_quiet"
    turn: int = pydantic.Field(description="The session's turn number.")
    nudges_used: int = pydantic.Field(description="Number of notices issued for this condition.")
    nudges_max: int = pydantic.Field(description="Maximum notices allowed for this condition.")
    output_tokens: int = pydantic.Field(description="Output token count.")
    starved: bool = pydantic.Field(
        default=False,
        description=("Whether the response ended on the output cap with no text and no tool call."),
    )
    cut: kinds.ReplyCut | None = pydantic.Field(
        default=None, description="What cut the response off; null when nothing did."
    )
    setting: str = pydantic.Field(
        default="",
        description=(
            "The config key that sets the output cap, empty if the cap did not cut the response"
            " off or the route has no such key."
        ),
    )


class PinAdded(journal.Event):
    """An operator instruction was pinned in context."""

    TYPE: ClassVar[str] = "pin.added"
    text: str = pydantic.Field(description="The event's text.")
    chars: int = pydantic.Field(description="Text length in characters.")
    count: int = pydantic.Field(description="Total pinned instructions.")


class PinRestored(journal.Event):
    """A resumed or forked session restored pinned instructions."""

    TYPE: ClassVar[str] = "pin.restored"
    pins: tuple[str, ...] = pydantic.Field(description="The full list of pinned instructions.")
    count: int = pydantic.Field(description="Total pinned instructions.")


class PlanReadFailed(journal.Event):
    """The plan could not be read."""

    TYPE: ClassVar[str] = "plan.read_failed"
    path: str = pydantic.Field(description="The plan's file path.")
    error: str = pydantic.Field(description="The failure diagnostic.")


class PlanReread(journal.Event):
    """The plan was read back into context."""

    TYPE: ClassVar[str] = "plan.reread"
    path: str = pydantic.Field(description="The plan's file path.")
    bytes: int = pydantic.Field(description="UTF-8 text length in bytes.")


class PlanWriteFailed(journal.Event):
    """The plan could not be written."""

    TYPE: ClassVar[str] = "plan.write_failed"
    path: str = pydantic.Field(description="The plan's file path.")
    error: str = pydantic.Field(description="The failure diagnostic.")


class PlanWritten(journal.Event):
    """The plan was written to disk."""

    TYPE: ClassVar[str] = "plan.written"
    path: str = pydantic.Field(description="The plan's file path.")
    bytes: int = pydantic.Field(description="UTF-8 text length in bytes.")


class SkillsWarning(journal.Event):
    """A skill declaration produced a warning."""

    TYPE: ClassVar[str] = "skills.warning"
    warning: str = pydantic.Field(description="The skill diagnostic.")
