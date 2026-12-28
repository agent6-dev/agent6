"""Define the in-process compaction strategy and its per-turn inputs."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

from agent6.graph import curator as graph_curator
from agent6.harness import loop_conversation, result_fit
from agent6.harness.compaction import window
from agent6.models import registry
from agent6.providers import provider_types
from agent6.sessions import journal, journal_context
from agent6.tools import waits


class RestartNotice(Protocol):
    """Build the header for a local restart."""

    def __call__(
        self,
        quotes: Sequence[str],
        /,
        *,
        task: str = "",
        kept: Sequence[loop_conversation.Message] = (),
        summary: str = "",
        truncated: bool = False,
    ) -> str:
        """State the run facts, the task and the retained operator messages.

        Args:
            quotes: Older operator messages outside the kept turns.
            task: The run's task when no kept turn states it.
            kept: The messages replayed after the notice; a fact one states is not repeated.
            summary: The prose of a local restart.
            truncated: No summary follows the notice.

        Returns:
            The restart notice.
        """
        ...


@dataclasses.dataclass(frozen=True, slots=True)
class Context:
    """Give a strategy the prepared turn without exposing loop state.

    Attributes:
        conversation: The live history, with the current turn's notices and cache marks.
        settings: The resolved compaction settings, with the limits in force.
        prefix_chars: The size of the system text and tool definitions.
        task: The composed task with its author, as the opening states it.
        pins: Operator instructions that survive a restart.
        endpoint_notice: Build the notice that follows a signed summary and its reply.
        restart_notice: Build the restart header with the task, operator quotes, pins and facts.
        call_endpoint: Ask the endpoint to summarize the given request.
        call_worker: Append one instruction to the worker request using the supplied call id.
        call_helper: Send system and user text to the helper using the supplied call id.
        check_stop: Raise on a pending stop or steer.
        check_budget: Raise when the run cannot afford another call.
        compact_requested: Read the operator's pending focus, or None for no request.
        compact_clear: Consume that request.
        log: Write a run log line.
        emit: Append a journal event.
        curator: The task graph, if wired.
        root_task_id: The parent for tasks discovered during compaction.
        emit_graph_snapshot: Record a graph change after a check-off.
        execution_id: The execution that owns this turn.
        awaiting_reply: The reply to this request has not entered the conversation.
        clear_requested: Check for a clear before writing an idle summary.
        store: The session's saved outputs for local placeholders.
        measured: The provider's count of the last prompt, while it applies.
        cleared: The tool-use ids of the results that the endpoint already clears.
    """

    conversation: loop_conversation.Conversation
    settings: window.CompactionSettings
    prefix_chars: int
    task: loop_conversation.Notice
    pins: Sequence[str]
    endpoint_notice: Callable[[], str]
    restart_notice: RestartNotice
    call_endpoint: Callable[[str, str, int], provider_types.ProviderResponse]
    call_worker: Callable[[str, str], provider_types.ProviderResponse]
    call_helper: Callable[[str, str, str], provider_types.ProviderResponse]
    check_stop: Callable[[], None]
    check_budget: Callable[[], None]
    compact_requested: Callable[[], str | None]
    compact_clear: Callable[[], None]
    log: Callable[[str], None]
    emit: Callable[[journal.Event], None]
    curator: graph_curator.GraphCurator | None
    root_task_id: str | None
    emit_graph_snapshot: Callable[[], None]
    execution_id: str
    awaiting_reply: bool = False
    clear_requested: Callable[[], bool] = dataclasses.field(default=lambda: False)
    store: result_fit.OutputStore = result_fit.NO_SESSION
    measured: window.MeasuredPrompt | None = None
    cleared: tuple[str, ...] = ()

    def sizing(self) -> journal_context.CompactSizing:
        """Return the numbers that a decision on this history compares, for its journal row."""
        settings, conversation, known = self.settings, self.conversation, self.settings.window
        # Only limits that the window sizes use a ratio.
        sized = settings.limits_from == "window"
        ratio = self.measured.ratio if self.measured is not None and sized else None
        return journal_context.CompactSizing(
            request_chars=self.prefix_chars + window.context_chars(conversation),
            tool_result_chars=window.tool_result_chars(conversation)
            - window.tool_result_chars(conversation, self.cleared),
            prompt_tokens=self.measured.tokens if self.measured is not None else None,
            window_tokens=known.tokens if known is not None else None,
            window_source=known.source if known is not None else "",
            chars_per_token=(
                ratio.chars_per_token if ratio is not None else registry.CHARS_PER_TOKEN
            ),
            ratio_call_id=ratio.model_call_id if ratio is not None else "",
            ratio_chars=ratio.chars if ratio is not None else 0,
            ratio_tokens=ratio.tokens if ratio is not None else 0,
            limits_source=settings.limits_from,
            drop_at_chars=settings.drop_at_chars,
            summarize_at_chars=settings.summarize_at_chars,
            keep_recent_chars=settings.keep_recent_chars,
        )


@runtime_checkable
class ClearContextStrategy(Protocol):
    """Restart without asking a model for a summary."""

    def clear_context(
        self, context: Context, *, strict: bool, starting_task: str, request: str | None
    ) -> bool:
        """Return whether a clear replaced any history before the worker call."""
        ...


@runtime_checkable
class IdleStrategy(Protocol):
    """Supply a deadline for waits after a worker response."""

    def idle(self, context: Context, request_started: float) -> waits.Deadline | None:
        """Return the deadline and callback, or None to leave this turn's waits alone.

        Args:
            context: The turn with the worker reply appended.
            request_started: The monotonic start of the worker's last provider attempt.

        Returns:
            One deadline shared by the turn's waits, or None.
        """
        ...


@runtime_checkable
class ClearingStrategy(Protocol):
    """Name the tool results the endpoint clears on a worker request.

    Attributes:
        cleared: The tool-use ids of the results the endpoint clears on each request.
    """

    cleared: tuple[str, ...]

    def clearing(self, context: Context) -> provider_types.ClearToolResults | None:
        """Return the edit for the request about to be sent.

        Args:
            context: The prepared turn.

        Returns:
            The edit, or None to send the history whole.
        """
        ...


def cleared_results(compactor: Strategy | None) -> tuple[str, ...]:
    """Return the tool-use ids of the results the endpoint clears, none for a local strategy."""
    return compactor.cleared if isinstance(compactor, ClearingStrategy) else ()


@runtime_checkable
class ColdStartStrategy(Protocol):
    """Decide what the first request of a cold resume sends."""

    def cold_start(self, context: Context) -> journal_context.ColdStartAction:
        """Apply the cold-start rule before the ordinary checks.

        Args:
            context: The prepared turn.

        Returns:
            What happened to the history; `summarize` and `truncate` restarted it.
        """
        ...


@runtime_checkable
class TooLongStrategy(Protocol):
    """Shorten a refused request without sending it back for a summary."""

    def too_long(self, context: Context) -> bool:
        """Return whether the worker has a shorter history to send."""
        ...


class Strategy(Protocol):
    """Compact the history of one worker request."""

    def compact(self, context: Context) -> bool:
        """Keep a valid history with complete tool exchanges.

        Args:
            context: The live conversation and this turn's services.

        Returns:
            True after a restart that needs fresh focus notices.
        """
        ...
