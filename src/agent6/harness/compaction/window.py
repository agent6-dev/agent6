# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Measure context, retain recent exchanges and parse summary checkoffs."""

from __future__ import annotations

import dataclasses
import json
import math
import re
from collections.abc import Collection, Sequence
from typing import Literal

from agent6 import json_input, json_shape, kinds, media
from agent6.harness import loop_conversation, nudges, result_fit
from agent6.models import registry
from agent6.providers import provider_calls, provider_types

# Chars, not tokens: tokens are roughly chars/4 for English-shaped content.
DROP_BLOCKS_AT_CHARS = 256_000  # ~64k tokens of tool_result content


SUMMARIZE_AT_CHARS = 768_000  # ~192k tokens: full context restart


CHECKOFF_FENCE_RE = re.compile(r"```checkoff\s*\n(.*?)\n```", re.DOTALL)


def parse_checkoff(text: str) -> tuple[list[str], list[str]]:
    """Extract the tier-2 check-off block from the summarizer's reply.

    The summarizer appends a fenced checkoff block holding `completed_ids` and
    `new_tasks`, so the DAG stays accurate without the worker calling
    update_task.

    Args:
        text: The summarizer's reply.

    Returns:
        (completed ids, new task titles); ([], []) for a missing or malformed
        block, so a bad summary never breaks the run.
    """
    m = CHECKOFF_FENCE_RE.search(text)
    if m is None:
        return [], []
    try:
        data: object = json_input.loads(m.group(1))
    except (ValueError, TypeError):
        return [], []
    if not json_shape.is_object(data):
        return [], []
    return nonempty_strs(data.get("completed_ids")), nonempty_strs(data.get("new_tasks"))


def nonempty_strs(value: object) -> list[str]:
    """Return the stripped, non-empty strings in a JSON value.

    Args:
        value: The parsed field; `null`, a number or a bool are natural
            summarizer output.

    Returns:
        The strings, [] when the value is not a list.
    """
    if not json_shape.is_array(value):
        return []
    return [s.strip() for s in value if isinstance(s, str) and s.strip()]


def strip_checkoff(text: str) -> str:
    """Remove the checkoff block from a summary before it re-enters context.

    Args:
        text: The summarizer's reply.

    Returns:
        The narrative alone, stripped.
    """
    return CHECKOFF_FENCE_RE.sub("", text).strip()


@dataclasses.dataclass(frozen=True, slots=True)
class MeasuredRatio:
    """One request as agent6 counts it in characters and the provider in tokens.

    Attributes:
        chars: The system prompt, the tool definitions and the history, without the tool
            results that the endpoint cleared from its count.
        tokens: The provider's count of the prompt.
        model_call_id: The model call that sent the request.
    """

    chars: int
    tokens: int
    model_call_id: str

    @property
    def chars_per_token(self) -> float:
        """The characters that one token of the prompt held."""
        return self.chars / self.tokens


@dataclasses.dataclass(frozen=True, slots=True)
class MeasuredPrompt:
    """The provider's count of the worker's last prompt.

    Attributes:
        tokens: The count.
        messages: The history that was counted.
        ratio: The characters and tokens that size the automatic limits: this prompt's, or an
            earlier one's where the call's reply joins two requests. None without either.
    """

    tokens: int
    messages: tuple[loop_conversation.Message, ...]
    ratio: MeasuredRatio | None


def measured_prompt(
    conversation: loop_conversation.Conversation, last: MeasuredPrompt | None
) -> MeasuredPrompt | None:
    """Return the last measured prompt while the conversation still starts with its history.

    A clear, a restart and a rewritten tool result each end it until the next reply.

    Args:
        conversation: The history now.
        last: The last worker request in this execution, if measured.

    Returns:
        That prompt, or None when its count no longer applies.
    """
    # Frozen messages let a prefix check catch both a restart and an in-place tool elision.
    if last is not None and conversation.messages[: len(last.messages)] == last.messages:
        return last
    return None


def context_meter(
    conversation: loop_conversation.Conversation,
    *,
    window: int | None,
    prefix_chars: int,
    last: MeasuredPrompt | None,
) -> nudges.ContextMeter | None:
    """Read the last input while it counts, else estimate from the characters.

    Args:
        conversation: The history after compaction.
        window: The model's context limit in tokens.
        prefix_chars: The system prompt and tool definitions.
        last: The last worker request in this execution, if measured.

    Returns:
        The provider's count or an estimate, absent without a window or input.
    """
    if not window:
        return None
    if (measured := measured_prompt(conversation, last)) is not None:
        return nudges.ContextMeter(measured.tokens, window, estimated=False)
    chars = prefix_chars + context_chars(conversation)
    if not chars:
        return None
    tokens = math.ceil(chars / registry.CHARS_PER_TOKEN)
    return nudges.ContextMeter(tokens, window, estimated=True)


def context_chars(conversation: loop_conversation.Conversation) -> int:
    """Return the character size of the conversation context.

    Notice text, tool_result content and every value of every assistant raw
    block count, since `to_wire` sends those blocks verbatim; counting known
    keys alone would score a thinking block as zero. For a known window, the
    automatic summary threshold is the window minus 16,384 tokens, but always
    at least one character above the drop threshold.

    Args:
        conversation: The loop's history.

    Returns:
        The sum over the messages.
    """
    return sum(message_chars(message) for message in conversation.messages)


def message_chars(message: loop_conversation.Message) -> int:
    """Return one message's contribution to `context_chars`.

    Args:
        message: The message.

    Returns:
        Its character count, "type" keys excluded.
    """
    if isinstance(message, loop_conversation.AssistantMessage):
        total = 0
        for item in message.raw_content:
            if not json_shape.is_object(item):
                total += len(str(item))
                continue
            # "type" is the discriminator, not payload.
            total += sum(
                len(v if isinstance(v, str) else str(v))
                for k, v in item.items()
                if k != "type" and v is not None
            )
        return total
    return sum(
        _result_chars(item)
        if isinstance(item, loop_conversation.ToolResultItem)
        else len(item.text) + media.MEDIA_CONTEXT_CHARS * len(item.images)
        for item in message.items
    )


def _result_chars(item: loop_conversation.ToolResultItem) -> int:
    return len(item.content) + (media.MEDIA_CONTEXT_CHARS if item.attachment else 0)


def tool_result_chars(
    conversation: loop_conversation.Conversation, ids: Collection[str] | None = None
) -> int:
    """Return what tool results add to `context_chars`.

    Args:
        conversation: The loop's history.
        ids: The tool-use ids of the results to count; None counts every one.

    Returns:
        The sum over those results.
    """
    wanted = frozenset(ids) if ids is not None else None
    return sum(
        _result_chars(item)
        for message in conversation.messages
        if isinstance(message, loop_conversation.UserMessage)
        for item in message.items
        if isinstance(item, loop_conversation.ToolResultItem)
        and (wanted is None or item.tool_use_id in wanted)
    )


# The verbatim tail a tier-2 restart keeps, about 20k tokens; `[compaction]
# keep_recent_chars` overrides.
KEEP_RECENT_CHARS = 80_000


@dataclasses.dataclass(frozen=True, slots=True)
class IdleCompaction:
    """Hold the driving provider's local wait policy.

    Attributes:
        provider: The provider entry that owns the limits.
        seconds: The idle limit from the start of the last worker request.
        min_chars: The character floor for the whole context.
    """

    provider: str
    seconds: float
    min_chars: int


@dataclasses.dataclass(frozen=True, slots=True)
class CompactionSettings:
    """Context compaction as the run configures it.

    Attributes:
        cold_start: What to do with older local history on a cold resume.
        drop_at_chars: Tier 1 turns the oldest tool results into placeholders
            past this, aiming for half the threshold where protections allow.
        summarize_at_chars: Tier 2 summarizes and restarts past this.
        limits_from: What set the two limits; `in_force` adapts the ones no config set.
        window: The driving model's context window, whatever set them; None when unknown.
        tool_result_cap: The bound on one result before it enters the conversation.
        keep_operator_messages: How many recent operator messages to reserve, -1 for all.
        keep_recent_turns: How many recent turns to replay, -1 for all that fit.
        keep_recent_chars: The shared character cap on local replay.
        keep_thinking_turns: How many recent turns keep thinking during a rewrite, -1 for all.
        elision_gists: A large read decays through a model-written gist first.
        summary_max_tokens: The summarizer's output cap.
        summarizer: The writer selected for tier 2.
        helper: The helper role's provider; the worker's when None.
        helper_temperature: The helper role's resolved sampling temperature.
        helper_context_tokens: The helper's known window; None refuses a helper summary.
        endpoint: The history operations of the driving route.
        idle: The driving provider's idle settings, or None without an HTTP provider.
    """

    drop_at_chars: int = DROP_BLOCKS_AT_CHARS
    summarize_at_chars: int = SUMMARIZE_AT_CHARS
    limits_from: kinds.LimitsFrom = "configured"
    window: registry.ContextWindow | None = None
    tool_result_cap: provider_types.ToolResultCap = result_fit.TOOL_RESULT_CAP
    keep_operator_messages: int = -1
    keep_recent_turns: int = -1
    keep_recent_chars: int = KEEP_RECENT_CHARS
    keep_thinking_turns: int = -1
    elision_gists: bool = True
    summary_max_tokens: int = 2048
    summarizer: Literal["worker", "helper"] = "worker"
    helper: provider_calls.Provider | None = None
    helper_temperature: float | None = None
    helper_context_tokens: int | None = None
    endpoint: provider_types.EndpointCompaction = dataclasses.field(
        default_factory=provider_types.EndpointCompaction
    )
    idle: IdleCompaction | None = None
    cold_start: kinds.ColdStart = "drop"

    def in_force(self, ratio: MeasuredRatio | None) -> CompactionSettings:
        """Return the settings with the limits that hold for the next decision.

        Args:
            ratio: The measured request whose characters per token size the limits that come
                from the window; None takes `registry.CHARS_PER_TOKEN`.

        Returns:
            The settings with those limits, and with the cap on the kept turns that
            `clamped_tail` gives; unchanged when the config set the limits.
        """
        if self.limits_from == "configured":
            return self
        drop, summarize = self.drop_at_chars, self.summarize_at_chars
        if self.limits_from == "window":
            assert self.window is not None
            drop, summarize = registry.compaction_thresholds(
                self.window.tokens,
                drop_override=None,
                summarize_override=None,
                chars_per_token=(
                    ratio.chars_per_token if ratio is not None else registry.CHARS_PER_TOKEN
                ),
            )
        return dataclasses.replace(
            self,
            drop_at_chars=drop,
            summarize_at_chars=summarize,
            keep_recent_chars=clamped_tail(self.keep_recent_chars, summarize, self.endpoint),
        )


def clamped_tail(
    keep_recent_chars: int, summarize_at_chars: int, endpoint: provider_types.EndpointCompaction
) -> int:
    """Return the cap on the kept turns under a summary limit that no config set.

    A small window against the default cap would keep no verbatim turn at all. An endpoint that
    writes the summary replays no such turns.

    Args:
        keep_recent_chars: The configured cap.
        summarize_at_chars: The summary limit.
        endpoint: The history operations of the driving route.

    Returns:
        At most half the summary limit, so a restart shrinks the context.
    """
    if endpoint.writes_summary:
        return keep_recent_chars
    return min(keep_recent_chars, summarize_at_chars // 2)


def strip_old_thinking(
    conversation: loop_conversation.Conversation, *, keep_messages: int
) -> tuple[int, int]:
    """Drop thinking blocks from assistant messages older than the newest few.

    Anthropic requires the signed thinking block of a tool_use still being
    answered, so callers pass at least 1.

    Args:
        conversation: The loop's history.
        keep_messages: How many of the newest assistant messages keep their thinking.

    Returns:
        (messages stripped, chars removed).
    """
    assistant_idxs = [
        i
        for i, message in enumerate(conversation.messages)
        if isinstance(message, loop_conversation.AssistantMessage)
    ]
    n = chars = 0
    for idx in assistant_idxs[:-keep_messages]:
        removed = conversation.strip_thinking(idx)
        if removed:
            n += 1
            chars += removed
    return n, chars


def request_prefix_chars(system: str, tools: Sequence[provider_types.ToolDefinition]) -> int:
    """Return the chars every request carries besides the conversation.

    The window bounds the whole request, so a threshold on the conversation
    alone leaves a band the size of this prefix where the loop sees room and
    the provider refuses. AGENTS.md rides in the system prompt whole.

    Args:
        system: The system prompt.
        tools: The tool definitions.

    Returns:
        The system prompt's length plus each tool's name, description and
        compact schema.
    """
    return len(system) + sum(
        len(t.name) + len(t.description) + len(json.dumps(t.input_schema, separators=(",", ":")))
        for t in tools
    )
