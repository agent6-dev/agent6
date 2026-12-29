# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Call the provider under a bounded retry.

`ProviderCaller` runs `provider.call`; the predicates and constants classify one response or
status on their own, so they test without a `Harness`.
"""

from __future__ import annotations

import dataclasses
import random
import time
from collections.abc import Callable
from typing import Any, Literal

from agent6 import json_shape, kinds, media
from agent6.harness import loop_conversation
from agent6.providers import provider_calls, provider_types, request_headers
from agent6.sessions import journal_model, journal_tools

# A timeout (408), a conflict (409), too early (425), a rate limit (429) and every 5xx retry.
NON_RETRYABLE_HTTP_STATUSES = frozenset(set(range(300, 500)) - {408, 409, 425, 429})

# The longest wait an upstream Retry-After header earns, so a hostile header cannot hang a run.
RETRY_AFTER_CEILING_S = 120.0

# The longest a retry wait runs between two polls for an operator stop or steer.
RETRY_WAIT_TICK_S = 0.25

CUT_MIN_SECONDS = 60
CUT_TOLERANCE_SECONDS = 30

# The stop reasons that promise a tool call.
TOOL_CALL_STOP_REASONS = frozenset({"tool_calls", "tool_use"})

# The attempts of one call within which an empty tool-call response is re-asked, a paid call.
EMPTY_TOOL_CALL_ATTEMPTS = 5


def provider_error_hint(status_code: int | None, provider: str = "") -> str:
    """Return the next step for a credential or quota status, "" for any other.

    Args:
        status_code: The HTTP status of the fatal error.
        provider: The failing provider's name, for its config key.

    Returns:
        A sentence to append to the error, or "".
    """
    if status_code in (401, 403):
        return (
            f" Authentication failed: check [providers.{provider or '<name>'}]'s credential"
            " (its key, token command or sign-in) with `agent6 connect`."
        )
    if status_code == 402:
        return " Insufficient credits/quota at the provider; top up or switch providers."
    return ""


def is_permanent(exc: provider_types.ProviderError) -> bool:
    """Return whether a provider error ends its call: fatal, or a status no retry recovers."""
    return exc.fatal or exc.status_code in NON_RETRYABLE_HTTP_STATUSES


def closes_call(exc: BaseException, context: request_headers.RequestContext) -> bool:
    """Return whether a failed attempt ends its logical call.

    An operator stop or steer, a media rejection, a permanent error and the last allowed
    attempt each end it; a transient error with attempts left does not.

    Args:
        exc: What the attempt raised.
        context: The attempt's context, with its attempt count.

    Returns:
        True when no retry of this call follows.
    """
    if not isinstance(exc, provider_types.ProviderError):
        return True
    if isinstance(
        exc,
        provider_types.ProviderAborted
        | provider_types.ProviderInterrupted
        | provider_types.MediaInputError,
    ):
        return True
    return is_permanent(exc) or context.attempt >= context.attempts


def settles_call(resp: Any, context: request_headers.RequestContext) -> bool:
    """Return whether a returned response is its logical call's result.

    An empty tool-call response is retried instead, within the call's first
    `EMPTY_TOOL_CALL_ATTEMPTS` attempts.

    Args:
        resp: The provider response.
        context: The attempt's context, with its attempt count.

    Returns:
        True when the caller takes the response.
    """
    last = min(context.attempts, EMPTY_TOOL_CALL_ATTEMPTS)
    return context.attempt >= last or not is_empty_tool_call_response(resp)


def is_empty_tool_call_response(resp: Any) -> bool:
    """Return whether the stop reason promises a tool call that no tool_use or text delivers.

    A blind retry recovers such a response about half the time; a `length` stop is reasoning
    starvation instead, with its own nudge.

    Args:
        resp: The provider response.

    Returns:
        True for the self-contradictory shape.
    """
    return (
        str(getattr(resp, "stop_reason", "")) in TOOL_CALL_STOP_REASONS
        and not resp.tool_uses
        and not (resp.text or "").strip()
    )


def reasoning_starvation(resp: provider_types.ProviderResponse) -> int | None:
    """Return the thinking characters of a starved reply: the output cap cut it in its thinking.

    A provider can leave the text of the thinking out, so a reply of nothing but thinking blocks is
    starved at 0 characters too. One that the cap cut in its text or in a tool call is not starved.

    Args:
        resp: The provider response.

    Returns:
        The count, which tells a starved reasoner from a model that gave up; None for any other
        reply.
    """
    if provider_types.cut_by(resp.stop_reason) != "output_cap" or resp.output_tokens <= 0:
        return None
    if resp.cut_call or (resp.text or "").strip():
        return None
    content = (resp.raw or {}).get("content")
    if not json_shape.is_array(content):
        return None
    blocks = [block for block in content if json_shape.is_object(block)]
    chars = sum(
        len(str(block.get("thinking") or "")) for block in blocks if block.get("type") == "thinking"
    )
    only_thinking = len(blocks) == len(content) and all(
        block.get("type") in ("redacted_thinking", "thinking") for block in blocks
    )
    return chars if chars or (content and only_thinking) else None


# The registry belongs to one execution, not a dispatcher or a process-global model cache.
MediaRejections = dict[kinds.ModelRoute, set[Literal["image", "document"]]]
# Why a route refuses media, by `MediaInputError.reason`.
_REFUSAL_DETAIL = {
    "unsupported": "{modality} input is unsupported",
    "invalid": "the provider rejected the {modality} as malformed",
    "too_large": "the {modality} exceeds the provider's size limit",
}


@dataclasses.dataclass(frozen=True, slots=True)
class MediaRecovery:
    """Bind listing facts and execution-local rejections to the calling route."""

    capabilities: media.InputCapabilities
    unsupported: set[Literal["image", "document"]] = dataclasses.field(default_factory=set)

    append_only: bool = False

    def replace(
        self,
        conversation: loop_conversation.Conversation,
        rejected: provider_types.MediaInputError | None,
        emit: Callable[..., None] | None,
    ) -> bool:
        """Replace affected canonical attachments and record refusal by provider tool-call ID.

        Args:
            conversation: The calling role's history.
            rejected: The recognized rejection, or None to apply known capability facts.
            emit: The journal emitter, when present.

        Returns:
            Whether any attachment was replaced.
        """
        changed = False
        messages = conversation.messages
        start = (
            next(
                (
                    i + 1
                    for i in reversed(range(len(messages)))
                    if isinstance(messages[i], loop_conversation.AssistantMessage)
                ),
                0,
            )
            if self.append_only
            else 0
        )

        def why(modality: Literal["image", "document"], call_id: str) -> str:
            """Return the reason the route refuses this media, or "" when it takes it."""
            if rejected is not None:
                named = not rejected.call_ids or call_id in rejected.call_ids
                return rejected.reason if modality == rejected.modality and named else ""
            known = modality in self.unsupported
            return (
                "unsupported"
                if known or getattr(self.capabilities, modality) == "unsupported"
                else ""
            )

        for mi, message in enumerate(messages[start:], start=start):
            if not isinstance(message, loop_conversation.UserMessage):
                continue
            for ii, item in enumerate(message.items):
                if isinstance(item, loop_conversation.Notice):
                    changed |= self._refuse_operator_images(
                        conversation, mi, ii, why("image", ""), emit
                    )
                    continue
                refusals: dict[int, str] = {}
                for i, attachment in enumerate(item.attachments):
                    modality = attachment.modality
                    reason = why(modality, item.tool_use_id)
                    if not reason:
                        continue
                    detail = _REFUSAL_DETAIL[reason].format(modality=modality)
                    refusal = (
                        f"Cannot deliver {modality} {attachment.source_label!r} to "
                        f"{self.capabilities.route.spec}: {detail}."
                    )
                    refusals[i] = (
                        refusal
                        if item.for_call.name == "read_file"
                        else f"{self.capabilities.route.spec}: {detail}"
                    )
                    if reason == "unsupported":
                        self.unsupported.add(modality)
                    if emit is not None:
                        emit(
                            journal_tools.MediaRefused(
                                provider_tool_call_id=item.tool_use_id,
                                route=self.capabilities.route.spec,
                                reason=reason,
                                text=refusal,
                                attachment=attachment.metadata(),
                            )
                        )
                if refusals:
                    conversation.refuse_attachments(mi, ii, item, refusals)
                    changed = True
        return changed

    def _refuse_operator_images(
        self,
        conversation: loop_conversation.Conversation,
        message_idx: int,
        item_idx: int,
        reason: str,
        emit: Callable[..., None] | None,
    ) -> bool:
        """Replace a notice's images with the route's refusal, in words the model reads.

        Args:
            conversation: The calling role's history.
            message_idx: The user message's index.
            item_idx: The notice's index in the message.
            reason: Why the route refuses an image, or "" when it takes one.
            emit: The journal emitter, when present.

        Returns:
            Whether any image was replaced.
        """
        if not reason:
            return False
        route = self.capabilities.route.spec
        detail = f"{route}: {_REFUSAL_DETAIL[reason].format(modality='image')}"
        message = conversation.messages[message_idx]
        assert isinstance(message, loop_conversation.UserMessage)
        notice = message.items[item_idx]
        assert isinstance(notice, loop_conversation.Notice)
        images = notice.images
        lines = conversation.drop_notice_images(message_idx, item_idx, lambda _image: detail)
        if reason == "unsupported" and lines:
            self.unsupported.add("image")
        if emit is not None:
            for image, line in zip(images, lines, strict=True):
                emit(
                    journal_tools.MediaRefused(
                        provider_tool_call_id="",
                        route=route,
                        reason=reason,
                        text=line,
                        attachment=image.metadata(),
                    )
                )
        return bool(lines)


def call_with_media_recovery(
    send: Callable[[list[dict[str, Any]]], provider_types.ProviderResponse],
    conversation: loop_conversation.Conversation,
    recovery: MediaRecovery,
    *,
    origins: bool = False,
    emit: Callable[..., None] | None = None,
    changed: Callable[[], None] | None = None,
) -> provider_types.ProviderResponse:
    """Apply known refusals and retry one recognized rejection without rerunning tools.

    Args:
        send: The provider call, including its ordinary transient-error policy.
        conversation: The canonical history, never a copy reconstructed from wire data.
        recovery: Facts and rejections for this role's resolved route.
        origins: Whether the request says who delivered each text, for a provider that reads it.
        emit: The journal emitter, when present.
        changed: Saves canonical history after a refusal, when present.

    Returns:
        The provider's response to the first request or its single media-free retry.

    Raises:
        ProviderError: An unrelated rejection or a failed retry.
        MediaInputError: No affected attachment, or a rejected text-only retry.
    """
    limited = conversation.limit_attachments(append_only=recovery.append_only)
    for call_id, reason in limited:
        if emit is not None:
            emit(journal_tools.MediaRefused(provider_tool_call_id=call_id, reason=reason))
    if (recovery.replace(conversation, None, emit) or limited) and changed is not None:
        changed()
    try:
        return send(conversation.to_wire(origins=origins))
    except provider_types.MediaInputError as exc:
        if not recovery.replace(conversation, exc, emit):
            raise
        if changed is not None:
            changed()
    return send(conversation.to_wire(origins=origins))


@dataclasses.dataclass(frozen=True, slots=True)
class CallSettings:
    """Hold the worker call's knobs.

    Attributes:
        retry_count: Retries of a transient provider error; 0 disables retrying.
            The defaults wait 405 to 810 s in all, ten minutes on average.
        retry_delay_s: The first backoff delay, doubled per attempt with full jitter.
        retry_max_delay_s: The backoff cap.
        temperature: The sampling temperature for every call; None leaves each provider its own.
        per_call_max_tokens: One turn's output cap on a provider that says no maximum, sized for
            reasoning plus a tool call.
        metric_task_max_tokens: The output cap on a metric run, whose single-turn edits are large,
            where the model list gives none.
        output_cap_setting: The config key that sets the route's output cap; "" without one.
    """

    retry_count: int = 30
    retry_delay_s: float = 2.0
    retry_max_delay_s: float = 30.0
    temperature: float | None = None
    per_call_max_tokens: int = 16384
    metric_task_max_tokens: int = 65536
    output_cap_setting: str = ""


@dataclasses.dataclass(slots=True)
class CallCounter:
    """Count one execution's provider attempts and their output.

    Attributes:
        attempts: The attempts made, retries and media-free retries included.
        output_tokens: The output tokens of every response returned.
        request_started: The monotonic start of the last worker attempt.
    """

    attempts: int = 0
    output_tokens: int = 0
    request_started: float = 0.0


@dataclasses.dataclass(frozen=True, slots=True)
class ProviderCaller:
    """Call the provider with at most `retry_count + 1` attempts.

    A transient `ProviderError` backs off with full jitter, waiting at least the upstream
    Retry-After. A permanent error or a repeated long cut ends the call.
    An empty tool-call response is re-asked
    after a short delay within the first `EMPTY_TOOL_CALL_ATTEMPTS` attempts, and the last
    empty one is returned for the went-quiet handler. An abort, an interrupt and
    `BudgetExceededError` are never retried. An operator stop or steer ends a wait between
    attempts as it ends a call.

    Attributes:
        provider: The provider called.
        retry_count: Retries of a transient error.
        retry_delay_s: The first backoff delay.
        retry_max_delay_s: The backoff cap.
        temperature: The sampling temperature, None for the provider's default.
        should_abort: Whether an operator stop is pending.
        should_interrupt: Whether an operator steer is pending.
        log: The run's text logger.
        emit: The run's event emitter.
        counter: The attempts made so far, shared by every call of the execution.
    """

    provider: provider_calls.Provider
    retry_count: int
    retry_delay_s: float
    retry_max_delay_s: float
    temperature: float | None
    should_abort: Callable[[], bool]
    should_interrupt: Callable[[], bool]
    log: Callable[[str], None]
    emit: Callable[..., None]
    counter: CallCounter = dataclasses.field(default_factory=CallCounter)

    def call(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[provider_types.ToolDefinition],
        max_tokens: int,
        *,
        compaction: provider_types.CompactionRequest | None = None,
        initiator: str = "agent",
        call_context: kinds.CallContext | None = None,
        web_search: bool = False,
    ) -> provider_types.ProviderResponse:
        """Call the provider under the retry.

        Args:
            system: The system prompt.
            messages: The conversation.
            tools: The tool definitions.
            max_tokens: The output cap.
            compaction: A supported endpoint operation, omitted on ordinary calls.
            initiator: `user` when the latest input is the operator's, else `agent`; every
                attempt of this logical call carries it.
            call_context: The logical call's identity, shared by every attempt; a fresh one
                when the caller names none.
            web_search: Whether the call offers the provider's hosted web search; a call
                that does not names nothing to the provider.

        Returns:
            The first usable response, or the last empty one.

        Raises:
            ProviderError: A permanent error, a transient one after the last attempt, or a
                call past the ceiling.
            MediaInputError: A recognized rejection handled by the canonical-history recovery.
            RequestTooLongError: The provider refused the length of the request.
            ProviderAborted: An operator stop.
            ProviderInterrupted: An operator steer.
        """
        options: dict[str, Any] = {"compaction": compaction} if compaction is not None else {}
        if web_search:
            options["web_search"] = True
        attempts = max(1, self.retry_count + 1)
        attempt = 1
        cuts: list[float] = []
        # One logical call: its retries share the call id, each attempt with its own request id.
        call_context = call_context or kinds.CallContext()
        context = request_headers.RequestContext.initiated_by(initiator, call_context=call_context)
        while True:
            context = dataclasses.replace(context, attempt=attempt, attempts=attempts)
            self.counter.attempts += 1
            started = time.monotonic()
            try:
                if not isinstance(compaction, provider_types.Summarize):
                    self.counter.request_started = started
                resp = self.provider.call(
                    system=system,
                    messages=messages,
                    tools=tools,
                    max_tokens=max_tokens,
                    temperature=self.temperature,
                    should_abort=self.should_abort,
                    should_interrupt=self.should_interrupt,
                    context=context,
                    **options,
                )
            except (
                provider_types.ProviderAborted,
                provider_types.ProviderInterrupted,
                provider_types.MediaInputError,
                provider_types.RequestTooLongError,
            ):
                raise  # The turn handles these, never the retry loop.
            except provider_types.ProviderError as exc:
                elapsed = time.monotonic() - started
                if is_permanent(exc):
                    self.log(
                        f"LOOP: provider error {exc.status_code or 'fatal'} is permanent;"
                        " not retrying"
                    )
                    self.emit(
                        journal_model.ProviderFatal(
                            status_code=exc.status_code, error=str(exc)[:200]
                        )
                    )
                    raise
                if self._ends_call(exc, context, elapsed, cuts):
                    exc.attempts = attempt
                    raise
                delay = self._backoff(attempt, exc.retry_after_s)
                error = f"after {elapsed:.0f} s: {exc}"
                self.log(
                    f"LOOP: provider error attempt {attempt}/{attempts} {error}"
                    f" - retrying in {delay:.2f}s"
                )
                self.emit(
                    journal_model.ProviderRetry(attempt=attempt, error=error[:200], delay_s=delay)
                )
                serving, usage = exc.serving, exc.usage
            else:
                self.counter.output_tokens += resp.output_tokens
                if isinstance(compaction, provider_types.Summarize) or settles_call(resp, context):
                    return resp
                # Model flakiness, not rate limiting: a short fixed delay.
                delay = min(self.retry_delay_s, 1.0) * random.uniform(0.5, 1.0)  # noqa: S311
                self.log(
                    f"LOOP: empty tool-call response attempt {attempt}"
                    f"/{min(attempts, EMPTY_TOOL_CALL_ATTEMPTS)}"
                    f" (stop_reason={resp.stop_reason!r}, no tool_use/text);"
                    f" retrying in {delay:.2f}s"
                )
                self.emit(
                    journal_model.ProviderEmptyToolCallRetry(
                        attempt=attempt,
                        stop_reason=resp.stop_reason,
                    )
                )
                serving, usage = resp.serving, resp.usage
            try:
                self._wait(delay)
            except (provider_types.ProviderAborted, provider_types.ProviderInterrupted) as stopped:
                self._record_stop(call_context, stopped, serving, usage)
                raise
            attempt += 1

    def _ends_call(
        self,
        exc: provider_types.ProviderError,
        context: request_headers.RequestContext,
        elapsed: float,
        cuts: list[float],
    ) -> bool:
        """Check for repeated failures without an HTTP status, excluding agent6's idle stops.

        Args:
            exc: The provider error for this attempt.
            context: The attempt's request context.
            elapsed: The attempt's duration in seconds.
            cuts: Durations of qualifying attempts in seconds.

        Returns:
            Whether the attempt exhausted retries or repeated a long failure.
        """
        closed = closes_call(exc, context)
        if isinstance(exc, provider_types.ProviderIdleError):
            return closed
        if exc.status_code is not None or elapsed < CUT_MIN_SECONDS:
            return closed
        for earlier in cuts:
            if abs(earlier - elapsed) <= CUT_TOLERANCE_SECONDS:
                exc.args = (
                    f"two attempts failed without an HTTP status after {earlier:.0f} s"
                    f" and {elapsed:.0f} s; a failure that repeats at the same length"
                    f" is not retried: {exc}",
                )
                # The provider already settled the last allowed attempt.
                if not closed:
                    assert context.call_context is not None
                    self._record_stop(context.call_context, exc, exc.serving, exc.usage)
                return True
        cuts.append(elapsed)
        return closed

    def _record_stop(
        self,
        call_context: kinds.CallContext,
        reason: provider_types.ProviderError,
        serving: kinds.Serving,
        usage: provider_types.ProviderUsage | None,
    ) -> None:
        """Settle a call after the provider recorded an attempt expecting another retry."""
        record = getattr(self.provider, "record_stopped_call", None)
        if callable(record):
            record(call_context, reason, serving, usage)

    def _wait(self, delay: float) -> None:
        """Wait out the delay before the next attempt, polling for an operator stop or steer.

        Args:
            delay: The wait in seconds.

        Raises:
            ProviderAborted: An operator stop.
            ProviderInterrupted: An operator steer.
        """
        while True:
            if self.should_abort():
                raise provider_types.ProviderAborted("run stopped by operator")
            if self.should_interrupt():
                raise provider_types.ProviderInterrupted("steer requested during a retry wait")
            if delay <= 0:
                return
            tick = min(delay, RETRY_WAIT_TICK_S)
            time.sleep(tick)
            delay -= tick

    def _backoff(self, attempt: int, retry_after_s: float | None) -> float:
        """Return the delay before the next attempt.

        Exponential with full jitter floored at half, capped at `retry_max_delay_s`, and never
        shorter than the upstream Retry-After capped at `RETRY_AFTER_CEILING_S`.

        Args:
            attempt: The attempt that failed, from 1.
            retry_after_s: The upstream Retry-After hint, when any.

        Returns:
            The delay in seconds.
        """
        capped = min(self.retry_delay_s * 2 ** (attempt - 1), self.retry_max_delay_s)
        delay = capped * random.uniform(0.5, 1.0)  # noqa: S311
        if retry_after_s is not None:
            delay = max(delay, min(retry_after_s, RETRY_AFTER_CEILING_S))
        return delay


__all__ = [
    "EMPTY_TOOL_CALL_ATTEMPTS",
    "NON_RETRYABLE_HTTP_STATUSES",
    "RETRY_AFTER_CEILING_S",
    "RETRY_WAIT_TICK_S",
    "TOOL_CALL_STOP_REASONS",
    "CallCounter",
    "ProviderCaller",
    "is_empty_tool_call_response",
    "provider_error_hint",
    "reasoning_starvation",
]
