"""Record model calls, provider requests and budget readings in the session journal."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

import pydantic

from agent6 import credit_usage
from agent6.sessions import journal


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


class BudgetTurn(journal.Event):
    """A turn's usage heartbeat before its model call."""

    TYPE: ClassVar[str] = "budget.turn"
    turn: int = pydantic.Field(description="The execution's turn number.")
    input_tokens: int = pydantic.Field(description="Input tokens consumed so far.")
    output_tokens: int = pydantic.Field(description="Output token count.")
    cache_read_tokens: int = pydantic.Field(description="Cached input tokens consumed so far.")
    cost_usd: float = pydantic.Field(description="USD cap reading before this turn's call.")


class BudgetUpdate(journal.Event):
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


class ModelAttempt(journal.Event):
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


class ModelCall(journal.Event):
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


class ModelReasoningStarvation(journal.Event):
    """Reasoning consumed a response without usable output."""

    TYPE: ClassVar[str] = "model.reasoning_starvation"
    turn: int = pydantic.Field(description="The execution's turn number.")
    reasoning_chars: int = pydantic.Field(description="Reasoning output length in characters.")
    output_tokens: int = pydantic.Field(description="Output token count.")
    stop_reason: str | None = pydantic.Field(
        default=None,
        description="The provider's response stop reason.",
    )


class ModelResult(journal.Event):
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
    last_prompt_tokens: int | None = pydantic.Field(
        default=None,
        description=(
            "The whole prompt of the call's last request in tokens, when the counts are the sum"
            " of two requests; absent otherwise."
        ),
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


def context_tokens(
    *,
    last_prompt_tokens: int | None,
    input_tokens: int | None,
    cache_read_tokens: int | None,
    cache_write_tokens: int | None,
) -> int:
    """Return how many tokens the context held after a model call, from the call's counts.

    Args:
        last_prompt_tokens: The prompt of the last of two requests; None or 0 when the other
            counts are one request's.
        input_tokens: The fresh input.
        cache_read_tokens: The input served from the cache.
        cache_write_tokens: The input written to the cache.

    Returns:
        The last request's whole prompt; 0 when unknown.
    """
    if last_prompt_tokens is not None and last_prompt_tokens > 0:
        return last_prompt_tokens
    return (input_tokens or 0) + (cache_read_tokens or 0) + (cache_write_tokens or 0)


class ModelTextDelta(journal.Event):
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


class ModelThinkingDelta(journal.Event):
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


class ModelWebSearch(journal.Event):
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


class ProviderAuth(journal.Event):
    """A provider credential refresh, exchange or recovery finished."""

    TYPE: ClassVar[str] = "provider.auth"
    provider: str = pydantic.Field(description="Configured provider name.")
    kind: str = pydantic.Field(description="The request or authentication operation kind.")
    outcome: str = pydantic.Field(description="The operation's outcome.")


class ProviderEmptyToolCallRetry(journal.Event):
    """A provider response with empty tool calls was retried."""

    TYPE: ClassVar[str] = "provider.empty_tool_call_retry"
    attempt: int = pydantic.Field(description="Retry attempt number.")
    stop_reason: str = pydantic.Field(description="The provider's response stop reason.")


class ProviderFatal(journal.Event):
    """A non-retryable provider error stopped the call."""

    TYPE: ClassVar[str] = "provider.fatal"
    status_code: int | None = pydantic.Field(
        default=None,
        description="HTTP status code when available.",
    )
    error: str = pydantic.Field(description="The failure diagnostic.")


class ProviderRequest(journal.Event):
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


class ProviderRetry(journal.Event):
    """A provider error prompted another attempt."""

    TYPE: ClassVar[str] = "provider.retry"
    attempt: int = pydantic.Field(description="Retry attempt number.")
    error: str = pydantic.Field(description="The failure diagnostic.")
    delay_s: float = pydantic.Field(
        description="Seconds agent6 waits before the next attempt; 0 when it retries at once."
    )
