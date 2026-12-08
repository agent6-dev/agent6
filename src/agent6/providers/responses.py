# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The generic Responses API adapter: `backend = "responses"` on a configured endpoint.

Ordinary configured authentication (a key, a token command or a configured issuer), JSON
or SSE, ordinary token accounting. The subscription profile lives in `chatgpt.py`; both
share `responses_codec` for the codec and the stream machine.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

import httpx2

from agent6 import budget as agent6_budget
from agent6 import kinds
from agent6.providers import (
    provider_types,
    request_headers,
    responses_codec,
    stream_lifecycle,
    transport,
    wire,
)

ENDPOINT_COMPACTION = provider_types.EndpointCompaction()

DEFAULT_MAX_TOKENS = 8192
_LABEL = "Responses"


def _require_usage(usage: object) -> None:
    """Refuse a budgeted call whose usage cannot be metered.

    Args:
        usage: The response's `usage` value.

    Raises:
        UnreportedUsageError: No positive `input_tokens` (retryable: a usage-less reply is a
            gateway integrity failure, and a permanent class would end a budgeted run).
    """
    total = usage.get("input_tokens") if isinstance(usage, Mapping) else None
    try:
        metered = int(total or 0) > 0
    except (TypeError, ValueError, OverflowError):
        metered = False
    if not metered:
        raise provider_types.UnreportedUsageError(
            f"{_LABEL} response carried no usage.input_tokens; budgeted runs require provider"
            " usage accounting"
        )


def _stream_error(evt: dict[str, Any]) -> provider_types.ProviderError:
    """Return the error a failure frame carries, classified."""
    return responses_codec.stream_error(evt, label=_LABEL)


@dataclasses.dataclass(frozen=True, slots=True)
class ResponsesProvider:
    """A provider speaking the Responses API to a configured endpoint.

    Attributes:
        api_key: The static credential; "" sends no auth header (a local endpoint).
        model: The model id, sent in the body.
        base_url: The endpoint's base URL; `/responses` is appended.
        auth_style: The auth header style: `bearer`, `api_key_header` or `none`.
        extra_headers: The entry's extra headers, rendered per request.
        extra_body: Operator body keys merged last, as `wire.merge_extra_body` merges them.
        extra_query: Operator query parameters.
        timeout_s: The read budget in seconds.
        auth_observer: Receives settled authentication outcomes; None observes nothing.
        transcript_sink: Where each round-trip is recorded; None records nothing.
        provider_name: The configured provider entry; empty for an unnamed direct client.
        budget: The run's tracker; None skips metering.
        reasoning_effort: The default effort; `off` sends `none`, None sends nothing.
        credential: A short-lived bearer source; a 401 re-mints it once.
    """

    api_key: str
    model: str
    base_url: str
    auth_style: wire.AuthStyle = "bearer"
    extra_headers: request_headers.HeaderSet = dataclasses.field(
        default_factory=request_headers.HeaderSet
    )
    extra_body: dict[str, Any] = dataclasses.field(default_factory=dict)
    extra_query: dict[str, str] = dataclasses.field(default_factory=dict)
    timeout_s: float = 600.0
    transcript_sink: provider_types.TranscriptRecorder | None = None
    auth_observer: provider_types.AuthObserver | None = None
    budget: agent6_budget.BudgetTracker | None = None
    provider_name: str = ""
    reasoning_effort: str | None = None
    service_tier: str | None = None
    credential: provider_types.BearerCredential | None = None
    # Latched on a 400 naming `temperature` so the rest of the run omits it; a list, since
    # the dataclass is frozen.
    _omit_temperature: list[bool] = dataclasses.field(default_factory=lambda: [False])

    @property
    def _route(self) -> str:
        """The route a reasoning item may be replayed to."""
        return responses_codec.replay_route("responses", self.base_url, self.model)

    def _build_headers(self, token: str, facts: request_headers.RequestFacts) -> dict[str, str]:
        """Return one attempt's request headers, built from its token and the request's facts."""
        headers: dict[str, str] = {"content-type": "application/json"}
        authed = wire.auth_header(self.auth_style, token)
        if authed is not None:
            headers[authed[0]] = authed[1]
        headers.update(self.extra_headers.render(facts))
        return headers

    def _adapt_body_for_400(self, status: int | None, text: str, body: dict[str, Any]) -> bool:
        """Drop `temperature` after a 400 naming it (a reasoning model); latch for the run.

        Args:
            status: The HTTP status.
            text: The error text.
            body: The request body, rewritten in place.

        Returns:
            Whether the body changed, so the call retries once.
        """
        if status == 400 and "temperature" in text and "temperature" in body:
            self._omit_temperature[0] = True
            body.pop("temperature", None)
            return True
        return False

    def _parse_response(self, data: dict[str, Any]) -> provider_types.ProviderResponse:
        """Parse a non-streaming response object.

        Args:
            data: The decoded 2xx body.

        Returns:
            The parsed response.

        Raises:
            ProviderError: The response failed or ended with an unknown status.
        """  # noqa: DOC501  # `_stream_error` builds the ProviderError named above
        status = str(data.get("status") or "completed")
        if status == "failed":
            raise _stream_error({"response": data})
        if status not in ("completed", "incomplete", "done"):
            raise provider_types.ProviderError(f"{_LABEL} response ended with status {status}")
        usage = data.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        output = data.get("output")
        parsed = responses_codec.parse_output_items(
            output if isinstance(output, list) else [],
            usage=usage,
            stop_reason=responses_codec.stop_reason_of(data, status),
            label=_LABEL,
            route=self._route,
        )
        return dataclasses.replace(parsed, cost_usd=provider_types.reported_cost(usage))

    def call(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[provider_types.ToolDefinition] | None = None,
        tool_choice: provider_types.ToolChoice = "auto",
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float | None = None,
        extended_thinking: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        text_delta_callback: Callable[[str], None] | None = None,
        thinking_delta_callback: Callable[[str], None] | None = None,
        should_abort: Callable[[], bool] | None = None,
        should_interrupt: Callable[[], bool] | None = None,
        compaction: provider_types.CompactionRequest | None = None,
        context: request_headers.RequestContext | None = None,
        web_search: bool = False,
    ) -> provider_types.ProviderResponse:
        """Make one Responses call, streaming when a delta callback is set.

        Args:
            system: The system prompt, sent as `instructions`.
            messages: The conversation in Anthropic shape.
            tools: The tool definitions shown to the model.
            tool_choice: `none` forbids tool calls without removing their definitions.
            max_tokens: The output cap, sent as `max_output_tokens`.
            temperature: The sampling temperature; dropped after the endpoint refuses it.
            extended_thinking: Ignored; this wire has no equivalent.
            reasoning_effort: A per-call effort over the provider's own.
            text_delta_callback: Receives visible text as it streams.
            thinking_delta_callback: Receives reasoning summaries and raw reasoning as they stream.
            should_abort: Polled during a stream; True abandons the turn.
            should_interrupt: Polled during a stream; True ends the turn to steer.
            compaction: The history operation on a supporting endpoint.
            context: The application's context for the call; None outside a conversation.
            web_search: Whether the call offers the provider's hosted web search.

        Returns:
            The parsed response.

        Raises:
            ProviderError: The run is over budget, or the call failed.
        """
        del extended_thinking
        if self.budget is not None:
            self.budget.check()
        url, _ = wire.request_url(
            backend="responses",
            deployment="direct",
            base_url=self.base_url,
            model=self.model,
            streaming=False,
            extra_query=self.extra_query,
        )
        body: dict[str, Any] = {
            "model": self.model,
            "instructions": system,
            "input": responses_codec.responses_input(messages, route=self._route),
            "tool_choice": tool_choice,
            "store": False,
            responses_codec.MAX_OUTPUT_TOKENS_FIELD: max_tokens,
            # The encrypted reasoning items replayed for continuity across tool calls.
            "include": ["reasoning.encrypted_content"],
        }
        if entries := responses_codec.tools_to_responses(tools or [], web_search=web_search):
            body["tools"] = entries
        taken = wire.taken_settings("responses", self.extra_body)
        effort = reasoning_effort if reasoning_effort is not None else self.reasoning_effort
        if reasoning := responses_codec.reasoning_table(
            effort, extra_body_effort="effort" in taken
        ):
            body["reasoning"] = reasoning
        if temperature is not None and "temperature" not in taken and not self._omit_temperature[0]:
            body["temperature"] = temperature
        if self.service_tier is not None:
            body["service_tier"] = self.service_tier
        wire.merge_extra_body(body, self.extra_body)
        streaming = text_delta_callback is not None or thinking_delta_callback is not None
        return transport.ProviderCall(
            api_label=_LABEL,
            backend="responses",
            url=url,
            body=body,
            timeout_s=self.timeout_s,
            api_key=self.api_key,
            credential=self.credential,
            auth_observer=self.auth_observer,
            transcript_sink=self.transcript_sink,
            budget=self.budget,
            route=kinds.ModelRoute(self.provider_name, self.model),
            facts=request_headers.call_facts(
                self.model, request_headers.responses_body_facts(body), context
            ),
            build_headers=self._build_headers,
            adapt_400=self._adapt_body_for_400,
            adapt_attempts=int("temperature" in body),
            require_metered=lambda data: _require_usage(data.get("usage")),
            parse=self._parse_response,
            stream=(
                lambda attempt_headers, facts: self._call_streaming(
                    url=url,
                    headers=attempt_headers,
                    facts=facts,
                    body=body,
                    text_delta_callback=text_delta_callback,
                    thinking_delta_callback=thinking_delta_callback,
                    should_abort=should_abort,
                    should_interrupt=should_interrupt,
                )
            )
            if streaming
            else None,
        ).run()

    def _call_streaming(
        self,
        *,
        url: str,
        headers: dict[str, str],
        facts: request_headers.RequestFacts,
        body: dict[str, Any],
        text_delta_callback: Callable[[str], None] | None,
        thinking_delta_callback: Callable[[str], None] | None,
        should_abort: Callable[[], bool] | None,
        should_interrupt: Callable[[], bool] | None,
    ) -> provider_types.ProviderResponse:
        """Make the call over SSE and book what it cost, finished or cut.

        Args:
            url: The URL dialled.
            headers: The attempt's request headers.
            facts: The attempt's identity and call context.
            body: The request body; `stream` is set on a copy.
            text_delta_callback: Receives visible text as it streams.
            thinking_delta_callback: Receives reasoning summaries and raw reasoning as they stream.
            should_abort: Polled each watchdog tick; True abandons the turn.
            should_interrupt: Polled each watchdog tick; True ends the turn to steer.

        Returns:
            The parsed response.

        Raises:
            ProviderError: A failed response, a stream cut before its terminal event, or
                missing usage on a budgeted run; what the cut turn already cost is
                recorded first.
        """
        body = {**body, "stream": True}
        stream_headers = {**headers, "accept": "text/event-stream"}
        state = responses_codec.ResponsesStreamState()
        call = stream_lifecycle.SseCall(
            api_label=_LABEL,
            backend="responses",
            url=url,
            headers=stream_headers,
            body=body,
            timeout_s=self.timeout_s,
            transcript_sink=self.transcript_sink,
            facts=facts,
            should_abort=should_abort,
            should_interrupt=should_interrupt,
        )

        def consume(resp: httpx2.Response, clock: stream_lifecycle.StreamClock) -> None:
            """Read the stream's events into the state."""
            responses_codec.consume_stream(
                call,
                resp,
                clock,
                state,
                label=_LABEL,
                error_of=_stream_error,
                text_delta_callback=text_delta_callback,
                thinking_delta_callback=thinking_delta_callback,
            )

        def record_billed(*, answered: bool = False) -> provider_types.ProviderUsage | None:
            """Record what the cut turn already cost.

            Args:
                answered: The stream finished its answer.

            Returns:
                The parsed usage; None when the stream reported none.
            """
            billed = responses_codec.parse_output_items(
                [], usage=state.usage, stop_reason="", label=_LABEL, route=self._route
            )
            cost = provider_types.reported_cost(state.usage)
            stream_lifecycle.record_billed_usage(
                self.budget,
                kinds.ModelRoute(self.provider_name, self.model),
                serving=call.transcript.serving,
                input_tokens=billed.input_tokens,
                output_tokens=billed.output_tokens,
                cache_read_tokens=billed.cache_read_tokens,
                cost_usd=cost,
                web_searches=len(responses_codec.web_searches(state.items)),
                answered=answered,
            )
            if not state.usage:
                return None
            call.transcript.usage = dataclasses.replace(billed.usage, cost_usd=cost)
            return call.transcript.usage

        with call.recording():
            try:
                call.run(consume)
                parsed = responses_codec.finish_stream(
                    state, call=call, url=url, label=_LABEL, route=self._route
                )
                parsed = dataclasses.replace(
                    parsed, cost_usd=provider_types.reported_cost(state.usage)
                )
                if self.budget is not None:
                    _require_usage(state.usage)
            except BaseException as exc:
                billed_usage = record_billed(
                    answered=isinstance(exc, provider_types.UnreportedUsageError)
                )
                if isinstance(exc, provider_types.ProviderError):
                    exc.usage = billed_usage
                raise
            transport.meter_completion(
                self.budget, kinds.ModelRoute(self.provider_name, self.model), parsed, _LABEL
            )
            call.transcript.usage = parsed.usage if state.usage else None
            return parsed
