# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The provider for any endpoint speaking the OpenAI Chat Completions API.

OpenAI, OpenRouter, Ollama, vLLM, LM Studio, llama.cpp's server, Moonshot and
DeepSeek. The transport and the SSE lifecycle are shared with the Anthropic
provider. Anthropic content blocks are agent6's internal shape; the translation
both ways lives in `openai_messages` and `openai_parse`. `cache_control` markers
are dropped (this wire caches server-side), and reasoning is the
`reasoning_effort` knob from `[models.<role>].effort`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
from collections.abc import Callable
from typing import Any

import httpx2

from agent6 import budget as agent6_budget
from agent6 import json_input, json_shape, kinds
from agent6.config import provider_config
from agent6.providers import (
    openai_messages,
    openai_parse,
    provider_types,
    request_headers,
    stream_lifecycle,
    transport,
    wire,
)

ENDPOINT_COMPACTION = provider_types.EndpointCompaction()

OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MAX_TOKENS = 8192
# The `extra_body` key that sets the output cap; `_adapt_body_for_400` renames it where asked.
OUTPUT_CAP_KEY = "max_tokens"

# Reasoning tokens count against `max_tokens`; below this floor they starve the answer.
REASONING_MODEL_MIN_MAX_TOKENS = 32768
_REASONING_MODEL_HINTS: tuple[str, ...] = (
    "thinking",
    "reasoning",
    "deepseek-r1",
    "qwq",
    "o1-",
    "o3-",
    "o4-",
    # Families that reason without saying so in the name.
    "kimi-k",
    "minimax-m2",
    "nemotron",
    "glm",
)


def _require_metered_usage(usage: object, *, source: str) -> None:
    """Refuse a budgeted call whose usage cannot be metered.

    A gateway with usage tracking off returns `prompt_tokens: 0`, so presence is
    not enough; the total input is never 0 for a real call, so it must be positive.

    Args:
        usage: The response's `usage` value.
        source: The name that leads the error.

    Raises:
        UnreportedUsageError: No positive input usage (retryable: a usage-less reply is a
            gateway integrity failure, and a permanent class would let one mangled
            stream end a budgeted run).
    """
    if not provider_types.has_input_tokens(usage, "prompt_tokens"):
        raise provider_types.UnreportedUsageError(
            f"{source} reported no usage input tokens (usage.prompt_tokens missing or 0); "
            "budgeted runs require provider usage accounting"
        )


def _is_reasoning_model(model: str) -> bool:
    """Return whether the model reasons in a separate channel.

    This set gates the effort default, a measured behaviour, so it stays the
    measured families; the token floor matches more broadly.

    Args:
        model: The model id.

    Returns:
        True when the id contains a `_REASONING_MODEL_HINTS` entry, ignoring case.
    """
    lowered = model.lower()
    return any(hint in lowered for hint in _REASONING_MODEL_HINTS)


# Aliases that get the token floor but not the effort default (the floor changes no behaviour).
_REASONING_FLOOR_ONLY_HINTS: tuple[str, ...] = ("kimi-latest",)


def _needs_reasoning_headroom(model: str) -> bool:
    """Return whether the model gets the `max_tokens` floor; a false positive costs nothing."""
    lowered = model.lower()
    return (
        _is_reasoning_model(model)
        or _is_openai_direct_reasoning_model(model)
        or any(h in lowered for h in _REASONING_FLOOR_ONLY_HINTS)
    )


# OpenAI's own reasoning families, which on api.openai.com reject `max_tokens`.
_OPENAI_DIRECT_REASONING_PREFIXES: tuple[str, ...] = ("o1", "o3", "o4", "gpt-5")


def _is_openai_direct_reasoning_model(model: str) -> bool:
    """Return whether the model is one of OpenAI's own reasoning families."""
    lowered = model.lower()
    return any(
        lowered == p or lowered.startswith(p + "-") for p in _OPENAI_DIRECT_REASONING_PREFIXES
    )


def sent_reasoning_effort(
    model: str, configured: str | None, *, direct_openai: bool = False
) -> str | None:
    """Resolve the reasoning effort a call sends; the one owner of the rule `config show` prints.

    Args:
        model: The model id.
        configured: The role's `effort` or a per-call override; None takes the model default.
        direct_openai: Whether the request targets api.openai.com.

    Returns:
        The explicit level, the model's default, or None to omit the knob.
    """
    if configured is not None:
        return configured
    if _is_reasoning_model(model) or (direct_openai and _is_openai_direct_reasoning_model(model)):
        return "low"
    return None


@dataclasses.dataclass(frozen=True, slots=True)
class OpenAIProvider:
    """The Chat Completions provider, constructed once per run.

    Attributes:
        api_key: The static credential; "" sends no auth header (a local endpoint).
        model: The model id.
        base_url: The endpoint's base URL.
        deployment: The URL profile.
        auth_style: The auth header style: `bearer`, `api_key_header` (Azure) or `none`.
        extra_headers: The entry's extra headers, rendered per request.
        extra_body: Operator body keys merged last, as `wire.merge_extra_body` merges them.
        extra_query: Operator query parameters (Azure's `api-version`).
        timeout_s: The read budget in seconds.
        stream_limits: The silences after which the idle watchdog ends a reply.
        auth_observer: Receives settled authentication outcomes; None observes nothing.
        retry_observer: Records the output cap retry when the endpoint requires another spelling.
        transcript_sink: Where each round-trip is recorded.
        provider_name: The configured provider entry; empty for an unnamed direct client.
        setting_keys: The typed keys to name on a sampling refusal.
        budget: The run's tracker; None skips metering.
        reasoning_effort: The role's effort; a per-call argument takes precedence.
        credential: A short-lived bearer source; a 401 or 403 re-mints it once.
    """

    api_key: str
    model: str
    base_url: str = OPENAI_DEFAULT_BASE_URL
    deployment: wire.Deployment = "direct"
    auth_style: wire.AuthStyle = "bearer"
    extra_headers: request_headers.HeaderSet = dataclasses.field(
        default_factory=request_headers.HeaderSet
    )
    extra_body: dict[str, Any] = dataclasses.field(default_factory=dict)
    extra_query: dict[str, str] = dataclasses.field(default_factory=dict)
    timeout_s: float = 120.0
    stream_limits: kinds.StreamLimits = dataclasses.field(default_factory=kinds.StreamLimits)
    transcript_sink: provider_types.TranscriptRecorder | None = None
    auth_observer: provider_types.AuthObserver | None = None
    retry_observer: Callable[[str], None] | None = dataclasses.field(default=None, kw_only=True)
    budget: agent6_budget.BudgetTracker | None = None
    provider_name: str = ""
    setting_keys: transport.SettingKeys = dataclasses.field(
        default_factory=transport.SettingKeys, kw_only=True
    )
    reasoning_effort: str | None = None
    service_tier: str | None = None
    credential: provider_types.BearerCredential | None = None
    # An Azure deployment's name does not say which spelling the endpoint accepts.
    _use_max_completion_tokens: list[bool] = dataclasses.field(default_factory=lambda: [False])

    @property
    def endpoint(self) -> str:
        """The direct chat completions URL."""
        return self.base_url.rstrip("/") + "/chat/completions"

    def _adapt_body_for_400(self, status: int | None, text: str, body: dict[str, Any]) -> bool:
        """Rewrite the body for a parameter-rejection 400 and latch the adaptation.

        Args:
            status: The HTTP status.
            text: The error text.
            body: The request body, rewritten in place.

        Returns:
            Whether the body was adapted, so the transport retries once.
        """
        if status != 400:
            return False
        if "max_tokens" in body and "max_completion_tokens" in (text or ""):
            # The output cap has no config key: keep agent6's value and change only the spelling.
            self._use_max_completion_tokens[0] = True
            body["max_completion_tokens"] = body.pop("max_tokens")
            if self.retry_observer is not None:
                self.retry_observer(
                    "HTTP 400: retrying with max_completion_tokens instead of max_tokens"
                )
            return True
        return False

    def _build_headers(self, token: str, facts: request_headers.RequestFacts) -> dict[str, str]:
        """Return one attempt's request headers, built from its token and the request's facts."""
        headers: dict[str, str] = {"content-type": "application/json"}
        authed = wire.auth_header(self.auth_style, token)
        if authed is not None:
            headers[authed[0]] = authed[1]
        headers.update(self.extra_headers.render(facts))
        return headers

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
    ) -> provider_types.ProviderResponse:
        """Make one Chat Completions call, streaming when a delta callback is set.

        Args:
            system: The system prompt.
            messages: The conversation in Anthropic shape.
            tools: The tool definitions shown to the model.
            tool_choice: `none` forbids tool calls without removing their definitions.
            max_tokens: The output cap; lifted to the reasoning floor for a reasoning model.
            temperature: The sampling temperature, omitted when unset.
            extended_thinking: Ignored; this wire has no equivalent of a thinking budget.
            reasoning_effort: A per-call effort over the provider's own.
            text_delta_callback: Receives visible text as it streams.
            thinking_delta_callback: Receives reasoning text as it streams.
            should_abort: Polled during a stream; True abandons the turn.
            should_interrupt: Polled during a stream; True ends the turn to steer.
            compaction: The history operation on a supporting endpoint.
            context: The application's context for the call; None outside a conversation.

        Returns:
            The parsed response.

        Raises:
            ProviderError: The run is over budget, or the call failed.
        """
        del extended_thinking
        if self.budget is not None:
            self.budget.check()

        oai_messages = openai_messages.anthropic_to_openai_messages(system, messages)

        effective_max_tokens = max_tokens
        if (
            _needs_reasoning_headroom(self.model)
            and effective_max_tokens < REASONING_MODEL_MIN_MAX_TOKENS
        ):
            effective_max_tokens = REASONING_MODEL_MIN_MAX_TOKENS

        streaming = text_delta_callback is not None or thinking_delta_callback is not None
        url, model_in_body = wire.request_url(
            backend="openai",
            deployment=self.deployment,
            base_url=self.base_url,
            model=self.model,
            streaming=streaming,
            extra_query=self.extra_query,
        )
        # Only api.openai.com's own reasoning models reject `max_tokens`.
        is_openai_direct = provider_config.is_openai_direct(self.base_url, self.deployment)
        is_openai_direct_reasoning = is_openai_direct and _is_openai_direct_reasoning_model(
            self.model
        )
        taken = wire.taken_settings("openai", self.extra_body)
        body: dict[str, Any] = {"messages": oai_messages}
        if "output_cap" not in taken:
            completion = is_openai_direct_reasoning or self._use_max_completion_tokens[0]
            body["max_completion_tokens" if completion else "max_tokens"] = effective_max_tokens
        if model_in_body:
            body["model"] = self.model
        configured = reasoning_effort if reasoning_effort is not None else self.reasoning_effort
        effort = sent_reasoning_effort(self.model, configured, direct_openai=is_openai_direct)
        if effort is not None and "effort" not in taken:
            if is_openai_direct_reasoning or (
                configured is not None and (is_openai_direct or self.deployment == "azure")
            ):
                body["reasoning_effort"] = "none" if effort == "off" else effort
            elif effort == "off":
                body["reasoning"] = {"enabled": False}
            else:
                body["reasoning"] = {"effort": effort}
        if temperature is not None and "temperature" not in taken:
            body["temperature"] = temperature
        if tools:
            body["tools"] = openai_messages.tools_to_openai(tools)
        if tool_choice == "none":
            body["tool_choice"] = tool_choice
        if self.service_tier is not None:
            body["service_tier"] = self.service_tier
        wire.merge_extra_body(body, self.extra_body)
        # When calls are forbidden, a reply can quote visible tools without calling them.
        tool_schemas = (
            {t.name: t.input_schema for t in tools} if tools and tool_choice == "auto" else {}
        )
        tool_names = frozenset(tool_schemas)

        # Streaming is the only reliable path through a gateway whose heartbeats corrupt a body.
        return transport.ProviderCall(
            api_label="OpenAI",
            backend="openai",
            url=url,
            body=body,
            timeout_s=self.timeout_s,
            api_key=self.api_key,
            credential=self.credential,
            auth_observer=self.auth_observer,
            settings=self.setting_keys.sent(context, taken, effort=effort, temperature=temperature),
            transcript_sink=self.transcript_sink,
            budget=self.budget,
            route=kinds.ModelRoute(self.provider_name, self.model),
            facts=request_headers.call_facts(
                self.model, request_headers.openai_body_facts(body), context
            ),
            build_headers=self._build_headers,
            adapt_400=self._adapt_body_for_400,
            adapt_attempts=int("max_tokens" in body),
            require_metered=lambda data: _require_metered_usage(
                data.get("usage"), source="OpenAI response"
            ),
            parse=lambda data: openai_parse.parse_response(
                data, tool_names=tool_names, tool_schemas=tool_schemas
            ),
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
                    tool_names=tool_names,
                    tool_schemas=tool_schemas,
                )
            )
            if streaming
            else None,
        ).run()

    def _call_streaming(  # noqa: C901, PLR0915  # one streaming state machine; a split hides the event order
        self,
        *,
        url: str,
        headers: dict[str, str],
        facts: request_headers.RequestFacts,
        body: dict[str, Any],
        text_delta_callback: Callable[[str], None] | None = None,
        thinking_delta_callback: Callable[[str], None] | None = None,
        should_abort: Callable[[], bool] | None = None,
        should_interrupt: Callable[[], bool] | None = None,
        tool_names: frozenset[str] = frozenset(),
        tool_schemas: dict[str, dict[str, Any]] | None = None,
    ) -> provider_types.ProviderResponse:
        """Make the call over SSE; this method owns the Chat Completions event shape.

        Each frame is one `data:` JSON object whose `choices[0].delta` carries text,
        reasoning (`reasoning_content` or `reasoning`) or indexed `tool_calls` whose
        arguments arrive in pieces; usage lands in a trailing chunk with empty
        `choices`, and `[DONE]` ends the stream.

        Args:
            url: The URL dialled.
            headers: The attempt's request headers.
            facts: The attempt's identity and call context.
            body: The request body.
            text_delta_callback: Receives visible text as it streams.
            thinking_delta_callback: Receives reasoning text as it streams.
            should_abort: Polled each watchdog tick; True abandons the turn.
            should_interrupt: Polled each watchdog tick; True ends the turn to steer.
            tool_names: The tools offered, guarding the recovery of a leaked call.
            tool_schemas: The offered tools' input schemas.

        Returns:
            The parsed response.

        Raises:
            ProviderError: A stream error frame, a malformed delta, a stream cut
                before its end, or missing usage on a budgeted run; what the cut
                turn already cost is recorded first.
        """
        body = dict(body)
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
        stream_headers = dict(headers)
        stream_headers["accept"] = "text/event-stream"

        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        # Keyed by the chunk's `index`; a call's id sometimes arrives late.
        tool_calls: dict[int, dict[str, Any]] = {}
        tool_arg_buf: dict[int, list[str]] = {}
        finish_reason = ""
        usage: dict[str, object] = {}
        # A stream ending with neither `[DONE]` nor a finish_reason was cut, not completed.
        done_seen = False

        call = stream_lifecycle.SseCall(
            api_label="OpenAI",
            backend="openai",
            url=url,
            headers=stream_headers,
            body=body,
            timeout_s=self.timeout_s,
            stream_limits=self.stream_limits,
            transcript_sink=self.transcript_sink,
            facts=facts,
            should_abort=should_abort,
            should_interrupt=should_interrupt,
        )

        def consume(resp: httpx2.Response, clock: stream_lifecycle.StreamClock) -> None:  # noqa: C901, PLR0912, PLR0915  # one streaming state machine; a split hides the event order
            """Read the stream's events into the accumulators.

            Args:
                resp: The open 2xx response.
                clock: The watchdog's idle clock; every event marks it, and the first
                    output ends prefill.

            Raises:
                ProviderError: A malformed delta or a stream error frame.
                KeyError: The stream sent an object instead of a choices array.
                TypeError: A numeric choices field or a tool call index that is a container.
            """
            nonlocal finish_reason, usage, done_seen
            # An empty role delta arrives at once, so output is marked on the first content token.
            for _event, data in stream_lifecycle.sse_events(resp):
                clock.mark_data()
                data_str = data.strip()
                if data_str == "[DONE]":
                    clock.exit_block()
                    done_seen = True
                    return
                if not data_str:
                    continue
                try:
                    evt = provider_types.required_mapping(
                        json_input.loads(data_str), "OpenAI stream event"
                    )
                except json.JSONDecodeError:
                    continue
                call.transcript.observe_serving(evt)
                # A gateway delivers an upstream error as a frame; its status keeps the retry class.
                err = evt.get("error")
                if json_shape.is_object(err):
                    call.record(status=0, response=data_str[:8192])
                    refusal = provider_types.response_error(
                        err,
                        f"OpenAI stream error: {transport.envelope_detail(err)}",
                        status_code=transport.envelope_status(err),
                        tier_refused=provider_types.refuses_service_tier(
                            err, transport.envelope_status(err)
                        ),
                    )
                    raise refusal
                evt_usage = evt.get("usage")
                if json_shape.is_object(evt_usage):
                    usage = evt_usage
                choices = evt.get("choices")
                if not choices or isinstance(choices, str):
                    continue
                if not json_shape.is_array(choices):
                    raise provider_types.ProviderError("OpenAI stream choices was not an array")
                choice = choices[0]
                if not json_shape.is_object(choice):
                    continue
                fr = choice.get("finish_reason")
                if fr is not None:
                    finish_reason = openai_parse.response_string(fr, "finish_reason")
                    clock.exit_block()
                delta = choice.get("delta")
                if not json_shape.is_object(delta):
                    continue
                content = delta.get("content")
                if content is not None and not isinstance(content, str):
                    raise provider_types.ProviderError(
                        "OpenAI response content delta was not a string"
                    )
                if isinstance(content, str) and content:
                    clock.mark_output()
                    clock.exit_block()
                    text_parts.append(content)
                    if text_delta_callback is not None:
                        with contextlib.suppress(Exception):
                            text_delta_callback(content)
                reasoning = delta.get("reasoning_content")
                if reasoning is None:
                    reasoning = delta.get("reasoning")
                if reasoning is not None and not isinstance(reasoning, str):
                    raise provider_types.ProviderError(
                        "OpenAI response reasoning delta was not a string"
                    )
                if isinstance(reasoning, str) and reasoning:
                    clock.mark_output()
                    if not content and fr is None:
                        clock.enter_block("mid-thinking")
                    reasoning_parts.append(reasoning)
                    if thinking_delta_callback is not None:
                        with contextlib.suppress(Exception):
                            thinking_delta_callback(reasoning)
                raw_tc = delta.get("tool_calls")
                if not json_shape.is_array(raw_tc):
                    continue
                if raw_tc:
                    clock.mark_output()
                    if fr is None:
                        clock.enter_block("mid-tool-call")
                for tc in raw_tc:
                    if not json_shape.is_object(tc):
                        continue
                    raw_idx = tc.get("index")
                    raw_id = tc.get("id")
                    if raw_id is not None and not isinstance(raw_id, str):
                        raise provider_types.ProviderError(
                            "OpenAI response tool_call.id delta was not a string"
                        )
                    tc_id = raw_id or ""
                    if raw_idx is not None:
                        try:
                            if not isinstance(raw_idx, (int, float, str)):
                                raise TypeError
                            idx = int(raw_idx)
                        except (TypeError, ValueError, OverflowError) as exc:
                            raise provider_types.ProviderError(
                                "OpenAI stream tool_call.index was not an integer"
                            ) from exc
                    elif tc_id and any(s["id"] == tc_id for s in tool_calls.values()):
                        idx = next(i for i, s in tool_calls.items() if s["id"] == tc_id)
                    elif tc_id and tool_calls:
                        # An indexless chunk with a new id opens its own slot rather than slot 0.
                        idx = max(tool_calls) + 1
                    else:
                        idx = max(tool_calls) if tool_calls else 0
                    slot = tool_calls.setdefault(
                        idx,
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if tc_id:
                        slot["id"] = tc_id
                    func = tc.get("function")
                    if func is None:
                        continue
                    if not json_shape.is_object(func):
                        raise provider_types.ProviderError(
                            "OpenAI response tool_call.function delta was not an object"
                        )
                    name = func.get("name")
                    if name is not None and not isinstance(name, str):
                        raise provider_types.ProviderError(
                            "OpenAI response tool_call.function.name delta was not a string"
                        )
                    if name:
                        slot["function"]["name"] = name
                    args_piece = func.get("arguments")
                    if args_piece is not None and not isinstance(args_piece, str):
                        raise provider_types.ProviderError(
                            "OpenAI response tool_call.function.arguments delta was not a string"
                        )
                    if args_piece:
                        tool_arg_buf.setdefault(idx, []).append(args_piece)

        def _record_billed(*, answered: bool = False) -> provider_types.ProviderUsage | None:
            """Record what the turn cost so far, through the one owner of the usage mapping.

            Args:
                answered: The model finished its answer.

            Returns:
                The parsed usage; None when the stream reported none.
            """
            route = kinds.ModelRoute(self.provider_name, self.model)
            if not usage:
                stream_lifecycle.record_billed_usage(
                    self.budget, route, input_tokens=0, output_tokens=0, answered=answered
                )
                return None
            billed = openai_parse.parse_response(
                {"choices": [], "usage": usage},
                tool_names=tool_names,
                tool_schemas=tool_schemas,
            )
            stream_lifecycle.record_billed_usage(
                self.budget,
                route,
                serving=call.transcript.serving,
                input_tokens=billed.input_tokens,
                output_tokens=billed.output_tokens,
                cache_read_tokens=billed.cache_read_tokens,
                cache_write_tokens=billed.cache_write_tokens,
                cost_usd=billed.cost_usd,
                answered=answered,
            )
            call.transcript.usage = billed.usage
            return billed.usage

        with call.recording():
            try:
                call.run(consume)
            except BaseException as exc:
                # A usage shape the parser refuses must not replace the reason the stream ended.
                with contextlib.suppress(provider_types.ProviderError):
                    billed_usage = _record_billed(answered=bool(finish_reason))
                    if isinstance(exc, provider_types.ProviderError):
                        exc.usage = billed_usage
                raise

            # A truncated turn returned as finished would read as the model going quiet.
            if not done_seen and not finish_reason:
                billed_usage = _record_billed()
                call.record(
                    status=0,
                    response="stream ended without [DONE] or finish_reason (truncated)",
                )
                raise provider_types.ProviderError(
                    f"OpenAI stream from {url} ended prematurely "
                    "(no [DONE], no finish_reason); upstream appears cut off.",
                    usage=billed_usage,
                )

            final_tool_calls: list[dict[str, Any]] = []
            for idx in sorted(tool_calls):
                slot = tool_calls[idx]
                args = "".join(tool_arg_buf.get(idx, []))
                slot["function"]["arguments"] = args
                final_tool_calls.append(slot)

            # The recorded body is read back as a transcript, so it carries the role.
            message: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
            if reasoning_parts:
                message["reasoning_content"] = "".join(reasoning_parts)
            if final_tool_calls:
                message["tool_calls"] = final_tool_calls

            synthesised: dict[str, Any] = {
                **call.transcript.serving.wire_fields(),
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": usage,
            }
            if self.budget is not None and not done_seen and not usage:
                # The usage chunk follows finish_reason, so a stream stopped between them was cut.
                _record_billed(answered=True)
                call.record(
                    status=0,
                    response="stream cut before its usage trailer (truncated)",
                )
                raise provider_types.ProviderError(
                    f"OpenAI stream from {url} was cut off before its usage trailer"
                    " (finish_reason seen, no [DONE], no usage); truncated response."
                )
            call.record(status=200, response=synthesised)
            try:
                if self.budget is not None:
                    _require_metered_usage(usage, source="OpenAI stream")
                parsed = openai_parse.parse_response(
                    synthesised, tool_names=tool_names, tool_schemas=tool_schemas
                )
            except provider_types.ProviderError as exc:
                with contextlib.suppress(provider_types.ProviderError):
                    exc.usage = _record_billed(answered=True)
                raise
            parsed = dataclasses.replace(parsed, serving=call.transcript.serving)
            transport.meter_completion(
                self.budget, kinds.ModelRoute(self.provider_name, self.model), parsed, "OpenAI"
            )
            call.transcript.usage = parsed.usage if usage else None
            return parsed
