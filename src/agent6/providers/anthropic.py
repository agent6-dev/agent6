# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The Anthropic Messages provider.

The transport and the SSE lifecycle are shared with the OpenAI provider; both use
httpx2 directly, with no SDK, for a smaller audit surface and a pinned URL. Prompt
caching rides the `cache_control` field on system and tool entries.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import re
from collections.abc import Callable
from typing import Any

import httpx2

from agent6 import budget as agent6_budget
from agent6 import json_input, json_shape, kinds
from agent6.providers import (
    anthropic_parse,
    provider_types,
    request_headers,
    stream_lifecycle,
    transport,
    wire,
)

ANTHROPIC_DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2023-06-01"
# Vertex carries the protocol version in the body, under its own value.
ANTHROPIC_VERTEX_VERSION = "vertex-2023-10-16"
DEFAULT_MAX_TOKENS = 8192
# The `extra_body` key that sets the output cap of an entry's requests.
OUTPUT_CAP_KEY = "max_tokens"
# The maximum without a model list: every Claude model on every platform accepts it.
UNLISTED_MAX_OUTPUT_TOKENS = 32_000
# One search per response: the budget check between calls then bounds the fee.
WEB_SEARCH_TOOL: dict[str, Any] = {
    "type": "web_search_20250305",
    "name": "web_search",
    "max_uses": 1,
}


def _anthropic_version(deployment: str) -> tuple[str, str]:
    """Return where the protocol version goes and its value.

    Direct sends the `anthropic-version` header; Vertex sends an `anthropic_version`
    body field with its own value.

    Args:
        deployment: The URL profile; every profile but "vertex" takes the header.

    Returns:
        "header" or "body", then the version.
    """
    if deployment == "vertex":
        return ("body", ANTHROPIC_VERTEX_VERSION)
    return ("header", ANTHROPIC_VERSION)


# The `budget_tokens` per effort level for models without adaptive thinking; the wire requires
# `budget_tokens < max_tokens`, so the call lifts `max_tokens` to leave room to answer.
_THINKING_BUDGET_TOKENS: dict[str, int] = {
    "low": 4096,
    "medium": 8192,
    "high": 16384,
}

# agent6 uses budget rules for these Claude models and assumes adaptive thinking for the rest.
_BUDGET_THINKING_MODELS = (
    "3-5-haiku",
    "3-5-sonnet",
    "3-7-sonnet",
    "3-haiku",
    "3-opus",
    "3-sonnet",
    "haiku-4-5",
    "opus-4",
    "opus-4-0",
    "opus-4-1",
    "opus-4-5",
    "sonnet-4",
    "sonnet-4-0",
    "sonnet-4-5",
)
# A one or two digit number after a name is a later version; a longer one is a date.
_BUDGET_THINKING = re.compile(
    rf"(?<!\d)(?:{'|'.join(_BUDGET_THINKING_MODELS)})(?!\d)(?!-\d{{1,2}}(?!\d))"
)
# A gateway can write generation 4 with the version first: `claude-4.5-sonnet`.
_VERSION_FIRST = re.compile(r"(?<!\d)(4(?:-\d{1,2})?)-(haiku|opus|sonnet)")
_CLAUDE_WORDS = ("claude", "fable", "haiku", "mythos", "opus", "sonnet")

_ENDPOINT_COMPACTION_MODELS = frozenset(
    {
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-haiku-5-5",
        "claude-mythos-5-1",
        "claude-mythos-5-2",
        "claude-opus-5-5",
        "claude-opus-5-6",
        "claude-sonnet-5-5",
    }
)
# Models that think on a request that names no `thinking`, so their history holds bound blocks.
_ALWAYS_THINKING_MODELS = frozenset({"claude-opus-5-6"})

# The words the vendor says to match in the refusal of a thinking block whose prefix changed.
_CHANGED_PREFIX = "The block is bound to a different conversation"
# The most characters of a refusal's reason that a journal row holds.
_REASON_CHARS = 800


def _model_id(model: str) -> str:
    """Return the model id without a direct or Vertex release date."""
    return re.sub(r"[-@][0-9]{8}$", "", model)


def endpoint_compaction(
    model: str, *, server_compaction: bool
) -> provider_types.EndpointCompaction:
    """Return the compaction operations enabled on this Messages route."""
    enabled = server_compaction and _model_id(model) in _ENDPOINT_COMPACTION_MODELS
    return provider_types.EndpointCompaction(clears_tool_results=enabled, writes_summary=enabled)


def _history_options(
    body: dict[str, Any], operation: provider_types.CompactionRequest | None
) -> tuple[str, ...]:
    """Set the Messages history options and return the betas they need.

    Args:
        body: The request after merging operator tuning.
        operation: The compaction operation, if any.

    Returns:
        Required beta headers, including the beta for replaying a summary.
    """
    betas: list[str] = []
    if isinstance(operation, provider_types.Summarize):
        body.pop("context_management", None)
        body["compaction"] = {"type": "summarize", "instructions": operation.instructions}
    elif isinstance(operation, provider_types.ClearToolResults):
        body["context_management"] = {
            "edits": [
                {
                    "type": "clear_tool_uses_20250919",
                    # The caller decided when: the smallest trigger applies the edit every time.
                    "trigger": {"type": "input_tokens", "value": 1},
                    "keep": {"type": "tool_uses", "value": operation.keep},
                    "exclude_tools": list(operation.exclude_tools),
                }
            ]
        }
        betas.append("context-management-2025-06-27")
    first = body["messages"][0].get("content")
    if isinstance(operation, provider_types.Summarize) or (
        json_shape.is_array(first)
        and first
        and provider_types.required_mapping(first[0], "Anthropic messages[0].content[0]").get(
            "type"
        )
        == "compaction"
    ):
        betas.append("compact-2026-09-04")
    return tuple(betas)


def _drop_bound_thinking(body: dict[str, Any]) -> bool:
    """Ask the API to drop each thinking block whose prefix changed instead of refusing.

    Args:
        body: The request after merging operator tuning. Its `thinking` is replaced, never edited:
            the old value can belong to `extra_body`.

    Returns:
        Whether the request changed. A behaviour the request already names stands, and so does
        thinking of a type the API takes no `block_binding` with.
    """
    thinking = body.get("thinking", {"type": "adaptive"})
    if not json_shape.is_object(thinking) or thinking.get("type") not in ("enabled", "adaptive"):
        return False
    binding = thinking.get("block_binding", {})
    if not json_shape.is_object(binding) or "prefix_mismatch_behavior" in binding:
        return False
    binding = {**binding, "prefix_mismatch_behavior": "drop_block"}
    body["thinking"] = {**thinking, "block_binding": binding}
    return True


def _binding_betas(body: dict[str, Any]) -> tuple[str, ...]:
    """Return the beta a request with `thinking.block_binding` needs, whoever set it."""
    thinking = body.get("thinking")
    bound = json_shape.is_object(thinking) and "block_binding" in thinking
    return ("thinking-binding-controls-2026-08-01",) if bound else ()


def _refusal_reason(text: str) -> str:
    """Return the message of an error body, else the text itself, a cut marked `…`."""
    try:
        body: object = json_input.loads(text)
    except json.JSONDecodeError:
        body = None
    error = body.get("error") if json_shape.is_object(body) else None
    message = error.get("message") if json_shape.is_object(error) else None
    reason = message if isinstance(message, str) else text
    return reason if len(reason) <= _REASON_CHARS else f"{reason[:_REASON_CHARS]}…"


def takes_adaptive_thinking(model: str) -> bool:
    """Return whether the id, in any platform's spelling, names a Claude model without a budget."""
    name = _VERSION_FIRST.sub(r"\2-\1", model.lower().replace(".", "-"))
    return any(word in name for word in _CLAUDE_WORDS) and not _BUDGET_THINKING.search(name)


def _effort_fields(model: str, level: str | None) -> dict[str, Any]:
    """Return the request fields that an effort writes.

    Args:
        model: The model on this route.
        level: The effort; None leaves thinking to the model.

    Returns:
        `thinking`, and `output_config` beside the adaptive thinking of a level; empty for None on
        a model outside `_ALWAYS_THINKING_MODELS`.

    Raises:
        ProviderError: The model takes a thinking budget and the level has none (fatal).
    """
    if level is None:
        always = _model_id(model) in _ALWAYS_THINKING_MODELS
        return {"thinking": {"type": "adaptive"}} if always else {}
    if level == "off":
        return {"thinking": {"type": "disabled"}}
    if takes_adaptive_thinking(model):
        return {
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": level},
        }
    if (budget := _THINKING_BUDGET_TOKENS.get(level)) is None:
        raise provider_types.ProviderError(
            f"{model} uses a thinking budget; effort accepts off, low, medium, high, not {level!r}",
            fatal=True,
        )
    return {"thinking": {"type": "enabled", "budget_tokens": budget}}


def _thinking_reserve(thinking: object) -> int | None:
    """Return the output tokens a request's thinking block reserves.

    The reserve is for a call that brings a smaller number of its own. Adaptive thinking has no
    budget and counts as 16,384 there.

    Args:
        thinking: The request's `thinking` value.

    Returns:
        The budget to leave room for; None when the block leaves thinking off.
    """
    if not json_shape.is_object(thinking) or thinking.get("type") not in ("enabled", "adaptive"):
        return None
    budget = thinking.get("budget_tokens")
    if isinstance(budget, int) and not isinstance(budget, bool):
        return budget
    return _THINKING_BUDGET_TOKENS["high"]


def _output_floor(
    model: str, body: dict[str, Any], operation: provider_types.CompactionRequest | None
) -> int:
    """Return the least `max_tokens` a request needs.

    Args:
        model: The model on this route.
        body: The request after merging operator tuning.
        operation: The compaction operation, if any.

    Returns:
        The thinking reserve with room to answer, or the least that Anthropic advises for a
        summary on Opus 5.6 when that is larger; 0 for neither.
    """
    reserve = _thinking_reserve(body.get("thinking"))
    floor = 0 if reserve is None else reserve + DEFAULT_MAX_TOKENS
    if isinstance(operation, provider_types.Summarize) and _model_id(model) == "claude-opus-5-6":
        output = body.get("output_config")
        deepest = json_shape.is_object(output) and output.get("effort") in ("xhigh", "max")
        floor = max(floor, 64_000 if deepest else 16_000)
    return floor


def strip_cache_control_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the messages with every `cache_control` marker removed, copy-on-write.

    The harness places rolling breakpoints in the message list; with
    `prompt_caching = false` they are stripped before the request is built. The
    caller's list, shared with resume snapshots, is never mutated.

    Args:
        messages: The conversation in Anthropic shape.

    Returns:
        A new list when a block carried a marker, else `messages` itself.
    """
    out: list[dict[str, Any]] = []
    changed = False
    for msg in messages:
        content = msg.get("content")
        if not json_shape.is_array(content) or not any(
            json_shape.is_object(b) and "cache_control" in b for b in content
        ):
            out.append(msg)
            continue
        new_content = [
            {k: v for k, v in b.items() if k != "cache_control"}
            if json_shape.is_object(b) and "cache_control" in b
            else b
            for b in content
        ]
        out.append({**msg, "content": new_content})
        changed = True
    return out if changed else messages


def shape_anthropic_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the messages the Anthropic wire accepts, without mutating history.

    Reasoning from another wire has no Anthropic signature and cannot be replayed, nor can
    a Responses search call; a message they empty is dropped, since the API rejects an
    empty one.

    Args:
        messages: The conversation in Anthropic shape.

    Returns:
        A new list when anything was dropped, else `messages` itself.

    Raises:
        ProviderError: No message is left (fatal).
    """

    def foreign(block: object) -> bool:
        """Return whether a block is another wire's reasoning or search call."""
        if not json_shape.is_object(block):
            return False
        if "chatgpt_reasoning" in block or "reasoning_replay" in block:
            return True
        if block.get("type") == "web_search_call":
            return True
        return block.get("type") == "thinking" and not (
            isinstance(block.get("signature"), str) and block["signature"]
        )

    out: list[dict[str, Any]] = []
    changed = False
    for msg in messages:
        content = msg.get("content")
        if not json_shape.is_array(content):
            out.append(msg)
            continue
        kept = [block for block in content if not foreign(block)]
        if not kept:
            changed = True
            continue
        if kept != content:
            out.append({**msg, "content": kept})
            changed = True
        else:
            out.append(msg)
    shaped = out if changed else messages
    if not shaped:
        raise provider_types.ProviderError("Anthropic request has no nonempty messages", fatal=True)
    return shaped


def _check_budget(body: dict[str, Any], thinking_budget: int | None, level: str | None) -> None:
    """Refuse a configured output cap that leaves no room after thinking.

    Args:
        body: The request after applying provider tuning.
        thinking_budget: Tokens reserved for thinking, if fixed.
        level: The configured effort.

    Raises:
        ProviderError: The cap is not an integer above the thinking budget.
    """
    if thinking_budget is not None:
        # The operator must fix an extra_body max_tokens under the budget.
        configured_max = body.get("max_tokens")
        if not isinstance(configured_max, int) or isinstance(configured_max, bool):
            raise provider_types.ProviderError(
                "Anthropic request max_tokens was not an integer", fatal=True
            )
        if configured_max <= thinking_budget:
            raise provider_types.ProviderError(
                f"extra_body.max_tokens {configured_max} is not above the thinking budget"
                f" {thinking_budget} (effort {level}); raise it or lower the effort",
                fatal=True,
            )


def _tool_payload(
    tools: list[provider_types.ToolDefinition], prompt_caching: bool, web_search: bool
) -> list[dict[str, Any]]:
    """Return the request's `tools`: agent6's own, the last cache marked, then the hosted search.

    Args:
        tools: The tool definitions shown to the model.
        prompt_caching: Whether the last definition carries the cache mark.
        web_search: Whether the call offers the provider's hosted web search.

    Returns:
        The entries, in request order.
    """
    payload: list[dict[str, Any]] = [
        {"name": t.name, "description": t.description, "input_schema": t.input_schema}
        for t in tools
    ]
    if prompt_caching and payload:
        payload[-1]["cache_control"] = {"type": "ephemeral"}
    if web_search:
        # After the marked tool: a call without the search still reads the tools from cache.
        payload.append(dict(WEB_SEARCH_TOOL))
    return payload


@dataclasses.dataclass(frozen=True, slots=True)
class AnthropicProvider:
    """The Anthropic provider, constructed once per run.

    Attributes:
        api_key: The static credential, used when `credential` is None.
        model: The model id.
        base_url: The endpoint's base URL.
        deployment: The URL profile.
        auth_style: The auth header style: `x_api_key` direct, `bearer` on Vertex.
        prompt_caching: Whether the system block and the last tool are cache marked.
        timeout_s: The read budget in seconds.
        stream_limits: The silences after which the idle watchdog ends a reply.
        auth_observer: Receives settled authentication outcomes; None observes nothing.
        retry_observer: Records the retry of a request that the API refused for a changed prefix.
        transcript_sink: Where each round-trip is recorded.
        provider_name: The configured provider entry; empty for an unnamed direct client.
        setting_keys: The typed keys to name on a sampling refusal.
        budget: The run's tracker; None skips metering.
        effort: The reasoning level; an explicit level other than "off" enables thinking.
        extra_headers: The entry's extra headers, rendered per request.
        extra_body: Operator body keys merged last, as `wire.merge_extra_body` merges them.
        extra_query: Operator query parameters.
        credential: A short-lived bearer source; a 401 or 403 re-mints it once.
        output_limit: The model's maximum output in the provider's model list; None without one.
    """

    api_key: str
    model: str
    base_url: str = ANTHROPIC_DEFAULT_BASE_URL
    deployment: wire.Deployment = "direct"
    auth_style: wire.AuthStyle = "x_api_key"
    prompt_caching: bool = True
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
    effort: str | None = None
    extra_headers: request_headers.HeaderSet = dataclasses.field(
        default_factory=request_headers.HeaderSet
    )
    extra_body: dict[str, Any] = dataclasses.field(default_factory=dict)
    extra_query: dict[str, str] = dataclasses.field(default_factory=dict)
    credential: provider_types.BearerCredential | None = None
    output_limit: int | None = None

    @property
    def max_output_tokens(self) -> provider_types.MaxOutputTokens:
        """The most output tokens a request to the model may ask for."""
        if self.output_limit is None:
            return provider_types.MaxOutputTokens(UNLISTED_MAX_OUTPUT_TOKENS, listed=False)
        return provider_types.MaxOutputTokens(self.output_limit, listed=True)

    def _build_headers(
        self, token: str, facts: request_headers.RequestFacts, required: tuple[str, ...] = ()
    ) -> dict[str, str]:
        """Build one attempt's request headers from its token.

        Args:
            token: The attempt's credential.
            facts: The request's facts.
            required: The betas required by the body.

        Returns:
            The headers, with an operator `anthropic-beta` merged into the built one.
        """
        headers: dict[str, str] = {"content-type": "application/json"}
        authed = wire.auth_header(self.auth_style, token)
        if authed is not None:
            headers[authed[0]] = authed[1]
        version_placement, version_value = _anthropic_version(self.deployment)
        if version_placement == "header":
            headers["anthropic-version"] = version_value
        if self.prompt_caching:
            required = ("prompt-caching-2024-07-31", *required)
        if required:
            headers["anthropic-beta"] = ",".join(required)
        for key, v in self.extra_headers.render(facts).items():
            if key == "anthropic-beta" and key in headers:
                betas = [part.strip() for part in f"{headers[key]},{v}".split(",")]
                headers[key] = ",".join(dict.fromkeys(part for part in betas if part))
            else:
                headers[key] = v
        return headers

    def _adapt_prefix(
        self,
        status: int | None,
        text: str,
        body: dict[str, Any],
        *,
        adapted: set[str],
        cap_output: Callable[[dict[str, Any]], None],
    ) -> bool:
        """Rewrite the body for the refusal of a changed prefix and remember the model.

        Args:
            status: The HTTP status.
            text: The error text.
            body: The request body, rewritten in place.
            adapted: The models of the conversation whose requests carry the setting.
            cap_output: Sets the body's output cap again, since the thinking may be new.

        Returns:
            Whether the body was adapted, so the transport sends it once more.
        """
        if status != 400 or _CHANGED_PREFIX not in text or not _drop_bound_thinking(body):
            return False
        adapted.add(self.model)
        cap_output(body)
        if self.retry_observer is not None:
            self.retry_observer(
                'HTTP 400: sending the request again with prefix_mismatch_behavior = "drop_block".'
                f" The API's reason: {_refusal_reason(text)}"
            )
        return True

    def _name_own_setting(self, exc: provider_types.ProviderError) -> None:
        """Name the operator's `prefix_mismatch_behavior = "error"` in the refusal it asked for."""
        match self.extra_body:
            case {"thinking": {"block_binding": {"prefix_mismatch_behavior": "error"}}}:
                exc.args = (
                    f"{exc} providers.{self.provider_name}.extra_body.thinking.block_binding"
                    '.prefix_mismatch_behavior is "error" in your config; without that key the'
                    " session goes on.",
                )
            case _:
                pass

    def call(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[provider_types.ToolDefinition] | None = None,
        tool_choice: provider_types.ToolChoice = "auto",
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        text_delta_callback: Callable[[str], None] | None = None,
        thinking_delta_callback: Callable[[str], None] | None = None,
        should_abort: Callable[[], bool] | None = None,
        should_interrupt: Callable[[], bool] | None = None,
        compaction: provider_types.CompactionRequest | None = None,
        context: request_headers.RequestContext | None = None,
        web_search: bool = False,
    ) -> provider_types.ProviderResponse:
        """Make one Messages call, streaming when a delta callback is set.

        Args:
            system: The system prompt.
            messages: The conversation in Anthropic shape.
            tools: The tool definitions shown to the model.
            tool_choice: `none` forbids tool calls without removing their definitions.
            max_tokens: The output cap; lifted to leave room to answer after thinking.
            temperature: The sampling temperature, omitted when unset.
            reasoning_effort: A per-call level over the provider's own.
            text_delta_callback: Receives visible text as it streams.
            thinking_delta_callback: Receives reasoning text as it streams.
            should_abort: Polled during a stream; True abandons the turn.
            should_interrupt: Polled during a stream; True ends the turn to steer.
            compaction: The history operation on a supporting endpoint.
            context: The application's context for the call; None outside a conversation.
            web_search: Whether the call offers the provider's hosted web search.

        Returns:
            The parsed response.

        Raises:
            ProviderError: The run is over budget, `extra_body.max_tokens` sits under
                the thinking budget, or the call failed.
        """
        if self.budget is not None:
            self.budget.check()
        streaming = text_delta_callback is not None or thinking_delta_callback is not None
        url, model_in_body = wire.request_url(
            backend="anthropic",
            deployment=self.deployment,
            base_url=self.base_url,
            model=self.model,
            streaming=streaming,
            extra_query=self.extra_query,
        )
        version_placement, version_value = _anthropic_version(self.deployment)

        # Of the four cache breakpoints, this marks the system block and the last tool; the harness
        # places the other two in `messages`.
        system_blocks: list[dict[str, Any]] = [{"type": "text", "text": system}]
        if self.prompt_caching:
            system_blocks[0]["cache_control"] = {"type": "ephemeral"}
        else:
            messages = strip_cache_control_messages(messages)

        tool_payload = _tool_payload(tools or [], self.prompt_caching, web_search)

        taken = wire.taken_settings("anthropic", self.extra_body)
        level = self.effort if reasoning_effort is None else reasoning_effort
        if "effort" in taken:
            level = None
        effort_fields = _effort_fields(self.model, level)

        body: dict[str, Any] = {
            "system": system_blocks,
            "messages": shape_anthropic_messages(messages),
        }
        if model_in_body:
            body["model"] = self.model
        if version_placement == "body":
            body["anthropic_version"] = version_value
        body |= effort_fields
        if tool_payload:
            body["tools"] = tool_payload
        if tool_choice == "none":
            body["tool_choice"] = {"type": tool_choice}
        if temperature is not None and "temperature" not in taken:
            body["temperature"] = temperature
        wire.merge_extra_body(body, self.extra_body)
        # What an earlier refusal taught about this model in this conversation.
        adapted = context.adapted if context is not None else set[str]()
        if self.model in adapted:
            _drop_bound_thinking(body)

        def cap_output(body: dict[str, Any]) -> None:
            # Effort, `extra_body.thinking` and a refused prefix can each set the reserve.
            if "output_cap" not in taken:
                body["max_tokens"] = max(max_tokens, _output_floor(self.model, body, compaction))

        cap_output(body)
        _check_budget(body, effort_fields.get("thinking", {}).get("budget_tokens"), level)
        betas = _history_options(body, compaction)
        call = transport.ProviderCall(
            api_label="Anthropic",
            backend="anthropic",
            url=url,
            body=body,
            timeout_s=self.timeout_s,
            api_key=self.api_key,
            credential=self.credential,
            auth_observer=self.auth_observer,
            settings=self.setting_keys.sent(context, taken, effort=level, temperature=temperature),
            transcript_sink=self.transcript_sink,
            budget=self.budget,
            route=kinds.ModelRoute(self.provider_name, self.model),
            facts=request_headers.call_facts(
                self.model, request_headers.anthropic_body_facts(body), context
            ),
            # Read for each attempt: a refusal can change the body between two of them.
            build_headers=lambda token, facts: self._build_headers(
                token, facts, (*betas, *_binding_betas(body))
            ),
            adapt_400=functools.partial(self._adapt_prefix, adapted=adapted, cap_output=cap_output),
            adapt_attempts=1,
            require_metered=lambda data: anthropic_parse.require_metered_usage(
                data.get("usage"), source="Anthropic response"
            ),
            parse=anthropic_parse.parse_response,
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
        )
        try:
            return call.run()
        except provider_types.ProviderError as exc:
            if exc.status_code == 400 and _CHANGED_PREFIX in exc.error_body:
                self._name_own_setting(exc)
            raise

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
    ) -> provider_types.ProviderResponse:
        """Make the call over SSE; this method owns the Messages event shape.

        Deltas fan to their callbacks as they arrive; at `message_stop` the response
        is synthesised in the non-streaming shape, so no caller needs a streaming path.

        Args:
            url: The URL dialled.
            headers: The attempt's request headers.
            facts: The attempt's identity and call context.
            body: The request body.
            text_delta_callback: Receives visible text as it streams.
            thinking_delta_callback: Receives reasoning text as it streams.
            should_abort: Polled each watchdog tick; True abandons the turn.
            should_interrupt: Polled each watchdog tick; True ends the turn to steer.

        Returns:
            The parsed response.

        Raises:
            ProviderError: A stream error frame, a malformed event or a stream cut
                before `message_stop`; what the cut turn already cost is recorded first.
            UnreportedUsageError: Missing usage on a budgeted run, counted as a call of
                unknown cost.
        """
        body = dict(body)
        # Vertex selects streaming by the URL and rejects a `stream` body field.
        if self.deployment == "direct":
            body["stream"] = True
        stream_headers = dict(headers)
        stream_headers["accept"] = "text/event-stream"

        content_blocks: list[dict[str, Any]] = []
        # Per-index builders; the wire indexes a message's blocks and opens one at a time.
        text_acc: dict[int, list[str]] = {}
        tool_acc: dict[int, dict[str, Any]] = {}
        json_partial: dict[int, list[str]] = {}
        unknown_acc: dict[int, dict[str, Any]] = {}
        open_blocks: set[int] = set()
        # A thinking block's signature must round-trip, or a tool call after it breaks next turn.
        thinking_acc: dict[int, list[str]] = {}
        signature_acc: dict[int, list[str]] = {}
        # A cited text block replays with its citations, which a hosted search's results need.
        citations_acc: dict[int, list[object]] = {}
        # Whether the last block is a tool call whose arguments are not complete.
        partial_call = False
        # The error of a call whose arguments do not parse, held back: a cut excuses the last call.
        unparsed: provider_types.ProviderError | None = None
        stop_reason: str = ""
        # A clean EOF before `message_stop` is a cut mid-message, not a completion.
        saw_message_stop = False
        usage_input = 0
        usage_output = 0
        reported_cache: dict[str, int] = {}
        history_fields: dict[str, Any] = {}
        iteration_usage: dict[str, Any] = {}
        # The hosted tools' request counts, which the synthesised usage keeps.
        search_usage: dict[str, Any] = {}
        saw_usage = False
        saw_input_usage = False
        saw_output_usage = False

        call = stream_lifecycle.SseCall(
            api_label="Anthropic",
            backend="anthropic",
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

        def finish_text(idx: int, clock: stream_lifecycle.StreamClock, *, cut: bool) -> None:
            """Keep text and signed thinking when the block stops or a cut ends it.

            Args:
                idx: The block's index in the message.
                clock: The watchdog's idle clock.
                cut: The message ended without a stop for this block.

            Raises:
                ProviderError: A thinking block stopped without a signature.
            """
            if idx in text_acc:
                text_block: dict[str, Any] = {
                    "type": "text",
                    "text": "".join(text_acc.pop(idx)),
                }
                if cited := citations_acc.pop(idx, None):
                    text_block["citations"] = cited
                content_blocks.append(text_block)
            elif idx in thinking_acc:
                clock.exit_block()
                sig = "".join(signature_acc.pop(idx, []))
                if not sig:
                    if cut:
                        return
                    raise provider_types.ProviderError(
                        "Anthropic content thinking block omitted its signature"
                    )
                thinking = "".join(thinking_acc.pop(idx))
                content_blocks.append({"type": "thinking", "thinking": thinking, "signature": sig})

        def consume(resp: httpx2.Response, clock: stream_lifecycle.StreamClock) -> None:  # noqa: C901, PLR0912, PLR0915  # one streaming state machine; a split hides the event order
            """Read the stream's events into the accumulators.

            Args:
                resp: The open 2xx response.
                clock: The watchdog's idle clock; every event but a ping marks it, and
                    the first content block ends prefill.

            Raises:
                ProviderError: A malformed event or a stream error frame.
            """
            nonlocal stop_reason, saw_message_stop, usage_input, usage_output
            nonlocal saw_input_usage, saw_output_usage, saw_usage
            nonlocal partial_call, unparsed
            for event_type, data_str in stream_lifecycle.sse_events(resp):
                if not data_str:
                    continue
                try:
                    frame: object = json_input.loads(data_str)
                except json.JSONDecodeError as exc:
                    raise provider_types.ProviderError(
                        "Anthropic stream event was not JSON"
                    ) from exc
                # Named pings, message stops and unknown events do not read the frame's fields.
                et = event_type or str(
                    provider_types.required_mapping(frame, "Anthropic stream event").get("type", "")
                )
                # `message_start` is metadata, so output is marked only once a content block starts.
                if et != "ping":
                    clock.mark_data()
                if et in ("content_block_start", "content_block_delta"):
                    clock.mark_output()
                # A call before another block, or before an error, is not one that a cut stopped.
                if unparsed is not None and (et == "error" or et.startswith("content_block")):
                    raise unparsed
                if et == "message_start":
                    msg = provider_types.required_mapping(frame, "Anthropic stream event").get(
                        "message"
                    )
                    if not json_shape.is_mapping(msg):
                        raise provider_types.ProviderError(
                            "Anthropic response message_start.message was not an object"
                        )
                    call.transcript.observe_serving(msg)
                    for key in ("input_transformations", "context_management"):
                        if key in msg:
                            history_fields[key] = msg[key]
                    u = anthropic_parse.usage_mapping(msg.get("usage"))
                    if "iterations" in u:
                        iteration_usage["iterations"] = u["iterations"]
                    if "server_tool_use" in u:
                        search_usage["server_tool_use"] = u["server_tool_use"]
                    saw_usage = saw_usage or bool(u)
                    if "input_tokens" in u and u.get("input_tokens") is not None:
                        saw_input_usage = True
                    usage_input = anthropic_parse.usage_count(u, "input_tokens")
                    usage_output = anthropic_parse.usage_count(u, "output_tokens")
                    for key in ("cache_read_input_tokens", "cache_creation_input_tokens"):
                        if u.get(key) is not None:
                            reported_cache[key] = anthropic_parse.usage_count(u, key)
                elif et == "content_block_start":
                    evt = provider_types.required_mapping(frame, "Anthropic stream event")
                    idx = anthropic_parse.non_negative_integer(
                        evt.get("index", 0), "content block index"
                    )
                    if idx in open_blocks:
                        raise provider_types.ProviderError(
                            f"Anthropic content block {idx} started twice"
                        )
                    open_blocks.add(idx)
                    cb = evt.get("content_block")
                    if not json_shape.is_mapping(cb):
                        raise provider_types.ProviderError(
                            "Anthropic response content block was not an object"
                        )
                    btype = anthropic_parse.response_string(
                        cb.get("type"), "content block type", empty=False
                    )
                    if btype == "text":
                        text_acc[idx] = [
                            anthropic_parse.response_string(cb.get("text", ""), "content text")
                        ]
                        if json_shape.is_array(cited := cb.get("citations")):
                            citations_acc[idx] = list(cited)
                    elif btype == "thinking":
                        clock.enter_block("mid-thinking")
                        thinking_acc[idx] = [
                            anthropic_parse.response_string(
                                cb.get("thinking", ""), "content thinking"
                            )
                        ]
                        signature_acc[idx] = [
                            anthropic_parse.response_string(
                                cb.get("signature", ""), "content signature"
                            )
                        ]
                    elif btype == "redacted_thinking":
                        content_blocks.append(
                            {
                                "type": "redacted_thinking",
                                "data": anthropic_parse.response_string(
                                    cb.get("data", ""),
                                    "content redacted_thinking data",
                                    empty=False,
                                ),
                            }
                        )
                    elif btype in ("tool_use", "server_tool_use"):
                        clock.enter_block("mid-tool-call")
                        # A hosted tool's call streams its input as agent6's own tools do.
                        tool_input = cb.get("input", {})
                        if not json_shape.is_object(tool_input):
                            raise provider_types.ProviderError(
                                f"Anthropic response content {btype}.input was not an object"
                            )
                        tool_acc[idx] = {
                            **cb,
                            "type": btype,
                            "id": anthropic_parse.response_string(
                                cb.get("id"), f"content {btype}.id", empty=False
                            ),
                            "name": anthropic_parse.response_string(
                                cb.get("name"), f"content {btype}.name", empty=False
                            ),
                            "input": tool_input,
                        }
                        json_partial[idx] = []
                    else:
                        # A block type this client does not know is kept as it arrived.
                        unknown_acc[idx] = dict(cb)
                elif et == "content_block_delta":
                    evt = provider_types.required_mapping(frame, "Anthropic stream event")
                    idx = anthropic_parse.non_negative_integer(
                        evt.get("index", 0), "content block index"
                    )
                    d = evt.get("delta")
                    if not json_shape.is_mapping(d):
                        raise provider_types.ProviderError(
                            "Anthropic response content delta was not an object"
                        )
                    dt = anthropic_parse.response_string(
                        d.get("type"), "content delta type", empty=False
                    )
                    if idx in unknown_acc:
                        raise provider_types.ProviderError(
                            f"Anthropic content block {idx} of type"
                            f" {unknown_acc[idx].get('type')!r} streamed a {dt}"
                        )
                    if dt == "text_delta":
                        piece = anthropic_parse.response_string(
                            d.get("text", ""), "content text delta"
                        )
                        text_acc.setdefault(idx, []).append(piece)
                        if piece and text_delta_callback is not None:
                            # A callback is a cosmetic surface; its failure never breaks the stream.
                            with contextlib.suppress(Exception):
                                text_delta_callback(piece)
                    elif dt == "thinking_delta":
                        piece = anthropic_parse.response_string(
                            d.get("thinking", ""), "content thinking delta"
                        )
                        thinking_acc.setdefault(idx, []).append(piece)
                        if piece and thinking_delta_callback is not None:
                            with contextlib.suppress(Exception):
                                thinking_delta_callback(piece)
                    elif dt == "signature_delta":
                        signature_acc.setdefault(idx, []).append(
                            anthropic_parse.response_string(
                                d.get("signature", ""), "content signature delta"
                            )
                        )
                    elif dt == "input_json_delta":
                        json_partial.setdefault(idx, []).append(
                            anthropic_parse.response_string(
                                d.get("partial_json", ""), "content input JSON delta"
                            )
                        )
                    elif dt == "citations_delta":
                        citations_acc.setdefault(idx, []).append(d.get("citation"))
                elif et == "content_block_stop":
                    evt = provider_types.required_mapping(frame, "Anthropic stream event")
                    idx = anthropic_parse.non_negative_integer(
                        evt.get("index", 0), "content block index"
                    )
                    if idx not in open_blocks:
                        raise provider_types.ProviderError(
                            f"Anthropic content block {idx} stopped before it started"
                        )
                    open_blocks.remove(idx)
                    partial_call = False
                    if idx in text_acc or idx in thinking_acc:
                        finish_text(idx, clock, cut=False)
                    elif idx in tool_acc:
                        clock.exit_block()
                        tu = tool_acc.pop(idx)
                        partial = "".join(json_partial.pop(idx, []))
                        # An input can also arrive whole in the block's first event.
                        whole = (
                            provider_types.complete_arguments(partial) if partial else tu["input"]
                        )
                        partial_call = not whole
                        if partial:
                            try:
                                tu["input"] = json_input.loads(partial)
                            except json.JSONDecodeError as exc:
                                unparsed = provider_types.ProviderError(
                                    f"Anthropic tool_use input JSON did not parse: {exc}"
                                )
                        content_blocks.append(tu)
                    elif idx in unknown_acc:
                        content_blocks.append(unknown_acc.pop(idx))
                elif et == "message_delta":
                    evt = provider_types.required_mapping(frame, "Anthropic stream event")
                    d = evt.get("delta")
                    if not json_shape.is_mapping(d):
                        raise provider_types.ProviderError(
                            "Anthropic response message_delta.delta was not an object"
                        )
                    if "stop_reason" in d:
                        named = anthropic_parse.response_string(
                            d.get("stop_reason"), "stop_reason", empty=False
                        )
                        # A kept stop reason would bill the failed call as an answered one.
                        if unparsed is not None and provider_types.cut_by(named) is None:
                            raise unparsed
                        stop_reason = named
                    for key in ("input_transformations", "context_management"):
                        if key in d or key in evt:
                            history_fields[key] = d.get(key, evt.get(key))
                    u = anthropic_parse.usage_mapping(evt.get("usage"))
                    if "iterations" in u:
                        iteration_usage["iterations"] = u["iterations"]
                    if "server_tool_use" in u:
                        search_usage["server_tool_use"] = u["server_tool_use"]
                    saw_usage = saw_usage or bool(u)
                    if u.get("output_tokens") is not None:
                        saw_output_usage = True
                        usage_output = anthropic_parse.usage_count(u, "output_tokens")
                elif et == "message_stop":
                    if unparsed is not None and not stop_reason:
                        raise unparsed
                    if open_blocks and provider_types.cut_by(stop_reason) is None:
                        idx = min(open_blocks)
                        raise provider_types.ProviderError(
                            f"Anthropic message stopped before content block {idx} stopped"
                        )
                    for idx in sorted(open_blocks):
                        finish_text(idx, clock, cut=True)
                    saw_message_stop = True
                    return
                elif et == "error":
                    evt = provider_types.required_mapping(frame, "Anthropic stream event")
                    err = evt.get("error")
                    if json_shape.is_mapping(err):
                        label = err.get("type") or err.get("code") or "error"
                        detail = err.get("message") or err
                        status = transport.envelope_status(err)
                    else:
                        label = "error"
                        detail = err or evt.get("message") or "unknown stream error"
                        status = None
                    # The frame is recorded first; the upstream status keeps a permanent error so.
                    call.record(status=0, response=data_str[:8192])
                    detail_text = provider_types.scrub_secret_values(str(detail), headers)
                    refusal = provider_types.response_error(
                        err,
                        f"Anthropic stream error: {label}: {detail_text}",
                        status_code=status,
                    )
                    raise refusal
            if unparsed is not None:
                raise unparsed

        def _record_billed(*, answered: bool = False) -> provider_types.ProviderUsage | None:
            """Record what the turn cost so far.

            Args:
                answered: The model finished its answer.

            Returns:
                The observed usage; None when the stream reported none.
            """
            # A summary reports its cost only in the iterations.
            billed = anthropic_parse.billed_usage(
                {
                    "input_tokens": usage_input,
                    "output_tokens": usage_output,
                    **reported_cache,
                    **iteration_usage,
                }
            )
            read, write = "cache_read_input_tokens", "cache_creation_input_tokens"
            counts = {key: anthropic_parse.usage_count(billed, key) for key in billed}
            stream_lifecycle.record_billed_usage(
                self.budget,
                kinds.ModelRoute(self.provider_name, self.model),
                serving=call.transcript.serving,
                input_tokens=counts.get("input_tokens", 0),
                output_tokens=counts.get("output_tokens", 0),
                cache_read_tokens=counts.get(read, 0),
                cache_write_tokens=counts.get(write, 0),
                web_searches=anthropic_parse.billed_searches(search_usage, content_blocks),
                answered=answered,
            )
            if not saw_usage:
                return None
            call.transcript.usage = provider_types.ProviderUsage(
                input_tokens=counts.get("input_tokens", 0),
                output_tokens=counts.get("output_tokens", 0),
                cache_read_tokens=counts.get(read),
                cache_write_tokens=counts.get(write),
            )
            return call.transcript.usage

        with call.recording():
            try:
                call.run(consume)
            except BaseException as exc:
                # Input usage arrives in `message_start`, so a turn ended early was billed.
                billed_usage = _record_billed(answered=bool(stop_reason))
                if isinstance(exc, provider_types.ProviderError):
                    exc.usage = billed_usage
                raise

            # A truncated turn returned as finished would read as the model going quiet.
            if not saw_message_stop:
                billed_usage = _record_billed(answered=bool(stop_reason))
                call.record(status=0, response="stream ended without message_stop (truncated)")
                raise provider_types.ProviderError(
                    f"Anthropic SSE stream from {url} ended prematurely "
                    "(no message_stop); upstream appears cut off.",
                    usage=billed_usage,
                )

            cut = provider_types.cut_by(stop_reason) is not None
            # Only a stopped call has entered content_blocks. An open one is still in tool_acc.
            if open_blocks:
                partial_call = bool(tool_acc)
            elif cut and partial_call:
                content_blocks.pop()
            cut_call = cut and partial_call
            synthesised: dict[str, Any] = {
                **call.transcript.serving.wire_fields(),
                "type": "message",
                "role": "assistant",
                "content": content_blocks,
                "stop_reason": stop_reason,
                **history_fields,
                "usage": {
                    "input_tokens": usage_input,
                    "output_tokens": usage_output,
                    **reported_cache,
                    **iteration_usage,
                    **search_usage,
                },
            }
            call.record(status=200, response=synthesised)
            if cut:
                kept = anthropic_parse.without_final_thinking(content_blocks)
                synthesised = {**synthesised, "content": kept}
            if self.budget is not None:
                try:
                    if not (saw_input_usage and saw_output_usage):
                        raise provider_types.UnreportedUsageError(
                            "Anthropic stream omitted usage.input_tokens/output_tokens; "
                            "budgeted runs require provider usage accounting"
                        )
                    anthropic_parse.require_metered_usage(
                        synthesised.get("usage"), source="Anthropic stream"
                    )
                except provider_types.ProviderError as exc:
                    exc.usage = _record_billed(answered=True)
                    raise
            try:
                parsed = anthropic_parse.parse_response(synthesised)
            except provider_types.ProviderError as exc:
                exc.usage = _record_billed()
                raise
            parsed = dataclasses.replace(parsed, serving=call.transcript.serving, cut_call=cut_call)
            transport.meter_completion(
                self.budget, kinds.ModelRoute(self.provider_name, self.model), parsed, "Anthropic"
            )
            call.transcript.usage = parsed.usage if saw_usage else None
            return parsed
