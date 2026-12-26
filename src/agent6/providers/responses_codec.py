# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The Responses API codec and stream machine the ChatGPT and generic adapters share.

Messages in Anthropic shape become `input` items, output items become the canonical
response, and one SSE consumer folds the event stream into `ResponsesStreamState`. A
reasoning item is replayed only to the route that produced it: the item rides a
`thinking` block under `reasoning_replay` with the route's fingerprint, never as display
text.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx2

from agent6 import json_input, json_shape
from agent6.providers import (
    openai_messages,
    openai_recovery,
    provider_types,
    stream_lifecycle,
    transport,
)

# The thinking-block key an opaque reasoning item rides under, with its route.
REPLAY_KEY = "reasoning_replay"
# The item and history block type of a hosted search call; the block carries the item and route.
SEARCH_CALL = "web_search_call"
# Each carries the final response object; `response.failed` carries an envelope instead.
TERMINAL_EVENTS = frozenset({"response.completed", "response.done", "response.incomplete"})
# Reasoning deltas: a summary's, and raw reasoning's under its Open Responses and OpenAI names.
_REASONING_DELTAS = frozenset(
    {
        "response.reasoning.delta",
        "response.reasoning_summary_text.delta",
        "response.reasoning_text.delta",
    }
)
_BLOCK_ENDS = frozenset(
    {
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.output_text.delta",
        "response.reasoning.done",
        "response.reasoning_summary_text.done",
        "response.reasoning_text.done",
    }
)
MAX_OUTPUT_TOKENS_FIELD = "max_output_tokens"


def reasoning_table(effort: str | None, *, extra_body_effort: bool) -> dict[str, str] | None:
    """Return the request's `reasoning` table; a summary streams whenever an effort is sent.

    Args:
        effort: agent6's effort; `off` sends `none`, None sends none.
        extra_body_effort: The provider's `extra_body` sends the effort, which its merge adds.

    Returns:
        The table, or None when no effort is sent.
    """
    if extra_body_effort:
        return {"summary": "auto"}
    if not effort:
        return None
    # Omitting the field leaves the model's default on; "off" needs the explicit "none".
    return {"effort": "none" if effort == "off" else effort, "summary": "auto"}


def replay_route(backend: str, base_url: str, model: str) -> str:
    """Return the fingerprint of the route a reasoning item may be replayed to.

    Args:
        backend: The wire format.
        base_url: The endpoint.
        model: The model.

    Returns:
        A hex digest.
    """
    canonical = json.dumps([backend, base_url.rstrip("/"), model])
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def responses_input(messages: list[dict[str, Any]], *, route: str) -> list[dict[str, Any]]:
    """Translate Anthropic-shaped messages into Responses `input` items.

    A text run is one message item, a `tool_use` a `function_call`, a `tool_result` a
    `function_call_output` with its content as a string. A `thinking` block carrying a
    `reasoning_replay` made on this route replays its item in place, only with its
    following kept item; any other `thinking` block (another route's, a legacy item with
    no route, display-only text) is dropped. A `web_search_call` block made on this route
    replays its item in place.

    Args:
        messages: The conversation in Anthropic shape.
        route: This call's `replay_route`.

    Returns:
        The input items, in wire order.
    """
    items: list[dict[str, Any]] = []
    # A blank-name or id-less tool_use is dropped, and its paired tool_result with it.
    dropped_ids: set[str] = set()
    paths: dict[str, str] = {}
    for msg in messages:
        role = str(msg.get("role", "user"))
        if role not in ("user", "assistant"):
            role = "user"
        content = msg.get("content", "")
        if json_shape.is_array(content):
            items.extend(_content_items(role, content, dropped_ids, route, paths))
            if role == "user":
                items.extend(openai_messages.user_images(content, responses=True))
        elif content:
            items.append(_message_item(role, str(content)))
    return items


def reasoning_input(item: dict[str, object]) -> dict[str, object]:
    """Return a reasoning output item in the form a later request sends it back.

    The raw `content` goes: Open Responses takes a reasoning input item's `content` only
    as null or absent, and the thinking block holds that text. The input item requires
    `summary`, so an item without a list sends an empty one.

    Args:
        item: The reasoning output item.

    Returns:
        The item without `content`, its `summary` a list.
    """
    sent = {key: value for key, value in item.items() if key != "content"}
    if not json_shape.is_array(sent.get("summary")):
        sent["summary"] = list[object]()
    return sent


def replay_item(block: dict[str, object], route: str) -> dict[str, object] | None:
    """Return the reasoning item a thinking block replays on this route, else None."""
    replay = block.get(REPLAY_KEY)
    if not json_shape.is_object(replay) or replay.get("route") != route:
        return None
    item = replay.get("item")
    return item if json_shape.is_object(item) and item.get("type") == "reasoning" else None


def _content_items(
    role: str, blocks: list[object], dropped_ids: set[str], route: str, paths: dict[str, str]
) -> list[dict[str, Any]]:
    """Return one message's content blocks as input items, text runs batched."""
    items: list[dict[str, Any]] = []
    text_run: list[str] = []
    attachments: list[dict[str, Any]] = []
    # An orphaned reasoning item violates the wire's pairing rules and 400s the request.
    pending_reasoning: list[dict[str, object]] = []

    def flush() -> None:
        """Emit the pending text run as one message item."""
        if text_run:
            items.append(_message_item(role, "\n\n".join(text_run)))
            text_run.clear()

    def emit(item: dict[str, object]) -> None:
        """Emit an item after the pending text run and the reasoning that led to it."""
        flush()
        items.extend((*pending_reasoning, item))
        pending_reasoning.clear()

    for block in blocks:
        if not json_shape.is_object(block):
            continue
        btype = block.get("type")
        if btype == "text":
            text = str(block.get("text", ""))
            if not text:
                continue
            items.extend(pending_reasoning)
            pending_reasoning.clear()
            text_run.append(text)
        elif btype == "thinking" and role == "assistant":
            item = replay_item(block, route)
            if item is not None:
                flush()
                pending_reasoning.append(item)
        elif btype == "tool_use" and role == "assistant":
            call_id = str(block.get("id") or "")
            if not str(block.get("name") or "").strip() or not call_id.strip():
                dropped_ids.add(call_id)
                pending_reasoning.clear()
                continue
            args = block.get("input")
            paths[call_id] = str(args.get("path", "")) if json_shape.is_object(args) else ""
            emit(
                {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": str(block.get("name", "")),
                    "arguments": json.dumps(args or {}),
                }
            )
        elif (
            btype == SEARCH_CALL
            and role == "assistant"
            and block.get("route") == route
            and json_shape.is_object(search := block["item"])
        ):
            emit(search)
        elif btype == "tool_result":
            if str(block.get("tool_use_id", "")) in dropped_ids:
                continue
            attachments.extend(
                openai_messages.tool_result_media(
                    block, paths.get(str(block.get("tool_use_id", "")), ""), responses=True
                )
            )
            flush()
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": str(block.get("tool_use_id", "")),
                    "output": openai_messages.tool_result_text(block.get("content", "")),
                }
            )
    flush()
    if attachments:
        items.append({"type": "message", "role": "user", "content": attachments})
    return items


def _message_item(role: str, text: str) -> dict[str, Any]:
    """Return one message item of the role's text kind."""
    kind = "output_text" if role == "assistant" else "input_text"
    return {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}


def tools_to_responses(
    tools: list[provider_types.ToolDefinition], *, web_search: bool = False
) -> list[dict[str, Any]]:
    """Return the tools as Responses function tools (flat, not nested).

    Args:
        tools: The tool definitions shown to the model.
        web_search: Whether the call offers the provider's hosted web search.

    Returns:
        The function tools, then the hosted search entry when offered.
    """
    entries: list[dict[str, Any]] = [
        {
            "type": "function",
            "name": t.name,
            "description": t.description,
            "parameters": t.input_schema,
            "strict": False,
        }
        for t in tools
    ]
    if web_search:
        entries.append({"type": "web_search"})
    return entries


def web_searches(items: Sequence[object]) -> tuple[provider_types.WebSearch, ...]:
    """Return the hosted searches among the output items, one per distinct id.

    Args:
        items: The output items received.

    Returns:
        The searches in order; a message's `url_citation` URLs join the last search before it.
    """
    found: dict[str, provider_types.WebSearch] = {}
    last = ""
    for n, item in enumerate(items):
        if not json_shape.is_object(item):
            continue
        if item.get("type") == SEARCH_CALL:
            last = str(item.get("id") or f"search_{n}")
            action = item.get("action")
            query = action.get("query") if json_shape.is_object(action) else None
            found.setdefault(
                last,
                provider_types.WebSearch(
                    id=last,
                    query=query if isinstance(query, str) else "",
                    status=str(item.get("status") or ""),
                ),
            )
        elif item.get("type") == "message" and last:
            content = item.get("content")
            cited = [
                url
                for part in (content if json_shape.is_array(content) else [])
                if json_shape.is_object(part)
                and json_shape.is_array(notes := part.get("annotations"))
                for note in notes
                if json_shape.is_object(note)
                and note.get("type") == "url_citation"
                and isinstance(url := note.get("url"), str)
            ]
            urls = tuple(dict.fromkeys((*found[last].urls, *cited)))
            found[last] = dataclasses.replace(found[last], urls=urls)
    return tuple(found.values())


def _tool_use_of(
    item: dict[str, object], *, n: int, label: str, last_of_cut: bool
) -> dict[str, object] | None:
    """Translate a `function_call` item into a tool_use.

    Args:
        item: The output item.
        n: The call's ordinal, for a synthesised id.
        label: The API the error names.
        last_of_cut: Whether the item is the last one of a reply that was cut off.

    Returns:
        The tool_use, or None for a blank name, which never enters history, and for a call
        that the cut left without all of its arguments. Unparseable text of any other call
        keeps the lenient repair or the `_raw_arguments` sentinel so dispatch can ask for a
        resend.

    Raises:
        ProviderError: Nonempty arguments are neither text nor bytes.
    """
    name = str(item.get("name", "")).strip()
    if not name:
        return None
    args_raw = item.get("arguments")
    if not args_raw:
        args_raw = ""
    elif not isinstance(args_raw, (str, bytes)):
        raise provider_types.ProviderError(f"{label} function_call.arguments was not a string")
    if last_of_cut and not provider_types.complete_arguments(args_raw):
        return None
    try:
        parsed: object = json_input.loads(args_raw) if args_raw else {}
        if not json_shape.is_object(parsed):
            parsed = {"_value": parsed}
    except json.JSONDecodeError:
        repaired = openai_recovery.lenient_json_object(str(args_raw))
        parsed = repaired if repaired is not None else {"_raw_arguments": str(args_raw)[:500]}
    return {
        "id": str(item.get("call_id") or item.get("id") or f"call_{n}"),
        "name": name,
        "input": parsed,
    }


def usage_count(value: object, field_name: str, *, label: str) -> int:
    """Return one usage count; 0 when absent.

    Args:
        value: The decoded value; a bool or a fractional float is refused.
        field_name: The field's path under `usage`, for the error.
        label: The API the error names.

    Returns:
        The count.

    Raises:
        ProviderError: The value is not a non-negative integer.
    """  # noqa: DOC501  # the TypeError is raised and caught in the same try
    if value is None:
        return 0
    try:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise TypeError
        count = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise provider_types.ProviderError(
            f"{label} response usage.{field_name} was not a non-negative integer"
        ) from exc
    if count < 0 or (isinstance(value, float) and not value.is_integer()):
        raise provider_types.ProviderError(
            f"{label} response usage.{field_name} was not a non-negative integer"
        )
    return count


def _parts_text(item: Mapping[str, object], field: str) -> str:
    """Return the text of a reasoning item's summary or content parts, a paragraph each."""
    return "\n\n".join(
        text
        for part in provider_types.content_parts(item.get(field), f"reasoning.{field}")
        if (text := str(part.get("text", "")))
    )


def reasoning_text(item: Mapping[str, object]) -> str:
    """Return the reasoning an item shows: its summary, else its raw content."""
    return _parts_text(item, "summary") or _parts_text(item, "content")


def parse_output_items(
    items: list[object], *, usage: Mapping[str, object], stop_reason: str, label: str, route: str
) -> provider_types.ProviderResponse:
    """Parse the final output items into a response.

    `raw["content"]` holds one block per item in wire order: a message's text, a reasoning
    item as a `thinking` block (its summary, else its raw content, for display; the raw
    item under `reasoning_replay` with this route for replay), a function_call as
    `tool_use`, a hosted search call as a `web_search_call` block holding the raw item and
    this route. A function_call that a cut left incomplete stands in `raw["output"]` alone.

    Args:
        items: The output items.
        usage: The terminal usage object; `input_tokens` is the cached plus fresh total,
            normalised to fresh-only as the OpenAI parser does.
        stop_reason: The stop reason read off the terminal event.
        label: The API the errors name.
        route: This call's `replay_route`.

    Returns:
        The response in agent6's canonical shape, its cost unpriced.
    """
    text_parts: list[str] = []
    tool_uses: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []
    cut = provider_types.cut_by(stop_reason) is not None
    cut_call = False
    for position, item in enumerate(items, 1):
        if not json_shape.is_object(item):
            continue
        itype = item.get("type")
        if itype == "message":
            parts = provider_types.content_parts(item.get("content"), f"{label} message.content")
            blocks.extend(part for part in parts if part.get("type") == "refusal")
            text = "".join(
                str(part.get("text", ""))
                for part in parts
                if part.get("type") in ("output_text", "text")
            )
            if text:
                text_parts.append(text)
                blocks.append({"type": "text", "text": text})
        elif itype == "reasoning":
            blocks.append(
                {
                    "type": "thinking",
                    "thinking": reasoning_text(item),
                    REPLAY_KEY: {
                        "wire": "responses",
                        "route": route,
                        "item": reasoning_input(item),
                    },
                }
            )
        elif itype == "function_call":
            last_of_cut = cut and position == len(items)
            if cut and item.get("status") == "incomplete":
                cut_call = True
                continue
            tool_use = _tool_use_of(item, n=len(tool_uses), label=label, last_of_cut=last_of_cut)
            if tool_use is None:
                cut_call = cut_call or last_of_cut
            else:
                tool_uses.append(tool_use)
                blocks.append({"type": "tool_use", **tool_use})
        elif itype == SEARCH_CALL:
            blocks.append({"type": SEARCH_CALL, "route": route, "item": item})
    text = "\n\n".join(text_parts)
    searches = web_searches(items)
    if tool_uses and stop_reason == "end_turn":
        # A turn that stopped to call tools says so, which arms the loop's empty-call detector.
        stop_reason = "tool_use"
    details = usage.get("input_tokens_details")
    cached = (
        usage_count(details.get("cached_tokens"), "input_tokens_details.cached_tokens", label=label)
        if json_shape.is_mapping(details)
        else 0
    )
    prompt_total = usage_count(usage.get("input_tokens"), "input_tokens", label=label)
    cached = min(cached, prompt_total)
    return provider_types.ProviderResponse(
        text=text,
        tool_uses=tuple(tool_uses),
        stop_reason=stop_reason,
        input_tokens=prompt_total - cached,
        output_tokens=usage_count(usage.get("output_tokens"), "output_tokens", label=label),
        cache_read_tokens=cached,
        cache_write_tokens=0,
        raw={"content": blocks, "usage": dict(usage), "output": items},
        web_searches=searches,
        web_searches_billed=len(searches),
        cut_call=cut_call,
    )


def stop_reason_of(response: Mapping[str, object], status: str) -> str:
    """Return the canonical stop reason of a terminal response object.

    Args:
        response: The response object.
        status: Its status: `completed`, `done` or `incomplete`.

    Returns:
        `max_tokens` for an output cap, the reported reason for another incompleteness,
        else `end_turn`.
    """
    if status != "incomplete":
        return "end_turn"
    details = provider_types.required_mapping(
        response.get("incomplete_details") or {}, "response.incomplete_details"
    )
    reason = str(details.get("reason") or "")
    return "max_tokens" if reason == "max_output_tokens" else (reason or "incomplete")


def stream_error(
    evt: Mapping[str, object], *, label: str, usage_limit_codes: frozenset[str] = frozenset()
) -> provider_types.ProviderError:
    """Return the error a `response.failed` or `error` frame carries, classified.

    Args:
        evt: The frame.
        label: The API the error names.
        usage_limit_codes: Codes that mean a plan window is exhausted, carried as a 429 so
            the loop backs off rather than failing.

    Returns:
        The error, with the status the retry policy reads.
    """
    response = evt.get("response")
    err = response.get("error") if json_shape.is_object(response) else evt.get("error", evt)
    if not json_shape.is_object(err):
        err = {"message": str(err or evt.get("message") or "unknown stream error")}
    code = str(err.get("code") or "")
    # The frame's own class, as for every provider's stream: a refused request is permanent.
    status = 429 if code in usage_limit_codes else transport.envelope_status(err)
    error_label = code or str(err.get("type") or "") or "error"
    detail = str(err.get("message") or code or "unknown error")
    tier_refused = provider_types.refuses_service_tier(err, status)
    if tier_refused:
        status = 400
    param = err.get("param")
    if code in ("unsupported_parameter", "unsupported_value") and param in (
        "reasoning.effort",
        "temperature",
    ):
        status = 400
    if param in ("service_tier", "reasoning.effort", "temperature"):
        detail += f' (param: "{param}")'
    if code in usage_limit_codes:
        plan = str(err.get("plan_type") or "")
        detail += f" ({label} {plan} plan usage limit)" if plan else f" ({label} usage limit)"
    return provider_types.response_error(
        err,
        f"{label} stream error: {error_label}: {detail}",
        status_code=status,
        tier_refused=tier_refused,
    )


@dataclasses.dataclass(slots=True)
class ResponsesStreamState:
    """What one Responses stream has delivered so far.

    Attributes:
        items: The final output items, from `output_item.done` or the terminal response.
        delta_text: The visible text pieces, in order.
        usage: The usage object, from the terminal or the failure response.
        stop_reason: The canonical stop reason once the terminal event arrived.
        done: Whether the terminal event arrived.
    """

    items: list[object] = dataclasses.field(default_factory=list)
    delta_text: list[str] = dataclasses.field(default_factory=list)
    usage: dict[str, object] = dataclasses.field(default_factory=dict)
    stop_reason: str = ""
    done: bool = False


def _track_block(
    clock: stream_lifecycle.StreamClock,
    blocks: dict[int, str],
    kind: str,
    evt: Mapping[str, object],
) -> None:
    """Keep the block timeout while any parallel call or reasoning item is open."""
    index = evt.get("output_index")
    slot = index if isinstance(index, int) else 0
    item = evt.get("item")
    added = (
        item.get("type")
        if kind == "response.output_item.added" and json_shape.is_object(item)
        else None
    )
    if added == "function_call" or kind == "response.function_call_arguments.delta":
        blocks[slot] = "mid-tool-call"
        clock.mark_output()
    elif (
        added == "reasoning"
        or kind in _REASONING_DELTAS
        or kind == "response.reasoning_summary_part.added"
    ):
        blocks[slot] = "mid-thinking"
    elif kind in TERMINAL_EVENTS or kind in ("error", "response.failed"):
        blocks.clear()
    elif kind in _BLOCK_ENDS:
        blocks.pop(slot, None)
    else:
        return
    if blocks:
        clock.enter_block(next(reversed(blocks.values())))
    else:
        clock.exit_block()


def consume_stream(  # noqa: PLR0912
    call: stream_lifecycle.SseCall,
    resp: httpx2.Response,
    clock: stream_lifecycle.StreamClock,
    state: ResponsesStreamState,
    *,
    label: str,
    error_of: Callable[[Mapping[str, object]], provider_types.ProviderError],
    text_delta_callback: Callable[[str], None] | None,
    thinking_delta_callback: Callable[[str], None] | None,
) -> None:
    """Read a Responses event stream into the state.

    Deltas feed the callbacks only; the content comes from the `output_item.done` items,
    reconciled against the terminal response object, where usage lives.

    Args:
        call: The SSE call, which records the failure frame.
        resp: The open 2xx response.
        clock: The watchdog's idle clock; every event marks it, and the first output ends
            prefill.
        state: The accumulator.
        label: The API the errors name.
        error_of: Classifies a failure frame.
        text_delta_callback: Receives visible text as it streams.
        thinking_delta_callback: Receives reasoning summaries and raw reasoning as they stream.

    Raises:
        ProviderError: A failed response or an unknown terminal status.
    """  # `error_of` builds the ProviderError named above
    summary_pieces = 0
    blocks: dict[int, str] = {}
    for _event, data in stream_lifecycle.sse_events(resp):
        clock.mark_data()
        data_str = data.strip()
        if not data_str or data_str == "[DONE]":
            continue
        try:
            evt = provider_types.required_mapping(
                json_input.loads(data_str), f"{label} stream event"
            )
        except json.JSONDecodeError:
            continue
        call.transcript.observe_serving(evt.get("response"))
        kind = str(evt.get("type", ""))
        _track_block(clock, blocks, kind, evt)
        if kind == "response.output_text.delta":
            piece = str(evt.get("delta", ""))
            if piece:
                clock.mark_output()
                state.delta_text.append(piece)
                if text_delta_callback is not None:
                    with contextlib.suppress(Exception):
                        text_delta_callback(piece)
        elif kind in _REASONING_DELTAS:
            piece = str(evt.get("delta", ""))
            if piece:
                clock.mark_output()
                summary_pieces += 1
                if thinking_delta_callback is not None:
                    with contextlib.suppress(Exception):
                        thinking_delta_callback(piece)
        elif kind == "response.reasoning_summary_part.added" and summary_pieces:
            # A new part is a new paragraph; the parts' own text carries no separator.
            if thinking_delta_callback is not None:
                with contextlib.suppress(Exception):
                    thinking_delta_callback("\n\n")
        elif kind == "response.output_item.done":
            clock.mark_output()
            state.items.append(evt.get("item"))
        elif kind in ("response.failed", "error"):
            failed = evt.get("response")
            failed_usage = failed.get("usage") if json_shape.is_object(failed) else None
            if json_shape.is_object(failed_usage):
                state.usage = failed_usage
            call.record(status=0, response=data_str[:8192])
            raise error_of(evt)
        elif kind in TERMINAL_EVENTS:
            _terminal(state, evt, kind, data_str, call=call, label=label, error_of=error_of)
            return


def _terminal(
    state: ResponsesStreamState,
    evt: Mapping[str, object],
    kind: str,
    data_str: str,
    *,
    call: stream_lifecycle.SseCall,
    label: str,
    error_of: Callable[[Mapping[str, object]], provider_types.ProviderError],
) -> None:
    """Fold the terminal event into the state.

    Args:
        state: The accumulator.
        evt: The terminal frame.
        kind: Its event type.
        data_str: Its raw data, recorded on a failure.
        call: The SSE call, which records the failure frame.
        label: The API the errors name.
        error_of: Classifies a failure frame.

    Raises:
        ProviderError: The response failed or ended with an unknown status.
    """  # `error_of` builds the ProviderError named above
    response = provider_types.required_mapping(
        evt.get("response") or {}, f"{label} {kind}.response"
    )
    evt_usage = response.get("usage")
    if json_shape.is_object(evt_usage):
        state.usage = evt_usage
    status = str(response.get("status") or kind.removeprefix("response."))
    if status == "failed":
        call.record(status=0, response=data_str[:8192])
        raise error_of(evt)
    if status not in ("completed", "incomplete", "done"):
        call.record(status=0, response=data_str[:8192])
        raise provider_types.ProviderError(f"{label} response ended with status {status}")
    final_items = response.get("output")
    if json_shape.is_array(final_items) and final_items:
        # The terminal response is the whole output; item.done events may be absent.
        state.items[:] = final_items
    state.stop_reason = stop_reason_of(response, status)
    state.done = True


def finish_stream(
    state: ResponsesStreamState, *, call: stream_lifecycle.SseCall, url: str, label: str, route: str
) -> provider_types.ProviderResponse:
    """Parse a finished stream and record its transcript entry.

    Args:
        state: The accumulator after the terminal event.
        call: The SSE call, which records the round-trip.
        url: The URL dialled, for the truncation error.
        label: The API the errors name.
        route: This call's `replay_route`.

    Returns:
        The parsed response; text deltas stand in for a missing final message item.

    Raises:
        ProviderError: The stream ended without a terminal response event (truncated), or
            its output items are malformed.
    """
    if not state.done:
        call.record(status=0, response="stream ended without a terminal response event")
        raise provider_types.ProviderError(
            f"{label} stream from {url} ended without response.completed; upstream appears cut off."
        )
    try:
        parsed = parse_output_items(
            state.items, usage=state.usage, stop_reason=state.stop_reason, label=label, route=route
        )
    except provider_types.WIRE_SHAPE_ERRORS as exc:
        raise provider_types.ProviderError(
            f"{label} stream output did not match the wire shape: {exc!r}"
            " (malformed 2xx event; retryable)"
        ) from exc
    parsed = dataclasses.replace(parsed, serving=call.transcript.serving)
    if not parsed.text and state.delta_text:
        # Text deltas without a final message item keep what the operator watched arrive.
        text = "".join(state.delta_text)
        parsed = dataclasses.replace(
            parsed,
            text=text,
            raw={**parsed.raw, "content": [{"type": "text", "text": text}, *parsed.raw["content"]]},
        )
    call.record(
        status=200,
        response={
            **parsed.serving.wire_fields(),
            "output": parsed.raw.get("output", []),
            "usage": state.usage,
            "status": state.stop_reason,
        },
    )
    return parsed
