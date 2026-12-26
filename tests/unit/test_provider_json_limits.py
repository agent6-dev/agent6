# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A provider reads JSON past Python's limits as malformed JSON.

`json.loads` raises `ValueError` for a 5,000-digit integer and `RecursionError` for deep
nesting; past a handler that names `json.JSONDecodeError`, either crashed the run.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any
from unittest import mock

import pytest

from agent6.providers import anthropic, openai, provider_types, responses

BIG = "1" * 5000
DEEP = "[" * 100_000 + "]" * 100_000
# Parses, then overflowed a recursive reader after the parse (`copy.deepcopy` of the call).
NESTED_500 = "[" * 500 + "]" * 500
VALUES = pytest.mark.parametrize(
    "value", [BIG, DEEP, NESTED_500], ids=["5000-digits", "deep", "500-deep"]
)
TOOLS = [
    provider_types.ToolDefinition(
        name="read_file",
        description="d",
        input_schema={"type": "object", "properties": {"x": {"type": "array"}}},
    ),
    provider_types.ToolDefinition(name="run_verify_command", description="d", input_schema={}),
]


class _Stream:
    """The part of a streaming httpx2 response the SSE reader uses."""

    def __init__(self, lines: list[str]) -> None:
        self.status_code = 200
        self.headers: dict[str, str] = {}
        self._lines = lines

    def __enter__(self) -> _Stream:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def iter_lines(self) -> list[str]:
        return self._lines

    def read(self) -> bytes:
        return b""

    def iter_bytes(self) -> Iterator[bytes]:
        yield b""


def _ignore(_text: str) -> None:
    return None


def _call(provider: Any, lines: list[str]) -> provider_types.ProviderResponse:
    with mock.patch("agent6.providers.stream_lifecycle.http_stream", return_value=_Stream(lines)):
        return provider.call(
            system="",
            messages=[{"role": "user", "content": "go"}],
            tools=TOOLS,
            text_delta_callback=_ignore,
        )


def _frames(*frames: dict[str, Any] | str) -> list[str]:
    return [
        line
        for frame in frames
        for line in (f"data: {frame if isinstance(frame, str) else json.dumps(frame)}", "")
    ]


def _chat(*deltas: dict[str, Any], finish: str, raw: str = "") -> provider_types.ProviderResponse:
    chunks: list[dict[str, Any]] = [
        {"choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas
    ]
    chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    chunks.append({"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    lines = _frames(*([raw] if raw else []), *chunks, "[DONE]")
    return _call(openai.OpenAIProvider(api_key="k", model="kimi"), lines)


@VALUES
def test_openai_tool_arguments_past_the_limits_reach_dispatch_malformed(value: str) -> None:
    """The arguments parse let the limit errors escape, so the run crashed."""
    function = {"name": "read_file", "arguments": '{"x": ' + value + "}"}
    call = {"index": 0, "id": "c1", "type": "function", "function": function}
    (use,) = _chat({"tool_calls": [call]}, finish="tool_calls").tool_uses
    assert list(use["input"]) == ["_raw_arguments"], str(use)[:200]


@VALUES
@pytest.mark.parametrize(
    ("template", "expected"),
    [
        ("{v}", None),
        ('<tool_call>{{"name": "read_file", "arguments": {{"x": {v}}}}}</tool_call>', None),
        ('{{"name": "read_file", "arguments": "{{\\"x\\": {v}}}"}}', "_raw_arguments"),
        ("<function=read_file><parameter=x>\n[{v}]\n</parameter></function>", "x"),
        ("<function=run_verify_command><parameter=x>\n[{v}]\n</parameter></function>", "x"),
    ],
    ids=["bare", "tool-call-tag", "double-encoded", "xml-declared", "xml-undeclared"],
)
def test_openai_reply_text_past_the_limits_is_scanned_as_malformed(
    value: str, template: str, expected: str | None
) -> None:
    """The scan for a call written in the reply text let the limit errors escape."""
    resp = _chat({"content": template.format(v=value)}, finish="stop")
    if expected is None:
        assert resp.tool_uses == () and resp.text, str(resp)[:200]
    else:
        (use,) = resp.tool_uses
        assert list(use["input"]) == [expected], str(use)[:200]
        if expected == "x":
            assert isinstance(use["input"]["x"], str)  # schema validation names the problem


@VALUES
def test_openai_a_frame_past_the_limits_is_skipped(value: str) -> None:
    """A frame past the limits crashed the run; a frame that is not JSON is skipped."""
    resp = _chat({"content": "hi"}, finish="stop", raw=value)
    assert resp.text == "hi"


def _responses(*events: dict[str, Any] | str) -> provider_types.ProviderResponse:
    provider = responses.ResponsesProvider(
        api_key="k", model="r", base_url="https://models.example/v1"
    )
    return _call(provider, _frames(*events))


def _completed(*items: dict[str, Any]) -> dict[str, Any]:
    usage = {"input_tokens": 1, "output_tokens": 1}
    response = {"status": "completed", "output": list(items), "usage": usage}
    return {"type": "response.completed", "response": response}


@VALUES
def test_responses_function_call_arguments_past_the_limits_reach_dispatch_malformed(
    value: str,
) -> None:
    """The arguments parse let the limit errors escape, so the run crashed."""
    item = {
        "type": "function_call",
        "call_id": "c1",
        "name": "read_file",
        "arguments": '{"x": ' + value + "}",
    }
    (use,) = _responses(_completed(item)).tool_uses
    assert list(use["input"]) == ["_raw_arguments"], str(use)[:200]


@VALUES
def test_responses_a_frame_past_the_limits_is_skipped(value: str) -> None:
    """A frame past the limits crashed the run; a frame that is not JSON is skipped."""
    message = {"type": "message", "content": [{"type": "output_text", "text": "hi"}]}
    resp = _responses(value, _completed(message))
    assert resp.text == "hi"


def _anthropic(*events: dict[str, Any] | str) -> provider_types.ProviderResponse:
    start = {"type": "message_start", "message": {"usage": {"input_tokens": 1}}}
    provider = anthropic.AnthropicProvider(api_key="k", model="claude-test")
    return _call(provider, _frames(start, *events))


@VALUES
def test_anthropic_a_frame_past_the_limits_is_a_provider_error(value: str) -> None:
    """A frame past the limits crashed the run; a frame that is not JSON is a retried error."""
    with pytest.raises(provider_types.ProviderError, match="stream event was not JSON"):
        _anthropic(value)


@pytest.mark.parametrize(
    ("value", "why"),
    [
        (BIG, "an integer has 5000 digits; the limit is 4300"),
        (DEEP, "the value is nested 100001 levels deep; the limit is 100"),
        (NESTED_500, "the value is nested 501 levels deep; the limit is 100"),
    ],
    ids=["5000-digits", "deep", "500-deep"],
)
def test_anthropic_tool_input_past_the_limits_is_a_provider_error(value: str, why: str) -> None:
    """Tool input past the limits crashed the run, or read as a mismatched wire shape."""
    block: dict[str, Any] = {"type": "tool_use", "id": "t1", "name": "read_file", "input": {}}
    delta = {"type": "input_json_delta", "partial_json": '{"x": ' + value + "}"}
    with pytest.raises(provider_types.ProviderError) as caught:
        _anthropic(
            {"type": "content_block_start", "index": 0, "content_block": block},
            {"type": "content_block_delta", "index": 0, "delta": delta},
            {"type": "content_block_stop", "index": 0},
        )
    assert str(caught.value) == f"Anthropic tool_use input JSON did not parse: {why}"
