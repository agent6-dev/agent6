# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for AnthropicProvider SSE streaming.

Validate that when a ``text_delta_callback`` is supplied, the provider:

* takes the streaming code path (sets ``stream: true`` in the body);
* fans text deltas to the callback as they arrive;
* reassembles a ProviderResponse with shape identical to the
  non-streaming path (text + tool_uses + usage + stop_reason);
* records a transcript identical in shape to non-streaming;
* handles tool_use blocks whose ``input_json_delta`` chunks span
  multiple SSE events.
"""

from __future__ import annotations

import contextlib
import json
import pathlib
import time
from collections.abc import Iterator
from typing import Any

import httpx2
import pytest

from agent6 import budget as agent6_budget
from agent6 import kinds
from agent6.providers import anthropic, provider_types, stream_lifecycle, token_command
from tests import provider_endpoint


class FakeStreamResponse:
    """Mimics the subset of httpx2 streaming Response we use."""

    def __init__(
        self,
        *,
        status_code: int,
        lines: list[str],
        error_body: str = "",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._lines = lines
        self._error_body = error_body
        # The real httpx2 Response always exposes headers; the error path reads Retry-After.
        self.headers: dict[str, str] = headers or {}

    def __enter__(self) -> FakeStreamResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def iter_lines(self) -> list[str]:
        return self._lines

    def read(self) -> bytes:
        return self._error_body.encode("utf-8")

    def iter_bytes(self) -> Iterator[bytes]:
        yield self._error_body.encode("utf-8")


def _sse(events: list[tuple[str, dict[str, Any]]]) -> list[str]:
    """Turn (event_type, data) pairs into the raw lines httpx2 `iter_lines()` would yield."""
    out: list[str] = []
    for et, data in events:
        out.append(f"event: {et}")
        out.append(f"data: {json.dumps(data)}")
        out.append("")
    return out


def _basic_text_stream() -> list[str]:
    return _sse(
        [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_1",
                        "role": "assistant",
                        "content": [],
                        "usage": {
                            "input_tokens": 42,
                            "cache_read_input_tokens": 7,
                            "cache_creation_input_tokens": 0,
                        },
                    },
                },
            ),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "hello"},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": " world"},
                },
            ),
            (
                "content_block_stop",
                {"type": "content_block_stop", "index": 0},
            ),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 9},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
    )


def _tool_use_stream() -> list[str]:
    """tool_use whose input arrives in 3 input_json_delta chunks."""
    return _sse(
        [
            (
                "message_start",
                {
                    "message": {
                        "usage": {
                            "input_tokens": 10,
                            "cache_read_input_tokens": 0,
                            "cache_creation_input_tokens": 0,
                        }
                    }
                },
            ),
            (
                "content_block_start",
                {
                    "index": 0,
                    "content_block": {
                        "type": "tool_use",
                        "id": "tu_xyz",
                        "name": "read_file",
                        "input": {},
                    },
                },
            ),
            (
                "content_block_delta",
                {
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": '{"pa'},
                },
            ),
            (
                "content_block_delta",
                {
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": 'th": '},
                },
            ),
            (
                "content_block_delta",
                {
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": '"."}'},
                },
            ),
            ("content_block_stop", {"index": 0}),
            (
                "message_delta",
                {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 4}},
            ),
            ("message_stop", {}),
        ]
    )


@pytest.mark.parametrize("truncated", [False, True])
def test_streaming_does_not_invent_cache_counts(
    monkeypatch: pytest.MonkeyPatch, truncated: bool
) -> None:
    """A missing stream cache count stays unreported on success and failure."""
    lines = [
        line.replace(', "cache_read_input_tokens": 7', "").replace(
            ', "cache_creation_input_tokens": 0', ""
        )
        for line in _basic_text_stream()
    ]
    if truncated:
        lines = lines[:-3]

    def fake_stream(*_args: Any, **_kwargs: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=lines)

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test")
    if truncated:
        with pytest.raises(provider_types.ProviderError) as exc:
            provider.call(
                system="sys",
                messages=[{"role": "user", "content": "hi"}],
                text_delta_callback=lambda _s: None,
            )
        usage = exc.value.usage
        assert usage is not None
    else:
        usage = provider.call(
            system="sys",
            messages=[{"role": "user", "content": "hi"}],
            text_delta_callback=lambda _s: None,
        ).usage
    assert usage.cache_read_tokens is None
    assert usage.cache_write_tokens is None


def test_streaming_calls_back_on_each_text_delta(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    provider = anthropic.AnthropicProvider(
        api_key="sk-test", model="claude-test", prompt_caching=False, transcript_sink=sink
    )

    captured_bodies: list[dict[str, Any]] = []

    def fake_stream(method: str, url: str, **kwargs: Any) -> FakeStreamResponse:
        assert method == "POST"
        body = json.loads(kwargs["content"])
        captured_bodies.append(body)
        return FakeStreamResponse(status_code=200, lines=_basic_text_stream())

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))

    pieces: list[str] = []
    resp = provider.call(
        system="sys",
        messages=[{"role": "user", "content": "x"}],
        text_delta_callback=pieces.append,
    )

    assert captured_bodies[0]["stream"] is True
    assert pieces == ["hello", " world"]
    assert resp.text == "hello world"
    assert resp.stop_reason == "end_turn"
    assert resp.input_tokens == 42
    assert resp.output_tokens == 9
    assert resp.cache_read_tokens == 7
    # raw is shaped like a non-streaming response, so the assistant-block reconstruction works.
    assert resp.raw["content"] == [{"type": "text", "text": "hello world"}]
    assert resp.raw["stop_reason"] == "end_turn"

    # Transcript records the synthesised response, not raw SSE.
    files = list((tmp_path / "transcripts").glob("*.json"))
    assert len(files) == 1
    doc = json.loads(files[0].read_text(encoding="utf-8"))
    assert doc["response"]["status"] == 200
    assert doc["response"]["body"]["content"] == [{"type": "text", "text": "hello world"}]


def test_streaming_reassembles_tool_use_input_across_deltas(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    provider = anthropic.AnthropicProvider(
        api_key="sk-test", model="claude-test", prompt_caching=False, transcript_sink=sink
    )

    def fake_stream(method: str, url: str, **kwargs: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=_tool_use_stream())

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))

    pieces: list[str] = []
    resp = provider.call(
        system="sys",
        messages=[{"role": "user", "content": "x"}],
        text_delta_callback=pieces.append,
    )

    assert pieces == []  # tool_use has no text_delta callbacks
    assert resp.text == ""
    assert len(resp.tool_uses) == 1
    tu = resp.tool_uses[0]
    assert tu["name"] == "read_file"
    assert tu["id"] == "tu_xyz"
    assert tu["input"] == {"path": "."}
    assert resp.stop_reason == "tool_use"


def test_a_quiet_tool_use_block_outlives_the_mid_stream_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The HTTP watchdog must not end a tool call while its input is still being written."""
    monkeypatch.setattr(stream_lifecycle, "STREAM_WATCHDOG_TICK_S", 0.01)
    limits = kinds.StreamLimits(idle_timeout_s=0.1, block_idle_timeout_s=1.0)

    def chunks() -> Iterator[bytes]:
        for line in _tool_use_stream():
            if line == "event: content_block_delta":
                time.sleep(0.25)
            yield f"{line}\n".encode()

    def fake_stream(*args: Any, **kwargs: Any) -> contextlib.closing[httpx2.Response]:
        return contextlib.closing(httpx2.Response(200, content=chunks()))

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    provider = anthropic.AnthropicProvider(
        api_key="sk-test", model="claude-test", stream_limits=limits
    )
    resp = provider.call(
        system="sys",
        messages=[{"role": "user", "content": "x"}],
        text_delta_callback=lambda _: None,
    )
    assert resp.tool_uses == ({"id": "tu_xyz", "name": "read_file", "input": {"path": "."}},)


def test_streaming_callback_exception_does_not_break_stream(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A callback that raises does not take the run down."""
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    provider = anthropic.AnthropicProvider(
        api_key="sk-test", model="claude-test", prompt_caching=False, transcript_sink=sink
    )

    def fake_stream(method: str, url: str, **kwargs: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=_basic_text_stream())

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))

    def boom(_piece: str) -> None:
        raise RuntimeError("renderer exploded")

    resp = provider.call(
        system="sys",
        messages=[{"role": "user", "content": "x"}],
        text_delta_callback=boom,
    )

    assert resp.text == "hello world"
    assert resp.stop_reason == "end_turn"


def _truncated_text_stream() -> list[str]:
    """A stream cut off mid-message: message_start, a text delta, then EOF with no stops."""
    return _sse(
        [
            (
                "message_start",
                {
                    "message": {
                        "usage": {
                            "input_tokens": 500,
                            "cache_read_input_tokens": 100,
                            "cache_creation_input_tokens": 0,
                        }
                    }
                },
            ),
            (
                "content_block_start",
                {"index": 0, "content_block": {"type": "text", "text": ""}},
            ),
            (
                "content_block_delta",
                {
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "I will now edit the file"},
                },
            ),
        ]
    )


def test_streaming_premature_end_without_message_stop_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A clean EOF before `message_stop` raises a retryable ProviderError.

    The loop re-issues the request; partial content and its input tokens are never recorded as
    finished.
    """
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    provider = anthropic.AnthropicProvider(
        api_key="sk-test", model="claude-test", prompt_caching=False, transcript_sink=sink
    )

    def fake_stream(method: str, url: str, **kwargs: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=_truncated_text_stream())

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))

    pieces: list[str] = []
    with pytest.raises(provider_types.ProviderError, match="ended prematurely"):
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=pieces.append,
        )
    # The delta was fanned to the callback before the cut, but the call itself fails.
    assert pieces == ["I will now edit the file"]


def test_streaming_error_event_raises_and_records_transcript(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A mid-stream `error` event raises a retryable ProviderError and is kept in the transcript."""
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    provider = anthropic.AnthropicProvider(
        api_key="sk-test", model="claude-test", prompt_caching=False, transcript_sink=sink
    )
    lines = _sse(
        [
            ("message_start", {"message": {"usage": {"input_tokens": 5}}}),
            (
                "error",
                {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}},
            ),
        ]
    )

    def fake_stream(method: str, url: str, **kwargs: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=lines)

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))

    with pytest.raises(provider_types.ProviderError, match="overloaded_error"):
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _p: None,
        )
    files = list((tmp_path / "transcripts").glob("*.json"))
    assert len(files) == 1
    doc = json.loads(files[0].read_text(encoding="utf-8"))
    assert doc["response"]["status"] == 200
    assert "overloaded_error" in doc["response"]["body"]


def test_streaming_propagates_http_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    provider = anthropic.AnthropicProvider(
        api_key="sk-test", model="claude-test", prompt_caching=False, transcript_sink=sink
    )

    def fake_stream(method: str, url: str, **kwargs: Any) -> FakeStreamResponse:
        return FakeStreamResponse(
            status_code=429,
            lines=[],
            error_body='{"error":{"type":"rate_limit"}}',
        )

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))

    with pytest.raises(provider_types.ProviderError):
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _p: None,
        )


def test_streaming_redirect_status_is_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test")

    def fake_stream(method: str, url: str, **kwargs: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=307, lines=[], error_body="moved")

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    with pytest.raises(provider_types.ProviderError) as exc_info:
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _piece: None,
        )
    assert exc_info.value.status_code == 307


def test_streaming_429_captures_retry_after(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    provider = anthropic.AnthropicProvider(
        api_key="sk-test", model="claude-test", prompt_caching=False, transcript_sink=sink
    )

    def fake_stream(method: str, url: str, **kwargs: Any) -> FakeStreamResponse:
        return FakeStreamResponse(
            status_code=429,
            lines=[],
            error_body='{"error":{"type":"rate_limit"}}',
            headers={"retry-after": "30"},
        )

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))

    with pytest.raises(provider_types.ProviderError) as exc_info:
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _p: None,
        )
    assert exc_info.value.status_code == 429
    assert exc_info.value.retry_after_s == 30.0  # threaded from the header


def test_non_streaming_path_unchanged_when_callback_is_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """With no callback the provider never opens a stream; bench runs rely on that path."""
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    provider = anthropic.AnthropicProvider(
        api_key="sk-test", model="claude-test", prompt_caching=False, transcript_sink=sink
    )

    stream_called = False

    def fake_stream(*_a: Any, **_kw: Any) -> FakeStreamResponse:
        nonlocal stream_called
        stream_called = True
        return FakeStreamResponse(status_code=200, lines=[])

    class _R:
        status_code = 200
        text = ""

        def __init__(self) -> None:
            self.headers: dict[str, str] = {}

        content = json.dumps(
            {
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
        ).encode()

    def fake_post(*_a: Any, **_kw: Any) -> _R:
        return _R()

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    monkeypatch.setattr("agent6.providers.transport.http_post", fake_post)

    resp = provider.call(system="sys", messages=[{"role": "user", "content": "x"}])
    assert resp.text == "ok"
    assert not stream_called


def test_streaming_refreshes_token_command_on_401(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    # A token_command stream whose bearer expired refreshes and retries once on a 401.
    counter = tmp_path / "n"
    script = (
        f'n=$(cat "{counter}" 2>/dev/null || echo 0); '
        f'n=$((n + 1)); printf %s "$n" > "{counter}"; printf "tok%s" "$n"'
    )
    base = (
        "https://us-east5-aiplatform.googleapis.com/v1/projects/p/locations/us-east5"
        "/publishers/anthropic/models"
    )
    provider = anthropic.AnthropicProvider(
        api_key="",
        model="claude-x",
        base_url=base,
        deployment="vertex",
        auth_style="bearer",
        prompt_caching=False,
        credential=token_command.CommandToken(["sh", "-c", script], ttl_s=1000.0),
    )
    seen_auth: list[str | None] = []
    responses = [
        FakeStreamResponse(status_code=401, lines=[], error_body='{"error":"expired"}'),
        FakeStreamResponse(status_code=200, lines=_basic_text_stream()),
    ]

    def fake_stream(method: str, url: str, **kwargs: Any) -> FakeStreamResponse:
        seen_auth.append(kwargs["headers"].get("authorization"))
        return responses[len(seen_auth) - 1]

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    resp = provider.call(
        system="sys",
        messages=[{"role": "user", "content": "x"}],
        text_delta_callback=lambda _p: None,
    )
    assert seen_auth == ["Bearer tok1", "Bearer tok2"]  # refreshed bearer on retry
    assert "hello" in resp.text


def test_streaming_with_budget_requires_usage_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget = agent6_budget.BudgetTracker(max_usd=-1, max_tokens_fallback=1, max_plan_points=-1)
    provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test", budget=budget)
    lines = _sse(
        [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_1",
                        "role": "assistant",
                        "content": [],
                    },
                },
            ),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "ok"},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
            ("message_stop", {"type": "message_stop"}),
        ]
    )

    def fake_stream(method: str, url: str, **kwargs: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=lines)

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    with pytest.raises(provider_types.ProviderError) as exc_info:
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _p: None,
        )
    # Missing accounting is a transient stream-integrity failure, not a 422 about the request body.
    assert exc_info.value.status_code is None
    (usage,) = budget.snapshot().per_model.values()
    assert (usage.calls, usage.input_tokens, usage.output_tokens) == (1, 0, 0)
    assert budget.estimate_usd() == (0.0, True)


def test_foreign_opaque_blocks_never_reach_the_wire() -> None:
    """Foreign opaque blocks never reach the wire.

    A cross-provider resume can carry another wire's opaque replay state; sent verbatim it
    would 400.
    """
    from agent6.providers import anthropic

    messages = [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "plan",
                    "chatgpt_reasoning": {"type": "reasoning", "id": "rs_1"},
                },
                {"type": "text", "text": "hi"},
            ],
        },
        {"role": "user", "content": "next"},
    ]
    out = anthropic.shape_anthropic_messages(messages)
    assert out[0]["content"] == [{"type": "text", "text": "hi"}]
    assert out[1] is messages[1]
    original = messages[0]["content"]
    assert isinstance(original, list)
    assert "chatgpt_reasoning" in original[0]  # caller list untouched


def _complete_stream(
    *,
    input_tokens: object = 1,
    output_tokens: object = 1,
    block: dict[str, Any] | None = None,
    stop_reason: object = "end_turn",
) -> list[str]:
    block = block or {"type": "text", "text": ""}
    return _sse(
        [
            ("message_start", {"message": {"usage": {"input_tokens": input_tokens}}}),
            ("content_block_start", {"index": 0, "content_block": block}),
            ("content_block_stop", {"index": 0}),
            (
                "message_delta",
                {"delta": {"stop_reason": stop_reason}, "usage": {"output_tokens": output_tokens}},
            ),
            ("message_stop", {}),
        ]
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("input_tokens", -1),
        ("input_tokens", 1.5),
        ("input_tokens", True),
        ("output_tokens", -1),
        ("output_tokens", 1.5),
        ("output_tokens", True),
    ],
)
def test_streaming_usage_counts_are_non_negative_integers(
    monkeypatch: pytest.MonkeyPatch, field: str, value: object
) -> None:
    lines = (
        _complete_stream(input_tokens=value)
        if field == "input_tokens"
        else _complete_stream(output_tokens=value)
    )

    def fake_stream(method: str, url: str, **request: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=lines)

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test")
    with pytest.raises(provider_types.ProviderError, match=rf"usage\.{field}"):
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _piece: None,
        )


@pytest.mark.parametrize(
    "block",
    [
        {"type": "text", "text": True},
        {"type": "thinking", "thinking": True},
        {"type": "redacted_thinking", "data": True},
        {"type": "tool_use", "id": 1, "name": "read_file", "input": {"path": "."}},
    ],
)
def test_streaming_content_fields_are_not_coerced(
    monkeypatch: pytest.MonkeyPatch, block: dict[str, Any]
) -> None:
    def fake_stream(method: str, url: str, **request: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=_complete_stream(block=block))

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test")
    with pytest.raises(provider_types.ProviderError, match="content"):
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _piece: None,
        )


def test_streaming_terminal_event_requires_a_stop_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_stream(method: str, url: str, **request: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=_complete_stream(stop_reason=None))

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test")
    with pytest.raises(provider_types.ProviderError, match="stop_reason"):
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _piece: None,
        )


def test_streaming_scalar_error_keeps_its_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    lines = _sse([("error", {"type": "error", "error": "upstream disconnected"})])

    def fake_stream(method: str, url: str, **request: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=lines)

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test")
    with pytest.raises(provider_types.ProviderError, match="upstream disconnected"):
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _piece: None,
        )


@pytest.mark.parametrize(
    ("error_type", "status"),
    [
        ("billing_error", 402),
        ("request_too_large", 413),
        ("rate_limit_error", 429),
        ("api_error", 500),
        ("overloaded_error", 529),
    ],
)
def test_streaming_error_keeps_the_anthropic_status(
    monkeypatch: pytest.MonkeyPatch, error_type: str, status: int
) -> None:
    lines = _sse([("error", {"type": "error", "error": {"type": error_type, "message": "failed"}})])

    def fake_stream(method: str, url: str, **request: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=lines)

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test")
    with pytest.raises(provider_types.ProviderError) as exc_info:
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _piece: None,
        )
    assert exc_info.value.status_code == status


def test_streaming_error_message_scrubs_the_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    api_key = "sk-ant-stream-error-secret"
    lines = _sse(
        [
            (
                "error",
                {
                    "type": "error",
                    "error": {"type": "authentication_error", "message": f"bad key {api_key}"},
                },
            )
        ]
    )

    def fake_stream(method: str, url: str, **request: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=lines)

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    provider = anthropic.AnthropicProvider(api_key=api_key, model="claude-test")
    with pytest.raises(provider_types.ProviderError) as exc_info:
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _piece: None,
        )
    assert api_key not in str(exc_info.value)
    assert "<REDACTED>" in str(exc_info.value)


def test_streaming_preserves_unknown_content_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    block = {"type": "future_block", "opaque": {"value": 7}}

    def fake_stream(method: str, url: str, **request: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=_complete_stream(block=block))

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test")
    response = provider.call(
        system="sys",
        messages=[{"role": "user", "content": "x"}],
        text_delta_callback=lambda _piece: None,
    )
    assert response.raw["content"] == [block]


def test_streaming_thinking_requires_its_replay_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    block = {"type": "thinking", "thinking": "reasoning without a signature"}

    def fake_stream(method: str, url: str, **request: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=_complete_stream(block=block))

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test")
    with pytest.raises(provider_types.ProviderError, match="signature"):
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _piece: None,
        )


def test_streaming_completed_tool_input_must_be_valid_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines = _sse(
        [
            ("message_start", {"message": {"usage": {"input_tokens": 1}}}),
            (
                "content_block_start",
                {
                    "index": 0,
                    "content_block": {
                        "type": "tool_use",
                        "id": "tu_1",
                        "name": "read_file",
                        "input": {},
                    },
                },
            ),
            (
                "content_block_delta",
                {
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": '{"path":'},
                },
            ),
            ("content_block_stop", {"index": 0}),
            (
                "message_delta",
                {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 1}},
            ),
            ("message_stop", {}),
        ]
    )

    def fake_stream(method: str, url: str, **request: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=lines)

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test")
    with pytest.raises(provider_types.ProviderError, match="tool_use input JSON"):
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _piece: None,
        )


@pytest.mark.parametrize("delta", [{"stop_reason": "end_turn"}, {}])
def test_streaming_message_stop_refuses_an_open_content_block_without_a_cut(
    monkeypatch: pytest.MonkeyPatch,
    delta: dict[str, str],
) -> None:
    lines = _sse(
        [
            ("message_start", {"message": {"usage": {"input_tokens": 1}}}),
            (
                "content_block_start",
                {"index": 0, "content_block": {"type": "text", "text": ""}},
            ),
            (
                "message_delta",
                {"delta": delta, "usage": {"output_tokens": 1}},
            ),
            ("message_stop", {}),
        ]
    )

    def fake_stream(method: str, url: str, **request: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=lines)

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test")
    with pytest.raises(provider_types.ProviderError, match="before content block 0 stopped"):
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _piece: None,
        )


def test_streaming_malformed_json_event_is_not_silently_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines = _complete_stream()
    lines[2:2] = ["event: ping", "data: {not-json}", ""]

    def fake_stream(method: str, url: str, **request: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=lines)

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test")
    with pytest.raises(provider_types.ProviderError, match="event was not JSON"):
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _piece: None,
        )


def test_streaming_combines_all_data_lines_in_an_sse_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines = [
        "event: message_start",
        'data: {"message": {"usage":',
        'data: {"input_tokens": 1}}}',
        "",
        *_complete_stream()[3:],
    ]

    def fake_stream(method: str, url: str, **request: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=lines)

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test")
    response = provider.call(
        system="sys",
        messages=[{"role": "user", "content": "x"}],
        text_delta_callback=lambda _piece: None,
    )
    assert response.stop_reason == "end_turn"


def test_a_stream_cut_mid_event_reads_as_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stream cut mid-event reads as cut, never as a malformed event."""
    lines = [*_complete_stream()[:3], 'data: {"type": "content_block_de']

    def fake_stream(method: str, url: str, **request: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=lines)

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test")
    with pytest.raises(provider_types.ProviderError, match="no message_stop"):
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _piece: None,
        )


def test_an_unknown_block_streaming_a_delta_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unknown block streaming a text delta is an error, so its type is never lost."""
    block = {"type": "future_block", "opaque": {"value": 7}}
    lines = _complete_stream(block=block)
    lines[6:6] = _sse(
        [("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "hi"}})]
    )

    def fake_stream(method: str, url: str, **request: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=lines)

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test")
    with pytest.raises(provider_types.ProviderError, match="'future_block' streamed a text_delta"):
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _piece: None,
        )


# --- a reply that was cut off -----------------------------------------------


@pytest.mark.parametrize(
    ("capture", "content", "cut_call", "output", "read", "write"),
    [
        (
            "tool-after-text",
            [{"type": "text", "text": "I'll write the file in\")."}],
            True,
            400,
            0,
            8227,
        ),
        ("tool-alone", [], True, 500, 0, 8236),
        (
            "text",
            [
                {
                    "type": "text",
                    "text": "A hash table is a data structure that maps keys to values and"
                    " key into an integer",
                }
            ],
            False,
            60,
            0,
            3113,
        ),
        (
            "thinking",
            [
                {
                    "type": "thinking",
                    "thinking": "I'm working out the primes under 500 with digit sum\n\n",
                    "signature": "c2lnbmF0dXJl",
                }
            ],
            False,
            300,
            2429,
            705,
        ),
    ],
)
def test_captured_cut_replies(
    capture: str, content: list[dict[str, str]], cut_call: bool, output: int, read: int, write: int
) -> None:
    """The API stops cut text and thinking blocks, but leaves a cut tool call open."""
    path = pathlib.Path(__file__).with_name("data") / f"anthropic-cut-{capture}.sse"
    budget = agent6_budget.BudgetTracker(
        max_usd=-1, max_tokens_fallback=100_000, max_plan_points=-1
    )
    with provider_endpoint.serve(path.read_text(encoding="utf-8")) as (url, _calls):
        provider = anthropic.AnthropicProvider(
            api_key="sk-test", base_url=url, model="claude-test", budget=budget
        )
        reply = provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _piece: None,
        )
    assert (reply.stop_reason, reply.cut_call, reply.tool_uses) == ("max_tokens", cut_call, ())
    assert reply.raw["content"] == content
    (usage,) = budget.snapshot().per_model.values()
    assert usage.calls == 1
    for counts in (reply, usage):
        assert (counts.input_tokens, counts.output_tokens) == (98, output)
        assert (counts.cache_read_tokens, counts.cache_write_tokens) == (read, write)


_Events = list[tuple[str, dict[str, Any]]]


def _block(index: int, block: dict[str, Any], *deltas: dict[str, Any]) -> _Events:
    """Return the events of one content block that stopped."""
    return [
        ("content_block_start", {"index": index, "content_block": block}),
        *(("content_block_delta", {"index": index, "delta": delta}) for delta in deltas),
        ("content_block_stop", {"index": index}),
    ]


def _said(index: int) -> _Events:
    delta = {"type": "text_delta", "text": "On it."}
    return _block(index, {"type": "text", "text": ""}, delta)


def _thought(index: int) -> _Events:
    deltas = (
        {"type": "thinking_delta", "thinking": "plan"},
        {"type": "signature_delta", "signature": "sig"},
    )
    return _block(index, {"type": "thinking", "thinking": "", "signature": ""}, *deltas)


def _tool(index: int, arguments: str, kind: str = "tool_use", **fields: Any) -> _Events:
    block: dict[str, Any] = {
        "type": kind,
        "id": f"tu_{index}",
        "name": "read_file",
        "input": {},
        **fields,
    }
    deltas = [{"type": "input_json_delta", "partial_json": arguments}] if arguments else []
    return _block(index, block, *deltas)


def _ended(*blocks: _Events, stop_reason: str) -> list[str]:
    """Return the lines of a stream that holds the blocks and names the stop reason."""
    end = {"delta": {"stop_reason": stop_reason}, "usage": {"output_tokens": 9}}
    return _sse(
        [
            ("message_start", {"message": {"usage": {"input_tokens": 5}}}),
            *(event for block in blocks for event in block),
            ("message_delta", end),
            ("message_stop", {}),
        ]
    )


_WHOLE = '{"path": "a.py"}'
_CUT = '{"path": "a.py"'
_TEXT_BLOCK = {"type": "text", "text": "On it."}
_THINKING_BLOCK = {"type": "thinking", "thinking": "plan", "signature": "sig"}
_REDACTED_BLOCK = {"type": "redacted_thinking", "data": "opaque"}


def _use(index: int) -> dict[str, Any]:
    return {
        "type": "tool_use",
        "id": f"tu_{index}",
        "name": "read_file",
        "input": {"path": "a.py"},
    }


@pytest.mark.parametrize(
    ("blocks", "content", "cut_call"),
    [
        # Built frames: a cut inside a string, before argument text or after a block stop.
        ([_tool(0, '{"path": "a.')[:-1]], [], True),
        ([_tool(0, "")[:-1]], [], True),
        ([_tool(0, "12")], [], True),
        ([_tool(0, _CUT)], [], True),
        ([_tool(0, _WHOLE), _tool(1, _CUT)[:-1]], [_use(0)], True),
        ([_tool(0, ""), _tool(1, _CUT)[:-1]], [{**_use(0), "input": {}}], True),
        ([_said(0), _tool(1, _CUT)[:-1]], [_TEXT_BLOCK], True),
        ([_said(0), _tool(1, '{"query": "a"', "server_tool_use")[:-1]], [_TEXT_BLOCK], True),
        ([_thought(0), _tool(1, _CUT)[:-1]], [_THINKING_BLOCK], True),
        ([_tool(0, _WHOLE), _thought(1), _tool(2, _CUT)[:-1]], [_use(0)], True),
        # Built frames: the API stopped text and thinking and never cut a call after valid JSON.
        ([_tool(0, _WHOLE)[:-1]], [], True),
        ([_said(0)[:-1]], [_TEXT_BLOCK], False),
        ([_thought(0)[:-2]], [], False),
        ([_thought(0)[:-1]], [_THINKING_BLOCK], False),
        ([_said(0), _thought(1)[:-1]], [_TEXT_BLOCK], False),
        ([_tool(0, _WHOLE)], [_use(0)], False),
        ([_tool(0, "", input={"path": "a.py"})], [_use(0)], False),
        ([_tool(0, _WHOLE), _said(1)], [_use(0), _TEXT_BLOCK], False),
        ([_tool(0, ""), _said(1)], [{**_use(0), "input": {}}, _TEXT_BLOCK], False),
        ([_said(0), _thought(1)], [_TEXT_BLOCK], False),
        ([_said(0), _thought(1), _block(2, _REDACTED_BLOCK)], [_TEXT_BLOCK], False),
        ([_thought(0), _said(1)], [_THINKING_BLOCK, _TEXT_BLOCK], False),
        (
            [_thought(0), _block(1, _REDACTED_BLOCK)],
            [_THINKING_BLOCK, _REDACTED_BLOCK],
            False,
        ),
    ],
    ids=[
        "in its JSON",
        "no argument text",
        "no object",
        "invalid JSON in a stopped block",
        "after a complete call",
        "after a call without arguments",
        "after text",
        "a hosted call",
        "after thinking alone",
        "after a complete call and thinking",
        "open call with valid JSON",
        "open text",
        "open thinking without a signature",
        "open signed thinking",
        "text, then open signed thinking",
        "complete",
        "complete in its first event",
        "complete, then text",
        "no argument text, then text",
        "text, then thinking",
        "text, then both kinds of thinking",
        "thinking, then text",
        "thinking alone",
    ],
)
@pytest.mark.parametrize("stop", ["max_tokens", "model_context_window_exceeded"])
def test_a_cut_stream_keeps_what_the_next_request_can_send(
    monkeypatch: pytest.MonkeyPatch,
    blocks: list[_Events],
    content: list[dict[str, Any]],
    cut_call: bool,
    stop: str,
) -> None:
    """Cut JSON failed the call, which was billed again; a call without argument text ran."""
    requests: list[str] = []

    def fake_stream(method: str, url: str, **request: Any) -> FakeStreamResponse:
        requests.append(url)
        return FakeStreamResponse(status_code=200, lines=_ended(*blocks, stop_reason=stop))

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test")
    resp = provider.call(
        system="sys",
        messages=[{"role": "user", "content": "x"}],
        text_delta_callback=lambda _piece: None,
    )
    calls = [block for block in content if block["type"] == "tool_use"]
    assert resp.tool_uses == tuple(
        {key: call[key] for key in ("id", "name", "input")} for call in calls
    )
    assert resp.raw["content"] == content
    assert (resp.cut_call, resp.stop_reason) == (cut_call, stop)
    assert (resp.input_tokens, resp.output_tokens) == (5, 9)
    assert len(requests) == 1


def test_the_transcript_of_a_cut_reply_keeps_its_last_thinking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    def fake_stream(method: str, url: str, **request: Any) -> FakeStreamResponse:
        lines = _ended(_said(0), _thought(1), stop_reason="max_tokens")
        return FakeStreamResponse(status_code=200, lines=lines)

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    provider = anthropic.AnthropicProvider(
        api_key="sk-test", model="claude-test", transcript_sink=sink
    )
    resp = provider.call(
        system="sys",
        messages=[{"role": "user", "content": "x"}],
        text_delta_callback=lambda _piece: None,
    )
    assert resp.raw["content"] == [_TEXT_BLOCK]
    (path,) = (tmp_path / "transcripts").glob("*.json")
    recorded = json.loads(path.read_text(encoding="utf-8"))["response"]["body"]
    assert recorded["content"] == [_TEXT_BLOCK, _THINKING_BLOCK]


@pytest.mark.parametrize(
    "lines",
    [
        _ended(_tool(0, '{"path": '), _said(1), stop_reason="max_tokens"),
        _ended(_tool(0, '{"path": '), stop_reason="tool_use"),
        _ended(_tool(0, '{"path": '), stop_reason="max_tokens")[:-6],
        [*_ended(_tool(0, '{"path": '), stop_reason="x")[:-6], *_sse([("message_stop", {})])],
        [
            *_ended(_tool(0, '{"path": '), stop_reason="x")[:-6],
            *_sse([("error", {"error": {"type": "overloaded_error", "message": "busy"}})]),
        ],
        [
            *_ended(_tool(0, '{"path": ')[:-1], _tool(1, _WHOLE)[:-1], stop_reason="x")[:-6],
            *_sse([("content_block_stop", {"index": 0}), ("content_block_stop", {"index": 1})]),
            *_ended(stop_reason="max_tokens")[3:],
        ],
    ],
    ids=[
        "another block starts",
        "a stop reason that is no cut",
        "no end of the message",
        "no stop reason",
        "an error event",
        "a parallel block stops",
    ],
)
def test_only_the_last_call_of_a_cut_reply_may_not_parse(
    monkeypatch: pytest.MonkeyPatch, lines: list[str]
) -> None:
    """Every other call whose input does not parse fails as before, and bills what it did."""

    def fake_stream(method: str, url: str, **request: Any) -> FakeStreamResponse:
        return FakeStreamResponse(status_code=200, lines=lines)

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))
    provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test")
    with pytest.raises(provider_types.ProviderError, match="tool_use input JSON") as caught:
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _piece: None,
        )
    usage = caught.value.usage
    assert usage is not None and (usage.input_tokens, usage.output_tokens) == (5, 0)
