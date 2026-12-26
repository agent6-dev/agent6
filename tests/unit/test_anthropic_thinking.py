# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for Anthropic extended-thinking wiring.

Validate that the provider's ``effort`` level:

* enables the ``thinking`` block per model: adaptive + output_config.effort
  with summarized display on every Claude model but the old ones, the mapped
  ``budget_tokens`` on those and on a model that is not Claude, always lifting
  ``max_tokens`` for room to answer;
* keeps an explicit ``temperature`` alongside thinking;
* sends disabled thinking for off and leaves it unset by default;
* preserves streamed ``thinking`` blocks (with signature) in the
  reconstructed assistant content so they round-trip on the next turn.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import httpx2
import pytest

from agent6.config import model as config_model
from agent6.providers import anthropic, anthropic_parse, provider_types, request_headers
from tests import provider_endpoint


class _FakeResponse:
    def __init__(self, *, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self.headers: dict[str, str] = {}
        self._payload = payload
        self.text = ""

    @property
    def content(self) -> bytes:
        return json.dumps(self._payload).encode()


def _ok_payload() -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def _capture_body(monkeypatch: pytest.MonkeyPatch, bodies: list[dict[str, Any]]) -> None:
    def fake_post(url: str, **kwargs: Any) -> _FakeResponse:
        bodies.append(json.loads(kwargs["content"]))
        return _FakeResponse(status_code=200, payload=_ok_payload())

    monkeypatch.setattr("agent6.providers.transport.http_post", fake_post)


def test_auto_on_another_model_avoids_the_workers_unsupported_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = config_model.Config.model_validate(
        {
            "providers": {"a": {"backend": "anthropic"}},
            "models": {"default": {"model": "a/claude-opus-4-8", "effort": "xhigh"}},
        }
    )
    bodies: list[dict[str, Any]] = []
    _capture_body(monkeypatch, bodies)

    def call(selector: str, extra_body: dict[str, Any] | None = None) -> None:
        child = cfg.with_model_settings("worker", cfg.child_settings(selector))
        selected = child.role_settings("worker")
        provider = anthropic.AnthropicProvider(
            api_key="sk-test",
            model=selected.route.model,
            effort=selected.effort,
            extra_body=extra_body or {},
        )
        provider.call(system="sys", messages=[{"role": "user", "content": "x"}])

    with pytest.raises(provider_types.ProviderError, match=r"thinking budget.*xhigh"):
        call("a/claude-sonnet-4-5")
    call("auto:a/claude-sonnet-4-5")
    assert "thinking" not in bodies[0]
    call("max:a/claude-sonnet-4-5", {"thinking": {"type": "disabled"}})
    assert bodies[1]["thinking"] == {"type": "disabled"}


@pytest.mark.parametrize("level", ["low", "medium", "high"])
def test_thinking_enables_budget_and_keeps_temperature(
    monkeypatch: pytest.MonkeyPatch, level: str
) -> None:
    bodies: list[dict[str, Any]] = []
    _capture_body(monkeypatch, bodies)
    provider = anthropic.AnthropicProvider(
        api_key="sk-test", model="claude-sonnet-4-5", prompt_caching=False, effort=level
    )
    provider.call(
        system="sys",
        messages=[{"role": "user", "content": "x"}],
        temperature=0.0,
        max_tokens=8192,
    )
    body = bodies[0]
    budget = anthropic._THINKING_BUDGET_TOKENS[level]
    assert body["thinking"] == {"type": "enabled", "budget_tokens": budget}
    assert body["temperature"] == 0.0
    # max_tokens must exceed the thinking budget so the model can answer.
    assert body["max_tokens"] > budget


@pytest.mark.parametrize(
    "model",
    ["claude-sonnet-5", "claude-opus-5", "claude-opus-4-8", "claude-fable-5", "claude-haiku-5-5"],
)
def test_adaptive_models_use_adaptive_effort_and_summary(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    # budget_tokens is a 400 on these models; adaptive plus effort goes, with summarized display.
    bodies: list[dict[str, Any]] = []
    _capture_body(monkeypatch, bodies)
    provider = anthropic.AnthropicProvider(
        api_key="sk-test", model=model, prompt_caching=False, effort="high"
    )
    provider.call(
        system="sys",
        messages=[{"role": "user", "content": "x"}],
        temperature=0.0,
        max_tokens=8192,
    )
    body = bodies[0]
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert body["output_config"] == {"effort": "high"}
    assert body["temperature"] == 0.0
    assert body["max_tokens"] > anthropic._THINKING_BUDGET_TOKENS["high"]


@pytest.mark.parametrize("model", ["claude-opus-4-6", "claude-sonnet-4-6"])
def test_46_generation_uses_adaptive_with_summarized_display(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    # The 4.6 generation defaults display to summarized; the request names that default.
    bodies: list[dict[str, Any]] = []
    _capture_body(monkeypatch, bodies)
    provider = anthropic.AnthropicProvider(
        api_key="sk-test", model=model, prompt_caching=False, effort="medium"
    )
    provider.call(
        system="sys",
        messages=[{"role": "user", "content": "x"}],
        temperature=0.0,
        max_tokens=8192,
    )
    body = bodies[0]
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert body["output_config"] == {"effort": "medium"}
    assert body["temperature"] == 0.0


@pytest.mark.parametrize("model", ["claude-sonnet-4-5", "claude-haiku-4-5-20251001"])
def test_legacy_models_keep_budget_tokens(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    bodies: list[dict[str, Any]] = []
    _capture_body(monkeypatch, bodies)
    provider = anthropic.AnthropicProvider(
        api_key="sk-test", model=model, prompt_caching=False, effort="high"
    )
    provider.call(
        system="sys",
        messages=[{"role": "user", "content": "x"}],
        temperature=0.0,
        max_tokens=8192,
    )
    body = bodies[0]
    assert body["thinking"] == {
        "type": "enabled",
        "budget_tokens": anthropic._THINKING_BUDGET_TOKENS["high"],
    }
    assert "output_config" not in body


_BUDGET_NAMES = (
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
_LEVELS = ("low", "medium", "high", "xhigh", "max")


def _sent(monkeypatch: pytest.MonkeyPatch, model: str, effort: str | None) -> dict[str, Any]:
    """Return the body that a call at the effort sends; None is `auto`."""
    bodies: list[dict[str, Any]] = []
    _capture_body(monkeypatch, bodies)
    anthropic.AnthropicProvider(
        api_key="sk-test", model=model, prompt_caching=False, effort=effort
    ).call(system="sys", messages=[{"role": "user", "content": "x"}], max_tokens=8192)
    return bodies[0]


def _whole(model: str, max_tokens: int, **fields: Any) -> dict[str, Any]:
    return {
        "system": [{"type": "text", "text": "sys"}],
        "messages": [{"role": "user", "content": "x"}],
        "model": model,
        "max_tokens": max_tokens,
        **fields,
    }


@pytest.mark.parametrize("model", [*(f"claude-{name}" for name in _BUDGET_NAMES), "glm-4.6"])
def test_a_budget_model_sends_these_whole_bodies(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    """An old Claude model, or a model that is not Claude, took the fields of the newest."""
    assert _sent(monkeypatch, model, None) == _whole(model, 8192)
    assert _sent(monkeypatch, model, "off") == _whole(model, 8192, thinking={"type": "disabled"})
    for level, budget in (("low", 4096), ("medium", 8192), ("high", 16384)):
        assert _sent(monkeypatch, model, level) == _whole(
            model, budget + 8192, thinking={"type": "enabled", "budget_tokens": budget}
        )
    for level in ("xhigh", "max"):
        with pytest.raises(provider_types.ProviderError) as refused:
            _sent(monkeypatch, model, level)
        assert str(refused.value) == (
            f"{model} uses a thinking budget; effort accepts off, low, medium, high, not '{level}'"
        )
        assert refused.value.fatal


@pytest.mark.parametrize(
    ("model", "auto"),
    [
        ("claude-mythos-preview", _whole("claude-mythos-preview", 8192)),
        ("claude-opus-4-8", _whole("claude-opus-4-8", 8192)),
        ("claude-opus-5-6", _whole("claude-opus-5-6", 24576, thinking={"type": "adaptive"})),
        ("claude-sonnet-5-6", _whole("claude-sonnet-5-6", 8192)),
    ],
)
def test_an_adaptive_model_sends_these_whole_bodies(
    monkeypatch: pytest.MonkeyPatch, model: str, auto: dict[str, Any]
) -> None:
    """A model that takes adaptive thinking lost its level, its summary or its room to answer."""
    assert _sent(monkeypatch, model, None) == auto
    assert _sent(monkeypatch, model, "off") == _whole(model, 8192, thinking={"type": "disabled"})
    for level in _LEVELS:
        assert _sent(monkeypatch, model, level) == _whole(
            model,
            24576,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": level},
        )


@pytest.mark.parametrize(
    "model",
    [
        "anthropic/claude-opus-6",
        "claude-opus-6",
        "claude-opus-6-20270101",
        "claude-opus-6@20270101",
        "claude-opus-6[1m]",
        "us.anthropic.claude-opus-6-v1:0",
    ],
)
def test_an_unlisted_claude_model_sends_what_the_newest_sends(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    """A family that came out after the release got a budget, and a refusal at `xhigh` and `max`."""
    for effort in (None, "off", *_LEVELS):
        newest = _sent(monkeypatch, "claude-sonnet-5-6", effort)
        assert _sent(monkeypatch, model, effort) == {**newest, "model": model}


@pytest.mark.parametrize(
    "model",
    [
        "anthropic/claude-4.8-opus-20260528",
        "anthropic/claude-opus-4.6",
        "anthropic/claude-opus-4.8",
        "claude-opus-4-10",
        "claude-opus-4-6",
        "claude-opus-4-7",
        "claude-opus-4-8",
        "us.anthropic.claude-opus-4-6-v1",
    ],
)
def test_a_later_opus_4_is_not_taken_for_opus_4(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    """A version with a dot got a budget; `opus-4` in the list also begins the later ids."""
    assert _sent(monkeypatch, model, "max")["output_config"] == {"effort": "max"}


@pytest.mark.parametrize(
    "model",
    [
        "Claude-Sonnet-4-5",
        "anthropic/claude-3.7-sonnet",
        "anthropic/claude-4-sonnet",
        "anthropic/claude-4.1-opus-20250805",
        "anthropic/claude-4.5-haiku-20251001",
        "anthropic/claude-opus-4.5",
        "claude-haiku-4-5@20251001",
        "claude-opus-4-20250514",
        "claude-opus-4-5-20251101",
        "claude-sonnet-4-5[1m]",
        "us.anthropic.claude-opus-4-5-20251101-v1:0",
    ],
)
def test_every_spelling_of_an_old_model_takes_the_budget(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    """A prefix, a date, a dot, a suffix or a leading version hid an old model from the list."""
    body = _sent(monkeypatch, model, "high")
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 16384}
    assert "output_config" not in body


def test_thinking_off_is_a_plain_call(monkeypatch: pytest.MonkeyPatch) -> None:
    bodies: list[dict[str, Any]] = []
    _capture_body(monkeypatch, bodies)
    provider = anthropic.AnthropicProvider(
        api_key="sk-test", model="claude-test", prompt_caching=False, effort="off"
    )
    provider.call(
        system="sys",
        messages=[{"role": "user", "content": "x"}],
        temperature=0.3,
        max_tokens=8192,
    )
    body = bodies[0]
    assert body["thinking"] == {"type": "disabled"}
    assert body["temperature"] == 0.3
    assert body["max_tokens"] == 8192


def test_thinking_unset_is_a_plain_call(monkeypatch: pytest.MonkeyPatch) -> None:
    bodies: list[dict[str, Any]] = []
    _capture_body(monkeypatch, bodies)
    provider = anthropic.AnthropicProvider(
        api_key="sk-test", model="claude-test", prompt_caching=False
    )
    provider.call(
        system="sys",
        messages=[{"role": "user", "content": "x"}],
        temperature=0.0,
        max_tokens=8192,
    )
    assert "thinking" not in bodies[0]


def test_nonstreaming_thinking_requires_its_replay_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "content": [{"type": "thinking", "thinking": "unsigned"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }

    def fake_post(url: str, **kwargs: Any) -> _FakeResponse:
        return _FakeResponse(status_code=200, payload=payload)

    monkeypatch.setattr("agent6.providers.transport.http_post", fake_post)
    provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test")
    with pytest.raises(provider_types.ProviderError, match="signature"):
        provider.call(system="sys", messages=[{"role": "user", "content": "go"}])


def test_request_drops_foreign_block_without_sending_empty_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bodies: list[dict[str, Any]] = []
    _capture_body(monkeypatch, bodies)
    provider = anthropic.AnthropicProvider(
        api_key="sk-test", model="claude-test", prompt_caching=False
    )
    provider.call(
        system="sys",
        messages=[
            {"role": "user", "content": "before"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "foreign",
                        "chatgpt_reasoning": {"type": "reasoning", "id": "rs_1"},
                    }
                ],
            },
            {"role": "user", "content": "after"},
        ],
    )
    assert bodies[0]["messages"] == [
        {"role": "user", "content": "before"},
        {"role": "user", "content": "after"},
    ]


def test_request_with_no_nonempty_messages_is_not_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_post(url: str, **kwargs: Any) -> _FakeResponse:
        raise AssertionError("an empty Messages request reached the transport")

    monkeypatch.setattr("agent6.providers.transport.http_post", fail_post)
    provider = anthropic.AnthropicProvider(
        api_key="sk-test", model="claude-test", prompt_caching=False
    )
    with pytest.raises(provider_types.ProviderError, match="no nonempty messages") as exc_info:
        provider.call(system="sys", messages=[{"role": "assistant", "content": []}])
    assert exc_info.value.fatal  # a shaping refusal never clears on retry


def test_request_drops_unsigned_thinking_but_keeps_anthropic_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bodies: list[dict[str, Any]] = []
    _capture_body(monkeypatch, bodies)
    provider = anthropic.AnthropicProvider(
        api_key="sk-test", model="claude-test", prompt_caching=False
    )
    provider.call(
        system="sys",
        messages=[
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "foreign reasoning"},
                    {
                        "type": "thinking",
                        "thinking": "anthropic reasoning",
                        "signature": "sig_1",
                    },
                    {"type": "text", "text": "answer"},
                ],
            },
            {"role": "user", "content": "continue"},
        ],
    )
    assert bodies[0]["messages"][0]["content"] == [
        {"type": "thinking", "thinking": "anthropic reasoning", "signature": "sig_1"},
        {"type": "text", "text": "answer"},
    ]


def test_an_extra_body_max_tokens_is_sent_as_written_or_refused_under_the_thinking_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An extra_body max_tokens up to the thinking budget is refused, naming both numbers."""
    bodies: list[dict[str, Any]] = []
    _capture_body(monkeypatch, bodies)

    def call(cap: int) -> None:
        anthropic.AnthropicProvider(
            api_key="sk-test",
            model="claude-sonnet-4-5",
            prompt_caching=False,
            effort="high",
            extra_body={"max_tokens": cap},
        ).call(system="sys", messages=[{"role": "user", "content": "go"}])

    for cap in (1000, 16384):
        with pytest.raises(provider_types.ProviderError) as exc_info:
            call(cap)
        assert str(exc_info.value) == (
            f"extra_body.max_tokens {cap} is not above the thinking budget 16384 (effort high);"
            " raise it or lower the effort"
        )
        assert exc_info.value.fatal  # a config refusal never clears on retry
    assert bodies == []
    call(20000)  # less than the budget and the room to answer that agent6 adds
    assert bodies[0]["max_tokens"] == 20000


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize(("effort", "cap"), [("high", 24576), (None, 2048)])
def test_a_call_with_a_cap_of_its_own_does_not_get_the_models_maximum(
    streamed: bool, effort: str | None, cap: int
) -> None:
    """Pin the numbers of the short calls: a summary, a commit message, a repeat check."""
    with provider_endpoint.messages() as (url, sent):
        provider = anthropic.AnthropicProvider(
            api_key="sk-test",
            model="claude-sonnet-5-6",
            base_url=url,
            effort=effort,
            output_limit=128_000,
        )
        provider.call(
            system="sys",
            messages=[{"role": "user", "content": "go"}],
            max_tokens=2048,
            text_delta_callback=(lambda _piece: None) if streamed else None,
        )
    assert ("thinking" in sent[0].body) is (effort is not None)
    assert sent[0].body["max_tokens"] == cap


def test_required_prompt_cache_beta_is_merged_with_extra_betas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    headers: list[dict[str, str]] = []

    def fake_post(url: str, **kwargs: Any) -> _FakeResponse:
        headers.append(kwargs["headers"])
        return _FakeResponse(status_code=200, payload=_ok_payload())

    monkeypatch.setattr("agent6.providers.transport.http_post", fake_post)
    provider = anthropic.AnthropicProvider(
        api_key="sk-test",
        model="claude-test",
        prompt_caching=True,
        extra_headers=request_headers.HeaderSet.from_config(
            {"Anthropic-Beta": "interleaved-thinking-2025-05-14"}
        ),
    )
    provider.call(system="sys", messages=[{"role": "user", "content": "go"}])
    assert set(headers[0]["anthropic-beta"].split(",")) == {
        "prompt-caching-2024-07-31",
        "interleaved-thinking-2025-05-14",
    }


class _FakeStreamResponse:
    def __init__(self, *, status_code: int, lines: list[str]) -> None:
        self.status_code = status_code
        self.headers: dict[str, str] = {}
        self._lines = lines

    def __enter__(self) -> _FakeStreamResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def iter_lines(self) -> list[str]:
        return self._lines

    def read(self) -> bytes:
        return b""


def _sse(events: list[tuple[str, dict[str, Any]]]) -> list[str]:
    out: list[str] = []
    for et, data in events:
        out.append(f"event: {et}")
        out.append(f"data: {json.dumps(data)}")
        out.append("")
    return out


def _thinking_then_tool_stream() -> list[str]:
    """A thinking block (with signature) followed by a tool_use block."""
    return _sse(
        [
            (
                "message_start",
                {
                    "message": {
                        "usage": {
                            "input_tokens": 5,
                            "cache_read_input_tokens": 0,
                            "cache_creation_input_tokens": 0,
                        }
                    }
                },
            ),
            (
                "content_block_start",
                {"index": 0, "content_block": {"type": "thinking", "thinking": ""}},
            ),
            (
                "content_block_delta",
                {"index": 0, "delta": {"type": "thinking_delta", "thinking": "let me "}},
            ),
            (
                "content_block_delta",
                {"index": 0, "delta": {"type": "thinking_delta", "thinking": "think"}},
            ),
            (
                "content_block_delta",
                {"index": 0, "delta": {"type": "signature_delta", "signature": "sig-abc"}},
            ),
            ("content_block_stop", {"index": 0}),
            (
                "content_block_start",
                {
                    "index": 1,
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
                    "index": 1,
                    "delta": {"type": "input_json_delta", "partial_json": '{"path": "."}'},
                },
            ),
            ("content_block_stop", {"index": 1}),
            (
                "message_delta",
                {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 7}},
            ),
            ("message_stop", {}),
        ]
    )


def test_streaming_preserves_thinking_blocks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    provider = anthropic.AnthropicProvider(
        api_key="sk-test",
        model="claude-test",
        prompt_caching=False,
        transcript_sink=sink,
        effort="high",
    )

    def fake_stream(method: str, url: str, **kwargs: Any) -> _FakeStreamResponse:
        return _FakeStreamResponse(status_code=200, lines=_thinking_then_tool_stream())

    monkeypatch.setattr(httpx2.Client, "stream", staticmethod(fake_stream))

    resp = provider.call(
        system="sys",
        messages=[{"role": "user", "content": "x"}],
        text_delta_callback=lambda _s: None,
    )

    # The thinking block survives with its signature and precedes the tool_use block.
    blocks = resp.raw["content"]
    assert blocks[0] == {
        "type": "thinking",
        "thinking": "let me think",
        "signature": "sig-abc",
    }
    assert blocks[1]["type"] == "tool_use"
    assert blocks[1]["input"] == {"path": "."}
    assert resp.stop_reason == "tool_use"


def test_two_text_blocks_in_a_response_stay_separated() -> None:
    """Two text blocks in a response stay separated in the settled text."""
    resp = anthropic_parse.parse_response(
        {
            "content": [
                {"type": "text", "text": "First message."},
                {"type": "thinking", "thinking": "hm", "signature": "sig"},
                {"type": "text", "text": "Second message."},
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
    )
    assert resp.text == "First message.\n\nSecond message."


@pytest.mark.parametrize("level", ["xhigh", "max"])
def test_top_effort_is_sent_to_an_adaptive_model_or_refused_for_fixed_budgets(
    monkeypatch: pytest.MonkeyPatch, level: str
) -> None:
    """A top level never collapses to high on the wire."""
    bodies: list[dict[str, Any]] = []
    _capture_body(monkeypatch, bodies)
    messages = [{"role": "user", "content": "x"}]
    anthropic.AnthropicProvider(api_key="", model="claude-opus-4-6").call(
        system="s", messages=messages, reasoning_effort=level
    )
    assert bodies[0]["output_config"] == {"effort": level}
    with pytest.raises(provider_types.ProviderError, match="off, low, medium, high"):
        anthropic.AnthropicProvider(api_key="", model="claude-sonnet-4-5", effort=level).call(
            system="s", messages=messages
        )
    assert len(bodies) == 1
