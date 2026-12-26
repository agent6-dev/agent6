# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A provider's `extra_body` merges one way on every backend, and owned keys refuse at load."""

from __future__ import annotations

import dataclasses
import pathlib
import time
from collections.abc import Callable
from typing import Any

import pydantic
import pytest

from agent6.config import model as config_model
from agent6.config import provider_config, secret_store
from agent6.providers import (
    anthropic,
    chatgpt,
    oauth,
    oauth_protocol,
    openai,
    responses,
    transport,
)

_MESSAGES = [{"role": "user", "content": "x"}]


class _BuiltError(Exception):
    """Carries the body a call would send, raised in place of sending it."""

    def __init__(self, body: dict[str, Any]) -> None:
        super().__init__()
        self.body = body


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def run(call: transport.ProviderCall) -> object:
        raise _BuiltError(call.body)

    monkeypatch.setattr(transport.ProviderCall, "run", run)


def _body(provider: Any) -> dict[str, Any]:
    with pytest.raises(_BuiltError) as built:
        provider.call(system="s", messages=_MESSAGES, temperature=0.2, max_tokens=1000)
    return built.value.body


def _anthropic(extra_body: dict[str, Any]) -> anthropic.AnthropicProvider:
    return anthropic.AnthropicProvider(
        api_key="k",
        model="claude-sonnet-4-5",
        prompt_caching=False,
        effort="high",
        extra_body=extra_body,
    )


def _openai(extra_body: dict[str, Any]) -> openai.OpenAIProvider:
    return openai.OpenAIProvider(
        api_key="k",
        model="deepseek/deepseek-r1",
        base_url="https://openrouter.ai/api/v1",
        reasoning_effort="low",
        extra_body=extra_body,
    )


def _responses(extra_body: dict[str, Any]) -> responses.ResponsesProvider:
    return responses.ResponsesProvider(
        api_key="k",
        model="gpt-x",
        base_url="https://example.test/v1",
        reasoning_effort="low",
        extra_body=extra_body,
    )


@pytest.fixture
def make_chatgpt(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[dict[str, Any]], chatgpt.ChatGPTProvider]:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    entry = provider_config.ChatGPTProviderEntry(backend="chatgpt")
    grant = oauth.stored_grant_for(
        oauth_protocol.TokenGrant("AT0", "RT1", 3600), entry, now=time.time()
    )
    secret_store.save_oauth_grant("chatgpt", dataclasses.replace(grant, account_id="acct-1"))
    credential = oauth.OAuthCredential("chatgpt", entry)

    def make(extra_body: dict[str, Any]) -> chatgpt.ChatGPTProvider:
        return chatgpt.ChatGPTProvider(
            model="gpt-5-codex",
            provider_name="chatgpt",
            credential=credential,
            account_id="acct-1",
            base_url="https://chatgpt.com/backend-api/codex",
            reasoning_effort="low",
            extra_body=extra_body,
        )

    return make


def test_the_anthropic_body() -> None:
    """A thinking table beside the role's effort was refused mid-run, as a conflict."""
    base = _body(_anthropic({}))
    assert base["max_tokens"] == 24576 and base["temperature"] == 0.2
    assert base["thinking"] == {"type": "enabled", "budget_tokens": 16384}
    # A tuning key replaces agent6's value.
    assert _body(_anthropic({"temperature": 0.7})) == {**base, "temperature": 0.7}
    # A key under a table agent6 writes merges into it.
    assert _body(_anthropic({"thinking": {"display": "omitted"}})) == {
        **base,
        "thinking": {"type": "enabled", "budget_tokens": 16384, "display": "omitted"},
    }
    # A key on the effort's paths takes the effort: no budget, so the cap returns.
    assert _body(_anthropic({"thinking": {"type": "disabled"}})) == {
        **base,
        "max_tokens": 1000,
        "temperature": 0.2,
        "thinking": {"type": "disabled"},
    }


@pytest.mark.parametrize(
    ("effort", "extra_body", "budget"),
    [
        ("high", {}, 16384),
        (None, {"thinking": {"type": "enabled", "budget_tokens": 4096}}, 4096),
        ("high", {"thinking": {"type": "enabled", "budget_tokens": 16384}}, 16384),
    ],
)
def test_only_the_anthropic_cap_follows_the_thinking_block_sent(
    effort: str | None, extra_body: dict[str, Any], budget: int
) -> None:
    """A thinking block raised the output cap but also suppressed the set temperature."""
    provider = anthropic.AnthropicProvider(
        api_key="k",
        model="claude-sonnet-4-5",
        prompt_caching=False,
        effort=effort,
        extra_body=extra_body,
    )
    assert _body(provider) == {
        "system": [{"type": "text", "text": "s"}],
        "messages": _MESSAGES,
        "max_tokens": budget + anthropic.DEFAULT_MAX_TOKENS,
        "temperature": 0.2,
        "model": "claude-sonnet-4-5",
        "thinking": {"type": "enabled", "budget_tokens": budget},
    }


def test_the_openai_body() -> None:
    """`extra_body.reasoning = { exclude = true }` beside the role's effort was refused mid-run."""
    base = _body(_openai({}))
    assert base["reasoning"] == {"effort": "low"} and base["temperature"] == 0.2
    assert _body(_openai({"temperature": 0.7})) == {**base, "temperature": 0.7}
    assert _body(_openai({"reasoning": {"exclude": True}})) == {
        **base,
        "reasoning": {"effort": "low", "exclude": True},
    }
    assert _body(_openai({"reasoning": {"effort": "high"}})) == {
        **base,
        "reasoning": {"effort": "high"},
    }
    # OpenRouter takes one of `reasoning.effort` and `reasoning.max_tokens`.
    assert _body(_openai({"reasoning": {"max_tokens": 2000}})) == {
        **base,
        "reasoning": {"max_tokens": 2000},
    }


def test_the_responses_body() -> None:
    """`extra_body.reasoning.summary` beside the role's effort was refused mid-run."""
    base = _body(_responses({}))
    assert base["reasoning"] == {"effort": "low", "summary": "auto"}
    assert base["temperature"] == 0.2 and "max_output_tokens" not in base
    assert _body(_responses({"temperature": 0.7})) == {**base, "temperature": 0.7}
    assert _body(_responses({"max_output_tokens": 50000})) == {**base, "max_output_tokens": 50000}
    assert _body(_responses({"reasoning": {"summary": "detailed"}})) == {
        **base,
        "reasoning": {"effort": "low", "summary": "detailed"},
    }
    # An extra_body effort still streams a summary.
    assert _body(_responses({"reasoning": {"effort": "high"}})) == {
        **base,
        "reasoning": {"effort": "high", "summary": "auto"},
    }


def test_the_chatgpt_body(
    make_chatgpt: Callable[[dict[str, Any]], chatgpt.ChatGPTProvider],
) -> None:
    """`extra_body.reasoning` beside the role's effort was refused mid-run."""
    base = _body(make_chatgpt({}))
    assert base["reasoning"] == {"effort": "low", "summary": "auto"} and "temperature" not in base
    assert _body(make_chatgpt({"metadata": {"a": 1}})) == {**base, "metadata": {"a": 1}}
    assert _body(make_chatgpt({"reasoning": {"summary": "detailed"}})) == {
        **base,
        "reasoning": {"effort": "low", "summary": "detailed"},
    }
    assert _body(make_chatgpt({"reasoning": {"effort": "high"}})) == {
        **base,
        "reasoning": {"effort": "high", "summary": "auto"},
    }


@pytest.mark.parametrize(
    "extra_body",
    [
        {"reasoning": {}},
        {"thinking": {}},
        {"output_config": {}},
        {"reasoning": {"x": {}}},
        {"reasoning_effort": {}},
        {"max_tokens": {}},
        {"temperature": {}},
    ],
)
def test_an_empty_extra_body_table_changes_no_request(
    make_chatgpt: Callable[[dict[str, Any]], chatgpt.ChatGPTProvider], extra_body: dict[str, Any]
) -> None:
    """`extra_body.reasoning = {}` took the role's effort: the Responses body sent no effort."""
    for make in (_anthropic, _openai, _responses, make_chatgpt):
        assert _body(make(extra_body)) == _body(make({})), make


@pytest.mark.parametrize(
    ("entry", "key"),
    [
        ({"backend": "anthropic"}, "stream"),
        ({"backend": "anthropic"}, "tools"),
        ({"backend": "openai", "base_url": "https://example.test/v1"}, "stream"),
        ({"backend": "openai", "base_url": "https://example.test/v1"}, "tools"),
        ({"backend": "openai", "base_url": "https://example.test/v1"}, "response_format"),
        ({"backend": "responses", "base_url": "https://example.test/v1"}, "stream"),
        ({"backend": "chatgpt"}, "stream"),
        ({"backend": "chatgpt"}, "max_output_tokens"),
        ({"backend": "chatgpt"}, "prompt_cache_key"),
    ],
)
def test_an_owned_key_refuses_at_load(entry: dict[str, Any], key: str) -> None:
    """`extra_body.stream` loaded and was dropped from every request without a word."""
    raw = {"providers": {"x": {**entry, "extra_body": {key: False}}}}
    with pytest.raises(pydantic.ValidationError, match=f"agent6 controls {key} on this backend"):
        config_model.Config.model_validate(raw)
