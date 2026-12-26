# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for the `stream_*_timeout_s` keys of a `[providers.<name>]` entry.

Each test sets one key short, builds the provider through `role_providers`, and checks that
the reply ends at that key's limit, not at the default. The idle texts print whole seconds.
"""

from __future__ import annotations

import pathlib
import time
from typing import Any
from unittest import mock

import pytest

from agent6 import budget as agent6_budget
from agent6.app import role_providers
from agent6.config import model as config_model
from agent6.providers import provider_calls, provider_types
from tests.unit import test_claude_code_provider, test_provider_stream

_KEY_ENV = "AGENT6_TEST_STREAM_LIMITS_KEY"
_USER = [{"role": "user", "content": "x"}]


def _ignore(_delta: str) -> None:
    """Take a text delta; an HTTP provider streams only when a delta callback is set."""


def _provider(entry: dict[str, Any], model: str) -> provider_calls.Provider:
    cfg = config_model.Config.model_validate(
        {"providers": {"p": entry}, "models": {"default": {"model": f"p/{model}"}}}
    )
    budget = agent6_budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)
    return role_providers.build_role_provider(cfg, "default", transcript_sink=None, budget=budget)


def test_stream_first_token_timeout_s_ends_a_stream_that_sends_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An anthropic entry's first-token limit ends an open stream that never sends content."""
    monkeypatch.setenv(_KEY_ENV, "sk-test")
    entry = {"backend": "anthropic", "api_key_env": _KEY_ENV, "stream_first_token_timeout_s": 1.0}
    provider = _provider(entry, "claude-test")
    started = time.monotonic()
    with (
        mock.patch("httpx2.Client.stream", return_value=test_provider_stream._ParkedResponse()),
        pytest.raises(
            provider_types.ProviderIdleError, match=r"idle for >1s before any data \(prefill\)"
        ),
    ):
        provider.call(system="s", messages=_USER, text_delta_callback=_ignore)
    assert 1.0 <= time.monotonic() - started < 3.0


def test_stream_idle_timeout_s_ends_a_stream_silent_after_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An openai entry's idle limit ends a stream that sends one content delta, then nothing."""
    monkeypatch.setenv(_KEY_ENV, "sk-test")
    entry = {"backend": "openai", "api_key_env": _KEY_ENV, "stream_idle_timeout_s": 1.0}
    provider = _provider(entry, "kimi")
    delta = 'data: {"choices":[{"index":0,"delta":{"content":"hello"}}]}'
    started = time.monotonic()
    with (
        mock.patch(
            "httpx2.Client.stream", return_value=test_provider_stream._ParkedResponse([delta, ""])
        ),
        pytest.raises(provider_types.ProviderIdleError, match=r"idle for >1s mid-stream"),
    ):
        provider.call(system="s", messages=_USER, text_delta_callback=_ignore)
    assert 1.0 <= time.monotonic() - started < 3.0


def test_stream_block_idle_timeout_s_ends_a_silent_tool_call(tmp_path: pathlib.Path) -> None:
    """A claude_code entry's block limit ends a tool call that streams only pings for 6 s."""
    tool = {"name": "read_file", "silent_s": 6}
    binary, _ = test_claude_code_provider._install(
        tmp_path, {"while_thinking": "ping", "turns": [[{"tool_uses": [tool]}]]}
    )
    entry = {"backend": "claude_code", "binary": binary, "stream_block_idle_timeout_s": 2.0}
    provider = _provider(entry, "claude-haiku-4-5")
    started = time.monotonic()
    try:
        with pytest.raises(
            provider_types.ProviderIdleError, match=r"no output for 2s mid-tool-call"
        ):
            provider.call(
                system="s",
                messages=test_claude_code_provider.USER0,
                tools=test_claude_code_provider.TOOLS,
            )
    finally:
        provider_calls.close_provider(provider)
    assert 2.0 <= time.monotonic() - started < 4.0
