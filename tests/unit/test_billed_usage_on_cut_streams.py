# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A stream that dies after the provider reported usage still cost money.

Every early exit (a retryable mid-stream error, the idle watchdog, a steer or stop) records the
usage it saw; each retry re-sends the whole input and is billed again, so an unrecorded exit would
leave `max_usd` without a ceiling.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, override
from unittest import mock

import httpx2
import pytest

from agent6 import budget as agent6_budget
from agent6 import kinds
from agent6.app import role_providers
from agent6.providers import anthropic, chatgpt, openai, provider_calls, provider_types, responses
from agent6.sessions import event_log
from agent6.viewmodel import telemetry
from tests import price_env
from tests.unit.test_anthropic_streaming import FakeStreamResponse


class _CutAfter(FakeStreamResponse):
    """Serves lines until `cut_at`, then dies like a dropped connection."""

    cut_at: int = 0

    @override
    def iter_lines(self) -> Any:
        for i, line in enumerate(self._lines):
            if i >= self.cut_at:
                raise httpx2.ReadError("connection dropped mid-stream")
            yield line


def _cut(lines: list[str], at: int) -> _CutAfter:
    resp = _CutAfter(status_code=200, lines=lines)
    resp.cut_at = at
    return resp


def _sse(event: str, data: dict[str, Any]) -> list[str]:
    return [f"event: {event}", f"data: {json.dumps(data)}", ""]


@pytest.mark.parametrize("api_format", ["anthropic", "chatgpt", "responses"])
@pytest.mark.parametrize("reported_usage", [False, True])
def test_other_streams_keep_failed_usage_on_the_result(
    tmp_path: pathlib.Path, api_format: str, reported_usage: bool
) -> None:
    """Failed streams retain per-call cache usage instead of exposing only a budget total."""
    tracker = agent6_budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)
    provider: provider_calls.Provider
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    creation = 0
    # Only the Anthropic wire reports cache writes; the others leave the count unreported.
    written: int | None = None
    if api_format == "anthropic":
        provider = anthropic.AnthropicProvider(
            api_key="k", model="m", provider_name=api_format, budget=tracker, transcript_sink=sink
        )
        creation = written = 7
        usage = {
            "input_tokens": 100,
            "output_tokens": 10,
            "cache_read_input_tokens": 25,
            "cache_creation_input_tokens": creation,
        }
        lines = _sse("message_start", {"message": {"usage": usage}}) if reported_usage else []
        lines += _sse("error", {"error": {"type": "overloaded_error", "message": "busy"}})
    else:
        if api_format == "chatgpt":
            credential = mock.Mock()
            credential.token.return_value = "test-token"
            provider = chatgpt.ChatGPTProvider(
                model="m",
                provider_name=api_format,
                credential=credential,
                account_id="account",
                base_url="https://chatgpt.com/backend-api/codex",
                budget=tracker,
                transcript_sink=sink,
            )
        else:
            provider = responses.ResponsesProvider(
                api_key="k",
                model="m",
                provider_name=api_format,
                base_url="https://example.test/v1",
                budget=tracker,
                transcript_sink=sink,
            )
        usage = {
            "input_tokens": 125,
            "output_tokens": 10,
            "input_tokens_details": {"cached_tokens": 25},
        }
        lines = _sse(
            "response.failed",
            {
                "type": "response.failed",
                "response": {
                    "status": "failed",
                    "error": {"code": "server_error", "message": "busy"},
                    **({"usage": usage} if reported_usage else {}),
                },
            },
        )
    events = event_log.EventSink(tmp_path / "logs.jsonl")
    wrapper = role_providers.InstrumentedProvider(
        inner=provider,
        actor="worker",
        model="m",
        provider_name=api_format,
        events=events,
        budget=tracker,
        stream_text=True,
    )
    with (
        mock.patch(
            "httpx2.Client.stream", return_value=FakeStreamResponse(status_code=200, lines=lines)
        ),
        mock.patch("agent6.providers.transport.http_request", return_value=httpx2.Response(503)),
        pytest.raises(provider_types.ProviderError),
    ):
        wrapper.call(system="s", messages=[{"role": "user", "content": "hi"}])
    (path,) = (tmp_path / "transcripts").iterdir()
    transcript = json.loads(path.read_text())
    assert transcript["outcome"] == "failed"
    assert "busy" in json.dumps(transcript["response"]["body"])
    assert transcript["usage"] == (
        {
            "input_tokens": 100,
            "output_tokens": 10,
            "cache_read_tokens": 25,
            "cache_write_tokens": written,
            "cost_usd": None,
        }
        if reported_usage
        else None
    )
    snap = tracker.snapshot()
    rows = [json.loads(line) for line in events.path.read_text().splitlines()]
    (result,) = [row for row in rows if row["type"] == "model.result"]
    if not reported_usage:
        assert snap.per_model == {}
        assert (
            not {
                "input_tokens",
                "output_tokens",
                "cache_read_tokens",
                "cache_write_tokens",
                "cost_usd",
            }
            & result.keys()
        )
        return
    assert (
        snap.input_total,
        snap.output_total,
        snap.cache_read_total,
        snap.cache_write_total,
    ) == (100, 10, 25, creation)
    assert snap.per_model[kinds.ModelRoute(api_format, "m")].calls == 1
    assert (
        result["input_tokens"],
        result["output_tokens"],
        result["cache_read_tokens"],
        result.get("cache_write_tokens"),
    ) == (100, 10, 25, written)
    assert result["ok"] is False
    assert "cost_usd" not in result
    fold = telemetry.TelemetryFold("failed-stream")
    fold.feed({"type": "session.start", "execution_id": "e"})
    for row in rows:
        fold.feed(row)
    counters = fold.metrics().counters
    if creation:
        assert (
            counters[
                (
                    "agent6_tokens_total",
                    (("model", "m"), ("provider", api_format), ("type", "cache_write")),
                )
            ]
            == creation
        )


def test_anthropic_records_what_a_cut_stream_already_cost(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    # The USD assertion needs a table price; the suite isolates the model-price cache, so seed one.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    price_env.write({"claude-sonnet-4-5": [3.0, 15.0], "gpt-4o": [3.0, 15.0]})
    lines = _sse(
        "message_start",
        {
            "message": {
                "usage": {
                    "input_tokens": 50_000,
                    "output_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                }
            }
        },
    )
    lines += _sse(
        "content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}
    )
    lines += _sse(
        "content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "partial"}}
    )

    budget = agent6_budget.BudgetTracker(
        providers=price_env.PROVIDERS, max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1
    )
    provider = anthropic.AnthropicProvider(
        api_key="k", model="claude-sonnet-4-5", budget=budget, provider_name="testprovider"
    )
    with (
        mock.patch("agent6.providers.stream_lifecycle.http_stream", return_value=_cut(lines, at=9)),
        pytest.raises(Exception),
    ):
        provider.call(
            messages=[{"role": "user", "content": "hi"}],
            system="",
            tools=[],
            # The callback is what selects the STREAMING path.
            text_delta_callback=lambda _t: None,
        )

    snap = budget.snapshot()
    assert snap.input_total == 50_000, "the provider billed this input; the cap must see it"
    spent, _ = budget.estimate_usd()
    assert spent > 0


def test_anthropic_cut_stream_keeps_message_start_output_usage() -> None:
    lines = _sse(
        "message_start",
        {"message": {"usage": {"input_tokens": 50, "output_tokens": 7}}},
    )
    lines += _sse(
        "content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}
    )
    budget = agent6_budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)
    provider = anthropic.AnthropicProvider(
        api_key="k", model="claude-sonnet-4-5", budget=budget, provider_name="testprovider"
    )
    with (
        mock.patch("agent6.providers.stream_lifecycle.http_stream", return_value=_cut(lines, at=6)),
        pytest.raises(Exception),
    ):
        provider.call(
            messages=[{"role": "user", "content": "hi"}],
            system="",
            tools=[],
            text_delta_callback=lambda _text: None,
        )

    snapshot = budget.snapshot()
    assert snapshot.input_total == 50
    assert snapshot.output_total == 7


def test_openai_records_a_cut_stream_and_keeps_the_cached_split() -> None:
    """Through parse_response, so the cached-vs-fresh mapping has one owner."""

    def chunk(obj: dict[str, Any]) -> list[str]:
        return [f"data: {json.dumps(obj)}", ""]

    lines = chunk({"choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}}]})
    lines += chunk(
        {
            "usage": {
                "prompt_tokens": 40_000,
                "completion_tokens": 120,
                "prompt_tokens_details": {"cached_tokens": 10_000},
            },
            "choices": [],
        }
    )
    lines += chunk({"choices": [{"index": 0, "delta": {"content": " more"}}]})

    budget = agent6_budget.BudgetTracker(
        providers=price_env.PROVIDERS, max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1
    )
    provider = openai.OpenAIProvider(
        api_key="k", model="gpt-4o", budget=budget, provider_name="testprovider"
    )
    with (
        mock.patch("agent6.providers.stream_lifecycle.http_stream", return_value=_cut(lines, at=6)),
        pytest.raises(Exception),
    ):
        provider.call(
            messages=[{"role": "user", "content": "hi"}],
            system="",
            tools=[],
            # The callback is what selects the STREAMING path.
            text_delta_callback=lambda _t: None,
        )

    snap = budget.snapshot()
    assert snap.input_total == 30_000  # fresh input, cached counted separately
    assert snap.cache_read_total == 10_000
    assert snap.output_total == 120


def test_a_stream_that_reported_nothing_records_nothing() -> None:
    """A stream that reported nothing records nothing: an unknown amount is not invented."""
    lines = _sse("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}})

    budget = agent6_budget.BudgetTracker(
        providers=price_env.PROVIDERS, max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1
    )
    provider = anthropic.AnthropicProvider(
        api_key="k", model="claude-sonnet-4-5", budget=budget, provider_name="testprovider"
    )
    with (
        mock.patch("agent6.providers.stream_lifecycle.http_stream", return_value=_cut(lines, at=1)),
        pytest.raises(Exception),
    ):
        provider.call(
            messages=[{"role": "user", "content": "hi"}],
            system="",
            tools=[],
            # The callback is what selects the STREAMING path.
            text_delta_callback=lambda _t: None,
        )

    snap = budget.snapshot()
    assert snap.input_total == 0
    assert snap.output_total == 0
    # per_model is where a spurious zero-count record would show.
    assert snap.per_model == {}


_OPENAI_FINISHED = [
    "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": "hello"}}]}),
    "",
    "data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
    "",
]
_ANTHROPIC_FINISHED = [
    *_sse("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
    *_sse("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "hi"}}),
    *_sse("content_block_stop", {"index": 0}),
    *_sse("message_delta", {"delta": {"stop_reason": "end_turn"}}),
]


@pytest.mark.parametrize("ending", ["eof", "dropped"])
@pytest.mark.parametrize("api_format", ["openai", "anthropic"])
def test_a_stream_cut_after_the_model_finished_counts_one_call_of_unknown_cost(
    api_format: str, ending: str
) -> None:
    """A stream cut after the model finished, before any usage, was billed but booked nothing.

    The session's spend then read `$0` for an answer the provider charged for.
    """
    lines = _OPENAI_FINISHED if api_format == "openai" else _ANTHROPIC_FINISHED
    served = (
        FakeStreamResponse(status_code=200, lines=lines)
        if ending == "eof"
        else _cut([*lines, "data: {}", ""], at=len(lines))
    )
    budget = agent6_budget.BudgetTracker(max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1)
    provider = (
        openai.OpenAIProvider(
            api_key="k", model="gpt-4o", budget=budget, provider_name="testprovider"
        )
        if api_format == "openai"
        else anthropic.AnthropicProvider(
            api_key="k", model="claude-sonnet-4-5", budget=budget, provider_name="testprovider"
        )
    )
    with (
        mock.patch("agent6.providers.stream_lifecycle.http_stream", return_value=served),
        pytest.raises(provider_types.ProviderError),
    ):
        provider.call(
            system="s",
            messages=[{"role": "user", "content": "hi"}],
            text_delta_callback=lambda _s: None,
        )
    (usage,) = budget.snapshot().per_model.values()
    assert (usage.calls, usage.input_tokens, usage.output_tokens) == (1, 0, 0)
    assert budget.estimate_usd() == (0.0, True)


def _pricing(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    price_env.write({"claude-sonnet-4-5": [3.0, 15.0], "gpt-4o": [3.0, 15.0]})


def test_anthropic_records_a_completed_stream_its_meter_guard_refuses(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Anthropic records a completed stream its meter guard refuses.

    A gateway with usage tracking off completes with zero input tokens; the billed output tokens are
    recorded before the retryable refusal.
    """
    from agent6.providers import provider_types

    _pricing(tmp_path, monkeypatch)
    lines = _sse(
        "message_start",
        {
            "message": {
                "usage": {
                    "input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                }
            }
        },
    )
    lines += _sse(
        "content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}
    )
    lines += _sse(
        "content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "hi"}}
    )
    lines += _sse("content_block_stop", {"index": 0})
    lines += _sse(
        "message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 800}}
    )
    lines += _sse("message_stop", {})
    budget = agent6_budget.BudgetTracker(
        providers=price_env.PROVIDERS, max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1
    )
    provider = anthropic.AnthropicProvider(
        api_key="k", model="claude-sonnet-4-5", budget=budget, provider_name="testprovider"
    )
    with (
        mock.patch(
            "agent6.providers.stream_lifecycle.http_stream",
            return_value=FakeStreamResponse(status_code=200, lines=lines),
        ),
        pytest.raises(provider_types.ProviderError, match="no usage input tokens"),
    ):
        provider.call(
            system="s",
            messages=[{"role": "user", "content": "hi"}],
            text_delta_callback=lambda _s: None,
        )
    snap = budget.snapshot()
    assert snap.output_total == 800
    assert snap.per_model[kinds.ModelRoute("testprovider", "claude-sonnet-4-5")].calls == 1
    assert budget.estimate_usd()[0] == pytest.approx(800 * 15.0 / 1e6)


def test_openai_records_a_completed_stream_its_meter_guard_refuses(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpenAI records a completed stream its meter guard refuses.

    A [DONE] stream whose usage trailer says prompt_tokens 0 still books its completion tokens.
    """
    from agent6.providers import provider_types

    _pricing(tmp_path, monkeypatch)
    lines = [
        "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": "hello"}}]}),
        "",
        "data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
        "",
        "data: "
        + json.dumps({"choices": [], "usage": {"prompt_tokens": 0, "completion_tokens": 900}}),
        "",
        "data: [DONE]",
        "",
    ]
    budget = agent6_budget.BudgetTracker(
        providers=price_env.PROVIDERS, max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1
    )
    provider = openai.OpenAIProvider(
        api_key="k", model="gpt-4o", budget=budget, provider_name="testprovider"
    )
    with (
        mock.patch(
            "agent6.providers.stream_lifecycle.http_stream",
            return_value=FakeStreamResponse(status_code=200, lines=lines),
        ),
        pytest.raises(provider_types.ProviderError, match="no usage input tokens"),
    ):
        provider.call(
            system="s",
            messages=[{"role": "user", "content": "hi"}],
            text_delta_callback=lambda _s: None,
        )
    snap = budget.snapshot()
    assert snap.output_total == 900
    assert snap.per_model[kinds.ModelRoute("testprovider", "gpt-4o")].calls == 1


def test_an_openai_stream_with_all_zero_usage_counts_one_call_of_unknown_cost() -> None:
    """A gateway with usage tracking off reports zeros; the refused answer still counts once.

    Its usage booked nothing and counted no call, so the session's spend read `$0`.
    """
    lines = [
        "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": "hello"}}]}),
        "",
        "data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
        "",
        "data: "
        + json.dumps({"choices": [], "usage": {"prompt_tokens": 0, "completion_tokens": 0}}),
        "",
        "data: [DONE]",
        "",
    ]
    budget = agent6_budget.BudgetTracker(max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1)
    provider = openai.OpenAIProvider(
        api_key="k", model="gpt-4o", budget=budget, provider_name="testprovider"
    )
    with (
        mock.patch(
            "agent6.providers.stream_lifecycle.http_stream",
            return_value=FakeStreamResponse(status_code=200, lines=lines),
        ),
        pytest.raises(provider_types.ProviderError, match="no usage input tokens"),
    ):
        provider.call(
            system="s",
            messages=[{"role": "user", "content": "hi"}],
            text_delta_callback=lambda _s: None,
        )
    (usage,) = budget.snapshot().per_model.values()
    assert (usage.calls, usage.input_tokens, usage.output_tokens) == (1, 0, 0)
    assert budget.estimate_usd() == (0.0, True)


def test_anthropic_meters_a_completed_stream_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Anthropic meters a completed stream once.

    On the refusal path and by meter_completion.
    """
    _pricing(tmp_path, monkeypatch)
    lines = _sse(
        "message_start",
        {
            "message": {
                "usage": {
                    "input_tokens": 1_000,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                }
            }
        },
    )
    lines += _sse(
        "content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}
    )
    lines += _sse(
        "content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "hi"}}
    )
    lines += _sse("content_block_stop", {"index": 0})
    lines += _sse(
        "message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 20}}
    )
    lines += _sse("message_stop", {})
    budget = agent6_budget.BudgetTracker(
        providers=price_env.PROVIDERS, max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1
    )
    provider = anthropic.AnthropicProvider(
        api_key="k", model="claude-sonnet-4-5", budget=budget, provider_name="testprovider"
    )
    with mock.patch(
        "agent6.providers.stream_lifecycle.http_stream",
        return_value=FakeStreamResponse(status_code=200, lines=lines),
    ):
        provider.call(
            system="s",
            messages=[{"role": "user", "content": "hi"}],
            text_delta_callback=lambda _s: None,
        )
    snap = budget.snapshot()
    assert (snap.input_total, snap.output_total) == (1_000, 20)


def test_anthropic_records_a_completed_malformed_stream() -> None:
    """A malformed final content block does not erase the usage already billed."""
    lines = _sse("message_start", {"message": {"usage": {"input_tokens": 1_000}}})
    for index, name in enumerate(("read_file", "apply_edit")):
        lines += _sse(
            "content_block_start",
            {
                "index": index,
                "content_block": {"type": "tool_use", "id": "duplicate", "name": name},
            },
        )
        lines += _sse("content_block_stop", {"index": index})
    lines += _sse(
        "message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 20}}
    )
    lines += _sse("message_stop", {})
    budget = agent6_budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)
    provider = anthropic.AnthropicProvider(
        api_key="k", model="claude-sonnet-4-5", budget=budget, provider_name="testprovider"
    )
    with (
        mock.patch(
            "agent6.providers.stream_lifecycle.http_stream",
            return_value=FakeStreamResponse(status_code=200, lines=lines),
        ),
        pytest.raises(provider_types.ProviderError, match="duplicate"),
    ):
        provider.call(
            system="s",
            messages=[{"role": "user", "content": "hi"}],
            text_delta_callback=lambda _s: None,
        )
    snap = budget.snapshot()
    assert (snap.input_total, snap.output_total) == (1_000, 20)


@pytest.mark.parametrize(
    "body",
    [
        {"content": 5, "stop_reason": "end_turn"},
        {"content": [{"type": "text", "text": "x"}]},
    ],
    ids=["content", "no-stop-reason"],
)
def test_anthropic_records_a_malformed_json_reply(body: dict[str, Any]) -> None:
    """The usage-only parse of a failed Messages body had no stop reason and booked nothing."""
    reply = httpx2.Response(
        status_code=200,
        request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"),
        content=json.dumps(
            {**body, "usage": {"input_tokens": 1_000, "output_tokens": 20}}
        ).encode(),
        headers={"content-type": "application/json"},
    )
    budget = agent6_budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)
    provider = anthropic.AnthropicProvider(
        api_key="k", model="claude-sonnet-4-5", budget=budget, provider_name="testprovider"
    )
    with (
        mock.patch("agent6.providers.transport.http_post", return_value=reply),
        pytest.raises(provider_types.ProviderError, match="Anthropic response") as exc,
    ):
        provider.call(system="s", messages=[{"role": "user", "content": "hi"}])
    snap = budget.snapshot()
    assert (snap.input_total, snap.output_total) == (1_000, 20)
    assert exc.value.usage is not None and exc.value.usage.input_tokens == 1_000


def test_openai_meters_a_completed_stream_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The OpenAI twin of the double booking."""
    _pricing(tmp_path, monkeypatch)
    lines = [
        "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": "hello"}}]}),
        "",
        "data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
        "",
        "data: "
        + json.dumps({"choices": [], "usage": {"prompt_tokens": 1_000, "completion_tokens": 20}}),
        "",
        "data: [DONE]",
        "",
    ]
    budget = agent6_budget.BudgetTracker(
        providers=price_env.PROVIDERS, max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1
    )
    provider = openai.OpenAIProvider(
        api_key="k", model="gpt-4o", budget=budget, provider_name="testprovider"
    )
    with mock.patch(
        "agent6.providers.stream_lifecycle.http_stream",
        return_value=FakeStreamResponse(status_code=200, lines=lines),
    ):
        provider.call(
            system="s",
            messages=[{"role": "user", "content": "hi"}],
            text_delta_callback=lambda _s: None,
        )
    snap = budget.snapshot()
    assert (snap.input_total, snap.output_total) == (1_000, 20)
