# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`backend = "responses"`: the generic Responses adapter over a configured endpoint."""

from __future__ import annotations

import json
import pathlib
import sys
from collections.abc import Iterator
from typing import Any, override
from unittest import mock

import httpx2
import pytest

from agent6 import budget as agent6_budget
from agent6 import directive
from agent6.app import role_providers
from agent6.config import model as config_model
from agent6.config import provider_config
from agent6.harness import loop_advice, loop_drive, loop_prepare, loop_state
from agent6.models import registry
from agent6.providers import (
    provider_calls,
    provider_types,
    responses,
    responses_codec,
    transport,
    wire,
)
from tests import provider_endpoint
from tests.unit import test_compaction_writers as writers
from tests.unit import test_harness
from tests.unit import test_measured_limits as configured

_BASE = "https://models.example/v1"
_USAGE = {
    "input_tokens": 42,
    "input_tokens_details": {"cached_tokens": 7},
    "output_tokens": 9,
    "total_tokens": 51,
}


def _provider(**kwargs: Any) -> responses.ResponsesProvider:
    return responses.ResponsesProvider(api_key="sk-test", model="r-1", base_url=_BASE, **kwargs)


def _json_response(body: dict[str, Any], status: int = 200) -> httpx2.Response:
    return httpx2.Response(
        status_code=status,
        request=httpx2.Request("POST", f"{_BASE}/responses"),
        content=json.dumps(body).encode("utf-8"),
        headers={"content-type": "application/json"},
    )


def _message(text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }


class _FakeStreamResponse:
    def __init__(self, *, lines: list[str]) -> None:
        self.status_code = 200
        self._lines = lines
        self.headers: dict[str, str] = {}

    def __enter__(self) -> _FakeStreamResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def iter_lines(self) -> list[str]:
        return self._lines

    def read(self) -> bytes:
        return b""

    def iter_bytes(self) -> Iterator[bytes]:
        yield b""


def _evt(data: dict[str, Any]) -> list[str]:
    return [f"event: {data.get('type', '')}", f"data: {json.dumps(data)}", ""]


def test_the_entry_needs_a_base_url_and_the_direct_deployment() -> None:
    entry = config_model.Config.model_validate(
        {"providers": {"work": {"backend": "responses", "base_url": _BASE}}}
    ).providers["work"]
    assert isinstance(entry, provider_config.ResponsesProviderEntry)
    assert (entry.auth_style, entry.deployment) == ("bearer", "direct")
    with pytest.raises(Exception, match="base_url is required"):
        config_model.Config.model_validate({"providers": {"work": {"backend": "responses"}}})
    with pytest.raises(Exception, match="direct"):
        config_model.Config.model_validate(
            {
                "providers": {
                    "work": {"backend": "responses", "base_url": _BASE, "deployment": "azure"}
                }
            }
        )


def test_the_url_appends_responses_and_the_effort_passes_through() -> None:
    url, in_body = wire.request_url(
        backend="responses", deployment="direct", base_url=_BASE, model="r-1", streaming=True
    )
    assert (url, in_body) == (f"{_BASE}/responses", True)
    cfg = config_model.Config.model_validate(
        {
            "providers": {"work": {"backend": "responses", "base_url": _BASE}},
            "models": {"worker": {"model": "work/r-1", "effort": "high"}},
        }
    )
    assert registry.model_effort(cfg, cfg.models.resolve("worker")) == "high"


def test_a_json_call_sends_the_contract_and_parses_the_response_object() -> None:
    captured: dict[str, Any] = {}

    def fake_post(*_a: Any, **kw: Any) -> httpx2.Response:
        captured["headers"] = kw["headers"]
        captured["body"] = json.loads(kw["content"])
        return _json_response(
            {
                "id": "resp_1",
                "status": "completed",
                "output": [
                    {"type": "reasoning", "id": "rs_1", "encrypted_content": "X", "summary": []},
                    _message("hello"),
                    {
                        "type": "function_call",
                        "call_id": "c1",
                        "name": "read_file",
                        "arguments": '{"path": "x"}',
                    },
                ],
                "usage": _USAGE,
            }
        )

    provider = _provider(
        reasoning_effort="off",
        extra_body={"metadata": {"k": "v"}},
    )
    tools = [
        provider_types.ToolDefinition(
            name="read_file", description="d", input_schema={"type": "object"}
        )
    ]
    with mock.patch("agent6.providers.transport.http_post", side_effect=fake_post):
        resp = provider.call(
            system="be brief",
            messages=[{"role": "user", "content": "go"}],
            tools=tools,
            max_tokens=777,
            temperature=0.2,
        )
    body = captured["body"]
    assert captured["headers"]["authorization"] == "Bearer sk-test"
    assert body["instructions"] == "be brief" and "max_output_tokens" not in body
    assert body["store"] is False
    assert body["metadata"] == {"k": "v"} and body["temperature"] == 0.2
    assert body["reasoning"] == {"effort": "none", "summary": "auto"}
    assert body["include"] == ["reasoning.encrypted_content"] and "stream" not in body
    assert body["tools"][0]["name"] == "read_file" and body["input"][0]["type"] == "message"
    assert resp.text == "hello" and resp.stop_reason == "tool_use"
    assert resp.tool_uses == ({"id": "c1", "name": "read_file", "input": {"path": "x"}},)
    assert (resp.input_tokens, resp.cache_read_tokens, resp.output_tokens) == (35, 7, 9)
    route = responses_codec.replay_route("responses", _BASE, "r-1")
    assert resp.raw["content"][0]["reasoning_replay"]["route"] == route
    # The next call replays the reasoning item on this route and keeps the pairing.
    items = responses_codec.responses_input(
        [
            {"role": "assistant", "content": resp.raw["content"]},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "x"}],
            },
        ],
        route=route,
    )
    assert [i["type"] for i in items] == [
        "reasoning",
        "message",
        "function_call",
        "function_call_output",
    ]


def _capped(url: str, extra_body: dict[str, object]) -> config_model.Config:
    """Return a config whose one model runs on the stand-in endpoint."""
    api = {"backend": "responses", "base_url": url, "auth_style": "none", "extra_body": extra_body}
    return config_model.Config.model_validate(
        {"providers": {"api": api}, "models": {"default": {"model": "api/r-1"}}}
    )


def _worker(cfg: config_model.Config) -> provider_calls.Provider:
    unlimited = agent6_budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)
    return role_providers.build_role_provider(cfg, "worker", transcript_sink=None, budget=unlimited)


@pytest.mark.parametrize("extra_body", [{}, {"max_output_tokens": 50_000}], ids=["unset", "set"])
def test_only_the_operator_caps_the_output_of_a_call(extra_body: dict[str, object]) -> None:
    """A turn spent its whole cap of 16,384 tokens on reasoning, five times in a row."""
    reply = {"status": "completed", "output": [_message("ok")], "usage": _USAGE}
    caps: list[int] = []
    with provider_endpoint.serve(reply) as (url, bodies):
        provider = _worker(_capped(url, extra_body))
        for metric in (None, directive.parse_metric_spec("minimize -- score")):
            wf = test_harness._wf(provider=provider, metric=metric)
            state = loop_state.LoopState("task", 0, system="s")
            caps.append(loop_drive.worker_max_tokens(wf, state))
            ctx = loop_advice.turn_context(wf, state, turn=1, execution_start=1)
            loop_drive.turn_provider_call(wf, writers.history(), [], state, turn=1, ctx=ctx)
            turn = loop_prepare.compaction_context(wf, writers.history(), state, [])
            turn.call_worker("Write the summary.", "worker summary")
            turn.call_helper("Write a summary.", "history", "helper summary")
            wf.parts.checkpoints._model_subject([("M", "a.py")], hint="done")
    # The loop asks for the same numbers as before, and the wire has none of them.
    assert caps == [16_384, 65_536] and len(bodies) == 8
    sent = [{k: v for k, v in body.items() if k == "max_output_tokens"} for body in bodies]
    assert sent == [extra_body] * 8


@pytest.mark.parametrize(
    ("extra_body", "end"),
    [
        ({}, "no tool call."),
        (
            {"max_output_tokens": 50_000},
            "no tool call. providers.api.extra_body.max_output_tokens sets the cap.",
        ),
    ],
    ids=["unset", "set"],
)
def test_a_starved_turn_names_a_cap_only_where_the_operator_set_one(
    tmp_path: pathlib.Path, extra_body: dict[str, object], end: str
) -> None:
    """Without one the reply ended on the model's own maximum, which no setting moves."""
    reasoning = {"type": "reasoning", "id": "rs_1", "encrypted_content": "X", "summary": []}
    reply = {
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": [reasoning],
        "usage": _USAGE,
    }
    lines: list[str] = []
    with provider_endpoint.serve(reply) as (url, _):
        cfg = _capped(url, extra_body)
        wf = configured._harness(tmp_path, cfg, _worker(cfg), max_turns=1, logger=lines.append)
        configured._drive(wf, writers.history())
    (line,) = [line for line in lines if "reasoning_starvation" in line]
    assert line.endswith(end)


def test_an_incomplete_response_reads_as_the_output_cap() -> None:
    def fake_post(*_a: Any, **kw: Any) -> httpx2.Response:
        return _json_response(
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [_message("partial")],
                "usage": _USAGE,
            }
        )

    with mock.patch("agent6.providers.transport.http_post", side_effect=fake_post):
        resp = _provider().call(system="s", messages=[{"role": "user", "content": "go"}])
    assert resp.stop_reason == "max_tokens" and resp.text == "partial"


def _function_call(arguments: str, call_id: str = "c1", **fields: Any) -> dict[str, Any]:
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": "read_file",
        "arguments": arguments,
        **fields,
    }


_WHOLE_CALL = _function_call('{"path": "a.py"}', "c0")
_WHOLE_USE = {"id": "c0", "name": "read_file", "input": {"path": "a.py"}}


@pytest.mark.parametrize(
    ("output", "kept", "cut_call"),
    [
        ([_function_call('{"path": "b.')], [], True),
        ([_function_call("")], [], True),
        ([_function_call('{"path": "b.py"}', status="incomplete")], [], True),
        ([_function_call("{}", name=" ")], [], True),
        ([_WHOLE_CALL, _function_call('{"path": "b.')], [_WHOLE_USE], True),
        ([_function_call("{}", status="incomplete"), _WHOLE_CALL], [_WHOLE_USE], True),
        ([_WHOLE_CALL], [_WHOLE_USE], False),
        ([_function_call("", "c0"), _message("so")], [{**_WHOLE_USE, "input": {}}], False),
    ],
    ids=[
        "in its JSON",
        "no arguments",
        "incomplete by its status",
        "blank name",
        "after a complete call",
        "incomplete by its status, before a complete call",
        "complete",
        "not the last item",
    ],
)
def test_a_function_call_that_the_cut_left_incomplete_is_left_out(
    output: list[dict[str, Any]], kept: list[dict[str, Any]], cut_call: bool
) -> None:
    """A call cut before its first argument character ran with `{}`; its status went unread."""
    body = {
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": output,
        "usage": _USAGE,
    }
    with mock.patch("agent6.providers.transport.http_post", return_value=_json_response(body)):
        resp = _provider().call(system="s", messages=[{"role": "user", "content": "go"}])
    assert resp.tool_uses == tuple(kept)
    calls = [block for block in resp.raw["content"] if block["type"] == "tool_use"]
    assert calls == [{"type": "tool_use", **use} for use in kept]
    assert (resp.cut_call, resp.stop_reason) == (cut_call, "max_tokens")
    assert resp.raw["output"] == output


def test_a_response_that_was_not_cut_keeps_a_call_of_any_status() -> None:
    output = [_function_call("", status="incomplete")]
    body = {"status": "completed", "output": output, "usage": _USAGE}
    with mock.patch("agent6.providers.transport.http_post", return_value=_json_response(body)):
        resp = _provider().call(system="s", messages=[{"role": "user", "content": "go"}])
    assert resp.tool_uses == ({"id": "c1", "name": "read_file", "input": {}},)
    assert (resp.cut_call, resp.stop_reason) == (False, "tool_use")


def test_a_failed_response_object_raises_its_error() -> None:
    def fake_post(*_a: Any, **kw: Any) -> httpx2.Response:
        return _json_response(
            {"status": "failed", "error": {"code": "server_error", "message": "boom"}}
        )

    with (
        mock.patch("agent6.providers.transport.http_post", side_effect=fake_post),
        pytest.raises(provider_types.ProviderError, match="server_error: boom"),
    ):
        _provider().call(system="s", messages=[{"role": "user", "content": "go"}])


def test_a_budgeted_call_without_usage_is_refused_and_a_priced_one_is_booked() -> None:
    budget = agent6_budget.BudgetTracker(max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1)

    def unmetered(*_a: Any, **kw: Any) -> httpx2.Response:
        return _json_response({"status": "completed", "output": [_message("x")], "usage": {}})

    with (
        mock.patch("agent6.providers.transport.http_post", side_effect=unmetered),
        pytest.raises(provider_types.ProviderError, match=r"usage\.input_tokens"),
    ):
        _provider(budget=budget).call(system="s", messages=[{"role": "user", "content": "go"}])
    (usage,) = budget.snapshot().per_model.values()
    assert (usage.calls, usage.input_tokens) == (1, 0), "the refused answer counts at no price"

    def metered(*_a: Any, **kw: Any) -> httpx2.Response:
        return _json_response({"status": "completed", "output": [_message("x")], "usage": _USAGE})

    with mock.patch("agent6.providers.transport.http_post", side_effect=metered):
        _provider(budget=budget).call(system="s", messages=[{"role": "user", "content": "go"}])
    snap = budget.snapshot()
    assert (snap.input_total, snap.cache_read_total, snap.output_total) == (35, 7, 9)
    (usage,) = snap.per_model.values()
    assert usage.calls == 2


def test_a_temperature_refusal_keeps_the_setting() -> None:
    bodies: list[dict[str, Any]] = []

    def fake_post(*_a: Any, **kw: Any) -> httpx2.Response:
        body = json.loads(kw["content"])
        bodies.append(body)
        if "temperature" in body:
            return _json_response(
                {"error": {"message": "Unsupported parameter: 'temperature'"}}, status=400
            )
        return _json_response({"status": "completed", "output": [_message("ok")], "usage": _USAGE})

    provider = _provider()
    with mock.patch("agent6.providers.transport.http_post", side_effect=fake_post):
        for _ in range(2):
            with pytest.raises(provider_types.ProviderError, match="temperature"):
                provider.call(
                    system="s", messages=[{"role": "user", "content": "go"}], temperature=0.5
                )
    assert [body["temperature"] for body in bodies] == [0.5, 0.5]


class _ErrorStream(_FakeStreamResponse):
    def __init__(self, *, status_code: int, body: str, content_type: str) -> None:
        super().__init__(lines=[])
        self.status_code = status_code
        self.headers = {"content-type": content_type}
        self._body = body.encode("utf-8")

    @override
    def iter_bytes(self) -> Iterator[bytes]:
        yield self._body


def test_a_streamed_html_400_naming_temperature_ends_the_call() -> None:
    page = (
        "<html><head><title>Bad Request</title></head><body>"
        "Unsupported parameter: 'temperature' is not supported with this model.</body></html>"
    )
    with (
        mock.patch(
            "agent6.providers.stream_lifecycle.http_stream",
            return_value=_ErrorStream(status_code=400, body=page, content_type="text/html"),
        ) as stream,
        pytest.raises(provider_types.ProviderError, match="Bad Request"),
    ):
        _provider().call(
            system="s",
            messages=[{"role": "user", "content": "go"}],
            temperature=0.5,
            text_delta_callback=lambda _t: None,
        )
    stream.assert_called_once()
    assert json.loads(stream.call_args.kwargs["content"])["temperature"] == 0.5


@pytest.mark.parametrize("code", ["unsupported_parameter", "unsupported_value"])
@pytest.mark.parametrize(
    ("param", "key"), [("temperature", "temperature"), ("reasoning.effort", "effort")]
)
def test_stream_sampling_refusal_ends_the_call(code: str, param: str, key: str) -> None:
    """A flat refusal without a status retried the same sampling setting."""
    lines = _evt({"type": "error", "code": code, "param": param, "message": "not supported"})
    keys = transport.SettingKeys(
        temperature="models.default.temperature", effort="models.default.effort"
    )
    with (
        mock.patch(
            "agent6.providers.stream_lifecycle.http_stream",
            return_value=_FakeStreamResponse(lines=lines),
        ),
        pytest.raises(provider_types.ProviderError) as error,
    ):
        _provider(setting_keys=keys, reasoning_effort="high").call(
            system="s", messages=[], temperature=0.2, text_delta_callback=print
        )
    assert error.value.status_code == 400 and error.value.fatal
    assert f"for models.default.{key}:" in str(error.value)
    assert f'{code}: not supported (param: "{param}")' in str(error.value)


def test_a_stream_feeds_the_callbacks_and_settles_on_the_terminal_response() -> None:
    lines: list[str] = []
    lines += _evt({"type": "response.created", "response": {"id": "resp_1"}})
    lines += _evt({"type": "response.output_text.delta", "delta": "hel"})
    part = {"type": "response.reasoning_summary_part.added", "part": {"type": "summary_text"}}
    lines += _evt(part)
    lines += _evt({"type": "response.reasoning_summary_text.delta", "delta": "think"})
    lines += _evt(part)
    lines += _evt({"type": "response.reasoning_summary_text.delta", "delta": "more"})
    lines += _evt({"type": "response.output_text.delta", "delta": "lo"})
    lines += _evt({"type": "response.output_item.done", "item": _message("hello")})
    lines += _evt(
        {
            "type": "response.completed",
            "response": {"id": "resp_1", "status": "completed", "usage": _USAGE},
        }
    )
    seen: dict[str, Any] = {}

    def stream(method: str, url: str, **kwargs: Any) -> _FakeStreamResponse:
        seen["url"] = url
        seen["headers"] = kwargs["headers"]
        seen["body"] = json.loads(kwargs["content"])
        return _FakeStreamResponse(lines=lines)

    text: list[str] = []
    thinking: list[str] = []
    budget = agent6_budget.BudgetTracker(max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1)
    with mock.patch("agent6.providers.stream_lifecycle.http_stream", side_effect=stream):
        resp = _provider(budget=budget).call(
            system="s",
            messages=[{"role": "user", "content": "go"}],
            text_delta_callback=text.append,
            thinking_delta_callback=thinking.append,
        )
    assert seen["url"] == f"{_BASE}/responses" and seen["body"]["stream"] is True
    assert seen["headers"]["accept"] == "text/event-stream"
    # The second summary part starts a paragraph: the headings no longer run together.
    assert (text, thinking) == (["hel", "lo"], ["think", "\n\n", "more"])
    assert resp.text == "hello" and resp.stop_reason == "end_turn"
    assert budget.snapshot().output_total == 9


def test_a_cut_stream_is_truncated_and_books_what_it_cost() -> None:
    lines: list[str] = []
    lines += _evt({"type": "response.output_text.delta", "delta": "hel"})

    def stream(method: str, url: str, **kwargs: Any) -> _FakeStreamResponse:
        return _FakeStreamResponse(lines=lines)

    with (
        mock.patch("agent6.providers.stream_lifecycle.http_stream", side_effect=stream),
        pytest.raises(provider_types.ProviderError, match="cut off"),
    ):
        _provider().call(
            system="s",
            messages=[{"role": "user", "content": "go"}],
            text_delta_callback=lambda _s: None,
        )


_TIER_REFUSAL = "The flex service tier is not enabled for this project"


@pytest.mark.parametrize(
    ("labels", "message", "refused"),
    [
        ({"code": "invalid_request_error"}, _TIER_REFUSAL, True),
        ({"type": "invalid_request_error", "code": "invalid_value"}, _TIER_REFUSAL, True),
        ({"code": "permission_error"}, _TIER_REFUSAL, True),
        ({"code": "rate_limit_exceeded"}, "Rate limit exceeded for the flex service tier", False),
    ],
)
def test_a_failed_stream_distinguishes_tier_refusal_from_rate_limit(
    labels: dict[str, str], message: str, refused: bool
) -> None:
    """A request error names the setting even without a param; the rate limit retries."""
    lines = _evt(
        {
            "type": "response.failed",
            "response": {"status": "failed", "error": {**labels, "message": message}},
        }
    )
    with (
        mock.patch(
            "agent6.providers.stream_lifecycle.http_stream",
            return_value=_FakeStreamResponse(lines=lines),
        ),
        pytest.raises(provider_types.ProviderError, match=message) as exc,
    ):
        _provider(provider_name="work", service_tier="flex").call(
            system="s", messages=[], text_delta_callback=print
        )
    assert (exc.value.fatal, "providers.work.service_tier" in str(exc.value)) == (refused, refused)
    if refused:
        assert exc.value.status_code == 400
    else:
        assert exc.value.status_code in (None, 429)


def test_a_failed_stream_books_the_usage_it_reports() -> None:
    lines: list[str] = []
    lines += _evt({"type": "response.output_text.delta", "delta": "hel"})
    lines += _evt(
        {
            "type": "response.failed",
            "response": {"status": "failed", "error": {"code": "server_error"}, "usage": _USAGE},
        }
    )

    def stream(method: str, url: str, **kwargs: Any) -> _FakeStreamResponse:
        return _FakeStreamResponse(lines=lines)

    budget = agent6_budget.BudgetTracker(max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1)
    with (
        mock.patch("agent6.providers.stream_lifecycle.http_stream", side_effect=stream),
        pytest.raises(provider_types.ProviderError, match="server_error"),
    ):
        _provider(budget=budget).call(
            system="s", messages=[{"role": "user", "content": "go"}], text_delta_callback=print
        )
    snap = budget.snapshot()
    assert (snap.input_total, snap.cache_read_total, snap.output_total) == (35, 7, 9)


_SEARCH_ITEM = {"type": "web_search_call", "id": "ws_1", "status": "completed"}


@pytest.mark.parametrize(
    ("output", "searches", "field"),
    [
        ([{"type": "message", "content": 5}], 0, "message.content"),
        ([_SEARCH_ITEM, {"type": "message", "content": 5}], 1, "message.content"),
        ([{"type": "reasoning", "summary": 5}], 0, "reasoning.summary"),
        (
            [{"type": "function_call", "name": "f", "arguments": {"a": 1}}],
            0,
            "function_call.arguments was not a string",
        ),
    ],
)
def test_a_malformed_streamed_item_is_a_provider_error_that_books_its_usage(
    output: list[dict[str, Any]], searches: int, field: str
) -> None:
    """A completed stream's malformed item raised a raw TypeError past the tier check."""
    response = {"status": "completed", "service_tier": "default", "usage": _USAGE, "output": output}
    lines = _evt({"type": "response.completed", "response": response})
    budget = agent6_budget.BudgetTracker(max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1)
    with (
        mock.patch(
            "agent6.providers.stream_lifecycle.http_stream",
            return_value=_FakeStreamResponse(lines=lines),
        ),
        pytest.raises(provider_types.ProviderError) as exc,
    ):
        _provider(budget=budget, provider_name="work", service_tier="flex").call(
            system="s", messages=[{"role": "user", "content": "go"}], text_delta_callback=print
        )
    assert field in str(exc.value)
    assert exc.value.fatal and "asked 'flex', served 'default'" in str(exc.value)
    snap = budget.snapshot()
    assert (snap.input_total, snap.output_total, snap.web_searches) == (35, 9, searches)


def test_an_infinite_usage_count_on_a_budgeted_reply_is_a_provider_error() -> None:
    """`int(inf)` raised a raw OverflowError from the metered-usage check."""
    body = '{"status": "completed", "output": [], "usage": {"input_tokens": 1e400}}'
    reply = httpx2.Response(
        status_code=200,
        request=httpx2.Request("POST", f"{_BASE}/responses"),
        content=body.encode("utf-8"),
        headers={"content-type": "application/json"},
    )
    budget = agent6_budget.BudgetTracker(max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1)
    with (
        mock.patch("agent6.providers.transport.http_post", return_value=reply),
        pytest.raises(provider_types.ProviderError, match=r"usage\.input_tokens"),
    ):
        _provider(budget=budget).call(system="s", messages=[{"role": "user", "content": "go"}])


@pytest.mark.parametrize(
    ("error_type", "status", "permanent"),
    [
        ("invalid_request", 400, True),
        ("not_found", 404, True),
        ("model_error", 500, False),
        ("server_error", 500, False),
        ("too_many_requests", 429, False),
    ],
)
def test_an_open_responses_error_type_keeps_the_status_its_table_gives(
    error_type: str, status: int, permanent: bool
) -> None:
    """A streamed `not_found` carried no status, so a missing model retried for ten minutes."""
    from agent6.harness import provider_call

    lines = _evt(
        {
            "type": "error",
            "sequence_number": 0,
            "error": {"type": error_type, "code": None, "message": "no such model", "param": None},
        }
    )
    lines += _evt({"type": "response.failed", "sequence_number": 1, "response": {}})
    with (
        mock.patch(
            "agent6.providers.stream_lifecycle.http_stream",
            return_value=_FakeStreamResponse(lines=lines),
        ),
        pytest.raises(provider_types.ProviderError) as exc,
    ):
        _provider().call(system="s", messages=[], text_delta_callback=print)
    assert (exc.value.status_code, provider_call.is_permanent(exc.value)) == (status, permanent)
    assert f"Responses stream error: {error_type}: no such model" in str(exc.value)


def test_raw_reasoning_shows_when_the_item_carries_no_summary() -> None:
    """The spec's `response.reasoning.delta` and an item's raw `content` were never shown."""
    raw: dict[str, Any] = {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [],
        "content": [{"type": "reasoning_text", "text": "Read a.txt first."}],
    }
    summarised = {**raw, "id": "rs_2", "summary": [{"type": "summary_text", "text": "Plan."}]}
    lines: list[str] = []
    lines += _evt({"type": "response.reasoning.delta", "item_id": "rs_1", "delta": "Read a.txt"})
    lines += _evt({"type": "response.output_item.done", "item": raw})
    lines += _evt({"type": "response.output_item.done", "item": summarised})
    lines += _evt({"type": "response.output_item.done", "item": _message("ok")})
    lines += _evt(
        {"type": "response.completed", "response": {"status": "completed", "usage": _USAGE}}
    )
    thinking: list[str] = []
    with mock.patch(
        "agent6.providers.stream_lifecycle.http_stream",
        return_value=_FakeStreamResponse(lines=lines),
    ):
        resp = _provider().call(
            system="s",
            messages=[],
            text_delta_callback=print,
            thinking_delta_callback=thinking.append,
        )
    assert thinking == ["Read a.txt"]
    shown = [b["thinking"] for b in resp.raw["content"] if b["type"] == "thinking"]
    assert shown == ["Read a.txt first.", "Plan."]


def test_an_html_error_page_without_a_content_type_reads_as_its_title() -> None:
    """A CDN's error page printed its markup; its title is the short reason."""
    page = (
        "<!DOCTYPE html>\n<html><head><title>models.example | 524: A timeout occurred</title>"
        "<style>body{margin:0}</style></head><body>" + "<div></div>" * 200 + "</body></html>"
    )
    reply = httpx2.Response(
        status_code=524,
        request=httpx2.Request("POST", f"{_BASE}/responses"),
        content=page.encode("utf-8"),
    )
    with (
        mock.patch("agent6.providers.transport.http_post", return_value=reply),
        pytest.raises(provider_types.ProviderError) as exc,
    ):
        _provider().call(system="s", messages=[{"role": "user", "content": "go"}])
    assert str(exc.value) == (
        "Responses API error 524: models.example | 524: A timeout occurred (HTML page not shown)"
    )


def test_an_html_error_page_whose_title_cannot_be_read_names_the_status() -> None:
    """A title reference past `int`'s digit limit escaped the call as a ValueError."""
    page = "<html><head><title>&#" + "9" * (sys.get_int_max_str_digits() + 1) + ";</title>"
    reply = httpx2.Response(
        status_code=502,
        request=httpx2.Request("POST", f"{_BASE}/responses"),
        headers={"content-type": "text/html"},
        content=page.encode("utf-8"),
    )
    with (
        mock.patch("agent6.providers.transport.http_post", return_value=reply),
        pytest.raises(provider_types.ProviderError) as exc,
    ):
        _provider().call(system="s", messages=[{"role": "user", "content": "go"}])
    assert str(exc.value) == "Responses API error 502: Bad Gateway (HTML page not shown)"


def test_a_429_for_a_spent_balance_fails_at_once() -> None:
    """A 429 naming `insufficient_quota` was retried as a rate limit."""
    reply = httpx2.Response(
        status_code=429,
        request=httpx2.Request("POST", f"{_BASE}/responses"),
        json={"error": {"code": "insufficient_quota", "message": "You exceeded your quota."}},
    )
    with (
        mock.patch("agent6.providers.transport.http_post", return_value=reply),
        pytest.raises(provider_types.ProviderError) as exc,
    ):
        _provider().call(system="s", messages=[{"role": "user", "content": "go"}])
    assert exc.value.status_code == 402


def test_a_title_past_the_head_of_a_page_is_not_searched_for() -> None:
    """The title search read a whole non-JSON body, up to the 64 MiB response cap."""
    page = "<html><body>" + "<div><title" * 20_000 + "<title>Late</title></body></html>"
    reply = httpx2.Response(
        status_code=200,
        request=httpx2.Request("POST", f"{_BASE}/responses"),
        headers={"content-type": "text/html"},
        content=page.encode("utf-8"),
    )
    with (
        mock.patch("agent6.providers.transport.http_post", return_value=reply),
        pytest.raises(provider_types.ProviderError) as exc,
    ):
        _provider().call(system="s", messages=[{"role": "user", "content": "go"}])
    assert str(exc.value).endswith("(status 200): OK (HTML page not shown)")


def test_raw_reasoning_counts_once_toward_the_context_estimate() -> None:
    """Raw reasoning counted twice, in `thinking` and in the stored replay item."""
    from agent6.harness import loop_conversation
    from agent6.harness.compaction import window

    raw = "r" * 10_000
    item: dict[str, Any] = {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [],
        "content": [{"text": raw}],
    }
    parsed = responses_codec.parse_output_items(
        [item], usage={}, stop_reason="end_turn", label="Responses", route="r"
    )
    message = loop_conversation.AssistantMessage(
        raw_content=tuple(parsed.raw["content"]), tool_uses=()
    )
    assert len(raw) <= window.message_chars(message) < len(raw) + 200
