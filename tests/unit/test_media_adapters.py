from __future__ import annotations

import base64
import contextlib
import json
import pathlib
from typing import Any

import httpx2
import pytest

from agent6 import kinds, media
from agent6.app import role_providers
from agent6.config import model as config_model
from agent6.harness import loop_conversation, loop_drive, provider_call
from agent6.harness.compaction import window
from agent6.providers import (
    anthropic,
    chatgpt,
    openai,
    openai_messages,
    provider_calls,
    request_headers,
    responses,
    responses_codec,
    stream_lifecycle,
    transport,
)
from agent6.sessions import event_log
from tests.unit import test_harness


class _Credential:
    def token(self) -> str:
        return "test-token"

    def invalidate(self, status: int, rejected_bearer: str) -> bool:
        return False


def _provider(api: str) -> provider_calls.Provider:
    if api == "anthropic":
        return anthropic.AnthropicProvider(api_key="key", model="m", prompt_caching=False)
    if api == "openai":
        return openai.OpenAIProvider(api_key="key", model="m")
    if api == "responses":
        return responses.ResponsesProvider(api_key="key", model="m", base_url="https://test/v1")
    return chatgpt.ChatGPTProvider(
        model="m", credential=_Credential(), account_id="test", base_url="https://test/codex"
    )


def _conversation_with_media(mime: str) -> loop_conversation.Conversation:
    third = "mcp__camera__snap" if mime == "image/png" else "read_file"
    conv = loop_conversation.Conversation()
    conv.notice("inspect", origin="operator")
    conv.assistant(
        [
            {"type": "tool_use", "id": "a", "name": "read_file", "input": {"path": "dir/page"}},
            {"type": "tool_use", "id": "b", "name": "read_file", "input": {"path": "note.txt"}},
            {"type": "tool_use", "id": "c", "name": third, "input": {"path": "other"}},
        ]
    )
    assistant = conv.messages[-1]
    assert isinstance(assistant, loop_conversation.AssistantMessage)
    conv.results(
        [
            loop_conversation.ToolResultItem(
                call.id,
                "result " + call.id,
                call,
                (
                    kinds.MediaAttachment(b"pixels" * 20, mime, third),
                    kinds.MediaAttachment(b"second", mime, third),
                )
                if call.name == "mcp__camera__snap"
                else (kinds.MediaAttachment(b"pixels" * 20, mime, str(call.input["path"])),)
                if mime and call.id != "b"
                else (),
            )
            for call in assistant.tool_uses
        ]
    )
    return conv


def _response(api: str) -> dict[str, Any]:
    if api == "anthropic":
        return {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
    if api == "openai":
        return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
    return {
        "status": "completed",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok"}],
            }
        ],
        "usage": {"input_tokens": 10, "output_tokens": 1},
    }


@pytest.mark.parametrize("api", ["anthropic", "openai", "responses", "chatgpt"])
@pytest.mark.parametrize("mime", ["", "image/png", "application/pdf"])
def test_media_wire_bodies_and_attribution(
    monkeypatch: pytest.MonkeyPatch, api: str, mime: str
) -> None:
    """Attachments follow all parallel replies without changing the initiating role."""
    conv = _conversation_with_media(mime)
    # One document per request; the second media result stays text-only for this case.
    if mime == "application/pdf":
        conv.set_result_content(2, 2, "result c", attachments=())
    canonical = loop_conversation.Conversation.from_wire(conv.to_wire()).to_wire()
    captured: list[dict[str, Any]] = []
    facts: list[request_headers.RequestFacts] = []

    def post(*args: Any, **kwargs: Any) -> httpx2.Response:
        captured.append(json.loads(kwargs["content"]))
        return httpx2.Response(200, json=_response(api))

    def stream(*args: Any, **kwargs: Any) -> contextlib.AbstractContextManager[httpx2.Response]:
        captured.append(json.loads(kwargs["content"]))
        event = {"type": "response.completed", "response": _response(api)}
        return contextlib.nullcontext(
            httpx2.Response(200, text="data: " + json.dumps(event) + "\n\n")
        )

    monkeypatch.setattr(transport, "http_post", post)
    monkeypatch.setattr(stream_lifecycle, "http_stream", stream)
    _provider(api).call(
        system="s",
        messages=canonical,
        context=request_headers.RequestContext(
            "sid", False, False, conv.initiator, observe=facts.append
        ),
    )
    body = captured[0]
    assert facts[0].has_images is (mime == "image/png")
    assert facts[0].context is not None and facts[0].context.initiator == "agent"
    assert canonical == conv.to_wire()
    if api == "anthropic":
        assert body["messages"] == canonical
        return
    encoded = base64.b64encode(b"pixels" * 20).decode()
    parts: list[dict[str, Any]] = []
    for call_id, path, data in [
        ("a", "dir/page", encoded),
        ("c", "mcp__camera__snap", encoded),
        ("c", "mcp__camera__snap", base64.b64encode(b"second").decode()),
    ]:
        if not mime or (mime == "application/pdf" and call_id == "c"):
            continue
        is_responses = api != "openai"
        kind = "document" if mime == "application/pdf" else "image"
        parts.append(
            {
                "type": "input_text" if is_responses else "text",
                "text": f'<harness topic="media">{kind} from tool call {call_id}: {path}</harness>',
            }
        )
        url = f"data:{mime};base64,{data}"
        if kind == "image":
            parts.append(
                {"type": "input_image", "image_url": url}
                if is_responses
                else {"type": "image_url", "image_url": {"url": url}}
            )
        else:
            file = {"filename": "page", "file_data": url}
            parts.append(
                {"type": "input_file", **file} if is_responses else {"type": "file", "file": file}
            )
    if api == "openai":
        expected: list[dict[str, Any]] = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "inspect"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": b["id"],
                        "type": "function",
                        "function": {"name": b["name"], "arguments": json.dumps(b["input"])},
                    }
                    for b in canonical[1]["content"]
                ],
            },
            *[
                {"role": "tool", "tool_call_id": call_id, "content": "result " + call_id}
                for call_id in "abc"
            ],
        ]
        if parts:
            expected.append({"role": "user", "content": parts})
        assert body["messages"] == expected
    else:
        expected = [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "inspect"}],
            },
            *[
                {
                    "type": "function_call",
                    "call_id": b["id"],
                    "name": b["name"],
                    "arguments": json.dumps(b["input"]),
                }
                for b in canonical[1]["content"]
            ],
            *[
                {"type": "function_call_output", "call_id": call_id, "output": "result " + call_id}
                for call_id in "abc"
            ],
        ]
        if parts:
            expected.append({"type": "message", "role": "user", "content": parts})
        assert body["input"] == expected


@pytest.mark.parametrize("api", ["anthropic", "openai", "responses", "chatgpt"])
def test_a_runs_http_request_does_not_say_who_wrote_a_text(
    monkeypatch: pytest.MonkeyPatch, api: str
) -> None:
    """Only Claude Code reads the `origin` of a text; Anthropic's API refuses the unknown key."""
    captured: list[str] = []

    def post(*args: Any, **kwargs: Any) -> httpx2.Response:
        captured.append(kwargs["content"].decode())
        return httpx2.Response(200, json=_response(api))

    def stream(*args: Any, **kwargs: Any) -> contextlib.AbstractContextManager[httpx2.Response]:
        captured.append(kwargs["content"].decode())
        event = {"type": "response.completed", "response": _response(api)}
        return contextlib.nullcontext(
            httpx2.Response(200, text="data: " + json.dumps(event) + "\n\n")
        )

    monkeypatch.setattr(transport, "http_post", post)
    monkeypatch.setattr(stream_lifecycle, "http_stream", stream)
    entry = {"backend": api, **({"base_url": "https://test/v1"} if api == "responses" else {})}
    cfg = config_model.Config.model_validate(
        {"providers": {"p": entry}, "models": {"default": {"model": "p/m"}}}
    )
    endpoint = role_providers.endpoint_compaction(cfg, cfg.models.resolve("worker"))
    harness = test_harness._wf(
        provider=_provider(api), compaction=window.CompactionSettings(endpoint=endpoint)
    )
    conv = loop_conversation.Conversation()
    conv.notice("the operator's task", origin="operator")
    conv.assistant([{"type": "text", "text": "working"}])
    conv.notice("the parent's steer", origin="parent")

    loop_drive._send_worker_request(harness, conv, [], test_harness._state(system="s"), 1)

    (body,) = captured
    assert "the operator's task" in body and "the parent's steer" in body
    assert '"origin"' not in body


@pytest.mark.parametrize("api", ["anthropic", "openai", "responses", "chatgpt"])
@pytest.mark.parametrize(
    "mime, code", [("image/png", "image_input_not_supported"), ("application/pdf", "invalid_file")]
)
def test_adapter_media_rejection_retries_text_only(
    monkeypatch: pytest.MonkeyPatch, api: str, mime: str, code: str
) -> None:
    """A real adapter error body removes media once and keeps every tool reply."""
    conv = _conversation_with_media(mime)
    captured: list[dict[str, Any]] = []
    facts: list[request_headers.RequestFacts] = []
    error = {"error": {"code": code, "message": "rejected"}}

    def reply(kwargs: dict[str, Any], *, streaming: bool) -> httpx2.Response:
        captured.append(json.loads(kwargs["content"]))
        if len(captured) == 1:
            return httpx2.Response(400, json=error)
        if streaming:
            event = {"type": "response.completed", "response": _response(api)}
            return httpx2.Response(200, text="data: " + json.dumps(event) + "\n\n")
        return httpx2.Response(200, json=_response(api))

    def post(*args: Any, **kwargs: Any) -> httpx2.Response:
        return reply(kwargs, streaming=False)

    def stream(*args: Any, **kwargs: Any) -> contextlib.AbstractContextManager[httpx2.Response]:
        return contextlib.nullcontext(reply(kwargs, streaming=True))

    monkeypatch.setattr(transport, "http_post", post)
    monkeypatch.setattr(stream_lifecycle, "http_stream", stream)
    provider = _provider(api)
    recovery = provider_call.MediaRecovery(media.InputCapabilities(kinds.ModelRoute(api, "m")))
    result = provider_call.call_with_media_recovery(
        lambda messages: provider.call(
            system="s",
            messages=messages,
            context=request_headers.RequestContext(
                "sid", False, False, conv.initiator, observe=facts.append
            ),
        ),
        conv,
        recovery,
    )
    assert result.text == "ok" and len(captured) == 2
    assert [f.has_images for f in facts] == [mime == "image/png", False]
    assert media.input_modalities(captured[0])
    assert not media.input_modalities(captured[1])
    assert "Cannot deliver" in json.dumps(captured[1])
    assert "dir/page" in json.dumps(captured[1])
    if mime == "image/png":
        assert "result c" in json.dumps(captured[1])


def test_media_refusal_records_the_provider_tool_call_id(tmp_path: pathlib.Path) -> None:
    """A media refusal journals the provider's string id separately from dispatcher call_id."""
    conversation = _conversation_with_media("image/png")
    recovery = provider_call.MediaRecovery(
        media.InputCapabilities(kinds.ModelRoute("p", "m"), image="unsupported")
    )
    sink = event_log.EventSink(tmp_path / "logs.jsonl")
    assert recovery.replace(conversation, None, sink.emit)
    rows = [json.loads(line) for line in sink.path.read_text().splitlines()]
    assert [row["type"] for row in rows] == ["media.refused"] * 3
    assert [row.get("provider_tool_call_id") for row in rows] == ["a", "c", "c"]
    assert all("call_id" not in row for row in rows)


@pytest.mark.parametrize("dialect", ["openai", "responses"])
@pytest.mark.parametrize("tool_input", ["bad arguments", [1], 1])
def test_media_path_lookup_preserves_malformed_text_only_calls(
    dialect: str, tool_input: Any
) -> None:
    """Media labels cannot make a text-only call's non-object arguments crash replay."""
    messages = [
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "a", "name": "read_file", "input": tool_input},
            ],
        }
    ]
    if dialect == "openai":
        outgoing = openai_messages.anthropic_to_openai_messages("s", messages)
        arguments = outgoing[-1]["tool_calls"][0]["function"]["arguments"]
    else:
        outgoing = responses_codec.responses_input(messages, route="r")
        arguments = outgoing[-1]["arguments"]
    assert json.loads(arguments) == tool_input
