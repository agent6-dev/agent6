"""Read the worker requests from the serialized POSTs on either side of a clear."""

from __future__ import annotations

import contextlib
import json
import pathlib
from collections.abc import Generator
from typing import Any
from unittest import mock

import httpx2
import pytest

from agent6.providers import anthropic, chatgpt, openai, responses
from tests.unit import test_clear as clear

_READS = (("toolu_new", "new.py"), ("toolu_next", "next.py"))
_REASONING: dict[str, Any] = {
    "type": "reasoning",
    "id": "rs_1",
    "summary": [],
    "encrypted_content": "cipher",
}


def _reply(backend: str, first: bool) -> dict[str, Any]:
    usage = {"input_tokens": 10, "output_tokens": 5}
    if backend in ("anthropic", "endpoint"):
        uses = [
            {"type": "tool_use", "id": key, "name": "read_file", "input": {"path": path}}
            for key, path in _READS
        ]
        return {
            "content": uses if first else [{"type": "text", "text": "Done"}],
            "stop_reason": "tool_use" if first else "end_turn",
            "usage": usage,
        }
    if backend == "openai":
        tools = [
            {
                "type": "function",
                "id": key,
                "function": {"name": "read_file", "arguments": json.dumps({"path": path})},
            }
            for key, path in _READS
        ]
        choice = {
            "message": {"tool_calls": tools} if first else {"content": "Done"},
            "finish_reason": "tool_calls" if first else "stop",
        }
        return {"choices": [choice], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
    calls = [
        {
            "type": "function_call",
            "call_id": key,
            "name": "read_file",
            "arguments": json.dumps({"path": path}),
        }
        for key, path in _READS
    ]
    done = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Done"}],
    }
    return {
        "status": "completed",
        "output": [_REASONING, *calls] if first else [done],
        "usage": usage,
    }


@pytest.mark.parametrize("backend", ["anthropic", "endpoint", "openai", "responses", "chatgpt"])
def test_clear_on_the_wire(tmp_path: pathlib.Path, backend: str) -> None:
    url = "https://example.invalid"
    provider = {
        "anthropic": anthropic.AnthropicProvider("test", "claude-sonnet-5-5"),
        "endpoint": anthropic.AnthropicProvider("test", "claude-sonnet-5-5"),
        "openai": openai.OpenAIProvider("test", "model"),
        "responses": responses.ResponsesProvider("test", "model", url),
        "chatgpt": chatgpt.ChatGPTProvider("model", mock.Mock(), "account", url),
    }[backend]
    bodies: list[dict[str, Any]] = []

    @contextlib.contextmanager
    def post(method: str, url: str, *, content: bytes, **kwargs: Any) -> Generator[httpx2.Response]:
        assert method == "POST"
        bodies.append(json.loads(content))
        reply = _reply(backend, len(bodies) == 1)
        request = httpx2.Request(method, url)
        if backend == "chatgpt":
            frames = [
                {"type": "response.output_item.done", "item": item} for item in reply.pop("output")
            ]
            frames.append({"type": "response.completed", "response": reply})
            data = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
            yield httpx2.Response(200, content=data, request=request)
        else:
            yield httpx2.Response(200, json=reply, request=request)

    with mock.patch.object(httpx2.Client, "stream", staticmethod(post)):
        clear._drive(tmp_path, endpoint=backend == "endpoint", provider=provider)
    before, after = bodies
    assert before["tools"] == after["tools"]
    assert "Old evidence" in str(before) and "Old " not in str(after)
    assert clear._NOTICE in str(after)
    if backend in ("anthropic", "endpoint"):
        assert before["system"] == after["system"]
        messages = after["messages"]
        if backend == "endpoint":
            assert "compaction" in str(before) and "compaction" not in str(messages)
            assert messages[0]["content"][0]["text"] == clear._TASK
        assert messages[0]["role"] == "user"
        (assistant,) = [m for m in messages if m["role"] == "assistant"]
        uses = assistant["content"]
        assert [(c["type"], c["name"]) for c in uses] == [("tool_use", "read_file")] * 2
        calls = [(c["id"], c["input"]["path"]) for c in uses]
        following = messages[messages.index(assistant) + 1]
        assert following["role"] == "user"
        assert [r["type"] for r in following["content"][:2]] == ["tool_result"] * 2
        results = [
            (r["tool_use_id"], r["content"])
            for m in messages
            for r in m["content"]
            if r["type"] == "tool_result"
        ]
    elif backend == "openai":
        assert "cache_control" not in str(after)
        messages = after["messages"]
        assert [m["role"] for m in messages[:2]] == ["system", "user"]
        assert messages[0] == before["messages"][0]
        (assistant,) = [m for m in messages if m["role"] == "assistant"]
        assert [c["function"]["name"] for c in assistant["tool_calls"]] == ["read_file"] * 2
        calls = [
            (c["id"], json.loads(c["function"]["arguments"])["path"])
            for c in assistant["tool_calls"]
        ]
        start = messages.index(assistant) + 1
        assert [m["role"] for m in messages[start : start + 2]] == ["tool"] * 2
        results = [(m["tool_call_id"], m["content"]) for m in messages if m["role"] == "tool"]
    else:
        assert after["instructions"] == before["instructions"]
        assert after["store"] is False and "previous_response_id" not in after
        if backend == "chatgpt":
            assert after["prompt_cache_key"] == before["prompt_cache_key"]
        items = after["input"]
        assert items[0]["role"] == "user"
        exchange = [item for item in items if item["type"] != "message"]
        assert [item["type"] for item in exchange] == [
            "reasoning",
            "function_call",
            "function_call",
            "function_call_output",
            "function_call_output",
        ]
        assert exchange[0] == _REASONING
        assert [c["name"] for c in exchange[1:3]] == ["read_file"] * 2
        calls = [(c["call_id"], json.loads(c["arguments"])["path"]) for c in exchange[1:3]]
        results = [(r["call_id"], r["output"]) for r in exchange[3:]]
    assert calls == list(_READS)
    assert [(key, json.loads(value)) for key, value in results] == [
        (key, {"content": f"Unread evidence: {path}"}) for key, path in _READS
    ]
