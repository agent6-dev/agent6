# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`backend = "responses"` request bodies, validated against the Open Responses schema.

The schema is a trimmed copy (`data/open_responses_request_schema.json`) of the Open
Responses specification's OpenAPI document, version 2026-04-24, from
https://www.openresponses.org/openapi/2026-04-24/openapi.json under the Apache License 2.0.
It keeps `CreateResponseBody` and the schemas it references, unchanged, so the suite
stays offline and a spec change arrives as a deliberate fixture update.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any
from unittest import mock

import httpx2
import jsonschema  # pyrefly: ignore [untyped-import]
import pytest

from agent6.providers import provider_types, responses, responses_codec

_SCHEMA = json.loads(
    (pathlib.Path(__file__).parent / "data" / "open_responses_request_schema.json").read_text(
        encoding="utf-8"
    )
)
_VALIDATOR = jsonschema.Draft202012Validator(
    {"$ref": "#/components/schemas/CreateResponseBody", "components": _SCHEMA["components"]}
)
_BASE = "http://127.0.0.1:8080/v1"
_TOOL = provider_types.ToolDefinition(
    name="read_file",
    description="Read a file.",
    input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
)
# A pixel's worth of base64; the schema checks the part's shape, not the image.
_DATA = "iVBORw0KGgo="


def _errors(body: dict[str, Any]) -> list[str]:
    return [
        f"{'/'.join(map(str, e.absolute_path)) or '<body>'}: {e.message[:200]}"
        for e in _VALIDATOR.iter_errors(body)
    ]


def _sent_body(messages: list[dict[str, Any]], **provider: Any) -> dict[str, Any]:
    """Return the body one call sends."""
    sent: list[dict[str, Any]] = []

    def fake_post(*_a: Any, **kw: Any) -> httpx2.Response:
        sent.append(json.loads(kw["content"]))
        return httpx2.Response(
            200,
            request=httpx2.Request("POST", f"{_BASE}/responses"),
            json={"status": "completed", "output": [], "usage": {"input_tokens": 1}},
        )

    with mock.patch("agent6.providers.transport.http_post", side_effect=fake_post):
        responses.ResponsesProvider(
            api_key="", model="m", base_url=_BASE, auth_style="none", **provider
        ).call(
            system="Be brief.", messages=messages, tools=[_TOOL], temperature=0.0, max_tokens=512
        )
    return sent[-1]


@pytest.mark.parametrize("effort", [None, "off", "low", "medium", "high", "xhigh"])
def test_a_first_turn_matches_the_schema(effort: str | None) -> None:
    body = _sent_body(
        [{"role": "user", "content": "Read a.txt."}],
        reasoning_effort=effort,
        service_tier="priority",
    )
    assert _errors(body) == []


def test_a_turn_with_tool_results_and_media_matches_the_schema() -> None:
    image = {"type": "base64", "media_type": "image/png", "data": _DATA}
    pdf = {"type": "base64", "media_type": "application/pdf", "data": _DATA}
    body = _sent_body(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Read a.txt and b.pdf."},
                    {"type": "image", "source": image},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Reading both."},
                    {"type": "tool_use", "id": "c1", "name": "read_file", "input": {"path": "a"}},
                    {
                        "type": "tool_use",
                        "id": "c2",
                        "name": "read_file",
                        "input": {"path": "b.pdf"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "c1", "content": "a's text"},
                    {
                        "type": "tool_result",
                        "tool_use_id": "c2",
                        "content": [{"type": "document", "source": pdf}],
                    },
                ],
            },
        ],
        reasoning_effort="low",
    )
    sent = json.dumps(body["input"])
    assert "input_image" in sent and "input_file" in sent
    assert _errors(body) == []


def test_a_replayed_reasoning_item_matches_the_schema() -> None:
    """A reasoning item replayed with its raw `content` broke the input item's schema."""
    route = responses_codec.replay_route("responses", _BASE, "m")
    reasoning = {
        "type": "reasoning",
        "id": "rs_1",
        "status": "completed",
        "summary": [{"type": "summary_text", "text": "Read the file."}],
        "content": [{"type": "reasoning_text", "text": "The user wants a.txt."}],
        "encrypted_content": None,
    }
    parsed = responses_codec.parse_output_items(
        [reasoning], usage={}, stop_reason="end_turn", label="Responses", route=route
    )
    body = _sent_body(
        [
            {"role": "user", "content": "Read a.txt."},
            {
                "role": "assistant",
                "content": [
                    *parsed.raw["content"],
                    {"type": "tool_use", "id": "c1", "name": "read_file", "input": {"path": "a"}},
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "a's text"}],
            },
        ],
        reasoning_effort="low",
    )
    replayed = [item for item in body["input"] if item["type"] == "reasoning"]
    assert replayed == [{k: v for k, v in reasoning.items() if k != "content"}]
    assert _errors(body) == []


def test_a_replayed_reasoning_item_without_a_summary_matches_the_schema() -> None:
    """An item with raw reasoning and no `summary` replayed without the required `summary`."""
    route = responses_codec.replay_route("responses", _BASE, "m")
    reasoning = {
        "type": "reasoning",
        "id": "rs_1",
        "content": [{"type": "reasoning_text", "text": "t"}],
    }
    parsed = responses_codec.parse_output_items(
        [reasoning], usage={}, stop_reason="end_turn", label="Responses", route=route
    )
    body = _sent_body(
        [
            {"role": "user", "content": "Read a.txt."},
            {
                "role": "assistant",
                "content": [
                    *parsed.raw["content"],
                    {"type": "tool_use", "id": "c1", "name": "read_file", "input": {"path": "a"}},
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "a's text"}],
            },
        ],
        reasoning_effort="low",
    )
    assert [item for item in body["input"] if item["type"] == "reasoning"] == [
        {"type": "reasoning", "id": "rs_1", "summary": []}
    ]
    assert _errors(body) == []
