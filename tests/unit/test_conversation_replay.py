# SPDX-License-Identifier: Apache-2.0
"""Conversation replay at the snapshot, request and summary boundaries."""

from __future__ import annotations

import functools
import json
import pathlib
import shutil
from typing import Any
from unittest import mock

import httpx2
import pytest

from agent6 import kinds
from agent6.config import model as config_model
from agent6.harness import (
    driver_parts,
    finish_gates,
    loop,
    loop_conversation,
    loop_snapshot,
    operator_bridge,
    run_chain,
)
from agent6.harness.compaction import elision, retention, writers
from agent6.providers import anthropic, transport
from agent6.sessions import attachments, event_log
from agent6.tools import dispatch
from agent6.ui.acp import model as acp_model
from agent6.ui.acp import updates
from agent6.viewmodel import tail, transcript
from tests import child_env
from tests.unit import test_harness, test_operator_images


def _exchanged(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return each call and result of the messages, without the cache marks a request moves."""
    return [
        {key: value for key, value in block.items() if key != "cache_control"}
        for message in messages
        for block in message["content"]
        if block["type"] in ("tool_use", "tool_result")
    ]


def test_removed_calls_survive_replay_and_resume(tmp_path: pathlib.Path) -> None:
    """Old calls stay in the transcript and provider history, not in the resumed tool list."""
    data = pathlib.Path(__file__).with_name("data")
    session = tmp_path / "sessions" / "runs" / "read-AB12CD"
    session.mkdir(parents=True)
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    log = shutil.copyfile(data / "removed_tools.jsonl", session / "logs.jsonl")
    snapshot = shutil.copyfile(data / "removed_tools.json", session / "loop_state.json")
    rows = list(tail.tail_events(log, follow=False))
    names = ["outline", "find_definition", "find_references", "list_dir"]
    rendered = transcript.restate(rows)
    for name in names:
        assert f"[ok] {name}" in rendered
    assert "[ok] list_dir .: 2 entries, 1 hidden" in rendered
    notices: list[acp_model.Update] = []
    updates.replay(
        rows,
        session_id=session.name,
        cwd=repo,
        objects_dir=session / "objects",
        notify=notices.append,
    )
    calls = [u for u in notices if isinstance(u, acp_model.ToolCallUpdate) and u.name]
    assert [u.name for u in calls] == names
    assert all(u.kind == "other" for u in calls)

    config = config_model.Config()
    provider = mock.MagicMock()
    provider.call.return_value = test_harness._resp("all done")
    harness = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(repo),
            config=config,
            provider=provider,
        ),
        dispatcher=dispatch.ToolDispatcher(root=repo, config=config, session_dir=session),
        resume_state_path=snapshot,
        events=event_log.EventSink(log),
    )
    assert harness.resume().completed
    request = provider.call.call_args.kwargs
    recorded = json.loads((data / "removed_tools.json").read_text(encoding="utf-8"))
    sent = _exchanged(request["messages"])
    assert [block["name"] for block in sent if block["type"] == "tool_use"] == names
    assert sent == _exchanged(recorded["messages"])
    offered = {t.name for t in request["tools"]}
    assert "read_file" in offered
    assert offered.isdisjoint(names)


def test_resume_with_calls_pending_sends_the_same_request_and_helper_transcript(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A snapshot omits the operator's pixels but keeps the calls and their order."""
    ref = test_operator_images.stored(tmp_path)
    live = loop_conversation.Conversation()
    live.notice(
        "task",
        origin="operator",
        operator_words=("one", "two"),
        images=(attachments.load(tmp_path, ref),),
    )
    live.assistant(
        [
            {"type": "thinking", "thinking": "why", "signature": "sig"},
            {"type": "text", "text": "checking"},
            {"type": "tool_use", "id": "a", "name": "ask_user", "input": {}},
            {"type": "tool_use", "id": "b", "name": "read_file", "input": {"path": "a.png"}},
        ]
    )
    snapshot = loop_snapshot.SessionSnapshot(
        observed=None,
        messages=live.to_wire(snapshot=True),
        tool_calls=0,
        next_turn=2,
        root_task_id=None,
        original_task="task",
        verify_command=(),
    )
    saved = loop_snapshot.SessionSnapshot.model_validate_json(snapshot.model_dump_json())
    assert loop_conversation.referenced_images(saved.messages) == (ref,)
    restored = loop_conversation.Conversation.from_wire(
        saved.messages, load_image=lambda image: operator_bridge.stored_image(tmp_path, image)
    )
    assert restored.messages == live.messages
    with pytest.raises(ValueError, match="unanswered"):
        restored.notice("too early")

    requests: list[bytes] = []

    def post(url: str, *, content: bytes, **_kwargs: object) -> httpx2.Response:
        requests.append(content)
        return httpx2.Response(
            200,
            request=httpx2.Request("POST", url),
            json={
                "content": [{"type": "text", "text": "done"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 50, "output_tokens": 5},
            },
        )

    monkeypatch.setattr(transport, "http_post", post)
    provider = anthropic.AnthropicProvider(api_key="fake", model="test-model")
    for conv in (live, restored):
        reply = conv.messages[-1]
        assert isinstance(reply, loop_conversation.AssistantMessage)
        ask, read = reply.tool_uses
        conv.results(
            [
                loop_conversation.ToolResultItem(
                    "a", '{"status":"answered","answers":["yes"," no "]}', ask
                ),
                loop_conversation.ToolResultItem(
                    "b", "page", read, (kinds.MediaAttachment(b"pixels", "image/png", "a.png"),)
                ),
            ]
        )
        conv.roll_cache_marks()
        provider.call(system="system", messages=conv.to_wire())
        assert writers.helper_input(
            conv.messages, "summarize", context_tokens=100000, include_answers=True, max_tokens=500
        ) == (
            "summarize\n\nTRANSCRIPT (oldest first, tool output removed):\n"
            "[user:text] task\n[assistant:text] checking\n[assistant:tool_use ask_user] {}\n"
            '[assistant:tool_use read_file] {"path": "a.png"}\n[operator answer] yes\n no '
        )
    before, after = requests
    assert after == before
    answered = loop_conversation.Conversation.from_wire(restored.to_wire(snapshot=True))
    assert answered.messages == live.messages
    assert answered.to_wire() == live.to_wire()


@pytest.mark.parametrize(
    ("source", "error"),
    [
        (None, "invalid media source"),
        ({"type": "base64", "data": "eA==", "media_type": 1}, "invalid media source"),
        ({"type": "base64", "data": b"eA==", "media_type": "image/png"}, "invalid media source"),
        ({"type": "base64", "data": "!", "media_type": "image/png"}, "invalid media base64"),
        ({"type": "base64", "data": "eA==", "media_type": "application/pdf"}, "disagrees"),
    ],
)
def test_tool_media_rejects_bad_sources(source: object, error: str) -> None:
    _refuses_media("image", source, error)


@pytest.mark.parametrize(
    ("source", "error"),
    [
        (None, "invalid media source"),
        ({"type": "base64", "data": "!", "media_type": "application/pdf"}, "invalid media base64"),
        ({"type": "base64", "data": "eA==", "media_type": "image/png"}, "disagrees"),
    ],
)
def test_a_bad_document_source_is_not_called_an_image(source: object, error: str) -> None:
    _refuses_media("document", source, error)


def _refuses_media(kind: str, source: object, error: str) -> None:
    content = [{"type": "text", "text": "page"}, {"type": kind, "source": source}]
    with pytest.raises(ValueError, match=error):
        loop_conversation.Conversation.from_wire(
            [
                {"role": "assistant", "content": [{"type": "tool_use", "id": "a"}]},
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "a", "content": content}],
                },
            ]
        )


def test_operator_image_also_accepts_a_base64_buffer() -> None:
    source = {"type": "base64", "data": memoryview(b"eA=="), "media_type": "image/png"}
    blocks = [{"type": "text", "text": "look"}, {"type": "image", "source": source}]
    conv = loop_conversation.Conversation.from_wire([{"role": "user", "content": blocks}])
    assert conv.to_wire()[0]["content"][1]["source"]["data"] == "eA=="


@pytest.mark.parametrize(
    ("source", "error"),
    [
        ({"type": "base64", "data": 0, "media_type": "image/png"}, " is not an image block"),
        ({"type": "base64", "data": "!", "media_type": "image/png"}, " is not an image block"),
        (
            {"type": "base64", "data": "eA==", "media_type": "application/pdf"},
            ": media_type: Input should be 'image/gif', 'image/jpeg', 'image/png' or 'image/webp'",
        ),
        (
            {"payload_omitted": True, "media_type": "image/png"},
            ": byte_size: Input should be a valid integer; sha256: Input should be a valid string",
        ),
    ],
)
def test_bad_operator_image_is_not_a_reference_or_a_replayable_block(
    source: object, error: str
) -> None:
    blocks = [{"type": "text", "text": "look"}, {"type": "image", "source": source}]
    messages = [{"role": "user", "content": blocks}]
    assert loop_conversation.referenced_images(messages) == ()
    with pytest.raises(ValueError) as refused:
        loop_conversation.Conversation.from_wire(messages)
    assert str(refused.value) == f"malformed conversation: message 0 block 1{error}"


@pytest.mark.parametrize("answers", [["first", 2], [], "string", None])
def test_invalid_answers_leave_no_partial_quote(answers: object) -> None:
    call = loop_conversation.ToolUse("a", "ask_user", {})
    content = json.dumps({"status": "answered", "answers": answers})
    assert retention.operator_words(loop_conversation.ToolResultItem("a", content, call)) == ()


@pytest.mark.parametrize("argv", [["echo", "a b", 1], ("echo", "a b", 1)])
def test_labels_quote_each_argument(argv: object) -> None:
    assert elision.call_label("run_command", {"argv": argv}) == "run_command echo 'a b' 1"


@pytest.mark.parametrize(
    ("result", "expected"),
    [(None, None), ("null", None), ([], None), ("invalid", None), ({}, {}), ("{}", {})],
)
def test_finish_payload_distinguishes_an_empty_object_from_no_result(
    result: object, expected: object
) -> None:
    call = finish_gates.FinishCall.parse("finish_session", {"result": result})
    assert call is not None
    assert call.payload == expected
