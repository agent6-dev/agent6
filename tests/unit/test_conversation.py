# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The Conversation type: wire round-trip fidelity, pair safety and the rolling cache marks."""

from __future__ import annotations

import base64
from typing import Any

import pytest

from agent6 import kinds
from agent6.harness import loop_conversation


def _tool_use_block(tid: str, name: str = "read_file", **inp: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": tid, "name": name, "input": inp}


def _result(conv: loop_conversation.Conversation, *contents: str) -> None:
    """Answer the pending tool_use message with one result per content string."""
    last = conv.messages[-1]
    assert isinstance(last, loop_conversation.AssistantMessage)
    conv.results(
        [
            loop_conversation.ToolResultItem(tool_use_id=tu.id, content=c, for_call=tu)
            for tu, c in zip(last.tool_uses, contents, strict=True)
        ]
    )


def _marked(wire: list[dict[str, Any]]) -> list[tuple[int, int]]:
    return [
        (mi, bi)
        for mi, m in enumerate(wire)
        for bi, b in enumerate(m["content"])
        if "cache_control" in b
    ]


# --- wire round-trip -------------------------------------------------------


def _rich_conversation() -> loop_conversation.Conversation:
    conv = loop_conversation.Conversation()
    conv.notice("TASK:\nfix it\n\nBegin.")
    conv.assistant(
        [
            {"type": "thinking", "thinking": "hm", "signature": "sig=="},
            {"type": "text", "text": "reading"},
            _tool_use_block("t1", "read_file", path="a.py"),
            _tool_use_block("t2", "run_verify_command"),
        ]
    )
    last = conv.messages[-1]
    assert isinstance(last, loop_conversation.AssistantMessage)
    conv.results(
        [
            loop_conversation.ToolResultItem(
                tool_use_id="t1", content="A" * 40, for_call=last.tool_uses[0]
            ),
            loop_conversation.Notice("[harness] interleaved notice"),
            loop_conversation.ToolResultItem(
                tool_use_id="t2", content='{"returncode": 1}', for_call=last.tool_uses[1]
            ),
        ]
    )
    conv.notice("OPERATOR STEERING: focus")
    conv.roll_cache_marks()
    return conv


def test_wire_round_trip_is_byte_identical() -> None:
    import json

    wire = _rich_conversation().to_wire()
    again = loop_conversation.Conversation.from_wire(wire).to_wire()
    assert json.dumps(again, ensure_ascii=False) == json.dumps(wire, ensure_ascii=False)


def test_from_wire_pairs_results_to_their_calls() -> None:
    conv = loop_conversation.Conversation.from_wire(_rich_conversation().to_wire())
    results_message = conv.messages[2]
    assert isinstance(results_message, loop_conversation.UserMessage)
    items = [it for it in results_message.items if isinstance(it, loop_conversation.ToolResultItem)]
    assert [it.for_call.name for it in items] == ["read_file", "run_verify_command"]
    assert items[0].for_call.input == {"path": "a.py"}
    # The notice survives, canonicalized after the results.
    assert isinstance(results_message.items[-1], loop_conversation.Notice)


def test_assistant_raw_blocks_pass_through_verbatim() -> None:
    conv = loop_conversation.Conversation()
    conv.notice("t")
    exotic = [{"type": "server_tool_use", "weird": {"nested": [1, 2]}}, {"not": "a block"}]
    conv.assistant(exotic)
    assert conv.to_wire()[1]["content"] == exotic
    assert (
        loop_conversation.Conversation.from_wire(conv.to_wire()).to_wire()[1]["content"] == exotic
    )


def test_trailing_tool_use_message_is_accepted() -> None:
    # A crash between the assistant append and its results is transient-legal; from_wire mirrors it.
    conv = loop_conversation.Conversation()
    conv.notice("t")
    conv.assistant([_tool_use_block("t1")])
    assert len(loop_conversation.Conversation.from_wire(conv.to_wire())) == 2


@pytest.mark.parametrize(
    ("messages", "match"),
    [
        ([{"role": "user", "content": "a plain string"}], "not a block list"),
        ([{"role": "user", "content": [{"type": "image", "data": "x"}]}], "unsupported type"),
        ([{"role": "user", "content": [{"type": "text", "text": "x", "extra": 1}]}], "text block"),
        ([{"role": "user", "content": [{"type": "text", "text": 7}]}], "text block"),
        ([{"role": "system", "content": []}], "role 'system'"),
        ([{"role": "user", "content": [], "id": 3}], "role/content"),
        (["nope"], "role/content"),
        (
            [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "x", "cache_control": {"type": "other"}}],
                }
            ],
            "non-ephemeral",
        ),
        (
            [
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "t9", "content": "x"}],
                }
            ],
            "which is not the next open call",
        ),
        (
            [
                {"role": "assistant", "content": [_tool_use_block("t1")]},
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "t2", "content": "x"}],
                },
            ],
            "which is not the next open call",
        ),
        (
            [
                {"role": "assistant", "content": [_tool_use_block("t1")]},
                {"role": "user", "content": [{"type": "text", "text": "no results"}]},
            ],
            "unanswered",
        ),
        (
            [
                {"role": "assistant", "content": [_tool_use_block("t1"), _tool_use_block("t2")]},
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "x"}],
                },
            ],
            "do not answer",
        ),
        (
            [
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "t1", "content": 5}],
                }
            ],
            "tool_result block",
        ),
    ],
)
def test_from_wire_rejects_shapes_the_loop_never_writes(
    messages: list[dict[str, Any]], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        loop_conversation.Conversation.from_wire(messages)


# --- structural pair safety ------------------------------------------------


def test_appends_after_an_unanswered_tool_use_raise() -> None:
    conv = loop_conversation.Conversation()
    conv.notice("t")
    conv.assistant([_tool_use_block("t1")])
    with pytest.raises(ValueError, match="unanswered"):
        conv.notice("nudge")
    with pytest.raises(ValueError, match="unanswered"):
        conv.assistant([{"type": "text", "text": "hi"}])
    _result(conv, "ok")  # answering unblocks
    conv.notice("nudge")


def test_results_must_cover_the_call_ids_in_order() -> None:
    conv = loop_conversation.Conversation()
    conv.notice("t")
    message = conv.assistant([_tool_use_block("t1"), _tool_use_block("t2")])
    partial = [
        loop_conversation.ToolResultItem(
            tool_use_id="t1", content="x", for_call=message.tool_uses[0]
        )
    ]
    with pytest.raises(ValueError, match="do not answer"):
        conv.results(partial)
    reordered = [
        loop_conversation.ToolResultItem(
            tool_use_id="t2", content="y", for_call=message.tool_uses[1]
        ),
        loop_conversation.ToolResultItem(
            tool_use_id="t1", content="x", for_call=message.tool_uses[0]
        ),
    ]
    with pytest.raises(ValueError, match="do not answer"):
        conv.results(reordered)


def test_results_without_a_pending_call_raise() -> None:
    conv = loop_conversation.Conversation()
    conv.notice("t")
    orphan = loop_conversation.ToolResultItem(
        tool_use_id="t1", content="x", for_call=loop_conversation.ToolUse("t1", "grep", {})
    )
    with pytest.raises(ValueError, match="do not answer"):
        conv.results([orphan])


def test_pop_quiet_assistant_only_drops_dead_messages() -> None:
    conv = loop_conversation.Conversation()
    conv.notice("t")
    conv.assistant([{"type": "thinking", "thinking": "spent the whole budget"}])
    conv.pop_quiet_assistant()
    assert len(conv) == 1  # thinking-only message dropped
    conv.assistant([{"type": "text", "text": "real answer"}])
    conv.pop_quiet_assistant()
    assert len(conv) == 2  # substantive message kept
    conv.pop_quiet_assistant()
    assert len(conv) == 2  # non-assistant tails are never popped twice


def test_set_result_content_rewrites_in_place() -> None:
    conv = loop_conversation.Conversation()
    conv.notice("t")
    conv.assistant([_tool_use_block("t1", "read_file", path="a.py")])
    _result(conv, "B" * 100)
    conv.set_result_content(2, 0, "<elided>")
    wire = conv.to_wire()
    assert wire[2]["content"][0]["content"] == "<elided>"
    assert wire[2]["content"][0]["tool_use_id"] == "t1"
    message = conv.messages[2]
    assert not isinstance(message, loop_conversation.AssistantMessage)
    item = message.items[0]
    assert isinstance(item, loop_conversation.ToolResultItem) and item.for_call.name == "read_file"


def test_restart_discards_unselected_messages_and_their_marks() -> None:
    conv = loop_conversation.Conversation()
    conv.notice("TASK")
    conv.roll_cache_marks()  # marks the task message
    conv.assistant([_tool_use_block("t1")])
    _result(conv, "x")
    conv.restart("[restart] summary")
    assert conv.to_wire() == [
        {"role": "user", "content": [{"type": "text", "text": "[restart] summary"}]}
    ]
    assert not _marked(conv.to_wire())


# --- rolling cache marks (ported from the _cache module tests) --------------


def test_first_roll_marks_the_initial_message() -> None:
    conv = loop_conversation.Conversation()
    conv.notice("TASK")
    conv.roll_cache_marks()
    wire = conv.to_wire()
    assert _marked(wire) == [(0, 0)]
    assert wire[0]["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_roll_keeps_previous_position_and_marks_new_tail() -> None:
    conv = loop_conversation.Conversation()
    conv.notice("TASK")
    conv.roll_cache_marks()  # call 1
    conv.assistant([{"type": "text", "text": "thinking"}, _tool_use_block("t1")])
    _result(conv, "ok")
    conv.roll_cache_marks()  # call 2
    assert _marked(conv.to_wire()) == [(0, 0), (2, 0)]


def test_third_roll_unmarks_the_oldest() -> None:
    conv = loop_conversation.Conversation()
    conv.notice("TASK")
    for i in range(1, 4):
        conv.roll_cache_marks()
        conv.assistant([_tool_use_block(f"t{i}")])
        _result(conv, "ok")
    conv.roll_cache_marks()
    wire = conv.to_wire()
    assert _marked(wire) == [(4, 0), (6, 0)]  # the two newest user tails
    assert "cache_control" not in wire[0]["content"][0]


def test_nudges_between_calls_do_not_lose_the_previous_position() -> None:
    conv = loop_conversation.Conversation()
    conv.notice("TASK")
    conv.roll_cache_marks()  # call 1 marks the task
    conv.assistant([_tool_use_block("t1")])
    _result(conv, "ok")
    conv.notice("[focus banner]")
    conv.notice("[budget nudge]")
    conv.roll_cache_marks()  # call 2
    assert _marked(conv.to_wire()) == [(0, 0), (4, 0)]


def test_roll_is_idempotent_without_new_messages() -> None:
    conv = loop_conversation.Conversation()
    conv.notice("TASK")
    conv.roll_cache_marks()
    conv.assistant([_tool_use_block("t1")])
    _result(conv, "ok")
    conv.roll_cache_marks()
    before = _marked(conv.to_wire())
    conv.roll_cache_marks()  # crash-resume re-issues the same call
    assert _marked(conv.to_wire()) == before


def test_roll_survives_the_wire_round_trip() -> None:
    # Marks persist in snapshots as cache_control keys; a resumed conversation keeps rolling.
    conv = loop_conversation.Conversation()
    conv.notice("TASK")
    conv.roll_cache_marks()
    conv.assistant([_tool_use_block("t1")])
    _result(conv, "ok")
    conv.roll_cache_marks()
    resumed = loop_conversation.Conversation.from_wire(conv.to_wire())
    resumed.roll_cache_marks()  # idempotent on the restored positions
    assert _marked(resumed.to_wire()) == _marked(conv.to_wire())


def test_roll_skips_a_trailing_assistant_message() -> None:
    # The loop always rolls with a user tail; a trailing assistant message is never stamped.
    conv = loop_conversation.Conversation()
    conv.notice("TASK")
    conv.assistant([{"type": "thinking", "thinking": "..."}, _tool_use_block("t1")])
    conv.roll_cache_marks()
    assert _marked(conv.to_wire()) == [(0, 0)]


def test_restart_then_roll_starts_a_fresh_pair() -> None:
    conv = loop_conversation.Conversation()
    conv.notice("TASK")
    conv.roll_cache_marks()
    conv.assistant([_tool_use_block("t1")])
    _result(conv, "ok")
    conv.roll_cache_marks()
    conv.restart("[context restart] summary")
    conv.roll_cache_marks()
    assert _marked(conv.to_wire()) == [(0, 0)]


def test_wire_leads_with_tool_results_never_notice_text() -> None:
    """results() puts tool_result blocks first in call order and notices after.

    Anthropic 400s a user message whose tool_result blocks do not lead.
    """
    conv = loop_conversation.Conversation()
    conv.notice("TASK")
    conv.assistant([_tool_use_block("t1", "run_verify_command")])
    last = conv.messages[-1]
    assert isinstance(last, loop_conversation.AssistantMessage)
    conv.results(
        [
            loop_conversation.Notice("[harness] the gate was already red"),
            loop_conversation.ToolResultItem(
                tool_use_id="t1", content="exit=1", for_call=last.tool_uses[0]
            ),
        ]
    )
    blocks = conv.to_wire()[-1]["content"]
    assert [b["type"] for b in blocks] == ["tool_result", "text"]
    # from_wire heals a persisted snapshot with the old order the same way.
    healed = loop_conversation.Conversation.from_wire(
        [
            {"role": "user", "content": [{"type": "text", "text": "TASK"}]},
            {
                "role": "assistant",
                "content": [_tool_use_block("t1", "run_verify_command")],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "[harness] notice first"},
                    {"type": "tool_result", "tool_use_id": "t1", "content": "exit=1"},
                ],
            },
        ]
    )
    blocks = healed.to_wire()[-1]["content"]
    assert [b["type"] for b in blocks] == ["tool_result", "text"]


def test_restart_with_kept_tail_preserves_recent_messages_verbatim() -> None:
    """A tier-2 restart keeps the most recent messages verbatim after the summary notice."""
    conv = loop_conversation.Conversation()
    conv.notice("the task")
    conv.assistant([{"type": "text", "text": "old thinking"}])
    conv.assistant([_tool_use_block("t1", path="a.py")])
    _result(conv, "old file body")
    conv.assistant([_tool_use_block("t2", path="b.py")])
    _result(conv, "fresh file body")
    tail = conv.messages[-2:]  # the t2 call + its result: a balanced tail
    conv.restart("[restart] summary", keep=tail)
    messages = conv.messages
    assert len(messages) == 3  # summary, t2 call, t2 result
    assert (
        isinstance(messages[1], loop_conversation.AssistantMessage)
        and messages[1].tool_uses[0].id == "t2"
    )
    last = messages[2]
    assert isinstance(last, loop_conversation.UserMessage)
    item = last.items[0]
    assert isinstance(item, loop_conversation.ToolResultItem) and item.content == "fresh file body"


def test_restart_refuses_a_tail_leading_with_tool_results() -> None:
    """Restart refuses a kept tail that leads with tool results.

    The wire would refuse the orphan pairing.
    """
    conv = loop_conversation.Conversation()
    conv.notice("the task")
    conv.assistant([_tool_use_block("t1", path="a.py")])
    _result(conv, "body")
    orphan_tail = conv.messages[-1:]  # the results message alone
    with pytest.raises(ValueError, match="kept tail"):
        conv.restart("[restart] summary", keep=orphan_tail)


def test_format_transcript_tail_renders_roles_and_strips_thinking() -> None:
    """The summarizer's plain-text tail shows every role's text and tool calls, never thinking."""
    conversation = loop_conversation.Conversation.from_wire(
        [
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "internal reasoning"},
                    {"type": "text", "text": "doing it"},
                    {"type": "tool_use", "name": "run_command", "input": {}, "id": "x"},
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "x", "content": "output"}],
            },
        ]
    )
    out = loop_conversation.format_transcript_tail(conversation.messages)
    assert "internal reasoning" not in out
    assert "hello" in out
    assert "doing it" in out
    assert "run_command" in out
    assert "output" in out


@pytest.mark.parametrize("media_type", ["image/png", "application/pdf"])
def test_image_result_round_trip_preserves_pairing_text_and_pixels(media_type: str) -> None:
    """The wire carries one text block and one native image under its tool result."""
    conv = loop_conversation.Conversation()
    conv.notice("look", origin="operator")
    assistant = conv.assistant([_tool_use_block("t1", path="page.png"), _tool_use_block("t2")])
    image = kinds.MediaAttachment(b"pixels", media_type, "page.png")
    conv.results(
        [
            loop_conversation.ToolResultItem(
                "t1", "image: page.png, 1 KiB", assistant.tool_uses[0], (image,)
            ),
            loop_conversation.ToolResultItem("t2", "text only", assistant.tool_uses[1]),
        ]
    )
    conv.roll_cache_marks()
    wire = conv.to_wire()
    assert wire[-1]["content"][0] == {
        "type": "tool_result",
        "tool_use_id": "t1",
        "content": [
            {"type": "text", "text": "image: page.png, 1 KiB"},
            {
                "type": "document" if media_type == "application/pdf" else "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": base64.b64encode(b"pixels").decode(),
                },
            },
        ],
    }
    assert wire[-1]["content"][1]["content"] == "text only"
    restored = loop_conversation.Conversation.from_wire(wire)
    assert restored.to_wire() == wire
    last = restored.messages[-1]
    assert isinstance(last, loop_conversation.UserMessage)
    assert isinstance(last.items[0], loop_conversation.ToolResultItem)
    assert last.items[0].attachments == (image,)
    assert restored.initiator == "agent"


def test_request_limits_keep_newest_media_and_leave_call_ids_intact() -> None:
    """Retained attachments count against the outbound budget alongside the latest reads."""
    conv = loop_conversation.Conversation()
    for i in range(6):
        assistant = conv.assistant([_tool_use_block(str(i), path=f"{i}.png")])
        image = kinds.MediaAttachment(b"x", "image/png", f"{i}.png")
        conv.results(
            [
                loop_conversation.ToolResultItem(
                    str(i), image.summary(), assistant.tool_uses[0], (image,)
                )
            ]
        )
    refused = conv.limit_attachments()
    limit = "the limit is four images per turn and request"
    assert refused == tuple(
        (
            i,
            f"Image '{i}.png' was in an earlier request and is no longer in the request: {limit}."
            " To see this image again, call `read_file` on it.",
        )
        for i in "10"
    ), "a model that had seen the image read `Cannot deliver image`"
    items = [
        it
        for msg in conv.messages
        if isinstance(msg, loop_conversation.UserMessage)
        for it in msg.items
        if isinstance(it, loop_conversation.ToolResultItem)
    ]
    assert [it.tool_use_id for it in items] == list("012345")
    assert [it.attachments != () for it in items] == [False, False, True, True, True, True]


def test_an_image_no_request_held_reads_as_not_delivered() -> None:
    """Five new images in one message: no reply followed the oldest, so the model never had it."""
    conv = loop_conversation.Conversation()
    reads = conv.assistant([_tool_use_block(str(i), path=f"{i}.png") for i in range(5)])
    images = [kinds.MediaAttachment(b"x", "image/png", f"{i}.png") for i in range(5)]
    conv.results(
        [
            loop_conversation.ToolResultItem(use.id, image.summary(), use, (image,))
            for use, image in zip(reads.tool_uses, images, strict=True)
        ]
    )
    ((call_id, text),) = conv.limit_attachments()
    assert call_id == "0" and text.startswith("Cannot deliver image '0.png': the limit is four")


def test_append_only_limit_refuses_the_new_image_without_changing_sent_results() -> None:
    conv = loop_conversation.Conversation()
    for i in range(5):
        prefix = conv.to_wire()
        message = conv.assistant([_tool_use_block(str(i), path=f"{i}.png")])
        image = kinds.MediaAttachment(b"x", "image/png", f"{i}.png")
        conv.results(
            [
                loop_conversation.ToolResultItem(
                    str(i), image.summary(), message.tool_uses[0], (image,)
                )
            ]
        )
        refused = conv.limit_attachments(append_only=True)
        assert conv.to_wire()[:-2] == prefix
        assert [call_id for call_id, _ in refused] == (["4"] if i == 4 else [])


def test_two_images_round_trip_under_one_tool_id() -> None:
    """The tool name identifies a server image even if the call takes a path."""
    conv = loop_conversation.Conversation()
    name = "mcp__camera__snap"
    (call,) = conv.assistant([_tool_use_block("shot", name, path="wrong")]).tool_uses
    images = (
        kinds.MediaAttachment(b"left", "image/png", name),
        kinds.MediaAttachment(b"right", "image/jpeg", name),
    )
    item = loop_conversation.ToolResultItem(call.id, "both", call, images)
    conv.results([item])
    wire = conv.to_wire()
    (result,) = wire[-1]["content"]
    assert result["tool_use_id"] == call.id
    assert result["content"] == [
        {"type": "text", "text": "both"},
        *map(loop_conversation.image_block, images),
    ]
    assert loop_conversation.Conversation.from_wire(wire).messages == conv.messages
