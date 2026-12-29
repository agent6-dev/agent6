"""MCP images travel beside a tool result, never inside its text."""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import json
import pathlib
import struct
import zlib
from collections.abc import Generator
from typing import Any

import pytest

from agent6 import kinds, media
from agent6.config import model as config_model
from agent6.harness import loop_conversation, loop_tools, provider_call, toolset
from agent6.providers import claude_code_wire, provider_types
from agent6.sessions import event_log
from agent6.tools import dispatch, mcp_client, mcp_rpc, tool_errors
from tests import harness_env, mcp_peer
from tests.unit import test_harness, test_image_dimensions, test_operator_images, turn_context

NAME = "mcp__s__add_numbers"
ROUTE = kinds.ModelRoute("p", "model")
PNG = test_operator_images.png(217)
JPEG = test_image_dimensions._image("jpeg", 1, 1)
TEXT = {"type": "text", "text": "safe text"}


def image(data: bytes, mime: str = "image/png") -> dict[str, str]:
    return {"type": "image", "mimeType": mime, "data": base64.b64encode(data).decode()}


@contextlib.contextmanager
def peer_dispatch(
    root: pathlib.Path,
    reply: dict[str, Any],
    sink: event_log.EventSink | None = None,
    *,
    secret: str = "private-token",
) -> Generator[dispatch.ToolDispatcher]:
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        assert peer.spec.http is not None
        peer.spec.http.editor_headers = (("X-Key", secret),)
        peer.answers["tools/call"] = lambda _: (200, {"result": reply})
        spec = dataclasses.replace(peer.spec, approve="allow")
        with contextlib.closing(mcp_client.MCPManager.start([spec])) as manager:
            yield dispatch.ToolDispatcher(
                root=root,
                config=config_model.Config(),
                events=sink,
                mcp_manager=manager,
                execution_id="e",
            )


def _turn(
    dispatcher: dispatch.ToolDispatcher, conv: loop_conversation.Conversation, *names: str
) -> None:
    state = test_harness._state()
    toolset.tool_definitions(dispatcher, mcp=state.mcp)
    uses = conv.assistant(
        [
            {
                "type": "tool_use",
                "name": name,
                "id": f"t{len(conv.messages)}-{i}",
                "input": {"path": "file.png"},
            }
            for i, name in enumerate(names)
        ]
    )
    turn = test_harness._turn(assistant=uses)
    loop_tools.turn_dispatch_tools(
        test_harness._wf(dispatcher=dispatcher),
        state,
        turn,
        turn_context.turn_context(),
    )
    conv.results(turn.tool_results)


def test_peer_to_request_keeps_text_and_images_once(tmp_path: pathlib.Path) -> None:
    """The native result and Claude Code answer carry the same ordered pair of images."""
    first, second = image(PNG), image(JPEG, "image/jpeg")
    reply = {"content": [first, TEXT, second]}
    conv = loop_conversation.Conversation()
    with peer_dispatch(tmp_path, reply) as dispatcher:
        _turn(dispatcher, conv, NAME)
    sent: list[list[dict[str, Any]]] = []

    def send(messages: list[dict[str, Any]]) -> provider_types.ProviderResponse:
        sent.append(messages)
        raise provider_types.MediaInputError(modality="image", reason="invalid", call_ids=("t0-0",))

    with pytest.raises(provider_types.MediaInputError):
        provider_call.call_with_media_recovery(
            send, conv, provider_call.MediaRecovery(media.InputCapabilities(ROUTE))
        )
    assert len(sent) == 2
    (result,) = sent[0][-1]["content"]
    assert result["tool_use_id"] == "t0-0"
    text, left, right = result["content"]
    assert [left["source"]["data"], right["source"]["data"]] == [first["data"], second["data"]]
    assert all(json.dumps(sent[0]).count(block["data"]) == 1 for block in (first, second))
    assert list(mcp_rpc.content_texts(json.loads(text["text"])["content"])) == [
        "[image/png, 67 bytes]",
        "safe text",
        "[image/jpeg, 28 bytes]",
    ]
    answer = claude_code_wire.mcp_answer("request", 1, result)
    assert answer["response"]["response"]["mcp_response"]["result"]["content"] == [
        text,
        first,
        second,
    ]
    (retry,) = sent[1][-1]["content"]
    assert retry["tool_use_id"] == "t0-0"
    why = "p/model: the provider rejected the image as malformed"
    assert list(mcp_rpc.content_texts(json.loads(retry["content"])["content"])) == [
        f"[image/png, 67 bytes is not shown: {why}]",
        "safe text",
        f"[image/jpeg, 28 bytes is not shown: {why}]",
    ]


def test_only_supported_static_images_pass_and_others_keep_their_place(
    tmp_path: pathlib.Path,
) -> None:
    """Neither a MIME claim, a blob, nor an extra URI authorizes delivery."""
    gif = test_image_dimensions._image("gif", 1, 1)
    webp = test_image_dimensions._image("vp8l", 1, 1)
    animated = gif[:-1] + gif[13:]
    reply = {
        "content": [
            image(gif, "image/gif"),
            TEXT,
            image(PNG, "image/jpeg"),
            image(animated, "image/gif"),
            image(b"%PDF-1.7", "application/pdf"),
            {**image(PNG), "type": "audio"},
            {
                "type": "resource",
                "resource": {
                    "uri": "file:///x",
                    "mimeType": "image/png",
                    "blob": image(PNG)["data"],
                },
            },
            {"type": "image", "mimeType": "image/png", "uri": "file:///x"},
            {**image(PNG), "data": image(PNG)["data"] + "!"},
            image(b"x", "private-token"),
            image(webp, "image/webp"),
            {"type": "text", "text": "secret private-token"},
        ]
    }
    with peer_dispatch(tmp_path, reply) as dispatcher:
        result = dispatcher.dispatch(NAME, {"path": "fake"}, mcp=harness_env.mcp_offer(dispatcher))
    assert [a.data for a in result.attachments] == [gif, webp]
    assert all(a.source_label == NAME for a in result.attachments)
    assert list(mcp_rpc.content_texts(result.to_wire()["content"])) == [
        f"[image/gif, {len(gif)} bytes]",
        "safe text",
        "[image/jpeg, 67 bytes is not shown: missing or incorrect mimeType]",
        f"[image/gif, {len(animated)} bytes is not shown: Unsupported, malformed or animated media"
        f" {NAME!r}. Crop or convert the image, or extract the document text.]",
        "[application/pdf, 8 bytes is not shown: the data has a PDF header]",
        "[image/png, 67 bytes: not shown]",
        "[image/png, 67 bytes: not shown]",
        "[image/png is not shown: missing or invalid base64 data]",
        "[image/png is not shown: missing or invalid base64 data]",
        f"[<REDACTED>, 1 byte is not shown: Unsupported, malformed or animated media {NAME!r}."
        " Crop or convert the image, or extract the document text.]",
        f"[image/webp, {len(webp)} bytes]",
        "secret <REDACTED>",
    ]
    assert "private-token" not in result.summary()


@pytest.mark.parametrize("failure", [True, False])
def test_failed_or_withheld_call_never_delivers_images(
    tmp_path: pathlib.Path, failure: bool
) -> None:
    reply = {
        "content": [image(PNG), {"type": "text", "text": "broken private-token"}],
        **({"isError": True} if failure else {"private-token": 3}),
    }
    with (
        peer_dispatch(tmp_path, reply) as dispatcher,
        pytest.raises(tool_errors.ToolError, match="broken" if failure else "JSON key") as exc,
    ):
        dispatcher.dispatch(NAME, {}, mcp=harness_env.mcp_offer(dispatcher))
    assert image(PNG)["data"] not in str(exc.value) and "private-token" not in str(exc.value)


def _sized(size: int) -> bytes:
    comment = b"tEXtkey\0".ljust(size - len(PNG) - 8, b"x")
    return (
        PNG[:-12]
        + struct.pack(">I", len(comment) - 4)
        + comment
        + struct.pack(">I", zlib.crc32(comment))
        + PNG[-12:]
    )


def test_side_image_bytes_and_text_bounds_are_independent(tmp_path: pathlib.Path) -> None:
    """An image bigger than the text cap can still be delivered beside clipped text."""
    wide = test_operator_images.png(width=8000)
    too_tall = test_operator_images.png(height=8001)
    big = _sized(2 << 20)
    huge = _sized((2 << 20) + 1)
    reply = {"content": [image(d) for d in (wide, too_tall, big, huge)]}
    with peer_dispatch(tmp_path, reply) as dispatcher:
        result = dispatcher.dispatch(NAME, {}, mcp=harness_env.mcp_offer(dispatcher))
        assert [a.data for a in result.attachments] == [wide, big]
        assert list(mcp_rpc.content_texts(result.to_wire()["content"])) == [
            f"[image/png, {len(wide)} bytes]",
            f"[image/png, {len(too_tall)} bytes is not shown: Image {NAME!r} is 1 by 8,001 pixels."
            " Crop to at most 8,000 pixels per side.]",
            "[image/png, 2097152 bytes]",
            f"[image/png, 2097153 bytes is not shown: Media {NAME!r} exceeds 2 MiB."
            " Crop or convert the image, or extract the document text.]",
        ]
        reply["content"].append({"type": "text", "text": "x" * mcp_rpc.MAX_RESULT_CHARS})
        cut = dispatcher.dispatch(NAME, {}, mcp=harness_env.mcp_offer(dispatcher))
        assert cut.attachments == result.attachments
        (block,) = cut.to_wire()["content"]
        assert len(block["text"].split("\n", 1)[1]) == mcp_rpc.MAX_RESULT_CHARS
        assert "[image/png, 2097152 bytes]" in block["text"]
        assert image(big)["data"] not in block["text"]


@pytest.mark.parametrize("extra", [0, 1])
def test_a_file_and_mcp_share_the_turn_byte_limit(tmp_path: pathlib.Path, extra: int) -> None:
    """A one-byte overrun costs just the last image."""
    (tmp_path / "file.png").write_bytes(_sized(2 << 20))
    part = _sized((2 << 20) - len(PNG) + extra)
    conv = loop_conversation.Conversation()
    with peer_dispatch(tmp_path, {"content": [image(part), TEXT, image(PNG)]}) as dispatcher:
        _turn(dispatcher, conv, "read_file", NAME)
    assert not conv.limit_attachments()
    file, result = conv.to_wire()[-1]["content"]
    assert len(file["content"]) == 2
    assert len(result["content"]) == 3 - extra
    assert result["content"][1]["source"]["data"] == image(part)["data"]
    why = "the limit is 4 MiB of images per turn and request"
    line = f"[image/png, 67 bytes is not shown: {why}]"
    assert result["content"][0]["text"].count(line) == extra


@pytest.mark.parametrize("append_only", [False, True])
def test_turn_and_request_limits_keep_the_right_image(
    tmp_path: pathlib.Path, append_only: bool
) -> None:
    """The fifth image in a turn never ejects the text or becomes an error."""
    conv = loop_conversation.Conversation()
    (tmp_path / "file.png").write_bytes(PNG)
    reply = {"content": [image(PNG), TEXT, image(JPEG, "image/jpeg")]}
    with peer_dispatch(tmp_path, reply) as dispatcher:
        _turn(dispatcher, conv, NAME)
        assert not conv.limit_attachments()
        _turn(dispatcher, conv, "read_file", NAME, NAME)
    last = conv.to_wire()[-1]["content"]
    assert [len(r["content"]) for r in last] == [2, 3, 2]
    why = "the limit is four images per turn and request"
    assert f"[image/jpeg, 28 bytes is not shown: {why}]" in last[-1]["content"][0]["text"]
    refusals = conv.limit_attachments(append_only=append_only)
    assert len(refusals) == 2
    assert all("read_file" not in reason for _, reason in refusals)
    wire = conv.to_wire()
    assert json.dumps(wire).count('"type": "base64"') == 4
    assert "read_file`" not in json.dumps(wire)
    if append_only:
        kept = wire[-1]["content"][1]["content"]
        assert kept[1]["source"]["data"] == image(PNG)["data"]
        assert f"[image/jpeg, 28 bytes is not shown: {why}]" in kept[0]["text"]
        dropped = wire[-1]["content"][2]
    else:
        dropped = wire[1]["content"][0]
    assert list(mcp_rpc.content_texts(json.loads(dropped["content"])["content"])) == [
        f"[image/png, 67 bytes is not shown: {why}]",
        "safe text",
        f"[image/jpeg, 28 bytes is not shown: {why}]",
    ]


def pair() -> dict[str, Any]:
    return {"content": [TEXT, image(PNG), image(JPEG, "image/jpeg")]}


def check_records(records: bytes) -> None:
    for data in (PNG, JPEG):
        assert data not in records and image(data)["data"].encode() not in records


@pytest.mark.parametrize("secret", ["private-token", "png"])
def test_refusal_changes_the_generated_label_not_a_server_quote(
    tmp_path: pathlib.Path, secret: str
) -> None:
    """The same words in a server's text are not delivery claims."""
    conv = loop_conversation.Conversation()
    quote = {"type": "text", "text": "[image/png, 67 bytes]"}
    with peer_dispatch(tmp_path, {"content": [quote, image(PNG)]}, secret=secret) as dispatcher:
        _turn(dispatcher, conv, NAME)
    recovery = provider_call.MediaRecovery(media.InputCapabilities(ROUTE, image="unsupported"))
    assert recovery.replace(conv, None, None)
    text = conv.to_wire()[-1]["content"][0]["content"]
    mime = "image/png" if secret != "png" else "image/<REDACTED>"
    assert list(mcp_rpc.content_texts(json.loads(text)["content"])) == [
        f"[{mime}, 67 bytes]",
        f"[{mime}, 67 bytes is not shown: p/model: image input is unsupported]",
    ]


def test_image_echo_never_becomes_tool_text(tmp_path: pathlib.Path) -> None:
    """Even an exact copy in structured output must not reach saved text."""
    block = image(PNG)
    reply = {
        "content": [block, TEXT],
        "structuredContent": {"url": "data:image/png;base64," + block["data"]},
    }
    with peer_dispatch(tmp_path, reply) as dispatcher:
        result = dispatcher.dispatch(NAME, {}, mcp=harness_env.mcp_offer(dispatcher))
    assert result.attachments[0].data == PNG
    assert block["data"] not in json.dumps(result.to_wire())


def test_request_refusal_keeps_the_text_cap_note(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first image's label in a clipped reply is not the entire text block."""
    monkeypatch.setattr(mcp_rpc, "MAX_RESULT_CHARS", 120)
    conv = loop_conversation.Conversation()
    reply = {"content": [image(PNG), TEXT, {"type": "text", "text": "x" * 200}]}
    with peer_dispatch(tmp_path, reply) as dispatcher:
        _turn(dispatcher, conv, NAME)
    route = kinds.ModelRoute("p", 'quoted"model')
    recovery = provider_call.MediaRecovery(media.InputCapabilities(route, image="unsupported"))
    assert recovery.replace(conv, None, None)
    text = json.loads(conv.to_wire()[-1]["content"][0]["content"])["content"][0]["text"]
    assert text.startswith("[agent6:")
    line = f"[image/png, 67 bytes is not shown: {route.spec}: image input is unsupported]"
    assert f"{line}\nsafe text" in text
    assert text.endswith("x")
