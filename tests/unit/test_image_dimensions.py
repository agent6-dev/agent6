"""Image headers bound each side independently of the file's byte size."""

from __future__ import annotations

import pathlib
import struct
from unittest import mock

import pytest

from agent6 import media
from agent6.config import model as config_model
from agent6.tools import dispatch, media_files, schema, tool_errors
from tests.unit import test_harness, test_operator_images


def _chunk(tag: bytes, data: bytes) -> bytes:
    return tag + struct.pack("<I", len(data)) + data + bytes(len(data) % 2)


def _image(kind: str, width: int, height: int) -> bytes:
    """Build the headers the inspector reads, without a pixel decoder."""
    if kind == "png":
        return test_operator_images.png(width=width, height=height)
    if kind == "jpeg":
        frame = bytes.fromhex("ffd8ffc0000b08") + struct.pack(">HH", height, width)
        return frame + bytes.fromhex("01011100ffda0008010100003f003fffd9")
    if kind in ("gif", "gif-frame"):
        size = struct.pack("<HH", width, height)
        screen = size if kind == "gif" else struct.pack("<HH", 1, 1)
        frame = size if kind == "gif-frame" else struct.pack("<HH", 1, 1)
        return (
            b"GIF89a"
            + screen
            + bytes(3)
            + b","
            + bytes(4)
            + frame
            + bytes.fromhex("0002024401003b")
        )
    if kind == "vp8":
        # The high two bits of each dimension are scale flags.
        payload = bytes.fromhex("1000009d012a") + struct.pack(
            "<HH", width | 0x4000, height | 0x8000
        )
        chunks = _chunk(b"VP8 ", payload)
    elif kind == "vp8l":
        chunks = _chunk(b"VP8L", b"/" + struct.pack("<I", (width - 1) | ((height - 1) << 14)))
    else:
        canvas = (width - 1).to_bytes(3, "little") + (height - 1).to_bytes(3, "little")
        chunks = _chunk(b"VP8X", bytes(4) + canvas) + _chunk(b"VP8L", b"/" + bytes(4))
    return b"RIFF" + struct.pack("<I", len(chunks) + 4) + b"WEBP" + chunks


@pytest.mark.parametrize("kind", ["png", "jpeg", "gif", "gif-frame", "vp8", "vp8l", "vp8x"])
@pytest.mark.parametrize("wide", [True, False])
def test_each_side_accepts_8000_pixels_but_not_8001(kind: str, wide: bool) -> None:
    """Both canvas and frame sizes count, including WebP's stored size minus one."""
    allowed = _image(kind, 8000, 1) if wide else _image(kind, 1, 8000)
    assert media_files.inspect_media(allowed, "image").data == allowed
    over = _image(kind, 8001, 1) if wide else _image(kind, 1, 8001)
    assert len(over) < media.IMAGE_MAX_BYTES
    with pytest.raises(tool_errors.ToolError, match=r"sample.bin.*Crop.*8,000 pixels"):
        media_files.inspect_media(over, "sample.bin")


def test_a_wide_png_returns_crop_advice_on_the_next_turn(tmp_path: pathlib.Path) -> None:
    """A small file with a long side must not reach the provider as an attachment."""
    (tmp_path / "wide.png").write_bytes(test_operator_images.png(width=8001))
    config = config_model.Config()
    provider = mock.MagicMock()
    provider.call.side_effect = [
        test_harness._tool_resp("read_file", {"path": "wide.png"}),
        test_harness._resp("Done"),
    ]
    wf = test_harness._wf(
        root=tmp_path,
        mode="ask",
        config=config,
        dispatcher=dispatch.ToolDispatcher(root=tmp_path, config=config, mode="ask"),
        provider=provider,
        max_turns=2,
    )
    assert wf.run("Read wide.png").reason == "answered"
    second = provider.call.call_args_list[1].kwargs["messages"]
    results = [b for message in second for b in message["content"] if b["type"] == "tool_result"]
    assert len(results) == 1
    content = results[0]["content"]
    assert isinstance(content, str) and "wide.png" in content and "Crop" in content
    assert "8,000 pixels per side" in content
    assert "8,000 pixels per side" in schema.ReadFileInput.TOOL_DESCRIPTION
