# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""An operator message may carry images: the record, the store, and the file bridge."""

from __future__ import annotations

import pathlib
import stat
import struct
import zlib

import pytest

from agent6 import kinds, operator_input
from agent6.sessions import attachments, ipc_steer
from agent6.ui import operator_images


def png(shade: int = 0, *, width: int = 1, height: int = 1) -> bytes:
    """Return a solid greyscale PNG; each shade is a different file."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    pixels = zlib.compress((b"\0" + bytes([shade]) * width) * height)
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")
    )


def test_an_operator_image_over_the_dimension_limit_names_the_limit(tmp_path: pathlib.Path) -> None:
    """A wide PNG is still a valid PNG below the byte cap."""
    path = tmp_path / "wide.png"
    path.write_bytes(png(width=8001))
    with pytest.raises(operator_images.ImageRefusedError, match=r"wide.png.*Crop.*8,000 pixels"):
        operator_images.read([path])


def stored(session_dir: pathlib.Path, shade: int = 0) -> operator_input.ImageRef:
    """Store one image in the session and return its reference."""
    return attachments.store(session_dir, kinds.MediaAttachment(png(shade), "image/png", ""))


def test_an_image_is_stored_by_digest_owner_only_and_reads_back(tmp_path: pathlib.Path) -> None:
    data = png()
    ref = stored(tmp_path)

    blob = tmp_path / "attachments" / ref.sha256
    assert blob.read_bytes() == data
    assert stat.S_IMODE(blob.stat().st_mode) == 0o600
    assert (ref.media_type, ref.byte_size) == ("image/png", len(data))
    assert [p.name for p in (tmp_path / "attachments").iterdir()] == [ref.sha256]  # no temp left
    assert attachments.load(tmp_path, ref).data == data


def test_a_missing_or_changed_image_is_refused_in_words(tmp_path: pathlib.Path) -> None:
    """A reload trusted whatever the file held: the digest names the bytes the operator sent."""
    ref = stored(tmp_path)
    blob = tmp_path / "attachments" / ref.sha256

    blob.write_bytes(png(9))
    with pytest.raises(attachments.AttachmentError, match="changed after it was stored"):
        attachments.load(tmp_path, ref)
    blob.unlink()
    with pytest.raises(attachments.AttachmentError, match="missing from the session"):
        attachments.load(tmp_path, ref)


def test_copy_takes_only_the_referenced_images(tmp_path: pathlib.Path) -> None:
    source, target = tmp_path / "a", tmp_path / "b"
    kept, _left = stored(source, 1), stored(source, 2)

    attachments.copy(source, target, [kept])

    assert [p.name for p in (target / "attachments").iterdir()] == [kept.sha256]
    assert attachments.load(target, kept).data == png(1)


def test_a_reference_refuses_what_is_not_an_image_digest() -> None:
    with pytest.raises(ValueError, match="media_type"):
        operator_input.ImageRef(media_type="application/pdf", byte_size=1, sha256="0" * 64)  # pyrefly: ignore[bad-argument-type]
    with pytest.raises(ValueError, match="sha256"):
        operator_input.ImageRef(media_type="image/png", byte_size=1, sha256="../x")


def test_a_message_reads_as_its_words_with_a_label_where_each_image_was(
    tmp_path: pathlib.Path,
) -> None:
    first, second = stored(tmp_path, 1), stored(tmp_path, 2)
    message = operator_input.OperatorInput(parts=("compare", first, "with", second))

    assert message.images == (first, second)
    assert message.text == (
        f"compare\n\n[image image/png, 1 KiB, sha256 {first.sha256[:12]}]\n\nwith\n\n"
        f"[image image/png, 1 KiB, sha256 {second.sha256[:12]}]"
    )
    assert operator_input.OperatorInput(parts=(first,)).text == f"[{first.label()}]"


def test_a_steer_with_images_waits_in_the_inbox_and_is_promoted_with_them(
    tmp_path: pathlib.Path,
) -> None:
    """The slot holds text alone, so only the promoting worker pairs it with its images."""
    ref = stored(tmp_path)

    assert ipc_steer.submit_steer(tmp_path, "what is this?", images=(ref,))
    assert not ipc_steer.steer_request_pending(tmp_path)
    assert ipc_steer.queued_steers(tmp_path) == (
        ipc_steer.QueuedSteer(text="what is this?", images=(ref,)),
    )

    assert ipc_steer.promote_queued_steer(tmp_path)
    assert ipc_steer.steer_request_pending(tmp_path)
    assert ipc_steer.take_steer_answer(tmp_path) == "what is this?"
    assert ipc_steer.take_steer_images(tmp_path) == (ref,)
    assert ipc_steer.take_steer_images(tmp_path) == ()  # consumed with their steer


def test_an_abandoned_or_displaced_steer_keeps_no_image_for_the_next_one(
    tmp_path: pathlib.Path,
) -> None:
    """Images left beside the slot would attach to whichever steer came next."""
    ref = stored(tmp_path)
    ipc_steer.submit_steer(tmp_path, "look", images=(ref,))
    ipc_steer.promote_queued_steer(tmp_path)

    # An urgent steer takes the slot; the displaced one returns to the inbox with its image.
    assert ipc_steer.submit_steer(tmp_path, "stop that", now=True)
    assert ipc_steer.take_steer_answer(tmp_path) == "stop that"
    assert ipc_steer.take_steer_images(tmp_path) == ()
    assert ipc_steer.queued_steers(tmp_path) == (ipc_steer.QueuedSteer(text="look", images=(ref,)),)

    ipc_steer.clear_steer_request(tmp_path)
    ipc_steer.promote_queued_steer(tmp_path)
    ipc_steer.clear_steer_answer(tmp_path)  # an abandoned prompt drops the steer and its images
    assert ipc_steer.take_steer_images(tmp_path) == ()


def test_a_launch_record_gives_its_images_only_to_the_message_it_was_written_for(
    tmp_path: pathlib.Path,
) -> None:
    """A record left by a launch that never started must not attach to a later task."""
    ref = stored(tmp_path)
    message = operator_input.OperatorInput(parts=("fix the layout", ref))

    ipc_steer.write_launch_input(tmp_path, message)
    assert ipc_steer.take_launch_input(tmp_path, message.text).images == (ref,)
    assert ipc_steer.take_launch_input(tmp_path, message.text).images == ()  # consumed

    ipc_steer.write_launch_input(tmp_path, message)
    assert ipc_steer.take_launch_input(tmp_path, "another task").images == ()
    assert not (tmp_path / ipc_steer.LAUNCH_INPUT_FILE).exists()


def test_read_takes_an_image_the_operator_names_by_path(tmp_path: pathlib.Path) -> None:
    """The bytes decide the type: `--image` reads a file with no extension."""
    shot = tmp_path / "shot"
    shot.write_bytes(png())

    (image,) = operator_images.read([shot])

    assert (image.media_type, image.data) == ("image/png", png())


@pytest.mark.parametrize(
    ("content", "refusal"),
    [
        (b"plain words\n", "is not a static PNG, JPEG, GIF or WebP image of at most 2MiB"),
        (b"%PDF-1.7\n", "is a PDF"),
        (png() + bytes(2 * 1024 * 1024), "is over the 2MiB limit"),
        (None, "cannot read"),
    ],
    ids=["text", "pdf", "oversized", "missing"],
)
def test_read_refuses_a_file_a_message_cannot_carry(
    tmp_path: pathlib.Path, content: bytes | None, refusal: str
) -> None:
    """The refusal names the operator's path, so a five-file command says which one."""
    path = tmp_path / "picked.png"
    if content is not None:
        path.write_bytes(content)

    with pytest.raises(operator_images.ImageRefusedError, match=refusal) as refused:
        operator_images.read([path])

    assert str(path) in str(refused.value)


def test_read_refuses_a_fifth_image(tmp_path: pathlib.Path) -> None:
    shot = tmp_path / "shot.png"
    shot.write_bytes(png())

    with pytest.raises(operator_images.ImageRefusedError, match="at most four images"):
        operator_images.read([shot] * 5)
