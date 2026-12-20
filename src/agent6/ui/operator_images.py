# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Take the images an operator sends with a message.

The web and ACP hand over base64 text and the media type the client declared: their bytes
come from the request alone, and nothing they send is opened as a path or fetched as a URL.
`--image` on `agent6 run`, `plan` and `ask` names the operator's own files.
"""

from __future__ import annotations

import base64
import pathlib
from collections.abc import Sequence

from agent6 import kinds, media, operator_input
from agent6.sessions import attachments
from agent6.tools import media_files, tool_errors

# The base64 length of the largest image, checked before any decoding.
_ENCODED_MAX = 4 * ((media.IMAGE_MAX_BYTES + 2) // 3)
# The base64 length of a message's images together, which bounds a request body.
ENCODED_TOTAL_MAX = 4 * ((media.IMAGE_TOTAL_BYTES + 2) // 3)

# A declared media type and the base64 payload, as a client sent them.
EncodedImage = tuple[str, str]


class ImageRefusedError(Exception):
    """An image cannot go with the message; the text says which one and why."""


def decode(encoded: Sequence[EncodedImage]) -> tuple[kinds.MediaAttachment, ...]:
    """Decode and check the images of one operator message, under `read_file`'s limits.

    Args:
        encoded: The images in the order given.

    Returns:
        Static PNG, JPEG, GIF or WebP images within the size and count limits.

    Raises:
        ImageRefusedError: An image is too large, malformed, animated, not an image, or its
            container is not the declared type; or the message carries too many.
    """
    if len(encoded) > media.IMAGE_MAX_COUNT:
        raise ImageRefusedError("a message carries at most four images")
    images: list[kinds.MediaAttachment] = []
    for number, (declared, data) in enumerate(encoded, start=1):
        name = f"image {number}"
        if len(data) > _ENCODED_MAX:
            raise ImageRefusedError(f"{name} is over the 2MiB limit")
        try:
            raw = base64.b64decode(data, validate=True)
        except ValueError:
            raise ImageRefusedError(f"{name} is not valid base64") from None
        image = _inspect(raw, name)
        if image.media_type != declared:
            raise ImageRefusedError(f"{name} was sent as {declared!r} but is {image.media_type}")
        images.append(image)
    return _check_total(images)


def read(image_paths: Sequence[pathlib.Path]) -> tuple[kinds.MediaAttachment, ...]:
    """Read and check the images an operator names by path, under the limits `decode` sets.

    Args:
        image_paths: The files, in the order given.

    Returns:
        The images, each typed by its bytes.

    Raises:
        ImageRefusedError: A file cannot be read, or `decode` would refuse its bytes; the
            text names the path.
    """
    if len(image_paths) > media.IMAGE_MAX_COUNT:
        raise ImageRefusedError("a message carries at most four images")
    images: list[kinds.MediaAttachment] = []
    for path in image_paths:
        try:
            with path.open("rb") as file:
                raw = file.read(media.IMAGE_MAX_BYTES + 1)
        except OSError as exc:
            raise ImageRefusedError(f"cannot read {path}: {exc.strerror or exc}") from None
        images.append(_inspect(raw, str(path)))
    return _check_total(images)


def _inspect(raw: bytes, name: str) -> kinds.MediaAttachment:
    """Return the image the bytes hold, as `read_file` recognizes it.

    Args:
        raw: The bytes.
        name: Names the image in a refusal.

    Returns:
        The image.

    Raises:
        ImageRefusedError: The image exceeds a size limit or the bytes hold no static image.
    """
    if len(raw) > media.IMAGE_MAX_BYTES:
        raise ImageRefusedError(f"{name} is over the 2MiB limit")
    try:
        image = media_files.inspect_media(raw, name)
    except media_files.ImageDimensionError as exc:
        raise ImageRefusedError(str(exc)) from None
    except tool_errors.ToolError:
        raise ImageRefusedError(
            f"{name} is not a static PNG, JPEG, GIF or WebP image of at most 2MiB"
        ) from None
    if image.modality != "image":
        raise ImageRefusedError(
            f"{name} is a PDF; name its path in the workspace and the model reads it"
        )
    return image


def _check_total(images: list[kinds.MediaAttachment]) -> tuple[kinds.MediaAttachment, ...]:
    """Return the images of one message.

    Args:
        images: The images, each already checked.

    Returns:
        The images.

    Raises:
        ImageRefusedError: Together they are over 4 MiB.
    """
    if sum(image.byte_size for image in images) > media.IMAGE_TOTAL_BYTES:
        raise ImageRefusedError("the images of a message total at most 4MiB")
    return tuple(images)


def accept(
    session_dir: pathlib.Path, text: str, encoded: Sequence[EncodedImage]
) -> operator_input.OperatorInput:
    """Check and store a message's images, and return the message that names them.

    Args:
        session_dir: The session the message goes to; a new session's reserved directory.
        text: The operator's words; "" for a message of images alone.
        encoded: The images, after the words.

    Returns:
        The message: the words, then a reference per stored image.

    Raises:
        ImageRefusedError: An image is refused; nothing was stored.
        OSError: An image cannot be written.
    """
    return attach(session_dir, text, decode(encoded))


def attach(
    session_dir: pathlib.Path, text: str, images: Sequence[kinds.MediaAttachment]
) -> operator_input.OperatorInput:
    """Store checked images and return the message that names them.

    Args:
        session_dir: The session the message goes to; a new session's reserved directory.
        text: The operator's words; "" for a message of images alone.
        images: The images `decode` or `read` returned, after the words.

    Returns:
        The message: the words, then a reference per stored image.

    Raises:
        OSError: An image cannot be written.
    """
    refs = tuple(attachments.store(session_dir, image) for image in images)
    return operator_input.OperatorInput(parts=(*((text,) if text else ()), *refs))
