"""Store session outputs by the SHA-256 of their UTF-8 bytes."""

from __future__ import annotations

import hashlib
import pathlib
from typing import Literal

import pydantic

from agent6 import paths, portable

DIR_NAME = "outputs"
Part = Literal["result", "stdout", "stderr"]


class OutputRef(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Name the text behind a tool result by its digest and its model-visible path."""

    sha256: str = pydantic.Field(pattern=r"^[0-9a-f]{64}$")
    path: str
    part: Part
    unit: Literal["bytes", "characters"]
    total: int = pydantic.Field(ge=0)
    complete: bool


def store(session_dir: pathlib.Path, text: str) -> str:
    """Save text once per session.

    Args:
        session_dir: The session directory.
        text: The text to save.

    Returns:
        The lowercase SHA-256 hex digest.

    Raises:
        OSError: The file cannot be written.
    """
    data = text.encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    path = session_dir / DIR_NAME / f"{digest}.txt"
    if not path.is_file(follow_symlinks=False):
        paths.mkdir_for_real_user(path.parent)
        portable.atomic_write(path, data, mode=0o600)
    return digest
