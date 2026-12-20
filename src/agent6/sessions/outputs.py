"""Store session outputs by the SHA-256 of their UTF-8 bytes."""

from __future__ import annotations

import hashlib
import pathlib
from collections.abc import Iterable
from typing import Literal

import pydantic

from agent6 import path_safety, paths, portable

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


def copy(source_dir: pathlib.Path, target_dir: pathlib.Path, refs: Iterable[OutputRef]) -> None:
    """Copy the saved outputs a checkpoint names, skipping missing or changed sources.

    Args:
        source_dir: The session that holds the outputs.
        target_dir: The fork's session directory.
        refs: The references in the checkpoint.

    Raises:
        OSError: A file cannot be written.
    """
    for digest in dict.fromkeys(ref.sha256 for ref in refs):
        try:
            path = path_safety.contain(source_dir, pathlib.Path(DIR_NAME) / f"{digest}.txt")
            data = path_safety.read_bytes_contained(path)
            if hashlib.sha256(data).hexdigest() != digest:
                continue
            text = data.decode("utf-8")
        except (OSError, path_safety.ContainmentError, UnicodeDecodeError):
            continue
        store(target_dir, text)
