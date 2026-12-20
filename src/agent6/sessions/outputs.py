"""Store session outputs by the SHA-256 of their UTF-8 bytes."""

from __future__ import annotations

import hashlib
import pathlib

from agent6 import paths, portable

DIR_NAME = "outputs"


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
