# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Read the turns a fork took over from its source, for each view of its conversation.

A fork copies its source's state and not its journal, so the turns before the fork are read
from the journals up its lineage.
"""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Any

from agent6.sessions import layout, manifest
from agent6.viewmodel import tail


@dataclasses.dataclass(frozen=True, slots=True)
class SourceRows:
    """The journal rows a fork's conversation holds of one source.

    Attributes:
        session_dir: The source's directory, whose objects the rows reference.
        rows: The events, in file order.
    """

    session_dir: pathlib.Path
    rows: tuple[dict[str, Any], ...]


def source_rows(session_dir: pathlib.Path) -> tuple[SourceRows, ...]:
    """Return what a fork's conversation holds of its sources, oldest source first.

    Each journal is read up to the size its fork recorded: a source can go on after the fork.

    Args:
        session_dir: The session's directory.

    Returns:
        One entry per source; none for a session that is no fork. The walk ends at a manifest
        that does not read, an unknown size, a source that is gone or a session seen before.
    """
    found: list[SourceRows] = []
    seen = {session_dir}
    while True:
        try:
            fork = manifest.read_manifest(session_dir)
        except manifest.ManifestError:
            break
        if not fork.forked_from_session_id or fork.forked_from_journal_size is None:
            break
        session_dir = session_dir.parent / fork.forked_from_session_id
        if session_dir in seen or not session_dir.is_dir():
            break
        seen.add(session_dir)
        rows = tail.rows_before(session_dir / layout.LOGS_NAME, fork.forked_from_journal_size)
        found.append(SourceRows(session_dir, rows))
    return tuple(reversed(found))
