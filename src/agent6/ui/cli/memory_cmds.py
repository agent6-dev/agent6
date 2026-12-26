# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 memory add/list/show/remove` commands.

Store refusals (a bad name, an unreadable store) raise `MemoryStoreError`, an
`OperatorError` the cli_main boundary presents; no per-command arms.
"""

from __future__ import annotations

import json
import pathlib

from agent6 import paths
from agent6.context import memory
from agent6.ui.cli import steer_tty


def _cmd_memory_add(name: str, body: str) -> int:
    """Write a memory and print its path.

    Args:
        name: The new memory.
        body: The memory's text.

    Returns:
        The exit code, 0.
    """
    path = memory.add(paths.state_dir(pathlib.Path.cwd()), name, body)
    print(f"wrote {path}")
    return 0


def _cmd_memory_list(*, as_json: bool = False) -> int:
    """Print the rendered index, each entry's use record, then the store files that are not facts.

    A run's prompt gets the index clipped; this prints all of it.

    Args:
        as_json: Print fact records as a JSON array.

    Returns:
        The exit code, 0.
    """
    state = paths.state_dir(pathlib.Path.cwd())
    entries = memory.index_entries(state)
    use = memory.read_use(state)
    if as_json:
        records = [
            _json_record(name, first, use.get(name, memory.MemoryUse())) for name, first in entries
        ]
        print(json.dumps(records))
        return 0
    if not entries:
        print("no memories yet.")
    for name, first in entries:
        print(f"- {name}: {first}")
        print(f"    {format_use(use.get(name, memory.MemoryUse()))}")
    if ignored := memory.ignored_names(state):
        print(f"ignored (not a fact file): {', '.join(ignored)}")
    return 0


def _json_record(name: str, first: str, use: memory.MemoryUse) -> dict[str, str | int | None]:
    """Return the fact fields shared by list and show.

    Attributes:
        name: The fact's name.
        first_line: The fact's first line that is not blank, without its heading marks;
            `(empty)` without one.
        written_by: The id of the session whose write created the fact, `operator` for
            `agent6 memory add`, or null when unrecorded.
        written_at: When that write was recorded, in UTC to the minute, or null when unrecorded.
        edited_by: The id of the session that last wrote the fact after its creation, or null
            without such a write on record.
        edited_at: When that write was recorded, in UTC to the minute, or null without one.
        reads: How many times sessions read the fact.
        last_read_by: The id of the session that last read the fact, or null when unread.

    Args:
        name: The fact's name.
        first: Its first line, as the index shows it.
        use: Its use record.

    Returns:
        The JSON-ready record.
    """
    created, edited = use.created, use.updated
    if edited == created:
        edited = None
    return {
        "name": name,
        "first_line": first,
        "written_by": created.session if created else None,
        "written_at": created.at if created else None,
        "edited_by": edited.session if edited else None,
        "edited_at": edited.at if edited else None,
        "reads": use.reads,
        "last_read_by": use.last_read.session if use.last_read else None,
    }


def format_use(use: memory.MemoryUse) -> str:
    """Return a memory's use record as one line.

    Args:
        use: The memory's record.

    Returns:
        The parts the record holds, joined by commas: `written <date> by <session>`,
        `edited <date> by <session>`, and `read once|N times, last <date> by <session>`
        or `never read`.
    """
    parts: list[str] = []
    created, updated = use.created, use.updated
    if created is not None:
        parts.append(f"written {_when_by(created)}")
    if updated is not None and updated != created:
        parts.append(f"edited {_when_by(updated)}")
    if use.reads:
        times = "once" if use.reads == 1 else f"{use.reads} times"
        last = "" if use.last_read is None else f", last {_when_by(use.last_read)}"
        parts.append(f"read {times}{last}")
    else:
        parts.append("never read")
    return ", ".join(parts)


def _when_by(touch: memory.Touch) -> str:
    """Return a touch as `<date> by <session>`."""
    return f"{touch.at[:10]} by {touch.session}"


def _cmd_memory_show(name: str, *, as_json: bool = False) -> int:
    """Print a memory's body.

    Args:
        name: The memory.
        as_json: Print the fact record as a JSON object.

    Returns:
        The exit code, 0.
    """
    state = paths.state_dir(pathlib.Path.cwd())
    text = memory.show(state, name)
    if as_json:
        first = next((line.strip() for line in text.splitlines() if line.strip()), "(empty)")
        use = memory.read_use(state).get(name, memory.MemoryUse())
        print(json.dumps(_json_record(name, first.lstrip("#").lstrip(" "), use)))
    else:
        print(text, end="")
    return 0


def _cmd_memory_remove(name: str, *, yes: bool = False) -> int:
    """Delete a memory file, asking first on a terminal.

    Args:
        name: The memory.
        yes: Delete without asking.

    Returns:
        The exit code, 0; a declined question deletes nothing.
    """
    state = paths.state_dir(pathlib.Path.cwd())
    if not yes:
        try:
            first = memory.show(state, name).strip().splitlines()[:1]
        except memory.MemoryStoreError:
            # `remove` reports the missing file.
            first = None
        if first is not None and not steer_tty.delete_confirmed(
            f"memory remove will delete {name}\n  {first[0][:100] if first else '(an empty file)'}",
            "Delete it?",
        ):
            return 0
    memory.remove(state, name)
    print(f"removed {name}")
    return 0
