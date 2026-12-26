# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""List sessions from the read model without starting the run engine."""

from __future__ import annotations

import json
import pathlib
import shutil
import sys

from agent6 import kinds
from agent6 import paths as agent6_paths
from agent6.app import reporter as app_reporter
from agent6.sessions import layout as sessions_layout
from agent6.ui.cli import common, sessions_children
from agent6.viewmodel import format, merges
from agent6.viewmodel import listing as viewmodel_listing


def cmd_list(*, as_json: bool = False, children: bool = False) -> int:
    """List this repo's sessions, newest activity first.

    Columns: updated, status (the mode folded in when the word does not imply it, the
    failure reason, the unmerged mark), usage, id, task. A group's children nest under
    its row: folded into a count, or listed indented with `children`; the JSON row always
    nests them. Every bucket, unlike the TUI and web hubs, which give `machine create`
    drafts their own card.

    Args:
        as_json: Print the rows as JSON.
        children: List each group's children.

    Returns:
        The exit code, 0.
    """
    cwd = pathlib.Path.cwd()
    state = agent6_paths.state_dir(cwd)
    listing, winners = viewmodel_listing.rows_for(
        cwd,
        viewmodel_listing.session_dirs(state, sessions_layout.SESSION_BUCKETS),
        warn=app_reporter.STDIO_REPORTER.warn,
    )
    if not listing:
        print(
            "[]" if as_json else common.nothing_yet()
        )  # the empty listing is output, not an error
        return 0
    tips = merges.read_branch_tips(cwd)
    rosters: dict[str, tuple[sessions_children.ChildRow, ...]] = {}
    for row in listing:
        sid = row.summary.session_id
        kind = kinds.SESSION_KINDS.get(row.summary.mode)
        parent = sessions_layout.bucket_dir(state, kind.bucket if kind else "runs") / sid
        rosters[sid] = sessions_children.read_children(parent, tips=tips, listed=row)
    if as_json:
        payload = [
            {
                **viewmodel_listing.row_json(row, winners=winners),
                "children": [child.as_dict() for child in rosters[row.summary.session_id]],
            }
            for row in listing
        ]
        print(json.dumps(payload, indent=2))
        return 0
    # 0 off a terminal, where a line has any length.
    columns = shutil.get_terminal_size().columns if sys.stdout.isatty() else 0
    rows = [
        _cells(
            row,
            short=0 < columns < 100,  # as the TUI hub narrows
            winner=row.summary.session_id in winners,
            folded=0 if children else len(rosters[row.summary.session_id]),
        )
        for row in listing
    ]
    widths = {
        name: max(least, *(len(cells[name]) for cells in rows))
        for name, least in (("updated", 7), ("status", 6), ("usage", 8), ("id", 2))
    }
    # The task column takes what a terminal has left; piped output cuts the task alone, at 60.
    task_w = 60
    if columns:
        room = columns - 2 * len(widths)
        id_cols = max(len(row.summary.session_id) for row in listing)
        widths = format.fit_session_columns(widths, id_cols, room)
        left = room - sum(widths.values())
        task_w = left if left >= 12 else format.TASK_COLS  # beside a long id the line wraps
    print("  ".join([*(name.ljust(width) for name, width in widths.items()), "task"]))
    for row, cells in zip(listing, rows, strict=True):
        s = row.summary
        shown = {name: format.clip_cell(cells[name], w).ljust(w) for name, w in widths.items()}
        shown["status"], _ = common.styled_status(
            s.status, s.detail, color=bool(columns), label=shown["status"]
        )
        first, *rest = s.task_label.line(max_chars=task_w).splitlines() or [""]
        print("  ".join([*shown.values(), first]))
        for continuation in rest:
            print(" " * (sum(widths.values()) + 2 * len(widths)) + continuation)
        if children:
            for child in rosters[row.summary.session_id]:
                print("\n".join(child.lines(depth=1)))
    return 0


def _cells(
    row: viewmodel_listing.ListingRow, *, short: bool, winner: bool, folded: int
) -> dict[str, str]:
    """Return a row's cells before the task.

    Args:
        row: The row.
        short: Shorten the time for a narrow terminal.
        winner: The session won its group's comparison.
        folded: The children the row counts instead of listing them.

    Returns:
        Each cell whole, by its column's heading.
    """
    s = row.summary
    label, note = s.merge.status_label(s.mode, s.status, s.detail), s.merge_note()
    id_cell = s.id_cell(winner=winner, column=True)
    return {
        "updated": format.format_when(row.group_last_activity, short=short),
        "status": f"{label} · {note}" if note else label,
        "usage": s.usage_cell,
        "id": f"{id_cell} ({format.child_count(folded)})" if folded else id_cell,
    }
