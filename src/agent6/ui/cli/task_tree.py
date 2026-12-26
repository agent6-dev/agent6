# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Render a task DAG as an indented text tree.

Shared by `sessions graph`, `sessions show` and the live CLI stream's plan block,
so the plan reads the same everywhere, including a headless run.
"""

from __future__ import annotations

from typing import Any

from agent6 import json_shape
from agent6.viewmodel.session import state as session_state


def task_tree_lines(
    nodes: dict[str, Any], cursor: str | None = None, *, show_rationale: bool = False
) -> list[str]:
    """Render the nodes in DFS order, left to right.

    The walk is the read model's, so a node its parent's `children` list does not
    name is still shown, and the focus task wears the in-progress glyph.

    Args:
        nodes: Raw node dicts, a `graph.update` event's or a persisted graph's dump.
        cursor: The focus task's id.
        show_rationale: Indent a distinct rationale below its task in `sessions graph`.

    Returns:
        `<id> <indent><glyph> <title>` per node, plus the note and the commit's short sha; the
        note's later lines follow, indented as the rationale is.
    """
    out: list[str] = []
    for view in session_state.task_tree_views(nodes, cursor):
        node = nodes.get(view.id)
        sha = node.get("commit_sha") if json_shape.is_object(node) else None
        commit = f"  ({sha[:7]})" if isinstance(sha, str) and sha else ""
        note, *below = f"  ({view.note.rstrip()})".splitlines() if view.note else [""]
        # After the first line of a note that runs on, the sha would read as part of the note.
        marks = f"{commit}{note}" if below else f"{note}{commit}"
        # The id leads the line: it is what `/retire` takes.
        prefix = f"{view.short_id:>3}  {'  ' * view.depth}{view.glyph} "
        out.append(f"{prefix}{view.title}{marks}")
        if show_rationale and view.rationale and view.rationale != view.title:
            below.extend(view.rationale.splitlines())
        indent = " " * (len(prefix) + 2)
        out.extend(indent + line for line in below)
    return out
