# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta

"""A queued task reads as the operator's on every surface.

It arrives without the model having read anything, so the transcript says it
arrived, the task tree says whose it is, and a run that ends over one names it
as theirs rather than as work the model chose to leave.
"""

from __future__ import annotations

import datetime
from typing import Any

from agent6 import task_text
from agent6.graph import models
from agent6.harness import advice
from agent6.viewmodel import log_line, transcript
from agent6.viewmodel.session import state

_NOW = datetime.datetime(2026, 9, 16, tzinfo=datetime.UTC)


def _node(**kw: Any) -> models.TaskNode:
    base: dict[str, Any] = {
        "id": "01M2M10ABAH7YRMW5YXKY4MDEX",
        "parent_id": "01M2M10AB8RER75QYT5QYHQ2JK",
        "title": "add a --json flag",
        "created_by": "worker",
        "created_at": _NOW,
        "updated_at": _NOW,
    }
    return models.TaskNode(**(base | kw))


def test_the_tree_view_carries_who_added_a_task() -> None:
    """The graph.update snapshot carries `created_by`, telling queued work from the model's own."""
    nodes: dict[str, Any] = {
        "root": {"title": "run", "parent_id": None, "children": ["a", "b"], "created_by": "user"},
        "a": {"title": "model's", "parent_id": "root", "children": [], "created_by": "worker"},
        "b": {"title": "yours", "parent_id": "root", "children": [], "created_by": "user"},
    }

    views = {v.title: v for v in state.task_tree_views(nodes, cursor=None)}

    assert views["yours"].created_by == "user"
    assert views["model's"].created_by == "worker"


def test_an_old_run_dir_reads_as_the_models() -> None:
    """A snapshot written before the field existed simply lacks it."""
    nodes: dict[str, Any] = {"a": {"title": "old", "parent_id": None, "children": []}}

    assert state.task_tree_views(nodes, cursor=None)[0].created_by == ""


def test_the_transcript_says_a_task_arrived() -> None:
    items = transcript.fold_transcript(
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "task.queued", "task_id": "01M2", "title": "add a --json flag"},
        ]
    )

    assert any("task queued: add a --json flag" in (i.body or "") for i in items)


def test_the_log_line_names_the_task() -> None:
    line = log_line.format_log_line({"type": "task.queued", "title": "add a --json flag"})

    assert "add a --json flag" in line


def test_an_end_over_an_operator_task_names_it_as_theirs() -> None:
    nodes = {
        "yours": _node(created_by="user", title="add a --json flag"),
        "mine": _node(created_by="worker", title="refactor the parser"),
    }

    summary = advice.with_open_tasks("stopped", advice.open_subtasks(nodes))

    assert "add a --json flag (queued by the operator)" in summary
    assert "refactor the parser" in summary
    assert "refactor the parser (queued by the operator)" not in summary


def test_an_end_over_a_long_task_cuts_its_title_at_a_word_and_marks_the_cut() -> None:
    """The end line cut a task title mid-word with no mark, as in `… tests/t)`."""
    title = "add a flag " + "and cover it in tests/test_cli.py " * 4
    nodes = {"long": _node(created_by="worker", title=title)}

    summary = advice.with_open_tasks("stopped", advice.open_subtasks(nodes))

    kept = "add a flag " + "and cover it in tests/test_cli.py " * 3 + "and…"
    assert f"1 open task: {kept}" in summary
    assert task_text.clip_title("one " + "x" * 10, 8) == "one…"
    assert task_text.clip_title("x" * 10, 8) == "x" * 7 + "…"
    assert task_text.clip_title("one two", 8) == "one two"


def test_a_note_of_several_lines_stays_under_its_task() -> None:
    """The later lines of a task's note printed at the left margin, the commit after the last.

    They take the rationale's indent. The commit goes before a note that runs on, and after a
    note of one line.
    """
    from agent6.ui.cli import task_tree

    task: dict[str, Any] = {
        "title": "fix the parser",
        "parent_id": "0001",
        "children": [],
        "status": "passed",
        "commit_sha": "3f2a91c" + "0" * 33,
        "notes": "done in parser.py\nchecked with the new tests\n",
        "rationale": "It drops commas.\nThe CLI reads them.",
    }
    root = {"title": "the run", "parent_id": None, "children": ["0002"], "status": "pending"}
    nodes: dict[str, Any] = {"0001": root, "0002": task}
    assert task_tree.task_tree_lines(nodes, show_rationale=True)[1:] == [
        "  2    ✓ fix the parser  (3f2a91c)  (done in parser.py",
        "           checked with the new tests)",
        "           It drops commas.",
        "           The CLI reads them.",
    ]
    task["notes"] = "done in parser.py"
    one = "  2    ✓ fix the parser  (done in parser.py)  (3f2a91c)"
    assert task_tree.task_tree_lines(nodes)[1:] == [one]


def test_every_surface_reads_one_owner_note() -> None:
    """One owner note on the view marks queued and standing tasks, with the id leading every line.

    The TUI and web decided "queued by the operator" for themselves and the CLI tree marked nothing.
    """
    from agent6.ui.cli import task_tree

    nodes: dict[str, Any] = {
        "0001": {
            "title": "the run",
            "parent_id": None,
            "children": ["0002", "0003", "0004"],
            "status": "in_progress",
            "created_by": "user",
        },
        "0002": {
            "title": "the model's own",
            "parent_id": "0001",
            "children": [],
            "status": "pending",
            "created_by": "worker",
        },
        "0003": {
            "title": "queued",
            "parent_id": "0001",
            "children": [],
            "status": "pending",
            "created_by": "user",
        },
        "0004": {
            "title": "keep the suite green",
            "parent_id": "0001",
            "children": [],
            "status": "pending",
            "created_by": "steering",
            "standing": True,
        },
    }
    nodes["0002"].update(awaiting_mark=True, notes="child finished with no changes to merge")
    views = state.task_tree_views(nodes, "0002")
    assert [(v.short_id, v.note) for v in views] == [
        ("1", ""),
        ("2", "awaiting parent mark; child finished with no changes to merge"),
        ("3", "queued by the operator"),
        ("4", "standing goal"),
    ]
    assert models.owner_note(created_by="user", parent_id=None, standing=False) == ""
    lines = task_tree.task_tree_lines(nodes, "0002")
    assert "awaiting parent mark; child finished with no changes to merge" in lines[1]
    assert lines[2].startswith("  3    ") and lines[2].endswith("queued  (queued by the operator)")
    assert lines[3].endswith("keep the suite green  (standing goal)")
