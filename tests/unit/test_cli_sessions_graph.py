# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for `agent6 sessions graph` DFS tree rendering."""

from __future__ import annotations

import datetime
import json
import os
import pathlib
from typing import Any

import pytest

from agent6 import paths
from agent6.graph import models, storage
from agent6.sessions import child_dispatch, process
from agent6.sessions import layout as sessions_layout
from agent6.ui.cli import entry


def _node(
    nid: str,
    *,
    parent: str | None,
    title: str,
    rationale: str = "",
    children: tuple[str, ...] = (),
    status: str = "pending",
    commit_sha: str = "",
) -> models.TaskNode:
    now = datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC)
    return models.TaskNode.model_validate(
        {
            "id": nid,
            "parent_id": parent,
            "title": title,
            "rationale": rationale,
            "acceptance": "",
            "relevant_paths": (),
            "depends_on": (),
            "children": children,
            "status": status,
            "created_at": now,
            "updated_at": now,
            "created_by": "planner",
            "commit_sha": commit_sha,
        }
    )


def _seed_tree(tmp_path: pathlib.Path, session_id: str) -> None:
    """Build a small tree: root step1 (passed, commit aaaaaaa...) sub1a sub1b step2 (failed)."""
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id=session_id
    )
    layout.ensure()
    (layout.session_dir / "logs.jsonl").write_text("{}\n", encoding="utf-8")
    root_id, s1_id, s1a_id, s1b_id, s2_id = "0001", "0002", "0003", "0004", "0005"
    root = _node(root_id, parent=None, title="root task", children=(s1_id, s2_id))
    s1 = _node(
        s1_id,
        parent=root_id,
        title="step 1",
        rationale="First line\nSecond line",
        children=(s1a_id, s1b_id),
        status="passed",
        commit_sha="abcdef1234567890",
    )
    s2 = _node(s2_id, parent=root_id, title="step 2", status="failed")
    s1a = _node(s1a_id, parent=s1_id, title="sub 1a", rationale="sub 1a")
    s1b = _node(s1b_id, parent=s1_id, title="sub 1b", rationale="Keep \x1b[31mthis\x1b[0m")
    nodes = {n.id: n for n in (root, s1, s2, s1a, s1b)}
    for n in nodes.values():
        storage.write_node(layout, nodes, n)


@pytest.mark.parametrize("command", ["graph", "show"])
def test_the_task_tree_prints_beside_a_dispatch_record_this_version_cannot_read(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    """An older version's dispatch record raised `DispatchRecordError` out of both commands."""
    monkeypatch.chdir(tmp_path)
    sid = "test-run-AAAA11"
    _seed_tree(tmp_path, sid)
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(tmp_path), session_id=sid)
    records = child_dispatch.records_dir(layout.session_dir)
    records.mkdir()
    old: dict[str, Any] = {
        "version": 5,
        "identity": f"{sid}-p1",
        "join_policy": "merge",
        "segments": [],
    }
    (records / f"{sid}-p1.json").write_text(json.dumps(old), encoding="utf-8")
    assert entry.main(["sessions", command, sid]) == 0
    out = capsys.readouterr().out
    assert "step 1" in out and "sub 1b" in out
    (named,) = [line for line in out.splitlines() if f"{sid}-p1.json" in line]
    assert "holds not shown" in named


def test_history_graph_renders_dfs_order(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _seed_tree(tmp_path, "test-run-AAAA11")
    rc = entry.main(["sessions", "graph", "test-run-AAAA11"])
    out = capsys.readouterr().out
    assert rc == 0
    lines = [line for line in out.splitlines() if line and not line.startswith("Session id:")]
    # Strict DFS order; the status glyph is every surface's, each line leading with the id.
    assert lines == [
        "  1  · root task",
        "  2    ✓ step 1  (abcdef1)",
        "           First line",
        "           Second line",
        "  3      · sub 1a",
        "  4      · sub 1b",
        "             Keep this",
        "  5    ✗ step 2",
    ]


def test_a_half_linked_task_is_still_shown(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A half-linked task is still shown by the CLI, as the frontier and the TUI show it.

    `add_subtask` writes the child before its parent's `children` list; a crash between them leaves
    a node with a valid parent_id that no parent names.
    """
    monkeypatch.chdir(tmp_path)
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="half-run-AAAA11"
    )
    layout.ensure()
    (layout.session_dir / "logs.jsonl").write_text("{}\n", encoding="utf-8")
    root_id, orphan_id = "0" * 25 + "R", "0" * 25 + "C"
    root = _node(root_id, parent=None, title="root task")  # children never updated
    orphan = _node(orphan_id, parent=root_id, title="step A")
    nodes = {n.id: n for n in (root, orphan)}
    for n in nodes.values():
        storage.write_node(layout, nodes, n)

    assert entry.main(["sessions", "graph", "half-run-AAAA11"]) == 0

    out = capsys.readouterr().out
    assert "step A" in out, out


def test_history_graph_uses_most_recent_when_no_arg(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _seed_tree(tmp_path, "older-run-AAAA11")
    _seed_tree(tmp_path, "newer-run-BBBB22")
    runs = paths.state_dir(tmp_path) / "sessions" / "runs"
    for name in ("older-run-AAAA11", "newer-run-BBBB22"):
        (runs / name / "logs.jsonl").write_text('{"type":"session.start"}\n', encoding="utf-8")
    os.utime(runs / "older-run-AAAA11" / "logs.jsonl", (100, 100))
    os.utime(runs / "newer-run-BBBB22" / "logs.jsonl", (1000, 1000))
    process.register_frontend(runs / "older-run-AAAA11", 12345)
    rc = entry.main(["sessions", "graph"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "· root task" in captured.out
    assert "newer-run-BBBB22" in captured.err


def test_history_graph_skips_sessions_without_a_graph_dir(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Graph selection skips a newer session without a graph directory."""
    monkeypatch.chdir(tmp_path)
    _seed_tree(tmp_path, "older-with-graph")
    runs = paths.state_dir(tmp_path) / "sessions" / "runs"
    os.utime(runs / "older-with-graph" / "logs.jsonl", (100, 100))
    # The newest session has no graph directory, so selection skips it.
    newest = runs / "newest-without-graph"
    newest.mkdir()
    (newest / "logs.jsonl").write_text('{"type":"session.start"}\n', encoding="utf-8")
    os.utime(newest / "logs.jsonl", (2000, 2000))
    assert entry.main(["sessions", "graph"]) == 0
    captured = capsys.readouterr()
    assert "Session id: older-with-graph" in captured.out
    assert "older-with-graph" in captured.err


def test_history_graph_missing_run_errors(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    rc = entry.main(["sessions", "graph", "nonexistent"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "no runs directory" in err or "no session matches" in err


def test_a_session_without_a_graph_is_no_error_but_an_unreadable_graph_is(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A session that never made a graph read as a failed command: `ERROR` and exit 2."""
    monkeypatch.chdir(tmp_path)
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="empty-run-CCCC33"
    )
    layout.ensure()
    (layout.session_dir / "logs.jsonl").write_text("{}\n", encoding="utf-8")
    rc = entry.main(["sessions", "graph", "empty-run-CCCC33"])
    assert (rc, *capsys.readouterr()) == (0, "no task graph in session empty-run-CCCC33.\n", "")
    (layout.graph_dir / "broken.md").parent.mkdir(parents=True, exist_ok=True)
    (layout.graph_dir / "broken.md").write_text("no frontmatter", encoding="utf-8")
    assert entry.main(["sessions", "graph", "empty-run-CCCC33"]) == 2
    shown = capsys.readouterr()
    assert shown.out == "" and "skipping malformed node file" in shown.err
    assert "ERROR: no task of the graph in session empty-run-CCCC33 could be read" in shown.err
