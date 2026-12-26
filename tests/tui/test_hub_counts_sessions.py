# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The hub's header counts what the hub is showing.

It lists every session (runs, plans and asks) under a fixed "N runs"
label, so a hub of one run, one plan and one ask announced "3 runs".
"""

from __future__ import annotations

import asyncio
import json
import pathlib

from textual import widgets

from agent6.sessions import layout
from agent6.ui.tui import home
from tests.tui import waits


def _session(state: pathlib.Path, bucket: str, session_id: str, mode: str) -> None:
    session = layout.bucket_dir(state, bucket) / session_id
    session.mkdir(parents=True)
    (session / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": mode, "user_task": "t"}) + "\n",
        encoding="utf-8",
    )


def _dispatched(state: pathlib.Path, parent: str, session_id: str, mode: str = "run") -> None:
    """A child or a reviewer that the parent's session dispatched."""
    bucket = "reviewers" if mode == "reviewer" else "runs"
    _session(state, bucket, session_id, mode)
    lineage = {"group": session_id.rpartition("-l")[0], "number": 1, "parent": parent}
    manifest = {"version": 0, "session_id": session_id, "mode": mode, "parallel": lineage}
    (layout.bucket_dir(state, bucket) / session_id / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )


def _subtitle(state: pathlib.Path, repo: pathlib.Path) -> str:
    """The header the hub paints, from a real mounted app."""

    async def scenario() -> str:
        app = home.Agent6HomeApp(state, repo)
        async with app.run_test(size=(120, 30)) as pilot:
            for _ in range(20):
                await pilot.pause()
            return app.sub_title

    return asyncio.run(scenario())


def test_a_mixed_hub_does_not_call_them_all_runs(tmp_path: pathlib.Path) -> None:
    state, repo = tmp_path / "state", tmp_path / "repo"
    repo.mkdir()
    _session(state, "runs", "runny-one-AAAAAA", "run")
    _session(state, "plans", "planny-two-BBBBB", "plan")
    _session(state, "asks", "asky-three-CCCCC", "ask")

    subtitle = _subtitle(state, repo)
    assert "3 sessions" in subtitle, subtitle


def test_one_session_is_singular(tmp_path: pathlib.Path) -> None:
    state, repo = tmp_path / "state", tmp_path / "repo"
    repo.mkdir()
    _session(state, "runs", "runny-one-AAAAAA", "run")

    subtitle = _subtitle(state, repo)
    assert "1 session" in subtitle and "sessions" not in subtitle, subtitle


def test_the_title_counts_sessions_and_not_what_they_dispatched(tmp_path: pathlib.Path) -> None:
    """Two sessions with a child and a reviewer each read `6 sessions` above two rows."""
    state, repo = tmp_path / "state", tmp_path / "repo"
    repo.mkdir()
    for session_id in ("one-a", "one-b"):
        _session(state, "runs", session_id, "run")
        _dispatched(state, session_id, f"{session_id}-p1-l1")
        _dispatched(state, session_id, f"{session_id}-rpanel-l1", "reviewer")

    async def scenario() -> list[str]:
        app = home.Agent6HomeApp(state, repo)
        async with app.run_test(size=(120, 30)) as pilot:
            await waits.wait_for(pilot, lambda: bool(app.sub_title), "the title")
            table = app.screen.query_one("#sessions", widgets.DataTable)
            titles: list[str] = []
            for rows in (2, 3):
                await waits.wait_for(pilot, lambda n=rows: table.row_count == n, f"{rows} rows")
                titles.append(app.sub_title)
                await pilot.press("space")
            return titles

    assert asyncio.run(scenario()) == ["repo · 2 sessions"] * 2


def test_a_child_whose_parent_is_gone_counts_as_the_row_it_has(tmp_path: pathlib.Path) -> None:
    """A reviewer without its parent has no row, and the title counted it."""
    state, repo = tmp_path / "state", tmp_path / "repo"
    repo.mkdir()
    _session(state, "runs", "one-a", "run")
    _dispatched(state, "gone", "gone-p1-l1")
    _dispatched(state, "gone", "gone-rpanel-l1", "reviewer")

    assert _subtitle(state, repo) == "repo · 2 sessions"


def test_an_empty_hub_says_what_to_do_next(tmp_path: pathlib.Path) -> None:
    """An empty hub names the next step, as the CLI, the web and the machines screen do."""
    state, repo = tmp_path / "state", tmp_path / "repo"
    repo.mkdir()

    subtitle = _subtitle(state, repo)

    assert "no sessions yet" in subtitle and "agent6 run" in subtitle, subtitle


def test_the_hub_names_the_repository_by_its_directory(tmp_path: pathlib.Path) -> None:
    """The header carries the repository's name, not its full path, so the count fits 80 columns."""
    state, repo = tmp_path / "state", tmp_path / "some-repo"
    repo.mkdir()
    _session(state, "runs", "runny-one-AAAAAA", "run")
    sub = _subtitle(state, repo)
    assert sub.startswith("some-repo · ") and str(tmp_path) not in sub
