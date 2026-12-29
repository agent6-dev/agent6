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
import shutil

import pytest
from textual import widgets

from agent6 import errors, pack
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


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
def test_an_empty_hub_says_in_its_body_what_to_do_next(
    tmp_path: pathlib.Path, size: tuple[int, int]
) -> None:
    """The words stood in the title, which dropped them: the first screen was an empty table.

    The table has the focus again whenever it shows a session.
    """
    state, repo = tmp_path / "state", tmp_path / "acme-stats"
    repo.mkdir()

    async def scenario() -> None:
        app = home.Agent6HomeApp(state, repo)
        async with app.run_test(size=size) as pilot:
            hub = await waits.mounted(pilot, home.HomeScreen)
            table = hub.query_one("#sessions", widgets.DataTable)

            def drawn() -> list[str]:
                return [row.text.strip("│ ") for row in hub._compositor.render_strips()]

            def says_so() -> bool:
                said = ["no sessions yet", 'New session: n or agent6 run "<task>"', ""]
                return drawn()[2:5] == said

            for session_id in ("first-AAAAAA", "second-BBBBBB"):
                await waits.wait_for(pilot, says_so, "the empty hub")
                assert drawn()[0].partition("Help")[2].strip() == "agent6 · acme-stats"
                assert not any("updated" in row for row in drawn())
                _session(state, "runs", session_id, "run")
                hub.action_refresh()
                await waits.wait_for(pilot, lambda: app.focused is table, "the focus")
                assert (table.display, table.row_count) == (True, 1)
                # Only a table that was on the screen gives up the focus as it hides.
                await waits.wait_for(
                    pilot, lambda i=session_id: any(i in row for row in drawn()), "the row"
                )
                assert drawn()[0].endswith("agent6 · acme-stats · 1 session")
                shutil.rmtree(layout.bucket_dir(state, "runs") / session_id)
                hub.action_refresh()
                await waits.wait_for(pilot, lambda: app.focused is None, "the table to hide")

    asyncio.run(scenario())


def test_the_hub_names_the_repository_by_its_directory(tmp_path: pathlib.Path) -> None:
    """The header carries the repository's name, not its full path, so the count fits 80 columns."""
    state, repo = tmp_path / "state", tmp_path / "some-repo"
    repo.mkdir()
    _session(state, "runs", "runny-one-AAAAAA", "run")
    sub = _subtitle(state, repo)
    assert sub.startswith("some-repo · ") and str(tmp_path) not in sub


def _title_rows(state: pathlib.Path, repo: pathlib.Path, *expected: tuple[int, str]) -> None:
    """Wait, at each width in turn, until the title is all that the hub's top row draws."""

    async def scenario() -> None:
        app = home.Agent6HomeApp(state, repo)
        async with app.run_test(size=(expected[0][0], 24)) as pilot:
            await waits.mounted(pilot, home.HomeScreen)

            def drawn() -> str:
                strips = app.screen._compositor.render_strips()
                return strips[0].text.partition("Help")[2].strip() if strips else ""

            for width, title in expected:
                await pilot.resize_terminal(width, 24)
                await waits.wait_for(pilot, lambda t=title: drawn() == t, f"{width}: {title}")

    asyncio.run(scenario())


def test_the_hub_title_drops_a_part_whole(tmp_path: pathlib.Path) -> None:
    """The title ended inside a parenthesis at 80 columns."""
    repo = tmp_path / ("r" * 20)
    repo.mkdir()
    _session(tmp_path / "state", "runs", "runny-one-AAAAAA", "run")
    short = f"agent6 · {repo.name}"
    whole = f"{short} · 1 session"
    _title_rows(tmp_path / "state", repo, (80, short), (120, whole), (80, short))


def test_the_hub_title_drops_a_long_repository_name_whole(tmp_path: pathlib.Path) -> None:
    """A name that does not fit left the separator before it at the end of the row."""
    repo = tmp_path / ("r" * 30)
    repo.mkdir()
    _title_rows(tmp_path / "state", repo, (80, "agent6"))


def test_the_hub_title_keeps_the_start_of_a_refusal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No other place on the hub shows a pack's refusal, so its title is cut, never dropped."""

    def refuse(*args: object, **kwargs: object) -> None:
        raise errors.PackError("the refusal of a pack is longer than the room at 80 columns")

    monkeypatch.setattr(pack, "check_session_read", refuse)
    _title_rows(tmp_path / "state", tmp_path, (80, "agent6 · the refusal of a pack is"))
