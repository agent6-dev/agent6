# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A poll that finds the same sessions leaves the hub's table as it is."""

from __future__ import annotations

import asyncio
import json
import pathlib
from typing import Any

import pytest
from textual import widgets

from agent6.sessions import layout
from agent6.ui.tui import home
from tests.tui import waits


def _session(state: pathlib.Path, session_id: str) -> None:
    session = layout.bucket_dir(state, "runs") / session_id
    session.mkdir(parents=True)
    (session / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )


def test_a_poll_of_an_unchanged_list_keeps_the_table_and_its_scroll(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each poll refilled the table, and the refill scrolled the view back to the cursor."""
    state, repo = tmp_path / "state", tmp_path / "repo"
    repo.mkdir()
    for number in range(40):
        _session(state, f"calm-reed-{number:06d}")
    fills: list[int] = []
    fill = home._fill_table

    def counted(*args: Any) -> None:
        fills.append(len(args[2]))
        fill(*args)

    monkeypatch.setattr(home, "_fill_table", counted)

    async def scenario() -> tuple[tuple[int, float], tuple[int, float], list[int]]:
        app = home.Agent6HomeApp(state, repo)
        async with app.run_test(size=(120, 20)) as pilot:
            hub = await waits.mounted(pilot, home.HomeScreen)
            table = hub.query_one("#sessions", widgets.DataTable)
            await waits.wait_for(
                pilot, lambda: table.row_count == 40 and table.max_scroll_y > 0, "the 40 rows"
            )
            for _ in range(20):  # the mount's own fill still has its scroll to the cursor to run
                await pilot.pause()
            table.scroll_to(y=table.max_scroll_y, animate=False)
            await waits.wait_for(pilot, lambda: table.scroll_y == table.max_scroll_y, "the scroll")
            before = (len(fills), table.scroll_y)
            hub._poll()
            for _ in range(5):
                await pilot.pause()
            same = (len(fills), table.scroll_y)
            _session(state, "calm-reed-999999")
            hub._poll()
            await waits.wait_for(pilot, lambda: table.row_count == 41, "the new session's row")
            return before, same, fills

    before, same, fills = asyncio.run(scenario())
    assert before[1] > 0
    assert same == before
    assert fills[-1] == 41 and len(fills) == before[0] + 1
