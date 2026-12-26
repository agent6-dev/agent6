# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Both run views count down to a provider's next attempt."""

from __future__ import annotations

import asyncio
import json
import pathlib
import time
import types

import pytest
from textual import widgets

from agent6.ui.tui import app as tui_app
from tests.tui import test_conversation, waits


@pytest.mark.parametrize(
    ("dashboard", "pane", "actor", "seconds"),
    [(False, "#conv-live", "", False), (True, "#stream-body", "worker ", True)],
    ids=["conversation", "dashboard"],
)
def test_a_run_view_counts_down_to_the_next_attempt(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    dashboard: bool,
    pane: str,
    actor: str,
    seconds: bool,
) -> None:
    """The working line read `working…` while no call ran, for up to 30 s between two attempts."""
    now = 1002.5
    clock = types.SimpleNamespace(monotonic=time.monotonic, time=lambda: now)
    monkeypatch.setattr(tui_app, "time", clock)
    run = tmp_path / "run"
    retry: dict[str, object] = {"type": "provider.retry", "attempt": 1, "error": "after 0 s: no"}
    rows: list[dict[str, object]] = [
        {"type": "session.start", "user_task": "t", "mode": "run", "ts": 990},
        {"type": "model.call", "actor": "worker", "model": "m", "ts": 990},
        {**retry, "ts": 1000, "delay_s": 30.0},
    ]

    def append(*more: dict[str, object]) -> None:
        with (run / "logs.jsonl").open("a", encoding="utf-8") as log:
            log.writelines(json.dumps(row) + "\n" for row in more)

    async def scenario() -> None:
        app = test_conversation._hosted(run, rows, live=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.wait_for(pilot, lambda: app.screen is app._conv, "the conversation")
            if dashboard:
                await pilot.press("ctrl+d")
                await waits.wait_for(pilot, lambda: app.screen is app._dash, "the dashboard")
            shown = app.screen.query_one(pane, widgets.Static)

            async def reads(at: float, line: str) -> None:
                """Wait until the pane, without its spinner, reads this at a time."""
                nonlocal now
                now = at
                want = f"{actor}{line}"
                await waits.wait_for(
                    pilot, lambda: str(shown.render())[2:].rstrip() == want, f"{want!r} at {at}"
                )

            def working(since: int) -> str:
                return f"working… {since}s" if seconds else "working…"

            await reads(1002.5, "retrying in 28s")
            await reads(1029.5, "retrying in 1s")
            await reads(1030.0, working(30))
            await reads(1031.0, working(31))
            append({**retry, "ts": 1031, "delay_s": 30.0})
            await reads(1040.0, "retrying in 21s")
            append({"type": "provider.request", "actor": "worker", "ts": 1040})
            await reads(1042.0, working(2))
            append({**retry, "ts": 1042})  # a journal that holds no delay
            await reads(1045.0, working(3))
            append({**retry, "ts": 1045, "delay_s": 30.0})
            await reads(1050.0, "retrying in 25s")
            append(
                {"type": "model.result", "actor": "worker", "ok": False, "error": "stopped"},
                {"type": "session.stop", "reason": "steer_abort"},
            )
            await waits.wait_for(
                pilot,
                lambda: not shown.display or "retrying in" not in str(shown.render()),
                "the stop to end the countdown",
            )

    asyncio.run(scenario())
