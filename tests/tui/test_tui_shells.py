# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`/shells` on the TUI composer shows the roster every surface reads off disk."""

from __future__ import annotations

import asyncio
import json
import pathlib

from textual import widgets

from agent6.ui.tui import app as tui_app
from agent6.ui.tui import modals


def _mk(d: pathlib.Path) -> None:
    d.mkdir(parents=True)
    end = {"background_id": "bg2", "exit_code": 137, "duration_s": 3.0, "detail": ""}
    evs = [
        {"type": "session.start", "session_id": d.name, "mode": "run", "user_task": "t"},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        {"type": "command.ended", "state": "stopped", **end},
    ]
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")
    for name, command, code in (("bg-1", "sleep 5", 0), ("bg2", "sleep 60", 137)):
        shell = d / "shells" / name
        shell.mkdir(parents=True)
        (shell / "meta.json").write_text(json.dumps({"command": command}), encoding="utf-8")
        (shell / "result.json").write_text(json.dumps({"returncode": code}), encoding="utf-8")


def test_shells_opens_the_roster_as_a_text_view(tmp_path: pathlib.Path) -> None:
    d = tmp_path / "s1"
    _mk(d)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app.submit_instruction("/shells")
            await pilot.pause()
            assert isinstance(app.screen, modals.TextModal)
            shown = app.screen.query_one("#text-view", widgets.TextArea).text
            assert shown.splitlines() == ["[bg-1] exited 0: sleep 5", "[bg2] stopped: sleep 60"]

    asyncio.run(scenario())
