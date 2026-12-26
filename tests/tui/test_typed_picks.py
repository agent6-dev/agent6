# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`/model`, `/effort` and `/preset`, typed in the composers of the terminal UI."""

from __future__ import annotations

import asyncio
import os
import pathlib
from typing import Any

import pytest

from agent6.sessions import ipc_requests, ipc_steer, process
from agent6.ui.tui import app as tui_app
from agent6.ui.tui import composer
from tests.tui import test_role_pickers as pickers
from tests.tui import waits
from tests.tui.test_role_pickers import repo  # noqa: F401  # fixture


def _noted(app: tui_app.Agent6TUI, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Return the notices the app shows from now on, each with its severity."""
    notes: list[tuple[str, str]] = []

    def note(said: object, *, severity: str = "information", **_kwargs: object) -> None:
        notes.append((str(said), severity))

    monkeypatch.setattr(app, "notify", note)
    return notes


async def _type(app: tui_app.Agent6TUI, pilot: Any, line: str) -> composer.SteerInput:
    """Type a line in the conversation's composer and send it with Enter."""
    bar = app._conv.query_one("#conv-input", composer.SteerInput)
    bar.focus()
    bar.load_text(line)
    await pilot.press("enter")
    await app.workers.wait_for_complete()
    await pilot.pause()
    return bar


def test_a_line_to_a_running_session_queues_the_pick_and_keeps_a_refused_one(
    repo: pathlib.Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/model small` typed to a running session went to the model as an instruction."""
    session = pickers._ended(repo, "live-AAA111", "chatgpt/gpt-6.3-astra", "small")
    rows = (session / "logs.jsonl").read_text(encoding="utf-8").splitlines()
    (session / "logs.jsonl").write_text(rows[0] + "\n", encoding="utf-8")
    process.write_worker_pid(session, os.getpid())

    async def scenario() -> None:
        app = tui_app.Agent6TUI(session)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.wait_for(pilot, lambda: app.screen is app._conv, "the conversation")
            assert app.session_controllable()
            notes = _noted(app, monkeypatch)
            for line, said in (
                ("/model deep", "model deep: applies before the next model call"),
                ("/Effort max", "effort max: applies before the next model call"),
                ("/model", "model: chatgpt/gpt-6.3-astra (small)"),
                ("/effort", "effort: auto"),
                ("/preset", "preset: none"),
            ):
                bar = await _type(app, pilot, line)
                assert (notes[-1], bar.text) == ((said, "information"), "")
            for line, said in (
                (
                    "/model high:small",
                    "'high:small': /model takes a role or provider/model;"
                    " set the effort with /effort",
                ),
                ("/effort hi", "'hi': /effort takes auto, off, low, medium, high, xhigh or max"),
                (
                    "/preset cheap",
                    "/preset applies at a start, and the session is running: stop it, then resume"
                    " it with --preset cheap, or type /preset cheap before its next message",
                ),
            ):
                bar = await _type(app, pilot, line)
                assert (notes[-1], bar.text) == ((said, "warning"), line)
                bar.clear()

    asyncio.run(scenario())
    assert ipc_requests.take_driver_pick(session) == ipc_requests.DriverPick(
        "deep", "max", ("model deep", "effort max")
    )
    assert not ipc_steer.steer_request_pending(session)
