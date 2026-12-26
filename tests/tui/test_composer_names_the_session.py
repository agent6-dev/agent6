# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The conversation composer does not call every session a run.

One conversation view serves runs, plans and asks, so a fixed "continue the
run" is wrong two times in three, the same wording the web page had, on the
other surface.
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
from typing import override

import pytest
from textual import app as textual_app

from agent6.sessions import process
from agent6.ui import spawn
from agent6.ui.tui import app as tui_app
from agent6.ui.tui import composer, conversation, dashboard, new_work
from agent6.viewmodel import policy
from tests.tui import waits


def test_a_finished_session_offers_to_continue_the_session() -> None:
    title, keys = composer.composer_labels("resume")
    assert "run" not in title, title
    assert "session" in title
    assert keys == "Enter sends · Ctrl-J newline"


def test_a_live_session_invites_a_message_without_listing_directives() -> None:
    title, _keys = composer.composer_labels("steer")
    assert title == "message the session"


def test_a_finished_run_asks_for_new_work() -> None:
    """The hint said Enter resumes, where it sends the typed follow-up and nothing without one."""
    sends = "Enter sends · Ctrl-J newline"
    labels = composer.composer_labels
    assert labels("resume", needs_new_work=True) == ("what should it do next", sends)
    assert labels("resume") == ("continue this session", sends)
    assert labels("resume", continue_as="f", needs_new_work=True) == ("continue as f", sends)


def test_the_key_hint_shows_whole_beside_the_policy_at_100_columns() -> None:
    """A longer hint for a session that can be resumed was cut before the newline key."""

    class _Host(textual_app.App[None]):
        @override
        def compose(self) -> textual_app.ComposeResult:
            yield composer.SteerInput()

    async def scenario() -> None:
        app = _Host()
        async with app.run_test(size=(100, 8)) as pilot:
            bar = app.query_one(composer.SteerInput)
            bar.policy = policy.short_form("partial", "host", "allow")
            bar.set_mode(mode="resume", context_used_percent=43)

            def drawn() -> str:
                return "\n".join(line.text for line in app.screen._compositor.render_strips())

            shown = "ctx 43% · Enter sends · Ctrl-J newline"
            await waits.wait_for(pilot, lambda: shown in drawn(), "the whole hint")

    asyncio.run(scenario())


_EMPTY = "nothing to send: the message box is empty"
_BARE = f"{_EMPTY}\nSession menu: Resume this session needs no message"


@pytest.mark.parametrize(
    ("end", "said"),
    [
        ("max_iterations", _BARE),  # stopped short: the Session menu continues it as it is
        ("finish_session", _EMPTY),  # finished: a resume needs new work
        ("", _EMPTY),  # live
    ],
)
def test_enter_in_an_empty_message_box_says_that_nothing_was_sent(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, end: str, said: str
) -> None:
    """It did nothing, silently, under a border that read `Enter resumes`."""
    run = tmp_path / "some-run"
    run.mkdir()
    events: list[dict[str, str]] = [{"type": "session.start", "mode": "run", "user_task": "x"}]
    if end:
        events.append({"type": "session.stop", "reason": end, "verification": "passed"})
    else:
        process.write_worker_pid(run, os.getpid())
    (run / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), "utf-8")
    resumed: list[object] = []

    def resume(*args: object, **_kwargs: object) -> str:
        resumed.append(args)
        return ""

    monkeypatch.setattr(spawn, "spawn_detached_resume", resume)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            for view in (conversation.ConversationScreen, dashboard.DashboardScreen):
                screen = await waits.mounted(pilot, view)
                bar = screen.query_one(composer.SteerInput)
                bar.focus()
                app._notifications.clear()
                await pilot.press("enter")
                await waits.wait_for(pilot, lambda: len(app._notifications) == 1, "the notice")
                assert [(n.message, n.severity) for n in app._notifications] == [(said, "warning")]
                assert str(bar.border_subtitle).endswith("Enter sends · Ctrl-J newline")
                await pilot.press("ctrl+d")
            assert resumed == []

    asyncio.run(scenario())


def test_enter_on_an_empty_task_says_that_nothing_was_sent(tmp_path: pathlib.Path) -> None:
    """The new-session box took it for nothing too."""

    async def scenario() -> None:
        app = tui_app.Agent6TUI(None)
        async with app.run_test(size=(120, 40)) as pilot:
            app.push_screen(new_work.NewWorkScreen(tmp_path))
            await waits.mounted(pilot, new_work.NewWorkScreen)
            await pilot.press("enter")
            await waits.wait_for(pilot, lambda: bool(app._notifications), "the notice")
            assert [n.message for n in app._notifications] == [_EMPTY]

    asyncio.run(scenario())
