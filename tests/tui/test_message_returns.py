# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A message that no execution took is back in the composer it was sent from.

Each test resumes a session with a real `agent6 resume` that asks about the changed tree.
"""

from __future__ import annotations

import asyncio
import os
import signal
from typing import Any

import pytest
from textual import worker

from agent6.models import choices
from agent6.sessions import process
from agent6.ui.tui import app as tui_app
from agent6.ui.tui import composer
from tests import changed_tree
from tests.tui import waits
from tests.unit.test_driver_change import Endpoint, endpoint  # noqa: F401  # fixture
from tests.unit.test_session_role import repo  # noqa: F401  # fixture


async def _send(app: tui_app.Agent6TUI, pilot: Any, text: str) -> composer.SteerInput:
    """Wait for the send's worker or for the handoff that closes the sending view."""
    await waits.wait_for(pilot, lambda: app.screen is app._conv, "the conversation")
    bar = app._conv.query_one("#conv-input", composer.SteerInput)
    await waits.wait_for(pilot, lambda: bar.mode == "resume", "the ended session")
    bar.focus()
    bar.load_text(text)
    await pilot.press("enter")
    try:
        await app.workers.wait_for_complete()
    except worker.WorkerCancelled:
        # Exiting for a fork cancels the worker that handed the message to the next view.
        if app.return_value is None or app.return_value.open_next is None:
            raise
    assert bar.text == ""
    return bar


@pytest.mark.parametrize("typed_since", ["", "something else"])
def test_a_message_whose_start_was_cancelled_comes_back(
    endpoint: Endpoint,  # noqa: F811
    typed_since: str,
) -> None:
    """The message was gone once the worker was up, though its execution never started."""
    session = changed_tree.ended(endpoint)
    picks = choices.Picks(model="small", effort="high")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(session)
        async with app.run_test(size=(120, 40)) as pilot:
            app.resume_picks = picks
            bar = await _send(app, pilot, "go on with it")
            await asyncio.to_thread(changed_tree.answer, session, "cancel")
            if typed_since:
                bar.load_text(typed_since)
            await asyncio.to_thread(changed_tree.wait_until_over, session)
            await waits.wait_for(pilot, lambda: bar.mode == "resume", "the ended session")
            if typed_since:
                app._heartbeat_at = 0.0
                await pilot.pause(1.5)
                assert bar.text == typed_since
            else:
                await waits.wait_for(pilot, lambda: bar.text == "go on with it", "the message")
            assert app.resume_picks == picks

    asyncio.run(scenario())
    assert len(endpoint.calls) == 1, "no execution took the message"


def test_a_message_whose_forks_start_was_cancelled_comes_back_in_the_forks_view(
    endpoint: Endpoint,  # noqa: F811
) -> None:
    """The view that sent it had closed for the fork, which showed an empty composer."""
    # A first turn before the finish: the undo goes back to the checkpoint of that turn.
    endpoint.script.append(lambda _request: ("read_file", {"path": "."}))
    session = changed_tree.ended(endpoint)
    picks = choices.Picks(model="small", effort="high")

    async def undone() -> tui_app.TuiExit:
        app = tui_app.Agent6TUI(session)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.wait_for(pilot, lambda: app.screen is app._conv, "the conversation")
            app.submit_instruction("/undo")
            assert app.continue_as, [n.message for n in app._notifications]
            # The journaled undo fills the composer once more.
            await waits.wait_for(pilot, lambda: bool(app.state.undone_to), "the undo")
            app.resume_picks = picks
            await _send(app, pilot, "go on with it")
            await waits.wait_for(pilot, lambda: app.return_value is not None, "the view to close")
        assert app.return_value is not None
        return app.return_value

    async def forked(started: tui_app.TuiExit) -> None:
        assert started.open_next is not None
        app = tui_app.Agent6TUI(started.open_next, sent=started.sent, draft=started.draft)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.wait_for(pilot, lambda: app.resume_picks == picks, "the picks")
            bar = app._conv.query_one("#conv-input", composer.SteerInput)
            await asyncio.to_thread(changed_tree.answer, started.open_next, "cancel")
            await waits.wait_for(
                pilot,
                lambda: bar.text == "go on with it" and bar.mode == "resume",
                "the message in the fork's resume composer",
            )
            assert (bar.mode, app.resume_picks) == ("resume", picks)

    started = asyncio.run(undone())
    assert started.open_next is not None and started.open_next.parent == session.parent
    assert started.open_next != session
    asyncio.run(forked(started))
    assert len(endpoint.calls) == 2, "no execution took the message"


def test_a_message_whose_worker_died_before_its_start_comes_back(
    endpoint: Endpoint,  # noqa: F811
) -> None:
    session = changed_tree.ended(endpoint)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(session)
        async with app.run_test(size=(120, 40)) as pilot:
            bar = await _send(app, pilot, "go on with it")
            worker = process.read_worker_pid(session)
            assert worker is not None
            await waits.wait_for(pilot, lambda: bool(changed_tree.asked(session)), "the question")
            os.kill(worker, signal.SIGKILL)
            await waits.wait_for(pilot, lambda: bar.text == "go on with it", "the message")

    asyncio.run(scenario())


def test_a_message_that_an_execution_took_stays_gone(
    endpoint: Endpoint,  # noqa: F811
) -> None:
    """The end of the execution that took it gives nothing back."""
    session = changed_tree.ended(endpoint)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(session)
        async with app.run_test(size=(120, 40)) as pilot:
            app.resume_picks = choices.Picks(model="small")
            before = app.state.execution_id
            bar = await _send(app, pilot, "go on with it")
            await asyncio.to_thread(changed_tree.answer, session, "include")
            await waits.wait_for(
                pilot,
                lambda: app.state.finished and app.state.execution_id != before,
                "the end of the execution",
                timeout=changed_tree.WAIT_S,
            )
            await asyncio.to_thread(changed_tree.wait_until_over, session)
            app._heartbeat_at = 0.0
            await pilot.pause(1.5)
            assert (bar.text, app.resume_picks) == ("", choices.Picks())

    asyncio.run(scenario())
    assert "go on with it" in str(endpoint.calls[-1]["messages"])
