# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A message that no execution took is back in the web's composer, with its images.

Each test resumes a session with a real `agent6 resume` that asks about the changed tree.
"""

from __future__ import annotations

import pathlib
import threading
from collections.abc import Iterator
from typing import TYPE_CHECKING

import pytest

from agent6.ui.web import server as web_server
from tests import changed_tree
from tests.unit.test_driver_change import Endpoint, endpoint  # noqa: F401  # fixture
from tests.unit.test_session_role import repo  # noqa: F401  # fixture
from tests.web import signin, test_typed_picks_browser, test_web_browser
from tests.web import test_role_pickers_browser as pickers

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.browser
browser = test_web_browser.browser
open_page = test_web_browser.open_page
TEXT = "go on with it"


@pytest.fixture
def port(repo: pathlib.Path) -> Iterator[int]:  # noqa: F811
    """Serve the repository of the scripted session."""
    srv = web_server.WebServer(("127.0.0.1", 0), repo, "", secret=signin.SECRET)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def _send(page: Page, port: int, session: pathlib.Path) -> None:
    """Pick a model and send a message with an image to the ended session."""
    from playwright.sync_api import expect

    page.goto(f"http://127.0.0.1:{port}/#/session/{session.name}")
    _preset, model, effort = pickers._pickers(page)
    expect(effort.locator("option").first).to_have_text("auto (as recorded)")
    model.select_option("small")
    expect(effort.locator("option").first).to_have_text("low (config default)")
    page.locator(".composer input[type=file]").set_input_files(
        [{"name": "shot.png", "mimeType": "image/png", "buffer": test_typed_picks_browser._PNG}]
    )
    expect(page.locator(".composer .attachment")).to_have_count(1)
    entry = page.locator(".composer textarea")
    entry.fill(TEXT)
    entry.press("Enter")
    # The page is drawn again for the worker, with an empty entry to steer it.
    expect(page.locator(".composer .pickers")).to_be_hidden(timeout=30_000)
    expect(entry).to_have_value("")
    expect(page.locator(".composer .attachment")).to_have_count(0)


@pytest.mark.parametrize("typed_since", ["", "text", "image"])
def test_a_message_whose_start_was_cancelled_comes_back(
    endpoint: Endpoint,  # noqa: F811
    open_page: pickers.OpenPage,
    port: int,
    typed_since: str,
) -> None:
    """The entry and its images were emptied as soon as the session was live."""
    from playwright.sync_api import expect

    session = changed_tree.ended(endpoint)
    page, errors = open_page(port)
    _send(page, port, session)
    entry, chips = page.locator(".composer textarea"), page.locator(".composer .attachment")
    if typed_since == "text":
        entry.fill("something else")
    elif typed_since == "image":
        page.locator(".composer input[type=file]").set_input_files(
            [
                {
                    "name": "other.png",
                    "mimeType": "image/png",
                    "buffer": test_typed_picks_browser._PNG,
                }
            ]
        )
        expect(chips).to_have_text("other.png · 1KiB")
    changed_tree.answer(session, "cancel")
    changed_tree.wait_until_over(session)
    _preset, model, _effort = pickers._pickers(page)
    expect(model).to_be_visible(timeout=15_000)
    expect(model).to_have_value("small")
    expect(entry).to_have_value({"": TEXT, "text": "something else", "image": ""}[typed_since])
    expect(chips).to_have_text(
        {"": ["shot.png · 1KiB"], "text": [], "image": ["other.png · 1KiB"]}[typed_since]
    )
    assert len(endpoint.calls) == 1, "no execution took the message"
    assert not errors


def test_a_message_that_an_execution_took_stays_gone(
    endpoint: Endpoint,  # noqa: F811
    open_page: pickers.OpenPage,
    port: int,
) -> None:
    """The end of the execution that took it gives nothing back."""
    from playwright.sync_api import expect

    session = changed_tree.ended(endpoint)
    page, errors = open_page(port)
    _send(page, port, session)
    changed_tree.answer(session, "include")
    changed_tree.wait_until_over(session)
    _preset, model, _effort = pickers._pickers(page)
    expect(model).to_be_visible(timeout=15_000)
    expect(model.locator("option").first).to_have_text("small (chatgpt/gpt-6.1-terra, as recorded)")
    expect(model).to_have_value("")
    expect(page.locator(".composer textarea")).to_have_value("")
    expect(page.locator(".composer .attachment")).to_have_count(0)
    assert TEXT in str(endpoint.calls[-1]["messages"])
    assert not errors
