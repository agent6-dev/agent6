# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The new-session box once its task has started: the task neither comes back nor goes twice."""

from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest

from tests.web import session_logs, test_files_preview_browser, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page, Route

pytestmark = pytest.mark.browser
browser = test_files_preview_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port

OpenPage = Callable[[int], tuple["Page", list[str]]]
SESSION = "started-AAA111"
TASK = "Fix the parser."


def _open(page: Page, port: int, tmp_path: pathlib.Path) -> tuple[Locator, list[str]]:
    """Open the Sessions page, where each start lands as the same session.

    Returns:
        The box, and the task of each start the server got.
    """
    session_logs.write_run(tmp_path, SESSION, [], live=True)
    sent: list[str] = []

    def start(route: Route) -> None:
        body = route.request.post_data_json
        assert body is not None
        sent.append(body["task"])
        route.fulfill(json={"ok": True, "session_id": SESSION})

    page.route("**/api/session/new", start)
    page.goto(f"http://127.0.0.1:{port}/#/")
    return page.get_by_role("textbox", name="Task or question"), sent


def _start(page: Page, box: Locator, press: str) -> None:
    """Type the task as an operator does, then press Enter in the box or the Start button."""
    box.click()
    page.keyboard.type(TASK)
    if press == "Enter":
        page.keyboard.press("Enter")
    else:
        page.get_by_role("button", name=press, exact=True).click()


@pytest.mark.parametrize("models", ["listed", "late"])
@pytest.mark.parametrize("press", ["Enter", "Start"])
def test_a_started_task_is_gone_from_the_box(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, press: str, models: str
) -> None:
    """The started task came back to the box, and the next question was sent joined to it.

    Chromium sends `change` for a focused box that leaves the page, and the model list can land
    after the start. Each saved the draft once more.
    """
    from playwright.sync_api import expect

    page, errors = open_page(port)
    lists: list[Route] = []
    if models == "late":
        page.route("**/api/model_routes?*", lists.append)
    box, sent = _open(page, port, tmp_path)
    mode = page.locator(".dock").get_by_role("combobox", name="mode", exact=True)
    mode.select_option("ask")
    _start(page, box, press)
    expect(page.locator(".card-conv")).to_be_visible()
    page.unroute("**/api/model_routes?*")
    for route in lists:
        with page.expect_response("**/api/model_routes?*"):
            route.continue_()
    page.go_back()
    expect(box).to_have_value("")
    expect(mode).to_have_value("run")
    page.reload()
    expect(box).to_have_value("")
    assert sent == [TASK]
    assert not errors


@pytest.mark.parametrize("press", ["Enter", "Start"])
def test_a_started_task_starts_once_while_the_sessions_page_loads(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, press: str
) -> None:
    """A second Enter before the session's page came started a second paid session."""
    from playwright.sync_api import expect

    page, errors = open_page(port)
    box, sent = _open(page, port, tmp_path)
    reads: list[Route] = []
    page.route(f"**/api/session/{SESSION}", reads.append)
    with page.expect_request(f"**/api/session/{SESSION}"):
        _start(page, box, press)
    page.keyboard.press("Enter")
    box.focus()
    page.keyboard.type(" Then")
    page.keyboard.press("Enter")
    page.wait_for_timeout(300)
    expect(box).to_have_value(TASK)
    assert sent == [TASK]
    page.unroute(f"**/api/session/{SESSION}")
    reads[0].continue_()
    expect(page.locator(".card-conv")).to_be_visible()
    expect(page.locator("#crumb")).to_be_focused()
    assert not errors


@pytest.mark.parametrize("answer", ["refused", "started"])
@pytest.mark.parametrize("press", ["Enter", "Start"])
def test_the_start_button_says_that_its_start_is_pending(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, press: str, answer: str
) -> None:
    """The button still read `Start`, only paler, for the seconds until the session opened."""
    from playwright.sync_api import expect

    page, _errors = open_page(port)
    box, _sent = _open(page, port, tmp_path)
    button = page.locator(".dock button.primary")
    starts: list[Route] = []
    page.route("**/api/session/new", starts.append)
    expect(button).to_have_text("Start")
    with page.expect_request("**/api/session/new"):
        _start(page, box, press)
    expect(button).to_have_text("Starting…")
    if answer == "refused":
        starts[0].fulfill(status=422, json={"error": "no model"})
        expect(page.locator(".toast.bad")).to_contain_text("no model")
    else:
        # The box waits for the session's page, and its button with it.
        reads: list[Route] = []
        page.route(f"**/api/session/{SESSION}", reads.append)
        with page.expect_request(f"**/api/session/{SESSION}"):
            starts[0].fulfill(json={"ok": True, "session_id": SESSION})
        expect(button).to_have_text("Starting…")
        page.unroute(f"**/api/session/{SESSION}")
        reads[0].continue_()
        expect(page.locator(".card-conv")).to_be_visible()
        page.go_back()
    expect(button).to_have_text("Start")


@pytest.mark.parametrize("press", ["Enter", "Start"])
def test_a_refused_start_keeps_its_task(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, press: str
) -> None:
    """The box takes text and a start again, and the task outlives a hop away."""
    from playwright.sync_api import expect

    page, _errors = open_page(port)
    box, sent = _open(page, port, tmp_path)
    page.route(
        "**/api/session/new", lambda r: r.fulfill(status=422, json={"error": "no model"}), times=1
    )
    _start(page, box, press)
    expect(page.locator(".toast.bad")).to_contain_text("no model")
    box.focus()
    page.keyboard.press("End")
    page.keyboard.type(" Then test it.")
    page.goto(f"http://127.0.0.1:{port}/#/machines")
    expect(page.get_by_role("button", name="Create machine")).to_be_visible()
    page.go_back()
    expect(box).to_have_value(f"{TASK} Then test it.")
    page.get_by_role("button", name="Start", exact=True).click()
    expect(page.locator(".card-conv")).to_be_visible()
    assert sent == [f"{TASK} Then test it."]
