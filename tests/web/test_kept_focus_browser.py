# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Allow, Send and Save leave the keyboard focus where the operator works.

Each disabled the button that held it, which drops the focus to the page.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest

from agent6.sessions import ipc_approvals
from tests.web import (
    geometry,
    session_logs,
    test_children_browser,
    test_files_edit,
    test_files_preview_browser,
    test_kept_boxes_browser,
    test_prompt_answers_browser,
    test_web_browser,
)

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page, Route

pytestmark = pytest.mark.browser
browser = test_files_preview_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port
served = test_files_edit.served
family = test_children_browser.family

OpenPage = Callable[[int], tuple["Page", list[str]]]
append = test_children_browser.append
approval = test_prompt_answers_browser._approval
allowed = test_prompt_answers_browser._allowed
question = test_prompt_answers_browser._question
ON_PAGE = "document.activeElement === document.body"
WRITES = "**/api/files/text"  # a read names its path in a query


def _press_twice(page: Page, button: Locator, url: str) -> Route:
    """Press Enter on a button, then again while its request is held, and return the one request.

    The button holds the focus and reads disabled meanwhile.
    """
    from playwright.sync_api import expect

    sent: list[Route] = []

    def hold_the_first(route: Route) -> None:
        sent.append(route)
        if len(sent) > 1:
            route.continue_()

    page.route(url, hold_the_first)
    button.focus()
    with page.expect_request(url):
        page.keyboard.press("Enter")
    expect(button).to_be_focused()
    expect(button).to_be_disabled()
    page.keyboard.press("Enter")
    page.wait_for_timeout(200)
    assert len(sent) == 1
    return sent[0]


def test_allow_keeps_its_place_for_the_next_prompt(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """One Tab after Allow reaches the next prompt's Allow, past a queued question's form.

    The next prompt lands by itself and takes no focus, so a repeated Enter answers nothing.
    """
    from playwright.sync_api import expect

    rows = [question("Which port?", wait=False), approval(1)]
    session = session_logs.write_run(tmp_path, "asks-AAA111", rows, live=True)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/asks-AAA111")
    prompts = page.locator(".prompts")
    allow = prompts.get_by_role("button", name="Allow", exact=True)
    request = _press_twice(page, allow, "**/approve")
    before = prompts.get_by_text("Which port?").bounding_box()
    with page.expect_response("**/approve"):
        request.continue_()
    page.wait_for_timeout(
        100
    )  # past the reply: a frame takes the box, and until then it takes nothing
    expect(allow).to_be_disabled()
    expect(allow).to_be_focused()
    append(session, allowed(1))
    expect(allow).to_have_count(0)
    # A window that loses the focus tells the element that holds it, and gives it back later.
    page.evaluate("document.activeElement.dispatchEvent(new FocusEvent('blur'))")
    assert not page.evaluate(ON_PAGE)
    append(session, approval(2))
    expect(allow).to_be_visible()
    assert not page.evaluate(ON_PAGE)
    assert prompts.get_by_text("Which port?").bounding_box() == before
    first, second = geometry.boxes(*prompts.locator(".prompt-box").all())
    assert round(second["y"] - first["y"] - first["height"]) == 10
    page.keyboard.press("Enter")
    page.keyboard.press("Tab")
    expect(allow).to_be_focused()
    assert not ipc_approvals.answer_written(session, "approval-2")
    page.keyboard.press("Shift+Tab")
    expect(prompts.get_by_role("button", name="Send", exact=True)).to_be_focused()
    assert prompts.locator(":scope > *").count() == 2
    assert not errors


def test_a_prompt_that_lands_leaves_the_focus_in_the_message_box(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """Typing goes on in the message box while prompts come and go."""
    from playwright.sync_api import expect

    session = session_logs.write_run(tmp_path, "types-AAA111", [], live=True)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/types-AAA111")
    entry = page.get_by_role("textbox", name="Message to the session")
    entry.click()
    page.keyboard.type("Use ")
    append(session, approval(1))
    expect(page.locator(".prompt-box")).to_be_visible()
    page.keyboard.type("the ")
    append(session, allowed(1), question("Which port?"))
    expect(page.get_by_role("textbox", name="Which port?")).to_be_visible()
    page.keyboard.type("cache.")
    expect(entry).to_have_value("Use the cache.")
    assert not errors


def test_a_refused_answer_leaves_the_focus_on_its_button(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The button takes the next press, too. The last prompt leaves no gap where it stood."""
    from playwright.sync_api import expect

    session = session_logs.write_run(tmp_path, "asks-AAA111", [approval(1)], live=True)
    page, _errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/asks-AAA111")
    allow = page.get_by_role("button", name="Allow", exact=True)
    request = _press_twice(page, allow, "**/approve")
    request.fulfill(status=500, json={"error": "disk full"})
    expect(page.locator(".toast.bad")).to_contain_text("disk full")
    expect(allow).to_be_enabled()
    expect(allow).to_be_focused()
    with page.expect_response("**/approve") as sent:
        page.keyboard.press("Enter")
    assert sent.value.ok
    append(session, allowed(1))
    expect(allow).to_have_count(0)
    expect(page.locator(".prompts")).to_have_css("margin-top", "0px")


@pytest.mark.parametrize("where", ["session/two-BBB222", "questions"], ids=["run", "questions"])
def test_send_keeps_its_place_between_the_forms(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, where: str
) -> None:
    """The answer stays in its field while it is on its way, and Tab goes on to the next form."""
    from playwright.sync_api import expect

    asked = ["Which host?", "Which port?", "Which user?"]
    if where == "questions":
        for n, text in enumerate(asked):
            rows = [{**question(text), "ts": 1797930000.0 + n}]
            session_logs.write_run(tmp_path, f"asked-{n}-AAA111", rows, live=True)
        answers = "asked-1-AAA111"
    else:
        rows = [question(text, number=n) for n, text in enumerate(asked)]
        session_logs.write_run(tmp_path, "two-BBB222", rows, live=True)
        answers = "two-BBB222"
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/{where}")
    boxes = page.locator(".prompt-box")
    expect(boxes).to_have_count(3)
    box = boxes.filter(has=page.get_by_role("textbox", name="Which port?"))
    field = box.get_by_role("textbox")
    field.fill("8080")
    send = box.get_by_role("button", name="Send", exact=True)
    request = _press_twice(page, send, "**/answer")
    field.focus()
    page.keyboard.type("1")
    expect(field).to_have_value("8080")
    send.focus()
    with page.expect_response(f"**/{answers}/answer"):
        request.continue_()
    expect(boxes).to_have_count(2)
    assert not page.evaluate(ON_PAGE)
    page.keyboard.press("Tab")
    after = page.get_by_role("textbox", name="Which user?")
    if where == "questions":
        expect(page.get_by_role("link", name="asked-2-AAA111")).to_be_focused()
        page.keyboard.press("Tab")
    expect(after).to_be_focused()
    assert not errors


@pytest.mark.parametrize("ends", [False, True], ids=["runs", "ends"])
def test_send_to_a_child_keeps_the_focus(
    open_page: OpenPage, family: tuple[int, pathlib.Path], ends: bool
) -> None:
    """A second message is Shift+Tab away from the first one's Send.

    A child that ends while the message is on its way closes the box, and the reply leaves it so.
    """
    from playwright.sync_api import expect

    served_port, child = family
    page, errors = open_page(served_port)
    page.goto(f"http://127.0.0.1:{served_port}/#/session/{test_children_browser.PARENT}")
    card = page.locator(".drawer details.card-children")
    card.locator(":scope > summary").click()
    link = page.get_by_role("link", name=test_children_browser.CHILD, include_hidden=True)
    row = card.locator(".child-row").filter(has=link)
    row.locator(":scope > summary").click()
    entry = row.get_by_role("textbox", name="Message")
    entry.fill("Go on.")
    send = row.get_by_role("button", name="Send", exact=True)
    request = _press_twice(page, send, "**/steer")
    if ends:
        append(child, {"type": "session.stop", "reason": "steer_abort"})
        expect(row.get_by_role("status")).to_have_text(test_kept_boxes_browser.ENDED)
        request.fulfill(json={"message": "message sent"})
        expect(page.locator(".toast")).to_contain_text("message sent")
        expect(entry).to_be_focused()
        expect(send).to_be_disabled()
        return
    with page.expect_response("**/steer"):
        request.continue_()
    expect(entry).to_have_value("")
    expect(send).to_be_enabled()
    expect(send).to_be_focused()
    assert not errors


def _open_plan(
    open_page: OpenPage, served: tuple[pathlib.Path, int], text: str
) -> tuple[Page, pathlib.Path]:
    """Open the working tree's plan.md, holding this text, on the Files page."""
    repo, served_port = served
    (repo / "plan.md").write_text(text, encoding="utf-8")
    page, _errors = open_page(served_port)
    page.goto(f"http://127.0.0.1:{served_port}/#/files/WORKTREE/plan.md")
    return page, repo / "plan.md"


def test_saving_a_file_leaves_the_focus_on_save_then_on_edit(
    open_page: OpenPage, served: tuple[pathlib.Path, int]
) -> None:
    """The file view is drawn anew after a save, with an Edit button of its own."""
    from playwright.sync_api import expect

    page, path = _open_plan(open_page, served, "# Plan\n")
    edit = page.get_by_role("button", name="Edit…", exact=True)
    edit.click()
    dialog = page.get_by_role("dialog", name="Edit plan.md")
    editor = dialog.get_by_role("textbox", name="File text", exact=True)
    expect(editor).to_have_value("# Plan\n")
    editor.fill("# Mine\n")
    save = dialog.get_by_role("button", name="Save", exact=True)
    request = _press_twice(page, save, WRITES)
    request.fulfill(status=500, json={"error": "disk full"})
    expect(dialog.locator("p.err")).to_have_text("disk full")
    expect(save).to_be_enabled()
    expect(save).to_be_focused()
    page.keyboard.press("Enter")
    expect(dialog).to_have_count(0)
    expect(edit).to_be_focused()
    assert path.read_text() == "# Mine\n"


def test_an_overwrite_refused_again_puts_the_focus_on_the_new_disk_version(
    open_page: OpenPage, served: tuple[pathlib.Path, int]
) -> None:
    """A repeated Enter on Overwrite would replace a version that nobody has read."""
    from playwright.sync_api import expect

    page, path = _open_plan(open_page, served, "# Plan\n")
    page.get_by_role("button", name="Edit…", exact=True).click()
    dialog = page.get_by_role("dialog", name="Edit plan.md")
    editor = dialog.get_by_role("textbox", name="File text", exact=True)
    expect(editor).to_have_value("# Plan\n")
    editor.fill("# Mine\n")
    path.write_text("# First\n")
    dialog.get_by_role("button", name="Save", exact=True).focus()
    page.keyboard.press("Enter")
    disk = dialog.get_by_role("textbox", name="Disk version")
    expect(disk).to_have_value("# First\n")
    expect(disk).to_be_focused()
    path.write_text("# Second\n")
    overwrite = dialog.get_by_role("button", name="Overwrite with mine", exact=True)
    request = _press_twice(page, overwrite, WRITES)
    dialog.get_by_role("button", name="Load new file", exact=True).focus()
    page.keyboard.press("Enter")
    expect(editor).to_have_value("# Mine\n")
    overwrite.focus()
    request.continue_()
    expect(disk).to_have_value("# Second\n")
    expect(disk).to_be_focused()
    page.keyboard.press("Enter")
    assert path.read_text() == "# Second\n"


def test_saving_a_checkbox_leaves_the_focus_on_save_then_on_rendered(
    open_page: OpenPage, served: tuple[pathlib.Path, int]
) -> None:
    """The preview that held the checkbox is drawn anew, under the button that shows it."""
    from playwright.sync_api import expect

    page, path = _open_plan(open_page, served, "- [ ] Review\n")
    page.frame_locator(".files-preview iframe").get_by_role("checkbox").click()
    dialog = page.get_by_role("dialog", name="Save checkbox change?")
    save = dialog.get_by_role("button", name="Save", exact=True)
    request = _press_twice(page, save, WRITES)
    request.fulfill(status=500, json={"error": "disk full"})
    expect(dialog.locator("p.err")).to_have_text("disk full")
    expect(save).to_be_enabled()
    expect(save).to_be_focused()
    page.keyboard.press("Enter")
    expect(dialog).to_have_count(0)
    expect(page.get_by_role("button", name="Rendered", exact=True)).to_be_focused()
    assert path.read_text() == "- [x] Review\n"
