# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A message typed and not sent is still in its box after a reload."""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING

import pytest

from agent6.sessions import ipc_steer
from tests.web import (
    session_logs,
    test_children_browser,
    test_kept_boxes_browser,
    test_machine_browser,
    test_web_browser,
)

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page, Route

pytestmark = pytest.mark.browser
browser = test_web_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port
family = test_children_browser.family

OpenPage = test_kept_boxes_browser.OpenPage
CHILD, PARENT = test_children_browser.CHILD, test_children_browser.PARENT
TEXT = "Check doubled quotes too."


def _box(page: Page) -> Locator:
    """Open the live child's row on its parent's page and return its Message box."""
    return test_kept_boxes_browser._child_row(page).get_by_role("textbox", name="Message")


def _own_box(page: Page, port: int) -> Locator:
    """Open the child's own page and return its message box."""
    page.goto(f"http://127.0.0.1:{port}/#/session/{CHILD}")
    return page.locator(".composer.dock textarea")


def test_a_childs_message_outlives_a_reload_and_is_in_its_own_box(
    open_page: OpenPage, family: tuple[int, pathlib.Path]
) -> None:
    """The recalled text takes no focus, and a send leaves none of it in either box."""
    from playwright.sync_api import expect

    port, child = family
    page, errors = test_kept_boxes_browser._open(open_page, port, f"session/{PARENT}")
    _box(page).press_sequentially(TEXT)
    page.reload()
    entry = _box(page)
    expect(entry).to_have_value(TEXT)
    expect(entry).not_to_be_focused()
    expect(_own_box(page, port)).to_have_value(TEXT)

    page.goto(f"http://127.0.0.1:{port}/#/session/{PARENT}")
    entry = _box(page)
    expect(entry).to_have_value(TEXT)
    entry.press("Control+Enter")
    expect(entry).to_have_value("")
    assert (child / ipc_steer.STEER_ANSWER_FILE).read_text().strip() == TEXT
    page.reload()
    expect(_box(page)).to_have_value("")
    expect(_own_box(page, port)).to_have_value("")
    assert not errors


def test_a_childs_message_keeps_its_draft_through_a_failed_send_and_newer_text(
    open_page: OpenPage, family: tuple[int, pathlib.Path]
) -> None:
    """Text typed while the send is under way is not what was sent."""
    from playwright.sync_api import expect

    port, _child = family
    page, _errors = test_kept_boxes_browser._open(open_page, port, f"session/{PARENT}")
    held: list[Route] = []
    page.route(f"**/{CHILD}/steer", held.append)
    entry = _box(page)
    entry.press_sequentially(TEXT)
    for number, (status, more) in enumerate([(503, ""), (200, " And tabs.")], 1):
        entry.press("Control+Enter")
        while len(held) < number:
            page.wait_for_timeout(20)
        entry.press("End")
        entry.press_sequentially(more)
        held[-1].fulfill(status=status, json={"ok": status == 200, "message": "x", "error": "x"})
        expect(page.locator(".toast")).to_have_count(number)
        expect(entry).to_have_value(TEXT + more)
    page.reload()
    expect(_box(page)).to_have_value(TEXT + " And tabs.")


def test_a_recalled_draft_brings_no_box_to_a_child_that_ended(
    open_page: OpenPage, family: tuple[int, pathlib.Path]
) -> None:
    """Its text is in the child's own message box."""
    from playwright.sync_api import expect

    port, child = family
    page, _errors = test_kept_boxes_browser._open(open_page, port, f"session/{PARENT}")
    _box(page).press_sequentially(TEXT)
    test_kept_boxes_browser._end_child(child)
    page.reload()
    row = test_kept_boxes_browser._child_row(page)
    expect(row.locator(".plan")).not_to_be_empty()
    expect(row.get_by_role("textbox")).to_have_count(0)
    expect(_own_box(page, port)).to_have_value(TEXT)


@pytest.mark.parametrize("verb", ["Steer", "Message"])
def test_a_machines_message_outlives_a_reload(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, verb: str
) -> None:
    """The recalled text takes no focus; a refused send keeps it and a taken one leaves none."""
    from playwright.sync_api import expect

    talk = test_machine_browser._talk(1)
    test_machine_browser._machine(
        tmp_path, "typing", test_machine_browser.LOOP, [], talk, alive=True
    )
    page, _errors = test_kept_boxes_browser._open(open_page, port, "machine/typing")
    entry = page.get_by_role("textbox", name="Message to the machine")
    entry.press_sequentially(TEXT)
    page.reload()
    expect(entry).to_have_value(TEXT)
    expect(entry).not_to_be_focused()

    held: list[Route] = []
    page.route("**/api/machine/typing/*", held.append)
    # A live agent state refuses a poke, so the page dims Message: the click is the page's own code.
    send = page.locator(".composer.dock").get_by_role("button", name=verb, exact=True)
    # The third send takes what the second left: the text typed while it was under way.
    sends = [(503, "", "refused"), (200, " And tabs.", "sent"), (200, "", "sent")]
    for number, (status, more, said) in enumerate(sends, 1):
        send.evaluate("button => { button.disabled = false; button.click(); }")
        while len(held) < number:
            page.wait_for_timeout(20)
        entry.press("End")
        entry.press_sequentially(more)
        held[-1].fulfill(status=status, json={"ok": status == 200, "error": "refused"})
        expect(page.locator(".toast").filter(has_text=said).first).to_be_visible()
        expect(entry).to_have_value("" if number == 3 else TEXT + more)
    page.unroute("**/api/machine/typing/*")
    page.reload()
    expect(entry).to_be_editable()
    expect(entry).to_have_value("")


@pytest.mark.parametrize("where", ["session", "questions", "machine"])
def test_a_typed_answer_outlives_a_reload(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, where: str
) -> None:
    """The server keeps a question's draft, on each page that shows the question."""
    from playwright.sync_api import expect

    question = test_kept_boxes_browser._ask(1, "Which database?", "sqlite")
    if where == "machine":
        talk = [*test_machine_browser._talk(1), question]
        test_machine_browser._machine(
            tmp_path, "asking", test_machine_browser.LOOP, [], talk, alive=True
        )
        path = "machine/asking"
    else:
        session_logs.write_run(tmp_path, "typing-AAA111", [question], live=True)
        path = "session/typing-AAA111" if where == "session" else "questions"
    page, errors = test_kept_boxes_browser._open(open_page, port, path)
    field = page.get_by_role("textbox", name="Which database?")
    field.press_sequentially("Postgres, if the")
    expect(page.get_by_text("Draft saved", exact=True)).to_be_visible()
    page.reload()
    expect(field).to_have_value("Postgres, if the")
    assert not errors
