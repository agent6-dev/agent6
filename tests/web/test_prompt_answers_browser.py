# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A waiting prompt is answered with one click or key, whatever messages the page shows."""

from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pytest

from agent6.sessions import ipc_approvals
from tests.web import (
    captures,
    session_logs,
    test_children_browser,
    test_files_preview_browser,
    test_web_browser,
)

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page

pytestmark = pytest.mark.browser
browser = test_files_preview_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port

OpenPage = Callable[[int], tuple["Page", list[str]]]
append = test_children_browser.append
SIZES = pytest.mark.parametrize(
    ("width", "height"), [(1280, 800), (390, 844)], ids=["desktop", "phone"]
)

# Every message the page shows, by its text, from the page's start on.
HEAR = """window.said = [];
{ const hear = rs => rs.forEach(r => r.target.id === 'toasts'
    && r.addedNodes.forEach(n => said.push(n.textContent)));
  new MutationObserver(hear).observe(document, { childList: true, subtree: true }); }"""

# Once painted: each button that something covers at its centre or near a corner, and by what.
COVERED = """async buttons => {
  await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
  return buttons.map(b => {
    const r = b.getBoundingClientRect();
    const corners = [r.left + 6, r.right - 6].flatMap(x => [[x, r.top + 6], [x, r.bottom - 6]]);
    const points = [[r.x + r.width / 2, r.y + r.height / 2], ...corners];
    const over = points.map(p => document.elementFromPoint(...p)).find(hit => !b.contains(hit));
    return over === undefined ? '' : `${b.textContent} under ${over?.textContent || 'nothing'}`;
  }).filter(Boolean);
}"""


def _talk(calls: int = 60) -> list[dict[str, Any]]:
    """Return tool calls that fill the screen, so a prompt under them ends at the message box."""
    return [
        row
        for n in range(calls)
        for row in (
            {"type": "tool.call", "name": "read_file", "args_preview": {"path": f"f{n}.py"}},
            {"type": "tool.result", "name": "read_file", "ok": True, "summary": "1 byte"},
        )
    ]


def _approval(number: int) -> dict[str, Any]:
    """Return an `approval.prompt` row for one command, with every answer on offer."""
    return {
        "type": "approval.prompt",
        "id": f"approval-{number}",
        "prompt": f"Allow run_command: make check-{number}",
        "answers": ["yes", "no", "session", "session-deny"],
        "scope": ipc_approvals.COMMAND_SCOPE,
    }


def _allowed(number: int) -> dict[str, Any]:
    """Return the `approval.answer` row an Allow leaves."""
    return {
        "type": "approval.answer",
        "id": f"approval-{number}",
        "approved": True,
        "source": "frontend",
    }


def _question(text: str, *options: str, wait: bool = True) -> dict[str, Any]:
    """Return a `question.prompt` row for one question."""
    return {
        "type": "question.prompt",
        "id": "question-1",
        "questions": [{"question": text, "options": list(options)}],
        "wait": wait,
    }


def _covered(box: Locator) -> list[str]:
    """Return the box's buttons that something else covers."""
    return box.get_by_role("button").evaluate_all(COVERED)


def _open_sessions(
    open_page: OpenPage, port: int, width: int, height: int
) -> tuple[Page, list[str]]:
    """Open the Sessions page at a size."""
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": height})
    page.goto(f"http://127.0.0.1:{port}/#/")
    return page, errors


def _message(page: Page, text: str) -> Locator:
    """Return the message with this text, once the Sessions page's next poll raised it."""
    from playwright.sync_api import expect

    message = page.locator(".toast", has_text=text)
    expect(message).to_be_visible(timeout=10_000)
    return message


@SIZES
def test_the_next_prompt_shows_with_no_message_that_the_session_waits(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, width: int, height: int
) -> None:
    """`ID needs you` landed on the next prompt's buttons and stayed under a resting mouse."""
    from playwright.sync_api import expect

    rows = [*_talk(), _approval(1)]
    session = session_logs.write_run(tmp_path, "asks-AAA111", rows, live=True)
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": height})
    page.add_init_script(HEAR)
    page.goto(f"http://127.0.0.1:{port}/#/session/asks-AAA111")
    expect(page.locator(".card-conv .ci").last).to_be_in_viewport()
    box = page.locator(".prompt-box")
    with page.expect_response("**/approve") as sent:
        box.get_by_role("button", name="Allow", exact=True).click()
    assert sent.value.ok
    append(session, _allowed(1))
    expect(box).to_have_count(0)
    append(session, _approval(2))
    expect(box).to_contain_text("make check-2")
    captures.save(page, "next-prompt")
    assert _covered(box) == []
    assert page.evaluate("said") == []
    # What the message said to a screen reader, the prompt now says itself.
    expect(page.locator(".prompts")).to_have_attribute("aria-live", "polite")
    assert not errors


@SIZES
def test_a_message_on_another_session_stands_clear_of_a_prompts_buttons(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, width: int, height: int
) -> None:
    """A message the Sessions page raised came along to a waiting session, over its buttons.

    The message that this session waits goes, since its page shows the prompt.
    """
    from playwright.sync_api import expect

    asks = session_logs.write_run(tmp_path, "asks-AAA111", _talk(), live=True)
    other = session_logs.write_run(tmp_path, "other-BBB222", [], live=True)
    page, errors = _open_sessions(open_page, port, width, height)
    row = page.locator(".item").filter(has_text="asks-AAA111")
    expect(row).to_be_visible()
    append(asks, _approval(1))
    append(other, _approval(1))
    _message(page, "asks-AAA111 needs you")
    _message(page, "other-BBB222 needs you")
    row.locator("a.title").click()
    box = page.locator(".prompt-box")
    expect(page.locator(".card-conv .ci").last).to_be_in_viewport()
    said = page.locator(".toast").all_inner_texts()
    covered = _covered(box)
    captures.save(page, "another-session")
    assert said == ["other-BBB222 needs you"]
    assert covered == []
    assert not errors


@SIZES
def test_the_questions_page_takes_no_message_onto_its_forms(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, width: int, height: int
) -> None:
    """The Questions page kept the message that a session waits, over the last form in view.

    It drops the message only where it shows what the session waits on, never for a queued set.
    """
    from playwright.sync_api import expect

    for n in range(5):
        ask = _question(f"Which database for job {n}?", "PostgreSQL 17", "SQLite in WAL mode")
        session_logs.write_run(tmp_path, f"asked-{n}-AAA111", [ask], live=True)
    asks = session_logs.write_run(tmp_path, "asks-BBB222", [], live=True)
    other = session_logs.write_run(tmp_path, "other-CCC333", [], live=True)
    page, errors = _open_sessions(open_page, port, width, height)
    expect(page.locator(".item")).to_have_count(7)
    append(asks, _question("Which port?"))
    append(other, _question("Keep the cache?", wait=False), _approval(1))
    _message(page, "asks-BBB222 needs you")
    _message(page, "other-CCC333 needs you")
    page.get_by_role("link", name="Questions").click()
    forms = page.locator(".qset")
    expect(forms).to_have_count(7)
    said = page.locator(".toast").all_inner_texts()
    # The forms run past the screen's foot, where a message stood; below it nothing is hit.
    covered = [c for c in _covered(forms) if "needs you" in c]
    captures.save(page, "questions-page")
    assert said == ["other-CCC333 needs you"]
    assert covered == []
    assert not errors


@SIZES
def test_a_prompt_out_of_sight_still_raises_its_message(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, width: int, height: int
) -> None:
    """A reader up in the conversation, or in another widget on a phone, sees no prompt land."""
    from playwright.sync_api import expect

    session = session_logs.write_run(tmp_path, "asks-AAA111", _talk(), live=True)
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": height})
    page.goto(f"http://127.0.0.1:{port}/#/session/asks-AAA111")
    expect(page.locator(".card-conv .ci").last).to_be_in_viewport()
    if width == 390:
        page.get_by_role("button", name="Widgets", exact=True).click()
        page.locator(".wmenu").get_by_role("button", name="Budget", exact=True).click()
    else:
        page.locator(".conv-box").hover()
        page.mouse.wheel(0, -900)
        expect(page.locator(".card-conv .ci").last).not_to_be_in_viewport()
    append(session, _approval(1))
    expect(page.locator(".toast")).to_have_text("asks-AAA111 needs you")
    expect(page.locator(".prompt-box")).not_to_be_in_viewport()
    assert not errors
