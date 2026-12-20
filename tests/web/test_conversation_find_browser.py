"""The browser's text search can reveal folded conversation entries."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest

from tests.web import session_logs, test_files_preview_browser, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.browser
browser = test_files_preview_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port


def test_find_opens_a_collapsed_result(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """A collapsed long result removed the search target from the document."""
    from playwright.sync_api import expect

    rows = [
        {"type": "tool.call", "name": "run_command", "args_preview": {"argv": ["make"]}},
        {
            "type": "tool.result",
            "name": "run_command",
            "ok": True,
            "summary": "building " * 48 + "\noutput FindOnlyHere continued",
        },
        # Keep the target outside the tools drawer and event log.
        *(
            [
                {"type": "tool.call", "name": "read_file", "args_preview": {"path": "a"}},
                {"type": "tool.result", "name": "read_file", "ok": True, "summary": "OK"},
            ]
            * 101
        ),
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    session_logs.write_run(tmp_path, "find-AAA111", rows)
    page, errors = open_page(port)
    url = f"http://127.0.0.1:{port}/#/session/find-AAA111"
    # Only text-fragment navigation, not Ctrl+F, would reroute the session.
    page.add_init_script("window.addEventListener('hashchange', e => e.stopImmediatePropagation())")
    page.goto(url)
    item = page.locator(".card-conv .ci.exp").filter(
        has=page.locator(".s-call", has_text="run_command")
    )
    expect(item).to_have_attribute("title", "click to expand")
    head = item.get_by_role("button")
    assert "FindOnlyHere" not in item.inner_text()
    # A text fragment uses the browser's find-and-reveal path without driving browser chrome.
    page.goto(url + ":~:text=FindOnlyHere")
    expect(head).to_have_attribute("aria-expanded", "true")
    expect(item).to_have_attribute("title", "click to collapse")
    assert "FindOnlyHere" in item.inner_text()
    head.click()
    expect(head).to_have_attribute("aria-expanded", "false")
    page.get_by_role("button", name="detail: collapsed").click()
    expect(head).to_have_attribute("aria-expanded", "true")
    page.get_by_role("button", name="detail: expanded").click()
    expect(item).to_have_count(0)
    assert not errors


def test_find_reaches_live_text_and_respects_hidden_thinking(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """The live view discarded all but 1,600 characters and omitted collapsed thinking."""
    from playwright.sync_api import expect

    rows = [
        {"type": "model.call", "actor": "worker", "model": "m", "provider": "p"},
        {"type": "model.thinking_delta", "text": "EarlierThought " + "a " * 900},
        {"type": "model.text_delta", "text": "EarlierAnswer " + "b " * 900},
    ]
    session_logs.write_run(tmp_path, "live-AAA111", rows, live=True)
    page, errors = open_page(port)
    url = f"http://127.0.0.1:{port}/#/session/live-AAA111"
    # Only text-fragment navigation, not Ctrl+F, would reroute the session.
    page.add_init_script("window.addEventListener('hashchange', e => e.stopImmediatePropagation())")
    page.goto(url)
    live = page.locator(".card-conv .conv-live")
    expect(live).to_contain_text("EarlierAnswer")
    page.goto(url + ":~:text=EarlierThought")
    expect(live).to_contain_text("EarlierThought", use_inner_text=True)
    page.get_by_role("button", name="detail: collapsed").click()
    page.get_by_role("button", name="detail: expanded").click()
    expect(live).not_to_contain_text("EarlierThought")
    assert not errors


def test_a_frame_that_leaves_the_live_text_keeps_its_selection(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """Each stream frame replaced the live lines, dropping a selection and a find's reveal."""
    from playwright.sync_api import expect

    rows = [
        {"type": "model.call", "actor": "worker", "model": "m", "provider": "p"},
        {"type": "model.text_delta", "text": "LiveAnswer so far"},
    ]
    session = session_logs.write_run(tmp_path, "keep-AAA111", rows, live=True)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/keep-AAA111")
    live = page.locator(".card-conv .conv-live")
    expect(live).to_contain_text("LiveAnswer")
    live.select_text()
    node = {"title": "Check", "status": "pending", "parent_id": None, "children": ()}
    update = {"type": "graph.update", "nodes": {"0001": node}, "cursor": None}
    with (session / "logs.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(update) + "\n")
    # The frame that paints the task also repaints the live lines.
    expect(page.locator(".card-tasks .tree")).to_contain_text("Check")
    assert page.evaluate("getSelection().toString()") == "LiveAnswer so far"
    assert not errors
