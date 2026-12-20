from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest

from tests.unit import test_git_history
from tests.web import captures, test_files_preview_browser, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.browser
browser = test_files_preview_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port
OpenPage = Callable[[int], tuple["Page", list[str]]]


@pytest.mark.parametrize("width", [320, 390, 1440])
def test_graph_shows_distinct_subjects(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, width: int
) -> None:
    """The date and ref badges hid the words that distinguish two commits."""
    from playwright.sync_api import expect

    git = test_git_history._git
    git(tmp_path, "init", "-q", "-b", "main")
    targets = ["parser", "printer"]
    for target in targets:
        git(tmp_path, "checkout", "-b", "a-long-branch-for-" + target)
        git(tmp_path, "commit", "--allow-empty", "-m", "Update " + target)
        git(tmp_path, "tag", target)
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(f"http://127.0.0.1:{port}/#/git")
    rows = page.locator(".gc-entry")
    expect(rows).to_have_count(2)
    assert page.context.browser
    captures.save(page, "graph-" + page.context.browser.browser_type.name)
    for target in targets:
        entry = rows.filter(has_text="Update " + target)
        expect(entry.locator(".gc-columns")).to_be_visible()
        expect(entry.locator(".gc-sha")).to_be_visible()
        expect(entry.locator(".copy-button")).to_be_visible()
        text = entry.locator(".gc-text")
        expect(text).to_be_visible()
        assert text.evaluate(
            "e => e.getBoundingClientRect().right <= e.parentElement.getBoundingClientRect().right"
        )
    if width == 1440:
        expect(rows.first.locator(".gc-author")).to_be_visible()
        expect(rows.first.locator(".gc-when")).to_be_visible()
        for column, edge in ((".gc-subj", "left"), (".gc-sha", "right"), (".copy-button", "left")):
            positions = rows.locator(column).evaluate_all(
                "(es, edge) => es.map(e => e.getBoundingClientRect()[edge])", edge
            )
            assert len(set(positions)) == 1
    page.get_by_role("button", name="a-long-branch-for-parser, parser, Update parser").click()
    expect(page.locator(".gd-subject")).to_contain_text("Update parser")
    assert not errors
