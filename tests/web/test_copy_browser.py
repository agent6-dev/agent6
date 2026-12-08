# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Click to copy in the web UI: each kind copies its whole value and keeps the click it had.

Marked `browser`: Playwright's Chromium runs them, and they skip where it is not installed.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pytest

from tests.web import session_logs, test_review_evidence, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.browser
browser = test_web_browser.browser
open_page = test_web_browser.open_page
evidence = test_review_evidence.evidence


@pytest.fixture
def copy_page(
    open_page: Callable[[int], tuple[Page, list[str]]], evidence: tuple[int, dict[str, Any]]
) -> Page:
    port, _ = evidence
    page, _ = open_page(port)
    page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    return page


def clipboard(page: Page) -> str:
    return page.evaluate("navigator.clipboard.readText()")


def test_parent_hash_copies_without_opening_the_parent(
    copy_page: Page, evidence: tuple[int, dict[str, Any]]
) -> None:
    """The short parent chip opens the parent; the button beside it copies the full hash."""
    from playwright.sync_api import expect

    page = copy_page
    port, revs = evidence
    url = f"http://127.0.0.1:{port}/#/git/commit/"
    page.goto(url + revs["head"])
    chip = page.get_by_role("button", name=revs["base"][:7], exact=True)
    expect(chip).to_be_visible()
    copy = page.locator(".gd-meta").get_by_role("button", name="Copy commit hash", exact=True)
    copy.click()
    expect(page.locator('[aria-live="polite"] .toast')).to_have_text("Copied")
    assert clipboard(page) == revs["base"]
    expect(page).to_have_url(url + revs["head"])
    chip.click()
    expect(page.locator(".gd-sha")).to_have_text(revs["base"])
    page.locator(".gd-sha").click()
    assert clipboard(page) == revs["base"]


def test_a_conversation_commit_copies_its_full_hash(
    copy_page: Page, evidence: tuple[int, dict[str, Any]], tmp_path: pathlib.Path
) -> None:
    """The commit line shows 12 characters and copies the hash the journal holds."""
    from playwright.sync_api import expect

    page = copy_page
    port, revs = evidence
    rows = [{"type": "diff.updated", "sha": revs["head"], "patch": "diff --git a/x b/x\n"}]
    session_logs.write_run(tmp_path, "commits", rows)
    page.goto(f"http://127.0.0.1:{port}/#/session/commits")
    line = page.locator(".conv .s-commit")
    expect(line).to_contain_text(revs["head"][:12])
    line.click()
    assert clipboard(page) == revs["head"]


# Every element sequential focus navigation stops at, by its name.
_TAB_STOPS = """() => [...document.querySelectorAll(
    'a[href], button, input, select, textarea, summary, [tabindex]')]
  .filter(e => e.tabIndex >= 0 && !e.disabled && e.checkVisibility())
  .map(e => e.getAttribute('aria-label') || e.textContent.trim() || e.tagName)"""


def _tab_stops(page: Page, url: str, ready: str) -> list[str]:
    from playwright.sync_api import expect

    page.goto(url)
    expect(page.locator(ready).first).to_be_visible()
    return page.evaluate(_TAB_STOPS)


@pytest.mark.parametrize(
    ("route", "ready", "added"),
    [
        ("session/review-run", ".card-findings .finding", ["review-run"]),
        ("git/commit/{head}", ".gd-sha", ["{head}"]),
        ("files/{head}/new.txt", ".src .sl", []),
    ],
)
def test_copy_controls_add_only_the_stand_alone_tab_stops(
    open_page: Callable[[int], tuple[Page, list[str]]],
    evidence: tuple[int, dict[str, Any]],
    route: str,
    ready: str,
    added: list[str],
) -> None:
    """A tab stop per hash, id and path made a conversation of values slow to Tab through."""
    port, revs = evidence
    url = f"http://127.0.0.1:{port}/#/" + route.format(**revs)
    page, _ = open_page(port)
    plain, _ = open_page(port)
    plain.context.add_init_script("delete Navigator.prototype.clipboard")
    with_copy = _tab_stops(page, url, ready)
    without = _tab_stops(plain, url, ready)
    assert not plain.locator(".copy-text, .copy-button").count()
    extra = list(with_copy)
    for name in without:
        extra.remove(name)
    assert extra == [name.format(**revs) for name in added]


def test_session_id_copies_beside_the_row_that_opens_it(
    copy_page: Page, evidence: tuple[int, dict[str, Any]]
) -> None:
    """The copy button leaves the Sessions page in place; a click on the row still opens it."""
    from playwright.sync_api import expect

    page = copy_page
    port, _ = evidence
    page.goto(f"http://127.0.0.1:{port}/#/")
    row = page.locator(".item").filter(has_text="review-run")
    row.get_by_role("button", name="Copy session id", exact=True).click()
    assert clipboard(page) == "review-run"
    expect(page).to_have_url(f"http://127.0.0.1:{port}/#/")
    row.locator(".sub").first.click(position={"x": 2, "y": 2})
    expect(page).to_have_url(f"http://127.0.0.1:{port}/#/session/review-run")
    page.locator("header .crumb .copy-text").click()
    assert clipboard(page) == "review-run"


def test_finding_and_panel_ids_copy_and_resolve_still_opens_the_form(
    copy_page: Page, evidence: tuple[int, dict[str, Any]]
) -> None:
    """A finding's id, the merge line's ids and the panel's cut id copy their whole value."""
    from playwright.sync_api import expect

    page = copy_page
    port, _ = evidence
    page.goto(f"http://127.0.0.1:{port}/#/session/review-run")
    card = page.locator('.card-findings [data-finding="rename"]')
    card.get_by_role("button", name="rename", exact=True).click()
    assert clipboard(page) == "rename"
    merge = page.locator(".card-findings").get_by_text("Open block findings:")
    merge.get_by_role("button", name="delete", exact=True).click()
    assert clipboard(page) == "delete"
    panel = page.locator('.card-findings [title="Copy panel id"]').first
    whole = panel.locator("xpath=..").get_attribute("title")
    panel.click()
    assert whole and clipboard(page) == whole
    card.get_by_role("button", name="Resolve", exact=True).click()
    expect(card.get_by_label("Disposition")).to_be_visible()
