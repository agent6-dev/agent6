"""Copy finding IDs from review notices in the conversation."""

from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest

from tests import review_helpers
from tests.web import session_logs, test_copy_browser, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.browser
browser = test_web_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port

_KEPT = "abcd" * 8
_FOLDED = "abcd" * 7 + "1234"


@pytest.fixture
def review_url(tmp_path: pathlib.Path, port: int) -> str:
    start, panel = review_helpers.panel_rows(warn=2)
    start["panel_id"] = panel["panel_id"] = "1234" * 8
    for observation, fid in zip(panel["findings"], (_KEPT, _FOLDED), strict=True):
        observation.update(panel_id=panel["panel_id"], finding_id=fid)
    prose = f"Finding {_KEPT} · example\nAlso reported: {_FOLDED} · example"
    panel["findings"][0]["finding"]["detail"] = prose
    panel["repeat_merge"] = dict(groups=[dict(kept=_KEPT, folded=[_FOLDED], reviewer_count=2)])
    resolved = dict(
        type="review.finding.resolved",
        request_id="resolve",
        finding_id=_FOLDED,
        resolution=dict(disposition="duplicate", duplicate_of=_KEPT, reason=prose),
    )
    session_logs.write_run(
        tmp_path, "findings", [start, panel, resolved, dict(type="steer.feedback", text=prose)]
    )
    return f"http://127.0.0.1:{port}/#/session/findings"


def test_only_review_ids_copy_the_full_value(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, review_url: str
) -> None:
    """Finding, folded and disposition IDs copy, but identical prose stays plain.

    Each ID showed in full; it shows its first 7 characters, as the Git page shows a commit.
    """
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    page.goto(review_url)
    conv = page.locator(".card-conv .conv:not(.conv-live)")
    expect(conv).to_contain_text("Panel 123412341234: complete")
    expect(conv).to_contain_text(f"Also reported: {_FOLDED[:7]} · warn")
    expect(conv).to_contain_text(f"resolved as duplicate (duplicate of {_KEPT[:7]})")
    buttons = conv.locator("button")
    ids = [_KEPT, _FOLDED, _FOLDED, _KEPT]
    expect(buttons).to_have_text([fid[:7] for fid in ids])
    for button, fid in zip(buttons.all(), ids, strict=True):
        expect(button).to_have_attribute("title", "Copy finding ID")
        button.click()
        expect(page.locator('[aria-live="polite"] .toast').last).to_have_text("Copied")
        assert test_copy_browser.clipboard(page) == fid
    buttons.nth(1).evaluate("e => { getSelection().selectAllChildren(e); e.click(); }")
    assert page.evaluate("getSelection().toString()") == _FOLDED[:7]
    assert test_copy_browser.clipboard(page) == _KEPT
    assert not errors


def test_finding_ids_stay_selectable_without_a_clipboard(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, review_url: str
) -> None:
    """Without the clipboard API, each ID's first 7 characters stay visible as plain text."""
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.add_init_script("delete Navigator.prototype.clipboard")
    page.goto(review_url)
    conv = page.locator(".card-conv .conv:not(.conv-live)")
    shown = [fid[:7] for fid in (_KEPT, _FOLDED, _FOLDED, _KEPT)]
    expect(conv.locator("span.s-finding-id")).to_have_text(shown)
    expect(conv.locator("button")).to_have_count(0)
    assert not errors
