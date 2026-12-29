# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The Git page driven in a browser: its layout, rows, keyboard, focus and waiting states."""

from __future__ import annotations

import itertools
import os
import pathlib
import re
from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest

from agent6.sessions import process
from agent6.ui.web import git_model
from tests.unit.test_git_history import _git
from tests.web import session_logs, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Page, Route

pytestmark = pytest.mark.browser
browser = test_web_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port
git_port = test_web_browser.git_port
dirty_git_port = test_web_browser.dirty_git_port

OpenPage = Callable[[int], tuple["Page", list[str]]]
# A computed style the Open in Files link shares with the mini buttons beside it.
SKIN = """e => { const s = getComputedStyle(e);
  return [s.color, s.backgroundColor, s.borderTopColor, s.borderTopLeftRadius, s.fontSize,
    Math.round(e.getBoundingClientRect().height)]; }"""


def _held(page: Page, pattern: str) -> list[Route]:
    """Hold every request matching `pattern` until the test continues it."""
    held: list[Route] = []

    def hold(route: Route) -> None:
        held.append(route)

    page.route(pattern, hold)
    return held


def _first(page: Page, held: list[Route]) -> Route:
    """Wait for the first held request to arrive."""
    while not held:
        page.wait_for_timeout(50)
    return held[0]


def _default_font(page: Page, px: int) -> None:
    """Set Chromium's default font size, as a reader's browser setting does."""
    cdp = page.context.new_cdp_session(page)
    cdp.send("Page.enable")
    cdp.send("Page.setFontSizes", {"fontSizes": {"standard": px, "fixed": round(px * 13 / 16)}})


def _long_history(path: pathlib.Path) -> str:
    """Add twenty empty commits, then one that adds forty files; return the last one's sha."""
    for n in range(20):
        _git(path, "commit", "-q", "--allow-empty", "-m", f"empty {n}")
    for n in range(40):
        (path / f"f{n:02d}.txt").write_text(f"{n}\n", encoding="utf-8")
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", "forty files")
    return _git(path, "rev-parse", "HEAD")


def test_a_graph_row_shows_its_first_ref_and_counts_the_rest(
    open_page: OpenPage, git_port: int, tmp_path: pathlib.Path
) -> None:
    """A row's ref badges hid its subject; one badge in git's order hid HEAD's branch.

    The row shows HEAD's ref, else a branch, a remote-tracking branch, a tag, an agent6 ref.
    """
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")

    def badges(subject: str) -> tuple[list[str], str | None]:
        row = page.locator(".gc-row", has_text=subject)
        return row.locator(".gref").all_inner_texts(), row.locator(".more").get_attribute("title")

    page.locator(".gc-row").first.wait_for()
    assert badges("merge feature") == (["main", "+2"], "origin/main, v2")
    assert badges("feature: rename") == (["feature", "+1"], "agent6/run-1/head")
    _git(tmp_path, "checkout", "-q", "-b", "topic")  # HEAD on a branch git lists after main
    page.reload()
    page.locator(".gc-row").first.wait_for()
    assert badges("merge feature") == (["topic", "+3"], "main, origin/main, v2")
    assert errors == [], errors


def test_a_narrow_graph_rows_badge_leaves_its_subject_room(
    open_page: OpenPage, git_port: int, tmp_path: pathlib.Path
) -> None:
    """At 820px a long branch name and the ref count left a row's subject 20px of its column."""
    _git(tmp_path, "branch", "a-long-descriptive-branch-name", "feature")
    page, errors = open_page(git_port)
    page.set_viewport_size({"width": 820, "height": 1180})
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    row = page.locator(".gc-row", has_text="feature: rename")
    shown, column = row.evaluate(
        "r => { const s = r.querySelector('.gc-subj').getBoundingClientRect();"
        " return [s.right - r.querySelector('.gc-text').getBoundingClientRect().left, s.width]; }"
    )
    assert shown >= column / 3, (shown, column)
    assert errors == [], errors


def test_arrow_keys_move_between_graph_rows_and_tab_stops_at_one(
    open_page: OpenPage, git_port: int
) -> None:
    """Arrow keys scrolled the graph under a focused row, and every row was a tab stop.

    A row's name lists the refs, subject, author and date it shows; its columns are hidden.
    """
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    rows = page.locator(".gc-row")
    rows.first.wait_for()
    expect(page.locator(".git-graph .gc-row[tabindex='0']")).to_have_count(1)
    rows.first.focus()
    page.keyboard.press("ArrowDown")
    expect(rows.nth(1)).to_be_focused()
    page.keyboard.press("End")
    expect(rows.last).to_be_focused()
    page.keyboard.press("Home")
    expect(rows.first).to_be_focused()
    expect(page.locator(".git-graph .gc-row[tabindex='0']")).to_have_count(1)
    # HEAD is the merge, where main, origin/main and v2 point.
    name = rows.first.get_attribute("aria-label") or ""
    assert name.startswith("main, origin/main, v2, merge feature, "), name
    assert rows.first.locator("svg").get_attribute("aria-hidden") == "true"
    assert errors == [], errors


# A view of the Git page, a row in it, and the address the row opens. SHA is the merge's.
LINKED_ROWS = [
    pytest.param("", ".gc-row[data-sha='SHA']", "/commit/SHA", id="a commit"),
    pytest.param("", ".gc-wt", "/worktree", id="the working tree"),
    pytest.param(
        "/commit/SHA",
        ".gf[data-path='b.txt'] .gf-open",
        "/commit/SHA?path=b.txt",
        id="a commit's file",
    ),
    pytest.param(
        "/worktree",
        ".gf[data-path='dir/g.txt'] .gf-open",
        "/worktree?path=dir%2Fg.txt",
        id="a working-tree file",
    ),
    pytest.param(
        "/compare/v1..v2",
        ".gf[data-path='b.txt'] .gf-open",
        "/compare/v1..v2?path=b.txt",
        id="a comparison's file",
    ),
]


@pytest.mark.parametrize("files", ["list", "tree"])
@pytest.mark.parametrize(("view", "row", "address"), LINKED_ROWS)
def test_a_row_opens_in_a_new_tab_as_a_link_does(
    open_page: OpenPage,
    dirty_git_port: int,
    tmp_path: pathlib.Path,
    view: str,
    row: str,
    address: str,
    files: str,
) -> None:
    """Ctrl+click opened the row in the same tab, and a middle click did nothing."""
    from playwright.sync_api import expect

    sha = _git(tmp_path, "rev-parse", "HEAD")
    view, row, address = (text.replace("SHA", sha) for text in (view, row, address))
    git = f"http://127.0.0.1:{dirty_git_port}/#/git"
    page, errors = open_page(dirty_git_port)
    page.add_init_script(f"localStorage.setItem('a6-files-view', '{files}')")
    page.goto(git + view)
    link = page.locator(row)
    expect(link).to_have_role("link")
    clicks: tuple[Callable[[], None], ...] = (
        lambda: link.click(modifiers=["ControlOrMeta"]),
        lambda: link.click(button="middle"),
    )
    for click in clicks:
        with page.context.expect_page() as opened:
            click()
        expect(opened.value).to_have_url(git + address)
        opened.value.close()
        expect(page).to_have_url(git + view)
        expect(page.locator(".git-diff-head")).to_have_count(0)
        opens_a_row = view.startswith(("/commit", "/worktree"))
        expect(page.locator(".gc-row[aria-current]")).to_have_count(int(opens_a_row))
    assert errors == [], errors


@pytest.mark.parametrize("key", ["Enter", "Space"])
@pytest.mark.parametrize(("view", "row", "address"), LINKED_ROWS)
def test_enter_and_space_open_a_row_in_place(
    open_page: OpenPage,
    dirty_git_port: int,
    tmp_path: pathlib.Path,
    view: str,
    row: str,
    address: str,
    key: str,
) -> None:
    """A link takes Enter by itself; the page scrolls on Space unless the row takes it."""
    from playwright.sync_api import expect

    sha = _git(tmp_path, "rev-parse", "HEAD")
    view, row, address = (text.replace("SHA", sha) for text in (view, row, address))
    git = f"http://127.0.0.1:{dirty_git_port}/#/git"
    page, errors = open_page(dirty_git_port)
    page.goto(git + view)
    graph = page.locator(".git-graph").element_handle()
    page.locator(row).focus()
    page.keyboard.press(key)
    expect(page).to_have_url(git + address)
    shown = page.locator(".git-diff-head" if "path=" in address else ".git-side-head")
    expect(shown).to_be_visible()
    assert graph.evaluate("g => g.isConnected")  # the page was not built anew
    assert len(page.context.pages) == 1
    assert errors == [], errors


def test_a_row_that_is_a_link_looks_like_a_row(open_page: OpenPage, dirty_git_port: int) -> None:
    """A link takes the accent colour, and a focus ring outside its box, which the graph clips."""
    page, errors = open_page(dirty_git_port)
    page.goto(f"http://127.0.0.1:{dirty_git_port}/#/git/worktree")
    page.wait_for_selector(".git-side .gf")
    text = page.evaluate("getComputedStyle(document.body).color")
    look = """r => { const s = getComputedStyle(r);
      return [s.color, s.textDecorationLine, s.cursor, r.getBoundingClientRect().height]; }"""
    for row, height in ((page.locator(".gc-row").nth(1), 30), (page.locator(".gc-wt"), 30)):
        row.hover()
        assert row.evaluate(look) == [text, "none", "pointer", height]
    link = page.locator(".git-side .gf-open").first
    link.hover()
    assert link.evaluate(look)[:3] == [text, "none", "pointer"]
    page.keyboard.press("Shift")  # a key first, so the focus below is a keyboard user's
    page.locator(".gc-row").nth(1).focus()
    ring = "getComputedStyle(document.activeElement).outlineOffset"
    assert page.evaluate(ring) == "-2px"
    assert errors == [], errors


def test_arrow_keys_keep_a_phones_rows_in_view(
    open_page: OpenPage, git_port: int, tmp_path: pathlib.Path
) -> None:
    """On a phone End and Home left the focused graph row under the tab bar or the top bar.

    A file row scrolled its button into view and left the rest of the row and its ring outside.
    """
    sha = _long_history(tmp_path)
    page, errors = open_page(git_port)
    page.set_viewport_size({"width": 390, "height": 600})
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    box = (
        "e => { const r = (e.closest('.gf') || e).getBoundingClientRect();"
        " return [r.top, r.bottom]; }"
    )
    top = page.locator("header").evaluate("e => e.getBoundingClientRect().bottom")
    bottom = page.locator("nav.tabs").evaluate("e => e.getBoundingClientRect().top")
    rows = page.locator(".gc-row")
    rows.first.focus()
    page.keyboard.press("End")
    assert rows.last.evaluate(box)[1] <= bottom
    page.keyboard.press("Home")
    assert rows.first.evaluate(box)[0] >= top
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/{sha}")
    files = page.locator(".git-side .gf-open")
    files.first.focus()
    page.keyboard.press("End")
    side = page.locator(".git-side").evaluate("e => e.getBoundingClientRect().bottom")
    assert files.last.evaluate(box)[1] <= side
    assert errors == [], errors


def test_a_working_tree_rows_buttons_sit_beside_its_path_not_inside_a_button(
    open_page: OpenPage, dirty_git_port: int
) -> None:
    """A working-tree row was a button holding Stage, Unstage and Discard: nested controls."""
    from playwright.sync_api import expect

    page, errors = open_page(dirty_git_port)
    page.goto(f"http://127.0.0.1:{dirty_git_port}/#/git/worktree")
    row = page.locator(".git-side .gf[data-path='b.txt']")
    row.get_by_role("button", name="Stage", exact=True).wait_for()
    expect(page.locator(".git-side :is(a, [role=button]) button")).to_have_count(0)
    expect(row.get_by_role("link", name="modified b.txt", exact=True)).to_have_count(1)
    row.click(position={"x": 4, "y": 4})  # the row's corner, away from the path
    page.wait_for_selector(".git-diff .diff")
    assert errors == [], errors


def test_the_file_steps_and_rows_are_named_in_words(open_page: OpenPage, git_port: int) -> None:
    """Previous and next file were named by glyphs, and a file row by a letter read twice."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/main")
    renamed = page.get_by_role("link", name="renamed b.txt from a.txt", exact=True)
    expect(renamed).to_be_visible()
    expect(page.get_by_role("link", name="modified img.bin", exact=True)).to_be_visible()
    hidden = "ms => ms.map(m => m.closest('[aria-hidden=true]') !== null)"
    assert page.locator(".git-side .gf .gf-st").evaluate_all(hidden) == [True, True]
    renamed.click()
    expect(page.get_by_role("button", name="Previous file", exact=True)).to_be_disabled()
    expect(page.get_by_role("button", name="Next file", exact=True)).to_be_enabled()
    assert errors == [], errors


def test_hovering_a_file_rows_letter_names_its_state(
    open_page: OpenPage, dirty_git_port: int, tmp_path: pathlib.Path
) -> None:
    """The row's button covered the status letter, so hovering U or M showed no word."""
    _git(tmp_path, "add", "b.txt")
    (tmp_path / "b.txt").write_text("one\ntwo\nthree\nfour\nfive\n", encoding="utf-8")
    page, errors = open_page(dirty_git_port)
    page.goto(f"http://127.0.0.1:{dirty_git_port}/#/git/worktree")
    page.wait_for_selector(".git-side .gf")
    tooltip = (
        "p => { const b = [...document.querySelectorAll('.git-side .gf')]"
        ".find(r => r.dataset.path === p).querySelector('.gf-st').getBoundingClientRect();"
        " return document.elementFromPoint(b.x + b.width / 2, b.y + b.height / 2)"
        ".closest('[title]')?.title; }"
    )
    assert page.evaluate(tooltip, "new.txt") == "untracked"
    assert page.evaluate(tooltip, "b.txt") == "modified, partly staged"
    assert errors == [], errors


def test_a_phones_commit_panel_keeps_its_back_button_in_view(
    open_page: OpenPage, git_port: int
) -> None:
    """The back button scrolled away with a long commit panel on a phone."""
    page, errors = open_page(git_port)
    page.set_viewport_size({"width": 390, "height": 360})
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.locator(".gc-row").first.click()
    side = page.locator(".git-side.open")
    page.wait_for_selector(".git-side .gf")
    assert side.evaluate("s => { s.scrollTo(0, s.scrollHeight); return s.scrollTop > 0; }")
    back = page.get_by_role("button", name="Graph", exact=True)
    panel, button = side.bounding_box(), back.bounding_box()
    assert panel and button and button["y"] >= panel["y"], (panel, button)
    assert errors == [], errors


def test_a_file_row_the_arrow_keys_reach_stays_below_the_panels_head(
    open_page: OpenPage, git_port: int, tmp_path: pathlib.Path
) -> None:
    """Home in a long file list scrolled the first row under the side panel's sticky head."""
    sha = _long_history(tmp_path)
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/{sha}")
    files = page.locator(".git-side .gf-open")
    files.first.focus()
    page.keyboard.press("End")
    page.keyboard.press("Home")
    head = page.locator(".git-side-head").evaluate("e => e.getBoundingClientRect().bottom")
    top = files.first.evaluate("e => e.closest('.gf').getBoundingClientRect().top")
    assert top >= head, (top, head)
    assert errors == [], errors


def test_the_focus_follows_a_file_into_its_diff_and_back(
    open_page: OpenPage, git_port: int
) -> None:
    """Opening or closing a file's diff, or switching its mode, dropped the focus to the page."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.locator(".gc-row").first.click()  # the merge: b.txt and img.bin
    page.locator(".git-side .gf[data-path='b.txt']").click()
    page.wait_for_selector(".git-diff .diff")
    head = page.locator(".git-diff-head")
    expect(head.get_by_role("button", name="Files", exact=True)).to_be_focused()
    head.get_by_role("button", name="split", exact=True).click()
    page.wait_for_selector(".git-diff .ds-row")
    expect(head.get_by_role("button", name="split", exact=True)).to_be_focused()
    head.get_by_role("button", name="Files", exact=True).click()
    focused = "document.activeElement.closest('.gf')?.dataset.path"
    page.wait_for_function(f"{focused} === 'b.txt'")
    row = page.locator(".git-side .gf.sel")
    expect(row).to_have_attribute("data-path", "b.txt")
    shadow = "r => getComputedStyle(r).boxShadow"
    assert row.evaluate(shadow) != "none", "the row a diff went back to reads unmarked"
    assert errors == [], errors


def test_load_more_hands_the_focus_to_the_first_row_it_adds(
    open_page: OpenPage, git_port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Load more rebuilt itself when its page came in, and the focus it held dropped to the page."""
    from playwright.sync_api import expect

    monkeypatch.setattr(git_model, "GRAPH_PAGE", 2)
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.get_by_role("button", name="Load more", exact=True).focus()
    page.keyboard.press("Enter")
    expect(page.locator(".gc-row").nth(2)).to_be_focused()
    assert errors == [], errors


def test_a_load_more_that_fails_keeps_the_rows_and_says_so_in_a_toast(
    open_page: OpenPage, git_port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed later page keeps the rows shown; its toast is the one place the failure shows."""
    from playwright.sync_api import expect

    monkeypatch.setattr(git_model, "GRAPH_PAGE", 2)
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    rows = page.locator(".gc-row")
    expect(rows).to_have_count(2)
    page.route(
        "**/api/git/graph?*", lambda route: route.fulfill(status=500, json={"error": "gone"})
    )
    page.get_by_role("button", name="Load more", exact=True).click()
    expect(page.locator("#toasts .toast")).to_have_text(re.compile("gone"))
    expect(rows).to_have_count(2)
    expect(page.locator(".git-graph .err")).to_have_count(0)
    assert [e for e in errors if "status of 500" not in e] == [], errors


def test_the_back_buttons_read_in_sentence_case_with_their_glyphs_unread(
    open_page: OpenPage, git_port: int
) -> None:
    """Git's back buttons read 'files' and 'graph', lower case beside the Files page's 'Files'."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/main?path=b.txt")
    files = page.locator(".git-diff-head").get_by_role("button", name="Files", exact=True)
    expect(files).to_have_text("Files")
    files.click()
    expect(page.get_by_role("button", name="Graph", exact=True)).to_have_text("Graph")
    assert errors == [], errors


def test_refs_draws_the_selects_chevron(open_page: OpenPage, git_port: int) -> None:
    """Refs ended in a ▾ glyph in the text colour, beside selects drawing a muted chevron."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    refs = page.get_by_role("button", name="Refs", exact=True)
    expect(refs).to_have_text("Refs")
    marker = """e => ['background-image', 'background-position', 'background-size', 'padding-right']
      .map(name => getComputedStyle(e).getPropertyValue(name))"""
    assert refs.evaluate(marker) == page.locator(".git-bar select").first.evaluate(marker)
    assert errors == [], errors


def test_closing_a_phones_panel_returns_the_focus_to_the_graph(
    open_page: OpenPage, git_port: int
) -> None:
    """Closing a phone's commit panel hid the focused back button and dropped the focus."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    rows = page.locator(".gc-row")
    rows.nth(1).click()
    page.get_by_role("button", name="Graph", exact=True).click()
    expect(rows.nth(1)).to_be_focused()
    assert errors == [], errors


@pytest.mark.parametrize("title", ["Commit", "Working tree"])
def test_a_phones_graph_button_leaves_the_panels_address(
    open_page: OpenPage, dirty_git_port: int, tmp_path: pathlib.Path, title: str
) -> None:
    """The button hid the panel under its address: a reload, or ↻, covered the graph again."""
    from playwright.sync_api import expect

    commit = title == "Commit"
    sha = _git(tmp_path, "rev-parse", "HEAD~1") if commit else "WORKTREE"
    page, errors = open_page(dirty_git_port)
    page.set_viewport_size({"width": 390, "height": 844})
    graph = f"http://127.0.0.1:{dirty_git_port}/#/git"
    panel = f"{graph}/commit/{sha}" if commit else f"{graph}/worktree"
    page.goto(graph)
    row = page.locator(f".gc-row[data-sha='{sha}']")
    row.click()
    heading = page.get_by_role("heading", name=title, exact=True)
    expect(page.locator(".git-side .gf").first).to_be_visible()
    expect(page).to_have_url(panel)
    page.get_by_role("button", name="Graph", exact=True).click()

    def shows_the_graph() -> None:
        expect(page).to_have_url(graph)
        expect(row).to_be_visible()
        expect(heading).to_have_count(0)
        expect(page.locator(".gc-row[aria-current]")).to_have_count(0)

    shows_the_graph()
    expect(row).to_be_focused()
    with page.expect_response("**/api/git/graph?*"):
        page.get_by_role("button", name="refresh", exact=True).click()
    expect(page.locator(".git-graph")).to_have_attribute("aria-busy", "false")
    shows_the_graph()
    page.reload()
    shows_the_graph()
    page.go_back()
    expect(page).to_have_url(panel)
    expect(heading).to_be_visible()
    assert errors == [], errors


def test_a_commit_a_phone_leaves_while_it_loads_does_not_come_back(
    open_page: OpenPage, git_port: int
) -> None:
    """The answer to a commit that was left put its address back over the graph."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.set_viewport_size({"width": 390, "height": 844})
    held = _held(page, "**/api/git/commit/*")
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    rows = page.locator(".gc-row")
    rows.nth(1).click()
    late = _first(page, held)
    page.get_by_role("button", name="Graph", exact=True).click()
    with page.expect_response("**/api/git/commit/*"):
        late.continue_()
    page.wait_for_timeout(200)
    expect(page).to_have_url(f"http://127.0.0.1:{git_port}/#/git")
    expect(page.locator(".gc-row[aria-current]")).to_have_count(0)
    expect(rows.nth(1)).to_be_focused()
    assert errors == [], errors


def test_a_range_starts_at_the_commit_a_phone_opened_last(
    open_page: OpenPage, git_port: int
) -> None:
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    rows = page.locator(".gc-row")
    rows.nth(1).click()
    expect(page.locator(".gd-subject")).to_be_visible()
    page.get_by_role("button", name="Graph", exact=True).click()
    rows.first.click(modifiers=["Shift"])
    expect(page.get_by_role("heading", name="Compare")).to_be_visible()
    expect(page.locator(".gcmp-sum")).to_contain_text(re.compile("feature: rename.*merge feature"))
    assert errors == [], errors


def test_a_graph_that_fails_to_load_reads_as_an_error(open_page: OpenPage, git_port: int) -> None:
    """A failed graph read as an empty repository, then showed its error twice, in a toast too."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.locator(".gc-row").first.wait_for()
    page.route(
        "**/api/git/graph?*", lambda route: route.fulfill(status=500, json={"error": "it broke"})
    )
    page.get_by_role("button", name="refresh", exact=True).click()
    expect(page.locator(".git-graph [role=alert]")).to_have_text("error: it broke")
    expect(page.locator("#toasts .toast")).to_have_count(0)  # the error shows once
    expect(page.locator(".git-graph")).not_to_contain_text("no commits yet")
    expect(page.locator(".git-bar .git-counts").first).to_have_text("5 of 7 refs")
    assert [e for e in errors if "status of 500" not in e] == [], errors


def test_refresh_fetch_and_load_more_wait_while_their_requests_run(
    open_page: OpenPage, git_port: int, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refresh and Load more stayed live and the graph read idle while it loaded; Fetch dimmed."""
    from playwright.sync_api import expect

    monkeypatch.setattr(git_model, "GRAPH_PAGE", 2)
    _git(tmp_path, "remote", "add", "up", str(tmp_path))
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    graph, more = page.locator(".git-graph"), page.locator(".git-more")
    more.wait_for()
    held = _held(page, "**/api/git/graph*")
    more.click()
    request = _first(page, held)
    expect(more).to_have_text("Loading…")
    expect(more).to_be_disabled()
    expect(graph).to_have_attribute("aria-busy", "true")
    request.continue_()
    expect(graph).to_have_attribute("aria-busy", "false")
    held.clear()
    refresh = page.get_by_role("button", name="refresh", exact=True)
    refresh.click()
    request = _first(page, held)
    expect(refresh).to_be_disabled()
    expect(graph).to_have_attribute("aria-busy", "true")
    request.continue_()
    page.unroute("**/api/git/graph*")
    expect(refresh).to_be_enabled()
    expect(graph).to_have_attribute("aria-busy", "false")
    fetching = _held(page, "**/api/git/fetch")
    page.get_by_role("button", name="Fetch", exact=True).click()
    fetch = _first(page, fetching)
    expect(page.get_by_role("button", name="Fetching…", exact=True)).to_be_disabled()
    expect(page.get_by_role("button", name="Fetch PR", exact=True)).to_be_disabled()
    fetch.fulfill(json={"ok": True, "message": "fetched up"})
    expect(page.get_by_role("button", name="Fetch", exact=True)).to_be_enabled()
    assert errors == [], errors


def test_fetch_holds_its_width_while_it_runs(
    open_page: OpenPage, git_port: int, tmp_path: pathlib.Path
) -> None:
    """Fetching… widened Fetch, which pushed the PR field, Fetch PR and the URL 36px right."""
    from playwright.sync_api import expect

    _git(tmp_path, "remote", "add", "up", str(tmp_path))
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    pull = page.get_by_role("button", name="Fetch PR", exact=True)
    pull.wait_for()
    before = pull.bounding_box()
    held = _held(page, "**/api/git/fetch")
    page.get_by_role("button", name="Fetch", exact=True).click()
    fetch = _first(page, held)
    expect(page.get_by_role("button", name="Fetching…", exact=True)).to_be_disabled()
    assert pull.bounding_box() == before
    fetch.fulfill(json={"ok": True, "message": "fetched up"})
    expect(page.get_by_role("button", name="Fetch", exact=True)).to_be_enabled()
    assert errors == [], errors


def test_typing_in_the_toolbars_fields_keeps_the_toolbar_still(
    open_page: OpenPage, git_port: int, tmp_path: pathlib.Path
) -> None:
    """The new-branch field grew with each key until it took the next row and moved the graph."""
    _git(tmp_path, "remote", "add", "up", str(tmp_path))
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    name, pull = page.get_by_placeholder("new branch…"), page.get_by_placeholder("PR #")
    graph = page.locator(".git-graph")
    page.locator(".gc-row").first.wait_for()
    before = name.bounding_box(), pull.bounding_box(), graph.bounding_box()
    name.press_sequentially("feature/a-fairly-long-branch-name-typed-here")
    pull.press_sequentially("1234567")
    assert (name.bounding_box(), pull.bounding_box(), graph.bounding_box()) == before
    assert errors == [], errors


def test_create_fetch_pr_and_commit_wait_for_their_input(
    open_page: OpenPage, dirty_git_port: int, tmp_path: pathlib.Path
) -> None:
    """Create ignored an empty name; Fetch PR and Commit staged answered it with an error toast."""
    from playwright.sync_api import expect

    _git(tmp_path, "remote", "add", "up", str(tmp_path))
    page, errors = open_page(dirty_git_port)
    page.goto(f"http://127.0.0.1:{dirty_git_port}/#/git/worktree")
    create = page.get_by_role("button", name="Create", exact=True)
    expect(create).to_be_disabled()
    page.get_by_placeholder("new branch…").fill("topic")
    expect(create).to_be_enabled()
    pull = page.get_by_role("button", name="Fetch PR", exact=True)
    expect(pull).to_be_disabled()
    page.get_by_placeholder("PR #").fill("#0")
    expect(pull).to_be_disabled()
    page.get_by_placeholder("PR #").fill("#12")
    expect(pull).to_be_enabled()
    commit = page.get_by_role("button", name="Commit staged", exact=True)
    expect(commit).to_be_disabled()  # the rename is staged; the message is empty
    page.locator(".git-commit textarea").fill("rename f to g")
    expect(commit).to_be_enabled()
    assert errors == [], errors


def test_a_commit_message_can_be_written_before_staging(
    open_page: OpenPage, git_port: int, tmp_path: pathlib.Path
) -> None:
    """Staging the first file kept the message field disabled until the panel was replaced."""
    from playwright.sync_api import expect

    (tmp_path / "first.txt").write_text("first\n")
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/worktree")
    msg = page.locator(".git-commit textarea")
    commit = page.get_by_role("button", name="Commit staged", exact=True)
    expect(msg).to_be_editable()
    expect(msg).to_have_attribute("placeholder", "commit message…")
    msg.fill("Add the first file")
    expect(commit).to_be_disabled()
    expect(commit).to_have_attribute("title", "Nothing staged")
    staged = _held(page, "**/api/git/worktree")
    page.get_by_role("button", name="Stage", exact=True).click()
    reading = _first(page, staged)
    msg.focus()
    reading.continue_()
    expect(commit).to_be_enabled()
    expect(msg).to_be_focused()
    page.unroute("**/api/git/worktree")
    expect(msg).to_have_value("Add the first file")
    commit.click()
    expect(msg).to_be_empty()
    assert _git(tmp_path, "log", "-1", "--format=%s") == "Add the first file"
    assert not errors


def test_a_staged_file_past_a_cut_list_can_be_committed(
    open_page: OpenPage, git_port: int, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The panel counted the rows it shows: `Nothing staged`, and Commit staged stayed disabled."""
    from playwright.sync_api import expect

    monkeypatch.setattr(git_model, "FILES_MAX", 1)
    for name in ("b.txt", "dir/f.txt"):
        (tmp_path / name).write_text("edited\n", encoding="utf-8")
    _git(tmp_path, "add", "dir/f.txt")
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/worktree")
    side = page.locator(".git-side")
    message = side.get_by_role("textbox", name="Commit message")
    commit = side.get_by_role("button", name="Commit staged", exact=True)
    expect(side.locator(".gf-open")).to_have_count(1)
    expect(side.locator(".gf-index")).to_have_count(0)
    expect(message).to_have_attribute("placeholder", "commit message for 1 file staged…")
    expect(commit).to_be_disabled()
    expect(commit).not_to_have_attribute("title", "Nothing staged")
    message.fill("Edit f")
    commit.click()
    expect(message).to_have_attribute("placeholder", "commit message…")
    expect(commit).to_have_attribute("title", "Nothing staged")
    assert _git(tmp_path, "show", "--format=%s", "--name-only") == "Edit f\n\ndir/f.txt"
    assert errors == [], errors


@pytest.mark.parametrize("width", [1280, 390])
def test_the_working_tree_of_a_clean_checkout_says_so(
    open_page: OpenPage, git_port: int, width: int
) -> None:
    """`#/git/worktree` showed the plain graph and nothing on the working tree."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.set_viewport_size({"width": width, "height": 844})
    git = f"http://127.0.0.1:{git_port}/#/git"
    page.goto(git + "/worktree")
    side = page.locator(".git-side")
    expect(side.get_by_role("heading", name="Working tree")).to_be_visible()
    expect(side.locator(".empty")).to_have_text("no uncommitted changes in the working tree")
    expect(side.locator(".gfiles")).to_have_count(0)
    expect(side.get_by_role("textbox", name="Commit message")).to_be_visible()
    expect(page.locator(".gc-wt")).to_have_count(0)
    expect(page).to_have_url(git + "/worktree")
    if width < 780:  # the panel covers the graph
        page.get_by_role("button", name="Graph", exact=True).click()
        expect(page).to_have_url(git)
        expect(side).to_be_hidden()
    expect(page.locator(".gc-row").first).to_be_visible()
    assert errors == [], errors


def test_a_commit_that_leaves_no_file_keeps_the_message_field_in_place(
    open_page: OpenPage, git_port: int, tmp_path: pathlib.Path
) -> None:
    """The emptied panel read `0 files changed` over `no files differ`."""
    from playwright.sync_api import expect

    (tmp_path / "last.txt").write_text("last\n", encoding="utf-8")
    _git(tmp_path, "add", "last.txt")
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/worktree")
    side = page.locator(".git-side")
    message = side.get_by_role("textbox", name="Commit message")
    message.fill("Add the last file")
    before = message.bounding_box()
    side.get_by_role("button", name="Commit staged").click()
    expect(side.locator(".empty")).to_have_text("no uncommitted changes in the working tree")
    expect(side.locator(".gfiles")).to_have_count(0)
    expect(page.locator(".gc-wt")).to_have_count(0)
    assert message.bounding_box() == before
    assert errors == [], errors


REFUSAL = "session busy-AAA111 is live in this checkout; wait for it or stop it first"


def _return_to_the_tab(page: Page) -> None:
    """Fire the event of a tab that comes back to the front, at which the page asks at once."""
    page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")


def _stop_the_polls(page: Page) -> None:
    """Stop an installed clock, so that no poll brings what the test waits for next."""
    page.clock.pause_at(page.evaluate("Date.now()") / 1000 + 1)


@pytest.mark.parametrize(("width", "resized"), [(1280, 390), (390, 1280)])
def test_a_live_session_closes_the_writes_and_the_page_says_why_once(
    open_page: OpenPage, dirty_git_port: int, tmp_path: pathlib.Path, width: int, resized: int
) -> None:
    """Stage, Discard… and Create looked open, and each press was refused.

    Discard… asked its question first and was refused after the yes. A phone's panel covers the
    toolbar, so the reason stands in the panel there.
    """
    from playwright.sync_api import expect

    session = session_logs.write_run(tmp_path, "busy-AAA111", [], live=True)
    _git(tmp_path, "branch", "twin")
    _git(tmp_path, "remote", "add", "up", str(tmp_path))
    page, errors = open_page(dirty_git_port)
    page.clock.install()
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(f"http://127.0.0.1:{dirty_git_port}/#/git")
    said = page.get_by_text("is live in this checkout")

    def says(toolbar: str, panel: str = "", *, shown: int = width) -> None:
        """Check that the one line shows whole, after the names of the buttons in view."""
        names = [toolbar, panel] if shown > 780 else [panel or toolbar]
        expect(said).to_have_text([f"{', '.join(filter(None, names))}: {REFUSAL}"])
        expect(said).to_be_visible()
        expect(said).to_be_in_viewport(ratio=1)

    says("Switch, Create")
    page.get_by_placeholder("new branch…").fill("topic")
    page.locator(".git-branch select").first.select_option("twin")
    toolbar = [
        page.get_by_role("button", name=name, exact=True, include_hidden=True)
        for name in ("Switch", "Create")
    ]
    for button in toolbar:
        expect(button).to_be_disabled()
        expect(button).to_have_attribute("title", REFUSAL)
        expect(button).to_have_accessible_description(f"Switch, Create: {REFUSAL}")
    for name in ("Review…", "Fetch"):  # neither writes to the checkout
        expect(page.get_by_role("button", name=name, exact=True)).to_be_enabled()

    page.locator(".gc-wt").click()
    side = page.locator(".git-side")
    side.get_by_role("textbox", name="Commit message").fill("Rename f to g")
    says("Switch, Create", "Commit staged, Stage, Discard, Unstage")
    rows = side.locator(".gf-acts button")
    expect(rows).to_have_count(7)
    side.get_by_role("button", name="tree", exact=True).click()
    commit = side.get_by_role("button", name="Commit staged", exact=True)
    for button in (commit, *rows.all()):
        expect(button).to_be_disabled()
        expect(button).to_have_attribute("title", REFUSAL)
    line = said.element_handle()
    for _ in range(2):  # the page has read the first answer when the second comes
        with page.expect_response("**/api/git/refusal"):
            page.clock.run_for(4_000)
    assert line.evaluate("e => e.isConnected")  # a selection in it outlives the poll

    process.clear_worker_pid(session)
    page.clock.run_for(4_000)
    expect(commit).to_be_enabled()
    expect(said).to_have_count(0)
    for button in (*toolbar, *rows.all()):
        expect(button).to_be_enabled()
        assert button.get_attribute("title") not in ("", REFUSAL)
        assert button.get_attribute("aria-describedby") is None
    process.write_worker_pid(session, os.getpid())
    _return_to_the_tab(page)
    for button in (*toolbar, commit, *rows.all()):
        expect(button).to_be_disabled()
    in_tree = "Commit staged, Unstage, Stage, Discard"  # folders come first there
    says("Switch, Create", in_tree)
    page.set_viewport_size({"width": resized, "height": 844})
    says("Switch, Create", in_tree, shown=resized)
    assert errors == [], errors


@pytest.mark.parametrize("way", ["a refused press", "refresh"])
def test_the_git_page_can_learn_of_a_new_session_between_two_polls(
    open_page: OpenPage, dirty_git_port: int, tmp_path: pathlib.Path, way: str
) -> None:
    """After a refused press the button stood open for the next one."""
    from playwright.sync_api import expect

    page, _errors = open_page(dirty_git_port)
    page.clock.install()
    page.goto(f"http://127.0.0.1:{dirty_git_port}/#/git/worktree")
    stage = page.locator(".gf[data-path='b.txt']").get_by_role("button", name="Stage", exact=True)
    expect(stage).to_be_enabled()
    _stop_the_polls(page)
    session_logs.write_run(tmp_path, "busy-AAA111", [], live=True)
    if way == "refresh":
        page.get_by_role("button", name="refresh", exact=True).click()
    else:
        stage.click()
        expect(page.locator("#toasts .toast")).to_have_text(REFUSAL)
    expect(stage).to_be_disabled()
    expect(page.locator(".git-bar").get_by_text(REFUSAL)).to_be_visible()


@pytest.mark.parametrize("verb", ["Create", "Commit staged", "Stage"])
def test_a_write_that_closes_hands_its_focus_to_what_it_acts_on(
    open_page: OpenPage, dirty_git_port: int, tmp_path: pathlib.Path, verb: str
) -> None:
    """A button that closes under the focus would drop it to the page; typed text stays."""
    from playwright.sync_api import expect

    page, errors = open_page(dirty_git_port)
    page.clock.install()
    page.goto(f"http://127.0.0.1:{dirty_git_port}/#/git/worktree")
    row = page.locator(".gf[data-path='b.txt']")
    name = page.get_by_placeholder("new branch…")
    message = page.get_by_role("textbox", name="Commit message")
    name.fill("topic")
    message.fill("Rename f to g")
    scope = row if verb == "Stage" else page
    scope.get_by_role("button", name=verb, exact=True).focus()
    _stop_the_polls(page)
    session_logs.write_run(tmp_path, "busy-AAA111", [], live=True)
    _return_to_the_tab(page)
    target = {"Create": name, "Commit staged": message, "Stage": row.locator(".gf-open")}[verb]
    expect(target).to_be_focused()
    expect(scope.get_by_role("button", name=verb, exact=True)).to_be_disabled()
    expect(name).to_have_value("topic")
    expect(message).to_have_value("Rename f to g")
    assert errors == [], errors


@pytest.mark.parametrize("gone", ["hidden", "left"])
def test_the_git_page_asks_for_a_live_session_only_while_it_shows(
    open_page: OpenPage, git_port: int, gone: str
) -> None:
    """A hidden tab and a page that was left ask the server nothing."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.clock.install()
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    expect(page.locator(".gc-row").first).to_be_visible()
    with page.expect_response("**/api/git/refusal"):
        page.clock.run_for(4_000)
    if gone == "hidden":
        page.evaluate("Object.defineProperty(document, 'hidden', {value: true})")
    else:
        page.goto(f"http://127.0.0.1:{git_port}/#/questions")
        expect(page.locator(".qsets")).to_be_visible()
    asked = _held(page, "**/api/git/refusal")
    _return_to_the_tab(page)
    page.clock.run_for(8_000)
    page.wait_for_timeout(300)
    assert asked == []
    assert errors == [], errors


def test_create_from_the_keyboard_hands_its_focus_to_the_name_field(
    open_page: OpenPage, git_port: int
) -> None:
    """Create disabled itself while it held the focus, and the focus dropped to the page."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    name = page.get_by_placeholder("new branch…")
    name.fill("topic")
    page.get_by_role("button", name="Create", exact=True).focus()
    page.keyboard.press("Enter")
    expect(name).to_be_focused()
    expect(page.locator(".git-branch select").first).to_have_value("topic")  # re-read
    expect(name).to_be_focused()
    assert errors == [], errors


def test_a_write_from_the_keyboard_keeps_the_focus_on_the_page(
    open_page: OpenPage, dirty_git_port: int, tmp_path: pathlib.Path
) -> None:
    """Switch, Stage and Commit staged pressed from the keyboard dropped the focus to the page.

    Switch disabled itself once its branch was checked out; a write repainted the working-tree
    panel and the button that held the focus with it.
    """
    from playwright.sync_api import expect

    _git(tmp_path, "branch", "twin")  # at HEAD, so the uncommitted files move with the switch
    page, errors = open_page(dirty_git_port)
    page.goto(f"http://127.0.0.1:{dirty_git_port}/#/git/worktree")
    side = page.locator(".git-side")
    side.locator(".gf").first.wait_for()
    branches = page.locator(".git-branch select").first
    branches.select_option("twin")
    page.get_by_role("button", name="Switch", exact=True).focus()
    page.keyboard.press("Enter")
    expect(page.locator("#toasts")).to_contain_text("on branch twin")
    expect(page.get_by_role("button", name="Switch", exact=True)).to_be_disabled()
    expect(branches).to_be_focused()
    row = side.locator(".gf[data-path='new.txt']")
    row.get_by_role("button", name="Stage", exact=True).focus()
    page.keyboard.press("Enter")
    expect(row.get_by_role("button", name="Unstage", exact=True)).to_be_visible()
    expect(row.locator(".gf-open")).to_be_focused()
    side.locator(".git-commit textarea").fill("add new.txt")
    side.get_by_role("button", name="Commit staged", exact=True).focus()
    page.keyboard.press("Enter")
    expect(side.locator(".gf[data-path='new.txt']")).to_have_count(0)
    expect(side.get_by_role("heading", name="Working tree")).to_be_focused()
    assert errors == [], errors


def test_a_new_side_panel_takes_the_focus_it_replaces_or_covers(
    open_page: OpenPage, git_port: int
) -> None:
    """On a phone, a row opened from the keyboard left the focus on the graph under the panel.

    A parent sha opened from the keyboard rebuilt the panel and dropped the focus to the page.
    """
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    side, heading = page.locator(".git-side"), page.get_by_role("heading", name="Commit")
    page.locator(".gc-row", has_text="root commit").focus()
    page.keyboard.press("Enter")
    expect(heading).to_be_focused()
    expect(side.locator(".gd-subject")).to_contain_text("root commit")
    expect(heading).to_be_focused()  # the head stays while the commit loads
    page.set_viewport_size({"width": 1280, "height": 900})
    page.locator(".gc-row", has_text="merge feature").click()
    side.locator(".gd-meta button.mini").first.focus()  # the first parent
    page.keyboard.press("Enter")
    expect(side.locator(".gd-subject")).to_contain_text("main: drop d.txt")
    expect(heading).to_be_focused()
    assert errors == [], errors


def test_the_compare_pickers_reached_option_stays_in_view_and_is_named(
    open_page: OpenPage, git_port: int, tmp_path: pathlib.Path
) -> None:
    """ArrowDown took the highlight past the list's edge, unnamed; the swap button read '⇄'."""
    from playwright.sync_api import expect

    for n in range(24):
        _git(tmp_path, "tag", f"t{n:02d}")
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.get_by_role("button", name="Compare", exact=True).click()
    base = page.get_by_label("Base", exact=True)
    base.click()
    page.locator(".gpick-list .ac-item").nth(20).wait_for()
    for _ in range(18):
        base.press("ArrowDown")
    reached = page.locator(".gpick-list .ac-item.on")
    shown, box = page.locator(".gpick-list").bounding_box(), reached.bounding_box()
    assert shown and box, (shown, box)
    assert shown["y"] <= box["y"] <= shown["y"] + shown["height"] - box["height"], (shown, box)
    expect(base).to_have_attribute("aria-activedescendant", reached.get_attribute("id") or "-")
    expect(reached).to_have_attribute("aria-selected", "true")
    expect(page.get_by_role("button", name="swap base and head", exact=True)).to_be_visible()
    assert errors == [], errors


def test_a_revision_picker_lists_refs_in_the_refs_filters_order(
    open_page: OpenPage, git_port: int
) -> None:
    """A revision picker listed refs in git's refname order: agent6 refs before branches."""
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.get_by_role("button", name="Compare", exact=True).click()
    page.get_by_label("Base", exact=True).click()
    page.locator("#gpick-base .gref").first.wait_for()
    kinds = page.locator("#gpick-base .gref").evaluate_all(
        "gs => gs.map(g => g.classList[1]).filter((k, i, all) => all.indexOf(k) === i)"
    )
    assert kinds == ["branch", "remote", "tag", "agent6"], kinds
    assert errors == [], errors


def test_each_compare_picker_has_its_own_regex_control(open_page: OpenPage, git_port: int) -> None:
    """A pattern in the head field lists commits alone, and the base's list keeps its refs."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.get_by_role("button", name="Compare", exact=True).click()
    base, head = page.locator(".gpick").first, page.locator(".gpick").last
    head.get_by_role("button", name="regex", exact=True).click()
    head.get_by_role("combobox").click()
    page.keyboard.type("^(merge|main)")
    rows = page.locator("#gpick-head [role=option]")
    expect(rows).to_have_text([re.compile("merge feature"), re.compile("main: drop")])
    expect(page.locator("#gpick-head .gref")).to_have_count(0)
    rows.first.click()
    expect(head.get_by_role("combobox")).to_have_value(re.compile("merge feature$"))
    base.get_by_role("combobox").click()
    expect(page.locator("#gpick-base .gref").first).to_be_visible()
    expect(base.get_by_role("button", name="regex")).to_have_attribute("aria-pressed", "false")
    assert errors == [], errors


def test_a_binary_files_diff_offers_no_text_controls(
    open_page: OpenPage, git_port: int, tmp_path: pathlib.Path
) -> None:
    """A PNG's diff offered the four modes, full context and blame, which do nothing for it."""
    from playwright.sync_api import expect

    sha = _git(tmp_path, "rev-parse", "main^1")  # the commit that adds logo.png
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/{sha}?path=logo.png")
    page.wait_for_selector(".git-img img")
    tools = page.locator(".git-diff-tools")
    expect(tools.get_by_role("link", name="Open in Files", exact=True)).to_be_visible()
    for name in ("inline", "split", "old", "new", "Show full context", "Blame"):
        expect(tools.get_by_role("button", name=name, exact=True)).to_have_count(0)
    assert errors == [], errors


@pytest.fixture
def long_files(git_port: int, tmp_path: pathlib.Path) -> str:
    """Return the address of a commit that adds a file of forty lines and edits another's first."""
    lines = [f"line {n}\n" for n in range(1, 41)]
    (tmp_path / "edited.txt").write_text("".join(lines), encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "a long file")
    (tmp_path / "edited.txt").write_text("".join(["first\n", *lines[1:]]), encoding="utf-8")
    (tmp_path / "added.txt").write_text("".join(lines), encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "another")
    return f"http://127.0.0.1:{git_port}/#/git/commit/{_git(tmp_path, 'rev-parse', 'HEAD')}"


@pytest.mark.parametrize(
    ("mode", "cap", "whole"),
    [
        ("inline", "DIFF_MAX_BYTES", "Show the whole patch"),
        ("split", "DIFF_MAX_BYTES", "Show the whole patch"),
        ("new", "TEXT_MAX_BYTES", "Show the whole file"),
    ],
)
def test_a_linked_line_beyond_a_cut_says_so(
    open_page: OpenPage,
    git_port: int,
    long_files: str,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    cap: str,
    whole: str,
) -> None:
    """A link to line 30002 stayed at the top of a cut patch, with no word on the line."""
    from playwright.sync_api import expect

    monkeypatch.setattr(git_model, cap, 300)
    page, errors = open_page(git_port)
    page.set_viewport_size({"width": 1280, "height": 400})
    page.add_init_script(f"localStorage.setItem('a6-diff-mode', '{mode}')")
    page.goto(long_files + "?path=added.txt&line=40")
    note = page.locator(".git-diff-body > .err", has_text="Line")
    expect(note).to_have_text("Line 40 is beyond the part shown.")
    assert note.evaluate("n => n.nextElementSibling.className").startswith("gf-patch")
    page.get_by_role("button", name=whole).click()
    row = page.locator("[data-new='40'], [data-line='40']").first
    expect(row).to_be_in_viewport()
    expect(note).to_have_count(0)
    assert errors == [], errors


def test_a_linked_line_outside_the_hunks_says_so(
    open_page: OpenPage, git_port: int, long_files: str
) -> None:
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.goto(long_files + "?path=edited.txt&line=40")
    note = page.locator(".git-diff-body > .err")
    expect(note).to_have_text("Line 40 is not in this diff.")
    page.get_by_role("button", name="Show full context").click()
    expect(page.locator("[data-new='40']")).to_be_in_viewport()
    expect(note).to_have_count(0)
    page.goto(long_files + "?path=edited.txt&line=2")
    expect(page.locator("[data-new='2']")).to_be_in_viewport()
    page.wait_for_load_state("networkidle")
    expect(note).to_have_count(0)
    assert errors == [], errors


@pytest.mark.parametrize("line", ["2.5", "-1", "0", "x"])
def test_a_link_without_a_line_number_names_no_line(
    open_page: OpenPage, git_port: int, long_files: str, line: str
) -> None:
    """`?line=2.5` read `Line 2.5 is not in this diff.`, where Files takes it for no line."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    with page.expect_response("**/api/git/findings?*"):  # read once the line has been looked for
        page.goto(f"{long_files}?path=edited.txt&line={line}")
    expect(page.locator("[data-new='2']")).to_be_visible()
    expect(page.locator(".git-diff-body .err")).to_have_count(0)
    assert errors == [], errors


def test_the_diff_tools_keep_their_places_in_every_text_mode(
    open_page: OpenPage, git_port: int
) -> None:
    """Old and new dropped Show full context, so the tools jumped sideways under the pointer."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/main?path=b.txt")
    tools = page.locator(".git-diff-tools > *")
    lefts = "es => es.map(e => Math.round(e.getBoundingClientRect().left))"
    context = page.get_by_role("button", name="Show full context", exact=True)
    places = []
    for name in ("inline", "old", "new"):
        page.get_by_role("button", name=name, exact=True).click()
        button = page.get_by_role("button", name=name, exact=True)
        expect(button).to_have_attribute("aria-pressed", "true")
        places.append(tools.evaluate_all(lefts))
        if name == "inline":
            expect(context).to_be_enabled()
        else:
            expect(context).to_be_disabled()
    assert places[0] == places[1] == places[2], places
    expect(context).to_have_attribute("title", "old and new show the whole file")
    assert errors == [], errors


@pytest.mark.parametrize(("path", "absent"), [("d.txt", "new"), ("dir/f.txt", "old")])
def test_a_deleted_or_added_file_offers_no_side_it_lacks(
    open_page: OpenPage, git_port: int, path: str, absent: str
) -> None:
    """A deleted file offered its new side (an added one its old), and blame there read failed."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.add_init_script(f"localStorage.setItem('a6-diff-mode', '{absent}')")
    page.goto(f"http://127.0.0.1:{git_port}/#/git/compare/v1..main?path={path}")
    side = page.get_by_role("button", name=absent, exact=True)
    expect(side).to_be_disabled()
    reason = "deleted, so it has no new" if absent == "new" else "added, so it has no old"
    expect(side).to_have_attribute("title", f"the file was {reason} side")
    expect(page.get_by_role("button", name="inline", exact=True)).to_have_attribute(
        "aria-pressed", "true"
    )
    expect(page.locator(".git-diff-body")).to_contain_text(f"{reason} side: showing inline")
    page.get_by_role("button", name="Blame", exact=True).click()
    expect(page.locator(".git-diff .blame-cell").first).to_be_visible()
    expect(page.locator(".blame-note")).to_have_count(0)
    assert page.evaluate("localStorage.getItem('a6-diff-mode')") == absent
    assert errors == [], errors


def test_open_in_files_wears_the_mini_buttons_skin(
    open_page: OpenPage, git_port: int, tmp_path: pathlib.Path
) -> None:
    """Open in Files drew accent text on no fill beside the filled mini buttons."""
    sha = _git(tmp_path, "rev-parse", "main")
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/{sha}?path=b.txt")
    page.wait_for_selector(".git-diff .diff")
    tools = page.locator(".git-diff-tools")
    link = tools.get_by_role("link", name="Open in Files", exact=True)
    button = tools.get_by_role("button", name="Blame", exact=True)
    assert link.evaluate(SKIN) == button.evaluate(SKIN)
    assert errors == [], errors


def test_a_selected_merges_hollow_dot_takes_its_rows_colour(
    open_page: OpenPage, git_port: int
) -> None:
    """A merge's hollow dot kept the page colour: a dark disc on the selected row."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    row = page.locator(".gc-row").first  # the merge
    row.click()
    expect(row).to_have_attribute("aria-current", "true")
    fill = row.locator("circle.merge").evaluate("d => getComputedStyle(d).fill")
    assert fill == row.evaluate("r => getComputedStyle(r).backgroundColor")
    assert errors == [], errors


def test_the_git_toggles_and_the_open_commit_expose_their_state(
    open_page: OpenPage, git_port: int
) -> None:
    """The diff modes, list and tree, and the open commit's row kept their state in a class."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.locator(".gc-row").nth(1).click()
    expect(page.locator(".gc-row[aria-current=true]")).to_have_attribute(
        "data-sha", page.locator(".gc-row").nth(1).get_attribute("data-sha") or ""
    )

    def pressed(names: tuple[str, ...]) -> None:
        for name in names:
            button = page.get_by_role("button", name=name, exact=True)
            expect(button).to_have_attribute("aria-pressed", str(name == names[0]).lower())

    page.get_by_role("button", name="tree", exact=True).click()
    pressed(("tree", "list"))
    page.get_by_role("button", name="list", exact=True).click()
    pressed(("list", "tree"))
    page.locator(".git-side .gf-open").first.click()
    page.get_by_role("button", name="split", exact=True).click()
    pressed(("split", "inline", "old", "new"))
    assert errors == [], errors


def test_a_cut_list_of_files_gives_the_total(
    open_page: OpenPage, dirty_git_port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A commit of 60,000 files read `2000 files changed`; a folder's note left out the rest."""
    from playwright.sync_api import expect

    page, errors = open_page(dirty_git_port)
    page.goto(f"http://127.0.0.1:{dirty_git_port}/#/git/compare/v1..v2")
    head, note = page.locator(".git-side .gf-count"), page.locator(".git-side .gf-note")
    folder = page.locator(".git-side .gtree-dir[data-path='dir'] .gtree-note")
    worktree = page.locator(".gc-wt")
    page.get_by_role("button", name="tree", exact=True).click()
    expect(head).to_have_text("5 files changed")
    expect(note).to_have_count(0)
    expect(folder).to_have_text("1 file · +1 −0")  # noqa: RUF001
    monkeypatch.setattr(git_model, "FILES_MAX", 3)
    page.reload()
    expect(note).to_have_text("the list is cut: the first 3 files are shown")
    expect(head).to_have_text("5 files changed")
    expect(folder).to_have_text("1+ files")
    expect(worktree.locator(".gc-text")).to_have_text("Working tree · 5 uncommitted files")
    expect(worktree).to_have_accessible_name("working tree, 5 uncommitted files")
    assert errors == [], errors


def _three_changes(path: pathlib.Path, change: str = "changed") -> str:
    """Edit two files of a new repository and leave a third added, deleted or changed.

    Returns:
        The commit that the uncommitted changes are on; `same.txt` stays as it is there.
    """
    names = ("a.txt", "b.txt", "dir/c.txt")
    (path / "dir").mkdir()
    for name in (*(names[:2] if change == "added" else names), "same.txt"):
        (path / name).write_text("one\n", encoding="utf-8")
    _git(path, "init", "-q", "-b", "main")
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", "one")
    for name in names:
        (path / name).write_text("two\n", encoding="utf-8")
    if change == "deleted":
        (path / names[2]).unlink()
    return _git(path, "rev-parse", "HEAD")


@pytest.mark.parametrize("saved", ["inline", "old", "new"])
@pytest.mark.parametrize("change", ["added", "deleted", "changed"])
@pytest.mark.parametrize("view", ["commit", "compare", "worktree"])
def test_a_link_to_a_file_past_a_cut_list_opens_its_diff(
    open_page: OpenPage,
    port: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    view: str,
    change: str,
    saved: str,
) -> None:
    """The view looked in the cut list alone, and said that it has no diff for the file.

    With the side saved that an added or a deleted file lacks, it showed `no file` in place of it.
    """
    from playwright.sync_api import expect

    monkeypatch.setattr(git_model, "FILES_MAX", 2)
    base = _three_changes(tmp_path, change)
    if view != "worktree":
        _git(tmp_path, "add", "-A")
        _git(tmp_path, "commit", "-q", "-m", "two")
    head = _git(tmp_path, "rev-parse", "HEAD")
    addresses = {"commit": f"commit/{head}", "compare": f"compare/{base}..{head}"}
    address = f"http://127.0.0.1:{port}/#/git/{addresses.get(view, view)}"
    linked = address + "?path=dir%2Fc.txt"
    page, errors = open_page(port)
    page.add_init_script(f"localStorage.setItem('a6-diff-mode', '{saved}')")
    page.goto(linked)
    diff, body = page.locator(".git-diff-head"), page.locator(".git-diff-body")
    absent = {"added": "old", "deleted": "new"}.get(change)
    inline = {"added": ["+two"], "deleted": ["-one"], "changed": ["-one", "+two"]}[change]
    sides = {"old": ["one"], "new": ["two"]}

    def shows_the_change() -> None:
        """Expect the saved mode, or the patch where the file lacks that side."""
        side = sides.get(saved) if saved != absent else None
        expect(body.locator(".dl:is(.add, .del)")).to_have_text([] if side else inline)
        expect(body.locator(".sl.changed")).to_have_text(side or [])
        shown = diff.locator(".gview [aria-pressed=true]")
        expect(shown).to_have_text(saved if side else "inline")
        gone = f"the file was {change}, so it has no {absent} side"
        said = [f"{gone}: showing inline"] if saved == absent else []
        expect(body.locator(".gf-note, .err")).to_have_text(said)
        for name in sides:
            button = diff.get_by_role("button", name=name, exact=True)
            if name == absent:
                expect(button).to_be_disabled()
                expect(button).to_have_attribute("title", gone)
            else:
                expect(button).to_be_enabled()
        opens = "Open base file in Files" if change == "deleted" else "Open in Files"
        expect(diff.get_by_role("link")).to_have_text(opens)
        assert page.evaluate("localStorage.getItem('a6-diff-mode')") == saved

    shows_the_change()
    expect(page).to_have_url(linked)
    expect(diff.locator(".gf-path")).to_have_text("dir/c.txt")
    expect(diff.locator(".gf-st, .gf-counts > *")).to_have_count(0)
    diff.get_by_role("button", name="Files", exact=True).click()
    expect(page).to_have_url(address)
    side = page.locator(".git-side")
    rows, link = side.locator(".gf"), side.locator(".gf-open").last
    expect(side.locator(".gf-note")).to_have_text("the list is cut: the first 2 files are shown")
    expect(side.locator(".gf-count")).to_have_text("3 files changed")
    expect(rows.locator(".gf-path")).to_have_text(["a.txt", "b.txt", "dir/c.txt"])
    expect(rows.locator(".gf-st")).to_have_text(["M", "M", ""])
    expect(rows.locator(".gf-counts")).to_have_text(["+1 −1", "+1 −1", ""])  # noqa: RUF001
    expect(link).to_have_accessible_name("dir/c.txt")
    assert link.get_attribute("title") is None
    lefts = "ps => ps.map(p => p.getBoundingClientRect().left)"
    assert len(set(rows.locator(".gf-path").evaluate_all(lefts))) == 1
    link.click()
    expect(page).to_have_url(linked)
    shows_the_change()
    assert errors == [], errors


def test_the_row_that_a_link_adds_to_the_working_tree_stays_out_of_its_next_paint(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The working tree's answer stays on the page, so a row put into it came back each time."""
    from playwright.sync_api import expect

    monkeypatch.setattr(git_model, "FILES_MAX", 2)
    _three_changes(tmp_path)
    page, errors = open_page(port)
    rows = page.locator(".git-side .gf")
    files = page.get_by_role("button", name="Files", exact=True)
    linked = f"http://127.0.0.1:{port}/#/git/worktree?path=dir/c.txt"
    page.goto(linked)
    files.click()
    expect(rows).to_have_count(3)
    expect(rows.last.locator(".gf-acts")).to_have_count(0)  # the page knows its path alone
    page.locator(".gc-row", has_text="one").click()
    expect(page.locator(".gd-subject")).to_have_text("mainone")
    page.locator(".gc-wt").click()
    expect(page.get_by_role("heading", name="Working tree")).to_be_visible()
    expect(rows).to_have_count(2)
    page.goto("about:blank")
    page.goto(linked)
    files.click()
    expect(rows).to_have_count(3)
    rows.first.get_by_role("button", name="Stage", exact=True).click()
    expect(rows.first.get_by_role("button", name="Unstage", exact=True)).to_be_visible()
    expect(rows).to_have_count(2)
    note = page.locator(".git-side .gf-note")
    expect(note).to_have_text("the list is cut: the first 2 files are shown")
    assert errors == [], errors


@pytest.mark.parametrize(
    ("path", "said"),
    [
        ("no/such.txt", "no file 'no/such.txt' in either revision"),
        ("same.txt", "The working tree has no diff for same.txt"),
    ],
)
def test_a_linked_file_without_a_diff_past_a_cut_list_says_so(
    open_page: OpenPage,
    port: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    said: str,
) -> None:
    from playwright.sync_api import expect

    monkeypatch.setattr(git_model, "FILES_MAX", 2)
    _three_changes(tmp_path)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/git/worktree?path={path}")
    expect(page.locator(".git-diff-body .err")).to_have_text(said)
    assert [e for e in errors if "422" not in e] == []  # the unknown path's response


def test_a_segmented_toggle_draws_one_seam_and_a_whole_focus_ring(
    open_page: OpenPage, git_port: int
) -> None:
    """Two of the mode seams were 2px, and a focused mode's ring hid under its neighbours."""
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.locator(".gc-row").first.click()
    page.locator(".git-side .gf-open").first.click()
    modes = page.locator(".git-diff .gview button")
    edges = modes.evaluate_all(
        "bs => bs.map(b => { const r = b.getBoundingClientRect(); return [r.left, r.right]; })"
    )
    assert len(edges) == 4, edges
    assert [round(b[0] - a[1], 2) for a, b in itertools.pairwise(edges)] == [-1] * 3
    page.keyboard.press("Shift")  # a key first, so the focus below is a keyboard user's
    split = page.get_by_role("button", name="split", exact=True)
    split.focus()
    z = "b => b.matches(':focus-visible') ? +getComputedStyle(b).zIndex : null"
    pressed = page.locator(".git-diff .gview [aria-pressed=true]").evaluate(
        "b => +getComputedStyle(b).zIndex"
    )
    assert split.evaluate(z) > pressed, split.evaluate(z)
    assert errors == [], errors


def test_the_refs_filter_lists_refs_in_its_groups_order(open_page: OpenPage, git_port: int) -> None:
    """The Refs list ran in git's refname order: the switched-off agent6 refs came first."""
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.get_by_role("button", name="Refs", exact=True).click()
    kinds = page.locator(".gfilter-item .gref").evaluate_all(
        "gs => gs.map(g => g.classList[1]).filter((k, i, all) => all.indexOf(k) === i)"
    )
    groups = page.locator(".gfilter-group").all_inner_texts()
    assert kinds == ["branch", "remote", "tag", "agent6"], kinds
    assert [g.split(" (")[0] for g in groups] == ["Branches", "Remotes", "Tags", "agent6 refs"]
    assert errors == [], errors


def test_a_focused_list_toggle_scrolls_under_the_panels_head(
    open_page: OpenPage, git_port: int, tmp_path: pathlib.Path
) -> None:
    """A focused list or tree toggle, raised over its neighbours, painted over the sticky head."""
    sha = _long_history(tmp_path)  # forty files, so the commit panel scrolls
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/{sha}")
    tree = page.get_by_role("button", name="tree", exact=True)
    tree.wait_for()
    page.keyboard.press("Shift")  # a key first, so the focus below is a keyboard user's
    tree.focus()
    under_head = """t => {
      const side = t.closest('.git-side'), head = side.querySelector('.git-side-head');
      side.scrollTop += t.getBoundingClientRect().top - head.getBoundingClientRect().top - 4;
      const r = t.getBoundingClientRect();
      const top = document.elementFromPoint(r.left + r.width / 2, r.top + 4);
      return !!top.closest('.git-side-head'); }"""
    assert tree.evaluate(under_head), "the focused toggle paints over the panel's head"
    assert errors == [], errors


def test_a_disabled_ref_in_the_filter_reads_not_allowed(open_page: OpenPage, git_port: int) -> None:
    """A ref of an unticked group kept the pointer cursor while its checkbox was disabled."""
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.get_by_role("button", name="Refs", exact=True).click()
    off = page.locator(".gfilter-item.off").first  # the agent6 refs' group starts unticked
    off.wait_for()
    assert off.evaluate("e => getComputedStyle(e).cursor") == "not-allowed"
    assert errors == [], errors


def test_a_handle_between_the_graph_and_the_panel_resizes_the_graph(
    open_page: OpenPage, git_port: int
) -> None:
    """The graph and the side panel kept a fixed split, where the Files tab offers a handle."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    handle = page.get_by_role("separator", name="Graph width", exact=True)
    # With nothing selected the panel is hidden and so is its handle; a commit brings both.
    page.wait_for_selector(".git-side > .empty", state="attached")
    expect(handle).to_be_hidden()
    page.locator(".gc-row").first.click()
    page.wait_for_selector(".git-side .gf")
    expect(handle).to_be_visible()
    graph = page.locator(".git-graph")
    before = graph.bounding_box()
    handle.focus()
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowRight")
    after = graph.bounding_box()
    assert before and after and round(after["width"] - before["width"]) == 40, (before, after)
    page.locator(".git-side .gf").first.click()
    page.wait_for_selector(".git-diff .diff")
    expect(handle).to_be_hidden()
    assert errors == [], errors


def test_a_column_is_one_row_tall_at_a_larger_default_font(
    open_page: OpenPage, git_port: int
) -> None:
    """At a 20px default font each row was 37.5px and its columns 30px, so every line broke."""
    page, errors = open_page(git_port)
    _default_font(page, 20)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.wait_for_selector(".gc-row")
    boxes = page.locator(".gc-row").evaluate_all(
        """rows => rows.map(r => { const a = r.getBoundingClientRect();
          const s = r.querySelector('svg').getBoundingClientRect();
          return [a.height, s.top - a.top, s.height]; })"""
    )
    assert len(boxes) == 4 and all(b == [37.5, 0, 37.5] for b in boxes), boxes
    assert errors == [], errors


def test_the_graph_handle_stops_where_the_stylesheet_stops_the_graph(
    open_page: OpenPage, git_port: int
) -> None:
    """At a 20px default font the handle offered 320px of a 400px graph and stored unseen widths."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    _default_font(page, 20)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/HEAD")
    graph = page.locator(".git-graph")
    handle = page.get_by_role("separator", name="Graph width", exact=True)
    handle.focus()
    expect(handle).to_have_attribute("aria-valuemin", "400")
    stored = "() => localStorage.getItem('a6-git-graph-w')"
    drawn = "g => Math.round(g.getBoundingClientRect().width) + 'px'"
    for key in ("ArrowLeft", "ArrowRight"):
        for _ in range(40):
            page.keyboard.press(key)
        assert page.evaluate(stored) == graph.evaluate(drawn), key
    expect(handle).to_have_attribute("aria-valuemax", graph.evaluate(drawn)[:-2])
    assert errors == [], errors


def test_commit_staged_stands_as_tall_as_the_message_beside_it(
    open_page: OpenPage, dirty_git_port: int
) -> None:
    """Commit staged was a 26px mini button beside the 32px message field."""
    page, errors = open_page(dirty_git_port)
    page.set_viewport_size({"width": 1440, "height": 900})  # a side panel wide enough for both
    page.goto(f"http://127.0.0.1:{dirty_git_port}/#/git/worktree")
    message = page.locator(".git-commit textarea").bounding_box()
    commit = page.get_by_role("button", name="Commit staged", exact=True).bounding_box()
    assert message and commit, (message, commit)
    assert (commit["y"], commit["height"]) == (message["y"], message["height"]), (message, commit)
    assert errors == [], errors


def test_the_git_toolbar_controls_share_one_height_and_fit_their_values(
    open_page: OpenPage, git_port: int
) -> None:
    """Every toolbar control is one height, and the branch select fits its branch, not the row."""
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.wait_for_selector(".gc-row")
    heights = (
        page.locator(".git-bar")
        .locator("button, select, input")
        .evaluate_all(
            "els => els.filter(e => e.offsetParent)"
            ".map(e => Math.round(e.getBoundingClientRect().height))"
        )
    )
    assert len(heights) >= 7 and len(set(heights)) == 1, heights
    select = page.locator(".git-branch select").first
    assert select.evaluate("e => e.getBoundingClientRect().width") < 200
    assert errors == [], errors


def test_the_fetch_row_hides_in_a_repository_without_a_remote(
    open_page: OpenPage, git_port: int
) -> None:
    """With no remote to fetch from, the toolbar shows no Fetch or Fetch PR."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.wait_for_selector(".gc-row")
    expect(page.locator(".git-fetch")).to_be_hidden()
    expect(page.get_by_role("button", name="Fetch PR")).to_be_hidden()
    assert errors == [], errors


@pytest.mark.parametrize(
    ("button", "fetched"), [("Fetch", "fetched up: main"), ("Fetch PR", "fetched up/pr/3 at ")]
)
def test_a_press_fetches_from_no_url_the_page_did_not_show(
    open_page: OpenPage,
    git_port: int,
    tmp_path: pathlib.Path,
    tmp_path_factory: pytest.TempPathFactory,
    button: str,
    fetched: str,
) -> None:
    """A press fetched from the URL a command wrote after the page showed the remote's old one.

    The refusal leaves the new URL on the page and the button ready, so a second press fetches.
    """
    from playwright.sync_api import expect

    upstream = tmp_path_factory.mktemp("upstream")
    _git(upstream, "init", "-q", "-b", "main")
    _git(upstream, "commit", "-q", "--allow-empty", "-m", "upstream")
    _git(upstream, "update-ref", "refs/pull/3/head", "HEAD")
    _git(tmp_path, "remote", "add", "first", "/srv/first")
    _git(tmp_path, "remote", "add", "up", "/srv/shown")
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.wait_for_selector(".gc-row")
    row, toasts = page.locator(".git-fetch"), page.locator("#toasts")
    expect(row).to_contain_text("from /srv/first")
    row.get_by_title("the remote to fetch from").select_option("up")
    expect(row).to_contain_text("from /srv/shown")
    _git(tmp_path, "remote", "set-url", "up", str(upstream))
    row.get_by_placeholder("PR #").fill("3")
    press = row.get_by_role("button", name=button, exact=True)
    press.click()
    expect(toasts).to_contain_text(
        "the remote's URL changed since this page loaded: it was /srv/shown, it is"
        f" {upstream}. Check it, then press {button} again."
    )
    expect(row).to_contain_text(f"from {upstream}")
    assert _git(tmp_path, "for-each-ref", "refs/remotes/up") == ""
    press.click()
    expect(toasts).to_contain_text(fetched)
    assert [e for e in errors if "status of 409" not in e] == [], errors


def test_a_commit_past_the_column_cap_keeps_its_dot(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """Twenty branches off one root: the commits on columns past the 16th drew no dot."""
    from playwright.sync_api import expect

    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "root")
    for n in range(20):
        _git(tmp_path, "checkout", "-q", "-b", f"f{n}", "main")
        _git(tmp_path, "commit", "-q", "--allow-empty", "-m", f"feature {n}")
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/git")
    rows = page.locator(".gc-row")
    expect(rows).to_have_count(21)
    assert rows.evaluate_all("rs => rs.filter(r => !r.querySelector('circle')).length") == 0
    assert errors == [], errors


def test_an_empty_repository_reads_as_one(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """A repository with no commits read 'no refs selected', as if the filter hid its history."""
    from playwright.sync_api import expect

    _git(tmp_path, "init", "-q", "-b", "main")
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/git")
    expect(page.locator(".git-graph .empty")).to_have_text("no commits yet")
    assert errors == [], errors


def test_a_detached_head_reads_as_detached(
    open_page: OpenPage, git_port: int, tmp_path: pathlib.Path
) -> None:
    """The branch list named the first branch, with Switch on, and the commit panel lost HEAD."""
    from playwright.sync_api import expect

    sha = _git(tmp_path, "rev-parse", "main^1")
    _git(tmp_path, "checkout", "-q", "--detach", sha)
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/{sha}")
    branch = page.locator(".git-branch select").first
    expect(branch.locator("option:checked")).to_have_text(f"HEAD (detached at {sha[:7]})")
    switch = page.get_by_role("button", name="Switch", exact=True)
    review = page.get_by_role("button", name="Review…", exact=True)
    expect(switch).to_be_disabled()
    expect(review).to_be_disabled()
    for badges in (
        page.locator(f'.gc-row[data-sha="{sha}"] .gref'),
        page.locator(".gd-subject .gref"),
    ):
        expect(badges.first).to_have_text("HEAD")
        expect(badges.first).to_have_attribute("title", "HEAD · detached HEAD")
    branch.select_option("main")
    expect(switch).to_be_enabled()
    expect(review).to_be_enabled()
    assert errors == [], errors


def test_the_refs_filter_hangs_under_its_button_and_escape_refocuses_it(
    open_page: OpenPage, git_port: int
) -> None:
    """The Refs filter opens just under Refs, which reads open; Escape puts focus back on Refs."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.wait_for_selector(".gc-row")
    refs = page.get_by_role("button", name="Refs", exact=True)
    refs.click()
    expect(page.get_by_role("searchbox")).to_be_focused()
    expect(refs).to_have_attribute("aria-expanded", "true")
    button, popup = refs.bounding_box(), page.locator(".gfilter").bounding_box()
    assert button and popup
    assert 0 <= popup["y"] - (button["y"] + button["height"]) <= 8
    assert abs(popup["x"] - button["x"]) <= 1
    page.keyboard.press("Escape")
    expect(page.locator(".gfilter")).to_be_hidden()
    expect(refs).to_be_focused()
    expect(refs).to_have_attribute("aria-expanded", "false")
    assert errors == [], errors


def test_the_git_panes_lay_out_by_their_own_width(open_page: OpenPage, git_port: int) -> None:
    """At 820px the graph drops its author column and the compare puts head under base."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.set_viewport_size({"width": 820, "height": 900})
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/HEAD")
    page.wait_for_selector(".gc-row")
    expect(page.locator(".gc-author").first).to_be_hidden()
    page.get_by_role("button", name="Compare", exact=True).click()
    base = page.get_by_label("Base", exact=True).bounding_box()
    head = page.get_by_label("Head", exact=True).bounding_box()
    assert base and head and head["y"] >= base["y"] + base["height"]
    assert errors == [], errors


def test_graph_columns_read_at_three_to_one_in_the_light_theme(
    open_page: OpenPage, git_port: int
) -> None:
    """Every column reads at 3:1 on the light page; the dark theme's pastels read 1.9 to 2.3:1."""
    page, errors = open_page(git_port)
    page.emulate_media(color_scheme="light")
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.wait_for_selector(".gc-row")
    ratios = page.evaluate(
        """() => {
          const lum = c => c.match(/[\\d.]+/g).slice(0, 3).map(v => v / 255)
            .map(v => v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)
            .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
          const bg = lum(getComputedStyle(document.body).backgroundColor);
          return [...document.querySelectorAll('.gc-columns :is(path, circle)')].map(e => {
            const l = lum(getComputedStyle(e).stroke);
            return (Math.max(l, bg) + 0.05) / (Math.min(l, bg) + 0.05);
          });
        }"""
    )
    assert len(ratios) > 4 and min(ratios) >= 3, ratios
    assert errors == [], errors


def test_a_wrapped_file_path_breaks_after_a_slash(open_page: OpenPage, port: int) -> None:
    """A rename's two paths wrap between folders; Chromium cut 'lane_watch.p' from its 'y'."""
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/")
    page.wait_for_selector("#view")
    lines = page.evaluate(
        """() => {
          const box = el('div'); box.style.width = '180px'; document.body.appendChild(box);
          const p = filePath({path: 'src/agent6/app/child_wait.py',
            old_path: 'src/agent6/app/lane_watch.py'}, false);
          box.appendChild(p);
          const lines = [''];
          let top = null;
          const walk = document.createTreeWalker(p, NodeFilter.SHOW_TEXT);
          for (let n = walk.nextNode(); n; n = walk.nextNode()) {
            for (let i = 0; i < n.length; i++) {
              const r = document.createRange(); r.setStart(n, i); r.setEnd(n, i + 1);
              const y = r.getBoundingClientRect().top;
              if (top !== null && y > top + 2) lines.push('');
              top = y; lines[lines.length - 1] += n.data[i];
            }
          }
          return lines;
        }"""
    )
    assert len(lines) > 2, lines
    assert all(line.endswith(("/", " ")) for line in lines[:-1]), lines
    assert errors == [], errors


def test_a_file_name_wraps_whole_after_its_folder(open_page: OpenPage, port: int) -> None:
    """'docs/acp.md → docs/acp-protocol.md' broke at the hyphen, where a break after 'docs/' fit."""
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/")
    page.wait_for_selector("#view")
    lines = page.evaluate(
        """() => {
          const box = el('div'); box.style.width = '25ch'; document.body.appendChild(box);
          const p = filePath({path: 'docs/acp-protocol.md', old_path: 'docs/acp.md'}, false);
          box.appendChild(p);
          box.style.fontFamily = getComputedStyle(p).fontFamily;
          box.style.fontSize = getComputedStyle(p).fontSize;
          const lines = [''];
          let top = null;
          const walk = document.createTreeWalker(p, NodeFilter.SHOW_TEXT);
          for (let n = walk.nextNode(); n; n = walk.nextNode()) {
            for (let i = 0; i < n.length; i++) {
              const r = document.createRange(); r.setStart(n, i); r.setEnd(n, i + 1);
              const y = r.getBoundingClientRect().top;
              if (top !== null && y > top + 2) lines.push('');
              top = y; lines[lines.length - 1] += n.data[i];
            }
          }
          return lines;
        }"""
    )
    assert lines == ["docs/acp.md → docs/", "acp-protocol.md"], lines
    assert errors == [], errors


def test_a_long_ref_name_shows_whole_in_the_refs_filter(
    open_page: OpenPage, git_port: int, tmp_path: pathlib.Path
) -> None:
    """A name past the graph badge's cap shows whole in the filter, its sha in the shas' column."""
    name = "topic/a-long-branch-name-the-row-has-room-for"
    _git(tmp_path, "branch", name)
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.wait_for_selector(".gc-row")
    page.get_by_role("button", name="Refs", exact=True).click()
    badge = page.locator(".gfilter-item .gref", has_text=name)
    assert badge.get_attribute("title") == name + " · branch"
    assert badge.evaluate("b => b.scrollWidth <= b.clientWidth")
    shas = page.locator(".gfilter-item .gref + .mono").evaluate_all(
        "ss => ss.map(s => Math.round(s.getBoundingClientRect().right))"
    )
    assert len(set(shas)) == 1, shas
    assert errors == [], errors


def test_the_side_and_diff_heads_line_up_with_the_page(open_page: OpenPage, git_port: int) -> None:
    """The side panel's heading starts where its content does, the diff's where the toolbar does."""
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.wait_for_selector(".gc-row")
    page.locator(".gc-row").first.click()
    page.wait_for_selector(".git-side .gf")
    left = "e => Math.round(e.getBoundingClientRect().left)"
    assert page.locator(".git-side-head h3").evaluate(left) == page.locator(".gd").evaluate(left)
    toolbar = page.locator(".git-bar button").first.evaluate(left)
    page.locator(".git-side .gf .gf-path").first.click()
    page.wait_for_selector(".git-diff .diff")
    assert page.locator(".git-diff-head button").first.evaluate(left) == toolbar
    assert page.locator(".git-diff-body .gf-patch").evaluate(left) == toolbar
    assert errors == [], errors


def test_a_commits_parent_label_sits_on_its_sha_buttons_baseline(
    open_page: OpenPage, git_port: int
) -> None:
    """The 'parents' label and its sha buttons share a baseline; the label sat 3px higher."""
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/main")
    page.wait_for_selector(".gd-meta button")
    baselines = page.evaluate(
        """() => {
          const label = [...document.querySelectorAll('.gd-meta .k')]
            .find(k => k.textContent === 'parents');
          const at = e => { const probe = el('span'); probe.style.display = 'inline-block';
            e.appendChild(probe); return probe.getBoundingClientRect().top; };
          return [at(label), at(label.nextElementSibling.querySelector('button'))];
        }"""
    )
    assert abs(baselines[0] - baselines[1]) < 0.5, baselines
    assert errors == [], errors


def test_the_compare_hint_reads_as_a_note(open_page: OpenPage, git_port: int) -> None:
    """The line under the pickers is small muted text, as quiet as the line it explains."""
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.wait_for_selector(".gc-row")
    page.get_by_role("button", name="Compare", exact=True).click()
    style = "e => [getComputedStyle(e).fontSize, getComputedStyle(e).color]"
    hint = page.locator(".gcmp .hint").evaluate(style)
    muted = page.locator(".gcmp-result .empty").evaluate(style)
    assert hint == ["12px", muted[1]], (hint, muted)
    assert errors == [], errors


def test_the_compare_pickers_placeholders_fit_their_fields(
    open_page: OpenPage, git_port: int
) -> None:
    """Side by side at 1440px, each picker's placeholder fits; both were cut mid-word."""
    page, errors = open_page(git_port)
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.wait_for_selector(".gc-row")
    page.get_by_role("button", name="Compare", exact=True).click()
    fits = page.locator(".gcmp-pick input").evaluate_all(
        """inputs => inputs.map(i => {
          const s = getComputedStyle(i), text = document.createElement('canvas').getContext('2d');
          text.font = s.font;
          const room = i.clientWidth - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight);
          return text.measureText(i.placeholder).width <= room;
        })"""
    )
    assert fits == [True, True]
    assert errors == [], errors


def test_a_commits_dates_never_break_mid_token_on_a_phone(
    open_page: OpenPage, git_port: int
) -> None:
    """A date wraps only before its zone; it broke inside the date or the time."""
    page, errors = open_page(git_port)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/main")
    page.wait_for_selector(".gd-meta button")
    value = "xpath=following-sibling::*[1]"
    date_lines = (
        page.locator(".gd-meta .k", has_text="author")
        .locator(value)
        .evaluate(
            """e => {
          const walk = document.createTreeWalker(e, NodeFilter.SHOW_TEXT);
          for (let n = walk.nextNode(); n; n = walk.nextNode()) {
            const at = n.data.search(/\\d{4}-\\d\\d-\\d\\d/);
            if (at < 0) continue;
            const range = document.createRange();
            range.setStart(n, at); range.setEnd(n, at + 19);
            return range.getClientRects().length;
          }
        }"""
        )
    )
    assert date_lines == 1
    assert errors == [], errors


def test_a_commit_body_wraps_a_hard_wrapped_item_once(
    open_page: OpenPage, git_port: int, tmp_path: pathlib.Path
) -> None:
    """An item git wrapped reads as one block whose lines hang under its text.

    The panel kept git's hard wraps and wrapped each line again into ragged fragments.
    """
    item = (
        "an item whose text the author wrapped at seventy-two columns, as the\n"
        "  convention asks, and which then went on for a while longer"
    )
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "subject\n\n- " + item)
    sha = _git(tmp_path, "rev-parse", "HEAD")
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/{sha}")
    page.wait_for_selector(".gd-body")
    assert "as the convention asks" in page.locator(".gd-body").inner_text()
    lefts = page.locator(".gd-body .gd-line").first.evaluate(
        """line => { const range = document.createRange(); range.selectNodeContents(line.lastChild);
          return [...range.getClientRects()].map(r => Math.round(r.left)); }"""
    )
    assert len(lefts) > 1 and len(set(lefts)) == 1, lefts
    assert errors == [], errors


def test_a_phone_presses_inline_when_split_has_no_room(open_page: OpenPage, git_port: int) -> None:
    """With split chosen, a phone shows inline pressed and split disabled; split read pressed."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.add_init_script("localStorage.setItem('a6-diff-mode', 'split')")
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/feature?path=b.txt")
    expect(page.locator(".git-diff .diff")).to_be_visible()
    expect(page.locator(".git-diff .gview [aria-pressed=true]")).to_have_text("inline")
    expect(page.locator(".git-diff .gview button", has_text="split")).to_be_disabled()
    expect(page.locator(".git-diff")).to_contain_text("split needs a wider pane")
    assert page.evaluate("localStorage.getItem('a6-diff-mode')") == "split"
    assert errors == [], errors


@pytest.mark.parametrize("width", [390, 820])
def test_a_narrow_diff_head_keeps_its_controls_on_one_line(
    open_page: OpenPage, git_port: int, width: int
) -> None:
    """Under the path the diff's controls took three rows on a phone, and two at 820px."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/feature?path=b.txt")
    expect(page.locator(".git-diff .diff-blame")).to_be_enabled()
    controls = page.locator(".git-diff-head").locator("button:not(.copy-text), a")
    tops = controls.evaluate_all("es => es.map(e => Math.round(e.getBoundingClientRect().top))")
    assert len(tops) == 10 and len(set(tops[1:])) == 1, tops  # past the back button
    assert errors == [], errors


def test_the_working_tree_row_joins_head_with_a_dashed_line(
    open_page: OpenPage, dirty_git_port: int
) -> None:
    """A dashed line leaves the working tree's dot and enters HEAD's; the row floated, unjoined."""
    page, errors = open_page(dirty_git_port)
    page.goto(f"http://127.0.0.1:{dirty_git_port}/#/git")
    page.wait_for_selector(".gc-wt")
    head = page.locator(".gc-row:not(.gc-wt)").first  # HEAD is the newest commit here
    assert head.locator("circle").get_attribute("r") == "5"
    assert page.locator(".gc-wt path.wt").count() == 1
    assert head.locator("path.wt").count() == 1
    assert errors == [], errors


def test_the_working_tree_rows_say_untracked_and_staged(
    open_page: OpenPage, dirty_git_port: int, tmp_path: pathlib.Path
) -> None:
    """An untracked file reads U, not A, and a row says when its changes are staged."""
    _git(tmp_path, "add", "b.txt")
    (tmp_path / "b.txt").write_text("one\ntwo\nthree\nfour\nfive\n", encoding="utf-8")
    page, errors = open_page(dirty_git_port)
    page.goto(f"http://127.0.0.1:{dirty_git_port}/#/git/worktree")
    page.wait_for_selector(".git-side .gf")

    def row(path: str) -> tuple[str, str]:
        found = page.locator(f".git-side .gf[data-path='{path}']")
        index = found.locator(".gf-index")
        return found.locator(".gf-st").inner_text(), index.inner_text() if index.count() else ""

    assert row("new.txt") == ("U", "")
    assert row("dir/g.txt") == ("R", "staged")
    assert row("b.txt") == ("M", "partly staged")
    assert row("logo.png") == ("M", "")
    assert errors == [], errors


@pytest.mark.parametrize(
    ("width", "resize"), [(1280, False), (1280, True), (820, False), (390, False)]
)
def test_the_working_tree_rows_keep_one_slot_per_verb(
    open_page: OpenPage, dirty_git_port: int, tmp_path: pathlib.Path, width: int, resize: bool
) -> None:
    """The buttons fell below the file at 1280px and lost their columns in the narrowest panel."""
    from playwright.sync_api import expect

    _git(tmp_path, "add", "b.txt")
    (tmp_path / "b.txt").write_text("one\ntwo\nthree\nfour\nfive\n", encoding="utf-8")
    long_path = "dir/notes-for-the-next-release-of-the-desktop-application.txt"
    (tmp_path / long_path).write_text("notes\n", encoding="utf-8")
    page, errors = open_page(dirty_git_port)
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(f"http://127.0.0.1:{dirty_git_port}/#/git/worktree")
    row = page.locator(".git-side .gf[data-path='b.txt']")
    expect(row.locator(".gf-acts button")).to_have_text(["Stage", "Unstage", "Discard…"])
    if resize:
        page.get_by_role("separator", name="Graph width").focus()
        for _ in range(12):  # widen the graph to its limit
            page.keyboard.press("ArrowRight")

    buttons = page.locator(".git-side .gf-acts button")
    positions = buttons.evaluate_all(
        """bs => bs.map(b => {
          const r = b.getBoundingClientRect(), y = r.top + r.height / 2;
          const badge = b.closest('.gf').querySelector('.gf-st').getBoundingClientRect();
          return [b.textContent, Math.round(r.left), badge.top <= y && y <= badge.bottom];
        })"""
    )
    slots: dict[str, set[int]] = {}
    for verb, left, beside in positions:
        assert beside == (width == 1280 and not resize), (width, verb, positions)
        slots.setdefault(verb, set()).add(left)
    assert len(slots) == 3 and all(len(x) == 1 for x in slots.values()), (width, slots)
    if not resize:
        paths = page.locator(".git-side .gf-path").evaluate_all(
            "ps => ps.map(p => Math.round(p.getBoundingClientRect().width))"
        )
        assert min(paths) > 100, (width, paths)
    assert page.locator(f".gf[data-path='{long_path}']").evaluate(
        """row => {
          const path = row.querySelector('.gf-path'), text = path.getBoundingClientRect();
          const button = row.querySelector('.gf-acts button').getBoundingClientRect();
          return text.height > parseFloat(getComputedStyle(path).lineHeight) &&
            (text.right <= button.left || text.bottom <= button.top);
        }"""
    )
    assert page.locator("html, .git-side, .gf, .gf-open, .gf-acts, .gf-acts button").evaluate_all(
        "es => es.every(e => e.scrollWidth <= e.clientWidth)"
    )
    for button in buttons.all():
        button.click(trial=True)
    row.get_by_role("button", name="Stage", exact=True).click()
    expect(row.locator(".gf-index")).to_have_text("staged")
    row.get_by_role("button", name="Unstage", exact=True).click()
    expect(row.locator(".gf-index")).to_have_count(0)
    row.locator(".gf-open").click()
    expect(page.locator(".git-diff .diff")).to_be_visible()
    assert errors == [], errors


def test_an_added_images_one_side_takes_the_whole_width(
    open_page: OpenPage, git_port: int, tmp_path: pathlib.Path
) -> None:
    """An added image's only figure spans the diff; it took half and left the other half empty."""
    sha = _git(tmp_path, "rev-parse", "main^1")  # the commit that adds logo.png
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/{sha}?path=logo.png")
    page.wait_for_selector(".git-img img")
    wrap = page.locator(".git-img").bounding_box()
    figure = page.locator(".git-img figure").bounding_box()
    assert wrap and figure and figure["width"] > 0.9 * wrap["width"]
    assert errors == [], errors


def test_an_svgs_caption_leaves_out_a_pixel_size_it_lacks(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """A viewBox-only SVG's caption gave the browser's default box, 150x150 (300x300 in Firefox)."""
    from playwright.sync_api import expect

    _git(tmp_path, "init", "-q", "-b", "main")
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96"><circle r="9"/></svg>\n'
    (tmp_path / "logo.svg").write_text(svg, encoding="utf-8")
    _git(tmp_path, "add", "logo.svg")
    _git(tmp_path, "commit", "-q", "-m", "add the logo")
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/git/commit/main?path=logo.svg")
    page.wait_for_selector(".git-img img")
    expect(page.locator(".git-img figcaption")).to_have_text(f"after · {len(svg)}B")
    assert errors == [], errors


def test_a_long_revision_ends_its_compare_field_with_an_ellipsis(
    open_page: OpenPage, git_port: int, tmp_path: pathlib.Path
) -> None:
    """A compare field cut a long branch name mid-glyph, where the toolbar's fields end in '…'."""
    from playwright.sync_api import expect

    name = "topic/a-really-long-branch-name-that-explains-the-whole-change"
    _git(tmp_path, "branch", name)
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/compare/main..{name.replace('/', '%2F')}")
    head = page.get_by_role("combobox", name="Head", exact=True)
    expect(head).to_have_value(name)
    cut = "i => [i.scrollWidth > i.clientWidth, getComputedStyle(i).textOverflow]"
    assert head.evaluate(cut) == [True, "ellipsis"]
    assert errors == [], errors


def test_a_side_panels_loading_and_error_lines_keep_their_contents_margins(
    open_page: OpenPage, git_port: int
) -> None:
    """A failed commit's error sat on the head's border and a failed compare's on the hint."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    gap = "([a, b]) => b.getBoundingClientRect().top - a.getBoundingClientRect().bottom"
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/{'0' * 40}")
    expect(page.locator(".git-side .err")).to_be_visible()
    above = page.locator(".git-side-head, .git-side .err")
    assert above.evaluate_all(gap) == 8
    page.goto(f"http://127.0.0.1:{git_port}/#/git/compare/nope..main")
    expect(page.locator(".gcmp-result .err")).to_be_visible()
    assert page.locator(".gcmp .hint, .gcmp-result .err").evaluate_all(gap) == 10
    assert [e for e in errors if "status of 422" not in e] == [], errors


# A view of the Git page, the read it needs, the diff's mode, and what the read brings.
READS = [
    pytest.param("commit/main", "commit/*", "inline", ".gd-subject", id="a commit"),
    pytest.param("compare/v1..v2", "compare?*", "inline", ".gcmp-sum", id="a comparison"),
    pytest.param("commit/main?path=b.txt", "diff?*", "inline", ".dl.add", id="a diff"),
    pytest.param("commit/main?path=b.txt", "text?*", "new", ".sl.changed", id="a diff's new side"),
]


@pytest.mark.parametrize(("view", "read", "mode", "content"), READS)
def test_a_failed_read_of_the_git_page_offers_to_read_again(
    open_page: OpenPage, git_port: int, view: str, read: str, mode: str, content: str
) -> None:
    """With the server gone, a commit or a diff showed the reason and no way to read it again."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.add_init_script(f"localStorage.setItem('a6-diff-mode', '{mode}')")
    page.route(f"**/api/git/{read}", lambda route: route.abort())
    page.goto(f"http://127.0.0.1:{git_port}/#/git/{view}")
    again = page.locator(".git-body .err").get_by_role("button", name="Try again", exact=True)
    expect(again).to_be_visible()
    expect(again.locator("..")).to_contain_text("no answer from the agent6 web server")
    expect(page.locator(content)).to_have_count(0)
    page.unroute(f"**/api/git/{read}")
    entries = page.evaluate("history.length")
    again.click()
    expect(page.locator(content).first).to_be_visible()
    expect(again).to_have_count(0)
    assert page.evaluate("history.length") == entries
    assert [e for e in errors if "ERR_FAILED" not in e] == [], errors


@pytest.mark.parametrize(("view", "read", "mode", "content"), READS)
def test_a_refused_read_of_the_git_page_offers_no_second_one(
    open_page: OpenPage, git_port: int, view: str, read: str, mode: str, content: str
) -> None:
    """The server gives the same answer to the same request."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.add_init_script(f"localStorage.setItem('a6-diff-mode', '{mode}')")
    page.route(
        f"**/api/git/{read}", lambda route: route.fulfill(status=422, json={"error": "refused"})
    )
    page.goto(f"http://127.0.0.1:{git_port}/#/git/{view}")
    expect(page.locator(".git-body .err")).to_have_text("refused")
    expect(page.locator(content)).to_have_count(0)
    assert [e for e in errors if "status of 422" not in e] == [], errors


def test_a_linked_compare_names_the_working_tree_as_the_picker_does(
    open_page: OpenPage, dirty_git_port: int
) -> None:
    """A compare link filled the head field with 'WORKTREE' and summed it up as 'WORKTREE (...)'."""
    from playwright.sync_api import expect

    page, errors = open_page(dirty_git_port)
    page.goto(f"http://127.0.0.1:{dirty_git_port}/#/git/compare/HEAD..WORKTREE")
    expect(page.get_by_role("combobox", name="Head", exact=True)).to_have_value("working tree")
    summary = page.locator(".gcmp-sum")
    expect(summary).to_contain_text("→ working tree")
    expect(summary).not_to_contain_text("WORKTREE")
    assert errors == [], errors


def test_a_side_panels_error_wraps_a_long_revision_on_a_phone(
    open_page: OpenPage, git_port: int
) -> None:
    """A failed commit's error ran its 40-character revision past a phone's screen."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/{'0' * 40}")
    error = page.locator(".git-side .err")
    expect(error).to_contain_text("0" * 40)
    assert error.evaluate("e => e.scrollWidth <= e.clientWidth"), "the revision overflows"
    assert [e for e in errors if "status of 422" not in e] == [], errors


def test_tab_from_a_revision_field_moves_past_its_list(open_page: OpenPage, git_port: int) -> None:
    """Tab from the head field landed in its open list, which closed and dropped the focus."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/compare/v1..main")
    listed = page.get_by_role("button", name="list", exact=True)
    expect(listed).to_be_visible()  # the compare's file list holds the next Tab stop
    head = page.get_by_role("combobox", name="Head", exact=True)
    head.focus()
    expect(page.locator("#gpick-head [role=option]").first).to_be_visible()
    page.keyboard.press("Tab")
    expect(page.locator(".gpick").last.get_by_role("button", name="regex")).to_be_focused()
    page.keyboard.press("Tab")
    expect(page.locator("#gpick-head")).to_have_count(0)
    expect(listed).to_be_focused()
    assert errors == [], errors
