from __future__ import annotations

import pathlib
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pytest

from agent6.ui.web import git_model
from tests.unit.test_git_history import _git
from tests.web import test_files_preview_browser, test_review_evidence, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page, Route

pytestmark = pytest.mark.browser
browser = test_files_preview_browser.browser
open_page = test_web_browser.open_page
dirty_git_port = test_web_browser.dirty_git_port
evidence = test_review_evidence.evidence
git_port = test_web_browser.git_port


def test_compare_counts_commits_on_each_side(
    open_page: Callable[[int], tuple[Page, list[str]]], dirty_git_port: int
) -> None:
    """Compare counts commits rather than changed files or rows on the graph page."""
    from playwright import sync_api

    page, errors = open_page(dirty_git_port)
    for revisions, count in [
        ("v1..main", "3 commits"),
        ("v1..feature", "1 commit"),
        ("main..feature", "2 behind"),
        ("feature..main~1", "1 ahead, 1 behind"),
        ("main..HEAD", "0 commits"),
        ("v1..WORKTREE", "3 commits and uncommitted changes"),
    ]:
        page.goto(f"http://127.0.0.1:{dirty_git_port}/#/git/compare/{revisions}")
        sync_api.expect(page.locator(".gcmp-result").get_by_text(count, exact=True)).to_be_visible()
    assert not errors


def test_reopening_compare_reads_current_working_tree_status(
    open_page: Callable[[int], tuple[Page, list[str]]], git_port: int, tmp_path: pathlib.Path
) -> None:
    """Changes between commits are not dirty files, and a later untracked file is one.

    The graph's working-tree row kept the status of its last refresh, so it disagreed with the
    status Compare read.
    """
    from playwright import sync_api

    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/compare/v1..WORKTREE")
    result = page.locator(".gcmp-result")
    worktree = page.locator(".gc-wt")
    close = page.get_by_role("button", name="Close Compare", exact=True)
    reopen = page.get_by_role("button", name="Compare", exact=True)
    sync_api.expect(result.get_by_text("3 commits", exact=True)).to_be_visible()
    sync_api.expect(worktree).to_have_count(0)
    close.click()
    new = tmp_path / "untracked.txt"
    new.write_text("not in HEAD\n")
    reopen.click()
    sync_api.expect(result).to_contain_text(new.name)
    sync_api.expect(result).to_contain_text("3 commits and uncommitted changes")
    sync_api.expect(worktree.locator(".gc-end")).to_have_text("head")
    close.click()
    new.unlink()
    reopen.click()
    sync_api.expect(result.get_by_text("3 commits", exact=True)).to_be_visible()
    sync_api.expect(worktree).to_have_count(0)
    assert not errors


def test_compare_keeps_the_whole_graph_and_highlights_what_it_counts(
    open_page: Callable[[int], tuple[Page, list[str]]],
    dirty_git_port: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare narrowed the graph to the compared commits, and a phone's Graph closed Compare.

    The graph keeps every commit and walks from both ends, so a head outside the ref filter
    shows; two-commit pages extend the highlight as they load. On a phone, Graph shows the
    highlighted graph, Show Compare brings the panel back, and Close Compare ends the compare.
    """
    from playwright import sync_api

    monkeypatch.setattr(git_model, "GRAPH_PAGE", 2)
    page, errors = open_page(dirty_git_port)
    page.goto(
        f"http://127.0.0.1:{dirty_git_port}/#/git/compare/main~1..refs%2Fagent6%2Frun-2%2Fhead"
    )
    sync_api.expect(page.locator(".gcmp-result")).to_contain_text("2 ahead, 1 behind")
    more = page.get_by_role("button", name="Load more")
    for _ in range(2):
        more.click()
    sync_api.expect(more).to_have_count(0)
    rows = page.locator(".gc-row .gc-text")
    sync_api.expect(rows).to_have_count(6)
    counts = page.locator(".git-bar .git-counts").first
    sync_api.expect(counts).to_have_text("5 commits · 5 of 7 refs")
    counted = page.locator(".gc-row.compared .gc-text")
    sync_api.expect(counted).to_have_count(3)
    assert set(counted.all_text_contents()) == {
        "chain-only commit",
        "feature: rename a.txt and grow it",
        "main: drop d.txt, add dir/f.txt",
    }
    base = page.locator(".gc-row", has=page.locator(".gc-end", has_text="base"))
    head = page.locator(".gc-row", has=page.locator(".gc-end", has_text="head"))
    sync_api.expect(base).to_contain_text("main: drop d.txt")
    sync_api.expect(base).to_have_accessible_description("compare base, in the compared range")
    sync_api.expect(head).to_contain_text("chain-only commit")
    sync_api.expect(head).to_have_accessible_description("compare head, in the compared range")
    merge = page.locator(".gc-row", has_text="merge feature")
    sync_api.expect(merge).to_have_accessible_description("")
    page.get_by_role("button", name="Close Compare").click()
    sync_api.expect(page.locator(".gc-row.compared, .gc-end")).to_have_count(0)
    sync_api.expect(rows).to_have_count(3)
    sync_api.expect(page.get_by_text("chain-only commit")).to_have_count(0)
    page.get_by_role("button", name="Compare", exact=True).click()
    sync_api.expect(counted).to_have_count(1)
    show = page.get_by_role("button", name="Show Compare", exact=True)
    heading = page.get_by_role("heading", name="Compare")
    sync_api.expect(show).to_be_hidden()
    page.set_viewport_size({"width": 390, "height": 844})
    page.get_by_role("button", name="Graph", exact=True).press("Enter")
    sync_api.expect(heading).to_be_hidden()
    sync_api.expect(page.locator(".gc-row.compared").first).to_be_visible()
    sync_api.expect(page.locator('.gc-row[tabindex="0"]')).to_be_focused()
    assert "#/git/compare/" in page.url
    show.click()
    sync_api.expect(heading).to_be_focused()
    page.get_by_role("button", name="Graph", exact=True).click()
    page.get_by_role("button", name="Close Compare").click()
    sync_api.expect(page.locator(".gc-row.compared")).to_have_count(0)
    sync_api.expect(show).to_be_hidden()
    assert page.url.endswith("#/git")
    page.set_viewport_size({"width": 1280, "height": 900})
    page.goto(f"http://127.0.0.1:{dirty_git_port}/#/git/compare/v1..WORKTREE")
    sync_api.expect(page.locator(".gc-wt .gc-end")).to_have_text("head")
    sync_api.expect(page.locator(".gc-wt")).to_have_class(re.compile(r"\bcompared\b"))
    more.click()
    sync_api.expect(more).to_have_count(0)
    sync_api.expect(base).to_contain_text("root commit")
    sync_api.expect(base).to_have_accessible_description("compare base")
    assert not errors


def test_shift_click_compares_the_opened_commit_with_another_row(
    open_page: Callable[[int], tuple[Page, list[str]]], git_port: int, tmp_path: pathlib.Path
) -> None:
    """Shift+click on a second graph row opened it instead of comparing the two.

    The ancestor is the base though its author date is newer, and of two unrelated commits the
    older is, though its row is higher. The opened commit stays the anchor for the next pick.
    """
    from playwright import sync_api

    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "backdated", "--date=2000-01-01T00:00Z")
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    base = page.get_by_role("combobox", name="Base")
    head = page.get_by_role("combobox", name="Head")
    summary = page.locator(".gcmp-sum")

    def row(subject: str) -> Locator:
        return page.locator(".gc-row", has_text=subject)

    row("merge feature").click()
    row("backdated").click(modifiers=["Shift"])
    sync_api.expect(base).to_have_value(re.compile(r"^\w{7} merge feature$"))
    sync_api.expect(head).to_have_value(re.compile(r"^\w{7} backdated$"))
    sync_api.expect(summary).to_contain_text("1 commit")
    sync_api.expect(row("backdated")).to_be_focused()
    assert page.evaluate("getSelection().toString()") == ""
    row("root commit").click(modifiers=["Shift"])
    sync_api.expect(base).to_have_value(re.compile(r"root commit$"))
    sync_api.expect(head).to_have_value(re.compile(r"merge feature$"))
    sync_api.expect(summary).to_contain_text("3 commits")
    row("main: drop").click()
    sync_api.expect(page.get_by_role("heading", name="Commit")).to_be_visible()
    row("feature: rename").click(modifiers=["Shift"])
    sync_api.expect(base).to_have_value(re.compile(r"feature: rename a.txt and grow it$"))
    sync_api.expect(head).to_have_value(re.compile(r"main: drop d.txt, add dir/f.txt$"))
    sync_api.expect(summary).to_contain_text("1 ahead, 1 behind")
    sync_api.expect(page.locator(".gc-row.compared")).to_have_count(2)
    sync_api.expect(row("feature: rename").locator(".gc-end")).to_have_text("base")
    sync_api.expect(row("main: drop").locator(".gc-end")).to_have_text("head")
    assert not errors


def test_shift_enter_on_a_focused_row_compares_from_the_keyboard(
    open_page: Callable[[int], tuple[Page, list[str]]], git_port: int
) -> None:
    """Shift+Enter on a graph row did what Enter does, so no key picked a range.

    With no commit opened it opens the row; after one, it compares, and the row keeps a visible
    focus.
    """
    from playwright import sync_api

    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    rows = page.locator(".gc-row")
    rows.first.focus()
    page.keyboard.press("Shift+Enter")
    sync_api.expect(page.get_by_role("heading", name="Commit")).to_be_visible()
    sync_api.expect(rows.first).to_have_attribute("aria-current", "true")
    page.keyboard.press("End")
    page.keyboard.press("Shift+Enter")
    sync_api.expect(page.get_by_role("combobox", name="Base")).to_have_value(
        re.compile(r"root commit$")
    )
    sync_api.expect(page.locator(".gc-row.compared")).to_have_count(3)
    sync_api.expect(rows.last).to_have_accessible_description("compare base")
    sync_api.expect(rows.first).to_have_accessible_description(
        "compare head, in the compared range"
    )
    sync_api.expect(rows.last).to_be_focused()
    assert rows.last.evaluate("r => r.matches(':focus-visible')")
    assert not errors


def test_compare_says_when_its_range_is_below_the_loaded_commits(
    open_page: Callable[[int], tuple[Page, list[str]]],
    git_port: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A highlight cut short by the page size read as the whole compared range.

    The toolbar names an end below the loaded commits, or counts the compared commits loaded,
    until Load more brings the rest.
    """
    from playwright import sync_api

    monkeypatch.setattr(git_model, "GRAPH_PAGE", 2)
    page, errors = open_page(git_port)
    counts = page.locator(".git-bar .git-counts").first
    more = page.get_by_role("button", name="Load more")
    page.goto(f"http://127.0.0.1:{git_port}/#/git/compare/v1..main")
    sync_api.expect(counts).to_contain_text("the base is below the loaded commits: Load more")
    more.click()
    sync_api.expect(counts).to_have_text("4 commits · 5 of 7 refs")
    page.goto(f"http://127.0.0.1:{git_port}/#/git/compare/main..feature")
    sync_api.expect(counts).to_contain_text("1 of 2 compared commits are loaded: Load more")
    more.click()
    sync_api.expect(counts).to_have_text("4 commits · 5 of 7 refs")
    assert not errors


def test_compare_scrolls_its_head_row_into_view_once(
    open_page: Callable[[int], tuple[Page, list[str]]], git_port: int, tmp_path: pathlib.Path
) -> None:
    """A compare whose head row sat below the fold left the reader at the top of the graph.

    The head row scrolls into view when the compare opens, not on a later repaint, and not when
    the reader scrolled while the compare loaded.
    """
    from playwright import sync_api

    for n in range(60):
        _git(tmp_path, "commit", "-q", "--allow-empty", "-m", f"empty {n}")
    page, errors = open_page(git_port)
    graph = page.locator(".git-graph")
    feature = page.locator(".gc-row", has_text="feature: rename")
    root = page.locator(".gc-row", has_text="root commit")
    page.goto(f"http://127.0.0.1:{git_port}/#/git/compare/v1..feature")
    sync_api.expect(feature.locator(".gc-end")).to_have_text("head")
    sync_api.expect(feature).to_be_in_viewport()
    graph.evaluate("g => { g.scrollTop = 0; }")
    sync_api.expect(feature).not_to_be_in_viewport()
    refresh = page.get_by_role("button", name="refresh", exact=True)
    refresh.click()
    sync_api.expect(refresh).to_be_enabled()
    sync_api.expect(feature).not_to_be_in_viewport()
    held: list[Route] = []

    def hold(route: Route) -> None:
        held.append(route)

    page.route("**/api/git/compare?*", hold)
    page.get_by_role("button", name="swap base and head").click()
    for _ in range(100):
        if held:
            break
        page.wait_for_timeout(50)
    assert held
    graph.evaluate("g => { g.scrollTop = 5; }")
    page.wait_for_timeout(200)
    held[0].continue_()
    sync_api.expect(root.locator(".gc-end")).to_have_text("head")
    assert graph.evaluate("g => g.scrollTop") == 5
    sync_api.expect(root).not_to_be_in_viewport()
    assert not errors


def test_shift_click_during_a_refresh_compares_with_the_rows_own_commit(
    open_page: Callable[[int], tuple[Page, list[str]]], dirty_git_port: int
) -> None:
    """A Shift+click while a refresh read the graph raised a page error and opened nothing.

    The refresh had cleared the commits while their old rows stayed clickable.
    """
    from playwright import sync_api

    page, errors = open_page(dirty_git_port)
    page.goto(f"http://127.0.0.1:{dirty_git_port}/#/git/worktree")
    root = page.locator(".gc-row", has_text="root commit")
    sync_api.expect(root).to_be_visible()
    held: list[Route] = []

    def hold(route: Route) -> None:
        held.append(route)

    page.route("**/api/git/graph?*", hold)
    page.get_by_role("button", name="refresh", exact=True).click()
    for _ in range(100):
        if held:
            break
        page.wait_for_timeout(50)
    assert held
    root.click(modifiers=["Shift"])
    sync_api.expect(page.locator(".gcmp-result")).to_contain_text(
        "3 commits and uncommitted changes"
    )
    for route in held:
        route.continue_()
    page.unroute("**/api/git/graph?*")
    sync_api.expect(root.locator(".gc-end")).to_have_text("base")
    assert not errors


def test_shift_click_compares_with_an_opened_commit_outside_the_graph(
    open_page: Callable[[int], tuple[Page, list[str]]], git_port: int, tmp_path: pathlib.Path
) -> None:
    """A commit opened by its link outside the loaded rows could not anchor a Shift+click.

    The row opened in its place. git's commit counts now say which end is the ancestor, and
    of two unrelated commits the older by author date is still the base.
    """
    from playwright import sync_api

    root = _git(tmp_path, "rev-list", "--max-parents=0", "HEAD")
    chained = _git(tmp_path, "rev-parse", "refs/agent6/run-2/head")
    tree = _git(tmp_path, "rev-parse", "HEAD^{tree}")
    newer = _git(tmp_path, "commit-tree", tree, "-p", root, "-m", "newer side commit")
    _git(tmp_path, "update-ref", "refs/agent6/run-3/head", newer)
    feature = _git(tmp_path, "rev-parse", "feature")
    page, errors = open_page(git_port)
    result = page.locator(".gcmp-result")
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/{chained}")
    sync_api.expect(page.locator(".gd-subject")).to_contain_text("chain-only commit")
    page.locator(".gc-row", has_text="root commit").click(modifiers=["Shift"])
    sync_api.expect(result).to_contain_text("2 commits")
    assert page.url.endswith(f"#/git/compare/{root}..{chained}")
    head = page.locator(".gc-row", has_text="chain-only commit").locator(".gc-end")
    sync_api.expect(head).to_have_text("head")
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/{newer}")
    sync_api.expect(page.locator(".gd-subject")).to_contain_text("newer side commit")
    page.locator(".gc-row", has_text="feature: rename").click(modifiers=["Shift"])
    sync_api.expect(result).to_contain_text("1 ahead, 1 behind")
    assert page.url.endswith(f"#/git/compare/{feature}..{newer}")
    assert not errors


def test_compare_keeps_its_head_in_the_graph_after_the_ref_filter_drops_it(
    open_page: Callable[[int], tuple[Page, list[str]]], git_port: int, tmp_path: pathlib.Path
) -> None:
    """Unchecking the only ref that reached a loaded compare head dropped the head's row.

    The highlight then counted the base's history in its place.
    """
    from playwright import sync_api

    tree = _git(tmp_path, "rev-parse", "main^{tree}")
    side = _git(tmp_path, "commit-tree", tree, "-p", "main", "-m", "side commit")
    _git(tmp_path, "update-ref", "refs/heads/side", side)
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    head = page.locator(".gc-row", has_text="side commit")
    page.locator(".gc-row", has_text="merge feature").click()
    head.click(modifiers=["Shift"])
    sync_api.expect(page.locator(".gcmp-result")).to_contain_text("1 commit")
    sync_api.expect(head.locator(".gc-end")).to_have_text("head")
    page.get_by_role("button", name="Refs", exact=True).click()
    page.locator(".gfilter-item", has_text="side").locator("input").uncheck()
    page.keyboard.press("Escape")
    sync_api.expect(page.locator(".git-bar .git-counts").first).to_contain_text("5 of 8 refs")
    sync_api.expect(head.locator(".gc-end")).to_have_text("head")
    sync_api.expect(page.locator(".gc-row.compared")).to_have_count(1)
    assert not errors


def test_an_empty_tree_compare_walks_the_graph_from_its_head(
    open_page: Callable[[int], tuple[Page, list[str]]], git_port: int, tmp_path: pathlib.Path
) -> None:
    """A compare from the empty tree has no commit range, and the graph lost its head's row."""
    from playwright import sync_api

    empty = _git(tmp_path, "hash-object", "-t", "tree", "/dev/null")
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/compare/{empty}..refs%2Fagent6%2Frun-2%2Fhead")
    sync_api.expect(page.locator(".gcmp-sum")).to_contain_text("chain-only commit")
    head = page.locator(".gc-row", has_text="chain-only commit")
    sync_api.expect(head.locator(".gc-end")).to_have_text("head")
    assert not errors


def test_reopening_a_review_comparison_keeps_the_tree_identities(
    open_page: Callable[[int], tuple[Page, list[str]]], evidence: tuple[int, dict[str, Any]]
) -> None:
    """A recorded tree has no commit range, including after closing and reopening Compare."""
    from playwright import sync_api

    port, revs = evidence
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/git/compare/{revs['base']}..{revs['head']}?panel=panel")
    summary = page.locator(".gcmp-sum")
    sync_api.expect(summary).to_contain_text("reviewed head")
    page.get_by_role("button", name="Close Compare").click()
    page.get_by_role("button", name="Compare", exact=True).click()
    sync_api.expect(summary).to_contain_text("reviewed head")
    sync_api.expect(summary).not_to_contain_text("commit")
    sync_api.expect(page.locator(".gc-row.compared, .gc-end")).to_have_count(0)
    assert not errors


@pytest.mark.parametrize("end", ["Close Compare", "a commit's row"])
def test_a_comparison_that_ended_opens_again_without_its_links_file(
    open_page: Callable[[int], tuple[Page, list[str]]], git_port: int, end: str
) -> None:
    """Compare opened the diff of the file that the page's first link had named."""
    from playwright import sync_api

    page, errors = open_page(git_port)
    git = f"http://127.0.0.1:{git_port}/#/git"
    compared = git + "/compare/v1..v2"
    diff = page.locator(".git-diff-head .gf-path")
    page.goto(compared + "?path=d.txt")
    sync_api.expect(diff).to_have_text("d.txt")
    page.get_by_role("button", name="Files", exact=True).click()
    sync_api.expect(page).to_have_url(compared)
    if end == "Close Compare":
        page.get_by_role("button", name=end).click()
        sync_api.expect(page).to_have_url(git)
    else:
        page.locator(".gc-row").first.click()
        sync_api.expect(page).to_have_url(re.compile(r"#/git/commit/\w{40}$"))
    page.get_by_role("button", name="Compare", exact=True).click()
    sync_api.expect(page.locator(".gcmp .gf")).to_have_count(5)
    sync_api.expect(page).to_have_url(compared)
    sync_api.expect(diff).to_have_count(0)
    for name, revision in (("Base", "v1"), ("Head", "v2")):
        sync_api.expect(page.get_by_label(name, exact=True)).to_have_value(revision)
    for _ in range(3):
        page.go_back()
    sync_api.expect(page).to_have_url(compared + "?path=d.txt")
    sync_api.expect(diff).to_have_text("d.txt")
    page.reload()
    sync_api.expect(diff).to_have_text("d.txt")
    page.go_forward()
    sync_api.expect(page).to_have_url(compared)
    sync_api.expect(diff).to_have_count(0)
    page.go_back()
    sync_api.expect(diff).to_have_text("d.txt")
    assert not errors


def test_a_closed_review_comparison_opens_again_with_its_panel_alone(
    open_page: Callable[[int], tuple[Page, list[str]]], evidence: tuple[int, dict[str, Any]]
) -> None:
    """Without the panel, Compare would show the commits; with the whole link, one file's diff."""
    from playwright import sync_api

    port, revs = evidence
    page, errors = open_page(port)
    git = f"http://127.0.0.1:{port}/#/git"
    review = f"{git}/compare/{revs['base']}..{revs['head']}?panel=panel"
    page.goto(review + "&finding=head&path=new.txt&side=head")
    sync_api.expect(page.locator('.git-diff [data-finding="head"]')).to_be_visible()
    page.get_by_role("button", name="Files", exact=True).click()
    sync_api.expect(page).to_have_url(review)
    page.get_by_role("button", name="Close Compare").click()
    sync_api.expect(page).to_have_url(git)
    page.get_by_role("button", name="Compare", exact=True).click()
    sync_api.expect(page.locator(".gcmp-sum")).to_contain_text("reviewed head")
    sync_api.expect(page.locator(".gcmp .gf")).to_have_count(3)
    sync_api.expect(page).to_have_url(review)
    sync_api.expect(page.locator(".git-diff-head")).to_have_count(0)
    assert not errors


def test_a_recorded_reviews_files_keep_its_panel(
    open_page: Callable[[int], tuple[Page, list[str]]], evidence: tuple[int, dict[str, Any]]
) -> None:
    """Without the panel, a reload of a file's address compares the commits, not the review."""
    from playwright import sync_api

    port, revs = evidence
    page, errors = open_page(port)
    review = f"http://127.0.0.1:{port}/#/git/compare/{revs['base']}..{revs['head']}?panel=panel"
    page.goto(review + "&finding=rename&path=old.txt&side=base")
    linked = review + "&finding=rename&path=new.txt&side=base"
    sync_api.expect(page).to_have_url(linked)
    page.get_by_role("button", name="Previous file").click()
    sync_api.expect(page).to_have_url(review + "&path=gone.txt")
    page.reload()
    sync_api.expect(page.locator(".git-diff-head .gf-path")).to_have_text("gone.txt")
    page.get_by_role("button", name="Next file").click()
    page.get_by_role("button", name="Files", exact=True).click()
    sync_api.expect(page).to_have_url(review)
    sync_api.expect(page.locator(".gcmp-sum")).to_contain_text("reviewed head")
    assert not errors


def test_back_into_a_comparison_keeps_the_picked_names(
    open_page: Callable[[int], tuple[Page, list[str]]], git_port: int
) -> None:
    """Back read the address alone: a picked `main` came back as `refs/heads/main`."""
    from playwright import sync_api

    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.get_by_role("button", name="Compare", exact=True).click()
    base, head = (page.get_by_label(end, exact=True) for end in ("Base", "Head"))
    for field, name in ((base, "feature"), (head, "main")):
        field.click()
        page.locator(".gpick-list [role=option]").filter(has_text=re.compile(f"^{name}")).click()
    compared = (
        f"http://127.0.0.1:{git_port}/#/git/compare/refs%2Fheads%2Ffeature..refs%2Fheads%2Fmain"
    )
    sync_api.expect(page).to_have_url(compared)
    page.locator(".gcmp .gf-open").first.click()
    sync_api.expect(page).to_have_url(re.compile(re.escape(compared) + r"\?path="))
    page.go_back()
    sync_api.expect(page.locator(".gcmp-sum")).to_be_visible()
    sync_api.expect(page).to_have_url(compared)
    sync_api.expect(base).to_have_value("feature")
    sync_api.expect(head).to_have_value("main")
    page.get_by_role("button", name="swap base and head").click()
    sync_api.expect(page).not_to_have_url(compared)
    page.go_back()
    sync_api.expect(page).to_have_url(compared)
    sync_api.expect(base).to_have_value("feature")
    sync_api.expect(head).to_have_value("main")
    assert not errors


def test_a_comparison_takes_no_file_from_a_commits_link(
    open_page: Callable[[int], tuple[Page, list[str]]], git_port: int
) -> None:
    """Compare read the page's query, and looked for the file that a commit's link had named."""
    from playwright import sync_api

    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/compare/v1..v2")
    sync_api.expect(page.locator(".gcmp-sum")).to_be_visible()
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/feature?path=b.txt&line=3")
    page.get_by_role("button", name="Files", exact=True).click()
    page.get_by_role("button", name="Compare", exact=True).click()
    sync_api.expect(page.locator(".gcmp-sum")).to_be_visible()
    sync_api.expect(page).to_have_url(f"http://127.0.0.1:{git_port}/#/git/compare/v1..v2")
    sync_api.expect(page.locator(".git-diff-head")).to_have_count(0)
    assert not errors


def test_a_comparison_that_answers_after_the_page_was_left_sets_no_address(
    open_page: Callable[[int], tuple[Page, list[str]]], git_port: int
) -> None:
    """The next page is still loading, so the comparison's own is on screen as its answer comes."""
    from playwright import sync_api

    page, errors = open_page(git_port)
    held: list[Route] = []
    page.route("**/api/git/compare?*", held.append)
    page.goto(f"http://127.0.0.1:{git_port}/#/git/compare/v1..v2?path=b.txt")
    while not held:
        page.wait_for_timeout(50)
    page.route("**/api/git/refs", held.append)
    files = f"http://127.0.0.1:{git_port}/#/files"
    page.goto(files)
    while len(held) < 2:
        page.wait_for_timeout(50)
    with page.expect_response("**/api/git/compare?*"):
        held[0].continue_()
    page.wait_for_timeout(200)
    sync_api.expect(page).to_have_url(files)
    held[1].continue_()
    sync_api.expect(page.locator(".files-tree .gf").first).to_be_visible()
    assert not errors


def test_graph_returns_focus_when_the_first_graph_page_arrives_after_it(
    open_page: Callable[[int], tuple[Page, list[str]]], git_port: int
) -> None:
    """A phone's Graph, pressed while the first graph page loads, left the focus on no row."""
    from playwright import sync_api

    page, errors = open_page(git_port)
    held: list[Route] = []

    def hold(route: Route) -> None:
        held.append(route)

    page.route("**/api/git/graph?*", hold)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{git_port}/#/git")
    page.get_by_role("button", name="Compare", exact=True).press("Enter")
    page.get_by_role("button", name="Graph", exact=True).press("Enter")
    while not held:
        page.wait_for_timeout(50)
    assert len(held) == 1
    held[0].continue_()
    sync_api.expect(page.locator('.gc-row[tabindex="0"]')).to_be_focused()
    assert not errors
