from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pytest

from agent6.ui.web import git_model
from tests.web import test_review_evidence, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Page, Route

pytestmark = pytest.mark.browser
evidence = test_review_evidence.evidence
browser = test_web_browser.browser
open_page = test_web_browser.open_page


def test_review_diff_controls_preserve_recorded_trees(
    open_page: Callable[[int], tuple[Page, list[str]]],
    evidence: tuple[int, dict[str, Any]],
    tmp_path: pathlib.Path,
) -> None:
    """Review controls keep recorded bytes and refuse commit-only blame for tree identities."""
    from playwright.sync_api import expect

    port, revs = evidence
    (tmp_path / "new.txt").write_text("later checkout bytes\n")
    page, errors = open_page(port)
    blame_requests: list[str] = []
    page.on(
        "request", lambda r: blame_requests.append(r.url) if "/api/git/blame" in r.url else None
    )
    page.goto(
        f"http://127.0.0.1:{port}/#/git/compare/{revs['base']}..{revs['head']}"
        "?panel=panel&path=new.txt&finding=head"
    )
    assert page.locator(".diff-blame").text_content() == "Blame"
    page.locator(".diff-blame").click()
    expect(page.locator(".blame-note")).to_contain_text("recorded tree comparisons")
    expect(page.locator(".blame-cell")).to_have_count(0)
    expect(page.locator(".diff-context")).to_be_disabled()
    expect(page.locator(".diff-context")).to_have_attribute(
        "title", "Full context is unavailable for recorded review comparisons"
    )
    page.get_by_role("link", name="Open in Files", exact=True).click()
    assert "panel=panel" in page.url and "side=head" in page.url
    expect(page.locator(".files-text")).to_contain_text("added")
    expect(page.locator(".files-text")).not_to_contain_text("later checkout bytes")
    assert blame_requests == []
    assert errors == [], errors


def test_pre_existing_badge_opens_base_lines_and_blame_without_changing_severity(
    open_page: Callable[[int], tuple[Page, list[str]]],
    evidence: tuple[int, dict[str, Any]],
) -> None:
    from playwright.sync_api import expect

    port, revs = evidence
    page, errors = open_page(port)
    url = f"http://127.0.0.1:{port}/#/session/review-run"
    page.goto(url)
    older = page.locator('.card-findings .finding[data-finding="rename"]')
    changed = page.locator('.card-findings .finding[data-finding="head"]')
    expect(older).to_contain_text("block · open")
    expect(changed).to_contain_text("block · open")
    assert changed.locator(".finding-origin").count() == 0
    badge = older.get_by_role("link", name="Pre-existing line", exact=True)
    expect(badge).to_be_visible()
    expect(badge).to_have_attribute(
        "title", "The cited lines exist at the base. This does not date the defect."
    )
    badge.click()
    expect(page.locator('.files-text [data-line="2"].finding-selected')).to_contain_text("second")
    page.reload()
    expect(page.locator('.files-text [data-line="2"].finding-selected')).to_contain_text("second")
    page.goto(url)
    older.get_by_role("link", name="Blame " + revs["base"][:7], exact=True).click()
    expect(page).to_have_url(f"http://127.0.0.1:{port}/#/git/commit/{revs['base']}")
    expect(page.locator(".git-app")).to_contain_text("base")
    page.goto(url)
    expect(older).to_contain_text("block · open")
    expect(changed).to_contain_text("block · open")
    assert not errors


def test_back_from_blame_while_the_graph_loads_keeps_the_session_address(
    open_page: Callable[[int], tuple[Page, list[str]]], evidence: tuple[int, dict[str, Any]]
) -> None:
    """A graph that finished loading after Back opened its commit and put that address back."""
    from playwright.sync_api import expect

    port, revs = evidence
    page, errors = open_page(port)
    url = f"http://127.0.0.1:{port}/#/session/review-run"
    page.goto(url)
    older = page.locator('.card-findings [data-finding="rename"]')
    graph: list[Route] = []

    def hold_graph(route: Route) -> None:
        graph.append(route)

    page.route("**/api/git/graph?*", hold_graph)
    with page.expect_request("**/api/git/graph?*"):
        older.get_by_role("link", name="Blame " + revs["base"][:7], exact=True).click()
    # The session's answer waits until the graph's has painted, so the Git page is still shown.
    session: list[Route] = []

    def hold_session(route: Route) -> None:
        session.append(route)

    page.route("**/api/session/review-run", hold_session)
    with page.expect_request("**/api/session/review-run"):
        page.go_back()
    expect(page.locator(".git-app")).to_have_attribute("aria-busy", "true")
    graph[0].continue_()
    expect(page.locator(".git-graph")).to_have_attribute("aria-busy", "false")
    session[0].continue_()
    expect(older).to_be_visible()
    assert page.url == url
    assert not errors


@pytest.mark.parametrize("mode", ["inline", "split", "old", "new", "narrow", "truncated"])
def test_reviewed_diff_deep_link_reload_and_exact_file(
    open_page: Callable[[int], tuple[Page, list[str]]],
    evidence: tuple[int, dict[str, Any]],
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from playwright.sync_api import expect

    port, revs = evidence
    page, errors = open_page(port)
    diff_mode = "split" if mode in {"narrow", "truncated"} else mode
    page.add_init_script(f"localStorage.setItem('a6-diff-mode', '{diff_mode}')")
    if mode == "narrow":
        page.set_viewport_size({"width": 390, "height": 844})
    if mode == "truncated":
        monkeypatch.setattr(git_model, "DIFF_MAX_BYTES", 30)
    finding, path, side = (
        ("head", "new.txt", "head") if mode == "new" else ("rename", "old.txt", "base")
    )
    url = (
        f"http://127.0.0.1:{port}/#/git/compare/{revs['base']}..{revs['head']}"
        f"?panel=panel&finding={finding}&path={path}&side={side}"
    )
    page.goto(url)
    card = page.locator(f'.git-diff .finding[data-finding="{finding}"]')
    expect(card).to_be_visible()
    expect(card).to_contain_text("<img src=x onerror=alert(1)>")
    assert card.locator("img,script").count() == 0
    assert card.evaluate("e => !!e.closest('[data-old],[data-new],[data-line]')") == (
        mode != "truncated"
    )
    if mode == "narrow":
        expect(page.locator(".git-diff")).to_contain_text("showing inline")
    if mode == "truncated":
        expect(card).to_contain_text("outside the displayed lines")
        page.get_by_role("button", name="Show the whole patch").click()
        expect(page.locator('.git-diff [data-old="2"] .finding')).to_be_visible()
    page.reload()
    expect(card).to_be_visible()
    card.get_by_role("link", name="Reviewed file", exact=True).click()
    expect(page.locator(".files-text")).to_contain_text("second")
    assert "side=" + side in page.url
    page.reload()
    expect(page.locator(".files-text")).to_contain_text("second")
    assert not errors


@pytest.mark.parametrize(
    ("finding", "path", "side", "text", "anchored"),
    [
        ("delete", "gone.txt", "base", "deleted", True),
        ("file", "context.txt", "head", "unchanged context", False),
    ],
)
def test_deletion_and_file_level_findings_keep_their_reviewed_context(
    open_page: Callable[[int], tuple[Page, list[str]]],
    evidence: tuple[int, dict[str, Any]],
    finding: str,
    path: str,
    side: str,
    text: str,
    anchored: bool,
) -> None:
    from playwright.sync_api import expect

    port, revs = evidence
    page, errors = open_page(port)
    page.goto(
        f"http://127.0.0.1:{port}/#/git/compare/{revs['base']}..{revs['head']}"
        f"?panel=panel&finding={finding}&path={path}&side={side}"
    )
    card = page.locator(f'.git-diff .finding[data-finding="{finding}"]')
    expect(card).to_be_visible()
    assert card.evaluate("e => !!e.closest('[data-old],[data-new],[data-line]')") == anchored
    card.get_by_role("link", name="Reviewed file", exact=True).click()
    expect(page.locator(".files-text")).to_contain_text(text)
    assert not errors


def test_findings_card_resolves_with_literal_reason_and_reopens(
    open_page: Callable[[int], tuple[Page, list[str]]],
    evidence: tuple[int, dict[str, Any]],
) -> None:
    from playwright.sync_api import expect

    port, _ = evidence
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/review-run")
    card = page.locator('.card-findings .finding[data-finding="rename"]')
    expect(card).to_be_visible()
    card.get_by_role("button", name="Resolve…", exact=True).click()
    card.get_by_label("Reason").fill("<b>operator conclusion</b>")
    card.get_by_role("button", name="Submit resolution").click()
    page.locator(".card-findings").get_by_label("Finding status").select_option("all")
    card.get_by_role("button", name="Reopen…", exact=True).click()
    card.get_by_label("Reason").fill("Still reproducible")
    card.get_by_role("button", name="Submit reopen").click()
    expect(card.locator(".finding-title")).to_contain_text("block · open")
    page.reload()
    expect(card.locator(".finding-history")).to_contain_text(
        ["Resolved · Fixed: <b>operator conclusion</b>", "Reopened: Still reproducible"]
    )
    assert card.locator("b").count() == 0
    assert not errors


def test_rule_link_opens_the_recorded_base_blob(
    open_page: Callable[[int], tuple[Page, list[str]]],
    evidence: tuple[int, dict[str, Any]],
) -> None:
    from playwright.sync_api import expect

    port, _ = evidence
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/review-run")
    rules = page.locator(".card-findings .review-rules")
    expect(rules).to_contain_text("Rules complete")
    expect(rules).to_contain_text("35 bytes")
    rules.get_by_role("link", name="AGENTS.md", exact=True).click()
    expect(page.locator(".files-text")).to_contain_text("Keep the base rule. <b>literal</b>")
    assert "side=base" in page.url
    page.reload()
    expect(page.locator(".files-text")).to_contain_text("Keep the base rule.")
    assert not errors


def test_a_reviewed_comparisons_rules_read_as_a_note_above_its_files(
    open_page: Callable[[int], tuple[Page, list[str]]],
    evidence: tuple[int, dict[str, Any]],
) -> None:
    """The rules block was 14px body text butting against the file list under it."""
    from playwright.sync_api import expect

    port, revs = evidence
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/git/compare/{revs['base']}..{revs['head']}?panel=panel")
    rules = page.locator(".gcmp .review-rules")
    expect(rules).to_contain_text("Rules complete")
    assert rules.evaluate("e => getComputedStyle(e).fontSize") == "12px"
    box, files = rules.bounding_box(), page.locator(".gcmp .gfiles").bounding_box()
    assert box and files and files["y"] - (box["y"] + box["height"]) >= 8, (box, files)
    assert not errors


def test_a_cut_reviews_note_leaves_out_the_file_a_link_adds(
    open_page: Callable[[int], tuple[Page, list[str]]],
    evidence: tuple[int, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A finding's file outside the list gets a row, which is none of the first files."""
    from playwright.sync_api import expect

    monkeypatch.setattr(git_model, "FILES_MAX", 2)
    port, revs = evidence
    page, errors = open_page(port)
    page.goto(
        f"http://127.0.0.1:{port}/#/git/compare/{revs['base']}..{revs['head']}"
        "?panel=panel&path=context.txt"
    )
    page.locator(".git-diff-head").get_by_role("button", name="Files", exact=True).click()
    expect(page.locator(".gcmp .gf")).to_have_count(3)
    expect(page.locator(".gcmp .gf-count")).to_have_text("3 files changed")
    note = page.locator(".gcmp .gf-note")
    expect(note).to_have_text("the list is cut: the first 2 files are shown")
    assert not errors


def test_the_file_that_a_reviews_link_adds_shows_its_path_alone(
    open_page: Callable[[int], tuple[Page, list[str]]], evidence: tuple[int, dict[str, Any]]
) -> None:
    """The row and the diff's head read `M` and `+0 -0`, for a file that did not change."""
    from playwright.sync_api import expect

    port, revs = evidence
    page, errors = open_page(port)
    page.goto(
        f"http://127.0.0.1:{port}/#/git/compare/{revs['base']}..{revs['head']}"
        "?panel=panel&finding=file&path=context.txt&side=head"
    )
    head = page.locator(".git-diff-head")
    expect(page.locator('.git-diff [data-finding="file"]')).to_be_visible()
    expect(page.locator(".git-diff-body > .err")).to_have_count(0)
    expect(head.locator(".gf-path")).to_have_text("context.txt")
    expect(head.locator(".gf-st, .gf-counts > *")).to_have_count(0)
    head.get_by_role("button", name="Files", exact=True).click()
    row = page.locator(".gcmp .gf[data-path='context.txt']")
    expect(row.locator(".gf-st")).to_be_empty()
    expect(row.locator(".gf-counts")).to_be_empty()
    expect(row.locator(".gf-open")).to_have_accessible_name("context.txt")
    assert not errors


def test_a_rule_separates_findings_without_framing_each_one(
    open_page: Callable[[int], tuple[Page, list[str]]], evidence: tuple[int, dict[str, Any]]
) -> None:
    """Every finding had the same warning stripe regardless of its severity."""
    from playwright.sync_api import expect

    port, _ = evidence
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/review-run")
    findings = page.locator(".card-findings .finding")
    expect(findings.nth(1)).to_be_visible()
    edges = findings.evaluate_all(
        "es => es.map(e => { const s = getComputedStyle(e); return [s.borderLeftWidth, "
        "s.borderTopWidth, s.borderRadius]; })"
    )
    assert edges[0] == ["0px", "0px", "0px"]
    assert all(edge == ["0px", "1px", "0px"] for edge in edges[1:])
    assert not errors


def test_a_finding_on_a_line_of_code_keeps_its_own_surface(
    open_page: Callable[[int], tuple[Page, list[str]]], evidence: tuple[int, dict[str, Any]]
) -> None:
    """A finding inside a diff lost its box with the list's and read as a line of the diff."""
    from playwright.sync_api import expect

    port, revs = evidence
    page, errors = open_page(port)
    page.goto(
        f"http://127.0.0.1:{port}/#/git/compare/{revs['base']}..{revs['head']}"
        "?panel=panel&finding=head&path=new.txt&side=head"
    )
    card = page.locator('.git-diff .finding[data-finding="head"]')
    expect(card).to_be_visible()
    look = card.evaluate(
        "e => { const s = getComputedStyle(e); return [s.borderTopWidth, s.borderLeftWidth,"
        " s.borderLeftColor === s.borderTopColor, s.paddingLeft !== '0px',"
        " s.backgroundColor !== 'rgba(0, 0, 0, 0)']; }"
    )
    assert look == ["1px", "1px", True, True, True]
    assert not errors
