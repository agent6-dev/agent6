# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Click to copy in the web UI: each kind copies its whole value and keeps the click it had.

Marked `browser`: Playwright's Chromium runs them, and they skip where it is not installed.
"""

from __future__ import annotations

import json
import pathlib
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pytest

from agent6 import child_records, paths
from agent6.sessions import child_dispatch, event_log, journal_gates, layout
from tests.web import (
    session_logs,
    test_children_browser,
    test_review_evidence,
    test_web_browser,
)

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.browser
browser = test_web_browser.browser
open_page = test_web_browser.open_page
evidence = test_review_evidence.evidence
family = test_children_browser.family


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
# A select's text is its options, which load after the page shows: its tag names it.
_TAB_STOPS = """() => [...document.querySelectorAll(
    'a[href], button, input, select, textarea, summary, [tabindex]')]
  .filter(e => e.tabIndex >= 0 && !e.disabled && e.checkVisibility())
  .map(e => e.getAttribute('aria-label')
    || (!e.matches('select') && e.textContent.trim()) || e.tagName)"""


def _tab_stops(page: Page, url: str, ready: str) -> list[str]:
    from playwright.sync_api import expect

    page.goto(url)
    expect(page.locator(ready).first).to_be_visible()
    return page.evaluate(_TAB_STOPS)


@pytest.mark.parametrize(
    ("route", "ready", "added"),
    [
        ("session/review-run", ".card-findings .finding", ["review-run"]),
        (
            "git/commit/{head}",
            ".gd-sha",
            ["Copy commit hash", "{head}", "Copy path"],
        ),
        ("files/{head}/new.txt", ".src .sl", ["Copy file contents"]),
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
    card.get_by_role("button", name="Resolve…", exact=True).click()
    expect(card.get_by_label("Disposition")).to_be_visible()


def test_a_graph_row_copies_its_hash_from_one_button_and_its_commit_copies_the_ref(
    copy_page: Page, evidence: tuple[int, dict[str, Any]]
) -> None:
    """A row with a ref showed two identical icons, the hash's before the ref's.

    The opened commit's ref badge copies the ref's full name.
    """
    from playwright.sync_api import expect

    page = copy_page
    port, revs = evidence
    page.goto(f"http://127.0.0.1:{port}/#/git")
    entry = page.locator(".gc-entry").filter(has=page.locator(f'[data-sha="{revs["head"]}"]'))
    name = entry.locator(".gc-subj .gref").first.text_content() or ""
    assert name
    expect(entry.locator(".copy-button")).to_have_count(1)
    entry.get_by_role("button", name="Copy commit hash", exact=True).click()
    assert clipboard(page) == revs["head"]
    expect(page).to_have_url(f"http://127.0.0.1:{port}/#/git")
    entry.locator(".gc-row").click()
    expect(page.locator(".gd-sha")).to_have_text(revs["head"])
    page.locator(".gd-subject .gref").get_by_role("button", name=name, exact=True).click()
    assert clipboard(page) == "refs/heads/" + name


_WIDE_ROWS = """([list, row]) => {
  const lists = [...document.querySelectorAll(list)].filter(l => l.checkVisibility());
  return {
    copies: lists.reduce((n, l) => n + l.querySelectorAll('.copy-button').length, 0),
    wide: lists.flatMap(l => [l, ...l.querySelectorAll(row)])
      .filter(e => e.scrollWidth > e.clientWidth)
      .map(e => e.className + ' ' + e.scrollWidth + '>' + e.clientWidth),
  };
}"""


@pytest.mark.parametrize(
    ("route", "row"),
    [("", ".list .item a.title"), ("git", ".gc-row"), ("git/commit/{head}", ".gf-open")],
)
def test_a_lists_keys_move_between_rows_from_a_rows_copy_button(
    copy_page: Page,
    evidence: tuple[int, dict[str, Any]],
    tmp_path: pathlib.Path,
    route: str,
    row: str,
) -> None:
    """Shift+Tab into a list reached its row's copy button, where the arrow keys did nothing."""
    from playwright.sync_api import expect

    page = copy_page
    port, revs = evidence
    session_logs.write_run(tmp_path, "second", [])
    page.goto(f"http://127.0.0.1:{port}/#/" + route.format(**revs))
    rows = page.locator(row)
    expect(rows.nth(1)).to_be_visible()
    rows.first.focus()
    page.keyboard.press("Tab")
    expect(page.locator(":focus")).to_have_class("copy-button")
    page.keyboard.press("ArrowDown")
    expect(rows.nth(1)).to_be_focused()
    page.keyboard.press("Tab")
    page.keyboard.press("Home")
    expect(rows.first).to_be_focused()


@pytest.mark.parametrize("width", [1280, 390])
def test_graph_and_session_rows_fit_their_lists_with_copy_buttons(
    copy_page: Page, evidence: tuple[int, dict[str, Any]], width: int
) -> None:
    """At 1280 pixels the graph's copy buttons ran past the row's end and the list scrolled."""
    from playwright.sync_api import expect

    page = copy_page
    port, revs = evidence
    page.set_viewport_size({"width": width, "height": 900})
    pages = [("git", ".git-graph", ".gc-entry"), ("", ".list", ".item")]
    if width > 780:  # a phone's commit panel covers the graph
        pages.append((f"git/commit/{revs['head']}", ".git-graph", ".gc-entry"))
    for route, rows, row in pages:
        page.goto(f"http://127.0.0.1:{port}/#/{route}")
        expect(page.locator(f"{rows} {row} .copy-button").first).to_be_visible()
        fit = page.evaluate(_WIDE_ROWS, [rows, row])
        assert fit["copies"] and not fit["wide"], (route, fit)


@pytest.mark.parametrize("width", [1280, 390])
def test_children_rows_fit_their_card_with_copy_buttons(
    open_page: Callable[[int], tuple[Page, list[str]]],
    family: tuple[int, pathlib.Path],
    width: int,
) -> None:
    """A children row's copy buttons stay inside the card at a desktop's and a phone's width."""
    from playwright.sync_api import expect

    port, _ = family
    page, _ = open_page(port)
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(f"http://127.0.0.1:{port}/#/session/{test_children_browser.PARENT}")
    if width == 390:
        page.get_by_role("button", name="Widgets").click()
        page.get_by_role("button", name="Children", exact=True).click()
    page.locator(".drawer .card-children > summary").click()
    expect(page.locator(".child-row .copy-button").first).to_be_visible()
    fit = page.evaluate(_WIDE_ROWS, [".card-children", ".child-row"])
    assert fit["copies"] >= 4 and not fit["wide"], fit


def test_a_file_rows_paths_copy_and_the_row_still_opens_its_diff(
    copy_page: Page, evidence: tuple[int, dict[str, Any]]
) -> None:
    """A renamed file's row copies both paths from its buttons, and so does the diff it opens."""
    from playwright.sync_api import expect

    page = copy_page
    port, revs = evidence
    page.goto(f"http://127.0.0.1:{port}/#/git/commit/{revs['head']}")
    row = page.locator('.gfiles .gf[data-path="new.txt"]')
    for name, path in (("Copy old path", "old.txt"), ("Copy path", "new.txt")):
        row.get_by_role("button", name=name, exact=True).click()
        assert clipboard(page) == path
    expect(page.locator(".git-diff-head")).to_have_count(0)
    row.locator(".gf-open").click()
    head = page.locator(".git-diff-head")
    head.locator('[title="Copy old path"]').click()
    assert clipboard(page) == "old.txt"
    head.locator('[title="Copy path"]').click()
    assert clipboard(page) == "new.txt"


def test_paths_copy_from_the_files_header_a_finding_and_a_tool_call(
    copy_page: Page, evidence: tuple[int, dict[str, Any]], tmp_path: pathlib.Path
) -> None:
    """The Files header, a finding's location and a tool call's path copy their whole value."""
    from playwright.sync_api import expect

    page = copy_page
    port, revs = evidence
    page.goto(f"http://127.0.0.1:{port}/#/files/{revs['head']}/new.txt")
    page.locator(".files-head .copy-text").click()
    assert clipboard(page) == "new.txt"
    page.goto(f"http://127.0.0.1:{port}/#/session/review-run")
    page.locator('.card-findings [data-finding="rename"] [title="Copy path and line"]').click()
    assert clipboard(page) == "old.txt:2"
    path = "src/" + "deep/" * 30 + "name.py"
    rows = [{"type": "tool.call", "name": "read_file", "args_preview": {"path": path}}]
    session_logs.write_run(tmp_path, "reads", rows)
    page.goto(f"http://127.0.0.1:{port}/#/session/reads")
    call = page.locator(".card-tools .call")
    call.get_by_role("button", name="Copy path", exact=True).click()
    assert clipboard(page) == path
    assert not call.evaluate("e => e.open")
    call.locator(".name").click()
    expect(call.locator(".call-full")).to_be_visible()


def test_a_tool_calls_command_line_copies_from_its_row_and_its_opened_view(
    copy_page: Page, evidence: tuple[int, dict[str, Any]], tmp_path: pathlib.Path
) -> None:
    """The row keeps opening the call; its button and the opened call copy the whole line."""
    from playwright.sync_api import expect

    page = copy_page
    port, _ = evidence
    argv = ["git", "diff", "main...topic", "--", "a b.py"]
    rows = [{"type": "tool.call", "name": "run_command", "args_preview": {"argv": argv}}]
    session_logs.write_run(tmp_path, "commands", rows)
    page.goto(f"http://127.0.0.1:{port}/#/session/commands")
    call = page.locator(".card-tools .call")
    call.get_by_role("button", name="Copy command line", exact=True).click()
    assert clipboard(page) == "git diff main...topic -- 'a b.py'"
    assert not call.evaluate("e => e.open")
    call.locator(".name").click()
    page.evaluate("navigator.clipboard.writeText('')")
    call.locator(".call-line .copy-text").click()
    expect(call.locator(".call-full")).to_be_visible()
    assert clipboard(page) == "git diff main...topic -- 'a b.py'"


@pytest.mark.parametrize("control", ["\x1b", "\x03", "\x7f", "\x9b"])
def test_a_command_with_a_control_character_copies_nothing_and_says_why(
    copy_page: Page, evidence: tuple[int, dict[str, Any]], tmp_path: pathlib.Path, control: str
) -> None:
    """A command line that held ESC or ^C, unseen on the page, reached a terminal's paste.

    A line feed and a tab stay copyable, so a multi-line command copies whole.
    """
    from playwright.sync_api import expect

    page = copy_page
    port, _ = evidence
    rows = [
        {"type": "tool.call", "name": "run_command", "args_preview": {"argv": argv}}
        for argv in (["echo", f"{control}[201~ls"], ["sh", "-c", "ls\n\tpwd"])
    ]
    session_logs.write_run(tmp_path, "commands", rows)
    page.goto(f"http://127.0.0.1:{port}/#/session/commands")
    calls = page.locator(".card-tools .call")
    held, multi_line = calls.nth(0), calls.nth(1)
    page.evaluate("navigator.clipboard.writeText('before')")
    held.get_by_role("button", name="Copy command line", exact=True).click()
    refusal = "Could not copy: the text holds a control character"
    expect(page.locator(".toast.bad")).to_have_text(refusal)
    assert clipboard(page) == "before"
    multi_line.get_by_role("button", name="Copy command line", exact=True).click()
    expect(page.locator(".toast:not(.bad)")).to_have_text("Copied")
    assert clipboard(page) == "sh -c 'ls\n\tpwd'"


def test_a_new_copied_replaces_the_one_before_it(
    copy_page: Page, evidence: tuple[int, dict[str, Any]], tmp_path: pathlib.Path
) -> None:
    """Three copies stacked three Copied toasts, which covered a finding's buttons on a phone.

    A failure stays on screen beside the newest Copied.
    """
    from playwright.sync_api import expect

    page = copy_page
    port, _ = evidence
    rows = [
        {"type": "tool.call", "name": "run_command", "args_preview": {"argv": argv}}
        for argv in (["echo", "\x1b[31m"], ["ls"])
    ]
    session_logs.write_run(tmp_path, "commands", rows)
    page.goto(f"http://127.0.0.1:{port}/#/session/commands")
    calls = page.locator(".card-tools .call")
    held, plain = (
        calls.nth(i).get_by_role("button", name="Copy command line", exact=True) for i in range(2)
    )
    toasts = page.locator("#toasts > .toast")
    for _ in range(3):
        plain.click()
    expect(toasts).to_have_text(["Copied"])
    held.click()
    plain.click()
    expect(toasts).to_have_text(["Copied", "Could not copy: the text holds a control character"])


def test_a_receipts_revert_command_copies_on_a_click(
    copy_page: Page, evidence: tuple[int, dict[str, Any]]
) -> None:
    """Each `git revert` line the payload names copies whole; the receipt's other lines do not."""
    from playwright.sync_api import Route

    page = copy_page
    port, revs = evidence
    command = f"git revert -m 1 {revs['head']}"

    def planned(route: Route) -> None:
        receipt = route.fetch().json()
        receipt["text"] += "\n" + command
        receipt["revert_commands"] = [command]
        route.fulfill(json=receipt)

    page.route("**/review-run/receipt", planned)
    page.goto(f"http://127.0.0.1:{port}/#/session/review-run")
    page.get_by_role("button", name="Receipt", exact=True).click()
    text = page.locator(".receipt-text")
    text.get_by_role("button", name=command, exact=True).click()
    assert clipboard(page) == command
    assert text.locator(".copy-text").count() == 1


def test_a_markdown_code_block_copies_its_code_and_source_copies_the_file(
    copy_page: Page, evidence: tuple[int, dict[str, Any]], tmp_path: pathlib.Path
) -> None:
    """A fence's button copies its code through the parent; the Source view copies the file."""
    from playwright.sync_api import expect

    page = copy_page
    port, _ = evidence
    code = '  print("<one>")\n  print(2)\n'
    source = f"Read this:\n\n```python\n{code}```\n\n<pre><code>raw</code></pre>\n"
    (tmp_path / "guide.md").write_text(source)
    page.goto(f"http://127.0.0.1:{port}/#/files/WORKTREE/guide.md")
    preview = page.frame_locator('iframe[title="Preview of guide.md"]')
    copy = preview.get_by_role("button", name="Copy code block", exact=True)
    expect(copy).to_have_count(1)
    copy.click()
    expect(page.locator(".toast")).to_have_text("Copied")
    assert clipboard(page) == code
    page.get_by_role("button", name="Source", exact=True).click()
    expect(page.locator(".src .sl")).to_have_count(source.count("\n"))
    page.get_by_role("button", name="Copy file contents", exact=True).click()
    assert clipboard(page) == source


def test_a_code_block_with_a_control_character_copies_nothing_and_crlf_copies(
    copy_page: Page, evidence: tuple[int, dict[str, Any]], tmp_path: pathlib.Path
) -> None:
    """The preview's copy reaches the page's one clipboard writer, which refuses ESC.

    A carriage return stays copyable, so a file with CR LF line ends copies whole.
    """
    from playwright.sync_api import expect

    page = copy_page
    port, _ = evidence
    (tmp_path / "guide.md").write_text("```\nprintf '\x1b[201~'\n```\n")
    (tmp_path / "crlf.txt").write_bytes(b"one\r\ntwo\r\n")
    page.goto(f"http://127.0.0.1:{port}/#/files/WORKTREE/guide.md")
    preview = page.frame_locator('iframe[title="Preview of guide.md"]')
    page.evaluate("navigator.clipboard.writeText('before')")
    preview.get_by_role("button", name="Copy code block", exact=True).click()
    refusal = "Could not copy: the text holds a control character"
    expect(page.locator(".toast.bad")).to_have_text(refusal)
    assert clipboard(page) == "before"
    page.goto(f"http://127.0.0.1:{port}/#/files/WORKTREE/crlf.txt")
    page.get_by_role("button", name="Copy file contents", exact=True).click()
    expect(page.locator(".toast:not(.bad)")).to_have_text("Copied")
    assert clipboard(page) == "one\r\ntwo\r\n"


def test_a_preview_copy_without_the_users_click_copies_nothing(
    copy_page: Page, evidence: tuple[int, dict[str, Any]], tmp_path: pathlib.Path
) -> None:
    """The page writes a Markdown frame's `preview-copy` only during the click that sent it.

    Playwright's evaluate counts as a click, so the frame sends after its 5 seconds lapse.
    """
    from playwright.sync_api import expect

    page = copy_page
    port, _ = evidence
    (tmp_path / "guide.md").write_text("```\nls\n```\n")
    page.goto(f"http://127.0.0.1:{port}/#/files/WORKTREE/guide.md")
    iframe = page.locator('iframe[title="Preview of guide.md"]')
    copy = iframe.content_frame.get_by_role("button", name="Copy code block", exact=True)
    expect(copy).to_be_visible()
    page.evaluate("navigator.clipboard.writeText('before')")
    frame = iframe.element_handle().content_frame()
    assert frame
    frame.evaluate(
        "setTimeout(() => parent.postMessage({type: 'preview-copy', text: 'forged'}, '*'), 6000)"
    )
    page.wait_for_timeout(7000)
    assert clipboard(page) == "before"
    expect(page.locator("#toasts > .toast")).to_have_count(0)
    copy.click()
    expect(page.locator(".toast")).to_have_text("Copied")
    assert clipboard(page) == "ls\n"


def test_an_html_previews_copy_message_copies_nothing(
    copy_page: Page, evidence: tuple[int, dict[str, Any]], tmp_path: pathlib.Path
) -> None:
    """Only the Markdown frame may send `preview-copy`; a page's own script, run, may not."""
    from playwright.sync_api import expect

    page = copy_page
    port, _ = evidence
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text('<button>Off</button><script src="send.js"></script>')
    (site / "send.js").write_text(
        "const send = document.querySelector('button'); send.textContent = 'Send';"
        " send.onclick = () => {"
        " parent.postMessage({type: 'preview-copy', text: 'from the page'}, '*');"
        " send.textContent = 'Sent'; };"
    )
    page.goto(f"http://127.0.0.1:{port}/#/files/WORKTREE/site/index.html")
    page.get_by_role("button", name="Preview", exact=True).click()
    page.get_by_role("button", name="Run scripts…", exact=True).click()
    page.get_by_role("alertdialog").get_by_role("button", name="Run scripts", exact=True).click()
    send = page.locator(".files-preview iframe").content_frame.get_by_role("button")
    expect(send).to_have_text("Send")
    page.evaluate("navigator.clipboard.writeText('before')")
    send.click()
    expect(send).to_have_text("Sent")
    page.wait_for_timeout(500)
    assert clipboard(page) == "before"
    expect(page.locator("#toasts > .toast")).to_have_count(0)


def test_a_plan_copies_whole_from_its_card(
    copy_page: Page, evidence: tuple[int, dict[str, Any]], tmp_path: pathlib.Path
) -> None:
    """The plan card copies the whole plan.md and still shows it."""
    from playwright.sync_api import expect

    page = copy_page
    port, _ = evidence
    plan = "# Plan: read CSV\n\n1. Parse the header.\n2. Keep quoted commas.\n"
    session = paths.state_dir(tmp_path) / "sessions" / "plans" / "planned"
    session.mkdir(parents=True)
    start = {"type": "session.start", "mode": "plan", "user_task": "Plan CSV reading"}
    (session / "logs.jsonl").write_text(json.dumps(start) + "\n")
    (session / "manifest.json").write_text(json.dumps({"session_id": "planned", "mode": "plan"}))
    (session / "plan.md").write_text(plan)
    page.goto(f"http://127.0.0.1:{port}/#/session/planned")
    expect(page.locator("pre.plan")).to_have_text(plan)
    page.get_by_role("button", name="Copy plan", exact=True).click()
    assert clipboard(page) == plan


def test_a_childs_prompt_copies_whole_and_its_row_still_toggles(
    copy_page: Page, family: tuple[int, pathlib.Path]
) -> None:
    """The prompt's button copies the whole task; the row's summary still opens and closes it."""
    from playwright.sync_api import expect

    page = copy_page
    port, _ = family
    page.goto(f"http://127.0.0.1:{port}/#/session/{test_children_browser.PARENT}")
    card = page.locator(".drawer .card-children")
    card.locator(":scope > summary").click()
    row = card.locator(".child-row").filter(
        has=page.get_by_role("link", name=test_children_browser.CHILD, include_hidden=True)
    )
    row.locator(":scope > summary").click()
    expect(row).to_have_attribute("open", "")
    row.get_by_role("button", name="Copy prompt", exact=True).click()
    assert clipboard(page) == test_children_browser.PROMPT
    row.locator(":scope > summary").click()
    expect(row).not_to_have_attribute("open", "")


def test_the_receipt_and_a_whole_check_output_copy_and_a_cut_one_has_no_button(
    copy_page: Page, evidence: tuple[int, dict[str, Any]], tmp_path: pathlib.Path
) -> None:
    """The receipt copies whole; an output fold still opens, and only a whole output copies."""
    from playwright.sync_api import Route, expect

    saved = layout.SessionLayout(paths.state_dir(tmp_path), "review-run")
    sink = event_log.EventSink(saved.logs_path)
    for out, cut in (("whole output\n", False), ("cut output\n", True)):
        sink.emit(
            journal_gates.VerifyEnd(
                command=["pytest"],
                exit_code=0,
                stdout_tail=out,
                stderr_tail="",
                stdout_truncated=cut,
                stderr_truncated=False,
                scoped=False,
                selected_paths=[],
                outcome="passed",
                duration_s=0.2,
                timeout_s=60.0,
                baseline=False,
                reason="",
            )
        )
    page = copy_page
    port, _ = evidence
    seen: list[str] = []

    def keep(route: Route) -> None:
        response = route.fetch()
        seen.append(response.json()["text"])
        route.fulfill(response=response)

    page.route("**/review-run/receipt", keep)
    page.goto(f"http://127.0.0.1:{port}/#/session/review-run")
    page.get_by_role("button", name="Receipt", exact=True).click()
    page.get_by_role("button", name="Copy receipt", exact=True).click()
    assert clipboard(page) == seen[-1]
    folds = page.locator(".receipt details")
    expect(folds).to_have_count(2)
    for fold in (folds.nth(0), folds.nth(1)):
        fold.locator("summary").click()
        expect(fold).to_have_attribute("open", "")
    folds.nth(0).get_by_role("button", name="Copy stdout", exact=True).click()
    assert clipboard(page) == "whole output\n"
    expect(folds.nth(1).get_by_role("button", name="Copy stdout")).to_have_count(0)


def test_graph_rows_show_seven_digits_and_copy_the_whole_hash(
    copy_page: Page, evidence: tuple[int, dict[str, Any]]
) -> None:
    """A graph row showed no hash; its seven digits line up, and the row still opens the commit."""
    from playwright.sync_api import expect

    page = copy_page
    port, revs = evidence
    page.goto(f"http://127.0.0.1:{port}/#/git")
    for sha in (revs["head"], revs["base"]):
        row = page.locator(f'.gc-row[data-sha="{sha}"]')
        short = row.get_by_text(sha[:7], exact=True)
        expect(short).to_be_visible()
        row.locator("..").get_by_role("button", name="Copy commit hash", exact=True).click()
        assert clipboard(page) == sha
        short.click()
        expect(page.locator(".gd-sha")).to_have_text(sha)
    ends = page.locator(".gc-entry .gc-sha").evaluate_all(
        "es => es.map(e => Math.round(e.getBoundingClientRect().right))"
    )
    assert len(ends) > 1 and len(set(ends)) == 1, ends


def test_an_opened_child_shows_the_merge_commit_its_row_copies(
    copy_page: Page, family: tuple[int, pathlib.Path], tmp_path: pathlib.Path
) -> None:
    """The row's button copied a merge commit that no view of the child showed."""
    from playwright.sync_api import expect

    page = copy_page
    port, _ = family
    sha = "c0ffee" + "1" * 34
    runs = layout.bucket_dir(paths.state_dir(tmp_path / "repo"), "runs")
    child = child_dispatch.ChildRecord(
        session_id="csv-reader-p2-l1",
        number=1,
        task="Check line endings",
        end=child_records.ChildEnd("stopped", stopped_by="parent", ref="agent6/line-endings"),
        merge=child_records.ChildMerge("merged", sha=sha),
    )
    record = child_dispatch.DispatchRecord(
        identity="csv-reader-p2",
        owner="exec",
        turn=1,
        base="a" * 40,
        source="model",
        state="complete",
        node_id=None,
        children=(child,),
    )
    child_dispatch.write_record(runs / test_children_browser.PARENT, record, now=time.time())
    page.goto(f"http://127.0.0.1:{port}/#/session/{test_children_browser.PARENT}")
    card = page.locator(".drawer .card-children")
    card.locator(":scope > summary").click()
    row = card.locator(".child-row").filter(has_text="Check line endings")
    row.get_by_role("button", name="Copy merge commit hash", exact=True).click()
    assert clipboard(page) == sha
    row.locator(":scope > summary").click()
    page.evaluate("navigator.clipboard.writeText('')")
    row.locator(".child-body").get_by_role("button", name=sha, exact=True).click()
    expect(row).to_have_attribute("open", "")
    assert clipboard(page) == sha


def test_full_commit_hash_wraps_and_copies_at_320_pixels(
    copy_page: Page, evidence: tuple[int, dict[str, Any]]
) -> None:
    """At 320 pixels an ellipsis cut the commit page's full hash; it wraps and copies whole."""
    from playwright.sync_api import expect

    page = copy_page
    port, revs = evidence
    page.set_viewport_size({"width": 320, "height": 844})
    page.goto(f"http://127.0.0.1:{port}/#/git/commit/{revs['head']}")
    sha = page.locator(".gd-sha")
    expect(sha).to_have_text(revs["head"])
    assert sha.evaluate("""e => {
      const range = document.createRange(); range.selectNodeContents(e);
      const lines = [...range.getClientRects()];
      return lines.length > 1 && lines.every(r => r.left >= 0 && r.right <= innerWidth);
    }""")
    sha.click()
    assert clipboard(page) == revs["head"]
    page.get_by_role("button", name=revs["base"][:7], exact=True).click()
    expect(sha).to_have_text(revs["base"])


def test_a_files_line_number_links_to_its_line_and_back_returns(
    copy_page: Page, evidence: tuple[int, dict[str, Any]]
) -> None:
    """A Files line number was a bare gutter; it links to `?line=N`, which then copies."""
    from playwright.sync_api import expect

    page = copy_page
    port, revs = evidence
    url = f"http://127.0.0.1:{port}/#/files/{revs['head']}/new.txt"
    page.goto(url)
    link = page.get_by_role("link", name="Line 2", exact=True)
    expect(link).to_have_attribute("href", url[url.index("#") :] + "?line=2")
    link.click()
    expect(page).to_have_url(url + "?line=2")
    expect(page.locator('.sl[aria-current="location"]')).to_have_attribute("data-line", "2")
    page.get_by_role("button", name="Copy line link", exact=True).click()
    assert clipboard(page) == url + "?line=2"
    page.go_back()
    expect(page).to_have_url(url)
    expect(page.locator('.sl[aria-current="location"]')).to_have_count(0)
