"""The Sessions and Machines lists driven in a browser: rows, their refresh and the composer."""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

import pytest

from agent6 import paths
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from tests import review_helpers
from tests.unit import (
    test_cli_sessions_list,
    test_git_history,
    test_sessions_show_group,
    test_viewmodel_children,
)
from tests.web import test_web_actions, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page

pytestmark = pytest.mark.browser
browser = test_web_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port
group = test_sessions_show_group.group

STOP: dict[str, object] = {
    "type": "session.stop",
    "reason": "finish_session",
    "verification": "passed",
}
# Keyboard focus on a row: its title link, or the row where the row is the control.
FOCUS_ROW = "e => (e.querySelector('a[href]') || e).focus()"


def _run(
    repo: pathlib.Path, sid: str, task: str, *events: dict[str, object], mode: str = "run"
) -> pathlib.Path:
    """Record a session in `mode` that started on `task`, then `events`; return its journal."""
    run = paths.state_dir(repo) / "sessions" / f"{mode}s" / sid
    run.mkdir(parents=True, exist_ok=True)
    log = run / "logs.jsonl"
    start = {"type": "session.start", "mode": mode, "user_task": task}
    log.write_text("".join(json.dumps(e) + "\n" for e in (start, *events)), encoding="utf-8")
    return log


def _manifest(repo: pathlib.Path, sid: str, **fields: object) -> None:
    """Write a run's manifest with `fields`."""
    run = paths.state_dir(repo) / "sessions" / "runs" / sid
    run.mkdir(parents=True, exist_ok=True)
    manifest = {"version": 0, "session_id": sid, "mode": "run", **fields}
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _refresh(page: Page) -> None:
    """Run the hub's list refresh now, as a tab coming back into view does."""
    with page.expect_response(lambda r: r.url.endswith("/api/hub")):
        page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
    page.wait_for_timeout(300)


def test_a_refresh_keeps_the_focus_a_selection_and_a_press_in_the_list(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """The 4 s refresh rebuilt every row: the focus fell to the page, a selection and a click died.

    A row whose data changed is painted afresh and keeps the focus on the same control.
    """
    from playwright.sync_api import expect

    _run(tmp_path, "alpha-AAAAAA", "Alpha task", STOP)
    beta = _run(tmp_path, "beta-BBBBBB", "Beta task")
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    rows = page.locator(".item")
    alpha, other = rows.filter(has_text="alpha-AAAAAA"), rows.filter(has_text="beta-BBBBBB")
    expect(other).to_contain_text("Beta task")
    focused = "() => document.activeElement.closest('.item')?.textContent || ''"
    alpha.evaluate(FOCUS_ROW)
    beta.write_text(beta.read_text() + json.dumps(STOP) + "\n", encoding="utf-8")
    _refresh(page)
    expect(other).to_contain_text("passed")
    assert "alpha-AAAAAA" in page.evaluate(focused)
    # The focused row itself changes: its fresh paint takes the focus.
    other.evaluate(FOCUS_ROW)
    spent = {"type": "budget.update", "usd_total": 1.5}
    beta.write_text(beta.read_text() + json.dumps(spent) + "\n", encoding="utf-8")
    _refresh(page)
    expect(other).to_contain_text("$1.50")
    assert "beta-BBBBBB" in page.evaluate(focused)
    # A selection waits out the refresh.
    page.evaluate("""() => { const r = document.createRange();
      r.selectNodeContents([...document.querySelectorAll('.item .sub')].at(-1));
      getSelection().removeAllRanges(); getSelection().addRange(r); }""")
    selected = page.evaluate("String(getSelection())")
    _run(tmp_path, "gamma-CCCCCC", "Gamma task")
    _refresh(page)
    assert page.evaluate("String(getSelection())") == selected
    # A press held across a refresh still opens its row.
    box = alpha.bounding_box()
    assert box
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    _refresh(page)
    page.mouse.up()
    expect(page).to_have_url(f"http://127.0.0.1:{port}/#/session/alpha-AAAAAA")
    assert not errors


def test_the_hub_says_once_why_its_rows_carry_no_unmerged_mark(
    open_page: Callable[[int], tuple[Page, list[str]]],
    port: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The unmerged marks went missing in silence when agent6's git could not run.

    The warning holds until dismissed, and stays away while each refresh repeats it. It shows
    again when the marks come back and go missing again.
    """
    from playwright.sync_api import expect

    _run(tmp_path, "alpha-AAAAAA", "Alpha task", STOP)
    record = test_cli_sessions_list._close_git_jail(tmp_path, tmp_path, monkeypatch)
    session_setup.apply_git_ops_policy(config_model.Config())
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    expect(page.locator(".item")).to_contain_text("Alpha task")
    warning = page.locator("#toasts > .toast.warn")
    expect(warning).to_contain_text(
        "The list leaves out the unmerged marks: agent6's git cannot run"
    )
    warning.get_by_role("button", name="Dismiss").click()
    _refresh(page)
    expect(warning).to_have_count(0)
    record.unlink()
    _refresh(page)
    record.write_text("partial\n", encoding="utf-8")
    _refresh(page)
    expect(warning).to_have_count(1)
    assert not errors


@pytest.fixture
def fan_port(group: pathlib.Path) -> Iterator[int]:
    """A server over a fan-out group, `fan`, with two children."""
    yield from test_web_browser._serve(group)


def test_a_drag_that_selects_text_in_a_row_keeps_the_page(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """A drag across a row's id or title opened the row, so no id, task or name could be copied."""
    from playwright.sync_api import expect

    def drag(text: Locator) -> str:
        """Drag across the start of `text`; return the selection."""
        page.evaluate("getSelection().removeAllRanges()")
        box = text.bounding_box()
        assert box
        page.mouse.move(box["x"] + 2, box["y"] + box["height"] / 2)
        page.mouse.down()
        page.mouse.move(box["x"] + 160, box["y"] + box["height"] / 2, steps=8)
        page.mouse.up()
        page.wait_for_timeout(300)
        return page.evaluate("String(getSelection())")

    _run(tmp_path, "alpha-AAAAAA", "Alpha task", STOP)
    test_web_actions._ended_machine(tmp_path, "tiny")
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/machines")
    assert drag(page.locator(".item a.title")) == "tiny"
    expect(page).to_have_url(f"http://127.0.0.1:{port}/#/machines")
    page.goto(f"http://127.0.0.1:{port}/#/")
    sub = page.locator(".item .sub").first
    expect(sub).to_contain_text("alpha-AAAAAA")
    assert drag(sub)
    assert drag(page.locator(".item a.title")).startswith("Alpha")
    expect(page).to_have_url(f"http://127.0.0.1:{port}/#/")
    box = sub.bounding_box()
    assert box
    page.mouse.click(box["x"] + 40, box["y"] + box["height"] / 2)  # a plain click still opens it
    expect(page).to_have_url(f"http://127.0.0.1:{port}/#/session/alpha-AAAAAA")
    assert not errors


def test_a_groups_children_are_rows_of_their_own(
    open_page: Callable[[int], tuple[Page, list[str]]], fan_port: int
) -> None:
    """Expanded children sat inside the group's text column, nested in its row.

    The group's status floated to the middle of the group, hovering a child lit the group, and
    Enter on a child opened the group. Each row is now a title link beside its controls, never a
    button holding buttons.
    """
    from playwright.sync_api import expect

    page, errors = open_page(fan_port)
    page.goto(f"http://127.0.0.1:{fan_port}/#/")
    parent = page.locator(".item").filter(has_text="fan · ")
    expect(parent).to_have_count(1)
    expect(page.locator(".list [role=button]")).to_have_count(0)
    expect(parent.get_by_role("link")).to_have_attribute("href", "#/session/fan")
    parent.get_by_role("button", name="children: 2 · show").click()
    child = page.locator(".item").filter(has_text="fan-l1")
    expect(child).to_be_visible()
    above, under = parent.bounding_box(), child.bounding_box()
    assert above and under
    assert above["y"] + above["height"] <= under["y"], (above, under)
    child.hover()
    lit = "e => getComputedStyle(e).backgroundColor"
    assert parent.evaluate(lit) != child.evaluate(lit)
    child.get_by_role("link").focus()
    page.keyboard.press("Enter")
    expect(page).to_have_url(f"http://127.0.0.1:{fan_port}/#/session/fan-l1")
    assert not errors


def test_a_rows_status_leads_its_sub_line_and_its_text_keeps_the_width(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """A row's status and buttons sat beside its text, so a phone left the text a sliver.

    The dots stood wherever each label's length put them, and a squeezed sub line broke inside
    an id. The status now leads the first sub line and the buttons wrap under the text.
    """
    from playwright.sync_api import expect

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init", "-q", "-b", "master")
    git("config", "user.name", "t")
    git("config", "user.email", "t@example.invalid")
    git("commit", "-q", "--allow-empty", "-m", "base")
    git("branch", "agent6/review-BBBBBB")
    reason = "the checkout has uncommitted changes"
    _manifest(tmp_path, "parked-AAAAAA", parked={"task": "Bump textual", "reason": reason})
    _manifest(tmp_path, "review-BBBBBB", run_branch="agent6/review-BBBBBB")
    _run(tmp_path, "review-BBBBBB", "Review me", STOP)
    _run(tmp_path, "short-CCCCCC", "Short", STOP)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    rows = page.locator(".item")
    expect(rows).to_have_count(3)
    expect(rows.filter(has_text="parked-AAAAAA")).to_contain_text(reason)
    expect(rows.get_by_role("button", name="Review")).to_have_count(1)
    lefts = "ps => ps.map(p => Math.round(p.getBoundingClientRect().left))"
    assert len(set(page.locator(".item .pill").evaluate_all(lefts))) == 1
    page.set_viewport_size({"width": 390, "height": 844})
    text = "rows => rows.map(r => r.querySelector('.grow').getBoundingClientRect().width)"
    assert min(rows.evaluate_all(text)) >= 300
    # Each id sits on one line: the range over it draws a single box.
    whole = """rows => rows.map(r => {
      const sub = r.querySelector('.sub'), id = r.querySelector('a.title').hash.split('/').pop();
      const walk = document.createTreeWalker(sub, NodeFilter.SHOW_TEXT);
      for (let n = walk.nextNode(); n; n = walk.nextNode()) {
        const at = n.data.indexOf(id);
        if (at < 0) continue;
        const range = document.createRange();
        range.setStart(n, at); range.setEnd(n, at + id.length);
        return [...range.getClientRects()].filter(b => b.width).length;
      }
      return 0;
    })"""
    assert rows.evaluate_all(whole) == [1, 1, 1]
    assert not errors


def test_space_opens_a_focused_row_as_enter_does(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """Space on a row's title link scrolled the page, though `?` lists Space as opening a row."""
    from playwright.sync_api import expect

    _run(tmp_path, "alpha-AAAAAA", "Alpha task", STOP)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    page.locator(".item a.title").first.focus()
    page.keyboard.press(" ")
    expect(page).to_have_url(f"http://127.0.0.1:{port}/#/session/alpha-AAAAAA")
    assert not errors


def test_a_list_and_its_rows_read_as_a_list(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """A list's rows were bare boxes: a screen reader heard no list, no count and no rows."""
    from playwright.sync_api import expect

    _run(tmp_path, "alpha-AAAAAA", "Alpha task", STOP)
    _run(tmp_path, "beta-BBBBBB", "Beta task", STOP)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    expect(page.get_by_role("list").get_by_role("listitem")).to_have_count(2)
    page.goto(f"http://127.0.0.1:{port}/#/machines")
    expect(page.get_by_role("list").get_by_role("listitem")).to_have_count(1)  # the empty line
    assert not errors


def test_a_list_is_one_tab_stop_whose_arrows_move_between_its_rows(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """The Sessions list took none of the keys the keyboard list promises: ↑ ↓, Home and End.

    Every row and each of its buttons was a Tab stop. The list is one Tab stop, the focused row's
    title and buttons, through a refresh that repaints a row.
    """
    from playwright.sync_api import expect

    for args in (
        ("init", "-q", "-b", "master"),
        ("config", "user.name", "t"),
        ("config", "user.email", "t@example.invalid"),
        ("commit", "-q", "--allow-empty", "-m", "base"),
        ("branch", "agent6/review-BBBBBB"),
    ):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True)
    _manifest(tmp_path, "review-BBBBBB", run_branch="agent6/review-BBBBBB")
    _run(tmp_path, "review-BBBBBB", "Review me", STOP)
    _run(tmp_path, "alpha-AAAAAA", "Alpha task", STOP)
    gamma = _run(tmp_path, "gamma-CCCCCC", "Gamma task")
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    expect(page.get_by_role("list").get_by_role("listitem")).to_have_count(3)
    titles = page.locator(".item a.title")
    order = titles.all_text_contents()
    titles.first.focus()
    for key, at in (("ArrowDown", 1), ("End", 2), ("Home", 0), ("ArrowUp", 0)):
        page.keyboard.press(key)
        expect(titles.nth(at)).to_be_focused()
    for _ in range(order.index("Review me")):
        page.keyboard.press("ArrowDown")
    buttons = page.locator(".item", has_text="Review me").get_by_role("button")
    stop = ["Review me", *buttons.all_text_contents()]
    stops = """() => [...document.querySelectorAll('.list a, .list button')]
      .filter(c => c.tabIndex >= 0).map(c => c.textContent)"""
    assert page.evaluate(stops) == stop
    gamma.write_text(gamma.read_text() + json.dumps(STOP) + "\n", encoding="utf-8")
    _refresh(page)
    expect(page.locator(".item", has_text="gamma-CCCCCC")).to_contain_text("passed")
    assert page.evaluate(stops) == stop
    for at in range(buttons.count()):
        page.keyboard.press("Tab")
        expect(buttons.nth(at)).to_be_focused()
    page.keyboard.press("Tab")
    assert page.evaluate("!document.activeElement.closest('.list')")
    assert not errors


def test_a_modifier_or_middle_click_on_a_row_opens_it_in_a_new_tab(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """Ctrl+click on a row's sub line replaced the page, where one on its title opened a new tab."""
    from playwright.sync_api import expect

    _run(tmp_path, "alpha-AAAAAA", "Alpha task", STOP)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    sub = page.locator(".item .sub")
    expect(sub).to_contain_text("alpha-AAAAAA")
    for click in (lambda: sub.click(modifiers=["Control"]), lambda: sub.click(button="middle")):
        with page.context.expect_page() as opened:
            click()
        opened.value.wait_for_url(f"http://127.0.0.1:{port}/#/session/alpha-AAAAAA")
        opened.value.close()
        expect(page).to_have_url(f"http://127.0.0.1:{port}/#/")
    assert not errors


def test_a_rows_buttons_name_the_row_they_act_on(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Every row's Review, Merge and children toggle read alike, naming no row."""
    from playwright.sync_api import expect

    def row(sid: str, task: str, **fields: object) -> dict[str, object]:
        return {
            "session_id": sid,
            "mode": "run",
            "status": "passed",
            "status_label": "passed",
            "status_level": "ok",
            "task": task,
            **fields,
        }

    child = row("fan-l1", "Child task")
    rows = [
        row("run-A", "Merge me", branch="agent6/run-A", unmerged=True),
        row("run-B", "Review me too", branch="agent6/run-B"),
        row("fan", "Fan out", children=[child]),
    ]
    page, errors = open_page(port)
    page.route("**/api/hub", lambda route: route.fulfill(json={"sessions": rows}))
    page.goto(f"http://127.0.0.1:{port}/#/")
    for task, names in (
        ("Merge me", ["Review…", "Merge…"]),
        ("Review me too", ["Review…"]),
        ("Fan out", ["children: 1 · show"]),
    ):
        buttons = page.locator(".item", has_text=task).locator("button:not(.copy-button)")
        expect(buttons).to_have_text(names)
        for at in range(len(names)):
            expect(buttons.nth(at)).to_have_accessible_description(task)
    assert not errors


def test_a_merge_conflict_offers_the_resume_that_resolves_it(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A conflict answered with a terminal command; the page had no way to start that resume."""
    from playwright.sync_api import Route, expect

    row = {
        "session_id": "run-A",
        "mode": "run",
        "status": "passed",
        "status_label": "passed",
        "status_level": "ok",
        "task": "Merge me",
        "branch": "agent6/run-A",
        "unmerged": True,
    }
    conflict = {
        "ok": False,
        "error": "CONFLICT: merging agent6/run-A into main hit conflicts in a.py.\nOr by hand: x",
        "resume_merge": "main",
    }
    resumes: list[object] = []

    def resume(route: Route) -> None:
        resumes.append(route.request.post_data_json)
        route.fulfill(json={"ok": True, "message": "resuming"})

    page, errors = open_page(port)
    page.route("**/api/hub", lambda route: route.fulfill(json={"sessions": [row]}))
    page.route(
        "**/api/session/run-A/merge",
        lambda route: (
            route.fulfill(json={"same_paths": "", "titles": []})
            if route.request.method == "GET"
            else route.fulfill(status=422, json=conflict)
        ),
    )
    page.route("**/api/session/run-A/resume", resume)
    page.goto(f"http://127.0.0.1:{port}/#/")
    page.get_by_role("button", name="Merge…", exact=True).click()
    page.get_by_role("alertdialog", name="Merge session run-A?").get_by_role(
        "button", name="Merge"
    ).click()
    offer = page.get_by_role("alertdialog", name="Merge conflict in session run-A")
    expect(offer).to_contain_text("hit conflicts in a.py")
    expect(offer).not_to_contain_text("Or by hand")
    offer.get_by_role("button", name="Resume and resolve").click()
    expect(page.locator("#toasts")).to_contain_text("resuming run-A with main merged in")
    assert resumes == [{"merge": "main"}]
    # A 422 is a failed fetch the page handles; nothing else may log.
    assert [e for e in errors if "422" not in e] == []


def test_prune_keeps_the_merged_branch_until_confirmed(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """Cancel keeps the branch; only Prune deletes it."""
    from playwright.sync_api import expect

    branch = "agent6/merged"
    test_git_history._git(tmp_path, "init", "-q", "-b", "main")
    test_git_history._git(tmp_path, "commit", "--allow-empty", "-qm", "Start")
    test_git_history._git(tmp_path, "branch", branch)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    prune = page.get_by_role("button", name=re.compile(r"^Prune merged sessions…?$"))
    prune.click()
    question = page.get_by_role("alertdialog", name="Prune merged sessions?")
    cancel = question.get_by_role("button", name="Cancel")
    expect(cancel).to_be_focused()
    cancel.click()
    assert test_git_history._git(tmp_path, "branch", "--list", branch) == branch
    prune.click()
    with page.expect_response(lambda r: r.url.endswith("/api/sessions/prune")) as pruned:
        question.get_by_role("button", name="Prune", exact=True).click()
    assert pruned.value.ok, pruned.value.text()
    assert not test_git_history._git(tmp_path, "branch", "--list", branch)
    assert not errors


def test_a_pressed_button_keeps_the_focus_through_the_repaint_it_starts(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Prune and a row's Merge repainted the page and left the focus on the page body."""
    from playwright.sync_api import expect

    row = {
        "session_id": "run-A",
        "mode": "run",
        "status": "passed",
        "status_label": "passed",
        "status_level": "ok",
        "task": "Merge me",
        "branch": "agent6/run-A",
        "unmerged": True,
    }
    page, errors = open_page(port)
    page.route("**/api/hub", lambda route: route.fulfill(json={"sessions": [row]}))
    page.route("**/api/sessions/prune", lambda route: route.fulfill(json={"ok": True}))
    merged: dict[str, object] = {"ok": True, "same_paths": "", "titles": []}
    page.route("**/api/session/run-A/merge", lambda route: route.fulfill(json=merged))
    page.goto(f"http://127.0.0.1:{port}/#/")
    expect(page.get_by_role("button", name="Merge…", exact=True)).to_be_visible()
    page.evaluate("clearInterval(hubTimer)")  # only the action may repaint the page
    for name, action in (("Prune merged sessions…", "Prune"), ("Merge…", "Merge")):
        button = page.get_by_role("button", name=name, exact=True)
        pressed = button.element_handle()
        button.focus()
        page.keyboard.press("Enter")
        question = page.get_by_role("alertdialog")
        expect(question.get_by_role("button", name="Cancel")).to_be_focused()
        page.keyboard.press("Shift+Tab")
        expect(question.get_by_role("button", name=action, exact=True)).to_be_focused()
        page.keyboard.press("Enter")
        page.wait_for_function("b => !b.isConnected", arg=pressed)  # the page repainted
        expect(button).to_be_focused()
    assert not errors


def test_a_repeated_start_or_prune_sends_one_request(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Enter twice while a Start was in flight started two paid sessions; Prune sent twice too."""
    from playwright.sync_api import Route, expect

    page, errors = open_page(port)
    held: list[Route] = []

    def hold(route: Route) -> None:
        held.append(route)

    for url in ("**/api/session/new", "**/api/sessions/prune"):
        page.route(url, hold)
    page.goto(f"http://127.0.0.1:{port}/#/")
    task = page.locator(".dock textarea")
    task.fill("probe")
    task.press("Enter")
    task.press("Enter")
    page.get_by_role("button", name="Prune merged sessions…", exact=True).dblclick()
    page.get_by_role("alertdialog").get_by_role("button", name="Prune").click()
    test_web_browser.wait_for_route(page, lambda: len(held) >= 2)
    assert [r.request.url.rsplit("/", 1)[1] for r in held] == ["new", "prune"]
    for route in held:
        route.fulfill(json={"ok": False, "error": "held " + route.request.url})
    expect(page.locator(".toast")).to_have_count(2)
    expect(page.get_by_role("button", name="Start", exact=True)).to_be_enabled()
    assert not errors


def test_the_folds_say_whether_they_are_open_and_keep_the_focus(
    open_page: Callable[[int], tuple[Page, list[str]]], fan_port: int
) -> None:
    """The children toggle was a 40px button with no open state, and Enter on it lost the focus.

    The advanced fold was an 18px line on the entry's top edge, and its spend cap stood taller
    than the plan dropdown beside it.
    """
    from playwright.sync_api import expect

    page, errors = open_page(fan_port)
    page.goto(f"http://127.0.0.1:{fan_port}/#/")
    height = "e => e.getBoundingClientRect().height"
    show = page.get_by_role("button", name="children: 2 · show")
    expect(show).to_have_attribute("aria-expanded", "false")
    show.focus()
    page.keyboard.press("Enter")
    hide = page.get_by_role("button", name="children: 2 · hide")
    expect(hide).to_be_focused()
    expect(hide).to_have_attribute("aria-expanded", "true")
    assert 24 <= hide.evaluate(height) < 32
    advanced = page.locator(".dock .pickers").get_by_role("button", name="advanced", exact=True)
    expect(advanced).to_have_attribute("aria-expanded", "false")
    advanced.click()
    expect(advanced).to_have_attribute("aria-expanded", "true")
    fields = page.locator(".dock select[title^='seed the run'], .dock .pickers input.field")
    expect(fields).to_have_count(2)
    boxes = fields.evaluate_all("es => es.map(e => [e.getBoundingClientRect().y, e.offsetHeight])")
    assert boxes[0] == boxes[1], boxes
    assert not errors


def test_a_disabled_picker_reads_disabled_with_its_label(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A plan greys worktree and from plan: Firefox drew both, and both labels, as enabled.

    A disabled button dimmed to .45 beside a disabled field at .55: every control dims alike.
    """
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    page.locator(".dock select").first.select_option("plan")
    worktree = page.locator(".dock input[type=checkbox]")
    expect(worktree).to_be_disabled()
    opacity = "es => es.map(e => +getComputedStyle(e).opacity)"
    labels = page.locator(".dock .pick", has=page.locator(":disabled")).locator("> span")
    expect(labels).to_have_text(["worktree", "from plan"])
    start = page.get_by_role("button", name="Start", exact=True)
    expect(start).to_be_disabled()  # nothing typed
    dimmed = page.locator(".dock :disabled:not(option)").evaluate_all(opacity)
    dimmed += labels.evaluate_all(opacity)
    assert len(set(dimmed)) == 1 and dimmed[0] < 1, dimmed
    assert not errors


def test_a_phones_pickers_fold_behind_one_line_that_names_their_picks(
    open_page: Callable[[int], tuple[Page, list[str]]],
    port: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a phone the new-work pickers fold behind one line: the mode, preset and model it runs.

    The rows took four of the dock's lines over the entry, and the model was cut mid-word. A tap
    opens them and a second closes them; each run option set joins the line, which wraps rather
    than cutting one, and a desktop keeps the rows.
    """
    from playwright.sync_api import expect

    _run(tmp_path, "plan-AAAAAA", "Plan it", STOP, mode="plan")
    config = tmp_path / "config" / "agent6"
    config.mkdir(parents=True)
    (config / "config.toml").write_text(
        '[providers.o]\nbackend = "openai"\nbase_url = "https://x/v1"\n'
        '[models.worker]\nmodel = "o/vendor/configured"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config.parent))
    page, errors = open_page(port)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{port}/#/")
    summary = page.locator(".dock").get_by_role("button", name=re.compile("^run · "))
    pickers = page.locator(".dock .pickers").first
    expect(summary).to_have_text(
        "run · preset: none · configured · effort: auto · max USD: 10 (default)"
    )
    expect(summary).to_have_attribute("aria-expanded", "false")
    expect(pickers).to_be_hidden()
    summary.click()
    expect(summary).to_have_attribute("aria-expanded", "true")
    expect(pickers).to_be_visible()
    page.locator(".dock input[type=checkbox]").check()
    expect(summary).to_have_text(
        "run · preset: none · configured · effort: auto · worktree · max USD: 10 (default)"
    )
    page.locator(".dock .pickers").get_by_role("button", name="advanced", exact=True).click()
    page.locator(".dock select[title^='seed the run']").select_option("plan-AAAAAA")
    page.get_by_role("textbox", name="max USD").fill("2.5")
    expect(summary).to_have_text(
        "run · preset: none · configured · effort: auto · worktree"
        " · from plan: plan-AAAAAA · max USD: 2.5"
    )
    summary.click()
    expect(pickers).to_be_hidden()
    assert summary.evaluate("e => e.firstChild.scrollWidth <= e.firstChild.clientWidth")
    page.set_viewport_size({"width": 1280, "height": 900})
    expect(summary).to_be_hidden()
    expect(pickers).to_be_visible()
    assert not errors


def test_a_folds_chevron_keeps_to_its_first_line(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """A phone's summary line that wrapped shrank its chevron and centred it between the lines."""
    from playwright.sync_api import expect

    _run(tmp_path, "plan-AAAAAA", "Plan it", STOP, mode="plan")
    page, errors = open_page(port)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{port}/#/")
    summary = page.locator(".dock .picker-summary")
    cdp = page.context.new_cdp_session(page)

    def offset() -> float:
        """How far the chevron's middle sits below the middle of the summary's first line."""
        root = cdp.send("DOM.getDocument")["root"]["nodeId"]
        node = cdp.send("DOM.querySelector", {"nodeId": root, "selector": ".dock .picker-summary"})
        before = cdp.send("DOM.describeNode", node)["node"]["pseudoElements"][0]
        quad = cdp.send("DOM.getBoxModel", {"backendNodeId": before["backendNodeId"]})
        ys = quad["model"]["border"][1::2]
        first = summary.locator("span").evaluate(
            "e => { const r = document.createRange(); r.selectNodeContents(e);"
            " const q = r.getClientRects()[0]; return (q.top + q.bottom) / 2; }"
        )
        return (min(ys) + max(ys)) / 2 - first

    expect(summary).to_have_text(
        "run · preset: none · no model · effort: auto · max USD: 10 (default)"
    )
    assert abs(offset()) <= 2
    summary.click()
    page.locator(".dock input[type=checkbox]").check()
    page.locator(".dock .pickers").get_by_role("button", name="advanced", exact=True).click()
    page.locator(".dock select[title^='seed the run']").select_option("plan-AAAAAA")
    summary.click()
    lines = summary.locator("span").evaluate(
        "e => { const r = document.createRange(); r.selectNodeContents(e);"
        " return new Set([...r.getClientRects()].map(q => Math.round(q.top))).size; }"
    )
    assert lines == 2
    assert abs(offset()) <= 2
    assert not errors


def test_a_draft_comes_back_with_its_picks(
    open_page: Callable[[int], tuple[Page, list[str]]],
    port: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A draft came back from a hop away with its text, but as a run with every pick reset.

    A model list that failed to load stored the draft's model as the config default.
    """
    from playwright.sync_api import expect

    _run(tmp_path, "plan-AAAAAA", "Plan it", STOP, mode="plan")
    config = tmp_path / "config" / "agent6"
    config.mkdir(parents=True)
    (config / "config.toml").write_text(
        '[providers.o]\nbackend = "openai"\nbase_url = "https://x/v1"\n'
        '[models.worker]\nmodel = "o/vendor/configured"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config.parent))
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    mode = page.locator(".dock select").first
    model = page.locator(".dock select[title^='the model']")
    worktree, entry = page.locator(".dock input[type=checkbox]"), page.locator(".dock textarea")
    seed = page.locator(".dock select[title^='seed the run']")
    cap = page.get_by_role("textbox", name="max USD")
    expect(model).to_be_enabled()
    route = model.locator("option").last.get_attribute("value")
    assert route
    model.select_option(route)
    worktree.check()
    page.locator(".dock .pickers").get_by_role("button", name="advanced", exact=True).click()
    seed.select_option("plan-AAAAAA")
    cap.fill("2.5")
    entry.fill("follow the plan")
    page.evaluate("location.hash = '#/machines'")
    expect(page.get_by_role("button", name="Create machine")).to_be_visible()
    page.evaluate("location.hash = '#/'")
    expect(entry).to_have_value("follow the plan")
    expect(model).to_have_value(route)  # once the routes answer
    expect(mode).to_have_value("run")
    expect(worktree).to_be_checked()
    expect(seed).to_have_value("plan-AAAAAA")
    expect(cap).to_have_value("2.5")
    expect(cap).to_have_attribute("placeholder", "10 (default)")
    # A model list that fails to load leaves the draft's model to the next one that answers.
    page.route("**/api/model_routes*", lambda r: r.fulfill(status=503, json={"error": "down"}))
    page.reload()
    expect(page.locator(".toast")).to_contain_text("could not list the models")
    expect(cap).to_have_value("2.5")
    expect(cap).to_have_attribute("placeholder", "config unavailable")
    page.unroute("**/api/model_routes*")
    assert all("503" in e for e in errors), errors  # the refused list's console line
    errors.clear()
    page.reload()
    expect(model).to_have_value(route)
    mode.select_option("plan")
    page.reload()
    expect(mode).to_have_value("plan")
    expect(worktree).to_be_disabled()
    assert not errors


def test_a_phones_summary_line_says_when_no_model_resolves(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """With no model configured, a phone's folded line read "run · preset: none · none"."""
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{port}/#/")
    expect(page.locator(".dock .picker-summary")).to_have_text(
        "run · preset: none · no model · effort: auto · max USD: 10 (default)"
    )
    assert not errors


def test_a_completion_popup_opens_on_its_entry_at_the_entrys_width(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The directive popup opened 10px left of the entry and over the pickers, cut at 480px."""
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    entry = page.locator(".dock textarea")
    entry.fill("/")
    popup = page.locator(".ac-pop")
    expect(popup).to_contain_text("/parallel")
    above, under = popup.bounding_box(), entry.bounding_box()
    assert above and under
    assert above["x"] == under["x"], (above, under)
    assert 0 <= under["y"] - (above["y"] + above["height"]) <= 8, (above, under)
    whole = "rows => rows.every(r => r.scrollWidth <= r.clientWidth)"
    assert popup.locator(".ac-item").evaluate_all(whole)
    assert not errors


def test_a_failed_first_load_offers_retry_and_recovers_on_its_own(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """A failed first load showed one red line and stayed so after the server answered again.

    The card says how often the page retries on its own.
    """
    from playwright.sync_api import Route, expect

    _run(tmp_path, "alpha-AAAAAA", "Alpha task", STOP)
    page, errors = open_page(port)

    def fail(route: Route) -> None:
        route.fulfill(status=500, json={"error": "hub listing failed: probe"})

    page.route("**/api/hub", fail)
    page.goto(f"http://127.0.0.1:{port}/#/")
    expect(page.locator("main")).to_contain_text("hub listing failed: probe")
    expect(page.locator(".problem")).to_contain_text("retrying every 4s")
    expect(page.get_by_role("button", name="Try again")).to_be_visible()
    page.unroute("**/api/hub", fail)
    expect(page.locator(".item")).to_contain_text("Alpha task", timeout=10000)
    errors[:] = [e for e in errors if "500" not in e]  # the failed loads the test answered
    assert not errors


@pytest.mark.parametrize(("width", "height"), [(1280, 900), (390, 844)])
def test_the_hubs_text_starts_at_one_left_edge(
    open_page: Callable[[int], tuple[Page, list[str]]],
    port: int,
    tmp_path: pathlib.Path,
    width: int,
    height: int,
) -> None:
    """The toolbar's text, the rows' text and the composer started at three left edges."""
    from playwright.sync_api import expect

    _run(tmp_path, "alpha-AAAAAA", "Alpha task", STOP)
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": height})
    page.goto(f"http://127.0.0.1:{port}/#/")
    expect(page.locator(".item")).to_have_count(1)
    left = """sel => {
      const e = document.querySelector(sel), range = document.createRange();
      const text = [...e.childNodes].find(n => n.nodeType === 3 && n.data.trim());
      if (!text) return Math.round(e.getBoundingClientRect().left);
      range.selectNodeContents(text);
      return Math.round(range.getBoundingClientRect().left);
    }"""
    pickers = ".dock .pick > span" if width > 780 else ".dock .picker-summary"  # a phone folds them
    places = [".toolbar button", ".item a.title", pickers, ".dock textarea"]
    assert len({page.evaluate(left, sel) for sel in places}) == 1
    assert not errors


def test_a_selection_holds_back_only_its_own_row(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """A text selection anywhere in the list held back the whole refresh, so other rows went stale.

    The row holding the selection keeps its paint until the selection goes.
    """
    from playwright.sync_api import expect

    alpha = _run(tmp_path, "alpha-AAAAAA", "Alpha task", STOP)
    beta = _run(tmp_path, "beta-BBBBBB", "Beta task", STOP)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    rows = page.locator(".item")
    first, second = rows.filter(has_text="alpha-AAAAAA"), rows.filter(has_text="beta-BBBBBB")
    expect(second).to_contain_text("Beta task")
    second.locator(".sub").first.evaluate(
        """e => { const r = document.createRange(); r.selectNodeContents(e);
        getSelection().removeAllRanges(); getSelection().addRange(r); }"""
    )
    for log, usd in ((alpha, 1.5), (beta, 2.5)):
        spent = {"type": "budget.update", "usd_total": usd}
        log.write_text(log.read_text() + json.dumps(spent) + "\n", encoding="utf-8")
    _refresh(page)
    expect(first).to_contain_text("$1.50")
    expect(second).not_to_contain_text("$2.50")
    assert "beta-BBBBBB" in page.evaluate("String(getSelection())")
    page.evaluate("getSelection().removeAllRanges()")
    _refresh(page)
    expect(second).to_contain_text("$2.50")
    assert not errors


def test_a_picker_is_as_wide_as_its_chosen_option(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """The 'from plan' dropdown took its longest plan's width, 460px, to show 'none'."""
    from playwright.sync_api import expect

    task = "Plan moving the argument parsing onto subcommand modules, one module per verb"
    _run(tmp_path, "plan-AAAAAA", task, STOP, mode="plan")
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    page.locator(".dock .pickers").get_by_role("button", name="advanced", exact=True).click()
    seed = page.locator(".dock select[title^='seed the run']")
    expect(seed.locator("option")).to_have_count(2)
    width = "e => e.getBoundingClientRect().width"
    resting = seed.evaluate(width)
    seed.select_option("plan-AAAAAA")
    assert resting < 100 < seed.evaluate(width), resting
    assert not errors


def test_a_cut_picker_label_ends_in_an_ellipsis(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """A plan's option cut its task at 40 characters mid-word, and a phone cut a label bare."""
    from playwright.sync_api import expect

    task = "Plan moving the argument parsing onto subcommand modules, one module per verb"
    _run(tmp_path, "plan-AAAAAA", task, STOP, mode="plan")
    page, errors = open_page(port)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{port}/#/")
    option = page.locator(".dock select[title^='seed the run'] option").nth(1)
    expect(option).to_have_text(f"plan-AAAAAA · {task[:40]}…")
    selects = page.locator(".dock .pickers select")
    expect(selects).to_have_count(5)
    assert set(selects.evaluate_all("ss => ss.map(s => getComputedStyle(s).textOverflow)")) == {
        "ellipsis"
    }
    assert not errors


def test_only_the_last_preset_sets_the_blank_spend_cap(
    open_page: Callable[[int], tuple[Page, list[str]]],
    port: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The blank field said only 'config' and the folded controls omitted the cap."""
    from playwright.sync_api import Route, expect

    config = tmp_path / "config" / "agent6"
    config.mkdir(parents=True)
    (config / "config.toml").write_text(
        "[presets.small.budget]\nmax_usd = 2.5\n[presets.free.budget]\nmax_usd = -1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config.parent))
    page, errors = open_page(port)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{port}/#/")
    summary = page.locator(".dock .picker-summary")
    expect(summary).to_contain_text("max USD: 10 (default)")
    summary.click()
    page.locator(".dock .pickers").get_by_role("button", name="advanced", exact=True).click()
    cap = page.get_by_role("textbox", name="max USD")
    preset = page.locator(".dock select[title^='config preset']")

    def blank(label: str) -> None:
        expect(cap).to_have_value("")
        expect(cap).to_have_attribute("placeholder", label)
        expect(summary).to_contain_text("max USD: " + label)

    blank("10 (default)")
    preset.select_option("small")
    blank("2.5 (preset)")
    held: list[Route] = []

    def hold(route: Route) -> None:
        held.append(route)

    page.route("**/api/model_routes*preset=none*", hold)
    preset.select_option("none")
    blank("…")
    preset.select_option("free")
    blank("unlimited (preset)")
    with page.expect_request_finished(lambda r: "preset=none" in r.url):
        held[0].continue_()
    blank("unlimited (preset)")
    assert cap.evaluate("""e => {
        const s = getComputedStyle(e), ctx = document.createElement('canvas').getContext('2d');
        ctx.font = s.font;
        return ctx.measureText(e.placeholder).width <=
            e.clientWidth - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight);
    }""")
    cap.fill("3.25")
    preset.select_option("small")
    expect(cap).to_have_attribute("placeholder", "2.5 (preset)")
    expect(cap).to_have_value("3.25")
    expect(summary).to_contain_text("max USD: 3.25")
    cap.fill("")
    blank("2.5 (preset)")
    assert not errors


def test_a_model_list_that_fails_to_load_leaves_the_config_default(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A failed /api/model_routes left the model dropdown stuck on "…"."""
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.route("**/api/model_routes*", lambda route: route.abort())
    page.goto(f"http://127.0.0.1:{port}/#/")
    model = page.locator(".dock select[title^='the model']")
    expect(model).to_be_enabled()
    expect(model.locator("option")).to_have_text(["config default"])
    expect(page.locator(".toast.bad")).to_contain_text("could not list the models: ")
    page.set_viewport_size({"width": 390, "height": 844})
    summary = page.locator(".dock .picker-summary")
    expect(summary).to_contain_text("max USD: config unavailable")
    summary.click()
    page.locator(".dock .pickers").get_by_role("button", name="advanced", exact=True).click()
    expect(page.get_by_role("textbox", name="max USD")).to_have_attribute(
        "placeholder", "config unavailable"
    )
    errors[:] = [e for e in errors if "ERR_FAILED" not in e]  # the request the test aborted
    assert not errors


def test_the_model_picker_says_it_is_resolving_until_its_routes_arrive(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The model dropdown painted empty and 40px wide until /api/model_routes answered."""
    from playwright.sync_api import Route, expect

    page, errors = open_page(port)
    held: list[Route] = []

    def hold(route: Route) -> None:
        held.append(route)

    page.route("**/api/model_routes*", hold)
    page.goto(f"http://127.0.0.1:{port}/#/")
    model = page.locator(".dock select[title^='the model']")
    expect(model.locator("option")).to_have_text(["…"])
    expect(model).to_be_disabled()
    page.locator(".dock .pickers").get_by_role("button", name="advanced", exact=True).click()
    cap = page.get_by_role("textbox", name="max USD")
    expect(cap).to_have_attribute("placeholder", "…")
    for route in held:
        route.continue_()
    expect(model).to_be_enabled()
    expect(model.locator("option").first).to_contain_text("(")
    expect(cap).to_have_attribute("placeholder", "10 (default)")
    assert not errors


def test_start_and_create_machine_wait_for_something_to_send(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """Start on an empty entry and Create machine with no description read enabled, did nothing."""
    from playwright.sync_api import expect

    _run(tmp_path, "plan-AAAAAA", "Plan it", STOP, mode="plan")
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    start = page.get_by_role("button", name="Start", exact=True)
    entry = page.locator(".dock textarea")
    expect(start).to_be_disabled()
    entry.fill("probe")
    expect(start).to_be_enabled()
    entry.fill("  ")
    expect(start).to_be_disabled()
    page.locator(".dock .pickers").get_by_role("button", name="advanced", exact=True).click()
    page.locator(".dock select[title^='seed the run']").select_option("plan-AAAAAA")
    expect(start).to_be_enabled()  # a run from a plan needs no task
    page.locator(".dock select").first.select_option("plan")
    expect(start).to_be_disabled()
    page.goto(f"http://127.0.0.1:{port}/#/machines")
    create = page.get_by_role("button", name="Create machine")
    expect(create).to_be_disabled()
    page.locator(".dock textarea").fill("watch CI")
    expect(create).to_be_enabled()
    assert not errors


def test_a_spend_cap_the_page_cannot_read_holds_start_back(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A cap of 5,50 started a run capped at $550 in Chromium, and at the config's cap in Firefox.

    The cap is a plain decimal number; the field and a phone's summary line say when it is not.
    Closing the advanced fold hid the field, and with it the reason Start was held.
    """
    from playwright.sync_api import Route, expect

    page, errors = open_page(port)
    posted: list[object] = []

    def capture(route: Route) -> None:
        posted.append(json.loads(route.request.post_data or "{}")["max_usd"])
        route.fulfill(json={"ok": False, "error": "held"})

    page.route("**/api/session/new", capture)
    page.goto(f"http://127.0.0.1:{port}/#/")
    advanced = page.locator(".dock .pickers").get_by_role("button", name="advanced", exact=True)
    advanced.click()
    cap = page.locator(".dock .pick", has_text="max USD").locator("input")
    start = page.locator(".dock button.primary")
    page.locator(".dock textarea").fill("probe")
    error = """e => { const t = document.body.appendChild(document.createElement('i'));
      t.style.color = 'var(--err)'; const c = getComputedStyle(t).color; t.remove();
      return getComputedStyle(e).borderTopColor === c; }"""
    for typed in ("5,50", "1e3", "abc"):
        cap.fill("")
        cap.press_sequentially(typed)
        expect(cap).to_have_attribute("aria-invalid", "true")
        expect(start).to_be_disabled()
        assert cap.evaluate(error)
    advanced.click()
    expect(cap).to_be_visible()
    page.set_viewport_size({"width": 390, "height": 844})
    expect(page.locator(".dock .picker-summary")).to_contain_text("max USD: abc (not a number)")
    page.set_viewport_size({"width": 1280, "height": 900})
    cap.fill("-1")
    expect(cap).to_have_attribute("aria-invalid", "false")
    assert not cap.evaluate(error)
    start.click()
    expect(page.locator(".toast")).to_have_count(1)
    assert posted == [-1]
    cap.fill("")
    expect(cap).to_have_attribute("placeholder", "10 (default)")
    with page.expect_response("**/api/session/new"):
        start.click()
    assert posted == [-1, None]
    advanced.click()
    expect(cap).to_be_hidden()
    assert not errors


def test_review_fills_the_entry_on_screen_and_focuses_it(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """Review fetched and repainted the whole hub to fill the entry, then left the focus nowhere."""
    from playwright.sync_api import Request, expect

    for args in (
        ("init", "-q", "-b", "master"),
        ("config", "user.name", "t"),
        ("config", "user.email", "t@example.invalid"),
        ("commit", "-q", "--allow-empty", "-m", "base"),
        ("branch", "agent6/review-BBBBBB"),
    ):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True)
    _manifest(tmp_path, "review-BBBBBB", run_branch="agent6/review-BBBBBB")
    _run(tmp_path, "review-BBBBBB", "Review me", STOP)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    entry = page.locator(".dock textarea")
    entry.fill("a draft")
    page.evaluate("clearInterval(hubTimer)")  # only the click may fetch the hub
    fetched: list[str] = []

    def hub(request: Request) -> None:
        if request.url.endswith("/api/hub"):
            fetched.append(request.url)

    page.on("request", hub)
    page.get_by_role("button", name="Review").click()
    expect(entry).to_have_value("/review agent6/review-BBBBBB")
    expect(entry).to_be_focused()
    assert not fetched
    assert not errors


def test_a_hovered_rows_buttons_keep_their_fill(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """A hovered row took its Review button's fill, so the button read as a bare outline."""
    for args in (
        ("init", "-q", "-b", "master"),
        ("config", "user.name", "t"),
        ("config", "user.email", "t@example.invalid"),
        ("commit", "-q", "--allow-empty", "-m", "base"),
        ("branch", "agent6/review-BBBBBB"),
    ):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True)
    _manifest(tmp_path, "review-BBBBBB", run_branch="agent6/review-BBBBBB")
    _run(tmp_path, "review-BBBBBB", "Review me", STOP)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    row = page.locator(".item", has_text="review-BBBBBB")
    review = row.get_by_role("button", name="Review")
    fill = "e => getComputedStyle(e).backgroundColor"
    resting = review.evaluate(fill)
    row.locator(".sub").first.hover()
    page.wait_for_timeout(400)  # the fills' transitions end
    assert review.evaluate(fill) != row.evaluate(fill)
    review.hover()
    page.wait_for_timeout(400)
    assert review.evaluate(fill) not in (row.evaluate(fill), resting)  # its own hover
    assert not errors


def test_a_missing_worktree_is_named_once_in_its_row(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """A run whose worktree is gone printed the worktree's full path twice in its row."""
    from playwright.sync_api import expect

    gone = tmp_path / "worktrees" / "gone-AAAAAA"
    _manifest(tmp_path, "gone-AAAAAA", worktree=str(gone))
    _run(tmp_path, "gone-AAAAAA", "Gone task", STOP)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    row = page.locator(".item")
    expect(row).to_contain_text("not found; resume needs it")
    assert row.inner_text().count(str(gone)) == 1
    assert not errors


def test_the_switcher_opens_a_queued_child_at_its_parent(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """Ctrl+K opened a queued child's own id: a 404 when new, its last run when continued."""
    from playwright.sync_api import expect

    from agent6.sessions import child_dispatch, process

    state = paths.state_dir(tmp_path)
    parent = test_viewmodel_children._session(state, "root", finished=False)
    process.write_worker_pid(parent, os.getpid())
    test_viewmodel_children._session(state, "root-p1-l1", parent="root", number=1)
    record = test_viewmodel_children._record(
        "root-p1", [("root-p1-l1", None, None), ("root-p1-l2", None, None)]
    ).advanced("running")
    for child in record.children:
        record = record.with_child(child.model_copy(update={"queue_order": child.number}))
    child_dispatch.write_record(parent, record, now=1)
    page, errors = open_page(port)
    for child in ("root-p1-l1", "root-p1-l2"):
        page.goto(f"http://127.0.0.1:{port}/#/")
        page.locator(".dock textarea").wait_for()
        page.keyboard.press("Control+K")
        dialog = page.get_by_role("dialog", name="Switch session")
        dialog.get_by_role("combobox").fill(child)
        expect(dialog.get_by_role("row")).to_have_count(1)
        page.keyboard.press("Enter")
        expect(page).to_have_url(re.compile(r"#/session/root$"))
    assert not errors


def test_the_parallel_popup_completes_an_added_role(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The composer offered the served config's routes only, so no role completed."""
    from playwright.sync_api import expect

    config = paths.global_config_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        '[providers.o]\nbackend="openai"\nbase_url="http://localhost"\n'
        '[models.default]\nmodel="o/smart"\n[models.small]\neffort="low"\n'
    )
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    entry = page.locator(".dock textarea")
    for typed, completed in (("sm", "small"), ("o/smart,low:sm", "o/smart,low:small")):
        entry.fill(f"/parallel {typed}")
        expect(page.locator(".ac-pop").get_by_role("option")).to_have_text(["small", "o/smart"])
        entry.press("Tab")
        expect(entry).to_have_value(f"/parallel {completed}")
    assert not errors


def test_the_parallel_popup_completes_a_role_of_the_picked_preset(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The dock offered the config's own roles whatever preset was picked beside the entry."""
    from playwright.sync_api import expect

    config = paths.global_config_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text('[presets.team.models.tester]\neffort="low"\n')
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    entry = page.locator(".dock textarea")
    popup = page.locator(".ac-pop")
    entry.fill("/parallel ")
    expect(popup.get_by_role("option")).to_have_text(
        ["default", "helper", "planner", "reviewer", "worker"]
    )
    preset = page.locator(".dock select[title^='config preset']")
    for picked, offered in (("team", 1), ("", 0)):
        preset.focus()
        preset.select_option(picked)
        expect(popup).to_have_count(0)
        entry.click()
        expect(popup.get_by_role("option", name="tester")).to_have_count(offered)
        expect(popup.get_by_role("option", name="worker")).to_have_count(1)
    assert not errors


def test_the_parallel_model_popup_is_a_listbox_the_entry_points_into(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The /parallel model popup had no roles: a screen reader heard no list and no highlight.

    Its list box then had no name.
    """
    from playwright.sync_api import Route, expect

    def models(route: Route) -> None:
        route.fulfill(json={"values": ["prov/one", "prov/two"]})

    page, errors = open_page(port)
    page.route("**/api/directive/completion/models", models)
    page.goto(f"http://127.0.0.1:{port}/#/")
    entry = page.locator(".dock textarea")
    entry.fill("/parallel ")
    popup = page.locator(".ac-pop")
    options = popup.get_by_role("option")
    expect(options).to_have_text(["prov/one", "prov/two"])
    expect(popup).to_have_attribute("role", "listbox")
    expect(page.get_by_role("listbox", name="Roles and model ids")).to_have_count(1)
    expect(entry).to_have_attribute("aria-controls", popup.get_attribute("id") or "")
    expect(entry).to_have_attribute("aria-autocomplete", "list")
    entry.press("ArrowDown")
    expect(options.first).to_have_attribute("aria-selected", "true")
    expect(entry).to_have_attribute(
        "aria-activedescendant", options.first.get_attribute("id") or ""
    )
    entry.press("Escape")
    expect(popup).to_have_count(0)
    assert entry.get_attribute("aria-activedescendant") is None
    entry.fill("/parallel prov/one, low:prov/t")
    expect(options).to_have_text(["prov/two"])
    entry.press("Tab")
    expect(entry).to_have_value("/parallel prov/one, low:prov/two")
    expect(popup).to_have_count(0)
    for text in ("/parallel 2", "/parallel -- prov/t"):
        entry.fill(text)
        expect(popup).to_have_count(0)
    assert not errors


def test_the_directive_popup_is_a_listbox_the_entry_points_into(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The directive popup had no roles: a screen reader heard no list and no highlight.

    The entry points at the /parallel popup that takes over once Tab completes the directive.
    Each list box then had no name.
    """
    from playwright.sync_api import Route, expect

    def models(route: Route) -> None:
        route.fulfill(json={"values": ["prov/one", "prov/two"]})

    page, errors = open_page(port)
    page.route("**/api/directive/completion/models", models)
    page.goto(f"http://127.0.0.1:{port}/#/")
    entry = page.locator(".dock textarea")
    popup = page.locator(".ac-pop")
    expect(entry).to_have_attribute("aria-autocomplete", "list")
    for _ in range(2):
        entry.fill("/")
        options = popup.get_by_role("option")
        expect(options).to_have_count(6)
        expect(options.last).to_contain_text("/help")
        expect(popup).to_have_attribute("role", "listbox")
        expect(page.get_by_role("listbox", name="Directives")).to_have_count(1)
        expect(entry).to_have_attribute("aria-controls", popup.get_attribute("id") or "")
        entry.press("ArrowDown")
        expect(options.first).to_have_attribute("aria-selected", "true")
        expect(entry).to_have_attribute(
            "aria-activedescendant", options.first.get_attribute("id") or ""
        )
        entry.press("Tab")
        expect(options).to_have_text(["prov/one", "prov/two"])
        expect(entry).to_have_attribute("aria-controls", popup.get_attribute("id") or "")
        entry.press("Escape")
        expect(popup).to_have_count(0)
        assert entry.get_attribute("aria-controls") is None
    assert not errors


def test_typing_in_the_dock_or_pressing_review_keeps_the_list_still(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """Chromium scrolled the list on every key typed in the dock, and Review scrolled its row away.

    Chromium scrolls a focused entry out of html's scroll-padding, and the dock's entry sat in it.
    """
    from playwright.sync_api import expect

    for args in (
        ("init", "-q", "-b", "master"),
        ("config", "user.name", "t"),
        ("config", "user.email", "t@example.invalid"),
        ("commit", "-q", "--allow-empty", "-m", "base"),
        ("branch", "agent6/review-BBBBBB"),
    ):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True)
    for n in range(24):
        _run(tmp_path, f"row{n:02d}-AAAAAA", f"Task {n}", STOP)
    _manifest(tmp_path, "review-BBBBBB", run_branch="agent6/review-BBBBBB")
    _run(tmp_path, "review-BBBBBB", "Review me", STOP)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    expect(page.locator(".item")).to_have_count(25)
    page.evaluate("clearInterval(hubTimer)")  # a refresh must not repaint mid-check
    # A pointer's click on the middle of a box, with no scroll into view first.
    middle = """e => { const b = e.getBoundingClientRect();
      return [b.x + b.width / 2, b.y + b.height / 2]; }"""
    entry = page.locator(".dock textarea")
    page.mouse.click(*entry.evaluate(middle))
    page.keyboard.type("hello")
    assert page.evaluate("scrollY") == 0
    review = page.get_by_role("button", name="Review")
    review.evaluate("b => scrollBy(0, b.getBoundingClientRect().top - innerHeight / 3)")
    resting = page.evaluate("scrollY")
    page.mouse.click(*review.evaluate(middle))
    expect(entry).to_have_value("/review agent6/review-BBBBBB")
    assert page.evaluate("scrollY") == resting
    assert not errors


def test_a_focused_button_in_a_tall_row_shows_above_an_open_dock(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """Above a tall open dock, a tall row's focused Review button sat under the dock."""
    from playwright.sync_api import expect

    for args in (
        ("init", "-q", "-b", "master"),
        ("config", "user.name", "t"),
        ("config", "user.email", "t@example.invalid"),
        ("commit", "-q", "--allow-empty", "-m", "base"),
        ("branch", "agent6/review-BBBBBB"),
    ):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True)
    for i in range(4):
        _run(tmp_path, f"older-{i}-AAAAAA", f"Older {i}", STOP)
    _manifest(tmp_path, "review-BBBBBB", run_branch="agent6/review-BBBBBB")
    _run(tmp_path, "review-BBBBBB", "Review me", STOP)  # the newest: the older rows sit under it
    page, errors = open_page(port)
    page.set_viewport_size({"width": 390, "height": 600})
    page.goto(f"http://127.0.0.1:{port}/#/")
    review = page.locator(".item", has_text="review-BBBBBB").get_by_role("button", name="Review")
    expect(review).to_be_visible()
    page.evaluate("clearInterval(hubTimer)")  # a refresh must not repaint mid-walk
    summary = page.locator(".dock .picker-summary")
    summary.click()
    page.locator(".dock .pickers").get_by_role("button", name="advanced", exact=True).click()
    page.locator(".dock textarea").fill("\n".join(f"step {n}" for n in range(12)))  # 40dvh tall
    page.evaluate("window.scrollTo(0, document.scrollingElement.scrollHeight)")
    summary.focus()
    for _ in range(12):
        page.keyboard.press("Shift+Tab")
        if review.evaluate("e => e === document.activeElement"):
            break
    expect(review).to_be_focused()
    shown = """e => { const b = e.getBoundingClientRect();
      return [b.top >= document.querySelector('header').getBoundingClientRect().bottom,
        b.bottom <= document.querySelector('.dock').getBoundingClientRect().top]; }"""
    assert review.evaluate(shown) == [True, True]
    assert not errors


def test_a_row_the_keyboard_reaches_scrolls_clear_of_the_dock(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """Tabbing down a long list left focused rows under the docked composer."""
    from playwright.sync_api import expect

    for n in range(24):
        _run(tmp_path, f"row{n:02d}-AAAAAA", f"Task {n}", STOP)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    expect(page.locator(".item")).to_have_count(24)
    page.evaluate("clearInterval(hubTimer)")  # a refresh must not repaint mid-walk
    page.locator(".item a.title").first.focus()
    page.keyboard.press("Shift+Tab")
    under = """() => {
      const row = document.activeElement.closest('.item');
      const dock = document.querySelector('.composer.dock').getBoundingClientRect();
      return row ? row.getBoundingClientRect().bottom - dock.top : -1;
    }"""
    overlaps = []
    for _ in range(24):
        page.keyboard.press("Tab")
        overlaps.append(page.evaluate(under))
    assert max(overlaps) <= 0, overlaps
    assert not errors


def test_a_long_machine_file_name_wraps_inside_its_row(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """A machine file's path names a file that does not parse, and a long one wraps in its row.

    The title read "-" for each, and each row offered Run, a start that could only fail.
    """
    names = (
        "ci.asm.toml",
        "release-notes-drafter-for-the-quarterly-platform-changelog.asm.toml",
        "nightly_dependency_upgrade_and_security_advisory_sweep_for_all_services.asm.toml",
    )
    (tmp_path / "machines").mkdir()
    for name in names:
        (tmp_path / "machines" / name).write_text("", encoding="utf-8")
    page, errors = open_page(port)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{port}/#/machines")
    measure = """b => {
      const box = b.getBoundingClientRect(), range = document.createRange();
      range.selectNodeContents(b.querySelector('.copy-text') || b);
      const lines = [...range.getClientRects()].filter(r => r.width);
      return { lines: new Set(lines.map(r => Math.round(r.top))).size,
        lefts: new Set(lines.map(r => Math.round(r.left))).size,
        above: Math.min(...lines.map(r => r.top)) - box.top,
        below: box.bottom - Math.max(...lines.map(r => r.bottom)),
        fits: b.scrollWidth <= b.clientWidth };
    }"""
    one, *long = (
        page.locator(".machine-files .title").filter(has_text=name).evaluate(measure)
        for name in names
    )
    assert one["lines"] == 1, one
    for title in long:
        assert title["lines"] > 1 and title["lefts"] == 1 and title["fits"], title
        assert title["above"] == pytest.approx(one["above"], abs=0.5), title
        assert title["below"] == pytest.approx(one["below"], abs=0.5), title
    assert page.locator(".machine-files .sub").count() == 0
    assert page.locator(".machine-files .item-actions button").count() == 0
    assert not errors


def test_an_instance_row_goes_by_the_instances_name(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """Instance rows led with their machine's name, so two instances of one machine read alike.

    The name is the instance's identity, so a long one wraps whole on a phone.
    """
    from playwright.sync_api import expect

    long = "weekly-dependency-upgrade-and-security-advisory-sweep"
    for name in ("tiny", "tiny-two", long):
        test_web_actions._ended_machine(tmp_path, name)
    page, errors = open_page(port)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{port}/#/machines")
    rows = page.locator(".item")
    expect(rows.locator("a.title")).to_have_text([long, "tiny-two", "tiny"])  # newest first
    expect(rows.nth(1).locator(".sub")).to_contain_text("machine tiny")
    expect(rows.last.locator(".sub")).not_to_contain_text("machine")
    assert rows.first.locator("a.title").evaluate("e => e.scrollWidth <= e.clientWidth")
    assert not errors


def test_an_unreadable_instance_names_no_state(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """An unreadable instance's row read "at ?" for the state its journal could not tell."""
    from playwright.sync_api import expect

    test_web_actions._ended_machine(tmp_path, "broken")
    journal = paths.state_dir(tmp_path) / "machines" / "broken" / "journal.jsonl"
    journal.write_text(journal.read_text(encoding="utf-8") + '{"type": "step"}\n')
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/machines")
    sub = page.locator(".item .sub")
    expect(sub).to_contain_text("unreadable")
    expect(sub).not_to_contain_text(re.compile(r"· at\b"))
    assert not errors


def test_a_row_names_its_mode_once(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """A plan's row read "plan · dead · plan", and a draft's "machine · dead · draft"."""
    from playwright.sync_api import expect

    _run(tmp_path, "steady-AAAAAA", "Lay it out", mode="plan")
    _run(tmp_path, "brisk-BBBBBB", "Author a watcher", mode="machine")
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    sub = page.locator(".item .sub").first
    expect(sub).to_contain_text("plan · ")
    assert sub.inner_text().count("plan") == 1
    page.goto(f"http://127.0.0.1:{port}/#/machines")
    draft = page.locator(".card", has=page.get_by_role("heading", name="Drafts")).locator(".sub")
    expect(draft).to_contain_text("brisk-BBBBBB")
    expect(draft).not_to_contain_text("machine")
    expect(draft).not_to_contain_text("draft")
    assert not errors


def test_open_findings_read_as_part_of_the_status(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """The open findings sat on a muted line of their own, as quiet as the date line."""
    from playwright.sync_api import expect

    findings = review_helpers.panel_rows(block=1, warn=2)
    _run(tmp_path, "blocked-AAAAAA", "Blocked task", *findings, review_helpers.END)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    status = page.locator(".item .sub .pill")
    expect(status).to_contain_text("· open findings: 1 block, 2 warn")
    sub = page.locator(".item .sub")
    expect(sub).to_have_count(1)
    color = "e => getComputedStyle(e).color"
    assert status.evaluate(color) != sub.evaluate(color)  # the status's text colour, not muted
    assert not errors


def test_an_empty_list_says_how_to_start_where_a_rows_text_starts(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """An empty list was a bare centred line that never pointed at the composer below it."""
    from playwright.sync_api import expect

    page, errors = open_page(port)
    left = """e => {
      const range = document.createRange();
      range.selectNodeContents([...e.childNodes].find(n => n.nodeType === 3 && n.data.trim()));
      return Math.round(range.getBoundingClientRect().left);
    }"""
    page.goto(f"http://127.0.0.1:{port}/#/")
    empty = page.locator(".list > .empty")
    expect(empty).to_have_text("no sessions yet (describe a task below to start one)")
    assert empty.evaluate(left) == page.locator(".dock .pick > span").first.evaluate(left)
    page.goto(f"http://127.0.0.1:{port}/#/machines")
    expect(empty).to_have_text("no machines yet (describe one below to create it)")
    assert empty.evaluate(left) == page.locator(".card h2").first.evaluate(left)
    assert not errors


def test_the_notifications_button_says_whether_they_are_on(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The bell read "🔔 Notifications" whether the browser had them on, blocked or never asked.

    A click in either state says where its setting lives. Headless Chromium refuses
    notifications, so a stub stands in for a browser that granted them.
    """
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    bell = page.locator(".toolbar").get_by_role("button", name="Notifications blocked")
    expect(bell).to_have_attribute(
        "title", "allow notifications for this page in the browser's site settings"
    )
    bell.click()
    expect(page.locator(".toast.bad")).to_contain_text("notifications are blocked")
    page, granted = open_page(port)
    page.add_init_script(
        "Object.defineProperty(Notification, 'permission', { get: () => 'granted' });"
        " Notification.requestPermission = async () => 'granted';"
    )
    page.goto(f"http://127.0.0.1:{port}/#/")
    page.locator(".toolbar").get_by_role("button", name="Notifications on").click()
    expect(page.locator(".toast")).to_contain_text(
        "notifications are on: the browser's site settings turn them off"
    )
    assert not errors + granted
