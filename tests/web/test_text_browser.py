from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest

from tests.unit import test_git_history
from tests.web import captures, geometry, session_logs, test_files_preview_browser, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.browser
browser = test_files_preview_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port
git_port = test_web_browser.git_port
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


@pytest.mark.parametrize("width", [320, 390])
def test_task_note_keeps_the_parent_mark_on_its_own_line(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, width: int
) -> None:
    """The task title's normal whitespace joined the parent mark to the harness line."""
    from playwright.sync_api import expect

    node = {
        "title": "Check",
        "status": "skipped",
        "parent_id": None,
        "children": (),
        "notes": "harness line\nparent mark",
    }
    session_logs.write_run(
        tmp_path, "tasks", [{"type": "graph.update", "nodes": {"0001": node}, "cursor": None}]
    )
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(f"http://127.0.0.1:{port}/#/session/tasks")
    page.get_by_role("button", name="Widgets").click()
    page.get_by_role("button", name="Task graph").click()
    note = page.locator(".tree .task > .muted")
    expect(note).to_be_visible()
    assert page.context.browser
    captures.save(page, "tasks-" + page.context.browser.browser_type.name)
    bottom, top = note.evaluate(
        r"""e => {
          const text = e.firstChild, newline = text.data.indexOf('\n');
          const line = new Range(), mark = new Range();
          line.setStart(text, 0); line.setEnd(text, newline);
          mark.setStart(text, newline + 1); mark.setEnd(text, text.length);
          return [line.getBoundingClientRect().bottom, mark.getBoundingClientRect().top];
        }"""
    )
    assert top >= bottom
    assert not errors


@pytest.mark.parametrize("width", [320, 390])
def test_file_header_centres_button_labels(open_page: OpenPage, git_port: int, width: int) -> None:
    """The file header's Refresh label sat against the top of its button."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(f"http://127.0.0.1:{git_port}/#/files/WORKTREE/b.txt")
    head = page.locator(".files-head")
    expect(head.get_by_role("button", name="Edit…")).to_be_visible()
    back = head.locator(".files-back")
    expect(back).to_be_visible()
    assert page.context.browser
    captures.save(page, "files-" + page.context.browser.browser_type.name)
    offsets = {}
    for label in ("Refresh", "Edit…"):
        button = head.get_by_role("button", name=label, exact=True)
        height, offset = button.evaluate(
            """e => {
              const range = new Range(); range.selectNodeContents(e);
              const text = range.getBoundingClientRect(), box = e.getBoundingClientRect();
              return [box.height, (text.top + text.bottom - box.top - box.bottom) / 2];
            }"""
        )
        assert height == back.evaluate("e => e.getBoundingClientRect().height")
        offsets[label] = offset
    assert offsets == pytest.approx({"Refresh": 0, "Edit…": 0}, abs=1)
    back.click()
    expect(page.locator(".files-tree")).to_be_visible()
    assert not errors


@pytest.mark.parametrize("width", [320, 390])
def test_tool_detail_clears_the_command_underline(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, width: int
) -> None:
    """The opened command's dotted underline ran against its recorded arguments."""
    from playwright.sync_api import expect

    session_logs.write_run(
        tmp_path,
        "tools",
        [
            {"type": "tool.call", "name": "run_command", "args_preview": {"argv": ["ls", "src"]}},
            {"type": "tool.result", "name": "run_command", "ok": True, "summary": "one\ntwo"},
        ],
    )
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(f"http://127.0.0.1:{port}/#/session/tools")
    page.get_by_role("button", name="Widgets").click()
    page.get_by_role("button", name="Tool calls").click()
    page.locator(".calls summary").click()
    line = page.locator(".call-line")
    command = line.get_by_role("button", name="ls src")
    command.hover()
    expect(command).to_have_css("text-decoration-style", "dotted")
    detail = page.locator(".call-full")
    expect(detail).to_contain_text("one\ntwo")
    assert page.context.browser
    captures.save(page, "tools-" + page.context.browser.browser_type.name)
    above, below = geometry.boxes(line, detail)
    assert below["y"] > above["y"] + above["height"]
    assert not errors
