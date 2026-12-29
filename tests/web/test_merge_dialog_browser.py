# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The web's merge dialog: a field for each commit's title, on a real run and a real merge."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest

from agent6.app import merge_plan
from tests.unit import test_merge_titles as titles_env
from tests.web import captures, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page, Request

    type Open = Callable[[int], tuple[Page, list[str]]]

pytestmark = pytest.mark.browser
open_page = test_web_browser.open_page
port = test_web_browser.port

EXPLANATION = (
    "Merges this session's branch into its base using your git.merge_method, as "
    "agent6 sessions merge does. If the base is checked out, its files are updated too; "
    "a file with uncommitted changes keeps them. No checkout switches branch."
)


def _dialog(open_page: Open, port: int, where: str = "") -> tuple[Page, Locator, list[object]]:
    """Open the merge dialog, and record the body of each merge the page posts."""
    page, _errors = open_page(port)
    sent: list[object] = []

    def record(request: Request) -> None:
        if request.method == "POST" and request.url.endswith("/merge"):
            sent.append(json.loads(request.post_data or "null"))

    page.on("request", record)
    page.goto(f"http://127.0.0.1:{port}/#/{where}")
    page.get_by_role("button", name="Merge…").first.click()
    dialog = page.get_by_role("alertdialog")
    dialog.wait_for()
    return page, dialog, sent


@pytest.mark.parametrize("where", ["", f"session/{titles_env.SID}"])
def test_a_typed_title_reaches_its_own_commit(
    open_page: Open, port: int, tmp_path: pathlib.Path, where: str
) -> None:
    """`n`, `q` and the arrows edit a field; Enter there and a pasted line break do nothing."""
    from playwright.sync_api import expect

    titles_env._run(tmp_path)
    page, dialog, sent = _dialog(open_page, port, where)
    assert EXPLANATION in dialog.inner_text()
    for number, title in enumerate(titles_env._titles(tmp_path), 1):
        expect(dialog.get_by_label(f"Commit title {number}")).to_have_value(title or "")
    expect(dialog.get_by_role("button", name="Cancel")).to_be_focused()
    field = dialog.get_by_label("Commit title 2")
    field.fill("")
    field.press_sequentially("nq in")
    field.press("ArrowLeft")
    field.press("End")
    page.evaluate("document.execCommand('insertText', false, ' the\\nCLI')")
    field.press("Enter")
    expect(dialog).to_be_visible()
    typed = field.input_value()
    assert typed.startswith("nq in the") and "\n" not in typed
    captures.save(page, "merge-dialog-typed")
    dialog.get_by_role("button", name="Merge", exact=True).click()
    result = page.locator(".toast").first
    expect(result).to_contain_text("merged")
    captures.save(page, "merge-result")
    expect(result.get_by_role("button", name="Dismiss")).to_be_visible()
    assert sent == [{"titles": ["", typed, ""]}]
    assert titles_env._messages(tmp_path) == [
        "Add the parser\n\nAdd the parser is in place",
        f"{typed}\n\nWire it into the CLI is in place",
        "The test suite fails\n\n- agent6 turn: notes.md",
    ]


def test_an_untouched_dialog_sends_no_title(
    open_page: Open, port: int, tmp_path: pathlib.Path
) -> None:
    """An emptied field and one typed back to its own title keep the commits' titles too."""
    from playwright.sync_api import expect

    titles_env._run(tmp_path)
    own = titles_env._titles(tmp_path)
    page, dialog, sent = _dialog(open_page, port)
    dialog.get_by_label("Commit title 1").fill("  ")
    dialog.get_by_label("Commit title 2").fill("changed")
    dialog.get_by_label("Commit title 2").fill(own[1] or "")
    dialog.get_by_role("button", name="Merge", exact=True).click()
    expect(page.locator(".toast").first).to_contain_text("merged")
    assert sent == [{}]
    assert [m.partition("\n")[0] for m in titles_env._messages(tmp_path)] == list(own)


def test_the_session_switcher_opens_the_same_dialog_and_enter_cancels_it(
    open_page: Open, port: int, tmp_path: pathlib.Path
) -> None:
    from playwright.sync_api import expect

    titles_env._run(tmp_path, method="squash")
    page, _errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    page.locator(".item").first.wait_for()
    page.keyboard.press("Control+k")
    page.get_by_role("dialog").get_by_role("button", name="Merge…").click()
    dialog = page.get_by_role("alertdialog")
    expect(dialog.get_by_label("Commit title", exact=True)).to_have_value("The test suite fails")
    assert EXPLANATION in dialog.inner_text()
    page.keyboard.press("Enter")
    expect(dialog).to_have_count(0)
    assert titles_env._messages(tmp_path) == []


@pytest.mark.parametrize(
    ("method", "line"),
    [
        ("tasks", "The model writes each title at the merge."),
        ("squash", "The model writes the title at the merge."),
    ],
)
def test_the_fields_are_empty_where_a_model_writes_the_titles(
    open_page: Open,
    port: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    line: str,
) -> None:
    from playwright.sync_api import expect

    titles_env._run(tmp_path, style="model", method=method)

    def merge(*_args: object, **_kw: object) -> object:
        return merge_plan.MergeEnd(0), "merged"

    monkeypatch.setattr(merge_plan, "merge_session_dir", merge)
    _page, dialog, sent = _dialog(open_page, port)
    expect(dialog.get_by_text(line, exact=True)).to_be_visible()
    fields = dialog.locator("input")
    count = 3 if method == "tasks" else 1
    expect(fields).to_have_count(count)
    assert fields.evaluate_all("all => all.map(f => f.value)") == [""] * count
    fields.last.fill("Mine")
    dialog.get_by_role("button", name="Merge", exact=True).click()
    expect(dialog).to_have_count(0)
    assert sent == [{"titles": [""] * (count - 1) + ["Mine"]}]


def test_a_fast_forward_shows_the_same_paths_note_but_no_field(
    open_page: Open, port: int, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from playwright.sync_api import expect

    titles_env._run(tmp_path, method="ff_only")
    same = "unmerged sessions that changed some of the same paths: r2 (parser.py)"

    def same_paths_note(_cwd: pathlib.Path, _session_dir: pathlib.Path) -> str:
        return same

    monkeypatch.setattr(merge_plan, "same_paths_note", same_paths_note)
    page, dialog, _sent = _dialog(open_page, port)
    captures.save(page, "merge-dialog-same-paths")
    assert f"{EXPLANATION}\n\n{same}" in dialog.inner_text()
    expect(dialog.locator("input, label")).to_have_count(0)


@pytest.mark.parametrize("width", [390, 1440])
def test_the_buttons_stay_in_view_under_many_fields(
    open_page: Open,
    port: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    width: int,
) -> None:
    """The dialog opens at its question, scrolls its fields and hides none under the buttons."""
    from playwright.sync_api import expect

    titles_env._run(tmp_path)
    many = tuple(f"Title {number}" for number in range(30))

    def merge_preview(*_args: object, **_kw: object) -> merge_plan.MergePreview:
        return merge_plan.MergePreview(many)

    monkeypatch.setattr(merge_plan, "merge_preview", merge_preview)
    page, dialog, _sent = _dialog(open_page, port)
    page.set_viewport_size({"width": width, "height": 700})
    assert dialog.evaluate("d => d.scrollTop") == 0
    merge = dialog.get_by_role("button", name="Merge", exact=True)
    expect(merge).to_be_in_viewport(ratio=1)
    for number in (15, 30, 2):
        field = dialog.get_by_label(f"Commit title {number}", exact=True)
        field.focus()
        expect(merge).to_be_in_viewport(ratio=1)
        assert field.evaluate(
            "f => { const r = f.getBoundingClientRect();"
            " return document.elementFromPoint(r.left + 9, r.top + 2) === f"
            " && document.elementFromPoint(r.left + 9, r.bottom - 2) === f; }"
        ), number
    captures.save(page, "merge-dialog-many")


@pytest.mark.parametrize("where", ["", f"session/{titles_env.SID}"])
@pytest.mark.parametrize("close", ["Cancel", "Escape"])
def test_a_merge_that_cannot_happen_says_why_and_offers_no_merge(
    open_page: Open, port: int, tmp_path: pathlib.Path, where: str, close: str
) -> None:
    """The dialog asked `Merge session ID?` and gave the reason in a toast after the click."""
    from playwright.sync_api import expect

    titles_env._run(tmp_path)
    titles_env._conflict(tmp_path)
    page, dialog, sent = _dialog(open_page, port, where)
    expect(dialog).to_have_accessible_name(f"Session {titles_env.SID} cannot be merged")
    expect(dialog).to_contain_text("hit conflicts in parser.py")
    expect(dialog).to_contain_text("Resolve them by hand:")
    expect(dialog.get_by_role("button")).to_have_count(2)  # Close and Cancel
    cancel = dialog.get_by_role("button", name="Cancel")
    expect(cancel).to_be_focused()
    expect(dialog.locator("input, label")).to_have_count(0)
    captures.save(page, "merge-dialog-refused")
    if close == "Cancel":
        cancel.click()
    else:
        page.keyboard.press("Escape")
    expect(dialog).to_have_count(0)
    assert sent == []


def test_a_conflict_in_a_worktree_offers_the_resume_before_any_merge(
    open_page: Open, port: int, tmp_path: pathlib.Path
) -> None:
    """The page asked to merge first, and offered the resume that resolves it after the click."""
    from playwright.sync_api import Route, expect

    titles_env._run(tmp_path)
    titles_env._worktree_conflict(tmp_path)
    page, dialog, sent = _dialog(open_page, port)
    resumes: list[object] = []

    def resume(route: Route) -> None:
        resumes.append(route.request.post_data_json)
        route.fulfill(json={"ok": True, "message": "resuming"})

    page.route(f"**/api/session/{titles_env.SID}/resume", resume)
    expect(dialog).to_have_accessible_name(f"Merge conflict in session {titles_env.SID}")
    expect(dialog).to_contain_text("hit conflicts in parser.py")
    expect(dialog.get_by_role("button", name="Merge", exact=True)).to_have_count(0)
    captures.save(page, "merge-dialog-conflict")
    dialog.get_by_role("button", name="Resume and resolve").click()
    expect(page.locator("#toasts")).to_contain_text(
        f"resuming {titles_env.SID} with main merged in"
    )
    assert (resumes, sent) == ([{"merge": "main"}], [])
