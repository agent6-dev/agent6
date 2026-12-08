from __future__ import annotations

import html
import json
import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest

from tests.web import (
    test_files_edit,
    test_files_preview_browser,
    test_preview_answers,
    test_web_browser,
)

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.browser
served = test_files_edit.served
browser = test_files_preview_browser.browser
open_page = test_web_browser.open_page


@pytest.mark.parametrize("scripts", [False, True])
def test_only_the_confirmed_form_answers_are_written(
    served: tuple[pathlib.Path, int],
    open_page: Callable[[int], tuple[Page, list[str]]],
    scripts: bool,
) -> None:
    """The form proposes a sibling file with scripts off or on; Save checks its displayed digest."""
    from playwright import sync_api

    repo, port = served
    (repo / "survey.html").write_text(
        '<h1>Book survey</h1><form method="post"><input name="pick" value="A">'
        '<input name="pick" value="B"><button>Submit answers</button></form>'
    )
    answers = repo / "survey.answers.json"
    page, _errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/files/WORKTREE/survey.html")
    page.get_by_role("button", name="Preview", exact=True).click()
    iframe = page.locator(".files-preview iframe")
    if scripts:
        page.get_by_role("button", name="Run scripts…", exact=True).click()
        page.get_by_role("alertdialog").get_by_role(
            "button", name="Run scripts", exact=True
        ).click()
        sync_api.expect(iframe).to_have_attribute("sandbox", "allow-forms allow-scripts")
    submit = iframe.content_frame.get_by_role("button", name="Submit answers")
    submit.click()
    dialog = page.get_by_role("dialog", name="Save form answers?")
    sync_api.expect(dialog).to_contain_text("Create survey.answers.json (20 bytes)")
    assert not answers.exists()
    dialog.get_by_role("button", name="Cancel", exact=True).click()
    assert not answers.exists()
    submit.click()
    with page.expect_response("**/api/files/text") as saving:
        dialog.get_by_role("button", name="Save", exact=True).click()
    assert saving.value.ok
    assert json.loads(answers.read_text()) == {"pick": ["A", "B"]}
    submit.click()
    sync_api.expect(dialog).to_contain_text("Replace survey.answers.json (20 bytes)")
    answers.write_text("changed after submit")
    dialog.get_by_role("button", name="Save", exact=True).click()
    sync_api.expect(dialog.locator(".err[role=status]")).to_contain_text("file changed on disk")
    assert answers.read_text() == "changed after submit"


def test_a_saved_answers_file_shows_in_the_tree_at_once(
    served: tuple[pathlib.Path, int], open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """The tree listed a saved answers file only after Refresh; the preview stays open."""
    from playwright import sync_api

    repo, port = served
    (repo / "plans").mkdir()
    (repo / "plans" / "tree.html").write_text(
        '<form method="post"><input type="checkbox" name="t" value="1" checked>'
        "<button>Send</button></form>"
    )
    page, _errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/files/WORKTREE/plans/tree.html")
    page.get_by_role("button", name="Preview", exact=True).click()
    iframe = page.locator(".files-preview iframe")
    iframe.content_frame.get_by_role("button", name="Send").click()
    page.get_by_role("dialog", name="Save form answers?").get_by_role(
        "button", name="Save", exact=True
    ).click()
    sync_api.expect(page.locator(".gf[data-path='plans/tree.answers.json']")).to_be_visible()
    assert json.loads((repo / "plans" / "tree.answers.json").read_text()) == {"t": "1"}
    sync_api.expect(iframe.content_frame.get_by_role("button", name="Send")).to_be_visible()


def test_a_send_keeps_what_was_typed_through_cancel_and_save(
    served: tuple[pathlib.Path, int], open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """Every Send reloaded the page, so Cancel and Save both wiped what was ticked and typed."""
    from playwright import sync_api

    repo, port = served
    (repo / "kept.html").write_text(
        '<form method="post"><input type="checkbox" name="t" value="1" aria-label="Tick">'
        '<textarea name="note" aria-label="Note"></textarea><button>Send</button></form>'
    )
    page, _errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/files/WORKTREE/kept.html")
    page.get_by_role("button", name="Preview", exact=True).click()
    inside = page.locator(".files-preview iframe").content_frame
    tick, note = inside.get_by_label("Tick"), inside.get_by_label("Note")
    tick.check()
    note.click()
    note.fill("typed")
    dialog = page.get_by_role("dialog", name="Save form answers?")
    for choice in ("Cancel", "Save"):
        inside.get_by_role("button", name="Send").click()
        dialog.get_by_role("button", name=choice, exact=True).click()
        sync_api.expect(dialog).to_be_hidden()
        sync_api.expect(tick).to_be_checked()
        sync_api.expect(note).to_have_value("typed")
    assert json.loads((repo / "kept.answers.json").read_text()) == {"t": "1", "note": "typed"}


def test_the_save_dialog_lists_the_fields_written_and_removed(
    served: tuple[pathlib.Path, int], open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """A second form's Save removed the first form's saved answers unseen; names show as text."""
    from playwright import sync_api

    repo, port = served
    hostile = "<b>" + "x" * 70 + "</b>"
    names = [hostile, *(f"f{n}" for n in range(24))]
    fields = "".join(f'<input type="hidden" name="{html.escape(n)}" value="1">' for n in names)
    (repo / "two.html").write_text(f'<form method="post">{fields}<button>Send</button></form>')
    (repo / "two.answers.json").write_text(json.dumps({"kept": "1", "f0": "0"}))
    page, _errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/files/WORKTREE/two.html")
    page.get_by_role("button", name="Preview", exact=True).click()
    page.locator(".files-preview iframe").content_frame.get_by_role("button", name="Send").click()
    dialog = page.get_by_role("dialog", name="Save form answers?")
    written, removed = dialog.locator("ul").nth(0), dialog.locator("ul").nth(1)
    sync_api.expect(written.locator("li")).to_have_count(21)
    sync_api.expect(written.locator("li").first).to_have_text(hostile[:59] + "…")
    sync_api.expect(written.locator("li").last).to_have_text("and 5 more")
    sync_api.expect(removed.locator("li")).to_have_text(["kept"])
    sync_api.expect(dialog.locator("b")).to_have_count(0)


def test_a_save_offers_to_tell_the_live_session_what_it_saved(
    served: tuple[pathlib.Path, int], open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """A Save could not tell the session working in this checkout; with none, no action shows."""
    from playwright import sync_api

    repo, port = served
    (repo / "plans").mkdir()
    (repo / "plans" / "tell.html").write_text(
        '<form method="post"><input type="hidden" name="t" value="1"><button>Send</button></form>'
    )
    page, _errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/files/WORKTREE/plans/tell.html")
    page.get_by_role("button", name="Preview", exact=True).click()
    send = page.locator(".files-preview iframe").content_frame.get_by_role("button", name="Send")
    dialog = page.get_by_role("dialog", name="Save form answers?")
    saved = page.locator(".toast", has_text="Saved plans/tell.answers.json")
    send.click()
    dialog.get_by_role("button", name="Save", exact=True).click()
    sync_api.expect(saved).to_be_visible()
    sync_api.expect(saved.get_by_role("button")).to_have_count(0)
    saved.evaluate("toast => toast.remove()")
    test_preview_answers.live_run(repo, "here-run-AAAAAA")
    send.click()
    dialog.get_by_role("button", name="Save", exact=True).click()
    with page.expect_request("**/api/session/here-run-AAAAAA/steer") as told:
        saved.get_by_role("button", name="Tell here-run-AAAAAA").click()
    assert told.value.post_data_json == {
        "text": "Saved form answers from plans/tell.html to plans/tell.answers.json."
    }
