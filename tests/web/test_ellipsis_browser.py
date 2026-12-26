"""A web button that asks first or opens a form before it acts ends with an ellipsis."""

from __future__ import annotations

import json
import os
import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pytest

from agent6.sessions import process
from tests import review_helpers
from tests.web import test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import FileChooser, Page, Route

pytestmark = pytest.mark.browser
browser = test_web_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port
dirty_git_port = test_web_browser.dirty_git_port
files_port = test_web_browser.files_port

RUN = {
    "session_id": "run-A",
    "mode": "run",
    "status": "passed",
    "status_label": "passed",
    "status_level": "ok",
    "task": "Merge me",
    "branch": "agent6/run-A",
    "unmerged": True,
}
MACHINES = {
    "machine_files": [
        {
            "name": "fresh",
            "path": "fresh.asm.toml",
            "file_label": "fresh.asm.toml",
            "actions": ["Run"],
        },
        {
            "name": "parked",
            "path": "parked.asm.toml",
            "file_label": "parked.asm.toml",
            "actions": ["Resume", "Restart"],
        },
    ]
}
# Marks the visible, enabled buttons outside a dialog or a message, and returns their labels.
# A setting's key opens its editor: the key is data, not a command, so it is left out.
MARK = """() => {
  const shown = [...document.querySelectorAll('button')].filter(b =>
    !b.closest('dialog, .toast') && !b.matches('.cfg-edit') && !b.disabled
    && b.getClientRects().length && b.innerText.trim());
  shown.forEach((b, i) => { b.dataset.walk = i; });
  return shown.map(b => b.innerText.trim());
}"""
# The page state a click may change.
STATE = """() => ({
  hash: location.hash,
  forms: [...document.querySelectorAll('form')].filter(f => f.getClientRects().length).length,
  composer: document.querySelector('.dock textarea')?.value || '',
})"""
# A click asked first: a question or a form in a dialog, a new form, or work for the composer.
ASKED = f"""before => {{
  const now = ({STATE})(), dialog = [...document.querySelectorAll('dialog[open]')].at(-1);
  return !!dialog && (dialog.getAttribute('role') === 'alertdialog'
      || !!dialog.querySelector('textarea, select, input:not([type=checkbox])'))
    || now.forms > before.forms || now.composer !== before.composer
    || (now.hash !== before.hash && ['', '#/'].includes(now.hash));
}}"""


def _hub(page: Page, tmp_path: pathlib.Path) -> None:
    del tmp_path

    def merge(route: Route) -> None:
        if route.request.method == "GET":
            route.fulfill(json={"same_paths": "", "titles": []})
        else:
            route.fallback()

    page.route("**/api/hub", lambda route: route.fulfill(json={"sessions": [RUN]}))
    page.route("**/api/session/run-A/merge", merge)


def _ended_run(page: Page, tmp_path: pathlib.Path) -> None:
    del page
    review_helpers.reviewed_session(tmp_path)


def _live_run(page: Page, tmp_path: pathlib.Path) -> None:
    del page
    process.write_worker_pid(review_helpers.reviewed_session(tmp_path).session_dir, os.getpid())


def _machines(page: Page, tmp_path: pathlib.Path) -> None:
    del tmp_path
    page.route("**/api/hub", lambda route: route.fulfill(json=MACHINES))


def _nothing(page: Page, tmp_path: pathlib.Path) -> None:
    del page, tmp_path


# The conversation loads its copy buttons separately from the findings card.
_RUN_READY = ".run-app:has(.conv button.s-finding-id) .card-findings .finding button"
PAGES = {
    "hub": ("port", "#/", _hub, ".item .item-actions button"),
    "ended run": ("port", "#/session/review-run", _ended_run, _RUN_READY),
    "live run": ("port", "#/session/review-run", _live_run, _RUN_READY),
    "machines": ("port", "#/machines", _machines, ".machine-files button"),
    "config": ("port", "#/config", _nothing, ".cfg-bar button"),
    "git": ("dirty_git_port", "#/git/worktree", _nothing, ".git-side .gf-acts button"),
    "files": ("files_port", "#/files/WORKTREE/src/tool.py", _nothing, "button.files-blame:enabled"),
}


def _refuse_writes(route: Route) -> None:
    if route.request.method == "GET":
        route.fallback()
    else:
        route.fulfill(status=403, json={"error": "the test refuses every write"})


@pytest.mark.parametrize("name", list(PAGES))
def test_a_button_that_asks_or_opens_a_form_ends_with_an_ellipsis(
    open_page: Callable[[int], tuple[Page, list[str]]],
    request: pytest.FixtureRequest,
    tmp_path: pathlib.Path,
    name: str,
) -> None:
    """Merge asked first and Review filled the composer, and neither label said so.

    Every visible, enabled button of the page is clicked once, with every write refused.
    A click that opens a question or a form, fills the composer or opens a file chooser asks
    first; only such a button ends with "…".
    """
    from playwright.sync_api import TimeoutError as Unanswered

    fixture, hash_, setup, ready = PAGES[name]
    served: int = request.getfixturevalue(fixture)
    page, _ = open_page(served)
    setup(page, tmp_path)
    page.route("**/api/**", _refuse_writes)
    chooser: list[FileChooser] = []

    def chose(opened: FileChooser) -> None:
        chooser.append(opened)

    page.on("filechooser", chose)
    url = f"http://127.0.0.1:{served}/{hash_}"
    # A fresh load forgets what a click remembered: the drawer, the theme, the rail.
    page.add_init_script(
        "for (const k of Object.keys(localStorage))"
        " if (k !== 'a6-token') localStorage.removeItem(k)"
    )

    def load() -> list[str]:
        page.goto("about:blank")
        page.goto(url)
        page.locator(ready).first.wait_for()
        page.evaluate("document.querySelectorAll('details').forEach(d => { d.open = true; })")
        return page.evaluate(MARK)

    labels = load()
    asked: list[tuple[str, bool, bool]] = []
    for at, label in enumerate(labels):
        if page.evaluate(MARK) != labels:
            assert load() == labels, f"{name}: the buttons changed on a fresh load"
        before: dict[str, Any] = page.evaluate(STATE)
        chooser.clear()
        page.locator(f"[data-walk='{at}']").click()
        ellipsis = label.endswith("…")
        try:  # a button ending in "…" gets time for a fetch before its question
            page.wait_for_function(ASKED, arg=before, timeout=3000 if ellipsis else 400)
            asks = True
        except Unanswered:
            asks = bool(chooser)
        asked.append((label, asks, ellipsis))
        page.evaluate("document.querySelectorAll('dialog[open]').forEach(d => d.close())")
        if page.evaluate("location.hash") != before["hash"]:
            load()
    wrong = [label for label, asks, ellipsis in asked if asks != ellipsis]
    assert wrong == [], json.dumps(asked, ensure_ascii=False)
