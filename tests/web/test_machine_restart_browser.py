# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A machine's open page follows the run that `machine run --restart` puts in its place."""

from __future__ import annotations

import json
import pathlib
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pytest

from agent6 import paths
from agent6.sessions import ipc_approvals, process
from agent6.ui.web import sse
from tests.web import test_files_preview_browser, test_machine_browser, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.browser
browser = test_files_preview_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port

OpenPage = Callable[[int], tuple["Page", list[str]]]
APPROVAL = {
    "type": "approval.prompt",
    "id": "approval-1",
    "prompt": "Allow run_command: make",
    "scope": "command",
    "answers": ["yes", "no"],
}
END = {
    "type": "machine.end",
    "ts": test_machine_browser.TS,
    "status": "failed",
    "reason": "gave up",
    "state": "done",
    "transitions": 0,
}


def _move_away(machine: pathlib.Path) -> None:
    """Archive the instance, as a restart does first."""
    machine.rename(machine.parent.parent / f"{machine.name}.archived-20261113T100000000000Z")


def _next_run(root: pathlib.Path, machine: pathlib.Path, *log: dict[str, Any]) -> None:
    """Put a live run under the machine's name, its agent state `work` logging these rows."""
    talk = [*test_machine_browser._talk(1), *log]
    fresh = test_machine_browser._machine(
        root, "next", test_machine_browser.LOOP, [], talk, alive=True
    )
    fresh.rename(machine)


def _heard(page: Page) -> Callable[[], list[str]]:
    """Record each text that a message or the line of a lost stream shows, from the page's start."""
    page.add_init_script("""window.heard = [];
      new MutationObserver(() => {
        for (const {textContent: text} of document.querySelectorAll('.toast, .stale'))
          if (text && text !== window.heard.at(-1)) window.heard.push(text);
      }).observe(document, {childList: true, subtree: true, characterData: true});""")
    return lambda: page.evaluate("window.heard")


def _until(holds: Callable[[], bool]) -> None:
    """Wait for something the page does not show."""
    deadline = time.monotonic() + 10
    while not holds():
        assert time.monotonic() < deadline
        time.sleep(0.05)


@pytest.mark.parametrize("width", [390, 1440], ids=["phone", "desktop"])
def test_an_ended_machines_page_follows_its_next_run(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, width: int
) -> None:
    """The page read `ok` through the machine's next run, until a reload.

    The page is that run's front-end too: with none in its dir, the machine denies each approval.
    """
    from playwright.sync_api import expect

    test_machine_browser._ended(tmp_path)
    machine = paths.state_dir(tmp_path) / "machines" / "ended"
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(f"http://127.0.0.1:{port}/#/machine/ended")
    pill = page.locator(".machine-grid .pill")
    expect(pill).to_have_text("ok")
    entry = page.get_by_role("textbox", name="Message to the machine")
    expect(entry).to_be_hidden()
    expect(page.locator(".conv .ci").last).to_contain_text("Step 2")
    _until(lambda: process.frontend_is_live(machine))

    _move_away(machine)
    _next_run(tmp_path, machine, APPROVAL)
    expect(pill).to_contain_text("waiting")
    expect(page.locator(".machine-grid")).to_contain_text("no transitions yet")
    expect(page.locator(".conv .ci").last).to_contain_text("Step 0")
    expect(entry).to_be_editable()
    assert process.frontend_is_live(machine)
    page.get_by_role("button", name="Allow", exact=True).click()
    state = machine / "states" / "0000-work"
    _until(lambda: ipc_approvals.answer_written(state, "approval-1"))

    process.clear_worker_pid(machine)
    with (machine / "journal.jsonl").open("a", encoding="utf-8") as journal:
        journal.write(json.dumps(END) + "\n")
    expect(pill).to_have_text("failed · gave up")
    expect(page.locator(".toast.bad")).to_contain_text("ended ended: failed (gave up)")
    assert not errors


def test_two_pages_on_a_machine_claim_its_next_run(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The first page left no claim for the second to make, as the server counted both already."""
    from playwright.sync_api import expect

    test_machine_browser._ended(tmp_path)
    machine = paths.state_dir(tmp_path) / "machines" / "ended"
    pills = []
    for _ in range(2):
        page, _errors = open_page(port)
        # The pill reads `ok` before the stream opens; the stream answers once the page is counted.
        with page.expect_response("**/api/machine/ended/events"):
            page.goto(f"http://127.0.0.1:{port}/#/machine/ended")
        pills.append(page.locator(".machine-grid .pill"))
        expect(pills[-1]).to_have_text("ok")
    _move_away(machine)
    _next_run(tmp_path, machine)
    for pill in pills:
        expect(pill).to_have_text("running")
    assert process.frontend_is_live(machine)


@pytest.mark.parametrize("name", ["ended", "working"])
def test_leaving_a_machines_page_closes_its_stream(
    open_page: OpenPage,
    port: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    """A machine whose page has gone has no front-end to ask."""
    from playwright.sync_api import expect

    monkeypatch.setattr(sse, "HEARTBEAT_S", 0.5)
    test_machine_browser._ended(tmp_path)
    machines = paths.state_dir(tmp_path) / "machines"
    _next_run(tmp_path, machines / "working")
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/machine/{name}")
    expect(page.locator(".machine-grid .pill")).to_be_visible()
    _until(lambda: process.frontend_is_live(machines / name))
    page.wait_for_timeout(1500)  # past the first frames and a heartbeat
    assert process.frontend_is_live(machines / name)
    page.goto(f"http://127.0.0.1:{port}/#/machines")
    expect(page.get_by_role("button", name="Create machine")).to_be_visible()
    _until(lambda: not process.frontend_is_live(machines / name))
    assert not errors


@pytest.mark.parametrize("was", ["ended", "stopped"])
def test_a_restart_shows_no_error_and_the_page_goes_on(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, was: str
) -> None:
    """The page said `machine file not found` and stopped there.

    A restart empties the name while it checks the next run, then writes the machine file before
    the journal. A machine read then has no worker and no end: a stop that never was.
    """
    from playwright.sync_api import expect

    if was == "ended":
        test_machine_browser._ended(tmp_path)
    else:
        step = test_machine_browser._step(0, "work", "ok", "check", test_machine_browser.AGENT)
        spec, talk = test_machine_browser.LOOP, test_machine_browser._talk(1)
        test_machine_browser._machine(tmp_path, was, spec, [step], talk)
    machine = paths.state_dir(tmp_path) / "machines" / was
    page, errors = open_page(port)
    heard = _heard(page)
    page.goto(f"http://127.0.0.1:{port}/#/machine/{was}")
    pill = page.locator(".machine-grid .pill")
    expect(pill).to_have_text("ok" if was == "ended" else "stopped")
    _until(lambda: process.frontend_is_live(machine))

    _next_run(tmp_path, machine.with_name("checked"))
    _move_away(machine)
    page.wait_for_timeout(2500)
    machine.mkdir()
    for part in sorted(machine.with_name("checked").iterdir(), key=lambda p: p.suffix == ".jsonl"):
        part.rename(machine / part.name)
        page.wait_for_timeout(600)  # past a read
    expect(pill).to_have_text("running")
    assert process.frontend_is_live(machine)
    assert heard() == []
    # The conversation's own read meets the empty name, and the page keeps what it shows.
    assert [e for e in errors if not e.startswith("Failed to load resource")] == []


def test_a_machine_that_is_gone_says_so_once_and_its_page_goes_on_when_it_is_back(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused restart leaves no run under the name, and the page had stopped for good."""
    from playwright.sync_api import expect

    monkeypatch.setattr(sse, "_RESTART_GAP_S", 1.0)
    test_machine_browser._ended(tmp_path)
    machine = paths.state_dir(tmp_path) / "machines" / "ended"
    page, _errors = open_page(port)
    heard = _heard(page)
    page.goto(f"http://127.0.0.1:{port}/#/machine/ended")
    pill, line = page.locator(".machine-grid .pill"), page.locator("#view > .stale")
    expect(pill).to_have_text("ok")
    _until(lambda: process.frontend_is_live(machine))
    _move_away(machine)
    expect(line).to_contain_text("no machine 'ended' · not updated since ")
    page.wait_for_timeout(4000)  # past two more tries
    first, last = heard()
    assert first.startswith("machine file not found: ")
    assert last == line.text_content()
    expect(pill).to_have_text("ok")
    _next_run(tmp_path, machine)
    expect(pill).to_have_text("running")
    expect(line).to_have_text("")
    expect(page.locator(".toast")).to_have_count(0)
