from __future__ import annotations

import json
import pathlib
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pytest

from agent6 import directive
from agent6.sessions import (
    event_log,
    ipc,
    ipc_requests,
    ipc_steer,
    journal,
    journal_operator,
    journal_tools,
)
from tests import task_runs
from tests.unit import test_git_history
from tests.web import captures, session_logs, test_files_preview_browser, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.browser
browser = test_files_preview_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port
OpenPage = Callable[[int], tuple["Page", list[str]]]


@pytest.mark.parametrize("width", [1280, 390])
def test_run_refusals_follow_the_controls_even_with_more_closed(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, width: int
) -> None:
    """A phone could not hover to read a disabled control's title."""
    from playwright.sync_api import expect

    session = session_logs.write_run(tmp_path, "live", [], live=True)
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": 844 if width == 390 else 800})
    page.goto(f"http://127.0.0.1:{port}/#/session/live")
    review = "the session is still live; its record is not complete"
    live = "the session is still live; stop or let it finish first"
    lines = page.locator(".run-refusals > div")
    expect(lines).to_have_text([f"Review session: {review}", f"Merge, Delete: {live}"])
    expect(lines.last).to_be_in_viewport(ratio=1)
    if width == 390:
        page.locator(".run-more").click()
    bar = page.locator(".actions")
    for label, reason in (("Review session", review), ("Merge…", live), ("Delete…", live)):
        button = bar.get_by_role("button", name=label, exact=True)
        expect(button).to_be_disabled()
        expect(button).to_have_attribute("title", reason)
        expect(button).to_have_accessible_description(re.compile(re.escape(reason)))
        assert button.get_attribute("aria-describedby")
    page.keyboard.press("Escape")
    event_log.EventSink(session / "logs.jsonl").emit(
        journal.SessionStop(execution_id="first", reason="finish_session", last_turn=1)
    )
    expect(bar.locator("button[aria-describedby]")).to_have_text(["Merge…"])
    captures.save(page, "merge-no-ref")
    expect(lines).to_have_text(
        ["Merge: no session branch or chain ref available in this repository"]
    )
    assert not errors


def test_merge_shows_the_selected_refusal_and_drops_hidden_actions(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """Merge's title gives precedence to chain and review errors over missing commits."""
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.set_viewport_size({"width": 390, "height": 844})
    for name in ("merged", "review", "model", "reviewer"):
        rows: list[dict[str, Any]] = []
        if name in {"review", "model"}:
            rows.append({"type": "review.panel", "panel_id": "broken", "target": {}})
        session = session_logs.write_run(tmp_path, name, [*rows, {"type": "session.stop"}])
        manifest: dict[str, Any] = {
            "version": 0,
            "session_id": name,
            "mode": "reviewer" if name == "reviewer" else "run",
            "git_control": "model" if name in {"model", "reviewer"} else "agent6",
        }
        if name == "merged":
            manifest["merged"] = {"into": "checkout", "sha": "abc123", "tip": "t"}
        (session / "manifest.json").write_text(json.dumps(manifest))
        page.goto(f"http://127.0.0.1:{port}/#/session/{name}")
        expect(page.locator(".card-head .kv")).to_contain_text(name)
        lines = page.locator(".run-refusals > div")
        merge = page.locator(".actions button", has_text="Merge…")
        if name == "reviewer":
            expect(merge).to_have_attribute("hidden", "")
            expect(lines).to_have_count(0)
            continue
        if name == "merged":
            reason = "already merged into checkout"
        elif name == "model":
            reason = "the model owns git in this session: no agent6 commit chain"
        else:
            expect(merge).to_have_attribute("title", re.compile("^Cannot read review evidence: "))
            reason = merge.get_attribute("title") or ""
        actions = "Fork, Merge" if name == "model" else "Merge"
        expect(lines).to_have_text([f"{actions}: {reason}"])
        expect(lines).to_be_visible()
        expect(merge).to_have_attribute("title", reason)
        assert lines.evaluate("e => e.scrollWidth <= e.clientWidth")
    assert not errors


def test_stop_after_turn_writes_no_request_until_confirmed(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """Cancel leaves the worker alone; Stop requests the boundary, not an abort."""
    from playwright import sync_api

    session = session_logs.write_run(tmp_path, "live", [], live=True)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/live")
    stop = page.get_by_role("button", name="Stop after turn")
    stop.click()
    question = page.get_by_role("alertdialog", name="Stop after this turn?")
    cancel = question.get_by_role("button", name="Cancel")
    sync_api.expect(cancel).to_be_focused()
    cancel.click()
    assert ipc.read_stop_request(session) is None
    stop.click()
    question.get_by_role("button", name="Stop", exact=True).click()
    sync_api.expect(page.locator("#toasts")).to_contain_text("stops after its current turn")
    assert (ipc.read_stop_request(session) is not None) and not bool(
        (request := ipc.read_stop_request(session)) and request.now
    )
    assert not errors


def test_new_work_offers_only_the_selected_modes_commands(open_page: OpenPage, port: int) -> None:
    from playwright import sync_api

    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    entry = page.locator(".dock textarea")
    names = page.get_by_role("listbox", name="Directives").locator("[role=option] span:first-child")
    mode = page.locator(".dock select").first
    for value, surface in (("run", "start"), ("plan", "plan/ask"), ("ask", "plan/ask")):
        mode.select_option(value)
        entry.fill("/")
        sync_api.expect(names).to_have_text([c.name for c in directive.commands_for(surface)])
        entry.press("Escape")
    assert not errors


def test_directives_fit_a_short_viewport(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The list box fits between the entry and the edge of a short screen."""
    from playwright import sync_api

    session_logs.write_run(tmp_path, "short", [], live=True)
    page, errors = open_page(port)
    page.set_viewport_size({"width": 960, "height": 240})
    page.goto(f"http://127.0.0.1:{port}/#/session/short")
    entry = page.get_by_label("Message to the session")
    entry.fill("/")
    popup = page.get_by_role("listbox", name="Directives")
    sync_api.expect(popup).to_be_in_viewport(ratio=1)
    box, field = popup.bounding_box(), entry.bounding_box()
    assert box and field
    assert box["y"] + box["height"] <= field["y"] or box["y"] >= field["y"] + field["height"]
    assert not errors


def test_arrows_reveal_the_active_directive(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """An active descendant below the scroll box has to scroll into view without taking focus."""
    from playwright import sync_api

    session_logs.write_run(tmp_path, "completion", [], live=True)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/completion")
    entry = page.get_by_label("Message to the session")
    entry.fill("/")
    popup = page.get_by_role("listbox", name="Directives")
    options = popup.get_by_role("option")
    sync_api.expect(options.nth(-2)).to_contain_text("/shells")
    sync_api.expect(options.last).to_contain_text("/help")
    for _ in range(options.count()):
        entry.press("ArrowDown")
    sync_api.expect(options.last).to_have_attribute("aria-selected", "true")
    sync_api.expect(options.last).to_be_in_viewport(ratio=1)
    sync_api.expect(entry).to_be_focused()
    entry.press("ArrowDown")
    sync_api.expect(options.first).to_be_in_viewport(ratio=1)
    assert not errors


def test_more_dismisses_and_uses_the_inline_actions_when_wide(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """Escape, a click outside and a choice close More. Widening needs no second set of buttons."""
    from playwright import sync_api

    session = session_logs.write_run(tmp_path, "more", [], live=True)
    manifest = {"version": 0, "session_id": session.name, "mode": "run"}
    (session / "manifest.json").write_text(json.dumps(manifest))
    page, errors = open_page(port)
    phone: sync_api.ViewportSize = {"width": 390, "height": 640}
    page.set_viewport_size(phone)
    page.goto(f"http://127.0.0.1:{port}/#/session/more")
    bar = page.locator(".run-app .actions")
    more = bar.get_by_text("More", exact=True)
    compact = bar.get_by_role("button", name="Compact context", exact=True)
    more.click()
    sync_api.expect(compact).to_be_visible()
    page.keyboard.press("Escape")
    sync_api.expect(compact).to_be_hidden()
    more.click()
    page.locator(".card-conv h2").click(position={"x": 2, "y": 2})
    sync_api.expect(compact).to_be_hidden()
    more.click()
    compact.click()
    sync_api.expect(compact).to_be_hidden()
    more.click()
    menu = bar.locator('[popover="auto"]:popover-open')
    sync_api.expect(menu).to_be_visible()
    page.set_viewport_size({"width": 1280, "height": 900})
    sync_api.expect(more).to_be_hidden()
    sync_api.expect(menu).to_have_count(0)
    sync_api.expect(compact).to_be_visible()
    sync_api.expect(bar.get_by_text("Compact context", exact=True)).to_have_count(1)
    page.set_viewport_size(phone)
    sync_api.expect(compact).to_be_hidden()
    assert not errors


def test_retire_queues_only_the_chosen_live_task(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """Retiring a selected task queues its full id without stopping or steering the worker."""
    from playwright import sync_api

    run = task_runs.live_graph(tmp_path)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/{run.session_id}")
    tree = page.locator(".card-tasks")
    sync_api.expect(tree).to_contain_text("Check paths")
    sync_api.expect(tree.get_by_role("radio", name=re.compile("Check paths"))).to_have_count(0)
    retire = tree.get_by_role("button", name="Retire task")
    sync_api.expect(retire).to_be_disabled()
    tree.get_by_role("radio", name=re.compile("Link pages")).check()
    retire.click()
    dialog = page.get_by_role("alertdialog", name=re.compile("Retire task 2"))
    sync_api.expect(dialog).to_contain_text("Link pages")
    sync_api.expect(dialog).to_contain_text("obsolete")
    sync_api.expect(dialog.get_by_role("button", name="Cancel")).to_be_focused()
    page.keyboard.press("Escape")
    assert not ipc_requests.drain_requests(run.session_dir)
    retire.click()
    dialog.get_by_role("button", name="Retire task").click()
    sync_api.expect(page.get_by_role("status").filter(has_text="retiring")).to_contain_text(
        "Link pages"
    )
    assert [(r.kind, r.text) for r in ipc_requests.drain_requests(run.session_dir)] == [
        ("retire", "0002")
    ]
    assert not ipc_steer.steer_request_pending(run.session_dir)
    assert ipc.read_stop_request(run.session_dir) is None
    retire.click()
    event_log.EventSink(run.logs_path).emit(
        journal.SessionStop(execution_id="first", reason="finish_session", last_turn=1)
    )
    sync_api.expect(tree.locator('input[type="radio"]')).to_have_count(0)
    dialog.get_by_role("button", name="Retire task").click()
    assert not ipc_requests.drain_requests(run.session_dir)
    sync_api.expect(retire).to_be_hidden()
    assert not errors


def test_the_task_graph_for_a_commit_offers_no_retirement(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    from playwright import sync_api

    run = task_runs.live_graph(tmp_path)
    sha = "a" * 40
    event_log.EventSink(run.logs_path).emit(
        journal_tools.CheckpointCommitted(sha=sha, turn=1, subject="Add index")
    )
    page, errors = open_page(port)
    page.route("**/diff?*", lambda route: route.fulfill(json={"patch": ""}))
    page.goto(f"http://127.0.0.1:{port}/#/session/{run.session_id}")
    commit = page.get_by_role("combobox", name="Commit", exact=True)
    tree = page.locator(".card-tasks")
    tree.get_by_role("radio", name=re.compile("Link pages")).check()
    commit.select_option(sha)
    sync_api.expect(tree).to_contain_text("as of turn 1")
    sync_api.expect(tree.get_by_role("radio")).to_have_count(0)
    sync_api.expect(tree.get_by_role("button", name="Retire task")).to_be_hidden()
    commit.select_option("")
    sync_api.expect(tree.get_by_role("button", name="Retire task")).to_be_disabled()
    assert not errors


def test_a_cumulative_diff_failure_keeps_the_selected_commits_graph(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """Changing diff mode does not replace the selected commit's tasks with the live graph."""
    from playwright import sync_api

    run = task_runs.live_graph(tmp_path)
    sha = "a" * 40
    events = event_log.EventSink(run.logs_path)
    events.emit(journal_tools.CheckpointCommitted(sha=sha, turn=1, subject="Add index"))
    events.emit(journal_operator.GraphUpdate(nodes={}, cursor=None))
    page, errors = open_page(port)
    page.route("**/diff?*", lambda route: route.fulfill(json={"patch": ""}))
    page.route(
        "**/diff?*cumulative=1",
        lambda route: route.fulfill(status=503, json={"error": "Diff unavailable"}),
    )
    page.goto(f"http://127.0.0.1:{port}/#/session/{run.session_id}")
    tree = page.locator(".card-tasks")
    sync_api.expect(tree).to_contain_text("no task graph yet")
    page.get_by_role("combobox", name="Commit", exact=True).select_option(sha)
    sync_api.expect(tree).to_contain_text("as of turn 1")
    sync_api.expect(tree).to_contain_text("Link pages")
    page.get_by_label("cumulative").check()
    sync_api.expect(page.locator(".card-diff")).to_contain_text("Diff unavailable")
    sync_api.expect(tree).to_contain_text("as of turn 1")
    sync_api.expect(tree).to_contain_text("Link pages")
    assert not [e for e in errors if not e.startswith("Failed to load resource")]


def test_the_cumulative_box_stays_set_in_a_session_that_started_with_no_commit(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The page cleared the box, and said that the session has no base to accumulate from."""
    from playwright import sync_api

    test_git_history._git(tmp_path, "init", "-q")
    shas: list[str] = []
    for name in ("first", "second"):
        (tmp_path / f"{name}.txt").write_text(f"{name}\n")
        test_git_history._git(tmp_path, "add", f"{name}.txt")
        test_git_history._git(tmp_path, "commit", "-q", "-m", name)
        shas.append(test_git_history._git(tmp_path, "rev-parse", "HEAD"))
    rows = [{"type": "checkpoint.committed", "sha": sha, "subject": sha[:7]} for sha in shas]
    session = session_logs.write_run(tmp_path, "new-AAA111", rows)
    (session / "manifest.json").write_text(
        json.dumps({"version": 0, "mode": "run", "base_sha": "", "git_control": "agent6"})
    )
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/new-AAA111")
    page.get_by_role("combobox", name="Commit", exact=True).select_option(shas[1])
    card, box = page.locator(".card-diff"), page.get_by_label("cumulative")
    sync_api.expect(card).to_contain_text("+second")
    sync_api.expect(card).not_to_contain_text("+first")
    # The picked commit's stamp moves the box down two lines: the click waits for it.
    sync_api.expect(page.locator(".card-tasks")).to_contain_text(f"as of turn 0 · {shas[1][:7]}")
    box.check()
    sync_api.expect(card).to_contain_text("+first")
    sync_api.expect(card).to_contain_text("+second")
    sync_api.expect(box).to_be_checked()
    sync_api.expect(page.locator("#toasts")).to_be_empty()
    assert not errors


def test_stop_palette_label_has_no_icon_spacing(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    session_logs.write_run(tmp_path, "live", [], live=True)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/live")
    page.get_by_role("button", name="Stop now…").wait_for()
    page.keyboard.press("Control+K")
    page.keyboard.type(">")
    option = page.get_by_role("option", name=re.compile("Stop now"))
    assert option.locator("span").first.text_content() == "Stop now…"
    assert not errors


_STOPS = {
    "stopped": "live stopped",
    "killed": "live did not answer within 5s: its worker killed, and resume continues it",
    "requested": "live stop requested",
    "after_turn": "live stops after its current turn",
    "dead": "live did not answer within 5s and nothing of it is left to signal; it reads dead",
    "children_stopped": "live is already passed; its 1 live child stopped",
    "not_live": "live is already passed; nothing to stop",
    "failed": "could not write the stop request for live: disk full",
}


@pytest.mark.parametrize("way", ["button", "typed"])
@pytest.mark.parametrize("how", _STOPS)
def test_the_page_says_what_a_stop_did(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, how: str, way: str
) -> None:
    """A worker that was killed or left nothing to signal ended without a word on the page.

    The page's own stream announces a stop that the session answered, so its reply adds nothing.
    """
    from playwright import sync_api

    session_logs.write_run(tmp_path, "live", [], live=True)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/live")
    ok, said = how not in {"not_live", "failed"}, _STOPS[how]
    reply = {"ok": ok, "message" if ok else "error": said, "how": how}
    page.route(
        "**/api/session/live/stop",
        lambda route: route.fulfill(json=reply, status=200 if ok else 422),
    )
    entry = page.locator(".composer textarea")
    with page.expect_response("**/api/session/live/stop"):
        if way == "button":
            page.get_by_role("button", name="Stop now…").click()
            question = page.get_by_role("alertdialog", name="Stop this session?")
            question.get_by_role("button", name="Stop now", exact=True).click()
        else:
            entry.fill("/stop")
            entry.press("Escape")
            entry.press("Enter")
    toasts = page.locator("#toasts .toast")
    if how == "stopped":
        page.wait_for_timeout(300)
        sync_api.expect(toasts).to_have_count(0)
    else:
        sync_api.expect(toasts).to_have_text([re.compile(re.escape(said))])
        sync_api.expect(page.locator("#toasts .toast.bad")).to_have_count(0 if ok else 1)
    if way == "typed":  # a line that did nothing stays to be sent again
        sync_api.expect(entry).to_have_value("" if ok else "/stop")
    assert [e for e in errors if "422" not in e] == []


def test_background_button_tracks_the_foreground_call(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    import os

    from playwright import sync_api

    from agent6.sessions import process

    session = session_logs.write_run(tmp_path, "move", [], live=True)
    (session / "manifest.json").write_text(
        json.dumps({"version": 0, "session_id": "move", "mode": "run"})
    )
    process.write_worker_pid(session, os.getpid(), "e")
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/move")
    button = page.get_by_role("button", name="Background command", exact=True)
    note = page.get_by_text("Background requested for the running command.", exact=True)
    for call in (1, 2):
        command = ipc.ForegroundCommand(execution="e", call_id=call)
        command.publish(session)
        if call == 2:
            note.evaluate_all("notes => notes.forEach(n => n.remove())")
            page.set_viewport_size({"width": 390, "height": 640})
            page.locator(".actions").get_by_text("More", exact=True).click()
        sync_api.expect(button).to_be_visible()
        with page.expect_response("**/move/steer") as posted:
            button.click()
        assert posted.value.request.post_data_json == {
            "text": "/background",
            "foreground_target": command.target,
        }
        sync_api.expect(note).to_be_visible()
        assert command.pending(session)
        command.withdraw(session)
        sync_api.expect(button).to_be_hidden()
    page.set_viewport_size({"width": 1280, "height": 900})
    old = ipc.ForegroundCommand(execution="e", call_id=3)
    new = ipc.ForegroundCommand(execution="e", call_id=4)
    old.publish(session)

    def replace_before_delivery(route: sync_api.Route) -> None:
        old.withdraw(session)
        new.publish(session)
        route.continue_()

    page.route("**/move/steer", replace_before_delivery)
    button.click()
    sync_api.expect(
        page.get_by_text("No foreground command can move to the background.", exact=True)
    ).to_be_visible()
    assert not new.pending(session)
    assert [e for e in errors if "422" not in e] == []  # the stale click
