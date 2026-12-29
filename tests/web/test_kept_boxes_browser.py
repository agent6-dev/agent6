# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A box that holds typed text or the focus outlives what it was typed for, and says why."""

from __future__ import annotations

import json
import os
import pathlib
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from urllib import parse

import pytest

from agent6 import child_records, paths
from agent6.sessions import (
    child_dispatch,
    ipc,
    ipc_questions,
    ipc_steer,
    layout,
    process,
)
from tests.web import (
    captures,
    session_logs,
    test_children_browser,
    test_copy_browser,
    test_machine_browser,
    test_web_browser,
)

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page, Route

pytestmark = pytest.mark.browser
browser = test_web_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port
family = test_children_browser.family

OpenPage = Callable[[int], tuple["Page", list[str]]]
ENDED = "not sent: this session has ended"
CHILD = test_children_browser.CHILD
append = test_children_browser.append


def _ask(number: int, text: str, *options: str, wait: bool = True) -> dict[str, Any]:
    """Return a `question.prompt` row for one question."""
    return {
        "type": "question.prompt",
        "id": f"question-{number}",
        "questions": [{"question": text, "options": list(options)}],
        "wait": wait,
    }


def _answer(number: int, text: str, source: str = "frontend") -> dict[str, Any]:
    """Return the `question.answer` row a surface's answer leaves."""
    return {
        "type": "question.answer",
        "id": f"question-{number}",
        "answers": [text],
        "source": source,
        "unseen": False,
    }


# What a stop leaves for the question it interrupts: nobody answered.
STOPPED = {**_answer(1, "", "await-frontend"), "unseen": True}


def _closed(page: Page, field: Locator, text: str) -> None:
    """Assert the closed field holds its text and the focus, copies it, and takes nothing more."""
    from playwright.sync_api import expect

    expect(field).to_be_in_viewport(ratio=1)
    expect(field).to_be_focused()
    page.keyboard.type("more")
    expect(field).to_have_value(text)
    page.evaluate("navigator.clipboard.writeText('')")
    page.keyboard.press("Control+a")
    page.keyboard.press("Control+c")
    assert test_copy_browser.clipboard(page) == text


def _kept(page: Page, box: Locator, field: Locator, text: str, why: str) -> None:
    """Assert the closed box says why, keeps its field and offers no button."""
    from playwright.sync_api import expect

    expect(box.get_by_role("status")).to_have_text(why)
    expect(box.get_by_role("status")).to_be_in_viewport(ratio=1)
    _closed(page, field, text)
    for button in box.get_by_role("button").all():
        expect(button).to_be_disabled()


def _posts(page: Page) -> list[str]:
    """Return a list that each POST the page sends adds its path to."""
    sent: list[str] = []
    page.on(
        "request",
        lambda r: sent.append(parse.urlsplit(r.url).path) if r.method == "POST" else None,
    )
    return sent


def _open(open_page: OpenPage, port: int, path: str) -> tuple[Page, list[str]]:
    """Open a page of the served repository that may read the clipboard."""
    page, errors = open_page(port)
    page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    page.goto(f"http://127.0.0.1:{port}/#/{path}")
    return page, errors


def _child_row(page: Page) -> Locator:
    """Open the Children card and the live child's row in it."""
    card = page.locator(".drawer details.card-children")
    card.locator(":scope > summary").click()
    row = card.locator(".child-row").filter(
        has=page.get_by_role("link", name=CHILD, include_hidden=True)
    )
    row.locator(":scope > summary").click()
    return row


def _parent() -> pathlib.Path:
    """Return the served parent's session dir."""
    runs = layout.bucket_dir(paths.state_dir(pathlib.Path.cwd()), "runs")
    return runs / test_children_browser.PARENT


def _end_child(child: pathlib.Path) -> child_dispatch.DispatchRecord:
    """End the child as a stop does: its own journal, then its parent's record."""
    append(child, {"type": "session.stop", "reason": "steer_abort", "ts": time.time()})
    parent = _parent()
    record = child_dispatch.read_record(
        child_dispatch.record_path(parent, f"{test_children_browser.PARENT}-p1")
    )
    ended = record.children[0].model_copy(
        update={
            "end": child_records.ChildEnd("stopped", ref="agent6/quoted", commits=1),
            "merge": child_records.ChildMerge("retained"),
            "usage": child_dispatch.UsageRecord(usd=0.02),
            "settled": True,
        }
    )
    record = record.with_child(ended).advanced("complete")
    child_dispatch.write_record(parent, record, now=time.time())
    append(parent, {"type": "parallel.child_activity", "child": CHILD, "activity": "stopped"})
    return record


def _continue_child(
    child: pathlib.Path, record: child_dispatch.DispatchRecord, while_queued: Callable[[], None]
) -> None:
    """Continue the child as its parent does: queued, then running in its next execution."""
    parent, prior = _parent(), record.children[0]
    assert prior.usage is not None
    queued = prior.model_copy(
        update={
            "continuation": child_dispatch.ContinuationRecord(
                sequence=1, instruction="Go on.", usage_before=prior.usage
            ),
            "queue_order": 9,
            "submitted": False,
            "prior": prior,
            "end": None,
            "merge": None,
        }
    )
    running = record.with_child(queued).advanced("running")
    child_dispatch.write_record(parent, running, now=time.time())
    activity = {"type": "parallel.child_activity", "child": CHILD}
    append(parent, {**activity, "activity": "queued"})
    while_queued()
    append(child, {"type": "session.resume", "mode": "run", "ts": time.time()})
    process.write_worker_pid(child, os.getpid())
    submitted = queued.model_copy(update={"submitted": True})
    child_dispatch.write_record(parent, running.with_child(submitted), now=time.time())
    append(parent, {**activity, "activity": "started"})


@pytest.mark.parametrize("width", [390, 1440], ids=["phone", "desktop"])
def test_a_message_typed_to_a_child_stays_past_its_end_and_is_sent_once_it_continues(
    open_page: OpenPage, family: tuple[int, pathlib.Path], width: int
) -> None:
    """The child's end took the Message box away with the text and the focus in it."""
    from playwright.sync_api import expect

    port, child = family
    page, errors = _open(open_page, port, f"session/{test_children_browser.PARENT}")
    page.set_viewport_size({"width": width, "height": 900})
    if width == 390:
        page.get_by_role("button", name="Widgets").click()
        page.get_by_role("button", name="Children", exact=True).click()
    row = _child_row(page)
    entry = row.get_by_role("textbox", name="Message")
    entry.click()
    page.keyboard.type("Check doubled quotes too.")
    captures.save(page, "child-box-open")
    record = _end_child(child)
    box = row.locator(".child-body > div").filter(has=page.get_by_role("textbox", name="Message"))
    _kept(page, box, entry, "Check doubled quotes too.", ENDED)
    expect(box.get_by_role("button")).to_have_text(["Send", "Stop…"])
    expect(row.locator(":scope > summary")).to_contain_text("stopped")
    captures.save(page, "child-box-kept")

    def still_closed() -> None:
        expect(row.locator(":scope > summary")).to_contain_text("· queued ·")
        expect(box.get_by_role("status")).to_have_text(ENDED)

    _continue_child(child, record, still_closed)
    expect(box.get_by_role("status")).to_be_empty()
    expect(entry).to_be_editable()
    expect(entry).to_be_focused()
    expect(entry).to_have_value("Check doubled quotes too.")
    for button in box.get_by_role("button").all():
        expect(button).to_be_enabled()
    with page.expect_response(lambda r: r.url.endswith(f"/{CHILD}/steer")) as sent:
        entry.press("Control+Enter")
    assert sent.value.ok
    assert (child / ipc_steer.STEER_ANSWER_FILE).read_text().strip() == "Check doubled quotes too."
    expect(entry).to_have_value("")
    assert not errors


def test_a_childs_empty_message_box_goes_at_its_end_unless_it_holds_the_focus(
    open_page: OpenPage, family: tuple[int, pathlib.Path]
) -> None:
    """The box went with the focus in it, which fell to the page under the operator's first key."""
    from playwright.sync_api import expect

    port, child = family
    page, errors = _open(open_page, port, f"session/{test_children_browser.PARENT}")
    row = _child_row(page)
    entry = row.get_by_role("textbox", name="Message")
    expect(entry).to_be_visible()
    record = _end_child(child)
    expect(entry).to_have_count(0)

    def still_empty() -> None:
        expect(row.locator(":scope > summary")).to_contain_text("· queued ·")
        expect(entry).to_have_count(0)

    _continue_child(child, record, still_empty)
    expect(entry).to_be_editable()
    entry.focus()
    append(child, {"type": "session.stop", "reason": "steer_abort", "ts": time.time()})
    expect(row.get_by_role("status")).to_have_text(ENDED)
    expect(entry).to_be_focused()
    page.goto(f"http://127.0.0.1:{port}/#/")
    expect(page.locator(".item").first).to_be_visible()
    page.go_back()
    row = _child_row(page)
    expect(row.get_by_text("Recent conversation")).to_be_visible()
    expect(row.locator("pre.plan")).to_contain_text("stopped")
    expect(row.get_by_role("textbox", name="Message")).to_have_count(0)
    assert not errors


def test_a_child_can_resume_between_parent_frames(
    open_page: OpenPage, family: tuple[int, pathlib.Path]
) -> None:
    """A child that continued before the next parent frame lost its message box."""
    from playwright.sync_api import expect

    port, child = family
    page, errors = open_page(port)
    page.route(f"**/{test_children_browser.PARENT}/events", lambda route: None)
    page.goto(f"http://127.0.0.1:{port}/#/session/{test_children_browser.PARENT}")
    entry = _child_row(page).get_by_role("textbox", name="Message")
    expect(entry).to_be_visible()
    record = _end_child(child)
    expect(entry).to_have_count(0)
    _continue_child(child, record, lambda: expect(entry).to_have_count(0))
    expect(entry).to_be_editable()
    assert not errors


def test_a_failed_read_leaves_a_typed_child_message_as_it_was(
    open_page: OpenPage, family: tuple[int, pathlib.Path]
) -> None:
    """One failed poll took the box away from under the operator's typing."""
    from playwright.sync_api import expect

    port, _child = family
    page, _errors = _open(open_page, port, f"session/{test_children_browser.PARENT}")
    row = _child_row(page)
    entry = row.get_by_role("textbox", name="Message")
    entry.click()
    page.keyboard.type("Check the")
    page.route("**/conversation?recent=1", lambda route: route.fulfill(status=503, body="{}"))
    expect(row.get_by_text("The quoted comma stays in one field.")).to_have_count(0)
    page.keyboard.type(" BOM.")
    expect(entry).to_be_focused()
    expect(entry).to_have_value("Check the BOM.")
    expect(row.get_by_role("status")).to_be_empty()


@pytest.mark.parametrize(
    ("closed", "why"),
    [
        (_answer(1, "sqlite"), ipc.ANSWERED_ELSEWHERE),
        (_answer(1, ""), ipc.ANSWERED_ELSEWHERE),
        (_answer(1, "", "stdin"), ipc.ANSWERED_ELSEWHERE),
        (_answer(1, "", "acp"), ipc.ANSWERED_ELSEWHERE),
        (STOPPED, "that question is no longer open"),
        ({**STOPPED, "source": "parent"}, "that question is no longer open"),
        ({**_answer(1, "sqlite", "parent"), "answered_by": "parent"}, "answered by parent"),
        ({**_answer(1, "sqlite", "late"), "answered_by": "parent"}, "answered by parent"),
    ],
    ids=[
        "answered",
        "skipped",
        "terminal-skip",
        "editor-skip",
        "stopped",
        "parent-gave-none",
        "parent",
        "parent-late",
    ],
)
def test_a_typed_answer_stays_when_its_question_closes_and_the_next_one_stands_beside_it(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, closed: dict[str, Any], why: str
) -> None:
    """Another surface's answer took the box away with the answer half typed in it.

    A stop answers nothing, so its box says the question closed, not that somebody answered.
    A skip in a terminal or an editor read as a stop.
    """
    from playwright.sync_api import expect

    session = session_logs.write_run(
        tmp_path, "typing-AAA111", [_ask(1, "Which database?", "sqlite")], live=True
    )
    page, errors = _open(open_page, port, "session/typing-AAA111")
    boxes = page.locator(".card-conv .prompt-box")
    field = page.get_by_role("textbox", name="Which database?")
    field.click()
    page.keyboard.type("Postgres, if the")
    expect(boxes.get_by_role("status")).to_have_text("Draft saved")
    captures.save(page, "question-box-open")
    append(session, closed)
    _kept(page, boxes, field, "Postgres, if the", why)
    captures.save(page, "question-box-kept")

    append(session, _ask(2, "Which port?"))
    expect(boxes).to_have_count(2)
    expect(boxes.nth(0).get_by_role("status")).to_have_text(why)
    expect(boxes.nth(1).get_by_role("textbox", name="Which port?")).to_be_editable()
    expect(field).to_be_focused()
    captures.save(page, "question-box-beside")
    page.goto(f"http://127.0.0.1:{port}/#/")
    expect(page.locator(".item").first).to_be_visible()
    page.go_back()
    expect(page.get_by_role("textbox", name="Which port?")).to_be_visible()
    expect(boxes).to_have_count(1)
    assert not errors


def test_an_empty_answer_box_goes_with_its_question_unless_it_holds_the_focus(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """A field the operator can type in keeps the focus: it fell to the page with the box."""
    from playwright.sync_api import expect

    session = session_logs.write_run(tmp_path, "empty-AAA111", [_ask(1, "Which?")], live=True)
    page, errors = _open(open_page, port, "session/empty-AAA111")
    boxes = page.locator(".card-conv .prompt-box")
    expect(boxes).to_have_count(1)
    append(session, _answer(1, "this one"))
    expect(boxes).to_have_count(0)
    append(session, _ask(2, "And then?"))
    field = page.get_by_role("textbox", name="And then?")
    field.focus()
    append(session, _answer(2, "that one"))
    expect(boxes.get_by_role("status")).to_have_text(ipc.ANSWERED_ELSEWHERE)
    expect(field).to_be_focused()
    assert not errors


def test_a_closed_box_keeps_its_reason_when_a_draft_save_lands_after_it(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The refused save of the last typed words wrote over the reason, and one more followed."""
    from playwright.sync_api import expect

    session = session_logs.write_run(tmp_path, "saving-AAA111", [_ask(1, "Which?")], live=True)
    page, _errors = _open(open_page, port, "session/saving-AAA111")
    held: list[Route] = []
    page.route("**/draft", held.append)
    field = page.get_by_role("textbox", name="Which?")
    status = page.locator(".card-conv .prompt-box").get_by_role("status")
    field.click()
    with page.expect_request("**/draft"):
        page.keyboard.type("Postgres")
    page.keyboard.type(", if the")
    append(session, _answer(1, "sqlite"))
    expect(status).to_have_text(ipc.ANSWERED_ELSEWHERE)
    with page.expect_response("**/draft") as refused:
        held[0].continue_()
    assert refused.value.status == 422
    field.blur()
    page.wait_for_timeout(1000)  # past the 600 ms pause a change is saved after
    expect(status).to_have_text(ipc.ANSWERED_ELSEWHERE)
    assert len(held) == 1


@pytest.mark.parametrize("refused", [False, True], ids=["taken", "refused"])
def test_an_answer_in_flight_decides_whether_its_box_goes(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, *, refused: bool
) -> None:
    """The frame that closes a question can land before the reply to this box's own Send.

    An answer the run took goes with its box; a refused one stays, as another surface's stood.
    """
    from playwright.sync_api import expect

    session = session_logs.write_run(tmp_path, "sending-AAA111", [_ask(1, "Which?")], live=True)
    page, _errors = _open(open_page, port, "session/sending-AAA111")
    held: list[Route] = []
    page.route("**/answer", held.append)
    boxes = page.locator(".card-conv .prompt-box")
    page.get_by_role("textbox", name="Which?").fill("Postgres")
    with page.expect_request("**/answer"):
        boxes.get_by_role("button", name="Send", exact=True).click()
    if refused:
        assert ipc_questions.write_question_answers(session, "question-1", ["sqlite"])
    append(session, _answer(1, "sqlite" if refused else "Postgres"), _ask(2, "Which port?"))
    expect(page.get_by_role("textbox", name="Which port?")).to_be_visible()
    expect(page.get_by_text(ipc.ANSWERED_ELSEWHERE)).to_have_count(0)
    if refused:
        held[0].continue_()
        expect(boxes).to_have_count(2)
        expect(boxes.first.get_by_role("status")).to_have_text(ipc.ANSWERED_ELSEWHERE)
        expect(boxes.first.get_by_role("textbox")).to_have_value("Postgres")
        expect(boxes.first.get_by_role("button", name="Send", exact=True)).to_be_disabled()
    else:
        held[0].fulfill(json={"message": "answered"})
        expect(boxes).to_have_count(1)
        expect(page.get_by_text(ipc.ANSWERED_ELSEWHERE)).to_have_count(0)


def test_a_kept_box_is_no_waiting_prompt_on_a_phones_widget_menu(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The dot and the button's name say a prompt waits; a closed box waits for nothing."""
    from playwright.sync_api import expect

    session = session_logs.write_run(tmp_path, "phone-AAA111", [_ask(1, "Which?")], live=True)
    page, errors = _open(open_page, port, "session/phone-AAA111")
    page.set_viewport_size({"width": 390, "height": 844})
    page.get_by_role("textbox", name="Which?").fill("Postgres")
    page.get_by_role("button", name="Widgets", exact=True).click()
    page.locator(".wmenu").get_by_role("button", name="Budget", exact=True).click()
    waits = page.get_by_role("button", name="Widgets: a prompt waits in Conversation", exact=True)
    expect(waits).to_be_visible()
    append(session, _answer(1, "sqlite"))
    expect(page.get_by_role("button", name="Widgets", exact=True)).to_be_visible()
    expect(page.locator(".card-conv .prompt-box")).to_have_count(1)
    append(session, _ask(2, "Which port?"))
    expect(waits).to_be_visible()
    assert not errors


@pytest.mark.parametrize("moved", [False, True], ids=["answered", "moved-on"])
def test_a_machines_typed_answer_stays_when_its_question_closes(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, *, moved: bool
) -> None:
    """A machine that moved on took the box away; its next state asks under the same id."""
    from playwright.sync_api import expect

    machine = test_machine_browser._machine(
        tmp_path,
        "asking",
        test_machine_browser.LOOP,
        [],
        [*test_machine_browser._talk(1), _ask(1, "Which port?")],
        alive=True,
    )
    page, errors = _open(open_page, port, "machine/asking")
    boxes = page.locator(".conv-box .prompt-box")
    field = page.get_by_role("textbox", name="Which port?")
    field.click()
    page.keyboard.type("8080")
    expect(boxes.get_by_role("status")).to_have_text("Draft saved")
    if moved:
        after = machine / "states" / "0002-work"
        after.mkdir()
        rows = [*test_machine_browser._talk(1), _ask(1, "Which host?")]
        # The next state's question-1 is another question, and it is answered already.
        rows += [_answer(1, "localhost"), _ask(2, "Which user?")]
        (after / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        process.write_worker_pid(after, os.getpid())
        why, beside = "that question is no longer open", "Which user?"
    else:
        append(machine / "states" / "0000-work", _answer(1, "9090"), _ask(2, "Which host?"))
        why, beside = ipc.ANSWERED_ELSEWHERE, "Which host?"
    expect(boxes).to_have_count(2)
    _kept(page, boxes.first, field, "8080", why)
    expect(boxes.nth(1).get_by_role("textbox", name=beside)).to_be_editable()
    captures.save(page, f"machine-box-kept-{'moved' if moved else 'answered'}")
    page.goto(f"http://127.0.0.1:{port}/#/machines")
    expect(page.locator(".item").first).to_be_visible()
    page.go_back()
    expect(page.get_by_role("textbox", name=beside)).to_be_visible()
    expect(boxes).to_have_count(1)
    assert not errors


@pytest.mark.parametrize("width", [390, 1440], ids=["phone", "desktop"])
@pytest.mark.parametrize("focus", ["entry", "Send"])
def test_a_childs_own_page_keeps_the_focus_in_its_message_box_past_its_end(
    open_page: OpenPage, family: tuple[int, pathlib.Path], width: int, focus: str
) -> None:
    """The child's end disabled the box, which drops the focus to the page.

    A click opens no completion over the closed box, and Ctrl+R no search that would fill it.
    """
    from playwright.sync_api import expect

    port, child = family
    page, errors = _open(open_page, port, f"session/{CHILD}")
    page.set_viewport_size({"width": width, "height": 900})
    entry = page.get_by_role("textbox", name="Message to the session")
    send = page.locator(".composer button.send")
    entry.click()
    page.keyboard.type("/restate")
    page.keyboard.press("Escape")
    if focus == "Send":
        send.focus()
    captures.save(page, "composer-open")
    _end_child(child)
    refusal = page.locator(".composer .refusal")
    expect(refusal).to_contain_text("cannot resume: ")
    expect(refusal).to_be_in_viewport(ratio=1)
    _closed(page, entry, "/restate")
    expect(send).to_be_disabled()
    captures.save(page, "composer-kept")
    sent = _posts(page)
    page.keyboard.press("Control+Enter")
    page.keyboard.press("Control+r")
    entry.click(force=True)  # it reads disabled
    page.wait_for_timeout(300)
    expect(page.get_by_role("dialog")).to_have_count(0)
    expect(page.locator(".composer .ac-pop")).to_have_count(0)
    assert sent == []
    assert not errors


def _agent_ends(machine: pathlib.Path, state: str) -> None:
    """End an agent state's execution, as its worker does before the machine moves on."""
    append(machine / "states" / state, {"type": "session.stop", "reason": "finish_session"})
    process.clear_worker_pid(machine / "states" / state)


def _journal(machine: pathlib.Path, *rows: dict[str, Any]) -> None:
    """Append rows to the machine's journal."""
    with (machine / "journal.jsonl").open("a", encoding="utf-8") as journal:
        journal.writelines(json.dumps(row) + "\n" for row in rows)


@pytest.mark.parametrize("width", [390, 1440], ids=["phone", "desktop"])
@pytest.mark.parametrize("focus", ["entry", "Steer"])
def test_a_message_typed_to_a_machine_stays_past_its_end_and_is_sent_to_its_next_run(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, width: int, focus: str
) -> None:
    """The machine's end took the box away with the text and the focus in it."""
    from playwright.sync_api import expect

    loop, step = test_machine_browser.LOOP, test_machine_browser._step
    talk = test_machine_browser._talk(1)
    machine = test_machine_browser._machine(tmp_path, "typing", loop, [], talk, alive=True)
    page, errors = _open(open_page, port, "machine/typing")
    page.set_viewport_size({"width": width, "height": 900})
    dock = page.locator(".composer.dock")
    entry = page.get_by_role("textbox", name="Message to the machine")
    entry.click()
    page.keyboard.type("Skip the vendored files.")
    if focus == "Steer":
        dock.get_by_role("button", name="Steer", exact=True).focus()
    captures.save(page, "machine-entry-open")
    _agent_ends(machine, "0000-work")
    end = {"status": "ok", "reason": "done", "state": "done", "transitions": 1}
    _journal(
        machine,
        step(0, "work", "budget_exhausted", "done", test_machine_browser.AGENT),
        {"type": "machine.end", "ts": test_machine_browser.TS, **end},
    )
    process.clear_worker_pid(machine)
    why = "machine 'typing' already ended in 'done' (ok: done); there is no state to steer"
    expect(dock.locator(".refusal")).to_have_text(why)
    _closed(page, entry, "Skip the vendored files.")
    for button in dock.get_by_role("button").all():
        expect(button).to_be_disabled()
    captures.save(page, "machine-entry-kept")
    sent = _posts(page)
    page.keyboard.press("Control+Enter")
    page.wait_for_timeout(300)
    assert sent == []

    machine.rename(machine.parent.parent / "typing.archived-20261113T100000000000Z")
    test_machine_browser._machine(tmp_path, "typing", loop, [], talk, alive=True)
    expect(entry).to_be_editable()
    expect(entry).to_be_focused()
    expect(entry).to_have_value("Skip the vendored files.")
    page.keyboard.press("Control+Enter")
    expect(entry).to_have_value("")
    answer = machine / "states" / "0000-work" / ipc_steer.STEER_ANSWER_FILE
    assert answer.read_text().strip() == "Skip the vendored files."
    assert not errors


def test_a_machines_message_box_keeps_the_focus_through_a_tool_state(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """Each tool state between two agent states disabled the box under the operator's typing."""
    from playwright.sync_api import expect

    loop, step = test_machine_browser.LOOP, test_machine_browser._step
    talk = test_machine_browser._talk(1)
    machine = test_machine_browser._machine(tmp_path, "typing", loop, [], talk, alive=True)
    page, errors = _open(open_page, port, "machine/typing")
    entry = page.get_by_role("textbox", name="Message to the machine")
    entry.click()
    page.keyboard.type("Skip the")
    _agent_ends(machine, "0000-work")
    _journal(machine, step(0, "work", "ok", "check", test_machine_browser.AGENT))
    refusal = page.locator(".composer.dock .refusal")
    expect(refusal).to_contain_text("has no open agent state to steer")
    _closed(page, entry, "Skip the")
    _journal(machine, step(1, "check", "nonzero", "work", test_machine_browser.TOOL))
    state = machine / "states" / "0002-work"
    state.mkdir()
    process.write_worker_pid(state, os.getpid())
    append(state, *talk)
    expect(entry).to_be_editable()
    expect(entry).to_be_focused()
    page.keyboard.press("End")
    page.keyboard.type(" tests.")
    expect(entry).to_have_value("Skip the tests.")
    assert not errors


def test_a_machines_empty_message_box_goes_at_its_end_unless_it_holds_the_focus(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """An ended machine takes no message, so its page keeps no box that nobody is in."""
    from playwright.sync_api import expect

    end = {"status": "failed", "reason": "gave up", "state": "done", "transitions": 0}
    for name in ("left", "held"):
        talk = test_machine_browser._talk(1)
        machine = test_machine_browser._machine(
            tmp_path, name, test_machine_browser.LOOP, [], talk, alive=True
        )
        page, errors = _open(open_page, port, f"machine/{name}")
        entry = page.get_by_role("textbox", name="Message to the machine")
        expect(entry).to_be_editable()
        if name == "held":
            entry.focus()
        _agent_ends(machine, "0000-work")
        _journal(machine, {"type": "machine.end", "ts": test_machine_browser.TS, **end})
        process.clear_worker_pid(machine)
        expect(page.locator(".composer.dock .refusal")).to_contain_text("already ended")
        if name == "held":
            expect(entry).to_be_focused()
        else:
            expect(entry).to_be_hidden()
        assert not errors
