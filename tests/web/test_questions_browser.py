# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The Questions page lists every open set of the repository and answers each in place."""

from __future__ import annotations

import json
import os
import pathlib
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pytest

from agent6 import paths
from agent6.sessions import ipc, ipc_questions, process
from agent6.ui.cli import entry
from agent6.viewmodel import questions
from tests import launch_env
from tests.web import captures, session_logs, test_machine_browser, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.browser
browser = test_web_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port

OpenPage = Callable[[int], tuple["Page", list[str]]]


def _ask(
    ago: float, *asked: str, options: tuple[str, ...] = (), wait: bool = True
) -> dict[str, Any]:
    """Return a `question.prompt` row asked `ago` seconds back, one question per text."""
    return {
        "type": "question.prompt",
        "id": "question-1",
        "ts": time.time() - ago,
        "questions": [{"question": q, "options": list(options)} for q in asked],
        "wait": wait,
    }


def _until(page: Page, cond: Callable[[], object], what: str) -> None:
    """Wait up to 10 s for a condition on disk, failing by name."""
    for _ in range(100):
        if cond():
            return
        page.wait_for_timeout(100)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.mark.parametrize("width", [390, 1280])
def test_the_page_answers_each_set_in_place_and_drops_one_answered_elsewhere(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, width: int
) -> None:
    """Sets a run waits on lead, each has its own Send, and an answer elsewhere closes its form.

    The nav link counts the open sets; with none left the page says no question is open.
    """
    from playwright.sync_api import expect

    waiting = session_logs.write_run(
        tmp_path, "waiting-run-AAA111", [_ask(60, "Which DB?", options=("pg", "sqlite"))], live=True
    )
    queued = session_logs.write_run(
        tmp_path, "queued-run-BBB222", [_ask(600, "Keep the cache?", wait=False)], live=True
    )
    ended = session_logs.write_run(tmp_path, "ended-run-CCC333", [_ask(300, "Which port?", "Why?")])
    ipc_questions.write_question_draft(queued, "question-1", ["yes, for now"])
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(f"http://127.0.0.1:{port}/#/questions")
    cards = page.locator(".qset")
    expect(cards).to_have_count(3)
    assert [c.locator(".qset-head a").inner_text() for c in cards.all()] == [
        "waiting-run-AAA111",
        "queued-run-BBB222",
        "ended-run-CCC333",
    ]
    expect(page.locator(".qset.waits .qset-status")).to_have_text("waiting · asked 1min ago")
    expect(cards.nth(1).locator(".qset-status")).to_have_text("queued · asked 10min ago")
    expect(cards.nth(2).locator(".qset-status")).to_have_text("ended · asked 5min ago")
    expect(cards.nth(2).locator(".prompt-box > .sub")).to_have_text(
        "the session has ended; a resume reads the answer"
    )
    expect(cards.nth(1).locator(".prompt-box > .sub")).to_be_empty()
    # The box's bar marked every set; it marks only the set a run waits on.
    bars = [
        c.locator(".prompt-box").evaluate("e => getComputedStyle(e).borderLeftColor")
        for c in cards.all()
    ]
    assert bars[0] != "rgba(0, 0, 0, 0)" and bars[1:] == ["rgba(0, 0, 0, 0)"] * 2, bars
    expect(page.get_by_role("link", name="Questions, 3 open")).to_be_visible()
    expect(cards.nth(1).get_by_role("textbox", name="Keep the cache?")).to_have_value(
        "yes, for now"
    )
    expect(cards.nth(1).get_by_role("status")).to_have_text("Draft saved")
    captures.save(page, "questions")

    first = cards.nth(0)
    first.get_by_role("button", name="pg", exact=True).click()
    first.get_by_role("button", name="Send", exact=True).click()
    _until(
        page, lambda: ipc_questions.question_answers_written(waiting, "question-1"), "the answer"
    )
    assert ipc_questions.peek_question_answers(waiting, "question-1") == ("pg",)
    expect(cards).to_have_count(2)
    expect(page.get_by_role("link", name="Questions, 2 open")).to_be_visible()

    port_field = page.get_by_role("textbox", name="Which port?")
    port_field.fill("8080")
    assert ipc_questions.write_question_answers(queued, "question-1", ["no"])
    assert ipc_questions.write_question_answers(ended, "question-1", ["9090", "free"])
    closed = page.locator(".qset.closed")
    expect(closed.get_by_role("status")).to_have_text(ipc.ANSWERED_ELSEWHERE, timeout=10_000)
    expect(port_field).to_be_disabled()
    # Disabling the field itself dropped the focus to the page.
    expect(port_field).to_be_focused()
    expect(page.locator(".qset:not(.closed)")).to_have_count(0)
    expect(page.get_by_text(questions.NONE_OPEN)).to_be_visible()
    expect(page.get_by_role("link", name="Questions", exact=True)).to_be_visible()
    assert ipc_questions.peek_question_answers(ended, "question-1") == ("9090", "free")
    # The typed draft's save after the other answer is refused with 422, as the note says.
    assert [e for e in errors if not e.startswith("Failed to load resource")] == []


def test_a_childs_set_is_answered_in_place_while_its_parent_can_answer(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """A question that went to the parent's model had no card, so the page said none was open.

    The first answer stands: Send reaches the child, and a form the parent beat says so. The
    note goes when the parent ends.
    """
    from playwright.sync_api import expect

    parent = session_logs.write_run(tmp_path, "parent-run-AAA111", [], live=True)
    asked = [
        _ask(600, "Keep the cache?", wait=False),
        {**_ask(300, "Which port?", wait=False), "id": "question-2"},
        {**_ask(60, "Which DB?", options=("pg", "sqlite")), "id": "question-3"},
    ]
    child = session_logs.write_run(tmp_path, "parent-run-AAA111-p1-l1", asked, live=True)
    launch_env.dispatched(child, parent=parent.name, parent_answers=True)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/questions")
    cards = page.locator(".qset:not(.closed)")
    expect(cards).to_have_count(3)
    # A card's words: its asker and task, its status, the note, then each question and control.
    assert cards.nth(0).inner_text().split("\n") == [
        child.name,
        "Parse CSV rows",
        "waiting · asked 1min ago",
        "its parent can answer",
        "Which DB?",
        "pg",
        "sqlite",
        "Send",
    ]
    assert [c.locator(".prompt-box > .sub").inner_text() for c in cards.all()] == [
        questions.PARENT_NOTE
    ] * 3
    expect(page.locator("body")).to_be_focused()  # a card takes no focus
    captures.save(page, "questions-child")

    cards.nth(0).get_by_role("button", name="pg", exact=True).click()
    cards.nth(0).get_by_role("button", name="Send", exact=True).click()
    _until(page, lambda: ipc_questions.question_answers_written(child, "question-3"), "the answer")
    assert ipc_questions.peek_question_answers(child, "question-3") == ("pg",)
    assert not ipc_questions.write_parent_answers(child, "question-3", ["sqlite"])
    expect(cards).to_have_count(2)

    page.get_by_role("textbox", name="Which port?").fill("8080")
    assert ipc_questions.write_parent_answers(child, "question-2", ["9090"])
    closed = page.locator(".qset.closed")
    expect(closed.get_by_role("status")).to_have_text("answered by parent", timeout=10_000)
    captures.save(page, "questions-answered-by-parent")
    assert ipc_questions.peek_question_answers(child, "question-2") == ("9090",)

    process.clear_worker_pid(parent)
    expect(cards.nth(0).locator(".prompt-box > .sub")).to_be_empty(timeout=10_000)
    expect(cards.nth(0).locator(".qset-status")).to_have_text("queued · asked 10min ago")
    # The typed draft's save after the other answer is refused with 422, as the note says.
    assert [e for e in errors if not e.startswith("Failed to load resource")] == []


def test_a_sets_note_follows_the_end_of_its_run(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The status went to `ended`; the line that a resume reads the answer needed a reload."""
    from playwright.sync_api import expect

    ask = _ask(600, "Keep the cache?", wait=False)
    session = session_logs.write_run(tmp_path, "queued-run-BBB222", [ask], live=True)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/questions")
    card = page.locator(".qset")
    note = card.locator(".prompt-box > .sub")
    expect(card.locator(".qset-status")).to_have_text("queued · asked 10min ago")
    expect(note).to_be_empty()
    card.get_by_role("textbox", name="Keep the cache?").fill("yes")
    stop = {"type": "session.stop", "reason": "finish_session", "verification": "passed"}
    with (session / "logs.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(stop) + "\n")
    expect(note).to_have_text(questions.ENDED_NOTE, timeout=10_000)
    expect(card.locator(".qset-status")).to_contain_text("ended")
    with (session / "logs.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({"type": "session.resume", "mode": "run"}) + "\n")
    expect(note).to_be_empty(timeout=10_000)
    expect(card.get_by_role("textbox", name="Keep the cache?")).to_have_value("yes")
    assert not errors


def test_an_all_empty_send_asks_before_the_agent_gets_an_empty_answer(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The Questions page's box asks first, on Cancel, as the run page's does; Skip sends it."""
    from playwright.sync_api import expect

    session = session_logs.write_run(
        tmp_path, "skipping-run-AAA111", [_ask(60, "Which colour?")], live=True
    )
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/questions")
    send = page.locator(".qset").get_by_role("button", name="Send", exact=True)
    question = page.get_by_role("alertdialog", name="Skip this question?")
    send.click()
    expect(question).to_have_accessible_description(
        "The agent gets an empty answer. agent6 cannot take it back."
    )
    expect(question.get_by_role("button", name="Cancel", exact=True)).to_be_focused()
    captures.save(page, "questions-skip-confirm")
    page.keyboard.press("Enter")
    expect(question).to_have_count(0)
    assert not ipc_questions.question_answers_written(session, "question-1")
    send.click()
    question.get_by_role("button", name="Skip", exact=True).click()
    _until(page, lambda: ipc_questions.question_answers_written(session, "question-1"), "the skip")
    assert ipc_questions.peek_question_answers(session, "question-1") == ("",)
    expect(page.get_by_text(questions.NONE_OPEN)).to_be_visible()
    assert not errors


def test_a_machines_set_is_answered_in_its_agent_state(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The nav link leads to the set, named by its machine and state; its answer lands there."""
    from playwright.sync_api import expect

    machine = paths.state_dir(tmp_path) / "machines" / "builder"
    state = machine / "states" / "0000-work"
    state.mkdir(parents=True)
    (machine / "machine.asm.toml").write_text(test_machine_browser.LOOP, encoding="utf-8")
    begin = {"type": "machine.begin", "ts": test_machine_browser.TS, "machine": "builder"}
    (machine / "journal.jsonl").write_text(json.dumps({**begin, "version": 1}) + "\n")
    start = {"type": "session.start", "mode": "run", "user_task": "Do the work."}
    rows = [start, _ask(120, "Which branch?")]
    (state / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    for worker in (state, machine):
        process.write_worker_pid(worker, os.getpid())
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    page.get_by_role("link", name="Questions, 1 open").click()
    card = page.locator(".qset")
    expect(card.locator(".qset-head a")).to_have_text("machine builder · state work")
    expect(card.locator(".qset-head a")).to_have_attribute("href", "#/machine/builder")
    field = card.get_by_role("textbox", name="Which branch?")
    field.fill("main")
    field.blur()
    _until(
        page,
        lambda: ipc_questions.read_question_draft(state, "question-1", 1) == ("main",),
        "the draft",
    )
    card.get_by_role("button", name="Send", exact=True).click()
    _until(page, lambda: ipc_questions.question_answers_written(state, "question-1"), "the answer")
    assert ipc_questions.peek_question_answers(state, "question-1") == ("main",)
    expect(page.get_by_text(questions.NONE_OPEN)).to_be_visible()
    assert not errors


# What a stop leaves for the question it interrupts: nobody answered.
STOPPED = {
    "type": "question.answer",
    "id": "question-1",
    "answers": [""],
    "source": "await-frontend",
    "unseen": True,
}


@pytest.mark.parametrize("asker", ["session", "machine"])
@pytest.mark.parametrize(
    ("end", "why"),
    [("stop", ipc_questions.NO_LONGER_OPEN), ("answer", ipc.ANSWERED_ELSEWHERE)],
    ids=["stop", "answer"],
)
def test_a_typed_answer_says_how_its_set_closed(
    open_page: OpenPage,
    port: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    asker: str,
    end: str,
    why: str,
) -> None:
    """A stop left the form reading `already answered from another surface`: nobody answered."""
    from playwright.sync_api import expect

    monkeypatch.chdir(tmp_path)
    if asker == "machine":
        machine = test_machine_browser._machine(
            tmp_path,
            "builder",
            test_machine_browser.LOOP,
            [],
            [*test_machine_browser._talk(1), _ask(60, "Which DB?")],
            alive=True,
        )
        asking = machine / "states" / "0000-work"
    else:
        asking = session_logs.write_run(
            tmp_path, "asking-run-AAA111", [_ask(60, "Which DB?")], live=True
        )
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/questions")
    field = page.get_by_role("textbox", name="Which DB?")
    field.click()
    page.keyboard.type("Postgres")
    expect(page.locator(".qset").get_by_role("status")).to_have_text("Draft saved")
    if end == "stop":
        with (asking / "logs.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(STOPPED) + "\n")
    elif asker == "session":
        assert entry.main(["answer", asking.name, "sqlite"]) == 0
    else:
        assert ipc_questions.write_question_answers(asking, "question-1", ["sqlite"])
    closed = page.locator(".qset.closed")
    expect(closed.get_by_role("status")).to_have_text(why, timeout=10_000)
    expect(field).to_have_value("Postgres")
    expect(field).to_be_focused()
    expect(field).not_to_be_editable()
    captures.save(page, f"questions-closed-{asker}-{end}")
    assert not errors
