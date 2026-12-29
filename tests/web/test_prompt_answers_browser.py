# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The run page around its prompts: one click or key answers, and each thing shows once."""

from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pytest

from agent6.sessions import ipc, ipc_approvals, ipc_questions
from agent6.ui.web import model
from tests.web import (
    captures,
    session_logs,
    test_children_browser,
    test_files_preview_browser,
    test_machine_browser,
    test_web_browser,
)

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page, Route

pytestmark = pytest.mark.browser
browser = test_files_preview_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port

OpenPage = Callable[[int], tuple["Page", list[str]]]
append = test_children_browser.append
SIZES = pytest.mark.parametrize(
    ("width", "height"), [(1280, 800), (390, 844)], ids=["desktop", "phone"]
)

# Every message the page shows, by its text, from the page's start on.
HEAR = """window.said = [];
{ const hear = rs => rs.forEach(r => r.target.id === 'toasts'
    && r.addedNodes.forEach(n => said.push(n.textContent)));
  new MutationObserver(hear).observe(document, { childList: true, subtree: true }); }"""

# Once painted: each button that something covers at its centre or near a corner, and by what.
COVERED = """async buttons => {
  await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
  return buttons.map(b => {
    const r = b.getBoundingClientRect();
    const corners = [r.left + 6, r.right - 6].flatMap(x => [[x, r.top + 6], [x, r.bottom - 6]]);
    const points = [[r.x + r.width / 2, r.y + r.height / 2], ...corners];
    const over = points.map(p => document.elementFromPoint(...p)).find(hit => !b.contains(hit));
    return over === undefined ? '' : `${b.textContent} under ${over?.textContent || 'nothing'}`;
  }).filter(Boolean);
}"""


def _talk(calls: int = 60) -> list[dict[str, Any]]:
    """Return tool calls that fill the screen, so a prompt under them ends at the message box."""
    return [
        row
        for n in range(calls)
        for row in (
            {"type": "tool.call", "name": "read_file", "args_preview": {"path": f"f{n}.py"}},
            {"type": "tool.result", "name": "read_file", "ok": True, "summary": "1 byte"},
        )
    ]


def _approval(number: int) -> dict[str, Any]:
    """Return an `approval.prompt` row for one command, with every answer on offer."""
    return {
        "type": "approval.prompt",
        "id": f"approval-{number}",
        "prompt": f"Allow run_command: make check-{number}",
        "answers": ["yes", "no", "session", "session-deny"],
        "scope": ipc_approvals.COMMAND_SCOPE,
    }


def _allowed(number: int) -> dict[str, Any]:
    """Return the `approval.answer` row an Allow leaves."""
    return {
        "type": "approval.answer",
        "id": f"approval-{number}",
        "approved": True,
        "source": "frontend",
    }


def _question(text: str, *options: str, number: int = 1, wait: bool = True) -> dict[str, Any]:
    """Return a `question.prompt` row for one question."""
    return {
        "type": "question.prompt",
        "id": f"question-{number}",
        "questions": [{"question": text, "options": list(options)}],
        "wait": wait,
    }


def _covered(box: Locator) -> list[str]:
    """Return the box's buttons that something else covers."""
    return box.get_by_role("button").evaluate_all(COVERED)


def _open_sessions(
    open_page: OpenPage, port: int, width: int, height: int
) -> tuple[Page, list[str]]:
    """Open the Sessions page at a size."""
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": height})
    page.goto(f"http://127.0.0.1:{port}/#/")
    return page, errors


def _hold_message(page: Page, text: str) -> None:
    """Keep the note under a resting pointer so only the page can dismiss it."""
    from playwright.sync_api import expect

    message = page.locator(".toast", has_text=text)
    expect(message).to_be_visible(timeout=10_000)
    message.dispatch_event("pointerenter")


@SIZES
def test_the_next_prompt_shows_with_no_message_that_the_session_waits(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, width: int, height: int
) -> None:
    """`ID needs you` landed on the next prompt's buttons and stayed under a resting mouse."""
    from playwright.sync_api import expect

    rows = [*_talk(), _approval(1)]
    session = session_logs.write_run(tmp_path, "asks-AAA111", rows, live=True)
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": height})
    page.add_init_script(HEAR)
    page.goto(f"http://127.0.0.1:{port}/#/session/asks-AAA111")
    expect(page.locator(".card-conv .ci").last).to_be_in_viewport()
    box = page.locator(".prompt-box")
    with page.expect_response("**/approve") as sent:
        box.get_by_role("button", name="Allow", exact=True).click()
    assert sent.value.ok
    append(session, _allowed(1))
    expect(box).to_have_count(0)
    append(session, _approval(2))
    expect(box).to_contain_text("make check-2")
    captures.save(page, "next-prompt")
    assert _covered(box) == []
    assert page.evaluate("said") == []
    # What the message said to a screen reader, the prompt now says itself.
    expect(page.locator(".prompts")).to_have_attribute("aria-live", "polite")
    assert not errors


@SIZES
def test_a_message_on_another_session_stands_clear_of_a_prompts_buttons(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, width: int, height: int
) -> None:
    """A message the Sessions page raised came along to a waiting session, over its buttons.

    The message that this session waits goes, since its page shows the prompt.
    """
    from playwright.sync_api import expect

    asks = session_logs.write_run(tmp_path, "asks-AAA111", _talk(), live=True)
    other = session_logs.write_run(tmp_path, "other-BBB222", [], live=True)
    page, errors = _open_sessions(open_page, port, width, height)
    row = page.locator(".item").filter(has_text="asks-AAA111")
    expect(row).to_be_visible()
    append(asks, _approval(1))
    append(other, _approval(1))
    _hold_message(page, "asks-AAA111 needs you")
    _hold_message(page, "other-BBB222 needs you")
    row.locator("a.title").click()
    box = page.locator(".prompt-box")
    expect(page.locator(".card-conv .ci").last).to_be_in_viewport()
    said = page.locator(".toast").all_inner_texts()
    covered = _covered(box)
    captures.save(page, "another-session")
    assert said == ["other-BBB222 needs you"]
    assert covered == []
    assert not errors


@SIZES
def test_the_questions_page_takes_no_message_onto_its_forms(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, width: int, height: int
) -> None:
    """The Questions page kept the message that a session waits, over the last form in view.

    It drops the message only where it shows what the session waits on, never for a queued set.
    """
    from playwright.sync_api import expect

    for n in range(5):
        ask = _question(f"Which database for job {n}?", "PostgreSQL 17", "SQLite in WAL mode")
        session_logs.write_run(tmp_path, f"asked-{n}-AAA111", [ask], live=True)
    asks = session_logs.write_run(tmp_path, "asks-BBB222", [], live=True)
    other = session_logs.write_run(tmp_path, "other-CCC333", [], live=True)
    page, errors = _open_sessions(open_page, port, width, height)
    expect(page.locator(".item")).to_have_count(7)
    append(asks, _question("Which port?"))
    append(other, _question("Keep the cache?", wait=False), _approval(1))
    _hold_message(page, "asks-BBB222 needs you")
    _hold_message(page, "other-CCC333 needs you")
    page.get_by_role("link", name="Questions").click()
    forms = page.locator(".qset")
    expect(forms).to_have_count(7)
    said = page.locator(".toast").all_inner_texts()
    # The forms run past the screen's foot, where a message stood; below it nothing is hit.
    covered = [c for c in _covered(forms) if "needs you" in c]
    captures.save(page, "questions-page")
    assert said == ["other-CCC333 needs you"]
    assert covered == []
    assert not errors


@SIZES
def test_a_prompt_out_of_sight_still_raises_its_message(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, width: int, height: int
) -> None:
    """A reader up in the conversation, or in another widget on a phone, sees no prompt land."""
    from playwright.sync_api import expect

    session = session_logs.write_run(tmp_path, "asks-AAA111", _talk(), live=True)
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": height})
    page.goto(f"http://127.0.0.1:{port}/#/session/asks-AAA111")
    expect(page.locator(".card-conv .ci").last).to_be_in_viewport()
    if width == 390:
        page.get_by_role("button", name="Widgets", exact=True).click()
        page.locator(".wmenu").get_by_role("button", name="Budget", exact=True).click()
    else:
        box = page.locator(".conv-box")
        expect(box).to_contain_class("scrolled")
        box.hover()
        page.mouse.wheel(0, -900)
        expect(page.locator(".card-conv .ci").last).not_to_be_in_viewport()
        expect(box).not_to_contain_class("tail")
    append(session, _approval(1))
    expect(page.locator(".toast")).to_have_text("asks-AAA111 needs you")
    expect(page.locator(".prompt-box")).not_to_be_in_viewport()
    assert not errors


ENDED = {"type": "session.stop", "reason": "finish_session", "verification": "not_applicable"}
# The page's stream handle, which a dead run's page drops.
STREAM_CLOSED = "live === null"
ENDS = pytest.mark.parametrize(
    ("end", "word"), [([ENDED], "finished"), ([], "dead")], ids=["ended", "dead"]
)


@ENDS
def test_an_answered_question_of_an_ended_run_stays_answered(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, end: list[dict[str, Any]], word: str
) -> None:
    """A reload brought the box back, empty and enabled: only a resume journals the answer.

    A dead run's stream is closed, so its box stayed there disabled after Send.
    """
    from playwright.sync_api import expect

    rows = [_question("Which port?", wait=False), *end]
    session = session_logs.write_run(tmp_path, "ended-AAA111", rows)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/ended-AAA111")
    box, status = page.locator(".prompt-box"), page.locator("#crumb > .pill")
    saved = f"{word} · 1 answer saved for the resume"
    expect(status).to_have_text(f"{word} · 1 question pending")
    if word == "dead":
        page.wait_for_function(STREAM_CLOSED)
    box.get_by_role("textbox", name="Which port?").fill("8080")
    box.get_by_role("button", name="Send", exact=True).click()
    expect(status).to_have_text(saved)
    expect(box).to_have_count(0)
    captures.save(page, f"answered-{word}")
    page.reload()
    expect(status).to_have_text(saved)
    expect(page.locator(".card-conv .ci").last).to_be_visible()
    expect(box).to_have_count(0)
    assert ipc_questions.peek_question_answers(session, "question-1") == ("8080",)
    assert not errors


def test_a_dead_runs_refused_answer_closes_its_box(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """Its page hears of no answer given elsewhere: the box stayed open for another refused Send."""
    from playwright.sync_api import expect

    session = session_logs.write_run(tmp_path, "dead-AAA111", [_question("Which port?")])
    page, _errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/dead-AAA111")
    box = page.locator(".prompt-box")
    field = box.get_by_role("textbox", name="Which port?")
    field.fill("8080")
    expect(box.get_by_role("status")).to_have_text("Draft saved")
    page.wait_for_function(STREAM_CLOSED)
    assert ipc_questions.write_question_answers(session, "question-1", ["9090"])
    box.get_by_role("button", name="Send", exact=True).click()
    expect(box.get_by_role("status")).to_have_text(ipc.ANSWERED_ELSEWHERE)
    expect(field).to_have_value("8080")
    expect(box.get_by_role("button", name="Send", exact=True)).to_be_disabled()
    assert ipc_questions.peek_question_answers(session, "question-1") == ("9090",)


def test_an_ended_runs_question_answered_elsewhere_closes_its_box(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The box stayed open and its Send was refused."""
    from playwright.sync_api import expect

    rows = [_question("Which port?"), _question("Which host?", number=2, wait=False), ENDED]
    session = session_logs.write_run(tmp_path, "ended-AAA111", rows)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/ended-AAA111")
    boxes = page.locator(".prompt-box")
    field = page.get_by_role("textbox", name="Which port?")
    field.click()
    page.keyboard.type("8080")
    expect(boxes.filter(has=field).get_by_role("status")).to_have_text("Draft saved")
    assert ipc_questions.write_question_answers(session, "question-1", [""])  # skipped there
    assert ipc_questions.write_question_answers(session, "question-2", ["localhost"])
    expect(boxes).to_have_count(1)
    expect(boxes.get_by_role("status")).to_have_text(ipc.ANSWERED_ELSEWHERE)
    expect(field).to_have_value("8080")
    expect(field).to_be_focused()
    expect(boxes.get_by_role("button", name="Send", exact=True)).to_be_disabled()
    assert not errors


def test_an_answer_the_run_is_reading_brings_no_box_back(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The run deletes the answer's file before its journal row lands: the box came back between.

    A start that died asking asks again under the same id, and that is another question.
    """
    from playwright.sync_api import expect

    asked = {**_question("Which port?"), "ts": 1797930000.0}
    session = session_logs.write_run(tmp_path, "reads-AAA111", [asked], live=True)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/reads-AAA111")
    box = page.locator(".prompt-box")
    expect(box).to_have_count(1)
    assert ipc_questions.write_question_answers(session, "question-1", ["8080"])
    expect(box).to_have_count(0)
    page.evaluate(
        """() => { window.boxes = 0;
          new MutationObserver(rs => rs.forEach(r => { boxes += r.addedNodes.length; }))
            .observe(document.querySelector('.prompts'), { childList: true }); }"""
    )
    assert ipc_questions.read_question_answers(session, "question-1", timeout_s=1.0) == ("8080",)
    append(session, *_talk(1))
    expect(page.locator(".card-tools .call")).to_have_count(1)
    assert page.evaluate("boxes") == 0
    append(session, {**asked, "ts": asked["ts"] + 60})
    expect(box).to_have_count(1)
    assert not errors


def test_a_machines_answered_question_does_not_come_back(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The machine page rebuilt the box too, until the agent state's next turn took the answer."""
    from playwright.sync_api import expect

    rows = [*test_machine_browser._talk(1), _question("Which port?", wait=False)]
    loop = test_machine_browser.LOOP
    machine = test_machine_browser._machine(tmp_path, "asking", loop, [], rows, alive=True)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/machine/asking")
    box = page.locator(".prompt-box")
    box.get_by_role("textbox", name="Which port?").fill("8080")
    box.get_by_role("button", name="Send", exact=True).click()
    expect(box).to_have_count(0)
    page.reload()
    expect(page.locator(".conv .ci").first).to_be_visible()
    expect(box).to_have_count(0)
    state = machine / "states" / "0000-work"
    assert ipc_questions.peek_question_answers(state, "question-1") == ("8080",)
    assert not errors


NEXT_TURN = "the session reads the answer at its next turn"


@SIZES
def test_a_questions_note_follows_the_end_and_the_resume_of_its_run(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, width: int, height: int
) -> None:
    """The next turn stood in the note after the run had ended, until a reload.

    The box stays as it is, with what is typed in it. A resume waits on no question it carries.
    """
    from playwright.sync_api import expect

    rows = [_question("Which port?"), _question("Which host?", number=2, wait=False)]
    session = session_logs.write_run(tmp_path, "notes-AAA111", rows, live=True)
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": height})
    page.goto(f"http://127.0.0.1:{port}/#/session/notes-AAA111")
    port_field = page.get_by_role("textbox", name="Which port?")
    boxes = page.locator(".prompt-box")
    waiting, queued = boxes.filter(has=port_field), boxes.filter(has_text="Which host?")
    expect(queued.locator(":scope > .sub")).to_have_text(f"queued · {NEXT_TURN}")
    expect(waiting.locator(":scope > .sub")).to_be_empty()
    port_field.click()
    page.keyboard.type("8080")
    append(session, {"type": "session.resume", "mode": "run"})
    earlier = "asked by an earlier execution"
    expect(waiting.locator(":scope > .sub")).to_have_text(f"{earlier} · {NEXT_TURN}")
    append(session, ENDED)
    for box, kind in ((waiting, earlier), (queued, "queued")):
        expect(box.locator(":scope > .sub")).to_have_text(
            f"{kind} · the resume delivers the answer"
        )
    captures.save(page, "notes-ended")
    append(session, {"type": "session.resume", "mode": "run"})
    for box, kind in ((waiting, earlier), (queued, "queued")):
        expect(box.locator(":scope > .sub")).to_have_text(f"{kind} · {NEXT_TURN}")
    expect(port_field).to_be_focused()
    expect(port_field).to_have_value("8080")
    assert ipc_questions.write_question_answers(session, "question-1", ["9090"])
    expect(waiting.get_by_role("status")).to_have_text(ipc.ANSWERED_ELSEWHERE)
    expect(waiting.locator(":scope > .sub")).to_be_empty()  # a closed box takes no answer
    assert not errors


# Record how many times the conversation shows a text, at every frame from now on.
COUNT = """text => {
  const card = document.querySelector('.card-conv, .conv-card'), seen = new Set();
  (window.counts ||= {})[text] = seen;
  const look = () => {
    seen.add(card.innerText.split(text).length - 1);
    requestAnimationFrame(look);
  };
  look();
}"""
CALL = {"type": "model.call", "actor": "worker", "model": "m", "provider": "p"}
RETURNED = {"type": "model.result", "actor": "worker", "ok": True}


def _says(text: str) -> dict[str, Any]:
    """Return a `model.text_delta` row."""
    return {"type": "model.text_delta", "actor": "worker", "text": text}


def _runs(number: int) -> dict[str, Any]:
    """Return the `tool.call` row of a command."""
    argv = {"argv": ["make", f"check-{number}"]}
    return {"type": "tool.call", "name": "run_command", "call_id": number, "args_preview": argv}


def _ran(number: int) -> dict[str, Any]:
    """Return the `tool.result` row of a command."""
    result = {"type": "tool.result", "name": "run_command", "call_id": number, "ok": True}
    return {**result, "summary": "exit 0"}


def _counts(page: Page) -> dict[str, list[int]]:
    """Return the counts each recorded text had, over every frame since its record began."""
    return page.evaluate(
        "Object.fromEntries(Object.entries(counts).map(([text, seen]) => [text, [...seen]]))"
    )


@SIZES
def test_the_models_words_show_once_from_its_stream_to_the_end_of_its_command(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, width: int, height: int
) -> None:
    """After Allow they showed in the conversation and again under it until the command ended.

    They move there in one paint: at no frame are they gone.
    """
    from playwright.sync_api import expect

    thought, said, done = "Weigh the options.", "I will run the checks.", "All checks pass."
    streams = [CALL, {"type": "model.thinking_delta", "text": thought}, _says(said)]
    session = session_logs.write_run(tmp_path, "once-AAA111", streams, live=True)
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": height})
    page.goto(f"http://127.0.0.1:{port}/#/session/once-AAA111")
    live, items = page.locator(".card-conv .conv-live"), page.locator(".card-conv .ci")
    page.get_by_role("button", name="detail: collapsed").click()
    for text in (thought, said):
        expect(live).to_contain_text(text)
        page.evaluate(COUNT, text)
    append(session, {**RETURNED, "text": said}, _runs(1), {**_approval(1), "call_id": 1})
    expect(items.filter(has_text=said)).to_be_visible()
    with page.expect_response("**/approve"):
        page.locator(".prompt-box").get_by_role("button", name="Allow", exact=True).click()
    append(session, _allowed(1))
    expect(live).to_contain_text("worker working…")
    captures.save(page, "command-runs")
    append(session, _ran(1), CALL, _says(done))
    expect(live).to_have_text(done)
    page.evaluate(COUNT, done)
    stop = {"type": "session.stop", "reason": "finish_session", "verification": "passed"}
    append(session, {**RETURNED, "text": done}, stop)
    expect(items.filter(has_text="passed")).to_be_visible()
    expect(live).to_be_hidden()
    assert _counts(page) == {thought: [1], said: [1], done: [1]}
    assert not errors


def test_words_that_a_row_takes_along_mid_call_show_once(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """A child's end moved the words before it to the conversation, and the live block kept them.

    The words of a call that follows at once do not blank the last call's before they are there.
    """
    from playwright.sync_api import expect

    thought = "Weigh it.\nThen weigh it again."
    long = "A frame carries the last 6000 characters. " * 200
    streams = [CALL, {"type": "model.thinking_delta", "text": thought}, _says(f"{long}First part.")]
    session = session_logs.write_run(tmp_path, "parts-AAA111", streams, live=True)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/parts-AAA111")
    live, items = page.locator(".card-conv .conv-live"), page.locator(".card-conv .ci")
    page.get_by_role("button", name="detail: collapsed").click()
    for text in ("Then weigh it again.", "First part."):
        expect(live).to_contain_text(text)
        page.evaluate(COUNT, text)
    child = {"type": "parallel.child_activity", "activity": "finished", "detail": ""}
    append(session, {**child, "child": "kid-AAA111"}, _says(" Second part."))
    expect(items.last).to_contain_text("child kid-AAA111 finished")
    expect(live).to_have_text("Second part.")
    page.evaluate(COUNT, "Second part.")
    append(session, {**child, "child": "kid-BBB222"})
    expect(items.last).to_contain_text("child kid-BBB222 finished")
    expect(live).to_contain_text("worker working…")
    append(session, _says(" Third part."))
    expect(live).to_have_text("Third part.")
    page.evaluate(COUNT, "Third part.")
    append(session, RETURNED, _runs(1), _ran(1), CALL, _says("Another call."))
    expect(live).to_have_text("Another call.")
    expect(items.filter(has_text="make check-1")).to_be_visible()
    parts = ("Then weigh it again.", "First part.", "Second part.", "Third part.")
    assert _counts(page) == {part: [1] for part in parts}
    assert not errors


def test_a_retried_call_says_its_reply_from_the_start(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The live block glued the next attempt's words to those of the attempt that was cut."""
    from playwright.sync_api import expect

    session = session_logs.write_run(tmp_path, "cut-AAA111", [CALL, _says("I will run")], live=True)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/cut-AAA111")
    live, items = page.locator(".card-conv .conv-live"), page.locator(".card-conv .ci")
    expect(live).to_have_text("I will run")
    append(session, {"type": "provider.retry", "attempt": 1, "error": "after 9 s: stream cut"})
    expect(items.last).to_contain_text("(attempt 1 failed after 9 s): stream cut")
    expect(items.filter(has_text="I will run")).to_be_visible()
    expect(live).to_contain_text("worker working…")
    append(session, _says("I will run the checks."))
    expect(live).to_have_text("I will run the checks.")
    append(session, {"type": "model.result", "actor": "worker", "text": "I will run the checks."})
    expect(items.last).to_have_text("I will run the checks.")
    assert not errors


def test_a_read_ahead_of_the_frames_shows_the_words_once(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The conversation is read from the log, up to a poll ahead of the frame that ends the call.

    Here the read has the call's end and no frame does.
    """
    from playwright.sync_api import expect

    rows = [CALL, _says("I will run ")]
    session = session_logs.write_run(tmp_path, "ahead-AAA111", rows, live=True)
    start = {"type": "session.start", "mode": "run", "user_task": "Parse CSV rows"}
    ahead = [start, *rows, _says("the checks."), RETURNED, _runs(1)]
    body: dict[str, Any] = {"items": model.conversation_items(ahead), "operator_inputs": []}
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/ahead-AAA111")
    live, items = page.locator(".card-conv .conv-live"), page.locator(".card-conv .ci")
    expect(live).to_have_text("I will run")
    expect(items).to_have_count(1)
    page.evaluate(COUNT, "I will run")
    page.route("**/conversation", lambda route: route.fulfill(json=body))
    append(session, _says("the "))  # a frame, so the page reads the conversation again
    expect(items.filter(has_text="I will run the checks.")).to_be_visible()
    expect(live).to_contain_text("worker working…")
    page.unroute("**/conversation")
    append(session, _says("checks."), RETURNED, _runs(1))
    expect(page.locator(".card-tools .call")).to_have_count(1)
    expect(items.filter(has_text="I will run the checks.")).to_be_visible()
    assert _counts(page) == {"I will run": [1]}
    assert not errors


def test_a_read_under_way_when_the_call_ends_is_followed_by_another(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """That read lacks the call's words: they stay in the live block until the next one has them."""
    from playwright.sync_api import expect

    said = "I will run the checks."
    rows = [CALL, _says(said)]
    session = session_logs.write_run(tmp_path, "under-AAA111", rows, live=True)
    start = {"type": "session.start", "mode": "run", "user_task": "Parse CSV rows"}
    before: dict[str, Any] = {"items": model.conversation_items([start, *rows])}
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/under-AAA111")
    live, items = page.locator(".card-conv .conv-live"), page.locator(".card-conv .ci")
    expect(live).to_have_text(said)
    expect(items).to_have_count(1)
    page.evaluate(COUNT, said)
    reads: list[Route] = []

    def hold_the_first(route: Route) -> None:
        reads.append(route)
        if len(reads) > 1:
            route.continue_()

    page.route("**/conversation", hold_the_first)
    with page.expect_request("**/conversation"):
        append(session, _says(" Now."))
    append(session, RETURNED, _runs(1))
    expect(page.locator(".card-tools .call")).to_have_count(1)
    page.wait_for_timeout(1000)  # past the 900 ms a frame's read is held back
    assert len(reads) == 1  # one at a time: each folds the whole log
    reads[0].fulfill(json=before)
    expect(items.filter(has_text=said)).to_be_visible()
    expect(live).to_contain_text("worker working…")
    assert _counts(page) == {said: [1]}
    assert not errors


def test_the_live_block_goes_on_while_the_conversation_cannot_be_read(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The block waits for a read once a call ends, and no longer than until that read fails."""
    from playwright.sync_api import expect

    said, done = "I will run the checks.", "All checks pass."
    session = session_logs.write_run(tmp_path, "fails-AAA111", [CALL, _says(said)], live=True)
    page, _errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/fails-AAA111")
    live, items = page.locator(".card-conv .conv-live"), page.locator(".card-conv .ci")
    expect(live).to_have_text(said)
    expect(items).to_have_count(1)
    page.route("**/conversation", lambda route: route.fulfill(status=500, json={"error": "no"}))
    append(session, RETURNED, _runs(1))
    expect(live).to_contain_text("worker working…")
    append(session, _ran(1), CALL, _says(done))
    expect(live).to_have_text(done)
    page.unroute("**/conversation")
    append(session, _says(" Good."))
    expect(items.filter(has_text=said)).to_be_visible()
    expect(live).to_have_text(f"{done} Good.")


def test_a_machines_words_show_once_after_its_call_returns(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The machine page keeps its agent state's words in the same live block."""
    from playwright.sync_api import expect

    said = "I will run the checks."
    rows = [*test_machine_browser._talk(1), CALL, _says(said)]
    loop = test_machine_browser.LOOP
    machine = test_machine_browser._machine(tmp_path, "asking", loop, [], rows, alive=True)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/machine/asking")
    live, items = page.locator(".conv-card .conv-live"), page.locator(".conv-card .ci")
    expect(live).to_have_text(said)
    page.evaluate(COUNT, said)
    append(machine / "states" / "0000-work", {**RETURNED, "text": said}, _runs(9))
    expect(items.filter(has_text="make check-9")).to_be_visible()
    expect(live).to_contain_text("worker working…")
    assert _counts(page) == {said: [1]}
    # The next call's words show whole, though they hold the last call's.
    append(machine / "states" / "0000-work", _ran(9), CALL, _says(f"{said} They pass."))
    expect(live).to_have_text(f"{said} They pass.")
    assert not errors
