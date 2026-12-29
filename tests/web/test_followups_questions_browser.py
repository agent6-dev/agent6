from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest

from tests.web import captures, session_logs, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.browser
open_page = test_web_browser.open_page
port = test_web_browser.port


@pytest.mark.parametrize("width", [390, 1440])
def test_question_options_follow_the_answer_field(
    open_page: Callable[[int], tuple[Page, list[str]]],
    port: int,
    tmp_path: pathlib.Path,
    width: int,
) -> None:
    """A picked answer has a visible pressed state that follows typed changes too."""
    from playwright.sync_api import expect

    session_logs.write_run(
        tmp_path,
        "question-AAA111",
        [
            {
                "type": "question.prompt",
                "id": "q1",
                "questions": [{"question": "Which colour?", "options": ["Blue", "Green"]}],
            }
        ],
        live=True,
    )
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(f"http://127.0.0.1:{port}/#/session/question-AAA111")
    blue = page.get_by_role("button", name="Blue", exact=True)
    green = page.get_by_role("button", name="Green", exact=True)
    blue.click()
    expect(blue).to_have_attribute("aria-pressed", "true")
    expect(green).to_have_attribute("aria-pressed", "false")
    assert blue.evaluate("e => getComputedStyle(e).backgroundColor") != green.evaluate(
        "e => getComputedStyle(e).backgroundColor"
    )
    field = page.get_by_role("textbox", name="Which colour?")
    field.fill("Other")
    expect(blue).to_have_attribute("aria-pressed", "false")
    field.fill("Green")
    expect(green).to_have_attribute("aria-pressed", "true")
    captures.save(page, "question-selected")
    assert not errors


def _until(page: Page, cond: Callable[[], object], what: str) -> None:
    """Wait up to 10 s for a condition on disk, failing by name."""
    for _ in range(100):
        if cond():
            return
        page.wait_for_timeout(100)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.mark.parametrize("width", [390, 1280])
def test_a_question_form_keeps_a_draft_until_send(
    open_page: Callable[[int], tuple[Page, list[str]]],
    port: int,
    tmp_path: pathlib.Path,
    width: int,
) -> None:
    """The form opens with the draft, saves a change once per pause and on blur, and Send sends.

    Typed answers lived in the page alone, so a reload or another surface lost them.
    """
    from playwright.sync_api import expect

    from agent6.sessions import ipc_questions

    session = session_logs.write_run(
        tmp_path,
        "drafting-AAA111",
        [
            {
                "type": "question.prompt",
                "id": "question-1",
                "questions": [
                    {"question": "Which colour?", "options": ["Blue", "Green"]},
                    {"question": "Why?"},
                ],
            }
        ],
        live=True,
    )
    ipc_questions.write_question_draft(session, "question-1", ["Green", ""])
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": 900})
    saves: list[object] = []
    page.on(
        "request",
        lambda r: saves.append(r.post_data_json) if r.url.endswith("/draft") else None,
    )
    page.goto(f"http://127.0.0.1:{port}/#/session/drafting-AAA111")
    box = page.locator(".prompt-box")
    colour = box.get_by_role("textbox", name="Which colour?")
    why = box.get_by_role("textbox", name="Why?")
    note = box.get_by_role("status")
    expect(colour).to_have_value("Green")
    expect(why).to_have_value("")
    expect(box.get_by_role("button", name="Green", exact=True)).to_have_attribute(
        "aria-pressed", "true"
    )
    expect(note).to_have_text("Draft saved")
    send = box.get_by_role("button", name="Send", exact=True)
    expect(send).to_be_visible()
    captures.save(page, "question-draft")
    # One input event per key within one task: a per-key save would post thirteen times.
    page.evaluate(
        """() => {
          document.querySelector('.prompt-box [role=status]').textContent = '';
          const why = document.querySelectorAll('.prompt-box input.field')[1];
          for (const key of 'it reads well') {
            why.value += key;
            why.dispatchEvent(new Event('input'));
          }
        }"""
    )
    expect(note).to_have_text("Draft saved")
    assert saves == [{"id": "question-1", "draft": ["Green", "it reads well"]}]
    assert ipc_questions.read_question_draft(session, "question-1", 2) == ("Green", "it reads well")
    captures.save(page, "question-draft-saved")
    colour.fill("Blue")
    colour.blur()
    _until(
        page,
        lambda: (
            ipc_questions.read_question_draft(session, "question-1", 2) == ("Blue", "it reads well")
        ),
        "the blur to save the draft",
    )
    assert not ipc_questions.question_answers_written(session, "question-1")
    send.click()
    _until(page, lambda: ipc_questions.question_answers_written(session, "question-1"), "Send")
    assert ipc_questions.peek_question_answers(session, "question-1") == ("Blue", "it reads well")
    # The server publishes the answers, then removes the draft.
    draft = session / "questions" / "question-1.draft"
    _until(page, lambda: not draft.exists(), "the draft to go")
    assert not errors


@pytest.mark.parametrize(
    ("asked", "title", "said"),
    [
        (["Which colour?"], "Skip this question?", "an empty answer. agent6 cannot take it back."),
        (
            ["Which colour?", "Why?"],
            "Skip these questions?",
            "empty answers. agent6 cannot take them back.",
        ),
    ],
    ids=["one", "set"],
)
def test_an_all_empty_send_asks_before_the_agent_gets_empty_answers(
    open_page: Callable[[int], tuple[Page, list[str]]],
    port: int,
    tmp_path: pathlib.Path,
    asked: list[str],
    title: str,
    said: str,
) -> None:
    """An all-empty Send was refused with a message, so no question could be skipped here."""
    from playwright.sync_api import expect

    from agent6.sessions import ipc_questions

    session = session_logs.write_run(
        tmp_path,
        "skipping-AAA111",
        [
            {
                "type": "question.prompt",
                "id": "question-1",
                "questions": [{"question": q} for q in asked],
            }
        ],
        live=True,
    )
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/skipping-AAA111")
    send = page.locator(".prompt-box").get_by_role("button", name="Send", exact=True)
    question = page.get_by_role("alertdialog", name=title)
    send.click()
    expect(question).to_have_accessible_description(f"The agent gets {said}")
    expect(question.get_by_role("button", name="Cancel", exact=True)).to_be_focused()
    captures.save(page, f"question-skip-{len(asked)}")
    page.keyboard.press("Enter")
    expect(question).to_have_count(0)
    expect(send).to_be_focused()
    assert not ipc_questions.question_answers_written(session, "question-1")
    send.click()
    question.get_by_role("button", name="Skip", exact=True).click()
    _until(page, lambda: ipc_questions.question_answers_written(session, "question-1"), "the skip")
    assert ipc_questions.peek_question_answers(session, "question-1") == ("",) * len(asked)
    assert not errors


def test_a_refused_draft_save_shows_the_reason(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """A draft save the server refuses shows its reason beside Send, in place of Draft saved."""
    from playwright.sync_api import expect

    from agent6.sessions import ipc, ipc_questions

    session = session_logs.write_run(
        tmp_path,
        "refused-AAA111",
        [{"type": "question.prompt", "id": "question-1", "questions": [{"question": "Why?"}]}],
        live=True,
    )
    page, _errors = open_page(port)
    # Keep the stream from closing the field or supplying the same reason as the refusal.
    page.route("**/refused-AAA111/events", lambda route: None)
    page.goto(f"http://127.0.0.1:{port}/#/session/refused-AAA111")
    box = page.locator(".prompt-box")
    why = box.get_by_role("textbox", name="Why?")
    expect(why).to_be_visible()
    assert ipc_questions.write_question_answers(session, "question-1", ["from the terminal"])
    with page.expect_response("**/refused-AAA111/draft") as save:
        why.fill("late")
        why.blur()
    assert save.value.status == 422
    expect(box.get_by_role("status")).to_have_text(ipc.ANSWERED_ELSEWHERE)
    assert not (session / "questions" / "question-1.draft").exists()
