# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A child's question that goes to its parent's model: the parent's page, then the child's."""

from __future__ import annotations

import json
import pathlib
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pytest

from agent6.sessions import ipc_questions
from tests import launch_env
from tests.web import captures, session_logs, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.browser
browser = test_web_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port

PARENT = "parent-run-AAA111"
CHILD = f"{PARENT}-p1-l1"


def _append(session: pathlib.Path, *rows: dict[str, Any]) -> None:
    """Append rows to a session's journal, asked 2.5 minutes ago."""
    with (session / "logs.jsonl").open("a", encoding="utf-8") as log:
        log.writelines(json.dumps({"ts": time.time() - 150, **row}) + "\n" for row in rows)


def test_only_a_childs_approval_prompts_on_its_parents_page(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """The parent's page gets a row for the question, and no box, message, dialog or focus.

    The child's row keeps its status, and the child's own page takes the answer.
    """
    from playwright.sync_api import expect

    parent = session_logs.write_run(tmp_path, PARENT, [], live=True)
    (parent / "manifest.json").write_text(json.dumps({"session_id": PARENT, "mode": "run"}))
    child = session_logs.write_run(tmp_path, CHILD, [], live=True)
    launch_env.dispatched(child, parent=PARENT, parent_answers=True)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/{PARENT}")
    entry = page.locator(".composer textarea")
    entry.click()
    entry.press_sequentially("hi")

    questions = [{"question": "Which DB?", "options": ["pg", "sqlite"]}]
    _append(child, {"type": "question.prompt", "id": "question-1", "questions": questions})
    asked = {"type": "parallel.child_activity", "child": CHILD, "activity": "asked"}
    _append(parent, {**asked, "detail": "question-1"})
    expect(page.get_by_text(f"── child {CHILD} asked: question-1 ──")).to_be_visible()
    card = page.locator(".drawer details.card-children")
    expect(card.locator(":scope > summary")).to_have_text("children: 1 waiting")
    card.evaluate("e => { e.open = true; }")
    title = f"attempt 1 · waiting · question 2m · task of {CHILD}"
    headline = card.locator(".child-row > summary > *").first
    expect(headline).to_have_text(title, timeout=10_000)
    expect(page.get_by_role("link", name="Questions, 1 open")).to_be_visible(timeout=10_000)
    assert page.locator(".prompt-box, .toast, dialog[open]").count() == 0
    expect(entry).to_be_focused()
    expect(entry).to_have_value("hi")
    captures.save(page, "child-question-parent")

    relayed = {"id": "approval-1", "prompt": f"[attempt 1 {CHILD}] Allow run_command: ls"}
    _append(parent, {"type": "approval.prompt", **relayed, "answers": ["yes", "no"]})
    expect(page.locator(".prompt-box .q")).to_have_text(
        f"[attempt 1 {CHILD}] Allow run_command:", use_inner_text=True
    )

    page.goto(f"http://127.0.0.1:{port}/#/session/{CHILD}")
    box = page.locator(".prompt-box")
    expect(page.get_by_text("→ ask_user")).to_have_count(0)  # this fixture journals no call
    box.get_by_role("button", name="sqlite", exact=True).click()
    box.get_by_role("button", name="Send", exact=True).click()
    expect(box).to_have_count(0)
    assert ipc_questions.peek_question_answers(child, "question-1") == ("sqlite",)
    assert not ipc_questions.write_parent_answers(child, "question-1", ["pg"])
    assert not errors


def test_a_childs_page_names_the_parent_that_answered(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """The kept form read `already answered from another surface`, before and after the read."""
    from playwright.sync_api import expect

    questions = [{"question": "Which DB?"}]
    ask = {"type": "question.prompt", "id": "question-1", "questions": questions}
    child = session_logs.write_run(tmp_path, CHILD, [ask], live=True)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/{CHILD}")
    page.get_by_role("textbox", name="Which DB?").fill("Postgres")
    status = page.locator(".prompt-box").get_by_role("status")
    expect(status).to_have_text("Draft saved")
    assert ipc_questions.write_parent_answers(child, "question-1", ["sqlite"])
    _append(child, {"type": "loop.call.done"})  # the stream sends a frame per journal row
    expect(status).to_have_text("answered by parent")
    captures.save(page, "child-question-answered-by-parent")
    ipc_questions.clear_question_answers(child, "question-1")  # the child reads the answer
    answer = {"type": "question.answer", "id": "question-1", "answers": ["sqlite"]}
    _append(child, {**answer, "source": "parent", "unseen": False, "answered_by": "parent"})
    page.wait_for_timeout(500)
    expect(status).to_have_text("answered by parent")
    expect(page.get_by_role("textbox", name="Which DB?")).to_have_value("Postgres")
    assert not errors
