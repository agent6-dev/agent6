# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A child's question that goes to its parent's model interrupts nobody; the child shows it."""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import threading
from typing import Any

import pytest

from agent6.app.parallel import relay as child_watch
from agent6.sessions import event_log, ipc, ipc_approvals, ipc_questions, process
from agent6.tools import operator_prompts
from agent6.ui.cli import interact
from agent6.ui.tui import home, modals
from tests import launch_env
from tests.tui import test_saved_questions, test_waiting_question, waits

PARENT = "asking-run-AAAAAA"
CHILD = f"{PARENT}-p1-l1"
QUEUED: dict[str, Any] = {
    "type": "question.prompt",
    "id": "question-2",
    "questions": [{"question": "Keep the old table?"}],
    "wait": False,
}
# The child's own row once it has read its parent's answer.
PARENTS: dict[str, Any] = {
    "type": "question.answer",
    "id": "question-1",
    "answers": ["sqlite"],
    "source": "parent",
    "unseen": False,
    "answered_by": "parent",
}


@pytest.fixture
def family(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Write a live parent and its live child, whose questions go to the parent's model."""
    runs = tmp_path / "state" / "sessions" / "runs"
    runs.mkdir(parents=True)
    parent = test_waiting_question._live_run(runs)
    child = runs / CHILD
    child.mkdir()
    process.write_worker_pid(child, os.getpid())
    start = {"type": "session.start", "session_id": CHILD, "mode": "run", "user_task": "move it"}
    test_waiting_question._append(child, start)
    launch_env.dispatched(child, parent=PARENT, parent_answers=True)
    return parent, child


def test_only_a_childs_approval_prompts_in_its_parents_view(
    family: tuple[pathlib.Path, pathlib.Path],
) -> None:
    """The parent's watch puts the approval there, and no question: no toast, row or dialog."""
    parent, child = family
    emit = event_log.EventSink(parent / "logs.jsonl").emit
    prompts = operator_prompts.OperatorPrompts(
        approver=interact.build_approver(parent),
        questioner=interact.build_questioner(parent),
        journal=emit,
        session_dir=parent,
    )
    watch = child_watch.ChildWatch(prompts, parent, emit=emit)

    def poll() -> threading.Thread:
        """Poll once, on a thread: a watch that relays a prompt holds it until the answer."""
        args = (child, f"attempt 1 {CHILD}", "waiting")
        thread = threading.Thread(
            target=watch, args=args, kwargs={"parent_answers": True}, daemon=True
        )
        thread.start()
        return thread

    async def scenario() -> None:
        app = test_saved_questions._App(parent)
        async with app.run_test(size=(100, 30)) as pilot:
            bar = await test_waiting_question._opened(app, pilot)
            await pilot.press("h", "i")
            test_waiting_question._append(child, test_waiting_question.ASKED, QUEUED)
            asks = poll()
            await waits.wait_for(pilot, lambda: not asks.is_alive(), "a poll that relays nothing")
            rows = [
                f"── child {CHILD} asked: question-1 ──",
                f"── child {CHILD} asked: question-2 ──",
            ]
            await waits.wait_for(
                pilot,
                lambda: (
                    [ln.strip() for ln in test_waiting_question._drawn(app) if "asked:" in ln]
                    == rows
                ),
                "the parent's rows",
            )
            assert test_waiting_question._row(app) == ""
            assert (app.notices, app.screen, app.focused) == ([], app._conv, bar)
            app.action_answer_question()
            assert app.notices == ["no pending question"]
            assert (app.screen, app.focused, bar.text) == (app._conv, bar, "hi")

            approval = {"id": "approval-1", "prompt": "Allow run_command: ls"}
            test_waiting_question._append(
                child,
                {"type": "question.answer", "id": "question-1", "answers": ["pg"]},
                {"type": "approval.prompt", **approval, "answers": ["yes", "no"]},
            )
            relay = poll()
            asked = f"? [attempt 1 {CHILD}] Allow run_command: approval needed\n    ls"
            await waits.wait_for(
                pilot, lambda: test_waiting_question._row(app) == asked, "the approval's row"
            )
            (request,) = [a for a in app.state.approvals if not a.answered]
            assert ipc_approvals.write_answer(parent, request.id, "yes")
            await waits.wait_for(pilot, lambda: not relay.is_alive(), "the relay")
            assert ipc_approvals.answer_written(child, "approval-1")

    asyncio.run(scenario())


@pytest.mark.parametrize("beaten", ["", "parent", "parent-read", "operator"])
def test_the_childs_own_view_shows_its_question_and_takes_an_answer(
    family: tuple[pathlib.Path, pathlib.Path], beaten: str
) -> None:
    """Its dialog says who else can answer, and closes when somebody else is first.

    `parent-read` is a child that read its parent's answer before this view looked.
    """
    _parent, child = family
    test_waiting_question._append(child, test_waiting_question.ASKED)

    async def scenario() -> None:
        app = test_saved_questions._App(child)
        async with app.run_test(size=(100, 30)) as pilot:
            await test_waiting_question._opened(app, pilot)
            await waits.wait_for(
                pilot,
                lambda: test_waiting_question._row(app) == test_waiting_question.ROW,
                "the row",
            )
            await pilot.press("tab")
            dialog = await waits.mounted(pilot, modals.QuestionModal)
            head = str(dialog.query("#question-box > Static").first().render())
            assert head == "The agent is asking (its parent can answer):"
            await pilot.press("p", "g")
            if beaten:
                if beaten == "operator":
                    assert ipc_questions.write_question_answers(child, "question-1", ["sqlite"])
                elif beaten == "parent":
                    assert ipc_questions.write_parent_answers(child, "question-1", ["sqlite"])
                else:
                    test_waiting_question._append(child, PARENTS)
                closed = dialog.query_one("#question-closed")
                await waits.wait_for(pilot, lambda: closed.display, "the form to close")
                said = ipc.ANSWERED_ELSEWHERE if beaten == "operator" else "answered by parent"
                assert str(closed.render()) == said
                if beaten == "parent":  # who answered was seen on disk, and stands once it is gone
                    ipc_questions.clear_question_answers(child, "question-1")
                    app._tick()
                    assert str(closed.render()) == said
                await pilot.press("escape")
                await waits.wait_for(pilot, lambda: app.screen is app._conv, "Esc")
                assert app.notices[-1] == said
            else:
                await pilot.press("ctrl+s")
                await waits.wait_for(pilot, lambda: app.screen is app._conv, "Send")
                assert not ipc_questions.write_parent_answers(child, "question-1", ["sqlite"])
        if beaten in ("", "operator"):
            given = ipc_questions.peek_question_answers(child, "question-1")
            assert given == (("sqlite",) if beaten else ("pg",))

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("parent_answers", "prompt", "notices"),
    [
        (True, test_waiting_question.ASKED, []),
        (False, test_waiting_question.ASKED, [f"agent6: {CHILD} needs you"]),
        (True, test_waiting_question.APPROVAL, [f"agent6: {CHILD} needs you"]),
    ],
    ids=["question", "question, key off", "approval"],
)
def test_the_hub_announces_no_wait_that_the_parents_model_can_end(
    family: tuple[pathlib.Path, pathlib.Path],
    monkeypatch: pytest.MonkeyPatch,
    parent_answers: bool,
    prompt: dict[str, Any],
    notices: list[str],
) -> None:
    """With the group open, `CHILD needs you` went to the screen and the desktop."""
    parent, child = family
    launch_env.dispatched(child, parent=PARENT, parent_answers=parent_answers)
    (parent / "manifest.json").write_text(json.dumps({"mode": "run"}), encoding="utf-8")
    sent: list[str] = []

    def record(title: str, _body: str = "") -> bool:
        sent.append(title)
        return True

    monkeypatch.setattr(home.notify, "desktop_notify", record)

    async def scenario() -> list[str]:
        app = home.Agent6HomeApp(parent.parents[2], parent.parents[3])
        async with app.run_test(size=(140, 30)) as pilot:
            screen = await waits.mounted(pilot, home.HomeScreen)
            screen.action_toggle_children()
            assert [d.name for d in screen._runs] == [PARENT, CHILD]
            test_waiting_question._append(child, prompt)
            screen.action_refresh()
            assert screen._summaries[CHILD].status == "waiting"
            await pilot.pause()
            return [notice.title for notice in app._notifications]

    shown = asyncio.run(scenario())
    assert sent == notices
    assert [f"agent6: {title}" for title in shown] == notices
