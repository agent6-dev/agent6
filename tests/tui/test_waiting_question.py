# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The question a run waits on stands over the message box until it is answered.

It showed in a toast for 8 seconds; after that only `waiting · question` was left of it.
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import threading
from typing import Any

import pytest
from rich import cells
from textual import app as textual_app
from textual import events, widgets
from textual.widgets._toast import Toast

from agent6.sessions import event_log, ipc_questions, process
from agent6.tools import operator_prompts, schema
from agent6.ui.cli import interact
from agent6.ui.tui import composer, modals, theme
from tests.tui import test_saved_questions, waits

HEAD = "? question waiting: Tab from the message box opens it"
ASKED: dict[str, Any] = {
    "type": "question.prompt",
    "id": "question-1",
    "questions": [{"question": "Which database?", "options": ["postgres", "sqlite"]}],
    "wait": True,
}
ROW = f"{HEAD}\n    Which database?"
APPROVAL: dict[str, Any] = {
    "type": "approval.prompt",
    "id": "ap1",
    "prompt": "Allow run_command: ls",
    "answers": ["yes", "no"],
}
APPROVAL_ROW = "? Allow run_command: approval needed\n    ls"


def _append(run: pathlib.Path, *rows: dict[str, Any]) -> None:
    """Append rows to the run's journal, as its worker writes them."""
    with (run / "logs.jsonl").open("a", encoding="utf-8") as log:
        log.write("".join(json.dumps(row) + "\n" for row in rows))


def _live_run(tmp_path: pathlib.Path, *rows: dict[str, Any]) -> pathlib.Path:
    """Write a run whose worker is this process."""
    run = tmp_path / "asking-run-AAAAAA"
    run.mkdir()
    process.write_worker_pid(run, os.getpid())
    start = {"type": "session.start", "session_id": run.name, "mode": "run", "user_task": "move it"}
    _append(run, start, *rows)
    return run


def _row(app: test_saved_questions._App) -> str:
    """Return what stands over the message box, "" while nothing does."""
    item = app._conv.query_one("#conv-approval", widgets.Static)
    return str(item.render()) if item.display else ""


def _drawn(app: test_saved_questions._App) -> list[str]:
    """Return the screen's lines as the terminal shows them."""
    return [strip.text for strip in app.screen._compositor.render_strips()]


def toasts(app: textual_app.App[Any]) -> list[str]:
    """Return the text of each toast on the screen."""
    return [str(toast.render()) for toast in app.screen.query(Toast)]


def keep_toasts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have a toast stay until the app takes it back, however slow the machine is."""
    notify = theme.PlainNotify.notify

    def stays(self: Any, message: str, **options: Any) -> None:
        options["timeout"] = 600.0
        notify(self, message, **options)

    monkeypatch.setattr(theme.PlainNotify, "notify", stays)


async def _opened(app: test_saved_questions._App, pilot: Any) -> composer.SteerInput:
    """Wait for the conversation with the focus in its message box, and return the box."""
    await waits.wait_for(pilot, lambda: app.screen is app._conv, "the conversation")
    bar = app._conv.query_one("#conv-input", composer.SteerInput)
    await waits.wait_for(pilot, lambda: app.focused is bar, "the message box to take the focus")
    return bar


@pytest.mark.parametrize("elsewhere", [False, True], ids=["here", "elsewhere"])
def test_a_waiting_question_stands_over_the_message_box_until_its_answer(
    tmp_path: pathlib.Path, elsewhere: bool
) -> None:
    """The worker asks through the real gate and reads the answer this view or another gives.

    A message sent meanwhile says what it waits behind, and answers nothing.
    """
    run = _live_run(tmp_path)
    gate = operator_prompts.OperatorPrompts(
        questioner=interact.build_questioner(run),
        journal=event_log.EventSink(run / "logs.jsonl").emit,
        session_dir=run,
    )
    asked = ("Which database?\nBoth are set up.", "Keep the old table?", "Which schema owns it?")
    got: list[operator_prompts.QuestionAnswer] = []

    def ask() -> None:
        got.append(gate.ask(tuple(schema.UserQuestion(question=q) for q in asked), call_id=4))

    worker = threading.Thread(target=ask, daemon=True)

    async def scenario() -> None:
        app = test_saved_questions._App(run)
        async with app.run_test(size=(80, 24)) as pilot:
            bar = await _opened(app, pilot)
            await pilot.press("h", "i")
            worker.start()
            await waits.wait_for(pilot, lambda: _row(app) == f"{ROW}\n    +2 more", "the row")
            toast = f"question-1 waiting: {asked[0]}\nSession menu: Answer a question"
            await waits.wait_for(pilot, lambda: toast in app.notices, "the toast")
            app.clear_notifications()
            await pilot.pause()
            drawn = _drawn(app)
            at = next(i for i, line in enumerate(drawn) if HEAD in line)
            assert [line.strip() for line in drawn[at + 1 : at + 3]] == [
                "Which database?",
                "+2 more",
            ]
            assert drawn[at + 3].startswith("╭─ message the session"), drawn
            assert app.focused is bar and bar.text == "hi"

            await pilot.press("enter")
            assert "steer queued behind a waiting question; not yet delivered" in app.notices
            assert not ipc_questions.question_answers_written(run, "question-1")
            await pilot.press("y", "o")
            if elsewhere:
                assert ipc_questions.write_question_answers(run, "question-1", ["pg", "", ""])
            else:
                await pilot.press("tab")
                await waits.mounted(pilot, modals.QuestionModal)
                await pilot.press("p", "g", "ctrl+s")
            await waits.wait_for(pilot, lambda: _row(app) == "", "the row to go")
            assert app.focused is bar and bar.text == "yo"
            await waits.wait_for(pilot, lambda: bool(got), "the worker to read the answer")
            assert (got[0].status, got[0].answers) == ("answered", ("pg", "", ""))
            assert _row(app) == ""

    asyncio.run(scenario())


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
def test_no_toast_stands_over_the_dialog_of_the_question_it_announces(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int]
) -> None:
    """For 8 seconds the toast covered the choices, the answer field and Send with the same text.

    The toast after Esc, which says how to open the dialog again, stood over it for 6.
    """
    keep_toasts(monkeypatch)
    run = _live_run(tmp_path, ASKED)

    async def scenario() -> None:
        app = test_saved_questions._App(run)
        async with app.run_test(size=size, notifications=True) as pilot:

            async def opens_the_dialog_after(said: str) -> None:
                text = f"{said}\nSession menu: Answer a question"
                await waits.wait_for(pilot, lambda: text in toasts(app), "the toast")
                await pilot.press("tab")
                await waits.mounted(pilot, modals.QuestionModal)
                await waits.wait_for(
                    pilot, lambda: toasts(app) == ["copied selection"], "the other toast alone"
                )

            await _opened(app, pilot)
            app.notify("copied selection")
            await opens_the_dialog_after("question-1 waiting: Which database?")
            await pilot.press("escape")
            await opens_the_dialog_after("question-1 left unanswered")

    asyncio.run(scenario())


def test_an_execution_that_starts_announces_no_question_whose_dialog_is_open(
    tmp_path: pathlib.Path,
) -> None:
    """A start announces each open question again, so the toast came back over the dialog."""
    run = _live_run(tmp_path, ASKED)

    async def scenario() -> None:
        app = test_saved_questions._App(run)
        async with app.run_test(size=(80, 24)) as pilot:
            await _opened(app, pilot)
            await waits.wait_for(pilot, lambda: bool(app.notices), "the toast")
            await pilot.press("tab")
            dialog = await waits.mounted(pilot, modals.QuestionModal)
            app.notices.clear()
            folded = app.state.log_count
            _append(run, {"type": "session.resume", "turn": 2})
            await waits.wait_for(pilot, lambda: app.state.log_count > folded, "the start")
            app._tick()
            assert app.screen is dialog
            assert app.notices == []

    asyncio.run(scenario())


@pytest.mark.parametrize("killed", [False, True], ids=["stopped", "killed"])
def test_the_row_goes_when_the_session_ends(tmp_path: pathlib.Path, killed: bool) -> None:
    """Nothing waits on the question then, and Tab opens nothing."""
    run = _live_run(tmp_path, ASKED)

    async def scenario() -> None:
        app = test_saved_questions._App(run)
        async with app.run_test(size=(80, 24)) as pilot:
            await _opened(app, pilot)
            await waits.wait_for(pilot, lambda: _row(app) == ROW, "the row")
            if not killed:
                _append(run, {"type": "session.stop", "reason": "steer_abort"})
            process.write_worker_pid(run, 999999999)
            await waits.wait_for(pilot, lambda: not app.session_controllable(), "the end")
            await waits.wait_for(pilot, lambda: _row(app) == "", "the row to go")
            await pilot.press("tab")
            await pilot.pause()
            assert not isinstance(app.screen, modals.QuestionModal)

    asyncio.run(scenario())


def test_the_row_and_tab_go_on_to_the_next_question_that_waits(tmp_path: pathlib.Path) -> None:
    """A killed worker's question stays open beside the one its resume asks before it starts."""
    stash = {**ASKED, "id": "question-2", "questions": [{"question": "Stash the changes?"}]}
    run = _live_run(tmp_path, ASKED, stash)

    async def scenario() -> None:
        app = test_saved_questions._App(run)
        async with app.run_test(size=(80, 24)) as pilot:
            await _opened(app, pilot)
            await waits.wait_for(pilot, lambda: _row(app) == ROW, "the row")
            assert ipc_questions.write_question_answers(run, "question-1", ["pg"])
            await waits.wait_for(
                pilot, lambda: _row(app) == f"{HEAD}\n    Stash the changes?", "the next one's row"
            )
            await pilot.press("tab")
            await waits.mounted(pilot, modals.QuestionModal)
            await pilot.press("n", "o", "enter")
            assert ipc_questions.peek_question_answers(run, "question-2") == ("no",)
            await waits.wait_for(pilot, lambda: _row(app) == "", "the row to go")

    asyncio.run(scenario())


def test_the_row_stays_gone_while_the_run_reads_the_answer(tmp_path: pathlib.Path) -> None:
    """The run deletes the answer's file before its journal row lands: the row came back between.

    A start that died asking asks again under the same id, and that is another question.
    """
    asked = 1797930000.0
    run = _live_run(tmp_path, {**ASKED, "ts": asked})

    async def scenario() -> None:
        app = test_saved_questions._App(run)
        async with app.run_test(size=(80, 24)) as pilot:
            await _opened(app, pilot)
            await waits.wait_for(pilot, lambda: _row(app) == ROW, "the row")
            assert ipc_questions.write_question_answers(run, "question-1", ["pg"])
            await waits.wait_for(pilot, lambda: _row(app) == "", "the row to go")
            assert ipc_questions.read_question_answers(run, "question-1", timeout_s=1.0) == ("pg",)
            app._conv._poll()
            assert _row(app) == ""
            await pilot.press("tab")
            await pilot.pause()
            assert not isinstance(app.screen, modals.QuestionModal)
            _append(run, {**ASKED, "ts": asked + 60})
            await waits.wait_for(pilot, lambda: _row(app) == ROW, "the next question's row")

    asyncio.run(scenario())


def test_an_approval_keeps_its_place_over_a_waiting_question(tmp_path: pathlib.Path) -> None:
    """Tab reaches the approval's answers while one is open; the question's row comes back after."""
    run = _live_run(tmp_path, ASKED)

    async def scenario() -> None:
        app = test_saved_questions._App(run)
        async with app.run_test(size=(80, 24)) as pilot:
            await _opened(app, pilot)
            await waits.wait_for(pilot, lambda: _row(app) == ROW, "the row")
            _append(run, APPROVAL)
            await waits.wait_for(pilot, lambda: waits.answerable(app._conv), "the approval")
            assert _row(app) == APPROVAL_ROW
            await pilot.press("tab")
            await pilot.pause()
            assert not isinstance(app.screen, modals.QuestionModal)
            await waits.focus_answers(app._conv, pilot)
            await pilot.press("y")
            assert await waits.answer_written(run, pilot) == "yes"
            _append(run, {"type": "approval.answer", "id": "ap1", "approved": True})
            await waits.wait_for(pilot, lambda: _row(app) == ROW, "the question's row again")
            await pilot.press("tab")
            await waits.mounted(pilot, modals.QuestionModal)
            await pilot.press("p", "g", "enter")
            # Not back to `? allowed · ls`: the question took that line's place.
            await waits.wait_for(pilot, lambda: _row(app) == "", "the row to go")

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("prompt", "row"), [(ASKED, ROW), (APPROVAL, APPROVAL_ROW)], ids=["question", "approval"]
)
def test_a_row_draws_no_jump_button_at_the_end_of_the_conversation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, prompt: dict[str, Any], row: str
) -> None:
    """The row is laid out in two passes, and a poll between them read the end as a scroll up.

    The second pass can move the view to its end without a word, and then the button stayed.
    """
    read = {"type": "tool.result", "name": "read_file", "ok": True, "summary": "1 byte"}
    call = {"type": "tool.call", "name": "read_file", "args_preview": {"path": "a.py"}}
    run = _live_run(tmp_path, *[call, read] * 12)

    async def scenario() -> None:
        app = test_saved_questions._App(run)
        async with app.run_test(size=(80, 24)) as pilot:
            await _opened(app, pilot)
            conv = app._conv
            scroll, jump = conv._scroll(), conv.query_one("#conv-jump")
            await waits.wait_for(pilot, lambda: scroll.max_scroll_y > 5, "a full conversation")
            assert conv._timer is not None
            conv._timer.pause()  # the one poll until the row stands is the one between the passes
            drew: list[bool] = []

            def between(_scroll: object, _event: events.Resize) -> None:
                if not drew and _row(app) == row and not conv._at_bottom(scroll):
                    conv._poll()
                    drew.append(jump.display)

            with monkeypatch.context() as patched:
                patched.setattr(type(scroll), "on_resize", between, raising=False)
                _append(run, prompt)
                await waits.wait_for(pilot, lambda: bool(drew), "the poll between the passes")
            assert drew == [False]
            conv._timer.resume()
            await waits.wait_for(
                pilot, lambda: conv._at_bottom(scroll) and not jump.display, "the end, no button"
            )

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "rows",
    [({**ASKED, "wait": False},), (ASKED, {"type": "session.resume", "mode": "run"})],
    ids=["queued", "earlier-execution"],
)
def test_a_question_nothing_waits_on_takes_no_row(
    tmp_path: pathlib.Path, rows: tuple[dict[str, Any], ...]
) -> None:
    """Such a question shows in the toast and the menu, as before."""
    run = _live_run(tmp_path, *rows)

    async def scenario() -> None:
        app = test_saved_questions._App(run)
        async with app.run_test(size=(80, 24)) as pilot:
            await _opened(app, pilot)
            await waits.wait_for(
                pilot, lambda: any("question-1" in n for n in app.notices), "the toast"
            )
            app._conv._poll()
            assert _row(app) == ""
            await pilot.press("h", "i", "enter")
            assert "steer queued, not yet delivered" in app.notices

    asyncio.run(scenario())


@pytest.mark.parametrize("width", [80, 140])
def test_the_row_holds_the_question_to_one_line_of_the_width(
    tmp_path: pathlib.Path, width: int
) -> None:
    r"""A long first line is cut, in columns, and follows a resize; what does not print is escaped.

    Counted in characters, a Chinese question took two lines.
    """
    long = "\x1b[2J" + "数据库迁移到哪里 " * 30
    questions = [{"question": f"\n{long}\nsecond line"}, {"question": "And then?"}]
    run = _live_run(tmp_path, {**ASKED, "questions": questions})

    def cut(app: test_saved_questions._App, columns: int) -> bool:
        drawn = _drawn(app)
        at = next((i for i, line in enumerate(drawn) if HEAD in line), None)
        if at is None or drawn[at + 2].strip() != "+1 more":
            return False
        line = drawn[at + 1].rstrip()
        # One column of padding each side; a wide character cannot fill the last column.
        return (
            line.startswith("     \\x1b[2J数据库迁移到哪里 数")
            and line.endswith("…")
            and columns - 2 <= cells.cell_len(line) <= columns - 1
        )

    async def scenario() -> None:
        app = test_saved_questions._App(run)
        async with app.run_test(size=(width, 24)) as pilot:
            await _opened(app, pilot)
            await waits.wait_for(pilot, lambda: _row(app) != "", "the row")
            app.clear_notifications()
            await waits.wait_for(pilot, lambda: cut(app, width), f"one line of {width} columns")
            await pilot.resize_terminal(width - 13, 24)
            await waits.wait_for(pilot, lambda: cut(app, width - 13), "one line of the new width")

    asyncio.run(scenario())
