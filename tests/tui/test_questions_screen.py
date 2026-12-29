# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The Questions screen lists every open set and answers one in the question dialog."""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
from typing import Any

import pytest
from textual import app as textual_app
from textual import widgets
from textual.widgets._footer import FooterKey

from agent6 import paths
from agent6.sessions import ipc, ipc_questions, process
from agent6.ui.tui import home, modals
from agent6.ui.tui import questions as questions_screen
from tests import launch_env
from tests.tui import test_waiting_question, waits


class _Host(textual_app.App[None]):
    def __init__(self, repo: pathlib.Path) -> None:
        super().__init__()
        self._repo = repo
        self.notices: list[str] = []

    def on_mount(self) -> None:
        self.push_screen(questions_screen.QuestionsScreen(self._repo))

    def notify(self, message: Any, **kwargs: Any) -> None:  # pyrefly: ignore[missing-override-decorator]
        self.notices.append(str(message))
        super().notify(message, **kwargs)


def _run(repo: pathlib.Path, session_id: str, ask: dict[str, Any], *, live: bool) -> pathlib.Path:
    """Write a run asking one set; `live` records this process as its worker."""
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / session_id
    session_dir.mkdir(parents=True)
    rows = [
        {"type": "session.start", "session_id": session_id, "mode": "run", "user_task": "t"},
        {"type": "question.prompt", "id": "question-1", **ask},
    ]
    (session_dir / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    if live:
        process.write_worker_pid(session_dir, os.getpid())
    return session_dir


def _three_sets(repo: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Write a waiting set, a queued set with a draft and an ended run's set."""
    waiting = _run(
        repo,
        "waiting-run-AAAAAA",
        {"ts": 300.0, "questions": [{"question": "Which DB?", "options": ["pg", "sqlite"]}]},
        live=True,
    )
    queued = _run(
        repo,
        "queued-run-BBBBBB",
        {"ts": 100.0, "wait": False, "questions": [{"question": "Keep the cache?"}]},
        live=True,
    )
    ended = _run(
        repo,
        "ended-run-CCCCCC",
        {"ts": 200.0, "questions": [{"question": "Which port?"}, {"question": "Why?"}]},
        live=False,
    )
    ipc_questions.write_question_draft(queued, "question-1", ["yes, for now"])
    return waiting, queued, ended


def _rows(app: _Host) -> list[list[str]]:
    table = app.screen.query_one("#questions", widgets.DataTable)
    return [[str(cell) for cell in table.get_row_at(i)][1:] for i in range(table.row_count)]


@pytest.mark.parametrize("size", [(120, 40), (80, 24)])
def test_the_screen_lists_the_sets_and_answers_one_in_the_dialog(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int]
) -> None:
    """The waiting set leads; Enter opens a set with its draft, Esc keeps it, Send answers it."""
    monkeypatch.chdir(tmp_path)
    _waiting, queued, _ended = _three_sets(tmp_path)

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test(size=size) as pilot:
            screen = await waits.mounted(pilot, questions_screen.QuestionsScreen)
            table = screen.query_one("#questions", widgets.DataTable)
            assert table.border_title == "questions"
            assert _rows(app) == [
                ["waiting", "waiting-run-AAAAAA", "Which DB?"],
                ["queued; draft saved", "queued-run-BBBBBB", "Keep the cache?"],
                ["ended", "ended-run-CCCCCC", "Which port? (+1 more)"],
            ]
            # The table's own unshown Enter binding masked the screen's Answer in the footer.
            footer = screen.query_one(widgets.Footer)
            await waits.wait_for(
                pilot,
                lambda: "Answer" in [k.description for k in footer.query(FooterKey) if k.display],
                "Answer in the footer",
            )
            table.move_cursor(row=1)
            await pilot.press("enter")
            await waits.wait_for(
                pilot, lambda: isinstance(app.screen, modals.QuestionModal), "the dialog"
            )
            field = app.screen.query_one("#ans-0", widgets.Input)
            assert field.value == "yes, for now"
            await pilot.press("escape")
            await waits.wait_for(pilot, lambda: app.screen is screen, "Esc back to the list")
            assert app.notices[-1] == (
                "question-1 left unanswered; draft saved\nQuestions menu: Answer a question"
            )
            assert not ipc_questions.question_answers_written(queued, "question-1")

            await pilot.press("enter")
            await waits.wait_for(
                pilot, lambda: isinstance(app.screen, modals.QuestionModal), "the dialog again"
            )
            await pilot.press("ctrl+s")
            await waits.wait_for(pilot, lambda: app.screen is screen, "Send back to the list")
            assert ipc_questions.peek_question_answers(queued, "question-1") == ("yes, for now",)
            screen.action_refresh()
            assert [row[1] for row in _rows(app)] == ["waiting-run-AAAAAA", "ended-run-CCCCCC"]

            await pilot.press("escape")
            await waits.wait_for(
                pilot,
                lambda: not isinstance(app.screen, questions_screen.QuestionsScreen),
                "Esc to leave the list",
            )

    asyncio.run(scenario())


def test_the_hubs_toast_for_a_question_goes_when_the_list_opens_its_dialog(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`SESSION needs you` stood over the dialog of the question it announced."""

    def noticed(_title: str, _body: str) -> bool:
        return True

    monkeypatch.setattr(home.notify, "desktop_notify", noticed)
    test_waiting_question.keep_toasts(monkeypatch)
    monkeypatch.setattr(home, "_HUB_POLL_S", 0.2)
    asked = {"questions": [{"question": "Which DB?", "options": ["pg", "sqlite"]}]}
    run = _run(tmp_path, "asking-run-AAAAAA", asked, live=True)
    start, question = (run / "logs.jsonl").read_text().splitlines(keepends=True)
    (run / "logs.jsonl").write_text(start)

    async def scenario() -> None:
        app = home.Agent6HomeApp(paths.state_dir(tmp_path), tmp_path)
        async with app.run_test(size=(80, 24), notifications=True) as pilot:
            hub = await waits.mounted(pilot, home.HomeScreen)
            await waits.wait_for(pilot, lambda: hub._statuses == {run.name: "running"}, "the row")
            with (run / "logs.jsonl").open("a", encoding="utf-8") as log:
                log.write(question)

            def announced() -> bool:
                shown = test_waiting_question.toasts(app)
                return any(f"{run.name} needs you" in toast for toast in shown)

            await waits.wait_for(pilot, announced, "the toast")
            hub.action_open_questions()
            listed = await waits.mounted(pilot, questions_screen.QuestionsScreen)
            await waits.wait_for(pilot, lambda: bool(listed._sets), "the set")
            await pilot.press("enter")
            await waits.mounted(pilot, modals.QuestionModal)
            await waits.wait_for(pilot, lambda: not announced(), "the toast to go")

    asyncio.run(scenario())


@pytest.mark.parametrize("parent_answers", [True, False])
def test_a_childs_set_is_answered_in_a_dialog_that_says_its_parent_can_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, parent_answers: bool
) -> None:
    """A question that went to the parent's model was missing here; the columns stay as they are.

    With the key off the parent's own set stands for the child's waiting one, and no head
    names the parent.
    """
    monkeypatch.chdir(tmp_path)
    ask = {"ts": 200.0, "questions": [{"question": "Which DB?"}]}
    parent = _run(tmp_path, "parent-AAAAAA", ask, live=True)
    if parent_answers:  # the parent's own set is the relayed copy: none exists with the key on
        (parent / "logs.jsonl").write_text('{"type": "session.start", "mode": "run"}\n')
    child = _run(tmp_path, "parent-AAAAAA-p1-l1", {**ask, "ts": 100.0}, live=True)
    launch_env.dispatched(child, parent="parent-AAAAAA", parent_answers=parent_answers)
    queued = {"id": "question-2", "ts": 300.0, "wait": False, "questions": [{"question": "Why?"}]}
    with (child / "logs.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({"type": "question.prompt", **queued}) + "\n")

    async def scenario() -> tuple[list[list[str]], list[str]]:
        app, heads = _Host(tmp_path), list[str]()
        async with app.run_test(size=(120, 40)) as pilot:
            screen = await waits.mounted(pilot, questions_screen.QuestionsScreen)
            table = screen.query_one("#questions", widgets.DataTable)
            rows = _rows(app)
            for row, answer in ((1, "later"), (0, "pg")):  # an answered set leaves the list
                table.move_cursor(row=row)
                await pilot.press("enter")
                await waits.wait_for(
                    pilot, lambda: isinstance(app.screen, modals.QuestionModal), "the dialog"
                )
                heads.append(str(app.screen.query("#question-box > Static").first().render()))
                app.screen.query_one("#ans-0", widgets.Input).value = answer
                await pilot.press("ctrl+s")
                await waits.wait_for(pilot, lambda: app.screen is screen, "Send back to the list")
        return rows, heads

    rows, heads = asyncio.run(scenario())
    asker = child if parent_answers else parent
    assert rows == [
        ["waiting", asker.name, "Which DB?"],
        ["queued", child.name, "Why?"],
    ]
    queued_head = "queued: the session went on; it reads the answer at its next turn"
    assert heads == (
        [
            f"The agent is asking ({queued_head}; its parent can answer):",
            "The agent is asking (its parent can answer):",
        ]
        if parent_answers
        else [f"The agent is asking ({queued_head}):", "The agent is asking:"]
    )
    assert ipc_questions.peek_question_answers(child, "question-2") == ("later",)
    assert ipc_questions.peek_question_answers(asker, "question-1") == ("pg",)
    assert not ipc_questions.write_parent_answers(child, "question-2", ["now"])


def test_the_status_column_shows_whole_words_at_80_columns(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ended run's status read `the run has ended; …` at 80 columns; it is one word."""
    monkeypatch.chdir(tmp_path)
    _three_sets(tmp_path)

    async def scenario() -> dict[str, str]:
        app = _Host(tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await waits.mounted(pilot, questions_screen.QuestionsScreen)
            await pilot.pause()
            drawn = [strip.text for strip in app.screen._compositor.render_strips()]
        heads: dict[str, str] = {}
        for run in ("waiting-run-AAAAAA", "queued-run-BBBBBB", "ended-run-CCCCCC"):
            line = next(line for line in drawn if run in line)
            heads[run] = " ".join(line[: line.index(run)].strip("│ ").split()[1:])
        return heads

    assert asyncio.run(scenario()) == {
        "waiting-run-AAAAAA": "waiting",
        "queued-run-BBBBBB": "queued; draft saved",
        "ended-run-CCCCCC": "ended",
    }


def test_a_questions_control_characters_show_escaped_in_the_list_and_the_dialog(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ESC `[2J` and U+009B in a question or an option reached the terminal raw.

    A picked option filled its answer field raw as well.
    """
    monkeypatch.chdir(tmp_path)
    ask = {"question": "AA\x1b[2JBB CC\rDD EE\x9bFF", "options": ["o1\x1b[2Jx", "o3\x9bz"]}
    _run(tmp_path, "ctrl-run-AAAAAA", {"ts": 100.0, "questions": [ask]}, live=True)

    def drawn(app: _Host) -> str:
        return "\n".join(strip.text for strip in app.screen._compositor.render_strips())

    async def scenario() -> tuple[str, str, str]:
        app = _Host(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.mounted(pilot, questions_screen.QuestionsScreen)
            await pilot.pause()
            listed = drawn(app)
            await pilot.press("enter")
            await waits.wait_for(
                pilot, lambda: isinstance(app.screen, modals.QuestionModal), "the dialog"
            )
            app.screen.query_one("#opt-0-0", widgets.Button).press()
            await pilot.pause()
            return listed, drawn(app), app.screen.query_one("#ans-0", widgets.Input).value

    listed, dialog, picked = asyncio.run(scenario())
    assert not {"\x1b", "\r", "\x9b"} & set(listed)
    assert not {"\x1b", "\r", "\x9b"} & set(dialog)
    assert r"AA\x1b[2JBB CC\rDD EE\x9bFF" in listed
    assert r"AA\x1b[2JBB CC\rDD EE\x9bFF" in dialog
    assert r"o1\x1b[2Jx" in dialog and r"o3\x9bz" in dialog
    assert picked == r"o1\x1b[2Jx"


def test_terminal_questions_send_the_picked_option_not_its_escape(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The visible escape in an option became the answer; a draft must keep the same pick."""
    monkeypatch.chdir(tmp_path)
    option = "p\u200bg"
    ask = {"question": "A\u202eB?", "options": [option, r"p\u200bg"]}
    run = _run(tmp_path, "ctrl-run-AAAAAA", {"questions": [ask, ask]}, live=True)

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.mounted(pilot, questions_screen.QuestionsScreen)
            await pilot.press("enter")
            await waits.mounted(pilot, modals.QuestionModal)
            await pilot.click("#opt-0-0")
            await pilot.click("#opt-1-0")
            await waits.wait_for(
                pilot,
                lambda: ipc_questions.read_question_draft(run, "question-1", 2) == (option, option),
                "the two picks",
            )
            await pilot.click("#opt-1-1")
            await waits.wait_for(
                pilot,
                lambda: (
                    ipc_questions.read_question_draft(run, "question-1", 2) == (option, r"p\u200bg")
                ),
                "the changed pick with the same label",
            )
            await pilot.press("escape")
            await waits.mounted(pilot, questions_screen.QuestionsScreen)
            await pilot.press("enter")
            await waits.mounted(pilot, modals.QuestionModal)
            await pilot.pause()
            shown = "\n".join(line.text for line in app.screen._compositor.render_strips())
            assert r"A\u202eB?" in shown and shown.count(r"p\u200bg") == 6
            assert "\u202e" not in shown and "\u200b" not in shown
            await pilot.press("ctrl+s")
            assert ipc_questions.peek_question_answers(run, "question-1") == (option, r"p\u200bg")

    asyncio.run(scenario())


@pytest.mark.parametrize("answerer", ["operator", "parent", "parent-read"])
def test_a_set_answered_elsewhere_withdraws_its_form(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, answerer: str
) -> None:
    """The next refresh withdraws the form without dropping keys into the table."""
    monkeypatch.chdir(tmp_path)
    waiting, _queued, _ended = _three_sets(tmp_path)

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            screen = await waits.mounted(pilot, questions_screen.QuestionsScreen)
            await pilot.press("enter")
            await waits.wait_for(
                pilot, lambda: isinstance(app.screen, modals.QuestionModal), "the dialog"
            )
            said = ipc.ANSWERED_ELSEWHERE if answerer == "operator" else "answered by parent"
            if answerer == "operator":
                assert ipc_questions.write_question_answers(waiting, "question-1", ["pg"])
            elif answerer == "parent":
                assert ipc_questions.write_parent_answers(waiting, "question-1", ["pg"])
            else:  # the run read the file before this refresh
                row = {"type": "question.answer", "id": "question-1", "answers": ["pg"]}
                with (waiting / "logs.jsonl").open("a", encoding="utf-8") as log:
                    log.write(
                        json.dumps({**row, "source": "parent", "answered_by": "parent"}) + "\n"
                    )
            screen.action_refresh()
            await pilot.pause()
            assert isinstance(app.screen, modals.QuestionModal)
            assert said in app.export_screenshot().replace("&#160;", " ")
            await pilot.press("escape")
            await waits.wait_for(pilot, lambda: app.screen is screen, "the dialog to close")
            await waits.wait_for(
                pilot,
                lambda: said in app.notices,
                "the answered-elsewhere notice",
            )
            if answerer != "parent-read":
                assert ipc_questions.peek_question_answers(waiting, "question-1") == ("pg",)

    asyncio.run(scenario())


def test_no_open_set_shows_one_line(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With nothing open, the screen says so in place of an empty table."""
    monkeypatch.chdir(tmp_path)

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            screen = await waits.mounted(pilot, questions_screen.QuestionsScreen)
            line = screen.query_one("#none-open", widgets.Static)
            assert line.display and str(line.render()) == "No question is open."
            assert not screen.query_one("#questions", widgets.DataTable).display

    asyncio.run(scenario())
