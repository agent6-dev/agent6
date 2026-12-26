from __future__ import annotations

import asyncio
import json
import os
import pathlib
from typing import Any

import pytest
from textual import widgets

from agent6 import paths
from agent6.sessions import ipc_questions, process
from agent6.ui.tui import app as tui_app
from agent6.ui.tui import modals
from tests.tui import waits


class _App(tui_app.Agent6TUI):
    def __init__(self, session_dir: pathlib.Path) -> None:
        super().__init__(session_dir)
        self.notices: list[str] = []

    def notify(self, message: Any, **kwargs: Any) -> None:  # pyrefly: ignore[missing-override-decorator]
        self.notices.append(str(message))
        super().notify(message, **kwargs)


def _question(repo: pathlib.Path, *, alive: bool, question: str = "Which DB?") -> pathlib.Path:
    saved = paths.state_dir(repo) / "sessions" / "runs" / "question-run-AAAAAA"
    saved.mkdir(parents=True)
    rows = [
        {"type": "session.start", "session_id": saved.name, "mode": "run", "user_task": "t"},
        {
            "type": "question.prompt",
            "id": "question-1",
            "questions": [{"question": question, "options": ["pg", "sqlite"]}],
            "wait": not alive,
        },
    ]
    (saved / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    process.write_worker_pid(saved, os.getpid() if alive else 999999999)
    return saved


def test_run_view_announces_a_dead_workers_question(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The actual run view dispatches a dead worker's pending question once without a modal."""
    monkeypatch.chdir(tmp_path)
    saved = _question(tmp_path, alive=False)

    async def scenario() -> None:
        app = _App(saved)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: app.worker_lost, "dead worker")
            await waits.wait_for(pilot, lambda: bool(app.state.questions), "question fold")
            for _ in range(3):
                app._tick()
                await pilot.pause()
            assert not isinstance(app.screen, modals.QuestionModal)
            assert [n for n in app.notices if "Run menu: Answer a question" in n] == [
                "question-1 waiting: Which DB?\nRun menu: Answer a question"
            ]

    asyncio.run(scenario())


def test_a_queued_questions_notice_shows_its_control_characters_escaped(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The notice for a queued question carried ESC `[2J` and U+009B raw to the terminal."""
    monkeypatch.chdir(tmp_path)
    saved = _question(tmp_path, alive=True, question="AA\x1b[2JBB EE\x9bFF")

    async def scenario() -> None:
        app = _App(saved)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(
                pilot, lambda: any("question-1" in n for n in app.notices), "the notice"
            )
        notice = next(n for n in app.notices if "question-1" in n)
        assert notice.startswith(r"question-1 queued: AA\x1b[2JBB EE\x9bFF"), notice

    asyncio.run(scenario())


@pytest.mark.parametrize("alive", [False, True])
def test_question_header_and_saved_notice_name_when_the_answer_is_read(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, alive: bool
) -> None:
    """The run view promises a next turn only while a worker can read the saved answer."""
    monkeypatch.chdir(tmp_path)
    saved = _question(tmp_path, alive=alive)

    async def scenario() -> None:
        app = _App(saved)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: bool(app.state.questions), "question fold")
            if not alive:
                await waits.wait_for(pilot, lambda: app.worker_lost, "dead worker")
            app.action_answer_question()
            await pilot.pause()
            modal = app.screen
            assert isinstance(modal, modals.QuestionModal)
            header = str(modal.query(widgets.Static).first().render())
            when = "its next turn" if alive else "the session has ended; a resume reads the answer"
            assert when in header
            if not alive:
                assert "the session went on" not in header
            modal.query_one("#opt-0-0", widgets.Button).press()
            await pilot.pause()
            await pilot.press("ctrl+s")
            await pilot.pause()
            expected = (
                "question-1 answered; the session reads it at its next turn"
                if alive
                else "question-1 answer saved; the resume delivers it"
            )
            assert expected in app.notices
            assert ipc_questions.read_question_answers(saved, "question-1", timeout_s=1.0) == (
                "pg",
            )

    asyncio.run(scenario())


def test_stop_modal_names_group_wait_and_conditional_resume(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stop does not promise every session a five-second wait or a resumable checkpoint."""
    monkeypatch.chdir(tmp_path)
    saved = _question(tmp_path, alive=True)

    async def scenario() -> None:
        app = _App(saved)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, app.session_controllable, "live worker")
            app.action_stop_now()
            await pilot.pause()
            modal = app.screen
            assert isinstance(modal, modals.ConfirmModal)
            body = str(modal.query(widgets.Static).first().render())
            assert "5s (30s for a group)" in body
            assert "A session `agent6 resume` accepts stays resumable." in body

    asyncio.run(scenario())


def test_the_question_dialog_keeps_a_draft_until_send(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At 140x40: the dialog opens with the draft, saves a change, Esc keeps it, Send sends it.

    Esc sent an empty answer per question, so the run went on without the typed text.
    """
    monkeypatch.chdir(tmp_path)
    saved = paths.state_dir(tmp_path) / "sessions" / "runs" / "draft-run-AAAAAA"
    saved.mkdir(parents=True)
    rows = [
        {"type": "session.start", "session_id": saved.name, "mode": "run", "user_task": "t"},
        {
            "type": "question.prompt",
            "id": "question-1",
            "questions": [{"question": "Which DB?", "options": ["pg", "sqlite"]}],
        },
    ]
    (saved / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    process.write_worker_pid(saved, os.getpid())
    ipc_questions.write_question_draft(saved, "question-1", ["postgres"])

    def field(app: _App) -> widgets.Input:
        return app.screen.query_one("#ans-0", widgets.Input)

    async def scenario() -> None:
        app = _App(saved)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: bool(app.state.questions), "waiting question")
            app.action_answer_question()
            await waits.wait_for(
                pilot,
                lambda: (
                    isinstance(app.screen, modals.QuestionModal)
                    and bool(app.screen.query("#ans-0"))
                ),
                "the question modal",
            )
            assert field(app).value == "postgres"
            assert str(app.screen.query_one("#question-submit", widgets.Button).label) == (
                "Send (ctrl+s)"
            )
            field(app).value = "postgres 16"
            await waits.wait_for(
                pilot,
                lambda: (
                    ipc_questions.read_question_draft(saved, "question-1", 1) == ("postgres 16",)
                ),
                "the paused change saved as the draft",
            )
            await pilot.press("escape")
            await waits.wait_for(
                pilot, lambda: not isinstance(app.screen, modals.QuestionModal), "Esc to close"
            )
            assert (
                "question-1 left unanswered; draft saved\nRun menu: Answer a question"
                in app.notices
            )
            assert not ipc_questions.question_answers_written(saved, "question-1")
            app._heartbeat_at = 0.0
            app._tick()
            assert app.waiting_label().endswith("question-1: draft saved")
            app.action_answer_question()
            await waits.wait_for(
                pilot,
                lambda: (
                    isinstance(app.screen, modals.QuestionModal)
                    and bool(app.screen.query("#ans-0"))
                ),
                "the reopened modal",
            )
            assert field(app).value == "postgres 16"
            await pilot.press("ctrl+s")
            await waits.wait_for(
                pilot,
                lambda: ipc_questions.question_answers_written(saved, "question-1"),
                "the answer",
            )
            assert ipc_questions.read_question_answers(saved, "question-1", timeout_s=1.0) == (
                "postgres 16",
            )
            assert not (saved / "questions" / "question-1.draft").exists()

    asyncio.run(scenario())
