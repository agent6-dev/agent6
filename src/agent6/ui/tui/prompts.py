# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Prompt dispatch for a TUI view over a session's fold.

Announce each question once and open it on request. Approvals dock as a row.
A question modal opens with the set's draft and saves it as the operator
types. A question answered elsewhere leaves its closed dialog until the operator closes it.
Shared by the run views, the machine watch view and the Questions screen.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable, Collection
from typing import Any

from textual import app as textual_app

from agent6 import terminal
from agent6.sessions import ipc, ipc_questions, layout
from agent6.ui.tui import modals, theme
from agent6.viewmodel import questions, tail
from agent6.viewmodel.session import records as state_types
from agent6.viewmodel.session import state as session_state

# What an answer given after its run stopped reading tells the operator: a resume re-asks.
SESSION_ANSWER_LOST = (
    "the session is not live; the answer reached nothing (a resume re-asks the prompt)"
)
MACHINE_ANSWER_LOST = (
    "machine is not running; the answer reached nothing (poke it to wake a waiting machine)"
)


def _closed_by(answered_by: str) -> str:
    """Return what a closed form says of who answered its set."""
    by_parent = answered_by == ipc_questions.PARENT
    return ipc_questions.ANSWERED_BY_PARENT if by_parent else ipc.ANSWERED_ELSEWHERE


def _answerer(session_dir: pathlib.Path, question_id: str) -> str:
    """Return who answered a set that is open no more, from its file or, once read, the journal."""
    if (reply := ipc_questions.peek_question_reply(session_dir, question_id)) is not None:
        return reply.answered_by
    logs = tail.tail_events(session_dir / layout.LOGS_NAME, follow=False)
    asked = session_state.fold_session(logs).questions
    return next((qp.answered_by or "" for qp in asked if qp.id == question_id), "")


class PromptDispatcher:
    """Announce each pending prompt once, keyed by session dir and prompt id.

    A session boundary announces the pending ones again (`reset`); a machine's next agent
    state has its own dir. An answer submitted once `answerable` turns false (the
    worker died mid-modal) is dropped with the `lost` warning instead of written
    to a file nobody polls.
    """

    def __init__(
        self, app: textual_app.App[Any], *, answerable: Callable[[], bool], lost: str, menu: str
    ) -> None:
        """Bind the dispatcher to the app, its liveness check, the lost-answer text and its menu.

        Args:
            app: The app the modals and notices go to.
            answerable: Whether the run can read an answer now.
            lost: The warning for an answer given after the run stopped reading.
            menu: The view's menu holding "Answer a question", which a notice names.
        """
        self._app = app
        self._answerable = answerable
        self._lost = lost
        self._reopen = f"{menu} menu: Answer a question"
        self._seen: set[str] = set()
        # What the last toast about each set with a closed form says, by claim key.
        self._announced: dict[str, str] = {}
        # The modals still waiting on the operator, by claim key.
        self._open: dict[str, modals.QuestionModal] = {}
        # Who gave each answer seen on disk, by session, id and time asked (`answered_by`).
        self._answered: dict[tuple[pathlib.Path, str, float | None], str] = {}

    def reset(self) -> None:
        """Forget every claimed prompt, at a session boundary."""
        self._seen.clear()

    def dispatch(self, session_dir: pathlib.Path, state: state_types.SessionState) -> None:
        """Announce the waiting and queued questions whose forms are closed, without taking focus.

        A question answered elsewhere closes its form, whether or not the run has read the
        answer. A question a dead run left waiting is a queued one: its answer waits for the
        resume.

        Args:
            session_dir: The session the answers are written to.
            state: That session's fold.
        """
        for qp in state.questions:
            key = f"{session_dir}|{qp.id}"
            if (by := self.answered_by(session_dir, qp)) is not None:
                # Its own Send takes a form out of `_open`: another surface answered this one.
                closed = self._open.pop(key, None)
                if closed is not None:
                    closed.mark_answered_elsewhere(_closed_by(by))
            elif self.claim(session_dir, qp.id) and key not in self._open:
                first = (
                    terminal.escape_unprintable(qp.questions[0].question) if qp.questions else ""
                )
                drafted = (
                    f"; {ipc_questions.DRAFT_SAVED}"
                    if ipc_questions.read_question_draft(session_dir, qp.id, len(qp.questions))
                    else ""
                )
                self._announce(key, f"{qp.id} {qp.kind()}{drafted}: {first}", timeout=8.0)

    def _announce(self, key: str, said: str, *, timeout: float) -> None:
        """Raise a toast about a set and how to open its form, which then takes it back."""
        self._announced[key] = f"{said}\n{self._reopen}"
        self._app.notify(self._announced[key], timeout=timeout)

    def open_pending(self, session_dir: pathlib.Path, state: state_types.SessionState) -> bool:
        """Push the modal for the oldest pending question not already open.

        Args:
            session_dir: The session the answer is written to.
            state: That session's fold.

        Returns:
            Whether a modal opened; False when no question is pending.
        """
        live = self._answerable()
        return any(
            self.open_set(session_dir, qp, live=live) for qp in state.questions if not qp.answered
        )

    def open_set(
        self, session_dir: pathlib.Path, qp: state_types.QuestionPrompt, *, live: bool
    ) -> bool:
        """Push one set's modal, unless it is open already or answered here.

        Args:
            session_dir: The session the answer is written to.
            qp: The set.
            live: Whether the run reads an answer now.

        Returns:
            Whether the modal opened.
        """
        if not self.can_open(session_dir, qp):
            return False
        self.claim(session_dir, qp.id)
        self._push(session_dir, qp, queued=not (qp.blocking and live), live=live)
        return True

    def can_open(self, session_dir: pathlib.Path, qp: state_types.QuestionPrompt) -> bool:
        """Return whether a set takes an answer in a modal that is not open yet."""
        return f"{session_dir}|{qp.id}" not in self._open and not self.answered(session_dir, qp)

    def answered(self, session_dir: pathlib.Path, qp: state_types.QuestionPrompt) -> bool:
        """Return whether a set has an answer, in the journal or on disk for the run to read."""
        return self.answered_by(session_dir, qp) is not None

    def answered_by(self, session_dir: pathlib.Path, qp: state_types.QuestionPrompt) -> str | None:
        """Return who answered a set, in the journal or on disk for the run to read.

        The run deletes the file a moment before its journal row lands, so an answer seen once
        stands. A start that died asking asks again under the same id, at a later time.

        Args:
            session_dir: The session the answer is written to.
            qp: The set.

        Returns:
            `parent` for the parent's model and "" for anybody else; None until the journal or
            the disk has shown an answer to the set.
        """
        if qp.answered:
            return qp.answered_by or ""
        asked = (session_dir, qp.id, qp.asked_at)
        if asked not in self._answered:
            reply = ipc_questions.peek_question_reply(session_dir, qp.id)
            if reply is None:
                return None
            self._answered[asked] = reply.answered_by
        return self._answered[asked]

    def saved_answers(
        self, session_dir: pathlib.Path, state: state_types.SessionState
    ) -> list[str]:
        """Return a line per answer that waits on disk for the run, saying when the run reads it.

        Args:
            session_dir: The session the answers are written to.
            state: That session's fold.

        Returns:
            The lines; none for an answer that a paused run reads at once.
        """
        live = self._answerable()
        return [
            self._delivery(qp.id, by)
            for qp in session_state.open_questions(state, live)
            if not (qp.blocking and live) and (by := self.answered_by(session_dir, qp)) is not None
        ]

    def _delivery(self, question_id: str, answered_by: str) -> str:
        """Return when the run reads a question's answer, which waits on disk until then."""
        if self._answerable():
            by_parent = answered_by == ipc_questions.PARENT
            said = ipc_questions.ANSWERED_BY_PARENT if by_parent else "answered"
            return f"{question_id} {said}; the session reads it at its next turn"
        return f"{question_id} answer saved; the resume delivers it"

    def mark_gone(self, session_dir: pathlib.Path, still_open: Collection[str]) -> None:
        """Close the forms for sets another surface answered.

        Args:
            session_dir: The session.
            still_open: The ids of its sets still open.
        """
        prefix = f"{session_dir}|"
        for key in [k for k in self._open if k.startswith(prefix)]:
            if (question_id := key.removeprefix(prefix)) not in still_open:
                closed = self._open.pop(key)
                closed.mark_answered_elsewhere(_closed_by(_answerer(session_dir, question_id)))

    def _push(
        self, session_dir: pathlib.Path, qp: state_types.QuestionPrompt, *, queued: bool, live: bool
    ) -> None:
        """Push a question's modal in its toast's place, filled from its draft and saving to it."""

        def save(draft: tuple[str, ...]) -> None:
            # An answer from elsewhere can land between two refreshes, before the form closes.
            if not self.answered(session_dir, qp):
                ipc_questions.write_question_draft(session_dir, qp.id, draft)

        modal = modals.QuestionModal(
            qp.id,
            qp.questions,
            from_harness=qp.from_harness,
            queued=queued,
            live=live,
            parent_answers=live and questions.parent_can_answer(session_dir, qp),
            draft=ipc_questions.read_question_draft(session_dir, qp.id, len(qp.questions)) or (),
            save_draft=save,
        )
        key = f"{session_dir}|{qp.id}"
        self._open[key] = modal
        if key in self._announced:
            theme.withdraw(self._app, self._announced.pop(key))
        self._app.push_screen(modal, self._on_question(session_dir, qp, modal, queued=queued))

    def claim(self, session_dir: pathlib.Path, prompt_id: str) -> bool:
        """Claim a prompt for one surface.

        Every surface asks here, so a prompt answered on one screen never reopens
        on another before its answer event folds.

        Args:
            session_dir: The prompt's session.
            prompt_id: The prompt's id within it.

        Returns:
            True the first time, False once claimed.
        """
        key = f"{session_dir}|{prompt_id}"
        if key in self._seen:
            return False
        self._seen.add(key)
        return True

    def seen(self, session_dir: pathlib.Path, prompt_id: str) -> bool:
        """Return whether the prompt was claimed."""
        return f"{session_dir}|{prompt_id}" in self._seen

    def _on_question(
        self,
        session_dir: pathlib.Path,
        qp: state_types.QuestionPrompt,
        modal: modals.QuestionModal,
        *,
        queued: bool,
    ) -> Callable[[tuple[str, ...] | None], None]:
        prompt_id = qp.id
        key = f"{session_dir}|{prompt_id}"

        def cb(answers: tuple[str, ...] | None) -> None:
            if self._open.pop(key, None) is None:
                said = modal.closed_by if answers is None else ipc.ANSWERED_ELSEWHERE
                self._app.notify(said, severity="warning", timeout=6.0)
                return
            if answers is None:
                # Esc: the question stays pending, with its draft when one was typed.
                left = f"{prompt_id} left unanswered"
                if (
                    ipc_questions.read_question_draft(session_dir, qp.id, len(qp.questions))
                    is not None
                ):
                    left += f"; {ipc_questions.DRAFT_SAVED}"
                self._announce(key, left, timeout=6.0)
                return
            if not queued and not self._answerable():
                self._app.notify(self._lost, severity="warning", timeout=6.0)
                return
            if not ipc_questions.write_question_answers(session_dir, prompt_id, answers):
                self._app.notify(ipc.ANSWERED_ELSEWHERE, severity="warning", timeout=6.0)
                return
            if queued:
                self._app.notify(self._delivery(prompt_id, ""))

        return cb
