# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Prompt dispatch for a TUI view over a session's fold.

One modal per unanswered question the run waits on (approvals dock as a row
instead), its answer written to the session's file bridge, and the claim every
surface takes a prompt through. A queued question is announced once and opened
on request, so no modal stacks over a run that went on; so is a waiting one whose
modal Esc closed. A modal opens with the set's draft and saves it as the operator
types. A question another front-end answered closes its modal, which writes nothing.
Shared by the run views, the machine watch view and the Questions screen.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable, Collection
from typing import Any

from textual import app as textual_app

from agent6 import terminal
from agent6.sessions import ipc
from agent6.ui.tui import modals
from agent6.viewmodel.session import records as state_types

# What an answer given after its run stopped reading tells the operator: a resume re-asks.
SESSION_ANSWER_LOST = (
    "the session is not live; the answer reached nothing (a resume re-asks the prompt)"
)
MACHINE_ANSWER_LOST = (
    "machine is not running; the answer reached nothing (poke it to wake a waiting machine)"
)


class PromptDispatcher:
    """Pop each pending prompt once, keyed by session dir and prompt id.

    A session boundary restarts the id counters (`reset`); a machine's next agent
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
        # The modals still waiting on the operator, by claim key.
        self._open: dict[str, modals.QuestionModal] = {}

    def reset(self) -> None:
        """Forget every claimed prompt, at a session boundary."""
        self._seen.clear()

    def dispatch(self, session_dir: pathlib.Path, state: state_types.SessionState) -> None:
        """Push a modal for each waiting, unclaimed question; announce a queued one once.

        A question answered elsewhere closes its modal. A question a dead run left
        waiting is a queued one: its answer waits for the resume.

        Args:
            session_dir: The session the answers are written to.
            state: That session's fold.
        """
        for qp in state.questions:
            key = f"{session_dir}|{qp.id}"
            if qp.answered:
                # The journal holds an answer this modal did not write: it takes none now.
                closed = self._open.pop(key, None)
                if closed is not None:
                    closed.close_answered_elsewhere(on_top=self._app.screen is closed)
            elif not qp.blocking or not self._answerable():
                if self.claim(session_dir, qp.id):
                    first = (
                        terminal.escape_unprintable(qp.questions[0].question)
                        if qp.questions
                        else ""
                    )
                    drafted = (
                        f"; {ipc.DRAFT_SAVED}"
                        if ipc.read_question_draft(session_dir, qp.id, len(qp.questions))
                        else ""
                    )
                    self._app.notify(
                        f"{qp.id} {qp.kind()}{drafted}: {first}\n{self._reopen}",
                        timeout=8.0,
                    )
            elif self.claim(session_dir, qp.id):
                self._push(session_dir, qp, queued=False, live=True)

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
        if f"{session_dir}|{qp.id}" in self._open:
            return False
        if ipc.question_answers_written(session_dir, qp.id):
            return False  # answered here already; the run reads the file at its next turn
        # A waiting question opened here is claimed, so the dispatch never stacks a second.
        self.claim(session_dir, qp.id)
        self._push(session_dir, qp, queued=not (qp.blocking and live), live=live)
        return True

    def close_gone(self, session_dir: pathlib.Path, still_open: Collection[str]) -> None:
        """Close the session's modals whose set is no longer open: another surface answered it.

        Args:
            session_dir: The session.
            still_open: The ids of its sets still open.
        """
        prefix = f"{session_dir}|"
        for key in [k for k in self._open if k.startswith(prefix)]:
            if key.removeprefix(prefix) not in still_open:
                closed = self._open.pop(key)
                closed.close_answered_elsewhere(on_top=self._app.screen is closed)

    def _push(
        self, session_dir: pathlib.Path, qp: state_types.QuestionPrompt, *, queued: bool, live: bool
    ) -> None:
        """Push a question's modal, filled from its draft and saving to it."""

        def save(draft: tuple[str, ...]) -> None:
            ipc.write_question_draft(session_dir, qp.id, draft)

        modal = modals.QuestionModal(
            qp.id,
            qp.questions,
            from_harness=qp.from_harness,
            queued=queued,
            live=live,
            draft=ipc.read_question_draft(session_dir, qp.id, len(qp.questions)) or (),
            save_draft=save,
        )
        self._open[f"{session_dir}|{qp.id}"] = modal
        self._app.push_screen(modal, self._on_question(session_dir, qp, queued=queued))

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
        self, session_dir: pathlib.Path, qp: state_types.QuestionPrompt, *, queued: bool
    ) -> Callable[[tuple[str, ...] | None], None]:
        prompt_id = qp.id

        def cb(answers: tuple[str, ...] | None) -> None:
            if self._open.pop(f"{session_dir}|{prompt_id}", None) is None:
                self._app.notify(ipc.ANSWERED_ELSEWHERE, severity="warning", timeout=6.0)
                return
            if answers is None:
                # Esc: the question stays pending, with its draft when one was typed.
                left = f"{prompt_id} left unanswered"
                if ipc.read_question_draft(session_dir, qp.id, len(qp.questions)) is not None:
                    left += f"; {ipc.DRAFT_SAVED}"
                self._app.notify(f"{left}\n{self._reopen}", timeout=6.0)
                return
            if not queued and not self._answerable():
                self._app.notify(self._lost, severity="warning", timeout=6.0)
                return
            if not ipc.write_question_answers(session_dir, prompt_id, answers):
                self._app.notify(ipc.ANSWERED_ELSEWHERE, severity="warning", timeout=6.0)
                return
            if queued:
                self._app.notify(
                    f"{prompt_id} answered; the run reads it at its next turn"
                    if self._answerable()
                    else f"{prompt_id} answer saved; the resume delivers it"
                )

        return cb
