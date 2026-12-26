# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The Questions page's payload: the repository's open question sets, as the page draws them."""

from __future__ import annotations

import pathlib
import time
from typing import Any

from agent6.sessions import ipc
from agent6.viewmodel import questions


def payload(cwd: pathlib.Path, folds: questions.Folds) -> dict[str, Any]:
    """Return the repository's open question sets, for the Questions page and its nav count.

    Attributes:
        sets: The open sets, those a run waits on first, then oldest first.
        none_open: The line the page shows when no set is open.
        answered_elsewhere: The line an open form shows once its set closed elsewhere.

    Args:
        cwd: The repository.
        folds: The server's holder, so a poll reads only what each journal gained.

    Returns:
        The sets and the page's two lines.
    """
    now = time.time()
    return {
        "sets": [_question_set(s, now) for s in questions.open_sets(cwd, folds)],
        "none_open": questions.NONE_OPEN,
        "answered_elsewhere": ipc.ANSWERED_ELSEWHERE,
    }


def _question_set(s: questions.OpenSet, now: float) -> dict[str, Any]:
    """Return one open set as the Questions page draws it.

    Attributes:
        session: The run that asked; "" for a machine's agent state.
        machine: The machine instance that asked; "" for a run.
        state: The agent state's dir name; "" for a run.
        asker: The run's id, or the machine and its agent state.
        title: The run's task headline.
        status: `ended`, or the prompt's word while its run lives (`waiting`, `queued`).
        note: The line the set's form shows: when an ended run reads the answer, or that the
            run's parent can answer; "" otherwise.
        waits: Whether the run is paused on the set now.
        age: How long ago the set was asked (`12m`); "" when unknown.
        drafted: Whether a draft is saved.
        id: The set's id.
        questions: The questions, in order.
        questions[].question: The question.
        questions[].options: The answers it offers; empty for a free answer.
        from_harness: agent6 itself asked, outside the model's turns.

    Args:
        s: The set.
        now: The time the ages count to.

    Returns:
        The set's row.
    """
    row: dict[str, Any] = {
        "session": s.session_id,
        "machine": s.machine,
        "state": s.state,
        "asker": s.asker,
        "title": s.title,
        "status": s.status(),
        "note": s.note,
        "waits": s.waits,
        "age": s.age(now),
        "drafted": s.drafted,
        "id": s.prompt.id,
        "questions": [
            {"question": q.question, "options": list(q.options)} for q in s.prompt.questions
        ],
        "from_harness": s.prompt.from_harness,
    }
    return row
