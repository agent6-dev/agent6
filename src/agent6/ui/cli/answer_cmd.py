# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Answer a run's pending question or approval without a terminal."""

from __future__ import annotations

import pathlib
import sys

from agent6.sessions import id, ipc
from agent6.sessions import layout as sessions_layout
from agent6.ui import keymap
from agent6.ui.cli import common
from agent6.viewmodel import format, listing
from agent6.viewmodel.session import records as state_types
from agent6.viewmodel.session import state as session_state


def _print_pending(
    layout: sessions_layout.SessionLayout, prompts: tuple[state_types.QuestionPrompt, ...]
) -> None:
    """Print each pending question set, its draft, and the command that answers it."""
    session_id = layout.session_id
    for prompt in prompts:
        draft = ipc.read_question_draft(layout.session_dir, prompt.id, len(prompt.questions))
        if ipc.question_answers_written(layout.session_dir, prompt.id):
            kind = "answer saved"
        elif listing.session_is_live(layout.session_dir):
            kind = prompt.kind()
        else:
            kind = "the run has ended; a resume reads the answer"
        if draft is not None:
            kind += f"; {ipc.DRAFT_SAVED}"
        print(f"{session_id} {prompt.id} ({kind}): {len(prompt.questions)} question(s)")
        for i, q in enumerate(prompt.questions, start=1):
            print(f"  {i}. {q.question}")
            if q.options:
                print(f"     options: {', '.join(q.options)}")
            if draft is not None and draft[i - 1]:
                print(f"     draft: {draft[i - 1]}")
        pick = f" --question {prompt.id}"
        texts = " ".join(["TEXT"] * len(prompt.questions))
        print(f"  answer with: agent6 answer {session_id}{pick} {texts}")


def _select(
    prompts: tuple[state_types.QuestionPrompt, ...], question_id: str
) -> state_types.QuestionPrompt | str:
    """Return the set to answer, or the refusal when the choice is missing or unknown."""
    if question_id:
        for prompt in prompts:
            if prompt.id == question_id:
                return prompt
        pending = ", ".join(p.id for p in prompts)
        return f"no pending question {question_id!r}; pending: {pending}"
    if len(prompts) > 1:
        return "several questions are pending; pick one with --question ID (a bare call lists them)"
    return next(iter(prompts))


def _write(
    layout: sessions_layout.SessionLayout,
    prompt: state_types.QuestionPrompt,
    answers: tuple[str, ...],
) -> int:
    """Write the answers to one set and say when the run reads them.

    Args:
        layout: The run.
        prompt: The set answered.
        answers: One answer per question, in order.

    Returns:
        The exit code: 0 when written or the set was printed, 2 on a refusal.
    """
    session_id = layout.session_id
    if len(answers) != len(prompt.questions):
        # Answers align to the questions by index; a short list would answer the wrong one.
        _print_pending(layout, (prompt,))
        if not answers:
            return 0
        print(
            f"\nERROR: {prompt.id} has {len(prompt.questions)} question(s);"
            f" {len(answers)} answer(s) given.",
            file=sys.stderr,
        )
        return 2
    if not ipc.write_question_answers(layout.session_dir, prompt.id, answers):
        common.refuse(f"{session_id}: {ipc.ANSWERED_ELSEWHERE}.")
        return 2
    given = f"answered {session_id} {prompt.id}"
    if not listing.session_is_live(layout.session_dir):
        given += f"; saved: `agent6 resume {session_id}` delivers it"
    elif not prompt.blocking:
        given += "; the run reads it at its next turn"
    print(format.answered_lines(given, answers))
    return 0


def _answer_approval(
    layout: sessions_layout.SessionLayout,
    prompt: state_types.ApprovalPrompt,
    answers: tuple[str, ...],
) -> int:
    """Print or answer the live approval through the shared bridge.

    Args:
        layout: The run.
        prompt: The open approval.
        answers: The operator's option word, or empty to list it.

    Returns:
        The exit code: 0 when answered or printed, 2 on a refusal.
    """
    options = tuple(
        entry.answer
        for entry in sorted(keymap.offered(prompt.answers), key=lambda entry: entry.standing)
    )
    words = ", ".join(options)
    if not answers:
        print(f"{layout.session_id} {prompt.id} (approval): {prompt.prompt}")
        print(f"  options: {words}")
        print(f"  answer with: agent6 answer {layout.session_id} OPTION")
        return 0
    if len(answers) != 1 or answers[0] not in options:
        common.refuse(f"{prompt.id}: give one option: {words}.")
        return 2
    if not ipc.write_answer(layout.session_dir, prompt.id, answers[0]):
        common.refuse(f"{layout.session_id}: {ipc.ANSWERED_ELSEWHERE}.")
        return 2
    print(f"answered {layout.session_id} {prompt.id}: {answers[0]}")
    return 0


def _cmd_answer(target: str, answers: tuple[str, ...], question_id: str | None = None) -> int:
    """Answer a pending question or approval, or print them when no answer is given.

    Args:
        target: The session id or prefix.
        answers: One answer per question, in order.
        question_id: The set to answer; needed when several are pending.

    Returns:
        The exit code: 0 when answered or printed, 2 on a refusal.
    """
    try:
        layout = common.resolve_session_layout(pathlib.Path.cwd(), target)
    except id.SessionIdError as exc:
        common.error(f"{exc}")
        return 2
    session_id = layout.session_id
    prompts = session_state.pending_questions(layout.session_dir)
    approval = (
        session_state.open_approval(layout.session_dir)
        if listing.session_is_live(layout.session_dir)
        else None
    )
    if approval is not None and question_id is None:
        if not answers and prompts:
            _print_pending(layout, prompts)
        return _answer_approval(layout, approval, answers)
    if not prompts:
        common.refuse(f"{session_id} has no pending question or approval.")
        return 2
    if not answers and question_id is None:
        _print_pending(layout, prompts)
        return 0
    prompt = _select(prompts, question_id or "")
    if isinstance(prompt, str):
        common.refuse(f"{session_id}: {prompt}.")
        return 2
    return _write(layout, prompt, answers)
