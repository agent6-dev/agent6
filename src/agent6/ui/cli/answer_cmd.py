# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Answer a run's pending question or approval, or list every open question set."""

from __future__ import annotations

import pathlib
import sys
import time

from agent6 import grammar, terminal
from agent6.sessions import id, ipc, ipc_approvals, ipc_questions
from agent6.sessions import layout as sessions_layout
from agent6.tools import schema
from agent6.ui import keymap
from agent6.ui.cli import common, interact, steer_tty
from agent6.viewmodel import format, listing, questions
from agent6.viewmodel.session import records as state_types
from agent6.viewmodel.session import state as session_state


def _print_set(
    head: str,
    answer_dir: pathlib.Path,
    prompt: state_types.QuestionPrompt,
    session_id: str,
    note: str = "",
) -> None:
    """Print a set under its head line: each question, its options and draft, and its command.

    Args:
        head: The line naming the set.
        answer_dir: The dir holding the set's draft.
        prompt: The set.
        session_id: The run, for the command that answers it; "" prints none.
        note: A line under the head, such as when an ended run reads the answer.
    """
    draft = ipc_questions.read_question_draft(answer_dir, prompt.id, len(prompt.questions))
    print(f"{head}: {grammar.plural(len(prompt.questions), 'question')}")
    if note:
        print(f"  {note}")
    for i, q in enumerate(prompt.questions, start=1):
        print(f"  {i}. {terminal.escape_unprintable(q.question)}")
        if q.options:
            print(f"     options: {terminal.escape_unprintable(', '.join(q.options))}")
        if draft is not None and draft[i - 1]:
            print(f"     draft: {terminal.escape_unprintable(draft[i - 1])}")
    if session_id:
        texts = " ".join(["TEXT"] * len(prompt.questions))
        print(f"  answer with: agent6 answer {session_id} --question {prompt.id} {texts}")


def _print_pending(
    layout: sessions_layout.SessionLayout, prompts: tuple[state_types.QuestionPrompt, ...]
) -> None:
    """Print each pending question set, its draft, and the command that answers it."""
    session_id = layout.session_id
    for prompt in prompts:
        draft = ipc_questions.read_question_draft(
            layout.session_dir, prompt.id, len(prompt.questions)
        )
        note = ""
        if ipc_questions.question_answers_written(layout.session_dir, prompt.id):
            kind = "answer saved"
        elif listing.session_is_live(layout.session_dir):
            kind = prompt.kind()
        else:
            kind, note = questions.ENDED, questions.ENDED_NOTE
        if draft is not None:
            kind += f"; {ipc_questions.DRAFT_SAVED}"
        head = f"{session_id} {prompt.id} ({kind})"
        _print_set(head, layout.session_dir, prompt, session_id, note)


def _cmd_answer_open(question_id: str | None) -> int:
    """List every open question set of the repository; on a terminal, answer the one picked.

    Args:
        question_id: A `--question` given without a session, which is refused.

    Returns:
        The exit code: 0 when listed, answered or left unanswered, 2 on a refusal.
    """
    if question_id is not None:
        common.refuse("--question needs a session: `agent6 answer SESSION --question ID`.")
        return 2
    sets = questions.open_sets(pathlib.Path.cwd(), questions.Folds())
    if not sets:
        print(questions.NONE_OPEN)
        return 0
    now = time.time()
    for n, s in enumerate(sets, start=1):
        kind = s.status() + (f"; {ipc_questions.DRAFT_SAVED}" if s.drafted else "")
        age = s.age(now)
        when = f", asked {age} ago" if age else ""
        head = f"{n}) {s.asker} {s.prompt.id} ({kind}{when})"
        _print_set(head, s.answer_dir, s.prompt, s.session_id, s.note)
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return 0
    return _answer_picked(sets)


def _answer_picked(sets: tuple[questions.OpenSet, ...]) -> int:
    """Ask which listed set to answer, then put its questions one by one, as `/answer` does.

    Args:
        sets: The sets listed, numbered from 1.

    Returns:
        The exit code: 0 when answered, left unanswered or none picked, 2 on a refusal.
    """
    pick = (
        steer_tty.tty_prompt(f"Answer which set? 1-{len(sets)}, Enter for none: ") or ""
    ).strip()
    if not pick:
        return 0
    if not pick.isdigit() or not 1 <= int(pick) <= len(sets):
        common.refuse(f"no set {pick!r}; give a number from 1 to {len(sets)}.")
        return 2
    chosen = sets[int(pick) - 1]
    prompt = chosen.prompt
    asked = tuple(
        schema.UserQuestion(question=q.question, options=q.options) for q in prompt.questions
    )
    answers = interact.default_stdin_questioner(
        asked, session_dir=chosen.answer_dir, question_id=prompt.id
    )
    if answers is None:
        drafted = (
            ipc_questions.read_question_draft(chosen.answer_dir, prompt.id, len(asked)) is not None
        )
        print(
            f"{prompt.id} left unanswered" + (f"; {ipc_questions.DRAFT_SAVED}" if drafted else "")
        )
        return 0
    return _write(chosen.answer_dir, chosen.asker, prompt, answers, resume=chosen.session_id)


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
    answer_dir: pathlib.Path,
    who: str,
    prompt: state_types.QuestionPrompt,
    answers: tuple[str, ...],
    *,
    resume: str,
) -> int:
    """Write the answers to one set and say when the run reads them.

    Args:
        answer_dir: The dir the answer goes in.
        who: The run's id, or the machine and its agent state.
        prompt: The set answered.
        answers: One answer per question, in order.
        resume: The run a resume delivers the answer to; "" for a machine's agent state.

    Returns:
        The exit code: 0 when written, 2 on a refusal.
    """
    if not ipc_questions.write_question_answers(answer_dir, prompt.id, answers):
        common.refuse(f"{who}: {ipc.ANSWERED_ELSEWHERE}.")
        return 2
    given = f"answered {who} {prompt.id}"
    if resume and not listing.session_is_live(answer_dir):
        given += f"; saved: `agent6 resume {resume}` delivers it"
    elif not prompt.blocking:
        given += "; the session reads it at its next turn"
    print(terminal.escape_unprintable(format.answered_lines(given, answers)))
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
        answers: One value or label, or empty to list the options.

    Returns:
        The exit code: 0 when answered or printed, 2 on a refusal.
    """
    choices = keymap.offered(prompt.answers, host=ipc_approvals.is_host_scope(prompt.scope))
    ordered = sorted(choices, key=lambda entry: entry.standing)
    options = ", ".join(f"{entry.answer} ({entry.display_label})" for entry in ordered)
    if not answers:
        print(f"{layout.session_id} {prompt.id} (approval): {prompt.prompt}")
        print(f"  options: {options}")
        print(f"  answer with: agent6 answer {layout.session_id} OPTION")
        return 0
    values = {
        word: entry.answer
        for entry in choices
        for word in (entry.answer, entry.label, entry.display_label)
    }
    value = values.get(" ".join(answers).strip().lower())
    if value is None or any(not part.strip() for part in answers):
        common.refuse(f"{prompt.id}: give one option: {options}.")
        return 2
    if not ipc_approvals.write_answer(layout.session_dir, prompt.id, value):
        common.refuse(f"{layout.session_id}: {ipc.ANSWERED_ELSEWHERE}.")
        return 2
    print(f"answered {layout.session_id} {prompt.id}: {value}")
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
    return _write_given(layout, prompt, answers)


def _write_given(
    layout: sessions_layout.SessionLayout,
    prompt: state_types.QuestionPrompt,
    answers: tuple[str, ...],
) -> int:
    """Write the answers given on the command line, once they align to the questions.

    Args:
        layout: The run.
        prompt: The set answered.
        answers: One answer per question, in order.

    Returns:
        The exit code: 0 when written or the set was printed, 2 on a refusal.
    """
    if len(answers) != len(prompt.questions):
        # Answers align to the questions by index; a short list would answer the wrong one.
        _print_pending(layout, (prompt,))
        if not answers:
            return 0
        print(
            f"\nERROR: {prompt.id} has {grammar.plural(len(prompt.questions), 'question')};"
            f" {grammar.plural(len(answers), 'answer')} given.",
            file=sys.stderr,
        )
        return 2
    session_id = layout.session_id
    return _write(layout.session_dir, session_id, prompt, answers, resume=session_id)
