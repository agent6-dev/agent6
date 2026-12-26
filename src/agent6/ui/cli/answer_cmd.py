# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Answer a run's pending question or approval, or list every open one of the repository."""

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
from agent6.viewmodel import format, listing, questions, tail
from agent6.viewmodel.session import records as state_types
from agent6.viewmodel.session import state as session_state


def _set_text(
    head: str,
    answer_dir: pathlib.Path,
    prompt: state_types.QuestionPrompt,
    command: str = "",
    note: str = "",
) -> str:
    """Return a set under its head line: each question, its options and draft, and its command.

    Args:
        head: The line naming the set.
        answer_dir: The dir holding the set's draft.
        prompt: The set.
        command: The command that answers it; "" names none.
        note: A line under the head: when an ended run reads the answer, or that the run's
            parent can answer.

    Returns:
        The lines, joined.
    """
    draft = ipc_questions.read_question_draft(answer_dir, prompt.id, len(prompt.questions))
    lines = [f"{head}: {grammar.plural(len(prompt.questions), 'question')}"]
    if note:
        lines.append(f"  {note}")
    for i, q in enumerate(prompt.questions, start=1):
        lines.append(f"  {i}. {terminal.escape_unprintable(q.question)}")
        if q.options:
            lines.append(f"     options: {terminal.escape_unprintable(', '.join(q.options))}")
        if draft is not None and draft[i - 1]:
            lines.append(f"     draft: {terminal.escape_unprintable(draft[i - 1])}")
    if command:
        lines.append(f"  answer with: {command}")
    return "\n".join(lines)


def _answer_command(session_id: str, prompt: state_types.QuestionPrompt) -> str:
    """Return the `agent6 answer` command that takes a run's question set."""
    texts = " ".join(["TEXT"] * len(prompt.questions))
    return f"agent6 answer {session_id} --question {prompt.id} {texts}"


def _pending_text(
    answer_dir: pathlib.Path, prompt: state_types.QuestionPrompt, asker: str, command: str
) -> str:
    """Return a pending question set, its draft, and the command that answers it."""
    draft = ipc_questions.read_question_draft(answer_dir, prompt.id, len(prompt.questions))
    note = ""
    if ipc_questions.question_answers_written(answer_dir, prompt.id):
        kind = "answer saved"
    elif listing.session_is_live(answer_dir):
        kind = prompt.kind()
        if questions.parent_can_answer(answer_dir, prompt):
            note = questions.PARENT_NOTE
    else:
        kind, note = questions.ENDED, questions.ENDED_NOTE
    if draft is not None:
        kind += f"; {ipc_questions.DRAFT_SAVED}"
    return _set_text(f"{asker} {prompt.id} ({kind})", answer_dir, prompt, command, note)


def _print_pending(
    layout: sessions_layout.SessionLayout, prompts: tuple[state_types.QuestionPrompt, ...]
) -> None:
    """Print each pending question set, its draft, and the command that answers it."""
    name = layout.session_id
    for prompt in prompts:
        print(_pending_text(layout.session_dir, prompt, name, _answer_command(name, prompt)))


def _choices(prompt: state_types.ApprovalPrompt) -> tuple[keymap.Answer, ...]:
    """Return the rows an approval offers, the standing answers last."""
    offered = keymap.offered(prompt.answers, host=ipc_approvals.is_host_scope(prompt.scope))
    return tuple(sorted(offered, key=lambda entry: entry.standing))


def _options(prompt: state_types.ApprovalPrompt) -> str:
    """Return an approval's offered values, each with its label."""
    return ", ".join(f"{entry.answer} ({entry.display_label})" for entry in _choices(prompt))


def _approval_command(session_id: str, prompt: state_types.ApprovalPrompt) -> str:
    """Return the `agent6 answer` command that answers this approval and no later one."""
    return f"agent6 answer {session_id} --approval {prompt.id} OPTION"


def _approval_text(asker: str, prompt: state_types.ApprovalPrompt, command: str) -> str:
    """Return an open approval, its options, and the command that answers it."""
    return (
        f"{asker} {prompt.id} (approval): {prompt.prompt}\n"
        f"  options: {_options(prompt)}\n"
        f"  answer with: {command}"
    )


def prompt_text(answer_dir: pathlib.Path, event: dict[str, object], *, machine: str = "") -> str:
    """Return the prompt a journal row asks, as `agent6 answer ID` prints it.

    Args:
        answer_dir: The session's state dir, or that of a machine's agent state.
        event: An `approval.prompt` or `question.prompt` row.
        machine: The machine whose agent state asks; "" for a session.

    Returns:
        The prompt, its options, and the command that answers it.
    """
    asked, name = session_state.fold_session([event]), answer_dir.name
    asker = questions.machine_asker(machine, name) if machine else name
    # `agent6 answer` takes a session id, which an agent state has not.
    view = f"agent6 attach --tui {machine}" if machine else ""
    # The row alone does not say who asks, the model or agent6 itself: the rows before it do.
    journal = tail.tail_events(answer_dir / sessions_layout.LOGS_NAME, follow=False)
    known = {q.id: q for q in session_state.fold_session(journal).questions}
    return "\n".join(
        [_approval_text(asker, p, view or _approval_command(name, p)) for p in asked.approvals]
        + [
            _pending_text(answer_dir, known.get(p.id, p), asker, view or _answer_command(name, p))
            for p in asked.questions
        ]
    )


def _cmd_answer_open(question_id: str | None, approval_id: str | None = None) -> int:
    """List the repository's open approvals and question sets; on a terminal, answer a picked set.

    Args:
        question_id: A `--question` given without a session, which is refused.
        approval_id: An `--approval` given without a session, which is refused.

    Returns:
        The exit code: 0 when listed, answered or left unanswered, 2 on a refusal.
    """
    if question_id is not None:
        common.refuse("--question needs a session: `agent6 answer ID --question QID`.")
        return 2
    if approval_id is not None:
        common.refuse("--approval needs a session: `agent6 answer ID --approval AID`.")
        return 2
    approvals = questions.open_approvals(pathlib.Path.cwd())
    sets = questions.open_sets(pathlib.Path.cwd(), questions.Folds())
    if not sets and not approvals:
        print("no open question or approval.")
        return 0
    for a in approvals:
        command = (
            _approval_command(a.session_id, a.prompt)
            if a.session_id
            else f"agent6 attach --tui {a.machine}"
        )
        print(_approval_text(a.asker, a.prompt, command))
    now = time.time()
    # On a terminal the prompt below the list takes a set's number; it offers no approval.
    asks = sys.stdin.isatty() and sys.stdout.isatty()
    for n, s in enumerate(sets, start=1):
        kind = s.status() + (f"; {ipc_questions.DRAFT_SAVED}" if s.drafted else "")
        age = s.age(now)
        when = f", asked {age} ago" if age else ""
        head = f"{n}) {s.asker} {s.prompt.id} ({kind}{when})"
        command = _answer_command(s.session_id, s.prompt) if s.session_id and not asks else ""
        print(_set_text(head, s.answer_dir, s.prompt, command, s.note))
    return _answer_picked(sets) if sets and asks else 0


def _answer_picked(sets: tuple[questions.OpenSet, ...]) -> int:
    """Ask which listed set to answer, then put its questions one by one, as `/answer` does.

    Args:
        sets: The sets listed, numbered from 1.

    Returns:
        The exit code: 0 when answered, left unanswered or none picked, 2 on a refusal.

    Raises:
        NoInputError: The input ended at the pick.
    """
    typed = steer_tty.tty_prompt(f"Answer which set? 1-{len(sets)}, Enter for none: ")
    if typed is None:
        raise common.NoInputError
    pick = typed.strip()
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
    if not answers:
        command = _approval_command(layout.session_id, prompt)
        print(_approval_text(layout.session_id, prompt, command))
        return 0
    values = {
        word: entry.answer
        for entry in _choices(prompt)
        for word in (entry.answer, entry.label, entry.display_label)
    }
    value = values.get(" ".join(answers).strip().lower())
    if value is None or any(not part.strip() for part in answers):
        common.refuse(f"{prompt.id}: give one option: {_options(prompt)}.")
        return 2
    if not ipc_approvals.write_answer(layout.session_dir, prompt.id, value):
        common.refuse(f"{layout.session_id}: {ipc.ANSWERED_ELSEWHERE}.")
        return 2
    print(f"answered {layout.session_id} {prompt.id}: {value}")
    return 0


def _cmd_answer(
    target: str,
    answers: tuple[str, ...],
    question_id: str | None = None,
    approval_id: str | None = None,
) -> int:
    """Answer a pending question or approval, or print them when no answer is given.

    Args:
        target: The session id or prefix.
        answers: One answer per question, in order.
        question_id: The set to answer; needed when several are pending.
        approval_id: The approval to answer; refused unless it is the open one.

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
    if approval_id is not None and (approval is None or approval.id != approval_id):
        if approval is not None or prompts:
            pending = approval.id if approval is not None else "none"
            common.refuse(f"{session_id}: no pending approval {approval_id!r}; pending: {pending}.")
        # Nothing was written: what stays open is listed, as a call with no answer lists it.
        _cmd_answer(target, ())
        return 2
    if approval is not None and question_id is None:
        if not answers and prompts:
            _print_pending(layout, prompts)
        return _answer_approval(layout, approval, answers)
    if approval is not None and not prompts:
        common.refuse(f"{session_id}: no pending question {question_id!r}. An approval is open:")
        _answer_approval(layout, approval, ())
        return 2
    return _answer_questions(layout, prompts, answers, question_id)


def _answer_questions(
    layout: sessions_layout.SessionLayout,
    prompts: tuple[state_types.QuestionPrompt, ...],
    answers: tuple[str, ...],
    question_id: str | None,
) -> int:
    """Answer one of a run's pending question sets, or print them when no answer is given.

    Args:
        layout: The run.
        prompts: Its pending sets.
        answers: One answer per question, in order.
        question_id: The set to answer; needed when several are pending.

    Returns:
        The exit code: 0 when answered or printed, 2 on a refusal.
    """
    session_id = layout.session_id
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
