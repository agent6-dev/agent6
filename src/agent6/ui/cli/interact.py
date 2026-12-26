# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Operator interaction for a live run: the approver, the questioner and the away-mode."""

from __future__ import annotations

import contextlib
import os
import pathlib
import sys
from collections.abc import Callable, Sequence

from agent6 import portable, terminal
from agent6.sessions import ipc, ipc_approvals, ipc_questions, layout, process
from agent6.tools import operator_prompts, schema
from agent6.ui import keymap
from agent6.ui import steer as ui_steer
from agent6.ui.cli import console_render, steer_tty
from agent6.viewmodel import policy
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import records as state_types


def _pause(cv: console_render.ConsoleView | None) -> contextlib.AbstractContextManager[None]:
    """Return a pause of the console's spinner around a prompt; a no-op without a view."""
    return cv.pause() if cv is not None else contextlib.nullcontext()


def _note(text: str) -> None:
    """Print one `[agent6]` line on stderr, the stream a run with no terminal is read through."""
    print(f"[agent6] {text}", file=sys.stderr, flush=True)


def child_away_mode() -> ipc_approvals.AwayMode:
    """Return the away-mode a group's children run with.

    Returns:
        The parent's `AGENT6_DETACHED_AWAY` when valid, else `wait` with a terminal to
        attach from, else `deny`.
    """
    marker = os.environ.get("AGENT6_DETACHED_AWAY", "")
    if marker in ipc_approvals.AWAY_MODES:
        return marker
    return "wait" if portable.has_controlling_tty() else "deny"


def default_stdin_approver(
    prompt: str,
    choices: tuple[keymap.Answer, ...],
    *,
    policy_line: str = "",
    until: Callable[[], bool] | None = None,
) -> str | None:
    """Ask for a tool approval on /dev/tty, the fallback when no front-end answers.

    The payload renders on its own indented lines, the answer line dim below it.

    Args:
        prompt: `Allow <tool>: <payload>`.
        choices: The rows the prompt offers (`keymap.offered`).
        policy_line: The command sandbox to show above the answers, empty to omit it.
        until: Ends the wait early once it holds (the answer arrived by another route).

    Returns:
        An offered answer, or "no" for an empty line; None at the end of input or once `until`
        held. A line that matches no answer asks again.
    """
    suffix = keymap.approval_prompt_suffix(choices)
    again = f"{keymap.ASK_AGAIN} {suffix}"
    bold, dim, yellow, reset = "\033[1m", "\033[2m", "\033[33m", "\033[0m"
    # The text under judgment carries no sequence at all: conceal (SGR 8) hides what it wraps.
    head, payload = state_types.approval_parts(terminal.scrub_terminal_controls(prompt))
    policy_text = f"  {policy_line}\n" if policy_line else ""
    if payload:
        body = "\n".join(f"    {ln}" for ln in payload.splitlines())
        detail = f"\n\n{body}\n\n{policy_text}  "
        rendered = f"{bold}{yellow}?{reset} {bold}{head}:{reset}{detail}{dim}{suffix}{reset}"
        plain = f"? {head}:{detail}{suffix}"
        rendered_again, plain_again = f"  {dim}{again}{reset}", f"  {again}"
    elif policy_line:
        rendered = plain = f"{head}\n{policy_text}  {suffix}"
        rendered_again = plain_again = f"  {again}"
    else:
        rendered = plain = f"{prompt} {suffix}"
        rendered_again = plain_again = again
    # The stdin fallback prints to stdout, which may be a pipe, so it gets no escapes.
    while (line := steer_tty.tty_prompt(rendered, plain=plain, until=until)) is not None:
        if (answer := keymap.answer_for(line, choices)) is not None:
            return answer
        rendered, plain = rendered_again, plain_again
    return None


# What each line at the detach menu chooses; any other line asks again.
_AWAY_LINES = {
    "": "wait",
    "w": "wait",
    "wait": "wait",
    "a": "approve",
    "approve": "approve",
    "approve all": "approve",
    "d": "deny",
    "deny": "deny",
    "deny all": "deny",
}


def prompt_detach_away_mode(session_dir: pathlib.Path, scopes: tuple[str, ...]) -> None:
    """Ask, on detach, how prompts are handled while nothing watches, and record the answer.

    The default is wait: a deny throws the run's work away, wait pauses at the prompt
    and is resumable. Without a controlling terminal it is wait.

    Args:
        session_dir: The run's dir.
        scopes: Every scope in play; "approve all" grants each, since one blocked
            prompt from another would stall the run.
    """
    if not portable.has_controlling_tty():
        ipc_approvals.set_away_mode(session_dir, "wait")
        return
    print(
        "[agent6] Detaching where run_commands resolves to ask; nothing will be watching to"
        " approve.",
        file=sys.stderr,
    )
    lead, choice = "While away:", None
    while choice is None:
        line = steer_tty.tty_prompt(
            f"  {lead} [w]ait for a reattached front-end / [a]pprove all / [d]eny all? [w]: ",
            fall_back_to_stdin=False,
        )
        choice = _AWAY_LINES.get((line or "").strip().lower())
        lead = keymap.ASK_AGAIN
    if choice == "approve":
        for scope in scopes:
            ipc_approvals.set_session_allow(session_dir, scope)
        covered = "run_command and MCP tool call" if len(scopes) > 1 else "run_command"
        print(f"  -> approving every {covered}.", file=sys.stderr)
    elif choice == "deny":
        ipc_approvals.set_away_mode(session_dir, "deny")
        print("  -> denying run_commands until you reattach.", file=sys.stderr)
    else:
        ipc_approvals.set_away_mode(session_dir, "wait")
        print("  -> waiting; reattach (agent6 attach / the TUI) to approve.", file=sys.stderr)


def build_approver(
    session_dir: pathlib.Path,
    console_cell: Sequence[console_render.ConsoleView | None] | None = None,
    steer_cell: Sequence[ui_steer.SteerState | None] | None = None,
) -> operator_prompts.Approver:
    """Build the command approver, bridged to a live front-end when one is attached.

    A live front-end answers through the file bridge, awaited for as long as it lives;
    otherwise the terminal prompt asks, reading the same file while it waits, so an
    answer by another route lands too.

    Args:
        session_dir: The run's dir.
        console_cell: Holds the console view once it exists; paused around the prompt.
        steer_cell: Holds the steer state once it exists; an armed pause opens its
            menu right after the answer.

    Returns:
        The approver.
    """

    def approve(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        """Return one approval's answer: the front-end's, the away-mode's, or the terminal's."""
        # A run with no terminal says on stderr what it waits on and how it was answered.
        headless = not portable.has_controlling_tty()
        parked = False

        def park() -> None:
            nonlocal parked
            if parked:
                return
            head, payload = state_types.approval_parts(request.prompt)
            requester, allow, tool = head.partition("Allow ")
            who = requester.strip() if allow and requester else f"[session {session_dir.name}]"
            what = terminal.line_preview(tool or head)
            preview = f": {terminal.line_preview(payload)}" if payload else ""
            _note(
                f"waiting on {request.id} ({terminal.line_preview(who)} {what}{preview});"
                f" answer it with: agent6 attach {session_dir.name}"
            )
            parked = True

        def answered(
            answer: str, source: operator_prompts.Source
        ) -> operator_prompts.ApprovalAnswer:
            if parked or headless:
                verdict = ipc_approvals.record_answer(None, answer, request.scope, request.answers)
                _note(f"{request.id} {'approved' if verdict.approved else 'denied'} ({source})")
            return operator_prompts.ApprovalAnswer(answer, source)

        # A live front-end is always asked; away-mode governs only when nothing is attached.
        if process.frontend_is_live(session_dir):
            if headless:
                park()
            answer = ipc_approvals.read_answer(
                session_dir, request.id, interrupted=request.interrupted
            )
            if answer is not None:
                return answered(answer, "frontend")
        # Nothing attached: the detached run's away-mode governs.
        away = ipc_approvals.away_mode(session_dir)
        if away == "deny":
            # A stop can have ended a front-end's wait above.
            return answered("" if request.interrupted() else "no", "away-deny")
        if away == "wait" or headless:
            # Block until a front-end answers; a deny would discard the run's work.
            park()
            reply = ipc.await_frontend_reply(
                session_dir,
                lambda: ipc_approvals.read_answer(
                    session_dir,
                    request.id,
                    timeout_s=20.0,
                    dead_grace_s=8.0,
                    interrupted=request.interrupted,
                ),
                interrupted=request.interrupted,
            )
            return answered(reply or "", "await-frontend")
        steer = steer_cell[0] if steer_cell else None
        # The view is attached after the prompts are built, so it is read now.
        with _pause(console_cell[0] if console_cell else None):
            if steer is not None and steer.armed():
                steer_tty.tty_message("\n[agent6] pause armed: the menu opens after this answer.\n")
            answer_s = default_stdin_approver(
                request.prompt,
                keymap.offered(request.answers, host=ipc_approvals.is_host_scope(request.scope)),
                policy_line=policy.approval_line(
                    session_log.current_target(session_dir / layout.LOGS_NAME),
                    request.scope,
                    request.prompt,
                    request.sandbox,
                ),
                until=lambda: (
                    request.interrupted() or ipc_approvals.answer_written(session_dir, request.id)
                ),
            )
        source: operator_prompts.Source = "stdin"
        if answer_s is None:
            filed = ipc_approvals.read_answer(session_dir, request.id, timeout_s=0.0)
            if filed is None:
                answer_s = ""
            else:
                steer_tty.tty_message("[agent6] answered elsewhere.\n")
                answer_s, source = filed, "frontend"
        if steer is not None and steer.armed():
            return operator_prompts.ApprovalAnswer(answer_s, source, then=steer.prompt_now)
        return operator_prompts.ApprovalAnswer(answer_s, source)

    return approve


def _bridged(
    request: operator_prompts.QuestionRequest, reply: ipc_questions.QuestionReply
) -> operator_prompts.QuestionAnswer:
    """Return the outcome the bridge held: a front-end's answers, or the parent's own outcome.

    Args:
        request: The question prompt.
        reply: What its answer file held.

    Returns:
        The answers and who gave them, or an unanswered outcome carrying the dispatching
        session's note.
    """
    if reply.unanswered:
        return operator_prompts.QuestionAnswer(
            tuple("" for _ in request.questions),
            "parent",
            status="unanswered",
            note=reply.unanswered,
        )
    if reply.answered_by:
        return operator_prompts.QuestionAnswer(
            reply.answers, "parent", answered_by=reply.answered_by
        )
    return operator_prompts.QuestionAnswer(reply.answers, "frontend")


def _await_front_end(
    session_dir: pathlib.Path, request: operator_prompts.QuestionRequest
) -> operator_prompts.QuestionAnswer:
    """Wait for a front-end's answers to a question, for as long as the run is not stopped.

    Args:
        session_dir: The run's dir.
        request: The question prompt.

    Returns:
        The answers, or an unanswered outcome when a stop ended the wait.
    """
    reply = ipc.await_frontend_reply(
        session_dir,
        lambda: ipc_questions.read_question_reply(
            session_dir,
            request.id,
            timeout_s=20.0,
            dead_grace_s=8.0,
            interrupted=request.interrupted,
        ),
        interrupted=request.interrupted,
    )
    if reply is not None:
        answer = _bridged(request, reply)
        _note(f"{request.id} {answer.status} ({answer.source})")
        return answer
    _note(f"{request.id} unanswered: the wait was stopped")
    return operator_prompts.QuestionAnswer(
        tuple("" for _ in request.questions),
        "await-frontend",
        status="unanswered",
        note="the wait for a front-end was stopped: no answer",
    )


def build_questioner(
    session_dir: pathlib.Path,
    console_cell: Sequence[console_render.ConsoleView | None] | None = None,
) -> operator_prompts.Questioner:
    """Build the `ask_user` questioner, bridged to a live front-end when one is attached.

    Like `build_approver`: a run with no front-end and no terminal waits for a front-end,
    unless the away mode says not to.

    Args:
        session_dir: The run's dir.
        console_cell: Holds the console view once it exists; paused around the prompt.

    Returns:
        The questioner.
    """

    def ask(request: operator_prompts.QuestionRequest, /) -> operator_prompts.QuestionAnswer:
        """Return one question prompt's answers: the front-end's, the away-mode's, or the tty's."""
        questions = request.questions
        parked = False

        def park() -> None:
            nonlocal parked
            if not parked:
                _note(
                    f"waiting on {request.id}; answer it with: agent6 attach {session_dir.name}"
                    f" (or: agent6 answer {session_dir.name} TEXT)"
                )
            parked = True

        # A live front-end is always asked; away-mode is the fallback without one.
        if process.frontend_is_live(session_dir):
            # A run with no terminal says on stderr what it waits on and that it was answered.
            if not portable.has_controlling_tty():
                park()
            reply = ipc_questions.read_question_reply(
                session_dir, request.id, interrupted=request.interrupted
            )
            if reply is not None:
                answer = _bridged(request, reply)
                if parked:
                    _note(f"{request.id} {answer.status} ({answer.source})")
                return answer
        empty = tuple("" for _ in questions)
        away = ipc_approvals.away_mode(session_dir)
        if away == "deny":
            # The operator set the run not to wait for them; the log names what went unanswered.
            asked = "\n".join(
                f"  {q.question}" + (f" (options: {', '.join(q.options)})" if q.options else "")
                for q in questions
            )
            _note(f"{request.id} unanswered (away-deny):\n{terminal.escape_unprintable(asked)}")
            return operator_prompts.QuestionAnswer(
                empty,
                "away-deny",
                status="unanswered",
                note="no front-end attached; away mode deny: not queued, no answer",
            )
        if away == "wait" or not portable.has_controlling_tty():
            # Nothing can answer here: wait for a front-end, as the model asked.
            park()
            return _await_front_end(session_dir, request)
        with _pause(console_cell[0] if console_cell else None):
            stdin_answers = default_stdin_questioner(
                questions,
                until=lambda: (
                    request.interrupted()
                    or ipc_questions.question_answers_written(session_dir, request.id)
                ),
                session_dir=session_dir,
                question_id=request.id,
            )
        if stdin_answers is None:
            filed = ipc_questions.read_question_reply(session_dir, request.id, timeout_s=0.0)
            if filed is not None:
                steer_tty.tty_message("[agent6] answered elsewhere.\n")
                return _bridged(request, filed)
            steer_tty.tty_message("[agent6] the terminal gave no answer.\n")
            return operator_prompts.QuestionAnswer(
                empty,
                "stdin",
                status="unanswered",
                note="the terminal gave no answer: not queued",
            )
        return operator_prompts.QuestionAnswer(stdin_answers, "stdin")

    return ask


def ask_one_stdin(
    q: schema.UserQuestion,
    prefix: str = "",
    until: Callable[[], bool] | None = None,
    drafted: str = "",
) -> str | None:
    """Ask one question on /dev/tty; a digit picks an option, else the text is the answer.

    Args:
        q: The question.
        prefix: The number in a series.
        until: Ends the wait early once it holds.
        drafted: The operator's drafted answer, which an empty line keeps.

    Returns:
        The answer; None without a terminal or once `until` held.
    """
    lines = [
        f"{prefix}{q.question}",
        *(f"  {i}) {opt}" for i, opt in enumerate(q.options, start=1)),
        *([f"  draft: {drafted} (Enter keeps it)"] if drafted else []),
    ]
    prompt = terminal.escape_unprintable("\n".join(lines))
    ans = steer_tty.tty_prompt(prompt + "\n> ", fall_back_to_stdin=False, until=until)
    if ans is None:
        return None
    ans = ans.strip() or drafted
    if (index := operator_prompts.chosen_index(ans, len(q.options))) is not None:
        return q.options[index]
    return ans


def default_stdin_questioner(
    questions: tuple[schema.UserQuestion, ...],
    until: Callable[[], bool] | None = None,
    *,
    session_dir: pathlib.Path | None = None,
    question_id: str = "",
) -> tuple[str, ...] | None:
    """Ask each question on /dev/tty, then let the operator revise any answer in a series.

    Given the set's session dir and id, each question offers its drafted answer and every
    answer given saves the draft, so a dialog left early keeps what was entered.

    Args:
        questions: The questions.
        until: Ends the wait early once it holds.
        session_dir: The session the set's draft lives in; None keeps no draft.
        question_id: The set's id.

    Returns:
        The answers; None without a controlling terminal, at end of input, or once `until`
        held.

    Raises:
        KeyboardInterrupt: Ctrl-C, after saying the draft was saved.
    """
    saved = (
        ipc_questions.read_question_draft(session_dir, question_id, len(questions))
        if session_dir is not None
        else None
    )
    drafted = list(saved or ("",) * len(questions))

    def keep(entered: list[str]) -> None:
        """Save what was entered over the draft, unless another route closed the set."""
        if session_dir is not None and not (until is not None and until()):
            drafted[: len(entered)] = entered
            ipc_questions.write_question_draft(session_dir, question_id, drafted)

    try:
        return _ask_series(questions, until, drafted, keep)
    except KeyboardInterrupt:
        if session_dir is not None and any(drafted):
            steer_tty.tty_message(f"\n[agent6] {question_id}: {ipc_questions.DRAFT_SAVED}\n")
        raise


def _ask_series(
    questions: tuple[schema.UserQuestion, ...],
    until: Callable[[], bool] | None,
    drafted: Sequence[str],
    keep: Callable[[list[str]], None],
) -> tuple[str, ...] | None:
    """Ask the questions; with every answer empty, ask before sending, and on no start over.

    Args:
        questions: The questions.
        until: Ends the wait early once it holds.
        drafted: The drafted answer per question, offered as its default.
        keep: Saves the answers entered so far as the draft.

    Returns:
        The answers; None at end of input or once `until` held.
    """
    question = "Send empty answers?" if len(questions) > 1 else "Send an empty answer?"
    while True:
        answers = _answer_series(questions, until, drafted, keep)
        if answers is None or any(answers):
            return answers
        send = steer_tty.tty_confirm(question, until=until)
        if send is None:
            return None
        if send:
            return answers


def _answer_series(
    questions: tuple[schema.UserQuestion, ...],
    until: Callable[[], bool] | None,
    drafted: Sequence[str],
    keep: Callable[[list[str]], None],
) -> tuple[str, ...] | None:
    """Ask each question, then let the operator revise any answer in a series.

    Args:
        questions: The questions.
        until: Ends the wait early once it holds.
        drafted: The drafted answer per question, offered as its default.
        keep: Saves the answers entered so far as the draft.

    Returns:
        The answers; None at end of input or once `until` held.
    """
    answers: list[str] = []
    multi = len(questions) > 1
    for i, q in enumerate(questions, start=1):
        prefix = f"[{i}/{len(questions)}] " if multi else ""
        ans = ask_one_stdin(q, prefix, until, drafted[i - 1])
        if ans is None:
            return None
        answers.append(ans)
        keep(answers)
    while multi:  # blank sends
        summary = "\n".join(
            f"  {n}) {q.question} -> {a or '(empty)'}"
            for n, (q, a) in enumerate(zip(questions, answers, strict=True), start=1)
        )
        pick = steer_tty.tty_prompt(
            f"Review:\n{terminal.escape_unprintable(summary)}\n"
            "Enter to send, or a number to change that answer: ",
            fall_back_to_stdin=False,
            until=until,
        )
        if pick is None:
            return None
        if not pick.strip():
            break
        if (j := operator_prompts.chosen_index(pick.strip(), len(questions))) is not None:
            revised = ask_one_stdin(questions[j], until=until, drafted=answers[j])
            if revised is None:
                return None
            answers[j] = revised
            keep(answers)
    return tuple(answers)
