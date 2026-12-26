# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The one gate every prompt to the operator goes through.

`OperatorPrompts` mints the prompt ids, clears a prompt's answer slot, journals the prompt
before asking and the answer after, records a standing answer, and names the tool call a
prompt gates. A front-end supplies only the two callables that answer (`Approver`,
`Questioner`) and say which source answered; it never journals.
"""

from __future__ import annotations

import dataclasses
import itertools
import pathlib
import sys
import threading
import time
import uuid
from collections.abc import Callable
from typing import Literal, Protocol

from agent6 import kinds, portable, terminal
from agent6.sessions import ipc, ipc_approvals, ipc_questions, journal, journal_operator, process
from agent6.tools import schema, waits

# Who answered, as the answer events journal it: the CLI's terminal ("stdin"), a live TUI, web
# or attach ("frontend"), a park until one attached ("await-frontend"), the detach choice
# ("away-deny"), no terminal and no front-end ("headless-default", empty answers), a standing
# grant ("session"), a machine state with nobody to ask ("headless"), an editor over ACP ("acp"),
# nobody within the editor's wait, which denies an approval and leaves a question unanswered
# ("timeout"), a queued question nobody has answered yet ("queued"), its answer taken at a later
# execution boundary ("late"), or the session that dispatched this one ("parent"): it gave its
# model's answer, or handed down that its own operator gave none.
Source = Literal[
    "stdin",
    "frontend",
    "await-frontend",
    "away-deny",
    "headless-default",
    "session",
    "headless",
    "acp",
    "timeout",
    "queued",
    "late",
    "parent",
]
# `answered`: the answers are in; `pending`: queued, they arrive later; `unanswered`: nobody could
# answer and nothing is queued.
QuestionStatus = Literal["answered", "pending", "unanswered"]


def never_interrupted() -> bool:
    """Return False for a prompt that waits for its operator."""
    return False


@dataclasses.dataclass(frozen=True, slots=True)
class ApprovalRequest:
    """One approval put to the operator, as journaled in `approval.prompt`.

    Attributes:
        id: The answer slot's key; a file-bridge front-end answers into `approvals/<id>.answer`.
        prompt: The line shown.
        scope: What a standing answer grants, "command", "mcp.<server>" or "host.<name>", or
            "host" for a literal address, which only "deny unlisted" answers; None offers none,
            so the operator is asked every time. One scope's grant is never consent for another.
        answers: The answers offered, as the bridge spells them; any other denies.
        call_id: The dispatched tool call the prompt gates; None for a verify the harness runs.
        interrupted: Ends a relay when its child no longer needs an answer.
        sandbox: The sandbox of the child whose approval this relays; None for the session's own
            approval, whose execution target states it.
    """

    id: str
    prompt: str
    scope: str | None
    answers: tuple[str, ...]
    call_id: int | None
    interrupted: Callable[[], bool] = never_interrupted
    sandbox: kinds.ApprovalSandbox | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class QuestionRequest:
    """One `ask_user` (or a pre-run question), as journaled in `question.prompt`.

    Attributes:
        id: The answer slot's key.
        questions: The questions put.
        call_id: The dispatched tool call the prompt gates; None for a pre-run question.
        wait: Whether the call waits for the answers; a queued prompt is answered later.
        interrupted: Ends a relay when its child no longer needs an answer.
    """

    id: str
    questions: tuple[schema.UserQuestion, ...]
    call_id: int | None
    wait: bool = True
    interrupted: Callable[[], bool] = never_interrupted


@dataclasses.dataclass(frozen=True, slots=True)
class ApprovalAnswer:
    """One approval's answer, who gave it, and what the gate made of it.

    An approver gives the first two and `then`; the gate sets the rest.

    Attributes:
        answer: The literal choice the gate applies, one the request offered; anything else
            denies. "" when the wait ended with no answer.
        source: Who answered, or who was asked when nobody did.
        id: The prompt's id.
        approved: The answer approves the call.
        standing: The gate recorded the answer for the scope's later calls.
        stopped: The request's `interrupted` ended the wait before anyone answered.
        then: Run by the gate once the answer is journaled; an armed pause opens its menu here.
    """

    answer: str
    source: Source
    id: str = ""
    approved: bool = False
    standing: bool = False
    stopped: bool = False
    then: Callable[[], None] | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class QuestionAnswer:
    """One question set's outcome: the answers, who gave them, and the state the call met.

    Attributes:
        answers: Aligned to the request's questions by index; a shorter tuple leaves the rest "";
            empty while pending.
        source: Who answered.
        status: `answered`, `pending` or `unanswered`; a person who left blanks answered.
        note: The state of the world the model reads when the status is not `answered`: the
            front-end claim, the away mode, whether the questions are queued.
        id: The prompt's id, set by the gate.
        answered_by: `parent` when the model of the session that dispatched this one gave the
            answers; "" for the operator's.
    """

    answers: tuple[str, ...]
    source: Source
    status: QuestionStatus = "answered"
    note: str = ""
    id: str = ""
    answered_by: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class LateAnswer:
    """The answers to a queued question, taken at an execution boundary.

    Attributes:
        id: The prompt's id.
        questions: The questions put.
        answers: One per question.
        answered_by: `parent` for the answers of the parent's model; "" for the operator's.
    """

    id: str
    questions: tuple[schema.UserQuestion, ...]
    answers: tuple[str, ...]
    answered_by: str = ""


class Approver(Protocol):
    """Answer one approval and say who answered."""

    def __call__(self, request: ApprovalRequest, /) -> ApprovalAnswer:
        """Answer the request, with "" when the wait ended and nobody had answered."""
        ...


class Questioner(Protocol):
    """Answer one question set and say who answered."""

    def __call__(self, request: QuestionRequest, /) -> QuestionAnswer:
        """Answer the request."""
        ...


class Journal(Protocol):
    """Where the gate's records go: a run's `EventSink.emit`."""

    def __call__(self, event: journal.Event, /) -> None:
        """Write one record."""
        ...


def unjournaled(event: journal.Event, /) -> None:
    """Write nothing: the journal of a gate built with no sink."""


def _default_approver(request: ApprovalRequest, /) -> ApprovalAnswer:  # pragma: no cover
    try:
        ans = input(f"{request.prompt} [y/N] ").strip().lower()
    except EOFError:
        return ApprovalAnswer("no", "stdin")
    return ApprovalAnswer("yes" if ans in {"y", "yes"} else "no", "stdin")


def chosen_index(typed: str, count: int) -> int | None:
    """Return the 0-based index a typed number from 1 to `count` names, or None for other text.

    A number is at most 5 ASCII digits: `isdigit` also passes `²` and 4,301 digits, which `int`
    refuses.

    Args:
        typed: The operator's stripped line.
        count: How many choices the prompt listed.

    Returns:
        The index, or None when the text names no choice.
    """
    if typed.isascii() and typed.isdigit() and len(typed) <= 5 and 1 <= int(typed) <= count:
        return int(typed) - 1
    return None


def _default_questioner(request: QuestionRequest, /) -> QuestionAnswer:  # pragma: no cover
    """Ask on stdin, one numbered prompt per question, when no front-end is wired.

    Args:
        request: The questions to ask.

    Returns:
        The answers; a stdin that is not a terminal answers "" for each so a run never hangs.
    """
    if not sys.stdin.isatty():
        return QuestionAnswer(
            tuple("" for _ in request.questions),
            "headless-default",
            status="unanswered",
            note="stdin is not a terminal: no answer, not queued",
        )
    answers: list[str] = []
    for q in request.questions:
        lines = [q.question, *(f"  {i}) {opt}" for i, opt in enumerate(q.options, start=1))]
        try:
            ans = input(terminal.escape_unprintable("\n".join(lines)) + "\n> ").strip()
        except EOFError:
            ans = ""
        if (index := chosen_index(ans, len(q.options))) is not None:
            ans = q.options[index]
        answers.append(ans)
    return QuestionAnswer(tuple(answers), "stdin")


def presence_note(session_dir: pathlib.Path) -> str:
    """Return the operator's presence as the model reads it.

    The front-end claim, else the terminal the run was started from, else the away mode.

    Args:
        session_dir: The session directory.

    Returns:
        "a front-end is attached", "a terminal is attached", or "no front-end or terminal
        attached; away mode <mode or unset>".
    """
    if process.frontend_is_live(session_dir):
        return "a front-end is attached"
    if portable.has_controlling_tty():
        return "a terminal is attached"
    return (
        "no front-end or terminal attached; away mode "
        f"{ipc_approvals.away_mode(session_dir) or 'unset'}"
    )


class OperatorPrompts:
    """Every prompt to the operator for one execution, journaled once.

    Args:
        approver: Answers approvals; stdin when None.
        questioner: Answers questions; stdin when None.
        journal: Takes every event the gate writes (a run's `EventSink.emit`).
        session_dir: Where the answer slots and standing choices live; None keeps no bridge.
    """

    def __init__(
        self,
        *,
        approver: Approver | None = None,
        questioner: Questioner | None = None,
        journal: Journal = unjournaled,
        session_dir: pathlib.Path | None = None,
        first_question: int = 1,
        pending: tuple[QuestionRequest, ...] = (),
        undelivered: tuple[LateAnswer, ...] = (),
    ) -> None:
        self._approver: Approver = approver or _default_approver
        self._questioner: Questioner = questioner or _default_questioner
        self._journal = journal
        self._session_dir = session_dir
        # An answer names its approval by id alone, so no two executions share one. A count would
        # repeat: a machine state run again has a new journal, in a dir of the same name.
        self._approval_tag = uuid.uuid4().hex[:8]
        self._approvals = itertools.count(1)
        # Question ids run on across executions, so an answer names one prompt in the journal.
        self._questions = itertools.count(first_question)
        self._pending: dict[str, QuestionRequest] = {request.id: request for request in pending}
        # Answers an earlier execution journaled and never read: the first collection has them.
        self._undelivered = list(undelivered)
        # Seconds spent blocked on the operator, a relayed child's prompts included; the loop
        # subtracts them from its wall clock.
        self.waited_s = 0.0
        # A child's watch relays its prompts while the loop asks its own: one at a time.
        self.one_at_a_time = threading.RLock()

    def approve(
        self,
        prompt: str,
        *,
        scope: str | None = None,
        answers: tuple[str, ...] | None = None,
        call_id: int | None = None,
        interrupted: Callable[[], bool] = never_interrupted,
        sandbox: kinds.ApprovalSandbox | None = None,
    ) -> ApprovalAnswer:
        """Ask, unless the session's standing answer for the scope already answers.

        The standing answer is read again once the gate is free: an ask that waited behind
        another takes the answer the operator gave meanwhile for its scope.
        The answer slot is cleared before the prompt is journaled: an execution's next id is
        predictable, so an answer written ahead of its prompt must never be the one consumed.
        The prompt lists the answers a front-end offers; the answer's `standing` says whether
        one for the scope was chosen, which this gate records.
        The prompt carries text a model wrote (an argv, a URL, an MCP payload), so the journal
        row and the approver's request hold it with each non-printable character escaped.

        Args:
            prompt: The line shown.
            scope: What a standing answer grants; None offers none.
            answers: The answers offered; by default a scope's four, or one call's two
                without a scope.
            call_id: The tool call the prompt gates.
            interrupted: Ends a relayed prompt without an operator answer.
            sandbox: The sandbox of the child whose approval this relays, set by the relay alone.

        Returns:
            The answer, with the verdict it journaled.
        """
        prompt = terminal.escape_unprintable(prompt)
        if answers is None:
            answers = ipc_approvals.SCOPE_ANSWERS if scope else ipc_approvals.ONE_CALL_ANSWERS
        request = ApprovalRequest(
            id=f"approval-{self._approval_tag}-{next(self._approvals)}",
            prompt=prompt,
            scope=scope,
            answers=answers,
            call_id=call_id,
            interrupted=self._interruption(interrupted),
            sandbox=sandbox,
        )
        if (standing := self._standing(request)) is not None:
            return standing
        started = time.monotonic()
        with waits.during(), self.one_at_a_time:
            try:
                if (standing := self._standing(request)) is not None:
                    return standing
                if self._session_dir is not None:
                    ipc_approvals.clear_answer(self._session_dir, request.id)
                self._journal(
                    journal_operator.ApprovalPrompt(
                        id=request.id,
                        prompt=prompt,
                        answers=answers,
                        scope=scope,
                        call_id=call_id,
                        sandbox=sandbox,
                    )
                )
                answer = self._approver(request)
                verdict = ipc_approvals.record_answer(
                    self._session_dir, answer.answer, scope, answers
                )
                self._journal(
                    journal_operator.ApprovalAnswer(
                        id=request.id,
                        approved=verdict.approved,
                        standing=verdict.standing,
                        source=answer.source,
                        call_id=call_id,
                    )
                )
                if answer.then is not None:
                    answer.then()
            finally:
                self.waited_s += time.monotonic() - started
        return dataclasses.replace(
            answer,
            id=request.id,
            approved=verdict.approved,
            standing=verdict.standing,
            stopped=not answer.answer and request.interrupted(),
        )

    def _interruption(self, interrupted: Callable[[], bool]) -> Callable[[], bool]:
        """Return a wait predicate bound to the execution that asked the question."""
        if self._session_dir is None:
            return interrupted
        stop = ipc.worker_stop(self._session_dir)
        return lambda: interrupted() or stop.interrupted()

    def _standing(self, request: ApprovalRequest) -> ApprovalAnswer | None:
        """Journal and return the answer the session's markers give the request's scope.

        Args:
            request: The approval.

        Returns:
            The answer, approved for `session` and denied for a standing deny; None when the
            session holds no standing answer for the scope.
        """
        if not request.scope or self._session_dir is None:
            return None
        standing = ipc_approvals.standing_answer(self._session_dir, request.scope)
        if not standing:
            return None
        approved = standing == "session"
        self._journal(
            journal_operator.ApprovalAnswer(
                id=request.id, approved=approved, source="session", call_id=request.call_id
            )
        )
        return ApprovalAnswer(standing, "session", id=request.id, approved=approved)

    def ask(
        self,
        questions: tuple[schema.UserQuestion, ...],
        *,
        call_id: int | None = None,
        wait: bool = True,
        interrupted: Callable[[], bool] = never_interrupted,
    ) -> QuestionAnswer:
        """Put questions to the operator.

        A waiting call returns with the questioner's outcome. A queued call journals the prompt
        and returns pending at once; `collect_answers` takes the answers when they land.

        Args:
            questions: The questions.
            call_id: The tool call the prompt gates.
            interrupted: Ends a relayed prompt without an operator answer.
            wait: Whether the call waits for the answers.

        Returns:
            The answers aligned to the questions by index ("" for one left unanswered), who
            answered, the status and the state the call met.

        Raises:
            ValueError: The questioner returned more answers than questions.
        """
        request = QuestionRequest(
            id=f"question-{next(self._questions)}",
            questions=questions,
            call_id=call_id,
            wait=wait,
            interrupted=self._interruption(interrupted),
        )
        if not wait:
            self._open(request)
            self._pending[request.id] = request
            presence = (
                presence_note(self._session_dir)
                if self._session_dir is not None
                else "no front-end or terminal attached; away mode unset"
            )
            return QuestionAnswer(
                (),
                "queued",
                status="pending",
                note=f"{presence}; queued: the answers arrive as a message at a later turn,"
                " or on resume",
                id=request.id,
            )
        started = time.monotonic()
        with waits.during(), self.one_at_a_time:
            self._open(request)
            try:
                answer = self._questioner(request)
            finally:
                self.waited_s += time.monotonic() - started
        if len(answer.answers) > len(questions):
            raise ValueError(
                f"{answer.source} answered {len(questions)} questions"
                f" with {len(answer.answers)} answers"
            )
        answers = answer.answers + ("",) * (len(questions) - len(answer.answers))
        self._journal(
            journal_operator.QuestionAnswer(
                id=request.id,
                answers=list(answers),
                source=answer.source,
                unseen=answer.status == "unanswered",
                **_answerer(answer.answered_by),
            )
        )
        if self._session_dir is not None:
            # The set is closed, answered or not: an operator's draft for it goes.
            ipc_questions.clear_question_answers(self._session_dir, request.id)
        return dataclasses.replace(answer, answers=answers, id=request.id)

    def _open(self, request: QuestionRequest) -> None:
        """Clear the question's answer slot, then journal its prompt."""
        if self._session_dir is not None:
            ipc_questions.clear_question_answers(self._session_dir, request.id)
        self._journal(
            journal_operator.QuestionPrompt(
                id=request.id,
                questions=[
                    {"question": q.question, "options": list(q.options)} for q in request.questions
                ],
                call_id=request.call_id,
                wait=request.wait,
            )
        )

    def pending(self) -> tuple[QuestionRequest, ...]:
        """Return the queued questions nobody has answered yet, oldest first."""
        return tuple(self._pending.values())

    def presence(self) -> str:
        """Return the operator's presence (`presence_note`), "" without a session dir."""
        return presence_note(self._session_dir) if self._session_dir is not None else ""

    def collect_answers(self) -> tuple[LateAnswer, ...]:
        """Take the answers that landed for queued questions, journaling each as `late`.

        Returns:
            The answered prompts, oldest first; each answer file is consumed once.
        """
        taken = self._undelivered
        self._undelivered = []
        if self._session_dir is None:
            return tuple(taken)
        for request in list(self._pending.values()):
            reply = ipc_questions.peek_question_reply(self._session_dir, request.id)
            if reply is None:
                continue
            aligned = (reply.answers + ("",) * len(request.questions))[: len(request.questions)]
            # The journal row first: a crash after it leaves a file the next sweep drops.
            self._journal(
                journal_operator.QuestionAnswer(
                    id=request.id,
                    answers=list(aligned),
                    source="late",
                    unseen=False,
                    **_answerer(reply.answered_by),
                )
            )
            ipc_questions.clear_question_answers(self._session_dir, request.id)
            del self._pending[request.id]
            taken.append(LateAnswer(request.id, request.questions, aligned, reply.answered_by))
        return tuple(taken)


def _answerer(answered_by: str) -> dict[str, str]:
    """Return the `question.answer` field that names who answered.

    Args:
        answered_by: Who answered; "" for the operator.

    Returns:
        The field, or none for the operator: the journal leaves out a field its writer never set.
    """
    return {"answered_by": answered_by} if answered_by else {}
