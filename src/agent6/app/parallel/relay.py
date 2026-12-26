# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What a parent does for a child session while it waits on it.

A parent is its child's front-end: it reads the child's open approval or question from the
child's journal, asks through its own prompts and writes the outcome where an attached
front-end would. A child runs with the away mode `wait`, so a chain relays itself: a parent
that is a child parks on the prompt it relays, and its own parent relays that. The operator
of the root answers every prompt.

With `harness.parallel.parent_answers` the parent's model answers the questions its child's
model asks: the watch journals each one as `asked`, and as `answered` once the child's
journal holds an answer, and puts none of them to the operator. An approval, and a question
agent6 itself asks, go to the operator either way.

A parent also counts its child's spend as it grows: the child's journal carries its usage
so far, its own running children included, and the parent's tracker bounds the sum.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import threading
import time
from collections.abc import Callable
from typing import Literal

from agent6 import budget as agent6_budget
from agent6 import budget_children, budget_usage, json_shape, kinds
from agent6.sessions import (
    budget_events,
    ipc,
    ipc_approvals,
    ipc_questions,
    journal,
    journal_operator,
    journal_types,
    layout,
    process,
)
from agent6.tools import operator_prompts, schema
from agent6.viewmodel import policy
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import records as state_types
from agent6.viewmodel.session import state as session_fold

# The least time between two budget rows the watch writes for running children.
ROW_INTERVAL_S = 10.0


@dataclasses.dataclass(frozen=True, slots=True)
class ChildStartup:
    """The spawned pid and the end of the child's complete journal rows before launch."""

    pid: int
    start_at: int


class _PromptJournal:
    """Fold complete rows for one worker, starting at the launch boundary.

    Args:
        directory: The child's session dir.
        worker: The worker whose rows these are.
        start_at: The end of the journal's rows before the launch.
        parent_answers: Whether the parent's model answers the questions the child's model
            asks; `pending` then leaves them out.
    """

    def __init__(
        self,
        directory: pathlib.Path,
        worker: process.WorkerIdentity,
        start_at: int,
        *,
        parent_answers: bool = False,
    ) -> None:
        self.binding = directory, worker, start_at
        self.log = directory / layout.LOGS_NAME
        self.position = start_at
        self.seen: os.stat_result | None = None
        self.state = session_fold.initial_state()
        self.parent_answers = parent_answers
        # What this execution's rows say of its model's questions, in the journal's order.
        self.activity: list[tuple[Literal["asked", "answered"], str]] = []

    def read(self) -> bool:
        """Fold the complete rows the journal gained since the last read.

        Returns:
            False when the journal cannot be read.
        """
        start_at = self.binding[2]
        try:
            with self.log.open("rb") as fh:
                stamp = os.fstat(fh.fileno())
                if (self.seen is not None and not os.path.samestat(self.seen, stamp)) or (
                    stamp.st_size < self.position
                ):
                    self.position, self.state = start_at, session_fold.initial_state()
                    self.activity.clear()
                self.seen = stamp
                fh.seek(self.position)
                while self.position < stamp.st_size:
                    line = fh.readline(stamp.st_size - self.position)
                    if not line.endswith(b"\n"):
                        break
                    self.position += len(line)
                    try:
                        event: object = json.loads(line.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        continue
                    if json_shape.is_object(event):
                        self.state = session_fold.apply_event(self.state, event)
                        if self.parent_answers:
                            self._note(event)
        except OSError:
            return False
        return True

    def _note(self, event: dict[str, object]) -> None:
        """Keep a question the child's model asked, and an answer somebody gave, as folded."""
        kind, question = event.get("type"), str(event.get("id"))
        if kind in journal_types.SESSION_START_EVENTS:
            # The rows before this execution's start are an earlier execution's, or a gate's.
            self.activity.clear()
        elif kind == journal_operator.QuestionPrompt.TYPE:
            if any(q.id == question and not q.from_harness for q in self.state.questions):
                self.activity.append(("asked", question))
        elif kind == journal_operator.QuestionAnswer.TYPE and event.get("unseen") is False:
            self.activity.append(("answered", question))

    def take_activity(self) -> list[tuple[Literal["asked", "answered"], str]]:
        """Return the questions asked and answered since the last call, oldest first."""
        taken = list(self.activity)
        self.activity.clear()
        return taken

    def pending(self) -> state_types.ApprovalPrompt | state_types.QuestionPrompt | None:
        """Return the same prompt object only while its journal slot stays open."""
        directory = self.binding[0]
        if not self.read() or self.state.finished:
            return None
        approval = session_fold.open_approval_of(self.state)
        if approval is not None and not ipc_approvals.answer_written(directory, approval.id):
            return approval
        question = next(
            (
                q
                for q in self.state.questions
                if q.blocking and not q.answered and (q.from_harness or not self.parent_answers)
            ),
            None,
        )
        if question is not None and not ipc_questions.question_answers_written(
            directory, question.id
        ):
            return question
        return None


class _WatchThread(threading.local):
    """Drop the child's fold when its supervision thread exits."""

    journal: _PromptJournal | None = None


class ChildWatch:
    """Answer a running child's prompts and count its spend, on each poll of its wait.

    Args:
        prompts: The parent execution's prompts, which journal on the parent and honour its
            standing answers.
        parent_dir: The parent's session dir, where its standing answers live.
        budget: The parent execution's tracker; None counts nothing.
        stop: The parent execution's stop reader.
        emit: Journals on the parent; with it the meter is journaled as the running children's
            spend moves, so the parent's own parent reads the whole subtree.
    """

    def __init__(
        self,
        prompts: operator_prompts.OperatorPrompts,
        parent_dir: pathlib.Path,
        budget: agent6_budget.BudgetTracker | None = None,
        emit: Callable[[journal.Event], None] | None = None,
        stop: Callable[[], ipc.StopRequest | None] | None = None,
    ) -> None:
        self._prompts = prompts
        self.parent_dir = parent_dir
        self.stop = stop or ipc.worker_stop(parent_dir)
        self._budget = budget
        self._emit = emit
        self._thread = _WatchThread()
        self._journaled: tuple[float, int, float, int] = (0.0, 0, 0.0, 0)
        self._journaled_at = 0.0
        # The questions journaled so far, by child and question id: each row is written once,
        # by a child's watch thread or by the loop's.
        self._asked: set[tuple[str, str]] = set()
        self._answered: set[tuple[str, str]] = set()
        self._questions = threading.Lock()

    def __call__(
        self,
        child_dir: pathlib.Path,
        label: str,
        status: str | ChildStartup,
        interrupted: Callable[[], bool] = operator_prompts.never_interrupted,
        *,
        parent_answers: bool = False,
    ) -> bool:
        """Count the child's spend so far, and relay its prompt when it waits on one.

        Args:
            child_dir: The child's session dir, named for its session id.
            label: How the parent's operator reads the child, such as `attempt 2 <session id>`.
            status: The launch being watched, or the status after its start report.
            interrupted: Ends a relay on a stop or deadline.
            parent_answers: Whether the parent's model answers the questions the child's model
                asks: each is journaled on every poll and none is put to the operator.

        Returns:
            Whether the parent's budget is spent, which ends the child.
        """
        startup = status if isinstance(status, ChildStartup) else None
        worker = process.read_live_worker_identity(child_dir)
        owned = startup is None or (worker is not None and worker.process[0] == startup.pid)
        if self._budget is not None:
            if owned:
                budget_children.note_running(self._budget, child_dir.name, running_usage(child_dir))
            over = self._budget.is_exhausted()
            self._journal_meter(self._budget, now=over)
            if over:
                return True
        waits = startup is not None or status == "waiting"
        if not owned or worker is None or not (waits or parent_answers):
            return False
        reader = self._thread.journal
        if reader is None or reader.binding[:2] != (child_dir, worker):
            start_at = startup.start_at if startup is not None else 0
            reader = self._thread.journal = _PromptJournal(
                child_dir, worker, start_at, parent_answers=parent_answers
            )
        if parent_answers and reader.read():
            self._journal_questions(reader)
        # Retry next poll rather than block supervision behind a sibling's prompt.
        if not waits or not self._prompts.one_at_a_time.acquire(blocking=False):
            return False
        try:
            self._relay(reader, label, interrupted)
        finally:
            self._prompts.one_at_a_time.release()
        return False

    def last_read(self, child_dir: pathlib.Path) -> None:
        """Journal the questions and answers a child wrote between its last poll and its end.

        Called on the child's watch thread once the child has ended.

        Args:
            child_dir: The child's session dir.
        """
        reader = self._thread.journal
        if (
            reader is not None
            and reader.binding[0] == child_dir
            and reader.parent_answers
            and reader.read()
        ):
            self._journal_questions(reader)

    def journal_asked(self, child: str, question: str) -> None:
        """Journal that a child's model asked a question, once.

        The child's watch thread calls it on its poll. The loop calls it before it tells the
        model of the question, so the row never follows the model's answer.

        Args:
            child: The child's session id.
            question: The question's id.
        """
        with self._questions:
            if self._emit is None or (child, question) in self._asked:
                return
            self._asked.add((child, question))
            self._emit(
                journal_operator.ParallelChildActivity(
                    child=child, activity="asked", detail=question
                )
            )

    def _journal_questions(self, reader: _PromptJournal) -> None:
        """Journal `asked` once per question of the child's model, then `answered` once."""
        child = reader.binding[0].name
        for activity, question in reader.take_activity():
            if activity == "asked":
                self.journal_asked(child, question)
                continue
            key = (child, question)
            with self._questions:
                # Only for a question journaled as asked; whoever answered it.
                if self._emit is None or key not in self._asked or key in self._answered:
                    continue
                self._answered.add(key)
                self._emit(
                    journal_operator.ParallelChildActivity(
                        child=child, activity="answered", detail=question
                    )
                )

    def _journal_meter(self, budget: agent6_budget.BudgetTracker, *, now: bool) -> None:
        """Journal the meter when the running children moved it, `ROW_INTERVAL_S` apart.

        Args:
            budget: The parent's tracker.
            now: Whether to skip the interval, as when a cap was reached.
        """
        if self._emit is None:
            return
        with budget.journal_lock:
            snap = budget.snapshot()
            moved = (
                snap.usd_running_children,
                snap.tokens_running_children,
                snap.plan_observed_points,
                snap.credit_reading_count,
            )
            at = time.monotonic()
            if moved == self._journaled or (not now and at - self._journaled_at < ROW_INTERVAL_S):
                return
            budget_events.emit_budget_update(budget, self._emit)
            self._journaled, self._journaled_at = moved, at

    def _relay(self, reader: _PromptJournal, label: str, interrupted: Callable[[], bool]) -> None:
        """Publish a reply only to the open slot the parent offered to its operator."""
        child_dir, worker, _ = reader.binding
        prompt = reader.pending()
        if prompt is None:
            return
        ended = False
        stop = ipc.StopReader(child_dir, worker.execution) if worker.execution else None

        def cancelled() -> bool:
            nonlocal ended
            ended = (
                ended
                or reader.pending() is not prompt
                or process.read_live_worker_identity(child_dir) != worker
                or interrupted()
                or (stop is not None and stop.interrupted())
                or (self._budget is not None and self._budget.is_exhausted())
            )
            return ended

        if cancelled():
            return
        if isinstance(prompt, state_types.ApprovalPrompt):
            # A grandchild's passes through; a child's own is in the target its journal binds.
            sandbox = policy.approval_sandbox(
                reader.state.targets.current, prompt.prompt, prompt.sandbox
            )
            verdict = self._verdict(label, prompt, sandbox, cancelled)
            if not cancelled():
                ipc_approvals.write_answer(child_dir, prompt.id, verdict)
        else:
            asked = tuple(
                schema.UserQuestion(question=_labelled(label, q.question), options=q.options)
                for q in prompt.questions
            )
            reply = self._prompts.ask(asked, interrupted=cancelled)
            if cancelled():
                return
            if reply.status == "answered":
                ipc_questions.write_question_answers(child_dir, prompt.id, reply.answers)
            else:
                ipc_questions.write_question_unanswered(child_dir, prompt.id, reply.note)

    def _verdict(
        self,
        label: str,
        prompt: state_types.ApprovalPrompt,
        sandbox: kinds.ApprovalSandbox | None,
        cancelled: Callable[[], bool],
    ) -> str:
        """Return the parent's verdict, as the standing answer for the scope when one agrees."""
        scope = prompt.scope
        approved = self._prompts.approve(
            f"[{label}] {prompt.prompt}",
            scope=scope,
            answers=prompt.answers,
            interrupted=cancelled,
            sandbox=sandbox,
        ).approved
        standing = ipc_approvals.standing_answer(self.parent_dir, scope) if scope else ""
        if standing and (standing == "session") == approved:
            return standing
        return "yes" if approved else "no"


def running_usage(child_dir: pathlib.Path) -> budget_usage.UsageSettlement:
    """Return what a running child has used so far, from its journal.

    Args:
        child_dir: The child's session dir.

    Returns:
        Its cumulative cap reading including running children, the balance observations,
        its fallback tokens and its latest plan reading.
    """
    scan = session_log.scan_session_log(child_dir / layout.LOGS_NAME)
    usage = scan.budget
    account = usage.account
    readings: tuple[tuple[str, budget_usage.PlanUsage], ...] = ()
    if account is not None and account.provider and account.windows:
        plan = budget_usage.PlanUsage(
            windows=account.windows, observed_ns=int(account.observed_at * 1e9)
        )
        readings = ((account.provider, plan),)
    return budget_usage.UsageSettlement(
        usd=usage.usd_so_far,
        usd_observed_credits=usage.session.usd_observed_credits,
        credit_readings=scan.credit_readings,
        usd_partial=usage.session.usd_partial,
        tokens=usage.session.unmetered_tokens + usage.tracker.tokens_running_children,
        plan_readings=readings,
    )


def _labelled(label: str, question: str) -> str:
    """Return a child's question under its label, within the length a question may have."""
    text = f"[{label}] {question}"
    cap = schema.QUESTION_MAX_CHARS
    return text if len(text) <= cap else text[: cap - 1] + "\u2026"
