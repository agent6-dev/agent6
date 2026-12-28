# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A run's children as its tools and its finish gate reach them.

`ChildWork` is the loop's side of `tools.child_tools.Children`; the functions read the
dispatcher's open dispatches: where each child stands, a wait for one to end, a steer.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from agent6 import child_records, directive, kinds, task_text
from agent6.harness import operator_bridge
from agent6.harness.parallel import admission
from agent6.harness.parallel import continuation as child_continue
from agent6.harness.parallel import merge as parallel_merge
from agent6.harness.parallel import merge_request as child_merge
from agent6.harness.parallel import questions as child_questions
from agent6.harness.parallel import tasks as child_tasks
from agent6.sessions import child_dispatch, ipc_steer
from agent6.sessions import layout as sessions_layout
from agent6.tools import child_tools, results, tool_errors
from agent6.viewmodel import children as vm_children
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import status as session_status

if TYPE_CHECKING:
    from agent6.harness import loop
    from agent6.harness.parallel import dispatch as parallel_dispatch


def standing(
    dispatcher: parallel_dispatch.ParallelDispatcher,
    task: admission.OpenDispatch,
    started: child_records.StartedChild,
) -> str:
    """Return where a child of an open dispatch stands.

    Args:
        dispatcher: The run's dispatcher.
        task: The child's dispatch.
        started: The child.

    Returns:
        Its live state, `ended, task pending`, `being ranked`, or a stopped child's words. A
        running child paused on a question its parent's model answers reads
        `waiting on question-3`.
    """
    if not started.result.done():
        if started.session_id in dispatcher.stopping:
            return "stopping"
        if dispatcher.session_dir is not None and sessions_layout.is_safe_session_id(
            started.session_id
        ):
            directory = dispatcher.session_dir.with_name(started.session_id)
            scan = session_log.scan_session_log(directory / sessions_layout.LOGS_NAME)
            if not vm_children.reported_start(task.record.child(started.session_id), scan):
                return "starting"
            if not scan.finished and scan.review.in_review(scan.execution_id):
                return "in review"
        question = child_questions.waiting_on(dispatcher, task, started)
        return child_questions.WAITING_ON + question if question else "running"
    end = dispatcher.result_of(task.record, started).end
    if end.status == "stopped":
        steer = started.session_id if dispatcher.steers_children() else ""
        return parallel_merge.stopped_words(end, steer, dispatcher.commands_read)
    return "being ranked" if task.judging is not None and end.has_result else "ended, task pending"


def unmerged(dispatcher: parallel_dispatch.ParallelDispatcher) -> tuple[tuple[str, str], ...]:
    """Return each child whose work may still merge, with where it stands, oldest first.

    A stopped child is not among them: it never merges, so it holds no end.

    Args:
        dispatcher: The run's dispatcher.

    Returns:
        Each child's session id and the state holding the parent's finish.
    """
    requested = tuple(
        (child.session_id, "merge requested")
        for record in (
            child_dispatch.read_records(dispatcher.session_dir) if dispatcher.session_dir else ()
        )
        for child in record.children
        if child_merge.pending(child)
    )
    waiting = tuple(
        (child.session_id, "queued")
        for task in dispatcher.open.values()
        if task.record.source != "panel"
        for child in task.waiting
    )
    return (
        requested
        + waiting
        + tuple(
            (started.session_id, state)
            for task in dispatcher.open.values()
            if task.record.source != "panel"
            for started in task.children
            if (state := standing(dispatcher, task, started))
            in ("starting", "running", "in review", "ended, task pending", "being ranked")
            or state.startswith(child_questions.WAITING_ON)
        )
    )


def roster(dispatcher: parallel_dispatch.ParallelDispatcher) -> tuple[child_tools.ChildLine, ...]:
    """Return every child the run's tasks started and where it stands, oldest first.

    Args:
        dispatcher: The run's dispatcher.

    Returns:
        One line per child of a work dispatch: the open ones as `standing` reads them, the
        merged ones with how their work merged.
    """
    if dispatcher.session_dir is None:
        return ()
    try:
        records = child_dispatch.read_records(dispatcher.session_dir)
    except child_dispatch.DispatchRecordError:
        return ()
    open_now = {
        started.session_id: standing(dispatcher, task, started)
        for task in dispatcher.open.values()
        if task.record.source != "panel"
        for started in task.children
    }
    # Until the next boundary a new end is in its watch's result alone.
    ends = {
        started.session_id: dispatcher.result_of(task.record, started).end
        for task in dispatcher.open.values()
        for started in task.children
        if started.result.done()
    }
    lines: list[child_tools.ChildLine] = []
    for record in records:
        for child in record.children if record.source != "panel" else ():
            sid = child.session_id
            state = "queued" if child.queued else open_now.get(sid, "ended, task pending")
            if child.merge is not None or (
                child.end is not None
                and (sid not in open_now or child.end.status == "never_started")
            ):
                state = parallel_merge.merge_words(
                    child.returned,
                    record.place(sid),
                    dispatcher.commands_read,
                    steers=dispatcher.steers_children(),
                )
            title = next((ln.strip() for ln in child.task.splitlines() if ln.strip()), "")
            # The child's own execution has not ended: it can still take a steer.
            live = state in ("starting", "running", "in review", "stopping") or state.startswith(
                child_questions.WAITING_ON
            )
            # A wait has something to wait for: the child itself, or the judges ranking it.
            running = live or state == "being ranked"
            end = ends.get(sid, child.end)
            last_run_at = end.context.last_run_at if end is not None else None
            mergeable = child_merge.available(child, model_git=not dispatcher.chain.ref)
            if child_merge.pending(child):
                state = "merge requested"
            elif live and (note := _steer_note(dispatcher, sid)):
                # Every reader above compared the state without the note.
                state = f"{state} · {note}"
            commits = (
                child_dispatch.read_commit_count(dispatcher.session_dir.with_name(sid), child)
                if not child.queued and sessions_layout.is_safe_session_id(sid)
                else None
            )
            lines.append(
                child_tools.ChildLine(
                    sid,
                    child.number,
                    state,
                    task_text.clip_title(title, 80),
                    running,
                    mergeable,
                    commits,
                    holds_task=record.node_id if sid in record.holders else None,
                    ended_at=None if live or child.queued else last_run_at or 0.0,
                )
            )
    return tuple(lines)


def _steer_note(dispatcher: parallel_dispatch.ParallelDispatcher, child: str) -> str:
    """Return the roster's note for a steer a running child has not taken yet.

    Args:
        dispatcher: The run's dispatcher.
        child: The child's session id.

    Returns:
        The instruction's first nonblank line without its parent's heading, cut as a task is;
        "" without such a steer.
    """
    directory = child_questions.child_dir(dispatcher, child)
    steer = session_status.queued_steer(directory) if directory is not None else None
    if steer is None:
        return ""
    text, behind = steer
    said = text.removeprefix(operator_bridge.PARENT_STEERING)
    line = next((ln.strip() for ln in said.splitlines() if ln.strip()), "")
    return session_status.queued_steer_note(task_text.clip_title(line, 80), behind)


def wait_for(
    dispatcher: parallel_dispatch.ParallelDispatcher,
    child: str,
    wait_s: float,
    interrupted: Callable[[], bool],
) -> bool:
    """Wait for one running child to end, or with "" for the next child or judge of them all.

    With "", an end the run's model has no notice of yet ends the wait at once.

    Args:
        dispatcher: The run's dispatcher.
        child: The child's session id; "" for whichever ends next, a task's judge included.
        wait_s: The most seconds to wait.
        interrupted: Cuts the wait short: the operator's stop reaches no turn boundary
            while a tool call waits.

    Returns:
        Whether an end ended the wait, not the time or `interrupted`.
    """
    deadline = time.monotonic() + wait_s
    while not interrupted() and (left := deadline - time.monotonic()) > 0:
        admission.fill(dispatcher)
        if _ended(dispatcher, child) or not (pending := dispatcher.unended()):
            break
        done, _ = concurrent.futures.wait(
            pending, timeout=min(left, 0.5), return_when=concurrent.futures.FIRST_COMPLETED
        )
        if done:
            admission.fill(dispatcher)
            if not child:
                return True
    return _ended(dispatcher, child)


def _ended(dispatcher: parallel_dispatch.ParallelDispatcher, child: str) -> bool:
    """Return whether a child has ended; with "", whether an end is still to be told to the model.

    Args:
        dispatcher: The run's dispatcher.
        child: The child's session id, or "".

    Returns:
        With "", True for a child whose end is in no notice, for a queued continuation the
        operator cancelled, and for a task whose judges have all ended: the next turn boundary
        ranks it.
    """
    if child:
        return not any(
            any(c.session_id == child for c in group.waiting)
            or any(c.session_id == child and not c.result.done() for c in group.children)
            for group in dispatcher.open.values()
        )
    return bool(dispatcher.cancelled) or any(
        (task.judging is not None and not task.judging.pending())
        or any(
            started.result.done() and not task.record.child(started.session_id).reported
            for started in task.children
        )
        for task in dispatcher.open.values()
        if task.record.source != "panel"
    )


def steer(dispatcher: parallel_dispatch.ParallelDispatcher, child: str, text: str) -> str:
    """Steer a running child or continue an unmerged child under its parent.

    A child taking another turn reads it under `operator_bridge.PARENT_STEERING`:
    text for its model, never a steer verb or a directive.

    Args:
        dispatcher: The run's dispatcher.
        child: The child's session id.
        text: The instruction.

    Returns:
        The confirmation of submission, not delivery.

    Raises:
        ToolError: No child in this run can take that instruction.
    """
    state = next(
        (
            standing(dispatcher, task, started)
            for task in dispatcher.open.values()
            for started in task.children
            if started.session_id == child and not started.result.done()
        ),
        None,
    )
    if state is None:
        ended = next((line for line in roster(dispatcher) if line.id == child), None)
        if ended is None:
            raise tool_errors.ToolError(
                f"no child {child} in this run; read_background with no id lists this run's"
                " children."
            )
        if ended.state == "queued":
            raise tool_errors.ToolError(f"child {child} is queued; nothing was sent.")
        return child_continue.start(dispatcher, child, text)
    if state == "stopping":
        raise tool_errors.ToolError(f"child {child} is stopping; nothing was sent.")
    assert dispatcher.session_dir is not None
    state_dir = sessions_layout.layout_of(dispatcher.session_dir).state_dir
    child_dir = sessions_layout.bucket_dir(state_dir, kinds.session_bucket("run")) / child
    if (
        state == "starting"
        or not child_dir.is_dir()
        or not ipc_steer.submit_steer(child_dir, f"{operator_bridge.PARENT_STEERING}\n{text}")
    ):
        raise tool_errors.ToolError(
            f"child {child} has not started yet; nothing was sent. Send it again once"
            " read_background shows its transcript."
        )
    if state.startswith(child_questions.WAITING_ON):
        question = state.removeprefix(child_questions.WAITING_ON)
        return (
            f"[parallel] child {child} waits on {question}; the steer is delivered after"
            f" {question} is answered."
        )
    review = " (in review)" if state == "in review" else ""
    return f"[parallel] child {child}{review}: steer queued for another turn, if any."


def answer(
    dispatcher: parallel_dispatch.ParallelDispatcher,
    child: str,
    question_id: str,
    answers: tuple[str, ...],
) -> bool:
    """Answer a pending question of one of this run's children that has not ended.

    Args:
        dispatcher: The run's dispatcher.
        child: The child's session id, one of the run's own dispatch records.
        question_id: The id of the pending set of questions.
        answers: One answer per question of the set, in order.

    Returns:
        False when the operator's answer stands instead.

    Raises:
        ToolError: The id names no child of this run, the child has ended, or it has no such
            pending question.
    """
    found = next(
        (
            (task, started)
            for task in dispatcher.open.values()
            if task.record.source != "panel"
            for started in task.children
            if started.session_id == child and not started.result.done()
        ),
        None,
    )
    if found is not None:
        return child_questions.answer(dispatcher, *found, question_id, answers)
    known = next((line for line in roster(dispatcher) if line.id == child), None)
    if known is None:
        raise tool_errors.ToolError(
            f"no child {child} in this run; read_background with no id lists this run's children."
        )
    if known.state == "queued":
        raise tool_errors.ToolError(f"child {child} has no pending question.")
    raise tool_errors.ToolError(f"child {child} has ended; nothing was written.")


@dataclasses.dataclass(frozen=True, slots=True)
class ChildWork:
    """Start, list, await, steer and stop a run's children for its tools.

    Attributes:
        harness: The run's loop, whose dispatcher holds the children.
    """

    harness: loop.Harness

    def start(self, task: str, spec: str, *, task_id: str = "") -> results.StartedResult:
        """Start one task's children for the model's `parallel` call, through the steer's path.

        The dispatch is recorded with the model as its source, and the call returns at once.

        Args:
            task: The task.
            spec: The child spec: "" for one child, a count or a selector list for attempts.
            task_id: A listed task in place of text.

        Returns:
            The children's session ids and the line that says what started, or the refusal.

        Raises:
            ToolError: No turn is in progress.
        """
        if self.harness.tool_turn is None:
            raise tool_errors.ToolError("not available: no turn in progress")
        conversation, state, turn = self.harness.tool_turn
        if task_id:
            try:
                node = child_tasks.listed(self.harness.parallel, task_id)
            except tool_errors.ToolError as exc:
                return results.StartedResult((), f"[parallel] {exc}.")
            task = node.title
            if node.rationale:
                task += f"\nRationale: {node.rationale}"
            if node.acceptance:
                task += f"\nAcceptance: {node.acceptance}"
        started = self.harness.parallel.dispatch(
            conversation,
            turn,
            state,
            [directive.Segment(task=task, spec=spec, node_id=task_id or None)],
            source="model",
        )
        return results.StartedResult(started.children, started.message)

    def roster(self) -> tuple[child_tools.ChildLine, ...]:
        """Return every child the run's tasks started, in the order started."""
        dispatcher = self.harness.children
        return roster(dispatcher) if dispatcher is not None else ()

    def wait(self, child: str, wait_s: float, interrupted: Callable[[], bool]) -> bool:
        """Return whether the child ended within `wait_s`; with "", whether the next one did."""
        dispatcher = self.harness.children
        return dispatcher is not None and wait_for(dispatcher, child, wait_s, interrupted)

    def asked(self) -> bool:
        """Return whether a child asked a question no notice has told this run's model of."""
        dispatcher = self.harness.children
        return dispatcher is not None and bool(child_questions.untold(dispatcher))

    def stop(self, child: str) -> None:
        """Cancel a queued child or ask a running one to stop now; an ended one is left as it is."""
        if (dispatcher := self.harness.children) is not None:
            admission.stop(dispatcher, child, "cancelled by parent")

    def steer(self, child: str, text: str) -> str:
        """Steer a running child or continue an unmerged child with the instruction.

        Args:
            child: The child's session id.
            text: The instruction.

        Returns:
            The line that says when the child reads it.

        Raises:
            ToolError: The run started no child, or `steer` refused the id.
        """
        if (dispatcher := self.harness.children) is None:
            raise tool_errors.ToolError(
                f"no child {child} in this run; read_background with no id lists this run's"
                " children."
            )
        return steer(dispatcher, child, text)

    def answer(self, child: str, question_id: str, answers: tuple[str, ...]) -> bool:
        """Answer a child's pending question for the model's `answer_child` call.

        Args:
            child: The child's session id.
            question_id: The id of the pending set of questions.
            answers: One answer per question of the set, in order.

        Returns:
            False when the operator's answer stands instead.

        Raises:
            ToolError: The run started no child, or `answer` refused the call.
        """
        if (dispatcher := self.harness.children) is None:
            raise tool_errors.ToolError(
                f"no child {child} in this run; read_background with no id lists this run's"
                " children."
            )
        return answer(dispatcher, child, question_id, answers)

    def merge(self, child: str) -> str:
        """Request a child's merge at the next boundary.

        Args:
            child: The child's session id.

        Returns:
            The line saying when the merge runs.

        Raises:
            ToolError: No dispatcher owns the child, or the request is refused.
        """
        if (dispatcher := self.harness.children) is None:
            raise tool_errors.ToolError(f"no child {child} in this run")
        return child_merge.request(dispatcher, child)
