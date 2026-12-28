# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Apply steering at turn and execution boundaries."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from agent6 import child_records, directive, kinds, task_text, terminal
from agent6.harness import (
    driver_parts,
    loop_finish,
    loop_opening,
    loop_resume,
    loop_snapshot,
    loop_state,
    metric_rules,
)
from agent6.harness.compaction import cold_start
from agent6.harness.parallel import merge as parallel_merge
from agent6.harness.parallel import recovery as parallel_recovery
from agent6.harness.parallel import tasks as child_tasks
from agent6.prompts import notices
from agent6.providers import provider_calls
from agent6.sessions import child_dispatch, ipc, ipc_steer, journal, journal_operator, process
from agent6.tools import operator_prompts, tool_errors, waits
from agent6.vcs.git import commit_data

if TYPE_CHECKING:
    from agent6.harness import loop, loop_conversation


def opening_steers(
    harness: loop.Harness,
    conversation: loop_conversation.Conversation,
    turn: int,
    state: loop_state.LoopState,
    *,
    resuming: bool,
) -> loop_snapshot.SessionResult | None:
    """Deliver the waiting instructions in order before the first model call.

    Args:
        harness: The execution's harness.
        conversation: The conversation the steers enter.
        turn: The execution's first turn.
        state: The execution's state.
        resuming: Whether the execution continues a snapshot.

    Returns:
        The end a steer requested, or None to continue.
    """
    waiting = 0
    if (directory := harness.session_dir) is not None:
        waiting = len(ipc_steer.queued_steers(directory)) + ipc_steer.steer_answer_written(
            directory
        )
    heading = (
        "OPERATOR STEERING: This execution continues the run even if it previously"
        " finished, and the steer below is its task."
        if resuming
        else "OPERATOR STEERING:"
    )
    # A resume also polls an in-memory bridge. New arrivals wait for the next boundary.
    for _ in range(max(waiting, int(resuming))):
        verb = harness.steering.handle(conversation, turn, state, heading=heading, next_turn=turn)
        if (end := steer_outcome(harness, verb, turn, state)) is not None:
            return end
    return None


def _driver_fixed(harness: loop.Harness) -> str:
    """Return why this session keeps the driver it was started with, or "" when a pick applies."""
    kept = "keeps the model and effort it was started with"
    if harness.contract is not None:
        if harness.contract.review_binding is not None:
            return f"a reviewer {kept}; set review.reviewers or models.reviewer for the next one"
        return f"a judge {kept}; set harness.parallel.judges or models.reviewer for the next one"
    if harness.bridge.driver_fixed:
        return harness.bridge.driver_fixed
    if harness.bridge.change_driver is None:
        return "this front-end gives a running session no way to change its model or effort"
    return ""


def _driver_brief(harness: loop.Harness) -> journal_operator.DriverBrief:
    """Return the role, the model and the effort that run the session now."""
    own = kinds.session_kind(harness.mode).role
    driver = harness.parts.driver
    return journal_operator.DriverBrief(
        role=harness.parts.config.models.driver_role(own),
        provider=driver.provider,
        model=driver.model,
        effort=driver.level,
    )


def driver_words(harness: loop.Harness) -> str:
    """Return the present driver as `PROVIDER/MODEL (ROLE), effort LEVEL`.

    Args:
        harness: The execution's harness.

    Returns:
        The words; the role stands only when it is not the mode's own, and an effort that is
        not sent reads `auto`.
    """
    own = kinds.session_kind(harness.mode).role
    config, driver = harness.parts.config, harness.parts.driver
    role = config.models.driver_role(own)
    named = f"{driver.provider}/{driver.model}" + (f" ({role})" if role != own else "")
    return f"{named}, effort {driver.level or 'auto'}"


def take_pick(
    harness: loop.Harness, state: loop_state.LoopState, conversation: loop_conversation.Conversation
) -> None:
    """Apply the waiting pick of the model or the effort, before the turn's tools and call.

    The swap does what a stop and a resume with the pick as flags would: the execution's
    children, commands, budget, turn count and clock go on. A refused pick, and a build of
    the parts that fails, leave the execution as it was.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        conversation: The conversation a changed verify fact enters.
    """
    pick = harness.bridge.take_pick()
    if pick is None:
        return
    kind = "model" if pick.model else "effort"
    reason = _driver_fixed(harness)
    parts = None
    if not reason:
        assert harness.bridge.change_driver is not None
        try:
            parts = harness.bridge.change_driver(harness, pick)
        except driver_parts.PickRefusedError as exc:
            reason = str(exc)
    if reason:
        harness.log(f"LOOP: refused {kind}: {reason}")
        typed = ", effort ".join(filter(None, (pick.model, pick.effort)))
        harness.emit(
            journal_operator.DirectiveRefused(
                kind=kind, text=task_text.clip_title(typed), error=reason
            )
        )
        return
    if parts is None:
        harness.log(f"driver unchanged: {driver_words(harness)}")
        return
    fact, was = loop_opening.verify_fact(harness, state), _driver_brief(harness)
    old, harness.parts = harness.parts, parts
    if (children := harness.children) is not None:
        # The dispatcher holds the running children, so it stays and takes what a new one reads.
        children.chain, children.child_spawner = parts.chain, parts.child_spawner
    provider_calls.close_provider(old.provider)
    # The count was the old model's: the next reply measures the prompt anew.
    state.last_prompt = None
    route = parts.media_input.route
    if route != old.media_input.route and harness.events is not None:
        # Only a changed route counts here: the idle rule is the running strategy's.
        trigger = cold_start.detect(
            harness.events.path,
            actor=kinds.session_kind(harness.mode).role,
            route=route,
            limit=-1,
            now=time.time(),
        )
        if trigger is not None or (state.cold_start and state.cold_start.reason != "idle"):
            state.cold_start = trigger
    harness.bridge.record_driver(harness)
    if harness.events is not None:
        # The latest settings row of an execution is the one it runs under.
        process.emit_settings(harness.events, harness.execution_id, parts.settings)
    now = _driver_brief(harness).model_dump()
    harness.emit(journal_operator.DriverSet(mode=harness.mode, **now, was=was))
    if (after := loop_opening.verify_fact(harness, state)) and after != fact:
        conversation.notice(notices.render(notices.Topic.VERIFY, after))


def take_turn_requests(
    harness: loop.Harness, state: loop_state.LoopState, conversation: loop_conversation.Conversation
) -> None:
    """Apply what waits for the top of a turn: a pick of the driver, then the queued requests."""
    take_pick(harness, state, conversation)
    take_requests(harness, state, conversation)


def take_requests(
    harness: loop.Harness, state: loop_state.LoopState, conversation: loop_conversation.Conversation
) -> bool:
    """Return whether operator requests changed this turn's metric or graph."""
    graph_changed = metric_changed = False
    for request in harness.bridge.take_requests():
        if request.kind != "metric":
            graph_changed |= harness.operator_tasks.apply_request(state.root_task_id, request)
            continue
        refusal = directive.no_metric(harness.mode) if harness.mode != "run" else ""
        spec = None
        if not refusal and request.text != "off":
            try:
                spec = directive.parse_metric_spec(request.text)
            except directive.DirectiveError as exc:
                harness.log(f"LOOP: refused metric: {exc}")
                refusal = str(exc)
        if refusal:
            harness.emit(
                journal_operator.DirectiveRefused(
                    kind="metric", text=task_text.clip_title(request.text), error=refusal
                )
            )
            continue
        harness.metrics.change(spec)
        state.metric = metric_rules.MetricGuard(denied=state.metric.denied)
        metric_changed = True
    if graph_changed:
        harness.operator_tasks.emit_graph_snapshot()
    if metric_changed:
        conversation.notice(harness.metrics.notice())
    return metric_changed or graph_changed


def operator_boundary(
    harness: loop.Harness,
    conversation: loop_conversation.Conversation,
    turn: int,
    state: loop_state.LoopState,
) -> loop_snapshot.SessionResult | None:
    """Honour a pending stop, merge what children finished, then poll the steer flag.

    Runs after every completed turn: a stop, a child's notice or an injected instruction
    never splits a tool call from its result.

    Args:
        harness: The execution's harness.
        conversation: The conversation a steer enters.
        turn: The turn just completed.
        state: The execution's state.

    Returns:
        The end the operator asked for, or None when the execution goes on.
    """
    # A background command's ending reaches disk only when observed; `/shells` reads it.
    harness.dispatcher.settle_background()
    stopped = operator_stop(harness, turn, state)
    if stopped is not None:
        return stopped
    if harness.children is not None and harness.children.settle(conversation, turn):
        # The records say these notices were told: the snapshot a resume reads holds them too.
        loop_resume.save_resume_snapshot(
            harness, state, conversation.to_wire(snapshot=True), next_turn=turn + 1
        )
    operator_state(harness, conversation, state)
    return steer_outcome(harness, harness.steering.handle(conversation, turn, state), turn, state)


def operator_stop(
    harness: loop.Harness, turn: int, state: loop_state.LoopState
) -> loop_snapshot.SessionResult | None:
    """End the execution on a pending stop request.

    Args:
        harness: The execution's harness.
        turn: The turn the stop arrived in or after.
        state: The execution's state.

    Returns:
        The end, or None when no stop is pending.
    """
    if harness.bridge.stop() is None:
        return None
    return finish_stop(harness, turn, state)


def finish_stop(
    harness: loop.Harness,
    turn: int,
    state: loop_state.LoopState,
    *,
    call: Literal["interrupted", "discarded", ""] = "",
    parked: bool = False,
) -> loop_snapshot.SessionResult:
    """Record what stopped the execution.

    Args:
        harness: The execution's harness.
        turn: The turn the stop arrived in or after.
        state: The execution's state.
        call: Whether the provider aborted or returned a reply the run discarded.
        parked: The execution was parked waiting for a steer.

    Returns:
        The stopped execution's result: `steer_exit` when the operator's `exit` waits in the
        steer slot beside a direct stop, else `steer_abort`.
    """
    request = harness.bridge.stop()
    immediate = bool(call) or bool(request and request.now)
    when = f"during turn {turn}" if immediate else f"after turn {turn}"
    cut = "; running command was cut short" if immediate and state.command_cut else ""
    if call == "interrupted":
        cut = "; model call was cut short"
    elif call == "discarded":
        cut = "; model reply discarded"
    by = request.by if request else ""
    if not by and _exit_waits(harness):
        # `/exit` at the pause of a command files `exit`, then this stop to end the command.
        harness.bridge.steer_clear()
        harness.emit(journal_operator.SteerExited())
        harness.log(f"LOOP: operator exit {when}{cut}")
        return _exit(harness, turn, state, cut=cut, stop=request)
    if by:
        summary = f"{child_records.STOP_WORDS[by]} {when}{cut}"
        harness.log(f"LOOP: {summary}")
    elif parked:
        summary = "operator stopped the parked run"
    else:
        summary = f"operator stopped the run {when}{cut}"
        boundary = f"{when}{cut}" if immediate else f"at the turn boundary (turn {turn})"
        harness.log(f"LOOP: operator stop {boundary}")
    return loop_finish.finish(
        harness,
        state,
        loop_snapshot.End(
            "steer_abort",
            f"{summary}{loop_finish.dirty_tree_note(harness)}",
            checkpoint=False,
            fields={"stopped_by": by} if by else {},
        ),
        turn=turn,
        stop=request,
    )


def _exit_waits(harness: loop.Harness) -> bool:
    """Return whether the operator's `exit` waits in the session's steer slot."""
    if (directory := harness.session_dir) is None or not ipc_steer.steer_request_pending(directory):
        return False
    return (ipc_steer.peek_steer_answer(directory) or "").strip().lower() == "exit"


def _exit(
    harness: loop.Harness,
    turn: int,
    state: loop_state.LoopState,
    *,
    cut: str = "",
    stop: ipc.StopRequest | None = None,
) -> loop_snapshot.SessionResult:
    """End the execution on the operator's `exit`.

    Args:
        harness: The execution's harness.
        turn: The turn the exit was taken in or after.
        state: The execution's state.
        cut: The summary's clause for the work a stop cut short.
        stop: The stop the exit came with, if any.

    Returns:
        The execution's result.
    """
    return loop_finish.finish(
        harness,
        state,
        loop_snapshot.End(
            "steer_exit",
            f"operator exited at turn {turn} via steering prompt{cut}"
            f"{loop_finish.dirty_tree_note(harness)}",
            checkpoint=False,
        ),
        turn=turn,
        stop=stop,
    )


def ranked_opening(
    harness: loop.Harness,
    conversation: loop_conversation.Conversation,
    turn: int,
    state: loop_state.LoopState,
) -> loop_snapshot.SessionResult | None:
    """Run the dispatch a run opens with, merged by rank, and end the run on what merged.

    The run waits for its children and then for their judges, as no turn of its own runs
    meanwhile. The run applies its gate policy to the merged tree. A steer continues the run
    as on resume. Without one, agent6 marks the tasks and ends the run without a model call.

    Args:
        harness: The execution's harness, built with an opening.
        conversation: The run's conversation, snapshotted before the children run.
        turn: The run's first turn.
        state: The execution's state.

    Returns:
        The end: `children_ranked` when a child merged (or, with no chain to merge onto, was
        placed), `no_child_passed` when the ranking crowned none, `budget_exhausted` when the
        budget ended every child, `no_child_result` otherwise, or the operator's stop; None
        when a steer gives the run more work.
    """
    started = harness.parallel.dispatch(
        conversation, turn, state, list(harness.opening), opening=True
    )
    while True:
        harness.parallel.wait()
        stopped = operator_stop(harness, turn, state)
        if stopped is not None:
            return stopped
        # The notices enter the conversation either way: only a steer gives them a reader.
        harness.parallel.settle(conversation, turn)
        if not harness.parallel.open or harness.parallel.stop_pending():
            # The children have ended and so have the judges a settle started for them.
            break
    # A stop that came while the ranking was due holds it: the run reads stopped.
    stopped = operator_stop(harness, turn, state)
    if stopped is not None:
        return stopped
    if harness.bridge.steer_requested():
        # A steer sent while the children ran is the run's next work, from what merged.
        size = len(conversation)
        asked = steer_outcome(
            harness, harness.steering.handle(conversation, turn, state, next_turn=turn), turn, state
        )
        if asked is not None or len(conversation) > size:
            return asked
    records = [harness.parallel.record(group) for group in started.groups]
    # No model takes a turn to mark the tasks: agent6 marks each from its outcome.
    for group in started.groups:
        child_tasks.mark(harness.parallel, group)
    missing = len(records) != len(harness.opening)
    summaries = [
        parallel_merge.rank_summary(record)
        for record in records
        if any(child.merge is not None for child in record.children)
    ]
    if missing:
        summaries.insert(0, started.message)
    summary = "\n".join(summaries) or started.message
    # This is the run's exit condition. Each group must have returned a result.
    failed = [record for record in records if not harness.parallel.returned_result(record)]
    if missing or failed:
        spent = harness.budget is not None and harness.budget.is_exhausted()
        reason: loop_snapshot.SessionEndReason = (
            "no_child_passed"
            if any(
                child.end is not None
                and child.end.status == "finished"
                and record.outranked(child.session_id)
                for record in failed
                for child in record.children
            )
            else "budget_exhausted"
            if spent
            else "no_child_result"
        )
        return loop_finish.finish(
            harness, state, loop_snapshot.End(reason, summary, roots=False), turn=turn
        )
    if any(c.merge and c.merge.status == "merged" for r in records for c in r.children):
        try:
            harness.parts.gate.after_rank_merge(state)
        except tool_errors.OperatorCommandUnexecutableError as exc:
            return loop_finish.unexecutable_abort(harness, exc, turn=turn, state=state)
    return loop_finish.finish(
        harness,
        state,
        loop_snapshot.End("children_ranked", summary, completed=True, verdict="grounded"),
        turn=turn,
    )


def operator_state(
    harness: loop.Harness,
    conversation: loop_conversation.Conversation,
    state: loop_state.LoopState,
    *,
    boundary: bool = True,
) -> bool:
    """Record operator presence and deliver queued answers once.

    Presence changes are journaled on every poll but reach the model only at a turn boundary.

    Args:
        harness: The execution's harness.
        conversation: The conversation the notices enter.
        state: The execution's state.
        boundary: Whether to deliver the current presence rather than only journal it.

    Returns:
        Whether an answer was delivered.
    """
    prompts = harness.prompts
    presence = prompts.presence()
    if presence and presence != state.operator_presence:
        state.operator_presence = presence
        harness.emit(journal_operator.OperatorPresence(presence=presence))
    if boundary and presence and presence != state.operator_presence_notified:
        state.operator_presence_notified = presence
        conversation.notice(
            notices.render(notices.Topic.PRESENCE, f"OPERATOR PRESENCE: {presence}.")
        )
    late = prompts.collect_answers()
    if not late:
        return False
    operators = [item for item in late if not item.answered_by]
    state.delivered_questions.extend(item.id for item in late)
    if operators:
        conversation.notice(
            answers_notice(OPERATOR_ANSWERS, operators),
            origin="operator",
            operator_words=tuple("\n".join(item.answers) for item in operators),
        )
    if parents := [item for item in late if item.answered_by]:
        # The parent's model wrote these: its word, as its steer is, and none of the operator's.
        conversation.notice(answers_notice(PARENT_ANSWERS, parents), origin="parent")
    harness.emit(journal_operator.QuestionDelivered(ids=[item.id for item in late]))
    return True


OPERATOR_ANSWERS = "OPERATOR ANSWERS (to questions asked earlier):"
# The heading of the answers a child's parent gave with `answer_child` to queued questions.
PARENT_ANSWERS = "PARENT ANSWERS (to questions asked earlier):"


def answers_notice(heading: str, late: Sequence[operator_prompts.LateAnswer]) -> str:
    """Return the notice carrying queued questions' answers: each id, its questions, the answers."""
    lines = [heading]
    for item in late:
        lines.append(item.id)
        for question, answer in zip(item.questions, item.answers, strict=False):
            lines.append(f"  Q: {question.question}")
            lines.append(f"  A: {answer}")
    return "\n".join(lines)


def pending_notice(pending: Sequence[operator_prompts.QuestionRequest]) -> str:
    """Return the notice listing the questions still open, one line per question."""
    lines = ["QUESTIONS PENDING (asked earlier, no answer yet):"]
    for request in pending:
        lines.extend(f"{request.id}: {question.question}" for question in request.questions)
    return notices.render(notices.Topic.QUESTIONS, "\n".join(lines))


def after_clear(
    harness: loop.Harness, conversation: loop_conversation.Conversation, state: loop_state.LoopState
) -> None:
    """Restore presence and open questions unless the unread input already states them."""
    if not conversation.latest_notice(notices.Topic.PRESENCE):
        state.operator_presence_notified = ""
    operator_state(harness, conversation, state)
    pending = harness.prompts.pending()
    if pending and conversation.latest_notice(notices.Topic.QUESTIONS) != pending_notice(pending):
        conversation.notice(pending_notice(pending))


def resume_opening(
    harness: loop.Harness, conversation: loop_conversation.Conversation, state: loop_state.LoopState
) -> None:
    """Open a resumed execution with the operator's side: presence, missed answers, open questions.

    Args:
        harness: The execution's harness.
        conversation: The conversation the notices enter.
        state: The execution's state.
    """
    operator_state(harness, conversation, state)
    pending = harness.prompts.pending()
    if pending:
        conversation.notice(pending_notice(pending))


def merged_in_notice(merged: commit_data.ChainMerge) -> str:
    """Return the opening notice for a branch merged into the run's work before this execution.

    Args:
        merged: What the merge left behind.

    Returns:
        The branch, commit and conflict status, or that the work already held the branch.
    """
    if not merged.merged:
        return notices.render(
            notices.Topic.RESUME,
            f"The run's work already contains {merged.branch}; nothing was merged in.",
        )
    head = (
        f"{merged.branch} was merged into this run's work before this execution"
        f" (commit {merged.sha[:12]})."
    )
    if not merged.conflicts:
        return notices.render(notices.Topic.RESUME, f"{head} No conflicts.")
    shown = ", ".join(terminal.printable_name(p) for p in merged.conflicts)
    notes = "".join(f"\n  {terminal.printable_name(n)}" for n in merged.notes)
    return notices.render(
        notices.Topic.RESUME,
        f"{head} Conflicts were left in: {shown}. A text conflict carries both sides between"
        f" markers; a binary or a modify/delete keeps one side, the other at {merged.branch}."
        f" Git's notes:{notes}",
    )


def execution_opening(
    harness: loop.Harness,
    conversation: loop_conversation.Conversation,
    turn: int,
    state: loop_state.LoopState,
    *,
    resuming: bool,
) -> loop_snapshot.SessionResult | None:
    """Open an execution's first turn with the operator's side, before the first model call.

    A fresh run hears the operator's presence; a resume hears it with the missed answers and
    the open questions. Both deliver the waiting steers before the first model call.

    Args:
        harness: The execution's harness.
        conversation: The conversation the notices enter.
        turn: The first turn of the execution.
        state: The execution's state.
        resuming: Whether the execution resumes a snapshot.

    Returns:
        The end the seeded steer asked for, or None when the execution goes on.

    Raises:
        ResumeError: An interrupted dispatch cannot be reconciled.
    """
    if harness.bridge.stop_now():
        return finish_stop(harness, turn, state)
    if not resuming:
        operator_state(harness, conversation, state)
        if (end := opening_steers(harness, conversation, turn, state, resuming=False)) is not None:
            return end
        if harness.opening:
            return ranked_opening(harness, conversation, turn, state)
        return None
    resume_opening(harness, conversation, state)
    # An interrupted dispatch is settled or diagnosed before the first call.
    if harness.resume_state_path is not None and (
        child_dispatch.records_dir(harness.resume_state_path.parent).is_dir()
    ):
        try:
            parallel_recovery.reconcile(harness.parallel, state, conversation, turn=turn - 1)
        except child_dispatch.DispatchRecordError as exc:
            raise loop_snapshot.ResumeError(str(exc)) from exc
    return opening_steers(harness, conversation, turn, state, resuming=True)


def quiet_continuation(
    harness: loop.Harness,
    conversation: loop_conversation.Conversation,
    state: loop_state.LoopState,
    *,
    turn: int,
    reason: str,
) -> loop_snapshot.SessionResult | loop_state.NextTurn | None:
    """Continue a quiet turn in run mode: a standing goal re-enters, else a park.

    Args:
        harness: The execution's harness.
        conversation: The conversation the re-entry enters.
        state: The execution's state.
        turn: The current turn.
        reason: The quiet end being continued.

    Returns:
        `NEXT_TURN` to go on, the end a park chose, or None when neither applies.
    """
    if harness.mode != "run":
        return None
    nudge = harness.standing.absorb(state, reason=reason, turn=turn)
    if nudge is not None:
        conversation.notice(nudge)
        return loop_state.NEXT_TURN
    if harness.interactive:
        parked = park_for_steer(harness, conversation, state, turn=turn, reason=reason)
        return loop_state.NEXT_TURN if parked is None else parked
    return None


def park_for_steer(
    harness: loop.Harness,
    conversation: loop_conversation.Conversation,
    state: loop_state.LoopState,
    *,
    turn: int,
    reason: str,
) -> loop_snapshot.SessionResult | None:
    """Park a quiet interactive execution until the operator steers it.

    The conversation stays in memory with its snapshot on disk; there is no timeout.

    Args:
        harness: The execution's harness.
        conversation: The conversation a steer enters.
        state: The execution's state.
        turn: The current turn.
        reason: The quiet end being parked.

    Returns:
        The end a steer verb chose, or None when the execution continues.
    """
    harness.log(
        f"LOOP: parked at turn {turn} ({reason}) - waiting for your steer"
        " (any composer or the pause menu; abort ends the run)"
    )
    harness.emit(journal.LoopParked(turn=turn, reason=reason))
    while True:
        if harness.bridge.stop():
            return finish_stop(harness, turn, state, parked=True)
        if harness.bridge.steer_requested():
            verb = harness.steering.handle(conversation, turn, state)
            if harness.bridge.stop():
                return finish_stop(harness, turn, state, parked=True)
            if verb is not None:
                if (end := steer_outcome(harness, verb, turn, state)) is not None:
                    return end
                continue  # a declined /undo gives the run nothing to do
            # Injected (or a bare poke): the run continues where it parked.
            harness.emit(journal.LoopParkedResumed(turn=turn))
            return None
        # A queued task, goal or retirement is work, and so is a child's end or merged work.
        if take_requests(harness, state, conversation) or (
            harness.children is not None and harness.children.settle(conversation, turn)
        ):
            harness.emit(journal.LoopParkedResumed(turn=turn))
            return None
        if operator_state(harness, conversation, state, boundary=False):
            # A queued question's answer is work too; the model reads it on its next turn.
            harness.emit(journal.LoopParkedResumed(turn=turn))
            return None
        with waits.during(0.5):
            time.sleep(0.5)


def steer_outcome(
    harness: loop.Harness,
    steer_result: str | ipc.StopRequest | None,
    turn: int,
    state: loop_state.LoopState,
) -> loop_snapshot.SessionResult | None:
    """Map a steer verb or stop request to the execution's end.

    Args:
        harness: The execution's harness.
        steer_result: The verb or stop `Steering.handle` returned, or None to continue.
        turn: The current turn.
        state: The execution's state.

    Returns:
        The end, or None when the execution goes on.
    """
    if isinstance(steer_result, ipc.StopRequest) or harness.bridge.stop_now():
        return finish_stop(harness, turn, state)
    if steer_result == "exit":
        return _exit(harness, turn, state)
    if steer_result == "undo":
        forked = harness.bridge.undo_forker() if harness.bridge.undo_forker is not None else ""
        if isinstance(forked, str):
            harness.log("  /undo: nothing to undo; continuing")
            if forked:
                # No forker is wired where no reason came back.
                harness.emit(journal_operator.DirectiveRefused(kind="undo", text="", error=forked))
            return None
        new_id, undone_text = forked
        harness.emit(journal.SessionUndone(new_session_id=new_id, undone_text=undone_text))
        # An undo is the operator's own end; without a session.stop the run reads dead.
        return loop_finish.finish(
            harness,
            state,
            loop_snapshot.End(
                "undone",
                f"operator undid the last message at turn {turn}; forked to {new_id}",
                checkpoint=False,
            ),
            turn=turn,
        )
    if steer_result == "detach":
        # The caller respawns a detached `resume` that appends to this log, and writes this end
        # only when that resume is refused.
        return loop_finish.finish(
            harness,
            state,
            loop_snapshot.End(
                "detached",
                f"operator detached at turn {turn}; resuming in the background",
                checkpoint=False,
                event=False,
            ),
            turn=turn,
        )
    return None
