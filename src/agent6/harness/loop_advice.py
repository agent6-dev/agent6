"""Apply turn notices, finish gates and advisor decisions."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from agent6.harness import (
    advice,
    finish_gates,
    guards,
    loop_conversation,
    loop_finish,
    loop_opening,
    loop_snapshot,
    loop_state,
)
from agent6.harness.parallel import work as child_work
from agent6.harness.review import gate as harness_review_gate
from agent6.tools import tool_errors

if TYPE_CHECKING:
    from agent6.harness import loop


def turn_notices(
    harness: loop.Harness, state: loop_state.LoopState, turn: loop_state.TurnState
) -> None:
    """Append the turn's review findings and metric feedback ahead of the advisors' notices.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        turn: This turn's state.
    """
    if notice := harness_review_gate.take_notice(turn):
        turn.tool_results.append(loop_conversation.Notice(notice))
    if turn.metric_feedback:
        turn.tool_results.append(loop_conversation.Notice(turn.metric_feedback))


def turn_finish_gates(
    harness: loop.Harness,
    state: loop_state.LoopState,
    turn: loop_state.TurnState,
    ctx: advice.TurnContext,
) -> None:
    """Run a finish_session through the finish gates; the first refusal revokes it.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        turn: This turn's state.
        ctx: This turn's context.
    """
    if turn.finish is None or turn.finish.kind != "finish_session":
        return
    turn.ending = "finish_session"
    for gate in finish_gates.FINISH_GATES:
        if refuse(harness, state, turn, gate(turn, state, ctx)):
            return


def refuse(
    harness: loop.Harness,
    state: loop_state.LoopState,
    turn: loop_state.TurnState,
    refusal: advice.Refusal | None,
) -> bool:
    """Apply a gate's refusal of the turn's end.

    The finish is revoked, the model gets the refusal's text, and the settle streak
    starts over.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        turn: This turn's state.
        refusal: The gate's answer; None when it let the end through.

    Returns:
        True when the end was refused.
    """
    if refusal is None:
        return False
    turn.finish = None
    turn.end_returned = True
    if refusal.text:
        turn.tool_results.append(loop_conversation.Notice(refusal.text))
    record(harness, refusal)
    state.settled.restart()
    return True


def end_gates(
    harness: loop.Harness,
    state: loop_state.LoopState,
    turn: loop_state.TurnState,
    ctx: advice.TurnContext,
    *,
    ending: str,
    gates: tuple[advice.Gate, ...],
) -> loop_snapshot.SessionResult | None:
    """Run an end declared without finish_session through the given gates.

    The harness gate runs first on the ending turn; the first refusal hands the end
    back with its reason.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        turn: This turn's state.
        ctx: This turn's context.
        ending: The end declared, `metric_plateau` or `silent_finish`.
        gates: The gates the end must pass.

    Returns:
        The end when the operator's command cannot execute, else None.
    """
    try:
        harness.parts.gate.harness_verify(state, turn, ending=True)
    except tool_errors.OperatorCommandUnexecutableError as exc:
        return loop_finish.unexecutable_abort(harness, exc, turn=turn.number, state=state)
    turn.ending = ending
    for gate in gates:
        if refuse(harness, state, turn, gate(turn, state, ctx)):
            break
    if notice := harness_review_gate.take_notice(turn):
        # The turn's notices went out before these gates, so the panel's findings go here.
        turn.tool_results.append(loop_conversation.Notice(notice))
    return None


def turn_context(
    harness: loop.Harness, state: loop_state.LoopState, *, turn: int, execution_start: int
) -> advice.TurnContext:
    """Build the facts the advisors read this turn.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        turn: The current turn.
        execution_start: The first turn of this execution.

    Returns:
        This turn's context.
    """
    return advice.TurnContext(
        mode=harness.mode,
        turn=turn,
        execution_start=execution_start,
        went_quiet_max_nudges=harness.parts.config.harness.went_quiet_max_nudges,
        loop_guard_kill_threshold=harness.parts.config.harness.loop_guard_kill_threshold,
        stagnation_notice_after_s=harness.parts.driver.stagnation_notice_after_s,
        task_finish_retries=harness.parts.driver.task_finish_retries,
        settled_notice_after_turns=harness.parts.driver.settled_notice_after_turns,
        verify=harness.parts.gate.when,
        verify_retries=harness.parts.gate.retries,
        finish_validator=harness.finish_validator,
        metric=harness.dispatcher.metric if harness.metrics.active else None,
        end_rejected=lambda turn, ending: harness.review_gate.end_rejected(
            state, turn, ending=ending
        ),
        standing_absorb=lambda reason, turn: harness.standing.absorb(
            state, reason=reason, turn=turn
        ),
        gate_present=lambda: harness.parts.gate.present(state.verify),
        tree_sha=harness.parts.chain.tree_sha,
        head_sha=harness.parts.chain.head_sha,
        tree_green=lambda: harness.parts.gate.tree_green(state.verify),
        budget_remaining=functools.partial(loop_opening.budget_fraction_remaining, harness),
        operator_wait_s=lambda: harness.dispatcher.operator_wait_s,
        open_subtasks=lambda: harness.operator_tasks.at_finish(state.root_task_id).blocking,
        unmerged_children=lambda: (
            child_work.unmerged(harness.children) if harness.children is not None else ()
        ),
    )


def turn_advisors(
    harness: loop.Harness,
    state: loop_state.LoopState,
    turn: loop_state.TurnState,
    ctx: advice.TurnContext,
) -> loop_snapshot.SessionResult | None:
    """Post the turn's notices, then apply each after-tools advisor's answer.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        turn: This turn's state.
        ctx: This turn's context.

    Returns:
        The end when a gate's verify could not run, else None.
    """
    turn_notices(harness, state, turn)
    for advisor in guards.AFTER_TOOLS:
        aborted = take(harness, state, turn, ctx, advisor(turn, state, ctx))
        if aborted is not None:
            return aborted
    return None


def take(
    harness: loop.Harness,
    state: loop_state.LoopState,
    turn: loop_state.TurnState,
    ctx: advice.TurnContext,
    outcome: advice.Nudge | advice.Stop | None,
) -> loop_snapshot.SessionResult | None:
    """Apply one after-tools advisor's answer.

    A nudge joins the turn's results; a stop joins the stop checks, after the end
    gates when it declares an ending.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        turn: This turn's state.
        ctx: This turn's context.
        outcome: The advisor's answer; None when it had none.

    Returns:
        The end when the gates' verify could not run, else None.
    """
    if outcome is None:
        return None
    if isinstance(outcome, advice.Nudge):
        turn.tool_results.append(loop_conversation.Notice(outcome.text))
        record(harness, outcome)
        return None
    if outcome.event is not None:
        harness.emit(outcome.event)
    if outcome.declared and turn.finish is None:
        aborted = end_gates(
            harness, state, turn, ctx, ending=outcome.declared, gates=finish_gates.END_GATES
        )
        if aborted is not None:
            return aborted
        if turn.end_returned:
            return None
    turn.stops.append(outcome)
    return None


def tell(
    harness: loop.Harness, conversation: loop_conversation.Conversation, nudge: advice.Nudge | None
) -> None:
    """Apply a before-call advisor's answer: the notice joins the conversation.

    Args:
        harness: The execution's harness.
        conversation: The conversation the notice enters.
        nudge: The advisor's answer; None when it had none.
    """
    if nudge is None:
        return
    conversation.notice(nudge.text)
    record(harness, nudge)


def record(harness: loop.Harness, answer: advice.Nudge) -> None:
    """Emit an answer's event and log its line, each when present.

    Args:
        harness: The execution's harness.
        answer: The advisor's or gate's answer.
    """
    if answer.event is not None:
        harness.emit(answer.event)
    if answer.log:
        harness.log(answer.log)
