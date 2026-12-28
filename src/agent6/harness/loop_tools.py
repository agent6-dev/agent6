"""Dispatch a turn's tools and run the checks that follow them."""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING

from agent6 import errors, kinds, media, unicode_text
from agent6.harness import (
    advice,
    agents_md,
    guards,
    loop_advice,
    loop_conversation,
    loop_finish,
    loop_resume,
    loop_snapshot,
    loop_state,
    loop_steer,
    tool_effects,
)
from agent6.sessions import journal_tools
from agent6.tools import mcp_catalog, results, schema, tool_errors

if TYPE_CHECKING:
    from agent6.harness import loop


# A repeat gets a stub only when the result exceeds this many characters.
DEDUPE_MIN_CHARS = 500


def turn_after_tools(
    harness: loop.Harness,
    state: loop_state.LoopState,
    turn: loop_state.TurnState,
    ctx: advice.TurnContext,
) -> loop_snapshot.SessionResult | None:
    """Run the worker's phases after the turn's tools: commit and metric, review, gates, advice.

    A contract keeps the commit step, which run mode alone takes, and none of the others.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        turn: This turn's state.
        ctx: This turn's context.

    Returns:
        The end a phase declared, else None.
    """
    result = turn_auto_commit_and_metric(harness, state, turn)
    if result is not None or harness.contract is not None:
        return result
    harness.review_gate.triggers(state, turn)
    loop_advice.turn_finish_gates(harness, state, turn, ctx)
    return loop_advice.turn_advisors(harness, state, turn, ctx)


def _note_call(state: loop_state.LoopState, call: loop_conversation.ToolUse) -> None:
    """Count a dispatched call or a provider refusal that returns an error result."""
    state.tool_calls += 1
    # Stable JSON keeps key order out of the spiral guard's signature.
    try:
        sig = f"{call.name}:{json.dumps(call.input, sort_keys=True, ensure_ascii=False)}"
    except (TypeError, ValueError):
        sig = f"{call.name}:<unhashable>"
    state.spiral.note_call(sig, polling=call.name == schema.ReadBackgroundInput.TOOL_NAME)


def _dispatch(
    harness: loop.Harness,
    state: loop_state.LoopState,
    turn: loop_state.TurnState,
    call: loop_conversation.ToolUse,
    media_budget: media.AttachmentBudget,
) -> results.ToolResult:
    """Dispatch a call against the offer that produced it.

    Args:
        harness: The execution's harness.
        state: The conversation state.
        turn: This turn's state.
        call: The tool call.
        media_budget: The turn's remaining attachment allowance.

    Returns:
        The dispatched result.
    """
    origin = (
        kinds.ToolCallOrigin(state.call_context, call.id, turn.number)
        if state.call_context is not None
        else None
    )
    if (
        call.name.startswith(mcp_catalog.MCP_TOOL_PREFIX)
        or call.name == schema.MCPSearchInput.TOOL_NAME
    ):
        loaded_before = len(state.mcp.loaded)
        result = harness.dispatcher.dispatch(
            call.name, call.input, origin=origin, mcp=state.mcp, media_budget=media_budget
        )
        # An exact name can appear in the result again without loading a new definition.
        if isinstance(result, results.MCPSearchResult) and len(state.mcp.loaded) > loaded_before:
            state.spiral.call_streak = 1
        return result
    started, asked_before = time.monotonic(), harness.dispatcher.operator_wait_s
    result = harness.dispatcher.dispatch(call.name, call.input, origin=origin)
    if call.name == schema.ReadBackgroundInput.TOOL_NAME:
        # A child's prompt answered during the wait is in the operator's figure already.
        asked_s = harness.dispatcher.operator_wait_s - asked_before
        state.stagnation.background_wait_s += time.monotonic() - started - asked_s
    return result


def turn_dispatch_tools(
    harness: loop.Harness,
    state: loop_state.LoopState,
    turn: loop_state.TurnState,
    ctx: advice.TurnContext,
) -> loop_snapshot.SessionResult | None:
    """Dispatch the turn's tool calls, then the harness's own gate run when one is due.

    Each call appends one tool result and notes its effects on `turn`; a tool error is
    an error result the model recovers from.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        turn: This turn's state.
        ctx: This turn's context.

    Returns:
        The end when the operator's command cannot execute, else None.

    Raises:
        tool_errors.DispatchStoppedError: An immediate stop interrupted dispatch.
    """  # noqa: DOC501  # the refusal's ToolError is caught below
    state.quiet.end_streak()
    media_budget = media.AttachmentBudget(
        append_only=harness.parts.compaction.endpoint.writes_summary
    )
    for tu in turn.assistant.tool_uses:
        name, tool_input = tu.name, tu.input
        if turn.finish is not None:
            # The calls after a finish are not executed, as the finish tools state.
            turn.tool_results.append(
                loop_conversation.ToolResultItem(
                    tool_use_id=tu.id,
                    content=json.dumps(
                        {"error": f"{name} not executed: it follows {turn.finish.kind}"}
                    ),
                    for_call=tu,
                )
            )
            loop_resume.mark_turn(harness, state, turn)
            continue
        served = None
        result = None
        attachments: tuple[kinds.MediaAttachment, ...] = ()
        try:
            if (refusal := turn.resp.refused.get(tu.id)) is not None:
                # The provider's front-end refused the input; the same error is the result.
                _note_call(state, tu)
                raise tool_errors.ToolError(refusal)
            tree_before = tool_effects.tree_before_command(harness, name)
            if harness.bridge.stop_now():
                raise tool_errors.DispatchStoppedError
            _note_call(state, tu)
            result = _dispatch(harness, state, turn, tu, media_budget)
            if isinstance(result, results.ReadMediaResult) and (
                reason := media_budget.refusal(result.media)
            ):
                harness.emit(journal_tools.MediaRefused(provider_tool_call_id=tu.id, reason=reason))
                raise tool_errors.ToolError(reason)
            attachments = result.attachments
            wire_result = result.to_wire()
            if note := tool_effects.left_out_note(harness, turn, result):
                wire_result["note"] = note
            # The result enters the run here: a name or an MCP text may hold a lone surrogate.
            content = unicode_text.valid_unicode(json.dumps(wire_result, ensure_ascii=False))
            tool_effects.note(
                harness, state, turn, name, result, tool_input, tree_before=tree_before
            )
            # A repeated call with an unchanged result serves a stub, so a re-read stays small.
            if (
                not harness.parts.compaction.endpoint.clears_tool_results
                and not attachments
                and state.spiral.stub_repeat(content, min_chars=DEDUPE_MIN_CHARS)
            ):
                served = (
                    f"The previous identical {name} call returned the same result "
                    f"({len(content.encode())} bytes elided)."
                )
            state.spiral.note_success(content)
            # A finish call is not work: counting it would reset the standing fruitless streak.
            if name not in ("finish_session", "finish_planning"):
                state.ok_tool_calls += 1
            loop_advice.take(
                harness, state, turn, ctx, guards.unreachable_tool(state, name, tool_input, result)
            )
            # Only a dispatched finish counts; a refused one is an error result.
            tool_effects.capture_finish(harness, state, turn, name, tool_input)
        except tool_errors.ToolError as exc:
            content = tool_effects.note_tool_error(harness, state, name, tool_input, exc)
            loop_advice.take(harness, state, turn, ctx, guards.tool_error_ladder(turn, state, ctx))
        except tool_errors.OperatorCommandUnexecutableError as exc:
            return loop_finish.unexecutable_abort(harness, exc, turn=turn.number, state=state)
        # The AGENTS.md files this call's touch gives ride after its bounded answer.
        turn.tool_results.append(
            agents_md.give(
                harness,
                state,
                turn,
                tool_effects.bounded_result(
                    tu,
                    content,
                    served,
                    attachments,
                    result,
                    harness.parts.compaction.tool_result_cap,
                    harness.output_store,
                ),
                result,
            )
        )
        loop_resume.mark_turn(harness, state, turn)
    # The gate run the harness adds to the turn, after the model's calls.
    try:
        harness.parts.gate.harness_verify(state, turn)
    except tool_errors.OperatorCommandUnexecutableError as exc:
        return loop_finish.unexecutable_abort(harness, exc, turn=turn.number, state=state)
    return None


def turn_auto_commit_and_metric(
    harness: loop.Harness, state: loop_state.LoopState, turn: loop_state.TurnState
) -> loop_snapshot.SessionResult | None:
    """Commit the turn's work, then take the automatic metric sample.

    A step the gate judged green commits as verified; any other step that changed the
    tree commits as a checkpoint. Plan mode never commits; a failed read or commit logs
    and the execution goes on.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        turn: This turn's state.

    Returns:
        The end when the operator stops at the commit hook or the metric command cannot
        execute, else None.
    """
    # A green verify with no edit after it makes a verified step; any other editing turn
    # makes a checkpoint, whatever the gate policy, so every turn stays a point to cut at.
    verified_commit = turn.verify_just_passed and not turn.edit_since_verify_pass
    unread: errors.GitError | OSError | None = None
    try:
        unjudged_changed = not verified_commit and (turn.edited or harness.parts.chain.is_dirty())
    except (errors.GitError, OSError) as exc:
        # No edit is known: the next turn's read asks for the checkpoint again.
        unjudged_changed, unread = False, exc
    if harness.mode != "run" or not (verified_commit or unjudged_changed or unread is not None):
        return None
    if unread is not None:
        harness.parts.checkpoints.report_failure(
            unread, "", turn=turn.number, label="worktree read"
        )
    if unjudged_changed:
        # The settled nudge needs this where no green verify fires per step.
        state.settled.gateless_ever_edited = True
    if unread is not None or not harness.parts.chain.per_turn:
        # `commit_per_turn` governs the commit only; the metric block is promised regardless.
        return sample_metric(harness, state, turn, sha="")
    fallback = "checkpoint" if unjudged_changed else "verify passed"
    commit_subject = fallback
    sha = ""
    try:
        # The subject reads git too (the chain's delta): a fault there is a failed commit.
        commit_subject = harness.parts.checkpoints.subject(turn, fallback=fallback)
        sha = harness.parts.checkpoints.commit(
            commit_subject, turn=turn.number, task_id=state.focus.surfaced_task_id
        )
        turn.committed = bool(sha)
        # Adoption fills an absent command; a configured gate nobody may run stays as is.
        if sha and not harness.parts.gate.command(state.verify) and harness.parts.gate.may_run():
            harness.parts.gate.maybe_adopt(state, turn)
    except (errors.GitError, OSError) as exc:
        harness.parts.checkpoints.report_failure(exc, commit_subject, turn=turn.number)
    # The operator's after-commit hook; the default answers "continue".
    if sha:
        directive = harness.bridge.after_auto_commit(turn.number, sha)
        if directive in ("undo", "exit"):
            ended = loop_steer.steer_outcome(harness, directive, turn.number, state)
            if ended is not None:
                return ended
        if directive == "stop":
            harness.log(f"LOOP: interactive stop at turn {turn.number}")
            # An operator stop reads "stopped", never "passed".
            return loop_finish.finish(
                harness,
                state,
                loop_snapshot.End(
                    "interactive_stop",
                    f"stopped interactively after turn {turn.number}"
                    f"{loop_finish.dirty_tree_note(harness)}",
                    completed=True,
                    checkpoint=False,
                    roots=True,
                ),
                turn=turn.number,
            )
    return sample_metric(harness, state, turn, sha=sha)


def sample_metric(
    harness: loop.Harness, state: loop_state.LoopState, turn: loop_state.TurnState, *, sha: str
) -> loop_snapshot.SessionResult | None:
    """Run the configured metric over the step and hand the model the reading.

    One reading per state of the tree, and none when the model ran the metric itself.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        turn: This turn's state.
        sha: The step's commit, or "" when nothing committed.

    Returns:
        The end when the operator's metric command cannot execute, else None.
    """
    if turn.metric_sampled or state.metric.denied:
        return None
    tree = harness.parts.chain.tree_sha()
    if tree and tree == state.metric.tree:
        return None
    state.metric.tree = tree
    # The same abort as the per-tool handler's.
    try:
        turn.metric_feedback = harness.metrics.auto_feedback(state, turn=turn.number, sha=sha)
    except tool_errors.OperatorCommandUnexecutableError as exc:
        return loop_finish.unexecutable_abort(harness, exc, turn=turn.number, state=state)
    turn.metric_plateau_finish = harness.metrics.plateau_finish(state.metric.history)
    return None
