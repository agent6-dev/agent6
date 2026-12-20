"""Check stops, hand over queued work and record the end of an execution."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import pydantic

from agent6 import grammar, json_shape
from agent6.context import memory as agent6_memory
from agent6.graph import curator as graph_curator
from agent6.graph import models, order
from agent6.harness import (
    advice,
    finish_gates,
    loop_conversation,
    loop_opening,
    loop_resume,
    loop_snapshot,
    loop_state,
    loop_steer,
    tool_effects,
)
from agent6.harness.verify import child as child_verify
from agent6.prompts import notices
from agent6.sessions import completion, ipc, journal, journal_context
from agent6.tools import tool_errors

if TYPE_CHECKING:
    from agent6.harness import loop


def handover(
    harness: loop.Harness,
    state: loop_state.LoopState,
    turn: loop_state.TurnState,
    conversation: loop_conversation.Conversation,
    summary: str,
) -> bool:
    """Continue an accepted finish with the operator's waiting work.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        turn: The turn that finished the opening job.
        conversation: The conversation the notice enters.
        summary: The finish summary to leave on the opening job.

    Returns:
        True when the queue needs another turn.
    """
    if harness.mode != "run" or harness.bridge.stop_now():
        return False
    if loop_steer.take_requests(harness, state, conversation) and harness.bridge.stop_now():
        return False
    silent = turn.ending == "silent_finish"
    notice = harness.operator_tasks.handover(
        state.root_task_id, summary, parking=silent and harness.interactive
    )
    if notice is None:
        return False
    state.settled.restart()
    conversation.notice(notice)
    # A tool turn has already snapshotted. Its next call may be on resume.
    if not silent and harness.resume_state_path is not None:
        loop_resume.save_resume_snapshot(
            harness, state, conversation.to_wire(snapshot=True), next_turn=turn.number + 1
        )
    return True


def turn_stop_checks(
    harness: loop.Harness,
    state: loop_state.LoopState,
    turn: loop_state.TurnState,
    conversation: loop_conversation.Conversation,
) -> loop_snapshot.SessionResult | None:
    """End the execution on an advisor's stop, else on a finish that passed the gates.

    Runs after the turn's tool results are in the conversation and snapshotted.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        turn: This turn's state.
        conversation: The conversation so far.

    Returns:
        The end, or None when the execution goes on.
    """
    harness.standing.absorb_soft_stop(state, turn, conversation)
    for stop in turn.stops:
        end = stop.end()
        if stop.declared and handover(harness, state, turn, conversation, end.summary):
            return None
        if stop.log:
            harness.log(stop.log)
        return finish(harness, state, end, turn=turn.number)
    finish_call = turn.finish
    if finish_call is not None:
        if finish_call.kind == "finish_session" and loop_steer.operator_state(
            harness, conversation, state, boundary=False
        ):
            turn.finish = None
            state.settled.restart()
            conversation.notice(
                notices.render(
                    notices.Topic.FINISH,
                    "finish_session deferred: an operator answer arrived."
                    " Read it before finishing.",
                )
            )
            return None
        if finish_call.kind == "finish_session" and handover(
            harness, state, turn, conversation, finish_call.summary
        ):
            return None
        harness.log(f"LOOP: {finish_call.kind} called at turn {turn.number}")
        harness.checkpoints.final(turn=turn.number, task_id=state.focus.surfaced_task_id)
        # A finish_session over a red or stale verify reads "finished", not "passed".
        reason = finish_gates.finish_reason(
            finish_call.kind,
            stale_gate=finish_call.stale_gate,
            tree_green=harness.gate.tree_green(state.verify),
            verify=state.verify,
        )
        check_decisions_recorded(harness, state)
        return finish(
            harness,
            state,
            loop_snapshot.End(
                reason,
                finish_call.summary,
                list_open_tasks=True,
                completed=True,
                verdict="grounded" if finish_call.kind == "finish_session" else "passed",
                checkpoint=False,
                finish_payload=finish_call.payload,
                plan_markdown=finish_call.plan_markdown,
            ),
            turn=turn.number,
        )
    return None


def child_verification(
    harness: loop.Harness, state: loop_state.LoopState, tree: str
) -> journal.ChildVerification | None:
    """Find a child's full pass unless the local gate judged this tree or was withheld.

    Args:
        harness: The execution's harness.
        state: The execution's verification state.
        tree: The parent's worktree content id.

    Returns:
        The child proof when the parent's gate and tree match it.
    """
    if not harness.resume_state_path or not harness.gate.present(state.verify):
        return None
    harness.gate.sync_evidence(state.verify)
    if state.verify.final_verify_id and state.verify.verify_tree in (None, tree):
        return None
    return child_verify.covering_pass(
        harness.resume_state_path.parent, tree, harness.gate.command(state.verify)
    )


def finish(
    harness: loop.Harness,
    state: loop_state.LoopState,
    end: loop_snapshot.End,
    *,
    turn: int,
    stop: ipc.StopRequest | None = None,
) -> loop_snapshot.SessionResult:
    """Record the end and return the execution's result.

    Every stop carries the gate's word for the final tree.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        end: The end declared.
        turn: The turn it ended on.
        stop: The request with the stop command's live count, if any.

    Returns:
        The execution's result.
    """
    # Verification and checkpointing can outlive the call that asked to finish.
    if end.completed and harness.bridge.stop_now():
        return loop_steer.finish_stop(harness, turn, state)
    tool_effects.write_plan(harness, state, end)
    # Children end with the execution that started them; a stopped child never merges.
    stopped, ended = harness.children.close(turn) if harness.children is not None else ((), ())
    stop = stop or ipc.StopRequest(execution=harness.execution_id)
    ended = tuple(child for child in ended if child not in (stop.live_children or ()))
    counted = stop.live_children if stop.live_children is not None else stopped
    if counted:
        notice = stop.live_notice or f"stopped with the run: {', '.join(counted)}"
        harness.log(f"LOOP: {len(counted)} child(ren) {notice}")
        end = dataclasses.replace(end, summary=f"{end.summary}; {notice}")
    if ended:
        harness.log(f"LOOP: {len(ended)} child(ren) ended with pending tasks: {', '.join(ended)}")
        end = dataclasses.replace(
            end,
            summary=f"{end.summary}; {len(ended)} child(ren) ended, their dispatches complete"
            " when the run resumes",
        )
    open_tasks = loop_opening.open_subtasks(harness, awaiting_mark_only=not end.list_open_tasks)
    end = dataclasses.replace(end, summary=advice.with_open_tasks(end.summary, open_tasks))
    if end.checkpoint:
        harness.checkpoints.final(turn=turn, task_id=state.focus.surfaced_task_id)
    # An end the loop declares is no death: the next resume re-enters at the snapshot.
    if harness.resume_state_path is not None:
        loop_snapshot.clear_turn_marker(
            harness.resume_state_path.parent / loop_snapshot.TURN_IN_FLIGHT_NAME
        )
    roots = end.roots if end.roots is not None else end.verdict != "failed"
    if roots:
        pass_pending_root_tasks(harness)
    tree, staged = harness.chain.tree_ids() if end.event and harness.mode == "run" else ("", "")
    verification = harness.gate.verification(state.verify)
    child_pass = (
        child_verification(harness, state, tree)
        if tree and end.completed and verification != "passed"
        else None
    )
    if child_pass:
        verification = "passed"
    final_verify_id = None if child_pass else state.verify.final_verify_id
    left: dict[str, Any] = {"final_verify_id": final_verify_id}
    if child_pass:
        left["child_verification"] = child_pass
    if tree:
        left["tree"] = tree
        if staged:
            left["index_tree"] = staged
    if end.event:
        harness.emit(
            journal.SessionStop(
                execution_id=harness.execution_id,
                reason=end.reason,
                summary=end.summary,
                turns=turn,
                verification=verification,
                scoped=not child_pass
                and (state.verify.scoped if end.verdict == "grounded" else end.scoped),
                **left,
                **end.fields,
            )
        )
    record_memory_use(harness, state)
    if harness.contract is not None and harness.resume_state_path is not None:
        completion.write_completion(
            harness.resume_state_path.parent,
            completion.CompletionRecord(
                text=end.summary,
                stop_reason=end.reason,
                output_tokens=harness.caller.counter.output_tokens,
                calls=harness.caller.counter.attempts,
                diagnostics=tuple(harness.contract_diagnostics),
                session_id=harness.session_id,
                review_binding=harness.contract.review_binding,
                response_stop_reason=harness.contract_response.stop_reason
                if harness.contract_response
                else "",
                response_output_tokens=harness.contract_response.output_tokens
                if harness.contract_response
                else 0,
                reasoning_chars=sum(
                    len(str(b.get("thinking") or ""))
                    for b in (harness.contract_response.raw.get("content") or [])
                    if json_shape.is_object(b) and b.get("type") == "thinking"
                )
                if harness.contract_response
                else 0,
                asked_for_tools=bool(
                    harness.contract_response and harness.contract_response.tool_uses
                ),
            ),
        )
    return loop_snapshot.SessionResult(
        completed=end.completed,
        verification=verification,
        reason=end.reason,
        summary=end.summary,
        turns=turn,
        tool_calls=state.tool_calls,
        finish_payload=end.finish_payload,
        stale_gate=state.gates.stale_gate,
        final_verify_id=final_verify_id,
        child_verification=child_pass,
    )


def pass_pending_root_tasks(harness: loop.Harness) -> None:
    """Mark the open root tasks passed at a completed end.

    The worker finishes without touching the root it was seeded, so a completed
    execution would otherwise read `tasks 0/1`; open subtasks stay as they are.

    Args:
        harness: The execution's harness.
    """
    if harness.curator is None:
        return
    changed = False
    for nid, node in harness.curator.nodes().items():
        if node.parent_id is None and node.status in order.OPEN_STATUSES:
            try:
                harness.curator.update_status(
                    models.UpdateStatusIntent(id=nid, new_status="passed")
                )
                changed = True
            except graph_curator.CuratorError as exc:  # this root refused; the next may not
                harness.log(f"LOOP: auto-pass root {nid} refused: {exc}")
            except (
                OSError,
                pydantic.ValidationError,
            ) as exc:  # a write fault must not break finish
                harness.log(f"LOOP: auto-pass root {nid} failed: {exc}")
                break  # a curator write failure fails for every remaining node too
    if changed:
        loop_opening.emit_graph_snapshot(harness)


def record_memory_use(harness: loop.Harness, state: loop_state.LoopState) -> None:
    """Persist the memory facts this execution wrote and read; a write fault logs.

    Args:
        harness: The execution's harness.
        state: The execution's state.
    """
    memory = state.memory
    if harness.state_dir is None or not (memory.wrote or memory.read or memory.deleted):
        return
    try:
        agent6_memory.record_use(
            harness.state_dir,
            session=harness.session_id or "?",
            wrote=tuple(state.memory.wrote),
            created=tuple(state.memory.created),
            deleted=tuple(state.memory.deleted),
            read=dict(state.memory.read),
        )
    except OSError as exc:
        harness.log(f"LOOP: memory use record failed: {exc}")


def unexecutable_abort(
    harness: loop.Harness,
    exc: tool_errors.OperatorCommandUnexecutableError,
    *,
    turn: int,
    state: loop_state.LoopState,
) -> loop_snapshot.SessionResult:
    """End the execution when the operator's verify or metric command cannot run.

    The model cannot fix operator config, so the end is loud rather than a gate that
    never executes.

    Args:
        harness: The execution's harness.
        exc: The error naming the command.
        turn: The current turn.
        state: The execution's state.

    Returns:
        The execution's result.
    """
    harness.log(f"LOOP: aborting -- {exc}")
    # Verify never went green, so the edits may exist only in the worktree.
    return finish(
        harness, state, loop_snapshot.End("verify_command_unexecutable", str(exc)), turn=turn
    )


def dirty_tree_note(harness: loop.Harness) -> str:
    """Return the summary suffix naming an uncommitted worktree, or "" outside run mode."""
    return harness.chain.dirty_note() if harness.mode == "run" else ""


def check_decisions_recorded(harness: loop.Harness, state: loop_state.LoopState) -> None:
    """Report a recorded ruling missing from decisions.md at the finish; never a block.

    Args:
        harness: The execution's harness.
        state: The execution's state.
    """
    if harness.state_dir is None or not state.decisions_recorded:
        return
    try:
        text = agent6_memory.decisions_path(harness.state_dir).read_text(encoding="utf-8")
    except OSError:
        text = ""
    missing = [e for e in state.decisions_recorded if e.strip() not in text]
    if missing:
        count = grammar.plural(len(missing), "recorded decision")
        harness.log(f"LOOP: {count} missing from decisions.md")
        harness.emit(journal_context.DecisionUnrecorded(missing=len(missing)))
