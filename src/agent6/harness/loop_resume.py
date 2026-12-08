# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Restore and persist execution snapshots."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from agent6 import budget, errors, kinds, portable
from agent6.harness import (
    loop_conversation,
    loop_snapshot,
    loop_state,
    metric_rules,
    operator_bridge,
)
from agent6.harness.compaction import cold_start, strategy
from agent6.harness.compaction import rules as compaction_rules
from agent6.prompts import compaction as prompts_compaction
from agent6.providers import provider_types
from agent6.sessions import journal

if TYPE_CHECKING:
    from agent6.harness import loop


def fold_interrupted_turn(
    harness: loop.Harness,
    snapshot: loop_snapshot.SessionSnapshot,
    load_image: loop_conversation.ImageLoader | None = None,
) -> tuple[loop_snapshot.SessionSnapshot, tuple[str, ...]]:
    """Advance the snapshot past a turn the last execution died in, and drop the marker.

    The advanced snapshot is on disk before the marker goes, so no later death re-runs
    the turn's calls.

    Args:
        harness: The execution's harness.
        snapshot: The snapshot the execution resumes from.
        load_image: Reloads an operator's image the snapshot names.

    Returns:
        The snapshot to resume from, and the names of the calls that never returned.

    Raises:
        OSError: The advanced snapshot could not be written.
    """
    assert harness.resume_state_path is not None
    marker = harness.resume_state_path.parent / loop_snapshot.TURN_IN_FLIGHT_NAME
    try:
        flight = loop_snapshot.read_turn_marker(marker)
    except ValueError as exc:
        harness.log(
            "LOOP: dropped an in-flight turn record that does not parse:"
            f" {str(exc).splitlines()[0]}"
        )
        flight = None
    interrupted: tuple[str, ...] = ()
    if flight is not None and flight.turn == snapshot.next_turn:
        try:
            snapshot, interrupted = loop_snapshot.fold_interrupted_turn(
                snapshot, flight, load_image=load_image
            )
        except ValueError as exc:
            harness.log(
                f"LOOP: dropped an in-flight turn record the snapshot does not lead to: {exc}"
            )
        else:
            portable.atomic_write(harness.resume_state_path, snapshot.model_dump_json())
    loop_snapshot.clear_turn_marker(marker)
    return snapshot, interrupted


def seed_carryover(
    harness: loop.Harness,
    state: loop_state.LoopState,
    conversation: loop_conversation.Conversation,
    resume_from: loop_snapshot.SessionSnapshot | None,
) -> None:
    """Seed the execution's carried state and announce it for the read model.

    A resumed or forked execution re-announces its restored pins and elision counters,
    even when empty: the fold replaces on these events, so the surfaces never list a pin no
    restart will re-inject. A fresh run seeded with pins takes the same path.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        conversation: The conversation the pins are announced into.
        resume_from: The snapshot a resumed execution restores; None for a fresh run.

    Raises:
        loop_snapshot.ResumeError: The journal is missing the saved metric revision.
    """
    if resume_from is not None:
        loop_state.restore_completion_state(state, resume_from)
        if harness.events is not None and harness.media_input.route.provider:
            idle = harness.compaction.idle
            state.cold_start = cold_start.detect(
                harness.events.path,
                actor=kinds.session_kind(harness.mode).role,
                route=harness.media_input.route,
                limit=idle.seconds if idle else -1,
                now=time.time(),
            )
        if harness.mode == "run" and harness.events is not None:
            harness.metrics.restore(harness.events.path)
            revision = harness.metrics.revision
            if revision < resume_from.metric_revision:
                raise loop_snapshot.ResumeError("the journal is missing the saved metric revision")
            if revision != resume_from.metric_revision:
                # A setting reached the journal just before the execution lost its checkpoint.
                state.metric = metric_rules.MetricGuard()
            if revision:
                conversation.notice(harness.metrics.notice())
        state.verify.adopted = harness.adopted_on_resume
        carry_verify_verdict(harness, state, resume_from)
        if resume_from.verify_withheld and harness.dispatcher.command_policy() == "deny":
            # The correction waits for an execution with the gate: keep it pending.
            harness.dispatcher.verify_withheld = True
        if fact := harness.verify_fact(state):
            conversation.notice(f"[harness verify] {fact}")
        harness.emit(journal.PinRestored(pins=list(state.pins), count=len(state.pins)))
        elided, gists = compaction_rules.count_elisions(conversation)
        harness.emit(journal.CompactRestored(elided=elided, gists=gists))
    elif harness.initial_pins:
        # The pin owner applies the cap and the non-empty check; a refused pin is logged.
        for pin in harness.initial_pins:
            if not operator_bridge.try_pin(state.pins, pin):
                harness.log(
                    f"  --pin refused (empty or over the {operator_bridge.PINS_MAX_CHARS}-char cap)"
                )
                harness.emit(
                    journal.PinRefused(chars=len(pin), limit=operator_bridge.PINS_MAX_CHARS)
                )
        harness.emit(journal.PinRestored(pins=list(state.pins), count=len(state.pins)))
        if state.pins:
            conversation.notice(prompts_compaction.pinned_block(state.pins))


def apply_cold_start(
    harness: loop.Harness, state: loop_state.LoopState, context: strategy.Context
) -> journal.ColdStartAction:
    """Let the strategy decide what the first request of a cold resume sends.

    Args:
        harness: The execution that owns the strategy.
        state: The execution with the pending cold trigger.
        context: The prepared turn.

    Returns:
        What happened to the history. An endpoint that writes summaries keeps its own
        compaction, and a strategy without the rule resends.

    Raises:
        ProviderError: The provider refused the summary; the kept history is reported first.
        BudgetExceededError: The budget refused the summary; reported the same way.
        ProviderAborted: The operator stopped the run.
        ProviderInterrupted: A steer is pending.
    """
    if harness.compaction.endpoint.writes_summary:
        return "endpoint"
    if not isinstance(harness.compactor, strategy.ColdStartStrategy):
        return "resend"
    try:
        return harness.compactor.cold_start(context)
    except (provider_types.ProviderAborted, provider_types.ProviderInterrupted):
        raise
    except (provider_types.ProviderError, budget.BudgetExceededError):
        report_cold_start(harness, state, "summary_failed", 0)
        raise


def report_cold_start(
    harness: loop.Harness, state: loop_state.LoopState, action: journal.ColdStartAction, saved: int
) -> None:
    """Report the cold step once for the resumed execution.

    Args:
        harness: The execution that owns the log and journal.
        state: The execution with the pending cold trigger.
        action: What happened to the history.
        saved: The reduction in characters in the prepared worker history.
    """
    assert state.cold_start is not None
    record = state.cold_start.record(harness.compaction.cold_start, action, saved)
    harness.log(record.message)
    harness.emit(record)
    state.cold_start = None


def carry_adopted_gate(
    harness: loop.Harness, snapshot: loop_snapshot.SessionSnapshot
) -> tuple[str, ...]:
    """Carry the gate a gateless run adopted in an earlier execution.

    Args:
        harness: The execution's harness.
        snapshot: The snapshot the execution resumes from.

    Returns:
        The snapshot's command when the config names none and the jail can run it; `()`
        otherwise, and the execution-start notice reads the gate as swapped.
    """
    argv = tuple(snapshot.verify_command)
    if harness.gate.configured or not argv or not harness.dispatcher.adopt_verify_command(argv):
        return ()
    harness.log(f"LOOP: verify gate carried from the last execution: {' '.join(argv)}")
    harness.emit(
        journal.VerifyInferred(
            command=list(argv),
            source="resumed",
            adopted_at=snapshot.next_turn,
        )
    )
    return argv


def carry_verify_verdict(
    harness: loop.Harness, state: loop_state.LoopState, snap: loop_snapshot.SessionSnapshot
) -> None:
    """Carry the prior execution's verify observation when it still describes this tree.

    Content identity carries a verdict across commits with the same tree. A snapshot without
    a tree observation requires its original clean commit. `baseline_ok` describes one gate's
    run on the base commit, so a resume that moved the base or changed the gate carries none.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        snap: The snapshot the execution resumes from.
    """
    gate = harness.gate.configured or harness.adopted_on_resume
    if snap.base_sha == harness.chain.base_sha and tuple(snap.verify_command) == tuple(gate):
        state.verify.baseline_ok = snap.baseline_ok
    state.standing.tools_mark = snap.standing_tools_mark
    state.standing.fruitless = snap.standing_fruitless
    state.ok_tool_calls = snap.ok_tool_calls
    state.verify.final_verify_id = snap.final_verify_id
    if snap.verify_tree:
        # The verified tree is a fact either way; its verdict carries only onto the same tree.
        state.verify.command = tuple(snap.verify_command)
        state.verify.verify_tree = snap.verify_tree
        if snap.verify_tree == harness.chain.tree_sha():
            state.verify.last_ok = snap.last_verify_ok
            state.verify.edited_since = snap.edited_since_verify
        else:
            state.verify.edited_since = True
        return
    if snap.last_verify_ok is None or not snap.head_sha:
        return
    try:
        if snap.head_sha != harness.chain.checkpoint_head_sha():
            return
        dirty = harness.chain.is_dirty()
    except (errors.GitError, OSError):
        return
    if not dirty:
        state.verify.command = tuple(snap.verify_command)
        state.verify.last_ok = snap.last_verify_ok
        state.verify.edited_since = snap.edited_since_verify


def save_resume_snapshot(
    harness: loop.Harness,
    state: loop_state.LoopState,
    messages: list[dict[str, Any]],
    *,
    next_turn: int,
    write_checkpoint: bool = False,
) -> None:
    """Write the resume snapshot, and the turn's checkpoint when asked.

    Written before each model call and again after the turn's tool results land, so a
    crash after a non-idempotent tool resumes from after it. Every write advances the
    latest pointer; only the pre-call write owns `checkpoints/<next_turn>.json`, so
    `fork --at-turn N` has one meaning. Atomic, so a crash mid-write keeps the prior
    snapshot. A None `resume_state_path` writes nothing.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        messages: The conversation in wire form.
        next_turn: The turn the snapshot resumes at.
        write_checkpoint: Also write the turn's checkpoint file.
    """
    if harness.resume_state_path is None:
        return
    harness.gate.sync_evidence(state.verify)
    goal = harness.metrics.goal
    best = (
        metric_rules.best_metric_sample(state.metric.history, goal=goal)
        if goal is not None
        else None
    )
    snapshot = loop_snapshot.SessionSnapshot(
        system=state.system,
        messages=messages,
        tool_calls=state.tool_calls,
        next_turn=next_turn,
        root_task_id=state.root_task_id,
        original_task=state.original_task,
        task_source=harness.task_source,
        operator_task=state.operator_task,
        last_steer=state.last_steer,
        base_sha=harness.chain.base_sha,
        verify_command=harness.gate.command(state.verify),
        review_rejections_total=state.gates.review_rejections,
        verify_ever_passed=state.verify.ever_passed,
        verify_ever_failed=state.verify.ever_failed,
        gateless_ever_edited=state.settled.gateless_ever_edited,
        parallel_groups_dispatched=state.parallel_groups_dispatched,
        pins=tuple(state.pins),
        agents_md=dict(state.agents_md.carriers),
        delivered_questions=tuple(state.delivered_questions),
        metric_revision=harness.metrics.revision,
        metric_best_score=best.score if best is not None else None,
        last_verify_ok=state.verify.last_ok,
        final_verify_id=state.verify.final_verify_id,
        verify_tree=state.verify.verify_tree,
        edited_since_verify=state.verify.edited_since,
        baseline_ok=state.verify.baseline_ok,
        verify_scoped=state.verify.scoped,
        verify_withheld=harness.dispatcher.verify_withheld,
        memory_written=state.memory.written,
        memory_flip_nudged=state.memory.flip_nudged,
        standing_tools_mark=state.standing.tools_mark,
        standing_fruitless=state.standing.fruitless,
        ok_tool_calls=state.ok_tool_calls,
        head_sha=harness.chain.checkpoint_head_sha(),
        graph_version=harness.checkpoint_graph_version(),
    )
    blob = snapshot.model_dump_json()
    # Recovery state, not run output: an unwritable state dir warns once and never aborts.
    try:
        # The checkpoint first, then the latest pointer, so a fork keeps a durable target.
        if write_checkpoint:
            cp_dir = harness.resume_state_path.parent / "checkpoints"
            loop_snapshot.write_checkpoint(cp_dir / f"{next_turn:04d}.json", snapshot)
        portable.atomic_write(harness.resume_state_path, blob)
    except OSError as exc:
        if not harness.snapshot_write_failed:
            harness.snapshot_write_failed = True
            harness.log(
                f"LOOP: WARNING could not persist resume snapshot ({exc}); "
                "resume/fork are unavailable for this run, continuing anyway"
            )


def mark_turn(harness: loop.Harness, turn: loop_state.TurnState) -> None:
    """Write the in-flight marker: the turn's calls and the results that returned so far.

    Args:
        harness: The execution's harness.
        turn: This turn's state.
    """
    if harness.resume_state_path is None:
        return
    loop_snapshot.write_turn_marker(
        harness.resume_state_path.parent / loop_snapshot.TURN_IN_FLIGHT_NAME,
        loop_snapshot.TurnInFlight(
            turn=turn.number,
            assistant=turn.assistant.raw_content,
            results=tuple(
                loop_snapshot.InFlightResult(
                    content=item.content, unshown_answer=item.unshown_answer
                )
                for item in turn.tool_results
                if isinstance(item, loop_conversation.ToolResultItem)
            ),
        ),
    )
