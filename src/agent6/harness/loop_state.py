# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The agent loop's mutable state shapes.

`LoopState` is the per-run bookkeeping threaded through every loop phase,
`TurnState` the per-turn slice one dispatching turn accumulates, and
`NEXT_TURN` the sentinel for a discarded turn. `restore_completion_state`
carries a resume snapshot's completion-relevant fields into fresh state.
`loop_drive.drive_loop` passes both state objects through tool dispatch.
"""

from __future__ import annotations

import dataclasses
import uuid

from agent6 import kinds, review_records
from agent6.harness import (
    advice,
    finish_gates,
    guards,
    loop_conversation,
    loop_snapshot,
    metric_rules,
    quiet_turns,
)
from agent6.harness import agents_md as harness_agents_md
from agent6.harness import spiral as harness_spiral
from agent6.harness.compaction import cold_start as compaction_cold_start
from agent6.harness.compaction import window as compaction_window
from agent6.harness.verify import verdict as verify_verdict
from agent6.providers import provider_types
from agent6.tools import mcp_search, waits


@dataclasses.dataclass(slots=True)
class LoopState:
    """Mutable per-run bookkeeping threaded through the agent loop.

    One guard object per heuristic holds its counters; the rule itself is the
    advisor function in `guards`, so a heuristic is its guard, its advisor and
    its pin.

    Attributes:
        original_task: The task text the run started with.
        last_steer: The number and words of the most recent operator steer delivered.
        operator_task: The operator's words as given; "" in a state built without them.
        tool_calls: Dispatches so far.
        mcp: The conversation's loads and this request's MCP offer.
        ok_tool_calls: Dispatches that executed without a ToolError; the standing
            goal's spin guard counts only these as work since the last re-entry.
        verify: The verify verdict every "is the run green" consumer reads.
        ever_edited: True once any edit landed.
        command_cut: An immediate stop ended a running command this execution.
        root_task_id: The DAG root task id, set once by the loop.
        system: The system prompt of the turn's requests, set at the top of each turn.
        command_policy: The command policy that `system` and the turn's tools state, read with it.
        observed: What the session's first start saw, as `system` states it. Persisted.
        last_prompt: The worker's last measured input, local to this execution.
        parallel_groups_dispatched: How many `/parallel` sibling groups this run
            dispatched; names each group's children. Persisted.
        pins: Operator `/pin` instructions, re-injected verbatim after every tier-2
            restart, capped at PINS_MAX_CHARS in total. Persisted.
        agents_md: The AGENTS.md files the run was given and what carries each. Persisted.
        spiral: The repeat-call guard (`spiral`).
        no_progress: The no-progress ladder.
        settled: The settled nudge's guard.
        metric: The metric guard.
        quiet: The empty-turn guard.
        stagnation: The stagnation guard.
        memory: The facts read and written this execution.
        standing: The standing goal's state.
        reach: The reachability guard.
        focus: The DAG focus guard.
        started_tasks: Task starts seen at the worker boundary, never checkpointed.
        gates: The finish gates' state.
        execution_id: The identity of this execution.
        call_context: The identity of the turn's model call, stamped on the tool rows it
            dispatches; None before the first call.
        review_panels: Durable panel records, including prior executions.
        budget_nudges: The budget nudge state.
    """

    original_task: str
    tool_calls: int
    mcp: mcp_search.State = dataclasses.field(default_factory=mcp_search.State)
    ok_tool_calls: int = 0
    verify: verify_verdict.VerifyVerdict = dataclasses.field(
        default_factory=verify_verdict.VerifyVerdict
    )
    ever_edited: bool = False
    command_cut: bool = False
    root_task_id: str | None = None
    system: str = ""
    command_policy: str = ""
    observed: loop_snapshot.StartObservations | None = None
    last_prompt: compaction_window.MeasuredPrompt | None = None
    operator_task: str = ""
    last_steer: tuple[int, str] = (0, "")
    parallel_groups_dispatched: int = 0
    pins: list[str] = dataclasses.field(default_factory=list)
    agents_md: harness_agents_md.Given = dataclasses.field(default_factory=harness_agents_md.Given)
    # The queued questions whose answers the model has read; a resume never repeats one.
    delivered_questions: list[str] = dataclasses.field(default_factory=list)
    # The journal keeps each observed change; the model hears only the boundary's presence.
    operator_presence: str = ""
    operator_presence_notified: str = ""
    spiral: harness_spiral.SpiralGuard = dataclasses.field(
        default_factory=harness_spiral.SpiralGuard
    )
    no_progress: guards.Ladder = dataclasses.field(default_factory=guards.no_progress_ladder)
    settled: guards.SettledGuard = dataclasses.field(default_factory=guards.SettledGuard)
    metric: metric_rules.MetricGuard = dataclasses.field(default_factory=metric_rules.MetricGuard)
    quiet: quiet_turns.QuietGuard = dataclasses.field(default_factory=quiet_turns.QuietGuard)
    stagnation: guards.StagnationGuard = dataclasses.field(default_factory=guards.StagnationGuard)
    memory: guards.MemoryState = dataclasses.field(default_factory=guards.MemoryState)
    standing: guards.StandingGoal = dataclasses.field(default_factory=guards.StandingGoal)
    reach: guards.ReachabilityGuard = dataclasses.field(default_factory=guards.ReachabilityGuard)
    focus: guards.FocusGuard = dataclasses.field(default_factory=guards.FocusGuard)
    started_tasks: set[str] = dataclasses.field(default_factory=set)
    gates: finish_gates.FinishGates = dataclasses.field(default_factory=finish_gates.FinishGates)
    execution_id: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex)
    call_context: kinds.CallContext | None = None
    idle_deadline: waits.Deadline | None = None
    cold_start: compaction_cold_start.Trigger | None = None
    skip_remaining_compaction: bool = False
    review_panels: tuple[review_records.ReviewPanel, ...] = ()
    budget_nudges: guards.BudgetNudges = dataclasses.field(default_factory=guards.BudgetNudges)


def restore_completion_state(state: LoopState, snap: loop_snapshot.SessionSnapshot) -> None:
    """Carry a resume snapshot's completion bookkeeping into fresh loop state.

    The review gate-disarm, the metric and the settled nudge keep their
    counts across a resume. A fresh run never calls this. A persisted completion
    field is one field on SessionSnapshot plus one line here.

    Args:
        state: The fresh loop state.
        snap: The snapshot the run resumes from.
    """
    state.gates.review_rejections = snap.review_rejections_total
    state.verify.ever_passed = snap.verify_ever_passed
    state.verify.ever_failed = snap.verify_ever_failed
    state.verify.scoped = snap.verify_scoped
    state.settled.gateless_ever_edited = snap.gateless_ever_edited
    state.parallel_groups_dispatched = snap.parallel_groups_dispatched
    state.last_steer = snap.last_steer
    state.pins = list(snap.pins)
    # The files of this execution's prompt are in the state already, and win over the record.
    state.agents_md.carriers = snap.agents_md | state.agents_md.carriers
    state.delivered_questions = list(snap.delivered_questions)
    if snap.metric_best_score is not None:
        # The saved best counts as one reading toward a plateau.
        state.metric.history.append(
            metric_rules.MetricSample(
                label="resumed",
                score=snap.metric_best_score,
                returncode=0,
            )
        )


class NextTurn:
    """The sentinel for a discarded turn: the loop starts the next turn at once.

    A mid-stream steer that chose continue, or injected an instruction, discards
    the turn.
    """


NEXT_TURN = NextTurn()


@dataclasses.dataclass(slots=True)
class TurnState:
    """Mutable bookkeeping for one loop turn that dispatched tools.

    The loop creates one per tool-use turn and threads it through the turn
    phases; a field is written in one phase and read in a later one.
    Cross-turn state stays on `LoopState`.

    Attributes:
        number: The loop turn's number, starting at 1.
        resp: The provider response driving this turn.
        assistant: The response's message in the conversation; its parsed tool_uses
            drive the dispatch.
        finish: The finish_session or finish_planning call dispatched this turn;
            a finish gate may revoke it before the stop checks honour it.
        end_returned: True when a gate handed back an end declared without
            finish_session (a metric plateau, a silent finish).
        ending: The end whose gates are running: "finish_session" for the tool
            call, else the name the harness declared ("metric_plateau", "silent_finish").
        tool_results: The user-message items in dispatch order, with advisory notices
            appended after (or, for the broken-verify flag, between them).
        verify_just_passed: Verify went green this turn.
        verify_just_failed: Verify went red this turn.
        edit_since_verify_pass: An edit after a passing verify in the same turn
            changed the tree that verify validated; only the auto-commit gate
            reads it.
        edited: An edit landed this turn.
        wrote_memory: A write to the memory store landed this turn.
        committed: A checkpoint committed this turn.
        ran_command: A `run_command` call returned a command result this turn, in the
            foreground or the background, whatever its exit.
        waited_on_background: A read this turn selected a command still running, or the turn
            started parallel children.
        dag_mutated: A DAG tool ran this turn.
        mcp_loads: The identities loaded by each completed result, by position in `tool_results`.
        metric_sampled: The worker ran the metric itself this turn.
        metric_feedback: The metric notice for the model, if any.
        metric_plateau_finish: The plateau finish text, if the metric guard ended
            the run.
        review_text: The review's findings, if a review ran.
        end_rejected: Whether the before-finish panel rejected this turn's end,
            sat once however many ends the turn declares; None until it sits.
        stops: The advisors' decisions to end the run, in the order made; the
            stop checks honour the first one left after a standing task's absorb.
    """

    number: int
    resp: provider_types.ProviderResponse
    assistant: loop_conversation.AssistantMessage
    finish: finish_gates.FinishCall | None = None
    end_returned: bool = False
    ending: str | None = None
    tool_results: list[loop_conversation.ToolResultItem | loop_conversation.Notice] = (
        dataclasses.field(default_factory=list)
    )
    mcp_loads: dict[int, tuple[mcp_search.Identity, ...]] = dataclasses.field(default_factory=dict)
    verify_just_passed: bool = False
    verify_just_failed: bool = False
    edit_since_verify_pass: bool = False
    edited: bool = False
    wrote_memory: bool = False
    committed: bool = False
    ran_command: bool = False
    waited_on_background: bool = False
    dag_mutated: bool = False
    metric_sampled: bool = False
    metric_feedback: str | None = None
    metric_plateau_finish: str | None = None
    review_text: str | None = None
    end_rejected: bool | None = None
    stops: list[advice.Stop] = dataclasses.field(default_factory=list)
