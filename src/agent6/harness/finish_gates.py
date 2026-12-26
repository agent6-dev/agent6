# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The finish gates: what an end must satisfy, what it is called, its refusals.

The loop runs a gate list in order over the turn that declared an end and
applies the first `Refusal`: `FINISH_GATES` over a finish_session,
`END_GATES` over an end the harness declares (a metric plateau),
`SILENT_END_GATES` over a silent finish. `turn.ending` names the end judged.
Every list holds an end back while a child task is pending.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from agent6 import json_shape, kinds
from agent6.graph import models
from agent6.harness import advice, loop_snapshot, metric_rules
from agent6.harness.verify import gate as verify_gate
from agent6.harness.verify import verdict as verify_verdict
from agent6.prompts import notices
from agent6.sessions import journal_gates
from agent6.tools import schema

if TYPE_CHECKING:
    from agent6.harness import loop_state


@dataclasses.dataclass(frozen=True, slots=True)
class FinishCall:
    """A dispatched finish call as the model sent it; the finish gates may revoke it.

    Attributes:
        kind: finish_session or finish_planning.
        summary: The model's summary.
        payload: finish_session's `result`.
        stale_gate: finish_session's claim that the configured gate is stale.
        plan_markdown: finish_planning's plan.
        plan_salvaged: The summary was folded under a title-only plan.
    """

    kind: Literal["finish_session", "finish_planning"]
    summary: str
    payload: dict[str, object] | None = None
    stale_gate: str = ""
    plan_markdown: str = ""
    plan_salvaged: bool = False

    @classmethod
    def parse(cls, name: str, tool_input: object) -> FinishCall | None:
        """Return the finish a dispatched tool call declares.

        The raw tool_input is what the model sent, so a malformed call still
        parses.

        Args:
            name: The tool's name.
            tool_input: The model's input to the tool.

        Returns:
            The call, or None for any other tool.
        """
        fields = tool_input if json_shape.is_object(tool_input) else {}
        summary = str(fields.get("summary", "(no summary)"))
        if name == schema.FinishSessionInput.TOOL_NAME:
            raw_result = fields.get("result")
            if isinstance(raw_result, str):
                # A stringified result parses here; schema validation stays strict.
                try:
                    raw_result = json.loads(raw_result)
                except ValueError:
                    raw_result = None
            return cls(
                "finish_session",
                summary,
                payload=raw_result if json_shape.is_object(raw_result) else None,
                stale_gate=str(fields.get("stale_gate", "")).strip(),
            )
        if name == schema.FinishPlanningInput.TOOL_NAME:
            plan_md = str(fields.get("plan_markdown", ""))
            # A plan left in `summary` under a bare title folds under it; the review
            # gate judged the content.
            salvaged = _plan_is_title_only(plan_md) and len(summary) > len(plan_md)
            if salvaged:
                title = next((ln for ln in plan_md.splitlines() if ln.strip()), "# Plan")
                plan_md = f"{title}\n\n{summary}"
            return cls("finish_planning", summary, plan_markdown=plan_md, plan_salvaged=salvaged)
        return None


# The plan skeleton's sections after the task, as the planning prompt lays them out.
PLAN_HEADINGS = frozenset(
    {"## Context discovered", "## Tasks", "## Open questions", "## Verification approach"}
)


def with_original_task(plan_md: str, task: str) -> str:
    """Return the plan with its `## Original task` section holding the operator's text.

    The harness fills the section, up to the skeleton's next heading. The model is told
    to leave it empty, and one that quotes its first message there instead, harness lines
    included, loses the quote (a `## ` line inside the quote is the operator's own). An
    unquoted copy holding a skeleton heading of the task's own ends the section there. A plan
    without the section is returned as it came.

    Args:
        plan_md: The plan markdown.
        task: The operator's task text.

    Returns:
        The plan markdown.
    """
    lines = plan_md.splitlines()
    heading = next((i for i, ln in enumerate(lines) if ln.strip() == "## Original task"), None)
    if heading is None:
        return plan_md
    after = range(heading + 1, len(lines))
    end = next(
        (i for i in after if lines[i].strip() in PLAN_HEADINGS),
        next((i for i in after if lines[i].startswith("## ")), len(lines)),
    )
    body = [*task.strip().splitlines(), ""] if end < len(lines) else task.strip().splitlines()
    return "\n".join([*lines[: heading + 1], *body, *lines[end:]]) + (
        "\n" if plan_md.endswith("\n") else ""
    )


def _plan_is_title_only(plan_md: str) -> bool:
    """Return whether the plan has no body: only heading lines and blanks.

    Args:
        plan_md: The plan markdown.

    Returns:
        True when no line is prose.
    """
    return not any(
        line.strip() and not line.lstrip().startswith("#") for line in plan_md.splitlines()
    )


@dataclasses.dataclass(slots=True)
class FinishGates:
    """The finish gates' counters, and what a finish left for the end.

    Attributes:
        task_nudges_used: Open-task refusals sent, counting a mixed list once.
        verify_retries_used: Red finish certifications returned; `harness.verify.retries`
            caps them.
        review_rejections: The ends the before-finish panel rejected in the run, persisted
            and never decremented; past `max_rejections` the panel advises.
        stale_gate: The replacement gate the latest finish_session to carry one
            proposed; the end reports it though a gate returned that finish.
    """

    task_nudges_used: int = 0
    verify_retries_used: int = 0
    review_rejections: int = 0
    stale_gate: str = ""


OPERATOR_TASK_RETRIES = 3


def task_finish_nudge(
    open_tasks: Sequence[advice.OpenTask], gates: FinishGates, retries: int
) -> str | None:
    """Return the tasks still holding the finish, counting one refusal per end.

    Args:
        open_tasks: Open subtasks outside the waiting queue.
        gates: The counters; the nudge count advances here.
        retries: The limit for tasks created by the model.

    Returns:
        The nudge, or None to let the end through.
    """
    blockers = [
        task
        for task in open_tasks
        if gates.task_nudges_used < (OPERATOR_TASK_RETRIES if task.queued else retries)
    ]
    if not blockers:
        return None
    gates.task_nudges_used += 1
    listing = "\n".join(f"- {task.id}: {task.title}" for task in blockers)
    count = len(blockers)
    noun, verb = ("task", "is") if count == 1 else ("tasks", "are")
    if retries == OPERATOR_TASK_RETRIES:
        # update_task refuses to mark the operator's task skipped or obsolete.
        queued = ", ".join(task.id for task in blockers if task.queued)
        kept = (
            f", except a task {models.QUEUED_BY_OPERATOR} ({queued}), which it only marks passed"
            if queued
            else ""
        )
        limit = (
            f"update_task marks one skipped or obsolete{kept}; the run ends once the"
            " list is clear, or on the 4th call."
        )
    else:
        limit = (
            f"Open-task deferrals: {gates.task_nudges_used}. Limits on this count: "
            f"{retries} for model-created tasks, {OPERATOR_TASK_RETRIES} for operator-queued tasks."
        )
    return notices.render(
        notices.Topic.FINISH,
        f"finish_session deferred: {count} {noun} {verb} pending or in_progress:\n"
        f"{listing}\n{limit}",
    )


def red_gate_returns(
    when: kinds.VerifyWhen,
    verify_retries: int,
    verify: verify_verdict.VerifyVerdict,
    used: int,
    *,
    gate_present: bool,
) -> bool:
    """Return whether the model must fix a red gate, so an end over it goes back.

    One answer for finish_session and the ends the harness declares, so neither
    hands back a gate the model cannot run.

    Args:
        when: The driving role's `verify`.
        verify_retries: `[harness.verify].retries`.
        verify: The run's verify verdict.
        used: The returns this kind of end already took.
        gate_present: A gate exists and the harness must run it.

    Returns:
        True when the gate exists, was not red before the run touched anything
        (or this run has since made it green), and returns are left.
    """
    return (
        when != "never"
        and gate_present
        and (verify.baseline_ok is not False or verify.ever_passed)
        and used < verify_retries
    )


def contract_refusal(problems: Sequence[str]) -> str:
    """Return the notice a finish_session with a `result` off the schema returns with.

    Args:
        problems: The validator's findings.

    Returns:
        The refusal text.
    """
    return notices.render(
        notices.Topic.FINISH,
        "finish_session refused: "
        + "; ".join(problems)
        + ". Call finish_session again with a `result` that satisfies the schema.",
    )


def finish_reason(
    kind: loop_snapshot.SessionEndReason,
    *,
    stale_gate: str,
    tree_green: bool | None,
    verify: verify_verdict.VerifyVerdict,
) -> loop_snapshot.SessionEndReason:
    """Return what a finish is called.

    `gate_stale` needs a gate that is red: green means it passed, and a gateless
    run has none to be stale. `gate_red_at_base` outranks a plain finish over
    red, since the gate was failing before this run touched anything; it comes
    from an observation, never a guess.

    Args:
        kind: The end as declared.
        stale_gate: The model's claim that the gate is stale, "" for none.
        tree_green: The gate's verdict on the tree, None on a gateless run.
        verify: The run's verify verdict.

    Returns:
        The end reason.
    """
    if kind == "finish_session" and tree_green is False:
        if stale_gate:
            return "gate_stale"
        if verify.baseline_ok is False and not verify.ever_passed:
            return "gate_red_at_base"
    return kind


def finish_contract(
    turn: loop_state.TurnState, state: loop_state.LoopState, ctx: advice.TurnContext
) -> advice.Refusal | None:
    """Return a finish_session whose `result` is off the machine state's schema.

    The retry happens in-execution instead of the execution ending failed over
    correct work. Uncapped: the budget and turn backstops end a model that
    never conforms.

    Args:
        turn: The turn that declared the end.
        state: The run's loop state.
        ctx: The turn's facts.

    Returns:
        The refusal with the problems, or None.
    """
    if ctx.finish_validator is None:
        return None
    problems = ctx.finish_validator(turn.finish.payload if turn.finish is not None else None)
    if not problems:
        return None
    return advice.Refusal(
        contract_refusal(problems),
        event=journal_gates.FinishRefusedContract(turn=turn.number, problems=problems),
        log=f"  finish_session returned: result violates the contract at turn {turn.number}",
    )


def children_finish(
    turn: loop_state.TurnState, state: loop_state.LoopState, ctx: advice.TurnContext
) -> advice.Refusal | None:
    """Hold an end until every task that may still merge has.

    Uncapped: a child the model no longer wants is stopped, and a stopped child never
    merges, so it holds no end.

    Args:
        turn: The turn that declared the end.
        state: The run's loop state.
        ctx: The turn's facts.

    Returns:
        The refusal naming the children and what to do with them, or None.
    """
    children = ctx.unmerged_children()
    if not children:
        return None
    ending = turn.ending or "finish_session"
    refused = "finish_session refused" if ending == "finish_session" else "the run cannot end yet"
    listing = "\n".join(f"- {child}: {standing}" for child, standing in children)
    return advice.Refusal(
        notices.render(
            notices.Topic.FINISH,
            f"{refused}: {len(children)} child(ren) have pending work:\n{listing}\n"
            "read_background with a child's id reads it, read_background with wait_s and no id"
            " waits for the next to end, and stop_background stops one, whose work then does not"
            " merge. Tasks complete at a turn boundary after their children end, and attempts"
            " once their judges have ranked them.",
        ),
        event=journal_gates.FinishRefusedChildren(
            turn=turn.number, children=[child for child, _standing in children], trigger=ending
        ),
        log=(
            f"  {ending} returned: {len(children)} child(ren) have pending work"
            f" at turn {turn.number}"
        ),
    )


def review_finish(
    turn: loop_state.TurnState, state: loop_state.LoopState, ctx: advice.TurnContext
) -> advice.Refusal | None:
    """Sit the before-finish panel over the turn's end.

    Args:
        turn: The turn that declared the end.
        state: The run's loop state.
        ctx: The turn's facts.

    Returns:
        An empty refusal on a rejection, since the findings reach the model
        with the turn's notices; else None.
    """
    return advice.Refusal("") if ctx.end_rejected(turn, turn.ending or "finish_session") else None


def open_tasks_finish(
    turn: loop_state.TurnState, state: loop_state.LoopState, ctx: advice.TurnContext
) -> advice.Refusal | None:
    """Hold a run's end while the worker's own subtasks are open, capped.

    Args:
        turn: The turn that declared the end.
        state: The run's loop state.
        ctx: The turn's facts.

    Returns:
        The refusal naming the open tasks, or None.
    """
    if ctx.mode != "run":
        return None
    nudge = task_finish_nudge(ctx.open_subtasks(), state.gates, ctx.task_finish_retries)
    if nudge is None:
        return None
    ending = turn.ending or "finish_session"
    return advice.Refusal(
        nudge,
        event=journal_gates.FinishRefusedTasks(
            turn=turn.number, nudges_used=state.gates.task_nudges_used, trigger=ending
        ),
        log=(
            f"  {ending} gated: open subtasks remain (nudge"
            f" #{state.gates.task_nudges_used}) at turn {turn.number}"
        ),
    )


def verify_finish(
    turn: loop_state.TurnState, state: loop_state.LoopState, ctx: advice.TurnContext
) -> advice.Refusal | None:
    """Return a run's end over a tree the gate did not certify.

    The end returns `harness.verify.retries` times, then stands: reported finished,
    never passed. The model need not fix a gate that was red before the run
    touched anything, so it is never returned.

    Args:
        turn: The turn that declared the end.
        state: The run's loop state.
        ctx: The turn's facts.

    Returns:
        The refusal with the red notice, or None.
    """
    gates = state.gates
    if not (
        ctx.mode == "run"
        and ctx.tree_green() is False
        and red_gate_returns(
            ctx.verify,
            ctx.verify_retries,
            state.verify,
            gates.verify_retries_used,
            gate_present=ctx.gate_present(),
        )
    ):
        return None
    gates.verify_retries_used += 1
    used = gates.verify_retries_used
    ending = turn.ending or "finish_session"
    return advice.Refusal(
        verify_gate.finish_red_notice(used=used, retries=ctx.verify_retries),
        event=journal_gates.FinishRefusedVerify(turn=turn.number, nudges_used=used, trigger=ending),
        log=(
            "  finish_session returned: verify not green"
            f" (return #{used} of {ctx.verify_retries}) at turn {turn.number}"
        ),
    )


def standing_finish(
    turn: loop_state.TurnState, state: loop_state.LoopState, ctx: advice.TurnContext
) -> advice.Refusal | None:
    """Re-enter a ready standing task instead of ending the run.

    Uncapped, since the goal is deliberate; the absorb refuses on spent budget
    or a spin, so the finish then stands.

    Args:
        turn: The turn that declared the end.
        state: The run's loop state.
        ctx: The turn's facts.

    Returns:
        The re-entry nudge as a refusal, or None.
    """
    if ctx.mode != "run":
        return None
    nudge = ctx.standing_absorb("finish_session", turn.number)
    return None if nudge is None else advice.Refusal(nudge)


# One precedence for every end: children's work merges before the tree is judged, and a red
# tree returns the end before the panel sits.
FINISH_GATES: tuple[advice.Gate, ...] = (
    finish_contract,
    children_finish,
    verify_finish,
    review_finish,
    metric_rules.metric_early_finish,
    open_tasks_finish,
    standing_finish,
)
# A harness-declared end has no payload; its standing rule sits at the stop.
END_GATES: tuple[advice.Gate, ...] = (
    children_finish,
    verify_finish,
    review_finish,
    open_tasks_finish,
)
# A silent finish is a finish the model wrote in prose: the metric rule applies.
SILENT_END_GATES: tuple[advice.Gate, ...] = (
    children_finish,
    verify_finish,
    review_finish,
    metric_rules.metric_early_finish,
    open_tasks_finish,
)
