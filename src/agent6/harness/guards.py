# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The loop's guards: one advisor function per heuristic that nudges or ends a run.

Each reads its counters from the guard object the loop holds on `LoopState`
and answers with a shape from `advice`. The loop runs `BEFORE_CALL` ahead of
the provider call and `AFTER_TOOLS` once a turn's tools have run, in order.

Counters not named in `SessionSnapshot` are execution-local: a resume is
operator-initiated, so refreshed patience is the operator granting another
window. The completion-relevant subset persists (`restore_completion_state`).
"""

from __future__ import annotations

import dataclasses
import time
from typing import TYPE_CHECKING, Literal

from agent6 import host_path, json_shape
from agent6.graph import models, order
from agent6.harness import advice, finish_gates, loop_snapshot, metric_rules, nudges
from agent6.harness.tasks import focus as dag_focus
from agent6.prompts import notices
from agent6.sessions import journal, journal_context
from agent6.tools import results

if TYPE_CHECKING:
    from agent6.harness import loop_state

Rung = Literal["nudge", "escalate", "stop"]


@dataclasses.dataclass(slots=True)
class Ladder:
    """A nudge, escalate, stop ladder over a streak.

    Attributes:
        nudge_after: The streak the first nudge goes out at.
        escalate_after: The streak the escalation goes out at, once the nudge did.
        stop_after: The streak the stop comes at, once both did.
        used: The rungs that went out; a new stuck point re-arms it.
    """

    nudge_after: int
    escalate_after: int
    stop_after: int
    used: int = 0

    def climb(self, streak: int) -> Rung | None:
        """Return the rung the streak reaches now, and count it as sent.

        Args:
            streak: The current streak.

        Returns:
            The rung, or None between rungs.
        """
        if streak >= self.stop_after and self.used >= 2:
            return "stop"
        if streak >= self.escalate_after and self.used == 1:
            self.used = 2
            return "escalate"
        if streak >= self.nudge_after and self.used == 0:
            self.used = 1
            return "nudge"
        return None

    def rearm(self) -> None:
        """Start the ladder over for a new stuck point."""
        self.used = 0

    @staticmethod
    def level(rung: Rung) -> int:
        """Return the level a nudge event carries.

        Args:
            rung: The rung sent.

        Returns:
            1 for the nudge, 2 for the escalation.
        """
        return 2 if rung == "escalate" else 1


def no_progress_ladder() -> Ladder:
    """Return the ladder over a plain run's streak of identical verify failures.

    Returns:
        The ladder at the `nudges` thresholds.
    """
    return Ladder(
        nudges.NO_PROGRESS_NUDGE_AFTER,
        nudges.NO_PROGRESS_ESCALATE_AFTER,
        nudges.NO_PROGRESS_STOP_AFTER,
    )


def no_progress(
    turn: loop_state.TurnState, state: loop_state.LoopState, ctx: advice.TurnContext
) -> advice.Nudge | advice.Stop | None:
    """Nudge, escalate, then stop on a plain run's streak of identical verify failures.

    Judged on a turn whose verify failed. A metric run is left to its plateau,
    ceiling and early-finish rules: a failing verify is expected while it
    searches for an optimisation.

    Args:
        turn: The turn whose tools ran.
        state: The run's loop state.
        ctx: The turn's facts.

    Returns:
        The rung's nudge or stop, or None.
    """
    if ctx.mode != "run" or ctx.metric or not turn.verify_just_failed:
        return None
    streak = state.verify.fail_streak
    rung = state.no_progress.climb(streak)
    if rung is None:
        return None
    if rung == "stop":
        end = loop_snapshot.End(
            "no_progress",
            f"stopped: the same verify failure persisted through {streak} consecutive"
            " runs despite two harness interventions; resume with a new approach or"
            " a bigger budget",
        )
        return advice.Stop(
            lambda: end,
            soft="no_progress",
            log=f"LOOP: no_progress stop at turn {turn.number} (streak {streak})",
        )
    return advice.Nudge(
        nudges.NO_PROGRESS_ESCALATION if rung == "escalate" else nudges.NO_PROGRESS_NUDGE,
        event=journal_context.NudgeNoProgress(
            turn=turn.number, streak=streak, level=Ladder.level(rung)
        ),
    )


@dataclasses.dataclass(slots=True)
class SettledGuard:
    """The settled nudge's counters.

    Once the run has a green verify or an editing step, idle turns count:
    at most one notice per idle streak.

    Attributes:
        tree: The last tree sha seen; execution-local, so a resumed execution
            re-measures on its first turn.
        head: The last HEAD seen; a commit the model makes under its own git control
            moves it without touching the tree.
        idle: Consecutive turns with no progress and no command; a verify or a wait holds
            the count.
        nudged: The one settled nudge went out.
        gateless_ever_edited: An editing step did not end with a green verify. Persisted.
    """

    tree: str = ""
    head: str = ""
    idle: int = 0
    nudged: bool = False
    gateless_ever_edited: bool = False

    def note_turn(self, tree: str, head: str, *, progress: bool, neutral: bool) -> None:
        """Count the turn: progress restarts the streak, a neutral turn holds it.

        Args:
            tree: The tree sha after the turn.
            head: The HEAD sha after the turn.
            progress: An edit, a commit, a memory write, a task list change, a command
                result, a tree change or a HEAD move happened.
            neutral: A verify ran, or the worker waited on work of its own still running.
        """
        self.tree = tree
        self.head = head
        if progress:
            self.restart()
        elif not neutral:
            self.idle += 1

    def restart(self) -> None:
        """Start a fresh idle streak; the nudge may go out again."""
        self.idle = 0
        self.nudged = False

    def nudge_due(self, after: int) -> bool:
        """Return whether the one settled nudge goes out now, and count it as sent.

        Args:
            after: Idle turns before the notice, zero to disable it.

        Returns:
            True once per streak when the threshold is met.
        """
        if not after or self.idle < after or self.nudged:
            return False
        self.nudged = True
        return True


def verify_settled(
    turn: loop_state.TurnState, state: loop_state.LoopState, ctx: advice.TurnContext
) -> advice.Nudge | None:
    """Nudge a plain run once per idle streak after a good state.

    A finish call this turn disarms it. A command result restarts the streak, as an edit
    does; a verify run and a wait on a command the worker started are neutral. A metric run's
    end belongs to its plateau and ceiling rules, and its read-only turns are work.

    Args:
        turn: The turn whose tools ran.
        state: The run's loop state.
        ctx: The turn's facts.

    Returns:
        The nudge, or None.
    """
    if ctx.mode != "run" or ctx.metric:
        return None
    guard = state.settled
    if not (state.verify.ever_passed or guard.gateless_ever_edited):
        return None
    tree, head = ctx.tree_sha(), ctx.head_sha()
    guard.note_turn(
        tree,
        head,
        progress=turn.committed
        or turn.edited
        or turn.wrote_memory
        or turn.dag_mutated
        or turn.ran_command
        or tree != guard.tree
        or head != guard.head,
        neutral=turn.verify_just_passed or turn.verify_just_failed or turn.waited_on_background,
    )
    if turn.finish is not None:
        return None
    # The nudge promises that a finish ends the run; while a red gate that is the model's to
    # fix would send a finish back, it stays unspent for a green later in the streak.
    refused = state.verify.last_ok is False and finish_gates.red_gate_returns(
        ctx.verify,
        ctx.verify_retries,
        state.verify,
        state.gates.verify_retries_used,
        gate_present=ctx.gate_present(),
    )
    after = ctx.settled_notice_after_turns
    if not refused and guard.nudge_due(after):
        return advice.Nudge(
            nudges.settled_notice(after),
            event=journal_context.NudgeVerifySettled(turn=turn.number, idle=guard.idle),
        )
    return None


def _now() -> float:
    """Return the monotonic clock, read through the module so a test can drive it."""
    return time.monotonic()


@dataclasses.dataclass(slots=True)
class StagnationGuard:
    """The stagnation notice's counters; a resumed run gets a fresh window.

    Attributes:
        started_monotonic: The execution's start on the monotonic clock.
        wait_at_start: The operator time the dispatcher had counted when the window opened,
            the start gate's approval included; only the time waited since is the model's.
        harness_gate_s: The seconds the harness's own gate runs took inside the window; its
            time, not the model's.
        background_wait_s: The seconds `read_background` calls took, less the operator time
            the dispatcher counted meanwhile (a child's prompt).
        nudged: The one notice went out.
    """

    started_monotonic: float = dataclasses.field(default_factory=_now)
    wait_at_start: float = 0.0
    harness_gate_s: float = 0.0
    background_wait_s: float = 0.0
    nudged: bool = False

    def elapsed_s(self) -> float:
        """Return the seconds since the window opened, every wait included."""
        return _now() - self.started_monotonic


def tool_error_ladder(
    turn: loop_state.TurnState, state: loop_state.LoopState, ctx: advice.TurnContext
) -> advice.Nudge | advice.Stop | None:
    """Nudge, escalate, then stop on a streak of matching tool error signatures.

    Judged after each failed call. A plain run's guard: a metric run's own
    machinery owns its end. A denial streak is a policy outcome, so its nudge
    says refused, not malformed.

    Args:
        turn: The turn being dispatched.
        state: The run's loop state.
        ctx: The turn's facts.

    Returns:
        The rung's nudge or stop, or None.
    """
    if ctx.mode != "run" or ctx.metric:
        return None
    streak = state.spiral.error_streak
    rung = state.spiral.climb_error()
    if rung is None:
        return None
    if rung == "stop":
        end = loop_snapshot.End(
            "tool_error_stuck",
            f"stopped after two harness notices: {streak} consecutive tool errors had the"
            " same signature.",
        )
        return advice.Stop(
            lambda: end, log=f"LOOP: tool_error stop at turn {turn.number} (streak {streak})"
        )
    if state.spiral.last_error_was_denial:
        text = nudges.TOOL_DENIED_NUDGE
    else:
        text = nudges.TOOL_ERROR_ESCALATION if rung == "escalate" else nudges.TOOL_ERROR_NUDGE
    return advice.Nudge(
        text,
        event=journal_context.NudgeToolError(
            turn=turn.number, streak=streak, level=Ladder.level(rung)
        ),
    )


def loop_guard_notice(
    turn: loop_state.TurnState, state: loop_state.LoopState, ctx: advice.TurnContext
) -> advice.Nudge | None:
    """Notice the same (tool, args) call `LOOP_GUARD_NOTICE_AFTER` times in a row.

    Re-armed after one quiet turn, so an unbroken streak hears it every
    other turn until the kill threshold ends the run.

    Args:
        turn: The turn whose tools ran.
        state: The run's loop state.
        ctx: The turn's facts.

    Returns:
        The notice, or None.
    """
    spiral = state.spiral
    if not (
        spiral.call_streak >= nudges.LOOP_GUARD_NOTICE_AFTER
        and spiral.warned_at_turn < turn.number - 1
    ):
        return None
    spiral.warned_at_turn = turn.number
    tool = (spiral.last_call_sig or "").split(":", 1)[0] or "<unknown>"
    return advice.Nudge(
        nudges.loop_guard_words(tool, spiral.call_streak, ctx.loop_guard_kill_threshold),
        event=journal_context.NudgeLoopGuard(
            turn=turn.number, tool=tool, streak=spiral.call_streak
        ),
        log=f"  loop guard: {tool} called {spiral.call_streak}x in a row",
    )


def loop_guard_kill(
    turn: loop_state.TurnState, state: loop_state.LoopState, ctx: advice.TurnContext
) -> advice.Stop | None:
    """End the run on the same (tool, args) call `loop_guard_kill_threshold` times in a row.

    A threshold of -1 leaves the notice alone. Observed last, so a turn's other
    stops outrank it.

    Args:
        turn: The turn whose tools ran.
        state: The run's loop state.
        ctx: The turn's facts.

    Returns:
        The stop, or None.
    """
    threshold = ctx.loop_guard_kill_threshold
    streak = state.spiral.call_streak
    if not (threshold > 0 and streak >= threshold):
        return None
    tool = (state.spiral.last_call_sig or "").split(":", 1)[0] or "<unknown>"
    end = loop_snapshot.End(
        "loop_guard_killed",
        f"loop-guard killed run: `{tool}` called {streak}x in a row with identical"
        f" arguments (threshold {threshold})",
        fields={"tool": tool, "streak": streak},
    )
    return advice.Stop(
        lambda: end,
        log=(
            f"LOOP: loop_guard_killed at turn {turn.number} - {tool} called {streak}x"
            f" in a row (threshold={threshold})"
        ),
    )


def stagnation(
    turn: loop_state.TurnState, state: loop_state.LoopState, ctx: advice.TurnContext
) -> advice.Nudge | None:
    """Notice once when `stagnation_notice_after_s` passed with no edit and no verify.

    Time blocked on the operator, on a child or a background command, and in the harness's own
    gate runs is not the model's; a gateless run's notice names no gate. The start gate's
    baseline is no verify of the run's own.

    Args:
        turn: The turn whose tools ran.
        state: The run's loop state.
        ctx: The turn's facts.

    Returns:
        The notice, or None.
    """
    guard = state.stagnation
    after = ctx.stagnation_notice_after_s
    if not (
        after > 0
        and ctx.mode == "run"
        and not guard.nudged
        and not state.ever_edited
        and not (state.verify.ever_passed or state.verify.ever_failed)
    ):
        return None
    not_the_models = guard.harness_gate_s + guard.background_wait_s
    elapsed = guard.elapsed_s() - not_the_models
    if elapsed >= after:
        elapsed -= ctx.operator_wait_s() - guard.wait_at_start
    if elapsed < after:
        return None
    guard.nudged = True
    minutes = max(1, int(elapsed // 60))
    text = nudges.STAGNATION_NUDGE if ctx.gate_present() else nudges.STAGNATION_NUDGE_GATELESS
    return advice.Nudge(
        notices.render(notices.Topic.STAGNATION, text.format(minutes=minutes)),
        event=journal_context.NudgeStagnation(turn=turn.number, elapsed_s=int(elapsed)),
        log=f"  stagnation: {minutes}min with no edit and no verify",
    )


@dataclasses.dataclass(slots=True)
class MemoryState:
    """The run's memory bookkeeping.

    Attributes:
        wrote: The facts this execution wrote, for the use record.
        created: The facts an edit tool made rather than changed.
        deleted: The facts this execution deleted.
        read: Reads per fact this execution.
    """

    wrote: list[str] = dataclasses.field(default_factory=list)
    created: list[str] = dataclasses.field(default_factory=list)
    deleted: list[str] = dataclasses.field(default_factory=list)
    read: dict[str, int] = dataclasses.field(default_factory=dict)

    def note_write(self, fact: str, op: str) -> None:
        """Fold one write of a fact.

        A delete ends the fact for this execution, its reads so far with it, so
        its entry goes at the execution's end as `memory remove` drops it; a create
        after that starts it afresh.

        Args:
            fact: The fact's name.
            op: `create`, `edit` or `delete`.
        """
        if op == "delete":
            for names in (self.wrote, self.created):
                if fact in names:
                    names.remove(fact)
            self.read.pop(fact, None)  # its old life's reads go with it
            if fact not in self.deleted:
                self.deleted.append(fact)
            return
        if fact not in self.wrote:
            self.wrote.append(fact)
        if op == "create" and fact not in self.created:
            self.created.append(fact)


@dataclasses.dataclass(slots=True)
class StandingGoal:
    """The standing goal's re-entry counters. Both persist.

    `[harness].standing_patience` decides how many fruitless re-entries are
    absorbed before an end is honoured (-1 never honours one on its own).

    Attributes:
        tools_mark: `ok_tool_calls` at the last absorption; -1 for never.
        fruitless: Consecutive re-entries since work last landed.
    """

    tools_mark: int = -1
    fruitless: int = 0


@dataclasses.dataclass(slots=True)
class ReachabilityGuard:
    """The run_command reachability counters.

    A validation error or a denial tells us nothing about reachability.

    Attributes:
        binary: argv[0] of the command run_command failed to start.
        streak: Its consecutive exec failures.
        warned: The notice went out.
    """

    binary: str = ""
    streak: int = 0
    warned: bool = False

    def note(self, binary: str, *, exec_failed: bool) -> bool:
        """Record one command.

        Args:
            binary: The command's argv[0].
            exec_failed: The command failed to start, as opposed to a nonzero exit.

        Returns:
            True at the second consecutive exec failure, once; the caller still
            checks the host has the binary.
        """
        if not exec_failed or not binary:
            self.binary = ""
            self.streak = 0
            return False
        if binary == self.binary:
            self.streak += 1
        else:
            self.binary = binary
            self.streak = 1
        return self.streak >= 2 and not self.warned


def unreachable_tool(
    state: loop_state.LoopState, name: str, tool_input: object, result: results.ToolResult
) -> advice.Nudge | None:
    """Note two consecutive launch failures for an executable found on the host.

    The host check includes dropped PATH entries and does not establish the cause.

    Args:
        state: The run's loop state.
        name: The tool's name.
        tool_input: The model's input to the tool.
        result: The tool's result.

    Returns:
        The notice, or None.
    """
    if name != "run_command" or not isinstance(result, results.ExecResult):
        return None
    argv = tool_input.get("argv") if json_shape.is_object(tool_input) else None
    binary = str(argv[0]) if json_shape.is_array(argv) and argv else ""
    if not state.reach.note(binary, exec_failed=result.exec_failed):
        return None
    if not host_path.executable_exists(binary):
        return None
    state.reach.warned = True
    return advice.Nudge(
        nudges.unreachable_tool_notice(binary),
        event=journal.JailToolUnreachable(binary=binary),
        log=(
            f"LOOP: {binary} is executable on the host;"
            " run_command failed to start it twice in a row"
        ),
    )


@dataclasses.dataclass(slots=True)
class FocusGuard:
    """The focus banner's and the stuck-on-task nudge's counters.

    Attributes:
        surfaced_task_id: The subtask last injected as the focus banner; a tier-2
            restart resets it.
        last_focus_id: The focus task the turn count is on.
        turns_on_task: Consecutive turns on it; only forward motion resets it.
        stuck_nudges_fired: Stuck nudges fired for it.
    """

    surfaced_task_id: str | None = None
    last_focus_id: str | None = None
    turns_on_task: int = 0
    stuck_nudges_fired: int = 0

    def clear(self) -> None:
        """Reset the count: the frontier is empty."""
        self.turns_on_task = 0
        self.last_focus_id = None

    def note(
        self, current_id: str, *, interval: int, standing: bool, progressed: bool = True
    ) -> bool:
        """Count a turn on the current task.

        A focus change only resets the count when something was concluded, so a
        worker that moves from task to task without finishing one is caught like
        one that grinds on a single task.

        Args:
            current_id: The current task's id.
            interval: Turns between notices, zero to disable them.
            standing: The task is a standing task, which never draws the nudge.
            progressed: The previous focus was concluded.

        Returns:
            True when the stuck nudge fires: at most `STUCK_NUDGE_MAX` times per task.
        """
        if current_id != self.last_focus_id:
            self.last_focus_id = current_id
            if progressed:
                self.turns_on_task = 0
                self.stuck_nudges_fired = 0
                return False
        self.turns_on_task += 1
        if (
            interval
            and self.turns_on_task % interval == 0
            and self.stuck_nudges_fired < dag_focus.STUCK_NUDGE_MAX
            and not standing
        ):
            self.stuck_nudges_fired += 1
            return True
        return False


def stuck_on_task(
    state: loop_state.LoopState,
    current_id: str,
    node: models.TaskNode,
    nodes: dict[str, models.TaskNode],
    interval: int,
) -> advice.Nudge | None:
    """Offer to split, pass or skip a task the worker has ground on too long.

    Judged each turn the focus phase names a current task. A task marked done or
    decomposed resets the count; compaction and a claim of another open task do
    not. A standing task is exempt: it never concludes.

    Args:
        state: The run's loop state.
        current_id: The current task's id.
        node: The current task.
        nodes: The task graph's nodes by id.
        interval: Turns between notices, zero to disable them.

    Returns:
        The nudge, or None.
    """
    focus = state.focus
    # A previous focus still ready means the worker claimed another task instead of
    # concluding this one.
    previous = nodes.get(focus.last_focus_id or "")
    progressed = previous is None or not order.is_focusable_subtask(nodes, previous)
    if not focus.note(current_id, interval=interval, standing=node.standing, progressed=progressed):
        return None
    return advice.Nudge(
        dag_focus.stuck_on_task_nudge(current_id, node, focus.turns_on_task),
        event=journal_context.NudgeTaskStuck(
            task_id=current_id, turns=focus.turns_on_task, nudges_used=focus.stuck_nudges_fired
        ),
        log=(
            f"LOOP: stuck-on-task nudge #{focus.stuck_nudges_fired} for {current_id}"
            f" after {focus.turns_on_task} turns"
        ),
    )


@dataclasses.dataclass(slots=True)
class BudgetNudges:
    """Which one-shot budget directives went out.

    Attributes:
        plan_finish: The planner's finish directive.
    """

    plan_finish: bool = False


def plan_budget_nudge(state: loop_state.LoopState, ctx: advice.TurnContext) -> advice.Nudge | None:
    """Direct the planner once to finish on a low budget or too many turns.

    A planner takes many cheap cached turns, so the `PLAN_NUDGE_AFTER_TURNS`
    turn count is the lever that reaches the reads-forever case.

    Args:
        state: The run's loop state.
        ctx: The turn's facts.

    Returns:
        The directive, or None.
    """
    if ctx.mode != "plan" or state.budget_nudges.plan_finish:
        return None
    remaining = ctx.budget_remaining()
    low_budget = remaining is not None and remaining <= nudges.PLAN_BUDGET_NUDGE_BELOW
    completed_turns = ctx.turn - ctx.execution_start
    too_many_turns = completed_turns + 1 >= nudges.PLAN_NUDGE_AFTER_TURNS
    if not (low_budget or too_many_turns):
        return None
    state.budget_nudges.plan_finish = True
    return advice.Nudge(
        nudges.plan_finish_words(completed_turns, remaining),
        event=journal_context.NudgePlanFinish(turn=ctx.turn, budget_remaining=remaining),
        log=(
            f"LOOP: plan finish-nudge at turn {ctx.turn}"
            f" (turns={too_many_turns}, low_budget={low_budget})"
        ),
    )


# The order is the order the notices reach the model and the precedence among the
# stops; a stop the tool-error ladder raised during dispatch outranks them all.
AFTER_TOOLS: tuple[advice.Advisor, ...] = (
    loop_guard_notice,
    stagnation,
    metric_rules.metric_plateau,
    verify_settled,
    no_progress,
    loop_guard_kill,
)

# The advisors that speak before the provider call, in order.
BEFORE_CALL: tuple[advice.BeforeCallAdvisor, ...] = (plan_budget_nudge,)
