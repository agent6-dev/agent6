# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Re-enter the run's standing goal when its ordinary work runs out.

A standing goal is the never-passing task set by `run --standing` or `/standing`
(`OperatorTasks.set_standing`). `Standing` decides whether a soft end (a finish_session,
a soft stop, a quiet turn) converts into re-entry and applies that to a turn's stops.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING

from agent6 import task_text
from agent6.graph import curator as graph_curator
from agent6.graph import order
from agent6.harness import nudges
from agent6.sessions import journal_operator

if TYPE_CHECKING:
    from agent6.harness import loop_conversation, loop_state


@dataclasses.dataclass(frozen=True, slots=True)
class Standing:
    """Read the run's standing goal from the graph and convert soft ends into re-entry.

    Attributes:
        curator: The task graph, or None when the run has none.
        patience: `[harness].standing_patience`, the fruitless re-entries allowed; -1 is unbounded.
        budget_remaining: The fraction of the budget left, or None without a tracker.
        log: The run's text logger.
        emit: The run's event emitter.
    """

    curator: graph_curator.GraphCurator | None
    patience: int
    budget_remaining: Callable[[], float | None]
    log: Callable[[str], None]
    emit: Callable[..., None]

    def task(self, *, opening: str | None = None) -> tuple[str, str] | None:
        """Return the standing task eligible for re-entry, if any."""
        if self.curator is None:
            return None
        nodes = self.curator.nodes()
        for nid, node in nodes.items():
            if not node.standing:
                continue
            # The opening job gates focus, not re-entry. A soft stop cannot pass the root.
            candidate = node
            if opening and node.parent_id == opening and opening in node.depends_on:
                deps = tuple(dep for dep in node.depends_on if dep != opening)
                candidate = node.model_copy(update={"depends_on": deps})
            if order.ready_subtask(nodes, candidate):
                return nid, task_text.clip_title(node.title, 120)
        return None

    def absorb(self, state: loop_state.LoopState, *, reason: str, turn: int) -> str | None:
        """Convert a soft end into re-entry of the standing task.

        The notice counts consecutive re-entries without a completed tool call.
        Finish calls and tool errors do not reset the count. Past `patience` the soft end stands.
        The default (-1) allows any number of fruitless re-entries.

        Args:
            state: The execution's state.
            reason: The soft end being converted.
            turn: The turn the conversion happens at.

        Returns:
            The nudge that re-enters the task, or None when the run ends: no ready standing
            task, a spent budget, or the patience used up.
        """
        finish = reason in ("finish_session", "silent_finish")
        st = self.task(opening=None if finish else state.root_task_id)
        if st is None:
            return None
        remaining = self.budget_remaining()
        if remaining is not None and remaining <= 0.0:
            return None
        nid, title = st
        if state.ok_tool_calls == state.standing.tools_mark:
            state.standing.fruitless += 1
            if 0 <= self.patience < state.standing.fruitless:
                self.log(
                    f"  standing: {state.standing.fruitless} fruitless re-entries >"
                    f" standing_patience {self.patience}; honouring {reason}"
                )
                return None
            nudge = nudges.standing_fruitless_nudge(reason, nid, title, state.standing.fruitless)
        else:
            state.standing.fruitless = 0
            nudge = nudges.standing_resume_nudge(reason, nid, title)
        state.standing.tools_mark = state.ok_tool_calls
        self.log(f"  standing re-entry ({reason}) -> {nid} at turn {turn}")
        self.emit(journal_operator.StandingResumed(reason=reason, task_id=nid, turn=turn))
        return nudge

    def absorb_soft_stop(
        self,
        state: loop_state.LoopState,
        turn: loop_state.TurnState,
        conversation: loop_conversation.Conversation,
    ) -> None:
        """Clear a turn's soft stop and put the re-entry nudge in the conversation.

        A hard stop in the same turn (a fault, the loop guard, a bound) ends the run regardless.

        Args:
            state: The execution's state.
            turn: The turn whose stops are judged.
            conversation: The conversation the nudge joins.
        """
        soft = next((stop.soft for stop in turn.stops if stop.soft), None)
        if soft is None or any(not stop.soft for stop in turn.stops):
            return
        nudge = self.absorb(state, reason=soft, turn=turn.number)
        if nudge is None:
            return
        turn.stops = [stop for stop in turn.stops if not stop.soft]
        state.settled.restart()
        state.verify.fail_streak = 0
        state.no_progress.rearm()
        state.metric.rearm()
        conversation.notice(nudge)
