# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What an advisor or a finish gate answers with, and the turn facts it reads.

A `Nudge` is a notice for the model, a `Stop` an end of the run, a `Refusal` a
finish handed back; `TurnContext` is the frozen set of run facts and guard
knobs. The advisors live in `guards` and `metric_rules`, the gates in
`finish_gates`; the loop applies their answers.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from agent6 import kinds, task_text
from agent6.graph import models, order
from agent6.harness import loop_snapshot
from agent6.sessions import journal

if TYPE_CHECKING:
    from agent6 import directive
    from agent6.harness import loop_state


@dataclasses.dataclass(frozen=True, slots=True)
class Nudge:
    """What an advisor says to the model this turn, and how the harness records it.

    Attributes:
        text: The notice the model reads.
        event: The record written with it; None records none.
        log: The log line; "" writes none.
    """

    text: str
    event: journal.Event | None = None
    log: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class Stop:
    """An advisor's decision to end the run.

    The loop honours it once the turn's results and snapshot are on disk
    (`loop_finish.turn_stop_checks`); the event is emitted when the stop is decided.

    Attributes:
        end: Composes what `finish` records, called at the stop so it reads the run
            as the end gates left it.
        soft: The reason a standing task's re-entry nudge carries when it absorbs the
            stop; "" is a hard stop nothing converts.
        declared: The ending the end gates judge as soon as the stop is decided; "" is
            a fault no gate judges.
        event: The record written when the stop is decided; None records none.
        log: The log line written at the stop; "" writes none.
    """

    end: Callable[[], loop_snapshot.End]
    soft: str = ""
    declared: str = ""
    event: journal.Event | None = None
    log: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class TurnContext:
    """The run facts an advisor reads, built once per turn.

    A fact that can move within the turn (a harness verify can deny or un-adopt
    the gate, an edit moves the tree) is a zero-argument callable read where it
    is needed.
    """

    mode: kinds.LoopMode
    turn: int
    # The execution's first turn: a turn allowance counts from it.
    execution_start: int
    # `[harness]`'s guard knobs.
    went_quiet_max_nudges: int
    loop_guard_kill_threshold: int
    # The driving role's harness keys.
    stagnation_notice_after_s: float
    task_finish_retries: int
    settled_notice_after_turns: int
    # That role's `verify` and `[harness.verify].retries`, read by the red-gate return rule.
    verify: kinds.VerifyWhen
    verify_retries: int
    # A machine agent state's finish contract: the problems with a payload; None gates nothing.
    finish_validator: Callable[[dict[str, Any] | None], list[str]] | None
    # The active metric, or None when this execution does not measure.
    metric: directive.MetricSpec | None
    gate_present: Callable[[], bool]
    tree_sha: Callable[[], str]
    tree_green: Callable[[], bool | None]
    budget_remaining: Callable[[], float | None]
    operator_wait_s: Callable[[], float]
    open_subtasks: Callable[[], list[OpenTask]]
    # The before-finish panel over the turn's declared end: True when it rejected the end.
    end_rejected: Callable[[loop_state.TurnState, str], bool]
    # The standing goal's re-entry nudge for a soft end, or None when the run may end.
    standing_absorb: Callable[[str, int], str | None]
    # HEAD of the checkout: under model git control the model's own commits move it.
    head_sha: Callable[[], str] = lambda: ""
    # Each child whose task is pending, with its current state.
    unmerged_children: Callable[[], Sequence[tuple[str, str]]] = lambda: ()


# An advisor: one heuristic over the turn, answering with a nudge, a stop or nothing.
Advisor = Callable[
    ["loop_state.TurnState", "loop_state.LoopState", TurnContext], Nudge | Stop | None
]
# A before-call advisor's nudge goes to the conversation ahead of the provider call.
BeforeCallAdvisor = Callable[["loop_state.LoopState", TurnContext], Nudge | None]


@dataclasses.dataclass(frozen=True, slots=True)
class Refusal(Nudge):
    """A finish gate's answer: the loop revokes the end and the model gets the text.

    An empty `text` means the findings reach the model another way.
    """


# A finish gate: one rule a finish must satisfy; a Refusal hands the finish back.
Gate = Callable[["loop_state.TurnState", "loop_state.LoopState", TurnContext], Refusal | None]


@dataclasses.dataclass(frozen=True, slots=True)
class OpenTask:
    """A finish blocker keeps its owner separate from the model-written title."""

    id: str
    title: str
    queued: bool


def finish_tasks(nodes: Mapping[str, models.TaskNode]) -> list[OpenTask]:
    """Return open subtasks with their ownership intact.

    The finish itself closes the root. A standing task gates the finish through its own
    re-entry, never through the capped nudge. A task the operator queued says so
    in its title, since the receipt and the deferral are read as prose.

    Args:
        nodes: The task graph's nodes by id.

    Returns:
        The open subtasks in graph order, titles cut at a word to 120 characters.
    """
    out: list[OpenTask] = []
    for nid, node in nodes.items():
        if node.parent_id is None or node.status not in order.OPEN_STATUSES or node.standing:
            continue
        note = models.owner_note(
            created_by=node.created_by, parent_id=node.parent_id, standing=False
        )
        title = task_text.clip_title(node.title, 120)
        out.append(
            OpenTask(nid, title + (f" ({note})" if note else ""), models.queued_by_operator(node))
        )
    return out


def open_subtasks(nodes: Mapping[str, models.TaskNode]) -> list[tuple[str, str]]:
    """Return all open subtask labels for receipts and compaction, regardless of retries."""
    return [(task.id, task.title) for task in finish_tasks(nodes)]


def with_open_tasks(summary: str, open_tasks: Sequence[tuple[str, str]]) -> str:
    """Return the summary with the open subtasks named, so the receipt says what was left.

    Args:
        summary: The end's summary.
        open_tasks: The (id, title) pairs `open_subtasks` returned.

    Returns:
        The summary, with a count and the titles appended when any task is open.
    """
    if not open_tasks:
        return summary
    titles = ", ".join(title for _tid, title in open_tasks)
    count = len(open_tasks)
    noun = "task" if count == 1 else "tasks"
    return f"{summary} ({count} open {noun}: {titles})"


_OPEN_TASKS_NOTE = re.compile(r"\(\d+ open task(?:s|\(s\))?: .*\)\Z", re.DOTALL)


def open_tasks_note(summary: str) -> str:
    """Return the note `with_open_tasks` ended a summary with; "" when it added none."""
    found = _OPEN_TASKS_NOTE.search(summary)
    return found.group(0) if found else ""
