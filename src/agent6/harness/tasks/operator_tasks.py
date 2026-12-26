# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Write the tasks the operator gives a run to its task graph.

The root task a fresh run starts on, the standing goal (`run --standing`, `/standing`) and
what `/task` and `/retire` queue. The next model call sees the count (`operator-queued tasks=N`)
on the `queue` line even while the opening job runs.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import pydantic

from agent6 import task_text
from agent6.graph import curator as graph_curator
from agent6.graph import models, order
from agent6.harness import advice
from agent6.prompts import notices
from agent6.sessions import ipc_requests, journal_operator


@dataclasses.dataclass(frozen=True, slots=True)
class FinishTasks:
    """The work left at a finish.

    Attributes:
        opening: The opening job, if still open.
        blocking: The subtasks that count against finish patience.
        waiting: The operator's tasks waiting on the opening job, in queue order.
    """

    opening: models.TaskNode | None
    blocking: list[advice.OpenTask]
    waiting: list[models.TaskNode]


@dataclasses.dataclass(frozen=True, slots=True)
class OperatorTasks:
    """The operator's writes to the run's task graph.

    Attributes:
        curator: The graph, or None for a run without one.
        log: The run's text logger.
        emit: The run's event sink.
        emit_graph_snapshot: Publishes the graph after a write.
    """

    curator: graph_curator.GraphCurator | None
    log: Callable[[str], None]
    emit: Callable[..., None]
    emit_graph_snapshot: Callable[[], None]

    def apply_request(
        self, root_task_id: str | None, request: ipc_requests.OperatorRequest
    ) -> bool:
        """Return whether the request changed the graph, journaling a refusal."""
        if self.curator is None or root_task_id is None:
            # The graph's first write failed, or the run keeps none.
            self.emit(
                journal_operator.DirectiveRefused(
                    kind=request.kind,
                    text=task_text.clip_title(request.text),
                    error="this session has no task graph",
                )
            )
            return False
        try:
            if request.kind == "task":
                self.queue(root_task_id, request.text)
            elif request.kind == "standing":
                self.set_standing(root_task_id, request.text)
            else:
                assert request.kind == "retire"
                self.retire(request.text)
        except (graph_curator.CuratorError, OSError, pydantic.ValidationError) as exc:
            self.log(f"LOOP: {request.kind} request refused: {exc}")
            self.emit(
                journal_operator.DirectiveRefused(
                    kind=request.kind, text=task_text.clip_title(request.text), error=str(exc)
                )
            )
            return False
        return True

    def seed_root(self, user_task: str) -> str | None:
        """Seed the run's root task, the user's task itself.

        The model's `add_task` calls with `parent_id=None` attach under it.

        Args:
            user_task: The task as the operator gave it.

        Returns:
            The root's id, or None without a curator or when the graph refused the write.
        """
        if self.curator is None:
            return None
        # TaskNodeDraft.title has min_length=1: "(run)" when the task is blank.
        title = task_text.clip_title(task_text.task_headline(user_task)) or "(run)"
        try:
            draft = models.TaskNodeDraft(title=title, created_by="user")
            node = self.curator.add_subtask(models.AddSubtaskIntent(parent_id=None, draft=draft))
            return node.id
        except (graph_curator.CuratorError, OSError, pydantic.ValidationError) as exc:
            self.log(f"LOOP: failed to seed root task: {exc}")
            return None

    def seed_standing(self, root_id: str, goal: str) -> None:
        """Seed the operator's `run --standing` goal, as `/standing` sets one.

        Only a fresh run seeds one; `/standing` changes the goal of a run already going.

        Args:
            root_id: The run's root task.
            goal: The goal's text; blank seeds nothing.
        """
        goal = goal.strip()
        if not goal or self.curator is None:
            return
        try:
            self.set_standing(root_id, goal)
        except (graph_curator.CuratorError, OSError, pydantic.ValidationError) as exc:
            self.log(f"LOOP: standing goal not seeded: {exc}")

    def queue(self, root_id: str, text: str) -> None:
        """Queue a task as the root's last ordinary child, reached once the open work drains.

        The title is the operator's first line; the whole text is the rationale.

        Args:
            root_id: The run's root task.
            text: The task as the operator typed it.
        """
        title = task_text.clip_title(task_text.task_headline(text) or text.strip())
        node = self._graph.add_subtask(
            models.AddSubtaskIntent(
                parent_id=root_id,
                draft=models.TaskNodeDraft(
                    title=title,
                    rationale=text if text.strip() != title else "",
                    depends_on=(root_id,),
                    created_by="user",
                ),
            )
        )
        self.log(f"LOOP: operator queued task {node.id}: {title}")
        self.emit(journal_operator.TaskQueued(task_id=node.id, title=title))

    def retire(self, task_id: str) -> None:
        """Retire a task the operator no longer wants: obsolete, not skipped.

        The route is the curator itself, so a task the operator queued is retirable here even
        though `update_task` refuses it to the model.

        Args:
            task_id: The task to retire.
        """
        node = self._graph.update_status(
            models.UpdateStatusIntent(
                id=task_id, new_status="obsolete", note="retired by the operator"
            )
        )
        self.log(f"LOOP: operator retired task {node.id}")
        self.emit(journal_operator.TaskRetired(task_id=node.id, title=node.title))

    def set_standing(self, root_id: str, goal: str) -> None:
        """Set the standing goal, retiring the one it replaces.

        Retired, not made ordinary: a goal reads as an activity ("keep hunting for defects"),
        and an ordinary task of that shape is worked once and marked passed.

        Args:
            root_id: The run's root task.
            goal: The goal's text.
        """
        curator = self._graph
        for node in curator.nodes().values():
            if node.standing and node.status in order.OPEN_STATUSES:
                curator.update_status(
                    models.UpdateStatusIntent(
                        id=node.id, new_status="obsolete", note="replaced by the operator"
                    )
                )
                self.log(f"LOOP: standing goal {node.id} retired for a new one")
        node = curator.add_subtask(
            models.AddSubtaskIntent(
                parent_id=root_id,
                draft=models.TaskNodeDraft(
                    title=goal, standing=True, depends_on=(root_id,), created_by="steering"
                ),
            )
        )
        self.log(f"LOOP: standing goal set: {node.id}")
        self.emit(journal_operator.StandingSet(task_id=node.id, title=goal))

    def at_finish(self, root_id: str | None) -> FinishTasks:
        """Separate tasks that hold a finish from those the finish would release.

        Args:
            root_id: The run's root, if any.

        Returns:
            The two sets of tasks and the opening job they concern.
        """
        nodes = self.curator.nodes() if self.curator is not None else {}
        root = nodes.get(root_id) if root_id else None
        if root is None or root.status not in order.OPEN_STATUSES:
            return FinishTasks(None, advice.finish_tasks(nodes), [])
        waiting: list[models.TaskNode] = []
        for child_id in root.children:
            child = nodes.get(child_id)
            if (
                child is not None
                and child.status in order.OPEN_STATUSES
                and root.id in child.depends_on
                and (child.standing or models.queued_by_operator(child))
            ):
                waiting.append(child)
                del nodes[child_id]
        return FinishTasks(root, advice.finish_tasks(nodes), waiting)

    def handover(self, root_id: str | None, summary: str, *, parking: bool) -> str | None:
        """Pass the opening job before continuing the run.

        Args:
            root_id: The run's root, if any.
            summary: The accepted finish's summary.
            parking: An interactive run can receive more work while parked.

        Returns:
            A notice when the opening job released queued work, otherwise None.
        """
        tasks = self.at_finish(root_id)
        if tasks.opening is None or tasks.blocking or not (tasks.waiting or parking):
            return None
        try:
            self._graph.update_status(
                models.UpdateStatusIntent(id=tasks.opening.id, new_status="passed", note=summary)
            )
        except (graph_curator.CuratorError, OSError, pydantic.ValidationError) as exc:
            self.log(f"LOOP: handover from {root_id} failed: {exc}")
            return None
        self.emit_graph_snapshot()
        if not tasks.waiting:
            return None
        count = len(tasks.waiting)
        noun, verb = ("task", "is") if count == 1 else ("tasks", "are")
        listing = "\n".join(
            f"- {n.id}: {task_text.clip_title(' '.join(n.title.splitlines()), 120)}"
            for n in tasks.waiting
        )
        return notices.render(
            notices.Topic.TASK,
            f"{root_id} passed. {count} {noun} queued by the operator {verb} pending:\n{listing}",
        )

    @property
    def _graph(self) -> graph_curator.GraphCurator:
        """The curator, for a write that needs one.

        Raises:
            CuratorError: The run has no task graph.
        """
        if self.curator is None:
            raise graph_curator.CuratorError("this run has no task graph")
        return self.curator
