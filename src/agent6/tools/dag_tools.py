# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""DAG handlers: add_task, update_task and list_tasks.

Each raises ToolError when no curator was wired, so a standalone dispatcher works.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from agent6.graph import curator as graph_curator
from agent6.graph import models, order
from agent6.tools import results, schema, tool_errors

if TYPE_CHECKING:
    from agent6.tools import dispatch


def add_task(ctx: dispatch.ToolContext, raw: dict[str, Any]) -> results.AddTaskResult:
    """Add a subtask under the given parent, or under the run's root.

    Args:
        ctx: The run's task graph.
        raw: The tool call's arguments.

    Returns:
        The new node's id, parent, title and status.

    Raises:
        ToolError: No curator is wired.
    """
    curator = ctx.curator
    if curator is None:
        raise tool_errors.ToolError("DAG curator not available in this run")
    args = schema.DagAddTaskInput.model_validate(raw)
    parent_id = args.parent_id or ctx.run_root_node_id
    draft = models.TaskNodeDraft(
        title=args.title,
        rationale=args.rationale,
        acceptance=args.acceptance,
        relevant_paths=args.relevant_paths,
        depends_on=args.depends_on,
        created_by="worker",
    )
    intent = models.AddSubtaskIntent(parent_id=parent_id, draft=draft, after=args.after)
    node = curator.add_subtask(intent)
    return results.AddTaskResult(
        id=node.id,
        parent_id=node.parent_id,
        title=node.title,
        status=node.status,
    )


def update_task(ctx: dispatch.ToolContext, raw: dict[str, Any]) -> results.UpdateTaskResult:
    """Change a task's status, add dependencies, or both.

    Args:
        ctx: The run's task graph.
        raw: The tool call's arguments.

    Returns:
        The node after the change, with a claim note when it was marked in progress.

    Raises:
        ToolError: No curator is wired, a note comes without a status, the call closes the
            root, retires operator work or changes nothing.
    """
    curator = ctx.curator
    if curator is None:
        raise tool_errors.ToolError("DAG curator not available in this run")
    args = schema.DagUpdateTaskInput.model_validate(raw)
    node = None
    if args.note and args.status is None:
        # The graph records a note on a status change only.
        raise tool_errors.ToolError("a note rides along with a status; pass status too")
    if args.status is not None:
        if args.id == ctx.run_root_node_id and args.status in order.DONE_STATUSES:
            raise tool_errors.ToolError(
                f"update_task cannot mark the root task {args.id} {args.status}."
                " The harness passes the root task at an accepted finish."
            )
        if args.status in ("skipped", "obsolete"):
            current = curator.get(args.id)
            if models.queued_by_operator(current):
                # The curator stays permissive: `/retire` is the operator's own route through it.
                raise tool_errors.ToolError(
                    f"update_task: {args.id} was queued by the operator, so it is not"
                    " yours to retire; pass it when it is done, or leave it open"
                )
            if current.standing:
                # The model retiring the standing goal would turn the fallback into an early finish.
                raise tool_errors.ToolError(
                    f"update_task: {args.id} is the operator's standing goal;"
                    " it stays until the operator retires it. Work it when"
                    " nothing else is ready, or finish_session on a hard limit."
                )
        intent = models.UpdateStatusIntent.model_validate(
            {
                "id": args.id,
                "new_status": args.status,
                "note": args.note,
            }
        )
        node = curator.update_status(intent)
    # The curator rejects unknown ids and cycles; dispatch() surfaces that as a ToolError.
    for dep in args.depends_on:
        node = curator.add_dependency(models.AddDependencyIntent(id=args.id, depends_on=dep))
    if node is None:
        raise tool_errors.ToolError("update_task: pass status and/or depends_on")
    return results.UpdateTaskResult(
        id=node.id,
        status=node.status,
        title=node.title,
        depends_on=tuple(node.depends_on),
        note=_claim_note(curator, node) if args.status == "in_progress" else "",
    )


def _claim_note(curator: graph_curator.GraphCurator, node: models.TaskNode) -> str:
    """Return what marking a task in_progress did to the focus.

    Args:
        curator: The graph curator.
        node: The task just marked in_progress.

    Returns:
        The note for the model: the harness works the task next, or the task is not workable yet.
    """
    if order.is_focusable_subtask(curator.nodes(), node):
        return "claimed: this is the task the harness works next"
    return (
        "not workable yet (a dependency, an open child, or a standing task), so the"
        " harness works its own next pick instead"
    )


def list_tasks(ctx: dispatch.ToolContext, raw: dict[str, Any]) -> results.ListTasksResult:
    """List the graph's tasks in tree order, optionally filtered by status.

    Args:
        ctx: The run's task graph.
        raw: The tool call's arguments.

    Returns:
        The tasks as the model reads them, and their count.

    Raises:
        ToolError: No curator is wired.
    """
    curator = ctx.curator
    if curator is None:
        raise tool_errors.ToolError("DAG curator not available in this run")
    args = schema.DagListTasksInput.model_validate(raw)
    out: list[dict[str, Any]] = []
    # Tree order is what the frontier executes; map order differs live and after a resume.
    nodes = curator.nodes()
    for node_id in order.tree_order(nodes):
        node = nodes[node_id]
        if args.status and node.status != args.status:
            continue
        why = node.rationale if node.rationale != node.title else ""
        out.append(
            {
                "id": node_id,
                "parent_id": node.parent_id,
                "title": node.title,
                **({"rationale": why} if why else {}),
                "status": node.status,
                "acceptance": node.acceptance,
                "relevant_paths": list(node.relevant_paths),
                "depends_on": list(node.depends_on),
                # A standing task never passes and never gates a finish.
                "standing": node.standing,
                **({"held_by": list(node.held_by)} if node.held_by else {}),
                **({"queued": list(node.queued)} if node.queued else {}),
                **({"notes": node.notes} if node.notes else {}),
                **({"awaiting_mark": True} if node.awaiting_mark else {}),
            }
        )
    return results.ListTasksResult(tasks=tuple(out), count=len(out))
