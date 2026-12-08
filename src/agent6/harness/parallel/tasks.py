"""Resolve the graph task a child dispatch or follow-up can take; mark it when no model will."""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING

import pydantic

from agent6 import errors, kinds
from agent6.graph import curator as graph_curator
from agent6.graph import models, order
from agent6.sessions import child_dispatch
from agent6.sessions import layout as sessions_layout
from agent6.tools import tool_errors
from agent6.vcs.git import read as git_read
from agent6.viewmodel.session import log as session_log

if TYPE_CHECKING:
    from agent6.harness.parallel import dispatch as parallel_dispatch

# The merges that keep the first-ranked attempt's work, and the verify results that pass it.
_KEPT = frozenset({"merged", "no_changes", "retained"})
_PASSING = frozenset({"passed", "not_applicable"})


def listed(dispatcher: parallel_dispatch.ParallelDispatcher, task_id: str) -> models.TaskNode:
    """Return a ready listed task with no outstanding child work.

    Args:
        dispatcher: The run that owns the graph and its open dispatches.
        task_id: The listed task to claim.

    Returns:
        The node that can take the result.

    Raises:
        ToolError: The task is absent, held, or not ready.
    """
    nodes = dispatcher.curator.nodes() if dispatcher.curator else {}
    node = nodes.get(task_id)
    if node is None:
        raise tool_errors.ToolError(f"no listed task {task_id}")
    if node.held_by:
        raise tool_errors.ToolError(f"task {task_id} is held by {', '.join(node.held_by)}")
    for task in dispatcher.open.values():
        if task.record.parent_node == task_id and task.record.node_id is None:
            raise tool_errors.ToolError(f"task {task_id} has a pending text dispatch")
    if node.parent_id is None or node.status not in order.OPEN_STATUSES:
        raise tool_errors.ToolError(f"task {task_id} is not an open subtask")
    if (
        node.standing
        or order.unresolved_children(nodes, node)
        or not order.dependencies_done(nodes, node)
    ):
        raise tool_errors.ToolError(f"task {task_id} is not a ready ordinary subtask")
    return node


def followup(
    dispatcher: parallel_dispatch.ParallelDispatcher,
    record: child_dispatch.DispatchRecord,
    child: child_dispatch.ChildRecord,
) -> child_dispatch.ChildRecord:
    """Detach only the child whose follow-up does not belong to the task.

    Args:
        dispatcher: The parent run.
        record: The child's completed dispatch, before its next operation.
        child: The attempt to continue or merge.

    Returns:
        The child with its task attachment.

    Raises:
        ToolError: The unfinished task cannot take this child.
    """
    if not child.detached and record.node_id and dispatcher.curator:
        status = dispatcher.curator.get(record.node_id).status
        if status in order.DONE_STATUSES:
            return child.model_copy(update={"detached": True})
        listed(dispatcher, record.node_id)
    return child


def mark(dispatcher: parallel_dispatch.ParallelDispatcher, group: str) -> None:
    """Mark a completed dispatch's task, for a run with no model to mark it.

    The task passes when its first-ranked attempt, or its only one, finished, kept its work,
    and its verify result is `passed` or `not_applicable`; otherwise it fails. A retained ref
    passes only when it holds the tree the attempt's gate passed. The note and the run's log
    say agent6 marked it.

    Args:
        dispatcher: The run that dispatched the task.
        group: The dispatch's group id.
    """
    curator, session_dir = dispatcher.curator, dispatcher.session_dir
    if curator is None or session_dir is None:
        return
    record = child_dispatch.read_record(child_dispatch.record_path(session_dir, group))
    task_id = record.node_id
    if not task_id or record.state != "complete" or any(c.detached for c in record.children):
        return
    if record.ranking is not None:
        winner = record.ranking.winner
        first = next((c for c in record.children if c.session_id == winner), None)
    else:
        first = record.children[0] if len(record.children) == 1 else None
    status: models.NodeStatus = "failed"
    why = "no attempt ranked first"
    if first is not None:
        end = first.end
        finished = end is not None and end.status == "finished"
        merge = first.merge.status if first.merge is not None else "failed"
        ref = end.ref if end is not None else ""
        word, certified = _verification(session_dir.parent, first.session_id)
        done = "changed nothing" if merge == "no_changes" else merge
        if not finished:
            done = end.words if end is not None else "recorded no end"
        gate = "no gate ran" if word == "not_applicable" else f"verify {word or 'unknown'}"
        why = f"{first.session_id} {done}, {gate}"
        checked = merge == "retained" and word == "passed"
        if finished and checked and not _holds(dispatcher, ref, certified):
            why += f"; {ref} does not hold the verified work"
        elif finished and merge in _KEPT and word in _PASSING:
            status = "passed"
    note = f"marked {status} by agent6, as no parent model reviewed it: {why}"
    try:
        if curator.get(task_id).status not in order.OPEN_STATUSES:
            return
        curator.update_status(models.UpdateStatusIntent(id=task_id, new_status=status, note=note))
    except (graph_curator.CuratorError, OSError, pydantic.ValidationError) as exc:
        dispatcher.log(f"PARALLEL: could not mark task {task_id}: {exc}")
        return
    dispatcher.log(f"PARALLEL: task {task_id} {note}")
    dispatcher.emit_graph_snapshot()


def _verification(bucket: pathlib.Path, session_id: str) -> tuple[kinds.Verification | None, str]:
    """Return a child's verify result and the tree its final gate passed, as its journal says.

    Args:
        bucket: The directory holding the child's session.
        session_id: The child.

    Returns:
        The verify result, None when the journal records none, and the tree, "" when none.
    """
    if not sessions_layout.is_safe_session_id(session_id):
        return None, ""
    scan = session_log.scan_session_log(bucket / session_id / sessions_layout.LOGS_NAME)
    final = (v for v in scan.verifications if v.verify_id == scan.final_verify_id)
    return scan.verification, next((v.tree_after or "" for v in final if v.stable_tree), "")


def _holds(dispatcher: parallel_dispatch.ParallelDispatcher, ref: str, tree: str) -> bool:
    """Return whether the ref's tree is this tree; False when git cannot read the ref."""
    try:
        return bool(tree) and git_read.tree_sha(dispatcher.chain.root, ref) == tree
    except errors.GitError:
        return False
