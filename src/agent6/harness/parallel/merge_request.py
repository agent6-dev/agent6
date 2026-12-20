"""Queue and complete explicit merges of a parent's stopped or continued children."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agent6 import child_records, errors
from agent6.harness.parallel import merge as parallel_merge
from agent6.harness.parallel import tasks as child_tasks
from agent6.sessions import child_dispatch, journal_operator
from agent6.tools import tool_errors

if TYPE_CHECKING:
    from agent6.harness import loop_conversation
    from agent6.harness.parallel import dispatch as parallel_dispatch


def pending(child: child_dispatch.ChildRecord) -> bool:
    """Return whether a requested merge still needs its result delivered."""
    return child.merge_request is not None and not child.merge_request.delivered


def available(child: child_dispatch.ChildRecord, *, model_git: bool) -> bool:
    """Return whether this child's retained work is stopped work or a continuation's."""
    retained = child.merge is not None and child.merge.status == "retained"
    return retained and (
        child.stopped_unmerged or (not model_git and child.continuation is not None)
    )


def request(dispatcher: parallel_dispatch.ParallelDispatcher, child_id: str) -> str:
    """Record a child's requested merge before answering its parent.

    Args:
        dispatcher: The parent that owns the child.
        child_id: The child's session id, never a model-supplied git ref.

    Returns:
        The notice saying when the merge runs.

    Raises:
        ToolError: The child is unavailable, another attempt merged, or git is model-owned.
    """
    if not dispatcher.chain.ref or dispatcher.session_dir is None:
        raise tool_errors.ToolError("merge_child requires a parent whose git.control is agent6")
    for record in child_dispatch.read_records(dispatcher.session_dir):
        for child in record.children if record.source != "panel" else ():
            if child.session_id != child_id:
                continue
            if record.state != "complete" or not available(child, model_git=False):
                raise tool_errors.ToolError(
                    f"child {child_id} has no returned work awaiting a merge"
                )
            if child.continuation is None and any(
                c.end is not None
                and c.end.status == "finished"
                and c.merge is not None
                and c.merge.status in ("merged", "no_changes")
                and not record.outranked(c.session_id)
                for c in record.children
            ):
                raise tool_errors.ToolError(
                    "another attempt returned the result for this dispatch; nothing merged"
                )
            if any(c.session_id != child_id and pending(c) for c in record.children):
                raise tool_errors.ToolError("another attempt already has a merge requested")
            if not dispatcher.chain.per_turn:
                try:
                    uncommitted = dispatcher.chain.is_dirty()
                except (errors.GitError, OSError) as exc:
                    why = exc.safe_message if isinstance(exc, errors.GitError) else str(exc)
                    raise tool_errors.ToolError(
                        f"git could not read the working tree: {why}"
                    ) from exc
                if uncommitted:
                    raise tool_errors.ToolError("commit the working tree before requesting a merge")
            if not pending(child):
                target = child_tasks.followup(dispatcher, record, child)
                dispatcher.write(
                    record.with_child(
                        target.model_copy(update={"merge_request": child_dispatch.MergeRequest()})
                    )
                )
                if record.node_id and not target.detached:
                    dispatcher.emit_graph_snapshot()
            return f"[parallel] child {child_id} will be merged at the next turn boundary."
    raise tool_errors.ToolError(f"no child {child_id} in this run")


def settle(
    dispatcher: parallel_dispatch.ParallelDispatcher,
    conversation: loop_conversation.Conversation,
    turn: int,
) -> bool:
    """Complete pending merges and deliver their outcomes at a turn boundary.

    Args:
        dispatcher: The parent's dispatcher.
        conversation: Where the merge notices are delivered.
        turn: The completed turn, used for a checkpoint.

    Returns:
        Whether the conversation gained a notice.
    """
    if dispatcher.session_dir is None:
        return False
    told = False
    for found in child_dispatch.read_records(dispatcher.session_dir):
        record = found
        for entry in record.children:
            child = entry
            if not pending(child):
                continue
            asked = child.merge_request
            assert asked is not None
            outcome = asked.result
            if outcome is None:
                outcome = merge(dispatcher, child, turn)
                asked = asked.model_copy(update={"result": outcome})
                child = child.model_copy(update={"merge_request": asked})
                if outcome.status == "merged":
                    # The end stays: a stopped child that merged still reads stopped.
                    child = child.model_copy(update={"merge": outcome})
                record = record.with_child(child)
                dispatcher.write(record)
            result = child_records.ReturnedChild(child.session_id, child.end, outcome)
            ref = child.end.ref if child.end is not None else ""
            task_id = None if child.detached else record.node_id
            detail = (
                parallel_merge.merge_words(result)
                if outcome.status == "merged"
                else f"{ref} not merged: {outcome.conflict_words}"
                if outcome.status == "conflict"
                else f"{ref} not merged: {outcome.error}"
            )
            parallel_merge.record_work(
                dispatcher.curator,
                task_id,
                f"Requested merge of {child.session_id}: {detail}",
                sha=outcome.sha,
                log=dispatcher.log,
            )
            dispatcher.emit_graph_snapshot()
            dispatcher.emit(
                journal_operator.ParallelChildMerged(
                    group=record.identity,
                    child=child.session_id,
                    status=outcome.status,
                    ref=ref,
                    sha=outcome.sha,
                    conflicts=outcome.conflicts,
                    error=outcome.error,
                )
            )
            conversation.notice(
                parallel_merge.delivery(
                    parallel_merge.summary_text(record, [result], task_id=task_id)
                )
            )
            record = record.with_child(
                child.model_copy(
                    update={"merge_request": asked.model_copy(update={"delivered": True})}
                )
            )
            dispatcher.write(record)
            told = True
    return told


def merge(
    dispatcher: parallel_dispatch.ParallelDispatcher,
    child: child_dispatch.ChildRecord,
    turn: int,
) -> child_records.ChildMerge:
    """Merge the retained ref through the same chain operation as a finished child.

    Args:
        dispatcher: The parent whose chain receives the work.
        child: The child with a pending request; its end names the ref.
        turn: The turn the merge follows.

    Returns:
        The merge result; a refusal changes neither the chain nor the worktree.
    """
    ref = child.end.ref if child.end is not None else ""
    if not dispatcher.chain.ref:
        return child_records.ChildMerge(
            "failed", error="git.control is model; merge the ref with git"
        )
    if refusal := dispatcher.ensure_clean(turn, "merging a child"):
        return child_records.ChildMerge("failed", error=refusal)
    return dispatcher.merge_child(ref)
