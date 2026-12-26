"""Parent-owned continuations of unmerged children, recorded before they start."""

from __future__ import annotations

from agent6 import child_records
from agent6.harness.parallel import admission
from agent6.harness.parallel import dispatch as parallel_dispatch
from agent6.harness.parallel import merge as parallel_merge
from agent6.harness.parallel import merge_request as child_merge
from agent6.harness.parallel import tasks as child_tasks
from agent6.sessions import child_dispatch
from agent6.tools import tool_errors
from agent6.vcs.git import ref_read


def start(  # noqa: PLR0912  # each refusal precedes the durable state change
    dispatcher: parallel_dispatch.ParallelDispatcher, session_id: str, instruction: str
) -> str:
    """Continue an unmerged child under this run's watch.

    Args:
        dispatcher: The parent, whose dispatch record owns the child.
        session_id: The child's id.
        instruction: Its next instruction, marked as from its parent.

    Returns:
        The line that says the continuation is queued, or where its child is starting.

    Raises:
        ToolError: The child cannot continue; no execution was started.
    """
    if not dispatcher.authority.work or dispatcher.child_spawner is None:
        raise tool_errors.ToolError("child continuation is unavailable in this execution")
    if dispatcher.session_dir is None:
        raise tool_errors.ToolError("child continuation needs the parent's session record")
    found = next(
        (
            (record, child)
            for record in child_dispatch.read_records(dispatcher.session_dir)
            for child in record.children
            if child.session_id == session_id
        ),
        None,
    )
    if found is None:
        raise tool_errors.ToolError(f"no child {session_id} in this run")
    record, child = found
    if child.end is not None and child.end.status == "never_started":
        raise tool_errors.ToolError(f"child {session_id} {child.end.words}")
    if record.state != "complete":
        raise tool_errors.ToolError("the task's other attempts have not ended; nothing continued")
    if child.merge is None:
        raise tool_errors.ToolError(f"child {session_id} has no recorded result")
    if already_merged(dispatcher, record, child):
        raise tool_errors.ToolError(
            f"child {session_id} already merged; its work is in the parent's tree."
            " parallel starts a new child from there."
        )
    if any(child_merge.pending(c) for c in record.children):
        raise tool_errors.ToolError("the task has a pending merge; nothing continued")
    if not child.settled or child.usage is None:
        raise tool_errors.ToolError("the child's usage is unknown; nothing continued")
    admission.fill(dispatcher)
    if dispatcher.closed:
        raise tool_errors.ToolError(f"{dispatcher.closed}; nothing continued")
    continuation = child_dispatch.ContinuationRecord(
        sequence=child.continuation.sequence + 1 if child.continuation is not None else 1,
        owner=dispatcher.execution_id,
        instruction=instruction,
        usage_before=child.usage,
    )
    resumed = child_tasks.followup(dispatcher, record, child).model_copy(
        update={
            "continuation": continuation,
            "queue_order": next(dispatcher.sequence),
            "submitted": False,
            "prior": child,
            "end": None,
            "continue_error": "",
            "import_error": "",
            "merge": None,
            "merge_request": None,
            "reported": False,
            "report": "",
            "settled": False,
        }
    )
    task = child_records.ChildTask(
        task=child.task,
        task_source=record.source,
        model=child.model,
        limits=child_records.ChildLimits(),
        settings=child.settings,
        pins=child.pins,
        continuation=child_records.ChildContinuation(
            child.number,
            instruction,
            fresh=not child.stopped_unmerged,
            commits=(child.end.commits or 0) if child.end is not None else 0,
        ),
        parent_answers=dispatcher.answers_children(),
    )
    try:
        tasks = admission.resolve(dispatcher, [task])
    except child_records.SelectionError as exc:
        raise tool_errors.ToolError(str(exc)) from exc
    running = record.with_child(resumed).advanced("running")
    dispatcher.write(running)
    group = admission.enqueue(dispatcher, running, tasks, completed=record)
    admission.admit(dispatcher, group)
    if group.failure:
        if group.children:
            dispatcher.restored(group, [dispatcher.result_of(group.record, group.children[0])])
            del dispatcher.open[record.identity]
        raise tool_errors.ToolError(f"child {session_id} could not continue: {group.failure}")
    if group.waiting:
        return f"[parallel] child {session_id}: continuation queued."
    workspace = group.children[0].workspace or "its kept clone"
    caps = parallel_merge.budget_text("Its budget", group.allowance)
    return (
        f"[parallel] child {session_id} is starting in {workspace}.{caps} A notice arrives if the"
        " child cannot start. read_background shows the child's state."
    )


def already_merged(
    dispatcher: parallel_dispatch.ParallelDispatcher,
    record: child_dispatch.DispatchRecord,
    child: child_dispatch.ChildRecord,
) -> bool:
    """Return whether agent6 recorded the merge or the parent chain contains the child's work."""
    merge, chain = child.merge, dispatcher.chain
    if merge is None or not chain.ref:
        return False
    if merge.status == "merged":
        return True
    ref = child.end.ref if child.end is not None else ""
    tip = ref_read.chain_tip(chain.root, ref) if ref else None
    return bool(tip and tip != record.base and ref_read.is_ancestor(chain.root, tip, chain.ref))
