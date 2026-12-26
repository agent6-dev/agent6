"""Fill one run's free child places from its open dispatches, in acceptance order.

Work, continuations, judges and panel reviewers share the same limit.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import pathlib
from typing import TYPE_CHECKING

from agent6 import budget_children, budget_usage, child_records
from agent6.sessions import budget_events, child_dispatch, ipc, journal_operator, shells

if TYPE_CHECKING:
    from agent6.harness.parallel import dispatch

REVIEW_WINDOW_S = 1800.0


@dataclasses.dataclass(slots=True)
class OpenDispatch:
    """One group in the run's line, including its submitted watches and any judges.

    `allowance` is what the budget had left at the group's last launch, the caps of the
    children it started; None before one.
    """

    record: child_dispatch.DispatchRecord
    children: list[child_records.StartedChild] = dataclasses.field(default_factory=list)
    tasks: dict[str, child_records.ChildTask] = dataclasses.field(default_factory=dict)
    width: int | None = None
    judging: OpenDispatch | None = None
    completed: child_dispatch.DispatchRecord | None = None
    failure: str = ""
    allowance: budget_usage.BudgetAllowance | None = None

    @property
    def waiting(self) -> list[child_dispatch.ChildRecord]:
        """The waiting starts, in attempt order."""
        return [c for c in self.record.children if c.queued]

    def pending(self) -> bool:
        """Return whether this group still has work to launch or collect."""
        return bool(self.waiting) or any(not c.result.done() for c in self.children)


def resolve(
    dispatcher: dispatch.ParallelDispatcher, children: list[child_records.ChildTask]
) -> list[child_records.ChildTask]:
    """Return the whole request with its selectors checked by the application's spawner."""
    spawner = dispatcher.child_spawner
    return (
        spawner.resolve(children)
        if isinstance(spawner, child_records.ResolvingSpawner)
        else children
    )


def reserve(
    dispatcher: dispatch.ParallelDispatcher,
    identity: str,
    children: list[child_records.ChildTask],
    *,
    reported: bool = False,
) -> tuple[child_dispatch.ChildRecord, ...]:
    """Return the group's reservations before any of them is submitted."""
    return tuple(
        child_dispatch.ChildRecord(
            session_id=f"{identity}-l{i}",
            number=i,
            task=child.task,
            model=child.model,
            settings=child.settings,
            pins=child.pins,
            limits=child.limits,
            queue_order=next(dispatcher.sequence),
            reported=reported,
        )
        for i, child in enumerate(children, 1)
    )


def enqueue(
    dispatcher: dispatch.ParallelDispatcher,
    record: child_dispatch.DispatchRecord,
    children: list[child_records.ChildTask],
    *,
    width: int | None = None,
    completed: child_dispatch.DispatchRecord | None = None,
) -> OpenDispatch:
    """Return a recorded group in the run's line, without allocating a worker."""
    if completed is None:
        record = dispatcher.announce(record, children)
    group = OpenDispatch(record, width=width, completed=completed)
    group.tasks = dict(zip((c.session_id for c in group.waiting), children, strict=True))
    dispatcher.open[record.identity] = group
    if record.node_id:
        dispatcher.emit_graph_snapshot()
    return group


def admit(dispatcher: dispatch.ParallelDispatcher, *groups: OpenDispatch) -> None:
    """Fill places and announce only the new reservations still waiting."""
    fill(dispatcher)
    for group in groups:
        for child in group.waiting:
            dispatcher.emit(
                journal_operator.ParallelChildActivity(child=child.session_id, activity="queued")
            )


def blocked(dispatcher: dispatch.ParallelDispatcher) -> str:
    """Return the reason admission closed, or an empty string while starts are allowed."""
    if not dispatcher.closed:
        if dispatcher.stop_pending():
            dispatcher.closed = "parent stop requested"
        elif dispatcher.budget is not None and dispatcher.budget.is_exhausted():
            dispatcher.closed = "parent budget exhausted"
        elif (
            dispatcher.authority.deadline_at is not None
            and dispatcher.clock() >= dispatcher.authority.deadline_at
        ):
            dispatcher.closed = "parent deadline reached"
    return dispatcher.closed


def cancel(
    dispatcher: dispatch.ParallelDispatcher,
    group: OpenDispatch,
    children: list[child_dispatch.ChildRecord],
    cause: str,
) -> None:
    """Record missing starts, or put back the result a continuation would have replaced."""
    if not children:
        return
    for child in children:
        dispatcher.emit(
            journal_operator.ParallelChildActivity(
                child=child.session_id, activity="never_started", detail=cause
            )
        )
    if group.completed is not None and not children[0].submitted:
        dispatcher.write(group.completed)
        del dispatcher.open[group.record.identity]
        if group.completed.node_id:
            dispatcher.emit_graph_snapshot()
        group.failure = cause
        return
    end = child_records.ChildEnd("never_started", error=cause)
    for child in children:
        future: concurrent.futures.Future[child_records.ChildResult] = concurrent.futures.Future()
        future.set_result(
            child_records.ChildResult(
                child_records.ChildSpec(
                    child.number, child.session_id, pathlib.Path(), child.settings
                ),
                pathlib.Path(),
                "",
                end,
            )
        )
        group.children.append(child_records.StartedChild(child.session_id, future))
        group.record = group.record.with_child(child.model_copy(update={"end": end}))
    if group.completed is not None:
        # A refused submission follows the same restoration path as a watch that never started.
        return
    group.children.sort(key=lambda c: group.record.child(c.session_id).number)
    group.record = dispatcher.charged(group.record, {})
    if dispatcher.budget is not None:
        budget_events.emit_budget_update(dispatcher.budget, dispatcher.emit)
    dispatcher.write(group.record)
    if group.record.node_id:
        dispatcher.emit_graph_snapshot()


def stop(dispatcher: dispatch.ParallelDispatcher, child: str, cause: str) -> bool:
    """Cancel a queued child, or ask a running one to stop now.

    A running child's end is told and its work never merges by itself.

    Args:
        dispatcher: The run's dispatcher.
        child: The child's session id; one that has ended, or is no child, is left alone.
        cause: Why a queued child never starts.

    Returns:
        Whether a queued continuation was cancelled, which leaves no end to tell.
    """
    for group in dispatcher.open.values():
        for waiting in group.waiting:
            if waiting.session_id == child:
                cancel(dispatcher, group, [waiting], cause)
                return group.completed is not None
        for started in group.children:
            if started.session_id == child and not started.result.done():
                started.stop()
                dispatcher.stopping.add(child)
    return False


def _take_stops(dispatcher: dispatch.ParallelDispatcher) -> None:
    """Cancel or stop each child the operator asked to stop, and only then drop its request."""
    if dispatcher.session_dir is None:
        return
    for child in sorted(ipc.read_background_stops(dispatcher.session_dir)):
        if shells.seq_of(child):
            continue  # a background command's, which the tool dispatcher takes
        if stop(dispatcher, child, "cancelled by the operator"):
            dispatcher.cancelled.append(child)
        ipc.discard_background_stop(dispatcher.session_dir, child)


def collect(dispatcher: dispatch.ParallelDispatcher, group: OpenDispatch) -> int:
    """Return occupied places after charging newly ended children.

    A completion after the poll retains its place until the next poll charges it.

    Args:
        dispatcher: The dispatcher that collects child results.
        group: The open dispatch to update.

    Returns:
        The number of watches still holding places.
    """
    running = 0
    fresh: dict[str, child_records.ChildResult] = {}
    unsettled = {c.session_id: c for c in group.record.children if not c.settled}
    for child in group.children:
        if not child.result.done():
            running += 1
        elif record := unsettled.get(child.session_id):
            result = dispatcher.result_of(group.record, child)
            # Reporting can precede charging. An unknown final usage stays unsettled.
            if (
                record.end is None
                or result.usage is not None
                or result.end.status == "never_started"
            ):
                fresh[child.session_id] = result
    if fresh and not (
        group.completed and any(r.end.status == "never_started" for r in fresh.values())
    ):
        for sid, result in fresh.items():
            child_record = group.record.child(sid)
            group.record = group.record.with_child(
                child_record.model_copy(
                    update={
                        "end": result.end,
                        "report": result.report,
                        "import_error": result.import_error,
                    }
                )
            )
        group.record = dispatcher.charged(group.record, fresh)
        if dispatcher.budget is not None:
            budget_events.emit_budget_update(dispatcher.budget, dispatcher.emit)
        dispatcher.write(group.record)
    return running


def _launch(
    dispatcher: dispatch.ParallelDispatcher,
    group: OpenDispatch,
    batch: list[child_dispatch.ChildRecord],
) -> None:
    """Record submission before starting the watches, retaining valid partial returns."""
    spawner = dispatcher.child_spawner
    assert spawner is not None
    start = spawner.start if isinstance(spawner, child_records.ResolvingSpawner) else spawner
    ceiling = group.allowance = (
        dispatcher.budget.available() if dispatcher.budget is not None else None
    )
    launches: list[child_records.ChildTask] = []
    now = dispatcher.clock()
    for child in batch:
        task = group.tasks[child.session_id]
        limits = task.limits
        deadlines = [
            d
            for d in (dispatcher.authority.deadline_at, limits.deadline_at if limits else None)
            if d is not None
        ]
        if task.contract:
            deadlines.append(now + REVIEW_WINDOW_S)
        if deadlines:
            limits = child_records.ChildLimits(
                max_turns=task.contract.max_turns
                if task.contract
                else limits.max_turns
                if limits
                else None,
                deadline_at=min(deadlines),
            )
        launches.append(
            dataclasses.replace(
                task,
                number=child.number,
                limits=limits,
                allowance=ceiling,
                task_source=group.record.source,
                parent_task_id=None if child.detached else group.record.node_id,
            )
        )
        group.record = group.record.with_child(
            child.model_copy(update={"submitted": True, "limits": limits, "prior": None})
        )
    if group.completed:
        group.record = group.record.model_copy(update={"message": "", "delivered": False})
    dispatcher.write(group.record)
    if group.record.node_id:
        dispatcher.emit_graph_snapshot()
    identity = group.record.identity
    started: list[child_records.StartedChild] = []
    failure = ""
    try:
        started = start(
            launches,
            identity.removeprefix(f"{dispatcher.session_id}-"),
            at=None if group.completed else group.record.base or None,
        )
    except Exception as exc:
        failure = str(exc) or type(exc).__name__
    expected = [c.session_id for c in batch]
    ids = [c.session_id for c in started]
    if ids != expected:
        group.failure = failure or (
            f"group spawner returned {len(started)} children for {len(batch)} reservations"
            " with mismatched ids"
        )
        returned = set(ids)
        # A partial return still identifies each watch once, in reservation order.
        if ids != [sid for sid in expected if sid in returned]:
            for child in started:
                child.stop()
            started = []
            returned.clear()
        cancel(
            dispatcher,
            group,
            [group.record.child(sid) for sid in expected if sid not in returned],
            group.failure,
        )
    group.children.extend(started)
    positions = {c.session_id: c.number for c in group.record.children}
    group.children.sort(key=lambda c: positions[c.session_id])
    if started and group.completed is not None:
        child = group.record.child(started[0].session_id)
        continuation = child.continuation
        assert continuation is not None
        if dispatcher.budget is not None:
            prior = continuation.usage_before
            budget_children.child_execution(
                dispatcher.budget,
                child.session_id,
                child.account_id,
                budget_usage.UsageSettlement(
                    usd=prior.usd,
                    usd_observed_credits=prior.usd_observed_credits,
                    credit_readings=prior.credit_readings,
                    usd_partial=prior.usd_partial,
                    tokens=prior.tokens,
                    model_tokens=prior.model_tokens,
                ),
            )
        dispatcher.stopping.discard(child.session_id)
        dispatcher.emit(
            journal_operator.ParallelChildContinued(
                group=identity, child=child.session_id, sequence=continuation.sequence
            )
        )


def fill(dispatcher: dispatch.ParallelDispatcher) -> None:
    """Fill free places oldest eligible first, including narrower panel rosters."""
    while True:
        # Before each launch, so a free place never starts a child with a pending stop.
        _take_stops(dispatcher)
        occupancy = {key: collect(dispatcher, group) for key, group in dispatcher.open.items()}
        free = dispatcher.concurrency - sum(occupancy.values())
        if reason := blocked(dispatcher):
            for group in list(dispatcher.open.values()):
                cancel(dispatcher, group, group.waiting, reason)
            return
        if free <= 0:
            return
        for key, group in dispatcher.open.items():
            slots = min(free, (group.width or dispatcher.concurrency) - occupancy[key])
            if slots <= 0 or not (batch := group.waiting[:slots]):
                continue
            expired = [
                c
                for c in batch
                if c.limits
                and c.limits.deadline_at is not None
                and c.limits.deadline_at <= dispatcher.clock()
            ]
            if expired:
                cancel(dispatcher, group, expired, "child deadline reached")
            else:
                _launch(dispatcher, group, batch)
            break
        else:
            return
