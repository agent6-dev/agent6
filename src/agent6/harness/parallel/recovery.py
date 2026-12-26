# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Settle the dispatches an earlier execution left behind, before a resumed one's first call."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import pathlib
from collections.abc import Sequence
from typing import TYPE_CHECKING

from agent6 import budget as agent6_budget
from agent6 import budget_children, budget_usage, child_records, credit_usage
from agent6.harness.parallel import admission
from agent6.harness.parallel import continuation as child_continue
from agent6.harness.parallel import dispatch as parallel_dispatch
from agent6.harness.parallel import merge as parallel_merge
from agent6.harness.parallel import merge_request as child_merge
from agent6.prompts import notices
from agent6.sessions import child_dispatch, journal_model
from agent6.vcs.git import ref_read
from agent6.viewmodel import events, tail
from agent6.viewmodel.session import log as session_log

if TYPE_CHECKING:
    from agent6.harness import loop_conversation, loop_state


def reopened(
    record: child_dispatch.DispatchRecord,
    results: Sequence[child_records.ChildResult],
) -> admission.OpenDispatch:
    """Return an interrupted task as an open dispatch whose children have all ended.

    Args:
        record: The task's record.
        results: The results of its children that left files.

    Returns:
        The dispatch with each child's result resolved.
    """
    by_id = {res.spec.session_id: res for res in results}
    children: list[child_records.StartedChild] = []
    for child in record.children:
        ended: concurrent.futures.Future[child_records.ChildResult] = concurrent.futures.Future()
        end = child.end or child_records.ChildEnd("failed", error="no child result")
        ended.set_result(
            by_id.get(child.session_id)
            or child_records.ChildResult(
                child_records.ChildSpec(child.number, child.session_id, pathlib.Path(), None),
                pathlib.Path(),
                ref_read.run_branch_for(child.session_id),
                end,
                report=child.report,
                import_error=child.import_error,
            )
        )
        children.append(child_records.StartedChild(child.session_id, ended))
    return admission.OpenDispatch(record, children)


@dataclasses.dataclass(frozen=True, slots=True)
class _CreditHistory:
    """The journaled balance series, kept apart by account and originating execution."""

    executions: dict[str, int]
    continuations: dict[tuple[str, str, int], int]
    origins: dict[tuple[int, str], set[int]]
    readings: dict[tuple[int, str], set[credit_usage.Reading]]
    last_unbound_settlement: dict[str, int]

    @classmethod
    def read(cls, logs: pathlib.Path) -> _CreditHistory:
        """Read each balance into the series its parent meter counted.

        Args:
            logs: The resumed parent's journal.

        Returns:
            The readings by series and the executions that used them.
        """
        execution = 0
        executions: dict[str, int] = {}
        continuations: dict[tuple[str, str, int], int] = {}
        origins: dict[tuple[int, str], set[int]] = {}
        readings: dict[tuple[int, str], set[credit_usage.Reading]] = {}
        last_unbound_settlement: dict[str, int] = {}
        settled: set[str] = set()
        for raw in tail.tail_events(logs, follow=False):
            match raw:
                case {"type": "session.start" | "session.resume"}:
                    execution += 1
                    owner = raw.get("execution_id")
                    if isinstance(owner, str) and owner:
                        executions[owner] = execution
                case {
                    "type": "parallel.child_continued",
                    "group": str(group),
                    "child": str(child),
                    "sequence": int(sequence),
                } if execution:
                    continuations[group, child, sequence] = execution
                case {"type": "budget.update"}:
                    row = events.parse_event(raw)
                    if not isinstance(row, journal_model.BudgetUpdate):
                        continue
                    # Later live rows repeat the keys of children already settled.
                    unbound_settlement = "credit_origins" not in raw and not settled.issuperset(
                        row.settled_children
                    )
                    settled.update(row.settled_children)
                    for account, binding in row.credit_origins.items():
                        if isinstance(binding, int):
                            origins.setdefault((execution, account), set()).add(binding)
                    for origin, reading in row.credits.scoped():
                        if unbound_settlement:
                            last_unbound_settlement[reading.account] = execution
                        if origin is None:
                            origins.setdefault((execution, reading.account), set()).add(execution)
                        series = execution if origin is None else origin
                        readings.setdefault((series, reading.account), set()).add(reading)
                case _:
                    continue
        return cls(executions, continuations, origins, readings, last_unbound_settlement)

    def restore(
        self,
        meter: agent6_budget.BudgetTracker,
        record: child_dispatch.DispatchRecord,
        child: child_dispatch.ChildRecord,
        usage: budget_usage.UsageSettlement,
    ) -> None:
        """Bank the balances from the execution that started or continued this child.

        Args:
            meter: The resumed parent's meter.
            record: The dispatch that owns the child.
            child: The child being reconciled.
            usage: Its cumulative usage.

        Raises:
            DispatchRecordError: The journal does not identify a unique series for an account.
        """
        continuation = child.continuation
        new = set(usage.credit_readings)
        if continuation:
            new.difference_update(continuation.usage_before.credit_readings)
        if not new:
            return
        execution = self.executions.get(continuation.owner if continuation else record.owner)
        if execution is None and continuation:
            execution = self.continuations.get(
                (record.identity, child.session_id, continuation.sequence)
            )
        if execution is None:
            raise child_dispatch.DispatchRecordError(
                f"cannot settle credit readings for {child.account_id}: "
                "the parent journal does not identify the execution that launched it"
            )
        for account in sorted({r.account for r in new}):
            if (
                continuation
                and not continuation.owner
                and self.last_unbound_settlement.get(account, 0) > execution
            ):
                raise child_dispatch.DispatchRecordError(
                    f"ambiguous credit series for {child.account_id}: a later child settlement "
                    f"does not say which execution the {account} balance belongs to. "
                    "This run was started under an older version of agent6."
                )
            origins = self.origins.get((execution, account), {execution})
            if len(origins) != 1:
                raise child_dispatch.DispatchRecordError(
                    f"ambiguous credit series for {child.account_id}: "
                    f"execution {execution} used {sorted(origins)} for {account}"
                )
            (origin,) = origins
            budget_children.restore_child_credits(
                meter,
                child.account_id,
                account,
                origin,
                self.readings.get((origin, account), set()),
            )


def _recover(
    record: child_dispatch.DispatchRecord,
    recover: child_records.ChildRecoverer | None,
    waiting: set[str],
) -> tuple[list[child_records.ChildResult], set[str]]:
    """Return recovered children and the ids that never started and left no files."""
    if recover is None:
        return [], waiting
    children = [c.session_id for c in record.children if c.session_id not in waiting]
    found = recover(record.identity, children) if children else []
    # A lost journal cannot overturn a recorded end or zero a continuation's usage.
    results = [
        res
        for res in found
        if res.end.status != "never_started" or res.spec.session_id in record.launching
    ]
    unstarted = (
        record.launching
        | waiting
        | {
            c.session_id
            for c in record.children
            if c.end is not None and c.end.status == "never_started" and c.continuation is None
        }
    )
    return results, unstarted.difference(res.spec.session_id for res in results)


def _interrupted(
    dispatcher: parallel_dispatch.ParallelDispatcher, found: child_dispatch.DispatchRecord
) -> tuple[child_dispatch.DispatchRecord, set[str]]:
    """Return the record, written without its waiting children, and the ids that had no launch."""
    record = found.interrupted()
    if record != found:
        dispatcher.write(record)
    return record, {c.session_id for c in found.children if c.queued and c.prior is None}


def reconcile(  # noqa: PLR0912  # each durable dispatch state has its recovery path
    dispatcher: parallel_dispatch.ParallelDispatcher,
    state: loop_state.LoopState,
    conversation: loop_conversation.Conversation,
    *,
    turn: int,
) -> None:
    """Settle or diagnose every dispatch the prior execution left behind, once each.

    Runs before a resumed execution's first provider call. A complete record whose
    result never reached the conversation is delivered; an interrupted one has its
    children found by the recoverer (live ones stopped, finished ones imported) and its
    usage settled. A task is then settled as a turn boundary settles it: a stopped child is
    told with the branch that holds its work and never merges, and a task whose children
    ended by themselves merges, as at the boundary its execution did not reach.

    Args:
        dispatcher: The resumed execution's dispatcher.
        state: The loop state.
        conversation: The conversation the notices enter.
        turn: The last turn the prior execution completed.
    """
    if dispatcher.session_dir is None:
        return
    logs = dispatcher.session_dir / "logs.jsonl"
    history = None
    for found in child_dispatch.read_records(dispatcher.session_dir):
        record, waiting = _interrupted(dispatcher, found)
        accounted = session_log.scan_session_log(logs).budget.session.settled_children
        if record.source == "panel":
            record = record.model_copy(
                update={
                    "children": tuple(
                        child.model_copy(update={"settled": False})
                        if child.settled and child.session_id not in accounted
                        else child
                        for child in record.children
                    )
                }
            )
        if record.state == "complete" and all(c.settled for c in record.children):
            if not record.delivered:
                dispatcher.deliver(
                    conversation,
                    child_records.DispatchResult(
                        record.identity, True, (), record.message, base=record.base
                    ),
                )
            continue
        dispatcher.log(
            f"PARALLEL: reconciling the interrupted dispatch {record.identity} ({record.state})"
        )
        if dispatcher.budget is not None:
            # The journal already holds these children's usage: charged once, by that execution.
            budget_children.mark_settled(
                dispatcher.budget,
                (c.account_id for c in record.children if c.account_id in accounted),
            )
            for child in record.children:
                if child.continuation is not None:
                    prior = child.continuation.usage_before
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
        results, unstarted = _recover(record, dispatcher.child_recoverer, waiting)
        if dispatcher.budget is not None:
            for result in results:
                child = record.child(result.spec.session_id)
                if (
                    child.account_id not in accounted
                    and result.usage
                    and result.usage.credit_readings
                ):
                    history = history or _CreditHistory.read(logs)
                    history.restore(dispatcher.budget, record, child, result.usage)
        record = record.interrupted(unstarted)
        if (
            record.state in ("prepared", "running")
            and unstarted
            and len(unstarted) == len(record.children)
        ):
            message = (
                f"[parallel] group {record.identity}: dispatch interrupted before launch;"
                " nothing ran."
            )
            record = dispatcher.charged(record, {})
            dispatcher.emit_budget(record.turn)
            record = dispatcher.record_return(record, message)
            dispatcher.deliver(
                conversation,
                child_records.DispatchResult(
                    record.identity, True, (), record.message, base=record.base
                ),
            )
            continue
        if record.state == "complete" or record.source == "panel":
            record = dispatcher.charged(record, {})
        if record.state == "complete":
            dispatcher.settled(record, {r.spec.session_id: r for r in results})
            completed = child_records.DispatchResult(
                record.identity, True, (), record.message, base=record.base
            )
        elif record.source == "panel":
            completed = dispatcher.complete(
                dispatcher.reported(conversation, record, results), results
            )
        else:
            dispatcher.open[record.identity] = reopened(record, results)
            continue
        # A task's judges are written delivered: their result is the task's own notice.
        if not record.delivered:
            dispatcher.deliver(conversation, completed)
    dispatcher.settle(conversation, turn)
    _tell_continuable(dispatcher, conversation)


def _tell_continuable(
    dispatcher: parallel_dispatch.ParallelDispatcher,
    conversation: loop_conversation.Conversation,
) -> None:
    """List the unmerged children that this run can continue, and those it cannot, with the reason.

    The dispatch record keeps the reason, for the session's rows.

    Args:
        dispatcher: The dispatcher.
        conversation: The resumed conversation, told only where the model is offered the tool.
    """
    if dispatcher.session_dir is None:
        return
    lines: dict[bool, list[str]] = {True: [], False: []}
    for record in child_dispatch.read_records(dispatcher.session_dir):
        if record.source == "panel" or record.state != "complete":
            continue
        reasons: dict[str, str] = {}
        merging = any(child_merge.pending(c) for c in record.children)
        for child in record.children:
            if (
                merging
                or child.merge is None
                or not child.settled
                or child.usage is None
                or child_continue.already_merged(dispatcher, record, child)
            ):
                continue
            reason = dispatcher.child_continue_error(record.identity, child)
            ref = child.end.ref if child.end is not None else ""
            saved = dispatcher.session_dir.parent / child.session_id / "loop_state.json"
            discarded = ref and ref_read.chain_tip(dispatcher.chain.root, ref) is None
            if reason and (discarded or not saved.is_file()):
                continue  # its work is gone, or it took no turn: there is nothing to continue
            reasons[child.session_id] = reason
            words = parallel_merge.merge_words(
                child.returned, record.place(child.session_id), dispatcher.commands_read
            )
            line = f"  - {child.session_id}: {words}"
            lines[not reason].append(f"{line.rstrip('.')}. Reason: {reason}" if reason else line)
        children = tuple(
            child.model_copy(update={"continue_error": reasons.get(child.session_id, "")})
            for child in record.children
        )
        if children != record.children:
            dispatcher.write(record.model_copy(update={"children": children}))
    told = [
        "\n".join((heading, *lines[can]))
        for can, heading in (
            (True, "children this run can continue with steer_child:"),
            (False, "children this run cannot continue with steer_child:"),
        )
        if lines[can]
    ]
    # Without the tool this run can continue none of them.
    if told and dispatcher.steers_children():
        conversation.notice(notices.render(notices.Topic.PARALLEL, "\n".join(told)))
