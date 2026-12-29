# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""An interrupted dispatch is finished or diagnosed by the next execution, exactly once.

Real temp repos and the real record files; crashes are injected at each boundary the record
marks, and a second harness resumes from the snapshot the first wrote.
"""

from __future__ import annotations

import functools
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import types
from collections.abc import Sequence
from typing import Any
from unittest import mock

import pytest

from agent6 import budget as agent6_budget
from agent6 import budget_children, budget_usage, child_records, credit_usage, paths, token_usage
from agent6.app import execution_finish, worktrees
from agent6.app import stop as app_stop
from agent6.app.parallel import child_results
from agent6.app.parallel import relay as child_watch
from agent6.app.parallel import resume as child_resume
from agent6.config import model as config_model
from agent6.harness import (
    driver_parts,
    loop,
    loop_conversation,
    loop_state,
    operator_bridge,
    provider_call,
    run_chain,
)
from agent6.harness.parallel import dispatch as parallel_dispatch
from agent6.harness.parallel import merge as parallel_merge
from agent6.harness.parallel import recovery as parallel_recovery
from agent6.harness.parallel import work as child_work
from agent6.providers import provider_types
from agent6.sessions import (
    budget_events,
    child_dispatch,
    event_log,
    ipc,
    journal,
    journal_model,
    journal_operator,
    process,
)
from agent6.tools import results as tools_results
from agent6.ui import steer
from agent6.ui.cli import sessions_children
from agent6.ui.tui import dashboard_children
from agent6.viewmodel import children as vm_children
from agent6.viewmodel import listing, receipt, transcript_text, wire
from tests import child_env


class _Crash(BaseException):
    """The process dying: nothing in the loop catches it."""


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _init_repo(repo: pathlib.Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "README.md").write_text("hi\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")


def _head(repo: pathlib.Path) -> str:
    return _git(repo, "rev-parse", "HEAD")


def _make_branch(repo: pathlib.Path, branch: str, base: str, fname: str, wt: pathlib.Path) -> str:
    _git(repo, "worktree", "add", "-b", branch, str(wt), base)
    (wt / fname).write_text(f"{fname}\n", encoding="utf-8")
    _git(wt, "add", "-A")
    _git(wt, "commit", "-q", "-m", f"{branch} work")
    _git(repo, "worktree", "remove", "--force", str(wt))
    return _git(repo, "rev-parse", branch)


def _resp_tool(name: str, args: dict[str, Any], tu_id: str) -> provider_types.ProviderResponse:
    return provider_types.ProviderResponse(
        text="",
        tool_uses=({"id": tu_id, "name": name, "input": args},),
        stop_reason="tool_use",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
    )


def _provider() -> mock.MagicMock:
    provider = mock.MagicMock()
    provider.call.side_effect = [
        _resp_tool("read_file", {"path": "README.md"}, "t1"),
        _resp_tool("read_file", {"path": "README.md"}, "t2"),
    ]
    return provider


class _OneShotSteer:
    def __init__(self, text: str) -> None:
        self.text = text
        self._fired = False

    def requested(self) -> bool:
        return not self._fired

    def prompt(self) -> str:
        return self.text

    def clear(self) -> None:
        self._fired = True


class _Events:
    def __init__(self, path: pathlib.Path) -> None:
        self.path = path
        self.emitted: list[tuple[str, dict[str, Any]]] = []

    def emit(self, event: journal.Event) -> None:
        self.emitted.append((event.TYPE, event.model_dump(mode="json", exclude_unset=True)))

    def of(self, event_type: str) -> list[dict[str, Any]]:
        return [f for t, f in self.emitted if t == event_type]


def _silent(_msg: str) -> None:
    return None


def _child_result(
    spec_id: str,
    workdir: pathlib.Path,
    *,
    branch: str = "",
    tip: str = "",
    usd: float = 0.0,
) -> child_records.ChildResult:
    child = int(spec_id.rsplit("-l", 1)[1])
    return child_records.ChildResult(
        spec=child_records.ChildSpec(child, spec_id, workdir, None),
        session_dir=workdir,
        branch=branch or f"agent6/{spec_id}",
        end=child_records.ChildEnd("finished", ref=branch if tip else "", commits=int(bool(tip))),
        imported_tip=tip,
        usage=budget_usage.UsageSettlement(usd=usd, usd_partial=False, tokens=0),
    )


def _build_wf(
    repo: pathlib.Path,
    session_dir: pathlib.Path,
    provider: mock.MagicMock,
    *,
    steer_text: str = "",
    child_spawner: Any = None,
    child_recoverer: Any = None,
    budget: agent6_budget.BudgetTracker | None = None,
) -> loop.Harness:
    session_dir.mkdir(parents=True, exist_ok=True)
    steer = _OneShotSteer(steer_text)
    events: Any = _Events(session_dir / "logs.jsonl")
    disp = mock.MagicMock(execution_id="execution", last_verification=None, verify_withheld=False)
    disp.dispatch.return_value = tools_results.RawResult({"content": "hi\n"})
    disp.command_policy.return_value = "allow"
    return loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(repo, ref="refs/agent6/parent", fallback_parent=_head(repo)),
            config=config_model.Config.model_validate(
                {"harness": {"parallel": {"judges": []}, "verify": {"at_start": True}}}
            ),
            provider=provider,
            call=provider_call.CallSettings(retry_count=0, retry_delay_s=0.0),
        ),
        dispatcher=disp,
        logger=_silent,
        events=events,
        budget=budget,
        resume_state_path=session_dir / "loop_state.json",
        bridge=operator_bridge.OperatorBridge(
            child_spawner=child_spawner,
            child_recoverer=child_recoverer,
            steer_requested=steer.requested,
            steer_prompt=steer.prompt,
            steer_clear=steer.clear,
        ),
        max_turns=2,
    )


def _first_call_texts(provider: mock.MagicMock) -> list[str]:
    messages = (
        provider.call.call_args_list[0].kwargs.get("messages")
        or provider.call.call_args_list[0].args[0]
    )
    out: list[str] = []
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content", [])
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "text":
                out.append(block["text"])
    return out


def _records(session_dir: pathlib.Path) -> tuple[child_dispatch.DispatchRecord, ...]:
    return child_dispatch.read_records(session_dir)


def _no_children(group: str, children: Sequence[str]) -> list[child_records.ChildResult]:
    del group, children
    return []


def _tracker(cap: float = 10.0) -> agent6_budget.BudgetTracker:
    return agent6_budget.BudgetTracker(max_usd=cap, max_tokens_fallback=-1, max_plan_points=-1)


def _resume(parent: pathlib.Path, execution: str) -> None:
    event_log.EventSink(parent / "logs.jsonl").emit(
        journal.SessionResume(
            session_id=parent.name,
            user_task="t",
            steer="",
            mode="run",
            turn=1,
            messages=0,
            execution_id=execution,
        )
    )


def _balance(
    meter: agent6_budget.BudgetTracker, at: int, dollars: float, *, provider: str = "p"
) -> None:
    meter.record_plan_preflight(
        provider,
        budget_usage.PlanUsage.single(0, 300, 0, observed_ns=at, credits_balance=f"${dollars}"),
    )


def _running_child(
    repo: pathlib.Path,
    parent: pathlib.Path,
    group: str,
    *,
    owner: str = "first",
    work: bool = False,
) -> pathlib.Path:
    child = child_env.create_record(
        repo, f"{group}-l1", parent=parent.name, mode="run" if work else "reviewer"
    )
    child_dispatch.write_record(
        parent,
        child_dispatch.DispatchRecord(
            identity=group,
            source="operator" if work else "panel",
            merge_policy="merge" if work else "record_only",
            owner=owner,
            turn=1,
            base="",
            state="running",
            children=(child_dispatch.ChildRecord(session_id=child.name, number=1, task="review"),),
        ),
        now=1,
    )
    return child


def _reconcile(
    repo: pathlib.Path,
    parent: pathlib.Path,
    meter: agent6_budget.BudgetTracker,
    *,
    stop_at: str = "",
    commands_read: bool = True,
) -> tuple[parallel_dispatch.ParallelDispatcher, loop_conversation.Conversation]:
    cfg = child_env.config()
    dispatcher = child_env.dispatcher(repo, parent, cfg, meter)
    dispatcher.commands_read = lambda _folder: commands_read
    recover = child_results.build_child_recoverer(cfg, repo, paths.state_dir(repo), mode="run")
    assert recover is not None

    def recover_until(group: str, children: Sequence[str]) -> list[child_records.ChildResult]:
        if group == stop_at:
            raise _Crash
        return recover(group, children)

    dispatcher.child_recoverer = recover_until
    dispatcher.child_continue_error = functools.partial(
        child_resume.continue_error,
        cfg=cfg,
        origin=repo,
        record_state=paths.state_dir(repo),
        parent=parent.name,
    )
    conversation = loop_conversation.Conversation()
    parallel_recovery.reconcile(
        dispatcher,
        loop_state.LoopState(original_task="t", tool_calls=0),
        conversation,
        turn=1,
    )
    return dispatcher, conversation


@pytest.mark.parametrize(
    ("split_baseline", "extra_reading", "new_charge"),
    [(False, None, 0), (False, (30, 7), 1), (False, (15, 12), 2), (True, None, 2)],
)
def test_resume_settles_only_credit_movement_missing_from_the_parent_journal(
    short_repo: pathlib.Path,
    split_baseline: bool,
    extra_reading: tuple[int, int] | None,
    new_charge: int,
) -> None:
    """A watch can journal a decline before the parent settles the child that observed it."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    parent_sink = event_log.EventSink(parent / "logs.jsonl")
    if split_baseline:
        before = _tracker()
        _balance(before, 10, 10)
        budget_events.emit_budget_update(before, parent_sink.emit)
    _resume(parent, "first")
    child = _running_child(repo, parent, "parent-r1")
    meter = _tracker()
    child_sink = event_log.EventSink(child / "logs.jsonl")

    def balance(at: int, dollars: int) -> None:
        _balance(meter, at, dollars)
        budget_events.emit_budget_update(meter, child_sink.emit)

    balance(10, 10)
    balance(20, 8)
    first = _tracker()
    first.record_plan_preflight(
        "other", budget_usage.PlanUsage.single(0, 300, 0, credits_balance="$5")
    )
    if split_baseline:
        _balance(first, 20, 8)
    else:
        budget_children.note_running(first, child.name, child_watch.running_usage(child))
    budget_events.emit_budget_update(first, parent_sink.emit)
    prior_charge = first.estimate_usd()[0]
    assert prior_charge == (0 if split_baseline else 2)
    if extra_reading is not None:
        balance(*extra_reading)
    direct = child_results.child_usage(child)
    assert direct is not None
    budget_children.settle_child(first, child.name, direct)
    _resume(parent, "next")
    fresh = _tracker()
    _reconcile(repo, parent, fresh)
    usage = child_results.child_usage(parent)
    assert usage is not None
    assert (usage.usd, fresh.available().usd) == (prior_charge + new_charge, 10 - new_charge)
    assert usage.usd == first.estimate_usd()[0]
    rows = [json.loads(line) for line in parent_sink.path.read_text().splitlines()]
    settled = next(row for row in rows if child.name in row.get("settled_children", ()))
    if not split_baseline:
        assert [(r["observed_ns"], r["balance_usd"]) for r in settled["credit_readings"]] == (
            [extra_reading] if extra_reading else []
        )
    fresh.record_plan_preflight(
        "other", budget_usage.PlanUsage.single(0, 300, 0, credits_balance="$1")
    )
    assert fresh.available().usd == 10 - new_charge


def test_interrupted_recovery_counts_only_what_the_remaining_child_adds(
    short_repo: pathlib.Path,
) -> None:
    """One recovery settles $10 to $8. The next child adds $8 to $7 in the same series."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    _resume(parent, "first")
    first = _tracker()
    _balance(first, 10, 10)
    budget_events.emit_budget_update(first, event_log.EventSink(parent / "logs.jsonl").emit)
    for group, final in [("parent-r1", 8), ("parent-r2", 7)]:
        child = _running_child(repo, parent, group)
        meter = _tracker()
        _balance(meter, 10, 10)
        _balance(meter, 20, 8)
        _balance(meter, 30, final)
        budget_events.emit_budget_update(meter, event_log.EventSink(child / "logs.jsonl").emit)

    _resume(parent, "second")
    second = _tracker()
    with pytest.raises(_Crash):
        _reconcile(repo, parent, second, stop_at="parent-r2")
    assert second.available().usd == 8
    _resume(parent, "third")
    fresh = _tracker()
    _reconcile(repo, parent, fresh)
    usage = child_results.child_usage(parent)
    assert usage is not None
    assert (usage.usd, fresh.available().usd) == (3, 9)


def test_recovery_settles_each_work_child_in_its_parent_execution(short_repo: pathlib.Path) -> None:
    """Neither parent observed the gap between $8 and $6."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    for owner, group, at, balance in (("first", "p1", 10, 10), ("second", "p2", 30, 6)):
        _resume(parent, owner)
        before = _tracker()
        _balance(before, at, balance)
        budget_events.emit_budget_update(before, event_log.EventSink(parent / "logs.jsonl").emit)
        child = _running_child(repo, parent, f"parent-{group}", owner=owner, work=True)
        meter = _tracker()
        _balance(meter, at, balance)
        _balance(meter, at + 10, balance - 2)
        budget_events.emit_budget_update(meter, event_log.EventSink(child / "logs.jsonl").emit)

    _resume(parent, "recovery")
    fresh = _tracker()
    _reconcile(repo, parent, fresh)
    usage = child_results.child_usage(parent)
    assert usage is not None
    assert (usage.usd, fresh.available().usd) == (4, 6)


def test_a_budget_row_keeps_live_and_recovered_balances_apart(short_repo: pathlib.Path) -> None:
    """The same append can confirm a live preflight and an interrupted child's balance."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    sink = event_log.EventSink(parent / "logs.jsonl")
    _resume(parent, "first")
    first = _tracker()
    _balance(first, 10, 10)
    budget_events.emit_budget_update(first, sink.emit)
    for group, at, dollars in (("parent-r1", 20, 8), ("parent-r2", 30, 7)):
        child = _running_child(repo, parent, group)
        meter = _tracker()
        _balance(meter, at, dollars)
        budget_events.emit_budget_update(meter, event_log.EventSink(child / "logs.jsonl").emit)

    _resume(parent, "second")
    second = _tracker()
    _balance(second, 40, 5)
    with pytest.raises(_Crash):
        _reconcile(repo, parent, second, stop_at="parent-r2")
    assert second.available().usd == 8

    _resume(parent, "third")
    fresh = _tracker()
    _reconcile(repo, parent, fresh)
    usage = child_results.child_usage(parent)
    assert usage is not None
    assert (usage.usd, fresh.available().usd) == (3, 9)


def test_a_recovered_reading_is_not_the_launchers_live_baseline(short_repo: pathlib.Path) -> None:
    """A parent that only settled an $8 reading has no live balance for its own child."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    sink = event_log.EventSink(parent / "logs.jsonl")
    _resume(parent, "first")
    first = _tracker()
    _balance(first, 10, 10)
    budget_events.emit_budget_update(first, sink.emit)
    for number, owner, balance in ((1, "first", 8), (2, "second", 6)):
        child = _running_child(repo, parent, f"parent-p{number}", owner=owner, work=True)
        meter = _tracker()
        _balance(meter, number * 20, balance)
        budget_events.emit_budget_update(meter, event_log.EventSink(child / "logs.jsonl").emit)
        _resume(parent, "second" if number == 1 else "third")
        fresh = _tracker()
        _reconcile(repo, parent, fresh)
        assert fresh.estimate_usd()[0] == (2 if number == 1 else 0)
    rows = [json.loads(line) for line in sink.path.read_text().splitlines()]
    assert [row["credit_origins"] for row in rows if row.get("credit_origins")] == [
        {"provider:p": {"0": 2}},
        {"provider:p": {"0": 3}},
    ]


@pytest.mark.parametrize("conflict", [False, True], ids=["recorded-series", "ambiguous"])
def test_recovery_respects_an_account_wide_origin(short_repo: pathlib.Path, conflict: bool) -> None:
    """The launching execution can have used another execution's series for one account."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    sink = event_log.EventSink(parent / "logs.jsonl")
    first = _tracker()
    _balance(first, 10, 10)
    _balance(first, 10, 50, provider="q")
    budget_events.emit_budget_update(first, sink.emit)

    _resume(parent, "second")
    second = _tracker()
    _balance(second, 20, 6, provider="q")
    if conflict:
        _balance(second, 20, 10)
    budget_events.emit_budget_update(second, sink.emit)
    # The scalar applies to p's whole account, including its $8 live reading after settlement.
    budget_children.mark_settled(first, ("parent-p1-l1",))
    for at, balance in ((30, 9), (40, 8)):
        _balance(first, at, balance)
        budget_events.emit_budget_update(
            first,
            lambda row: sink.emit(row.model_copy(update={"credit_origins": {"provider:p": 1}})),
        )
    child = _running_child(repo, parent, "parent-p2", owner="second", work=True)
    meter = _tracker()
    for provider in ("p", "q"):
        _balance(meter, 50, 6, provider=provider)
    budget_events.emit_budget_update(meter, event_log.EventSink(child / "logs.jsonl").emit)

    _resume(parent, "recovery")
    fresh = _tracker(2)
    if conflict:
        with pytest.raises(child_dispatch.DispatchRecordError, match=r"ambiguous.*parent-p2-l1"):
            _reconcile(repo, parent, fresh)
        assert not _records(parent)[0].child(child.name).settled
        return
    _reconcile(repo, parent, fresh)
    assert fresh.estimate_usd()[0] == 2
    with pytest.raises(agent6_budget.BudgetExceededError, match="USD budget exhausted"):
        fresh.check()


@pytest.mark.parametrize(("provider", "cap", "baseline"), [("p", 2.0, 5), ("q", 0.05, 0.05)])
def test_fresh_credit_cap_starts_at_the_first_live_balance(
    short_repo: pathlib.Path, provider: str, cap: float, baseline: float
) -> None:
    """Banked declines neither charge the first live balance nor dilute its next decline."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    _resume(parent, "first")
    child = _running_child(repo, parent, "parent-p1", work=True)
    meter = _tracker()
    _balance(meter, 10, 10)
    _balance(meter, 20, 8)
    budget_events.emit_budget_update(meter, event_log.EventSink(child / "logs.jsonl").emit)
    first = _tracker()
    budget_children.note_running(first, child.name, child_watch.running_usage(child))
    budget_events.emit_budget_update(first, event_log.EventSink(parent / "logs.jsonl").emit)

    _resume(parent, "recovery")
    fresh = _tracker(cap)
    _reconcile(repo, parent, fresh)
    _balance(fresh, 30, baseline, provider=provider)
    fresh.check()
    assert fresh.available().usd == cap
    _balance(fresh, 40, baseline - cap, provider=provider)
    with pytest.raises(agent6_budget.BudgetExceededError, match="USD budget exhausted"):
        fresh.check()
    assert fresh.available().usd == 0


def _ownerless_continuation(
    repo: pathlib.Path, parent: pathlib.Path, *, notice: bool = True
) -> pathlib.Path:
    _resume(parent, "first")
    child = _running_child(repo, parent, "parent-p1", work=True)
    (record,) = _records(parent)
    initial = child_dispatch.UsageRecord(usd=0)
    continued = child_dispatch.ContinuationRecord(
        sequence=1, instruction="finish", usage_before=initial
    )
    running = record.with_child(
        record.child(child.name).model_copy(update={"continuation": continued, "usage": initial})
    )
    path = child_dispatch.record_path(parent, record.identity)
    path.write_text(running.model_dump_json(exclude_unset=True))
    _resume(parent, "continuing")
    if notice:
        event_log.EventSink(parent / "logs.jsonl").emit(
            journal_operator.ParallelChildContinued(
                group=record.identity, child=child.name, sequence=1
            )
        )
    _resume(child, "continued-child")
    return child


@pytest.mark.parametrize("notice", [True, False], ids=["journaled", "unknown"])
def test_ownerless_continuation_needs_its_launch_execution(
    short_repo: pathlib.Path, notice: bool
) -> None:
    """An interrupted reconciliation did not start the continuation it has yet to settle."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    sink = event_log.EventSink(parent / "logs.jsonl")
    child = _ownerless_continuation(repo, parent, notice=notice)
    meter = _tracker()
    _balance(meter, 10, 10)
    _balance(meter, 20, 8)
    child_sink = event_log.EventSink(child / "logs.jsonl")
    budget_events.emit_budget_update(meter, child_sink.emit)
    before = _tracker()
    budget_children.note_running(before, child.name, child_watch.running_usage(child))
    budget_events.emit_budget_update(before, sink.emit)
    _balance(meter, 30, 7)
    budget_events.emit_budget_update(meter, child_sink.emit)

    _resume(parent, "interrupted-recovery")
    with pytest.raises(_Crash):
        _reconcile(repo, parent, _tracker(), stop_at="parent-p1")
    _resume(parent, "recovery")
    fresh = _tracker()
    if not notice:
        with pytest.raises(child_dispatch.DispatchRecordError, match="parent-p1-l1:1"):
            _reconcile(repo, parent, fresh)
        assert not _records(parent)[0].child(child.name).settled
        return
    _reconcile(repo, parent, fresh)
    usage = child_results.child_usage(parent)
    assert usage is not None
    assert (usage.usd, fresh.available().usd) == (3, 9)


@pytest.mark.parametrize(
    ("account", "origins", "remaining"),
    [
        ("provider:p", None, None),
        ("provider:p", {"provider:p": {0: 3}}, 0),
        ("provider:p", {}, 2),
        ("provider:q", None, 2),
    ],
    ids=["missing-origin", "launch-series", "live-series", "other-account"],
)
def test_ownerless_continuation_needs_the_series_of_a_later_settlement(
    short_repo: pathlib.Path,
    account: str,
    origins: credit_usage.Origins | None,
    remaining: int | None,
) -> None:
    """A sibling's $12 top-up can put the decline to $8 at the $4 cap."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    sink = event_log.EventSink(parent / "logs.jsonl")
    child = _ownerless_continuation(repo, parent)
    launch = _tracker()
    _balance(launch, 10, 10)
    budget_events.emit_budget_update(launch, sink.emit)
    meter = _tracker()
    _balance(meter, 30, 8)
    budget_events.emit_budget_update(meter, event_log.EventSink(child / "logs.jsonl").emit)

    _resume(parent, "interrupted-recovery")
    settlement = journal_model.BudgetUpdate(
        usd_total=0,
        settled_children=("parent-r1-l1",),
        credit_readings=(credit_usage.Reading(account, 20, 12),),
    )
    if origins is not None:
        settlement = settlement.model_copy(update={"credit_origins": origins})
    sink.emit(settlement)
    if account == "provider:q":
        live = credit_usage.Reading("provider:p", 40, 6)
        sink.emit(settlement.model_copy(update={"credit_readings": (live,)}))

    _resume(parent, "recovery")
    fresh = _tracker(4)
    if remaining is None:
        with pytest.raises(child_dispatch.DispatchRecordError, match="ambiguous") as refusal:
            _reconcile(repo, parent, fresh)
        for detail in ("parent-p1-l1:1", account, "settlement", "older version"):
            assert detail in str(refusal.value)
        assert not _records(parent)[0].child(child.name).settled
        assert "parent-p1-l1:1" not in fresh.snapshot().settled_children
        return
    _reconcile(repo, parent, fresh)
    assert _records(parent)[0].child(child.name).settled
    assert fresh.available().usd == remaining


def test_a_failed_record_write_launches_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record is the dispatch's precondition: an unwritable one refuses before any clone."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    calls: list[str] = []

    @child_env.blocking
    def spawner(children: Any, group: str, *, at: str | None = None) -> list[Any]:
        calls.append(group)
        return []

    def refuse(*_a: Any, **_k: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(child_dispatch, "write_record", refuse)
    provider = _provider()
    budget = _tracker()
    wf = _build_wf(
        repo,
        tmp_path / "run-abc",
        provider,
        steer_text="/parallel a",
        child_spawner=spawner,
        budget=budget,
    )
    wf.run("start")
    assert calls == []
    assert budget.available().usd == 10.0
    texts = [t for call in provider.call.call_args_list for t in _texts(call)]
    assert any("could not persist the dispatch record" in t and "disk full" in t for t in texts)


def _texts(call: Any) -> list[str]:
    messages = call.kwargs.get("messages") or call.args[0]
    out: list[str] = []
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content", [])
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "text":
                out.append(block["text"])
    return out


def _child_signal(
    child: pathlib.Path, monkeypatch: pytest.MonkeyPatch, signum: signal.Signals
) -> None:
    previous = signal.getsignal(signum)
    with monkeypatch.context() as patch:
        patch.setenv("AGENT6_CHILD", "1")
        restore = steer.stop_on_sigterm()
        try:
            assert callable(signal.getsignal(signum))
            with pytest.raises(KeyboardInterrupt) as stop:
                signal.raise_signal(signum)
            if signum == signal.SIGUSR1:
                # A second dying thread must not interrupt the journal write.
                signal.raise_signal(signum)
        finally:
            restore()
    assert signal.getsignal(signum) == previous
    execution_finish.journal_escape(
        event_log.EventSink(child / "logs.jsonl"), stop.value, execution_id="child", last_turn=1
    )


@pytest.mark.parametrize("requested", [False, True])
def test_child_sigterm_preserves_direct_and_requested_stops(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, requested: bool
) -> None:
    """A direct signal or a parent's explicit stop must not read as a parent exit."""
    if requested:
        assert ipc.request_stop(tmp_path, "child", now=True, by="parent")
    signum = signal.SIGUSR1 if requested and sys.platform == "linux" else signal.SIGTERM
    _child_signal(tmp_path, monkeypatch, signum)
    end = json.loads((tmp_path / "logs.jsonl").read_text())
    assert end.get("stopped_by", "") == ("parent" if requested else "")


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux PR_SET_PDEATHSIG")
@pytest.mark.parametrize("committed", [False, True])
def test_reparented_child_reports_what_stopped_it(
    short_repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, committed: bool
) -> None:
    """A parent's death left the resumed dispatch with a bare stop and no cause."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    child = _running_child(repo, parent, "parent-p1", work=True)
    ref = f"agent6/{child.name}"
    if committed:
        _make_branch(repo, ref, _head(repo), "work", short_repo / "wt")
    _child_signal(child, monkeypatch, signal.SIGUSR1)
    _resume(parent, "next")
    dispatcher, conversation = _reconcile(repo, parent, _tracker())
    rows = [json.loads(line) for line in (parent / "logs.jsonl").read_text().splitlines()]
    returned = next(row for row in rows if row["type"] == "parallel.returned")
    transcript = transcript_text.parallel_returned_body(returned)
    (line,) = child_work.roster(dispatcher)
    (listed,) = sessions_children.read_children(parent)
    listing_text = "\n".join(listed.lines(depth=1))
    notices = [block["text"] for msg in conversation.to_wire() for block in msg["content"]]
    assert returned["children"][0]["end"]["stopped_by"] == "parent_exit"
    cause = "stopped by the end of the execution that started it"
    held = f"imported ref: {ref}" if committed else "no commit imported"
    outcome = f"{cause}, not merged; {held}; last known input: unknown; last ran"
    assert f"child {child.name} {outcome}" in notices[0]
    assert f"{child.name}: {outcome}" in notices[1]
    assert outcome in line.line()
    for text in (transcript, listing_text):
        assert cause in text and "not merged" in text
        assert (ref if committed else "no commit imported") in text


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("cause", ["", "parent", "deadline", "budget", "parent_exit"])
def test_stopped_child_names_its_kept_clone(
    short_repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    cause: child_records.StoppedBy,
    committed: bool,
) -> None:
    """No imported commit did not mean no work: the clone held the child's edits."""
    if cause == "parent_exit" and sys.platform != "linux":
        pytest.skip("requires Linux PR_SET_PDEATHSIG")
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    child = _running_child(repo, parent, "parent-p1", work=True)
    cfg = child_env.config()
    clone = worktrees.place(cfg, repo, "parent-p1") / "child-1"
    with monkeypatch.context() as env:
        child_env.launch_worker(repo, clone, cfg, env)
    ref = f"agent6/{child.name}"
    if committed:
        _git(clone, "checkout", "-b", ref)
        (clone / "work").write_text("committed")
        _git(clone, "add", "work")
        _git(clone, "commit", "-m", "work")
    (clone / "pending").write_text("pending")
    if cause in ("parent", "deadline", "budget"):
        assert ipc.request_stop(child, "child", now=True, by=cause)
    signum = signal.SIGUSR1 if cause == "parent_exit" else signal.SIGTERM
    _child_signal(child, monkeypatch, signum)
    _resume(parent, "next")
    dispatcher, conversation = _reconcile(repo, parent, _tracker())
    rows = [json.loads(line) for line in (parent / "logs.jsonl").read_text().splitlines()]
    returned = next(row for row in rows if row["type"] == "parallel.returned")
    transcript = transcript_text.parallel_returned_body(returned)
    (listed,) = sessions_children.read_children(parent)
    (line,) = child_work.roster(dispatcher)
    notices = [block["text"] for msg in conversation.to_wire() for block in msg["content"]]
    assert (clone / "pending").read_text() == "pending"
    assert len(notices) >= 2
    if committed:
        assert f"imported ref: {ref}; clone kept at child exit: {clone}" in notices[0]
    for text in (transcript, "\n".join(listed.lines(depth=1)), line.line(), *notices):
        assert child_records.STOP_WORDS[cause] in text and "not merged" in text
        assert (ref if committed else "no commit imported") in text
        assert f"clone kept at child exit: {clone}" in text


@pytest.mark.parametrize("readable", [False, True])
def test_the_parents_model_is_told_the_kept_clone_only_where_its_commands_read_it(
    short_repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, readable: bool
) -> None:
    """Every notice named the clone, though the parent's jail did not show that folder.

    The operator's texts name the clone of their own machine, and stay as they are.
    """
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    child = _running_child(repo, parent, "parent-p1", work=True)
    cfg = child_env.config()
    clone = worktrees.place(cfg, repo, "parent-p1") / "child-1"
    with monkeypatch.context() as env:
        child_env.launch_worker(repo, clone, cfg, env)
    assert ipc.request_stop(child, "child", now=True, by="parent")
    _child_signal(child, monkeypatch, signal.SIGTERM)
    _resume(parent, "next")

    def continue_error(*_args: object, **_kwargs: object) -> str:
        return ""  # the record has no conversation to continue; the offer's text is the subject

    monkeypatch.setattr(child_resume, "continue_error", continue_error)
    dispatcher, conversation = _reconcile(repo, parent, _tracker(), commands_read=readable)
    rows = [json.loads(line) for line in (parent / "logs.jsonl").read_text().splitlines()]
    returned = next(row for row in rows if row["type"] == "parallel.returned")
    (listed,) = sessions_children.read_children(parent)
    (line,) = child_work.roster(dispatcher)
    (record,) = _records(parent)
    named = f"clone kept at child exit: {clone}"
    # The child's end, the dispatch's result, and the children this run can continue.
    notices = [block["text"] for msg in conversation.to_wire() for block in msg["content"]]
    assert len(notices) == 3
    for text in (*notices, line.line()):
        assert (named in text, str(clone) in text) == (readable, readable)
        assert "cannot read" not in text
    for text in (
        transcript_text.parallel_returned_body(returned),
        "\n".join(listed.lines(depth=1)),
        parallel_merge.rank_summary(record),
    ):
        assert named in text and "cannot read" not in text


def test_a_child_the_resumed_parent_stops_names_its_parent(
    short_repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recovery stopped a live child and recorded a bare `stopped`, naming no stopper."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    child = child_env.create_record(repo, "parent-p1-l1", parent="parent")

    def stopped(session_dir: pathlib.Path, **_kwargs: object) -> app_stop.StopOutcome:
        assert _kwargs["by_parent"] is True
        with (session_dir / "logs.jsonl").open("a", encoding="utf-8") as log:
            log.write(
                json.dumps(
                    {"type": "session.stop", "reason": "steer_abort", "stopped_by": "parent"}
                )
                + "\n"
            )
        return app_stop.StopOutcome(session_dir.name, True, "stopped", "stopped")

    def live(session_dir: pathlib.Path) -> bool:
        return session_dir == child

    monkeypatch.setattr(listing, "session_is_live", live)
    monkeypatch.setattr(app_stop, "stop_session", stopped)
    (res,) = child_results.recover_children(
        "parent-p1",
        [child.name],
        cfg=child_env.config(),
        origin=repo,
        record_state=paths.state_dir(repo),
    )
    assert (res.end.status, res.end.stopped_by) == ("stopped", "parent")
    assert res.end.words == "stopped on request"


def test_a_started_child_without_its_manifest_keeps_its_clone_in_recovery(
    short_repo: pathlib.Path,
) -> None:
    """A started child's missing manifest raised out of recovery and stopped the parent's resume."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    cfg = child_env.config()
    clone = worktrees.child_worktree_root(cfg, repo, "parent-p1") / "child-1"
    child_env.git(repo, "clone", "-q", str(repo), str(clone))
    record = child_env.create_record(repo, "parent-p1-l1", parent="parent")
    with (record / "logs.jsonl").open("a", encoding="utf-8") as log:
        log.write('{"type":"budget.update","usd_total":1.25}\n')
    (record / "manifest.json").unlink()
    (res,) = child_results.recover_children(
        "parent-p1",
        [record.name],
        cfg=cfg,
        origin=repo,
        record_state=paths.state_dir(repo),
    )
    # The end names the clone, and the error holds no path of it for a model that cannot read it.
    assert res.end.kept_clone == str(clone)
    assert res.import_error and str(clone) not in res.import_error
    assert res.usage is not None and res.usage.usd == 1.25
    assert (clone / ".git").is_dir()


@pytest.mark.parametrize("stage", ["clone", "launch", "prefix", "preflight", "manifest"])
def test_interrupted_launch_reports_the_reason_and_what_remains(
    short_repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """A child left its clone and launch directory behind a bare 'never started'."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    group = "parent-p1"
    sid = group + "-l1"
    child_dispatch.write_record(
        parent,
        child_dispatch.DispatchRecord(
            identity=group,
            source="operator",
            owner="first",
            turn=1,
            base=_head(repo),
            state="running",
            children=(
                child_dispatch.ChildRecord(session_id=sid, number=1, task="write", submitted=True),
            ),
        ),
        now=1,
    )
    cfg = child_env.config()
    clone = worktrees.place(cfg, repo, group) / "child-1"
    kept = [f"kept clone: {clone}"]
    if stage == "clone":
        clone.mkdir(parents=True)
    else:
        with monkeypatch.context() as env:
            launch, payload = child_env.launch_worker(repo, clone, cfg, env)
        kept.append(f"kept launch directory: {launch.parent}")
        assert payload.clone is not None
        payload.clone.state.mkdir()
        kept.append(f"kept state directory: {payload.clone.state}")
    if stage == "prefix":
        # The missing first id is a prefix of the tenth. Only an exact match is its record.
        child_env.create_record(repo, sid + "0", parent=parent.name)
    if stage in ("preflight", "manifest"):
        directory = child_env.create_record(repo, sid, parent=parent.name)
        if stage == "preflight":
            (directory / "manifest.json").unlink()
        (directory / "logs.jsonl").write_text('{"type":"approval.prompt"}\n{"type":')
        kept.append(f"kept session directory: {directory}")
    (clone / "untouched").write_text("preserve")
    _resume(parent, "next")
    dispatcher, conversation = _reconcile(repo, parent, _tracker())
    (record,) = _records(parent)
    (child,) = record.children
    assert child.end is not None and child.end.status == "never_started"
    assert child.settled and child.usage == child_dispatch.UsageRecord(
        usd=0.0, model_tokens=token_usage.ZERO
    )
    (listed,) = sessions_children.read_children(parent)
    (line,) = child_work.roster(dispatcher)
    notices = [block["text"] for msg in conversation.to_wire() for block in msg["content"]]
    reason = "never started: parent execution interrupted before the child reported its start"
    rows = [json.loads(line) for line in (parent / "logs.jsonl").read_text().splitlines()]
    returned = next(row for row in rows if row["type"] == "parallel.returned")
    transcript = transcript_text.parallel_returned_body(returned)
    assert f"never started  {sid}  {child.end.error}" in transcript
    assert len(notices) == 2
    for text in (
        child.end.words,
        record.message,
        "\n".join(listed.lines(depth=1)),
        line.line(),
        *notices,
    ):
        assert reason in text
        assert all(path in text for path in kept)
    assert (clone / "untouched").read_text() == "preserve"
    _, resumed = _reconcile(repo, parent, _tracker())
    assert not resumed.to_wire()


def _shown(parent: pathlib.Path) -> dict[str, str]:
    """Return each child's CLI headline, after checking the TUI and the web against it."""
    shown: dict[str, str] = {}
    rows = sessions_children.read_children(parent)
    web = wire.manifest_header(parent)["children"]
    for row, payload in zip(rows, web, strict=True):
        view = row.view
        state = f"{view.status_label}: {view.error}" if view.error else view.status_label
        assert f"  {state}  " in row.lines()[0]
        cells = [cell.plain for cell in dashboard_children.child_cells(view)]
        assert view.status_label in cells and view.error in cells[-1]
        assert (payload["status_label"], payload["error"]) == (view.status_label, view.error)
        shown[view.session_id] = f"{state} {budget_usage.format_usd(view.spend_usd or 0.0)}"
        assert not view.usd_partial
    return shown


def test_a_dead_parents_children_read_as_its_next_resume_records_them(
    short_repo: pathlib.Path,
) -> None:
    """`queued` and `starting` stayed on the card, and no one was left to start those children."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    ended = child_env.create_record(repo, "parent-p2-l1", parent="parent")
    with (ended / "logs.jsonl").open("a") as log:
        log.write('{"type":"session.stop","reason":"steer_abort"}\n')
    usage = child_dispatch.UsageRecord(usd=0.5, model_tokens=token_usage.ZERO)
    earlier = child_dispatch.ChildRecord(
        session_id=ended.name,
        number=1,
        task="continue",
        queue_order=4,
        submitted=True,
        end=child_records.ChildEnd("stopped", stopped_by="parent"),
        merge=child_records.ChildMerge("no_changes"),
        usage=usage,
        settled=True,
    )
    waiting = child_dispatch.ContinuationRecord(sequence=1, instruction="go", usage_before=usage)
    groups = {
        "parent-p1": tuple(
            child_dispatch.ChildRecord(
                session_id=f"parent-p1-l{n}", number=n, task="a", queue_order=n, submitted=n == 1
            )
            for n in (1, 2, 3)
        ),
        "parent-p2": (
            earlier.model_copy(
                update={
                    "continuation": waiting,
                    "queue_order": 5,
                    "submitted": False,
                    "prior": earlier,
                    "end": None,
                    "merge": None,
                    "settled": False,
                }
            ),
        ),
    }
    for group, children in groups.items():
        record = child_dispatch.DispatchRecord(
            identity=group,
            source="operator",
            owner="first",
            turn=1,
            base=_head(repo),
            state="running",
            children=children,
        )
        child_dispatch.write_record(parent, record, now=1)
    written = {p.name: p.read_bytes() for p in (parent / "dispatch").iterdir()}
    process.write_worker_pid(parent, os.getpid())
    assert [row.status for row in vm_children.children_of(parent)] == [
        "starting",
        "queued",
        "queued",
        "queued",
    ]

    process.clear_worker_pid(parent)
    before = _shown(parent)
    interrupted = "never started: parent execution interrupted"
    assert before == {
        "parent-p1-l1": f"{interrupted} before the child reported its start $0",
        "parent-p1-l2": f"{interrupted} $0",
        "parent-p1-l3": f"{interrupted} $0",
        "parent-p2-l1": "stopped on request · not merged; no commit imported $0.50",
    }
    assert "usage unknown" not in receipt.render(receipt.read_receipt(parent, repo))
    assert {p.name: p.read_bytes() for p in (parent / "dispatch").iterdir()} == written
    _resume(parent, "next")
    _reconcile(repo, parent, _tracker())
    assert _shown(parent) == before


@pytest.mark.parametrize(
    ("journal_rows", "worker", "continued", "status", "launched"),
    [
        ('{"type":"session.start","mode":"run"}\n', False, False, "dead", True),
        ('{"type":"approval.prompt"}\n', True, False, "starting", True),
        # Its parent's end reached it during setup: it journaled a stop and never a start.
        ('{"type":"session.stop","reason":"interrupted"}\n', False, False, "stopped", True),
        # The worker of its continuation never came: the session stands where it ended.
        (
            '{"type":"session.start","mode":"run"}\n{"type":"session.stop","reason":"steer_abort"}\n',
            False,
            True,
            "stopped",
            True,
        ),
        ('{"type":"approval.prompt"}\n', False, False, "never started", False),
        (None, False, True, "unreported", False),
    ],
    ids=[
        "started",
        "own-worker",
        "stopped-in-setup",
        "continuation-lost",
        "preflight-only",
        "continuation-and-session-lost",
    ],
)
def test_a_dead_parents_child_keeps_the_status_its_own_session_shows(
    short_repo: pathlib.Path,
    journal_rows: str | None,
    worker: bool,
    continued: bool,
    status: str,
    launched: bool,
) -> None:
    """Only a child that shows no sign of a run is one its dead parent never started."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    child = child_env.create_record(repo, "parent-p1-l1", parent="parent")
    if journal_rows is None:
        shutil.rmtree(child)
    else:
        (child / "logs.jsonl").write_text(journal_rows)
    if worker:
        process.write_worker_pid(child, os.getpid())
    record = child_dispatch.ChildRecord(
        session_id=child.name, number=1, task="a", queue_order=1, submitted=True
    )
    if continued:
        usage = child_dispatch.UsageRecord(usd=0.0)
        again = child_dispatch.ContinuationRecord(sequence=1, instruction="go", usage_before=usage)
        record = record.model_copy(update={"continuation": again})
    child_dispatch.write_record(
        parent,
        child_dispatch.DispatchRecord(
            identity="parent-p1",
            source="operator",
            owner="first",
            turn=1,
            base=_head(repo),
            state="running",
            children=(record,),
        ),
        now=1,
    )
    (row,) = vm_children.children_of(parent)
    assert (row.status, row.launched) == (status, launched)


def test_a_child_stopped_in_its_setup_reads_stopped_after_its_parents_resume(
    short_repo: pathlib.Path,
) -> None:
    """A child that journaled its stop and no start read `unreported` once a resume held its end."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    child = child_env.create_record(repo, "parent-p1-l1", parent="parent")
    (child / "logs.jsonl").write_text(
        '{"type":"session.stop","reason":"interrupted","stopped_by":"parent_exit"}\n'
    )
    record = child_dispatch.ChildRecord(
        session_id=child.name, number=1, task="a", queue_order=1, submitted=True
    )
    child_dispatch.write_record(
        parent,
        child_dispatch.DispatchRecord(
            identity="parent-p1",
            source="operator",
            owner="first",
            turn=1,
            base=_head(repo),
            state="running",
            children=(record,),
        ),
        now=1,
    )
    assert _shown(parent) == {child.name: "stopped by the end of the execution that started it $0"}
    _resume(parent, "next")
    _reconcile(repo, parent, _tracker())
    # The roster of `agent6 sessions show`, checked against the TUI's and the web's.
    assert _shown(parent) == {
        child.name: "stopped by the end of the execution that started it"
        " \N{MIDDLE DOT} not merged; no commit imported $0"
    }


def test_an_unreadable_journal_is_no_sign_that_a_child_never_started(
    short_repo: pathlib.Path,
) -> None:
    """The roster of a dead parent raised on a child's journal it could not read."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    child = _running_child(repo, parent, "parent-p1", work=True)
    (child / "logs.jsonl").unlink()
    (child / "logs.jsonl").mkdir()
    (row,) = vm_children.children_of(parent)
    assert row.end is None and row.status not in ("never started", "starting")


def test_a_crash_before_launch_resumes_to_nothing_ran(tmp_path: pathlib.Path) -> None:
    """A record written before the launch survives the crash; the resume closes it: nothing ran."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    session_dir = tmp_path / "run-abc"

    @child_env.blocking
    def crashing(children: Any, group: str, *, at: str | None = None) -> list[Any]:
        raise _Crash

    budget = _tracker()
    with pytest.raises(_Crash):
        _build_wf(
            repo,
            session_dir,
            _provider(),
            steer_text="/parallel 2 -- a",
            child_spawner=crashing,
            budget=budget,
        ).run("start")
    (record,) = _records(session_dir)
    assert record.state == "running"  # written before the launch was attempted
    assert [c.session_id for c in record.children] == ["run-abc-p1-l1", "run-abc-p1-l2"]
    assert budget.available().usd == 10.0  # no child holds a share of it

    seen: list[tuple[str, Sequence[str]]] = []

    def recoverer(group: str, ids: Sequence[str]) -> list[child_records.ChildResult]:
        seen.append((group, tuple(ids)))
        return []

    provider2 = _provider()
    budget2 = _tracker()
    wf2 = _build_wf(repo, session_dir, provider2, child_recoverer=recoverer, budget=budget2)
    wf2.resume()
    assert seen == [("run-abc-p1", ("run-abc-p1-l1", "run-abc-p1-l2"))]
    assert isinstance(wf2.events, _Events)
    assert wf2.events.of("parallel.returned") == [
        {"group": "run-abc-p1", "source": "operator", "children": []}
    ]
    (record,) = _records(session_dir)
    assert record.state == "complete" and record.delivered
    assert "nothing ran" in record.message
    assert all(c.end and "parent execution interrupted" in c.end.error for c in record.children)
    assert budget2.available().usd == 10.0
    assert any("nothing ran" in t for t in _first_call_texts(provider2))
    # A third execution has nothing left to reconcile and delivers nothing again.
    provider3 = _provider()
    _build_wf(repo, session_dir, provider3, child_recoverer=recoverer, budget=_tracker()).resume()
    assert len(seen) == 1
    assert sum("nothing ran" in t for t in _first_call_texts(provider3)) == 1  # history, once


def test_a_crash_after_one_child_started_recovers_it_once(tmp_path: pathlib.Path) -> None:
    """The child that finished merges once and is settled once; the one that never ran reads so."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    session_dir = tmp_path / "run-abc"
    base = _head(repo)
    tip = _make_branch(repo, "agent6/run-abc-p1-l1", base, "child1.txt", tmp_path / "wt1")

    @child_env.blocking
    def crashing(children: Any, group: str, *, at: str | None = None) -> list[Any]:
        raise _Crash

    with pytest.raises(_Crash):
        _build_wf(
            repo,
            session_dir,
            _provider(),
            steer_text="/parallel 2 -- a",
            child_spawner=crashing,
            budget=_tracker(),
        ).run("start")

    recovered: list[str] = []

    def recoverer(group: str, ids: Sequence[str]) -> list[child_records.ChildResult]:
        recovered.append(group)
        return [
            _child_result(ids[0], tmp_path / "w1", branch="agent6/run-abc-p1-l1", tip=tip, usd=1.5),
        ]

    provider2 = _provider()
    budget2 = _tracker()
    _build_wf(repo, session_dir, provider2, child_recoverer=recoverer, budget=budget2).resume()
    log = _git(repo, "log", "--oneline", "refs/agent6/parent")
    assert log.count("run-abc-p1-l1 work") == 1, log
    (record,) = _records(session_dir)
    assert record.state == "complete"
    l1, l2 = record.children
    assert l1.merge is not None and l1.merge.status == "merged" and l1.settled
    assert l2.end and l2.end.status == "never_started" and l2.settled
    assert "parent execution interrupted" in l2.end.error
    assert l2.merge == child_records.ChildMerge("no_changes")
    assert l2.usage == child_dispatch.UsageRecord(usd=0.0, model_tokens=token_usage.ZERO)
    assert budget2.estimate_usd()[0] == pytest.approx(1.5)
    assert budget2.available().usd == pytest.approx(8.5)
    texts = _first_call_texts(provider2)
    assert any("merged into parent chain at" in t and "never started" in t for t in texts)
    next_meter = _tracker()
    _build_wf(repo, session_dir, _provider(), child_recoverer=recoverer, budget=next_meter).resume()
    assert recovered == [record.identity]
    assert next_meter.estimate_usd()[0] == 0


def test_a_merge_committed_before_the_record_is_not_merged_twice(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash between the merge and the record's write: the resume finds the merge, records it."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    session_dir = tmp_path / "run-abc"
    base = _head(repo)
    tips: dict[str, str] = {}

    @child_env.blocking
    def spawner(children: Any, group: str, *, at: str | None = None) -> list[Any]:
        out = []
        for i in range(1, len(children) + 1):
            sid = f"run-abc-{group}-l{i}"
            tips[sid] = _make_branch(
                repo, f"agent6/{sid}", base, f"child{i}.txt", tmp_path / f"wt{i}"
            )
            out.append(
                _child_result(
                    sid, tmp_path / f"w{i}", branch=f"agent6/{sid}", tip=tips[sid], usd=1.0
                )
            )
        return out

    real_write = child_dispatch.write_record
    writes: list[str] = []

    def crash_after_first_merge(session_dir: pathlib.Path, record: Any, *, now: float) -> None:
        writes.append(record.state)
        if record.state == "merging" and record.children[0].merge is not None:
            raise _Crash  # the merge is on the chain, the record is not
        real_write(session_dir, record, now=now)

    monkeypatch.setattr(child_dispatch, "write_record", crash_after_first_merge)
    with pytest.raises(_Crash):
        _build_wf(
            repo,
            session_dir,
            _provider(),
            steer_text="/parallel a",
            child_spawner=spawner,
            budget=_tracker(),
        ).run("start")
    monkeypatch.setattr(child_dispatch, "write_record", real_write)
    log = _git(repo, "log", "--oneline", "refs/agent6/parent")
    assert log.count("run-abc-p1-l1 work") == 1, log

    def recoverer(group: str, ids: Sequence[str]) -> list[child_records.ChildResult]:
        return [
            _child_result(sid, tmp_path / f"w{i}", branch=f"agent6/{sid}", tip=tips[sid], usd=1.0)
            for i, sid in enumerate(ids, start=1)
        ]

    budget2 = _tracker()
    _build_wf(repo, session_dir, _provider(), child_recoverer=recoverer, budget=budget2).resume()
    log = _git(repo, "log", "--oneline", "refs/agent6/parent")
    assert log.count("run-abc-p1-l1 work") == 1, log
    (record,) = _records(session_dir)
    assert record.state == "complete"
    assert all(
        c.merge is not None and c.merge.status == "merged" and c.settled for c in record.children
    )
    # The first execution settled the child; settled usage stays with it.
    assert budget2.estimate_usd()[0] == pytest.approx(0.0)
    assert budget2.available().usd == 10.0


@pytest.mark.parametrize("work", [False, True], ids=["panel", "work"])
def test_recovering_unknown_usage_does_not_return_a_completed_group_again(
    short_repo: pathlib.Path, work: bool
) -> None:
    """Recovery can charge a child without replacing its group's launch diagnostic."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    child = _running_child(repo, parent, "parent-p1", work=work)
    (running,) = _records(parent)
    absent = child_dispatch.ChildRecord(session_id="parent-p1-l2", number=2, task="audit")
    running = running.model_copy(update={"children": (*running.children, absent)})
    dispatcher = child_env.dispatcher(repo, parent, child_env.config(), _tracker())
    failed = dispatcher.failed_launch(running, OSError("launch refused"), submitted={child.name})
    with (child / "logs.jsonl").open("a") as log:
        log.write('{"type":"budget.update","usd_total":0.5}\n')
        log.write('{"type":"session.stop","reason":"answered"}\n')
    _resume(parent, "next")
    meter = _tracker()
    for _ in range(2):
        _reconcile(repo, parent, meter)
    rows = [json.loads(line) for line in (parent / "logs.jsonl").read_text().splitlines()]
    assert len([row for row in rows if row["type"] == "parallel.returned"]) == 1
    (record,) = _records(parent)
    assert record.state == "complete" and record.delivered and record.message == failed.message
    done, missing = record.children
    assert done.merge is missing.merge is None
    assert done.settled and done.usage is not None and done.usage.usd == 0.5
    assert missing.settled
    assert missing.usage == child_dispatch.UsageRecord(usd=0.0, model_tokens=token_usage.ZERO)
    assert meter.estimate_usd()[0] == 0.5
    (child / "logs.jsonl").unlink()
    charged, refused = wire.manifest_header(parent)["children"]
    # Recovery recorded the end of the child that ran; no merge step ran for the group.
    assert (charged["status_label"], charged["end"]["status"], charged["spend_usd"]) == (
        "unreported",
        "finished",
        0.5,
    )
    assert not charged["launched"] and charged["merge"] is None and charged["error"] == ""
    assert (refused["status"], refused["error"]) == ("never started", "launch refused")
    assert refused["end"] == {
        "status": "never_started",
        "stopped_by": "",
        "error": "launch refused",
        "ref": "",
        "kept_clone": "",
        "commits": 0,
        "uncommitted_files": 0,
        "context": {"tokens": None, "last_run_at": None},
    }


def test_a_missing_start_does_not_erase_a_childs_usage(short_repo: pathlib.Path) -> None:
    """A damaged first row does not turn a journal with spend into an unstarted launch."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    child = _running_child(repo, parent, "parent-p1", work=True)
    (child / "logs.jsonl").write_text('broken\n{"type":"budget.update","usd_total":0.5}\n')
    _resume(parent, "next")
    meter = _tracker()
    _reconcile(repo, parent, meter)
    assert meter.estimate_usd()[0] == 0.5


def test_completed_record_needs_evidence_of_nonstart_to_charge_zero(
    short_repo: pathlib.Path,
) -> None:
    """A missing result on resume is not proof that a submitted child used nothing."""
    repo = short_repo / "repo"
    child_env.init_repo(repo)
    parent = child_env.create_record(repo, "parent")
    record = child_dispatch.DispatchRecord(
        identity="parent-p1",
        source="operator",
        owner="first",
        turn=1,
        base="",
        state="complete",
        delivered=True,
        children=tuple(
            child_dispatch.ChildRecord(
                session_id=f"parent-p1-l{i}",
                number=i,
                task="audit",
                end=end,
                merge=child_records.ChildMerge("no_changes"),
            )
            for i, end in enumerate(
                (
                    child_records.ChildEnd("never_started"),
                    child_records.ChildEnd("failed", error="its watch failed"),
                ),
                1,
            )
        ),
    )
    child_dispatch.write_record(parent, record, now=1)
    # A leftover clone with a lost journal cannot overturn a recorded failure.
    (worktrees.place(child_env.config(), repo, record.identity) / "child-2").mkdir(parents=True)
    _reconcile(repo, parent, _tracker())
    (completed,) = _records(parent)
    unstarted, lost = completed.children
    assert unstarted.settled and unstarted.usage == child_dispatch.UsageRecord(
        usd=0.0, model_tokens=token_usage.ZERO
    )
    assert lost.end == record.children[1].end
    assert not lost.settled and lost.usage is None


def test_a_result_completed_but_undelivered_is_delivered_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    session_dir = tmp_path / "run-abc"
    base = _head(repo)

    @child_env.blocking
    def spawner(children: Any, group: str, *, at: str | None = None) -> list[Any]:
        sid = f"run-abc-{group}-l1"
        tip = _make_branch(repo, f"agent6/{sid}", base, "child1.txt", tmp_path / "wt1")
        return [_child_result(sid, tmp_path / "w1", branch=f"agent6/{sid}", tip=tip, usd=1.0)]

    real_deliver = parallel_dispatch.ParallelDispatcher.deliver

    def crash_before_delivery(self: Any, *a: Any, **k: Any) -> None:
        raise _Crash

    monkeypatch.setattr(parallel_dispatch.ParallelDispatcher, "deliver", crash_before_delivery)
    with pytest.raises(_Crash):
        _build_wf(
            repo,
            session_dir,
            _provider(),
            steer_text="/parallel a",
            child_spawner=spawner,
            budget=_tracker(),
        ).run("start")
    monkeypatch.setattr(parallel_dispatch.ParallelDispatcher, "deliver", real_deliver)
    (record,) = _records(session_dir)
    assert record.state == "complete" and not record.delivered
    provider2 = _provider()
    _build_wf(
        repo, session_dir, provider2, child_recoverer=_no_children, budget=_tracker()
    ).resume()
    assert sum("merged into parent chain at" in t for t in _first_call_texts(provider2)) == 1
    (record,) = _records(session_dir)
    assert record.delivered
    assert _git(repo, "log", "--oneline", "refs/agent6/parent").count("run-abc-p1-l1 work") == 1


def test_child_spend_exhausts_the_parent_before_its_next_call(tmp_path: pathlib.Path) -> None:
    """A child that spent past the parent's cap stops the parent at its next provider call."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    session_dir = tmp_path / "run-abc"
    base = _head(repo)
    tip = _make_branch(repo, "agent6/run-abc-p1-l1", base, "child1.txt", tmp_path / "wt1")

    @child_env.blocking
    def crashing(children: Any, group: str, *, at: str | None = None) -> list[Any]:
        raise _Crash

    with pytest.raises(_Crash):
        _build_wf(
            repo,
            session_dir,
            _provider(),
            steer_text="/parallel a",
            child_spawner=crashing,
            budget=_tracker(),
        ).run("start")

    def recoverer(group: str, ids: Sequence[str]) -> list[child_records.ChildResult]:
        return [
            _child_result(ids[0], tmp_path / "w1", branch="agent6/run-abc-p1-l1", tip=tip, usd=50.0)
        ]

    budget2 = _tracker()
    result = _build_wf(
        repo, session_dir, _provider(), child_recoverer=recoverer, budget=budget2
    ).resume()
    assert result.reason == "budget_exhausted"
    assert budget2.estimate_usd()[0] == pytest.approx(50.0)


def test_a_fresh_dispatch_records_every_boundary(tmp_path: pathlib.Path) -> None:
    """An uninterrupted dispatch leaves a complete, delivered record with merges, usage and refs."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    session_dir = tmp_path / "run-abc"
    base = _head(repo)

    ceilings: list[float] = []

    @child_env.blocking
    def spawner(children: Any, group: str, *, at: str | None = None) -> list[Any]:
        out = []
        ceilings.extend(child.allowance.usd for child in children)
        for i in range(1, len(children) + 1):
            sid = f"run-abc-{group}-l{i}"
            tip = _make_branch(repo, f"agent6/{sid}", base, f"child{i}.txt", tmp_path / f"wt{i}")
            out.append(
                _child_result(sid, tmp_path / f"w{i}", branch=f"agent6/{sid}", tip=tip, usd=0.5)
            )
        return out

    budget = _tracker()
    events_wf = _build_wf(
        repo,
        session_dir,
        _provider(),
        steer_text="/parallel a\n/parallel b",
        child_spawner=spawner,
        budget=budget,
    )
    logs: list[str] = []
    events_wf.logger = logs.append
    events_wf.run("start")
    first, second = _records(session_dir)
    assert ceilings == [10.0, 9.5]  # each child starts under all the run has left
    for record in (first, second):
        assert record.state == "complete" and record.delivered
        assert f"[agent6] PARALLEL: dispatching group {record.identity} (1 child)" in logs
        assert record.owner and record.source == "operator" and record.base == base
        (entry,) = record.children
        assert entry.merge is not None and entry.merge.status == "merged" and entry.reported
        assert entry.usage == child_dispatch.UsageRecord(usd=0.5) and entry.settled
    # The second task merged onto the first's merge: in the order written.
    assert first.children[0].merge is not None and second.children[0].merge is not None
    first_sha, second_sha = first.children[0].merge.sha, second.children[0].merge.sha
    assert _git(repo, "rev-parse", f"{second_sha}^1") == first_sha
    assert budget.estimate_usd()[0] == pytest.approx(1.0)
    assert budget.available().usd == pytest.approx(9.0)
    stored = json.loads(child_dispatch.record_path(session_dir, "run-abc-p1").read_text())
    assert stored["version"] == child_dispatch.RECORD_VERSION
    assert stored["children"][0]["detached"] is False
    assert stored["children"][0]["merge"]["status"] == "merged"
    assert stored["children"][0]["merge"]["sha"] == first.children[0].merge.sha
    assert (stored["merge_policy"], stored["spec"], stored["node_id"]) == ("merge", "", None)
    assert "segments" not in stored


def test_one_notice_holds_both_lists_and_a_merged_child_is_in_neither(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The children that can go on come first; the reason is kept with the record."""
    names = ("can", "cannot", "merged", "gone", "unstarted")
    for name in names[:-1]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "loop_state.json").write_text("{}")
    told: dict[str, str] = {}
    said: list[str] = []

    def child(name: str) -> Any:
        def copied(update: dict[str, str]) -> Any:
            told[name] = update["continue_error"]
            return name

        end = types.SimpleNamespace(ref=name)
        facts = {"session_id": name, "merge": name, "settled": True, "usage": 1, "returned": name}
        return types.SimpleNamespace(**facts, end=end, model_copy=copied)

    def place(_name: str) -> str:
        return ""

    def record_copy(update: dict[str, Any]) -> Any:
        return update

    record: Any = types.SimpleNamespace(
        source="model", state="complete", identity="g", children=tuple(map(child, names))
    )
    record.place, record.model_copy = place, record_copy

    def reason(_group: str, asked: Any) -> str:
        return "" if asked.session_id == "can" else "why"

    def records(_dir: pathlib.Path) -> tuple[Any, ...]:
        return (record,)

    def pending(_child: Any) -> bool:
        return False

    def merged(_dispatcher: Any, _record: Any, asked: Any) -> bool:
        return asked.session_id == "merged"

    def words(returned: str, *_a: object) -> str:
        return f"{returned} words"

    def tip(_root: pathlib.Path, ref: str) -> str | None:
        return None if ref == "gone" else "tip"

    def offered() -> bool:
        return True

    dispatcher: Any = types.SimpleNamespace(
        session_dir=tmp_path / "boss",
        chain=types.SimpleNamespace(root=tmp_path),
        commands_read=None,
        steers_children=offered,
        write=print,
        child_continue_error=reason,
    )
    monkeypatch.setattr(child_dispatch, "read_records", records)
    monkeypatch.setattr(parallel_recovery.child_merge, "pending", pending)
    monkeypatch.setattr(parallel_recovery.child_continue, "already_merged", merged)
    monkeypatch.setattr(parallel_recovery.parallel_merge, "merge_words", words)
    monkeypatch.setattr(parallel_recovery.ref_read, "chain_tip", tip)
    conversation: Any = types.SimpleNamespace(notice=said.append)
    parallel_recovery._tell_continuable(dispatcher, conversation)
    (notice,) = said
    assert (
        "children this run can continue with steer_child:\n  - can: can words\n"
        "children this run cannot continue with steer_child:\n  - cannot: cannot words. Reason: why"
    ) in notice
    assert not any(f"- {name}:" in notice for name in names[2:])
    assert told == dict.fromkeys(names, "") | {"cannot": "why"}
