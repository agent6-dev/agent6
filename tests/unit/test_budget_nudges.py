# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The before-call budget notices.

A planner gets one finish directive on a low budget or too many turns. The budget line states
the date, the turn, the minutes and what the execution has used of each cap, before each worker
call.
"""

from __future__ import annotations

import dataclasses
import datetime
import math
import pathlib
import re
from typing import Any, override
from unittest import mock

import pytest

from agent6 import budget, budget_children, budget_usage, kinds, media
from agent6.config import provider_config
from agent6.harness import (
    guards,
    loop_conversation,
    loop_drive,
    loop_opening,
    loop_prepare,
    loop_state,
    nudges,
    operator_bridge,
)
from agent6.harness.compaction import window as compaction_window
from agent6.prompts import notices, review
from agent6.providers import provider_types
from agent6.sessions import ipc, journal_context
from agent6.tools import results
from agent6.ui import directive_actions
from tests import harness_env, price_env
from tests.unit import test_harness
from tests.unit.turn_context import turn_context

_PLAN_ROUTE = kinds.ModelRoute("chatgpt", "gpt-test")
_KNOWN = media.InputCapabilities(kinds.ModelRoute("anthropic", "claude-sonnet-4-6"))
_UNKNOWN = media.InputCapabilities(_PLAN_ROUTE)
_RESETS_AT = 4_000_000_000.0


class _Clock:
    """The local date and the monotonic clock an execution reads, moved by the test."""

    def __init__(self) -> None:
        self.today = datetime.date(2026, 12, 23)
        self.seconds = 1000.0

    def date(self) -> datetime.date:
        return self.today

    def monotonic(self) -> float:
        return self.seconds


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    """Replace the date and the clock, so a whole line can be compared."""
    clock = _Clock()
    monkeypatch.setattr(guards, "time", clock)
    monkeypatch.setattr(loop_prepare, "datetime", mock.Mock(date=mock.Mock(today=clock.date)))
    return clock


def _line(turn: int | str, *meters: str, day: str = "2026-12-23", minutes: int = 0) -> str:
    """The whole budget line: the date, the turn and the minutes, then the meters given."""
    parts = "; ".join((f"date={day}", f"turn={turn}", f"elapsed={minutes} min", *meters))
    return f'<harness topic="budget">this execution: {parts}</harness>'


def _state() -> loop_state.LoopState:
    return loop_state.LoopState(original_task="t", tool_calls=0)


def test_the_planner_is_told_once_on_a_low_budget_or_too_many_turns() -> None:
    low = turn_context(mode="plan", budget_remaining=lambda: nudges.PLAN_BUDGET_NUDGE_BELOW)
    state = _state()
    nudge = guards.plan_budget_nudge(state, low)
    assert nudge is not None and nudge.text == (
        '<harness topic="finish">finish_planning has not been called, with 35% of the budget left; '
        "the loop halts when a cap is crossed, and the plan exists only once finish_planning "
        "writes it.</harness>"
    )
    assert nudge.event == journal_context.NudgePlanFinish(
        turn=1, budget_remaining=nudges.PLAN_BUDGET_NUDGE_BELOW
    )
    assert nudge.log == "LOOP: plan finish-nudge at turn 1 (turns=False, low_budget=True)"
    assert guards.plan_budget_nudge(state, low) is None

    late = turn_context(mode="plan", turn=nudges.PLAN_NUDGE_AFTER_TURNS + 4, execution_start=5)
    nudge = guards.plan_budget_nudge(_state(), late)
    assert nudge is not None and "turns=True, low_budget=False" in nudge.log
    early = turn_context(mode="plan", turn=nudges.PLAN_NUDGE_AFTER_TURNS, execution_start=2)
    assert guards.plan_budget_nudge(_state(), early) is None
    assert guards.plan_budget_nudge(_state(), turn_context(budget_remaining=lambda: 0.1)) is None


def test_plan_finish_notice_reports_completed_turns_and_the_budget_reading() -> None:
    ctx = turn_context(mode="plan", turn=20, execution_start=6, budget_remaining=lambda: 0.3)
    nudge = guards.plan_budget_nudge(_state(), ctx)
    assert nudge is not None
    assert nudge.text == (
        '<harness topic="finish">finish_planning has not been called'
        " after 14 turns, with 30% of the "
        "budget left; the loop halts when a cap is crossed, and the plan exists only once "
        "finish_planning writes it.</harness>"
    )
    no_budget = turn_context(mode="plan", turn=18, execution_start=6)
    nudge = guards.plan_budget_nudge(_state(), no_budget)
    assert nudge is not None
    assert nudge.text == (
        '<harness topic="finish">finish_planning has not been called after 12 turns; '
        "the plan exists only once finish_planning writes it.</harness>"
    )


def _tracker(
    *, max_usd: float = -1, max_tokens_fallback: int = -1, max_plan_points: float = -1
) -> budget.BudgetTracker:
    return budget.BudgetTracker(
        max_usd=max_usd, max_tokens_fallback=max_tokens_fallback, max_plan_points=max_plan_points
    )


def _record(tracker: budget.BudgetTracker, route: kinds.ModelRoute, **usage: Any) -> None:
    tracker.record(
        route=route,
        input_tokens=500,
        output_tokens=100,
        cache_read_tokens=0,
        cache_write_tokens=0,
        **usage,
    )


def _plan_reading(used_percent: float) -> budget_usage.PlanUsage:
    return budget_usage.PlanUsage.single(used_percent, 300, _RESETS_AT)


def _budget_lines(messages: list[dict[str, Any]]) -> list[str]:
    """The budget lines in one call's messages, oldest first."""
    return [
        block["text"]
        for message in messages
        if message["role"] == "user"
        for block in message["content"]
        if block.get("text", "").startswith('<harness topic="budget">')
    ]


def _marked_blocks(messages: list[dict[str, Any]]) -> list[str]:
    """What each cache-marked block of one call holds: a result's call id, or a notice's text."""
    return [
        block.get("tool_use_id") or block["text"]
        for message in messages
        if message["role"] == "user"
        for block in message["content"]
        if "cache_control" in block
    ]


class _PlanMeteredWorker:
    """A scripted worker whose every reply carries the account's next plan reading."""

    def __init__(self, tracker: budget.BudgetTracker, readings: list[float]) -> None:
        self._tracker = tracker
        self._readings = readings
        self.systems: list[str] = []
        self.prefix_chars: list[int] = []
        self.requests: list[list[dict[str, Any]]] = []
        self.lines: list[list[str]] = []
        self.marked: list[list[str]] = []
        self.opened: list[str] = []

    def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
        self.systems.append(kwargs["system"])
        self.prefix_chars.append(
            compaction_window.request_prefix_chars(kwargs["system"], kwargs["tools"])
        )
        self.requests.append(kwargs["messages"])
        self.lines.append(_budget_lines(kwargs["messages"]))
        self.marked.append(_marked_blocks(kwargs["messages"]))
        self.opened.append(kwargs["messages"][0]["content"][0]["text"])
        turn = len(self.lines)
        if turn > len(self._readings):
            return test_harness._tool_resp("finish_session", {"summary": "done"}, tool_id="done")
        _record(self._tracker, _PLAN_ROUTE, plan_usage=_plan_reading(self._readings[turn - 1]))
        reply = test_harness._tool_resp("read_file", {"path": f"d{turn}"}, tool_id=f"list-{turn}")
        if isinstance(kwargs.get("compaction"), provider_types.ClearToolResults):
            return dataclasses.replace(reply, input_tokens=40_000, tool_results_cleared=1)
        return dataclasses.replace(
            reply, input_tokens=2000, cache_read_tokens=75_000, cache_write_tokens=5000
        )


class _Dispatcher(test_harness._StubDispatcher):
    def dispatch(
        self, name: str, raw_input: dict[str, Any], *, origin: object = None
    ) -> results.ToolResult:
        del name, raw_input, origin
        return results.RawResult({"ok": True})


def _drive(
    tmp_path: pathlib.Path,
    tracker: budget.BudgetTracker,
    readings: list[float],
    *,
    ends: str = "finish_session",
    **kw: Any,
) -> _PlanMeteredWorker:
    worker = _PlanMeteredWorker(tracker, readings)
    kw.setdefault("dispatcher", _Dispatcher())
    wf = test_harness._wf(root=tmp_path, provider=worker, budget=tracker, **kw)
    task = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nfix"}]}]
    result = loop_drive.drive_loop(
        wf,
        system="SYSTEM",
        conversation=loop_conversation.Conversation.from_wire(task),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="fix",
    )
    assert result.reason == ends
    return worker


def test_each_call_reads_the_plan_points_the_execution_has_moved(tmp_path: pathlib.Path) -> None:
    """A run capped at 95 plan points was told to stop at 55 and could not read the meter.

    Each call's messages state the movement the tracker holds, the figure `sessions show`
    prints; the system prompt stays the same bytes.
    """
    tracker = _tracker(max_plan_points=95)
    tracker.record_plan_preflight(_PLAN_ROUTE.provider, _plan_reading(10))
    worker = _drive(tmp_path, tracker, [18, 64, 65, 65])

    moved = (0, 8, 54, 55, 55)  # the last reading moved nothing
    lines = [
        _line(turn, f"plan moved={points}/95pt (chatgpt, 5-hour window)")
        for turn, points in enumerate(moved, 1)
    ]
    assert worker.lines == [lines[:turn] for turn in range(1, 6)]
    assert worker.systems == ["SYSTEM"] * 5
    assert tracker.snapshot().plan_observed_points == 55


def test_a_low_budget_plain_run_reads_only_its_meter(tmp_path: pathlib.Path) -> None:
    tracker = _tracker(max_plan_points=1.25)
    tracker.record_plan_preflight(_PLAN_ROUTE.provider, _plan_reading(10))
    worker = _drive(tmp_path, tracker, [11, 11])
    assert worker.lines[-1] == [
        _line(turn, f"plan moved={points}/1.25pt (chatgpt, 5-hour window)")
        for turn, points in enumerate((0, 1, 1), 1)
    ]


def test_the_budget_line_takes_no_cache_mark_from_the_turns_results(
    tmp_path: pathlib.Path,
) -> None:
    """A roll onto the line would drop the previous call's mark, the prefix that call cached."""
    worker = _drive(tmp_path, _tracker(), [18, 64], max_turns=7)
    assert worker.marked == [
        ["TASK:\nfix"],
        ["TASK:\nfix", "list-1"],
        ["list-1", "list-2"],
    ]


def test_context_counts_the_last_whole_input_only_for_a_known_window(
    tmp_path: pathlib.Path,
) -> None:
    """Cached reads and writes fill the window. Neither output nor cumulative spend does."""
    known = _drive(tmp_path, _tracker(), [18, 64], max_turns=7, media_input=_KNOWN)
    unknown = _drive(tmp_path, _tracker(), [18, 64], max_turns=7, media_input=_UNKNOWN)
    for turn in (2, 3):
        assert unknown.lines[turn - 1][-1] == _line(f"{turn}/7")
        assert known.lines[turn - 1][-1] == _line(
            f"{turn}/7", "last worker request input tokens=82000/200000 (41%)"
        )
    assert known.systems == unknown.systems
    assert known.marked == unknown.marked
    assert known.requests[0][:-1] == unknown.requests[0][:-1]
    assert known.requests[1][: len(known.requests[0])] == known.requests[0]
    assert known.lines[2][:-1] == known.lines[1]


def test_context_counts_the_last_of_a_replys_two_requests(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reply's counts add up its requests, but the window holds the last request's input alone."""
    call = _PlanMeteredWorker.call

    def two_requests(self: _PlanMeteredWorker, **kwargs: Any) -> provider_types.ProviderResponse:
        return dataclasses.replace(call(self, **kwargs), last_prompt_tokens=42_000)

    monkeypatch.setattr(_PlanMeteredWorker, "call", two_requests)
    worker = _drive(tmp_path, _tracker(), [18], media_input=_KNOWN)
    assert worker.lines[1][-1] == _line(2, "last worker request input tokens=42000/200000 (21%)")


def test_context_counts_against_the_window_of_the_price_list(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A GPT model on the OpenAI API read no context use, since OpenAI lists no window."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    price_env.write_list({"openai/gpt-x": [1, 2]}, windows={"openai/gpt-x": 1_050_000})
    config = test_harness._wf().parts.config
    monkeypatch.setitem(
        config.providers,
        "o",
        provider_config.ResponsesProviderEntry(
            backend="responses",
            base_url="https://api.openai.com/v1",
            price_list_fallback=price_env.PRICE_LIST,
        ),
    )
    route = media.InputCapabilities(kinds.ModelRoute("o", "gpt-x"))
    worker = _drive(tmp_path, _tracker(), [18], config=config, media_input=route)
    used = "last worker request input tokens=82000/1050000 (8%)"
    assert worker.lines[1][-1] == _line(2, used)


def test_context_without_a_report_is_an_estimate(tmp_path: pathlib.Path) -> None:
    """The first call counts the system and tools too, not just the nine-character task."""
    worker = _drive(tmp_path, _tracker(), [], max_turns=7, media_input=_KNOWN)
    tokens = math.ceil((worker.prefix_chars[0] + len("TASK:\nfix")) / 4)
    assert worker.lines[0][-1] == _line(
        "1/7", f"context tokens=about {tokens}/200000 ({tokens / 200_000:.0%})"
    )


def _drive_restart(
    tmp_path: pathlib.Path, *, media_input: media.InputCapabilities = _UNKNOWN
) -> _PlanMeteredWorker:
    tracker = _tracker(max_plan_points=95)
    tracker.record_plan_preflight(_PLAN_ROUTE.provider, _plan_reading(10))
    armed = [False]

    class Summarizer:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            return test_harness._resp("PROGRESS: listed two directories.")

    class ArmingDispatcher(_Dispatcher):
        @override
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> results.ToolResult:
            armed[0] = raw_input == {"path": "d2"}  # the second turn's call asks for a restart
            return super().dispatch(name, raw_input, origin=origin)

    def disarm() -> None:
        armed[0] = False

    return _drive(
        tmp_path,
        tracker,
        [10, 10, 10],
        media_input=media_input,
        dispatcher=ArmingDispatcher(),
        compaction=compaction_window.CompactionSettings(
            summarizer="helper",
            helper=Summarizer(),
            helper_context_tokens=200_000,
            keep_recent_turns=0,
        ),
        bridge=operator_bridge.OperatorBridge(
            compact_requested=lambda: "" if armed[0] else None, compact_clear=disarm
        ),
    )


def test_a_call_after_a_restart_reads_its_own_line(tmp_path: pathlib.Path) -> None:
    """A summary replaces the lines of the turns before it."""
    worker = _drive_restart(tmp_path)
    one, two, three, four = (
        _line(turn, "plan moved=0/95pt (chatgpt, 5-hour window)") for turn in (1, 2, 3, 4)
    )
    assert worker.lines == [[one], [one, two], [three], [three, four]]
    # The third call's history starts at the restart; its one line follows the kept turn.
    assert "PROGRESS: listed two directories." in worker.opened[2]
    assert worker.opened[1].startswith("TASK:")


def test_context_after_a_restart_counts_the_new_history(tmp_path: pathlib.Path) -> None:
    """The first request after a summary has neither the old input nor the helper's input."""
    worker = _drive_restart(tmp_path, media_input=_KNOWN)
    assert "PROGRESS: listed two directories." in worker.opened[2]
    plan = "plan moved=0/95pt (chatgpt, 5-hour window)"
    start = _line(3, plan).removesuffix("</harness>")
    assert re.fullmatch(
        re.escape(start) + r"; context tokens=about \d+/200000 \(\d+%\)</harness>",
        worker.lines[2][-1],
    )
    for turn in (2, 4):
        assert worker.lines[turn - 1][-1] == _line(
            turn, plan, "last worker request input tokens=82000/200000 (41%)"
        )


def test_context_after_a_clear_estimates_until_the_next_reply(tmp_path: pathlib.Path) -> None:
    """A /clear invalidates the old count, not the next reply's count."""
    (tmp_path / "manifest.json").write_text('{"mode":"run"}')

    class ClearingDispatcher(_Dispatcher):
        @override
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> results.ToolResult:
            if raw_input == {"path": "d2"}:
                assert directive_actions.submit_composer_line(tmp_path, "/clear")[0]
            return super().dispatch(name, raw_input, origin=origin)

    worker = _drive(
        tmp_path,
        _tracker(),
        [10, 10, 10],
        max_turns=7,
        media_input=_KNOWN,
        dispatcher=ClearingDispatcher(),
        bridge=operator_bridge.OperatorBridge(take_clear=lambda: ipc.take_clear_request(tmp_path)),
    )
    assert "without a summary" in worker.opened[2]
    (after,) = worker.lines[2]
    start = _line("3/7").removesuffix("</harness>")
    assert re.fullmatch(
        re.escape(start) + r"; context tokens=about \d+/200000 \(\d+%\)</harness>", after
    )
    assert worker.lines[3][-1] == _line(
        "4/7", "last worker request input tokens=82000/200000 (41%)"
    )


def test_context_after_clearing_uses_the_rewritten_history_or_the_endpoints_count(
    tmp_path: pathlib.Path,
) -> None:
    """Local elision changes the history in place. Endpoint clearing changes only the usage."""

    class LargeResults(_Dispatcher):
        @override
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> results.ToolResult:
            return results.RawResult({"entries": ["x" * 2000]})

    def run(*, endpoint: bool) -> _PlanMeteredWorker:
        return _drive(
            tmp_path,
            _tracker(),
            [10] * 4,
            max_turns=7,
            media_input=media.InputCapabilities(kinds.ModelRoute("anthropic", "claude-sonnet-5-5")),
            dispatcher=LargeResults(),
            compaction=compaction_window.CompactionSettings(
                drop_at_chars=5500,
                endpoint=provider_types.EndpointCompaction(
                    clears_tool_results=endpoint, writes_summary=endpoint
                ),
            ),
        )

    local = run(endpoint=False)
    assert local.lines[2][-1].endswith(
        "last worker request input tokens=82000/1000000 (8%)</harness>"
    )
    assert "; context tokens=about " in local.lines[3][-1]
    remote = run(endpoint=True)
    assert remote.lines[4][-1].endswith(
        "last worker request input tokens=40000/1000000 (4%)</harness>"
    )


def test_an_execution_with_no_cap_reads_a_line_on_each_turn(tmp_path: pathlib.Path) -> None:
    """An unlimited ledger has no cap to read against: the date, the turn and the minutes stay."""
    tracker = _tracker()
    tracker.record_plan_preflight(_PLAN_ROUTE.provider, _plan_reading(10))
    worker = _drive(tmp_path, tracker, [18, 64])
    lines = [_line(turn) for turn in (1, 2, 3)]
    assert worker.lines == [lines[:1], lines[:2], lines]
    known = _drive(tmp_path, _tracker(), [18, 64], media_input=_KNOWN)
    context = "last worker request input tokens=82000/200000 (41%)"
    assert known.lines[-1][1:] == [_line(turn, context) for turn in (2, 3)]


def test_a_turn_cap_is_read_each_turn_as_the_cap_counts_it(tmp_path: pathlib.Path) -> None:
    """The turn meter counts from the execution's first turn, as `max_turns` does."""
    worker = _drive(tmp_path, _tracker(), [18, 64], max_turns=7)
    assert [lines[-1] for lines in worker.lines] == [_line(f"{turn}/7") for turn in (1, 2, 3)]


def test_the_date_and_the_minutes_are_read_for_each_line(
    tmp_path: pathlib.Path, clock: _Clock
) -> None:
    """A turn that passes midnight moves the date; the time the operator took counts."""

    class SlowOperator(_Dispatcher):
        @override
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> results.ToolResult:
            clock.today += datetime.timedelta(days=1)
            clock.seconds += 18 * 60 + 59
            self.operator_wait_s = clock.seconds
            return super().dispatch(name, raw_input, origin=origin)

    worker = _drive(tmp_path, _tracker(), [18, 64], dispatcher=SlowOperator())
    assert worker.lines[-1] == [
        _line(1),
        _line(2, day="2026-12-24", minutes=18),
        _line(3, day="2026-12-25", minutes=37),
    ]


@mock.patch.object(loop_opening, "prepare_prompt", harness_env.fixed_prompt)
def test_a_resumed_execution_starts_the_turn_and_the_minutes_again(
    tmp_path: pathlib.Path, clock: _Clock
) -> None:
    """Its first line goes out though the history ends with the same text: it states this one."""
    history = loop_conversation.Conversation()
    history.notice("TASK:\nfix", origin="operator")
    history.notice(_line(1))
    history.assistant([{"type": "text", "text": "Stopped."}])
    snapshot = tmp_path / "loop_state.json"
    snapshot.write_text(
        test_harness._resume_snapshot(
            messages=history.to_wire(snapshot=True), next_turn=9
        ).model_dump_json(),
        encoding="utf-8",
    )
    clock.seconds += 5 * 3600
    worker = _PlanMeteredWorker(_tracker(), [18])
    test_harness._wf(
        root=tmp_path, provider=worker, dispatcher=_Dispatcher(), resume_state_path=snapshot
    ).resume()
    assert worker.lines == [[_line(1), _line(1)], [_line(1), _line(1), _line(2)]]


def test_a_reviewer_reads_its_reply_count_and_no_budget_line(tmp_path: pathlib.Path) -> None:
    """A reviewer reads `reply i of n` on every call; a turn meter beside it would say it twice."""
    contract = kinds.ConversationContract(system="s", opening="o", max_turns=3)
    worker = _drive(
        tmp_path,
        _tracker(max_usd=10.0),
        [18, 64],
        ends="max_turns",
        max_turns=7,
        mode="reviewer",
        contract=contract,
    )
    assert worker.lines == [[], [], []]
    assert worker.marked[-1][-1] == review.reply_notice(3, 3)


def _budget_line(
    snap: budget_usage.BudgetSnapshot | None,
    *,
    turn: int = 1,
    max_turns: int = -1,
    elapsed_s: float = 0.0,
    context: nudges.ContextMeter | None = None,
) -> str:
    """The line on 23 December, on an execution's first turn unless the test says otherwise."""
    return nudges.budget_line(
        snap,
        today=datetime.date(2026, 12, 23),
        turn=turn,
        max_turns=max_turns,
        elapsed_s=elapsed_s,
        context=context,
    )


def test_the_budget_line_starts_with_the_date_the_turn_and_the_minutes() -> None:
    """The whole line under a dollar and a token cap, with a turn cap too, and with no cap."""
    capped = _tracker(max_usd=10.0, max_tokens_fallback=2_000_000)
    _record(capped, kinds.ModelRoute("api", "priced"), cost_usd=0.42)
    context = nudges.ContextMeter(48_210, 400_000, estimated=False)
    elapsed = 18 * 60 + 30
    head = '<harness topic="budget">this execution: date=2026-12-23; turn=12'
    spent = "; metered=$0.42/$10.00; fallback tokens=0/2000000"
    tail = "; last worker request input tokens=48210/400000 (12%)</harness>"
    assert (
        _budget_line(capped.snapshot(), turn=12, elapsed_s=elapsed, context=context)
        == head + "; elapsed=18 min" + spent + tail
    )
    assert (
        _budget_line(capped.snapshot(), turn=12, max_turns=200, elapsed_s=elapsed, context=context)
        == head + "/200; elapsed=18 min" + spent + tail
    )
    assert (
        _budget_line(_tracker().snapshot(), turn=12, elapsed_s=elapsed, context=context)
        == head + "; elapsed=18 min" + tail
    )


@pytest.mark.parametrize(("seconds", "minutes"), [(59, 0), (60, 1), (18 * 60 + 59, 18)])
def test_the_minutes_are_rounded_down(seconds: int, minutes: int) -> None:
    assert _budget_line(None, elapsed_s=seconds) == _line(1, minutes=minutes)


def test_the_budget_line_reads_each_capped_ledger_as_its_cap_counts_it() -> None:
    """Dollars and fallback tokens count running children; an unpriced call marks the dollars."""
    tracker = _tracker(max_usd=10.0, max_tokens_fallback=2000, max_plan_points=95)

    def read() -> str:
        return _budget_line(tracker.snapshot(), turn=3, max_turns=20)

    def line(metered: str, tokens: int) -> str:
        ledgers = (f"metered={metered}/$10.00", f"fallback tokens={tokens}/2000")
        return _line("3/20", "plan moved=0/95pt", *ledgers)

    assert read() == line("$0", 0)
    _record(tracker, kinds.ModelRoute("api", "priced"), cost_usd=0.42)
    assert read() == line("$0.42", 0)
    _record(tracker, kinds.ModelRoute("local", "unpriced"))
    assert read() == line("~$0.42", 600)
    budget_children.note_running(
        tracker, "child", budget_usage.UsageSettlement(usd=0.25, usd_partial=False, tokens=100)
    )
    assert read() == line("~$0.67", 700)


def test_the_budget_line_names_the_plan_and_the_window_that_moved_most() -> None:
    """A line that went from 0 to 99 points did not say which plan, or which window, had moved."""
    tracker = _tracker(max_plan_points=95)

    def line() -> str:
        return _budget_line(tracker.snapshot())

    def read(provider: str, used_percent: float, window_minutes: int) -> None:
        tracker.record_plan_preflight(
            provider, budget_usage.PlanUsage.single(used_percent, window_minutes, _RESETS_AT)
        )

    assert line() == _line(1, "plan moved=0/95pt")
    read("chatgpt", 40, 300)
    read("claude", 10, 10080)
    read("claude", 17, 10080)
    assert line() == _line(1, "plan moved=7/95pt (claude, 7-day window)")
    read("chatgpt", 52, 300)
    assert line() == _line(1, "plan moved=12/95pt (chatgpt, 5-hour window)")


def test_the_budget_line_omits_an_unlimited_and_a_refused_ledger() -> None:
    """A cap of 0 refuses its ledger's first call, so that ledger never holds a reading."""
    refused = _tracker(max_usd=0, max_tokens_fallback=0, max_plan_points=0)
    for snap in (refused.snapshot(), _tracker().snapshot(), None):
        assert _budget_line(snap) == _line(1)
    assert _budget_line(None, turn=2, max_turns=5) == _line("2/5")


def test_the_newest_budget_line_is_read_from_the_history() -> None:
    """A line a restart replaced is shown again: the history is what the model can read."""
    conv = loop_conversation.Conversation()
    conv.notice("TASK")
    assert conv.latest_notice(notices.Topic.BUDGET) is None
    conv.notice(_line("1/5"))
    conv.notice(nudges.STAGNATION_NUDGE)
    conv.notice(_line("2/5"))
    assert conv.latest_notice(notices.Topic.BUDGET) == _line("2/5")
    conv.restart("summary")
    assert conv.latest_notice(notices.Topic.BUDGET) is None


def test_the_queue_reports_only_changed_counts_and_its_drain() -> None:
    """A command alone warrants a notice, but unchanged counts never repeat."""
    graph = mock.MagicMock()
    nodes = {"root": test_harness._tn("root", created_by="user")}
    graph.nodes.return_value = nodes
    dispatcher = mock.MagicMock()
    dispatcher.running_commands.return_value = 0
    wf = test_harness._wf(curator=graph, dispatcher=dispatcher, mode="run")
    conversation = loop_conversation.Conversation()
    conversation.notice("Task")
    ctx = turn_context(mode="run")

    def lines() -> list[str]:
        loop_prepare.show_run_state(wf, conversation, _state(), ctx)
        return [
            block["text"]
            for message in conversation.to_wire()
            for block in message["content"]
            if block.get("text", "").startswith('<harness topic="queue">')
        ]

    assert lines() == []
    dispatcher.running_commands.return_value = 1
    command = (
        '<harness topic="queue">running children=0; queued children=0;'
        " running background commands=1; operator-queued tasks=0; awaiting mark=0</harness>"
    )
    assert lines() == [command]
    assert lines() == [command]
    children = mock.MagicMock()
    children.running.return_value = 2
    children.queued.return_value = 3
    wf.__dict__["parallel"] = children
    nodes["q"] = test_harness._tn("q", parent_id="root", created_by="user")
    nodes["held"] = test_harness._tn("held", parent_id="root", created_by="user", held_by=("c",))
    nodes["own"] = test_harness._tn("own", parent_id="root", created_by="worker")
    busy = (
        '<harness topic="queue">running children=2; queued children=3;'
        " running background commands=1; operator-queued tasks=1; awaiting mark=0</harness>"
    )
    assert lines() == [command, busy]
    assert lines() == [command, busy]
    nodes["q"] = nodes["q"].model_copy(update={"awaiting_mark": True})
    children.running.return_value = 0
    children.queued.return_value = 0
    dispatcher.running_commands.return_value = 0
    returned = (
        '<harness topic="queue">running children=0; queued children=0;'
        " running background commands=0; operator-queued tasks=0; awaiting mark=1</harness>"
    )
    assert lines() == [command, busy, returned]
    nodes["q"] = nodes["q"].model_copy(update={"status": "failed", "awaiting_mark": False})
    empty = (
        '<harness topic="queue">running children=0; queued children=0;'
        " running background commands=0; operator-queued tasks=0; awaiting mark=0</harness>"
    )
    assert lines() == [command, busy, returned, empty]
    assert lines() == [command, busy, returned, empty]
