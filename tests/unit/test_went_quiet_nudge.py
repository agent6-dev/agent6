# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""went_quiet nudge-and-retry instead of immediate run termination.

Weak open-weights models (observed live with Kimi K2.6) sometimes emit a
single empty assistant message (no text, no tool_use) mid-run. The
harness would terminate the run on the first such turn, throwing away
the work done so far and the budget that produced it. injects a
short synthetic user prompt and retries up to ``went_quiet_max_nudges``
times PER STREAK; on any non-empty turn the counter resets.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import pathlib
import subprocess
import types
from typing import Any
from unittest import mock

import pytest

from agent6 import kinds
from agent6.harness import driver_parts, loop, operator_bridge, provider_call, run_chain
from agent6.providers import provider_types
from agent6.sessions import event_log
from agent6.tools import results
from tests.unit import turn_context


def _silent(_msg: str) -> None:
    return None


def _empty_resp() -> provider_types.ProviderResponse:
    return provider_types.ProviderResponse(
        text="",
        tool_uses=(),
        stop_reason="end_turn",
        input_tokens=1,
        output_tokens=0,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": []},
    )


def _resp_with_tool(
    name: str, args: dict[str, Any], tu_id: str = "tu1"
) -> provider_types.ProviderResponse:
    return provider_types.ProviderResponse(
        text="",
        tool_uses=({"id": tu_id, "name": name, "input": args},),
        stop_reason="tool_use",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": [{"type": "tool_use", "id": tu_id, "name": name, "input": args}]},
    )


def _resp_text(text: str = "done") -> provider_types.ProviderResponse:
    return provider_types.ProviderResponse(
        text=text,
        tool_uses=(),
        stop_reason="end_turn",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": [{"type": "text", "text": text}]},
    )


def _starved_resp() -> provider_types.ProviderResponse:
    """A reasoning-starvation turn: stop_reason=length, all output on thinking, no text or tool."""
    return provider_types.ProviderResponse(
        text="",
        tool_uses=(),
        stop_reason="length",
        input_tokens=1,
        output_tokens=32768,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": [{"type": "thinking", "thinking": "x" * 4096}]},
    )


def _init_repo(repo: pathlib.Path) -> None:
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "x.txt").write_text("hi\n")
    subprocess.run(["git", "add", "x.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)


def _knobs(wf: loop.Harness, **knobs: Any) -> loop.Harness:
    """The harness with `[harness]` guard knobs set on its mocked config."""
    for key, value in knobs.items():
        setattr(wf.parts.config.harness, key, value)
    return wf


def _build_wf(
    repo: pathlib.Path, provider: mock.MagicMock, *, output_cap_setting: str = "", **kwargs: Any
) -> loop.Harness:
    dispatcher = mock.MagicMock(
        last_verification=None, verify_withheld=False, execution_id="test-execution"
    )
    dispatcher.dispatch.return_value = results.RawResult({"content": "hi\n"})
    return loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(repo),
            config=mock.MagicMock(
                budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
                models=turn_context.role_models(),
                harness=mock.MagicMock(
                    standing_patience=-1,
                    **turn_context.GUARD_DEFAULTS,
                    verify=mock.MagicMock(command=(), at_start=True, retries=2),
                    prompt=mock.MagicMock(system_prompt_file=""),
                ),
            ),
            provider=provider,
            call=provider_call.CallSettings(
                retry_count=0, retry_delay_s=0.0, output_cap_setting=output_cap_setting
            ),
        ),
        dispatcher=dispatcher,
        logger=_silent,
        max_turns=10,
        **kwargs,
    )


def _nudge_blocks(messages: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text", "")
                if text.startswith('<harness topic="turn">'):
                    out.append(text)
    return out


def test_went_quiet_nudges_then_succeeds(tmp_path: pathlib.Path) -> None:
    """Empty turn -> nudge injected -> model recovers and finishes."""
    repo = tmp_path / "repo"
    _init_repo(repo)

    provider = mock.MagicMock()
    provider.call.side_effect = [
        _empty_resp(),
        # early prose finishes on an untouched tree bounce twice off the
        # no-work gate before one is honored
        _resp_text("done"),
        _resp_text("done"),
        _resp_text("done"),
    ]
    wf = _knobs(_build_wf(repo, provider), went_quiet_max_nudges=2)
    result = wf.run("do something")

    assert result.completed is True
    assert result.reason == "silent_finish"
    assert provider.call.call_count == 4
    last_args = provider.call.call_args_list[-1]
    final_messages: list[dict[str, Any]] = last_args.kwargs.get("messages") or last_args.args[1]
    nudges = _nudge_blocks(final_messages)
    assert any("empty" in n.lower() for n in nudges)


def test_starvation_injects_nudge_without_suppressing_reasoning(tmp_path: pathlib.Path) -> None:
    """The starvation nudge is injected without forcing reasoning_effort='off'.

    An N=8 K2.6 perf batch showed forcing reasoning off on recovery turns hurt win-rate.
    """
    repo = tmp_path / "repo"
    _init_repo(repo)

    provider = mock.MagicMock()
    provider.call.side_effect = [
        _starved_resp(),
        _resp_text("done"),
        _resp_text("done"),
        _resp_text("done"),
    ]
    wf = _knobs(_build_wf(repo, provider), went_quiet_max_nudges=2)
    result = wf.run("do something")

    assert result.completed is True
    assert provider.call.call_count == 4
    # The loop never sets reasoning_effort itself.
    efforts = [c.kwargs.get("reasoning_effort") for c in provider.call.call_args_list]
    assert efforts == [None, None, None, None]
    # The starvation-specific nudge is still injected.
    last_args = provider.call.call_args_list[-1]
    final_messages: list[dict[str, Any]] = last_args.kwargs.get("messages") or last_args.args[1]
    nudges = _nudge_blocks(final_messages)
    assert any("whole output budget" in n for n in nudges)


@pytest.mark.parametrize(
    ("setting", "end"),
    [
        (
            "providers.mine.extra_body.max_tokens",
            " providers.mine.extra_body.max_tokens sets the cap.",
        ),
        ("", ""),
    ],
)
def test_the_line_of_a_starved_turn_names_the_setting_of_its_cap(
    tmp_path: pathlib.Path, setting: str, end: str
) -> None:
    """The line told an operator to add the model to a tuple in agent6's source."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    provider = mock.MagicMock()
    provider.call.side_effect = [_starved_resp(), *[_resp_text("done")] * 3]
    wf = _knobs(_build_wf(repo, provider, output_cap_setting=setting), went_quiet_max_nudges=2)
    lines: list[str] = []
    wf.logger = lines.append
    wf.run("do something")
    (line,) = [line for line in lines if "reasoning_starvation" in line]
    assert line == (
        "[agent6] LOOP: reasoning_starvation at turn 1: the reply ended on the output cap after"
        f" 32768 output tokens, with no text and no tool call.{end}"
    )


def test_a_starved_turn_without_thinking_text_is_journaled(tmp_path: pathlib.Path) -> None:
    """The turn left only `nudge.went_quiet`, as a turn of a model that gave up does."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    block = {"type": "thinking", "thinking": "", "signature": "sig"}
    starved = dataclasses.replace(
        _starved_resp(), stop_reason="max_tokens", raw={"content": [block]}
    )
    provider = mock.MagicMock()
    provider.call.side_effect = [starved, *[_resp_text("done")] * 3]
    wf = _knobs(_build_wf(repo, provider), went_quiet_max_nudges=2)
    lines: list[str] = []
    wf.logger = lines.append
    wf.events = event_log.EventSink(tmp_path / "logs.jsonl")
    wf.run("do something")
    rows = [json.loads(line) for line in (tmp_path / "logs.jsonl").read_text().splitlines()]
    (row,) = [row for row in rows if row["type"] == "model.reasoning_starvation"]
    assert (row["turn"], row["reasoning_chars"], row["output_tokens"]) == (1, 0, 32768)
    assert row["stop_reason"] == "max_tokens"
    # The tokens went to thinking, so the turn is no reply that the provider dropped.
    (quiet,) = [line for line in lines if "went_quiet at turn" in line]
    assert quiet.endswith("agent emitted no text and no tool_use")


def test_went_quiet_drops_empty_assistant_message(tmp_path: pathlib.Path) -> None:
    """The empty message is popped before the nudge, or Anthropic rejects the next call."""
    repo = tmp_path / "repo"
    _init_repo(repo)

    provider = mock.MagicMock()
    provider.call.side_effect = [
        _empty_resp(),
        _resp_text("done"),
        _resp_text("done"),
        _resp_text("done"),
    ]
    wf = _knobs(_build_wf(repo, provider), went_quiet_max_nudges=1)
    wf.run("task")

    last_args = provider.call.call_args_list[-1]
    final_messages: list[dict[str, Any]] = last_args.kwargs.get("messages") or last_args.args[1]
    # No assistant message in the final transcript should have empty
    # content (we popped the empty one before injecting the nudge).
    for msg in final_messages:
        if msg.get("role") == "assistant":
            assert msg.get("content"), f"empty assistant message leaked: {msg}"


def test_went_quiet_exhausts_nudges_then_fails(tmp_path: pathlib.Path) -> None:
    """After `went_quiet_max_nudges` consecutive empty turns, give up."""
    repo = tmp_path / "repo"
    _init_repo(repo)

    provider = mock.MagicMock()
    # 3 empty turns; with max_nudges=2 the third gives up.
    provider.call.side_effect = [_empty_resp(), _empty_resp(), _empty_resp()]
    wf = _knobs(_build_wf(repo, provider), went_quiet_max_nudges=2)
    result = wf.run("task")

    assert result.completed is False
    assert result.reason == "went_quiet"
    # 1 original + 2 retries = 3 calls.
    assert provider.call.call_count == 3


def test_went_quiet_disabled_when_max_nudges_zero(tmp_path: pathlib.Path) -> None:
    """`went_quiet_max_nudges = 0` restores the fail-fast behaviour."""
    repo = tmp_path / "repo"
    _init_repo(repo)

    provider = mock.MagicMock()
    provider.call.side_effect = [_empty_resp(), _resp_text("never reached")]
    wf = _knobs(_build_wf(repo, provider), went_quiet_max_nudges=0)
    result = wf.run("task")

    assert result.completed is False
    assert result.reason == "went_quiet"
    assert provider.call.call_count == 1


def test_went_quiet_nudges_reset_after_successful_turn(tmp_path: pathlib.Path) -> None:
    """A non-empty turn refills the nudge counter for a later streak of empties."""
    repo = tmp_path / "repo"
    _init_repo(repo)

    provider = mock.MagicMock()
    # empty, tool_use (resets), empty, empty (uses budget), text.
    provider.call.side_effect = [
        _empty_resp(),
        _resp_with_tool("read_file", {"path": "x.txt"}, tu_id="t1"),
        _empty_resp(),
        _empty_resp(),
        _resp_text("done"),
    ]
    wf = _knobs(_build_wf(repo, provider), went_quiet_max_nudges=2)
    result = wf.run("task")

    assert result.completed is True
    last_args = provider.call.call_args_list[-1]
    final_messages: list[dict[str, Any]] = last_args.kwargs.get("messages") or last_args.args[1]
    # Three nudges total: one for the first empty, two for the second streak.
    assert len(_nudge_blocks(final_messages)) == 3


def test_went_quiet_budget_refills_on_a_bounced_prose_turn(tmp_path: pathlib.Path) -> None:
    """The refill contract is "reset on any NON-EMPTY turn", not only tool_use turns.

    Interleaving quiet streaks with bounced prose turns (the silent- no-work gate) drained one
    shared budget and ended the run as went_quiet although no streak reached the cap. Each bounced
    prose turn must refill the budget for the next streak.
    """
    repo = tmp_path / "repo"
    _init_repo(repo)

    provider = mock.MagicMock()
    provider.call.side_effect = [
        _resp_text("I think the answer is..."),  # turn 1: prose, bounced (early stall)
        _empty_resp(),  # turn 2: quiet -> nudge 1/1
        _resp_text("Let me explain more..."),  # turn 3: prose, bounced -> REFILL
        _empty_resp(),  # turn 4: quiet -> nudge 1/1 again
        _resp_with_tool("read_file", {"path": "x.txt"}, tu_id="t1"),  # turn 5
        _resp_text("done"),  # turn 6: legitimate silent finish
    ]
    wf = _knobs(_build_wf(repo, provider), went_quiet_max_nudges=1)
    result = wf.run("task")
    assert result.reason != "went_quiet"
    assert result.completed is True


def test_a_billed_empty_turn_says_so(tmp_path: pathlib.Path) -> None:
    """An empty turn the provider charged output tokens for carries the count in the log and event.

    Reasoning that never surfaced or a dropped tool call is not a model that chose silence.
    """
    repo = tmp_path / "repo"
    _init_repo(repo)
    billed = provider_types.ProviderResponse(
        text="\n\n",
        tool_uses=(),
        stop_reason="stop",
        input_tokens=1,
        output_tokens=128,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": []},
    )
    provider = mock.MagicMock()
    provider.call.side_effect = [billed, _resp_text("done"), _resp_text("done"), _resp_text("done")]
    lines: list[str] = []
    wf = _knobs(_build_wf(repo, provider), went_quiet_max_nudges=2)
    wf.logger = lines.append
    wf.events = event_log.EventSink(tmp_path / "logs.jsonl")
    wf.run("do something")

    quiet = [ln for ln in lines if "went_quiet at turn" in ln]
    # Non-subscription run: dollar-metered, so the word is "billed".
    assert quiet and "128 output tokens billed on it" in quiet[0], quiet
    events = [json.loads(ln) for ln in (tmp_path / "logs.jsonl").read_text().splitlines()]
    nudge = next(e for e in events if e["type"] == "nudge.went_quiet")
    assert nudge["output_tokens"] == 128


def test_a_plan_metered_empty_turn_says_spent_not_billed(tmp_path: pathlib.Path) -> None:
    """On a subscription plan the went-quiet line never says the tokens were "billed"."""
    from agent6 import budget, budget_usage

    repo = tmp_path / "repo"
    _init_repo(repo)
    billed = provider_types.ProviderResponse(
        text="\n\n",
        tool_uses=(),
        stop_reason="stop",
        input_tokens=1,
        output_tokens=128,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": []},
    )
    provider = mock.MagicMock()
    provider.call.side_effect = [billed, _resp_text("done"), _resp_text("done"), _resp_text("done")]
    lines: list[str] = []
    wf = _knobs(_build_wf(repo, provider), went_quiet_max_nudges=2)
    wf.logger = lines.append
    wf.events = event_log.EventSink(tmp_path / "logs.jsonl")
    wf.budget = budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)
    wf.budget.record(
        route=kinds.ModelRoute("gpt-5.6-sol", "gpt-5.6-sol"),
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        plan_usage=budget_usage.PlanUsage.single(
            used_percent=2.0, window_minutes=10080, resets_at=2e9
        ),
    )
    wf.run("do something")

    quiet = [ln for ln in lines if "went_quiet at turn" in ln]
    assert quiet and "128 output tokens spent on it" in quiet[0], quiet
    assert "billed" not in quiet[0]


def test_unrunnable_signature_names_only_the_adopted_runner() -> None:
    """Exit 127 and the adopted `-m` module missing are the unrunnable signatures; a red is not."""
    from agent6.harness import nudges

    argv = ("python3", "-m", "pytest", "-q")
    assert nudges.unrunnable_signature(argv, 127, "", "") == "exit 127, the command is not found"
    assert (
        nudges.unrunnable_signature(argv, 1, "", "No module named pytest")
        == "no module named pytest"
    )
    assert nudges.unrunnable_signature(argv, 1, "", "No module named numpy") == ""
    assert nudges.unrunnable_signature(argv, 1, "3 failed, 2 passed", "") == ""
    assert nudges.unrunnable_signature(("pytest",), 1, "", "No module named pytest") == ""


def test_a_parked_quiet_turn_is_not_re_sent_after_the_steer(tmp_path: pathlib.Path) -> None:
    """The empty assistant message is popped on the park path too, not only on the nudge path.

    Sent as `{"role": "assistant", "content": []}` on every later call, Anthropic rejected it.
    """
    repo = tmp_path / "repo"
    _init_repo(repo)

    provider = mock.MagicMock()

    def _respond(**_kw: Any) -> provider_types.ProviderResponse:
        return _empty_resp() if provider.call.call_count == 1 else _resp_text("done")

    provider.call.side_effect = _respond
    events = event_log.EventSink(tmp_path / "logs.jsonl")
    # Steer only once the run has parked: at any earlier boundary the steer
    # handler would take it and the park would wait forever.
    steers = ["carry on", "exit"]
    parked: list[str] = []
    events.subscribe(lambda e: parked.append("x") if e["type"] == "loop.parked" else None)

    wf = _build_wf(
        repo,
        provider,
        events=events,
        interactive=True,
        bridge=operator_bridge.OperatorBridge(
            steer_requested=lambda: bool(parked) and bool(steers),
            steer_prompt=lambda: steers.pop(0) if steers else None,
            steer_clear=parked.clear,
        ),
    )
    wf = _knobs(wf, went_quiet_max_nudges=0)  # no nudge left: the park is the continuation
    wf.run("do something")

    assert provider.call.call_count >= 2, "the steer did not resume the parked run"
    after_park: list[dict[str, Any]] = provider.call.call_args_list[1].kwargs["messages"]
    empty = [m for m in after_park if m.get("role") == "assistant" and not m.get("content")]
    assert empty == [], f"the dead assistant message was re-sent: {after_park}"
