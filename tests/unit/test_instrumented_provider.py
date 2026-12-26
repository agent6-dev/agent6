# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`InstrumentedProvider` forwards every provider.call kwarg to the inner provider.

A missing passthrough is invisible to unit tests that call providers directly and crashes every real
run.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Any
from unittest import mock

import pytest

from agent6 import budget as agent6_budget
from agent6 import child_records, kinds
from agent6.app import role_providers
from agent6.app.parallel import child_results
from agent6.providers import provider_types
from agent6.sessions import event_log, journal, manifest
from agent6.ui.acp import model as acp_model
from agent6.ui.acp import updates as acp_updates
from agent6.viewmodel.session import state as session_state
from tests import price_env


def _resp() -> provider_types.ProviderResponse:
    return provider_types.ProviderResponse(
        text="ok",
        tool_uses=(),
        stop_reason="end_turn",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": [{"type": "text", "text": "ok"}]},
    )


def _wrap(inner: mock.MagicMock) -> role_providers.InstrumentedProvider:
    return role_providers.InstrumentedProvider(
        inner=inner,
        actor="worker",
        model="moonshotai/kimi-k2.6",
        provider_name="openai",
        events=mock.MagicMock(),
        budget=agent6_budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
    )


def _emitted(events: mock.MagicMock, kind: str) -> list[dict[str, Any]]:
    return [
        c.args[0].model_dump(exclude_unset=True)
        for c in events.emit.call_args_list
        if kind == c.args[0].TYPE
    ]


def test_a_call_and_its_result_share_one_id_and_identity() -> None:
    """`model.call` and `model.result` carry one `model_call_id`, the model and the provider."""
    inner = mock.MagicMock()
    inner.call.return_value = _resp()
    wrapper = _wrap(inner)
    wrapper.call(system="s", messages=[{"role": "user", "content": "hi"}])
    (call,) = _emitted(wrapper.events, "model.call")
    (result,) = _emitted(wrapper.events, "model.result")
    assert len(call["model_call_id"]) == 32 and call["model_call_id"] == result["model_call_id"]
    assert "reviewer_index" not in call and "reviewer_index" not in result
    for fields in (call, result):
        assert (fields["actor"], fields["model"], fields["provider"]) == (
            "worker",
            "moonshotai/kimi-k2.6",
            "openai",
        )
    assert result["ok"] is True and result["output_tokens"] == 1


def test_a_failed_call_keeps_its_id_and_a_reviewer_carries_its_index() -> None:
    inner = mock.MagicMock()
    inner.call.side_effect = RuntimeError("down")
    wrapper = dataclasses.replace(_wrap(inner), actor="reviewer:security", reviewer_index=2)
    with pytest.raises(RuntimeError):
        wrapper.call(system="s", messages=[{"role": "user", "content": "hi"}])
    (call,) = _emitted(wrapper.events, "model.call")
    (result,) = _emitted(wrapper.events, "model.result")
    assert call["model_call_id"] == result["model_call_id"]
    assert call["reviewer_index"] == result["reviewer_index"] == 2
    assert call["actor"] == result["actor"] == "reviewer:security"
    assert result["ok"] is False and result["model"] == "moonshotai/kimi-k2.6"


def test_instrumented_provider_forwards_reasoning_effort() -> None:
    inner = mock.MagicMock()
    inner.call.return_value = _resp()
    wrapper = _wrap(inner)

    wrapper.call(
        system="s",
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort="off",
    )

    kwargs: dict[str, Any] = inner.call.call_args.kwargs
    assert kwargs["reasoning_effort"] == "off"


def test_instrumented_provider_forwards_should_abort() -> None:
    inner = mock.MagicMock()
    inner.call.return_value = _resp()
    wrapper = _wrap(inner)

    def _abort() -> bool:
        return True

    wrapper.call(system="s", messages=[{"role": "user", "content": "hi"}], should_abort=_abort)
    assert inner.call.call_args.kwargs["should_abort"] is _abort


def test_instrumented_provider_defaults_reasoning_effort_to_none() -> None:
    inner = mock.MagicMock()
    inner.call.return_value = _resp()
    wrapper = _wrap(inner)

    wrapper.call(system="s", messages=[{"role": "user", "content": "hi"}])

    assert inner.call.call_args.kwargs["reasoning_effort"] is None


def test_the_journal_records_what_the_assistant_said(tmp_path: pathlib.Path) -> None:
    """The assistant text event is pinned at the emitter: three readers rebuild the conversation.

    `read_session`, `/btw` and the transcript fold; a fixture can drift, the emitter cannot.
    """
    from agent6.sessions import event_log

    events = event_log.EventSink(tmp_path / "logs.jsonl")
    inner = mock.MagicMock()
    inner.call.return_value = provider_types.ProviderResponse(
        text="the answer",
        tool_uses=(),
        refused={},
        stop_reason="end_turn",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={},
    )
    role_providers.InstrumentedProvider(
        inner=inner,
        actor="worker",
        model="m",
        provider_name="p",
        events=events,
        budget=agent6_budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
    ).call(system="s", messages=[], tools=[], max_tokens=8)

    settled = [
        json.loads(line)
        for line in (tmp_path / "logs.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["type"] == "model.result"
    ]
    assert [e["text"] for e in settled] == ["the answer"]


def test_a_failed_call_still_reports_what_it_spent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A cut stream is billed, and `budget.update` is the only path spend takes to a surface.

    The live meters, `sessions list` and the machine spend ledger all read that event.
    """
    from agent6.providers import provider_types
    from agent6.sessions import event_log

    # The USD assertion needs a table price; the suite isolates the price cache, so seed one.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    price_env.write({"anthropic/claude-haiku-4.5": [1.0, 5.0]}, name="anthropic")
    events = event_log.EventSink(tmp_path / "logs.jsonl")
    budget = agent6_budget.BudgetTracker(
        providers={"anthropic": price_env.ENTRY},
        max_usd=10.0,
        max_tokens_fallback=2_000_000,
        max_plan_points=-1,
    )

    def _cut_stream(**_: object) -> provider_types.ProviderResponse:
        budget.record(
            route=kinds.ModelRoute("anthropic", "anthropic/claude-haiku-4.5"),
            input_tokens=50_000,
            output_tokens=120,
            cache_read_tokens=7_000,
            cache_write_tokens=1_100,
        )
        raise provider_types.ProviderError("stream cut before completion")

    inner = mock.MagicMock()
    inner.call.side_effect = _cut_stream
    wrapper = role_providers.InstrumentedProvider(
        inner=inner,
        actor="worker",
        model="anthropic/claude-haiku-4.5",
        provider_name="anthropic",
        events=events,
        budget=budget,
    )

    with pytest.raises(provider_types.ProviderError):
        wrapper.call(system="s", messages=[])

    updates = [
        json.loads(line)
        for line in (tmp_path / "logs.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["type"] == "budget.update"
    ]
    assert [(e["input_total"], e["output_total"]) for e in updates] == [(50_000, 120)]
    # The cached side rides the same event: the scan and every surface read it there.
    assert (updates[0]["cache_read_total"], updates[0]["cache_write_total"]) == (7_000, 1_100)
    assert updates[0]["usd_total"] > 0.0


def test_a_provider_error_is_stamped_with_the_provider_name() -> None:
    """The credential hint names the failing provider's config key, not a `<name>` placeholder."""
    from agent6.providers import provider_types

    inner = mock.MagicMock()
    inner.call.side_effect = provider_types.ProviderError("401 nope", status_code=401)
    with pytest.raises(provider_types.ProviderError) as info:
        _wrap(inner).call(system="s", messages=[])
    assert info.value.provider == "openai"


def test_compaction_option_and_counts_follow_the_logical_call() -> None:
    from agent6.providers import provider_types

    inner = mock.MagicMock()
    inner.call.return_value = dataclasses.replace(
        _resp(), thinking_blocks_dropped=2, tool_results_cleared=7
    )
    wrapper = _wrap(inner)
    option = provider_types.ClearToolResults(2, ("ask_user",))
    wrapper.call(system="s", messages=[], compaction=option)
    assert inner.call.call_args.kwargs["compaction"] is option
    (result,) = _emitted(wrapper.events, "model.result")
    assert result["thinking_blocks_dropped"] == 2 and result["tool_results_cleared"] == 7


@pytest.mark.parametrize(
    ("last", "size"), [(42_000, 42_000), (0, 82_000)], ids=["two requests", "one request"]
)
def test_the_context_after_a_call_is_its_last_requests(
    tmp_path: pathlib.Path, last: int, size: int
) -> None:
    """Two requests' counts add up in the row, and every reader took the sum for the context.

    A row of one request has no key, like each row written before the key.
    """
    child = tmp_path / "child"
    child.mkdir()
    record = manifest.SessionManifest(session_id="child", mode="run", user_task="t")
    (child / "manifest.json").write_text(record.model_dump_json())
    events = event_log.EventSink(child / "logs.jsonl")
    events.emit(journal.SessionStart(mode="run", user_task="t", execution_id="e"))
    inner = mock.MagicMock()
    inner.call.return_value = dataclasses.replace(
        _resp(),
        input_tokens=2_000,
        cache_read_tokens=70_000,
        cache_write_tokens=10_000,
        last_prompt_tokens=last,
    )
    dataclasses.replace(_wrap(inner), events=events).call(system="s", messages=[])
    events.emit(journal.SessionStop(execution_id="e", reason="finish_session", last_turn=1))

    rows = [json.loads(line) for line in events.path.read_text().splitlines()]
    folded = session_state.fold_session(rows).last_model_call
    editor = acp_updates.RunInfo(window=lambda _provider, _model: 200_000)
    told = [u.used for r in rows for u in editor.feed(r) if isinstance(u, acp_model.UsageUpdate)]
    spec = child_records.ChildSpec(number=1, session_id="child", worktree=tmp_path, settings=None)
    ended = child_results.recorded_result(
        spec, "", child, child_records.Imported(child), origin=tmp_path
    )
    assert {
        "rows": {r["type"]: r["last_prompt_tokens"] for r in rows if "last_prompt_tokens" in r},
        "fold": folded and folded.context_tokens,
        "editor": told,
        "ended child": ended.end.context.tokens,
    } == {
        "rows": {"model.result": last} if last else {},
        "fold": size,
        "editor": [size],
        "ended child": size,
    }
