# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Who is offered the hosted web search: the worker's own turns, and nothing else."""

from __future__ import annotations

import functools
import pathlib
from typing import Any, get_args

import pytest

from agent6 import budget as agent6_budget
from agent6 import kinds
from agent6.app import role_providers
from agent6.app.review import recap as review_recap
from agent6.config import model as config_model
from agent6.harness import (
    driver_parts,
    loop,
    loop_conversation,
    loop_drive,
    provider_call,
    run_chain,
)
from agent6.harness.compaction import calls as compaction_calls
from agent6.harness.compaction import window as compaction_window
from agent6.harness.prompt import preview
from agent6.providers import provider_types
from tests.unit import test_loop_wire_golden as golden


class _Recorder:
    """A provider that records each call's keyword arguments and answers in prose."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
        self.calls.append(kwargs)
        return golden._resp(text="The answer.")


def _drop(_event: object) -> None:
    """Take a journal event and write nothing."""


def _caller(provider: _Recorder) -> provider_call.ProviderCaller:
    return provider_call.ProviderCaller(
        provider=provider,
        retry_count=0,
        retry_delay_s=0.0,
        retry_max_delay_s=0.0,
        temperature=None,
        should_abort=lambda: False,
        should_interrupt=lambda: False,
        log=lambda _msg: None,
        emit=_drop,
    )


@pytest.mark.parametrize("offered", [False, True])
def test_a_worker_turn_carries_the_offer_to_the_provider(
    tmp_path: pathlib.Path, offered: bool
) -> None:
    """The turn's call names the search only when the run offers it, through every wrapper."""
    inner = _Recorder()
    budget = agent6_budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)
    worker = role_providers.InstrumentedProvider(
        inner=inner, actor="worker", model="m", provider_name="p", events=None, budget=budget
    )
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(tmp_path),
            config=golden._config(),
            provider=worker,
            web_search=offered,
        ),
        dispatcher=golden._Dispatcher([False]),  # pyrefly: ignore[bad-argument-type]
        logger=lambda _msg: None,
        mode="ask",
    )
    conversation = loop_conversation.Conversation()
    conversation.notice("TASK:\nwhat changed?")
    result = loop_drive.drive_loop(
        wf,
        system="s",
        conversation=conversation,
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="what changed?",
    )
    assert result.reason == "answered"
    assert [call.get("web_search") for call in inner.calls] == [True if offered else None]
    assert ("web_search" in inner.calls[0]) is offered


def test_a_summary_call_and_a_reviewer_are_never_offered_search() -> None:
    """A summary reuses the worker's provider and tools, and still names no search."""
    worker = _Recorder()
    conversation = loop_conversation.Conversation()
    conversation.notice("TASK:\nt")
    calls = compaction_calls.Calls(
        worker=worker,
        caller=_caller(worker),
        settings=compaction_window.CompactionSettings(),
        conversation=conversation,
        system="s",
        tools=[],
        temperature=None,
        execution_id="e",
        turn_identity=None,
        check_budget=lambda: None,
        should_abort=lambda: False,
        should_interrupt=lambda: False,
    )
    calls.call_worker("Summarize.", "c1")
    calls.call_endpoint("Summarize.", "c2", 1)
    calls.call_helper("s", "Summarize.", "c3")
    review_recap.review_digest(worker, digest="the record")
    assert len(worker.calls) == 4
    assert not any("web_search" in call for call in worker.calls)


def test_no_prompt_repeats_the_offer_of_the_tool_list(tmp_path: pathlib.Path) -> None:
    """The request's tool list holds the search, so the prompt is the same with it and without."""
    providers: dict[str, Any] = {"p": {"backend": "anthropic", "web_search": True}}
    on = config_model.Config.model_validate(
        {"providers": providers, "models": {"default": {"model": "p/m"}}}
    )
    off = config_model.Config.model_validate(
        {"providers": {"p": {"backend": "anthropic"}}, "models": {"default": {"model": "p/m"}}}
    )
    assert on.offers_web_search("run") and not off.offers_web_search("run")
    for mode in get_args(kinds.LoopMode):
        with_search, without = (preview.system_prompt_for(c, tmp_path, mode) for c in (on, off))
        assert with_search == without, mode
        assert "web search" not in with_search, mode
