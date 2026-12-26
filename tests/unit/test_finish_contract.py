# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A machine agent state's output record as an in-execution finish contract.

The request carries the schema table, the execution's task states the contract, and the loop refuses
a non-conforming finish with the problems so the retry happens in-execution.
"""

from __future__ import annotations

import functools
import json
import pathlib
from typing import Any
from unittest import mock

import pytest

from agent6.app.machine import agent
from agent6.config import model as config_model
from agent6.harness import (
    driver_parts,
    finish_gates,
    loop,
    loop_advice,
    loop_conversation,
    loop_state,
    run_chain,
)
from agent6.machine import contracts
from agent6.machine import schema as machine_schema
from agent6.sessions import journal_gates
from tests.unit.turn_context import turn_context

_SCHEMAS = {
    "verdict": {
        "ok": machine_schema.FieldSpec(type="bool"),
        "detail": machine_schema.FieldSpec(type="finding", optional=True),
    },
    "finding": {"label": machine_schema.FieldSpec(type="str", enum=("pass", "fail"))},
}


def _request(schema: str | None) -> contracts.AgentRequest:
    return contracts.AgentRequest(
        prompt="judge the tree",
        timeout_s=60.0,
        output_schema=schema,
        schemas=_SCHEMAS if schema else {},
    )


def test_the_task_states_the_contract_with_nested_records() -> None:
    task = agent._task_with_contract(_request("verdict"))
    assert task.startswith("judge the tree")
    assert "matching schema 'verdict'" in task
    assert "verdict = {ok: bool; detail: finding (optional)}" in task
    assert "finding = {label: str one of [pass, fail]}" in task


def test_a_schemaless_request_leaves_the_task_alone() -> None:
    assert agent._task_with_contract(_request(None)) == "judge the tree"
    assert agent._finish_validator(_request(None)) is None


def _wf(validator: Any) -> loop.Harness:
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(pathlib.Path("/tmp")),
            config=config_model.Config.model_validate({}),
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=lambda _m: None,
        mode="run",
        finish_validator=validator,
    )
    return wf


def _finishing_turn(payload: dict[str, Any] | None) -> loop_state.TurnState:
    turn = loop_state.TurnState(number=3, resp=mock.MagicMock(), assistant=mock.MagicMock())
    turn.finish = finish_gates.FinishCall("finish_session", "done", payload)
    return turn


def test_a_nonconforming_finish_is_refused_with_the_problems() -> None:
    validator = agent._finish_validator(_request("verdict"))
    assert validator is not None
    wf = _wf(validator)
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    turn = _finishing_turn(None)
    ctx = loop_advice.turn_context(wf, state, turn=3, execution_start=1)
    refusal = finish_gates.finish_contract(turn, state, ctx)
    assert refusal is not None
    assert isinstance(refusal.event, journal_gates.FinishRefusedContract)
    assert refusal.event.turn == 3 and refusal.event.problems
    loop_advice.turn_finish_gates(wf, state, turn, ctx)
    assert turn.finish is None
    notices = [r.text for r in turn.tool_results if isinstance(r, loop_conversation.Notice)]
    assert any("finish_session refused" in n and "verdict" in n for n in notices)

    # The retry with a conforming payload stands.
    turn2 = _finishing_turn({"ok": True})
    assert finish_gates.finish_contract(turn2, state, ctx) is None


@pytest.mark.parametrize("depth", [101, 5000])
def test_a_finish_payload_nested_past_the_limit_is_refused(depth: int) -> None:
    """Past 198 levels the result did not read back in the parent; past 1,000 the check crashed."""
    request = contracts.AgentRequest(
        prompt="p",
        timeout_s=60.0,
        output_schema="r",
        schemas={"r": {"j": machine_schema.FieldSpec(type="json")}},
    )
    validator = agent._finish_validator(request)
    assert validator is not None
    payload = {"j": json.loads("[" * (depth - 1) + "]" * (depth - 1))}
    assert validator(payload) == [
        f"finish_session payload is nested {depth} levels deep; the limit is 100"
    ]


def test_a_run_without_a_contract_is_never_gated() -> None:
    turn = _finishing_turn(None)
    assert (
        finish_gates.finish_contract(
            turn, loop_state.LoopState(original_task="t", tool_calls=0), turn_context()
        )
        is None
    )
