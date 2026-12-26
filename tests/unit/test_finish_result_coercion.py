# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""finish_session result coercion: a stringified JSON object lands as the structured payload."""

from __future__ import annotations

import functools
import pathlib
from typing import Any
from unittest import mock

from agent6.config import model as config_model
from agent6.harness import (
    driver_parts,
    finish_gates,
    loop,
    loop_conversation,
    loop_state,
    run_chain,
    tool_effects,
)


def _wf(**kw: Any) -> loop.Harness:
    kw.setdefault("state_dir", pathlib.Path("/tmp/state"))
    return loop.Harness(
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
        **kw,
    )


def _capture(tool_input: dict[str, Any]) -> finish_gates.FinishCall:
    wf = _wf()
    turn = loop_state.TurnState(
        number=1, resp=mock.MagicMock(), assistant=loop_conversation.AssistantMessage((), ())
    )
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    tool_effects.capture_finish(wf, state, turn, "finish_session", tool_input)
    assert turn.finish is not None
    return turn.finish


def test_finish_result_object_passes_through() -> None:
    finish = _capture({"summary": "s", "result": {"found": True}})
    assert finish.payload == {"found": True}


def test_finish_result_stringified_object_is_coerced() -> None:
    finish = _capture({"summary": "s", "result": '{"found": true, "file": "a.py"}'})
    assert finish.payload == {"found": True, "file": "a.py"}


def test_finish_result_garbage_string_stays_none() -> None:
    finish = _capture({"summary": "s", "result": "not json"})
    assert finish.payload is None


def test_finish_result_stringified_non_object_stays_none() -> None:
    finish = _capture({"summary": "s", "result": '["a", "b"]'})
    assert finish.payload is None
