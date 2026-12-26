# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The opening task notice names how to finish, independently of the verify gate."""

from __future__ import annotations

import pathlib
import re
from unittest import mock

import pytest

from agent6 import kinds
from agent6.config import model as config_model
from agent6.harness.prompt import preview
from agent6.tools import dispatch
from tests.unit import test_harness

_OPENINGS: dict[kinds.LoopMode, str] = {
    "ask": (
        "The question is above; a message with no tool call is the answer"
        " (`agent6_docs` covers agent6's own behaviour)."
    ),
    "plan": "The task is above; `finish_planning` ends the pass with the plan markdown.",
    "read_only": (
        "The task is above; `finish_session` ends the step with a `result`"
        " matching the schema the task names."
    ),
    "run": "The task is above; `finish_session` requests the run end.",
}


@pytest.mark.parametrize("mode", _OPENINGS)
@pytest.mark.parametrize("commands", ["allow", "ask", "deny"])
@pytest.mark.parametrize("gated", [False, True])
def test_first_request_and_preview_keep_verify_out_of_the_task_notice(
    tmp_path: pathlib.Path, mode: kinds.LoopMode, commands: str, gated: bool
) -> None:
    """The gate changes the system block and tool offer, not the opening task notice."""
    config = config_model.Config.model_validate(
        {
            "sandbox": {"isolation": "none", "run_commands": commands},
            "harness": {"verify": {"command": ["true"] if gated else []}},
        }
    )
    dispatcher = dispatch.ToolDispatcher(
        root=tmp_path, config=config, mode="machine" if mode == "read_only" else mode
    )
    provider = mock.MagicMock()
    provider.call.return_value = test_harness._tool_resp("read_file", {"path": "."})
    worker = test_harness._wf(
        tmp_path,
        mode=mode,
        config=config,
        dispatcher=dispatcher,
        provider=provider,
        max_turns=1,
        plan_output_path=tmp_path / "plan.md" if mode == "plan" else None,
    )
    worker.run("Check the parser.")
    request = provider.call.call_args.kwargs
    opening = request["messages"][0]["content"][0]["text"]
    shown = preview.model_exchange_for(config, tmp_path, mode)
    body = _OPENINGS[mode]
    can_run = mode != "read_only" and commands != "deny"
    can_verify = can_run and gated
    for message, system, tools in (
        (opening, request["system"], request["tools"]),
        (shown.first_message, shown.system, shown.tools),
    ):
        assert message.split("\n\n", 2)[1] == f'<harness topic="task">{body}</harness>'
        assert "run_verify_command" not in message
        offered = {tool.name for tool in tools}
        assert set(re.findall(r"`(\w+)`", body)) - {"result"} <= offered
        assert ("run_command" in offered) == can_run
        assert ("run_verify_command" in offered) == can_verify
        assert ("<verify-command>" in system) == can_verify
        assert ("<no-verify-command>" in system) == (mode != "read_only" and not can_verify)
