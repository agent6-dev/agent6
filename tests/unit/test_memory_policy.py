# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The resolved memory policy controls file access, recall and rulings."""

from __future__ import annotations

import pathlib
from unittest import mock

import pytest

from agent6 import paths
from agent6.config import model as config_model
from agent6.context import memory
from agent6.harness import loop_opening, loop_state
from agent6.harness.prompt import preview
from agent6.tools import dispatch, tool_errors
from tests.unit import test_harness


@pytest.mark.parametrize("value", ["write", "read", "off"])
def test_fact_grant(tmp_path: pathlib.Path, value: str) -> None:
    config = config_model.Config.model_validate({"harness": {"memory": value}})
    state = paths.state_dir(tmp_path)
    store = memory.memory_dir(state)
    tools = dispatch.ToolDispatcher(root=tmp_path, state_dir=state, config=config)
    if value == "off":
        assert not store.exists()
    target = memory.add(state, "fact", "seeded")
    args = {"path": str(target)}
    if value == "off":
        with pytest.raises(tool_errors.ToolError):
            tools.dispatch("read_file", args)
    else:
        assert tools.dispatch("read_file", args).to_wire()["content"] == "seeded\n"
    edit = {**args, "old_string": "seeded", "new_string": "edited"}
    if value == "write":
        tools.dispatch("apply_edit", edit)
        assert target.read_text() == "edited\n"
    else:
        with pytest.raises(tool_errors.ToolError) as error:
            tools.dispatch("apply_edit", edit)
        assert (
            str(error.value)
            == f"Absolute paths are only allowed inside a granted path: {str(target)!r}"
        )
        assert target.read_text() == "seeded\n"


def test_read_only_store_inside_a_workspace_stays_read_only(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    state = paths.state_dir(tmp_path)
    target = memory.add(state, "fact", "seeded")
    cfg = config_model.Config.model_validate({"harness": {"memory": "read"}})
    tools = dispatch.ToolDispatcher(root=tmp_path, state_dir=state, config=cfg)
    with pytest.raises(tool_errors.ToolError) as error:
        tools.dispatch(
            "apply_edit", {"path": str(target), "old_string": "seeded", "new_string": "edited"}
        )
    assert str(error.value) == (
        f"Path is read-only in this run: {str(target)!r} (under {target.parent.resolve()})"
    )
    assert target.read_text() == "seeded\n"


@pytest.mark.parametrize("value", ["write", "read", "off"])
def test_run_prompt_and_rulings(tmp_path: pathlib.Path, value: str) -> None:
    cfg = config_model.Config.model_validate({"harness": {"memory": value}})
    state = paths.state_dir(tmp_path)
    tools = dispatch.ToolDispatcher(root=tmp_path, state_dir=state, config=cfg)
    events = mock.MagicMock()
    wf = test_harness._wf(tmp_path, state_dir=state, config=cfg, dispatcher=tools, events=events)
    run = loop_state.LoopState(original_task="task", tool_calls=0)
    assert ("<memory>" in preview.system_prompt_for(cfg, tmp_path, state_dir=state)) == (
        value == "write"
    )
    loop_opening.record_decision(wf, run, "Which?", "This one.")
    if value == "off":
        events.emit.assert_not_called()
        assert not run.decisions_recorded
    memory.add(state, "fact", "First line.")
    prompt, *_ = loop_opening.open_task(wf, "task")
    for text in (prompt, preview.system_prompt_for(cfg, tmp_path, state_dir=state)):
        assert ("<memory>" in text) == (value != "off")
        assert ("- fact: First line." in text) == (value != "off")
        assert (" The edit tools can create, update and delete <name>.md files here." in text) == (
            value == "write"
        )
        assert ("<decisions>" in text and "This one." in text) == (value != "off")
    assert memory.decisions_path(state).exists() == (value != "off")
