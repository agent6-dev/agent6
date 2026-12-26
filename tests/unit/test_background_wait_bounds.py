# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Background reads share the run's command check-in bound."""

from __future__ import annotations

import pathlib
import time
from typing import Any

import pytest

from agent6.harness import loop, loop_conversation, toolset
from agent6.harness.parallel import work as child_work
from agent6.sessions import ipc_steer
from agent6.tools import dispatch
from tests.sandbox import test_command_checkin as command_env
from tests.unit import test_children_background as child_env


def _parent(
    tmp_path: pathlib.Path, checkin: float
) -> tuple[dispatch.ToolDispatcher, loop.Harness, child_env._Children]:
    """Return a run's tools, its loop, and the spawner whose children the test ends."""
    repo = tmp_path / "repo"
    child_env._init_repo(repo)
    children = child_env._Children(repo, "run")
    harness = child_env._harness(repo, tmp_path / "run", None, children, max_turns=3)
    cfg = harness.dispatcher.config
    cfg = cfg.model_copy(
        update={"harness": cfg.harness.model_copy(update={"command_checkin_s": checkin})}
    )
    d = dispatch.ToolDispatcher(
        root=repo, config=cfg, isolation="none", session_dir=tmp_path / "run"
    )
    d.children = child_work.ChildWork(harness)
    return d, harness, children


@pytest.mark.parametrize("kind", ["command", "child", "next child"])
@pytest.mark.parametrize(
    ("checkin", "wait_s", "minimum", "capped"),
    [
        (0.2, 4, 0.15, True),
        (4, 0.2, 0.15, False),
        (0, 0.2, 0.15, False),
        (0.2, None, 0.15, True),
        (0, None, 0, False),
        (0.2, 0, 0, False),
    ],
    ids=["capped", "shorter", "disabled", "default", "disabled-default", "poll"],
)
def test_background_wait_uses_the_shorter_enabled_interval(
    tmp_path: pathlib.Path,
    kind: str,
    checkin: float,
    wait_s: float | None,
    minimum: float,
    capped: bool,
) -> None:
    """An explicit wait cannot bypass the check-in, and zero cannot suppress an explicit wait."""
    if kind == "command":
        d = command_env._dispatcher(tmp_path, checkin)
        d.dispatch("run_command", {"argv": ["sleep", "30"], "background": True})
        handle = "bg1"
    else:
        d, harness, _children = _parent(tmp_path, checkin)
        child_env._start(harness.parallel, ("", "work"))
        handle = "run-p1-l1" if kind == "child" else ""
        if kind == "next child" and wait_s is None:
            minimum, capped = 0, False
    args: dict[str, Any] = {"id": handle}
    if wait_s is not None:
        args["wait_s"] = wait_s
    try:
        started = time.monotonic()
        result = d.dispatch("read_background", args).to_wire()
        elapsed = time.monotonic() - started

        assert minimum <= elapsed < 2, f"wait took {elapsed:.2f}s"
        # The fake child has a future but no live worker record.
        if kind == "next child":
            assert "starting" in result["children"][0]
        else:
            assert result["state"] == ("running" if kind == "command" else "starting")
        note = "Wait ended at harness.command_checkin_s = 0.2s."
        assert (note in result.get("output", "")) is capped
    finally:
        d.close()


@pytest.mark.parametrize("ends", ["before the wait", "as the wait runs out"])
def test_a_reply_that_lists_a_childs_end_does_not_blame_the_checkin(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, ends: str
) -> None:
    """A wait listed a child as ended beside `Wait ended at harness.command_checkin_s`."""
    d, harness, children = _parent(tmp_path, 0.4)
    wait_for = child_work.wait_for

    def late(*args: Any) -> bool:
        time.sleep(0.4)
        children.end("run-p1-l1")
        return wait_for(*args)

    try:
        child_env._start(harness.parallel, ("2", "work"))
        if ends == "before the wait":
            children.end("run-p1-l1")
        else:
            monkeypatch.setattr(child_work, "wait_for", late)
        reply = d.dispatch("read_background", {"wait_s": 4}).to_wire()
        assert "ended, task pending" in reply["children"][0]
        assert "output" not in reply

        monkeypatch.setattr(child_work, "wait_for", wait_for)
        assert harness.parallel.settle(loop_conversation.Conversation(), 2)
        reply = d.dispatch("read_background", {"wait_s": 4}).to_wire()
        assert reply["output"] == "Wait ended at harness.command_checkin_s = 0.4s."
    finally:
        d.close()


@pytest.mark.parametrize("checkin", [0, 0.2, 5])
def test_background_tool_text_states_the_resolved_wait_bound(
    tmp_path: pathlib.Path, checkin: float
) -> None:
    """The model reads the interval actually bounding its waits, including a disabled cap."""
    d = command_env._dispatcher(tmp_path, checkin)
    try:
        description = next(
            t.description for t in toolset.tool_definitions(d) if t.name == "read_background"
        )
        assert f"`harness.command_checkin_s` ({checkin:g}s)" in description
        assert "Waits are bounded by that interval when it is above 0." in description
    finally:
        d.close()


def test_a_steer_does_not_claim_the_checkin_ended_a_wait(tmp_path: pathlib.Path) -> None:
    """An early operator interruption must not be reported as the check-in timeout."""
    d = command_env._dispatcher(tmp_path, 2)
    try:
        d.dispatch("run_command", {"argv": ["sleep", "30"], "background": True})
        ipc_steer.submit_steer(tmp_path / "session", "inspect output")
        answer = d.dispatch("read_background", {"id": "bg1", "wait_s": 4}).to_wire()
        assert "harness.command_checkin_s" not in answer["output"]
        assert answer["still_running"] is True
    finally:
        d.close()
