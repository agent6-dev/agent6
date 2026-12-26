# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A pick of the model or the effort waits in the session's queue until a turn takes it."""

from __future__ import annotations

import functools
import pathlib
from collections.abc import Callable
from typing import Any
from unittest import mock

import pytest

from agent6.config import model as config_model
from agent6.harness import (
    driver_parts,
    loop,
    loop_conversation,
    loop_state,
    loop_steer,
    operator_bridge,
    run_chain,
)
from agent6.sessions import ipc_requests
from tests.unit.test_session_role import (  # noqa: F401  # fixtures
    calls,
    configure,
    directory,
    ran,
    repo,
    resume,
    start,
)


def test_each_command_queues_its_own_request_and_the_loop_joins_them(
    tmp_path: pathlib.Path,
) -> None:
    """Two processes that write at once lose nothing, and the later value of a field wins."""
    ipc_requests.request_driver(tmp_path, model="small")
    ipc_requests.request_driver(tmp_path, effort="high")
    ipc_requests.request_driver(tmp_path, model="deep")
    assert ipc_requests.take_driver_pick(tmp_path) == ipc_requests.DriverPick(
        "deep", "high", ("model small", "effort high", "model deep")
    )
    assert ipc_requests.take_driver_pick(tmp_path) is None


def test_one_call_with_both_queues_the_model_before_the_effort(tmp_path: pathlib.Path) -> None:
    """A model and its effort picked together reach the loop as one pick, in that order."""
    ipc_requests.request_driver(tmp_path, model="anthropic/claude-opus-5-6", effort="inherit")
    files = sorted(ipc_requests.queue_path(tmp_path).iterdir())
    assert [path.read_text() for path in files] == [
        "model anthropic/claude-opus-5-6",
        "effort inherit",
    ]
    assert {path.suffix for path in files} == {".driver"}
    pick = ipc_requests.take_driver_pick(tmp_path)
    assert pick is not None
    assert (pick.model, pick.effort) == ("anthropic/claude-opus-5-6", "inherit")


def test_an_effort_alone_names_no_model(tmp_path: pathlib.Path) -> None:
    """An effort alone leaves the model to the session."""
    ipc_requests.request_driver(tmp_path, effort="low")
    assert ipc_requests.take_driver_pick(tmp_path) == ipc_requests.DriverPick(
        "", "low", ("effort low",)
    )


def test_a_parked_run_stays_parked_over_a_waiting_pick(tmp_path: pathlib.Path) -> None:
    """The parked wait takes the other requests and leaves a pick: a pick starts no turn."""
    ipc_requests.request_driver(tmp_path, model="small")
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(tmp_path),
            config=config_model.Config(),
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(execution_id="execution"),
        logger=lambda _line: None,
        bridge=operator_bridge.OperatorBridge(
            take_requests=lambda: ipc_requests.drain_requests(tmp_path)
        ),
    )
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    conversation = loop_conversation.Conversation()
    assert loop_steer.take_requests(wf, state, conversation) is False
    assert len(conversation) == 0
    assert ipc_requests.take_driver_pick(tmp_path) == ipc_requests.DriverPick(
        "small", "", ("model small",)
    )


@pytest.mark.parametrize(
    ("picks", "argv", "note"),
    [
        ([{"model": "small"}], ["--model", "deep"], "dropped the typed pick: model small"),
        (
            [{"model": "small"}, {"effort": "high"}],
            ["--effort", "low"],
            "dropped the typed picks: model small, effort high",
        ),
    ],
)
def test_a_resume_with_a_flag_drops_the_waiting_picks_and_names_them(
    configure: Callable[..., None],  # noqa: F811
    calls: list[dict[str, Any]],  # noqa: F811
    capsys: pytest.CaptureFixture[str],
    picks: list[dict[str, str]],
    argv: list[str],
    note: str,
) -> None:
    """A pick that no turn took must not undo the flag of the resume that follows it."""
    assert start() == 0
    for pick in picks:
        ipc_requests.request_driver(directory(), **pick)
    capsys.readouterr()
    assert resume(*argv) == 0
    notes = [line for line in capsys.readouterr().err.splitlines() if "dropped" in line]
    assert notes == [f"[agent6] {note}"]
    assert ipc_requests.take_driver_pick(directory()) is None


def test_a_pick_that_no_turn_took_stays_queued_when_its_execution_ends(
    configure: Callable[..., None],  # noqa: F811
    calls: list[dict[str, Any]],  # noqa: F811
) -> None:
    """The end of an execution drops no pick: the next one finds it."""
    assert start() == 0
    ipc_requests.request_driver(directory(), effort="high")
    files = sorted(ipc_requests.queue_path(directory()).iterdir())
    assert [path.read_text() for path in files] == ["effort high"]
