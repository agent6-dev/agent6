# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What a gated call says of its approval: a stop ended the wait, or the operator denied it.

The front-ends' own approvers wait here, so a stop and an answer reach the gate as in a run.
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
from collections.abc import Callable
from typing import Any

import pytest

from agent6 import portable
from agent6.app import stop
from agent6.app.machine import agent
from agent6.config import model as config_model
from agent6.sessions import event_log, ipc_approvals, process
from agent6.tools import dispatch, mcp_client, operator_prompts, tool_errors
from agent6.ui import steer
from agent6.ui.cli import interact, steer_menu, steer_tty
from tests import harness_env
from tests.unit import test_mcp_client

_CALLS: dict[str, dict[str, Any]] = {
    "run_command": {"argv": ["true"]},
    "run_verify_command": {},
    "mcp__fake__echo": {"text": "hi"},
    "fetch": {"url": "https://docs.example/a"},
}
_DENY_ALL = 'not approved: the operator answered "deny all" for'
# What each call answers to a no, and to the standing deny its prompt offers.
_DENIED = {
    ("run_command", "n"): "run_command not approved: it was answered no",
    ("run_command", "d"): f"run_command {_DENY_ALL} commands this session",
    ("run_verify_command", "n"): "run_verify_command not approved: it was answered no",
    ("run_verify_command", "d"): f"run_verify_command {_DENY_ALL} commands this session",
    ("mcp__fake__echo", "n"): (
        "mcp__fake__echo not approved (set [mcp.servers.fake].approve = 'allow' to stop asking)"
    ),
    ("mcp__fake__echo", "d"): f"mcp__fake__echo {_DENY_ALL} server 'fake' this session",
    ("fetch", "n"): "fetch not approved for docs.example (add it to sandbox.hosts to allow it)",
    ("fetch", "d"): "fetch refused for docs.example: the operator denied this host for the session",
}


def _says(value: str | None) -> Callable[..., str | None]:
    """A stand-in that returns the value whatever it is asked."""

    def says(*_args: object, **_kwargs: object) -> str | None:
        return value

    return says


def _armed(menu: Callable[[], None]) -> steer.SteerState:
    """The steer state of a run whose operator pressed Ctrl-C before the approval."""
    return steer.SteerState(
        requested=lambda: True,
        clear=lambda: None,
        prompt=lambda: None,
        restore=lambda: None,
        interrupt=lambda: False,
        reset_stage=lambda: None,
        armed=lambda: True,
        prompt_now=menu,
    )


def _journal(session_dir: pathlib.Path, *, stopped: bool) -> event_log.EventSink:
    """The journal of a live run; with `stopped`, a stop lands as soon as an approval is open."""
    process.write_worker_pid(session_dir, os.getpid(), execution="e1")
    events = event_log.EventSink(session_dir / "logs.jsonl")

    def end_the_wait(row: dict[str, Any]) -> None:
        if row["type"] == "approval.prompt":
            assert stop.stop_session(session_dir, execution="e1", request_only=True).ok

    if stopped:
        events.subscribe(end_the_wait)
    return events


def _rows(session_dir: pathlib.Path, event_type: str) -> list[dict[str, Any]]:
    lines = (session_dir / "logs.jsonl").read_text(encoding="utf-8").splitlines()
    return [row for row in map(json.loads, lines) if row["type"] == event_type]


@pytest.mark.parametrize("tool", list(_CALLS))
@pytest.mark.parametrize(
    ("typed", "stopped"),
    [("", True), ("n", False), ("n", True), ("d", True)],
    ids=["stop", "no", "no-then-stop", "deny-all-then-stop"],
)
def test_a_call_says_whether_a_stop_or_the_operator_ended_its_approval(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, tool: str, typed: str, stopped: bool
) -> None:
    """A stop read as `not approved` for an MCP call and a fetch, and a no as a stop for a command.

    The pause menu opens right after the operator's answer, so a `/stop` there follows a denial.
    """
    session_dir = tmp_path / "run"
    session_dir.mkdir()
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: bool(typed))
    monkeypatch.setattr(steer_tty, "tty_message", _says(None))
    monkeypatch.setattr(steer_tty, "tty_prompt", _says(typed))

    def menu() -> None:
        steer_menu.pause_line("/stop" if stopped else "", session_dir)

    events = _journal(session_dir, stopped=not typed)
    config = config_model.Config.model_validate(
        {
            "sandbox": {"run_commands": "ask"},
            "harness": {"verify": {"command": ["true"]}},
            "mcp": {"enabled": True, "servers": {"fake": {"command": ["true"]}}},
        }
    )
    server = mcp_client.MCPServerSpec(
        name="fake",
        command=test_mcp_client._fake_server_argv(),
        startup_timeout_s=5.0,
        call_timeout_s=5.0,
    )
    started = [server] if tool == "mcp__fake__echo" else []
    with contextlib.closing(mcp_client.MCPManager.start(started)) as manager:
        dispatcher = dispatch.ToolDispatcher(
            root=tmp_path,
            config=config,
            isolation="full",
            mcp_manager=manager,
            session_dir=session_dir,
            events=events,
            prompts=operator_prompts.OperatorPrompts(
                approver=interact.build_approver(session_dir, steer_cell=[_armed(menu)]),
                journal=events.emit,
                session_dir=session_dir,
            ),
            execution_id="e1",
        )
        with pytest.raises(tool_errors.ToolDeniedError) as refused:
            dispatcher.dispatch(tool, _CALLS[tool], mcp=harness_env.mcp_offer(dispatcher))
    assert (dispatcher.stop() is not None) is stopped
    waited = not typed
    stop_text = f"{tool} not run: the run was asked to stop while awaiting approval"
    assert str(refused.value) == (stop_text if waited else _DENIED[tool, typed])
    (result,) = _rows(session_dir, "tool.result")
    assert result["summary"] == str(refused.value)
    assert result.get("stopped_by_operator", False) is waited
    for gate in _rows(session_dir, "verify.end"):
        assert gate["outcome"] == ("interrupted" if waited else "denied")
        assert gate["exit_code"] is None and gate["stdout_truncated"] is False


@pytest.mark.parametrize(
    ("attached", "away", "tty", "source"),
    [
        (True, "", False, "await-frontend"),
        (True, "deny", False, "away-deny"),
        (False, "wait", False, "await-frontend"),
        (False, "", True, "stdin"),
    ],
)
def test_a_stopped_wait_is_no_answer_whoever_was_asked(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    attached: bool,
    away: str,
    tty: bool,
    source: str,
) -> None:
    """The run's approver gave a stop the `no` it gives an operator's denial."""
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: tty)
    monkeypatch.setattr(ipc_approvals, "away_mode", _says(away))
    monkeypatch.setattr(steer_tty, "tty_prompt", _says(None))
    events = _journal(tmp_path, stopped=True)
    if attached:
        process.register_frontend(tmp_path, os.getpid())
    prompts = operator_prompts.OperatorPrompts(
        approver=interact.build_approver(tmp_path), journal=events.emit, session_dir=tmp_path
    )
    answer = prompts.approve("Allow run_command: ls", scope=ipc_approvals.COMMAND_SCOPE)
    assert (answer.approved, answer.stopped, answer.source) == (False, True, source)
    (row,) = _rows(tmp_path, "approval.answer")
    assert (row["approved"], row["source"]) == (False, source)


@pytest.mark.parametrize(("away", "source"), [("", "headless"), ("wait", "await-frontend")])
def test_a_stopped_wait_in_a_machine_is_no_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, away: str, source: str
) -> None:
    """A stop at a machine's front-end read as a machine with nobody to ask."""
    instance, state = tmp_path / "inst", tmp_path / "inst" / "0000-review"
    state.mkdir(parents=True)
    monkeypatch.setattr(ipc_approvals, "away_mode", _says(away))
    process.register_frontend(instance, os.getpid())
    bridges = agent._build_machine_bridges(instance, state, _journal(state, stopped=True))
    answer = bridges.prompts.approve("Allow fetch: docs.example /a", scope="host.docs.example")
    assert (answer.approved, answer.stopped, answer.source) == (False, True, source)
