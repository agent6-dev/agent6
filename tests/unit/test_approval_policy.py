"""An approval describes the command sandbox of the execution that asked."""

from __future__ import annotations

import json
import os
import pathlib
import sys
from collections.abc import Callable

import pytest

from agent6 import kinds, portable
from agent6.sessions import event_log, ipc_approvals, journal, journal_operator, process
from agent6.tools import operator_prompts
from agent6.ui.cli import console_render, interact, plan_watch, steer_tty
from agent6.ui.web import model
from agent6.viewmodel import tail
from agent6.viewmodel.session import state, view


def _target(isolation: str, network: str) -> journal.ExecutionTarget:
    return journal.ExecutionTarget(
        target_id="target",
        execution_id="first",
        target=kinds.ExecutionTargetStamp(
            transport="container" if isolation == "container" else "local",
            host_root=pathlib.Path("/work"),
            command_root=pathlib.Path("/work"),
            user=None,
            home=None,
            environment=kinds.ExecutionEnvironmentPolicy(inherit=False, variable_names=()),
            controls=tuple(
                kinds.EffectiveControl(f"sandbox.{leaf}", "auto", value, "", "agent6")
                for leaf, value in (("isolation", isolation), ("network", network))
                if value
            ),
        ),
    )


@pytest.mark.parametrize(
    ("isolation", "network", "expected"),
    [
        ("full", "session", "runs under isolation full · network session"),
        ("full", "listed", "runs under isolation full · network listed"),
        ("partial", "host", "runs under isolation partial · network host"),
        ("none", "host", "runs unsandboxed on this machine · network host"),
        ("container", "container", "runs under isolation container · network container"),
        ("full", "", "runs under isolation full · network unknown"),
        ("auto", "auto", "runs under isolation unknown · network unknown"),
    ],
)
def test_approval_uses_only_effective_command_controls(
    isolation: str, network: str, expected: str
) -> None:
    assert (
        _line(isolation, network, ipc_approvals.COMMAND_SCOPE, "Allow run_command: pwd") == expected
    )


def test_the_sandbox_describes_neither_a_server_nor_a_fetch() -> None:
    assert _line("none", "host", "mcp.server", "Allow lookup: {}") == (
        "command sandbox: isolation none · network host"
    )
    assert _line("full", "session", "host.example.org", "Allow fetch: example.org /") == (
        "command sandbox: isolation full · network session"
    )


def test_a_relay_cannot_claim_the_parent_sandbox() -> None:
    prompt = "[child 1 task] Allow run_command: pwd"
    assert _line("full", "listed", ipc_approvals.COMMAND_SCOPE, prompt) == (
        "command sandbox: isolation unknown · network unknown"
    )


_RELAYED = "[attempt 1 task] Allow run_command: pwd"


@pytest.mark.parametrize(
    ("isolation", "network", "scope", "expected"),
    [
        ("full", "session", "command", "runs under isolation full · network session"),
        ("none", "host", "command", "runs unsandboxed on this machine · network host"),
        ("full", "unknown", "command", "runs under isolation full · network unknown"),
        ("full", "session", "mcp.s", "command sandbox: isolation full · network session"),
        ("none", "host", "", "command sandbox: isolation none · network host"),
    ],
)
def test_a_relayed_approval_reads_the_childs_own_sandbox(
    isolation: str, network: str, scope: str, expected: str
) -> None:
    """One rule words an approval, relayed or not; the parent runs under another isolation."""
    carried = {"isolation": isolation, "network": network}
    assert _line("partial", "listed", scope, _RELAYED, carried) == expected


@pytest.mark.parametrize(
    "carried", [None, "full", {}, {"isolation": "full"}, {"isolation": 1, "network": 2}]
)
def test_a_row_without_a_whole_sandbox_reads_unknown(carried: object) -> None:
    """An older journal names no sandbox on a relayed prompt."""
    assert _line("full", "session", ipc_approvals.COMMAND_SCOPE, _RELAYED, carried) == (
        "command sandbox: isolation unknown · network unknown"
    )


def _line(isolation: str, network: str, scope: str, prompt: str, sandbox: object = None) -> str:
    folded = state.fold_session(
        [
            {"type": "execution.target", **_target(isolation, network).model_dump()},
            {
                "type": "approval.prompt",
                "id": "a",
                "scope": scope,
                "prompt": prompt,
                "answers": ipc_approvals.SCOPE_ANSWERS,
                "sandbox": sandbox,
            },
        ]
    )
    wire = view.session_state_as_dict(folded)
    json.dumps(wire["approvals"])  # what `attach --json` and the web send
    return wire["approvals"][0]["policy_line"]


@pytest.mark.parametrize(
    ("execution", "prefix", "expected"),
    [
        ("first", "", "runs under isolation partial · network host"),
        ("second", "", "runs under isolation unknown · network unknown"),
        ("first", "[child 1 task] ", "command sandbox: isolation unknown · network unknown"),
    ],
)
def test_attach_shows_the_asking_executions_sandbox(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    execution: str,
    prefix: str,
    expected: str,
) -> None:
    """An attached approval neither omits the policy nor borrows another execution's."""
    process.write_worker_pid(tmp_path, os.getpid())
    log = tmp_path / "logs.jsonl"
    events = event_log.EventSink(log)
    events.emit(_target("partial", "host"))
    events.emit(journal.SessionStart(user_task="check", mode="run", execution_id=execution))
    events.emit(
        journal_operator.ApprovalPrompt(
            id="approval-1",
            prompt=f"{prefix}Allow run_command: pwd",
            scope=ipc_approvals.COMMAND_SCOPE,
            answers=ipc_approvals.SCOPE_ANSWERS,
        )
    )

    def answer(rendered: str, *, plain: str, until: Callable[[], bool]) -> str:
        assert expected in rendered and expected in plain
        return "no"

    monkeypatch.setattr(steer_tty, "tty_prompt", answer)
    front = plan_watch._CliFrontEnd(tmp_path, console_render.ConsoleView(sys.stdout))
    (prompt,) = front.open_prompts_at_attach(log)
    front.handle(prompt)
    assert ipc_approvals.read_answer(tmp_path, "approval-1", timeout_s=0) == "no"


def test_the_terminal_attach_and_the_web_show_the_childs_sandbox(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The parent runs under `partial`, its child under `full`."""
    process.write_worker_pid(tmp_path, os.getpid())
    log = tmp_path / "logs.jsonl"
    events = event_log.EventSink(log)
    events.emit(_target("partial", "host"))
    events.emit(journal.SessionStart(user_task="check", mode="run", execution_id="first"))
    prompts = operator_prompts.OperatorPrompts(
        approver=interact.build_approver(tmp_path), journal=events.emit, session_dir=tmp_path
    )
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: True)
    expected = "runs under isolation full · network session"
    shown: list[str] = []

    def attached(rendered: str, *, plain: str, until: Callable[[], bool]) -> str:
        shown.append("attach")
        assert expected in rendered and expected in plain
        return "yes"

    def terminal(rendered: str, *, plain: str, until: Callable[[], bool]) -> None:
        shown.append("terminal")
        assert expected in rendered and expected in plain
        folded = state.fold_session(tail.tail_events(log, follow=False))
        assert view.session_state_as_dict(folded)["approvals"][-1]["policy_line"] == expected
        monkeypatch.setattr(steer_tty, "tty_prompt", attached)
        front = plan_watch._CliFrontEnd(tmp_path, console_render.ConsoleView(sys.stdout))
        (prompt,) = front.open_prompts_at_attach(log)
        front.handle(prompt)
        assert until()

    monkeypatch.setattr(steer_tty, "tty_prompt", terminal)
    verdict = prompts.approve(
        _RELAYED,
        scope=ipc_approvals.COMMAND_SCOPE,
        sandbox=kinds.ApprovalSandbox(isolation="full", network="session"),
    )
    assert verdict.approved and shown == ["terminal", "attach"]


def test_terminal_and_machine_follow_the_current_execution(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new execution without a target must not inherit the old prompt's sandbox."""
    session = tmp_path / "states" / "0001-check"
    session.mkdir(parents=True)
    events = event_log.EventSink(session / "logs.jsonl")
    prompts = operator_prompts.OperatorPrompts(
        approver=interact.build_approver(session), journal=events.emit, session_dir=session
    )
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: True)
    lines: list[str] = []

    def answer(rendered: str, *, plain: str, until: Callable[[], bool]) -> None:
        snap = model.machine_reasoning_snapshot(tmp_path)
        line = snap["approvals"][-1]["policy_line"]
        assert line in rendered and line in plain
        lines.append(line)
        assert ipc_approvals.write_answer(session, snap["open_approval"], "yes")
        assert until()

    monkeypatch.setattr(steer_tty, "tty_prompt", answer)
    events.emit(_target("partial", "host"))
    for execution in ("first", "second"):
        events.emit(journal.SessionStart(user_task="check", mode="run", execution_id=execution))
        verdict = prompts.approve("Allow run_command: pwd", scope=ipc_approvals.COMMAND_SCOPE)
        assert verdict.approved and verdict.source == "frontend"
        snap = model.machine_reasoning_snapshot(tmp_path)
        assert snap["open_approval"] is None
        assert all("policy_line" not in row for row in snap["approvals"])
    assert lines == [
        "runs under isolation partial · network host",
        "runs under isolation unknown · network unknown",
    ]
