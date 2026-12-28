# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What the session already answered for a scope: one reader of the markers, one answer each."""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import threading
from typing import Any

import pytest

from agent6 import child_records, paths, portable
from agent6.app import frontend
from agent6.app.parallel import children, relay
from agent6.app.parallel import wait as child_wait
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.sessions import ipc_approvals, journal
from agent6.tools import dispatch, fetch, mcp_client, operator_prompts, tool_errors
from agent6.ui.cli import interact
from agent6.ui.cli import parallel as cli_parallel
from tests import harness_env, launch_env
from tests.unit import test_children_background, test_host_gate
from tests.unit.test_mcp_client import _fake_server_argv

_DENY_ALL_TEXT = 'not approved: the operator answered "deny all" for commands this session'


def _never(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
    pytest.fail(f"asked: {request.prompt}")


def _relay_command_ask(tmp_path: pathlib.Path, parent: pathlib.Path) -> str:
    """Relay one child's command ask to the run whose session is `parent`; return its answer."""
    child = tmp_path / "child"
    child.mkdir()
    ask = {
        "type": "approval.prompt",
        "id": "approval-1",
        "prompt": "Allow run_command: ls",
        "answers": list(ipc_approvals.SCOPE_ANSWERS),
        "scope": ipc_approvals.COMMAND_SCOPE,
    }
    events = [{"type": "session.start", "mode": "run", "user_task": "t"}, ask]
    (child / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (child / "manifest.json").write_text(json.dumps({"mode": "run", "session_id": "child"}))
    (child / "worker.pid").write_text(f"{os.getpid()}\nturn")
    prompts = operator_prompts.OperatorPrompts(approver=_never, session_dir=parent)
    relay.ChildWatch(prompts, parent)(child, "child", "waiting")
    return (ipc_approvals.approvals_path(child) / "approval-1.answer").read_text()


def test_the_standing_answer_reads_the_markers_deny_first(tmp_path: pathlib.Path) -> None:
    """A torn pair, written by a crash between a setter's write and its removal, denies."""
    assert ipc_approvals.standing_answer(tmp_path, ipc_approvals.COMMAND_SCOPE) == ""
    ipc_approvals.set_session_allow(tmp_path, ipc_approvals.COMMAND_SCOPE)
    assert ipc_approvals.standing_answer(tmp_path, ipc_approvals.COMMAND_SCOPE) == "session"
    (ipc_approvals.approvals_path(tmp_path) / "session.deny.command").write_text("1")
    assert ipc_approvals.standing_answer(tmp_path, ipc_approvals.COMMAND_SCOPE) == "session-deny"
    ipc_approvals.set_session_allow(tmp_path, "host.pypi.org")
    assert ipc_approvals.standing_answer(tmp_path, "host.pypi.org") == "session"
    ipc_approvals.set_session_deny(tmp_path, ipc_approvals.UNLISTED_HOSTS_SCOPE)
    for scope in ("host.pypi.org", "host.other.example", ipc_approvals.UNLISTED_HOSTS_SCOPE):
        assert ipc_approvals.standing_answer(tmp_path, scope) == "deny-unlisted", scope
    assert ipc_approvals.standing_answer(tmp_path, "mcp.web") == ""


def test_the_last_answer_for_a_scope_replaces_the_other(tmp_path: pathlib.Path) -> None:
    ipc_approvals.set_session_deny(tmp_path, ipc_approvals.COMMAND_SCOPE)
    ipc_approvals.set_session_allow(tmp_path, ipc_approvals.COMMAND_SCOPE)
    assert [p.name for p in ipc_approvals.approvals_path(tmp_path).iterdir()] == [
        "session.allow.command"
    ]
    ipc_approvals.set_session_deny(tmp_path, ipc_approvals.COMMAND_SCOPE)
    assert [p.name for p in ipc_approvals.approvals_path(tmp_path).iterdir()] == [
        "session.deny.command"
    ]


def test_replacing_editor_servers_drops_every_editor_answer_only(tmp_path: pathlib.Path) -> None:
    """An omitted server can come back with a different endpoint under the same name."""
    child = tmp_path / "child"
    child.mkdir()
    ipc_approvals.share_standing_answers(child, tmp_path)
    ipc_approvals.clear_editor_mcp_answers(child)
    keep = {
        "command": "session",
        "host.example.org": "session-deny",
        "mcp.editor": "session",
        "mcp.gone": "session-deny",
        "mcp.editor2": "session",
    }
    for scope, answer in keep.items():
        ipc_approvals.record_answer(tmp_path, answer, scope, ipc_approvals.SCOPE_ANSWERS)
    ipc_approvals.set_session_allow(tmp_path, "mcp.editor.gone")
    ipc_approvals.set_session_deny(tmp_path, "mcp.editor.other")
    ipc_approvals.clear_editor_mcp_answers(child)
    assert ipc_approvals.standing_answer(tmp_path, "mcp.editor.gone") == ""
    assert ipc_approvals.standing_answer(tmp_path, "mcp.editor.other") == ""
    assert {scope: ipc_approvals.standing_answer(tmp_path, scope) for scope in keep} == keep


def _deny_then_approve_all_on_detach(
    session: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ipc_approvals.record_answer(
        session, "session-deny", ipc_approvals.COMMAND_SCOPE, ipc_approvals.SCOPE_ANSWERS
    )
    monkeypatch.setattr(interact.portable, "has_controlling_tty", lambda: True)

    def _approve_all(*_args: object, **_kwargs: object) -> str:
        return "a"

    monkeypatch.setattr(interact.steer_tty, "tty_prompt", _approve_all)
    interact.prompt_detach_away_mode(session, frontend.approval_scopes(config_model.Config()))


def _deny_then_a_start_under_approve(
    session: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ipc_approvals.record_answer(
        session, "session-deny", ipc_approvals.COMMAND_SCOPE, ipc_approvals.SCOPE_ANSWERS
    )
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "approve")
    frontend.settle_away_mode(session, config_model.Config(), can_ask=False)


def _approve_then_deny(session: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "approve")
    frontend.apply_spawned_away_default(session, frontend.approval_scopes(config_model.Config()))
    ipc_approvals.record_answer(
        session, "session-deny", ipc_approvals.COMMAND_SCOPE, ipc_approvals.SCOPE_ANSWERS
    )


def _torn_pair(session: pathlib.Path, _monkeypatch: pytest.MonkeyPatch) -> None:
    ipc_approvals.approvals_path(session).mkdir(parents=True)
    for name in ("session.allow.command", "session.deny.command"):
        (ipc_approvals.approvals_path(session) / name).write_text("1")


@pytest.mark.parametrize(
    ("setup", "allowed"),
    [
        (_deny_then_approve_all_on_detach, True),
        (_deny_then_a_start_under_approve, False),
        (_approve_then_deny, False),
        (_torn_pair, False),
    ],
)
def test_the_gate_the_policy_and_the_relay_agree_on_a_commands_markers(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, setup: Any, allowed: bool
) -> None:
    """The run's gate let an allow win and the relay let a deny win, over the same two markers."""
    session = tmp_path / "run"
    session.mkdir()
    setup(session, monkeypatch)
    gate = operator_prompts.OperatorPrompts(approver=_never, session_dir=session)
    assert (
        gate.approve("Allow run_command: ls", scope=ipc_approvals.COMMAND_SCOPE).approved is allowed
    )
    assert ipc_approvals.effective_run_commands("ask", session) == ("allow" if allowed else "deny")
    assert _relay_command_ask(tmp_path, session) == ("session" if allowed else "session-deny")


class _Queue:
    """The gate's lock, which lets the first answer wait until a second ask queues on it."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._arrived = threading.Condition()
        self._count = 0

    def acquire(self, blocking: bool = True) -> bool:
        return self._lock.acquire(blocking)

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> None:
        with self._arrived:
            self._count += 1
            self._arrived.notify_all()
        self._lock.acquire()

    def __exit__(self, *_exc: object) -> None:
        self._lock.release()

    def wait_for(self, count: int) -> None:
        with self._arrived:
            assert self._arrived.wait_for(lambda: self._count >= count, timeout=5)


class _FirstAnswerWaits:
    """The operator: answers the first ask once a second has queued, and records each ask."""

    def __init__(self, queue: _Queue, first: str) -> None:
        self.queue = queue
        self.first = first
        self.asked: list[str] = []

    def __call__(
        self, request: operator_prompts.ApprovalRequest, /
    ) -> operator_prompts.ApprovalAnswer:
        self.asked.append(request.prompt)
        if len(self.asked) == 1:
            self.queue.wait_for(2)
        return operator_prompts.ApprovalAnswer(self.first, "frontend")


@pytest.mark.parametrize(
    ("first", "scopes", "approved"),
    [
        ("session", ("command", "command"), True),
        ("session-deny", ("command", "command"), False),
        ("session", ("host.pypi.org", "host.pypi.org"), True),
        ("deny-unlisted", ("host.pypi.org", "host.other.example"), False),
    ],
)
def test_a_queued_ask_takes_the_answer_given_while_it_waited(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    first: str,
    scopes: tuple[str, str],
    approved: bool,
) -> None:
    """An ask queued behind another was shown after the operator answered for its scope."""
    queue = _Queue()
    operator = _FirstAnswerWaits(queue, first)
    rows: list[journal.Event] = []
    prompts = operator_prompts.OperatorPrompts(
        approver=operator, journal=rows.append, session_dir=tmp_path
    )
    monkeypatch.setattr(prompts, "one_at_a_time", queue)
    answers = fetch.ANSWERS if scopes[0].startswith("host.") else ipc_approvals.SCOPE_ANSWERS
    second: list[operator_prompts.ApprovalAnswer] = []
    asking = threading.Thread(
        target=lambda: prompts.approve(f"ask {scopes[0]}", scope=scopes[0], answers=answers)
    )
    asking.start()
    queue.wait_for(1)
    second.append(prompts.approve(f"ask {scopes[1]}", scope=scopes[1], answers=answers))
    asking.join(5)
    assert operator.asked == [f"ask {scopes[0]}"]
    (answer,) = second
    assert (answer.approved, answer.source) == (approved, "session")
    assert [type(row).__name__ for row in rows] == [
        "ApprovalPrompt",
        "ApprovalAnswer",
        "ApprovalAnswer",
    ]


def test_a_command_the_marker_denied_reads_deny_all(tmp_path: pathlib.Path) -> None:
    """A command the session's "deny all" answered read "it was answered no"."""
    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": "ask"}})
    prompts = operator_prompts.OperatorPrompts(approver=_never, session_dir=tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg, prompts=prompts, session_dir=tmp_path)
    ipc_approvals.set_session_deny(tmp_path, ipc_approvals.COMMAND_SCOPE)
    with pytest.raises(tool_errors.ToolDeniedError) as denied:
        d.run_setup(("true",))
    assert str(denied.value) == f"setup_command {_DENY_ALL_TEXT}"


def test_a_relayed_answer_answers_the_runs_own_queued_fetch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run's fetch queued behind a child's relayed ask was shown after "deny unlisted"."""

    def _read(checked: fetch.Checked) -> fetch.Fetched:
        pytest.fail(f"fetched {checked.url}")

    monkeypatch.setattr(fetch, "fetch_url", _read)
    parent = tmp_path / "run"
    parent.mkdir()
    queue = _Queue()
    operator = _FirstAnswerWaits(queue, "deny-unlisted")
    prompts = operator_prompts.OperatorPrompts(approver=operator, session_dir=parent)
    monkeypatch.setattr(prompts, "one_at_a_time", queue)
    d = dispatch.ToolDispatcher(
        root=tmp_path,
        config=config_model.Config(),
        isolation="full",
        prompts=prompts,
        session_dir=parent,
    )
    child = tmp_path / "child"
    child.mkdir()
    ask = {
        "type": "approval.prompt",
        "id": "approval-1",
        "prompt": "Allow fetch: docs.example /a",
        "answers": list(fetch.ANSWERS),
        "scope": "host.docs.example",
    }
    events = [{"type": "session.start", "mode": "run", "user_task": "t"}, ask]
    (child / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (child / "manifest.json").write_text(json.dumps({"mode": "run", "session_id": "child"}))
    (child / "worker.pid").write_text(f"{os.getpid()}\nturn")
    relaying = threading.Thread(
        target=relay.ChildWatch(prompts, parent), args=(child, "child", "waiting")
    )
    relaying.start()
    queue.wait_for(1)
    with pytest.raises(
        tool_errors.ToolDeniedError,
        match=re.escape(
            "fetch refused for other.example: the operator denied unlisted hosts for the session"
        ),
    ):
        d.dispatch("fetch", {"url": "https://other.example/a"})
    relaying.join(5)
    assert operator.asked == ["[child] Allow fetch: docs.example /a"]
    assert (
        ipc_approvals.approvals_path(child) / "approval-1.answer"
    ).read_text() == "deny-unlisted"


def test_a_standing_answer_does_not_wait_for_the_gate(tmp_path: pathlib.Path) -> None:
    """An ask the session already answered waited behind one the operator had not answered."""
    ipc_approvals.set_session_allow(tmp_path, ipc_approvals.COMMAND_SCOPE)
    prompts = operator_prompts.OperatorPrompts(approver=_never, session_dir=tmp_path)
    held, release = threading.Event(), threading.Event()

    def _hold() -> None:
        with prompts.one_at_a_time:
            held.set()
            release.wait(5)

    holder = threading.Thread(target=_hold)
    holder.start()
    assert held.wait(5)
    answered: list[operator_prompts.ApprovalAnswer] = []
    asking = threading.Thread(
        target=lambda: answered.append(
            prompts.approve("Allow run_command: ls", scope=ipc_approvals.COMMAND_SCOPE)
        )
    )
    asking.start()
    asking.join(2)
    while_held = list(answered)
    release.set()
    holder.join(5)
    asking.join(5)
    assert [answer.approved for answer in while_held] == [True]


@pytest.mark.parametrize("denied", [ipc_approvals.COMMAND_SCOPE, "mcp.notes"])
def test_a_start_under_approve_keeps_a_scopes_deny_all(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, denied: str
) -> None:
    """A launcher's `AGENT6_DETACHED_AWAY=approve` replaced the operator's "deny all"."""
    cfg = config_model.Config.model_validate(
        {"mcp": {"enabled": True, "servers": {"notes": {"command": ["true"]}}}}
    )
    ipc_approvals.record_answer(tmp_path, "session-deny", denied, ipc_approvals.SCOPE_ANSWERS)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "approve")
    frontend.settle_away_mode(tmp_path, cfg, can_ask=False)
    after_one = sorted(p.name for p in ipc_approvals.approvals_path(tmp_path).iterdir())
    frontend.settle_away_mode(tmp_path, cfg, can_ask=False)
    after_two = sorted(p.name for p in ipc_approvals.approvals_path(tmp_path).iterdir())
    answers = {
        scope: ipc_approvals.standing_answer(tmp_path, scope)
        for scope in frontend.approval_scopes(cfg)
    }
    granted = {scope: "session" for scope in answers if scope != denied}
    assert answers == {**granted, denied: "session-deny"}
    assert after_two == after_one


def _mcp_dispatcher(
    tmp_path: pathlib.Path, prompts: operator_prompts.OperatorPrompts
) -> tuple[dispatch.ToolDispatcher, mcp_client.MCPManager]:
    """A dispatcher over the in-tree fake MCP server `fake`, asking under `prompts`."""
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"run_commands": "ask"},
            "mcp": {"enabled": True, "servers": {"fake": {"command": ["true"]}}},
        }
    )
    spec = mcp_client.MCPServerSpec(
        name="fake", command=_fake_server_argv(), startup_timeout_s=5.0, call_timeout_s=5.0
    )
    mgr = mcp_client.MCPManager.start([spec])
    d = dispatch.ToolDispatcher(
        root=tmp_path, config=cfg, mcp_manager=mgr, prompts=prompts, session_dir=tmp_path
    )
    return d, mgr


def test_an_mcp_call_a_deny_all_refuses_says_so(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An MCP call the operator's "deny all" refused said to set `approve` to stop asking."""
    queue = _Queue()
    operator = _FirstAnswerWaits(queue, "session-deny")
    prompts = operator_prompts.OperatorPrompts(approver=operator, session_dir=tmp_path)
    monkeypatch.setattr(prompts, "one_at_a_time", queue)
    d, mgr = _mcp_dispatcher(tmp_path, prompts)
    refused: list[str] = []

    def _call() -> None:
        try:
            d.dispatch("mcp__fake__echo", {"text": "hi"}, mcp=harness_env.mcp_offer(d))
        except tool_errors.ToolDeniedError as exc:
            refused.append(str(exc))

    try:
        first = threading.Thread(target=_call)
        first.start()
        queue.wait_for(1)
        _call()
        first.join(5)
    finally:
        mgr.close()
    deny_all = (
        "mcp__fake__echo not approved: the operator answered \"deny all\" for server 'fake'"
        " this session"
    )
    # The first answered "deny all" at its prompt; the second waited and took that answer.
    assert refused == [deny_all, deny_all]
    assert len(operator.asked) == 1


def test_a_plain_no_to_an_mcp_call_names_the_setting(tmp_path: pathlib.Path) -> None:
    def _no(_request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        return operator_prompts.ApprovalAnswer("no", "frontend")

    d, mgr = _mcp_dispatcher(tmp_path, operator_prompts.OperatorPrompts(approver=_no))
    try:
        with pytest.raises(tool_errors.ToolDeniedError) as denied:
            d.dispatch("mcp__fake__echo", {"text": "hi"}, mcp=harness_env.mcp_offer(d))
    finally:
        mgr.close()
    assert str(denied.value) == (
        "mcp__fake__echo not approved (set [mcp.servers.fake].approve = 'allow' to stop asking)"
    )


@pytest.mark.parametrize(
    ("scope", "tool", "commands"),
    [(ipc_approvals.COMMAND_SCOPE, "run_command", "deny"), ("mcp.fake", "mcp__fake__echo", "ask")],
)
def test_deny_all_on_the_run_withdraws_a_tool_its_child_was_allowed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, scope: str, tool: str, commands: str
) -> None:
    """A child kept its own "allow all" after a terminal start cleared the run's and it denied."""
    monkeypatch.setattr(ipc_approvals, "shared_standing", {})
    run = tmp_path / "run"
    run.mkdir()
    operator = test_host_gate._Operator("session", "session-deny")
    run_gate = operator_prompts.OperatorPrompts(approver=operator, session_dir=run)
    child, child_gate = test_host_gate._child(tmp_path, "child", relay.ChildWatch(run_gate, run))
    ipc_approvals.share_standing_answers(child, run)
    d, mgr = _mcp_dispatcher(child, child_gate)
    try:
        assert child_gate.approve(f"Allow {tool}", scope=scope).approved
        ipc_approvals.clear_session_grants(run)
        assert not run_gate.approve(f"Allow {tool}", scope=scope).approved
        assert ipc_approvals.standing_answer(child, scope) == "session-deny"
        assert tool not in d.available_tool_names()
    finally:
        mgr.close()
    assert ipc_approvals.effective_run_commands("ask", child) == commands
    assert len(operator.asked) == 2


def test_a_grandchild_reads_a_deny_recorded_on_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A grandchild's tools read its own markers, which a deny on the run never reached."""
    monkeypatch.setattr(ipc_approvals, "shared_standing", {})
    run = tmp_path / "run"
    run.mkdir()
    operator = test_host_gate._Operator("session-deny")
    run_gate = operator_prompts.OperatorPrompts(approver=operator, session_dir=run)
    child, child_gate = test_host_gate._child(tmp_path, "child", relay.ChildWatch(run_gate, run))
    grandchild, grandchild_gate = test_host_gate._child(
        tmp_path, "grandchild", relay.ChildWatch(child_gate, child)
    )
    ipc_approvals.share_standing_answers(child, run)
    ipc_approvals.share_standing_answers(grandchild, ipc_approvals.standing_dir(child))
    assert ipc_approvals.standing_dir(grandchild) == run
    assert not run_gate.approve("Allow run_command: ls", scope=ipc_approvals.COMMAND_SCOPE).approved
    assert ipc_approvals.effective_run_commands("ask", grandchild) == "deny"
    assert not grandchild_gate.approve(
        "Allow run_command: ls", scope=ipc_approvals.COMMAND_SCOPE
    ).approved
    assert len(operator.asked) == 1


def test_a_runs_terminal_start_clears_the_allows_its_child_holds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child kept its own "allow all" past the run's terminal start, which drops the run's."""
    monkeypatch.setattr(ipc_approvals, "shared_standing", {})
    run = tmp_path / "run"
    run.mkdir()
    operator = test_host_gate._Operator("session", "no")
    run_gate = operator_prompts.OperatorPrompts(approver=operator, session_dir=run)
    child, child_gate = test_host_gate._child(tmp_path, "child", relay.ChildWatch(run_gate, run))
    ipc_approvals.share_standing_answers(child, run)
    assert child_gate.approve("Allow run_command: ls", scope=ipc_approvals.COMMAND_SCOPE).approved
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: True)
    frontend.settle_away_mode(run, config_model.Config(), can_ask=True)
    assert not child_gate.approve(
        "Allow run_command: pip", scope=ipc_approvals.COMMAND_SCOPE
    ).approved
    assert [request.prompt for request in operator.asked] == [
        "[child child] Allow run_command: ls",
        "[child child] Allow run_command: pip",
    ]


@pytest.mark.parametrize("from_next_prompt", [False, True], ids=["new-command", "next"])
def test_an_allow_lasts_through_a_follow_up_at_next_but_not_a_new_command(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, from_next_prompt: bool
) -> None:
    """A terminal command's allow lasts through its follow-ups at `next`; a deny lasts both ways.

    With no test of `from_next_prompt`, either regression passed: allows dropped at each
    follow-up, or kept into a new terminal command.
    """
    monkeypatch.setattr(ipc_approvals, "shared_standing", {})
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: True)
    ipc_approvals.set_session_allow(tmp_path, ipc_approvals.COMMAND_SCOPE)
    ipc_approvals.set_session_deny(tmp_path, "mcp.notes")
    frontend.settle_away_mode(
        tmp_path, config_model.Config(), can_ask=True, from_next_prompt=from_next_prompt
    )
    kept = "session" if from_next_prompt else ""
    assert ipc_approvals.standing_answer(tmp_path, ipc_approvals.COMMAND_SCOPE) == kept
    assert ipc_approvals.standing_answer(tmp_path, "mcp.notes") == "session-deny"


def test_a_shared_dir_that_is_gone_reads_as_none(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write shared with a run's dir that is gone recreated that dir outside the session."""
    monkeypatch.setattr(ipc_approvals, "shared_standing", {})
    child, gone = tmp_path / "child", tmp_path / "gone"
    ipc_approvals.share_standing_answers(child, gone)
    assert ipc_approvals.standing_dir(child) == child
    ipc_approvals.set_session_allow(child, ipc_approvals.COMMAND_SCOPE)
    assert ipc_approvals.standing_answer(child, ipc_approvals.COMMAND_SCOPE) == "session"
    assert [p.name for p in ipc_approvals.approvals_path(child).iterdir()] == [
        "session.allow.command"
    ]
    assert not gone.exists()


@pytest.mark.parametrize(("shared", "looked_up"), [("link", "child"), ("child", "link")])
def test_two_spellings_of_a_child_dir_share_one_store(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, shared: str, looked_up: str
) -> None:
    """A share under one spelling of a child's dir missed a lookup under the other."""
    monkeypatch.setattr(ipc_approvals, "shared_standing", {})
    run, child = tmp_path / "run", tmp_path / "child"
    run.mkdir()
    child.mkdir()
    (tmp_path / "link").symlink_to(child)
    ipc_approvals.share_standing_answers(tmp_path / shared, run)
    assert ipc_approvals.standing_dir(tmp_path / looked_up) == run


def test_a_share_lives_in_this_process_only(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session that once ran as a child, started on its own, read its old run's allow."""
    monkeypatch.setattr(ipc_approvals, "shared_standing", {})
    run, child = tmp_path / "run", tmp_path / "child"
    run.mkdir()
    child.mkdir()
    ipc_approvals.set_session_allow(run, ipc_approvals.COMMAND_SCOPE)
    ipc_approvals.share_standing_answers(child, run)
    assert ipc_approvals.standing_answer(child, ipc_approvals.COMMAND_SCOPE) == "session"
    script = (
        "import pathlib, sys; from agent6.sessions import ipc_approvals;"
        " d = pathlib.Path(sys.argv[1]); print(ipc_approvals.standing_dir(d));"
        " print(repr(ipc_approvals.standing_answer(d, 'command')))"
    )
    fresh = subprocess.run(
        [sys.executable, "-c", script, str(child)], capture_output=True, text=True, check=True
    )
    assert fresh.stdout.splitlines() == [str(child), "''"]
    assert list(child.iterdir()) == []


def test_a_child_the_run_answers_for_starts_under_the_runs_deny_all(tmp_path: pathlib.Path) -> None:
    """A child started with its own empty answers was offered the commands its run denied."""
    repo = tmp_path / "repo"
    test_children_background._init_repo(repo)
    state = paths.state_dir(repo)
    parent = child_wait.child_dir(state, "co", mode="run")
    parent.mkdir(parents=True)
    ipc_approvals.set_session_deny(parent, ipc_approvals.COMMAND_SCOPE)
    with launch_env.scripted_provider() as (url, calls):
        cfg = config_model.Config.model_validate(
            {
                "providers": {"p": {"backend": "openai", "base_url": url}},
                "models": {"default": {"model": "p/m"}},
                "git": {"worktree": {"base_dir": str(tmp_path / "clones")}},
                "sandbox": {"isolation": "none"},
                "harness": {"verify": {"command": []}},
                "review": {"when": "never"},
            }
        )
        # A run's preflight sets its config's git policy: the parent reads the child's clone.
        session_setup.apply_git_ops_policy(cfg)
        group = children.build_child_spawner(
            cfg,
            repo,
            state,
            explicit_leaves=frozenset(),
            parent_session_id=parent.name,
            runtime=cli_parallel.child_runtime(),
            watch=relay.ChildWatch(
                operator_prompts.OperatorPrompts(session_dir=parent, approver=_never), parent
            ),
        )
        try:
            (child,) = group([child_records.ChildTask(task="t", model=None)], "p1")
            result = child.result.result(timeout=120)
        finally:
            group.close()
    assert calls, result.end
    offered = {tool["function"]["name"] for tool in calls[0]["tools"]}
    assert "read_file" in offered
    assert "run_command" not in offered
