# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""One effective command policy, from three inputs, read the same way everywhere."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Callable

import pytest

from agent6 import directive, portable
from agent6.app import frontend as app_frontend
from agent6.config import model as config_model
from agent6.sandbox import jail_session
from agent6.sessions import event_log, ipc, ipc_approvals
from agent6.tools import child_tools, dispatch, operator_prompts, tool_errors

_COMMAND_TOOLS = {"run_command", "run_verify_command", "read_background", "stop_background"}


@pytest.mark.parametrize("configured", ["allow", "deny"])
def test_a_standing_policy_is_not_movable_in_run(tmp_path: pathlib.Path, configured: str) -> None:
    """Only "ask" is a question; a configured allow or deny is the operator's standing policy."""
    ipc_approvals.set_session_allow(tmp_path, ipc_approvals.COMMAND_SCOPE)
    ipc_approvals.set_session_deny(tmp_path, ipc_approvals.COMMAND_SCOPE)
    ipc_approvals.set_away_mode(tmp_path, "deny")
    assert ipc_approvals.effective_run_commands(configured, tmp_path) == configured


def test_ask_is_what_the_session_choice_moves(tmp_path: pathlib.Path) -> None:
    assert ipc_approvals.effective_run_commands("ask", tmp_path) == "ask"
    ipc_approvals.set_session_allow(tmp_path, ipc_approvals.COMMAND_SCOPE)
    assert ipc_approvals.effective_run_commands("ask", tmp_path) == "allow"


def test_deny_for_the_session_is_the_mirror_of_allow(tmp_path: pathlib.Path) -> None:
    """A single no answers one call as a single yes approves one.

    Only the session choices persist.
    """
    ipc_approvals.set_session_deny(tmp_path, ipc_approvals.COMMAND_SCOPE)
    assert ipc_approvals.effective_run_commands("ask", tmp_path) == "deny"


def test_an_away_mode_of_deny_withdraws_the_tools(tmp_path: pathlib.Path) -> None:
    """Deny while away, deny for the session and `run_commands = "deny"` all withdraw the tools."""
    ipc_approvals.set_away_mode(tmp_path, "deny")
    assert ipc_approvals.effective_run_commands("ask", tmp_path) == "deny"


def test_a_front_end_that_can_ask_is_not_away(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A launcher's AGENT6_DETACHED_AWAY=deny withheld every command from an ACP client.

    The marker is the policy of a run nobody can answer for; a front-end that can ask
    answers every prompt itself, and a stale marker on the session dir goes with it.
    """
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "deny")
    ipc_approvals.set_away_mode(tmp_path, "deny")
    app_frontend.settle_away_mode(tmp_path, config_model.Config(), can_ask=True)
    assert ipc_approvals.effective_run_commands("ask", tmp_path) == "ask"
    app_frontend.settle_away_mode(tmp_path, config_model.Config(), can_ask=False)
    assert ipc_approvals.effective_run_commands("ask", tmp_path) == "deny"


def test_an_editor_s_allow_all_outlives_its_next_turn(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ACP "allow all" covers the session's later prompts; a terminal start answers afresh."""
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: False)
    ipc_approvals.record_answer(
        tmp_path, "session", ipc_approvals.COMMAND_SCOPE, ipc_approvals.SCOPE_ANSWERS
    )
    app_frontend.settle_away_mode(tmp_path, config_model.Config(), can_ask=True)
    assert ipc_approvals.effective_run_commands("ask", tmp_path) == "allow"
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: True)
    app_frontend.settle_away_mode(tmp_path, config_model.Config(), can_ask=True)
    assert ipc_approvals.effective_run_commands("ask", tmp_path) == "ask"


def test_waiting_is_still_a_question(tmp_path: pathlib.Path) -> None:
    ipc_approvals.set_away_mode(tmp_path, "wait")
    assert ipc_approvals.effective_run_commands("ask", tmp_path) == "ask"


def test_withdrawn_tools_leave_the_model_s_surface(tmp_path: pathlib.Path) -> None:
    """Withdrawn tools leave the model's surface.

    It never spends turns on a door it cannot open.
    """
    # A gate must be configured, or run_verify_command is hidden for its own reason.
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"run_commands": "ask"},
            "harness": {
                "verify": {"command": ["true"]},
            },
        }
    )
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg, session_dir=tmp_path)
    assert set(d.available_tool_names()) >= _COMMAND_TOOLS
    ipc_approvals.set_session_deny(tmp_path, ipc_approvals.COMMAND_SCOPE)
    assert _COMMAND_TOOLS.isdisjoint(d.available_tool_names())


def test_the_policy_is_re_read_not_cached(tmp_path: pathlib.Path) -> None:
    """The policy is re-read on every call, so a session allow stops the prompts at once."""
    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": "ask"}})
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg, session_dir=tmp_path)
    assert d.command_policy() == "ask"
    ipc_approvals.set_session_allow(tmp_path, ipc_approvals.COMMAND_SCOPE)
    assert d.command_policy() == "allow"


@pytest.mark.parametrize("parallel", [False, True])
def test_session_denial_keeps_command_output_but_not_command_stops(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher], parallel: bool
) -> None:
    """Reading a command this execution owns needs neither a command grant nor a child."""
    from unittest import mock

    cfg = config_model.Config.model_validate(
        {"sandbox": {"run_commands": "ask"}, "harness": {"parallel": {"tool": parallel}}}
    )
    session = tmp_path / "session"
    prompts = operator_prompts.OperatorPrompts(
        approver=lambda _: operator_prompts.ApprovalAnswer("yes", "stdin"), session_dir=session
    )
    d = build_dispatcher(root=tmp_path, config=cfg, session_dir=session, prompts=prompts)
    children = mock.Mock(spec=child_tools.Children)
    children.roster.return_value = ()
    d.children = children
    handle = d.dispatch("run_command", {"argv": ["sleep", "60"], "background": True}).to_wire()[
        "background_id"
    ]
    ipc_approvals.set_session_deny(session, ipc_approvals.COMMAND_SCOPE)

    assert d.command_policy() == "deny"
    offers = d.available_tool_names()
    assert "read_background" in offers and "run_command" not in offers
    assert ("stop_background" in offers) is parallel
    with pytest.raises(tool_errors.ToolError, match="deny all"):
        d.dispatch("stop_background", {"id": handle})
    assert d.dispatch("read_background", {"id": handle, "wait_s": 0}).to_wire()["still_running"]


def test_a_single_no_refuses_one_call_and_withdraws_nothing(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    build_dispatcher: Callable[..., dispatch.ToolDispatcher],
) -> None:
    """A single "no" refuses one call and withdraws nothing."""
    from agent6 import kinds

    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"run_commands": "ask"},
            "harness": {
                "verify": {"command": ["true"]},
            },
        }
    )
    answers = iter(["no", "no", "yes"])

    def _answer(_request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        return operator_prompts.ApprovalAnswer(next(answers), "stdin")

    prompts = operator_prompts.OperatorPrompts(approver=_answer, session_dir=tmp_path)
    d = build_dispatcher(root=tmp_path, config=cfg, session_dir=tmp_path, prompts=prompts)
    for _ in range(2):
        with pytest.raises(Exception, match="not approved"):
            d.dispatch("run_command", {"argv": ["true"]})
        assert not ipc_approvals.session_deny_set(tmp_path, ipc_approvals.COMMAND_SCOPE)
        assert d.command_policy() == "ask"
        assert set(d.available_tool_names()) >= _COMMAND_TOOLS

    # The mirror: a single "yes" runs exactly that call and widens nothing.
    def _ran(
        _self: jail_session.JailSession, argv: tuple[str, ...], **_kw: object
    ) -> kinds.CommandResult:
        return kinds.CommandResult(argv=argv, returncode=0, stdout="", stderr="", duration_s=0.01)

    monkeypatch.setattr(jail_session.JailSession, "run", _ran)
    assert d.dispatch("run_command", {"argv": ["true"]}).to_wire()["returncode"] == 0
    assert d.command_policy() == "ask"
    assert not ipc_approvals.session_deny_set(tmp_path, ipc_approvals.COMMAND_SCOPE)


@pytest.mark.parametrize(
    ("name", "raw", "shown"),
    [
        ("run_command", {"argv": ["true"]}, "run_command: true"),
        ("run_verify_command", {}, "run_verify_command: true"),
        ("run_metric_command", {}, "run_metric_command: true"),
    ],
)
def test_every_ask_command_tool_uses_the_command_scope(
    tmp_path: pathlib.Path, name: str, raw: dict[str, object], shown: str
) -> None:
    """Each command that runs something asks before acting, on the one command scope."""
    from agent6.tools import tool_errors

    seen: list[operator_prompts.ApprovalRequest] = []

    def refuse(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        seen.append(request)
        return operator_prompts.ApprovalAnswer("no", "stdin")

    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"run_commands": "ask", "network": "host"},
            "harness": {
                "verify": {"command": ["true"]},
            },
        }
    )
    d = dispatch.ToolDispatcher(
        root=tmp_path,
        config=cfg,
        session_dir=tmp_path,
        prompts=operator_prompts.OperatorPrompts(approver=refuse, session_dir=tmp_path),
    )
    d.metric = directive.parse_metric_spec("maximize -- true")
    with pytest.raises(tool_errors.ToolDeniedError):
        d.dispatch(name, raw)
    assert len(seen) == 1
    assert seen[0].prompt == f"Allow {shown}"
    assert seen[0].scope == ipc_approvals.COMMAND_SCOPE


def test_a_stop_during_the_approval_wait_is_named_as_such(tmp_path: pathlib.Path) -> None:
    """A stop during the approval wait is named as a stop, not as a policy refusal."""
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"run_commands": "ask"},
            "harness": {
                "verify": {"command": ["true"]},
            },
        }
    )

    def _wait_broken(
        _request: operator_prompts.ApprovalRequest, /
    ) -> operator_prompts.ApprovalAnswer:
        ipc.request_stop(tmp_path, d.execution_id)  # the stop lands while the approval waits
        return operator_prompts.ApprovalAnswer("no", "stdin")

    prompts = operator_prompts.OperatorPrompts(approver=_wait_broken, session_dir=tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg, session_dir=tmp_path, prompts=prompts)
    with pytest.raises(Exception, match="asked to stop while awaiting approval"):
        d.dispatch("run_command", {"argv": ["true"]})
    with pytest.raises(Exception, match="asked to stop while awaiting approval"):
        d.dispatch("run_verify_command", {})


@pytest.mark.parametrize("stopped", [True, False])
def test_the_journal_tells_a_stopped_approval_from_a_denied_one(
    tmp_path: pathlib.Path, stopped: bool
) -> None:
    """Both read as a denial, so no surface could say that nobody had answered."""
    cfg = config_model.Config.model_validate(
        {"sandbox": {"run_commands": "ask"}, "harness": {"verify": {"command": ["true"]}}}
    )

    def refuse(_request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        if stopped:
            ipc.request_stop(tmp_path, d.execution_id)
        return operator_prompts.ApprovalAnswer("no", "stdin")

    logs = tmp_path / "logs.jsonl"
    d = dispatch.ToolDispatcher(
        root=tmp_path,
        config=cfg,
        session_dir=tmp_path,
        events=event_log.EventSink(logs),
        prompts=operator_prompts.OperatorPrompts(approver=refuse, session_dir=tmp_path),
    )
    calls: dict[str, dict[str, object]] = {
        "run_command": {"argv": ["true"]},
        "run_verify_command": {},
    }
    for name, raw in calls.items():
        with pytest.raises(tool_errors.ToolDeniedError):
            d.dispatch(name, raw)
    rows = [json.loads(line) for line in logs.read_text(encoding="utf-8").splitlines()]
    results = [row for row in rows if row["type"] == "tool.result"]
    assert [row.get("stopped_by_operator", False) for row in results] == [stopped, stopped]
    (verified,) = [row for row in rows if row["type"] == "verify.end"]
    assert verified["outcome"] == ("interrupted" if stopped else "denied")
    assert verified["exit_code"] is None and verified["stdout_truncated"] is False


_DENY_ALL = 'the operator answered "deny all" for commands this session'


@pytest.mark.parametrize(
    ("answer", "refusal"),
    [
        (("session-deny", "acp"), f"run_command not approved: {_DENY_ALL}"),
        (("no", "away-deny"), "run_command not approved: the away mode denies commands"),
        (
            ("no", "timeout"),
            "run_command not approved: nobody answered the approval within its time limit",
        ),
        (("no", "stdin"), "run_command not approved: it was answered no"),
    ],
)
def test_a_denied_command_names_who_or_what_denied_it(
    tmp_path: pathlib.Path, answer: tuple[str, operator_prompts.Source], refusal: str
) -> None:
    """A "deny all", the away mode and a timeout all read `sandbox.run_commands='ask'`."""
    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": "ask"}})

    def _answer(_request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        return operator_prompts.ApprovalAnswer(*answer)

    prompts = operator_prompts.OperatorPrompts(approver=_answer, session_dir=tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg, session_dir=tmp_path, prompts=prompts)
    with pytest.raises(tool_errors.ToolDeniedError) as error:
        d.dispatch("run_command", {"argv": ["true"]})
    assert str(error.value) == refusal


@pytest.mark.parametrize(
    ("configured", "mark", "cause"),
    [
        ("deny", None, 'sandbox.run_commands = "deny"'),
        ("ask", "deny all", _DENY_ALL),
        ("ask", "away", "the away mode denies commands"),
    ],
)
def test_withheld_commands_name_what_withholds_them(
    tmp_path: pathlib.Path, configured: str, mark: str | None, cause: str
) -> None:
    """A "deny all" and the away mode read `run_commands = 'deny'`, a setting nobody made."""
    if mark == "deny all":
        ipc_approvals.set_session_deny(tmp_path, ipc_approvals.COMMAND_SCOPE)
    elif mark == "away":
        ipc_approvals.set_away_mode(tmp_path, "deny")
    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": configured}})
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg, session_dir=tmp_path)
    with pytest.raises(tool_errors.ToolError) as error:
        d.dispatch("run_command", {"argv": ["true"]})
    assert str(error.value) == f"not available ({cause})"


def test_an_interactive_start_drops_the_detach_grants_with_the_away_mode(
    tmp_path: pathlib.Path,
) -> None:
    """An interactive start clears a detach's `session.allow.<scope>` markers.

    Its deny and wait siblings are cleared the same way.
    """
    ipc_approvals.set_session_allow(tmp_path, "command")
    ipc_approvals.set_session_allow(tmp_path, "mcp.docs")
    ipc_approvals.set_session_deny(tmp_path, "mcp.web")
    ipc_approvals.clear_session_grants(tmp_path)
    assert not ipc_approvals.session_allow_set(
        tmp_path, "command"
    ) and not ipc_approvals.session_allow_set(tmp_path, "mcp.docs")
    assert ipc_approvals.session_deny_set(
        tmp_path, "mcp.web"
    )  # a denial is the operator's own answer, not a detach grant
    ipc_approvals.clear_session_grants(tmp_path / "never-made")  # no approvals dir: nothing to drop
