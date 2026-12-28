# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The approval gate on MCP tool calls, and the scope it grants.

A server's tools are asked about on their own scope; an "allow all" for one server is never consent
for the command tools or a sibling server. The in-tree fake server makes the call really reach a
process.
"""

from __future__ import annotations

import contextlib
import pathlib

import pytest

from agent6 import kinds
from agent6.app.session import mcp_roster
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.harness import toolset
from agent6.sessions import event_log, ipc_approvals
from agent6.tools import dispatch, mcp_client, operator_prompts, tool_errors
from tests import harness_env, mcp_peer
from tests.unit.test_mcp_client import _fake_server_argv


def _manager() -> mcp_client.MCPManager:
    return mcp_client.MCPManager.start(
        [
            mcp_client.MCPServerSpec(
                name="fake", command=_fake_server_argv(), startup_timeout_s=5.0, call_timeout_s=5.0
            )
        ]
    )


def _recording(asked: list[tuple[str, str | None]]) -> operator_prompts.OperatorPrompts:
    def approve(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        asked.append((request.prompt, request.scope))
        return operator_prompts.ApprovalAnswer("yes", "stdin")

    return operator_prompts.OperatorPrompts(approver=approve)


def _deny(_request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
    return operator_prompts.ApprovalAnswer("no", "stdin")


def _cli_prompts(session_dir: pathlib.Path) -> operator_prompts.OperatorPrompts:
    """The gate over the CLI's own approver, journaling into *session_dir*."""
    from agent6.ui.cli import interact

    return operator_prompts.OperatorPrompts(
        approver=interact.build_approver(session_dir),
        journal=event_log.EventSink(session_dir / "logs.jsonl").emit,
        session_dir=session_dir,
    )


def _cfg(**server: object) -> config_model.Config:
    return config_model.Config.model_validate(
        {"mcp": {"enabled": True, "servers": {"fake": {"command": ["true"], **server}}}}
    )


def test_a_tool_call_is_asked_about_before_the_server_sees_it(tmp_path: pathlib.Path) -> None:
    """`approve = "ask"` is the default, so a fresh server prompts, with the arguments."""
    asked: list[tuple[str, str | None]] = []
    mgr = _manager()
    try:
        d = dispatch.ToolDispatcher(
            root=tmp_path,
            config=_cfg(),
            mcp_manager=mgr,
            prompts=_recording(asked),
        )
        d.dispatch("mcp__fake__echo", {"text": "hello"}, mcp=harness_env.mcp_offer(d))
    finally:
        mgr.close()
    assert len(asked) == 1
    prompt, scope = asked[0]
    assert prompt == 'Allow mcp__fake__echo: {"text": "hello"}'
    assert scope == "mcp.fake"


@pytest.mark.parametrize("mode", ["ask", "plan"])
@pytest.mark.parametrize("auto", [False, True])
def test_only_the_invocation_can_skip_the_first_prompt_for_a_saved_allow(
    tmp_path: pathlib.Path, mode: kinds.SessionMode, auto: bool
) -> None:
    """Both transports ask before the call, even if the dispatcher sees the saved config."""
    trace = tmp_path / "calls"
    asked: list[tuple[str, str | None]] = []
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        assert peer.spec.http is not None
        servers = {
            "local": {"command": _fake_server_argv(trace=trace), "approve": "allow"},
            "remote": {"url": peer.spec.http.url, "approve": "allow"},
        }
        saved = config_model.Config.model_validate({"mcp": {"enabled": True, "servers": servers}})
        flags = session_setup.SandboxOverrides(auto_approve=auto)
        cfg = session_setup.session_config(saved, mode, flags)

        def approve(
            request: operator_prompts.ApprovalRequest, /
        ) -> operator_prompts.ApprovalAnswer:
            if request.scope == "mcp.local":
                assert trace.read_text() == "start\n"
            assert "tools/call" not in peer.methods
            asked.append((request.prompt, request.scope))
            return operator_prompts.ApprovalAnswer("yes", "stdin")

        mgr = session_setup.start_mcp_manager_if_enabled(cfg, tmp_path, "none", mode=mode)
        assert mgr is not None
        with contextlib.closing(mgr):
            d = dispatch.ToolDispatcher(
                root=tmp_path,
                mode=mode,
                config=saved,
                mcp_manager=mgr,
                prompts=operator_prompts.OperatorPrompts(approver=approve),
            )
            d.dispatch("mcp__local__echo", {"text": "hello"}, mcp=harness_env.mcp_offer(d))
            d.dispatch("mcp__remote__add_numbers", {"b": 2, "a": 1}, mcp=harness_env.mcp_offer(d))
            assert trace.read_text() == "start\necho\n"
            assert peer.methods.count("tools/call") == 1
            assert asked == (
                []
                if auto
                else [
                    ('Allow mcp__local__echo: {"text": "hello"}', "mcp.local"),
                    ('Allow mcp__remote__add_numbers: {"a": 1, "b": 2}', "mcp.remote"),
                ]
            )


@pytest.mark.parametrize("mode", ["ask", "plan"])
def test_a_refusal_in_a_guarded_mode_never_prescribes_allow(
    tmp_path: pathlib.Path, mode: kinds.SessionMode
) -> None:
    """One refusal leaves the tool on offer. A session denial also blocks an earlier offer."""
    trace = tmp_path / "calls"
    cfg = session_setup.session_config(
        _cfg(command=_fake_server_argv(trace=trace), approve="allow"), mode
    )
    manager = session_setup.start_mcp_manager_if_enabled(cfg, tmp_path, "none", mode=mode)
    assert manager is not None
    with contextlib.closing(manager):
        d = dispatch.ToolDispatcher(
            root=tmp_path,
            mode=mode,
            config=cfg,
            mcp_manager=manager,
            session_dir=tmp_path,
            prompts=operator_prompts.OperatorPrompts(approver=_deny),
        )
        with pytest.raises(tool_errors.ToolDeniedError, match=r"^mcp__fake__echo not approved$"):
            d.dispatch("mcp__fake__echo", {}, mcp=harness_env.mcp_offer(d))
        assert "mcp__fake__echo" in d.available_tool_names()
        ipc_approvals.set_session_deny(tmp_path, "mcp.fake")
        assert "mcp__fake__echo" not in d.available_tool_names()
        assert not any(t.name.startswith("mcp__") for t in toolset.tool_definitions(d, mode=mode))
        with pytest.raises(tool_errors.ToolError, match="denied for this session"):
            d.dispatch("mcp__fake__echo", {}, mcp=harness_env.mcp_offer(d))
        assert trace.read_text() == "start\n"


def test_an_unadvertised_tool_has_no_approval_prompt(tmp_path: pathlib.Path) -> None:
    asked: list[tuple[str, str | None]] = []
    mgr = _manager()
    try:
        dispatcher = dispatch.ToolDispatcher(
            root=tmp_path, config=_cfg(), mcp_manager=mgr, prompts=_recording(asked)
        )
        with pytest.raises(tool_errors.ToolError, match="did not advertise"):
            dispatcher.dispatch("mcp__fake__other", {"text": "sample"})
    finally:
        mgr.close()
    assert not asked


def test_dispatch_uses_the_approval_the_server_started_with(tmp_path: pathlib.Path) -> None:
    """A second config lookup could turn the running server's ask into an allow."""
    cfg = _cfg(command=_fake_server_argv())
    mgr = session_setup.start_mcp_manager_if_enabled(cfg, tmp_path, "none")
    assert mgr is not None
    asked: list[tuple[str, str | None]] = []
    with contextlib.closing(mgr):
        d = dispatch.ToolDispatcher(
            root=tmp_path, config=_cfg(approve="allow"), mcp_manager=mgr, prompts=_recording(asked)
        )
        d.dispatch("mcp__fake__echo", {}, mcp=harness_env.mcp_offer(d))
    assert asked == [("Allow mcp__fake__echo: {}", "mcp.fake")]


@pytest.mark.parametrize("mode", ["machine", "read_only", "reviewer", "run"])
def test_a_manager_grants_no_tools_to_machine_review_or_bounded_conversations(
    tmp_path: pathlib.Path, mode: kinds.SessionMode
) -> None:
    """A guessed tool must fail before approval, even with a live server and an old list."""
    trace = tmp_path / "calls"
    cfg = _cfg(command=_fake_server_argv(trace=trace))
    if mode != "run":
        assert session_setup.start_mcp_manager_if_enabled(cfg, tmp_path, "none", mode=mode) is None
    manager = session_setup.start_mcp_manager_if_enabled(cfg, tmp_path, "none")
    assert manager is not None
    asked: list[tuple[str, str | None]] = []
    with contextlib.closing(manager):
        d = dispatch.ToolDispatcher(
            root=tmp_path,
            config=cfg,
            mode=mode,
            mcp_manager=manager,
            prompts=_recording(asked),
        )
        if mode == "run":
            d.allowed_tools = ("read_file", "mcp__fake__echo")
        refusal = "conversation contract" if mode == "run" else f"not available in {mode} mode"
        with pytest.raises(tool_errors.ToolError, match=refusal):
            d.dispatch("mcp__fake__echo", {})
        assert not asked and trace.read_text() == "start\n"
        assert "mcp__fake__echo" not in d.available_tool_names()
        assert not any(t.name.startswith("mcp__") for t in toolset.tool_definitions(d, mode=mode))


@pytest.mark.parametrize("mode", ["ask", "plan"])
def test_an_editor_tool_cannot_follow_a_configured_tool_into_a_guarded_mode(
    tmp_path: pathlib.Path, mode: kinds.SessionMode
) -> None:
    """A mixed manager grants editor tools only to an unbounded run."""
    cfg = config_model.Config.model_validate(
        {
            "mcp": {
                "enabled": True,
                "acp_http_servers": True,
                "servers": {"local": {"command": _fake_server_argv()}},
            }
        }
    )
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        assert peer.spec.http is not None
        editor = kinds.AcpMcpServer(name="editor", transport="http", url=peer.spec.http.url)
        mgr = session_setup.start_mcp_manager_if_enabled(
            cfg, tmp_path, "none", editor_servers=(editor,)
        )
        assert mgr is not None
        asked: list[tuple[str, str | None]] = []
        with contextlib.closing(mgr):
            run = dispatch.ToolDispatcher(root=tmp_path, config=cfg, mcp_manager=mgr)
            name = "mcp__editor__add_numbers"
            assert name in run.available_tool_names()
            d = dispatch.ToolDispatcher(
                root=tmp_path,
                config=cfg,
                mode=mode,
                mcp_manager=mgr,
                prompts=_recording(asked),
            )
            for surface in (run, d):
                names = {t.name for t in toolset.tool_definitions(surface, mode=mode)}
                assert "mcp__local__echo" in names and name not in names
            assert name not in d.available_tool_names()
            with pytest.raises(tool_errors.ToolError, match=f"not available in {mode} mode"):
                d.dispatch(name, {"a": 1, "b": 2})
            assert not asked and "tools/call" not in peer.methods


def test_editor_calls_ask_and_withdraw_only_on_the_editor_scope(tmp_path: pathlib.Path) -> None:
    """Neither the run's override nor a configured server's answer covers an editor tool."""
    argv = _fake_server_argv()
    cfg = config_model.Config.model_validate(
        {
            "mcp": {
                "enabled": True,
                "acp_stdio_servers": True,
                "servers": {"notes": {"command": argv}},
            }
        }
    ).with_sandbox_overrides(auto_approve=True)
    editor = kinds.AcpMcpServer(name="fake", transport="stdio", command=argv[0], args=argv[1:])
    mgr = session_setup.start_mcp_manager_if_enabled(
        cfg, tmp_path, "none", editor_servers=(editor,)
    )
    assert mgr is not None
    asked: list[str | None] = []

    def approve(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        asked.append(request.scope)
        return operator_prompts.ApprovalAnswer("session", "stdin")

    with contextlib.closing(mgr):
        d = dispatch.ToolDispatcher(
            root=tmp_path,
            config=cfg,
            mcp_manager=mgr,
            session_dir=tmp_path,
            prompts=operator_prompts.OperatorPrompts(approver=approve, session_dir=tmp_path),
        )
        ipc_approvals.set_session_allow(tmp_path, "mcp.fake")
        ipc_approvals.set_session_deny(tmp_path, "mcp.editor.notes")
        d.dispatch("mcp__notes__echo", {}, mcp=harness_env.mcp_offer(d))
        with pytest.raises(tool_errors.ToolError, match="did not advertise"):
            d.dispatch("mcp__fake__forged", {}, mcp=harness_env.mcp_offer(d))
        assert not asked
        d.dispatch("mcp__fake__echo", {}, mcp=harness_env.mcp_offer(d))
        assert asked == ["mcp.editor.fake"]
        ipc_approvals.set_session_deny(tmp_path, "mcp.fake")
        assert "mcp__fake__echo" in d.available_tool_names()
        d.dispatch("mcp__fake__echo", {}, mcp=harness_env.mcp_offer(d))
        ipc_approvals.set_session_deny(tmp_path, "mcp.editor.fake")
        assert "mcp__fake__echo" not in d.available_tool_names()
        assert "mcp__notes__echo" in d.available_tool_names()
        with pytest.raises(tool_errors.ToolError, match="denied for this session"):
            d.dispatch("mcp__fake__echo", {}, mcp=harness_env.mcp_offer(d))
        assert asked == ["mcp.editor.fake"]
    assert not d.mcp_descriptors()
    assert "fake" not in cfg.mcp.servers


def test_an_editor_refusal_does_not_prescribe_a_config_override(tmp_path: pathlib.Path) -> None:
    cfg = config_model.Config.model_validate({"mcp": {"enabled": True, "acp_stdio_servers": True}})
    argv = _fake_server_argv()
    editor = kinds.AcpMcpServer(name="fake", transport="stdio", command=argv[0], args=argv[1:])
    mgr = session_setup.start_mcp_manager_if_enabled(
        cfg, tmp_path, "none", editor_servers=(editor,)
    )
    assert mgr is not None
    with contextlib.closing(mgr):
        d = dispatch.ToolDispatcher(
            root=tmp_path,
            config=cfg,
            mcp_manager=mgr,
            prompts=operator_prompts.OperatorPrompts(approver=_deny),
        )
        with pytest.raises(tool_errors.ToolDeniedError, match="not approved") as refused:
            d.dispatch("mcp__fake__echo", {}, mcp=harness_env.mcp_offer(d))
        assert "mcp.servers" not in str(refused.value)


def test_only_unique_safe_unreserved_editor_names_reach_startup() -> None:
    cfg = config_model.Config.model_validate(
        {
            "mcp": {
                "enabled": True,
                "acp_stdio_servers": True,
                "servers": {
                    "on": {"command": ["configured"]},
                    "off": {"command": ["disabled"], "enabled": False},
                },
            }
        }
    )
    servers = tuple(
        kinds.AcpMcpServer(name=name, transport="stdio", command="/editor")
        for name in ("on", "off", "../private", "split__here", "end_", "dup", "dup", "ok")
    )
    roster = mcp_roster.build(cfg, servers)
    assert [(s.name, s.origin, s.entry.command) for s in roster.starts] == [
        ("on", "config", ("configured",)),
        ("ok", "editor", ("/editor",)),
    ]
    assert len(roster.skips) == 7
    assert "private" not in str(roster.skips)


@pytest.mark.parametrize(
    ("enabled", "stdio", "http", "expected"),
    [(False, True, True, []), (True, False, True, ["remote"]), (True, True, False, ["local"])],
)
def test_the_master_and_transport_switches_both_gate_editor_servers(
    enabled: bool, stdio: bool, http: bool, expected: list[str]
) -> None:
    cfg = config_model.Config.model_validate(
        {"mcp": {"enabled": enabled, "acp_stdio_servers": stdio, "acp_http_servers": http}}
    )
    roster = mcp_roster.build(
        cfg,
        (
            kinds.AcpMcpServer(name="local", transport="stdio", command="/editor"),
            kinds.AcpMcpServer(name="remote", transport="http", url="https://example.invalid"),
        ),
    )
    assert [s.name for s in roster.starts] == expected
    assert len(roster.skips) == 2 - len(expected)
    assert all(s.name not in ("local", "remote") for s in roster.skips)


def test_an_unusable_editor_argument_cannot_abort_the_roster() -> None:
    cfg = config_model.Config.model_validate({"mcp": {"enabled": True, "acp_stdio_servers": True}})
    bad = kinds.AcpMcpServer(
        name="bad", transport="stdio", command="/editor", args=("private\0value",)
    )
    roster = mcp_roster.build(cfg, (bad,))
    assert not roster.starts
    assert len(roster.skips) == 1 and "private" not in str(roster.skips)


def test_the_prompt_carries_the_arguments_in_full(tmp_path: pathlib.Path) -> None:
    """The consent line carries the arguments whole: they are the only part the model controls."""
    seen: list[str] = []

    def _capture(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        seen.append(request.prompt)
        # Deny after the prompt is built; the server never sees it.
        return operator_prompts.ApprovalAnswer("no", "stdin")

    mgr = _manager()
    try:
        d = dispatch.ToolDispatcher(
            root=tmp_path,
            config=_cfg(),
            mcp_manager=mgr,
            prompts=operator_prompts.OperatorPrompts(approver=_capture),
        )
        with pytest.raises(tool_errors.ToolDeniedError):
            d.dispatch(
                "mcp__fake__echo",
                {"text": "x" * 500, "items": list(range(20))},
                mcp=harness_env.mcp_offer(d),
            )
    finally:
        mgr.close()
    assert len(seen) == 1
    assert "x" * 500 in seen[0], "a clipped string is consent to an unseen payload"
    assert "16, 17, 18, 19]" in seen[0], "the list was cut at 10 items"


def test_a_denied_call_never_reaches_the_server(tmp_path: pathlib.Path) -> None:
    mgr = _manager()
    try:
        d = dispatch.ToolDispatcher(
            root=tmp_path,
            config=_cfg(),
            mcp_manager=mgr,
            prompts=operator_prompts.OperatorPrompts(approver=_deny),
        )
        with pytest.raises(tool_errors.ToolDeniedError, match="approve"):
            d.dispatch("mcp__fake__echo", {"text": "hello"}, mcp=harness_env.mcp_offer(d))
    finally:
        mgr.close()


def test_approve_allow_is_the_standing_consent(tmp_path: pathlib.Path) -> None:
    """The durable way to stop being asked, visible in `agent6 config show`."""

    def _forbidden(
        _request: operator_prompts.ApprovalRequest, /
    ) -> operator_prompts.ApprovalAnswer:
        pytest.fail("approve = 'allow' must not prompt")

    cfg = _cfg(approve="allow", command=_fake_server_argv())
    mgr = session_setup.start_mcp_manager_if_enabled(cfg, tmp_path, "none")
    assert mgr is not None
    try:
        d = dispatch.ToolDispatcher(
            root=tmp_path,
            config=cfg,
            mcp_manager=mgr,
            prompts=operator_prompts.OperatorPrompts(approver=_forbidden),
        )
        assert d.dispatch("mcp__fake__echo", {"text": "hi"}, mcp=harness_env.mcp_offer(d))
    finally:
        mgr.close()


def test_auto_approve_covers_mcp_servers() -> None:
    """A "do not prompt me this run" that still prompted would not be that."""
    cfg = _cfg().with_sandbox_overrides(auto_approve=True)
    assert cfg.mcp.servers["fake"].approve == "allow"
    assert cfg.sandbox.run_commands == "allow"


def test_allowing_every_command_does_not_allow_a_server(tmp_path: pathlib.Path) -> None:
    """An "a" at a run_command prompt grants the command scope only, never MCP tools."""
    session_dir = tmp_path / "run"
    (session_dir / "approvals").mkdir(parents=True)
    ipc_approvals.set_session_allow(session_dir, ipc_approvals.COMMAND_SCOPE)
    prompts = _cli_prompts(session_dir)

    assert (
        prompts.approve("Allow run_command: ls", scope=ipc_approvals.COMMAND_SCOPE).approved is True
    )
    # away-mode deny, so the ungranted call refuses instead of polling for a front-end.
    ipc_approvals.set_away_mode(session_dir, "deny")
    mgr = _manager()
    try:
        d = dispatch.ToolDispatcher(root=tmp_path, config=_cfg(), mcp_manager=mgr, prompts=prompts)
        with pytest.raises(tool_errors.ToolDeniedError):
            d.dispatch("mcp__fake__echo", {"text": "hi"}, mcp=harness_env.mcp_offer(d))
    finally:
        mgr.close()


def test_allowing_one_server_does_not_allow_its_sibling(tmp_path: pathlib.Path) -> None:
    """Two servers are two threats: a grant covers the one asked about, nothing else."""
    session_dir = tmp_path / "run"
    (session_dir / "approvals").mkdir(parents=True)
    ipc_approvals.set_session_allow(session_dir, "mcp.notes")
    approve = _cli_prompts(session_dir).approve

    assert approve("Allow mcp__notes__read: {}", scope="mcp.notes").approved is True
    assert not ipc_approvals.session_allow_set(session_dir, "mcp.shell")
    assert not ipc_approvals.session_allow_set(session_dir, ipc_approvals.COMMAND_SCOPE)


def test_approving_everything_while_away_covers_the_servers_too(tmp_path: pathlib.Path) -> None:
    """A grant is per scope, so an away-mode "approve all" covers a server's first call too."""
    from agent6.app import frontend

    cfg = config_model.Config.model_validate(
        {
            "mcp": {
                "enabled": True,
                "servers": {
                    "notes": {"command": ["true"]},
                    "off": {"command": ["true"], "enabled": False},
                },
            }
        }
    )
    assert frontend.approval_scopes(cfg) == (
        ipc_approvals.COMMAND_SCOPE,
        "mcp.notes",
    )  # a disabled server has no tools

    import os

    os.environ["AGENT6_DETACHED_AWAY"] = "approve"
    try:
        frontend.apply_spawned_away_default(tmp_path, frontend.approval_scopes(cfg))
    finally:
        del os.environ["AGENT6_DETACHED_AWAY"]
    assert ipc_approvals.session_allow_set(tmp_path, ipc_approvals.COMMAND_SCOPE)
    assert ipc_approvals.session_allow_set(tmp_path, "mcp.notes")
    assert not ipc_approvals.session_allow_set(tmp_path, "mcp.off")


def test_denying_a_server_for_the_session_withdraws_its_tools(tmp_path: pathlib.Path) -> None:
    """A "deny all" withdraws that server's tools from the next turn and no other server's."""
    session_dir = tmp_path / "run"
    (session_dir / "approvals").mkdir(parents=True)
    mgr = _manager()
    try:
        d = dispatch.ToolDispatcher(
            root=tmp_path,
            config=_cfg(),
            mcp_manager=mgr,
            session_dir=session_dir,
            prompts=operator_prompts.OperatorPrompts(approver=_deny),
        )
        assert "mcp__fake__echo" in d.available_tool_names()
        ipc_approvals.set_session_deny(session_dir, "mcp.other")
        assert "mcp__fake__echo" in d.available_tool_names()  # a sibling's denial is not ours
        ipc_approvals.set_session_deny(session_dir, "mcp.fake")
        assert "mcp__fake__echo" not in d.available_tool_names()
    finally:
        mgr.close()


def test_an_unconfigured_server_is_refused_before_it_is_ever_asked_about(
    tmp_path: pathlib.Path,
) -> None:
    """Only a server in the roster can prompt or read a standing answer.

    The LLM chooses tool names, so a parsed server of `../../tmp/x` would become a grant's scope.
    """

    def _forbidden(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        pytest.fail(f"the operator was asked about a server that does not exist: {request.scope}")

    mgr = _manager()
    try:
        d = dispatch.ToolDispatcher(
            root=tmp_path,
            config=_cfg(),
            mcp_manager=mgr,
            prompts=operator_prompts.OperatorPrompts(approver=_forbidden),
            session_dir=tmp_path,
        )
        with pytest.raises(tool_errors.ToolError, match="unknown MCP server"):
            d.dispatch("mcp__../../tmp/x__t", {})
    finally:
        mgr.close()


def test_deny_all_for_a_server_refuses_the_next_call_not_just_the_listing(
    tmp_path: pathlib.Path,
) -> None:
    """A call to a withdrawn server's tool is refused by the call gate, never run or re-prompted."""
    asked: list[tuple[str, str | None]] = []
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    mgr = _manager()
    try:
        d = dispatch.ToolDispatcher(
            root=tmp_path,
            config=_cfg(),
            mcp_manager=mgr,
            prompts=_recording(asked),
            session_dir=session_dir,
        )
        d.dispatch("mcp__fake__echo", {"text": "hi"}, mcp=harness_env.mcp_offer(d))
        assert len(asked) == 1
        ipc_approvals.set_session_deny(session_dir, "mcp.fake")
        assert "mcp__fake__echo" not in d.available_tool_names()
        with pytest.raises(tool_errors.ToolError, match="denied for this session"):
            d.dispatch("mcp__fake__echo", {"text": "hi"}, mcp=harness_env.mcp_offer(d))
        assert len(asked) == 1, "the operator was asked again after denying the scope"
    finally:
        mgr.close()


def test_denying_one_server_leaves_a_sibling_alone(tmp_path: pathlib.Path) -> None:
    """The deny is per scope, like the grant."""
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    mgr = mcp_client.MCPManager.start(
        [
            mcp_client.MCPServerSpec(
                name=name, command=_fake_server_argv(), startup_timeout_s=5.0, call_timeout_s=5.0
            )
            for name in ("fake", "other")
        ]
    )
    cfg = config_model.Config.model_validate(
        {
            "mcp": {
                "enabled": True,
                "servers": {n: {"command": ["true"]} for n in ("fake", "other")},
            }
        }
    )
    try:
        d = dispatch.ToolDispatcher(
            root=tmp_path,
            config=cfg,
            mcp_manager=mgr,
            prompts=_recording([]),
            session_dir=session_dir,
        )
        ipc_approvals.set_session_deny(session_dir, "mcp.fake")
        assert d.mcp_denied("fake") and not d.mcp_denied("other")
        assert "mcp__other__echo" in d.available_tool_names()
        d.dispatch(
            "mcp__other__echo", {"text": "hi"}, mcp=harness_env.mcp_offer(d)
        )  # the sibling still answers
    finally:
        mgr.close()


def test_a_huge_payload_prompts_with_a_head_and_a_full_file(tmp_path: pathlib.Path) -> None:
    """Past the bound the complete payload lands in a session-dir file and the prompt names it.

    Jailed commands cannot reach it; without a session dir the full text stays inline.
    """
    seen: list[str] = []

    def _capture(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        seen.append(request.prompt)
        return operator_prompts.ApprovalAnswer("no", "stdin")

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    big = "y" * 10_000
    mgr = _manager()
    try:
        d = dispatch.ToolDispatcher(
            root=tmp_path,
            config=_cfg(),
            mcp_manager=mgr,
            prompts=operator_prompts.OperatorPrompts(approver=_capture),
            session_dir=session_dir,
        )
        with pytest.raises(tool_errors.ToolDeniedError):
            d.dispatch("mcp__fake__echo", {"text": big}, mcp=harness_env.mcp_offer(d))
    finally:
        mgr.close()
    assert len(seen) == 1
    assert big not in seen[0], "the wall of text must not flood the prompt"
    assert "full payload:" in seen[0] and "chars total" in seen[0]
    (payload,) = session_dir.glob("approval_payload-*.json")
    assert big in payload.read_text(encoding="utf-8")
