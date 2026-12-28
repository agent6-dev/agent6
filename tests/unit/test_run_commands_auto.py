# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`sandbox.run_commands = "auto"`: a command runs unasked where the jail bounds it."""

from __future__ import annotations

import contextlib
import json
import pathlib
import re
from collections.abc import Callable, Generator
from typing import Any, get_args

import pytest

from agent6 import kinds
from agent6.app import frontend as app_frontend
from agent6.app import preflight, stamps
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import layer, sandbox_config
from agent6.config import model as config_model
from agent6.sandbox import detect, jail_launcher
from agent6.sessions import event_log, ipc_approvals
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.tools import dispatch, mcp_client, operator_prompts, target_policy, tool_errors
from agent6.tools import policy as tools_policy
from agent6.ui.cli import interact
from agent6.viewmodel import config_view
from tests import harness_env
from tests.unit.test_mcp_client import _fake_server_argv

_LEVELS: tuple[kinds.IsolationLevel, ...] = get_args(kinds.IsolationLevel)
_NETWORKS = ("auto", "session", "listed", "host")
_REMEDIES = (
    "  - unattended: sandbox.run_commands = 'allow' (or --auto-approve)\n"
    "  - no commands: sandbox.run_commands = 'deny' (or --no-commands on run, resume and fork)\n"
    "  - attended: start it from a terminal, or set an away-mode"
    " (AGENT6_DETACHED_AWAY=wait|deny|approve) so an absent operator's intent is known"
)
_NO_ANSWER = (
    "needs someone to answer, and this run has no TUI and no away-mode. Every command, the"
    " verify gate included, would wait forever.\n"
)


def _full(_requested: str) -> kinds.IsolationLevel:
    return "full"


def _cfg(run_commands: str | None = None, **sandbox: Any) -> config_model.Config:
    if run_commands is not None:
        sandbox["run_commands"] = run_commands
    return config_model.Config.model_validate({"sandbox": sandbox})


@pytest.mark.parametrize("configured_isolation", ["auto", "container"])
@pytest.mark.parametrize("network", _NETWORKS)
@pytest.mark.parametrize("isolation", [*_LEVELS, None])
def test_auto_is_allow_under_full_with_a_private_network_and_ask_elsewhere(
    isolation: kinds.IsolationLevel | None, network: str, configured_isolation: str
) -> None:
    """No level below `full`, no container, no host network and no unknown level gives `allow`."""
    cfg = _cfg(isolation=configured_isolation, network=network)
    bounded = isolation == "full" and network != "host" and configured_isolation != "container"
    assert target_policy.resolve_run_commands(cfg, isolation) == ("allow" if bounded else "ask")


@pytest.mark.parametrize("word", ["ask", "allow", "deny"])
@pytest.mark.parametrize("network", _NETWORKS)
@pytest.mark.parametrize("isolation", [*_LEVELS, None])
def test_a_named_word_holds_at_every_level(
    isolation: kinds.IsolationLevel | None, network: str, word: str
) -> None:
    assert target_policy.resolve_run_commands(_cfg(word, network=network), isolation) == word


def test_auto_is_the_default_and_its_meaning_says_what_it_does() -> None:
    """The key's description is pinned with `sandbox.protect_workspace`, which it names."""
    field = sandbox_config.SandboxConfig.model_fields["run_commands"]
    assert field.default == "auto"
    assert isinstance(field.json_schema_extra, dict)
    assert field.json_schema_extra["choice_meanings"] == {
        "auto": "Allow under full isolation without the host network, else ask",
        "allow": "Allow command tools and verification",
        "deny": "Withhold command tools and verification",
        "ask": "Ask permission before each call",
    }


def test_the_two_flags_stand_over_auto() -> None:
    """`--auto-approve` makes `auto` an `allow` at every level, `--no-commands` a `deny`."""
    approved = _cfg().with_sandbox_overrides(auto_approve=True)
    withheld = _cfg().with_sandbox_overrides(no_commands=True)
    for isolation in (*_LEVELS, None):
        assert target_policy.resolve_run_commands(approved, isolation) == "allow"
        assert target_policy.resolve_run_commands(withheld, isolation) == "deny"


@pytest.mark.parametrize("mode", ["ask", "plan"])
def test_auto_asks_in_ask_and_plan_modes_where_commands_can_write_the_workspace(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """`allow` acts as `ask` there, so an `auto` does: here at `full` under `off`."""
    monkeypatch.setattr(tools_policy, "startup_isolation", _full)
    cfg = session_setup.session_config(_cfg(protect_workspace="off"), mode)
    assert target_policy.resolve_run_commands(cfg, "full") == "ask"
    flagged = session_setup.session_config(
        _cfg(protect_workspace="off"), mode, session_setup.SandboxOverrides(auto_approve=True)
    )
    assert target_policy.resolve_run_commands(flagged, "full") == "allow"
    assert target_policy.resolve_run_commands(session_setup.session_config(_cfg(), "run"), "full")


def test_the_level_of_a_start_is_none_where_the_host_refuses_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A level that cannot be resolved asks: `auto` never reads an unhonoured `full` as `full`."""

    def refuse(_requested: str, _env: object) -> kinds.IsolationLevel:
        raise detect.IsolationUnavailableError("no namespaces here")

    monkeypatch.setattr(detect, "probed_environment", lambda: None)
    monkeypatch.setattr(detect, "resolve_isolation", refuse)
    assert tools_policy.startup_isolation("full") is None
    assert tools_policy.resolved_isolation("full") == "full"
    assert target_policy.resolve_run_commands(_cfg(isolation="full"), None) == "ask"

    def no_launcher() -> detect.Environment:
        raise jail_launcher.JailBinaryError("the kernel cannot execute the launcher")

    monkeypatch.setattr(detect, "probed_environment", no_launcher)
    assert tools_policy.startup_isolation("auto") is None
    # Neither word is probed: no host fact decides them.
    assert tools_policy.startup_isolation("none") == "none"
    assert tools_policy.startup_isolation("container") == "none"


# --- the dispatcher's gate ---------------------------------------------------------------------


@contextlib.contextmanager
def _dispatcher(
    root: pathlib.Path,
    cfg: config_model.Config,
    isolation: kinds.IsolationLevel,
    asked: list[str],
    *,
    answer: str = "no",
    mcp_manager: mcp_client.MCPManager | None = None,
    cli_approver: bool = False,
) -> Generator[dispatch.ToolDispatcher]:
    """Yield a dispatcher at a level, over a session prepared at `none`.

    These tests pin the approval gate and its journal; the jail a command really runs in is
    pinned in `tests/sandbox/test_run_commands_auto.py`.
    """
    session = root / "session"
    session.mkdir(exist_ok=True)

    def approve(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        asked.append(request.prompt)
        return operator_prompts.ApprovalAnswer(answer, "stdin")

    prompts = operator_prompts.OperatorPrompts(
        approver=interact.build_approver(session) if cli_approver else approve,
        journal=event_log.EventSink(session / "logs.jsonl").emit,
        session_dir=session,
    )
    access = session_runtime.prepare_local_execution(cfg, root, "none")
    d = dispatch.ToolDispatcher(
        root=root,
        config=cfg,
        isolation=isolation,
        session_dir=session,
        prompts=prompts,
        events=event_log.EventSink(session / "logs.jsonl"),
        command_access=access,
        mcp_manager=mcp_manager,
    )
    try:
        yield d
    finally:
        d.close()


def _journal(root: pathlib.Path) -> list[str]:
    log = root / "session" / "logs.jsonl"
    return (
        [json.loads(line)["type"] for line in log.read_text().splitlines()] if log.exists() else []
    )


@pytest.mark.parametrize(
    ("isolation", "network", "asked"),
    [
        ("full", "auto", False),
        ("full", "session", False),
        ("full", "listed", False),
        ("full", "host", True),
        ("partial", "auto", True),
        ("none", "auto", True),
    ],
)
def test_a_command_under_auto_is_asked_for_only_where_the_jail_does_not_bound_it(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, network: str, asked: bool
) -> None:
    """With the defaults a command at `full` runs with no approval row in the journal."""
    prompts: list[str] = []
    with _dispatcher(tmp_path, _cfg(network=network), isolation, prompts, answer="yes") as d:
        assert d.command_policy() == ("ask" if asked else "allow")
        assert d.dispatch("run_command", {"argv": ["true"]}).to_wire()["returncode"] == 0
    assert prompts == (["Allow run_command: true"] if asked else [])
    approvals = [row for row in _journal(tmp_path) if row.startswith("approval.")]
    assert approvals == (["approval.prompt", "approval.answer"] if asked else [])


def test_a_dispatcher_that_was_given_no_level_asks_before_a_command(tmp_path: pathlib.Path) -> None:
    """Its level defaulted to `full`, so a caller that named no level got `allow` from `auto`."""
    asked: list[str] = []

    def refuse(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        asked.append(request.prompt)
        return operator_prompts.ApprovalAnswer("no", "stdin")

    d = dispatch.ToolDispatcher(
        root=tmp_path,
        config=config_model.Config(),
        prompts=operator_prompts.OperatorPrompts(approver=refuse),
    )
    assert d.command_policy() == "ask"
    with pytest.raises(tool_errors.ToolDeniedError, match="run_command not approved"):
        d.dispatch("run_command", {"argv": ["true"]})
    assert asked == ["Allow run_command: true"]
    assert d.isolation is None
    # Nothing that `full` alone gives comes with the level left out: no private network either.
    assert target_policy.resolve_network(config_model.Config(), None) == "host"
    assert "fetch" not in d.available_tool_names()


def test_ask_at_full_prompts_and_deny_withholds(tmp_path: pathlib.Path) -> None:
    prompts: list[str] = []
    with _dispatcher(tmp_path, _cfg("ask"), "full", prompts) as d:
        with pytest.raises(tool_errors.ToolDeniedError, match="run_command not approved"):
            d.dispatch("run_command", {"argv": ["true"]})
        assert prompts == ["Allow run_command: true"]
    with _dispatcher(tmp_path, _cfg("deny"), "full", prompts) as d:
        assert d.tool_is_withheld("run_command")
        with pytest.raises(tool_errors.ToolError) as refused:
            d.dispatch("run_command", {"argv": ["true"]})
    assert str(refused.value) == 'not available (sandbox.run_commands = "deny")'
    assert prompts == ["Allow run_command: true"]


def test_auto_prompts_in_an_ask_session_at_full_whose_workspace_is_writable(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts: list[str] = []
    monkeypatch.setattr(tools_policy, "startup_isolation", _full)
    cfg = session_setup.session_config(_cfg(protect_workspace="off"), "ask")
    with _dispatcher(tmp_path, cfg, "full", prompts) as d:
        assert d.command_policy() == "ask"
        with pytest.raises(tool_errors.ToolDeniedError):
            d.dispatch("run_command", {"argv": ["true"]})
    assert prompts == ["Allow run_command: true"]


def _away_deny_from_the_environment(session: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "deny")
    app_frontend.settle_away_mode(session, _mcp_cfg(None), can_ask=False)


def _deny_all_at_a_detach(session: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(interact.portable, "has_controlling_tty", lambda: True)

    def deny_all(*_args: object, **_kwargs: object) -> str:
        return "d"

    monkeypatch.setattr(interact.steer_tty, "tty_prompt", deny_all)
    interact.prompt_detach_away_mode(session, app_frontend.approval_scopes(_mcp_cfg(None)))


def _deny_all_for_the_session(session: pathlib.Path, _monkeypatch: pytest.MonkeyPatch) -> None:
    for scope in (ipc_approvals.COMMAND_SCOPE, "mcp.fake"):
        ipc_approvals.record_answer(session, "session-deny", scope, ipc_approvals.SCOPE_ANSWERS)


def _mcp_cfg(run_commands: str | None) -> config_model.Config:
    sandbox = {} if run_commands is None else {"run_commands": run_commands}
    return config_model.Config.model_validate(
        {"sandbox": sandbox, "mcp": {"enabled": True, "servers": {"fake": {"command": ["true"]}}}}
    )


_AWAY_REFUSAL = (
    "mcp__fake__echo not approved (set [mcp.servers.fake].approve = 'allow' to stop asking)"
)


@pytest.mark.parametrize("run_commands", [None, "allow"], ids=["auto", "allow"])
@pytest.mark.parametrize(
    ("standing_no", "refusal"),
    [
        (_away_deny_from_the_environment, _AWAY_REFUSAL),
        (_deny_all_at_a_detach, _AWAY_REFUSAL),
        (_deny_all_for_the_session, "not available ('fake' was denied for this session)"),
    ],
)
def test_a_standing_no_answers_what_is_asked_and_no_command_is_asked_for(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    standing_no: Callable[[pathlib.Path, pytest.MonkeyPatch], None],
    refusal: str,
    run_commands: str | None,
) -> None:
    """Under `auto` at `full` a standing no withholds no command, as under `allow`.

    It still refuses an MCP call, which is asked for.
    """
    (tmp_path / "session").mkdir()
    standing_no(tmp_path / "session", monkeypatch)
    manager = mcp_client.MCPManager.start(
        [
            mcp_client.MCPServerSpec(
                name="fake", command=_fake_server_argv(), startup_timeout_s=5.0, call_timeout_s=5.0
            )
        ]
    )
    with (
        contextlib.closing(manager),
        _dispatcher(
            tmp_path, _mcp_cfg(run_commands), "full", [], mcp_manager=manager, cli_approver=True
        ) as d,
    ):
        assert d.command_policy() == "allow"
        assert d.dispatch("run_command", {"argv": ["true"]}).to_wire()["returncode"] == 0
        with pytest.raises(tool_errors.ToolError) as refused:
            d.dispatch("mcp__fake__echo", {"text": "hi"}, mcp=harness_env.mcp_offer(d))
    assert str(refused.value) == refusal
    assert ipc_approvals.effective_run_commands("allow", tmp_path / "session") == "allow"


def test_an_mcp_call_and_a_fetch_off_the_list_are_asked_for_as_before(
    tmp_path: pathlib.Path,
) -> None:
    """`auto` settles commands alone: a server's `approve` and `sandbox.hosts` still ask."""
    manager = mcp_client.MCPManager.start(
        [
            mcp_client.MCPServerSpec(
                name="fake", command=_fake_server_argv(), startup_timeout_s=5.0, call_timeout_s=5.0
            )
        ]
    )
    prompts: list[str] = []
    with (
        contextlib.closing(manager),
        _dispatcher(tmp_path, _mcp_cfg(None), "full", prompts, mcp_manager=manager) as d,
    ):
        with pytest.raises(tool_errors.ToolDeniedError):
            d.dispatch("mcp__fake__echo", {"text": "hi"}, mcp=harness_env.mcp_offer(d))
        with pytest.raises(
            tool_errors.ToolDeniedError, match=re.escape("fetch not approved for docs.example")
        ):
            d.dispatch("fetch", {"url": "https://docs.example/a"})
    assert prompts == ['Allow mcp__fake__echo: {"text": "hi"}', "Allow fetch: docs.example /a"]


def test_the_detach_notice_names_the_resolved_word(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """It said `run_commands=ask`, which a config that holds `auto` does not say."""
    monkeypatch.setattr(interact.portable, "has_controlling_tty", lambda: True)

    def wait(*_args: object, **_kwargs: object) -> str:
        return "w"

    monkeypatch.setattr(interact.steer_tty, "tty_prompt", wait)
    interact.prompt_detach_away_mode(tmp_path, app_frontend.approval_scopes(_cfg()))
    assert capsys.readouterr().err.splitlines()[0] == (
        "[agent6] Detaching where run_commands resolves to ask; nothing will be watching to"
        " approve."
    )


# --- what records or shows the policy ----------------------------------------------------------


@pytest.mark.parametrize(
    ("isolation", "network", "word"),
    [("full", "auto", "allow"), ("full", "host", "ask"), ("partial", "auto", "ask")],
)
def test_the_controls_hold_the_configured_word_and_the_resolved_one(
    isolation: kinds.IsolationLevel, network: str, word: str
) -> None:
    rows = {
        row.leaf: row for row in target_policy.effective_controls(_cfg(network=network), isolation)
    }
    row = rows["sandbox.run_commands"]
    assert (row.configured, row.effective) == ("auto", word)
    contained = {
        row.leaf: row for row in target_policy.container_controls(_cfg(isolation="container"))
    }["sandbox.run_commands"]
    assert (contained.configured, contained.effective) == ("auto", "ask")


@pytest.mark.parametrize(
    ("isolation", "word"), [("full", "allow"), ("partial", "ask"), ("none", "ask"), ("", "auto")]
)
def test_the_manifest_stamp_holds_the_resolved_word(
    tmp_path: pathlib.Path, isolation: str, word: str
) -> None:
    """A stamp that names no level has resolved nothing, and holds the configured word."""
    session = sessions_layout.SessionLayout(tmp_path / "state", "stamped")
    session.ensure()
    stamps.write_session_manifest(
        session,
        session_id="stamped",
        user_task="t",
        base_sha="",
        base_branch="",
        run_branch=None,
        cfg=_cfg(),
        isolation=isolation,
    )
    assert sessions_manifest.read_manifest(session.session_dir).policy.run_commands == word


@pytest.mark.parametrize(
    ("level", "shown"), [("full", '"auto"  (allow)'), ("partial", '"auto"  (ask)')]
)
def test_config_show_prints_what_auto_resolves_to_on_this_host(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, level: str, shown: str
) -> None:
    from agent6.app import confine

    monkeypatch.setattr(detect, "probed_environment", lambda: None)

    def resolved_level(_requested: str, _env: object) -> str:
        return level

    monkeypatch.setattr(detect, "resolve_isolation", resolved_level)
    effective = layer.load_effective(tmp_path)
    resolved = confine.resolved_config_values(effective.config, tmp_path)
    lines = config_view.render_show(effective, resolved=resolved).splitlines()
    (line,) = [line for line in lines if line.startswith("sandbox.run_commands ")]
    assert line == f"sandbox.run_commands                           {shown:<41}default"


# --- a start nobody can answer -----------------------------------------------------------------


def _refusal(
    cfg: config_model.Config,
    isolation: kinds.IsolationLevel | None,
    *,
    clamped: bool = False,
    configured: str = "",
) -> str | None:
    return preflight.headless_approval_refusal(
        cfg,
        isolation=isolation,
        tui_enabled=False,
        away="",
        can_ask=False,
        clamped=clamped,
        configured=configured,
    )


def test_a_configured_ask_refuses_a_headless_start_in_the_words_it_had() -> None:
    for isolation in (*_LEVELS, None):
        assert _refusal(_cfg("ask"), isolation) == (
            f"sandbox.run_commands = 'ask' {_NO_ANSWER}{_REMEDIES}"
        )


@pytest.mark.parametrize(
    ("isolation", "network", "where"),
    [
        ("partial", "auto", "isolation partial, network host"),
        ("none", "auto", "isolation none, network host"),
        ("full", "host", "isolation full, network host"),
    ],
)
def test_auto_refuses_a_headless_start_where_it_asks_and_says_why(
    isolation: kinds.IsolationLevel, network: str, where: str
) -> None:
    assert _refusal(_cfg(network=network), isolation) == (
        f"sandbox.run_commands = 'auto' asks under {where}. That {_NO_ANSWER}{_REMEDIES}"
    )


@pytest.mark.parametrize("network", ["auto", "session", "listed"])
def test_auto_starts_headless_at_full_with_a_private_network(network: str) -> None:
    assert _refusal(_cfg(network=network), "full") is None
    for word in ("allow", "deny"):
        assert _refusal(_cfg(word), "partial") is None


@pytest.mark.parametrize("isolation", [*_LEVELS, None])
def test_auto_refuses_a_headless_ask_or_plan_and_names_the_modes(
    isolation: kinds.IsolationLevel | None,
) -> None:
    cfg = _cfg().with_run_commands_clamped()
    assert _refusal(cfg, isolation, clamped=True, configured="auto") == (
        "sandbox.run_commands = 'auto' asks in ask and plan modes where commands can write the"
        " workspace. That needs someone to answer, and this run has no TUI and no away-mode."
        " Every command would wait forever.\n"
        "  - unattended: --auto-approve (plan and ask treat sandbox.run_commands = 'allow' as"
        " 'ask' where commands can write the workspace)\n" + _REMEDIES.split("\n", 1)[1]
    )
    # A configured `allow` or `ask` keeps the sentence it had.
    for word in ("allow", "ask"):
        kept = _refusal(
            _cfg(word).with_run_commands_clamped(),
            isolation,
            clamped=True,
            configured=word,
        )
        assert kept is not None
        assert kept.startswith("sandbox.run_commands = 'ask' needs someone to answer, and this")


def test_an_unknown_away_mode_is_refused_before_the_command_policy_is_read() -> None:
    refusal = preflight.headless_approval_refusal(
        _cfg(), isolation="full", tui_enabled=True, away="denied", can_ask=True
    )
    assert refusal is not None and refusal.startswith("AGENT6_DETACHED_AWAY='denied' is not")


def test_auto_leaves_the_refusal_of_an_unresolved_level_to_the_isolation_step() -> None:
    """The sentence names a level; a start that has none refuses at its next step instead."""
    assert _refusal(_cfg(isolation="full"), None) is None


@pytest.mark.parametrize(
    ("isolation", "network", "parked"),
    [("full", "auto", True), ("full", "host", False), ("partial", "auto", False)],
)
def test_the_parking_note_reads_the_resolved_word(
    isolation: kinds.IsolationLevel, network: str, parked: bool
) -> None:
    """Where `auto` asks, the start was refused or a front-end answers: no note about a fetch."""
    note = preflight.headless_parking_note(
        _cfg(network=network), isolation=isolation, tui_enabled=False, away="", can_ask=False
    )
    assert note == (
        "no terminal: a fetch outside sandbox.hosts waits for agent6 attach" if parked else None
    )
