# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Startup-warning helpers in app/preflight."""

from __future__ import annotations

import pathlib
import time

import pytest

from agent6 import kinds
from agent6.app import preflight as app_preflight
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model


def _ask_cfg() -> config_model.Config:
    return config_model.Config.model_validate({"sandbox": {"run_commands": "ask"}})


def test_a_run_that_cannot_be_asked_refuses_instead_of_hanging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`ask` needs someone to answer.

    With no terminal, no TUI and no away-mode the first command waits forever, and since the
    verify gate is a command too, that is essentially every run, every /parallel child included. A
    note alone does not stop the hang; the run is refused.
    """
    refusal = app_preflight.headless_approval_refusal(
        _ask_cfg(), tui_enabled=False, away="", can_ask=False
    )
    assert refusal is not None
    assert "would wait forever" in refusal
    assert "--auto-approve" in refusal  # the fix is named
    assert (
        "no commands: sandbox.run_commands = 'deny' (or --no-commands on run, resume and fork)"
        in refusal
    )


def test_a_clamped_session_kind_names_the_flag_not_the_config_value() -> None:
    """Plan and ask clamp a standing run_commands = "allow" to ask.

    The remedy names --auto-approve and the clamp, never the value that is already set.
    """
    refusal = app_preflight.headless_approval_refusal(
        _ask_cfg(), tui_enabled=False, away="", can_ask=False, clamped=True
    )
    assert refusal is not None
    assert (
        "  - unattended: --auto-approve (plan and ask treat sandbox.run_commands = 'allow' as"
        " 'ask')\n"
    ) in refusal
    assert "sandbox.run_commands = 'allow' (or --auto-approve)" not in refusal


@pytest.mark.parametrize(
    ("tui", "away", "commands", "can_ask"),
    [
        (True, "", "ask", False),  # a TUI can answer
        (False, "wait", "ask", False),  # an away-mode says what an absent operator meant
        (False, "deny", "ask", False),  # ... including "deny", which a btw uses
        (False, "", "allow", False),  # nothing to approve
        (False, "", "deny", False),  # commands withheld entirely
        (False, "", "ask", True),  # the front-end asks out of band (a terminal, ACP)
    ],
)
def test_answerable_runs_are_not_refused(
    tui: bool, away: str, commands: str, can_ask: bool
) -> None:
    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": commands}})
    assert (
        app_preflight.headless_approval_refusal(cfg, tui_enabled=tui, away=away, can_ask=can_ask)
        is None
    )


def test_the_lifecycle_sets_the_repos_hook_policy_itself(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lifecycle sets the repo's hook policy itself.

    A front-end that calls the lifecycle directly (`agent6 acp`) must not leave a repo that opted
    into its own hooks with them silently off; the setting fails safe, which is how a knob `config
    show` reports can go ignored on one surface unnoticed.
    """
    from agent6.app import frontend
    from agent6.app import run as lifecycle

    seen: list[bool] = []

    def _capture(captured: config_model.Config) -> None:
        seen.append(captured.git.run_repo_hooks)

    monkeypatch.setattr(session_setup, "apply_git_ops_policy", _capture)
    monkeypatch.chdir(tmp_path)
    cfg = config_model.Config.model_validate({"git": {"run_repo_hooks": True}})
    # It refuses immediately after (no git identity here); the policy is set
    # before anything git touches the repo, which is the point.
    from agent6.app import reporter
    from agent6.ui.acp import frontend as acp_frontend

    front = acp_frontend.acp_frontend(
        say=lambda _line: None,
        ask=lambda _p, _o, _s, _c, _u=None: None,
        capabilities=frontend.FrontendCapabilities(),
        agent6_exe=lambda: "agent6",
        spawn_detached_resume=lambda _cwd, _rid, _flags: "",
    )
    said: list[str] = []
    lifecycle.run_task(
        cfg,
        "t",
        started_at=time.time(),
        frontend=front,
        reporter=reporter.Reporter(out=said.append, err=said.append),
    )
    assert seen == [True], said


def test_a_misspelled_away_mode_refuses_instead_of_reading_as_intent() -> None:
    """A misspelled away mode refuses instead of reading as intent.

    Any non-empty AGENT6_DETACHED_AWAY lifting the refusal lets a typo start the run, and the first
    approval then waits forever.
    """
    refusal = app_preflight.headless_approval_refusal(
        _ask_cfg(), tui_enabled=False, away="denied", can_ask=False
    )
    assert refusal is not None
    assert "'denied' is not an away-mode" in refusal
    assert "AGENT6_DETACHED_AWAY=wait|deny|approve" in refusal


def test_a_misspelled_away_mode_refuses_even_where_a_person_could_answer() -> None:
    """A setting the run cannot honor is an error on every surface.

    Refuse naming the accepted set rather than prompting as if it were unset.
    """
    assert (
        app_preflight.headless_approval_refusal(
            _ask_cfg(), tui_enabled=True, away="Deny", can_ask=True
        )
        is not None
    )


@pytest.mark.parametrize("commands", ["allow", "deny"])
def test_a_misspelled_away_mode_refuses_when_commands_are_settled(commands: str) -> None:
    """A misspelled away mode refuses when commands are settled.

    Away mode also decides fetch, MCP and question prompts, so settling run_command does not make an
    invalid launcher value harmless.
    """
    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": commands}})
    refusal = app_preflight.headless_approval_refusal(
        cfg, tui_enabled=False, away="denied", can_ask=False
    )
    assert refusal is not None
    assert "'denied' is not an away-mode" in refusal


def test_an_away_mode_that_is_honored_starts_the_run() -> None:
    for away in ("wait", "deny", "approve"):
        assert (
            app_preflight.headless_approval_refusal(
                _ask_cfg(), tui_enabled=False, away=away, can_ask=False
            )
            is None
        )


def test_the_preflight_notices_go_through_the_injected_reporter() -> None:
    """The preflight notices go through the injected reporter.

    `agent6 acp` injects a Reporter so what the lifecycle says reaches the editor; a notice printed
    directly never tells an editor's operator the run started gateless or its spend is unmetered.
    """
    import inspect

    from agent6.app import preflight

    source = inspect.getsource(preflight)
    body = source[source.index("def budget_preflight") :]
    assert "print(" not in body, "a preflight notice still bypasses the Reporter"


# An enabled MCP server that asks; `--auto-approve` would turn its `approve` into "allow".
_ASKING_MCP: dict[str, object] = {"enabled": True, "servers": {"docs": {"command": ["docs-mcp"]}}}


def _note(
    sandbox: dict[str, object],
    mcp: dict[str, object] | None = None,
    isolation: kinds.IsolationLevel = "full",
) -> str | None:
    data: dict[str, object] = {"sandbox": {"run_commands": "allow", **sandbox}}
    if mcp is not None:
        data["mcp"] = mcp
    cfg = config_model.Config.model_validate(data)
    return app_preflight.headless_parking_note(
        cfg, isolation=isolation, tui_enabled=False, away="", can_ask=False
    )


def test_the_parking_note_says_a_fetch_never_parks_under_hosts_unlisted_deny() -> None:
    """Under `sandbox.hosts_unlisted = "deny"` a fetch never asks, but the note said it parks."""
    note = _note({"hosts_unlisted": "deny", "hosts": ["pypi.org"]}, _ASKING_MCP)
    assert note is not None
    assert "an MCP call parks the run" in note
    assert 'sandbox.hosts_unlisted = "deny" refuses a fetch outside sandbox.hosts' in note
    assert "fetch approval" not in note and "a fetch outside sandbox.hosts or" not in note


@pytest.mark.parametrize(
    "mcp",
    [
        None,
        {"enabled": False, "servers": _ASKING_MCP["servers"]},
        {"enabled": True, "servers": {"docs": {"command": ["docs-mcp"], "enabled": False}}},
        {"enabled": True, "servers": {"docs": {"command": ["docs-mcp"], "approve": "allow"}}},
    ],
    ids=["no-servers", "table-off", "server-off", "server-allowed"],
)
def test_the_parking_note_names_no_mcp_call_when_no_server_asks(
    mcp: dict[str, object] | None,
) -> None:
    """With no enabled MCP server that asks, the note said an MCP call parks the run."""
    note = _note({"hosts_unlisted": "ask"}, mcp)
    assert note is not None and "MCP" not in note
    assert 'sandbox.hosts_unlisted = "ask" parks the run at a fetch outside sandbox.hosts' in note
    assert "AGENT6_DETACHED_AWAY=approve a fetch approval still waits for an answer" in note
    assert _note({"hosts_unlisted": "deny"}, mcp) is None, "nothing asks, so nothing parks"


@pytest.mark.parametrize(
    ("sandbox", "isolation"),
    [
        ({"network": "host"}, "full"),
        ({}, "partial"),
        ({}, "none"),
        ({"hosts": [], "hosts_unlisted": "deny"}, "full"),
    ],
    ids=["host-network", "partial", "none", "no-host-passes"],
)
def test_the_parking_note_names_no_fetch_when_the_run_has_none(
    sandbox: dict[str, object], isolation: kinds.IsolationLevel
) -> None:
    """A run without `fetch` (host networking, no full isolation) was told a fetch parks it."""
    assert _note(sandbox, isolation=isolation) is None, "nothing asks, so nothing parks"
    note = _note(sandbox, _ASKING_MCP, isolation=isolation)
    assert note is not None and "fetch" not in note
    assert note.endswith(
        "an MCP call parks the run at its approval until `agent6 attach` answers it."
        " AGENT6_DETACHED_AWAY=deny auto-denies."
        " AGENT6_DETACHED_AWAY=approve grants the command and MCP scopes."
    )


def test_the_parking_note_names_a_commands_connection_under_listed() -> None:
    """Under `listed` a command's connection asks as a fetch does, but the note named a fetch."""
    note = _note({"network": "listed"})
    assert note is not None
    assert (
        'sandbox.hosts_unlisted = "ask" parks the run at a fetch or a command\'s connection'
        " outside sandbox.hosts" in note
    )
    assert "AGENT6_DETACHED_AWAY=approve a host approval still waits for an answer" in note
    asks = _note({"network": "listed"}, _ASKING_MCP)
    assert asks is not None
    assert "parks a fetch or a command's connection outside sandbox.hosts the same way" in asks
    assert "but a host approval still waits for an answer" in asks
    denies = _note(
        {"network": "listed", "hosts_unlisted": "deny", "hosts": ["a.test"]}, _ASKING_MCP
    )
    assert denies is not None
    assert (
        "refuses a fetch or a command's connection outside sandbox.hosts without asking" in denies
    )
    no_commands = _note({"network": "listed", "run_commands": "deny"})
    assert no_commands is not None and "command's connection" not in no_commands


def test_a_headless_run_with_settled_commands_is_told_what_still_parks_it() -> None:
    """A headless run with settled commands is told what still parks.

    `--auto-approve` settles commands, so the refusal lets the run start; a fetch outside
    `sandbox.hosts` or an MCP call still asks, and with nobody to answer it the run
    parks until a front-end attaches. The start says so and names the away mode that auto-denies;
    a run that can be asked, or one with an away mode, gets no note.
    """
    allowed = config_model.Config.model_validate(
        {"sandbox": {"run_commands": "allow"}, "mcp": _ASKING_MCP}
    )
    note = app_preflight.headless_parking_note(
        allowed, isolation="full", tui_enabled=False, away="", can_ask=False
    )
    assert note is not None
    assert "an MCP call parks the run" in note and "AGENT6_DETACHED_AWAY=deny" in note
    assert "=approve grants the command and MCP scopes" in note
    assert "fetch approval still waits for an answer" in note
    assert 'sandbox.hosts_unlisted = "ask" parks a fetch outside sandbox.hosts' in note
    assert (
        app_preflight.headless_parking_note(
            _ask_cfg(), isolation="full", tui_enabled=False, away="", can_ask=False
        )
        is None
    )
    assert (
        app_preflight.headless_parking_note(
            allowed, isolation="full", tui_enabled=False, away="deny", can_ask=False
        )
        is None
    )
    assert (
        app_preflight.headless_parking_note(
            allowed, isolation="full", tui_enabled=False, away="", can_ask=True
        )
        is None
    )
    assert (
        app_preflight.headless_parking_note(
            allowed, isolation="full", tui_enabled=True, away="", can_ask=False
        )
        is None
    )


def test_the_route_preflight_precedes_isolation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The route preflight precedes isolation.

    `select_isolation` runs `budget_preflight`, which prices the configured model from the cache the
    route preflight's key check refreshes; with the key check after it, a cold cache makes a first
    run refuse (max_tokens_fallback 0) or print a price notice a second run never sees.
    """
    from agent6.app import frontend, reporter
    from agent6.app import run as lifecycle
    from agent6.ui.acp import frontend as acp_frontend

    seen: list[str] = []

    class _Stop(Exception):  # noqa: N818  # a signal, not an error  # a signal, not an error
        pass

    def _route(*_a: object, **_k: object) -> bool:
        seen.append("route_preflight")
        return True

    def _isolation(*_a: object, **_k: object) -> str:
        seen.append("select_isolation")
        raise _Stop

    monkeypatch.setattr(app_preflight, "route_preflight", _route)
    monkeypatch.setattr(session_runtime, "select_isolation", _isolation)
    monkeypatch.chdir(tmp_path)
    front = acp_frontend.acp_frontend(
        say=lambda _line: None,
        ask=lambda _p, _o, _s, _c, _u=None: None,
        capabilities=frontend.FrontendCapabilities(),
        agent6_exe=lambda: "agent6",
        spawn_detached_resume=lambda _cwd, _rid, _flags: "",
    )
    said: list[str] = []
    with pytest.raises(_Stop):
        lifecycle.run_task(
            config_model.Config(),
            "t",
            started_at=time.time(),
            frontend=front,
            reporter=reporter.Reporter(out=said.append, err=said.append),
        )
    assert seen == ["route_preflight", "select_isolation"], said
