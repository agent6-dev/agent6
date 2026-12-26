# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`[mcp.servers.<name>.sandbox] unconfined = true`: the start and the check say what it costs.

No test here starts a server: the manager's start is a stub.
"""

from __future__ import annotations

import pathlib
from collections.abc import Iterable
from unittest import mock

import pytest

from agent6 import kinds
from agent6.app import reporter
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.tools import mcp_client
from agent6.ui.cli import check_sandbox

_UNCONFINED: dict[str, object] = {
    "command": ["notes-server"],
    "sandbox": {"unconfined": True},
}
_WARNING = (
    "[agent6] WARNING: MCP server 'notes' runs on this host with your rights, outside the jail"
    " (mcp.servers.notes.sandbox.unconfined = true). It works in this workspace, where a jailed"
    " command can change what it reads and runs, so the jail does not bound a session that can"
    " call it."
)


def _config(server: dict[str, object], level: str = "full") -> config_model.Config:
    return config_model.Config.model_validate(
        {"sandbox": {"isolation": level}, "mcp": {"enabled": True, "servers": {"notes": server}}}
    )


def _start(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    cfg: config_model.Config,
    level: kinds.IsolationLevel,
) -> tuple[list[str], list[list[str]]]:
    """Run the start of a session's servers with no server started.

    Returns:
        Every line the start said, and the lines said before each start of the servers.
    """
    said: list[str] = []
    before: list[list[str]] = []

    def start(_specs: Iterable[mcp_client.MCPServerSpec], **_how: object) -> mock.Mock:
        before.append(list(said))
        return mock.Mock(failures=(), skipped=dict)

    monkeypatch.setattr(mcp_client.MCPManager, "start", start)
    output = reporter.Reporter(out=said.append, err=said.append)
    session_setup.start_mcp_manager_if_enabled(cfg, tmp_path, level, reporter=output)
    return said, before


@pytest.mark.parametrize("level", ["full", "partial"])
def test_a_start_names_what_a_server_outside_the_jail_costs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, level: kinds.IsolationLevel
) -> None:
    """A jailed session started the server with one line that named no cost, after it ran."""
    said, before = _start(monkeypatch, tmp_path, _config(_UNCONFINED, level), level)
    assert said == [_WARNING]
    assert before == [[_WARNING]], "the warning comes before the servers start"


@pytest.mark.parametrize("level", ["full", "partial"])
@pytest.mark.parametrize(
    "server",
    [
        {"command": ["notes-server"], "sandbox": {"network": "host"}},
        {"url": "http://127.0.0.1:9/mcp"},
        {**_UNCONFINED, "enabled": False},
    ],
    ids=["jailed", "url", "disabled"],
)
def test_a_server_that_is_jailed_remote_or_disabled_gets_no_such_warning(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    level: kinds.IsolationLevel,
    server: dict[str, object],
) -> None:
    said, _before = _start(monkeypatch, tmp_path, _config(server, level), level)
    assert said == []


def test_no_warning_where_nothing_is_jailed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At `none` the start says that every command and server runs with no jail."""
    said, before = _start(monkeypatch, tmp_path, _config(_UNCONFINED, "none"), "none")
    assert (said, before) == ([], [[]])


@pytest.mark.parametrize("level", ["full", "partial"])
def test_check_sandbox_names_the_cost_in_the_servers_row(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], level: kinds.IsolationLevel
) -> None:
    """The row named the filesystem and the network, and not what a jailed command can do."""
    check_sandbox._mcp_lines(_config(_UNCONFINED, level), tmp_path, level)
    assert capsys.readouterr().out.splitlines()[1:] == [
        "    notes: spawned UNCONFINED  ! approve=ask  the whole filesystem and network, with"
        " your rights; a jailed command can change what it reads and runs in the workspace"
        " (mcp.servers.notes.sandbox.unconfined = true)"
    ]
    check_sandbox._mcp_lines(_config({"command": ["notes-server"]}, level), tmp_path, level)
    network = "none" if level == "full" else "host"
    assert capsys.readouterr().out.splitlines()[1:] == [
        f"    notes: spawned in the jail  approve=ask  paths ro+0 rw+0, network {network}"
    ]
