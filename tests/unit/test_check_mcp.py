# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 check mcp` starts each server as a run does.

A probe in a throwaway directory cannot start a server whose script lives in the workspace.
"""

from __future__ import annotations

import pathlib

import pytest

from agent6 import paths
from agent6.config import model as config_model
from agent6.sandbox import detect, jail_launcher, jail_network
from agent6.tools import mcp_catalog, mcp_client
from agent6.ui.cli import check_cmds
from tests import linked_worktree_env, mcp_peer

# The interpreter a jailed probe can reach: the run's sandbox grants /usr, not the venv.
_JAIL_PYTHON = "/usr/bin/python3"

_SERVER = (
    "import json,sys\n"
    "def w(o): sys.stdout.write(json.dumps(o)+chr(10)); sys.stdout.flush()\n"
    "for line in sys.stdin:\n"
    "    m=json.loads(line)\n"
    "    if m.get('method')=='initialize':\n"
    "        w({'jsonrpc':'2.0','id':m['id'],'result':{'protocolVersion':'2024-11-05',"
    "'capabilities':{},'serverInfo':{'name':'t','version':'1'}}})\n"
    "    elif m.get('method')=='tools/list':\n"
    "        w({'jsonrpc':'2.0','id':m['id'],'result':{'tools':[{'name':'ping',"
    "'inputSchema':{'type':'object'}}]}})\n"
    "    elif 'id' in m:\n"
    "        w({'jsonrpc':'2.0','id':m['id'],'error':{'code':-32601,"
    "'message':'Method not found'}})\n"
)


def test_an_http_only_mcp_check_does_not_create_a_command_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checking an HTTP client needs no namespace for command tools the check never starts."""

    class _Manager:
        def __init__(self) -> None:
            self.networks = {"remote": "host"}
            self.failures: tuple[()] = ()

        def descriptors(self) -> list[mcp_catalog.MCPToolDescriptor]:
            return [mcp_catalog.MCPToolDescriptor("remote", "ping", "", {})]

        def protocol_version(self, name: str) -> str:
            return "2026-07-28"

        def probe_notice(self, name: str) -> str:
            return ""

        def skipped(self) -> dict[str, tuple[mcp_catalog.MCPToolSkip, ...]]:
            return {}

        def close(self) -> None:
            return None

    def _full(_requested: str, _env: object) -> str:
        return "full"

    def _start(
        _specs: list[mcp_client.MCPServerSpec],
        *,
        session_net: jail_network.SessionNetwork | None = None,
    ) -> _Manager:
        assert session_net is None
        return _Manager()

    def _unexpected_network() -> jail_network.SessionNetwork:
        raise AssertionError("HTTP-only check created a command session network")

    monkeypatch.setattr(detect, "probed_environment", object)
    monkeypatch.setattr(detect, "resolve_isolation", _full)
    monkeypatch.setattr(mcp_client.MCPManager, "start", staticmethod(_start))
    monkeypatch.setattr(jail_network.SessionNetwork, "open", staticmethod(_unexpected_network))
    cfg = config_model.Config.model_validate(
        {"mcp": {"enabled": True, "servers": {"remote": {"url": "https://mcp.example"}}}}
    )

    checks = check_cmds._doctor_check_mcp(cfg)

    assert [(check.name, check.status) for check in checks] == [("mcp.remote", "PASS")]


@pytest.mark.parametrize(("setting", "value"), [("home", "tmp"), ("network", "session")])
def test_mcp_check_applies_the_runs_config_refusals_before_a_probe(
    monkeypatch: pytest.MonkeyPatch, setting: str, value: str
) -> None:
    """A config a run refuses (`home = "tmp"` below `full`) is reported, and no server starts.

    The check probed under a policy the run would never build: the server got a cache HOME
    while the run refuses to start.
    """

    def _partial(_requested: str, _env: object) -> str:
        return "partial"

    def _unexpected_start(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("the check started a server under a config a run refuses")

    monkeypatch.setattr(detect, "probed_environment", object)
    monkeypatch.setattr(detect, "resolve_isolation", _partial)
    monkeypatch.setattr(mcp_client.MCPManager, "start", staticmethod(_unexpected_start))
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {setting: value},
            "mcp": {"enabled": True, "servers": {"files": {"command": ["server"]}}},
        }
    )

    checks = check_cmds._doctor_check_mcp(cfg)

    assert [(check.name, check.status) for check in checks] == [("mcp", "FAIL")]
    assert f"sandbox.{setting} = {value!r} requires sandbox.isolation = 'full'" in checks[0].detail


@pytest.mark.parametrize("at", [".", ".git"])
def test_mcp_check_starts_no_server_under_a_write_grant_reaching_a_linked_git_dir(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, at: str
) -> None:
    """The check reported the grant alone, and nothing said that a run would refuse it."""

    def _unexpected_start(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("the check started a server under a config a run refuses")

    monkeypatch.setattr(detect, "probed_environment", object)
    monkeypatch.setattr(detect, "resolve_isolation", linked_worktree_env.full)
    monkeypatch.setattr(mcp_client.MCPManager, "start", staticmethod(_unexpected_start))
    repo, checkout = linked_worktree_env.linked_worktree(tmp_path)
    monkeypatch.chdir(checkout)
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"extra_write_paths": [str(repo / at)]},
            "mcp": {"enabled": True, "servers": {"files": {"command": ["server"]}}},
        }
    )

    checks = check_cmds._doctor_check_mcp(cfg)

    said = (
        linked_worktree_env.covered(repo)
        if at == "."
        else linked_worktree_env.refused(repo / at, repo / ".git")
    )
    assert [(check.name, check.status, check.detail) for check in checks] == [
        ("mcp", "FAIL", f"a run would refuse: {said}")
    ]


class _StartedError(Exception):
    """A stand-in for `MCPManager.start` was called; the message is what stderr held."""


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_mcp_check_warns_of_a_cleartext_header_before_it_starts_the_server(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], scheme: str
) -> None:
    """The check sent a private header over plain http without the warning a run's start gives."""

    def _start(*_args: object, **_kwargs: object) -> object:
        raise _StartedError(capsys.readouterr().err)

    monkeypatch.setattr(detect, "probed_environment", object)
    monkeypatch.setattr(detect, "resolve_isolation", linked_worktree_env.full)
    monkeypatch.setattr(mcp_client.MCPManager, "start", staticmethod(_start))
    secrets = paths.secrets_path()
    secrets.parent.mkdir(parents=True, exist_ok=True)
    secrets.write_text('[mcp.servers.s.headers]\nX-Key = "private-key"\n', encoding="utf-8")
    secrets.chmod(0o600)
    cfg = config_model.Config.model_validate(
        {"mcp": {"enabled": True, "servers": {"s": {"url": f"{scheme}://corp.example/mcp"}}}}
    )

    with pytest.raises(_StartedError) as started:
        check_cmds._doctor_check_mcp(cfg)

    warning = (
        "[agent6] WARNING: [mcp.servers.s] http://corp.example/mcp sends its credential over"
        " plaintext http to a non-loopback host: anyone on the network path can read it."
        " Use https where you can.\n"
    )
    assert str(started.value) == (warning if scheme == "http" else "")


def test_mcp_check_reports_a_session_network_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A network holder failure is a failed preflight row, not a traceback."""

    def _full(_requested: str, _env: object) -> str:
        return "full"

    def _refuse_network() -> jail_network.SessionNetwork:
        raise jail_launcher.JailUnavailableError("the session network could not be created: denied")

    monkeypatch.setattr(detect, "probed_environment", object)
    monkeypatch.setattr(detect, "resolve_isolation", _full)
    monkeypatch.setattr(jail_network.SessionNetwork, "open", staticmethod(_refuse_network))
    cfg = config_model.Config.model_validate(
        {
            "mcp": {
                "enabled": True,
                "servers": {
                    "notes": {
                        "command": ["notes-mcp"],
                        "sandbox": {"network": "session"},
                    }
                },
            }
        }
    )

    checks = check_cmds._doctor_check_mcp(cfg)

    assert checks[-1].name == "mcp"
    assert checks[-1].status == "FAIL"
    assert "session network could not be created" in checks[-1].detail


def test_mcp_check_distinguishes_missing_and_empty_tool_selections(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The probe names a missing tool and counts only the tools the run offers."""
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        assert peer.spec.http is not None
        url = peer.spec.http.url
        tools = [{"name": "all"}, {"name": "ping"}]
        peer.answers["tools/list"] = lambda _: (200, {"result": {"tools": tools}})
        servers: dict[str, dict[str, str | list[str]]] = {
            "empty": {"url": url, "tools": []},
            "missing": {"url": url, "tools": ["ping", "read.file"]},
            "one": {"url": url, "tools": ["all"]},
        }
        cfg = config_model.Config.model_validate({"mcp": {"enabled": True, "servers": servers}})
        checks = check_cmds._doctor_check_mcp(cfg)
    assert [(c.name, c.status) for c in checks] == [
        ("mcp.empty", "FAIL"),
        ("mcp.missing", "FAIL"),
        ("mcp.one", "PASS"),
    ]
    shown = capsys.readouterr().out
    assert "empty: started but exposed no usable tools" in shown
    assert (
        "missing: server 'missing' did not advertise every tool in mcp.servers.missing.tools;"
        " missing: 'read.file'\n"
    ) in shown
    assert "one: 1 tool," in shown
    assert "not offered" not in shown


@pytest.mark.needs_namespaces
def test_a_server_script_inside_the_workspace_is_checked(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A server script inside the workspace is checked.

    The check's workspace root is the repository.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "server.py").write_text(_SERVER, encoding="utf-8")
    monkeypatch.chdir(repo)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    cfg = config_model.Config.model_validate(
        {"mcp": {"enabled": True, "servers": {"inrepo": {"command": [_JAIL_PYTHON, "server.py"]}}}}
    )

    checks = check_cmds._doctor_check_mcp(cfg)

    assert [(c.name, c.status) for c in checks] == [("mcp.inrepo", "PASS")], checks
    assert "1 tool, protocol 2024-11-05," in checks[0].detail
    assert "inrepo: 1 tool," in capsys.readouterr().out


def test_a_server_whose_every_tool_is_skipped_reads_no_usable_tools(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A server that listed tools, none of them usable, reads "no usable tools" with the reasons.

    It read "started but exposed no tools" above the tools it had listed.
    """
    skip = mcp_catalog.MCPToolSkip("remote", "a b", "its name has a character outside A-Z")

    class _Manager:
        def __init__(self) -> None:
            self.networks = {"remote": "remote (not jailed)"}
            self.failures: tuple[()] = ()

        def descriptors(self) -> list[mcp_catalog.MCPToolDescriptor]:
            return []

        def protocol_version(self, name: str) -> str:
            return "2026-07-28"

        def probe_notice(self, name: str) -> str:
            return ""

        def skipped(self) -> dict[str, tuple[mcp_catalog.MCPToolSkip, ...]]:
            return {"remote": (skip,)}

        def close(self) -> None:
            return None

    def _start(
        _specs: list[mcp_client.MCPServerSpec],
        *,
        session_net: jail_network.SessionNetwork | None = None,
    ) -> _Manager:
        return _Manager()

    def _full(_requested: str, _env: object) -> str:
        return "full"

    monkeypatch.setattr(detect, "probed_environment", object)
    monkeypatch.setattr(detect, "resolve_isolation", _full)
    monkeypatch.setattr(mcp_client.MCPManager, "start", staticmethod(_start))
    cfg = config_model.Config.model_validate(
        {"mcp": {"enabled": True, "servers": {"remote": {"url": "https://mcp.example"}}}}
    )

    checks = check_cmds._doctor_check_mcp(cfg)

    assert [(c.name, c.status, c.detail) for c in checks] == [
        (
            "mcp.remote",
            "FAIL",
            "started but exposed no usable tools, protocol 2026-07-28,"
            " network: remote (not jailed), approve: ask",
        )
    ]
    assert f"    {skip.notice}" in capsys.readouterr().out
