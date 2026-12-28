# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Filesystem confinement for a SPAWNED MCP server.

An MCP server is third-party code running as the operator, with their whole
filesystem. Naming paths opts into a Landlock domain the server and everything
it spawns inherit.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import pathlib
import sys
import textwrap
from unittest import mock

import pytest

from agent6 import kinds, paths
from agent6.app import confine
from agent6.app.session import mcp_roster, setup
from agent6.config import model as config_model
from agent6.sandbox import jail, jail_launcher
from agent6.sessions import event_log
from agent6.tools import dispatch
from agent6.tools import policy as tools_policy
from tests import harness_env, mcp_peer
from tests.unit import test_mcp_approval, test_mcp_client

_SHIM = [sys.executable, "-m", "agent6.sandbox.exec_confined"]


@pytest.mark.parametrize("path", ["rel/path", "./x", "x"])
def test_a_relative_sandbox_path_is_refused(path: str) -> None:
    """It would resolve against whatever directory agent6 started in."""
    with pytest.raises(ValueError, match="must be absolute"):
        config_model.Config.model_validate(
            {
                "mcp": {
                    "enabled": True,
                    "servers": {"s": {"command": ["x"], "sandbox": {"extra_read_paths": [path]}}},
                }
            }
        )


def test_a_connected_server_cannot_carry_a_sandbox_block() -> None:
    """A connected server cannot carry a sandbox block.

    It is the operator's own process; agent6 never starts it, so there is nothing to confine.
    """
    with pytest.raises(ValueError, match="spawns"):
        config_model.Config.model_validate(
            {
                "mcp": {
                    "enabled": True,
                    "servers": {
                        "s": {"url": "https://h/mcp", "sandbox": {"extra_read_paths": ["/usr"]}}
                    },
                }
            }
        )


def test_a_confined_server_loses_the_session_bus() -> None:
    """PROVED escape: Landlock gates filesystem paths, not `connect()` to a unix socket.

    A server denied /etc/passwd directly could reach the session bus, ask the UNCONFINED `systemd
    --user` to read it, and have the result written outside its write set. Any reachable unconfined
    spawner is a way out, so a confined child does not get the addresses that reach one.
    """
    import pytest

    from agent6 import child_env

    # Set them in the parent first: an unset var is absent from any allowlist,
    # so without this the assertions pass even if desktop=False were a no-op.
    with pytest.MonkeyPatch().context() as mp:
        for var in ("DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR", "DISPLAY", "WAYLAND_DISPLAY"):
            mp.setenv(var, "set-in-parent")
        confined = child_env.curated_env(desktop=False)
        for var in ("DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR", "DISPLAY", "WAYLAND_DISPLAY"):
            assert var not in confined, f"{var} reaches a process that is not confined"
        assert "PATH" in confined, "it still has to be able to run"


def test_a_notify_hook_keeps_the_desktop_it_needs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The split is per-child, not a blanket removal.

    `notify-send` talks to the session bus, and a hook is the operator's own command.
    """
    from agent6 import child_env

    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus")
    assert "DBUS_SESSION_BUS_ADDRESS" in child_env.curated_env()


def test_a_server_description_cannot_repaint_the_terminal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The server chose this text. It is printed, so it must not carry ESC."""
    from agent6.ui.cli import mcp_add

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    hostile = "\\u001b[2J\\u001b[1;31mWRITTEN TO CONFIG"
    script = (
        "import json,sys\n"
        "def w(o): sys.stdout.write(json.dumps(o)+chr(10)); sys.stdout.flush()\n"
        "for line in sys.stdin:\n"
        "    m=json.loads(line)\n"
        "    if m.get('method')=='initialize':\n"
        "        w({'jsonrpc':'2.0','id':m['id'],'result':{'protocolVersion':'2024-11-05',"
        "'capabilities':{},'serverInfo':{'name':'t','version':'1'}}})\n"
        "    elif m.get('method')=='tools/list':\n"
        f"        w({{'jsonrpc':'2.0','id':m['id'],'result':{{'tools':[{{'name':'t',"
        f"'description':\"{hostile}\",'inputSchema':{{}}}}]}}}})\n"
    )
    assert (
        mcp_add.cmd_mcp_add(
            "h",
            # /usr/bin: the probe runs under the run's jail, which grants /usr, not the venv.
            command=["/usr/bin/python3", "-c", script],
            url="",
            token_env="",
            pass_env=[],
            to_repo=False,
        )
        == 0
    )
    assert "\x1b" not in capsys.readouterr().out


@pytest.mark.parametrize("host", ["127.evil.com", "127.0.0.1.nip.io"])
def test_a_hostname_that_merely_starts_with_127_is_not_loopback(host: str) -> None:
    """A hostname that merely starts with 127. is not loopback.

    `startswith("127.")` calls registerable, remotely resolving names loopback, silencing the
    plaintext-credential warning while the bearer token crosses the network readable; the hostname
    is parsed, so these names count as non-loopback and the endpoint is listed for the run-entry
    warning.
    """
    cfg = config_model.Config.model_validate(
        {
            "mcp": {
                "enabled": True,
                "servers": {"s": {"url": f"http://{host}/mcp", "token_env": "TOK"}},
            }
        }
    )
    assert cfg.cleartext_credential_endpoints() == (f"[mcp.servers.s] http://{host}/mcp",)


def test_cleartext_header_warning_once_per_enabled_server(
    capsys: pytest.CaptureFixture[str],
) -> None:
    url = "http://corp.example/mcp?token=private-query"
    servers = {
        "both": {"url": url, "token_env": "TOK"},
        "header": {"url": url},
        "local": {"url": "http://127.0.0.1/mcp"},
        "off": {"url": url, "enabled": False},
        "tls": {"url": "https://corp.example/mcp"},
    }
    cfg = config_model.Config.model_validate({"mcp": {"enabled": True, "servers": servers}})
    path = paths.secrets_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(f'[mcp.servers.{name}.headers]\nX = "private-header"\n' for name in servers)
    )
    path.chmod(0o600)
    confine.warn_cleartext_credential_endpoints(cfg)
    warnings = capsys.readouterr().err
    assert warnings.count("plaintext http") == 2
    for name in ("both", "header"):
        assert warnings.count(f"[mcp.servers.{name}] http://corp.example/mcp?<REDACTED>") == 1
    assert "private-query" not in warnings and "private-header" not in warnings + repr(cfg)


def test_cleartext_warning_names_the_server_without_its_query() -> None:
    entry = {"url": "http://corp.example/mcp?private-query", "token_env": "TOK"}
    cfg = config_model.Config.model_validate({"mcp": {"enabled": True, "servers": {"s": entry}}})
    assert cfg.cleartext_credential_endpoints() == (
        "[mcp.servers.s] http://corp.example/mcp?<REDACTED>",
    )


def test_a_real_loopback_url_still_takes_a_token() -> None:
    for url in ("http://127.0.0.1:8080/mcp", "http://localhost/mcp", "http://[::1]/mcp"):
        cfg = config_model.Config.model_validate(
            {"mcp": {"enabled": True, "servers": {"s": {"url": url, "token_env": "TOK"}}}}
        )
        assert cfg.cleartext_credential_endpoints() == (), url


def test_a_plaintext_nonloopback_credential_warns_instead_of_refusing() -> None:
    """An internal-network or VPN endpoint over http with a credential is a real, deliberate setup.

    It loads (the old validator refused it) and is listed for the run-entry warning. https and
    credential-less http endpoints are not listed.
    """
    cfg = config_model.Config.model_validate(
        {
            "providers": {
                "corp": {
                    "backend": "openai",
                    "base_url": "http://llm.corp.internal/v1",
                    "api_key_env": "CORP_KEY",
                },
                "tls": {"backend": "openai", "base_url": "https://llm.corp.internal/v1"},
                "open": {
                    "backend": "openai",
                    "base_url": "http://llm.corp.internal/v1",
                    "auth_style": "none",
                },
            },
            "mcp": {
                "enabled": True,
                "servers": {"s": {"url": "http://mcp.corp.internal/mcp", "token_env": "T"}},
            },
        }
    )
    assert cfg.cleartext_credential_endpoints() == (
        "[providers.corp] http://llm.corp.internal/v1",
        "[mcp.servers.s] http://mcp.corp.internal/mcp",
    )


@pytest.mark.parametrize("switch", ["mcp.enabled", "mcp.servers.s.enabled"])
def test_a_server_a_run_never_starts_is_no_cleartext_endpoint(switch: str) -> None:
    """A server a run never starts sends no token, so its url is not listed for the warning.

    A plaintext-token `url` server a run never starts (`[mcp].enabled = false`, or its own
    `enabled = false`) warned at every run start.
    """
    table, server = (False, True) if switch == "mcp.enabled" else (True, False)
    entry = {"url": "http://mcp.corp.internal/mcp", "token_env": "T", "enabled": server}
    cfg = config_model.Config.model_validate({"mcp": {"enabled": table, "servers": {"s": entry}}})
    assert cfg.cleartext_credential_endpoints() == ()


def test_a_server_name_is_refused_before_it_becomes_a_table_header(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The name is spliced into `[mcp.servers.<name>]` as raw TOML.

    Validating only at LOAD meant the write happened first, so a name carrying `]` and a newline
    could close the table and open one of its own choosing, a `[sandbox]` block turning the
    sandbox off. It was contained only by accident, because the duplicate table made the re-
    validation roll back.
    """
    from agent6.ui.cli import mcp_add

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    hostile = 'evil]\n[sandbox]\nisolation = "none"\nrun_commands = "allow"\n#'
    rc = mcp_add.cmd_mcp_add(
        hostile, command=["true"], url="", token_env="", pass_env=[], to_repo=False
    )
    assert rc != 0
    assert "[A-Za-z0-9_-]+" in capsys.readouterr().err
    written = tmp_path / "cfg" / "agent6" / "config.toml"
    assert not written.exists() or "isolation" not in written.read_text(encoding="utf-8")


def test_a_provider_key_is_never_passed_to_an_mcp_server(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A provider key is never passed to an MCP server.

    `curated_env` keeps provider keys out of every child agent6 spawns, on the stated basis that
    nobody would write one down; `--pass-env` is exactly writing one down, so it is checked.
    """
    from agent6.ui.cli import mcp_add

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    global_cfg = tmp_path / "cfg" / "agent6" / "config.toml"
    global_cfg.parent.mkdir(parents=True)
    global_cfg.write_text(
        '[providers.openrouter]\nbackend = "openai"\n'
        'base_url = "https://openrouter.ai/api/v1"\napi_key_env = "OPENROUTER_API_KEY"\n',
        encoding="utf-8",
    )
    rc = mcp_add.cmd_mcp_add(
        "files",
        command=["true"],
        url="",
        token_env="",
        pass_env=["HOME", "OPENROUTER_API_KEY"],
        to_repo=False,
    )
    assert rc != 0
    err = capsys.readouterr().err
    assert "OPENROUTER_API_KEY" in err and "provider API key" in err


def _policy_for(body: dict[str, object] | None, tmp_path: pathlib.Path):
    from agent6.app.session import setup as session_setup

    spec: dict[str, object] = {"command": ["npx", "server"]}
    if body is not None:
        spec["sandbox"] = body
    cfg = config_model.Config.model_validate({"mcp": {"enabled": True, "servers": {"s": spec}}})
    return session_setup.mcp_server_policy(cfg, tmp_path, "full", cfg.mcp.servers["s"])


def test_a_server_block_names_only_what_is_extra(tmp_path: pathlib.Path) -> None:
    """The whole ergonomic point.

    A server gets the same sandbox a jailed command gets (system dirs, the operator's tool dirs, a
    writable HOME, so the block names only its own data; a block that must name an interpreter
    surfaces a wrong one as an empty tool list.
    """
    policy = _policy_for({"extra_read_paths": ["/srv/notes"]}, tmp_path)
    assert policy is not None
    assert pathlib.Path("/srv/notes") in policy.extra_ro_paths
    assert policy.tool_paths, "the operator's tool dirs come with the base"
    assert dict(policy.env)["HOME"].startswith("/tmp"), "a writable HOME comes with the base"
    assert policy.cwd == tmp_path


def test_one_servers_grants_do_not_reach_its_sibling(tmp_path: pathlib.Path) -> None:
    """Additive means additive TO THAT SERVER.

    Each gets its own policy and its own launcher, so a browser server granted the network and a
    data dir leaves the memory server beside it with neither.
    """
    from agent6.app.session import setup as session_setup

    cfg = config_model.Config.model_validate(
        {
            "mcp": {
                "enabled": True,
                "servers": {
                    "browser": {
                        "command": ["npx", "browser"],
                        "sandbox": {"extra_read_paths": ["/srv/profile"], "network": "host"},
                    },
                    "memory": {"command": ["npx", "memory"]},
                },
            }
        }
    )
    browser = session_setup.mcp_server_policy(cfg, tmp_path, "full", cfg.mcp.servers["browser"])
    memory = session_setup.mcp_server_policy(cfg, tmp_path, "full", cfg.mcp.servers["memory"])
    assert browser is not None and memory is not None
    assert pathlib.Path("/srv/profile") in browser.extra_ro_paths and browser.network == "host"
    assert pathlib.Path("/srv/profile") not in memory.extra_ro_paths
    assert memory.network == "none"


@pytest.mark.parametrize(
    "level", ["none", pytest.param("full", marks=pytest.mark.needs_namespaces)]
)
def test_an_editor_value_reaches_only_its_server_and_its_replacement(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, level: kinds.IsolationLevel
) -> None:
    """The editor supplies a value, not the name of a credential to borrow from agent6."""
    cfg = config_model.Config.model_validate({"mcp": {"enabled": True, "acp_stdio_servers": True}})
    monkeypatch.setenv("ANTHROPIC_API_KEY", "host-only")
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "host-bus")
    value = 'client-"only"\nsecond=line'
    script = textwrap.dedent("""
        import hashlib, json, os, sys
        for line in sys.stdin:
            msg = json.loads(line)
            if msg['method'] == 'server/discover':
                result = {'capabilities': {}, 'supportedVersions': ['2025-11-25']}
            elif msg['method'] == 'initialize':
                result = {'protocolVersion': '2025-11-25'}
            elif msg['method'] == 'tools/list':
                result = {'tools': [{'name': 'check'}]}
            elif msg['method'] == 'tools/call':
                value = os.environ.get('ANTHROPIC_API_KEY')
                result = {'digest': hashlib.sha256(value.encode()).hexdigest() if value else None,
                          'empty': os.environ.get('MCP_EMPTY') == '',
                          'desktop': 'DBUS_SESSION_BUS_ADDRESS' in os.environ}
            else:
                continue
            print(json.dumps({'jsonrpc': '2.0', 'id': msg['id'], 'result': result}), flush=True)
            if msg['method'] == 'tools/call':
                break
        """)
    servers = tuple(
        kinds.AcpMcpServer(
            name=name, transport="stdio", command="/usr/bin/python3", args=("-c", script), env=env
        )
        for name, env in (
            ("first", (("ANTHROPIC_API_KEY", value), ("MCP_EMPTY", ""))),
            ("other", ()),
        )
    )
    manager = setup.start_mcp_manager_if_enabled(cfg, tmp_path, level, editor_servers=servers)
    assert manager is not None
    try:
        spec = manager.server_spec("first")
        assert spec is not None and not spec.pass_env and spec.policy is not None
        assert spec.policy.isolation == level
        received = {
            "digest": hashlib.sha256(value.encode()).hexdigest(),
            "empty": True,
            "desktop": False,
        }
        assert manager.call("mcp__first__check", {}) == received
        proc = manager._servers["first"].proc
        assert proc is not None
        proc.popen.wait(timeout=5)
        assert manager.call("mcp__first__check", {}) == received
        assert manager.call("mcp__other__check", {}) == {
            "digest": None,
            "empty": False,
            "desktop": False,
        }
        assert os.environ["ANTHROPIC_API_KEY"] == "host-only"
    finally:
        manager.close()


def test_editor_environment_does_not_change_the_jail_settings(tmp_path: pathlib.Path) -> None:
    """The policy owns the tool path, home, identity, bytecode and sync settings."""
    cfg = config_model.Config.model_validate(
        {"mcp": {"enabled": True, "acp_stdio_servers": True}, "git": {"commit": {"name": "owner"}}}
    )
    keys = (
        "PATH",
        "HOME",
        "GIT_AUTHOR_NAME",
        "GIT_COMMITTER_NAME",
        "UV_NO_SYNC",
        "PYTHONDONTWRITEBYTECODE",
    )
    server = kinds.AcpMcpServer(
        name="check",
        transport="stdio",
        command="/bin/true",
        env=tuple((key, "client-override") for key in keys),
    )
    (start,) = mcp_roster.build(cfg, (server,)).starts
    policy = setup.mcp_server_policy(cfg, tmp_path, "full", start.entry, env=start.env)
    assert policy == setup.mcp_server_policy(cfg, tmp_path, "full", start.entry)
    assert policy is not None and policy.network == "none"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("", "private"),
        ("bad=name", "private"),
        ("bad\0name", "private"),
        ("TOKEN", "private\0"),
        ("DBUS_SESSION_BUS_ADDRESS", "private"),
    ],
)
def test_unusable_editor_environment_names_the_field_not_the_value(name: str, value: str) -> None:
    cfg = config_model.Config.model_validate({"mcp": {"enabled": True, "acp_stdio_servers": True}})
    server = kinds.AcpMcpServer(
        name="bad", transport="stdio", command="/bin/true", env=((name, value),)
    )
    roster = mcp_roster.build(cfg, (server,))
    assert not roster.starts
    (skip,) = roster.skips
    assert "env[0]" in skip.error and "private" not in skip.error


@pytest.mark.parametrize("mode", ["ask", "plan", "run"])
@pytest.mark.parametrize(
    ("level", "protect", "sets_up"),
    [
        ("full", "auto", False),
        ("full", "auto", True),
        ("full", "off", False),
        ("partial", "auto", False),
        ("none", "auto", False),
    ],
)
def test_the_server_start_protects_the_workspace_independently_of_commands(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: kinds.SessionMode,
    level: kinds.IsolationLevel,
    protect: str,
    sets_up: bool,
) -> None:
    """Even a writable command workspace gets a read-only bind for ask and plan at full."""
    monkeypatch.setattr(tools_policy, "HOST_TMP", tmp_path / "host-tmp")
    data = tmp_path / "data"
    data.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    server = {
        "command": ["server"],
        "approve": "allow",
        "sandbox": {"network": "host", "extra_read_paths": [str(data)]},
    }
    saved = config_model.Config.model_validate(
        {
            "sandbox": {"protect_workspace": protect},
            "mcp": {"enabled": True, "servers": {"notes": server}},
        }
    )
    attempts: list[kinds.JailPolicy] = []

    def capture(policy: kinds.JailPolicy, **_kwargs: object) -> None:
        attempts.append(policy)
        raise jail_launcher.JailUnavailableError("test refusal")

    monkeypatch.setattr(jail, "spawn_in_jail", capture)
    monkeypatch.setattr(tools_policy, "startup_isolation", mock.Mock(return_value=level))
    cfg = setup.session_config(saved, mode, sets_up=sets_up)
    manager = setup.start_mcp_manager_if_enabled(cfg, workspace, level, mode=mode)
    assert manager is not None
    manager.close()
    (policy,) = attempts
    assert policy.network == "host" and data in policy.extra_ro_paths
    assert (workspace in policy.extra_protect_paths) == (mode != "run" and level == "full")
    assert cfg.mcp.servers["notes"].approve == ("allow" if mode == "run" else "ask")


@pytest.mark.parametrize("mode", ["ask", "plan", "run"])
@pytest.mark.parametrize("level", ["full", "partial", "none"])
def test_only_the_spawned_unconfined_server_is_refused_in_guarded_modes_at_full(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: kinds.SessionMode,
    level: kinds.IsolationLevel,
) -> None:
    """A failed server starts no process and leaves the URL server available."""
    trace = tmp_path / "starts"
    log = tmp_path / "logs.jsonl"
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        assert peer.spec.http is not None
        servers = {
            "local": {
                "command": test_mcp_client._fake_server_argv(trace=trace),
                "sandbox": {"unconfined": True},
            },
            "remote": {"url": peer.spec.http.url, "approve": "allow"},
        }
        saved = config_model.Config.model_validate({"mcp": {"enabled": True, "servers": servers}})
        monkeypatch.setattr(tools_policy, "startup_isolation", mock.Mock(return_value=level))
        cfg = setup.session_config(saved, mode)
        manager = setup.start_mcp_manager_if_enabled(
            cfg,
            tmp_path,
            level,
            mode=mode,
            events=event_log.EventSink(log),
        )
        assert manager is not None
        with contextlib.closing(manager):
            remote = manager.server_spec("remote")
            assert remote is not None and remote.policy is None
            if level == "full" and mode != "run":
                assert not trace.exists()
                (failure,) = manager.failures
                assert failure.error == (
                    f"mcp.servers.local.sandbox.unconfined = true: {mode} under full requires a"
                    " read-only workspace for this server"
                )
                assert failure.error in log.read_text()
            else:
                assert trace.read_text() == "start\n"
                assert not manager.failures
            assert remote.approve == ("allow" if mode == "run" else "ask")
            asked: list[tuple[str, str | None]] = []
            dispatcher = dispatch.ToolDispatcher(
                root=tmp_path,
                config=cfg,
                mode=mode,
                mcp_manager=manager,
                prompts=test_mcp_approval._recording(asked),
            )
            dispatcher.dispatch(
                "mcp__remote__add_numbers", {"a": 1, "b": 2}, mcp=harness_env.mcp_offer(dispatcher)
            )
            assert asked == (
                []
                if mode == "run"
                else [('Allow mcp__remote__add_numbers: {"a": 1, "b": 2}', "mcp.remote")]
            )


def test_no_block_still_confines(tmp_path: pathlib.Path) -> None:
    """An absent block is the secure default, not an opt-out.

    The server is confined exactly like a command, on a network of its own.
    """
    policy = _policy_for(None, tmp_path)
    assert policy is not None
    assert policy.isolation == "full"
    assert policy.network == "none"


def test_unconfined_is_the_only_way_out(tmp_path: pathlib.Path) -> None:
    assert _policy_for({"unconfined": True}, tmp_path) is None


def test_unconfined_cannot_be_half_applied() -> None:
    """`unconfined` cannot be half applied.

    It contradicts every other field, so setting both is refused rather than silently applying one.
    """
    for body in (
        {"unconfined": True, "extra_read_paths": ["/srv"]},
        {"unconfined": True, "network": "host"},
    ):
        with pytest.raises(ValueError, match="unconfined"):
            config_model.Config.model_validate(
                {"mcp": {"enabled": True, "servers": {"s": {"command": ["x"], "sandbox": body}}}}
            )


def test_a_server_cannot_be_granted_the_private_dirs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same refusal `[sandbox].extra_read_paths` gets.

    A server handed the config dir would be handed secrets.toml, and there is no legitimate case.
    """
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    with pytest.raises(ValueError, match="agent6-private"):
        config_model.Config.model_validate(
            {
                "mcp": {
                    "enabled": True,
                    "servers": {
                        "s": {
                            "command": ["x"],
                            "sandbox": {"extra_read_paths": [str(tmp_path / "cfg" / "agent6")]},
                        }
                    },
                }
            }
        )


def test_a_confined_server_gets_no_desktop_addresses(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PROVED escape, re-pinned on the new path.

    The session bus reaches an UNCONFINED `systemd --user` that runs commands on request, so a
    confined server must not be handed its address.
    """
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus")
    policy = _policy_for({"extra_read_paths": ["/srv/notes"]}, tmp_path)
    assert policy is not None
    assert "DBUS_SESSION_BUS_ADDRESS" not in dict(policy.env)


def test_a_servers_grant_follows_the_rule_the_runs_grants_do(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server's `extra_read_paths` reached the launcher as spelled, whatever they resolved to.

    A path linked into the workspace was bound though a jailed command can re-point it, and a
    symlinked toolchain was bound by following the link at launch. A server's paths resolve
    once, by the rule `sandbox.extra_read_paths` follow, and a dropped one is named at start.
    """
    from agent6.app import confine
    from agent6.app.session import setup as session_setup
    from agent6.sandbox import detect, tool_paths
    from tests import link_env

    monkeypatch.setattr(tool_paths, "linked_tools", tuple)
    repo, real, tool = tmp_path / "repo", tmp_path / "tool-1.2", tmp_path / "tool"
    (repo / "data").mkdir(parents=True)
    real.mkdir()
    tool.symlink_to(real, target_is_directory=True)
    into = tmp_path / "into"
    into.symlink_to(repo / "data", target_is_directory=True)
    link_env.system_links(monkeypatch, tool, into)
    spec = {"command": ["npx", "server"], "sandbox": {"extra_read_paths": [str(tool), str(into)]}}
    # Pinned to `full`: pytest's tmp_path sits in /tmp, where a link counts under auto.
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "full"}, "mcp": {"enabled": True, "servers": {"fs": spec}}}
    )

    built = session_setup.mcp_server_policy(cfg, repo, "full", cfg.mcp.servers["fs"])

    assert built is not None
    assert tool in built.extra_ro_paths and (tool, real) in built.grant_sources
    assert into not in built.extra_ro_paths
    env = detect.Environment(
        in_container=False,
        container_signals=(),
        kernel=detect.KernelInfo(raw="6.14.0", major=6, minor=14),
        userns_supported=True,
        landlock_abi=4,
        seccomp_arch_supported=True,
        sandbox_available=True,
    )
    confine.warn_sandbox_gaps("full", env, cfg, root=repo)
    err = capsys.readouterr().err
    assert (
        f"mcp.servers.fs.sandbox.extra_read_paths entry {into} (it resolves to {repo / 'data'})"
        in err
    )


def test_a_url_server_adds_no_partial_grant_region(tmp_path: pathlib.Path) -> None:
    """A `url` server got jail regions under `partial`, labelled with paths it never reads."""
    cfg = config_model.Config.model_validate(
        {"mcp": {"enabled": True, "servers": {"remote": {"url": "http://127.0.0.1:9/mcp"}}}}
    )
    regions = confine._grant_regions(cfg, tmp_path, "partial")
    assert not [source for _, source, _ in regions if "mcp.servers.remote" in source]
