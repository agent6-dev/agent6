# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`[mcp.servers.<n>.sandbox].network`: the per-server switch.

One axis at a different scope, so the shared words mean the same thing and the
refuse/degrade rules are identical. A server has one value `[sandbox].network`
lacks: it can be `none` (alone) because it is one process. The
outcome (a confined server cannot reach a live listener) is asserted in
`tests/security/test_mcp_network_confinement.py`; this file is the config
contract and the refuse/degrade split.
"""

from __future__ import annotations

import pathlib
from typing import Literal

import pytest

from agent6 import kinds
from agent6.app import confine
from agent6.config import model as config_model


def _server(body: dict[str, object]) -> config_model.Config:
    return config_model.Config.model_validate(
        {"mcp": {"enabled": True, "servers": {"s": {"command": ["x"], "sandbox": body}}}}
    )


def test_network_defaults_to_auto() -> None:
    """The secure-and-degrading default, matching every other `auto` in the config.

    No network where the host can provide a namespace, a warning where it cannot: a server is
    confined like a command.
    """
    cfg = _server({})
    sandbox = cfg.mcp.servers["s"].sandbox
    assert sandbox is not None
    assert sandbox.network == "auto"


def test_the_words_mean_the_same_on_both_sides() -> None:
    """One axis, one vocabulary.

    A server takes every word `[sandbox].network` takes, plus `none`, which a single process
    can be and a group of commands cannot.
    """
    from agent6.config import sandbox_config

    for value in ("auto", "none", "session", "host"):
        cfg = _server({"network": value})
        sandbox = cfg.mcp.servers["s"].sandbox
        assert sandbox is not None and sandbox.network == value
    with pytest.raises(ValueError, match="network"):
        sandbox_config.SandboxConfig(network="none")  # pyrefly: ignore[bad-argument-type]


@pytest.mark.parametrize("isolation", ["partial", "none"])
def test_explicit_block_refuses_where_there_is_no_namespace(
    isolation: kinds.IsolationLevel,
) -> None:
    """An explicit `none` refuses wherever there is no network namespace.

    An operator who wrote `none` asked for enforcement, so a host that cannot give a network
    namespace refuses rather than running the server connected; `none` isolation ran it connected.
    """
    cfg = _server({"network": "none"})
    err = confine.check_mcp_network_support(cfg, isolation)
    assert err is not None and "'s'" in err and "full" in err and f"'{isolation}'" in err
    assert confine.check_mcp_network_support(cfg, "full") is None


@pytest.mark.parametrize("network", ["none", "session"])
@pytest.mark.parametrize("switch", ["mcp.enabled", "mcp.servers.s.enabled"])
def test_a_server_a_run_never_starts_refuses_no_run(
    switch: str, network: str, tmp_path: pathlib.Path
) -> None:
    """A server a run never starts refuses nothing, whichever switch keeps it off.

    A `none` or `session` server under `[mcp].enabled = false` refused a `partial` run that would
    start nothing, while `check mcp` read the same config as PASS.
    """
    from agent6.app.session import setup as session_setup

    def config(on: bool) -> config_model.Config:
        table, server = (on, True) if switch == "mcp.enabled" else (True, on)
        entry = {"command": ["x"], "enabled": server, "sandbox": {"network": network}}
        return config_model.Config.model_validate(
            {"mcp": {"enabled": table, "servers": {"s": entry}}}
        )

    off = config(False)
    assert session_setup.start_mcp_manager_if_enabled(off, tmp_path, "partial") is None
    assert confine.config_refusal(off, "partial", tmp_path) is None
    err = confine.config_refusal(config(True), "partial", tmp_path)
    assert err is not None and err.startswith("MCP server 's'"), "the switch alone differs"


def test_auto_degrades_with_a_warning_naming_the_server(
    capsys: pytest.CaptureFixture[str], tmp_path: pathlib.Path
) -> None:
    """`auto` degrades with a warning naming the server and what the host network reaches.

    The default cannot be enforced everywhere, so where it cannot it says so once, per server, at
    MCP setup, where the operator is already being told about their servers, rather than inside the
    isolation warner, which is about the level's own gaps.
    """
    from agent6.app.session import setup as session_setup

    cfg = _server({})
    assert confine.check_mcp_network_support(cfg, "partial") is None  # never a refusal
    session_setup.start_mcp_manager_if_enabled(cfg, tmp_path, "partial")
    err = capsys.readouterr().err
    assert "MCP server 's' uses the host network, including 127.0.0.1 and the cloud metadata" in err
    assert "address 169.254.169.254." in err


def test_a_table_less_server_degrades_with_the_same_warning(
    capsys: pytest.CaptureFixture[str], tmp_path: pathlib.Path
) -> None:
    """A table-less server degrades with the same warning.

    A server with no `[sandbox]` table has effective network `auto`, exactly like one that wrote
    `network = "auto"`: the spawn policy gives it a network of its own (degrading to the host's on
    `partial`), and the degrade warning reads the same effective value, or a table-less server keeps
    the host's network on `partial` with nothing said.
    """
    from agent6.app.session import setup as session_setup

    cfg = config_model.Config.model_validate(
        {"mcp": {"enabled": True, "servers": {"s": {"command": ["x"]}}}}
    )
    assert cfg.mcp.servers["s"].sandbox is None
    assert cfg.mcp.servers["s"].effective_network == "auto"
    assert confine.check_mcp_network_support(cfg, "partial") is None  # auto never refuses
    session_setup.start_mcp_manager_if_enabled(cfg, tmp_path, "partial")
    err = capsys.readouterr().err
    assert "MCP server 's'" in err and "network" in err


def test_host_is_silent(capsys: pytest.CaptureFixture[str], tmp_path: pathlib.Path) -> None:
    """An operator who granted the network asked for it; nothing degraded."""
    from agent6.app.session import setup as session_setup

    cfg = _server({"network": "host"})
    assert confine.check_mcp_network_support(cfg, "partial") is None
    session_setup.start_mcp_manager_if_enabled(cfg, tmp_path, "partial")
    assert "MCP server" not in capsys.readouterr().err


@pytest.mark.parametrize("isolation", ["partial", "none"])
@pytest.mark.parametrize(
    "server",
    [{"url": "http://127.0.0.1:9/mcp"}, {"command": ["x"], "sandbox": {"unconfined": True}}],
    ids=["url", "unconfined"],
)
def test_a_server_agent6_does_not_jail_gets_no_network_warning(
    server: dict[str, object],
    isolation: kinds.IsolationLevel,
    capsys: pytest.CaptureFixture[str],
    tmp_path: pathlib.Path,
) -> None:
    """A `url` or `unconfined` server got a network degrade warning.

    It said taking the network away needs 'full' and named `sandbox.network = 'none'`. Config
    refuses that value for both kinds of server, and 'full' gives such a server the same network.
    """
    from agent6.app.session import setup as session_setup

    cfg = config_model.Config.model_validate(
        {"mcp": {"enabled": True, "servers": {"jailed": {"command": ["x"]}, "s": server}}}
    )
    mgr = session_setup.start_mcp_manager_if_enabled(cfg, tmp_path, isolation)
    assert mgr is not None
    mgr.close()
    err = capsys.readouterr().err
    assert "WARNING: MCP server 'jailed' uses the host network" in err  # the sibling degrades
    assert "MCP server 's' uses the host network" not in err


@pytest.mark.parametrize("value", ["auto", "session", "host"])  # the shared words
@pytest.mark.parametrize("isolation", ["full", "partial", "none"])
def test_the_per_server_knob_answers_exactly_like_tool_network(
    value: Literal["auto", "session", "host"], isolation: kinds.IsolationLevel
) -> None:
    """One axis, one vocabulary, one set of rules.

    They drifted: the per-server guard read `if isolation == "full"` where the sibling reads `if
    isolation != "partial"`, so the enforce value refused under `none`, where nothing is confined
    anyway and the blanket unsandboxed warning covers it. A table of the two side by side is what
    caught it, so here is the table.
    """
    from agent6.config import sandbox_config

    per_server = confine.check_mcp_network_support(_server({"network": value}), isolation)
    global_knob = confine.check_network_support(
        config_model.Config(sandbox=sandbox_config.SandboxConfig(network=value)),
        isolation,
    )
    assert (per_server is None) == (global_knob is None), (
        f"{value!r} on {isolation!r}: per-server says"
        f" {'refuse' if per_server else 'run'}, tool_network says"
        f" {'refuse' if global_knob else 'run'}"
    )


def _container_refusal(name: str) -> str:
    return (
        f"MCP server {name!r} would run on this host with no sandbox: sandbox.isolation ="
        " 'container' confines commands in the container, and agent6 starts a spawned MCP server"
        " on this host. Set its sandbox.unconfined = true to accept that, or its enabled = false,"
        " or run agent6 inside the container."
    )


def _container_config(servers: dict[str, object], *, enabled: bool = True) -> config_model.Config:
    return config_model.Config.model_validate(
        {"sandbox": {"isolation": "container"}, "mcp": {"enabled": enabled, "servers": servers}}
    )


def test_a_container_run_refuses_a_server_it_would_start_with_no_jail(
    tmp_path: pathlib.Path,
) -> None:
    """A `container` run started each spawned MCP server on this host at `none`, with no jail.

    `resolve_isolation` answers `none` for `container`, and the server policy built from it
    is a plain subprocess. `url` and `unconfined` servers state that agent6 confines nothing.
    """
    spawned = {"command": ["x"]}
    url = {"url": "http://127.0.0.1:9/mcp"}
    unconfined = {"command": ["x"], "sandbox": {"unconfined": True}}
    both = _container_config({"b": spawned, "c": spawned, "a": url})
    assert confine.config_refusal(both, "none", tmp_path) == _container_refusal("b")
    assert confine.config_refusal(both, "none", tmp_path, mcp_network=False) == (
        _container_refusal("b")
    )
    assert (
        confine.config_refusal(_container_config({"a": url, "u": unconfined}), "none", tmp_path)
        is None
    )
    assert (
        confine.config_refusal(_container_config({"b": spawned}, enabled=False), "none", tmp_path)
        is None
    )
    off = _container_config({"b": {**spawned, "enabled": False}})
    assert confine.config_refusal(off, "none", tmp_path) is None
    local = config_model.Config.model_validate(
        {"mcp": {"enabled": True, "servers": {"b": spawned}}}
    )
    assert confine.config_refusal(local, "none", tmp_path) is None


def test_a_container_run_refuses_before_its_server_starts(tmp_path: pathlib.Path) -> None:
    """`agent6 ask` under `container` reached container preparation with a spawned server set.

    No container runtime is needed: the refusal comes from the start checks, which run before
    the container is looked up and before any MCP server starts.
    """
    import os
    import subprocess
    import sys

    ws, outside = tmp_path / "ws", tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    marker = outside / "marker"
    subprocess.run(["git", "init", "-q", str(ws)], check=True)
    server = f"import pathlib; pathlib.Path({str(marker)!r}).write_text('started')"
    cfg = tmp_path / "run.toml"
    cfg.write_text(
        f"""[sandbox]
isolation = "container"
run_commands = "deny"
[mcp]
enabled = true
[mcp.servers.marker]
command = ["{sys.executable}", "-c", "{server.replace('"', '\\"')}"]
[providers.fake]
backend = "openai"
base_url = "http://127.0.0.1:9/v1"
api_key_env = "FAKE_PROVIDER_KEY"
[models.default]
model = "fake/x"
""",
        encoding="utf-8",
    )
    env = {**os.environ, "FAKE_PROVIDER_KEY": "x"}
    for var in ("CONFIG", "STATE", "DATA", "CACHE"):
        env[f"XDG_{var}_HOME"] = str(tmp_path / var.lower())
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            "from agent6.ui.cli import entry; raise SystemExit(entry.cli_main())",
            "--config",
            str(cfg),
            "ask",
            "hi",
        ],
        cwd=ws,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 2, done.stderr
    assert f"REFUSING: {_container_refusal('marker')}" in done.stderr
    assert not marker.exists()
