# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`sandbox.network = "listed"` without a jail: a command's policy, the door and its record."""

from __future__ import annotations

import dataclasses
import pathlib

import pytest

from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.sandbox import proxy
from agent6.tools import host_gate, results
from agent6.tools import policy as tools_policy


def _cfg(network: str, **sandbox: object) -> config_model.Config:
    return config_model.Config.model_validate({"sandbox": {"network": network, **sandbox}})


def test_a_listed_command_gets_the_proxy_variables_and_the_ca_store_only(
    tmp_path: pathlib.Path,
) -> None:
    listed = tools_policy.jail_policy(tmp_path, _cfg("listed"), "full", ("true",))
    session = tools_policy.jail_policy(tmp_path, _cfg("session"), "full", ("true",))
    env = dict(listed.env)
    assert {k: env[k] for k in tools_policy.LISTED_ENV} == {
        "HTTPS_PROXY": "http://127.0.0.1:3128",
        "HTTP_PROXY": "http://127.0.0.1:3128",
        "https_proxy": "http://127.0.0.1:3128",
        "http_proxy": "http://127.0.0.1:3128",
        "NO_PROXY": "127.0.0.1,localhost,::1",
        "no_proxy": "127.0.0.1,localhost,::1",
        "NODE_USE_ENV_PROXY": "1",
    }
    assert not set(tools_policy.LISTED_ENV) & set(dict(session.env))
    added = set(listed.extra_ro_paths) - set(session.extra_ro_paths)
    assert added == set(tools_policy.ca_store_reads())
    assert pathlib.Path("/etc/resolv.conf") not in added


def test_the_proxy_variables_replace_the_operators_own(tmp_path: pathlib.Path) -> None:
    """A passed-through HTTPS_PROXY would send a command around the door."""
    policy = tools_policy.jail_policy(
        tmp_path,
        _cfg("listed"),
        "full",
        ("true",),
        env_base={"HTTPS_PROXY": "http://elsewhere:8080", "NODE_USE_ENV_PROXY": "0"},
    )
    env = dict(policy.env)
    assert (env["HTTPS_PROXY"], env["NODE_USE_ENV_PROXY"]) == ("http://127.0.0.1:3128", "1")


@pytest.mark.parametrize(
    ("server_network", "expected"), [("session", "listed"), ("auto", "none"), ("none", "none")]
)
def test_an_mcp_server_on_the_runs_network_finds_the_door(
    tmp_path: pathlib.Path, server_network: str, expected: str
) -> None:
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"network": "listed"},
            "mcp": {
                "enabled": True,
                "servers": {"s": {"command": ["true"], "sandbox": {"network": server_network}}},
            },
        }
    )
    server = session_setup.mcp_server_policy(cfg, tmp_path, "full", cfg.mcp.servers["s"])
    assert server is not None and server.network == expected


def test_the_door_passes_the_list_fetch_reads() -> None:
    door = host_gate.door(
        _cfg("listed", hosts=[".example.com", "pypi.org"]).sandbox, host_gate.Noted(), None
    )
    assert [door.allowed(h) for h in ("example.com", "a.example.com", "pypi.org")] == [True] * 3
    assert [door.allowed(h) for h in ("notexample.com", "files.pythonhosted.org")] == [False] * 2


def test_noted_says_each_refusal_once_and_forgets_on_take() -> None:
    noted = host_gate.Noted()
    unlisted = proxy.Refusal("files.pythonhosted.org", 443, "x is not in sandbox.hosts", True)
    port = proxy.Refusal("a.test", 8443, "port 8443 is not served; only 443")
    noted.refused(unlisted)
    noted.refused(unlisted)
    noted.refused(port)
    noted.failed(ValueError("boom"))
    assert noted.take() == host_gate.Taken(
        seen=(unlisted, port, "the proxy dropped a connection on an error: ValueError('boom')")
    )
    assert noted.take() == host_gate.Taken()


def test_a_command_result_carries_its_refusals_on_the_wire() -> None:
    line = "refused files.pythonhosted.org:443: not in sandbox.hosts."
    res = results.ExecResult(
        returncode=1, stdout="", stderr="", duration_s=0.1, exec_failed=False, network=(line,)
    )
    assert res.to_wire()["network"] == [line]
    assert results.MetricResult.from_exec(res, None).to_wire()["network"] == [line]
    assert "network" not in dataclasses.replace(res, network=()).to_wire()


def test_noted_counts_what_it_does_not_keep() -> None:
    noted = host_gate.Noted()
    for i in range(host_gate.NOTED_LINES + 3):
        noted.refused(proxy.Refusal(f"h{i}.test", 443, "", unlisted=True))
    taken = noted.take()
    assert (len(taken.seen), taken.more) == (host_gate.NOTED_LINES, 3)
    assert (
        host_gate.lines(taken, dict.fromkeys(taken.unlisted_hosts(), host_gate.Verdict(False)))[-1]
        == "and 3 more refused connections"
    )
