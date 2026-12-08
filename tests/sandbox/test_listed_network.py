# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`sandbox.network = "listed"` in the real jail: what a command finds and what it cannot reach.

Each probe prints what it saw, so a pass cannot come from a probe that never ran.
"""

from __future__ import annotations

import pathlib
import subprocess
import time

import pytest

from agent6 import directive
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.sandbox import jail
from agent6.tools import dispatch, host_gate, results
from agent6.tools import policy as tools_policy

pytestmark = pytest.mark.needs_namespaces

_CFG = config_model.Config.model_validate(
    {"sandbox": {"network": "listed", "hosts": ["listed.test"]}}
)


def _jailed(cwd: pathlib.Path, net: jail.SessionNetwork, script: str) -> str:
    """Run a Python script as a `listed` command joined to `net`; return what it printed."""
    policy = tools_policy.jail_policy(cwd, _CFG, "full", ("/usr/bin/python3", "-c", script))
    assert policy.network == "listed"
    proc = jail.spawn_in_jail(
        policy,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        session_net=net,
    ).popen
    out, err = proc.communicate(timeout=90)
    return (out.decode() + err.decode()).strip()


_FINDS = """
import os, urllib.request
print("node", os.environ.get("NODE_USE_ENV_PROXY"))
print("https", urllib.request.getproxies().get("https"))
print("direct", [bool(urllib.request.proxy_bypass(h)) for h in ("127.0.0.1", "localhost")])
print("ca", os.path.isdir("/etc/ssl"), "resolver", os.path.exists("/etc/resolv.conf"))
"""


def test_a_listed_command_finds_the_proxy_and_the_ca_store_and_no_resolver(
    tmp_path: pathlib.Path,
) -> None:
    """Node needs NODE_USE_ENV_PROXY; NO_PROXY keeps a sibling's dev server direct."""
    net = session_setup.open_session_network(_CFG, "full", host_gate.Noted())
    try:
        printed = _jailed(tmp_path, net, _FINDS)
    finally:
        net.close()
    assert printed.splitlines() == [
        "node 1",
        "https http://127.0.0.1:3128",
        "direct [True, True]",
        f"ca {pathlib.Path('/etc/ssl').is_dir()} resolver False",
    ]


_DIRECT = """
import socket
for address, port in (("1.1.1.1", 443), ("169.254.169.254", 80)):
    try:
        socket.create_connection((address, port), timeout=3)
        print(address, "REACHED")
    except OSError as e:
        print(address, "FAILED", type(e).__name__)
try:
    socket.getaddrinfo("example.com", 443)
    print("lookup RESOLVED")
except OSError as e:
    print("lookup FAILED", type(e).__name__)
"""


def test_a_listed_command_reaches_no_address_directly_and_looks_up_no_name(
    tmp_path: pathlib.Path,
) -> None:
    net = session_setup.open_session_network(_CFG, "full", host_gate.Noted())
    try:
        printed = _jailed(tmp_path, net, _DIRECT)
    finally:
        net.close()
    lines = printed.splitlines()
    assert [line.rsplit(" ", 1)[0] for line in lines] == [
        "1.1.1.1 FAILED",
        "169.254.169.254 FAILED",
        "lookup FAILED",
    ], printed


_UNLISTED = """
import urllib.request
try:
    urllib.request.urlopen("https://unlisted.test/", timeout=10)
except OSError as e:
    print(e)
"""


def test_an_unlisted_host_is_refused_through_the_proxy_variables(tmp_path: pathlib.Path) -> None:
    """The run's own wiring: the variables lead to the door, and the refusal is noted."""
    noted = host_gate.Noted()
    net = session_setup.open_session_network(_CFG, "full", noted)
    try:
        printed = _jailed(tmp_path, net, _UNLISTED)
    finally:
        net.close()
    assert "Tunnel connection failed: 403 agent6: unlisted.test is not in sandbox.hosts" in printed
    assert noted.take() == ("refused unlisted.test:443: not in sandbox.hosts.",)


def _dispatcher(root: pathlib.Path, checkin_s: float = 30.0) -> dispatch.ToolDispatcher:
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"network": "listed", "hosts": ["listed.test"], "run_commands": "allow"},
            "harness": {
                "command_checkin_s": checkin_s,
                "verify": {"command": ["/usr/bin/python3", "-c", _UNLISTED]},
            },
        }
    )
    session_dir = root / "session"
    session_dir.mkdir()
    return dispatch.ToolDispatcher(
        root=root,
        config=cfg,
        isolation="full",
        session_dir=session_dir,
        command_access=session_runtime.prepare_local_execution(cfg, root, "full"),
    )


def _python(d: dispatch.ToolDispatcher, code: str, **args: object) -> results.ExecResult:
    got = d.dispatch("run_command", {"argv": ["/usr/bin/python3", "-c", code], **args})
    assert isinstance(got, results.ExecResult)
    return got


_LOOPBACK_PORT = 27931


def test_a_command_result_names_the_host_the_proxy_refused(tmp_path: pathlib.Path) -> None:
    """The refusal reaches the result once; a sibling's dev server stays direct."""
    d = _dispatcher(tmp_path)
    try:
        _python(
            d,
            "import http.server as h;"
            f"h.HTTPServer(('127.0.0.1',{_LOOPBACK_PORT}),h.SimpleHTTPRequestHandler).serve_forever()",
            background=True,
        )
        time.sleep(2.0)
        direct = _python(
            d,
            "import urllib.request as u;"
            f"print(u.urlopen('http://127.0.0.1:{_LOOPBACK_PORT}/',timeout=5).status)",
        )
        refused = _python(d, _UNLISTED)
        after = _python(d, "pass")
    finally:
        d.close()
    assert (direct.stdout.strip(), direct.network) == ("200", ()), direct.stderr[-300:]
    assert refused.network == ("refused unlisted.test:443: not in sandbox.hosts.",)
    assert refused.to_wire()["network"] == ["refused unlisted.test:443: not in sandbox.hosts."]
    assert after.network == ()


def test_a_handed_back_command_names_what_was_refused_so_far(tmp_path: pathlib.Path) -> None:
    d = _dispatcher(tmp_path, checkin_s=3.0)
    try:
        got = _python(d, _UNLISTED + "import time; time.sleep(60)")
    finally:
        d.close()
    assert got.background_id, got
    assert got.network == ("refused unlisted.test:443: not in sandbox.hosts.",)


def test_the_gate_and_the_metric_name_what_the_proxy_refused(tmp_path: pathlib.Path) -> None:
    d = _dispatcher(tmp_path)
    d.metric = directive.MetricSpec("maximize", None, ("/usr/bin/python3", "-c", _UNLISTED))
    try:
        gate = d.dispatch("run_verify_command", {})
        metric = d.dispatch("run_metric_command", {})
    finally:
        d.close()
    line = ["refused unlisted.test:443: not in sandbox.hosts."]
    assert (gate.to_wire()["network"], metric.to_wire()["network"]) == (line, line)
