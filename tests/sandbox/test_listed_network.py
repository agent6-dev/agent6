# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`sandbox.network = "listed"` in the real jail: what a command finds and what it cannot reach.

Each probe prints what it saw, so a pass cannot come from a probe that never ran.
"""

from __future__ import annotations

import dataclasses
import http.server
import os
import pathlib
import shutil
import socket
import ssl
import subprocess
import threading
import time
from typing import Any, override

import pytest

from agent6 import directive
from agent6.app import role_providers
from agent6.app.machine import agent
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.harness import loop, loop_snapshot
from agent6.machine import contracts
from agent6.sandbox import jail, proxy
from agent6.sessions import ipc, process
from agent6.tools import dispatch, host_gate, operator_prompts, results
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
    net = session_setup.open_session_network(_CFG, "full", host_gate.Noted(), None)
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
    net = session_setup.open_session_network(_CFG, "full", host_gate.Noted(), None)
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
    net = session_setup.open_session_network(_CFG, "full", noted, None)
    try:
        printed = _jailed(tmp_path, net, _UNLISTED)
    finally:
        net.close()
    assert "Tunnel connection failed: 403 agent6: unlisted.test is not in sandbox.hosts" in printed
    assert noted.take().seen == (
        proxy.Refusal("unlisted.test", 443, "unlisted.test is not in sandbox.hosts", unlisted=True),
    )


class _Operator:
    """Answers every approval the same way and keeps what it was asked."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.asked: list[str] = []

    def __call__(
        self, request: operator_prompts.ApprovalRequest, /
    ) -> operator_prompts.ApprovalAnswer:
        self.asked.append(request.prompt)
        return operator_prompts.ApprovalAnswer(self.answer, "frontend")


def _dispatcher(
    root: pathlib.Path, checkin_s: float = 30.0, operator: _Operator | None = None
) -> dispatch.ToolDispatcher:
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
    prompts = operator_prompts.OperatorPrompts(
        approver=operator or _Operator("no"), session_dir=session_dir
    )
    return dispatch.ToolDispatcher(
        root=root,
        config=cfg,
        isolation="full",
        session_dir=session_dir,
        prompts=prompts,
        command_access=session_runtime.prepare_local_execution(
            cfg, root, "full", session_dir=session_dir
        ),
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
    line = "refused unlisted.test:443: not in sandbox.hosts; not approved."
    assert (direct.stdout.strip(), direct.network) == ("200", ()), direct.stderr[-300:]
    assert refused.network == (line,)
    assert refused.to_wire()["network"] == [line]
    assert after.network == ()


def test_a_handed_back_command_names_what_was_refused_so_far(tmp_path: pathlib.Path) -> None:
    d = _dispatcher(tmp_path, checkin_s=3.0)
    try:
        got = _python(d, _UNLISTED + "import time; time.sleep(60)")
    finally:
        d.close()
    assert got.background_id, got
    assert got.network == ("refused unlisted.test:443: not in sandbox.hosts; not approved.",)


def test_the_metric_names_what_the_gate_and_the_metric_reached(tmp_path: pathlib.Path) -> None:
    """The gate takes nothing and asks nothing: its refusal waits for the next command result."""
    operator = _Operator("no")
    d = _dispatcher(tmp_path, operator=operator)
    d.metric = directive.MetricSpec("maximize", None, ("/usr/bin/python3", "-c", _UNLISTED))
    try:
        gate = d.dispatch("run_verify_command", {})
        assert operator.asked == []
        metric = d.dispatch("run_metric_command", {})
    finally:
        d.close()
    assert "network" not in gate.to_wire()
    line = ["refused unlisted.test:443: not in sandbox.hosts; not approved."]
    assert metric.to_wire()["network"] == line
    assert operator.asked == ["Allow host: unlisted.test, wanted inside this run's sandbox"]


class _Hello(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Length", "5")
        self.end_headers()
        self.wfile.write(b"hello")

    @override
    def log_message(self, format: str, *args: object) -> None:
        pass


_ALLOWED = """
import ssl, urllib.request
context = ssl.create_default_context(cafile="cert.pem")
try:
    print(urllib.request.urlopen("https://allowed.test/", context=context, timeout=10).read())
except OSError as e:
    print(e)
"""


def test_an_allowed_host_is_reached_when_the_command_runs_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first run is refused and asked; after "allow host" the rerun reaches a TLS server."""
    if shutil.which("openssl") is None:
        pytest.skip("the openssl program is not installed")
    subprocess.run(
        [
            *("openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1"),
            *("-keyout", "key.pem", "-out", "cert.pem", "-subj", "/CN=allowed.test"),
            *("-addext", "subjectAltName=DNS:allowed.test"),
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        timeout=60,
    )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Hello)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(tmp_path / "cert.pem", tmp_path / "key.pem")
    server.socket = tls.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    far = server.server_address[1]
    looked_up: list[str] = []
    real_door = host_gate.door

    def door(*args: Any) -> proxy.Policy:
        def resolve(host: str, _port: int) -> list[str]:
            looked_up.append(host)
            return ["93.184.216.34"]

        def dial(_address: tuple[str, int], timeout: float) -> socket.socket:
            return socket.create_connection(("127.0.0.1", far), timeout)

        return dataclasses.replace(real_door(*args), resolve=resolve, dial=dial)

    monkeypatch.setattr(host_gate, "door", door)
    operator = _Operator("session")
    d = _dispatcher(tmp_path, operator=operator)
    try:
        first = _python(d, _ALLOWED)
        again = _python(d, _ALLOWED)
    finally:
        d.close()
        server.shutdown()
    assert "403 agent6: allowed.test is not in sandbox.hosts" in first.stdout, first
    assert first.network == (
        "refused allowed.test:443: not in sandbox.hosts; allowed now for this session,"
        " run the command again.",
    )
    assert operator.asked == ["Allow host: allowed.test, wanted inside this run's sandbox"]
    assert (again.stdout.strip(), again.network) == ("b'hello'", ()), again
    assert looked_up == ["allowed.test"], "the first run looked a name up"


def _no_provider(*_args: object, **_kwargs: object) -> object:
    """Stand in for a provider the state's loop never calls."""
    return object()


def _answer_when_asked(state: pathlib.Path) -> None:
    """Answer "allow host" once the state's gate asks, as a front-end does."""
    deadline = time.monotonic() + 60
    log = state / "logs.jsonl"
    while time.monotonic() < deadline:
        if log.exists() and '"approval.prompt"' in log.read_text(encoding="utf-8"):
            break
        time.sleep(0.1)
    # Past the deadline the answer still lands, so the gate never waits for good.
    ipc.write_answer(state, "approval-1", "session")


def test_a_machine_states_door_reads_the_answers_its_gate_records(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An agent state's door reads the state's dir, where its gate records "allow host"."""
    config_home = tmp_path / "config"
    (config_home / "agent6").mkdir(parents=True)
    (config_home / "agent6" / "config.toml").write_text(
        '[providers.anthropic]\nbackend = "anthropic"\n[models.default]\nmodel = "anthropic/x"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))
    monkeypatch.setattr(role_providers, "build_role_provider", _no_provider)
    monkeypatch.setattr(role_providers, "side_actor_provider", _no_provider)
    doors: list[proxy.Policy] = []
    real_door = host_gate.door

    def _door(*args: Any) -> proxy.Policy:
        doors.append(real_door(*args))
        return doors[-1]

    monkeypatch.setattr(host_gate, "door", _door)
    instance = tmp_path / "instance"
    state = instance / "state"
    state.mkdir(parents=True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    seen: dict[str, object] = {}

    class _State:
        """Stands in for the state's loop: one command, its ask answered by a front-end."""

        def __init__(self, **kw: Any) -> None:
            self.dispatcher: dispatch.ToolDispatcher = kw["dispatcher"]

        def run(
            self, _prompt: str, *, operator_task: str | None = None
        ) -> loop_snapshot.SessionResult:
            (door,) = doors
            # The front-end's claim lives in the instance dir: an allow there opens nothing.
            ipc.set_session_allow(instance, "host.unlisted.test")
            seen["before"] = door.allowed("unlisted.test")
            process.register_frontend(instance, os.getpid())
            answering = threading.Thread(target=_answer_when_asked, args=(state,))
            answering.start()
            got = self.dispatcher.dispatch(
                "run_command", {"argv": ["/usr/bin/python3", "-c", _UNLISTED]}
            )
            answering.join()
            assert isinstance(got, results.ExecResult)
            seen["network"] = got.network
            seen["after"] = door.allowed("unlisted.test")
            return loop_snapshot.SessionResult(
                reason="finish_session", completed=True, summary="done", turns=1, tool_calls=1
            )

    monkeypatch.setattr(loop, "Harness", _State)
    req = agent.MachineAgentRequest(
        cwd=workspace,
        root=workspace,
        overlay={
            "sandbox": {"network": "listed", "run_commands": "allow"},
            "harness": {"command_checkin_s": 0},
        },
        isolation="full",
        transcript_dir=instance / "transcripts",
        events_log=state / "logs.jsonl",
        request=contracts.AgentRequest(prompt="go", timeout_s=60.0, mode="run"),
    )
    assert agent.run_one(req).reason == "finish_session"
    allowed = "allowed now for this session, run the command again"
    assert seen == {
        "before": False,
        "network": (f"refused unlisted.test:443: not in sandbox.hosts; {allowed}.",),
        "after": True,
    }
    assert ipc.standing_answer(state, "host.unlisted.test") == "session"
