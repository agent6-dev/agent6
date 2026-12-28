# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The run's session network: what it must let through, and what it must not.

A jailed child joins the machine's network (`host`), the run's own (`private`)
or one of its own (`none`). The point of `private` is that a dev server one
tool starts answers the next tool AND the MCP server driving it, with no route
off the box. Every test here runs real children and prints what they managed,
so a pass cannot be vacuous.
"""

from __future__ import annotations

import pathlib
import subprocess
import tempfile
import time

import pytest

from agent6 import kinds
from agent6.app.session import runtime as session_runtime
from agent6.config import model as config_model
from agent6.sandbox import jail, jail_launcher, jail_network
from agent6.tools import dispatch, results
from agent6.tools import policy as tools_policy
from tests import harness_env

pytestmark = pytest.mark.needs_namespaces

# Below the kernel's ephemeral range (32768 and up by default): a probe whose
# kernel-chosen source port equals its destination completes a TCP simultaneous
# open with itself and reads as a reach with no listener at all.
_PORT = 27901


def _reach_line(ok: str) -> str:
    """The probe line that prints ok only for a peer other than the socket itself.

    A client whose source port equals its destination completes a TCP simultaneous open with
    itself, which a bare connect() cannot tell from a listener; a self-connect prints
    `REFUSED self-connect`.
    """
    return f"print({ok!r} if s.getsockname() != s.getpeername() else 'REFUSED self-connect')\n"


def _connect_probe(port: int, ok: str) -> str:
    """A probe script: connect to 127.0.0.1:port; print ok for a real peer, else the refusal."""
    return (
        "import socket\n"
        "try:\n"
        f"    s = socket.create_connection(('127.0.0.1',{port}),timeout=4)\n"
        + "    "
        + _reach_line(ok)
        + "except OSError as e:\n"
        "    print('REFUSED',type(e).__name__)\n"
    )


def test_a_self_connect_reads_as_refused() -> None:
    """A client bound to its own destination port self-connects; the probe calls it no reach."""
    port = _PORT + 9
    forced = (
        "import socket\n"
        "s = socket.socket()\n"
        "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        f"s.bind(('127.0.0.1',{port}))\n"
        f"s.connect(('127.0.0.1',{port}))\n" + _reach_line("REACHED")
    )
    run = subprocess.run(
        ["/usr/bin/python3", "-c", forced], capture_output=True, text=True, timeout=30, check=False
    )
    assert "REACHED" not in run.stdout and "REFUSED self-connect" in run.stdout, (
        run.stdout + run.stderr
    )


def _net_of(
    cwd: pathlib.Path, network: kinds.NetworkMode, session_net: jail_network.SessionNetwork | None
) -> str:
    """The network namespace a child with this policy lands in."""
    argv = ("/usr/bin/python3", "-c", "import os;print(os.readlink('/proc/self/ns/net'))")
    policy = tools_policy.jail_policy(cwd, config_model.Config(), "full", argv, network=network)
    proc = jail.spawn_in_jail(
        policy,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        session_net=session_net,
    ).popen
    out, _ = proc.communicate(timeout=30)
    return out.decode().strip()


def test_private_children_share_one_network_and_none_children_do_not(
    tmp_path: pathlib.Path,
) -> None:
    """`private` is one namespace for every child that asks; `none` is a fresh one each time."""
    net = jail_network.SessionNetwork.open()
    try:
        first = _net_of(tmp_path, "session", net)
        second = _net_of(tmp_path, "session", net)
        alone_a = _net_of(tmp_path, "none", net)
        alone_b = _net_of(tmp_path, "none", net)
        host = pathlib.Path("/proc/self/ns/net").readlink().name
        assert first and first == second, f"private children landed apart: {first} {second}"
        assert host not in first, "the session network IS the host network"
        assert first not in (alone_a, alone_b), "a `none` child joined the shared network"
        # Sequential `none` children can recycle an inode, so this is only
        # meaningful as "not the shared one" -- which is what matters.
    finally:
        net.close()


def test_a_private_child_reaches_a_sibling_and_never_the_internet(tmp_path: pathlib.Path) -> None:
    """The dev-server case in the jail: one child listens, one connects, neither leaves the box."""
    net = jail_network.SessionNetwork.open()
    listener = None
    try:
        script = (
            "import socket,time;s=socket.socket();"
            "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1);"
            f"s.bind(('127.0.0.1',{_PORT}));s.listen(1);print('UP',flush=True);time.sleep(60)"
        )
        argv = ("/usr/bin/python3", "-u", "-c", script)
        listener = jail.spawn_in_jail(
            tools_policy.jail_policy(
                tmp_path, config_model.Config(), "full", argv, network="session"
            ),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            session_net=net,
        ).popen
        assert listener.stdout is not None
        assert b"UP" in listener.stdout.readline()

        probe = (
            "import socket\n"
            "try:\n"
            f"    s = socket.create_connection(('127.0.0.1',{_PORT}),timeout=5)\n"
            "    print('SIBLING OK' if s.getsockname() != s.getpeername() else 'SELF')\n"
            "except OSError as e:\n"
            "    print('SIBLING FAIL',type(e).__name__)\n"
            "try:\n"
            "    socket.create_connection(('1.1.1.1',53),timeout=3);print('EGRESS OK')\n"
            "except OSError as e:\n"
            "    print('NO EGRESS',type(e).__name__)\n"
        )
        argv = ("/usr/bin/python3", "-c", probe)
        client = jail.spawn_in_jail(
            tools_policy.jail_policy(
                tmp_path, config_model.Config(), "full", argv, network="session"
            ),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            session_net=net,
        ).popen
        out, err = client.communicate(timeout=30)
        text = out.decode() + err.decode()
        assert "SIBLING OK" in text, f"a private child could not reach its sibling: {text}"
        assert "NO EGRESS" in text, f"the session network reached the internet: {text}"
    finally:
        if listener is not None:
            listener.kill()
            listener.wait(timeout=10)
        net.close()


def test_an_isolated_child_cannot_reach_the_private_network(tmp_path: pathlib.Path) -> None:
    """`none` is not a weaker `private`.

    A server left on the default does not see the dev server the tools are sharing.
    """
    net = jail_network.SessionNetwork.open()
    listener = None
    try:
        script = (
            "import socket,time;s=socket.socket();"
            "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1);"
            f"s.bind(('127.0.0.1',{_PORT + 1}));s.listen(1);print('UP',flush=True);time.sleep(60)"
        )
        argv = ("/usr/bin/python3", "-u", "-c", script)
        listener = jail.spawn_in_jail(
            tools_policy.jail_policy(
                tmp_path, config_model.Config(), "full", argv, network="session"
            ),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            session_net=net,
        ).popen
        assert listener.stdout is not None
        assert b"UP" in listener.stdout.readline()

        probe = _connect_probe(_PORT + 1, "REACHED")
        argv = ("/usr/bin/python3", "-c", probe)
        outsider = jail.spawn_in_jail(
            tools_policy.jail_policy(tmp_path, config_model.Config(), "full", argv, network="none"),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            session_net=net,
        ).popen
        out, _ = outsider.communicate(timeout=30)
        assert b"REACHED" not in out, f"an isolated child reached the session network: {out!r}"
        assert b"REFUSED" in out, out
    finally:
        if listener is not None:
            listener.kill()
            listener.wait(timeout=10)
        net.close()


def test_a_private_child_cannot_re_enter_a_network_after_the_run_drops_it(
    tmp_path: pathlib.Path,
) -> None:
    """The descriptors are the run's, not the child's.

    Nothing is inherited, and seccomp blocks setns anyway, so a child cannot rejoin or reach
    sideways.
    """
    net = jail_network.SessionNetwork.open()
    try:
        probe = (
            "import os\n"
            "fds=[fd for fd in range(3,64) if os.path.exists(f'/proc/self/fd/{fd}')]\n"
            "print('FDS',[os.readlink(f'/proc/self/fd/{fd}') for fd in fds])\n"
            "import ctypes\n"
            "libc=ctypes.CDLL('libc.so.6',use_errno=True)\n"
            "fd=os.open('/proc/self/ns/net',os.O_RDONLY)\n"
            "print('SETNS',libc.setns(fd,0),ctypes.get_errno())\n"
        )
        argv = ("/usr/bin/python3", "-c", probe)
        proc = jail.spawn_in_jail(
            tools_policy.jail_policy(
                tmp_path, config_model.Config(), "full", argv, network="session"
            ),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            session_net=net,
        ).popen
        out, err = proc.communicate(timeout=30)
        text = out.decode() + err.decode()
        assert "FDS []" in text, f"the child inherited a descriptor: {text}"
        # setns is on the seccomp deny list, so the call fails rather than
        # returning 0. Measured: -1 with EPERM.
        assert "SETNS -1" in text, f"a jailed child re-entered a namespace: {text}"
    finally:
        net.close()


def test_the_network_is_the_runs_and_dies_with_it() -> None:
    """Closing the run's descriptors releases the namespace; nothing else holds it open."""
    net = jail_network.SessionNetwork.open()
    userns, netns = net.fds()
    assert pathlib.Path(f"/proc/self/fd/{userns}").exists()
    net.close()
    assert not pathlib.Path(f"/proc/self/fd/{netns}").exists(), "the run still holds its network"
    net.close()  # idempotent: teardown runs on every exit path


def test_a_private_policy_without_a_network_refuses_rather_than_running_alone(
    tmp_path: pathlib.Path,
) -> None:
    """A child that asked for the shared network never silently gets its own.

    That failure would be invisible: the child would look confined and be isolated.
    """
    policy = tools_policy.jail_policy(
        tmp_path, config_model.Config(), "full", ("/usr/bin/true",), network="session"
    )
    with pytest.raises(jail_launcher.JailUnavailableError, match="session"):
        jail.run_in_jail(policy)


def test_a_run_only_builds_a_network_when_something_would_join_it(tmp_path: pathlib.Path) -> None:
    """A run whose commands and servers all take the host network creates no holder."""
    from agent6.app.session import setup as session_setup

    host_only = config_model.Config.model_validate({"sandbox": {"network": "host"}})
    assert not session_setup.wants_session_network(host_only, "full")
    assert not session_setup.wants_session_network(config_model.Config(), "partial"), (
        "partial has none to give"
    )
    assert session_setup.wants_session_network(config_model.Config(), "full"), (
        "the default puts commands on one"
    )

    with_server = config_model.Config.model_validate(
        {
            "sandbox": {"network": "host"},
            "mcp": {
                "enabled": True,
                "servers": {"b": {"command": ["true"], "sandbox": {"network": "session"}}},
            },
        }
    )
    assert session_setup.wants_session_network(with_server, "full"), (
        "a private server needs one too"
    )


def test_the_dev_server_case_end_to_end(tmp_path: pathlib.Path) -> None:
    """A background dev server answers the next command, and the run still has no egress.

    What the feature is for, through the dispatcher a run uses.
    """
    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": "allow"}})
    sess = pathlib.Path(tempfile.mkdtemp(prefix="privnet-", dir=tmp_path))
    d = dispatch.ToolDispatcher(
        root=tmp_path,
        config=cfg,
        isolation="full",
        session_dir=sess,
        command_access=session_runtime.prepare_local_execution(cfg, tmp_path, "full"),
    )
    try:
        serve = (
            "import http.server,socketserver;"
            f"socketserver.TCPServer(('127.0.0.1',{_PORT + 2}),"
            "http.server.SimpleHTTPRequestHandler).serve_forever()"
        )
        d.dispatch("run_command", {"argv": ["/usr/bin/python3", "-c", serve], "background": True})
        time.sleep(2.0)
        got = d.dispatch(
            "run_command",
            {
                "argv": [
                    "/usr/bin/python3",
                    "-c",
                    "import urllib.request;print(urllib.request.urlopen("
                    f"'http://127.0.0.1:{_PORT + 2}/', timeout=5).status)",
                ]
            },
        )
        assert isinstance(got, results.ExecResult)
        assert got.returncode == 0 and "200" in got.stdout, (got.returncode, got.stderr[-300:])
        out = d.dispatch(
            "run_command",
            {
                "argv": [
                    "/usr/bin/python3",
                    "-c",
                    "import socket;socket.create_connection(('1.1.1.1',53),timeout=3)",
                ]
            },
        )
        assert isinstance(out, results.ExecResult)
        assert out.returncode != 0, "the run's session network reached the internet"
    finally:
        d.close()


def test_a_launcher_that_never_reports_ready_is_refused_not_waited_on(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A launcher too old to know `--hold-netns` is refused within a bound, naming the likely cause.

    It reads a policy from stdin instead, so the handshake would block the run at startup
    with nothing to explain it. Reading its stderr to EOF hangs the same way when it left a
    child on the pipe, so that read is bounded too; this fake keeps one alive to prove it.
    """
    fake = tmp_path / "stale-jail"
    fake.write_text("#!/bin/sh\ncat > /dev/null\n", encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setenv("AGENT6_JAIL_BIN", str(fake))
    monkeypatch.setattr("agent6.sandbox.jail_network.HOLDER_READY_TIMEOUT_S", 1.0)

    started = time.monotonic()
    with pytest.raises(jail_launcher.JailUnavailableError, match="stale AGENT6_JAIL_BIN"):
        jail_network.SessionNetwork.open()
    assert time.monotonic() - started < 20.0, "the run hung on the handshake"


def test_a_launcher_that_exits_at_once_is_named_by_its_code(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A launcher that exited at once with no output read as "said nothing in 10s"."""
    fake = tmp_path / "dead-jail"
    fake.write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setenv("AGENT6_JAIL_BIN", str(fake))
    with pytest.raises(
        jail_launcher.JailUnavailableError, match="exited with code 3 before reporting"
    ):
        jail_network.SessionNetwork.open()


def test_a_private_server_gets_one_even_when_the_commands_are_on_the_host(
    tmp_path: pathlib.Path,
) -> None:
    """`sandbox.network = "host"` with one private server is a session network with one member.

    `private` means the same thing however many children ask for it, so there is no
    cross-key refusal to write.
    """
    from agent6.app.session import setup as session_setup

    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"network": "host"},
            "mcp": {
                "enabled": True,
                "servers": {"b": {"command": ["true"], "sandbox": {"network": "session"}}},
            },
        }
    )
    assert session_setup.wants_session_network(cfg, "full")
    server = session_setup.mcp_server_policy(cfg, tmp_path, "full", cfg.mcp.servers["b"])
    assert server is not None and server.network == "session"
    command = tools_policy.jail_policy(tmp_path, cfg, "full", ("true",))
    assert command.network == "host", "the operator put the commands on the host network"


_BROWSER_SERVER = """
import json, sys, urllib.request
TOOLS = [{"name": "load", "description": "GET a url", "inputSchema":
          {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}]
def reply(i, r):
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": i, "result": r}) + "\\n")
    sys.stdout.flush()
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    m = json.loads(line)
    if m.get("method") == "initialize":
        reply(m["id"], {"protocolVersion": "2024-11-05", "capabilities": {},
                        "serverInfo": {"name": "b", "version": "1"}})
    elif m.get("method") == "tools/list":
        reply(m["id"], {"tools": TOOLS})
    elif m.get("method") == "tools/call":
        url = (m.get("params") or {}).get("arguments", {}).get("url", "")
        try:
            out = f"HTTP {urllib.request.urlopen(url, timeout=4).status}"
        except Exception as exc:
            out = f"FAILED {type(exc).__name__}"
        reply(m["id"], {"content": [{"type": "text", "text": out}]})
    elif "id" in m:
        reply(m["id"], {})
"""


@pytest.mark.parametrize(
    ("server_network", "sees_dev_server", "sees_host"),
    [("session", True, False), ("auto", False, False), ("host", False, True)],
)
def test_an_mcp_server_reaches_the_dev_server_only_on_the_private_network(
    tmp_path: pathlib.Path, server_network: str, sees_dev_server: bool, sees_host: bool
) -> None:
    """A server sees exactly one of two real listeners, and `auto` sees neither.

    One listener inside the run's network (a backgrounded dev server), one on the machine's
    (this test process): the proof that the two networks are distinct in both directions,
    without the internet.
    """
    import http.server
    import socketserver
    import threading

    from agent6.app.session import setup as session_setup
    from agent6.tools import mcp_client

    script = tmp_path / "browser_server.py"
    script.write_text(_BROWSER_SERVER, encoding="utf-8")
    port = _PORT + 3
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"run_commands": "allow"},
            "mcp": {
                "enabled": True,
                "servers": {
                    "browser": {
                        "command": ["/usr/bin/python3", str(script)],
                        "approve": "allow",
                        "sandbox": {"network": server_network},
                    }
                },
            },
        }
    )
    # A listener on the MACHINE's network, which only a `host` server can see.
    httpd = socketserver.TCPServer(("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler)
    host_port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    net = (
        jail_network.SessionNetwork.open()
        if session_setup.wants_session_network(cfg, "full")
        else None
    )
    srv = cfg.mcp.servers["browser"]
    mgr = mcp_client.MCPManager.start(
        [
            mcp_client.MCPServerSpec(
                name="browser",
                command=srv.command,
                approve=srv.approve,
                startup_timeout_s=15.0,
                call_timeout_s=20.0,
                policy=session_setup.mcp_server_policy(cfg, tmp_path, "full", srv),
            )
        ],
        session_net=net,
    )
    sess = pathlib.Path(tempfile.mkdtemp(prefix="browser-", dir=tmp_path))
    d = dispatch.ToolDispatcher(
        root=tmp_path,
        config=cfg,
        isolation="full",
        session_dir=sess,
        command_access=session_runtime.prepare_local_execution(
            cfg, tmp_path, "full", session_net=net
        ),
        mcp_manager=mgr,
    )
    try:
        assert not mgr.failures, [f.error for f in mgr.failures]
        serve = (
            "import http.server,socketserver;"
            f"socketserver.TCPServer(('127.0.0.1',{port}),"
            "http.server.SimpleHTTPRequestHandler).serve_forever()"
        )
        d.dispatch("run_command", {"argv": ["/usr/bin/python3", "-c", serve], "background": True})
        time.sleep(2.0)
        dev = str(
            d.dispatch(
                "mcp__browser__load",
                {"url": f"http://127.0.0.1:{port}/"},
                mcp=harness_env.mcp_offer(d),
            ).to_wire()
        )
        host = str(
            d.dispatch(
                "mcp__browser__load",
                {"url": f"http://127.0.0.1:{host_port}/"},
                mcp=harness_env.mcp_offer(d),
            ).to_wire()
        )
        assert ("HTTP 200" in dev) is sees_dev_server, f"{server_network}: dev server -> {dev}"
        assert ("HTTP 200" in host) is sees_host, f"{server_network}: host listener -> {host}"
    finally:
        d.close()
        mgr.close()
        if net is not None:
            net.close()
        httpd.shutdown()
        httpd.server_close()


def test_members_of_the_private_network_cannot_see_or_signal_each_other(
    tmp_path: pathlib.Path,
) -> None:
    """Members of a shared network still cannot name or signal a sibling.

    Sharing a network means sharing a user namespace (entering one needs capabilities in its
    owner); each member still unshares its own PID namespace.
    """
    net = jail_network.SessionNetwork.open()
    victim = None
    try:
        argv = ("/usr/bin/python3", "-u", "-c", "import time;print('UP',flush=True);time.sleep(60)")
        victim = jail.spawn_in_jail(
            tools_policy.jail_policy(
                tmp_path, config_model.Config(), "full", argv, network="session"
            ),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            session_net=net,
        ).popen
        assert victim.stdout is not None
        assert b"UP" in victim.stdout.readline()

        probe = (
            "import os, glob\n"
            "print('PIDS', sorted(p.split('/')[-1] for p in glob.glob('/proc/[0-9]*')))\n"
            "hits = []\n"
            "for pid in range(2, 500):\n"
            "    try:\n"
            "        os.kill(pid, 0)\n"
            "        hits.append(pid)\n"
            "    except OSError:\n"
            "        pass\n"
            "print('SIGNALABLE', hits)\n"
        )
        argv = ("/usr/bin/python3", "-c", probe)
        attacker = jail.spawn_in_jail(
            tools_policy.jail_policy(
                tmp_path, config_model.Config(), "full", argv, network="session"
            ),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            session_net=net,
        ).popen
        out, _ = attacker.communicate(timeout=30)
        text = out.decode()
        # PID 1 is its own launcher-init, 2 is itself: nobody else exists here.
        assert "PIDS ['1', '2']" in text, f"a sibling was visible: {text}"
        assert "SIGNALABLE [2]" in text, f"a sibling was signalable: {text}"
    finally:
        if victim is not None:
            victim.kill()
            victim.wait(timeout=10)
        net.close()


def test_two_runs_can_each_hold_the_same_port(tmp_path: pathlib.Path) -> None:
    """Two runs each start a dev server on the conventional port without colliding.

    A property of per-run networks people lean on; neither collides with the other or with
    the host.
    """
    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": "allow"}})
    port = _PORT + 4
    serve = (
        "import http.server,socketserver;"
        f"socketserver.TCPServer(('127.0.0.1',{port}),"
        "http.server.SimpleHTTPRequestHandler).serve_forever()"
    )
    check = (
        "import urllib.request;print(urllib.request.urlopen("
        f"'http://127.0.0.1:{port}/', timeout=4).status)"
    )
    runs = [
        dispatch.ToolDispatcher(
            root=tmp_path,
            config=cfg,
            isolation="full",
            session_dir=pathlib.Path(tempfile.mkdtemp(prefix=f"run{i}-", dir=tmp_path)),
            command_access=session_runtime.prepare_local_execution(cfg, tmp_path, "full"),
        )
        for i in (1, 2)
    ]
    try:
        for run in runs:
            run.dispatch(
                "run_command", {"argv": ["/usr/bin/python3", "-c", serve], "background": True}
            )
        time.sleep(2.5)
        for i, run in enumerate(runs, 1):
            got = run.dispatch("run_command", {"argv": ["/usr/bin/python3", "-c", check]})
            assert isinstance(got, results.ExecResult)
            assert got.returncode == 0 and "200" in got.stdout, (
                f"run {i} could not reach its own dev server: {got.stderr[-200:]}"
            )
    finally:
        for run in runs:
            run.close()


def test_a_member_cannot_retune_the_network_everyone_shares(tmp_path: pathlib.Path) -> None:
    """The jail's read-only /proc refuses a sysctl write.

    Sharing a network namespace shares its sysctls, so tampering would hurt every sibling.
    """
    net = jail_network.SessionNetwork.open()
    try:
        probe = (
            "import pathlib\n"
            "p = pathlib.Path('/proc/sys/net/ipv4/ip_local_port_range')\n"
            "print('READ', p.read_text().strip())\n"
            "try:\n"
            "    p.write_text('20000 20001\\n')\n"
            "    print('RETUNED')\n"
            "except OSError as exc:\n"
            "    print('REFUSED', type(exc).__name__)\n"
        )
        argv = ("/usr/bin/python3", "-c", probe)
        proc = jail.spawn_in_jail(
            tools_policy.jail_policy(
                tmp_path, config_model.Config(), "full", argv, network="session"
            ),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            session_net=net,
        ).popen
        out, _ = proc.communicate(timeout=30)
        text = out.decode()
        assert "READ" in text, f"the probe never ran: {text}"
        assert "RETUNED" not in text, f"a member retuned the shared network: {text}"
        assert "REFUSED" in text, text
    finally:
        net.close()


def test_joining_a_network_costs_no_other_layer(tmp_path: pathlib.Path) -> None:
    """A joined child is as confined as an unjoined one.

    Entering someone else's user namespace instead of making its own is the one thing that
    could quietly weaken the rest; the private dirs are still masked, the host is still
    read-only, and it is still PID 2 in a namespace of its own.
    """
    from agent6 import paths

    net = jail_network.SessionNetwork.open()
    try:
        probe = (
            "import os, pathlib\n"
            f"p = pathlib.Path({str(paths.private_dirs()[0])!r})\n"
            "print('SECRETS', 'VISIBLE' if p.exists() and any(p.iterdir()) else 'MASKED')\n"
            "try:\n"
            "    pathlib.Path('/etc/agent6-escape-probe').write_text('x')\n"
            "    print('ETC WRITABLE')\n"
            "except OSError as exc:\n"
            "    print('ETC', type(exc).__name__)\n"
            "print('PID', os.getpid())\n"
        )
        argv = ("/usr/bin/python3", "-c", probe)
        proc = jail.spawn_in_jail(
            tools_policy.jail_policy(
                tmp_path, config_model.Config(), "full", argv, network="session"
            ),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            session_net=net,
        ).popen
        out, err = proc.communicate(timeout=30)
        text = out.decode() + err.decode()
        assert "SECRETS MASKED" in text, f"a joined child saw agent6's private dirs: {text}"
        assert "ETC WRITABLE" not in text, f"a joined child wrote the host: {text}"
        assert "PID 2" in text, f"a joined child kept the host PID namespace: {text}"
        assert not pathlib.Path("/etc/agent6-escape-probe").exists()
    finally:
        net.close()


def test_closing_a_network_releases_every_descriptor(tmp_path: pathlib.Path) -> None:
    """A run's network costs nothing once the run ends.

    The holder is a live process with pipes; `close()` releases the two namespace
    descriptors and the holder's stdout and stderr, which a long-lived web or hub process
    would otherwise accumulate two per run. Measured against the process's own fd table, so
    the assertion is the resource, not the code path.
    """

    def open_fds() -> int:
        return len(list(pathlib.Path("/proc/self/fd").iterdir()))

    baseline = open_fds()
    held = [jail_network.SessionNetwork.open() for _ in range(8)]
    assert open_fds() > baseline, "the probe is not measuring anything"
    for net in held:
        net.close()
    assert open_fds() <= baseline + 1, (
        f"descriptors leaked: {baseline} before, {open_fds()} after 8 open/close"
    )


def test_one_runs_network_cannot_reach_another_runs(tmp_path: pathlib.Path) -> None:
    """Runs are isolated from each other, not just from the machine.

    Two runs on one box (two `--parallel` children, or two terminals) each get a network of
    their own, so a server in one cannot reach a dev server in the other even though both are
    agent6 and the same user.
    """
    port = _PORT + 5
    first, second = jail_network.SessionNetwork.open(), jail_network.SessionNetwork.open()
    listener = None
    try:
        script = (
            "import socket,time;s=socket.socket();"
            "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1);"
            f"s.bind(('127.0.0.1',{port}));s.listen(1);print('UP',flush=True);time.sleep(60)"
        )
        listener = jail.spawn_in_jail(
            tools_policy.jail_policy(
                tmp_path,
                config_model.Config(),
                "full",
                ("/usr/bin/python3", "-u", "-c", script),
                network="session",
            ),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            session_net=first,
        ).popen
        assert listener.stdout is not None
        assert b"UP" in listener.stdout.readline()

        probe = _connect_probe(port, "REACHED")
        intruder = jail.spawn_in_jail(
            tools_policy.jail_policy(
                tmp_path,
                config_model.Config(),
                "full",
                ("/usr/bin/python3", "-c", probe),
                network="session",
            ),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            session_net=second,  # the OTHER run's network
        ).popen
        out, _ = intruder.communicate(timeout=30)
        assert b"REACHED" not in out, f"a run reached another run's service: {out!r}"
        assert b"REFUSED" in out, out
    finally:
        if listener is not None:
            listener.kill()
            listener.wait(timeout=10)
        first.close()
        second.close()
