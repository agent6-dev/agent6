# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The session network's listener: made by the holder inside the network, accepted on outside.

The real-holder tests run real jailed children and print what they reached, so a pass cannot
be vacuous. The fake-holder tests pin what the agent process accepts as the listener.
"""

from __future__ import annotations

import pathlib
import socket
import subprocess
import sys

import pytest

from agent6.config import model as config_model
from agent6.sandbox import jail
from agent6.tools import policy as tools_policy

# Below the kernel's ephemeral range, so a probe cannot self-connect.
_PORT = 27931

_CONNECT = (
    "import socket\n"
    "try:\n"
    "    s = socket.create_connection(('127.0.0.1', {port}), timeout=4)\n"
    "    s.sendall(b'hello from inside')\n"
    "    print('REACHED')\n"
    "except OSError as e:\n"
    "    print('REFUSED', type(e).__name__)\n"
)


def _jailed(cwd: pathlib.Path, net: jail.SessionNetwork) -> str:
    """Run the connect probe in a jailed child joined to `net`; return what it printed."""
    argv = ("/usr/bin/python3", "-c", _CONNECT.format(port=_PORT))
    policy = tools_policy.jail_policy(cwd, config_model.Config(), "full", argv, network="session")
    proc = jail.spawn_in_jail(
        policy,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        session_net=net,
    ).popen
    out, err = proc.communicate(timeout=60)
    return (out.decode() + err.decode()).strip()


@pytest.mark.needs_namespaces
def test_the_holder_hands_over_a_loopback_tcp_listener() -> None:
    """It arrives close-on-exec, which `socket.recv_fds` cannot give: it drops its flags."""
    net = jail.SessionNetwork.open(listen_port=_PORT)
    try:
        listener = net.listener
        assert listener is not None
        assert (listener.family, listener.type) == (socket.AF_INET, socket.SOCK_STREAM)
        assert listener.getsockname() == ("127.0.0.1", _PORT)
        assert listener.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
        assert not listener.get_inheritable()
    finally:
        net.close()


@pytest.mark.needs_namespaces
def test_the_listener_answers_its_own_network_and_nothing_else(tmp_path: pathlib.Path) -> None:
    """A command in the network reaches it; another run's network and this host do not."""
    net = jail.SessionNetwork.open(listen_port=_PORT)
    other = jail.SessionNetwork.open()
    try:
        assert net.listener is not None
        net.listener.settimeout(30)
        inside = _jailed(tmp_path, net)
        conn, _ = net.listener.accept()
        with conn:
            conn.settimeout(10)
            received = conn.recv(64)
        elsewhere = _jailed(tmp_path, other)
        try:
            socket.create_connection(("127.0.0.1", _PORT), timeout=4).close()
            on_host = "REACHED"
        except OSError as exc:
            on_host = f"REFUSED {type(exc).__name__}"
    finally:
        other.close()
        net.close()
    assert (inside, received) == ("REACHED", b"hello from inside")
    assert elsewhere.startswith("REFUSED"), elsewhere
    assert on_host.startswith("REFUSED"), on_host


@pytest.mark.needs_namespaces
def test_a_holder_that_cannot_send_its_listener_refuses_the_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The holder's message reaches the refusal: a socket with no peer cannot carry it."""
    unconnected = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    ours = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)

    def _pair(*_args: object) -> tuple[socket.socket, socket.socket]:
        return ours, unconnected

    monkeypatch.setattr(socket, "socketpair", _pair)
    with pytest.raises(jail.JailUnavailableError, match=f"listener on 127.0.0.1:{_PORT}"):
        jail.SessionNetwork.open(listen_port=_PORT)


_FAKE_HOLDER = """#!{python}
import socket, sys
fd = int(sys.argv[sys.argv.index("--send-fd") + 1])
port = int(sys.argv[sys.argv.index("--listen") + 1])
kind = {kind!r}
if kind == "udp":
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", port))
elif kind == "another port":
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()
elif kind == "not listening":
    s = socket.socket()
    s.bind(("127.0.0.1", port))
if kind == "a byte alone":
    socket.socket(fileno=fd).send(b"x")
elif kind != "nothing":
    socket.send_fds(socket.socket(fileno=fd), [b"x"], [s.fileno()])
print("ready", flush=True)
sys.stdin.read()
"""


@pytest.mark.parametrize(
    "kind", ["udp", "another port", "not listening", "a byte alone", "nothing"]
)
def test_a_listener_that_is_not_the_one_asked_for_refuses_the_start(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    fake = tmp_path / "fake-holder"
    fake.write_text(_FAKE_HOLDER.format(python=sys.executable, kind=kind))
    fake.chmod(0o755)
    monkeypatch.setenv("AGENT6_JAIL_BIN", str(fake))
    with pytest.raises(jail.JailUnavailableError) as refused:
        jail.SessionNetwork.open(listen_port=_PORT + 1)
    assert str(refused.value) == (
        "the session network could not be created: the holder sent no TCP socket"
        f" listening on 127.0.0.1:{_PORT + 1}"
    )
