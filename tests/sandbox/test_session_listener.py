# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The session network's door: a listener the holder makes inside, the proxy serving outside.

The real-holder tests run real jailed children and print what they reached, so a pass cannot
be vacuous. The fake-holder tests pin what the agent process accepts as the listener.
"""

from __future__ import annotations

import pathlib
import socket
import subprocess
import sys

import pytest

from agent6 import net_safety
from agent6.config import model as config_model
from agent6.sandbox import jail, jail_launcher, jail_network, proxy
from agent6.tools import policy as tools_policy

_PORT = proxy.LISTEN_PORT
# A public address the test resolver gives; nothing dials it, the test dialer stands in.
_FAR = "93.184.216.34"

# Prints the CONNECT answer's status line, then on a 200 sends a real TLS hello for the host.
_CLIENT = """
import socket, ssl
try:
    s = socket.create_connection(("127.0.0.1", {port}), timeout=10)
except OSError as e:
    print("REFUSED", type(e).__name__)
    raise SystemExit
s.sendall(b"CONNECT {host}:443 HTTP/1.1\\r\\nHost: {host}:443\\r\\n\\r\\n")
status = s.recv(4096).split(b"\\r\\n")[0].decode()
print(status)
if " 200 " in status:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    out = ssl.MemoryBIO()
    tls = ctx.wrap_bio(ssl.MemoryBIO(), out, server_hostname="{host}")
    try:
        tls.do_handshake()
    except ssl.SSLWantReadError:
        pass
    s.sendall(out.read())
"""


class _Door:
    """A door policy that lists `listed.test`, records what it saw and dials a local sink."""

    def __init__(self) -> None:
        self.looked_up: list[str] = []
        self.dialled: list[tuple[str, int]] = []
        self.refused: list[proxy.Refusal] = []
        self.failed: list[BaseException] = []
        self.far, self._near = socket.socketpair()

    def policy(self) -> proxy.Policy:
        return proxy.Policy(
            allowed=lambda host: net_safety.is_listed(host, ("listed.test",)),
            refused=self.refused.append,
            failed=self.failed.append,
            resolve=self._resolve,
            dial=self._dial,
        )

    def _resolve(self, host: str, _port: int) -> list[str]:
        self.looked_up.append(host)
        return [_FAR]

    def _dial(self, address: tuple[str, int], _timeout: float) -> socket.socket:
        self.dialled.append(address)
        return self._near


def _jailed(cwd: pathlib.Path, net: jail_network.SessionNetwork, host: str) -> str:
    """Run the client in a jailed child joined to `net`; return what it printed."""
    argv = ("/usr/bin/python3", "-c", _CLIENT.format(port=_PORT, host=host))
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
    net = jail_network.SessionNetwork.open(door=_Door().policy())
    try:
        assert net.door is not None
        listener = net.door.socket
        assert (listener.family, listener.type) == (socket.AF_INET, socket.SOCK_STREAM)
        assert listener.getsockname() == ("127.0.0.1", _PORT)
        assert listener.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
        assert not listener.get_inheritable()
    finally:
        net.close()


@pytest.mark.needs_namespaces
def test_a_listed_host_is_tunnelled_from_a_jailed_command(tmp_path: pathlib.Path) -> None:
    """The far side gets the command's TLS hello, dialled at the checked address."""
    door = _Door()
    net = jail_network.SessionNetwork.open(door=door.policy())
    try:
        printed = _jailed(tmp_path, net, "listed.test")
        door.far.settimeout(10)
        hello = door.far.recv(65536)
    finally:
        net.close()
    assert printed == "HTTP/1.1 200 Connection established"
    assert hello[:2] == b"\x16\x03", hello[:16]
    assert (door.looked_up, door.dialled, door.refused) == (["listed.test"], [(_FAR, 443)], [])


@pytest.mark.needs_namespaces
def test_the_door_answers_its_own_network_and_nothing_else(tmp_path: pathlib.Path) -> None:
    """Inside, an unlisted host is refused before any lookup; elsewhere there is no door."""
    door = _Door()
    net = jail_network.SessionNetwork.open(door=door.policy())
    other = jail_network.SessionNetwork.open()
    try:
        inside = _jailed(tmp_path, net, "other.test")
        elsewhere = _jailed(tmp_path, other, "other.test")
        try:
            socket.create_connection(("127.0.0.1", _PORT), timeout=4).close()
            on_host = "REACHED"
        except OSError as exc:
            on_host = f"REFUSED {type(exc).__name__}"
    finally:
        other.close()
        net.close()
    assert inside == "HTTP/1.1 403 agent6: other.test is not in sandbox.hosts"
    assert (door.looked_up, door.dialled) == ([], [])
    assert door.refused == [
        proxy.Refusal("other.test", 443, "other.test is not in sandbox.hosts", unlisted=True)
    ]
    assert elsewhere.startswith("REFUSED"), elsewhere
    assert on_host.startswith("REFUSED"), on_host


@pytest.mark.needs_namespaces
def test_closing_the_network_closes_the_door() -> None:
    net = jail_network.SessionNetwork.open(door=_Door().policy())
    assert net.door is not None
    listener = net.door.socket
    net.close()
    assert listener.fileno() == -1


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
    with pytest.raises(jail_launcher.JailUnavailableError, match=f"listener on 127.0.0.1:{_PORT}"):
        jail_network.SessionNetwork.open(door=_Door().policy())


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
    """The fake holder binds on this host, so it is asked for a free port, not the door's."""
    fake = tmp_path / "fake-holder"
    fake.write_text(_FAKE_HOLDER.format(python=sys.executable, kind=kind))
    fake.chmod(0o755)
    monkeypatch.setenv("AGENT6_JAIL_BIN", str(fake))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        free = probe.getsockname()[1]
    monkeypatch.setattr(proxy, "LISTEN_PORT", free)
    with pytest.raises(jail_launcher.JailUnavailableError) as refused:
        jail_network.SessionNetwork.open(door=_Door().policy())
    assert str(refused.value) == (
        "the session network could not be created: the holder sent no TCP socket"
        f" listening on 127.0.0.1:{free}"
    )
