# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The listed-hosts proxy: its four checks in order, and the bounds on what a client sends first.

The resolver answers from a table and the dialer records the checked address before it connects
to a local far side, so the public-address rule and the dial by number run for real.
"""

from __future__ import annotations

import contextlib
import dataclasses
import socket
import ssl
import threading
import time
from collections.abc import Generator, Iterator

import pytest

from agent6 import net_safety
from agent6.sandbox import proxy

_PUBLIC = "93.184.216.34"
_ANSWERS = {
    "listed.test": [_PUBLIC],
    "meta.test": ["169.254.169.254"],
    "loop.test": ["127.0.0.1"],
    "multi.test": [_PUBLIC, "10.0.0.5"],
    "mapped.test": ["::ffff:169.254.169.254"],
    "nat64.test": ["64:ff9b::a9fe:a9fe"],
}
_DEADLINE_S = 5.0
_REPLY = b"hello from the far side"


class _FarSide:
    """Every far host: keeps the bytes each connection brought, and answers its first bytes."""

    def __init__(self) -> None:
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.sessions: list[bytes] = []
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self.listener.accept()
            except OSError:
                return
            threading.Thread(target=self._read, args=(conn,), daemon=True).start()

    def _read(self, conn: socket.socket) -> None:
        got = b""
        with conn, contextlib.suppress(OSError):
            while chunk := conn.recv(65536):
                if not got:
                    conn.sendall(_REPLY)
                got += chunk
        self.sessions.append(got)

    def ended(self, count: int) -> list[bytes]:
        """Return what each connection brought, once `count` of them have ended."""
        deadline = time.monotonic() + _DEADLINE_S
        while len(self.sessions) < count and time.monotonic() < deadline:
            time.sleep(0.01)
        return self.sessions


@dataclasses.dataclass
class _Proxy:
    """A proxy on the loopback, and what it looked up, dialled, refused and failed on."""

    port: int
    far: _FarSide
    looked_up: list[str]
    dialled: list[tuple[str, int]]
    refusals: list[proxy.Refusal]
    failures: list[BaseException]

    def failed(self, count: int) -> list[BaseException]:
        """Return the connections' failures, once `count` of them have reached the caller."""
        deadline = time.monotonic() + _DEADLINE_S
        while len(self.failures) < count and time.monotonic() < deadline:
            time.sleep(0.01)
        return self.failures


def _listed(host: str) -> bool:
    return net_safety.is_listed(host, (*_ANSWERS, "nxdomain.test"))


def _anything(_host: str) -> bool:
    return True


@contextlib.contextmanager
def _serving(**policy: object) -> Generator[_Proxy]:
    far = _FarSide()
    looked_up: list[str] = []
    dialled: list[tuple[str, int]] = []
    refusals: list[proxy.Refusal] = []
    failures: list[BaseException] = []

    def resolve(host: str, _port: int) -> list[str]:
        looked_up.append(host)
        if host not in _ANSWERS:
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        return _ANSWERS[host]

    def dial(address: tuple[str, int], timeout: float) -> socket.socket:
        dialled.append(address)
        return socket.create_connection(far.listener.getsockname(), timeout)

    arguments: dict[str, object] = {
        "allowed": _listed,
        "refused": refusals.append,
        "failed": failures.append,
        "resolve": resolve,
        "dial": dial,
        **policy,
    }
    listener = socket.create_server(("127.0.0.1", 0))
    server = proxy.Server(listener, proxy.Policy(**arguments))  # type: ignore[arg-type]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield _Proxy(listener.getsockname()[1], far, looked_up, dialled, refusals, failures)
    finally:
        server.shutdown()
        server.server_close()
        far.listener.close()


@pytest.fixture
def served() -> Iterator[_Proxy]:
    with _serving() as served:
        yield served


def _client(port: int, *sent: bytes) -> socket.socket:
    client = socket.create_connection(("127.0.0.1", port), timeout=_DEADLINE_S)
    for data in sent:
        client.sendall(data)
    return client


def _head(client: socket.socket) -> bytes:
    """Read the proxy's answer through its blank line, or to the close."""
    data = b""
    while b"\r\n\r\n" not in data and (chunk := client.recv(4096)):
        data += chunk
    return data


def _rest(client: socket.socket) -> bytes:
    """Read to the close."""
    data = b""
    while chunk := client.recv(65536):
        data += chunk
    return data


def _connect(host: str = "listed.test", port: str = "443") -> bytes:
    return f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n".encode()


def _hello(name: str | None) -> bytes:
    """Return the ClientHello a real TLS client sends, naming the server or not."""
    context = ssl.create_default_context()
    context.check_hostname = name is not None
    out = ssl.MemoryBIO()
    tls = context.wrap_bio(ssl.MemoryBIO(), out, server_hostname=name)
    with contextlib.suppress(ssl.SSLWantReadError):
        tls.do_handshake()
    return out.read()


def _tunnelled(served: _Proxy, client: socket.socket, hello: bytes, read: bytes = b"") -> None:
    """Assert the far side got exactly the hello and its answer came back."""
    while len(read) < len(_REPLY) and (chunk := client.recv(4096)):
        read += chunk
    assert read == _REPLY
    client.close()
    assert served.far.ended(1) == [hello]
    assert served.dialled == [(_PUBLIC, 443)]
    assert served.refusals == []


@pytest.mark.parametrize("reverse", [False, True])
def test_a_tunnel_half_close_still_carries_the_reply(*, reverse: bool) -> None:
    """A peer can wait for EOF before it sends its reply."""
    client, a = socket.socketpair()
    b, server = socket.socketpair()

    def copy() -> None:
        with a, b:
            proxy._pump(a, b)

    thread = threading.Thread(target=copy, daemon=True)
    thread.start()
    writer, reader = (server, client) if reverse else (client, server)
    with writer, reader:
        writer.settimeout(_DEADLINE_S)
        reader.settimeout(_DEADLINE_S)
        writer.sendall(b"request")
        writer.shutdown(socket.SHUT_WR)
        assert _rest(reader) == b"request"
        reader.sendall(_REPLY)
        reader.shutdown(socket.SHUT_WR)
        assert _rest(writer) == _REPLY
    thread.join(_DEADLINE_S)
    assert not thread.is_alive()


@pytest.mark.parametrize("reverse", [False, True])
def test_a_half_closed_tunnel_that_goes_quiet_is_closed(
    monkeypatch: pytest.MonkeyPatch, *, reverse: bool
) -> None:
    """A peer that ignored the other's EOF held the serving thread and both sockets for good."""
    monkeypatch.setattr(proxy, "HALF_CLOSED_S", 0.5)
    client, a = socket.socketpair()
    b, server = socket.socketpair()

    def copy() -> None:
        with a, b:
            proxy._pump(a, b)

    thread = threading.Thread(target=copy, daemon=True)
    thread.start()
    ender, ignorer = (server, client) if reverse else (client, server)
    with ender, ignorer:
        ender.settimeout(_DEADLINE_S)
        ignorer.settimeout(_DEADLINE_S)
        ender.shutdown(socket.SHUT_WR)
        assert _rest(ignorer) == b""
        thread.join(_DEADLINE_S)
        assert not thread.is_alive()
        assert _rest(ender) == b""


@pytest.mark.parametrize("half_closed", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_a_side_that_stops_reading_ends_the_tunnel(
    monkeypatch: pytest.MonkeyPatch, *, reverse: bool, half_closed: bool
) -> None:
    """A send to a side that reads nothing held the serving thread and both sockets for good."""
    monkeypatch.setattr(proxy, "SEND_S", 0.5)
    client, a = socket.socketpair()
    b, server = socket.socketpair()

    def copy() -> None:
        with a, b, contextlib.suppress(TimeoutError):
            proxy._pump(a, b)

    thread = threading.Thread(target=copy, daemon=True)
    thread.start()
    sender, stalled = (server, client) if reverse else (client, server)
    with sender, stalled:
        sender.settimeout(_DEADLINE_S)
        if half_closed:
            stalled.shutdown(socket.SHUT_WR)
        with contextlib.suppress(OSError):
            sender.sendall(bytes(1 << 24))  # more than the sockets between the two hold
        thread.join(_DEADLINE_S)
        assert not thread.is_alive()


def test_a_listed_host_is_tunnelled_once_its_tls_name_matches(served: _Proxy) -> None:
    client = _client(served.port, _connect())
    assert _head(client) == b"HTTP/1.1 200 Connection established\r\n\r\n"
    hello = _hello("listed.test")
    client.sendall(hello)
    _tunnelled(served, client, hello)
    assert served.looked_up == ["listed.test"]


def test_a_hello_split_across_reads_passes(served: _Proxy) -> None:
    client = _client(served.port, _connect())
    assert _head(client).startswith(b"HTTP/1.1 200 ")
    hello = _hello("listed.test")
    for at in range(0, len(hello), 7):
        client.sendall(hello[at : at + 7])
        time.sleep(0.001)
    _tunnelled(served, client, hello)


def test_a_hello_sent_with_the_request_passes(served: _Proxy) -> None:
    """A client that sends its hello before the 200 loses none of it to the request reader."""
    hello = _hello("LISTED.test.")
    client = _client(served.port, _connect("Listed.Test.") + hello)
    head, _, read = _head(client).partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.1 200 ")
    _tunnelled(served, client, hello, read)


def test_an_unlisted_host_is_refused_and_never_looked_up_or_dialled(served: _Proxy) -> None:
    client = _client(served.port, _connect("unlisted.test"))
    answer = _rest(client)
    assert answer.startswith(b"HTTP/1.1 403 agent6: unlisted.test is not in sandbox.hosts\r\n")
    assert answer.endswith(b"\r\n\r\nagent6: unlisted.test is not in sandbox.hosts\n")
    assert (served.looked_up, served.dialled) == ([], [])
    assert served.refusals == [
        proxy.Refusal("unlisted.test", 443, "unlisted.test is not in sandbox.hosts", unlisted=True)
    ]


def test_plain_http_is_refused_with_a_readable_body(served: _Proxy) -> None:
    client = _client(served.port, b"GET http://listed.test/ HTTP/1.1\r\nHost: listed.test\r\n\r\n")
    answer = _rest(client)
    assert answer.startswith(b"HTTP/1.1 403 ")
    assert answer.endswith(b"\r\n\r\nagent6: plain http is not served; use https\n")
    assert (served.looked_up, served.dialled) == ([], [])


def test_another_port_is_refused_before_any_lookup(served: _Proxy) -> None:
    client = _client(served.port, _connect(port="8443"))
    assert _head(client).startswith(b"HTTP/1.1 403 agent6: port 8443 is not served; only 443\r\n")
    assert (served.looked_up, served.dialled) == ([], [])
    assert [r.reason for r in served.refusals] == ["port 8443 is not served; only 443"]


def test_the_metadata_address_by_number_is_refused_even_when_listed() -> None:
    """The system resolver reads a literal address without a query; the address rule refuses it."""
    dialled: list[tuple[str, int]] = []

    def dial(address: tuple[str, int], timeout: float) -> socket.socket:
        dialled.append(address)
        raise OSError("dialled")

    with _serving(allowed=_anything, resolve=net_safety.lookup, dial=dial) as served:
        client = _client(served.port, _connect("169.254.169.254"))
        assert _head(client).startswith(
            b"HTTP/1.1 403 agent6: 169.254.169.254 resolves to 169.254.169.254, which is not a"
            b" public address\r\n"
        )
    assert dialled == []


@pytest.mark.parametrize(
    ("host", "address"),
    [
        ("meta.test", "169.254.169.254"),
        ("loop.test", "127.0.0.1"),
        ("multi.test", "10.0.0.5"),
        ("mapped.test", "::ffff:169.254.169.254"),
        ("nat64.test", "64:ff9b::a9fe:a9fe"),
    ],
)
def test_a_listed_name_with_an_address_that_is_not_public_is_never_dialled(
    served: _Proxy, host: str, address: str
) -> None:
    """One private answer among public ones refuses the host, as does an IPv4 inside an IPv6."""
    client = _client(served.port, _connect(host))
    reason = f"{host} resolves to {address}, which is not a public address"
    assert _head(client).startswith(f"HTTP/1.1 403 agent6: {reason}\r\n".encode())
    assert served.dialled == []
    assert served.refusals == [proxy.Refusal(host, 443, reason)]


def test_a_name_that_does_not_resolve_is_refused(served: _Proxy) -> None:
    client = _client(served.port, _connect("nxdomain.test"))
    assert _head(client).startswith(b"HTTP/1.1 403 agent6: nxdomain.test does not resolve: ")
    assert served.dialled == []


@pytest.mark.parametrize(
    "hello",
    [_hello("other.test"), _hello(None), b"SSH-2.0-OpenSSH_9.6\r\n"],
    ids=["another TLS name", "no TLS name", "not TLS"],
)
def test_a_hello_without_the_connect_name_is_closed_before_a_byte_goes_on(
    served: _Proxy, hello: bytes
) -> None:
    client = _client(served.port, _connect())
    assert _head(client).startswith(b"HTTP/1.1 200 ")
    client.sendall(hello)
    assert _rest(client) == b""
    assert served.far.ended(1) == [b""]
    (refusal,) = served.refusals
    assert refusal.host == "listed.test" and refusal.reason.startswith("the TLS name ")


@pytest.mark.parametrize(
    "line",
    [
        b"CONNECT listed.test:44x3 HTTP/1.1",
        b"CONNECT listed.test: HTTP/1.1",
        b"CONNECT listed.test:0443443 HTTP/1.1",
        b"CONNECT list\x01ed.test:443 HTTP/1.1",
        b"CONNECT listed.test/x:443 HTTP/1.1",
        b"CONNECT [::1]:443 HTTP/1.1",
        b"CONNECT listed.test:443",
    ],
)
def test_a_request_line_that_is_not_a_connect_to_a_name_is_refused(
    served: _Proxy, line: bytes
) -> None:
    client = _client(served.port, line + b"\r\n\r\n")
    assert _head(client).startswith(b"HTTP/1.1 400 ")
    assert (served.looked_up, served.dialled, served.refusals) == ([], [], [])


def test_a_request_past_its_size_bound_is_refused_unread(served: _Proxy) -> None:
    client = _client(served.port, b"CONNECT listed.test:443 HTTP/1.1\r\nX: " + b"a" * 9000)
    assert _head(client).startswith(b"HTTP/1.1 431 ")
    assert served.looked_up == []


def _trickled(client: socket.socket, data: bytes) -> int:
    """Send a byte every 0.1 s until the proxy hangs up, and return how many went."""
    sent = 0
    with contextlib.suppress(OSError):
        for byte in data:
            client.sendall(bytes([byte]))
            sent += 1
            time.sleep(0.1)
    return sent


def test_a_request_trickled_past_its_time_bound_is_closed(
    served: _Proxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bound is the whole request's, not one read's: a byte every 0.1 s does not hold it."""
    monkeypatch.setattr(proxy, "REQUEST_S", 0.5)
    line = _connect()
    assert _trickled(_client(served.port), line) < len(line)
    assert served.looked_up == []


def test_a_hello_trickled_past_its_time_bound_is_closed(
    served: _Proxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy, "HELLO_S", 0.5)
    client = _client(served.port, _connect())
    assert _head(client).startswith(b"HTTP/1.1 200 ")
    assert _trickled(client, _hello("listed.test")[:40]) < 40
    assert served.far.ended(1) == [b""]


def test_a_hello_past_its_size_bound_is_closed(served: _Proxy) -> None:
    """A hello that claims 100,000 bytes is cut off at 64 KiB, before its time bound, unsent.

    OpenSSL alone would wait for the rest: it takes a hello of up to 131,396 bytes.
    """
    message = b"\x01" + (100_000).to_bytes(3, "big") + b"\x03\x03" + bytes(70_000)
    records = b"".join(
        b"\x16\x03\x01" + len(part).to_bytes(2, "big") + part
        for part in (message[at : at + 16_384] for at in range(0, len(message), 16_384))
    )
    client = _client(served.port, _connect())
    assert _head(client).startswith(b"HTTP/1.1 200 ")
    started = time.monotonic()
    with contextlib.suppress(OSError):
        client.sendall(records)
    assert _rest(client) == b""
    assert time.monotonic() - started < proxy.HELLO_S / 2
    assert served.far.ended(1) == [b""]


def test_past_the_connection_cap_a_client_is_closed_unanswered(served: _Proxy) -> None:
    """The cap's slots free as their connections end."""
    held = [_client(served.port) for _ in range(proxy.CONNECTIONS)]
    extra = _client(served.port, _connect("unlisted.test"))
    assert _rest(extra) == b""
    held.pop().close()
    deadline = time.monotonic() + _DEADLINE_S
    while time.monotonic() < deadline:
        late = _client(served.port, _connect("unlisted.test"))
        if _head(late):
            break
        time.sleep(0.05)
    else:
        pytest.fail("a freed slot was never served")
    for client in held:
        client.close()


def _broken(_host: str) -> bool:
    raise ValueError("the list broke")


def test_a_connections_failure_reaches_the_caller_not_stderr(
    capfd: pytest.CaptureFixture[str],
) -> None:
    """`socketserver` printed a failing connection's traceback to stderr, over a terminal UI."""
    with _serving(allowed=_broken) as served:
        client = _client(served.port, _connect())
        assert _rest(client) == b""
        (failure,) = served.failed(1)
    assert isinstance(failure, ValueError) and str(failure) == "the list broke"
    assert capfd.readouterr().err == ""


def test_a_connection_whose_thread_cannot_start_frees_its_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A slot taken for a thread that never started stayed taken; 64 closed the proxy for good."""
    start = threading.Thread.start

    def refuse_request_threads(thread: threading.Thread) -> None:
        if getattr(getattr(thread, "_target", None), "__name__", "") == "process_request_thread":
            raise RuntimeError("can't start new thread")
        start(thread)

    with _serving() as served:
        monkeypatch.setattr(threading.Thread, "start", refuse_request_threads)
        for _ in range(proxy.CONNECTIONS + 1):
            client = _client(served.port, _connect())
            assert _rest(client) == b""
            client.close()
        monkeypatch.undo()
        assert len(served.failed(proxy.CONNECTIONS + 1)) == proxy.CONNECTIONS + 1
        hello = _hello("listed.test")
        client = _client(served.port, _connect())
        assert _head(client) == b"HTTP/1.1 200 Connection established\r\n\r\n"
        client.sendall(hello)
        _tunnelled(served, client, hello)
