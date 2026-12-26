# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The listed-hosts proxy: a jailed command's one way off the machine, https to a host allowed.

It serves one request, `CONNECT <host>:443`, and refuses plain http, another port and a host
that is not a plain DNS name. Then four checks, in this order, before a byte reaches the far
side:

1. The list: the caller allows the host. Nothing is looked up before, since the lookup
   itself carries the name out.
2. The address: every address the name resolves to is public (`net_safety.resolve_public`).
3. The dial: the connection goes to the first checked address by number, so no second
   lookup can move it.
4. The TLS name: the proxy answers 200 and reads the client's first TLS message through
   OpenSSL; the server name in it must equal the CONNECT host. Only then is that message sent
   on, and bytes are copied both ways.

What a client may send before the checks pass is bounded in size and in time, by the
constants below; a connection past `CONNECTIONS` is closed unanswered.
"""

from __future__ import annotations

import contextlib
import dataclasses
import re
import selectors
import socket
import socketserver
import ssl
import sys
import threading
import time
from collections.abc import Callable
from typing import Any, override

from agent6 import net_safety

PORT = 443
# Where the proxy listens inside the run's network.
LISTEN_PORT = 3128
# The request line and headers: at most 8 KiB, all of it within 10 s of connecting.
REQUEST_BYTES = 8 * 1024
REQUEST_S = 10.0
# The TLS hello: at most 64 KiB, all of it within 10 s of the 200.
HELLO_BYTES = 64 * 1024
HELLO_S = 10.0
# A dial to the checked address gives up after 10 s.
DIAL_S = 10.0
# Once one side of a tunnel stops sending, 30 s without a byte from the other close the tunnel.
HALF_CLOSED_S = 30.0
# A send one side does not take within 300 s closes the tunnel. A shorter bound would cut a slow
# reader off: measured on the loopback, it drains up to 1.8 MB before the next send moves.
SEND_S = 300.0
# Connections served at once, one thread each.
CONNECTIONS = 64

Dialer = Callable[[tuple[str, int], float], socket.socket]

# A blank line ends the request head; a client may end its lines with LF alone.
_HEAD_END = re.compile(rb"\r?\n\r?\n")


@dataclasses.dataclass(frozen=True, slots=True)
class Refusal:
    """One refused CONNECT to a host.

    Attributes:
        host: The CONNECT host, a plain DNS name.
        port: The CONNECT port.
        reason: Why, as the client reads it.
        unlisted: The list refused it, so the operator could allow it.
    """

    host: str
    port: int
    reason: str
    unlisted: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class Policy:
    """What the proxy asks of its caller.

    Attributes:
        allowed: Whether the host is on the list or allowed for the session.
        refused: Told of each refused host.
        failed: Told of each connection that ended on an unexpected error.
        resolve: The resolver; the system's by default.
        dial: Connects to a checked address by number within a timeout.
    """

    allowed: Callable[[str], bool]
    refused: Callable[[Refusal], None]
    failed: Callable[[BaseException], None]
    resolve: net_safety.Resolver = net_safety.lookup
    dial: Dialer = socket.create_connection


class _RefusedError(Exception):
    """The request is answered with an error status and closed."""

    def __init__(self, status: int, reason: str, *, unlisted: bool = False) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason
        self.unlisted = unlisted


def _recv(conn: socket.socket, limit: int, deadline: float) -> bytes:
    """Return the next bytes from the client.

    Args:
        conn: The client.
        limit: The most bytes to take.
        deadline: When the wait ends, on the monotonic clock.

    Returns:
        One to `limit` bytes.

    Raises:
        TimeoutError: The deadline passed.
        ConnectionError: The client hung up.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    conn.settimeout(remaining)
    chunk = conn.recv(limit)
    if not chunk:
        raise ConnectionError("the client hung up")
    return chunk


def _read_head(conn: socket.socket) -> tuple[bytes, bytes]:
    """Read the request head within `REQUEST_BYTES` and `REQUEST_S`.

    Args:
        conn: The client.

    Returns:
        The request line, and any bytes the client sent after the head.

    Raises:
        _RefusedError: The head is longer than `REQUEST_BYTES`.
    """
    deadline = time.monotonic() + REQUEST_S
    data = b""
    while not (end := _HEAD_END.search(data)):
        if len(data) >= REQUEST_BYTES:
            raise _RefusedError(431, f"the request is longer than {REQUEST_BYTES} bytes")
        data += _recv(conn, REQUEST_BYTES - len(data), deadline)
    line, _, _ = data[: end.start()].partition(b"\n")
    return line.removesuffix(b"\r"), data[end.end() :]


def _target(line: bytes) -> tuple[str, int]:
    """Parse a CONNECT request line.

    Args:
        line: The request line.

    Returns:
        The host, lowercased without its trailing dot, and the port.

    Raises:
        _RefusedError: The request is not a CONNECT to a plain DNS name and a port number.
    """
    parts = line.split(b" ")
    if len(parts) != 3 or not parts[2].startswith(b"HTTP/1."):
        raise _RefusedError(400, "the request is not HTTP/1")
    if parts[0] != b"CONNECT":
        raise _RefusedError(403, "plain http is not served; use https")
    host_b, _, port_b = parts[1].rpartition(b":")
    host = host_b.decode("ascii", "replace").lower().rstrip(".")
    if not (port_b.isdigit() and len(port_b) <= 5) or not net_safety.is_name(host):
        raise _RefusedError(400, "CONNECT needs a host name and a port")
    return host, int(port_b)


def _tls_name(conn: socket.socket, read: bytes) -> tuple[str | None, bytes]:
    """Read the client's TLS hello through OpenSSL and return its server name and every byte.

    Args:
        conn: The client.
        read: Bytes the client already sent.

    Returns:
        The server name, None for a hello without one or bytes that are not one, and the bytes
        read, which nothing has sent on.
    """
    names: list[str | None] = []

    def on_name(_tls: ssl.SSLObject, name: str | None, _ctx: ssl.SSLContext) -> int:
        names.append(name)
        return ssl.ALERT_DESCRIPTION_HANDSHAKE_FAILURE  # the handshake ends at the name

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.sni_callback = on_name
    incoming = ssl.MemoryBIO()
    tls = context.wrap_bio(incoming, ssl.MemoryBIO(), server_side=True)
    incoming.write(read)
    deadline = time.monotonic() + HELLO_S
    while True:
        try:
            tls.do_handshake()
        except ssl.SSLWantReadError:
            if len(read) >= HELLO_BYTES:
                return None, read
            chunk = _recv(conn, HELLO_BYTES - len(read), deadline)
            read += chunk
            incoming.write(chunk)
            continue
        except ssl.SSLError:
            pass
        return (names[0] if names else None), read


def _pump(a: socket.socket, b: socket.socket) -> None:
    """Copy each direction until its own EOF; after one EOF, stop once `HALF_CLOSED_S` pass idle.

    Args:
        a: One side.
        b: The other side.

    Raises:
        TimeoutError: A side did not take a send within `SEND_S`.
        OSError: A side's connection failed.
    """
    a.settimeout(SEND_S)
    b.settimeout(SEND_S)
    quiet: float | None = None
    with selectors.DefaultSelector() as selector:
        selector.register(a, selectors.EVENT_READ, b)
        selector.register(b, selectors.EVENT_READ, a)
        while selector.get_map() and (ready := selector.select(quiet)):
            for key, _ in ready:
                source, sink = key.fileobj, key.data
                assert isinstance(source, socket.socket)
                if chunk := source.recv(65536):
                    sink.sendall(chunk)
                else:
                    selector.unregister(source)
                    sink.shutdown(socket.SHUT_WR)
                    quiet = HALF_CLOSED_S


def _refuse(conn: socket.socket, refused: _RefusedError) -> None:
    """Answer the refusal's status, its reason in the reason phrase and the body."""
    # The reason may quote an OS error: printable ASCII only, so it cannot end a header line.
    text = re.sub(r"[^\x20-\x7e]", "?", f"agent6: {refused.reason}")
    body = f"{text}\n".encode()
    head = (
        f"HTTP/1.1 {refused.status} {text}\r\nContent-Type: text/plain\r\n"
        f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
    )
    with contextlib.suppress(OSError):
        conn.sendall(head.encode() + body)


def _tunnel(conn: socket.socket, host: str, port: int, rest: bytes, policy: Policy) -> None:
    """Run the four checks for a CONNECT, then copy bytes both ways.

    Args:
        conn: The client.
        host: The CONNECT host.
        port: The CONNECT port.
        rest: Bytes the client sent after the request head.
        policy: The list, the resolver, the dialer and the refusal record.

    Raises:
        _RefusedError: The port, the list, the address or the dial refused the host.
    """
    if port != PORT:
        raise _RefusedError(403, f"port {port} is not served; only {PORT}")
    if not policy.allowed(host):
        raise _RefusedError(403, f"{host} is not in sandbox.hosts", unlisted=True)
    try:
        address = net_safety.resolve_public(host, PORT, policy.resolve)[0]
    except net_safety.AddressRefusedError as exc:
        raise _RefusedError(403, str(exc)) from exc
    try:
        upstream = policy.dial((address, PORT), DIAL_S)
    except OSError as exc:
        raise _RefusedError(502, f"could not connect to {host}: {exc}") from exc
    with upstream:
        conn.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
        name, hello = _tls_name(conn, rest)
        if name is None or name.lower().rstrip(".") != host:
            policy.refused(Refusal(host, port, f"the TLS name {name!r} is not {host}"))
            return
        upstream.sendall(hello)
        _pump(conn, upstream)


def serve(conn: socket.socket, policy: Policy) -> None:
    """Serve one client connection to its end; an error status answers a refused request.

    Args:
        conn: The client.
        policy: The list, the resolver, the dialer and the refusal record.
    """
    try:
        line, rest = _read_head(conn)
        host, port = _target(line)
    except _RefusedError as exc:
        _refuse(conn, exc)
        return
    except OSError:
        return
    try:
        _tunnel(conn, host, port, rest, policy)
    except _RefusedError as exc:
        policy.refused(Refusal(host, port, exc.reason, unlisted=exc.unlisted))
        _refuse(conn, exc)
    except OSError:
        return


class Server(socketserver.ThreadingTCPServer):
    """The proxy on a listening socket its caller made, one thread per connection.

    `serve_forever` serves; `shutdown` and `server_close` stop it, and leave open tunnels open.
    """

    daemon_threads = True
    block_on_close = False

    def __init__(self, listener: socket.socket, policy: Policy) -> None:
        super().__init__(
            listener.getsockname(), socketserver.BaseRequestHandler, bind_and_activate=False
        )
        # The listener is made in the run's network: it replaces the unbound socket made here.
        self.socket.close()
        self.socket = listener
        self.policy = policy
        self._slots = threading.BoundedSemaphore(CONNECTIONS)

    @override
    def process_request(self, request: Any, client_address: Any) -> None:
        """Serve the connection on its own thread, or close it past `CONNECTIONS`."""
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            # The thread did not start, so nothing else frees its slot.
            self._slots.release()
            raise

    @override
    def process_request_thread(self, request: Any, client_address: Any) -> None:
        """Serve the connection and free its slot."""
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    @override
    def finish_request(self, request: Any, client_address: Any) -> None:
        """Serve one connection."""
        serve(request, self.policy)

    @override
    def handle_error(self, request: Any, client_address: Any) -> None:
        """Hand the caller an error that ended a connection; `socketserver` prints it to stderr."""
        if (exc := sys.exception()) is not None:
            self.policy.failed(exc)
