# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Streamable-HTTP session ids.

Captured from initialize, echoed thereafter, dropped on the 404 that means the server expired the
session; a stateless server never grows the header.
"""

from __future__ import annotations

import contextlib
import http.server
import json
import threading
import time
from typing import Any, override

import pytest

from agent6.tools import mcp_client, mcp_http, mcp_rpc
from tests import mcp_peer


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    issue_session: str = ""  # "" = stateless: never send the header
    expire_after: int = -1  # request # that answers 404 (spec: session expired)
    count: int = 0

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.seen_headers: list[str] = []


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        srv = self.server
        assert isinstance(srv, _Server)
        srv.count += 1
        srv.seen_headers.append(self.headers.get("mcp-session-id", ""))
        length = int(self.headers.get("content-length", "0"))
        self.rfile.read(length)
        if srv.expire_after == srv.count:
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {}}).encode()
        self.send_response(200)
        if srv.issue_session:
            self.send_header("mcp-session-id", srv.issue_session)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @override
    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture
def server():
    srv = _Server()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()


def _transport(srv: _Server) -> mcp_http.HttpTransport:
    return mcp_http.HttpTransport(name="t", url=f"http://127.0.0.1:{srv.server_address[1]}/mcp")


def test_session_id_is_captured_and_echoed(server: _Server) -> None:
    server.issue_session = "sess-1"
    t = _transport(server)
    t.send({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, timeout_s=5)
    t.send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, timeout_s=5)
    assert server.seen_headers == ["", "sess-1"]
    assert t.session_id == "sess-1"


def test_a_stateless_server_never_grows_the_header(server: _Server) -> None:
    t = _transport(server)
    t.send({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, timeout_s=5)
    t.send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, timeout_s=5)
    assert server.seen_headers == ["", ""]
    assert t.session_id == ""


@pytest.mark.parametrize("initial", ["", "from-initialize"])
def test_only_initialize_assigns_the_session_id(server: _Server, initial: str) -> None:
    """A later response cannot replace an assigned id or turn a stateless session stateful."""
    server.issue_session = initial
    t = _transport(server)
    t.send({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, timeout_s=5)
    server.issue_session = "from-list"
    t.send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, timeout_s=5)
    t.send({"jsonrpc": "2.0", "id": 3, "method": "tools/call"}, timeout_s=5)
    assert server.seen_headers == ["", initial, initial]


def test_expiry_404_drops_the_session_and_raises_its_own_type(server: _Server) -> None:
    server.issue_session = "sess-1"
    server.expire_after = 2
    t = _transport(server)
    t.send({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, timeout_s=5)
    with pytest.raises(mcp_http.MCPSessionExpiredError):
        t.send({"jsonrpc": "2.0", "id": 2, "method": "tools/call"}, timeout_s=5)
    assert t.session_id == "", "the expired id must not be re-echoed"
    # The next send starts clean, ready for the caller's fresh handshake.
    t.send({"jsonrpc": "2.0", "id": 3, "method": "initialize"}, timeout_s=5)
    assert server.seen_headers[-1] == ""


def test_a_bare_404_with_no_session_is_an_ordinary_error(server: _Server) -> None:
    server.expire_after = 1
    t = _transport(server)
    with pytest.raises(mcp_http.MCPHttpError) as exc:
        t.send({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, timeout_s=5)
    assert not isinstance(exc.value, mcp_http.MCPSessionExpiredError)


def test_a_malformed_session_id_is_dropped_not_echoed(server: _Server) -> None:
    """A server-assigned id with a control or non-ASCII byte is untrusted.

    It is dropped (treated as stateless), never echoed into a header, so it cannot crash a later
    send or smuggle a header. Mirrors the token guard in `providers.wire`.
    """
    server.issue_session = "abc\x9f\r\nX-Evil: 1"  # non-ASCII + a CRLF payload
    t = _transport(server)
    t.send({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, timeout_s=5)
    assert t.session_id == "", "a malformed session id must not be stored"
    # The next send carries no session header and does not raise.
    t.send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, timeout_s=5)
    assert server.seen_headers[-1] == ""


def test_the_retry_after_a_session_expiry_shares_the_calls_timeout() -> None:
    """A call whose session expires ends within its timeout, the retry included.

    The resend after the new handshake got a full timeout of its own, so a call could run for
    twice its timeout.
    """
    calls: list[str] = []

    class _CallHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            method = request.get("method", "")
            if "id" not in request:
                self.send_response(202)
                self.end_headers()
                return
            if method == "tools/call":
                calls.append(self.headers.get("mcp-session-id", ""))
                time.sleep(3.0)
                if len(calls) == 1:
                    self.send_response(404)  # the session expired
                    self.end_headers()
                    return
            if method == "initialize":
                result: dict[str, Any] = {"protocolVersion": "2025-11-25", "capabilities": {}}
            elif method == "tools/list":
                result = {"tools": [{"name": "t", "inputSchema": {"type": "object"}}]}
            else:
                result = {"content": [{"type": "text", "text": "answered after the timeout"}]}
            body = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.send_header("mcp-session-id", f"s{len(calls)}")
            self.end_headers()
            self.wfile.write(body)

        @override
        def log_message(self, format: str, *args: object) -> None:
            return

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CallHandler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    spec = mcp_client.MCPServerSpec(
        name="s",
        command=(),
        startup_timeout_s=10.0,
        call_timeout_s=4.0,
        http=mcp_http.HttpTransport(name="s", url=f"http://127.0.0.1:{httpd.server_port}/mcp"),
    )
    mgr = mcp_client.MCPManager.start([spec])
    try:
        with pytest.raises(mcp_rpc.MCPError):
            mgr.call("mcp__s__t", {})
    finally:
        mgr.close()
        httpd.shutdown()
    assert calls == ["s0", "s1"], "the call was not resent in a new session"


def test_a_handshake_whose_last_message_failed_runs_again_before_the_next_request() -> None:
    """After an expired session, a failed `notifications/initialized` leaves the handshake owed.

    The next `tools/call` went out on the new session id with no finished handshake.
    """
    tool = {"name": "t", "inputSchema": {"type": "object"}}
    text = {"type": "text", "text": "ok"}
    with mcp_peer.endpoint(mcp_peer.LEGACY) as peer:
        peer.answers["tools/list"] = lambda _: (200, {"result": {"tools": [tool]}})
        with contextlib.closing(mcp_client.MCPManager.start([peer.spec])) as manager:
            peer.answers["tools/call"] = lambda _: (404, b"")
            peer.answers["notifications/initialized"] = lambda _: (500, b"")
            with pytest.raises(mcp_rpc.MCPError, match="returned HTTP 500"):
                manager.call("mcp__s__t", {})
            del peer.answers["notifications/initialized"]
            peer.answers["tools/call"] = lambda _: (200, {"result": {"content": [text]}})
            assert manager.call("mcp__s__t", {})["content"] == [text]
    assert peer.methods[-6:] == [
        "tools/call",
        "initialize",
        "notifications/initialized",
        "initialize",
        "notifications/initialized",
        "tools/call",
    ]
