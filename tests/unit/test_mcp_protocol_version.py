# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""MCP protocol version negotiation, as the client and as `agent6 mcp serve`."""

from __future__ import annotations

import io
import json
import pathlib
import sys
import textwrap
import threading
from http import server
from typing import Any, override

import pytest

from agent6.config import model as config_model
from agent6.tools import mcp_client, mcp_http
from agent6.ui import mcp_server


def _stdio_server(answer: str, seen: pathlib.Path) -> tuple[str, ...]:
    """Return the argv of a stdio server that records `initialize` and answers `answer`."""
    script = textwrap.dedent(
        f"""
        import json, sys
        for line in sys.stdin:
            msg = json.loads(line)
            if "id" not in msg:
                continue
            if msg["method"] == "initialize":
                open({str(seen)!r}, "w").write(line)
                result = {{"protocolVersion": {answer!r}, "capabilities": {{}}}}
            else:
                result = {{"tools": [{{"name": "echo", "inputSchema": {{"type": "object"}}}}]}}
            print(json.dumps({{"jsonrpc": "2.0", "id": msg["id"], "result": result}}), flush=True)
        """
    )
    return (sys.executable, "-c", script)


@pytest.mark.parametrize("answer", ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"])
def test_the_client_asks_for_the_newest_version_and_accepts_any_it_speaks(
    tmp_path: pathlib.Path, answer: str
) -> None:
    """The client asks for 2025-11-25 and starts a server that answers any version it speaks.

    It asked for 2024-11-05 only, so a server that speaks 2025-11-25 alone refused it.
    """
    seen = tmp_path / "initialize.json"
    mgr = mcp_client.MCPManager.start(
        [
            mcp_client.MCPServerSpec(
                name="s",
                command=_stdio_server(answer, seen),
                startup_timeout_s=10.0,
                call_timeout_s=10.0,
            )
        ]
    )
    try:
        assert mgr.failures == ()
        assert [d.tool_name for d in mgr.descriptors()] == ["echo"]
    finally:
        mgr.close()
    assert json.loads(seen.read_text())["params"]["protocolVersion"] == "2025-11-25"


def test_a_server_answering_a_version_the_client_does_not_speak_fails_to_start(
    tmp_path: pathlib.Path,
) -> None:
    """The spec says a client that does not speak the answered version should disconnect.

    Accepting whatever came back let a run talk to a server in a protocol neither side agreed on.
    """
    mgr = mcp_client.MCPManager.start(
        [
            mcp_client.MCPServerSpec(
                name="s",
                command=_stdio_server("2099-01-01", tmp_path / "initialize.json"),
                startup_timeout_s=10.0,
                call_timeout_s=10.0,
            )
        ]
    )
    try:
        assert mgr.descriptors() == ()
        (failure,) = mgr.failures
        assert "answered protocol version '2099-01-01'" in failure.error
        assert "2025-11-25" in failure.error
    finally:
        mgr.close()


def test_the_http_client_sends_the_agreed_version_after_initialize() -> None:
    """Every request after `initialize` carries `MCP-Protocol-Version` with the agreed version.

    The header named 2024-11-05 on every request, `initialize` included, whatever the server
    answered.
    """
    seen: list[tuple[str, str | None]] = []

    class _Handler(server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            method = request.get("method", "")
            seen.append((method, self.headers.get("mcp-protocol-version")))
            if "id" not in request:
                self.send_response(202)
                self.end_headers()
                return
            if method == "initialize":
                result: dict[str, Any] = {"protocolVersion": "2025-06-18", "capabilities": {}}
            elif method == "tools/list":
                result = {"tools": [{"name": "t", "inputSchema": {"type": "object"}}]}
            else:
                result = {"content": []}
            body = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        @override
        def log_message(self, format: str, *args: Any) -> None:
            return

    httpd = server.HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_port}/mcp"
    mgr = mcp_client.MCPManager.start(
        [
            mcp_client.MCPServerSpec(
                name="s",
                command=(),
                startup_timeout_s=10.0,
                call_timeout_s=10.0,
                http=mcp_http.HttpTransport(name="s", url=url),
            )
        ]
    )
    try:
        mgr.call("mcp__s__t", {})
    finally:
        mgr.close()
        httpd.shutdown()
    assert seen == [
        ("server/discover", "2026-07-28"),
        ("initialize", None),
        ("notifications/initialized", "2025-06-18"),
        ("tools/list", "2025-06-18"),
        ("tools/call", "2025-06-18"),
    ]


@pytest.mark.parametrize(
    ("params", "answered"),
    [
        ({"protocolVersion": "2025-11-25"}, "2025-11-25"),
        ({"protocolVersion": "2025-06-18"}, "2025-06-18"),
        ({"protocolVersion": "2024-11-05"}, "2024-11-05"),
        ({"protocolVersion": "2099-01-01"}, "2025-11-25"),
        ({}, "2025-11-25"),
    ],
)
def test_mcp_serve_answers_the_clients_version_or_its_newest(
    tmp_path: pathlib.Path, params: dict[str, Any], answered: str
) -> None:
    """`mcp serve` answers the requested version when it speaks it, else its newest.

    It answered 2024-11-05 to every client, and a client speaking only 2025-11-25 disconnected.
    """
    request = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": params}
    out = io.BytesIO()
    mcp_server.MCPServer(
        root=tmp_path,
        config=config_model.Config.model_validate({}),
        isolation="none",
        stdin=io.BytesIO(json.dumps(request).encode() + b"\n"),
        stdout=out,
    ).serve()
    assert json.loads(out.getvalue())["result"]["protocolVersion"] == answered


def test_a_failed_handshake_after_session_expiry_sends_nothing_unnegotiated() -> None:
    """After a re-handshake fails, the server stays unusable until one succeeds.

    The failed handshake failed only the call that triggered it: the next `tools/call` went out
    with no session and no negotiated version.
    """
    seen: list[tuple[str, str | None]] = []
    initializes: list[int] = []

    class _Handler(server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            method = request.get("method", "")
            seen.append((method, self.headers.get("mcp-protocol-version")))
            if "id" not in request:
                self.send_response(202)
                self.end_headers()
                return
            if method == "tools/call" and self.headers.get("mcp-session-id") == "s1":
                self.send_response(404)  # the session expired
                self.end_headers()
                return
            if method == "initialize":
                initializes.append(1)
                version = "2025-11-25" if len(initializes) == 1 else "2099-01-01"
                result: dict[str, Any] = {"protocolVersion": version, "capabilities": {}}
            elif method == "tools/list":
                result = {"tools": [{"name": "t", "inputSchema": {"type": "object"}}]}
            else:
                result = {"content": []}
            body = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            if method == "initialize" and len(initializes) == 1:
                self.send_header("mcp-session-id", "s1")
            self.end_headers()
            self.wfile.write(body)

        @override
        def log_message(self, format: str, *args: Any) -> None:
            return

    httpd = server.HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_port}/mcp"
    spec = mcp_client.MCPServerSpec(
        name="s",
        command=(),
        startup_timeout_s=10.0,
        call_timeout_s=10.0,
        http=mcp_http.HttpTransport(name="s", url=url),
    )
    mgr = mcp_client.MCPManager.start([spec])
    try:
        for _ in range(2):
            with pytest.raises(mcp_client.MCPError, match="2099-01-01"):
                mgr.call("mcp__s__t", {})
    finally:
        mgr.close()
        httpd.shutdown()
    calls = [version for method, version in seen if method == "tools/call"]
    assert calls == ["2025-11-25"], seen
