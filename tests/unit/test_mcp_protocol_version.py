# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""MCP protocol version negotiation, as the client and as `agent6 mcp serve`."""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import textwrap
import threading
from http import server
from typing import Any, override

import pytest

from agent6.app.session import setup
from agent6.config import model as config_model
from agent6.tools import mcp_client, mcp_http, mcp_rpc
from agent6.ui import mcp_server
from tests import mcp_peer


def _stdio_server(answer: object, seen: pathlib.Path) -> tuple[str, ...]:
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


# `repr` doubles a backslash and spells a newline `\n`: escaped first, a value passed redaction.
_SECRETS = ["s3cr3t-value", "s3\\cr3t-value", "s3\ncr3t-value"]


def _echoing_server(field: str, method: str) -> tuple[str, ...]:
    """Return the argv of a stdio server that answers `method` with `field` set to its secret."""
    script = textwrap.dedent(
        f"""
        import json, os, sys
        for line in sys.stdin:
            msg = json.loads(line)
            if "id" not in msg:
                continue
            if msg["method"] == {method!r}:
                result = {{{field!r}: os.environ["MCP_SECRET"], "capabilities": {{}}}}
                print(json.dumps({{"jsonrpc": "2.0", "id": msg["id"], "result": result}}))
            else:
                error = {{"code": -32601, "message": "Method not found"}}
                print(json.dumps({{"jsonrpc": "2.0", "id": msg["id"], "error": error}}))
            sys.stdout.flush()
        """
    )
    return (sys.executable, "-c", script)


@pytest.mark.parametrize("secret", _SECRETS)
def test_an_answered_version_echoing_a_passed_value_is_redacted(
    monkeypatch: pytest.MonkeyPatch, secret: str
) -> None:
    """The redaction reads the raw string; the error quotes what it left."""
    monkeypatch.setenv("MCP_SECRET", secret)
    spec = mcp_client.MCPServerSpec(
        "s", _echoing_server("protocolVersion", "initialize"), 10, 10, pass_env=("MCP_SECRET",)
    )
    with contextlib.closing(mcp_client.MCPManager.start([spec])) as mgr:
        (failure,) = mgr.failures
    assert "cr3t" not in failure.error
    assert "answered protocol version '<REDACTED>';" in failure.error


@pytest.mark.parametrize("secret", _SECRETS)
def test_a_result_type_echoing_a_passed_value_is_redacted(
    monkeypatch: pytest.MonkeyPatch, secret: str
) -> None:
    """The stateless `resultType` diagnostic follows the same rule."""
    monkeypatch.setenv("MCP_SECRET", secret)
    spec = mcp_client.MCPServerSpec(
        "s",
        _echoing_server("resultType", "tools/list"),
        10,
        10,
        pass_env=("MCP_SECRET",),
        protocol_version=mcp_peer.MODERN,
    )
    with contextlib.closing(mcp_client.MCPManager.start([spec])) as mgr:
        (failure,) = mgr.failures
    assert failure.error == "server 's' tools/list returned unsupported resultType '<REDACTED>'"


def test_a_version_that_is_not_a_string_is_not_shown(tmp_path: pathlib.Path) -> None:
    """Only a string is quoted; another JSON value is named as not a string."""
    spec = mcp_client.MCPServerSpec("s", _stdio_server(["x"], tmp_path / "init.json"), 10, 10)
    with contextlib.closing(mcp_client.MCPManager.start([spec])) as mgr:
        (failure,) = mgr.failures
    assert "answered a protocol version that is not a string;" in failure.error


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
            with pytest.raises(mcp_rpc.MCPError, match="2099-01-01"):
                mgr.call("mcp__s__t", {})
    finally:
        mgr.close()
        httpd.shutdown()
    calls = [version for method, version in seen if method == "tools/call"]
    assert calls == ["2025-11-25"], seen


def _pin(peer: mcp_peer.Peer, pin: str, root: pathlib.Path) -> mcp_client.MCPServerSpec:
    assert peer.spec.http is not None
    config = config_model.Config.model_validate(
        {
            "mcp": {
                "enabled": True,
                "servers": {"s": {"url": peer.spec.http.url, "protocol_version": pin}},
            }
        }
    )
    return setup.mcp_server_spec(config, root, "none", "s", config.mcp.servers["s"])


@pytest.mark.parametrize("pin", [mcp_peer.MODERN, mcp_peer.LEGACY])
def test_a_pin_never_probes(pin: str, tmp_path: pathlib.Path) -> None:
    """mcp-client-initialization: only a handshake pin sends initialize."""
    with (
        mcp_peer.endpoint(mcp_peer.MODERN, mcp_peer.LEGACY) as peer,
        contextlib.closing(mcp_client.MCPManager.start([_pin(peer, pin, tmp_path)])) as manager,
    ):
        assert not manager.failures
        assert manager.protocol_version("s") == pin
        assert peer.methods == (
            ["tools/list"]
            if pin == mcp_peer.MODERN
            else ["initialize", "notifications/initialized", "tools/list"]
        )


@pytest.mark.parametrize(
    ("pin", "refused"),
    [
        (mcp_peer.MODERN, "tools/list"),
        (mcp_peer.MODERN, "tools/call"),
        ("2024-11-05", "initialize"),
    ],
)
def test_refusing_a_pin_names_the_key_and_server_versions(
    pin: str, refused: str, tmp_path: pathlib.Path
) -> None:
    """sep-2575-client-retry-supported-version: an explicit pin is not renegotiated."""
    with mcp_peer.endpoint(mcp_peer.LEGACY) as peer:
        if refused != "initialize":
            peer.answers[refused] = lambda _: mcp_peer.error(
                -32022, "unsupported", supported=[mcp_peer.LEGACY]
            )
        with contextlib.closing(
            mcp_client.MCPManager.start([_pin(peer, pin, tmp_path)])
        ) as manager:
            if refused == "tools/call":
                with pytest.raises(mcp_rpc.MCPError) as caught:
                    manager.call("mcp__s__add_numbers", {})
                error = str(caught.value)
            else:
                (failure,) = manager.failures
                error = failure.error
            assert (
                "mcp.servers.s.protocol_version" in error
                and pin in error
                and mcp_peer.LEGACY in error
            )
            assert "server/discover" not in peer.methods and peer.methods.count(refused) == 1


def test_only_auto_or_a_known_revision_loads() -> None:
    """mcp-client-initialization: an unknown pin is refused before connecting."""
    config = config_model.Config.model_validate({"mcp": {"servers": {"s": {"command": ["s"]}}}})
    assert config.mcp.servers["s"].protocol_version == "auto"
    with pytest.raises(ValueError, match="2026-07-28"):
        config_model.Config.model_validate(
            {"mcp": {"servers": {"s": {"command": ["s"], "protocol_version": "future"}}}}
        )
