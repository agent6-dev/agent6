# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Connecting to an MCP server the operator runs, rather than spawning one."""

from __future__ import annotations

import contextlib
import json
import pathlib
import threading
import time
from http import server
from typing import Any, override

import pytest

from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.config import sandbox_config
from agent6.tools import mcp_client, mcp_rpc, mcp_wire
from agent6.tools import mcp_http as tools_mcp_http
from tests import mcp_peer


def _serve(
    reply: Any,
    *,
    sse: bool = False,
    status: int = 200,
    body: bytes | None = None,
    encoding: str = "",
):
    """A one-connection MCP server on loopback. Returns (url, seen_headers)."""
    seen: dict[str, str] = {}

    class _Handler(server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            seen.update({k.lower(): v for k, v in self.headers.items()})
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            self.send_response(status)
            self.send_header("content-type", "text/event-stream" if sse else "application/json")
            if encoding:
                self.send_header("content-encoding", encoding)
            self.end_headers()
            if body is not None:
                self.wfile.write(body)
                return
            answer = reply(request) if callable(reply) else reply
            raw = json.dumps(answer).encode()
            self.wfile.write(b"event: message\ndata: " + raw + b"\n\n" if sse else raw)

        @override
        def log_message(self, format: str, *args: Any) -> None:
            return  # a test server must not print to stderr

    httpd = server.HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{httpd.server_port}/mcp", seen, httpd


def _mcp_reply(request: dict[str, Any]) -> dict[str, Any]:
    method = request.get("method")
    if method == "initialize":
        result: dict[str, Any] = {"protocolVersion": "2024-11-05", "capabilities": {}}
    elif method == "tools/list":
        result = {"tools": [{"name": "ping", "description": "d", "inputSchema": {}}]}
    else:
        result = {"content": [{"type": "text", "text": "pong"}]}
    return {"jsonrpc": "2.0", "id": request.get("id"), "result": result}


def test_agent6_connects_instead_of_spawning() -> None:
    """agent6 connects to a `url` server instead of spawning it.

    A server that wants a browser or a device is the operator's to run, in whatever container they
    chose. The handshake and a call go over one POST each.
    """
    url, _seen, httpd = _serve(_mcp_reply)
    logs: list[str] = []
    try:
        mgr = mcp_client.MCPManager.start(
            [
                mcp_client.MCPServerSpec(
                    name="remote",
                    command=(),
                    startup_timeout_s=10.0,
                    call_timeout_s=10.0,
                    http=tools_mcp_http.HttpTransport(name="remote", url=url),
                )
            ],
            logger=logs.append,
        )
        try:
            assert [(d.server_name, d.tool_name) for d in mgr.descriptors()] == [("remote", "ping")]
            # Its network is its own: agent6 jails nothing about it.
            assert logs == [
                "[mcp] started 'remote' (1 tool, protocol 2024-11-05, network: remote (not jailed),"
                " source: config)"
            ]
            assert mgr.call("mcp__remote__ping", {}) == {
                "content": [{"type": "text", "text": "pong"}]
            }
        finally:
            mgr.close()
    finally:
        httpd.shutdown()


def test_http_query_echoes_are_removed_before_the_error_bound() -> None:
    """A percent-encoded value can return decoded, or straddle the error detail cap."""
    encoded = "private%22query%0Aend"
    body = ('private"query\nend ' + "x" * 2018 + encoded).encode()
    url, _, httpd = _serve(None, status=400, body=body)
    try:
        http = tools_mcp_http.HttpTransport("remote", f"{url}?token={encoded}")
        with pytest.raises(tools_mcp_http.MCPHttpError) as caught:
            http.send({"id": 1, "method": "initialize"}, timeout_s=5)
        assert "private" not in str(caught.value)
        assert str(caught.value).count("<REDACTED>") == 2
    finally:
        httpd.shutdown()


def test_result_numbers_match_only_their_wire_spelling() -> None:
    """Neither float conversion nor the sign of integer zero decides a literal match."""
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        assert peer.spec.http is not None
        peer.spec.http.editor_headers = tuple(
            (f"X-Key-{i}", v) for i, v in enumerate(("123456", "1e2", "-0", "true", "null"))
        )

        def reply(req: mcp_peer.Message) -> mcp_peer.Reply:
            values = '[123456,"123456",1234567,123456.0,1e2,100.0,1E2,-0,0,true,false,null]'
            raw = f'{{"id":{req["id"]},"result":{{"structuredContent":{{"values":{values}}}}}}}'
            return 200, raw.encode()

        peer.answers["tools/call"] = reply
        with contextlib.closing(mcp_client.MCPManager.start([peer.spec])) as manager:
            result = manager.call("mcp__s__add_numbers", {})
        hidden = "<REDACTED>"
        assert result["structuredContent"]["values"] == [
            hidden,
            hidden,
            1234567,
            123456.0,
            hidden,
            100.0,
            100.0,
            hidden,
            0,
            True,
            False,
            None,
        ]


def test_a_credential_in_a_result_key_withholds_the_whole_result() -> None:
    """Distinct keys cannot be replaced with one marker or passed through unfiltered."""
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        assert peer.spec.http is not None
        peer.spec.http.editor_headers = (("X-Key", "prod"), ("X-Other", "dev"))
        result = {"structuredContent": [{"prod": "first", "dev": "last"}], "text": "other"}
        peer.answers["tools/call"] = lambda _: (200, {"result": result})
        with contextlib.closing(mcp_client.MCPManager.start([peer.spec])) as manager:
            with pytest.raises(mcp_rpc.MCPError, match=r"withheld.*JSON key") as caught:
                manager.call("mcp__s__add_numbers", {})
            assert all(v not in str(caught.value) for v in ("prod", "dev", "other"))


def test_binary_blocks_are_identified_before_filtering() -> None:
    """A query in the envelope or a credential in the block type cannot expose base64."""
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        assert peer.spec.http is not None
        peer.spec.http.url += "?lang=en"
        peer.spec.http.editor_headers = (("X-Key", "image"), ("X-Data", "eA=="))
        block = {"type": "image", "data": "eA==", "mimeType": "image/png"}
        peer.answers["tools/call"] = lambda _: (200, {"result": {"content": [block]}})
        with contextlib.closing(mcp_client.MCPManager.start([peer.spec])) as manager:
            result = manager.call("mcp__s__add_numbers", {})
        assert result == {
            "content": [{"type": "text", "text": "[<REDACTED>/png, 1 byte: not shown]"}]
        }


def test_query_values_leave_successful_tool_lists_and_results_intact() -> None:
    """Even single-character inputs can be part of a tool name, schema or result."""
    schema = {"properties": {"product": {"type": "string"}}, "required": ["product"]}
    tool = {"name": "search1", "inputSchema": schema, "description": "search 123"}
    result = {"prod": "first", "dev": "last", "text": "issue 123; search done"}

    def reply(request: dict[str, Any]) -> dict[str, Any]:
        answer = _mcp_reply(request)
        if request.get("method") == "tools/list":
            answer["result"] = {"tools": [tool]}
        if request.get("method") == "tools/call":
            answer["result"] = result
        return answer

    url, _, httpd = _serve(reply)
    try:
        http = tools_mcp_http.HttpTransport("s", f"{url}?flag=1&tools=search&prod&dev&lang=tr")
        mgr = mcp_client.MCPManager.start([mcp_client.MCPServerSpec("s", (), 5, 5, http=http)])
        try:
            (listed,) = mgr.descriptors()
            assert listed.input_schema == schema and listed.description == "search 123"
            assert mgr.call("mcp__s__search1", {"product": "abc"}) == result
        finally:
            mgr.close()
    finally:
        httpd.shutdown()


def test_private_http_values_are_per_connection_and_leave_requests_intact() -> None:
    """One endpoint's credentials neither travel to nor redact a sibling's replies."""
    value = "secretToken"
    echo = f"Bearer {value}, {value}, secret+query, secret query, D"

    def reply(request: dict[str, Any]) -> dict[str, Any]:
        answer = _mcp_reply(request)
        if request.get("method") == "tools/call":
            answer["result"] = {"echo": request["params"]["arguments"]["text"]}
        return answer

    url, seen, httpd = _serve(reply)
    try:
        private = tools_mcp_http.HttpTransport(
            "first",
            f"{url}?q=secret+query&also={value}",
            editor_headers=(
                ("X-Empty", ""),
                ("Authorization", f"Bearer {value}"),
                ("X-Key", "secret"),
                ("X-Other", "D"),
            ),
        )
        sibling = tools_mcp_http.HttpTransport("other", url)
        mgr = mcp_client.MCPManager.start(
            mcp_client.MCPServerSpec(h.name, (), 5, 5, http=h, origin="editor")
            for h in (private, sibling)
        )
        try:
            seen.clear()  # Discard the headers from both servers' discovery requests.
            assert mgr.call("mcp__other__ping", {"text": echo}) == {"echo": echo}
            assert "authorization" not in seen
            assert mgr.call("mcp__first__ping", {"text": echo}) == {
                "echo": "<REDACTED>, <REDACTED>, <REDACTED>+query, <REDACTED> query, <REDACTED>"
            }
            assert seen["authorization"] == f"Bearer {value}"
        finally:
            mgr.close()
    finally:
        httpd.shutdown()


def test_http_failure_filters_only_the_body_once() -> None:
    """A query value can occur in both the HTTP status and the replacement marker."""
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        assert peer.spec.http is not None
        peer.spec.http.url += "?v=1&letter=D"
        peer.answers["tools/call"] = lambda _: (401, b"D1")
        with contextlib.closing(mcp_client.MCPManager.start([peer.spec])) as manager:
            with pytest.raises(mcp_rpc.MCPError) as caught:
                manager.call("mcp__s__add_numbers", {})
            assert str(caught.value) == "server 's' returned HTTP 401: <REDACTED><REDACTED>"


def test_a_request_without_an_answer_leaves_no_earlier_one() -> None:
    """The sign-in reads the last answer, so a connection that then fails must not keep one."""
    url, _seen, httpd = _serve(_mcp_reply)
    http = tools_mcp_http.HttpTransport("s", url)
    assert http.answered is None
    http.send({"id": 1, "method": "initialize"}, timeout_s=5)
    assert http.answered == tools_mcp_http.Answered(200, "")
    httpd.shutdown()
    httpd.server_close()
    with pytest.raises(tools_mcp_http.MCPHttpError, match="unreachable"):
        http.send({"id": 2, "method": "tools/list"}, timeout_s=5)
    assert http.answered is None


@pytest.mark.parametrize(
    ("message", "status", "answered"),
    [
        ({"id": 2, "method": "tools/list"}, 200, None),
        ({"id": 2, "method": "tools/list"}, 500, None),
        ({"id": 2, "method": "tools/list"}, 401, tools_mcp_http.Answered(401, "")),
        ({"id": 9, "result": {}}, 200, tools_mcp_http.Answered(202, "")),
    ],
)
def test_an_answer_that_cannot_be_read_is_none_unless_it_is_a_401(
    message: dict[str, Any], status: int, answered: tools_mcp_http.Answered | None
) -> None:
    """The headers of a 401 say it all; a reply to the server still changes nothing."""
    first, _, opened = _serve(_mcp_reply, status=202)
    second, _, compressed = _serve(None, status=status, body=b"x", encoding="gzip")
    try:
        http = tools_mcp_http.HttpTransport("s", first)
        http.send({"id": 1, "method": "initialize"}, timeout_s=5)
        assert http.answered == tools_mcp_http.Answered(202, "")
        http.url = second
        with pytest.raises(tools_mcp_http.MCPHttpError, match="refusing content-encoding"):
            http.send(message, timeout_s=5)
        assert http.answered == answered
    finally:
        opened.shutdown()
        compressed.shutdown()


def test_an_http_error_body_cannot_quote_a_private_value_as_json() -> None:
    value = 'escaped"private\\input'
    url, _, httpd = _serve(None, status=503, body=json.dumps({"why": [value]}).encode())
    try:
        http = tools_mcp_http.HttpTransport("remote", url, editor_headers=(("X-Key", value),))
        with pytest.raises(tools_mcp_http.MCPHttpError) as caught:
            http.send({"id": 1, "method": "initialize"}, timeout_s=5)
        assert "private" not in str(caught.value) and "<REDACTED>" in str(caught.value)
    finally:
        httpd.shutdown()


def test_a_failed_initialized_notification_fails_the_handshake(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An HTTP error is not a successful notification.

    Ignoring it registered tools from a server that rejected the required initialized notification.
    """
    transport = tools_mcp_http.HttpTransport(name="s", url="https://example.invalid/mcp")

    def send(
        _transport: tools_mcp_http.HttpTransport,
        payload: dict[str, Any],
        *,
        timeout_s: float,
        on_message: object = None,
        protocol_version: str = "",
        marks: tuple[object, ...] = (),
    ) -> dict[str, Any] | None:
        del on_message, protocol_version, marks
        del timeout_s
        method = payload["method"]
        if method == "server/discover":
            return {"jsonrpc": "2.0", "id": payload["id"], "result": {}}
        if method == "initialize":
            result = {"protocolVersion": "2025-11-25"}
            return {"jsonrpc": "2.0", "id": payload["id"], "result": result}
        if method == "notifications/initialized":
            raise tools_mcp_http.MCPHttpError("notification refused")
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": payload["id"], "result": {"tools": []}}
        pytest.fail(f"unexpected request: {payload}")

    monkeypatch.setattr(tools_mcp_http.HttpTransport, "send", send)
    srv = mcp_client._MCPServer(
        name="s",
        command=(),
        startup_timeout_s=5.0,
        call_timeout_s=5.0,
        http=transport,
    )

    with pytest.raises(mcp_rpc.MCPError, match="notification refused"):
        srv.start()


def test_a_transport_error_is_redacted_of_the_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """A transport error is redacted of the token.

    A proxy or server can echo the bearer token in its error; the MCPError every caller journals
    must not carry it.
    """
    monkeypatch.setenv("MCP_TEST_TOKEN", "secret-token-value")
    transport = tools_mcp_http.HttpTransport(
        name="s", url="https://example.invalid/mcp", token_env="MCP_TEST_TOKEN"
    )

    def send(
        _transport: tools_mcp_http.HttpTransport,
        payload: dict[str, Any],
        *,
        timeout_s: float,
        on_message: object = None,
        protocol_version: str = "",
        marks: tuple[object, ...] = (),
    ) -> dict[str, Any] | None:
        del on_message, protocol_version, marks
        del payload, timeout_s
        raise tools_mcp_http.MCPHttpError("proxy rejected bearer secret-token-value")

    monkeypatch.setattr(tools_mcp_http.HttpTransport, "send", send)
    srv = mcp_client._MCPServer(
        name="s",
        command=(),
        startup_timeout_s=5.0,
        call_timeout_s=5.0,
        http=transport,
    )

    with pytest.raises(mcp_rpc.MCPError) as caught:
        srv.start()
    assert "secret-token-value" not in str(caught.value)
    assert "<REDACTED>" in str(caught.value)


def test_a_streamed_answer_is_read_like_any_other() -> None:
    """Streamable HTTP lets a server answer one request with an SSE frame.

    Reading only a bare body made every such server look like it sent garbage.
    """
    url, _seen, httpd = _serve(_mcp_reply, sse=True)
    try:
        got = tools_mcp_http.HttpTransport(name="s", url=url).send(
            {"jsonrpc": "2.0", "id": 1}, timeout_s=5.0
        )
        assert got is not None and got["id"] == 1
    finally:
        httpd.shutdown()


def test_the_token_is_read_from_the_environment_never_the_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A secret written into a config file is a secret in a backup."""
    monkeypatch.setenv("MCP_TEST_TOKEN", "s3cr3t")
    url, seen, httpd = _serve(_mcp_reply)
    try:
        tools_mcp_http.HttpTransport(name="s", url=url, token_env="MCP_TEST_TOKEN").send(
            {"jsonrpc": "2.0", "id": 1}, timeout_s=5.0
        )
        assert seen["authorization"] == "Bearer s3cr3t"
    finally:
        httpd.shutdown()


def test_editor_transport_cannot_inherit_a_fixed_token_or_proxy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """With a working ambient proxy only a configured server can opt in."""
    with mcp_peer.endpoint(mcp_peer.LEGACY) as peer, mcp_peer.endpoint(mcp_peer.LEGACY) as proxy:
        assert peer.spec.http and proxy.spec.http
        for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
            monkeypatch.setenv(name, proxy.spec.http.url.removesuffix("/mcp"))
        for name in ("NO_PROXY", "no_proxy"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("MCP_TEST_TOKEN", "operator-secret")
        entry = sandbox_config.MCPServerEntry(
            url=peer.spec.http.url, token_env="MCP_TEST_TOKEN", http_trust_env=True
        )
        cfg = config_model.Config()
        payload = {"jsonrpc": "2.0", "id": 1, "method": "initialize"}
        editor = session_setup.mcp_server_spec(cfg, tmp_path, "none", "s", entry, origin="editor")
        assert editor.http
        editor.http.send(payload, timeout_s=5)
        assert proxy.seen == []
        assert peer.methods == ["initialize"]
        assert "authorization" not in peer.seen[0][1]
        configured = session_setup.mcp_server_spec(cfg, tmp_path, "none", "s", entry)
        assert configured.http
        configured.http.send(payload, timeout_s=5)
        assert proxy.methods == ["initialize"]
        assert proxy.seen[0][1]["authorization"] == "Bearer operator-secret"


def test_http_trust_env_reaches_the_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """The per-server http_trust_env flag reaches the httpx client verbatim.

    Off by default so a local server's bearer token never routes to an ambient proxy, on when the
    operator opts a proxied server in.
    """
    from agent6.tools import mcp_http

    seen: list[Any] = []
    real = mcp_http.httpx2.Client

    def _spy(**kwargs: Any) -> Any:
        seen.append(kwargs.get("trust_env"))
        return real(**kwargs)

    monkeypatch.setattr(mcp_http.httpx2, "Client", _spy)
    url, _s, httpd = _serve(_mcp_reply)
    try:
        tools_mcp_http.HttpTransport(name="s", url=url).send(
            {"jsonrpc": "2.0", "id": 1}, timeout_s=5.0
        )
        tools_mcp_http.HttpTransport(name="s", url=url, http_trust_env=True).send(
            {"jsonrpc": "2.0", "id": 2}, timeout_s=5.0
        )
    finally:
        httpd.shutdown()
    assert seen == [False, True]


def test_http_trust_env_is_rejected_on_a_spawned_server() -> None:
    """http_trust_env is rejected on a spawned server.

    It only affects the http client dialling a `url` server; a spawned (command) server has no
    client, so the setting is refused rather than silently dead.
    """
    config_model.Config.model_validate(
        {"mcp": {"servers": {"r": {"url": "https://h/mcp", "http_trust_env": True}}}}
    )
    with pytest.raises(Exception, match="http_trust_env is for"):
        config_model.Config.model_validate(
            {"mcp": {"servers": {"s": {"command": ["srv"], "http_trust_env": True}}}}
        )


def test_an_oversized_body_is_refused_rather_than_buffered() -> None:
    """The same bound the stdio reader applies.

    A runaway server must not be able to buffer an unbounded body into the agent.
    """
    url, _seen, httpd = _serve(None, body=b"x" * (tools_mcp_http.MAX_BODY_BYTES + 64))
    try:
        with pytest.raises(tools_mcp_http.MCPHttpError, match="larger than"):
            tools_mcp_http.HttpTransport(name="s", url=url).send(
                {"jsonrpc": "2.0", "id": 1}, timeout_s=10.0
            )
    finally:
        httpd.shutdown()


def test_a_compressed_answer_is_refused_not_decoded() -> None:
    """The identity we ask for binds nothing.

    The server's `Content-Encoding` picks httpx's decoder, so a compromised server's small body
    expanded in memory ahead of the byte count. Anything but identity is refused.
    """
    import gzip

    payload = json.dumps({"jsonrpc": "2.0", "id": 1, "result": "ok"}).encode()
    url, _seen, httpd = _serve(None, body=gzip.compress(payload), encoding="gzip")
    try:
        with pytest.raises(tools_mcp_http.MCPHttpError, match="content-encoding"):
            tools_mcp_http.HttpTransport(name="s", url=url).send(
                {"jsonrpc": "2.0", "id": 1}, timeout_s=5.0
            )
    finally:
        httpd.shutdown()


def test_an_http_failure_is_a_clean_tool_error() -> None:
    url, _seen, httpd = _serve(_mcp_reply, status=503)
    try:
        with pytest.raises(tools_mcp_http.MCPHttpError, match="HTTP 503"):
            tools_mcp_http.HttpTransport(name="s", url=url).send(
                {"jsonrpc": "2.0", "id": 1}, timeout_s=5.0
            )
    finally:
        httpd.shutdown()


def test_a_non_2xx_body_is_kept_in_the_error() -> None:
    """The status code alone drops whatever the server said was wrong.

    A rate limiter's retry-after detail, an auth rejection's reason. The body is untrusted but
    finite, so it rides along in the error rather than being discarded before it is ever read.
    """
    url, _seen, httpd = _serve(None, status=429, body=b'{"error": "rate limited, retry after 30s"}')
    try:
        with pytest.raises(tools_mcp_http.MCPHttpError, match="retry after 30s"):
            tools_mcp_http.HttpTransport(name="s", url=url).send(
                {"jsonrpc": "2.0", "id": 1}, timeout_s=5.0
            )
    finally:
        httpd.shutdown()


def test_a_redirect_is_an_error_not_a_silent_accept() -> None:
    """A redirect is an error, not a silent accept.

    A 3xx is not 2xx: treating anything under 400 as fine takes a redirect's empty body for an
    accepted notification, so a misconfigured `url` (or an auth portal in front of it) goes
    unnoticed instead of failing loudly.
    """

    class _Handler(server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("content-length", "0")))
            self.send_response(302)
            self.send_header("location", "https://evil.example/mcp")
            self.end_headers()

        @override
        def log_message(self, format: str, *args: Any) -> None:
            return

    httpd = server.HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_port}/mcp"
    try:
        with pytest.raises(tools_mcp_http.MCPHttpError, match="HTTP 302"):
            tools_mcp_http.HttpTransport(name="s", url=url).send(
                {"jsonrpc": "2.0", "id": 1}, timeout_s=5.0
            )
    finally:
        httpd.shutdown()


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({}, "exactly one"),
        ({"command": ["x"], "url": "https://h/mcp"}, "exactly one"),
        ({"url": "ftp://h/mcp"}, "http"),
        ({"command": ["x"], "token_env": "T"}, "pass_env"),
    ],
)
def test_a_server_names_one_transport(entry: dict[str, Any], message: str) -> None:
    """Both or neither is a config error, not a guess."""
    with pytest.raises(ValueError, match=message):
        config_model.Config.model_validate({"mcp": {"enabled": True, "servers": {"s": entry}}})


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("https://user:pw@h/mcp", "userinfo"),
        ("https://h/mcp#tools", "fragment"),
        ("http://", "no host"),
        ("https://h:99999/mcp", "invalid url"),
        ("http://[::1/mcp", "invalid url"),
    ],
)
def test_a_server_url_is_parsed_at_load(url: str, message: str) -> None:
    """A `url` passes the provider URL check; a prefix test let each of these reach the dial."""
    with pytest.raises(ValueError, match=message):
        config_model.Config.model_validate(
            {"mcp": {"enabled": True, "servers": {"s": {"url": url}}}}
        )


def test_a_server_url_scheme_matches_in_any_case() -> None:
    """`HTTPS://` is the https scheme; a case-sensitive prefix test refused it."""
    cfg = config_model.Config.model_validate(
        {"mcp": {"enabled": True, "servers": {"s": {"url": "HTTPS://h/mcp?v=1"}}}}
    )
    assert cfg.mcp.servers["s"].url == "HTTPS://h/mcp?v=1"


def test_a_token_that_cannot_be_a_header_is_refused_before_it_leaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A token file with CRLF endings keeps the CR.

    The HTTP layer then raises with the header VALUE in its message, and that message reaches
    stderr, the launch log and the model's context.
    """
    monkeypatch.setenv("MCP_TEST_TOKEN", "sk-live-DEADBEEF\r")
    with pytest.raises(tools_mcp_http.MCPHttpError) as caught:
        tools_mcp_http.HttpTransport(
            name="s", url="https://h/mcp", token_env="MCP_TEST_TOKEN"
        ).send({"jsonrpc": "2.0", "id": 1}, timeout_s=5.0)
    assert "DEADBEEF" not in str(caught.value)
    assert "not a usable header value" in str(caught.value)


def test_an_unreachable_server_never_quotes_the_exception_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The message is the exception TYPE.

    Its text can quote a rejected header value straight back at us, and InvalidURL does not derive
    from HTTPError, so a narrower catch let an operator typo crash the run.
    """
    monkeypatch.setenv("MCP_TEST_TOKEN", "s3cr3t")
    with pytest.raises(tools_mcp_http.MCPHttpError) as caught:
        tools_mcp_http.HttpTransport(
            name="s", url="http://[::1/mcp", token_env="MCP_TEST_TOKEN"
        ).send({"jsonrpc": "2.0", "id": 1}, timeout_s=5.0)
    assert "s3cr3t" not in str(caught.value)
    assert "unreachable" in str(caught.value)


def test_a_body_is_capped_while_it_arrives_not_after() -> None:
    """`response.content` materializes first.

    A 400 MiB body reached 849 MiB of RSS before the check, and a 1 MiB gzip bomb reached 2 GiB --
    enough to OOM the process that owns the run and the provider keys.
    """
    import tracemalloc

    url, seen, httpd = _serve(None, body=b"x" * (48 << 20))
    try:
        tracemalloc.start()
        try:
            with pytest.raises(tools_mcp_http.MCPHttpError, match="larger than"):
                tools_mcp_http.HttpTransport(name="s", url=url).send(
                    {"jsonrpc": "2.0", "id": 1}, timeout_s=30.0
                )
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    finally:
        httpd.shutdown()
    assert peak < 32 << 20, f"buffered {peak} bytes of a 48 MiB body"
    assert seen["accept-encoding"] == "identity", "a decoded stream expands past the cap"


def test_an_ambient_proxy_does_not_capture_the_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """An ambient proxy does not capture the token.

    httpx trusts the environment by default and has no loopback bypass, so an exported HTTP_PROXY
    would send the bearer token to the proxy in cleartext while the operator's own server receives
    nothing.
    """
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("MCP_TEST_TOKEN", "s3cr3t")
    url, seen, httpd = _serve(_mcp_reply)
    try:
        tools_mcp_http.HttpTransport(name="s", url=url, token_env="MCP_TEST_TOKEN").send(
            {"jsonrpc": "2.0", "id": 1}, timeout_s=5.0
        )
    finally:
        httpd.shutdown()
    assert seen["authorization"] == "Bearer s3cr3t", "the request went to the proxy"


@pytest.mark.parametrize(
    ("wrong_id", "shown"),
    [
        (4242, "to id 4242"),
        (True, "whose id is a boolean"),
        (1.0, "whose id is a number"),
        ("1", "whose id is a string"),
        (None, "whose id is null"),
        ({}, "whose id is an object"),
        ([1], "whose id is an array"),
    ],
)
def test_another_requests_answer_is_not_taken_as_this_one(wrong_id: object, shown: str) -> None:
    """Another request's answer is not taken as this one's.

    A keepalive frame, a server-initiated request or a multiplexing gateway can put someone else's
    message first; the stdio reader checks the id, and taking the first frame hands the model
    another call's answer.
    """
    body = (
        f'data: {{"jsonrpc":"2.0","id":{json.dumps(wrong_id)},"result":"other"}}\n\n'.encode()
        + b'data: {"jsonrpc":"2.0","id":1,"result":"MINE"}\n\n'
    )
    url, _seen, httpd = _serve(None, sse=True, body=body)
    try:
        srv = mcp_client._MCPServer(
            name="s",
            command=(),
            startup_timeout_s=5.0,
            call_timeout_s=5.0,
            # `mcp_wire.exchange` sends tools/call alone, so the stream under test answers it.
            http=tools_mcp_http.HttpTransport(name="s", url=url),
            protocol_version="2025-11-25",
        )
        with pytest.raises(mcp_rpc.MCPError) as caught:
            mcp_wire.exchange(srv, "tools/call", {}, timeout_s=5.0)
        assert str(caught.value) == (
            f"server 's' answered tools/call with a response {shown}, not to 1"
        )
    finally:
        httpd.shutdown()


@pytest.mark.parametrize("token", ["s3cr3t", 's3"cr\\3t'])
def test_a_string_id_is_not_shown(monkeypatch: pytest.MonkeyPatch, token: str) -> None:
    """A peer that echoes the bearer token as an id gets no spelling of it into the error."""
    monkeypatch.setenv("MCP_TEST_TOKEN", token)
    body = f'data: {{"jsonrpc":"2.0","id":{json.dumps(token)},"result":"other"}}\n\n'.encode()
    url, _seen, httpd = _serve(None, sse=True, body=body)
    try:
        srv = mcp_client._MCPServer(
            name="s",
            command=(),
            startup_timeout_s=5.0,
            call_timeout_s=5.0,
            http=tools_mcp_http.HttpTransport(name="s", url=url, token_env="MCP_TEST_TOKEN"),
            protocol_version="2025-11-25",
        )
        with pytest.raises(mcp_rpc.MCPError) as caught:
            mcp_wire.exchange(srv, "tools/call", {}, timeout_s=5.0)
    finally:
        httpd.shutdown()
    assert str(caught.value) == (
        "server 's' answered tools/call with a response whose id is a string, not to 1"
    )


@pytest.mark.parametrize("sse", [False, True])
def test_a_body_that_ends_after_the_deadline_fails_the_call(sse: bool) -> None:
    """Headers at 0.6 s and the body at 1.25 s fail a 1 s call: one deadline covers both."""

    class Handler(server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["content-length"]))
            time.sleep(0.6)
            message = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {}}).encode()
            body = b"data: " + message + b"\n\n" if sse else message
            self.send_response(200)
            self.send_header("content-type", "text/event-stream" if sse else "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.flush()
            time.sleep(0.65)
            self.wfile.write(body)

        @override
        def log_message(self, format: str, *args: Any) -> None:
            return

    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    transport = tools_mcp_http.HttpTransport(
        name="s", url=f"http://127.0.0.1:{httpd.server_port}/mcp"
    )
    try:
        with pytest.raises(tools_mcp_http.MCPHttpError, match="after 1s"):
            transport.send({"jsonrpc": "2.0", "id": 1, "method": "tools/call"}, timeout_s=1.0)
    finally:
        httpd.shutdown()


def test_a_server_request_is_not_taken_as_a_response() -> None:
    """A stream holding only the server's own request carries no response to the call."""
    body = b'data: {"jsonrpc":"2.0","id":1,"method":"sampling/createMessage","params":{}}\n\n'
    url, _seen, httpd = _serve(None, sse=True, body=body)
    try:
        srv = mcp_client._MCPServer(
            name="s",
            command=(),
            startup_timeout_s=5.0,
            call_timeout_s=5.0,
            # `mcp_wire.exchange` sends tools/call alone, so the stream under test answers it.
            http=tools_mcp_http.HttpTransport(name="s", url=url),
            protocol_version="2025-11-25",
        )
        with pytest.raises(mcp_rpc.MCPError, match="sent no response to tools/call"):
            mcp_wire.exchange(srv, "tools/call", {}, timeout_s=5.0)
    finally:
        httpd.shutdown()


@pytest.mark.parametrize(
    "body",
    [
        b'id: 7\nevent: message\ndata: {"jsonrpc":"2.0","id":1,"result":"ok"}\n\n',
        b'retry: 100\ndata: {"jsonrpc":"2.0","id":1,"result":"ok"}\n\n',
        b'\xef\xbb\xbfdata: {"jsonrpc":"2.0","id":1,"result":"ok"}\n\n',
        b'data: {"jsonrpc":"2.0",\ndata: "id":1,"result":"ok"}\n\n',
        b'data: {"jsonrpc":"2.0","id":1,"result":"ok"}\r\n\r\n',
        b': a comment\ndata: {"jsonrpc":"2.0","id":1,"result":"ok"}\n\n',
    ],
    ids=["id-field", "retry-field", "bom", "multi-line-data", "crlf", "comment"],
)
def test_every_spec_legal_sse_framing_is_read(body: bytes) -> None:
    """A line scan rejected all of these as invalid JSON."""
    url, _seen, httpd = _serve(None, sse=True, body=body)
    try:
        got = tools_mcp_http.HttpTransport(name="s", url=url).send(
            {"jsonrpc": "2.0", "id": 1}, timeout_s=5.0
        )
        assert got is not None and got["result"] == "ok"
    finally:
        httpd.shutdown()


def test_a_line_separator_inside_a_json_string_does_not_cut_the_message() -> None:
    """A line separator inside a JSON string does not cut the message.

    U+2028, U+2029 and U+0085 are legal raw characters inside a JSON string, and `str.splitlines()`
    splits on them, so a tool result containing one is cut in half every time, and the model could
    plant one deliberately.
    """
    sep = "\u2028"
    payload = json.dumps({"jsonrpc": "2.0", "id": 1, "result": f"a{sep}bc"})
    url, _seen, httpd = _serve(None, sse=True, body=f"data: {payload}\n\n".encode())
    try:
        got = tools_mcp_http.HttpTransport(name="s", url=url).send(
            {"jsonrpc": "2.0", "id": 1}, timeout_s=5.0
        )
        assert got is not None and got["result"] == f"a{sep}bc"
    finally:
        httpd.shutdown()


@pytest.mark.parametrize("cut", [1, 2])
def test_a_byte_order_mark_split_across_chunks_is_still_dropped(cut: int) -> None:
    """A stream's leading BOM is dropped wherever the first chunks split it.

    It was dropped only when the first chunk held it whole; otherwise the first field kept the
    mark, was no `data` field, and the event was lost.
    """
    stream = b'\xef\xbb\xbfdata: {"jsonrpc":"2.0","id":1,"result":"ok"}\n\n'
    events = list(tools_mcp_http._sse_data([stream[:cut], stream[cut:]]))
    assert events == [b'{"jsonrpc":"2.0","id":1,"result":"ok"}']


def test_a_body_nested_too_deep_to_parse_reads_as_invalid_json() -> None:
    """A body nested past the parser's stack is invalid JSON, not an unreachable server.

    `json.loads` raised RecursionError, which the transport reported as "unreachable".
    """
    url, _seen, httpd = _serve(None, body=b"[" * 1000000 + b"]" * 1000000)
    try:
        with pytest.raises(tools_mcp_http.MCPHttpError, match="sent invalid JSON"):
            tools_mcp_http.HttpTransport(name="s", url=url).send(
                {"jsonrpc": "2.0", "id": 1}, timeout_s=5.0
            )
    finally:
        httpd.shutdown()


def test_a_server_that_answers_nothing_reads_as_silent_not_unreachable() -> None:
    """A server that takes the request and then sends nothing did not answer in time.

    The read timeout was reported as "unreachable (ReadTimeout)", though the server took the
    connection and the request.
    """
    release = threading.Event()

    class _Silent(server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["content-length"]))
            release.wait(10)

        @override
        def log_message(self, format: str, *args: Any) -> None:
            return

    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), _Silent)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        with pytest.raises(tools_mcp_http.MCPHttpError, match=r"did not answer within 0\.5s"):
            tools_mcp_http.HttpTransport(
                name="s", url=f"http://127.0.0.1:{httpd.server_port}/mcp"
            ).send({"jsonrpc": "2.0", "id": 1}, timeout_s=0.5)
    finally:
        release.set()
        httpd.shutdown()


def test_a_body_holding_a_long_integer_names_the_limit() -> None:
    """The reason named Python's own fix, `sys.set_int_max_str_digits()`."""
    url, _seen, httpd = _serve(
        None, body=b'{"jsonrpc": "2.0", "id": 1, "result": ' + b"1" * 5000 + b"}"
    )
    try:
        with pytest.raises(tools_mcp_http.MCPHttpError) as raised:
            tools_mcp_http.HttpTransport(name="s", url=url).send(
                {"jsonrpc": "2.0", "id": 1}, timeout_s=5.0
            )
    finally:
        httpd.shutdown()
    assert str(raised.value) == (
        "server 's' sent invalid JSON: an integer has 5000 digits; the limit is 4300"
    )


@pytest.mark.parametrize("reply_id", [1, 2, True, None])
def test_only_a_4xx_error_for_this_request_is_protocol_data(reply_id: object) -> None:
    """request-metadata: keep the version error's data as well as the HTTP status."""
    error = {"code": -32022, "message": "unsupported", "data": {"supported": ["v"]}}
    url, _, httpd = _serve({"jsonrpc": "2.0", "id": reply_id, "error": error}, status=400)
    try:
        with pytest.raises(tools_mcp_http.MCPHttpError) as caught:
            tools_mcp_http.HttpTransport(name="s", url=url).send(
                {"jsonrpc": "2.0", "id": 1, "method": "server/discover"}, timeout_s=5
            )
        assert caught.value.status == 400
        assert caught.value.rpc_error == (
            error if type(reply_id) is int and reply_id == 1 else None
        )
    finally:
        httpd.shutdown()
        httpd.server_close()
