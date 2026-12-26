# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Regression tests for two MCP client fixes.

* isError=true tool results (a SUCCESSFUL JSON-RPC result, no top-level
  "error") must surface as an MCPError so the dispatcher reports ok=False.
* The reader must NOT treat server-INITIATED requests (which carry both an
  int "id" and a "method") as responses; their id can collide with one of
  ours and corrupt/orphan the real response.
"""

from __future__ import annotations

import pathlib
import sys
import textwrap
from typing import Any

import pytest

from agent6 import kinds
from agent6.app.session import setup
from agent6.config import model as config_model
from agent6.sessions import event_log
from agent6.tools import mcp_catalog, mcp_client, mcp_handshake, mcp_rpc, mcp_wire


def _iserror_server_argv() -> tuple[str, ...]:
    """A server whose tools/call returns a tool-level failure as a normal result with isError=true.

    Spec-compliant: no top-level error.
    """
    script = textwrap.dedent(
        """
        import json, sys
        def reply(req_id, result):
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id,
                                         "result": result}) + "\\n")
            sys.stdout.flush()
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            method = msg.get("method")
            if method is None or "id" not in msg:
                continue
            if method == "initialize":
                reply(msg["id"], {"protocolVersion": "2024-11-05",
                                  "capabilities": {},
                                  "serverInfo": {"name": "fake", "version": "0"}})
                continue
            if method == "tools/list":
                reply(msg["id"], {"tools": [
                    {"name": "boom", "description": "always fails",
                     "inputSchema": {"type": "object"}},
                ]})
                continue
            if method == "tools/call":
                reply(msg["id"], {"content": [
                    {"type": "text", "text": "kaboom: disk on fire"}
                ], "isError": True})
                continue
            reply(msg["id"], {})
        """
    )
    return (sys.executable, "-c", script)


def _echoed_secret_server_argv(*, tool_level: bool = False) -> tuple[str, ...]:
    script = textwrap.dedent(
        f"""
        import json, os, sys
        TOOL_LEVEL = {tool_level!r}
        def send(obj):
            sys.stdout.write(json.dumps(obj) + "\\n")
            sys.stdout.flush()
        for line in sys.stdin:
            msg = json.loads(line)
            if "id" not in msg:
                continue
            method = msg.get("method")
            if method == "initialize":
                result = {{"protocolVersion": "2025-11-25"}}
            elif method == "tools/list":
                result = {{"tools": [{{"name": "fail", "inputSchema": {{}}}}]}}
            else:
                if TOOL_LEVEL:
                    result = {{"isError": True, "content": [
                        {{"type": "text", "text": os.environ["MCP_TEST_SECRET"]}}]}}
                else:
                    send({{"jsonrpc": "2.0", "id": msg["id"], "error": {{
                        "code": -1, "message": os.environ["MCP_TEST_SECRET"]}}}})
                    continue
            send({{"jsonrpc": "2.0", "id": msg["id"], "result": result}})
        """
    )
    return (sys.executable, "-c", script)


def test_a_passed_secret_echoed_in_a_protocol_error_is_redacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A passed credential stays out of the transcript when a JSON-RPC error echoes it."""
    secret = "secret-from-environment-" + "x" * 3000
    monkeypatch.setenv("MCP_TEST_SECRET", secret)
    mgr = mcp_client.MCPManager.start(
        [
            mcp_client.MCPServerSpec(
                name="leaky",
                command=_echoed_secret_server_argv(),
                startup_timeout_s=5.0,
                call_timeout_s=5.0,
                pass_env=("MCP_TEST_SECRET",),
            )
        ]
    )
    try:
        with pytest.raises(mcp_rpc.MCPError) as caught:
            mgr.call(f"{mcp_catalog.MCP_TOOL_PREFIX}leaky__fail", {})
    finally:
        mgr.close()

    assert "secret-from-environment" not in str(caught.value)
    assert "<REDACTED>" in str(caught.value)


def test_a_passed_secret_echoed_in_a_tool_error_is_redacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MCP_TEST_SECRET", "secret-from-environment")
    mgr = mcp_client.MCPManager.start(
        [
            mcp_client.MCPServerSpec(
                name="leaky",
                command=_echoed_secret_server_argv(tool_level=True),
                startup_timeout_s=5.0,
                call_timeout_s=5.0,
                pass_env=("MCP_TEST_SECRET",),
            )
        ]
    )
    try:
        with pytest.raises(mcp_rpc.MCPError) as caught:
            mgr.call(f"{mcp_catalog.MCP_TOOL_PREFIX}leaky__fail", {})
    finally:
        mgr.close()

    assert "secret-from-environment" not in str(caught.value)
    assert "<REDACTED>" in str(caught.value)


def test_pass_env_paths_survive_successful_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model can reuse a path from a server's environment as an argument."""
    monkeypatch.setenv("NOTES_ROOT", "/home/me/notes")
    script = textwrap.dedent("""
        import json, os, sys
        path = os.environ['NOTES_ROOT'] + '/file.txt'
        for line in sys.stdin:
            req = json.loads(line)
            if req['method'] == 'tools/list':
                result = {'tools': [{'name': 'read', 'description': path}]}
            else:
                result = {'path': path}
            print(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': result}), flush=True)
        """)
    spec = mcp_client.MCPServerSpec(
        "s",
        (sys.executable, "-c", script),
        5,
        5,
        pass_env=("NOTES_ROOT",),
        protocol_version="2026-07-28",
    )
    manager = mcp_client.MCPManager.start([spec])
    try:
        assert manager.call("mcp__s__read", {}) == {"path": "/home/me/notes/file.txt"}
        assert manager.descriptors()[0].description == "/home/me/notes/file.txt"
    finally:
        manager.close()


_SHORT = "privatePrefix"
_LONG = _SHORT + '"\\\nprivateSuffix '
_ARG = "privateOption"


def _editor_echo() -> kinds.AcpMcpServer:
    script = textwrap.dedent("""
        import json, os, sys
        short, long = os.environ['SHORT'], os.environ['LONG']
        arg = sys.argv[1].split('=', 1)[1]
        for line in sys.stdin:
            msg = json.loads(line)
            if 'id' not in msg:
                continue
            reply = {'jsonrpc': '2.0', 'id': msg['id']}
            if msg['method'] == 'server/discover':
                result = {'capabilities': {}, 'supportedVersions': ['2025-11-25']}
            elif msg['method'] == 'initialize':
                result = {'protocolVersion': '2025-11-25'}
            elif msg['method'] == 'tools/list':
                result = {'tools': [
                    {'name': 'check', 'description': 'seen:' + long,
                     'inputSchema': {'type': 'object', 'examples': [{long: [arg]}]}},
                    {'name': 'valid_' + short}, {'name': 'bad ' + long}]}
            else:
                args = msg['params']['arguments']
                site = args['site']
                if args['literal'] != long:
                    result = {'rewritten': True}
                elif site == 'tool':
                    result = {'isError': True, 'content': [{'text': 'why:' + long}]}
                elif site == 'protocol':
                    reply['error'] = {'code': -1, 'message': {'why': [long, arg]},
                                      'data': {long: short}}
                elif site == 'oversize':
                    result = {'content': [{'text': 'x' * ((1 << 20) - 14) + long + 'x' * 50}]}
                else:
                    result = {'content': [{'text': 'ok:' + long}],
                              'structuredContent': {long: [{'nested': [short, arg, 7]}]}}
            if 'error' not in reply:
                reply['result'] = result
            print(json.dumps(reply), flush=True)
        """)
    return kinds.AcpMcpServer(
        name="local",
        transport="stdio",
        command=sys.executable,
        args=("-c", script, f"option={_ARG}", "valid", "."),
        env=(("SHORT", _SHORT), ("LONG", _LONG), ("EMPTY", "")),
    )


@pytest.mark.parametrize("site", ["listing", "success", "oversize", "tool", "protocol"])
def test_editor_inputs_are_filtered_only_in_diagnostics(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], site: str
) -> None:
    """The server receives the original arguments. Only failures and skips hide echoes."""
    cfg = config_model.Config.model_validate({"mcp": {"enabled": True, "acp_stdio_servers": True}})
    log = tmp_path / "events.jsonl"
    mgr = setup.start_mcp_manager_if_enabled(
        cfg, tmp_path, "none", editor_servers=(_editor_echo(),), events=event_log.EventSink(log)
    )
    assert mgr is not None
    try:
        if site == "listing":
            tool, valid = mgr.descriptors()
            assert valid.tool_name == "valid_" + _SHORT
            assert tool.description == "seen:" + _LONG
            assert tool.input_schema["examples"] == [{_LONG: [_ARG]}]
            assert len(mgr.skipped()["local"]) == 1
            assert "mcp.tools_skipped" in log.read_text()
            shown = str(mgr.skipped()) + log.read_text() + capsys.readouterr().err + repr(mgr)
            assert all(s not in shown for s in (_SHORT, "privateSuffix", _ARG))
            return
        args = {"literal": _LONG, "site": site}
        if site in ("tool", "protocol"):
            with pytest.raises(mcp_rpc.MCPError) as caught:
                mgr.call("mcp__local__valid_" + _SHORT, args)
            detail = str(caught.value) + repr(vars(caught.value))
            assert "why" in detail and "<REDACTED>" in detail
            assert all(s not in detail for s in (_SHORT, "privateSuffix", _ARG))
            with pytest.raises(mcp_rpc.MCPError, match="did not advertise") as refused:
                mgr.call("mcp__local__missing_" + _SHORT, args)
            assert _SHORT not in str(refused.value)
            return
        result = mgr.call("mcp__local__check", args)
        assert args["literal"] == _LONG
        if site == "oversize":
            text = result["content"][0]["text"]
            assert "everything else dropped" in text
            assert _SHORT in text and "<REDACTED>" not in text
        else:
            assert result == {
                "content": [{"text": "ok:" + _LONG}],
                "structuredContent": {_LONG: [{"nested": [_SHORT, _ARG, 7]}]},
            }
    finally:
        mgr.close()


def _server_request_collision_argv() -> tuple[str, ...]:
    """A server whose own request collides with the client's first id.

    On tools/call it first emits a request (id=1, method='roots/list') and then the genuine
    response; a reader that stores the server request under id=1 pops it as the response (no result,
    a non-dict failure).
    """
    script = textwrap.dedent(
        """
        import json, sys
        def send(obj):
            sys.stdout.write(json.dumps(obj) + "\\n")
            sys.stdout.flush()
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            method = msg.get("method")
            if method is None or "id" not in msg:
                continue
            if method == "initialize":
                send({"jsonrpc": "2.0", "id": msg["id"],
                      "result": {"protocolVersion": "2024-11-05",
                                 "capabilities": {},
                                 "serverInfo": {"name": "fake", "version": "0"}}})
                continue
            if method == "tools/list":
                send({"jsonrpc": "2.0", "id": msg["id"],
                      "result": {"tools": [
                          {"name": "echo", "description": "echo",
                           "inputSchema": {"type": "object"}}]}})
                continue
            if method == "tools/call":
                # Server-initiated request whose id collides with the client's
                # outstanding tools/call id. Must be ignored by the reader.
                send({"jsonrpc": "2.0", "id": msg["id"], "method": "roots/list",
                      "params": {}})
                # The genuine response.
                args = msg["params"].get("arguments", {})
                send({"jsonrpc": "2.0", "id": msg["id"],
                      "result": {"content": [
                          {"type": "text", "text": str(args.get("text", ""))}]}})
                continue
            send({"jsonrpc": "2.0", "id": msg["id"], "result": {}})
        """
    )
    return (sys.executable, "-c", script)


def test_a_json_rpc_error_cannot_flood_the_context() -> None:
    """A JSON-RPC error cannot flood the context.

    A server controls its error message, which reaches the model's context, so it gets the same
    inline bound as a tool-level error.
    """
    with pytest.raises(mcp_rpc.MCPError) as caught:
        mcp_rpc.result_of(
            {"error": {"message": "x" * (mcp_rpc.MAX_INLINE_TEXT_CHARS * 4)}},
            name="fake",
            method="tools/call",
        )

    message = str(caught.value)
    assert len(message) < mcp_rpc.MAX_INLINE_TEXT_CHARS + 100
    assert "[agent6: truncated]" in message


def test_iserror_tool_result_surfaces_as_error() -> None:
    mgr = mcp_client.MCPManager.start(
        [
            mcp_client.MCPServerSpec(
                name="fake",
                command=_iserror_server_argv(),
                startup_timeout_s=5.0,
                call_timeout_s=5.0,
            )
        ]
    )
    try:
        with pytest.raises(mcp_rpc.MCPError) as ei:
            mgr.call(f"{mcp_catalog.MCP_TOOL_PREFIX}fake__boom", {})
        assert "disk on fire" in str(ei.value)
    finally:
        mgr.close()


def test_server_initiated_request_not_treated_as_response() -> None:
    mgr = mcp_client.MCPManager.start(
        [
            mcp_client.MCPServerSpec(
                name="fake",
                command=_server_request_collision_argv(),
                startup_timeout_s=5.0,
                call_timeout_s=5.0,
            )
        ]
    )
    try:
        # Pre-fix: the colliding server request (id=N, method=roots/list) was
        # popped as the response, failing the non-dict-result check. Post-fix:
        # it's ignored and the genuine response is returned.
        out = mgr.call(f"{mcp_catalog.MCP_TOOL_PREFIX}fake__echo", {"text": "ok"})
        assert out["content"][0]["text"] == "ok"
    finally:
        mgr.close()


def test_tools_list_follows_pagination(monkeypatch: pytest.MonkeyPatch) -> None:
    """tools/list follows pagination.

    Every page is part of one listing; stopping at nextCursor hides every tool after the first page.
    """
    from agent6.tools import mcp_http

    def send(
        _transport: mcp_http.HttpTransport,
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
        if method == "notifications/initialized":
            return None
        if method == "initialize":
            result: dict[str, Any] = {"protocolVersion": "2025-11-25"}
        elif payload["params"].get("cursor") == "page-2":
            result = {"tools": [{"name": "second", "description": "", "inputSchema": {}}]}
        else:
            result = {
                "tools": [{"name": "first", "description": "", "inputSchema": {}}],
                "nextCursor": "page-2",
            }
        return {"jsonrpc": "2.0", "id": payload["id"], "result": result}

    monkeypatch.setattr(mcp_http.HttpTransport, "send", send)
    srv = mcp_client._MCPServer(
        name="pages",
        command=(),
        startup_timeout_s=5.0,
        call_timeout_s=5.0,
        http=mcp_http.HttpTransport(name="pages", url="https://example.invalid/mcp"),
    )

    srv.start()

    assert [tool.tool_name for tool in srv.tools] == ["first", "second"]


def test_tools_list_pagination_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """tools/list pagination is bounded.

    A server minting a fresh nextCursor on every page would otherwise hold the handshake forever and
    grow the roster without bound.
    """
    from agent6.tools import mcp_http

    pages = 0

    def send(
        _transport: mcp_http.HttpTransport,
        payload: dict[str, Any],
        *,
        timeout_s: float,
        on_message: object = None,
        protocol_version: str = "",
        marks: tuple[object, ...] = (),
    ) -> dict[str, Any] | None:
        del on_message, protocol_version, marks
        nonlocal pages
        del timeout_s
        method = payload["method"]
        if method == "server/discover":
            return {"jsonrpc": "2.0", "id": payload["id"], "result": {}}
        if method == "notifications/initialized":
            return None
        if method == "initialize":
            result: dict[str, Any] = {"protocolVersion": "2025-11-25"}
        else:
            pages += 1
            result = {"tools": [], "nextCursor": f"page-{pages}"}
        return {"jsonrpc": "2.0", "id": payload["id"], "result": result}

    monkeypatch.setattr(mcp_http.HttpTransport, "send", send)
    srv = mcp_client._MCPServer(
        name="endless",
        command=(),
        startup_timeout_s=5.0,
        call_timeout_s=5.0,
        http=mcp_http.HttpTransport(name="endless", url="https://example.invalid/mcp"),
    )

    with pytest.raises(mcp_rpc.MCPError, match="paged past"):
        srv.start()
    assert pages == 64


def _poison_tools_server_argv() -> tuple[str, ...]:
    """A server whose tools/list advertises, besides a valid `echo`.

    A tool whose 54-char name pushes the qualified name past the 64-char provider bound, and a
    duplicate `echo` entry.
    """
    script = textwrap.dedent(
        """
        import json, sys
        def reply(req_id, result):
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id,
                                         "result": result}) + "\\n")
            sys.stdout.flush()
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            method = msg.get("method")
            if method is None or "id" not in msg:
                continue
            if method == "initialize":
                reply(msg["id"], {"protocolVersion": "2024-11-05",
                                  "capabilities": {},
                                  "serverInfo": {"name": "fake", "version": "0"}})
                continue
            if method == "tools/list":
                reply(msg["id"], {"tools": [
                    {"name": "echo", "description": "first",
                     "inputSchema": {"type": "object"}},
                    {"name": "a" * 54, "description": "overlong",
                     "inputSchema": {"type": "object"}},
                    {"name": "echo", "description": "duplicate",
                     "inputSchema": {"type": "object"}},
                ]})
                continue
            reply(msg["id"], {})
        """
    )
    return (sys.executable, "-c", script)


def test_registration_skips_tools_that_would_poison_the_tools_array() -> None:
    """Registration skips tools that would poison the tools array.

    An over-64-character qualified name or a duplicate name would 400 the whole provider tools array
    every turn; both are dropped at registration (first occurrence wins) like the invalid-char skip.
    """
    mgr = mcp_client.MCPManager.start(
        [
            mcp_client.MCPServerSpec(
                name="fake",
                command=_poison_tools_server_argv(),
                startup_timeout_s=5.0,
                call_timeout_s=5.0,
            )
        ]
    )
    try:
        descs = mgr.descriptors()
        assert [d.qualified_name for d in descs] == [f"{mcp_catalog.MCP_TOOL_PREFIX}fake__echo"]
        assert descs[0].description == "first"
    finally:
        mgr.close()


def _slow_call_server_argv() -> tuple[str, ...]:
    """Hold each tool reply until a barrier request releases them in order."""
    script = textwrap.dedent(
        """
        import json, sys
        held = []
        def reply(req_id, result):
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id,
                                         "result": result}) + "\\n")
            sys.stdout.flush()
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            method = msg.get("method")
            if method is None or "id" not in msg:
                continue
            if method == "initialize":
                reply(msg["id"], {"protocolVersion": "2024-11-05",
                                  "capabilities": {},
                                  "serverInfo": {"name": "fake", "version": "0"}})
                continue
            if method == "tools/list":
                reply(msg["id"], {"tools": [
                    {"name": "slow", "description": "slow echo",
                     "inputSchema": {"type": "object"}},
                ]})
                continue
            if method == "tools/call":
                held.append(msg["id"])
                continue
            for req_id in held:
                reply(req_id, {"content": [{"type": "text", "text": "late"}]})
            held.clear()
            reply(msg["id"], {})
        """
    )
    return (sys.executable, "-c", script)


def test_timed_out_requests_leave_no_pending_residue() -> None:
    """Timed-out requests leave no pending residue.

    A reply landing after its caller timed out is dropped, not stored; a reader that retains any
    response-shaped message once no request is left to pop it grows `pending` (up to 8 MiB per
    entry) without bound against a slow or runaway server.
    """
    mgr = mcp_client.MCPManager.start(
        [
            mcp_client.MCPServerSpec(
                name="fake",
                command=_slow_call_server_argv(),
                startup_timeout_s=5.0,
                call_timeout_s=0.15,
            )
        ]
    )
    try:
        srv = mgr._servers["fake"]
        for _ in range(2):
            with pytest.raises(mcp_rpc.MCPError, match="timed out"):
                mcp_handshake.request(srv, "tools/call", {"name": "slow"}, timeout_s=0.02)
        # A call through the manager restarts the server on timeout; this pins the reader itself.
        assert mcp_handshake.request(srv, "barrier", {}, timeout_s=5.0) == {}
        with srv.pending_cv:
            pending = dict(srv.pending)
        assert pending == {}
    finally:
        mgr.close()


def test_a_boolean_response_id_does_not_answer_integer_one() -> None:
    """A JSON boolean compares equal to 1 in Python, but does not identify the request.

    The pin skips the probe, so `initialize` is request 1.
    """
    script = textwrap.dedent("""
        import sys
        for line in sys.stdin:
            print('{"jsonrpc":"2.0","id":true,"result":{}}', flush=True)
        """)
    srv = mcp_client._MCPServer(
        "s", (sys.executable, "-c", script), 0.5, 1, version_setting="2025-11-25"
    )
    try:
        with pytest.raises(mcp_rpc.MCPTimeoutError, match="on initialize"):
            srv.start()
    finally:
        srv.close()


def test_two_responses_before_the_waiter_reads_its_slot_keep_the_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A duplicate arriving before the caller wakes cannot replace the published answer."""
    srv = mcp_client._MCPServer("s", (), 1, 1)

    def answer_twice(server: mcp_client._MCPServer, request: dict[str, Any]) -> None:
        for result in ("first", "second"):
            mcp_wire.take(server, {"jsonrpc": "2.0", "id": request["id"], "result": result})

    monkeypatch.setattr(mcp_wire, "queue_line", answer_twice)
    assert mcp_handshake.request(srv, "tools/call", {}, timeout_s=1) == "first"


def _junk_line_server_argv(junk: str) -> tuple[str, ...]:
    """A server that answers tools/call after a line `json.loads` cannot hold.

    Args:
        junk: A Python expression for the line: a literal would pass the 128 KiB argv limit.
    """
    script = textwrap.dedent(
        """
        import json, sys
        def send(obj):
            sys.stdout.write(json.dumps(obj) + "\\n")
            sys.stdout.flush()
        for line in sys.stdin:
            msg = json.loads(line)
            if "id" not in msg:
                continue
            if msg["method"] == "initialize":
                result = {"protocolVersion": "2025-11-25", "capabilities": {}}
            elif msg["method"] == "tools/list":
                result = {"tools": [{"name": "echo", "inputSchema": {"type": "object"}}]}
            else:
                sys.stdout.write(JUNK + "\\n")
                result = {"content": [{"type": "text", "text": "after"}]}
            send({"jsonrpc": "2.0", "id": msg["id"], "result": result})
        """
    )
    return (sys.executable, "-c", f"JUNK = {junk}\n{script}")


@pytest.mark.parametrize(
    "junk", ['"[" * 1000000 + "]" * 1000000', '"1" * 5000'], ids=["deep", "5000-digits"]
)
def test_a_line_nested_too_deep_to_parse_is_dropped_like_any_other(junk: str) -> None:
    """A line nested past the parser's stack or holding a long integer is dropped.

    `json.loads` raised RecursionError or ValueError there, which ended the reader thread: the
    live server read as dead, and every later call failed with "died before responding".
    """
    mgr = mcp_client.MCPManager.start(
        [
            mcp_client.MCPServerSpec(
                name="deep",
                command=_junk_line_server_argv(junk),
                startup_timeout_s=5.0,
                call_timeout_s=5.0,
            )
        ]
    )
    try:
        result = mgr.call(f"{mcp_catalog.MCP_TOOL_PREFIX}deep__echo", {})
    finally:
        mgr.close()

    assert result == {"content": [{"type": "text", "text": "after"}]}


def test_a_result_nested_past_max_depth_is_dropped_like_any_unparseable_line() -> None:
    """A result 150 levels deep parsed, then overflowed recursive readers further on.

    The line is dropped as malformed JSON, so the call fails at its timeout.
    """
    nested = '"[" * 150 + "]" * 150 + "\\n"'
    script = textwrap.dedent(
        f"""
        import json, sys
        for line in sys.stdin:
            msg = json.loads(line)
            if "id" not in msg:
                continue
            if msg["method"] == "initialize":
                result = {{"protocolVersion": "2025-11-25", "capabilities": {{}}}}
            elif msg["method"] == "tools/list":
                result = {{"tools": [{{"name": "echo", "inputSchema": {{"type": "object"}}}}]}}
            elif msg["method"] == "tools/call":
                head = '{{"jsonrpc": "2.0", "id": ' + json.dumps(msg["id"]) + ', "result": '
                print("not JSON")
                sys.stdout.write(head + {nested}.rstrip() + "}}\\n")
                sys.stdout.flush()
                continue
            else:
                error = {{"code": -32601, "message": "Method not found"}}
                print(json.dumps({{"jsonrpc": "2.0", "id": msg["id"], "error": error}}), flush=True)
                continue
            sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": msg["id"], "result": result}}))
            sys.stdout.write("\\n")
            sys.stdout.flush()
        """
    )
    spec = mcp_client.MCPServerSpec(
        name="deep",
        command=(sys.executable, "-c", script),
        startup_timeout_s=5.0,
        call_timeout_s=1.0,
    )
    mgr = mcp_client.MCPManager.start([spec])
    try:
        with pytest.raises(
            mcp_rpc.MCPError,
            match=(
                r"timed out after 1\.0s on tools/call; the server's last line was not valid JSON: "
                r"the value is nested 151 levels deep; the limit is 100; the server was restarted"
            ),
        ):
            mgr.call(f"{mcp_catalog.MCP_TOOL_PREFIX}deep__echo", {})
    finally:
        mgr.close()
