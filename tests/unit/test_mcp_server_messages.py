# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Requests and notifications a server sends before it answers the client's request."""

from __future__ import annotations

import json
import pathlib
import sys
import textwrap
import threading
import time
from collections.abc import Callable, Iterator
from http import server
from typing import Any, override

import pytest

from agent6 import paths
from agent6.app.session import setup
from agent6.config import model as config_model
from agent6.tools import mcp_client, mcp_http, mcp_rpc

# Called with the parsed request and the handler; it writes the whole HTTP response itself.
_Answer = Callable[[dict[str, Any], server.BaseHTTPRequestHandler], None]


# Request ids agent6 does not echo, then ones it answers.
_UNANSWERED_IDS: tuple[Any, ...] = ("x" * 257, True, 1.5, None, [1], {"a": 1})
_ANSWERED_IDS: tuple[Any, ...] = (7, "y" * 256)


def _event(message: dict[str, Any]) -> bytes:
    return b"event: message\ndata: " + json.dumps(message).encode() + b"\n\n"


def _start_stream(handler: server.BaseHTTPRequestHandler) -> None:
    handler.send_response(200)
    handler.send_header("content-type", "text/event-stream")
    handler.end_headers()


@pytest.fixture
def http_server() -> Iterator[Callable[..., tuple[str, list[dict[str, Any]]]]]:
    """Yield a starter for a loopback MCP server whose `tools/call` answer the test writes.

    `ack_delay_s` holds the acknowledgement of each answer the client posts to a server request.
    """
    servers: list[server.ThreadingHTTPServer] = []

    def start(
        answer_call: _Answer, ack_delay_s: float = 0.0, *, keys: list[str | None] | None = None
    ) -> tuple[str, list[dict[str, Any]]]:
        posted: list[dict[str, Any]] = []

        class _Handler(server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                request = json.loads(self.rfile.read(int(self.headers["content-length"])))
                posted.append(request)
                if keys is not None:
                    keys.append(self.headers.get("x-key"))
                method = request.get("method")
                if "method" not in request or "id" not in request:
                    if "result" in request or "error" in request:
                        time.sleep(ack_delay_s)
                    self.send_response(202)
                    self.end_headers()
                    return
                if method == "tools/call":
                    answer_call(request, self)
                    return
                if method == "initialize":
                    result: dict[str, Any] = {"protocolVersion": "2025-11-25", "capabilities": {}}
                else:
                    result = {"tools": [{"name": "t", "inputSchema": {"type": "object"}}]}
                body = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result})
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(body.encode())

            @override
            def log_message(self, format: str, *args: Any) -> None:
                return

        httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        httpd.daemon_threads = True
        servers.append(httpd)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{httpd.server_port}/mcp", posted

    yield start
    for httpd in servers:
        httpd.shutdown()


def _manager(url: str) -> mcp_client.MCPManager:
    spec = mcp_client.MCPServerSpec(
        name="s",
        command=(),
        startup_timeout_s=10.0,
        call_timeout_s=5.0,
        http=mcp_http.HttpTransport(name="s", url=url),
    )
    mgr = mcp_client.MCPManager.start([spec])
    assert mgr.failures == ()
    return mgr


def _result(request: dict[str, Any], text: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request["id"],
        "result": {"content": [{"type": "text", "text": text}]},
    }


def test_pong_and_refusal_carry_the_private_header(
    http_server: Any, tmp_path: pathlib.Path
) -> None:
    def answer(request: dict[str, Any], handler: server.BaseHTTPRequestHandler) -> None:
        _start_stream(handler)
        for method in ("ping", "sampling/createMessage"):
            handler.wfile.write(_event({"jsonrpc": "2.0", "id": method, "method": method}))
        handler.wfile.write(_event(_result(request, "done")))

    keys: list[str | None] = []
    url, posted = http_server(answer, keys=keys)
    path = paths.secrets_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[mcp.servers.s.headers]\nX-Key = "private-key"\n')
    path.chmod(0o600)
    cfg = config_model.Config.model_validate(
        {"mcp": {"enabled": True, "servers": {"s": {"url": url}}}}
    )
    manager = setup.start_mcp_manager_if_enabled(cfg, tmp_path, "none")
    assert manager is not None
    try:
        assert manager.call("mcp__s__t", {})["content"][0]["text"] == "done"
    finally:
        manager.close()
    assert posted[-2] == {"jsonrpc": "2.0", "id": "ping", "result": {}}
    assert posted[-1]["error"]["code"] == -32601
    assert keys == ["private-key"] * len(posted)


def test_a_log_on_the_stream_does_not_fail_the_call(http_server: Any) -> None:
    """A `notifications/message` before the answer is dropped; the call gets its answer.

    The first SSE event was taken as the answer, so a server that logged during a call failed it.
    """

    def answer(request: dict[str, Any], handler: server.BaseHTTPRequestHandler) -> None:
        _start_stream(handler)
        log = {"level": "info", "data": "working on it"}
        handler.wfile.write(
            _event({"jsonrpc": "2.0", "method": "notifications/message", "params": log})
        )
        handler.wfile.write(_event(_result(request, "done")))

    url, _posted = http_server(answer)
    mgr = _manager(url)
    try:
        assert mgr.call("mcp__s__t", {})["content"][0]["text"] == "done"
    finally:
        mgr.close()


def test_a_ping_on_the_stream_is_answered_before_the_answer_arrives(http_server: Any) -> None:
    """A server that pings and waits for the reply gets it while its stream is still open.

    Reading the whole body before looking at it left the server waiting on a reply the client
    never sent, until the call timed out.
    """
    ponged = threading.Event()

    def answer(request: dict[str, Any], handler: server.BaseHTTPRequestHandler) -> None:
        _start_stream(handler)
        handler.wfile.write(_event({"jsonrpc": "2.0", "id": "ping-1", "method": "ping"}))
        handler.wfile.flush()
        if ponged.wait(timeout=10.0):
            handler.wfile.write(_event(_result(request, "after the pong")))

    url, posted = http_server(answer)
    mgr = _manager(url)
    try:

        def watch() -> None:
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if {"jsonrpc": "2.0", "id": "ping-1", "result": {}} in posted:
                    ponged.set()
                    return
                time.sleep(0.01)

        threading.Thread(target=watch, daemon=True).start()
        assert mgr.call("mcp__s__t", {})["content"][0]["text"] == "after the pong"
    finally:
        mgr.close()


def test_the_answer_to_a_reply_does_not_replace_the_answer_to_the_request(
    http_server: Any,
) -> None:
    """The server's 202 to agent6's reply came after its 200 to the call that carried the ping."""

    def answer(request: dict[str, Any], handler: server.BaseHTTPRequestHandler) -> None:
        _start_stream(handler)
        handler.wfile.write(_event({"jsonrpc": "2.0", "id": "ping-1", "method": "ping"}))
        handler.wfile.write(_event(_result(request, "done")))

    url, posted = http_server(answer)
    mgr = _manager(url)
    try:
        assert mgr.call("mcp__s__t", {})["content"][0]["text"] == "done"
        spec = mgr.server_spec("s")
    finally:
        mgr.close()
    assert {"jsonrpc": "2.0", "id": "ping-1", "result": {}} in posted
    assert spec is not None and spec.http is not None
    assert spec.http.answered == mcp_http.Answered(200, "")


def test_a_request_the_client_does_not_serve_is_refused_not_taken_as_the_answer(
    http_server: Any,
) -> None:
    """A server request for a method agent6 does not serve gets -32601, and the call goes on."""

    def answer(request: dict[str, Any], handler: server.BaseHTTPRequestHandler) -> None:
        _start_stream(handler)
        ask: dict[str, Any] = {"jsonrpc": "2.0", "id": 9, "method": "sampling/createMessage"}
        handler.wfile.write(_event(ask))
        handler.wfile.write(_event(_result(request, "answered anyway")))

    url, posted = http_server(answer)
    mgr = _manager(url)
    try:
        assert mgr.call("mcp__s__t", {})["content"][0]["text"] == "answered anyway"
    finally:
        mgr.close()
    (refusal,) = [m for m in posted if m.get("id") == 9]
    assert refusal["error"]["code"] == -32601


def test_a_priming_event_with_empty_data_is_skipped(http_server: Any) -> None:
    """The spec has a server open its stream with an event id and empty data.

    The first event's empty data was parsed as the answer and failed as invalid JSON.
    """

    def answer(request: dict[str, Any], handler: server.BaseHTTPRequestHandler) -> None:
        _start_stream(handler)
        handler.wfile.write(b"id: 1\ndata:\n\n")
        handler.wfile.write(_event(_result(request, "primed")))

    url, _posted = http_server(answer)
    mgr = _manager(url)
    try:
        assert mgr.call("mcp__s__t", {})["content"][0]["text"] == "primed"
    finally:
        mgr.close()


def test_the_call_returns_at_the_answer_while_the_stream_stays_open(http_server: Any) -> None:
    """The answer ends the call, whether or not the server closes its stream after it.

    Waiting for the end of the body turned a server that keeps its stream open into a timeout.
    """
    release = threading.Event()

    def answer(request: dict[str, Any], handler: server.BaseHTTPRequestHandler) -> None:
        _start_stream(handler)
        handler.wfile.write(_event(_result(request, "kept open")))
        handler.wfile.flush()
        release.wait(timeout=10.0)

    url, _posted = http_server(answer)
    mgr = _manager(url)
    try:
        started = time.monotonic()
        assert mgr.call("mcp__s__t", {})["content"][0]["text"] == "kept open"
        assert time.monotonic() - started < 4.0
    finally:
        release.set()
        mgr.close()


def test_answering_server_requests_cannot_stretch_a_call_past_its_timeout(
    http_server: Any,
) -> None:
    """Answers to the server's requests share the call's deadline.

    Each answer got a fresh `startup_timeout_s`, and pings arriving together were each answered
    without a deadline check, so three slow acknowledgements held a 3 s call for 12 s.
    """

    def answer(request: dict[str, Any], handler: server.BaseHTTPRequestHandler) -> None:
        _start_stream(handler)
        pings = b"".join(
            _event({"jsonrpc": "2.0", "id": f"ping-{i}", "method": "ping"}) for i in range(3)
        )
        handler.wfile.write(pings)
        handler.wfile.write(_event(_result(request, "late")))

    url, _posted = http_server(answer, ack_delay_s=4.0)
    spec = mcp_client.MCPServerSpec(
        name="s",
        command=(),
        startup_timeout_s=10.0,
        call_timeout_s=3.0,
        http=mcp_http.HttpTransport(name="s", url=url),
    )
    mgr = mcp_client.MCPManager.start([spec])
    try:
        started = time.monotonic()
        with pytest.raises(mcp_rpc.MCPError):
            mgr.call("mcp__s__t", {})
        assert time.monotonic() - started < 8.0
    finally:
        mgr.close()


@pytest.mark.parametrize("content_type", ["application/json", "text/event-stream"])
def test_an_http_answer_in_a_batch_reaches_the_call(http_server: Any, content_type: str) -> None:
    """MCP 2025-03-26 requires receiving a batch: the answer inside one is the call's answer.

    A JSON body or SSE event holding an array failed the call as a non-object response.
    """

    def answer(request: dict[str, Any], handler: server.BaseHTTPRequestHandler) -> None:
        log = {"jsonrpc": "2.0", "method": "notifications/message", "params": {"data": "hi"}}
        batch = json.dumps([log, _result(request, "batched")]).encode()
        handler.send_response(200)
        handler.send_header("content-type", content_type)
        if content_type == "application/json":
            handler.send_header("content-length", str(len(batch)))
            handler.end_headers()
            handler.wfile.write(batch)
        else:
            handler.end_headers()
            handler.wfile.write(b"data: " + batch + b"\n\n")

    url, _posted = http_server(answer)
    mgr = _manager(url)
    try:
        assert mgr.call("mcp__s__t", {})["content"][0]["text"] == "batched"
    finally:
        mgr.close()


def test_a_stdio_answer_in_a_batch_reaches_the_call() -> None:
    """A stdio server's batch on one line is read message by message, the answer included.

    The reader dropped any line that was not a JSON object, so the call timed out.
    """
    script = textwrap.dedent(
        """
        import json, sys
        def send(msg):
            print(json.dumps(msg), flush=True)
        for line in sys.stdin:
            msg = json.loads(line)
            if "id" not in msg or "method" not in msg:
                continue
            if msg["method"] == "initialize":
                send({"jsonrpc": "2.0", "id": msg["id"],
                      "result": {"protocolVersion": "2025-03-26", "capabilities": {}}})
            elif msg["method"] == "tools/list":
                send({"jsonrpc": "2.0", "id": msg["id"],
                      "result": {"tools": [{"name": "t", "inputSchema": {"type": "object"}}]}})
            else:
                log = {"jsonrpc": "2.0", "method": "notifications/message", "params": {}}
                send([log, {"jsonrpc": "2.0", "id": msg["id"],
                            "result": {"content": [{"type": "text", "text": "batched"}]}}])
        """
    )
    spec = mcp_client.MCPServerSpec(
        name="s", command=(sys.executable, "-c", script), startup_timeout_s=10.0, call_timeout_s=5.0
    )
    mgr = mcp_client.MCPManager.start([spec])
    try:
        assert mgr.failures == ()
        assert mgr.call("mcp__s__t", {})["content"][0]["text"] == "batched"
    finally:
        mgr.close()


@pytest.mark.parametrize("version", ["2025-03-26", "2025-06-18"])
def test_a_stdio_batch_of_requests_gets_one_array_of_answers_where_batches_exist(
    version: str,
) -> None:
    """Under 2025-03-26 the answers to a batch go back as one array, with none for a notification.

    The client answered each request on its own line, so a server waiting for the array hung.
    A batch of 65 requests gets no answer there. Under a revision without batches, each request
    still gets its own answer.
    """
    script = textwrap.dedent(
        """
        import json, sys
        def send(msg):
            print(json.dumps(msg), flush=True)
        for line in sys.stdin:
            msg = json.loads(line)
            if "id" not in msg or "method" not in msg:
                continue
            if msg["method"] == "initialize":
                version = msg["params"]["protocolVersion"]
                send({"jsonrpc": "2.0", "id": msg["id"],
                      "result": {"protocolVersion": version, "capabilities": {}}})
            elif msg["method"] == "tools/list":
                send({"jsonrpc": "2.0", "id": msg["id"],
                      "result": {"tools": [{"name": "t", "inputSchema": {"type": "object"}}]}})
            elif msg["method"] == "tools/call":
                # Past 64 answers a batch gets none, as answers past a full queue do.
                send([{"jsonrpc": "2.0", "id": f"x{i}", "method": "ping"} for i in range(65)])
                send([{"jsonrpc": "2.0", "id": "p1", "method": "ping"},
                      {"jsonrpc": "2.0", "method": "notifications/message", "params": {}},
                      {"jsonrpc": "2.0", "id": "p2", "method": "ping"}])
                got = sys.stdin.readline().strip()
                send({"jsonrpc": "2.0", "id": msg["id"],
                      "result": {"content": [{"type": "text", "text": got}]}})
            else:
                send({"jsonrpc": "2.0", "id": msg["id"],
                      "error": {"code": -32601, "message": "Method not found"}})
        """
    )
    spec = mcp_client.MCPServerSpec(
        name="s",
        command=(sys.executable, "-c", script),
        startup_timeout_s=10.0,
        call_timeout_s=5.0,
        protocol_version=version,
    )
    mgr = mcp_client.MCPManager.start([spec])
    try:
        assert mgr.failures == ()
        got = json.loads(mgr.call("mcp__s__t", {})["content"][0]["text"])
    finally:
        mgr.close()
    pong: list[dict[str, Any]] = [{"jsonrpc": "2.0", "id": f"p{i}", "result": {}} for i in (1, 2)]
    first: dict[str, Any] = {"jsonrpc": "2.0", "id": "x0", "result": {}}
    assert got == (pong if version == "2025-03-26" else first)


def test_an_http_server_request_with_an_unechoable_id_gets_no_answer(http_server: Any) -> None:
    """A request id that is not an integer or a string of at most 256 characters is not echoed.

    Every request was answered with its id, however large, so a server chose what agent6 holds.
    """

    def answer(request: dict[str, Any], handler: server.BaseHTTPRequestHandler) -> None:
        _start_stream(handler)
        for req_id in (*_UNANSWERED_IDS, *_ANSWERED_IDS):
            handler.wfile.write(_event({"jsonrpc": "2.0", "id": req_id, "method": "ping"}))
        handler.wfile.write(_event(_result(request, "done")))

    url, posted = http_server(answer)
    mgr = _manager(url)
    try:
        assert mgr.call("mcp__s__t", {})["content"][0]["text"] == "done"
    finally:
        mgr.close()
    assert [m["id"] for m in posted if "result" in m or "error" in m] == list(_ANSWERED_IDS)


def test_a_stdio_server_request_with_an_unechoable_id_gets_no_answer() -> None:
    """A stdio server's request id that is not an integer or a short string gets no answer.

    Every request was answered with its id, however large, and queued for a server that need not
    read it.
    """
    script = textwrap.dedent(
        f"""
        import json, sys
        def send(msg):
            print(json.dumps(msg), flush=True)
        for line in sys.stdin:
            msg = json.loads(line)
            if "id" not in msg or "method" not in msg:
                continue
            if msg["method"] == "server/discover":
                send(dict(jsonrpc="2.0", id=msg["id"], result=dict()))
            elif msg["method"] == "initialize":
                send({{"jsonrpc": "2.0", "id": msg["id"],
                      "result": {{"protocolVersion": "2025-11-25", "capabilities": {{}}}}}})
            elif msg["method"] == "tools/list":
                tool = {{"name": "t", "inputSchema": {{"type": "object"}}}}
                send({{"jsonrpc": "2.0", "id": msg["id"], "result": {{"tools": [tool]}}}})
            else:
                for req_id in {list(_UNANSWERED_IDS + _ANSWERED_IDS)!r}:
                    send({{"jsonrpc": "2.0", "id": req_id, "method": "ping"}})
                ids = [json.loads(sys.stdin.readline())["id"] for _ in range({len(_ANSWERED_IDS)})]
                text = json.dumps(ids)
                send({{"jsonrpc": "2.0", "id": msg["id"],
                      "result": {{"content": [{{"type": "text", "text": text}}]}}}})
        """
    )
    spec = mcp_client.MCPServerSpec(
        name="s",
        command=(sys.executable, "-c", script),
        startup_timeout_s=10.0,
        call_timeout_s=10.0,
    )
    mgr = mcp_client.MCPManager.start([spec])
    try:
        text = mgr.call("mcp__s__t", {})["content"][0]["text"]
        assert json.loads(text) == list(_ANSWERED_IDS)
    finally:
        mgr.close()


def test_a_stdio_server_ping_is_answered() -> None:
    """A stdio server that pings before it answers a call gets `{}` back, as the spec requires.

    The reader dropped every server request, so this server waited until the call timed out.
    """
    script = textwrap.dedent(
        """
        import json, sys
        def send(msg):
            print(json.dumps(msg), flush=True)
        for line in sys.stdin:
            msg = json.loads(line)
            if "id" not in msg or "method" not in msg:
                continue
            if msg["method"] == "server/discover":
                send(dict(jsonrpc="2.0", id=msg["id"], result=dict()))
            elif msg["method"] == "initialize":
                send({"jsonrpc": "2.0", "id": msg["id"],
                      "result": {"protocolVersion": "2025-11-25", "capabilities": {}}})
            elif msg["method"] == "tools/list":
                send({"jsonrpc": "2.0", "id": msg["id"],
                      "result": {"tools": [{"name": "t", "inputSchema": {"type": "object"}}]}})
            else:
                send({"jsonrpc": "2.0", "id": "p", "method": "ping"})
                pong = json.loads(sys.stdin.readline())
                text = "pong" if pong == {"jsonrpc": "2.0", "id": "p", "result": {}} else repr(pong)
                send({"jsonrpc": "2.0", "id": msg["id"],
                      "result": {"content": [{"type": "text", "text": text}]}})
        """
    )
    mgr = mcp_client.MCPManager.start(
        [
            mcp_client.MCPServerSpec(
                name="s",
                command=(sys.executable, "-c", script),
                startup_timeout_s=10.0,
                call_timeout_s=5.0,
            )
        ]
    )
    try:
        assert mgr.call("mcp__s__t", {})["content"][0]["text"] == "pong"
    finally:
        mgr.close()


def _pinging_server(after_pings: str) -> tuple[str, ...]:
    """Return a stdio server that answers a call with 5000 pings, unread, then `after_pings`."""
    script = textwrap.dedent(
        f"""
        import json, sys, time
        def send(msg):
            sys.stdout.write(json.dumps(msg) + "\\n")
            sys.stdout.flush()
        for line in sys.stdin:
            msg = json.loads(line)
            if "id" not in msg or "method" not in msg:
                continue
            if msg["method"] == "server/discover":
                send(dict(jsonrpc="2.0", id=msg["id"], result=dict()))
            elif msg["method"] == "initialize":
                send({{"jsonrpc": "2.0", "id": msg["id"],
                      "result": {{"protocolVersion": "2025-11-25", "capabilities": {{}}}}}})
            elif msg["method"] == "tools/list":
                tool = {{"name": "t", "inputSchema": {{"type": "object"}}}}
                send({{"jsonrpc": "2.0", "id": msg["id"], "result": {{"tools": [tool]}}}})
            else:
                for i in range(5000):
                    send({{"jsonrpc": "2.0", "id": f"p{{i}}", "method": "ping"}})
                {after_pings}
        """
    )
    return (sys.executable, "-c", script)


def _within(seconds: float, work: Callable[[], object]) -> list[object]:
    """Run `work` on a daemon thread; return its outcome, or [] if it is still running."""
    outcome: list[object] = []

    def run() -> None:
        try:
            outcome.append(work())
        except mcp_rpc.MCPError as exc:
            outcome.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout=seconds)
    return outcome


def test_a_server_that_pings_without_reading_still_gets_its_answer_delivered() -> None:
    """Pongs to a server that is not reading its stdin do not stop the reader.

    The reader wrote each pong itself: once the stdin pipe filled, it blocked, the server blocked
    on its own full stdout, and the call's answer never arrived.
    """
    answer = (
        'send({"jsonrpc": "2.0", "id": msg["id"],'
        ' "result": {"content": [{"type": "text", "text": "answered"}]}})'
    )
    spec = mcp_client.MCPServerSpec(
        name="s", command=_pinging_server(answer), startup_timeout_s=10.0, call_timeout_s=20.0
    )
    mgr = mcp_client.MCPManager.start([spec])
    try:
        outcome = _within(30.0, lambda: mgr.call("mcp__s__t", {}))
        assert outcome, "the call hung"
        result = outcome[0]
        assert isinstance(result, dict), outcome
        assert result["content"][0]["text"] == "answered"
    finally:
        assert _within(30.0, mgr.close), "close hung"


def test_a_server_that_floods_requests_without_reading_leaves_the_outbox_at_its_bound() -> None:
    """Answers wait for a server that stopped reading only up to the outbox's bound.

    The reader queued an answer to every request, so a server that sent requests and never read
    its stdin grew the agent's memory without limit.
    """
    answer = (
        'send({"jsonrpc": "2.0", "id": msg["id"],'
        ' "result": {"content": [{"type": "text", "text": "answered"}]}})'
    )
    spec = mcp_client.MCPServerSpec(
        name="s", command=_pinging_server(answer), startup_timeout_s=10.0, call_timeout_s=20.0
    )
    mgr = mcp_client.MCPManager.start([spec])
    try:
        outcome = _within(30.0, lambda: mgr.call("mcp__s__t", {}))
        assert outcome, "the call hung"
        assert isinstance(outcome[0], dict), outcome
        # The answer follows the 5000 pings on the one reader, so every ping has been taken.
        outbox = mgr._servers["s"].outbox
        assert outbox is not None
        assert outbox.qsize() <= 64, outbox.qsize()
    finally:
        assert _within(30.0, mgr.close), "close hung"


def test_a_server_that_stops_reading_cannot_hang_the_timeout_restart() -> None:
    """A call to a server that stopped reading times out, and the restart's teardown returns.

    Teardown closed the server's stdin first, a flush that waited forever on a full pipe.
    """
    spec = mcp_client.MCPServerSpec(
        name="s",
        command=_pinging_server("time.sleep(3600)"),
        startup_timeout_s=10.0,
        call_timeout_s=3.0,
    )
    mgr = mcp_client.MCPManager.start([spec])
    try:
        outcome = _within(60.0, lambda: mgr.call("mcp__s__t", {}))
        assert outcome, "the call hung past its timeout"
        assert isinstance(outcome[0], mcp_rpc.MCPError)
        assert "timed out" in str(outcome[0])
    finally:
        assert _within(30.0, mgr.close), "close hung"


def test_a_call_too_large_for_a_server_that_stopped_reading_ends_within_its_timeout() -> None:
    """A request write that the server never drains still times out on the call's clock.

    The caller wrote the request itself and started the timeout after the write, which blocked
    forever once the stdin pipe was full.
    """
    script = textwrap.dedent(
        """
        import json, sys, time
        def send(msg):
            print(json.dumps(msg), flush=True)
        for line in sys.stdin:
            msg = json.loads(line)
            if msg.get("method") == "initialize":
                send({"jsonrpc": "2.0", "id": msg["id"],
                      "result": {"protocolVersion": "2025-11-25", "capabilities": {}}})
            elif msg.get("method") == "tools/list":
                send({"jsonrpc": "2.0", "id": msg["id"],
                      "result": {"tools": [{"name": "t", "inputSchema": {"type": "object"}}]}})
                time.sleep(3600)
            elif "id" in msg:
                send({"jsonrpc": "2.0", "id": msg["id"],
                      "error": {"code": -32601, "message": "Method not found"}})
        """
    )
    spec = mcp_client.MCPServerSpec(
        name="s", command=(sys.executable, "-c", script), startup_timeout_s=10.0, call_timeout_s=3.0
    )
    mgr = mcp_client.MCPManager.start([spec])
    try:
        outcome = _within(30.0, lambda: mgr.call("mcp__s__t", {"blob": "x" * (1 << 20)}))
        assert outcome, "the call hung past its timeout"
        assert isinstance(outcome[0], mcp_rpc.MCPError)
        assert "timed out" in str(outcome[0])
    finally:
        assert _within(30.0, mgr.close), "close hung"
