"""A loopback MCP endpoint recording the wire in both protocol eras."""

from __future__ import annotations

import contextlib
import json
import threading
from collections.abc import Callable, Generator
from http import server
from typing import Any, override

from agent6.tools import mcp_client, mcp_http

MODERN = "2026-07-28"
LEGACY = "2025-11-25"
PREFIX = "io.modelcontextprotocol/"
type Message = dict[str, Any]
type Reply = tuple[int, Message | bytes]


def error(code: int, message: str, **data: Any) -> Reply:
    return 400, {"error": {"code": code, "message": message, "data": data}}


class Peer:
    def __init__(self, versions: tuple[str, ...], spec: mcp_client.MCPServerSpec) -> None:
        self.versions = versions
        self.paths: list[str] = []
        self.seen: list[tuple[Message, dict[str, str]]] = []
        self.answers: dict[str, Callable[[Message], Reply]] = {}
        self.spec = spec

    @property
    def methods(self) -> list[str]:
        return [request["method"] for request, _ in self.seen]

    def reply(self, request: Message) -> Reply:
        method = request["method"]
        if method in self.answers:
            return self.answers[method](request)
        result: Message
        if method == "server/discover" and MODERN in self.versions:
            result = {"supportedVersions": self.versions, "capabilities": {"tools": {}}}
        elif method == "initialize" and LEGACY in self.versions:
            result = {"protocolVersion": LEGACY, "capabilities": {"tools": {}}}
        elif method == "initialize":
            return error(-32022, "unsupported", supported=self.versions)
        elif method == "tools/list":
            result = {"tools": [{"name": "add_numbers", "inputSchema": {"type": "object"}}]}
        elif method == "tools/call":
            args = request["params"]["arguments"]
            result = {"content": [{"type": "text", "text": str(args["a"] + args["b"])}]}
        else:
            result = {}
        return 200, {"result": result}


@contextlib.contextmanager
def endpoint(*versions: str) -> Generator[Peer]:

    class Handler(server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            peer.paths.append(self.path)
            peer.seen.append((request, {k.lower(): v for k, v in self.headers.items()}))
            status, answer = peer.reply(request)
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("mcp-session-id", "unsolicited")
            self.end_headers()
            if isinstance(answer, bytes):
                self.wfile.write(answer)
            else:
                self.wfile.write(
                    json.dumps({"jsonrpc": "2.0", "id": request.get("id"), **answer}).encode()
                )

        @override
        def log_message(self, format: str, *args: object) -> None:
            return

    with server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        spec = mcp_client.MCPServerSpec(
            "s",
            (),
            5,
            5,
            http=mcp_http.HttpTransport("s", f"http://127.0.0.1:{httpd.server_port}/mcp"),
        )
        peer = Peer(versions, spec)
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            yield peer
        finally:
            httpd.shutdown()
            thread.join()
