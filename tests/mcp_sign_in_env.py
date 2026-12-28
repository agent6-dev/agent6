# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A fake MCP server and its sign-in service on 127.0.0.1, and a stand-in operator.

Both fakes listen on 127.0.0.1, so the loopback exception lets the sign-in service be plain
http there. The stand-in browser fetches the authorization address without following its
redirect and hands the `Location` to the listener or to the paste prompt. Each fake counts
the requests it takes, so a refusal can show that nothing was dialled.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import pathlib
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator
from http import server
from typing import Any, override
from urllib import parse

import httpx2
import pytest

from agent6.config import mcp_sign_in
from agent6.providers import oauth_discovery, oauth_mcp
from agent6.ui.cli import entry

NAME = "s"
CODE = "code-do-not-print"
LEGACY = "2025-11-25"
MODERN = "2026-07-28"
PASTE = "Paste the callback URL the browser landed on (hidden): "

# An answer at a prompt: the text, or a function of everything printed so far.
type Answer = str | Callable[[str], str]


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@dataclasses.dataclass(slots=True)
class Fakes:
    """An MCP server at `/mcp` and its sign-in service, each counting what it takes.

    With `wire` empty the server answers 401 to every request without a valid token. LEGACY lets
    the handshake pass, and MODERN refuses `initialize` whatever it carries.
    """

    mcp: server.ThreadingHTTPServer | None = None
    auth: server.ThreadingHTTPServer | None = None
    wire: str = ""
    hits: list[tuple[str, str]] = dataclasses.field(default_factory=list)
    mcp_fields: list[tuple[str, dict[str, str]]] = dataclasses.field(default_factory=list)
    auth_fields: list[tuple[str, dict[str, str]]] = dataclasses.field(default_factory=list)
    # The `method` and the `Authorization` header of each POST to the MCP server, in order.
    methods: list[str] = dataclasses.field(default_factory=list)
    tokens: list[str] = dataclasses.field(default_factory=list)
    forms: list[dict[str, str]] = dataclasses.field(default_factory=list)
    valid: set[str] = dataclasses.field(default_factory=set)
    # A request with a token gets the 401 all the same, or a 403 that names these scopes.
    refuse_tokens: bool = False
    wanted: str = ""
    status: int = 401
    scope: str = "files:read"
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)
    resource: dict[str, Any] = dataclasses.field(default_factory=dict)
    redirect: dict[str, str] = dataclasses.field(default_factory=dict)
    revoke_status: int = 200
    revoke_echo: bool = False
    challenge: dict[str, str] = dataclasses.field(default_factory=dict)
    issued: int = 0
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)

    @property
    def url(self) -> str:
        assert self.mcp is not None
        return f"http://127.0.0.1:{self.mcp.server_port}/mcp"

    @property
    def issuer(self) -> str:
        assert self.auth is not None
        return f"http://127.0.0.1:{self.auth.server_port}"

    def close_mcp(self) -> None:
        """Stop the MCP server; its `url` then names a closed port."""
        assert self.mcp is not None
        self.mcp.shutdown()
        self.mcp.server_close()

    def count(self, who: str) -> int:
        return sum(1 for name, _ in self.hits if name == who)

    def paths(self, who: str) -> list[str]:
        return [path for name, path in self.hits if name == who]

    def as_issuer(self) -> dict[str, Any]:
        return {
            "issuer": self.issuer,
            "authorization_endpoint": f"{self.issuer}/authorize",
            "token_endpoint": f"{self.issuer}/token",
            "registration_endpoint": f"{self.issuer}/register",
            "revocation_endpoint": f"{self.issuer}/revoke",
            "code_challenge_methods_supported": ["S256"],
            "authorization_response_iss_parameter_supported": True,
            "token_endpoint_auth_methods_supported": ["none"],
            **self.metadata,
        }

    def as_resource(self) -> dict[str, Any]:
        return {
            "resource": self.url,
            "authorization_servers": [self.issuer],
            "scopes_supported": ["files:read", "files:write"],
            **self.resource,
        }

    def mcp_answer(
        self, method: str, path: str, body: bytes, auth: str
    ) -> tuple[int, dict[str, str], bytes]:
        with self.lock:
            self.hits.append(("mcp", f"{method} {path}"))
        if method == "GET":
            return 200, {}, json.dumps(self.as_resource()).encode()
        request = json.loads(body)
        asked = request["method"]
        with self.lock:
            self.methods.append(asked)
            self.tokens.append(auth)
        if self.wire == MODERN and asked == "initialize":
            error = {"code": -32020, "message": "Missing MCP-Protocol-Version header"}
            refused = {"jsonrpc": "2.0", "id": request["id"], "error": error}
            return 400, {}, json.dumps(refused).encode()
        handshake = asked == "initialize" or asked.startswith("notifications/")
        passes = self.wire == LEGACY and handshake
        known = not self.refuse_tokens and auth.removeprefix("Bearer ") in self.valid
        if known and self.wanted and not passes:
            header = f'Bearer error="insufficient_scope", scope="{self.wanted}"'
            return 403, {"www-authenticate": header}, b""
        if not known and not passes and self.status == 401:
            prm = f"http://127.0.0.1:{self.mcp.server_port if self.mcp else 0}"
            prm += "/.well-known/oauth-protected-resource/mcp"
            params = {"resource_metadata": prm, "scope": self.scope, **self.challenge}
            header = "Bearer " + ", ".join(f'{k}="{v}"' for k, v in params.items() if v)
            return 401, {"www-authenticate": header}, b""
        if "id" not in request:
            return 202, {}, b""
        results: dict[str, Any] = {
            "initialize": {"protocolVersion": LEGACY, "capabilities": {"tools": {}}},
            "tools/list": {"tools": [{"name": "echo", "inputSchema": {"type": "object"}}]},
            "tools/call": {"content": []},
        }
        if self.wire == MODERN:
            found: dict[str, Any] = {"supportedVersions": [MODERN], "capabilities": {"tools": {}}}
            results["server/discover"] = found
        answer: dict[str, Any] = {"jsonrpc": "2.0", "id": request["id"]}
        if asked in results:
            answer["result"] = results[asked]
        else:
            answer["error"] = {"code": -32601, "message": "Method not found"}
        return (self.status if self.status != 401 else 200), {}, json.dumps(answer).encode()

    def auth_answer(
        self, method: str, path: str, body: bytes, auth: str
    ) -> tuple[int, dict[str, str], bytes]:
        parts = parse.urlsplit(path)
        with self.lock:
            self.hits.append(("auth", f"{method} {parts.path}"))
        if parts.path == "/.well-known/oauth-authorization-server":
            return 200, {}, json.dumps(self.as_issuer()).encode()
        if parts.path == "/authorize":
            query = dict(parse.parse_qsl(parts.query))
            with self.lock:
                self.forms.append({"path": "/authorize", **query})
            back = {"code": CODE, "state": query["state"], "iss": self.issuer, **self.redirect}
            location = f"{query['redirect_uri']}?{parse.urlencode(back)}"
            return 302, {"location": location}, b""
        if parts.path == "/register":
            with self.lock:
                self.forms.append({"path": "/register", **json.loads(body)})
            return 201, {}, json.dumps({"client_id": "dyn-1"}).encode()
        form = dict(parse.parse_qsl(body.decode()))
        with self.lock:
            self.forms.append({"path": parts.path, "authorization": auth, **form})
        if parts.path == "/revoke":
            echo = {"error": "invalid_request", "error_description": f"{form['token']} {auth}"}
            return self.revoke_status, {}, json.dumps(echo if self.revoke_echo else {}).encode()
        return self.token(form)

    def token(self, form: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
        if form.get("grant_type") == "authorization_code":
            asked = next(f for f in reversed(self.forms) if f["path"] == "/authorize")
            digest = hashlib.sha256(form.get("code_verifier", "").encode()).digest()
            pkce = base64.urlsafe_b64encode(digest).decode().rstrip("=")
            if form.get("code") != CODE or pkce != asked["code_challenge"]:
                return 400, {}, b'{"error": "invalid_grant"}'
        with self.lock:
            self.issued += 1
            token = f"at-{self.issued}"
            self.valid.add(token)
        answer = {
            "access_token": token,
            "token_type": "Bearer",
            "expires_in": 3600,
            "refresh_token": f"rt-{self.issued}",
            "scope": "files:read",
        }
        return 200, {}, json.dumps(answer).encode()


def listen(
    answer: Callable[[str, str, bytes, str], tuple[int, dict[str, str], bytes]],
    fields: list[tuple[str, dict[str, str]]] | None = None,
) -> server.ThreadingHTTPServer:
    class _Handler(server.BaseHTTPRequestHandler):
        def _serve(self) -> None:
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            if fields is not None:
                target = f"{self.command} {parse.urlsplit(self.path).path}"
                fields.append((target, {k.lower(): v for k, v in self.headers.items()}))
            status, headers, raw = answer(
                self.command, self.path, body, self.headers.get("authorization") or ""
            )
            self.send_response(status)
            for key, value in {"content-type": "application/json", **headers}.items():
                self.send_header(key, value)
            self.send_header("content-length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            self._serve()

        def do_POST(self) -> None:
            self._serve()

        @override
        def log_message(self, format: str, *args: Any) -> None:
            return  # a test server must not print to stderr

    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


class Terminal:
    """The operator: answers each prompt in turn and keeps everything printed."""

    def __init__(self, capsys: pytest.CaptureFixture[str], answers: list[Answer]) -> None:
        self._capsys = capsys
        self._answers = answers
        self.printed = ""
        self.errors = ""

    def isatty(self) -> bool:
        return False

    def _take(self) -> None:
        captured = self._capsys.readouterr()
        self.printed += captured.out
        self.errors += captured.err

    def readline(self) -> str:
        self._take()
        if not self._answers:
            return ""
        answer = self._answers.pop(0)
        return (answer(self.printed) if callable(answer) else answer) + "\n"

    def both(self) -> tuple[str, str]:
        self._take()
        return self.printed, self.errors


def browse(printed: str, **changes: str) -> str:
    """Open the last authorization address printed; return where the service sends the browser."""
    url = next(line.strip() for line in reversed(printed.splitlines()) if "/authorize?" in line)
    return changed(httpx2.get(url, follow_redirects=False).headers["location"], **changes)


def changed(location: str, **changes: str) -> str:
    parts = parse.urlsplit(location)
    query = {**dict(parse.parse_qsl(parts.query)), **changes}
    return parse.urlunsplit(parts._replace(query=parse.urlencode(query)))


def serve(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> Iterator[Fakes]:
    """Yield both fakes, with the config home, the cwd and the return port in `tmp_path`."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    monkeypatch.chdir(tmp_path)
    port = free_port()
    monkeypatch.setattr(oauth_discovery, "REDIRECT_URI", f"http://127.0.0.1:{port}/auth/callback")
    found = Fakes()
    found.mcp = listen(found.mcp_answer, found.mcp_fields)
    found.auth = listen(found.auth_answer, found.auth_fields)
    yield found
    for httpd in (found.mcp, found.auth):
        httpd.shutdown()
        httpd.server_close()


def write_config(tmp_path: pathlib.Path, fakes: Fakes, **keys: str | bool) -> pathlib.Path:
    merged = {"protocol_version": LEGACY, **keys}
    lines = [f'url = "{fakes.url}"']
    lines += [f"{key} = {json.dumps(value)}" for key, value in merged.items()]
    path = tmp_path / "config.toml"
    path.write_text(
        "[mcp]\nenabled = true\n"
        f"[mcp.servers.{NAME}]\n" + "\n".join(lines) + "\n"
        '[mcp.servers.tool]\ncommand = ["true"]\n'
        '[mcp.servers.fixed]\nurl = "https://mcp.example.com/mcp"\ntoken_env = "MCP_TOKEN"\n'
        '[mcp.servers.plain]\nurl = "http://mcp.example.test/mcp"\n',
        encoding="utf-8",
    )
    return path


def drive(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    answers: list[Answer] | None = None,
) -> tuple[int, str, str]:
    """Run `agent6 ARGV` in process with `answers` at its prompts; return the code, out and err."""
    capsys.readouterr()
    terminal = Terminal(capsys, list(answers or []))
    monkeypatch.setattr(sys, "stdin", terminal)
    code = entry.main(argv)
    return code, *terminal.both()


def connect(
    tmp_path: pathlib.Path,
    fakes: Fakes,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    *args: str,
    answers: list[Answer] | None = None,
    name: str = NAME,
    **keys: str | bool,
) -> tuple[int, str, str]:
    """Run `agent6 connect mcp.NAME ARGS` over a config naming the fakes."""
    config = write_config(tmp_path, fakes, **keys)
    argv = ["--config", str(config), "connect", f"mcp.{name}", *args]
    return drive(capsys, monkeypatch, argv, answers)


def paste(printed: str) -> str:
    return browse(printed)


def stored() -> mcp_sign_in.SignIn | None:
    return mcp_sign_in.load(NAME)


def store(fakes: Fakes, **changes: Any) -> None:
    now = time.time()
    sign_in = mcp_sign_in.SignIn(
        binding=oauth_mcp.fingerprint(fakes.url, ""),
        issuer=fakes.issuer,
        token_endpoint=f"{fakes.issuer}/token",
        revocation_endpoint=f"{fakes.issuer}/revoke",
        iss_supported=True,
        resource=fakes.url,
        client_id="dyn-1",
        client_secret="",
        client_auth="none",
        access_token="stored-access",
        refresh_token="stored-refresh",
        issued_at=now - 60,
        expires_at=now + 3600,
        scope="files:read",
        scope_wanted="",
    )
    mcp_sign_in.save(NAME, dataclasses.replace(sign_in, **changes))
