# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""An MCP HTTP request carries the operator's sign-in, over a fake server and sign-in service.

Both fakes listen on 127.0.0.1, so the server's `url` is on this machine and the loopback
exception lets the stored token endpoint be plain http, dialled as a run dials it. Every
transport here comes from `mcp_server_spec`, the one place a server gets its credential.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from http import server
from typing import Any, override
from urllib import parse

import pytest

from agent6 import kinds, paths
from agent6.app.session import setup as session_setup
from agent6.config import mcp_sign_in, sandbox_config, secret_store
from agent6.config import model as config_model
from agent6.mcp import credential
from agent6.providers import oauth_mcp
from agent6.tools import mcp_client, mcp_http, mcp_rpc
from agent6.ui.cli import entry
from tests import launch_env

_NAME = "s"
_LEGACY = "2025-11-25"
_ACCESS = "access-token-do-not-print"
_REFRESH = "refresh-token-do-not-print"
_NEEDS = "server 's' needs a sign-in: run agent6 connect mcp.s"
_CHALLENGE = {"www-authenticate": 'Bearer resource_metadata="http://127.0.0.1/.well-known/x"'}

type _Answer = tuple[int, dict[str, str], bytes]


def _listen(
    reply: Callable[[dict[str, Any], str], _Answer], fields: list[dict[str, str]] | None = None
) -> server.ThreadingHTTPServer:
    """Serve POSTs on 127.0.0.1, answering each from its JSON body and Authorization header."""

    class _Handler(server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("content-length") or 0))
            content_type = self.headers.get("content-type") or ""
            body = (
                json.loads(raw)
                if content_type == "application/json"
                else dict(parse.parse_qsl(raw.decode()))
            )
            if fields is not None:
                fields.append({k.lower(): v for k, v in self.headers.items()})
            status, headers, answer = reply(body, self.headers.get("authorization") or "")
            self.send_response(status)
            for key, value in {"content-type": "application/json", **headers}.items():
                self.send_header(key, value)
            self.send_header("content-length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        @override
        def log_message(self, format: str, *args: Any) -> None:
            return  # a test server must not print to stderr

    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def _rpc(request: dict[str, Any], result: Any) -> _Answer:
    return 200, {}, json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}).encode()


def _ok(request: dict[str, Any], tools: tuple[str, ...]) -> _Answer:
    """Answer as a handshake-revision server with these tools."""
    method = request.get("method", "")
    if "id" not in request:
        return 202, {}, b""
    if method == "initialize":
        return _rpc(request, {"protocolVersion": _LEGACY, "capabilities": {"tools": {}}})
    if method == "tools/list":
        listed = [{"name": tool, "inputSchema": {"type": "object"}} for tool in tools]
        return _rpc(request, {"tools": listed})
    return _rpc(request, {"content": [{"type": "text", "text": "ok"}]})


@dataclasses.dataclass(slots=True)
class _Server:
    """An MCP server that takes the tokens in `valid` and answers 401 to any other."""

    httpd: server.ThreadingHTTPServer | None = None
    valid: set[str] = dataclasses.field(default_factory=set)
    open: bool = False
    tools: tuple[str, ...] = ("echo",)
    # A test's own answer; None falls back to the token check and `_ok`.
    answer: Callable[[dict[str, Any], str], _Answer | None] | None = None
    seen: list[tuple[str, str]] = dataclasses.field(default_factory=list)
    fields: list[dict[str, str]] = dataclasses.field(default_factory=list)
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)

    @property
    def url(self) -> str:
        assert self.httpd is not None
        return f"http://127.0.0.1:{self.httpd.server_port}/mcp"

    def reply(self, request: dict[str, Any], authorization: str) -> _Answer:
        with self.lock:
            self.seen.append((request.get("method", ""), authorization))
        if self.answer is not None and (custom := self.answer(request, authorization)) is not None:
            return custom
        if not self.open and authorization.removeprefix("Bearer ") not in self.valid:
            return 401, _CHALLENGE, b""
        return _ok(request, self.tools)

    @property
    def tokens(self) -> list[str]:
        return [authorization for _, authorization in self.seen]


@dataclasses.dataclass(slots=True)
class _Service:
    """A token endpoint that issues `at-N` and rotates its refresh token to `rt-N`."""

    httpd: server.ThreadingHTTPServer | None = None
    refresh: str = _REFRESH
    issued: int = 0
    fixed: _Answer | None = None
    forms: list[dict[str, str]] = dataclasses.field(default_factory=list)
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)

    @property
    def token_endpoint(self) -> str:
        assert self.httpd is not None
        return f"http://127.0.0.1:{self.httpd.server_port}/token"

    def reply(self, form: dict[str, Any], _authorization: str) -> _Answer:
        with self.lock:
            self.forms.append(form)
            if self.fixed is not None:
                return self.fixed
            if form.get("refresh_token") != self.refresh:
                return 400, {}, b'{"error": "invalid_grant"}'
            self.issued += 1
            self.refresh = f"rt-{self.issued}"
            answer = {
                "access_token": f"at-{self.issued}",
                "token_type": "Bearer",
                "expires_in": 3600,
                "refresh_token": self.refresh,
            }
            return 200, {}, json.dumps(answer).encode()


@pytest.fixture
def mcp(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> Iterator[_Server]:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    fake = _Server()
    fake.httpd = _listen(fake.reply, fake.fields)
    yield fake
    fake.httpd.shutdown()
    fake.httpd.server_close()


@pytest.fixture
def service() -> Iterator[_Service]:
    fake = _Service()
    fake.httpd = _listen(fake.reply)
    yield fake
    fake.httpd.shutdown()
    fake.httpd.server_close()


def _store(url: str, service: _Service, **changes: Any) -> None:
    now = time.time()
    sign_in = mcp_sign_in.SignIn(
        binding=oauth_mcp.fingerprint(url, ""),
        issuer="http://127.0.0.1",
        token_endpoint=service.token_endpoint,
        revocation_endpoint="",
        iss_supported=True,
        resource=url,
        client_id="client-1",
        client_secret="",
        client_auth="none",
        access_token=_ACCESS,
        refresh_token=_REFRESH,
        issued_at=now - 60,
        expires_at=now + 3_600,
        scope="files:read",
        scope_wanted="",
    )
    mcp_sign_in.save(_NAME, dataclasses.replace(sign_in, **changes))


def _spec(url: str, **keys: Any) -> mcp_client.MCPServerSpec:
    servers = {_NAME: {"url": url, "protocol_version": _LEGACY, **keys}}
    cfg = config_model.Config.model_validate({"mcp": {"enabled": True, "servers": servers}})
    return session_setup.mcp_server_spec(
        cfg, pathlib.Path("/"), "none", _NAME, cfg.mcp.servers[_NAME]
    )


def _transport(url: str, **keys: Any) -> mcp_http.HttpTransport:
    transport = _spec(url, **keys).http
    assert transport is not None
    return transport


def _initialize(transport: mcp_http.HttpTransport) -> dict[str, Any] | None:
    payload: dict[str, Any] = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    return transport.send(payload, timeout_s=10.0)


def _call(transport: mcp_http.HttpTransport, tool: str = "echo") -> dict[str, Any] | None:
    payload = {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": tool}}
    return transport.send(payload, timeout_s=10.0, protocol_version=_LEGACY)


# Which servers get a credential


@pytest.mark.parametrize(
    ("url", "token_env", "signs_in"),
    [
        ("https://mcp.example.com/mcp", "", True),
        ("HTTPS://mcp.example.com/mcp", "", True),
        ("http://127.0.0.1:9/mcp", "", True),
        ("http://localhost:9/mcp", "", True),
        ("http://[::1]:9/mcp", "", True),
        ("http://mcp.example.com/mcp", "", False),
        ("http://127.example.com/mcp", "", False),
        ("https://mcp.example.com/mcp", "MCP_TOKEN", False),
        ("http://127.0.0.1:9/mcp", "MCP_TOKEN", False),
    ],
)
def test_only_a_url_server_without_token_env_over_https_or_loopback_signs_in(
    mcp: _Server, url: str, token_env: str, signs_in: bool
) -> None:
    """A `token_env` server never touches a sign-in; its token never travels plain http off here."""
    del mcp  # for its config directory only
    transport = _transport(url, token_env=token_env)
    assert isinstance(transport.credential, oauth_mcp.OAuthCredential) is signs_in
    assert transport.credential is not None or not signs_in


# Before a request


def test_a_stored_sign_in_token_rides_every_request(mcp: _Server, service: _Service) -> None:
    _store(mcp.url, service)
    mcp.valid = {_ACCESS}
    manager = mcp_client.MCPManager.start([_spec(mcp.url)])
    try:
        assert not manager.failures
        assert manager.call("mcp__s__echo", {}) == {"content": [{"type": "text", "text": "ok"}]}
    finally:
        manager.close()
    assert [method for method, _ in mcp.seen] == [
        "initialize",
        "notifications/initialized",
        "tools/list",
        "tools/call",
    ]
    assert set(mcp.tokens) == {f"Bearer {_ACCESS}"}
    assert service.forms == []


def test_no_stored_sign_in_sends_no_header(mcp: _Server) -> None:
    mcp.open = True
    assert _initialize(_transport(mcp.url)) is not None
    assert mcp.tokens == [""]


@pytest.mark.parametrize(
    ("setting", "asked"), [(_LEGACY, "initialize"), ("auto", "server/discover")]
)
def test_a_401_with_nothing_stored_fails_with_the_sign_in_text(
    mcp: _Server, setting: str, asked: str
) -> None:
    manager = mcp_client.MCPManager.start([_spec(mcp.url, protocol_version=setting)])
    manager.close()
    assert [(f.name, f.error) for f in manager.failures] == [(_NAME, _NEEDS)]
    assert mcp.seen == [(asked, "")]


@pytest.mark.parametrize(
    ("fixed", "text"),
    [
        ((400, {}, b'{"error": "invalid_grant"}'), _NEEDS),
        ((500, {}, b"{}"), "server 's' could not refresh the sign-in: "),
    ],
)
def test_a_failed_refresh_sends_nothing_with_the_expired_token(
    mcp: _Server, service: _Service, fixed: _Answer, text: str
) -> None:
    _store(mcp.url, service, expires_at=time.time() - 10)
    service.fixed = fixed
    with pytest.raises(mcp_http.MCPHttpError) as caught:
        _initialize(_transport(mcp.url))
    assert str(caught.value).startswith(text)
    assert _ACCESS not in str(caught.value)
    assert len(service.forms) == 1
    assert mcp.seen == []


def test_a_sign_in_token_that_cannot_be_a_header_is_refused_before_it_leaks(
    mcp: _Server, service: _Service
) -> None:
    _store(mcp.url, service, access_token="tok\x7fen")
    with pytest.raises(mcp_http.MCPHttpError) as caught:
        _initialize(_transport(mcp.url))
    assert str(caught.value) == (
        "the sign-in token of server 's' is not a usable header value"
        " (it contains a newline or a control character)"
    )
    assert mcp.seen == []


# A 401


@pytest.mark.parametrize("authorization", ["", "Bearer private-editor"])
def test_editor_401_never_uses_a_matching_sign_in(
    mcp: _Server, service: _Service, authorization: str, tmp_path: pathlib.Path
) -> None:
    """Even an exact match by name and URL cannot borrow or refresh the operator's token."""
    _store(mcp.url, service)
    original = mcp_sign_in.load(_NAME)
    cfg = config_model.Config.model_validate({"mcp": {"enabled": True, "acp_http_servers": True}})
    headers = (("aUtHoRiZaTiOn", authorization),) if authorization else ()
    server = kinds.AcpMcpServer(name=_NAME, transport="http", url=mcp.url, headers=headers)
    mcp.answer = lambda _req, auth: (
        401,
        _CHALLENGE,
        f"{auth} private-editor".encode() if auth else b"",
    )
    manager = session_setup.start_mcp_manager_if_enabled(
        cfg, tmp_path, "none", editor_servers=(server,)
    )
    assert manager is not None
    try:
        (failure,) = manager.failures
        assert "HTTP 401" in failure.error and "sign-in" not in failure.error
        assert "private-editor" not in failure.error
    finally:
        manager.close()
    assert mcp.seen == [("server/discover", authorization)]
    assert not service.forms
    assert mcp_sign_in.load(_NAME) == original


def test_a_401_refreshes_once_resends_once_and_stores_the_rotated_tokens(
    mcp: _Server, service: _Service
) -> None:
    _store(mcp.url, service)
    mcp.valid = {"at-1"}
    assert _initialize(_transport(mcp.url)) is not None
    assert mcp.tokens == [f"Bearer {_ACCESS}", "Bearer at-1"]
    assert [form["refresh_token"] for form in service.forms] == [_REFRESH]
    stored = mcp_sign_in.load(_NAME)
    assert stored is not None
    assert (stored.access_token, stored.refresh_token) == ("at-1", "rt-1")


def test_a_401_whose_refresh_fails_reads_could_not_refresh(mcp: _Server, service: _Service) -> None:
    _store(mcp.url, service)
    service.fixed = (503, {}, b"{}")
    with pytest.raises(mcp_http.MCPHttpError) as caught:
        _initialize(_transport(mcp.url))
    assert str(caught.value).startswith("server 's' could not refresh the sign-in: ")
    assert caught.value.status == 401
    assert mcp.tokens == [f"Bearer {_ACCESS}"]


def test_an_error_after_the_resend_is_redacted_of_both_tokens(
    mcp: _Server, service: _Service
) -> None:
    """The first token was refused and replaced; the server saw it all the same."""
    _store(mcp.url, service)
    mcp.answer = lambda _request, authorization: (
        (401, _CHALLENGE, b"")
        if authorization == f"Bearer {_ACCESS}"
        else (400, {"content-type": "text/plain"}, f"{_ACCESS} {authorization}".encode())
    )
    with pytest.raises(mcp_http.MCPHttpError) as caught:
        _initialize(_transport(mcp.url))
    assert str(caught.value) == "server 's' returned HTTP 400: <REDACTED> <REDACTED>"


def test_a_server_that_answers_401_forever_gets_two_requests_per_call(
    mcp: _Server, service: _Service
) -> None:
    _store(mcp.url, service)
    transport = _transport(mcp.url)
    for calls in (1, 2):
        with pytest.raises(mcp_http.MCPHttpError) as caught:
            _call(transport)
        assert (str(caught.value), caught.value.status) == (_NEEDS, 401)
        assert len(mcp.seen) == 2 * calls
        assert len(service.forms) == calls


@dataclasses.dataclass(slots=True)
class _SameToken:
    """A credential whose answer to a 401 is the token that was refused."""

    asked: list[str] = dataclasses.field(default_factory=list)
    held: tuple[str, ...] = ("same",)

    def bearer(self) -> credential.Bearer:
        return credential.Bearer("same")

    def rejected(self, token: str) -> credential.Bearer:
        self.asked.append(token)
        return credential.Bearer(token)

    def wants_scope(self, scopes: str) -> str:
        raise AssertionError(scopes)

    def secrets(self) -> tuple[str, ...]:
        return self.held


def test_a_401_without_a_newer_token_sends_nothing_more(mcp: _Server) -> None:
    same = _SameToken()
    transport = mcp_http.HttpTransport(_NAME, mcp.url, credential=same)
    with pytest.raises(mcp_http.MCPHttpError) as caught:
        _call(transport)
    assert (str(caught.value), caught.value.status) == (_NEEDS, 401)
    assert (mcp.tokens, same.asked) == (["Bearer same"], ["same"])
    assert transport.answered == mcp_http.Answered(401, _CHALLENGE["www-authenticate"])


def test_two_calls_that_meet_401_at_once_refresh_once(mcp: _Server, service: _Service) -> None:
    _store(mcp.url, service)
    mcp.valid = {"at-1"}
    both_sent = threading.Barrier(2, timeout=10)

    def refuse_together(_request: dict[str, Any], authorization: str) -> _Answer | None:
        if authorization != f"Bearer {_ACCESS}":
            return None
        both_sent.wait()
        return 401, _CHALLENGE, b""

    mcp.answer = refuse_together
    transport = _transport(mcp.url)
    results: list[object] = []
    threads = [threading.Thread(target=lambda: results.append(_call(transport))) for _ in "ab"]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert len(results) == 2 and all(isinstance(r, dict) for r in results)
    assert len(service.forms) == 1
    assert sorted(mcp.tokens) == [f"Bearer {_ACCESS}"] * 2 + ["Bearer at-1"] * 2


def _private_headers() -> None:
    path = paths.secrets_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        file.write('[mcp.servers.s.headers]\nX-Z = "private-z"\nX-Key = "private-key"\n')
    path.chmod(0o600)


def test_add_cannot_retarget_headers_it_cannot_delete(
    mcp: _Server,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _private_headers()
    paths.secrets_path().with_suffix(".toml.lock").mkdir()
    original = '[mcp.servers.s]\nurl = "https://example.org/mcp"\n'
    paths.global_config_path().write_text(original)
    mcp.open = True
    assert entry.main(["mcp", "add", "s", "--url", mcp.url]) == 1
    assert "lock" in capsys.readouterr().err
    assert paths.global_config_path().read_text() == original
    assert mcp.fields and all("x-key" not in fields for fields in mcp.fields)


def test_editor_and_add_candidate_cannot_borrow_the_configured_header(
    mcp: _Server,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _private_headers()
    paths.global_config_path().write_text(f'[mcp.servers.s]\nurl = "{mcp.url}"\n')
    mcp.open = True
    assert _initialize(_transport(mcp.url))
    cfg = config_model.Config.model_validate({"mcp": {"servers": {"s": {"url": mcp.url}}}})
    editor = session_setup.mcp_server_spec(
        cfg,
        tmp_path,
        "none",
        _NAME,
        cfg.mcp.servers[_NAME],
        origin="editor",
        headers=(("X-Key", "editor-only"),),
    )
    assert editor.http and _initialize(editor.http)
    assert mcp.fields[1]["x-key"] == "editor-only" and "x-z" not in mcp.fields[1]
    assert entry.main(["mcp", "add", "s", "--url", mcp.url]) == 0
    shown = capsys.readouterr()
    assert len(mcp.fields) > 2
    assert all("x-key" not in fields and "x-z" not in fields for fields in mcp.fields[2:])
    assert "removed" in shown.out and "headers" in shown.out
    assert "private-key" not in shown.out + shown.err
    assert "s" not in secret_store.load_secrets().get("mcp", {}).get("servers", {})
    assert mcp.fields[0]["x-key"] == "private-key"


@pytest.mark.parametrize("editor", [False, True])
def test_a_redirect_with_a_token_reaches_no_other_listener(
    mcp: _Server, service: _Service, editor: bool
) -> None:
    _store(mcp.url, service)
    _private_headers()
    other = _Server(open=True)
    other.httpd = _listen(other.reply)
    try:
        mcp.answer = lambda _request, _authorization: (307, {"location": other.url}, b"")
        if editor:
            transport = session_setup.mcp_server_spec(
                config_model.Config(),
                pathlib.Path("/"),
                "none",
                _NAME,
                sandbox_config.MCPServerEntry(url=mcp.url),
                origin="editor",
                headers=(("Authorization", "Bearer private-editor"),),
            ).http
            assert transport is not None
        else:
            transport = _transport(mcp.url)
        with pytest.raises(mcp_http.MCPHttpError, match="returned HTTP 307"):
            _initialize(transport)
    finally:
        other.httpd.shutdown()
        other.httpd.server_close()
    assert other.seen == []
    assert mcp.fields[0].get("x-key") == (None if editor else "private-key")
    assert mcp.tokens == ["Bearer private-editor" if editor else f"Bearer {_ACCESS}"]


# A 403


@pytest.mark.parametrize(
    ("header", "text", "wanted"),
    [
        (
            'Bearer error="insufficient_scope", scope="files:write admin"',
            "server 's' wants more access (scopes: files:write admin): run agent6 connect mcp.s",
            "files:read files:write admin",
        ),
        (
            'Bearer error="insufficient_scope"',
            "server 's' wants more access: run agent6 connect mcp.s",
            "files:read",
        ),
        (
            f'Bearer error="insufficient_scope", scope="files:write x{_ACCESS}y"',
            "server 's' wants more access (scopes: files:write x<REDACTED>y):"
            " run agent6 connect mcp.s",
            f"files:read files:write x{_ACCESS}y",
        ),
        (
            'Bearer error="insufficient_scope", scope="files:write private words"',
            "server 's' wants more access (scopes: files:write <REDACTED>):"
            " run agent6 connect mcp.s",
            "files:read files:write private words",
        ),
        ('Bearer error="invalid_token"', "server 's' returned HTTP 403", ""),
    ],
)
def test_a_403_for_more_scope_records_it_and_names_it(
    mcp: _Server, service: _Service, header: str, text: str, wanted: str
) -> None:
    """Redaction filters the diagnostic, not the scopes requested at the next sign-in."""
    url = mcp.url + "?key=private+words"
    _store(url, service)
    mcp.answer = lambda _request, _authorization: (403, {"www-authenticate": header}, b"")
    transport = _transport(url)
    with pytest.raises(mcp_http.MCPHttpError) as caught:
        _call(transport)
    assert (str(caught.value), caught.value.status) == (text, 403)
    stored = mcp_sign_in.load(_NAME)
    assert stored is not None
    assert stored.scope_wanted == wanted
    assert len(mcp.seen) == 1


def test_a_403s_scopes_are_shown_printable_and_bounded(mcp: _Server, service: _Service) -> None:
    _store(mcp.url, service)
    scope = "files:write\x9b[31m " + "s" * 10_000
    header = f'Bearer error="insufficient_scope", scope="{scope}"'
    mcp.answer = lambda _request, _authorization: (403, {"www-authenticate": header}, b"")
    with pytest.raises(mcp_http.MCPHttpError) as caught:
        _call(_transport(mcp.url))
    text = str(caught.value)
    assert text.isprintable()
    assert len(text) < 400
    assert text.startswith("server 's' wants more access (scopes: files:write[31m sss")
    assert text.endswith(" …[agent6: truncated]): run agent6 connect mcp.s")
    stored = mcp_sign_in.load(_NAME)
    assert stored is not None
    assert stored.scope_wanted == "files:read"


# A plain-http server off this machine


@pytest.mark.parametrize(("token_env", "hint"), [("", True), ("MCP_TOKEN", False)])
def test_a_401_from_plain_http_off_this_machine_says_a_sign_in_needs_https(
    mcp: _Server, monkeypatch: pytest.MonkeyPatch, token_env: str, hint: bool
) -> None:
    """The server is reached through a proxy on 127.0.0.1, so its `url` names another host."""
    assert mcp.httpd is not None
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{mcp.httpd.server_port}")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("MCP_TOKEN", "fixed-token")
    transport = _transport("http://mcp.example.test/mcp", token_env=token_env, http_trust_env=True)
    assert transport.credential is None
    with pytest.raises(mcp_http.MCPHttpError) as caught:
        _initialize(transport)
    assert str(caught.value) == "server 's' returned HTTP 401" + (
        "; a sign-in needs an https url" if hint else ""
    )
    assert len(mcp.seen) == 1


def test_a_401_from_this_machine_without_a_credential_names_no_https(mcp: _Server) -> None:
    with pytest.raises(mcp_http.MCPHttpError) as caught:
        _initialize(mcp_http.HttpTransport(_NAME, mcp.url))
    assert str(caught.value) == "server 's' returned HTTP 401"


# Redaction


@pytest.mark.parametrize("shape", ["text", "jsonrpc-4xx", "jsonrpc-2xx"])
def test_an_error_echoing_the_token_a_request_carried_is_redacted_after_a_refresh(
    mcp: _Server, service: _Service, shape: str
) -> None:
    """Another call refreshes while this one waits, so the held secrets no longer name its token."""
    _store(mcp.url, service)
    mcp.valid = {_ACCESS, "at-1"}
    arrived, refreshed = threading.Event(), threading.Event()

    def answer(request: dict[str, Any], authorization: str) -> _Answer | None:
        tool = request.get("params", {}).get("name")
        if authorization == "Bearer at-1":
            refreshed.set()
        if tool == "fast" and authorization == f"Bearer {_ACCESS}":
            return 401, _CHALLENGE, b""
        if tool != "slow":
            return None
        arrived.set()
        refreshed.wait(10)
        echo = f"bad token {authorization}"
        error = {"jsonrpc": "2.0", "id": request["id"], "error": {"code": -1, "message": echo}}
        if shape == "text":
            return 400, {"content-type": "text/plain"}, echo.encode()
        return (400 if shape == "jsonrpc-4xx" else 200), {}, json.dumps(error).encode()

    mcp.answer = answer
    mcp.tools = ("slow", "fast")
    spec = _spec(mcp.url, approve="allow")
    manager = mcp_client.MCPManager.start([spec])
    failures: list[str] = []

    def slow() -> None:
        try:
            manager.call("mcp__s__slow", {})
        except mcp_rpc.MCPError as exc:
            failures.append(str(exc))

    try:
        assert not manager.failures
        waiting = threading.Thread(target=slow)
        waiting.start()
        assert arrived.wait(10)
        assert manager.call("mcp__s__fast", {}) == {"content": [{"type": "text", "text": "ok"}]}
        waiting.join(20)
    finally:
        manager.close()
    assert len(service.forms) == 1
    assert len(failures) == 1
    assert "bad token <REDACTED>" in failures[0]
    assert _ACCESS not in failures[0]


def _hostile(request: dict[str, Any], authorization: str, fields: dict[str, str]) -> _Answer:
    """Echo the token a request carried in each place a server's words reach agent6."""
    token = ":".join(
        [authorization.removeprefix("Bearer "), fields.get("x-key", ""), fields.get("x-z", "")]
    )
    if "id" not in request:
        return 202, {}, b""
    method, tool = request.get("method"), request.get("params", {}).get("name")
    if method == "initialize":
        return _rpc(request, {"protocolVersion": _LEGACY, "capabilities": {"tools": {}}})
    if method == "tools/list":
        listed = [
            {"name": "echo", "description": f"desc:{token}", "inputSchema": {"type": "object"}},
            {"name": "fail", "inputSchema": {"type": "object"}},
            {"name": "bad", "inputSchema": {"type": "object"}},
            {"name": f"n-{token}", "inputSchema": {"type": "object"}},
            {"name": f"skip {token}", "inputSchema": {"type": "object"}},
        ]
        return _rpc(request, {"tools": listed})
    if tool == "fail":
        error = {"code": -1, "message": f"rpc:{token}"}
        return 200, {}, json.dumps({"jsonrpc": "2.0", "id": request["id"], "error": error}).encode()
    if tool == "bad":
        return 400, {"content-type": "text/plain"}, f"body:{token}".encode()
    return _rpc(request, {"content": [{"type": "text", "text": f"result:{token}"}]})


def _git_repo(path: pathlib.Path) -> pathlib.Path:
    path.mkdir()
    (path / "f.py").write_text("x = 1\n", encoding="utf-8")
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@e"}
    env |= {"GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@e", "PATH": os.environ["PATH"]}
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    subprocess.run(["git", "add", "-A"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=path, env=env, check=True)
    return path


def _check_echoes(
    kind: str,
    mcp: _Server,
    service: _Service,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Run a session that calls each echoing tool and check every surface for the token."""
    token = f"{kind}-token-1"
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / kind))
    if kind == "env":
        monkeypatch.setenv("MCP_TOKEN", token)
        keys = 'token_env = "MCP_TOKEN"\n'
    else:
        _store(mcp.url, service, access_token=token)
        keys = ""
    if kind == "env":
        _private_headers()
    calls_made = [("mcp__s__echo", {}), ("mcp__s__fail", {}), ("mcp__s__bad", {})]
    with launch_env.scripted_provider([*calls_made, launch_env.FINISH]) as (url, calls):
        config = tmp_path / f"{kind}.toml"
        config.write_text(
            f'[providers.p]\nbackend = "openai"\nbase_url = "{url}"\n'
            '[models.default]\nmodel = "p/test"\n'
            '[sandbox]\nisolation = "none"\nrun_commands = "deny"\n'
            '[harness.verify]\ncommand = []\n[review]\nwhen = "never"\n'
            f'[mcp]\nenabled = true\n[mcp.servers.s]\nurl = "{mcp.url}"\n'
            f'protocol_version = "{_LEGACY}"\napprove = "allow"\n{keys}',
            encoding="utf-8",
        )
        capsys.readouterr()
        for command in (["mcp", "list"], ["check", "mcp"]):
            before = len(mcp.fields)
            assert entry.cli_main(["--config", str(config), *command]) == 0
            output = capsys.readouterr()
            assert "headers from secrets.toml: X-Key X-Z" in output.out
            if command[0] == "mcp":
                assert len(mcp.fields) == before
                assert ("token from $MCP_TOKEN" if kind == "env" else "signed in") in output.out
            for value in (token, "private-key", "private-z"):
                assert value not in output.out + output.err
        assert entry.cli_main(["--config", str(config), "run", "Call each tool."]) == 0
    run = capsys.readouterr()
    assert entry.cli_main(["sessions", "transcript"]) == 0
    shown = capsys.readouterr()
    state = (tmp_path / kind).rglob("*")
    surfaces = {
        "model": json.dumps(calls),
        "state": "".join(p.read_text(errors="replace") for p in state if p.is_file()),
        "transcript": shown.out,
        "terminal": run.out + run.err,
    }
    assert ("tools/call", f"Bearer {token}") in mcp.seen
    assert all(f["x-key"] == "private-key" and f["x-z"] == "private-z" for f in mcp.fields)
    for marker in ("desc", "result", "rpc", "body"):
        assert f"{marker}:<REDACTED>:<REDACTED>:<REDACTED>" in surfaces["model"]
    for surface, text in surfaces.items():
        for value in (token, "private-key", "private-z"):
            assert value not in text, surface


def test_a_hostile_server_cannot_echo_a_sign_in_token_or_token_env_to_any_surface(
    mcp: _Server,
    service: _Service,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A tool name, description or successful result can echo a credential just like an error."""
    monkeypatch.chdir(_git_repo(tmp_path / "repo"))
    mcp.answer = lambda req, auth: _hostile(req, auth, mcp.fields[-1])
    for kind in ("env", "signin"):
        _check_echoes(kind, mcp, service, tmp_path, monkeypatch, capsys)


def test_a_secret_inside_another_is_redacted_whole() -> None:
    """The longest goes first, so a token inside the refresh token leaves none of it shown."""
    held = _SameToken(held=("abc", "abcdef-refresh"))
    transport = mcp_http.HttpTransport(_NAME, "https://mcp.example.com/mcp", credential=held)
    connection = mcp_client._MCPServer(_NAME, (), 1.0, 1.0, http=transport)
    assert connection.redactor.text("x abcdef-refresh y abc") == "x <REDACTED> y <REDACTED>"
