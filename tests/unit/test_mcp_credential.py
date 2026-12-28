# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The credential a `url` MCP server's requests carry, over a fake sign-in service on 127.0.0.1.

The server's configured `url` is on this machine, so the loopback exception lets the stored
token endpoint be plain http on 127.0.0.1, dialled through the guard as a run dials it.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import logging
import pathlib
import threading
import time
from collections.abc import Iterator
from http import server
from typing import Any, override
from urllib import parse

import pytest

from agent6 import paths
from agent6.config import mcp_sign_in, secret_store
from agent6.mcp import credential
from agent6.providers import oauth_mcp

_URL = "http://127.0.0.1:9/mcp"
_NAME = "tracker"
_NOW = 1_000_000.0
_ACCESS = "access-token-do-not-print"
_REFRESH = "refresh-token-do-not-print"
_CLIENT_SECRET = "client-secret-do-not-print"
_NEEDS = f"server 'tracker' needs a sign-in: run agent6 connect mcp.{_NAME}"
_CANNOT = "server 'tracker' could not refresh the sign-in: "


@dataclasses.dataclass(slots=True)
class _Service:
    """A token endpoint that rotates its refresh token and refuses a spent one."""

    httpd: server.ThreadingHTTPServer | None = None
    forms: list[dict[str, str]] = dataclasses.field(default_factory=list)
    authorizations: list[str] = dataclasses.field(default_factory=list)
    refresh: str = _REFRESH
    issued: int = 0
    rotate: bool = True
    scope: str = ""
    delay_s: float = 0.0
    fixed: tuple[int, bytes] | None = None
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)

    @property
    def token_endpoint(self) -> str:
        assert self.httpd is not None
        return f"http://127.0.0.1:{self.httpd.server_port}/token"

    def answer(self, form: dict[str, str], authorization: str) -> tuple[int, bytes]:
        time.sleep(self.delay_s)
        with self.lock:
            self.forms.append(form)
            self.authorizations.append(authorization)
            if self.fixed is not None:
                return self.fixed
            if form.get("refresh_token") != self.refresh:
                return 400, json.dumps({"error": "invalid_grant"}).encode()
            self.issued += 1
            body: dict[str, Any] = {
                "access_token": f"at-{self.issued}",
                "token_type": "Bearer",
                "expires_in": 3600,
            }
            if self.rotate:
                self.refresh = body["refresh_token"] = f"rt-{self.issued}"
            if self.scope:
                body["scope"] = self.scope
            return 200, json.dumps(body).encode()


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> Iterator[_Service]:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    fake = _Service()

    class _Handler(server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            form = dict(parse.parse_qsl(body.decode()))
            status, raw = fake.answer(form, self.headers.get("authorization") or "")
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        @override
        def log_message(self, format: str, *args: Any) -> None:
            return  # a test server must not print to stderr

    fake.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=fake.httpd.serve_forever, daemon=True).start()
    yield fake
    fake.httpd.shutdown()
    fake.httpd.server_close()


def _store(service: _Service, **changes: Any) -> mcp_sign_in.SignIn:
    sign_in = mcp_sign_in.SignIn(
        binding=oauth_mcp.fingerprint(_URL, ""),
        issuer="http://127.0.0.1",
        token_endpoint=service.token_endpoint,
        revocation_endpoint="",
        iss_supported=True,
        resource=_URL,
        client_id="client-1",
        client_secret="",
        client_auth="none",
        access_token=_ACCESS,
        refresh_token=_REFRESH,
        issued_at=_NOW - 3_600,
        expires_at=_NOW + 3_600,
        scope="files:read",
        scope_wanted="",
    )
    sign_in = dataclasses.replace(sign_in, **changes)
    mcp_sign_in.save(_NAME, sign_in)
    return sign_in


def _credential(url: str = _URL, client_id: str = "") -> oauth_mcp.OAuthCredential:
    return oauth_mcp.OAuthCredential(_NAME, url, client_id, now=lambda: _NOW)


def _file() -> bytes:
    return paths.secrets_path().read_bytes()


# `bearer`


def test_no_stored_sign_in_sends_no_token_and_names_no_problem(service: _Service) -> None:
    assert _credential().bearer() == credential.Bearer()
    assert service.forms == []


def test_a_fresh_stored_token_is_sent_as_it_is(service: _Service) -> None:
    _store(service)
    held = _credential()
    assert held.bearer() == credential.Bearer(_ACCESS)
    assert held.bearer() == credential.Bearer(_ACCESS)
    assert service.forms == []


def test_a_token_close_to_its_expiry_is_refreshed_first_and_the_answer_saved(
    service: _Service,
) -> None:
    """The provider margin (60 s) applies; the rotated refresh token and the expiry are saved."""
    _store(service, expires_at=_NOW + 59)
    service.scope = "files:read files:write"
    assert _credential().bearer() == credential.Bearer("at-1")
    assert service.forms == [
        {
            "grant_type": "refresh_token",
            "refresh_token": _REFRESH,
            "resource": _URL,
            "client_id": "client-1",
        }
    ]
    saved = mcp_sign_in.load(_NAME)
    assert saved is not None
    assert (saved.access_token, saved.refresh_token) == ("at-1", "rt-1")
    assert (saved.issued_at, saved.expires_at) == (_NOW, _NOW + 3_600)
    assert saved.scope == "files:read files:write"


def test_a_token_outside_the_margin_is_not_refreshed(service: _Service) -> None:
    _store(service, expires_at=_NOW + 61)
    assert _credential().bearer() == credential.Bearer(_ACCESS)
    assert service.forms == []


def test_a_refresh_answer_without_a_refresh_token_or_scope_keeps_the_stored_ones(
    service: _Service,
) -> None:
    _store(service, expires_at=_NOW)
    service.rotate = False
    assert _credential().bearer() == credential.Bearer("at-1")
    saved = mcp_sign_in.load(_NAME)
    assert saved is not None
    assert (saved.refresh_token, saved.scope) == (_REFRESH, "files:read")


@pytest.mark.parametrize(
    ("answered", "stored"),
    [
        (
            'files:read\x07 bad"word files:write ' + "s" * 10_000,
            "files:write",
        ),
        ('bad"word caf\u00e9 ' + "s" * 10_000, "files:read"),
    ],
)
def test_a_refreshed_scope_is_stored_as_scope_tokens_inside_the_bound(
    service: _Service, answered: str, stored: str
) -> None:
    """A sign-in service's `scope` is a remote's text; an answer with no usable scope keeps ours."""
    _store(service, expires_at=_NOW)
    service.scope = answered
    assert _credential().bearer() == credential.Bearer("at-1")
    saved = mcp_sign_in.load(_NAME)
    assert saved is not None
    assert saved.scope == stored
    assert len(saved.scope) <= 1024


def test_the_stored_client_authentication_rides_the_refresh(service: _Service) -> None:
    _store(service, expires_at=_NOW, client_auth="basic", client_secret=_CLIENT_SECRET)
    assert _credential().bearer() == credential.Bearer("at-1")
    expected = base64.b64encode(f"client-1:{_CLIENT_SECRET}".encode()).decode()
    assert service.authorizations == [f"Basic {expected}"]
    assert "client_secret" not in service.forms[0]


def test_an_expired_token_without_a_refresh_token_needs_a_sign_in(service: _Service) -> None:
    _store(service, expires_at=_NOW, refresh_token="")
    assert _credential().bearer() == credential.Bearer(problem=_NEEDS)
    assert service.forms == []


@pytest.mark.parametrize(("url", "client_id"), [("http://127.0.0.1:10/mcp", ""), (_URL, "hand")])
def test_a_sign_in_bound_to_another_url_or_client_is_no_sign_in(
    service: _Service, url: str, client_id: str
) -> None:
    _store(service)
    assert _credential(url, client_id).bearer() == credential.Bearer()
    assert _credential(url, client_id).rejected("") == credential.Bearer(problem=_NEEDS)
    assert service.forms == []


def test_the_binding_encodes_its_two_settings_unambiguously() -> None:
    assert oauth_mcp.fingerprint("https://a.example/m", "cd") != oauth_mcp.fingerprint(
        "https://a.example/mc", "d"
    )


def test_a_server_off_this_machine_never_refreshes_at_this_machine(service: _Service) -> None:
    """The loopback exception follows the configured `url`, never the stored endpoint."""
    url = "https://mcp.example.com/mcp"
    _store(service, binding=oauth_mcp.fingerprint(url, ""), expires_at=_NOW)
    got = _credential(url).bearer()
    assert got.problem.startswith(_CANNOT) and "not a public address" in got.problem
    assert service.forms == []


def test_a_stored_sign_in_that_does_not_parse_is_the_problem(service: _Service) -> None:
    _store(service)
    with secret_store.writing_secrets(paths.effective_user()) as data:
        data["mcp"]["servers"][_NAME]["issued_at"] = "soon"
    for got in (_credential().bearer(), _credential().rejected(_ACCESS)):
        assert got.token == ""
        assert "[mcp.servers.tracker]" in got.problem and "`issued_at`" in got.problem
        assert _ACCESS not in got.problem and _REFRESH not in got.problem


# `rejected`


def test_a_401_with_no_stored_sign_in_needs_a_sign_in(service: _Service) -> None:
    assert _credential().rejected("") == credential.Bearer(problem=_NEEDS)


@pytest.mark.parametrize(
    ("private_headers", "problem"),
    [
        (False, _NEEDS),
        (
            True,
            "server 'tracker' returned HTTP 401: check [mcp.servers.tracker.headers] in"
            " secrets.toml; if the server supports OAuth, run agent6 connect mcp.tracker",
        ),
    ],
)
def test_a_sign_in_that_is_gone_is_a_problem_only_after_a_401(
    service: _Service, private_headers: bool, problem: str
) -> None:
    """Another process signed out: the next request goes without a token."""
    now = _NOW
    held = oauth_mcp.OAuthCredential(
        _NAME, _URL, "", private_headers=private_headers, now=lambda: now
    )
    _store(service)
    assert held.bearer() == credential.Bearer(_ACCESS)
    assert mcp_sign_in.delete(_NAME)
    now = _NOW + 3_600
    assert held.bearer() == credential.Bearer()
    assert held.rejected("") == credential.Bearer(problem=problem)
    assert service.forms == []


def test_a_401_takes_another_stored_token_without_a_refresh(service: _Service) -> None:
    """Another process refreshed, or the operator signed in again, since this token was read."""
    held = _credential()
    _store(service)
    assert held.bearer() == credential.Bearer(_ACCESS)
    _store(service, access_token="at-other")
    assert held.rejected(_ACCESS) == credential.Bearer("at-other")
    assert held.rejected("") == credential.Bearer("at-other")
    assert service.forms == []


def test_a_401_to_the_stored_token_refreshes_once(service: _Service) -> None:
    _store(service)
    held = _credential()
    assert held.bearer() == credential.Bearer(_ACCESS)
    assert held.rejected(_ACCESS) == credential.Bearer("at-1")
    assert held.bearer() == credential.Bearer("at-1")
    assert len(service.forms) == 1


def test_a_401_with_an_expired_stored_token_refreshes_it(service: _Service) -> None:
    """Another stored token is taken only while it is fresh."""
    _store(service, expires_at=_NOW)
    assert _credential().rejected("") == credential.Bearer("at-1")
    assert len(service.forms) == 1


def test_a_401_with_no_refresh_token_needs_a_sign_in(service: _Service) -> None:
    _store(service, refresh_token="")
    assert _credential().rejected(_ACCESS) == credential.Bearer(problem=_NEEDS)


@pytest.mark.parametrize(
    "answer",
    [
        (400, b'{"error": "invalid_grant"}'),
        (400, b'{"error": "invalid_client"}'),
        (401, b'{"error": "invalid_client"}'),
    ],
)
def test_a_refresh_refused_with_an_oauth_error_needs_a_sign_in_and_keeps_the_file(
    service: _Service, answer: tuple[int, bytes]
) -> None:
    _store(service)
    before = _file()
    service.fixed = answer
    assert _credential().rejected(_ACCESS) == credential.Bearer(problem=_NEEDS)
    assert _file() == before


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ((503, b"upstream down"), "token refresh failed: HTTP 503: upstream down"),
        ((503, b"x" * 2_000), "token refresh failed: HTTP 503: xxx"),
        ((429, b"slow down"), "token refresh failed: HTTP 429: slow down"),
        ((200, b"<html>"), "non-JSON response from http://127.0.0.1 token refresh (status 200)"),
        ((200, b'{"token_type": "Bearer"}'), "token refresh response carried no access_token"),
        ((302, b""), "token refresh redirected (HTTP 302)"),
        (
            (200, b"[" * 100_000 + b"]" * 100_000),
            "unreadable JSON response from http://127.0.0.1 token refresh (status 200):"
            " the value is nested 100000 levels deep; the limit is 100",
        ),
        (
            (200, b"[" * 5_000 + b"]" * 5_000),
            "unreadable JSON response from http://127.0.0.1 token refresh (status 200):"
            " the value is nested 5000 levels deep; the limit is 100",
        ),
    ],
    ids=["503", "503-long", "429", "html", "no-token", "302", "100000-deep", "5000-deep"],
)
def test_a_refresh_that_fails_otherwise_says_why_and_keeps_the_file(
    service: _Service, answer: tuple[int, bytes], reason: str
) -> None:
    """A failure that may pass must not cost a good grant."""
    _store(service)
    before = _file()
    service.fixed = answer
    got = _credential().rejected(_ACCESS)
    assert got.token == ""
    assert got.problem.startswith(_CANNOT) and reason in got.problem
    assert len(got.problem) <= len(_CANNOT) + 300
    assert _file() == before


@pytest.mark.parametrize(
    ("endpoint", "reason"),
    [
        (
            "http://example.com/token",
            "address 'http://example.com/token' is plain http off a loopback address",
        ),
        ("http://127.0.0.1:9/token", "could not reach http://127.0.0.1:9/token"),
    ],
)
def test_a_refused_or_unreachable_token_endpoint_says_why_and_keeps_the_file(
    service: _Service, endpoint: str, reason: str
) -> None:
    """The address check runs on every refresh: the stored endpoint is a remote's word."""
    _store(service, token_endpoint=endpoint)
    before = _file()
    got = _credential().rejected(_ACCESS)
    assert got.problem.startswith(_CANNOT) and reason in got.problem
    assert _file() == before


def test_an_expired_token_whose_refresh_fails_is_never_sent(service: _Service) -> None:
    _store(service, expires_at=_NOW)
    service.fixed = (503, b"later")
    got = _credential().bearer()
    assert got.token == "" and got.problem.startswith(_CANNOT)


# Two holders of one refresh token


def test_two_threads_on_one_credential_make_one_refresh(service: _Service) -> None:
    _store(service, expires_at=_NOW)
    service.delay_s = 0.5
    held = _credential()
    got: list[credential.Bearer] = []
    threads = [threading.Thread(target=lambda: got.append(held.bearer())) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert got == [credential.Bearer("at-1")] * 2
    assert len(service.forms) == 1


@pytest.mark.parametrize("call", ["bearer", "rejected"])
def test_two_processes_holding_one_refresh_token_make_one_refresh(
    service: _Service, call: str
) -> None:
    """The second holder reads the first's result under the lock beside `secrets.toml`."""
    _store(service, expires_at=_NOW if call == "bearer" else _NOW + 3_600)
    service.delay_s = 0.5
    holders = [_credential(), _credential()]
    got: list[credential.Bearer] = []

    def run(held: oauth_mcp.OAuthCredential) -> None:
        got.append(held.bearer() if call == "bearer" else held.rejected(_ACCESS))

    threads = [threading.Thread(target=run, args=(held,)) for held in holders]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert got == [credential.Bearer("at-1")] * 2
    assert len(service.forms) == 1
    saved = mcp_sign_in.load(_NAME)
    assert saved is not None and saved.refresh_token == "rt-1"


# `wants_scope`


def test_wanted_scopes_join_the_granted_and_earlier_ones_in_first_seen_order(
    service: _Service,
) -> None:
    _store(service, scope="files:read", scope_wanted="files:read issues:read")
    held = _credential()
    held.wants_scope('files:write issues:read bad"scope back\\slash café repo')
    saved = mcp_sign_in.load(_NAME)
    assert saved is not None
    assert saved.scope_wanted == "files:read issues:read files:write repo"
    held.wants_scope("admin")
    saved = mcp_sign_in.load(_NAME)
    assert saved is not None
    assert saved.scope_wanted == "files:read issues:read files:write repo admin"
    assert (saved.access_token, saved.refresh_token) == (_ACCESS, _REFRESH)


def test_wanted_scopes_stay_bounded(service: _Service) -> None:
    _store(service)
    _credential().wants_scope(" ".join(f"s{n:04}" for n in range(400)))
    saved = mcp_sign_in.load(_NAME)
    assert saved is not None
    assert len(saved.scope_wanted) <= 1024
    assert saved.scope_wanted.startswith("files:read s0000 s0001 ")
    assert saved.scope_wanted.endswith(" s0168")


def test_wanted_scopes_without_a_stored_sign_in_write_nothing(service: _Service) -> None:
    _credential().wants_scope("files:write")
    assert not paths.secrets_path().exists()


@pytest.mark.parametrize(
    ("changes", "mode"),
    [
        (None, 0o600),  # no secrets file
        ({"binding": "another server"}, 0o600),
        ({"scope_wanted": "files:read files:write"}, 0o600),  # nothing new to store
        ({}, 0o644),  # a file agent6 refuses to read
        ({}, 0o600),
    ],
)
def test_a_wanted_scope_names_the_command_stored_or_not(
    service: _Service, changes: dict[str, Any] | None, mode: int
) -> None:
    """A run's text ends in the command also when the scopes could not be kept for it."""
    if changes is not None:
        _store(service, **changes)
        paths.secrets_path().chmod(mode)
    assert _credential().wants_scope("files:write") == "run agent6 connect mcp.tracker"


# No secret leaves its place


def test_no_secret_in_a_repr_a_problem_or_a_log(
    service: _Service, caplog: pytest.LogCaptureFixture
) -> None:
    """A service that echoes the refresh token, split by a control character, still hides it."""
    caplog.set_level(logging.DEBUG)
    _store(service, client_auth="form", client_secret=_CLIENT_SECRET)
    held = _credential()
    assert held.bearer() == credential.Bearer(_ACCESS)
    assert held.secrets() == (_ACCESS, _REFRESH, _CLIENT_SECRET)
    service.fixed = (503, f"echo {_REFRESH[:7]}\x01{_REFRESH[7:]} {_CLIENT_SECRET}".encode())
    got = held.rejected(_ACCESS)
    assert got.problem.startswith(_CANNOT) and got.problem.isprintable()
    shown = [repr(held), repr(got), repr(credential.Bearer(_ACCESS)), got.problem, caplog.text]
    for secret in (_ACCESS, _REFRESH, _CLIENT_SECRET):
        assert not any(secret in text for text in shown), secret


def test_the_secrets_follow_a_rotation(service: _Service) -> None:
    held = _credential()
    assert held.secrets() == ()
    _store(service, expires_at=_NOW)
    assert held.bearer() == credential.Bearer("at-1")
    assert held.secrets() == ("at-1", "rt-1")


def test_a_bearer_holds_a_token_or_a_problem_never_both() -> None:
    with pytest.raises(ValueError, match="never both"):
        credential.Bearer("t", "p")
