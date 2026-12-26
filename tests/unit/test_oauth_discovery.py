# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Finding a `url` MCP server's sign-in service, and the guard on every address a remote names.

The suite scenarios run over a fake MCP server and a fake sign-in service on 127.0.0.1, so they
exercise the loopback exception. The guard's own tests stub the resolver and the sender.
"""

from __future__ import annotations

import base64
import dataclasses
import gzip
import json
import pathlib
import shutil
import socket
import ssl
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from http import server
from typing import Any, override
from urllib import parse

import httpx2
import pytest

from agent6.mcp import challenge as challenge_header
from agent6.providers import oauth_discovery, oauth_guard, oauth_protocol, provider_types, transport
from agent6.ui.cli import mcp_sign_in_flow

_PRM = "/.well-known/oauth-protected-resource"
_ASM = "/.well-known/oauth-authorization-server"
_OIDC = "/.well-known/openid-configuration"


@dataclasses.dataclass(frozen=True, slots=True)
class _Seen:
    method: str
    path: str
    headers: dict[str, str]
    body: bytes


# A route answers (status, JSON body, extra headers), or raw bytes for a non-JSON body.
_Answer = tuple[int, Any, dict[str, str]]


@dataclasses.dataclass(slots=True)
class _Fake:
    """One HTTP server on 127.0.0.1 that answers its routes and records every request."""

    httpd: server.ThreadingHTTPServer
    routes: dict[tuple[str, str], _Answer | Callable[[_Seen], _Answer]]
    seen: list[_Seen]

    @property
    def base(self) -> str:
        host = str(self.httpd.server_address[0])
        return f"http://{f'[{host}]' if ':' in host else host}:{self.httpd.server_port}"

    def paths(self) -> list[str]:
        return [seen.path for seen in self.seen]


class _ServerV6(server.ThreadingHTTPServer):
    address_family = socket.AF_INET6


def _start(host: str = "127.0.0.1") -> _Fake:
    routes: dict[tuple[str, str], Any] = {}
    seen: list[_Seen] = []

    class _Handler(server.BaseHTTPRequestHandler):
        def _answer(self) -> None:
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            path = parse.urlsplit(self.path).path
            request = _Seen(
                self.command, path, {k.lower(): v for k, v in self.headers.items()}, body
            )
            seen.append(request)
            route = routes.get((self.command, path), (404, {"error": "not_found"}, {}))
            status, payload, headers = route(request) if callable(route) else route
            raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(raw)))
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                return  # the client stopped reading at its cap

        def do_GET(self) -> None:
            self._answer()

        def do_POST(self) -> None:
            self._answer()

        @override
        def log_message(self, format: str, *args: Any) -> None:
            return  # a test server must not print to stderr

    kind = _ServerV6 if ":" in host else server.ThreadingHTTPServer
    httpd = kind((host, 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return _Fake(httpd, routes, seen)


def _has_ipv6_loopback() -> bool:
    try:
        with socket.socket(socket.AF_INET6) as probe:
            probe.bind(("::1", 0))
    except OSError:
        return False
    return True


@pytest.fixture
def fakes() -> Iterator[tuple[_Fake, _Fake]]:
    """A fake MCP server and a fake sign-in service, each on its own port."""
    mcp, auth = _start(), _start()
    yield mcp, auth
    for fake in (mcp, auth):
        fake.httpd.shutdown()
        fake.httpd.server_close()


def _serve(
    mcp: _Fake,
    auth: _Fake,
    *,
    prm_path: str = f"{_PRM}/mcp",
    in_challenge: bool = True,
    challenge_scope: str = "",
    prm: dict[str, Any] | None = None,
    prefix: str = "",
    metadata_path: str = _ASM,
    metadata: dict[str, Any] | None = None,
    registration: dict[str, Any] | None = None,
) -> str:
    """Set up the suite's two fakes and return the MCP server's `url`.

    The keywords follow the suite's `createServer` and `createAuthServer` options.
    """
    url = f"{mcp.base}/mcp"
    issuer = f"{auth.base}{prefix}"
    params = [] if not challenge_scope else [f'scope="{challenge_scope}"']
    params += [f'resource_metadata="{mcp.base}{prm_path}"'] if in_challenge else []
    header = ", ".join(['Bearer error="invalid_token"', *params])
    mcp.routes[("POST", "/mcp")] = (401, {"error": "unauthorized"}, {"www-authenticate": header})
    resource = mcp.base if prm_path == _PRM else url
    mcp.routes[("GET", prm_path)] = (
        200,
        {"resource": resource, "authorization_servers": [issuer], **(prm or {})},
        {},
    )
    auth.routes[("GET", metadata_path)] = (
        200,
        {
            "issuer": issuer,
            "authorization_endpoint": f"{auth.base}{prefix}/authorize",
            "token_endpoint": f"{auth.base}{prefix}/token",
            "registration_endpoint": f"{auth.base}{prefix}/register",
            "response_types_supported": ["code"],
            "code_challenge_methods_supported": ["S256"],
            "authorization_response_iss_parameter_supported": True,
            "token_endpoint_auth_methods_supported": ["none"],
            **(metadata or {}),
        },
        {},
    )
    answer = {"client_id": "test-client-id", "client_secret": "test-client-secret"}
    auth.routes[("POST", f"{prefix}/register")] = (201, registration or answer, {})
    auth.routes[("POST", f"{prefix}/token")] = (
        200,
        {"access_token": "test-token", "token_type": "Bearer", "expires_in": 3600},
        {},
    )
    return url


@dataclasses.dataclass(frozen=True, slots=True)
class _Flow:
    resource: oauth_discovery.ProtectedResource
    server: oauth_discovery.AuthServer
    registration: oauth_discovery.Registration
    scope: str
    grant: oauth_protocol.TokenGrant


def _sign_in(
    url: str, *, client_id: str = "", client_secret: str = "", trust_env: bool = False
) -> _Flow:
    """Run discovery as `agent6 connect` will, then trade a code at the token endpoint."""
    refused = httpx2.post(url, json={"jsonrpc": "2.0", "id": 1}, trust_env=False)
    assert refused.status_code == 401
    challenge = challenge_header.parse_challenge(refused.headers["www-authenticate"])
    guard = oauth_guard.Guard.for_server(url, trust_env=trust_env)
    resource = oauth_discovery.find_resource(url, challenge, guard)
    found = oauth_discovery.find_auth_server(resource.issuer, guard)
    registration = oauth_discovery.register(
        found, guard, client_id=client_id, client_secret=client_secret
    )
    grant = oauth_protocol.exchange_code(
        found.token_endpoint,
        registration.client_id,
        code="code-1",
        verifier="v" * 43,
        redirect_uri=oauth_discovery.REDIRECT_URI,
        provider="mcp.tracker",
        label="MCP server tracker",
        extra={"resource": resource.resource},
        client_auth=registration.client_auth,
        post=guard.post_form,
    )
    scope = oauth_discovery.choose_scope(challenge, resource, found)
    return _Flow(resource, found, registration, scope, grant)


def _form(seen: _Seen) -> dict[str, str]:
    return dict(parse.parse_qsl(seen.body.decode()))


def _token_request(auth: _Fake) -> _Seen:
    return next(seen for seen in auth.seen if seen.path.endswith("/token"))


def test_metadata_default(fakes: tuple[_Fake, _Fake]) -> None:
    """`auth/metadata-default`: the challenge names the path-based metadata; the root is untouched.

    Checks `prm-pathbased-requested`, `prm-priority-order`, `authorization-server-metadata`,
    `client-registration` and `token-request`, and RFC 8707's `resource` on the token request.
    """
    mcp, auth = fakes
    url = _serve(mcp, auth)
    flow = _sign_in(url)
    assert mcp.paths() == ["/mcp", f"{_PRM}/mcp"]
    assert auth.paths() == [_ASM, "/register", "/token"]
    assert flow.resource.resource == url
    assert _form(_token_request(auth))["resource"] == url
    assert flow.grant.access_token == "test-token"


def test_metadata_var1(fakes: tuple[_Fake, _Fake]) -> None:
    """`auth/metadata-var1`: no `resource_metadata`, and the issuer's OpenID Connect metadata.

    Checks `prm-pathbased-requested` and `authorization-server-metadata`.
    """
    mcp, auth = fakes
    url = _serve(mcp, auth, in_challenge=False, metadata_path=_OIDC)
    _sign_in(url)
    assert mcp.paths() == ["/mcp", f"{_PRM}/mcp"]
    assert auth.paths()[:2] == [_ASM, _OIDC]


def test_metadata_var2(fakes: tuple[_Fake, _Fake]) -> None:
    """`auth/metadata-var2`: the server's metadata at the root, an issuer with a path.

    Checks `authorization-server-metadata-wrong-path` (the root address is never asked) and
    that the bare origin the metadata names goes out as `resource` as named.
    """
    mcp, auth = fakes
    url = _serve(
        mcp,
        auth,
        prm_path=_PRM,
        in_challenge=False,
        prefix="/tenant1",
        metadata_path=f"{_ASM}/tenant1",
    )
    flow = _sign_in(url)
    assert mcp.paths() == ["/mcp", f"{_PRM}/mcp", _PRM]
    assert auth.paths()[0] == f"{_ASM}/tenant1"
    assert _ASM not in auth.paths()
    assert flow.resource.resource == mcp.base
    assert _form(_token_request(auth))["resource"] == mcp.base


def test_metadata_var3(fakes: tuple[_Fake, _Fake]) -> None:
    """`auth/metadata-var3`: metadata at a custom address, the issuer's path-appended OIDC metadata.

    Checks `authorization-server-metadata` after the two path-inserted addresses miss.
    """
    mcp, auth = fakes
    url = _serve(
        mcp,
        auth,
        prm_path="/custom/metadata/location.json",
        prefix="/tenant1",
        metadata_path=f"/tenant1{_OIDC}",
    )
    _sign_in(url)
    assert mcp.paths() == ["/mcp", "/custom/metadata/location.json"]
    assert auth.paths()[:3] == [f"{_ASM}/tenant1", f"{_OIDC}/tenant1", f"/tenant1{_OIDC}"]


def test_resource_mismatch(fakes: tuple[_Fake, _Fake]) -> None:
    """`auth/resource-mismatch`: metadata naming another server stops the sign-in.

    Checks `resource-mismatch-rejected`: the metadata was read, and the sign-in service was
    never asked.
    """
    mcp, auth = fakes
    url = _serve(mcp, auth, prm={"resource": "https://evil.example.com/mcp"})
    with pytest.raises(provider_types.ProviderError, match=r"evil\.example\.com/mcp, which is not"):
        _sign_in(url)
    assert f"{_PRM}/mcp" in mcp.paths()
    assert auth.seen == []


@pytest.mark.parametrize(
    "resource",
    ["{base}/other", "{base}/mcp/deeper", "https://127.0.0.1:{port}/mcp", "{base}/mcp#frag"],
)
def test_a_resource_off_the_server_or_below_it_is_refused(
    fakes: tuple[_Fake, _Fake], resource: str
) -> None:
    """Only the configured `url` or a parent path of it, on its origin, is this server."""
    mcp, auth = fakes
    named = resource.format(base=mcp.base, port=mcp.httpd.server_port)
    url = _serve(mcp, auth, prm={"resource": named})
    with pytest.raises(provider_types.ProviderError, match="which is not the server"):
        _sign_in(url)
    assert auth.seen == []


def test_metadata_issuer_mismatch(fakes: tuple[_Fake, _Fake]) -> None:
    """`auth/metadata-issuer-mismatch`: metadata naming another issuer is never used.

    Checks `sep-2468-client-validate-metadata-issuer`: no endpoint it names is dialled.
    """
    mcp, auth = fakes
    url = _serve(mcp, auth, metadata={"issuer": "https://attacker.example.com"})
    with pytest.raises(provider_types.ProviderError, match=r"attacker\.example\.com, not"):
        _sign_in(url)
    assert auth.paths() == [_ASM]


@pytest.mark.parametrize("methods", [None, ["plain"]])
def test_a_service_without_pkce_s256_is_refused(
    fakes: tuple[_Fake, _Fake], methods: list[str] | None
) -> None:
    """A sign-in service that does not list S256, or lists nothing, is refused before any use."""
    mcp, auth = fakes
    url = _serve(mcp, auth, metadata={"code_challenge_methods_supported": methods})
    with pytest.raises(provider_types.ProviderError, match="PKCE with S256"):
        _sign_in(url)
    assert auth.paths() == [_ASM]


def test_scope_from_www_authenticate(fakes: tuple[_Fake, _Fake]) -> None:
    """`auth/scope-from-www-authenticate`: the challenge's scope wins.

    Checks `scope-from-www-authenticate`.
    """
    mcp, auth = fakes
    prm = {"scopes_supported": ["mcp:basic", "mcp:read", "mcp:write"]}
    url = _serve(mcp, auth, challenge_scope="mcp:basic", prm=prm)
    assert _sign_in(url).scope == "mcp:basic"


def test_scope_from_scopes_supported(fakes: tuple[_Fake, _Fake]) -> None:
    """`auth/scope-from-scopes-supported`: no scope in the challenge asks for every listed one.

    Checks `scope-from-scopes-supported`.
    """
    mcp, auth = fakes
    url = _serve(mcp, auth, prm={"scopes_supported": ["mcp:basic", "mcp:read", "mcp:write"]})
    assert _sign_in(url).scope == "mcp:basic mcp:read mcp:write"


def test_scope_omitted_when_undefined(fakes: tuple[_Fake, _Fake]) -> None:
    """`auth/scope-omitted-when-undefined`: nothing to go on sends no scope.

    Checks `scope-omitted-when-undefined`; `offline_access` alone is never asked for.
    """
    mcp, auth = fakes
    url = _serve(mcp, auth, metadata={"scopes_supported": ["offline_access"]})
    assert _sign_in(url).scope == ""


def test_offline_access_scope(fakes: tuple[_Fake, _Fake]) -> None:
    """`auth/offline-access-scope`: a service that lists `offline_access` is asked for it.

    Checks `sep-2207-offline-access-requested` and `sep-2207-client-metadata-grant-types`
    on the registration path.
    """
    mcp, auth = fakes
    url = _serve(
        mcp,
        auth,
        challenge_scope="mcp:basic",
        prm={"scopes_supported": ["mcp:basic"]},
        metadata={"scopes_supported": ["mcp:basic", "offline_access"]},
    )
    assert _sign_in(url).scope == "mcp:basic offline_access"
    sent = json.loads(next(s for s in auth.seen if s.path == "/register").body)
    assert "refresh_token" in sent["grant_types"]


def test_offline_access_not_supported(fakes: tuple[_Fake, _Fake]) -> None:
    """`auth/offline-access-not-supported`: a service that does not list it is not asked.

    Checks `sep-2207-offline-access-not-requested`.
    """
    mcp, auth = fakes
    url = _serve(
        mcp,
        auth,
        challenge_scope="mcp:basic",
        metadata={"scopes_supported": ["mcp:basic", "mcp:read"]},
    )
    assert _sign_in(url).scope == "mcp:basic"


def test_basic_cimd(fakes: tuple[_Fake, _Fake]) -> None:
    """`auth/basic-cimd`: a service that fetches client metadata gets agent6's document address.

    Checks `cimd-client-id-used`: no dynamic registration, and the address is the client ID.
    """
    mcp, auth = fakes
    url = _serve(mcp, auth, metadata={"client_id_metadata_document_supported": True})
    flow = _sign_in(url)
    assert flow.registration.client_id == oauth_discovery.CLIENT_METADATA_URL
    assert "/register" not in auth.paths()
    assert _form(_token_request(auth))["client_id"] == oauth_discovery.CLIENT_METADATA_URL


def test_pre_registration(fakes: tuple[_Fake, _Fake]) -> None:
    """`auth/pre-registration`: a client registered by hand signs in with HTTP Basic.

    Checks `pre-registration-auth`: no registration endpoint, and the Basic header carries the
    client ID and secret.
    """
    mcp, auth = fakes
    url = _serve(
        mcp,
        auth,
        metadata={
            "registration_endpoint": None,
            "token_endpoint_auth_methods_supported": ["client_secret_basic"],
        },
    )
    del auth.routes[("POST", "/register")]
    _sign_in(url, client_id="pre-registered-client", client_secret="pre-registered-secret")
    header = _token_request(auth).headers["authorization"]
    assert base64.b64decode(header.removeprefix("Basic ")) == (
        b"pre-registered-client:pre-registered-secret"
    )
    assert "/register" not in auth.paths()


@pytest.mark.parametrize(
    ("method", "secret"),
    [("client_secret_basic", "test-secret"), ("client_secret_post", "test-secret"), ("none", None)],
    ids=["basic", "post", "none"],
)
def test_token_endpoint_auth(fakes: tuple[_Fake, _Fake], method: str, secret: str | None) -> None:
    """`auth/token-endpoint-auth-basic`, `-post` and `-none`: the registered method is used.

    Checks `token-endpoint-auth-method`; the DCR request asks for a native public client.
    """
    mcp, auth = fakes
    answer = {"client_id": "test-client", "token_endpoint_auth_method": method}
    url = _serve(
        mcp,
        auth,
        metadata={"token_endpoint_auth_methods_supported": [method]},
        registration={**answer, **({"client_secret": secret} if secret else {})},
    )
    _sign_in(url)
    token = _token_request(auth)
    sent = "client_secret_basic" if "authorization" in token.headers else "none"
    sent = "client_secret_post" if "client_secret" in _form(token) else sent
    assert sent == method
    registered = json.loads(next(s for s in auth.seen if s.path == "/register").body)
    assert registered["application_type"] == "native"
    assert registered["redirect_uris"] == [oauth_discovery.REDIRECT_URI]
    assert registered["token_endpoint_auth_method"] == "none"


def test_a_registration_answer_agent6_cannot_use_never_shows_its_secret(
    fakes: tuple[_Fake, _Fake],
) -> None:
    """A registration that names an unknown method is refused, and its secret stays out."""
    mcp, auth = fakes
    url = _serve(
        mcp,
        auth,
        registration={
            "client_id": "c",
            "client_secret": "dcr-secret-do-not-show",
            "token_endpoint_auth_method": "private_key_jwt",
        },
    )
    with pytest.raises(provider_types.ProviderError) as refused:
        _sign_in(url)
    assert "private_key_jwt" in str(refused.value)
    assert "dcr-secret-do-not-show" not in str(refused.value)


def test_a_service_with_no_way_to_register_names_the_hand_registration(
    fakes: tuple[_Fake, _Fake],
) -> None:
    mcp, auth = fakes
    url = _serve(mcp, auth, metadata={"registration_endpoint": None})
    with pytest.raises(
        provider_types.ProviderError, match=r"registered by hand \(oauth_client_id\)"
    ):
        _sign_in(url)


def test_a_hand_registered_secret_the_service_cannot_take_is_refused() -> None:
    """A service that lists only `none` takes no secret, so a secret given for it is refused."""
    found = oauth_discovery.AuthServer(
        issuer="https://auth.example.com",
        authorization_endpoint="https://auth.example.com/authorize",
        token_endpoint="https://auth.example.com/token",
        registration_endpoint="",
        revocation_endpoint="",
        iss_supported=True,
        cimd_supported=False,
        auth_methods=("none",),
        scopes_supported=None,
    )
    guard = oauth_guard.Guard(sender=_Recorder(_OK))
    with pytest.raises(provider_types.ProviderError) as refused:
        oauth_discovery.register(found, guard, client_id="c", client_secret="hand-secret-9")
    text = str(refused.value)
    assert "takes no client secret (token_endpoint_auth_methods_supported: none)" in text
    assert "the client registered by hand has one" in text
    assert "hand-secret-9" not in text
    public = oauth_discovery.register(found, guard, client_id="c")
    assert public.client_auth == oauth_protocol.ClientAuth()


def test_a_registration_never_shows_its_secret() -> None:
    registration = oauth_discovery.Registration(
        "c", oauth_protocol.ClientAuth("basic", "registered-secret-do-not-show")
    )
    assert "registered-secret-do-not-show" not in repr(registration)


# The guard: a stubbed resolver and a recording sender, so nothing leaves the machine.


@dataclasses.dataclass(slots=True)
class _Recorder:
    """A `Sender` that records each request and answers with one response."""

    answer: httpx2.Response
    sent: list[tuple[str, str, str | None]] = dataclasses.field(default_factory=list)

    def __call__(
        self,
        method: str,
        url: httpx2.URL,
        *,
        address: str | None,
        headers: Any,
        content: bytes | None = None,
        timeout_s: float = 30.0,
        trust_env: bool = False,
    ) -> httpx2.Response:
        self.sent.append((method, str(url), address))
        return self.answer


def _resolver(*answers: str) -> Callable[[str, int], list[str]]:
    return lambda host, port: list(answers)


_PUBLIC = "93.184.216.34"
_OK = httpx2.Response(200, json={})


@pytest.mark.parametrize(
    "answers",
    [("10.0.0.5",), ("169.254.169.254",), ("127.0.0.1",), (_PUBLIC, "192.168.1.9"), ("::1",)],
)
def test_a_sign_in_service_at_a_private_address_is_refused(answers: tuple[str, ...]) -> None:
    """Every address a name resolves to must be public; the refusal names the address."""
    recorder = _Recorder(_OK)
    guard = oauth_guard.Guard(resolve=_resolver(*answers), sender=recorder)
    with pytest.raises(provider_types.ProviderError) as refused:
        guard.request("GET", "https://auth.example.com/.well-known/oauth-authorization-server")
    text = str(refused.value)
    assert answers[-1] in text and "is not supported" in text
    assert recorder.sent == []


def test_a_sign_in_service_is_dialled_at_the_address_checked() -> None:
    """The request goes to the resolved address, its URL still naming the host for TLS and Host."""
    recorder = _Recorder(_OK)
    guard = oauth_guard.Guard(resolve=_resolver(_PUBLIC, "2606:2800:220:1::1"), sender=recorder)
    guard.request("GET", "https://auth.example.com:8443/x")
    assert recorder.sent == [("GET", "https://auth.example.com:8443/x", _PUBLIC)]


def test_a_name_with_a_public_ipv6_address_is_dialled_there() -> None:
    """`send` gets the IPv6 address to dial; the URL keeps the host for `Host` and TLS."""
    recorder = _Recorder(_OK)
    guard = oauth_guard.Guard(resolve=_resolver("2606:2800:220:1::1"), sender=recorder)
    guard.request("GET", "https://auth.example.com:8443/x")
    assert recorder.sent == [("GET", "https://auth.example.com:8443/x", "2606:2800:220:1::1")]


def test_a_name_that_does_not_resolve_is_unreachable_not_private() -> None:
    def fails(host: str, port: int) -> list[str]:
        raise OSError("Name or service not known")

    guard = oauth_guard.Guard(resolve=fails, sender=_Recorder(_OK))
    with pytest.raises(provider_types.ProviderError, match="could not reach") as refused:
        guard.request("GET", "https://auth.example.com/x")
    assert "not supported" not in str(refused.value)


def test_a_name_that_resolves_to_nothing_is_unreachable_not_private() -> None:
    guard = oauth_guard.Guard(resolve=_resolver(), sender=_Recorder(_OK))
    with pytest.raises(provider_types.ProviderError, match="could not reach") as refused:
        guard.request("GET", "https://auth.example.com/x")
    assert "resolves to nothing" in str(refused.value)
    assert "not supported" not in str(refused.value)


def _no_lookup(host: str, port: int) -> list[str]:
    raise OSError("Name or service not known")


def _no_connect(*args: object, **kwargs: object) -> httpx2.Response:
    raise httpx2.ConnectError("connection refused")


def _no_answer(*args: object, **kwargs: object) -> httpx2.Response:
    raise httpx2.ReadTimeout("timed out")


def _by_host(host: str, port: int) -> list[str]:
    return ["127.0.0.1"] if host == "localhost" else [_PUBLIC]


@pytest.mark.parametrize("url", ["https://auth.example.com/x", "http://localhost:9/x"])
@pytest.mark.parametrize(
    ("resolve", "sender"),
    [
        (_no_lookup, _Recorder(_OK)),
        (_resolver(), _Recorder(_OK)),
        (_by_host, _no_connect),
        (_by_host, _no_answer),
    ],
)
def test_a_request_that_gets_no_answer_says_so_by_its_type(
    url: str, resolve: Callable[[str, int], list[str]], sender: oauth_guard.Sender
) -> None:
    """A lookup, a connect or a wait that fails is `NoAnswerError`; the text names no proxy."""
    guard = oauth_guard.Guard(loopback=True, trust_env=True, resolve=resolve, sender=sender)
    with pytest.raises(oauth_guard.NoAnswerError, match=f"could not reach {url}") as refused:
        guard.request("GET", url)
    assert oauth_guard.DIRECT not in str(refused.value)


@pytest.mark.parametrize(
    "url",
    [
        "https://auth.example.com/a\x1b[2Jb",
        "https://auth.example.com/a\u202eb",
        "https://auth.example.com/a\nb",
        "https://auth.example.com/a b",
        "https://b\u00fccher.example/authorize",
    ],
)
def test_an_address_with_a_character_beyond_printable_ascii_is_refused(url: str) -> None:
    """A terminal acts on a control or bidi character in an address agent6 prints."""
    guard = oauth_guard.Guard.for_server("https://mcp.example.com/mcp", trust_env=False)
    refusal = guard.refusal(url, field="authorization_endpoint")
    assert refusal == f"authorization_endpoint {url!r} holds a character other than printable ASCII"
    assert refusal.isprintable()


@pytest.mark.parametrize(
    ("server", "url", "why"),
    [
        ("https://mcp.example.com/mcp", "http://auth.example.com/", "is plain http off a loopback"),
        ("https://mcp.example.com/mcp", "https://u@auth.example.com/", "carries userinfo"),
        ("https://mcp.example.com/mcp", "https://auth.example.com:0/", "has an invalid port"),
        ("https://mcp.example.com/mcp", "https://auth.example.com:99999/", "Port out of range"),
        ("http://127.0.0.1:9/mcp", "http://127.0.0.1:9/#", "carries a fragment"),
    ],
)
def test_a_long_refused_address_keeps_its_reason_on_the_line_shown(
    server: str, url: str, why: str
) -> None:
    """A refusal quotes 100 characters of a remote-named address: a 300-character cap kept none."""
    long = url + "a" * (400 - len(url))
    guard = oauth_guard.Guard.for_server(server, trust_env=False)
    refusal = guard.refusal(long, field="authorization_endpoint")
    assert refusal.startswith(f"authorization_endpoint {long[:100]!r}...")
    assert why in mcp_sign_in_flow.shown(refusal)


def test_a_refused_address_is_no_no_answer() -> None:
    """A private address answers; the refusal is a plain `ProviderError`."""
    guard = oauth_guard.Guard(resolve=_resolver("10.0.0.1"), sender=_Recorder(_OK))
    with pytest.raises(provider_types.ProviderError) as refused:
        guard.request("GET", "https://auth.example.com/x")
    assert not isinstance(refused.value, oauth_guard.NoAnswerError)


@pytest.mark.parametrize(
    "url",
    [
        "http://auth.example.com/token",
        "https://user:pw@auth.example.com/token",
        "https://auth.example.com/token#f",
        "ftp://auth.example.com/token",
        "https://auth.example.com/to\x00ken",
    ],
)
def test_a_remote_named_address_must_be_https_without_userinfo(url: str) -> None:
    """`credential_url_refusal`, then the HTTP client's own reading: refused before any request."""
    recorder = _Recorder(_OK)
    guard = oauth_guard.Guard(resolve=_resolver(_PUBLIC), sender=recorder)
    with pytest.raises(provider_types.ProviderError, match="address"):
        guard.request("POST", url)
    assert recorder.sent == []


def test_the_loopback_exception_is_for_a_server_on_this_machine_only() -> None:
    """Only a configured `url` on loopback lets a remote name this machine."""
    for url in ("http://127.0.0.1:8000/mcp", "http://localhost:8000/mcp", "http://[::1]:80/mcp"):
        assert oauth_guard.Guard.for_server(url).loopback
    for url in ("https://mcp.example.com/mcp", "https://127.0.0.1.nip.io/mcp"):
        assert not oauth_guard.Guard.for_server(url).loopback


def test_under_the_loopback_exception_another_host_is_still_checked() -> None:
    """A server on this machine may name this machine, and nothing else that is private."""
    recorder = _Recorder(_OK)
    guard = oauth_guard.Guard(loopback=True, resolve=_resolver("10.0.0.5"), sender=recorder)
    with pytest.raises(provider_types.ProviderError, match=r"10\.0\.0\.5"):
        guard.request("GET", "https://auth.example.com/x")
    assert recorder.sent == []


@pytest.mark.parametrize("answer", ["127.0.0.1", "::1"])
def test_under_the_loopback_exception_this_machine_is_dialled_at_a_checked_address(
    answer: str,
) -> None:
    """`localhost` resolves once, and the request goes to the loopback address it gave."""
    recorder = _Recorder(_OK)
    guard = oauth_guard.Guard(loopback=True, resolve=_resolver(answer), sender=recorder)
    guard.request("GET", "http://localhost:9000/x")
    assert recorder.sent == [("GET", "http://localhost:9000/x", answer)]


def test_under_the_loopback_exception_a_localhost_elsewhere_is_refused() -> None:
    """A `localhost` that resolves off this machine is refused, naming where it resolved."""
    recorder = _Recorder(_OK)
    guard = oauth_guard.Guard(
        loopback=True, resolve=_resolver("127.0.0.1", "10.0.0.5"), sender=recorder
    )
    with pytest.raises(
        provider_types.ProviderError, match=r"localhost resolves to 10\.0\.0\.5, which is not"
    ):
        guard.request("GET", "http://localhost:9000/x")
    assert recorder.sent == []


def test_metadata_on_another_origin_is_never_dialled() -> None:
    """The server's metadata comes from its own origin; a challenge naming another is refused."""
    recorder = _Recorder(_OK)
    guard = oauth_guard.Guard(resolve=_resolver(_PUBLIC), sender=recorder)
    challenge = challenge_header.Challenge(resource_metadata="https://mcp.example.com/\x00")
    with pytest.raises(provider_types.ProviderError, match="could not reach"):
        oauth_discovery.find_resource("https://mcp.example.com/mcp", challenge, guard)
    for named in (
        "https://elsewhere.example.com/.well-known/oauth-protected-resource",
        "http://mcp.example.com/.well-known/oauth-protected-resource",
        "https://mcp.example.com:8443/.well-known/oauth-protected-resource",
    ):
        challenge = challenge_header.Challenge(resource_metadata=named)
        with pytest.raises(provider_types.ProviderError, match="off its own origin"):
            oauth_discovery.find_resource("https://mcp.example.com/mcp", challenge, guard)
    assert recorder.sent == []


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_a_redirect_from_a_sign_in_service_is_an_error(status: int) -> None:
    """A 3xx names its status and ends the sign-in; the target is never asked."""
    moved = httpx2.Response(status, headers={"location": "http://10.0.0.5/metadata"})
    recorder = _Recorder(moved)
    guard = oauth_guard.Guard(resolve=_resolver(_PUBLIC), sender=recorder)
    with pytest.raises(provider_types.ProviderError, match=f"HTTP {status}, a redirect"):
        oauth_discovery.find_auth_server("https://auth.example.com", guard)
    assert len(recorder.sent) == 1


@pytest.mark.parametrize(
    "endpoint", ["http://10.0.0.5/token", "https://u:p@auth.example.com/token", "javascript:x"]
)
def test_an_endpoint_the_metadata_names_must_pass_the_address_rules(endpoint: str) -> None:
    """Every endpoint is checked as it is read, the authorization address included."""
    for field in ("authorization_endpoint", "token_endpoint", "revocation_endpoint"):
        metadata = {
            "issuer": "https://auth.example.com",
            "authorization_endpoint": "https://auth.example.com/authorize",
            "token_endpoint": "https://auth.example.com/token",
            "code_challenge_methods_supported": ["S256"],
            field: endpoint,
        }
        guard = oauth_guard.Guard(
            resolve=_resolver(_PUBLIC), sender=_Recorder(httpx2.Response(200, json=metadata))
        )
        with pytest.raises(provider_types.ProviderError, match=field):
            oauth_discovery.find_auth_server("https://auth.example.com", guard)


_METADATA = {
    "issuer": "https://auth.example.com",
    "authorization_endpoint": "https://auth.example.com/authorize",
    "token_endpoint": "https://auth.example.com/token",
    "registration_endpoint": "https://auth.example.com/register",
    "revocation_endpoint": "https://auth.example.com/revoke",
    "code_challenge_methods_supported": ["S256"],
}


@pytest.mark.parametrize("port", ["99999", "x"])
@pytest.mark.parametrize(
    "field",
    [
        "resource_metadata",
        "resource",
        "issuer",
        "authorization_endpoint",
        "token_endpoint",
        "registration_endpoint",
        "revocation_endpoint",
    ],
)
def test_a_bad_port_in_a_remote_named_address_is_a_refusal_naming_its_field(
    field: str, port: str
) -> None:
    """A port out of range or not a number ends the sign-in by name, not with a traceback."""
    server = "https://mcp.example.com/mcp"
    bad = f"https://h.example.com:{port}/x"
    prm: dict[str, Any] = {
        "resource": server,
        "authorization_servers": ["https://auth.example.com"],
    }
    metadata = dict(_METADATA)
    if field in ("resource", "authorization_endpoint", "token_endpoint"):
        (prm if field == "resource" else metadata)[field] = bad
    elif field in ("registration_endpoint", "revocation_endpoint"):
        metadata[field] = bad
    elif field == "issuer":
        prm["authorization_servers"] = [bad]

    def sender(
        method: str,
        url: httpx2.URL,
        *,
        address: str | None,
        headers: Any,
        content: bytes | None = None,
        timeout_s: float = 30.0,
        trust_env: bool = False,
    ) -> httpx2.Response:
        if "oauth-protected-resource" in url.path:
            return httpx2.Response(200, json=prm)
        return httpx2.Response(200, json=metadata)

    guard = oauth_guard.Guard(resolve=_resolver(_PUBLIC), sender=sender)
    named = bad if field == "resource_metadata" else ""
    with pytest.raises(provider_types.ProviderError, match=field):
        resource = oauth_discovery.find_resource(
            server, challenge_header.Challenge(resource_metadata=named), guard
        )
        oauth_discovery.find_auth_server(resource.issuer, guard)


_DEEP = b"[" * 100_000 + b"]" * 100_000


def test_metadata_names_the_json_depth_limit() -> None:
    guard = oauth_guard.Guard(
        resolve=_resolver(_PUBLIC), sender=_Recorder(httpx2.Response(200, content=_DEEP))
    )
    with pytest.raises(
        provider_types.ProviderError, match="is nested 100000 levels deep; the limit is 100"
    ):
        oauth_discovery.find_auth_server("https://auth.example.com", guard)


def test_registration_names_the_json_depth_limit() -> None:
    found = oauth_discovery.AuthServer(
        issuer="https://auth.example.com",
        authorization_endpoint="https://auth.example.com/authorize",
        token_endpoint="https://auth.example.com/token",
        registration_endpoint="https://auth.example.com/register",
        revocation_endpoint="",
        iss_supported=True,
        cimd_supported=False,
        auth_methods=(),
        scopes_supported=None,
    )
    guard = oauth_guard.Guard(
        resolve=_resolver(_PUBLIC), sender=_Recorder(httpx2.Response(201, content=_DEEP))
    )
    with pytest.raises(
        provider_types.ProviderError, match="is nested 100000 levels deep; the limit is 100"
    ):
        oauth_discovery.register(found, guard)


@pytest.mark.parametrize("trust_env", [False, True])
def test_only_the_servers_own_origin_follows_http_trust_env(
    fakes: tuple[_Fake, _Fake], monkeypatch: pytest.MonkeyPatch, trust_env: bool
) -> None:
    """The metadata under the server's origin takes the environment's proxy when the key is true.

    The issuer's metadata, the registration and the token request never do.
    """
    mcp, auth = fakes
    url = _serve(mcp, auth)
    proxy = _start()
    proxy.routes.update(mcp.routes)
    for name in ("all_proxy", "https_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("http_proxy", proxy.base)
    monkeypatch.setenv("HTTP_PROXY", proxy.base)
    try:
        flow = _sign_in(url, trust_env=trust_env)
    finally:
        proxy.httpd.shutdown()
        proxy.httpd.server_close()
    assert flow.grant.access_token == "test-token"
    assert proxy.paths() == ([f"{_PRM}/mcp"] if trust_env else [])
    assert mcp.paths() == (["/mcp"] if trust_env else ["/mcp", f"{_PRM}/mcp"])
    assert auth.paths() == [_ASM, "/register", "/token"]


# `send` against a loopback server: the transport's own rules.


def test_send_dials_the_address_and_keeps_the_host() -> None:
    """The request reaches the address given while `Host` names the URL's host."""
    fake = _start()
    fake.routes[("GET", "/x")] = (200, {"ok": True}, {})
    url = httpx2.URL(f"http://sign-in.invalid:{fake.httpd.server_port}/x")
    resp = oauth_guard.send("GET", url, address="127.0.0.1", headers={})
    assert resp.json() == {"ok": True}
    assert fake.seen[0].headers["host"] == f"sign-in.invalid:{fake.httpd.server_port}"
    fake.httpd.shutdown()


@pytest.mark.skipif(not _has_ipv6_loopback(), reason="this machine has no ::1")
def test_send_dials_an_ipv6_address_and_keeps_the_host() -> None:
    """An IPv6 address is dialled as one, directly and through the loopback exception."""
    fake = _start("::1")
    fake.routes[("GET", "/x")] = (200, {"ok": True}, {})
    port = fake.httpd.server_port
    url = httpx2.URL(f"http://sign-in.invalid:{port}/x")
    assert oauth_guard.send("GET", url, address="::1", headers={}).json() == {"ok": True}
    guard = oauth_guard.Guard(loopback=True, resolve=_resolver("::1"))
    assert guard.request("GET", f"http://localhost:{port}/x").json() == {"ok": True}
    assert [seen.headers["host"] for seen in fake.seen] == [
        f"sign-in.invalid:{port}",
        f"localhost:{port}",
    ]
    fake.httpd.shutdown()


def test_send_follows_no_redirect() -> None:
    fake = _start()
    fake.routes[("GET", "/a")] = (302, {}, {"location": "/b"})
    fake.routes[("GET", "/b")] = (200, {"issuer": "x"}, {})
    resp = oauth_guard.send("GET", httpx2.URL(f"{fake.base}/a"), address=None, headers={})
    assert resp.status_code == 302
    assert fake.paths() == ["/a"]
    fake.httpd.shutdown()


def test_send_ignores_the_environment_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """A proxy resolves names itself, so the address check would not bind it."""
    fake = _start()
    fake.routes[("GET", "/x")] = (200, {"ok": True}, {})
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    resp = oauth_guard.send("GET", httpx2.URL(f"{fake.base}/x"), address=None, headers={})
    assert resp.json() == {"ok": True}
    fake.httpd.shutdown()


def test_send_refuses_a_compressed_answer_before_reading_it() -> None:
    """A compressed body would expand past the size cap before the cap saw it, so none is read.

    The request asks for `identity`; an answer in any other encoding is refused by name.
    """
    fake = _start()
    packed = gzip.compress(json.dumps({"issuer": "x"}).encode())
    fake.routes[("GET", "/x")] = (200, packed, {"content-encoding": "gzip"})
    with pytest.raises(provider_types.ProviderError, match=r"/x answered .*'gzip'"):
        oauth_guard.send("GET", httpx2.URL(f"{fake.base}/x"), address=None, headers={})
    assert fake.seen[0].headers["accept-encoding"] == "identity"
    fake.httpd.shutdown()


def test_send_refuses_an_answer_past_the_size_cap() -> None:
    fake = _start()
    fake.routes[("GET", "/x")] = (200, b"x" * (transport.CREDENTIAL_BODY_BYTES + 1), {})
    with pytest.raises(provider_types.ProviderError, match="answered more than"):
        oauth_guard.send("GET", httpx2.URL(f"{fake.base}/x"), address=None, headers={})
    fake.httpd.shutdown()


def test_send_refuses_an_answer_past_the_time_bound() -> None:
    """A body that trickles in, each read inside the read timeout, still ends at the bound."""

    class _Slow(server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("content-length", "40")
            self.end_headers()
            try:
                for _ in range(40):
                    self.wfile.write(b"x")
                    self.wfile.flush()
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError):
                return  # the client gave up at its bound

        @override
        def log_message(self, format: str, *args: Any) -> None:
            return

    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), _Slow)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = httpx2.URL(f"http://127.0.0.1:{httpd.server_port}/x")
    with pytest.raises(provider_types.ProviderError, match="took more than"):
        oauth_guard.send("GET", url, address=None, headers={}, timeout_s=1.0)
    httpd.shutdown()


# TLS: a throwaway CA and two leaf certificates, made by the `openssl` program.

_CA_CONFIG = """[req]
distinguished_name = dn
prompt = no
[dn]
CN = agent6 test CA
[ca]
basicConstraints = critical,CA:TRUE
keyUsage = critical,keyCertSign,cRLSign
subjectKeyIdentifier = hash
"""
_LEAF_EXTENSIONS = """subjectAltName = DNS:{name}
basicConstraints = CA:FALSE
keyUsage = digitalSignature
extendedKeyUsage = serverAuth
authorityKeyIdentifier = keyid
subjectKeyIdentifier = hash
"""
_EC = ["-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes"]


def _openssl(cwd: pathlib.Path, *args: str) -> None:
    subprocess.run(["openssl", *args], cwd=cwd, check=True, capture_output=True, timeout=60)


@pytest.fixture
def pki(tmp_path: pathlib.Path) -> pathlib.Path:
    """A CA in `ca.pem`, and `good.test` and `other.test` certificates it signed."""
    (tmp_path / "ca.cnf").write_text(_CA_CONFIG)
    _openssl(
        tmp_path,
        "req",
        "-x509",
        "-config",
        "ca.cnf",
        "-extensions",
        "ca",
        *_EC,
        "-keyout",
        "ca.key",
        "-out",
        "ca.pem",
        "-days",
        "2",
    )
    for serial, name in enumerate(("good.test", "other.test"), start=2):
        (tmp_path / f"{name}.ext").write_text(_LEAF_EXTENSIONS.format(name=name))
        # Without `-config`, `req` fails where the system has no openssl.cnf.
        _openssl(
            tmp_path,
            "req",
            "-new",
            "-config",
            "ca.cnf",
            *_EC,
            "-subj",
            f"/CN={name}",
            "-keyout",
            f"{name}.key",
            "-out",
            f"{name}.csr",
        )
        _openssl(
            tmp_path,
            "x509",
            "-req",
            "-in",
            f"{name}.csr",
            "-CA",
            "ca.pem",
            "-CAkey",
            "ca.key",
            "-set_serial",
            str(serial),
            "-days",
            "2",
            "-extfile",
            f"{name}.ext",
            "-out",
            f"{name}.pem",
        )
    return tmp_path


def _serve_tls(pki: pathlib.Path, name: str) -> tuple[server.HTTPServer, list[str | None]]:
    """A TLS listener on 127.0.0.1 with the named certificate; it records each SNI it sees."""
    sni: list[str | None] = []

    class _Handler(server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps({"host": self.headers.get("host")}).encode()
            self.send_response(200)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        @override
        def log_message(self, format: str, *args: Any) -> None:
            return

    httpd = server.HTTPServer(("127.0.0.1", 0), _Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(pki / f"{name}.pem", pki / f"{name}.key")
    context.sni_callback = lambda _sock, server_name, _ctx: sni.append(server_name)
    httpd.socket = context.wrap_socket(httpd.socket, server_side=True)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, sni


def _trust(monkeypatch: pytest.MonkeyPatch, pki: pathlib.Path) -> None:
    """Make the client `send` builds trust the test CA, as a system store trusts a real one."""
    real = httpx2.Client
    context = ssl.create_default_context(cafile=str(pki / "ca.pem"))

    def client(*args: Any, **kwargs: Any) -> httpx2.Client:
        kwargs.setdefault("verify", context)
        return real(*args, **kwargs)

    monkeypatch.setattr(httpx2, "Client", client)


_NO_OPENSSL = pytest.mark.skipif(
    shutil.which("openssl") is None, reason="the openssl program is not installed"
)


@_NO_OPENSSL
def test_send_dials_the_address_and_names_the_host_in_tls(
    monkeypatch: pytest.MonkeyPatch, pki: pathlib.Path
) -> None:
    """Dialled at 127.0.0.1, the handshake names `good.test` and its certificate verifies."""
    _trust(monkeypatch, pki)
    httpd, sni = _serve_tls(pki, "good.test")
    port = httpd.server_port
    url = httpx2.URL(f"https://good.test:{port}/meta")
    resp = oauth_guard.send("GET", url, address="127.0.0.1", headers={})
    httpd.shutdown()
    assert resp.json() == {"host": f"good.test:{port}"}
    assert sni == ["good.test"]


@_NO_OPENSSL
def test_send_refuses_a_certificate_for_another_name(
    monkeypatch: pytest.MonkeyPatch, pki: pathlib.Path
) -> None:
    """The certificate is checked against the URL's host, not the address dialled."""
    _trust(monkeypatch, pki)
    httpd, _ = _serve_tls(pki, "other.test")
    url = httpx2.URL(f"https://good.test:{httpd.server_port}/meta")
    with pytest.raises(httpx2.ConnectError, match="Hostname mismatch"):
        oauth_guard.send("GET", url, address="127.0.0.1", headers={})
    httpd.shutdown()


@_NO_OPENSSL
def test_send_refuses_an_unknown_ca(pki: pathlib.Path) -> None:
    """With the default trust, a certificate from a CA the store does not hold is refused."""
    httpd, _ = _serve_tls(pki, "good.test")
    url = httpx2.URL(f"https://good.test:{httpd.server_port}/meta")
    with pytest.raises(httpx2.ConnectError, match="certificate verify failed"):
        oauth_guard.send("GET", url, address="127.0.0.1", headers={})
    httpd.shutdown()
