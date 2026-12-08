# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Find a `url` MCP server's sign-in service and agent6's registration there.

The order is the MCP authorization page's (2026-07-28): the server's 401 names its metadata
(RFC 9728), that metadata names an issuer, and the issuer's metadata (RFC 8414 or OpenID
Connect Discovery) names the endpoints. The server's metadata is read from the configured
`url`'s own origin, dialled as the server is. A remote names every other address, so
`oauth_guard.Guard` checks and dials it.
"""

from __future__ import annotations

import dataclasses
import json
import re
from typing import Any, Literal
from urllib import parse

import httpx2

from agent6 import json_input
from agent6.providers import oauth_guard, oauth_protocol, provider_types, transport

# Where the browser returns the code: a fixed port, so a hand registration can name it.
REDIRECT_URI = "http://127.0.0.1:10106/auth/callback"
# agent6's client ID metadata document, for a service that fetches one.
CLIENT_METADATA_URL = "https://agent6.dev/oauth/client-v1.json"
# A `WWW-Authenticate` header item (RFC 9110 section 11.2): an auth-param, or a scheme name.
_WORD = r"[!#$%&'*+.^_`|~0-9A-Za-z-]+"
_ITEM = re.compile(
    rf'[\s,]*(?:(?P<name>{_WORD})\s*=\s*(?P<value>"(?:[^"\\]|\\.)*"|[^\s,]*)|(?P<scheme>{_WORD}))'
)


@dataclasses.dataclass(frozen=True, slots=True)
class Challenge:
    """What a 401 or 403 answer's `WWW-Authenticate: Bearer` challenge says.

    Attributes:
        resource_metadata: Where the server's metadata is; "" when the challenge names none.
        scope: The scopes the server asks for, space-separated; "" when none.
        error: The error code, such as `insufficient_scope`; "" when none.
    """

    resource_metadata: str = ""
    scope: str = ""
    error: str = ""


def parse_challenge(header: str) -> Challenge:
    """Read the Bearer challenge out of a `WWW-Authenticate` header value.

    Args:
        header: The header value; several challenges may share it.

    Returns:
        The Bearer challenge's parameters; all empty when it has none.
    """
    params: dict[str, str] = {}
    bearer = False
    pos = 0
    while match := _ITEM.match(header, pos):
        pos = match.end()
        if match["scheme"]:
            bearer = match["scheme"].lower() == "bearer"
        elif bearer:
            value = match["value"]
            if value.startswith('"'):
                value = re.sub(r"\\(.)", r"\1", value[1:-1])
            params.setdefault(match["name"].lower(), value)
    return Challenge(
        resource_metadata=params.get("resource_metadata", ""),
        scope=params.get("scope", ""),
        error=params.get("error", ""),
    )


@dataclasses.dataclass(frozen=True, slots=True)
class ProtectedResource:
    """The server's own metadata (RFC 9728), checked against its configured `url`.

    Attributes:
        resource: The server's identifier, sent as `resource` exactly as the metadata names it.
        issuer: The first sign-in service the metadata names.
        scopes_supported: The scopes the metadata lists; None when it lists none.
    """

    resource: str
    issuer: str
    scopes_supported: tuple[str, ...] | None


def _origin(url: str, field: str) -> tuple[str, str, int | None]:
    """Return a URL's scheme, host and port, the default port filled in.

    Args:
        url: The address.
        field: Where the address came from, for the message.

    Returns:
        The lowercase scheme and host, and the port; None for a scheme with no default.

    Raises:
        ProviderError: The URL or its port cannot be read; the message names the field.
    """
    try:
        parts = parse.urlsplit(url)
        port = parts.port
    except ValueError as exc:
        shown = oauth_protocol.printable(url)
        raise provider_types.ProviderError(f"{field} {shown!r} cannot be read: {exc}") from exc
    scheme = parts.scheme.lower()
    return scheme, (parts.hostname or "").lower(), port or {"https": 443, "http": 80}.get(scheme)


def _strings(value: object, field: str, where: str) -> tuple[str, ...] | None:
    """Return a metadata list of strings; None when the field is absent.

    Args:
        value: The field's value; None when it is absent.
        field: The field, for the message.
        where: The metadata's address, for the message.

    Returns:
        The strings; None when the field is absent.

    Raises:
        ProviderError: The field is present but not a list of strings.
    """
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise provider_types.ProviderError(f"{where} carries an unusable {field}")
    return tuple(value)


def _get_json(url: str, guard: oauth_guard.Guard, *, remote: bool) -> dict[str, Any] | None:
    """Return the JSON object a metadata address answers; None when it answers 4xx.

    Args:
        url: The address.
        guard: The guard for the server's sign-in.
        remote: A remote named the address; False for the configured `url`'s own origin,
            which is dialled as the server is.

    Returns:
        The object; None when the address answers a 4xx, meaning "not here".

    Raises:
        ProviderError: The request fails or is refused, or the answer is a redirect, a 5xx
            or not a JSON object.
    """
    try:
        if remote:
            resp = guard.request("GET", url)
        else:
            resp = guard.sender(
                "GET",
                httpx2.URL(url),
                address=None,
                headers=oauth_guard.ACCEPT_JSON,
                trust_env=guard.trust_env,
            )
    except (httpx2.HTTPError, httpx2.InvalidURL) as exc:
        raise provider_types.ProviderError(f"could not reach {url!r}: {exc}") from exc
    status = resp.status_code
    if 300 <= status < 400:
        raise provider_types.ProviderError(f"{url} answered HTTP {status}, a redirect not followed")
    if 400 <= status < 500:
        return None
    if status >= 500:
        raise provider_types.ProviderError(f"{url} answered HTTP {status}")
    try:
        data: Any = json_input.loads(resp.content)
    except ValueError as exc:
        raise provider_types.ProviderError(f"{url} did not answer JSON") from exc
    if not isinstance(data, dict):
        raise provider_types.ProviderError(f"{url} did not answer a JSON object")
    return data


def _well_known(url: str, suffix: str) -> str:
    """Return the well-known address for a URL, its path after the suffix (RFC 8414 3.1)."""
    parts = parse.urlsplit(url)
    path = parts.path.rstrip("/")
    return parse.urlunsplit((parts.scheme, parts.netloc, f"/.well-known/{suffix}{path}", "", ""))


def find_resource(url: str, challenge: Challenge, guard: oauth_guard.Guard) -> ProtectedResource:
    """Read the server's metadata from its own origin and check that it names this server.

    The challenge's `resource_metadata` comes first; else the well-known address with the
    server's path, then the one at the root. The metadata's `resource` must be on the
    configured `url`'s origin, and equal to it or a parent path of it: the MCP SDKs' rule.

    Args:
        url: The server's configured `url`.
        challenge: The server's 401 challenge.
        guard: The guard for the server's sign-in.

    Returns:
        The checked metadata.

    Raises:
        ProviderError: The metadata address is off the server's origin, no address answers,
            or the metadata is malformed or names another server.
    """
    if challenge.resource_metadata:
        named = challenge.resource_metadata
        same_origin = _origin(named, "resource_metadata") == _origin(url, "url")
        parts = parse.urlsplit(named)
        if not same_origin or parts.username or parts.password or parts.fragment:
            shown = oauth_protocol.printable(named)
            raise provider_types.ProviderError(
                f"the server at {url} names its metadata at {shown}, off its own origin"
            )
        candidates = [named]
    else:
        candidates = [_well_known(url, "oauth-protected-resource")]
        root = _well_known(parse.urljoin(url, "/"), "oauth-protected-resource")
        candidates += [root] if root != candidates[0] else []
    for candidate in candidates:
        data = _get_json(candidate, guard, remote=False)
        if data is not None:
            return _checked_resource(data, url, candidate)
    raise provider_types.ProviderError(
        f"the server at {url} publishes no metadata at {', '.join(candidates)}"
    )


def _checked_resource(data: dict[str, Any], url: str, where: str) -> ProtectedResource:
    """Return the server's metadata once its fields and its `resource` check out.

    Args:
        data: The metadata.
        url: The server's configured `url`.
        where: The metadata's address, for the message.

    Returns:
        The server's metadata.

    Raises:
        ProviderError: A field is missing or malformed, or `resource` names another server.
    """
    resource = data.get("resource")
    servers = data.get("authorization_servers")
    if not isinstance(resource, str) or not resource:
        raise provider_types.ProviderError(f"{where} names no resource")
    if not isinstance(servers, list) or not servers or not isinstance(servers[0], str):
        raise provider_types.ProviderError(f"{where} names no authorization_servers")
    same_origin = _origin(resource, "resource") == _origin(url, "url")
    parts = parse.urlsplit(resource)
    mine = parse.urlsplit(url).path.rstrip("/") + "/"
    if (
        not same_origin
        or parts.fragment
        or parts.username
        or parts.password
        or not mine.startswith(parts.path.rstrip("/") + "/")
    ):
        shown = oauth_protocol.printable(resource)
        raise provider_types.ProviderError(
            f"{where} names the resource {shown}, which is not the server at {url}"
        )
    scopes = _strings(data.get("scopes_supported"), "scopes_supported", where)
    return ProtectedResource(resource=resource, issuer=servers[0], scopes_supported=scopes)


@dataclasses.dataclass(frozen=True, slots=True)
class AuthServer:
    """A sign-in service's metadata, its issuer and every endpoint checked.

    Attributes:
        issuer: The issuer, character for character as the server's metadata named it.
        authorization_endpoint: Where the browser signs in.
        token_endpoint: Where a code or a refresh token buys a grant.
        registration_endpoint: Where agent6 registers itself; "" when there is none.
        revocation_endpoint: Where a sign-out revokes the grant; "" when there is none.
        iss_supported: The service promises `iss` in every callback.
        cimd_supported: The service fetches a client ID metadata document.
        auth_methods: The token endpoint's client authentication methods; empty when unlisted.
        scopes_supported: The scopes the service lists; None when it lists none.
    """

    issuer: str
    authorization_endpoint: str
    token_endpoint: str
    registration_endpoint: str
    revocation_endpoint: str
    iss_supported: bool
    cimd_supported: bool
    auth_methods: tuple[str, ...]
    scopes_supported: tuple[str, ...] | None


def find_auth_server(issuer: str, guard: oauth_guard.Guard) -> AuthServer:
    """Read a sign-in service's metadata and check it.

    For an issuer with a path, the OAuth address with the path inserted comes first, then
    the OpenID Connect one with it inserted, then with it appended. Without a path, the OAuth
    then the OpenID Connect address at the root. The first that answers is used.

    Args:
        issuer: The issuer the server's metadata names.
        guard: The guard for the server's sign-in.

    Returns:
        The checked metadata.

    Raises:
        ProviderError: The issuer or an endpoint is refused, no address answers, the metadata
            names another issuer, or it does not list PKCE with S256.
    """
    refusal = guard.refusal(issuer, field="issuer")
    if refusal:
        raise provider_types.ProviderError(refusal)
    if parse.urlsplit(issuer).query:
        raise provider_types.ProviderError(f"issuer {issuer!r} carries a query (RFC 8414 2)")
    candidates = [
        _well_known(issuer, "oauth-authorization-server"),
        _well_known(issuer, "openid-configuration"),
    ]
    if parse.urlsplit(issuer).path.rstrip("/"):
        candidates.append(issuer.rstrip("/") + "/.well-known/openid-configuration")
    for candidate in candidates:
        data = _get_json(candidate, guard, remote=True)
        if data is not None:
            return _checked_auth_server(data, issuer, candidate, guard)
    raise provider_types.ProviderError(
        f"the sign-in service {issuer} publishes no metadata at {', '.join(candidates)}"
    )


def _checked_auth_server(
    data: dict[str, Any], issuer: str, where: str, guard: oauth_guard.Guard
) -> AuthServer:
    """Return a sign-in service's metadata once its issuer, PKCE and endpoints check out.

    Args:
        data: The metadata.
        issuer: The issuer the server's metadata named.
        where: The metadata's address, for the message.
        guard: The guard for the server's sign-in.

    Returns:
        The sign-in service's metadata.

    Raises:
        ProviderError: The metadata names another issuer, lacks PKCE with S256, or an
            endpoint is missing, malformed or refused.
    """
    named = data.get("issuer")
    # RFC 8414 section 3.3: identical, compared as text; a mismatch is never used.
    if named != issuer:
        shown = oauth_protocol.printable(str(named), 200)
        raise provider_types.ProviderError(f"{where} names the issuer {shown}, not {issuer}")
    methods = _strings(data.get("code_challenge_methods_supported"), "PKCE method list", where)
    if not methods or "S256" not in methods:
        raise provider_types.ProviderError(
            f"the sign-in service {issuer} does not list PKCE with S256"
            " (code_challenge_methods_supported), which agent6 requires"
        )
    endpoints: dict[str, str] = {}
    for field in (
        "authorization_endpoint",
        "token_endpoint",
        "registration_endpoint",
        "revocation_endpoint",
    ):
        value = data.get(field)
        if value is None and field in ("registration_endpoint", "revocation_endpoint"):
            endpoints[field] = ""
            continue
        if not isinstance(value, str) or not value:
            raise provider_types.ProviderError(f"{where} names no usable {field}")
        refusal = guard.refusal(value, field=field)
        if refusal:
            raise provider_types.ProviderError(f"{where}: {refusal}")
        endpoints[field] = value
    auth_methods = _strings(
        data.get("token_endpoint_auth_methods_supported"), "auth method list", where
    )
    return AuthServer(
        issuer=issuer,
        **endpoints,
        iss_supported=data.get("authorization_response_iss_parameter_supported") is True,
        cimd_supported=data.get("client_id_metadata_document_supported") is True,
        auth_methods=auth_methods or (),
        scopes_supported=_strings(data.get("scopes_supported"), "scopes_supported", where),
    )


def choose_scope(challenge: Challenge, resource: ProtectedResource, server: AuthServer) -> str:
    """Return the scopes to ask for, in the MCP authorization page's order.

    The challenge's `scope`; else every scope the server's metadata lists; else none.
    `offline_access` joins a non-empty choice when the sign-in service lists it, as the MCP
    SDKs add it, so an empty choice still sends no `scope`.

    Args:
        challenge: The server's 401 challenge.
        resource: The server's metadata.
        server: The sign-in service's metadata.

    Returns:
        The scopes, space-separated; "" sends no `scope`.
    """
    scope = challenge.scope or " ".join(resource.scopes_supported or ())
    listed = server.scopes_supported or ()
    if scope and "offline_access" in listed and "offline_access" not in scope.split():
        scope = f"{scope} offline_access"
    return scope


@dataclasses.dataclass(frozen=True, slots=True)
class Registration:
    """The client agent6 signs in as at one sign-in service.

    Attributes:
        client_id: The client ID.
        client_auth: How the client proves itself at the token endpoint.
    """

    client_id: str
    client_auth: oauth_protocol.ClientAuth


def register(
    server: AuthServer, guard: oauth_guard.Guard, *, client_id: str = "", client_secret: str = ""
) -> Registration:
    """Return agent6's client at the sign-in service, registering it when it has to.

    The MCP authorization page's order: a client registered by hand; agent6's client ID
    metadata document when the service fetches one; dynamic registration (RFC 7591) when the
    service has an endpoint for it.

    Args:
        server: The sign-in service's metadata.
        guard: The guard for the server's sign-in.
        client_id: A client ID registered by hand; "" when there is none.
        client_secret: That client's secret; "" for a public client.

    Returns:
        The client.

    Raises:
        ProviderError: The service offers no way to register, the registration fails, the
            client authentication it names is one agent6 cannot use, or it takes no secret and
            the client registered by hand has one.
    """
    if client_id:
        auth = _client_auth(client_secret, server)
        if client_secret and auth.method == "none":
            listed = oauth_protocol.printable(" ".join(server.auth_methods), 120)
            raise provider_types.ProviderError(
                f"the sign-in service {server.issuer} takes no client secret"
                f" (token_endpoint_auth_methods_supported: {listed}), and the client"
                " registered by hand has one"
            )
        return Registration(client_id, auth)
    if server.cimd_supported:
        return Registration(CLIENT_METADATA_URL, oauth_protocol.ClientAuth())
    if not server.registration_endpoint:
        raise provider_types.ProviderError(
            f"the sign-in service {server.issuer} fetches no client metadata document and has"
            " no registration endpoint: it needs a client registered by hand (oauth_client_id)"
        )
    return _register_dynamically(server, guard)


def _register_dynamically(server: AuthServer, guard: oauth_guard.Guard) -> Registration:
    """Register agent6 as a native public client at the service's registration endpoint.

    Args:
        server: The sign-in service's metadata.
        guard: The guard for the server's sign-in.

    Returns:
        The client the service registered, with the authentication it named.

    Raises:
        ProviderError: The request fails, the service refuses, or its answer is unusable.
    """
    request = {
        "client_name": "agent6",
        "redirect_uris": [REDIRECT_URI],
        "grant_types": ["authorization_code", "refresh_token"],
        "token_endpoint_auth_method": "none",
        "application_type": "native",
    }
    where = server.registration_endpoint
    try:
        resp = guard.request(
            "POST",
            where,
            headers={"content-type": "application/json", **oauth_guard.ACCEPT_JSON},
            content=json.dumps(request).encode("utf-8"),
        )
    except httpx2.HTTPError as exc:
        raise provider_types.ProviderError(f"could not reach {where}: {exc}") from exc
    if resp.status_code not in (200, 201):
        excerpt = transport.error_excerpt(resp, resp.text, lambda text: text, limit=200)
        raise provider_types.ProviderError(
            f"{where} refused the registration: HTTP {resp.status_code}:"
            f" {oauth_protocol.printable(excerpt)}"
        )
    try:
        data: Any = json_input.loads(resp.content)
    except ValueError as exc:
        raise provider_types.ProviderError(
            f"{where} answered the registration with no JSON"
        ) from exc
    if not isinstance(data, dict):
        data = dict[str, Any]()
    client_id, secret, named = (
        data.get("client_id"),
        data.get("client_secret") or "",
        data.get("token_endpoint_auth_method"),
    )
    if not isinstance(client_id, str) or not client_id or not isinstance(secret, str):
        raise provider_types.ProviderError(
            f"{where} answered the registration with no usable client"
        )
    if named is None:
        return Registration(client_id, _client_auth(secret, server))
    method = _AUTH_METHODS.get(str(named))
    if method is None or (method != "none") != bool(secret):
        shown = oauth_protocol.printable(str(named), 40)
        raise provider_types.ProviderError(
            f"{where} registered agent6 for client authentication {shown!r}"
            f" {'with' if secret else 'without'} a secret, which agent6 cannot use"
        )
    return Registration(client_id, oauth_protocol.ClientAuth(method, secret))


# RFC 7591 `token_endpoint_auth_method` values, and the `ClientAuth` method each is.
_AUTH_METHODS: dict[str, Literal["none", "basic", "form"]] = {
    "none": "none",
    "client_secret_basic": "basic",
    "client_secret_post": "form",
}


def _client_auth(secret: str, server: AuthServer) -> oauth_protocol.ClientAuth:
    """Return how a client with this secret proves itself to the service.

    Basic when the service lists it or lists nothing (RFC 8414's default), else the form
    method; a service that lists only `none` takes no secret.

    Args:
        secret: The client's secret; "" for a public client.
        server: The sign-in service's metadata.

    Returns:
        The client authentication.

    Raises:
        ProviderError: The client has a secret and the service lists no method agent6 has.
    """
    methods = server.auth_methods
    if not secret:
        return oauth_protocol.ClientAuth()
    if not methods or "client_secret_basic" in methods:
        return oauth_protocol.ClientAuth("basic", secret)
    if "client_secret_post" in methods:
        return oauth_protocol.ClientAuth("form", secret)
    if "none" in methods:
        return oauth_protocol.ClientAuth()
    listed = oauth_protocol.printable(" ".join(methods), 120)
    raise provider_types.ProviderError(
        f"the sign-in service {server.issuer} takes no client authentication agent6 can send"
        f" (token_endpoint_auth_methods_supported: {listed})"
    )
