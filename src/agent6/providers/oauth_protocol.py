# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The OAuth wire shapes every sign-in shares: PKCE, the callback, the token grant.

A profile (the ChatGPT sign-in) or a configured issuer supplies the endpoints, the client
registration and the label its errors carry; this module owns the requests and reads back
nothing a remote returns except the validated grant fields and a scrubbed error text.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import hmac
import json
import math
import secrets
import time
from collections.abc import Callable, Mapping
from typing import Any, Literal, Protocol
from urllib import parse

import httpx2

from agent6 import json_input, json_shape
from agent6.providers import provider_types, transport

TOKEN_TIMEOUT_S = 30.0
# The refresh token itself is dead; re-consent is the only repair.
PERMANENT_REFRESH_CODES = frozenset(
    {"refresh_token_expired", "refresh_token_reused", "refresh_token_invalidated", "invalid_grant"}
)


class OAuthError(provider_types.ProviderError):
    """A token endpoint refusal with an allowlisted refresh-error code.

    Attributes:
        code: One of PERMANENT_REFRESH_CODES, or None for an unclassified refusal.
    """

    def __init__(self, message: str, *, status_code: int, code: str | None = None) -> None:
        super().__init__(message, status_code=status_code)
        self.code = code


@dataclasses.dataclass(frozen=True, slots=True)
class TokenGrant:
    """One token-endpoint response, from an exchange or a refresh.

    Attributes:
        access_token: The bearer.
        refresh_token: The rotating refresh token; "" when the response omitted it.
        expires_in: The bearer's lifetime in seconds; None when the issuer named none.
        id_token: The identity JWT; "" when absent.
        scope: The scopes granted, space-separated; "" when the response named none.
    """

    access_token: str
    refresh_token: str
    expires_in: float | None
    id_token: str = ""
    scope: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class ClientAuth:
    """How the client proves itself at a token endpoint (RFC 6749 section 2.3.1).

    Attributes:
        method: "none" sends `client_id` in the form; "basic" sends the id and the secret in
            an `Authorization: Basic` header; "form" sends both in the form.
        secret: The client secret; "" for "none".
    """

    method: Literal["none", "basic", "form"] = "none"
    secret: str = dataclasses.field(default="", repr=False)

    def __post_init__(self) -> None:
        """Refuse a secret the method would not send, or a method without its secret.

        Raises:
            ValueError: "none" with a secret, or "basic" or "form" without one.
        """
        if (self.method == "none") == bool(self.secret):
            needs = "no secret" if self.method == "none" else "a secret"
            raise ValueError(f"client authentication {self.method!r} takes {needs}")


class Poster(Protocol):
    """Sends fields to a token endpoint and returns the response read whole: `post_form`."""

    def __call__(
        self,
        url: str,
        data: dict[str, str],
        timeout_s: float,
        headers: Mapping[str, str] | None = None,
    ) -> httpx2.Response:
        """Return the endpoint's response to the fields."""
        ...


def pkce_challenge(verifier: str) -> str:
    """Return the RFC 7636 S256 challenge for a verifier."""
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def pkce_pair() -> tuple[str, str]:
    """Return a fresh RFC 7636 `(code_verifier, code_challenge)` pair."""
    verifier = secrets.token_urlsafe(64)
    return verifier, pkce_challenge(verifier)


def parse_callback(
    pasted: str,
    *,
    state: str,
    redirect_uri: str = "",
    issuer: str = "",
    iss_supported: bool = False,
) -> str:
    """Read the authorization code off the callback URL the browser landed on.

    The `iss` check follows RFC 9207 section 2.4 as the MCP authorization page tightens it:
    a present `iss` must equal the issuer character for character, and an absent one is
    refused only when the issuer's metadata promised it. It runs before `error` is read, so
    a callback from another sign-in service gets nothing reflected.

    Args:
        pasted: The full callback URL, or just its query string.
        state: The state the sign-in started with.
        redirect_uri: The redirect the sign-in registered; a full URL must match its
            scheme, host, port and path. "" accepts any origin (a query-only paste).
        issuer: The issuer recorded from the sign-in service's validated metadata; ""
            skips the `iss` check.
        iss_supported: The metadata's `authorization_response_iss_parameter_supported`.

    Returns:
        The code.

    Raises:
        ValueError: Another origin or path, more or fewer than one state, a state mismatch,
            more than one `iss`, an `iss` that is not the issuer, a missing `iss` the issuer
            promised, a refusal carried in the `error` parameter, more or fewer than one
            code, or a code beside an error; the message names which.
    """
    text = pasted.strip()
    if "?" in text or text.startswith(("http://", "https://")):
        parts = parse.urlsplit(text)
        if redirect_uri:
            want = parse.urlsplit(redirect_uri)
            same = (
                parts.scheme == want.scheme
                and (parts.hostname or "").lower() == (want.hostname or "").lower()
                and parts.port == want.port
                and parts.path == want.path
            )
            if not same:
                raise ValueError(
                    "this URL is not the sign-in's redirect; paste the URL the browser landed on"
                )
        query = parts.query
    else:
        query = text
    pairs = parse.parse_qsl(query, keep_blank_values=True)
    states = [v for k, v in pairs if k == "state"]
    codes = [v for k, v in pairs if k == "code"]
    errors = [v for k, v in pairs if k == "error"]
    # The state is checked first, so a callback this sign-in did not start gets nothing reflected.
    if len(states) > 1:
        raise ValueError("the callback must carry exactly one state")
    # Compared as bytes: `compare_digest` takes ASCII text only, and a pasted state is any text.
    if not states or not hmac.compare_digest(
        states[0].encode("utf-8", "surrogatepass"), state.encode("utf-8", "surrogatepass")
    ):
        raise ValueError("state mismatch: this callback is not from the sign-in agent6 started")
    if issuer and (refusal := _iss_refusal(pairs, issuer, iss_supported=iss_supported)):
        raise ValueError(refusal)
    if codes and errors:
        raise ValueError("the callback carries both a code and an error; it must carry one of them")
    if errors:
        descriptions = [v for k, v in pairs if k == "error_description"]
        detail = printable((descriptions[0] if descriptions else "") or errors[0])
        raise ValueError(f"sign-in was refused: {detail}")
    if len(codes) > 1:
        raise ValueError("the callback must carry exactly one code")
    if not codes:
        raise ValueError("no `code` parameter found; paste the full URL the browser landed on")
    return codes[0]


def _iss_refusal(pairs: list[tuple[str, str]], issuer: str, *, iss_supported: bool) -> str:
    """Return why a callback's `iss` refuses it, or "" (the MCP authorization page's table).

    Args:
        pairs: The callback's query parameters.
        issuer: The issuer recorded from the sign-in service's validated metadata.
        iss_supported: The metadata's `authorization_response_iss_parameter_supported`.

    Returns:
        The refusal: more than one `iss`, one that differs from the issuer in any character,
        or none when the metadata promised it; "" when the callback may be read.
    """
    found = [v for k, v in pairs if k == "iss"]
    if len(found) > 1:
        return "the callback must carry at most one iss"
    # A plain comparison (RFC 3986 section 6.2.1): no case folding, no trailing-slash rule.
    if found and found[0] != issuer:
        return f"iss mismatch: this callback is not from the sign-in service {issuer}"
    if not found and iss_supported:
        return f"the callback carries no iss, which {issuer} sends with every callback"
    return ""


def post_form(
    url: str, data: dict[str, str], timeout_s: float, headers: Mapping[str, str] | None = None
) -> httpx2.Response:
    """Return a token endpoint's response to a form POST; the seam tests stub."""
    return transport.http_request(
        "POST",
        url,
        headers={
            **(headers or {}),
            "content-type": "application/x-www-form-urlencoded",
            "accept": "application/json",
        },
        content=parse.urlencode(data).encode("ascii"),
        timeout=timeout_s,
        cap=transport.CREDENTIAL_BODY_BYTES,
    )


def post_json(
    url: str, data: dict[str, str], timeout_s: float, headers: Mapping[str, str] | None = None
) -> httpx2.Response:
    """Return an endpoint's response to a JSON POST; the seam tests stub."""
    return transport.http_request(
        "POST",
        url,
        headers={**(headers or {}), "accept": "application/json"},
        json=dict(data),
        timeout=timeout_s,
        cap=transport.CREDENTIAL_BODY_BYTES,
    )


HeadersFactory = Callable[[], Mapping[str, str]]


def _post(
    url: str,
    data: dict[str, str],
    *,
    encoding: str,
    timeout_s: float,
    headers: HeadersFactory | None = None,
    auth_headers: Mapping[str, str] | None = None,
    post: Poster | None = None,
) -> httpx2.Response:
    """Send a device or token request in the configured encoding.

    Args:
        url: The endpoint.
        data: The parameters.
        encoding: "form" or "json".
        timeout_s: The request timeout.
        headers: Renders the operator's headers addressed to this request; None sends none.
        auth_headers: The client authentication's headers; an operator header of the same name,
            in any letter case, gives way to them.
        post: Sends the request in place of `post_form` or `post_json`; None picks one by
            `encoding`.

    Returns:
        The response.
    """
    poster = post or (post_json if encoding == "json" else post_form)
    owned = {name.lower() for name in auth_headers or {}}
    operator = headers() if headers is not None else {}
    sent = {name: value for name, value in operator.items() if name.lower() not in owned}
    sent.update(auth_headers or {})
    return poster(url, data, timeout_s, headers=sent)


def _client_fields(
    client_id: str, client_auth: ClientAuth | None
) -> tuple[dict[str, str], dict[str, str], tuple[str, ...]]:
    """Return what identifies the client at a token endpoint, and the values to scrub.

    Args:
        client_id: The client registration.
        client_auth: How the client proves itself; None is a public client.

    Returns:
        The form fields, the headers, and the secret values an echoed error must not show.
    """
    if client_auth is None or client_auth.method == "none":
        return {"client_id": client_id}, {}, ()
    secret = client_auth.secret
    # The form body and the Basic pair both carry the secret form-urlencoded; an echo shows it so.
    spelled = parse.quote_plus(secret)
    hidden = (secret, spelled) if spelled != secret else (secret,)
    if client_auth.method == "form":
        return {"client_id": client_id, "client_secret": secret}, {}, hidden
    # RFC 6749 section 2.3.1: each part is form-urlencoded before the two are joined.
    pair = f"{parse.quote_plus(client_id)}:{spelled}"
    basic = base64.b64encode(pair.encode("utf-8")).decode("ascii")
    return {}, {"authorization": f"Basic {basic}"}, (*hidden, basic)


def authorization_url(
    endpoint: str,
    client_id: str,
    *,
    redirect_uri: str,
    scopes: tuple[str, ...],
    state: str,
    challenge: str,
    extra: dict[str, str] | None = None,
) -> str:
    """Build the browser URL that starts an authorization-code sign-in with PKCE.

    Args:
        endpoint: The authorization endpoint.
        client_id: The client registration.
        redirect_uri: The loopback redirect the code returns to.
        scopes: The scopes requested; empty sends no `scope`.
        state: The state the callback must echo.
        challenge: The PKCE challenge.
        extra: Static parameters sent after the protocol's own.

    Returns:
        The URL, the endpoint's own query kept ahead of the sign-in's.
    """
    params = [("response_type", "code"), ("client_id", client_id), ("redirect_uri", redirect_uri)]
    if scopes:
        params.append(("scope", " ".join(scopes)))
    params += [("code_challenge", challenge), ("code_challenge_method", "S256"), ("state", state)]
    params += list((extra or {}).items())
    joiner = "&" if parse.urlsplit(endpoint).query else "?"
    return f"{endpoint}{joiner}{parse.urlencode(params)}"


def grant_from_response(resp: httpx2.Response, *, operation: str, label: str) -> TokenGrant:
    """Parse a 2xx token response.

    Args:
        resp: The response.
        operation: "exchange" or "refresh", for the error.
        label: The sign-in the error names ("ChatGPT", a provider name).

    Returns:
        The grant.

    Raises:
        ProviderError: The body is not JSON or a field is unusable.
    """  # noqa: DOC501  # the ValueError is raised and caught in the same try
    try:
        data: object = json_input.loads(resp.content)
    except ValueError as exc:
        raise provider_types.ProviderError(
            transport.json_failure(f"{label} token {operation}", resp.status_code, exc)
        ) from exc
    if (
        not json_shape.is_object(data)
        or not isinstance(access := data.get("access_token"), str)
        or not access
    ):
        raise provider_types.ProviderError(
            f"{label} token {operation} response carried no access_token"
        )
    if not header_safe(access):
        raise provider_types.ProviderError(
            f"{label} token {operation} response carried an access_token that cannot ride a"
            " header (a control character or a non-ASCII byte; the value is not shown)"
        )
    refresh = data.get("refresh_token")
    if refresh is None:
        refresh = ""
    if not isinstance(refresh, str) or not header_safe(refresh or "x"):
        raise provider_types.ProviderError(
            f"{label} token {operation} response carried an unusable refresh_token"
        )
    identity = data.get("id_token")
    if identity is None:
        identity = ""
    if not isinstance(identity, str):
        raise provider_types.ProviderError(
            f"{label} token {operation} response carried an unusable id_token"
        )
    scope = data.get("scope")
    if scope is None:
        scope = ""
    if not isinstance(scope, str):
        raise provider_types.ProviderError(
            f"{label} token {operation} response carried an unusable scope"
        )
    expires = data.get("expires_in")
    expires_in: float | None = None
    if expires is not None:
        try:
            expires_in = float(expires) if isinstance(expires, (int, float, str)) else 0.0
            if isinstance(expires, bool) or not math.isfinite(expires_in) or expires_in <= 0:
                raise ValueError
        except (TypeError, ValueError, OverflowError) as exc:
            raise provider_types.ProviderError(
                f"{label} token {operation} response carried an unusable expires_in"
            ) from exc
    return TokenGrant(
        access_token=access,
        refresh_token=refresh,
        expires_in=expires_in,
        id_token=identity,
        scope=scope,
    )


def header_safe(token: str) -> bool:
    """Return whether a token can ride an HTTP header value: visible ASCII, no space."""
    return bool(token) and all(0x21 <= ord(ch) <= 0x7E for ch in token)


def scrub(text: str, secrets: tuple[str, ...]) -> str:
    """Return the text with every echoed credential value replaced.

    Raw and JSON-escaped spellings are covered, including short device codes.

    Args:
        text: A response body.
        secrets: The credential values the request sent.

    Returns:
        The text, each value replaced by `<REDACTED>`.
    """
    for value in secrets:
        if not value:
            continue
        for spelling in {value, json.dumps(value)[1:-1]}:
            text = text.replace(spelling, "<REDACTED>")
    return text


def redirect_refusal(
    resp: httpx2.Response, *, operation: str, label: str
) -> provider_types.ProviderError:
    """Return the error for a token endpoint that answered with a redirect, never followed."""
    return provider_types.ProviderError(
        f"{label} token {operation} redirected (HTTP {resp.status_code}); refusing to follow"
        " with credentials (the Location is not shown: it may echo them)",
        status_code=resp.status_code,
    )


def printable(text: str, limit: int = 300) -> str:
    """Return remote text fit for a terminal: printable characters only, clipped."""
    return "".join(ch for ch in text if ch.isprintable())[:limit]


def token_error(
    resp: httpx2.Response,
    *,
    operation: str,
    provider: str,
    label: str,
    secrets: tuple[str, ...] = (),
) -> OAuthError:
    """Classify a non-2xx token response.

    Args:
        resp: The response.
        operation: "exchange" or "refresh", for the error.
        provider: The provider name, for the reconnect hint.
        label: The sign-in the error names.
        secrets: The request's credential values, scrubbed from an echoed body.

    Returns:
        A 401 naming the reconnect for a dead refresh token; otherwise an error
        carrying the response's status for the retry policy.
    """
    body = transport.error_excerpt(resp, resp.text, lambda text: scrub(text, secrets), limit=300)
    raw_code = error_code_of(resp)
    code = raw_code if raw_code in PERMANENT_REFRESH_CODES else None
    detail = printable(scrub(raw_code, secrets), 80)
    if resp.status_code == 401 or code is not None:
        return OAuthError(
            f"{label} sign-in is no longer valid ({detail or f'HTTP {resp.status_code}'});"
            f" run `agent6 connect {provider}` to sign in again.",
            status_code=401,
            code=code,
        )
    return OAuthError(
        f"{label} token {operation} failed: HTTP {resp.status_code}: {body}",
        status_code=resp.status_code,
    )


def exchange_code(
    token_endpoint: str,
    client_id: str,
    *,
    code: str,
    verifier: str,
    redirect_uri: str,
    provider: str,
    label: str,
    encoding: str = "form",
    headers: HeadersFactory | None = None,
    timeout_s: float = TOKEN_TIMEOUT_S,
    extra: Mapping[str, str] | None = None,
    client_auth: ClientAuth | None = None,
    post: Poster | None = None,
) -> TokenGrant:
    """Exchange an authorization code for a token grant.

    Args:
        token_endpoint: The token endpoint.
        client_id: The client registration.
        code: The authorization code.
        verifier: The PKCE verifier the code was minted against.
        redirect_uri: The redirect of the flow that minted the code.
        provider: The provider name, for the reconnect hint.
        label: The sign-in the errors name.
        encoding: "form" or "json".
        headers: Renders the operator's headers addressed to this request; None sends none.
        timeout_s: The request timeout.
        extra: More fields, such as RFC 8707's `resource`; the protocol's own fields win.
        client_auth: How the client proves itself; None is a public client.
        post: Sends the request in place of `post_form` or `post_json`.

    Returns:
        The grant.

    Raises:
        ProviderError: The endpoint was unreachable or refused the exchange.
    """  # noqa: DOC501  # `token_error` builds the ProviderError named above
    fields, auth_headers, hidden = _client_fields(client_id, client_auth)
    hidden = (code, verifier, *hidden)
    try:
        resp = _post(
            token_endpoint,
            {
                **(extra or {}),
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": redirect_uri,
                **fields,
                "code_verifier": verifier,
            },
            encoding=encoding,
            timeout_s=timeout_s,
            headers=headers,
            auth_headers=auth_headers,
            post=post,
        )
    except httpx2.HTTPError as exc:
        raise provider_types.ProviderError(
            f"could not reach {token_endpoint}: {scrub(str(exc), hidden)}"
        ) from exc
    if 300 <= resp.status_code < 400:
        raise redirect_refusal(resp, operation="exchange", label=label)
    if resp.status_code >= 400:
        raise token_error(
            resp, operation="exchange", provider=provider, label=label, secrets=hidden
        )
    return grant_from_response(resp, operation="exchange", label=label)


def refresh_grant(
    token_endpoint: str,
    client_id: str,
    refresh_token: str,
    *,
    provider: str,
    label: str,
    encoding: str = "form",
    headers: HeadersFactory | None = None,
    timeout_s: float = TOKEN_TIMEOUT_S,
    extra: Mapping[str, str] | None = None,
    client_auth: ClientAuth | None = None,
    post: Poster | None = None,
) -> TokenGrant:
    """Trade a refresh token for a fresh grant; tokens may rotate.

    Args:
        token_endpoint: The token endpoint.
        client_id: The client registration.
        refresh_token: The refresh token.
        provider: The provider name, for the reconnect hint.
        label: The sign-in the errors name.
        encoding: "form" or "json".
        headers: Renders the operator's headers addressed to this request; None sends none.
        timeout_s: The request timeout.
        extra: More fields, such as RFC 8707's `resource`; the protocol's own fields win.
        client_auth: How the client proves itself; None is a public client.
        post: Sends the request in place of `post_form` or `post_json`.

    Returns:
        The grant.

    Raises:
        ProviderError: The endpoint was unreachable or refused.
    """  # noqa: DOC501  # `token_error` builds the ProviderError named above
    fields, auth_headers, hidden = _client_fields(client_id, client_auth)
    hidden = (refresh_token, *hidden)
    try:
        resp = _post(
            token_endpoint,
            {
                **(extra or {}),
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                **fields,
            },
            encoding=encoding,
            timeout_s=timeout_s,
            headers=headers,
            auth_headers=auth_headers,
            post=post,
        )
    except httpx2.HTTPError as exc:
        raise provider_types.ProviderError(
            f"could not reach {token_endpoint}: {scrub(str(exc), hidden)}"
        ) from exc
    if 300 <= resp.status_code < 400:
        raise redirect_refusal(resp, operation="refresh", label=label)
    if resp.status_code >= 400:
        raise token_error(resp, operation="refresh", provider=provider, label=label, secrets=hidden)
    return grant_from_response(resp, operation="refresh", label=label)


def revoke_tokens(
    revocation_endpoint: str,
    client_id: str,
    *,
    access_token: str,
    refresh_token: str,
    encoding: str,
    headers: HeadersFactory | None = None,
    timeout_s: float = TOKEN_TIMEOUT_S,
    client_auth: ClientAuth | None = None,
    post: Poster | None = None,
) -> str | None:
    """Revoke the grant at sign-out, best effort.

    The refresh token kills the whole grant; the access token is the fallback.

    Args:
        revocation_endpoint: The revocation endpoint.
        client_id: The client registration.
        access_token: The stored access token.
        refresh_token: The stored refresh token; "" when the grant has none.
        encoding: "form" (RFC 7009) or "json".
        headers: Renders the operator's headers addressed to this request; None sends none.
        timeout_s: The request timeout.
        client_auth: How the client proves itself (RFC 7009 section 2.1); None sends the
            `client_id` with a refresh token only.
        post: Sends the request in place of `post_form` or `post_json`.

    Returns:
        None on success, else the error's description; the caller removes the
        local tokens either way.
    """
    token, hint = (
        (refresh_token, "refresh_token") if refresh_token else (access_token, "access_token")
    )
    body: dict[str, str] = {"token": token, "token_type_hint": hint}
    fields, auth_headers, hidden = _client_fields(client_id, client_auth)
    if client_auth is not None or hint == "refresh_token":
        body.update(fields)
    hidden = (token, *hidden)
    try:
        resp = _post(
            revocation_endpoint,
            body,
            encoding=encoding,
            timeout_s=timeout_s,
            headers=headers,
            auth_headers=auth_headers,
            post=post,
        )
    except (httpx2.HTTPError, provider_types.ProviderError) as exc:
        return f"could not reach {revocation_endpoint}: {scrub(str(exc), hidden)}"
    if 300 <= resp.status_code < 400:
        return f"redirected (HTTP {resp.status_code}); not followed, so nothing was revoked"
    if resp.status_code >= 400:
        excerpt = transport.error_excerpt(
            resp, resp.text, lambda text: scrub(text, hidden), limit=200
        )
        return f"HTTP {resp.status_code}: {excerpt}"
    return None


# A device grant waits this long at most, whatever expiry the issuer reports.
DEVICE_CEILING_S = 15 * 60.0
# One poll waits this long at most, whatever interval the issuer asks for or adds.
POLL_INTERVAL_CEILING_S = 60.0


@dataclasses.dataclass(frozen=True, slots=True)
class DeviceGrant:
    """A started device-authorization grant (RFC 8628).

    Attributes:
        device_code: The code the poll sends; never shown.
        user_code: The code the person types at the verification URI.
        verification_uri: Where the person types it.
        verification_uri_complete: The same with the code filled in; "" when absent.
        interval_s: The polling interval the issuer asked for.
        expires_at: When the codes die, as a monotonic deadline.
    """

    device_code: str
    user_code: str
    verification_uri: str
    verification_uri_complete: str
    interval_s: float
    expires_at: float


def start_device_grant(
    endpoint: str,
    client_id: str,
    *,
    scopes: tuple[str, ...],
    encoding: str,
    label: str,
    headers: HeadersFactory | None = None,
    timeout_s: float = TOKEN_TIMEOUT_S,
    now: Callable[[], float] = time.monotonic,
) -> DeviceGrant:
    """Begin the device grant: ask the issuer for a user code.

    Args:
        endpoint: The device authorization endpoint.
        client_id: The client registration.
        scopes: The scopes requested; empty sends no `scope`.
        encoding: "form" or "json".
        headers: Renders the operator's headers addressed to this request; None sends none.
        label: The sign-in the errors name.
        timeout_s: The request timeout.
        now: The monotonic clock.

    Returns:
        The started grant.

    Raises:
        ProviderError: The endpoint was unreachable, redirected, refused, or answered malformed.
    """  # noqa: DOC501  # `redirect_refusal` builds the ProviderError named above
    body = {"client_id": client_id}
    if scopes:
        body["scope"] = " ".join(scopes)
    try:
        resp = _post(endpoint, body, encoding=encoding, timeout_s=timeout_s, headers=headers)
    except httpx2.HTTPError as exc:
        raise provider_types.ProviderError(f"could not reach {endpoint}: {exc}") from exc
    if 300 <= resp.status_code < 400:
        raise redirect_refusal(resp, operation="device start", label=label)
    if resp.status_code >= 400:
        raise provider_types.ProviderError(
            f"{label} device sign-in refused: HTTP {resp.status_code}:"
            # The device request carries no secret to redact.
            f" {transport.error_excerpt(resp, resp.text, lambda text: text, limit=200)}"
        )
    try:
        data: Any = json_input.loads(resp.content)
    except ValueError as exc:
        raise provider_types.ProviderError(
            transport.json_failure(f"{label} device sign-in", resp.status_code, exc)
        ) from exc
    try:
        uri = str(data["verification_uri"])
        complete = str(data.get("verification_uri_complete") or "")
        if parse.urlsplit(complete).scheme != "https":
            complete = ""
        grant = DeviceGrant(
            device_code=str(data["device_code"]),
            user_code=str(data["user_code"]),
            verification_uri=uri,
            verification_uri_complete=complete,
            interval_s=min(max(1.0, float(data.get("interval") or 5.0)), POLL_INTERVAL_CEILING_S),
            expires_at=now() + min(float(data.get("expires_in") or 600.0), DEVICE_CEILING_S),
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise provider_types.ProviderError(
            f"{label} device sign-in response was malformed"
        ) from exc
    uris = (grant.verification_uri, grant.verification_uri_complete)
    if parse.urlsplit(grant.verification_uri).scheme != "https" or any(
        u != printable(u, 2048) for u in uris
    ):
        raise provider_types.ProviderError(
            f"{label} device sign-in named an unusable verification URI"
        )
    if not grant.user_code.isprintable() or len(grant.user_code) > 64:
        raise provider_types.ProviderError(
            f"{label} device sign-in response carried an unusable user code"
        )
    return grant


def poll_device_grant(
    token_endpoint: str,
    client_id: str,
    grant: DeviceGrant,
    *,
    encoding: str,
    label: str,
    headers: HeadersFactory | None = None,
    timeout_s: float = TOKEN_TIMEOUT_S,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
) -> TokenGrant:
    """Poll the token endpoint until the person approves, refuses, or the codes expire.

    `authorization_pending` waits the interval, `slow_down` adds five seconds to it; the
    issuer may answer either as a 4xx or as a 200 whose body carries the error.

    Args:
        token_endpoint: The token endpoint.
        client_id: The client registration.
        grant: The started grant.
        encoding: "form" or "json".
        headers: Renders the operator's headers addressed to this request; None sends none.
        label: The sign-in the errors name.
        timeout_s: The request timeout.
        sleep: The wait between polls.
        now: The monotonic clock.

    Returns:
        The token grant.

    Raises:
        ProviderError: The endpoint was unreachable or redirected, the person refused, the
            codes expired, or the issuer answered an unknown error.
    """  # noqa: DOC501  # `redirect_refusal` builds the ProviderError named above
    interval = grant.interval_s
    while now() < grant.expires_at:
        body = {
            "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            "device_code": grant.device_code,
            "client_id": client_id,
        }
        try:
            resp = _post(
                token_endpoint, body, encoding=encoding, timeout_s=timeout_s, headers=headers
            )
        except httpx2.HTTPError as exc:
            raise provider_types.ProviderError(
                f"could not reach {token_endpoint}: {scrub(str(exc), (grant.device_code,))}"
            ) from exc
        if 300 <= resp.status_code < 400:
            raise redirect_refusal(resp, operation="device poll", label=label)
        code = error_code_of(resp)
        if resp.status_code < 400 and not code:
            return grant_from_response(resp, operation="device", label=label)
        if code == "slow_down":
            interval = min(interval + 5.0, POLL_INTERVAL_CEILING_S)
        if code in ("authorization_pending", "slow_down"):
            left = grant.expires_at - now()
            if left <= 0:
                break
            sleep(min(interval, left))
            continue
        if code == "access_denied":
            raise provider_types.ProviderError(f"{label} sign-in was refused at the issuer")
        if code == "expired_token":
            raise provider_types.ProviderError(f"{label} device code expired before it was entered")
        excerpt = transport.error_excerpt(
            resp, resp.text, lambda text: scrub(text, (grant.device_code,)), limit=200
        )
        raise provider_types.ProviderError(
            f"{label} device sign-in failed: HTTP {resp.status_code}: {excerpt}"
        )
    raise provider_types.ProviderError(f"{label} device code expired before it was entered")


def error_code_of(resp: httpx2.Response) -> str:
    """Return the error code a response body carries; "" when it has none."""
    try:
        data: object = json_input.loads(resp.content)
    except ValueError:
        return ""
    err = data.get("error") if json_shape.is_object(data) else None
    return str(err.get("code") if json_shape.is_object(err) else err or "")


def jwt_claims(token: str) -> dict[str, object]:
    """Return a JWT's payload claims; `{}` on any malformation.

    No signature check: agent6 is the OAuth client, not a verifier, and the
    claims are only read back for an account id or a plan type.

    Args:
        token: An access token or id_token.

    Returns:
        The decoded payload.
    """
    parts = token.split(".")
    if len(parts) != 3:
        return {}
    payload = parts[1] + "=" * (-len(parts[1]) % 4)
    try:
        decoded: object = json_input.loads(
            base64.b64decode(payload.encode("ascii"), altchars=b"-_", validate=True)
        )
    except ValueError:
        return {}
    return decoded if json_shape.is_object(decoded) else {}
