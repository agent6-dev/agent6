# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The MCP sign-in's steps: ask the server, discover, ask the operator, register, authorize.

Discovery runs only here, in a command the operator typed: the server's 401 names its
metadata, that names a sign-in service, and agent6 asks before the first request to a service
it has not signed in at. Every address a remote names goes through `oauth_guard`. Nothing a
remote returns is executed: agent6 reads JSON, compares strings and opens one checked address.
"""

from __future__ import annotations

import json
import secrets
import time
from typing import Any
from urllib import parse

import httpx2

from agent6.config import mcp_sign_in, sandbox_config, secret_store
from agent6.mcp import challenge as challenge_header
from agent6.mcp import protocol
from agent6.providers import oauth_discovery, oauth_guard, oauth_mcp, oauth_protocol, provider_types
from agent6.ui.cli import common, connect_oauth

# The most characters of a remote's text one line shows.
_SHOWN_CAP = 300


class RefusedError(Exception):
    """A sign-in or a sign-out stops; the message says why."""


def save(name: str, sign_in: mcp_sign_in.SignIn) -> None:
    """Store a sign-in under the secrets file's lock.

    Args:
        name: The server's name under `mcp.servers`.
        sign_in: The sign-in.

    Raises:
        RefusedError: The secrets file could not be written.
    """
    try:
        mcp_sign_in.save(name, sign_in)
    except (secret_store.SecretsError, OSError) as exc:
        raise RefusedError(f"the sign-in could not be stored: {exc}") from exc


def sign_in_interactively(
    name: str, srv: sandbox_config.MCPServerEntry, flow: str
) -> mcp_sign_in.SignIn | None:
    """Run the sign-in the server asks for and return it, unsaved.

    Args:
        name: The server's name under `mcp.servers`.
        srv: The server's entry: a `url` server without `token_env`.
        flow: `auto`, `browser` or `paste`.

    Returns:
        The sign-in; None when the server asks for none.

    Raises:
        RefusedError: The operator declined, or a step failed; nothing is stored.
    """
    guard = oauth_guard.Guard.for_server(srv.url, trust_env=srv.http_trust_env)
    try:
        return _sign_in(name, srv, flow, guard)
    except oauth_guard.NoAnswerError as exc:
        hint = f"; {oauth_guard.DIRECT}" if srv.http_trust_env else ""
        raise RefusedError(f"{shown(str(exc))}{hint}") from exc
    except provider_types.ProviderError as exc:
        raise RefusedError(shown(str(exc))) from exc


def _sign_in(
    name: str, srv: sandbox_config.MCPServerEntry, flow: str, guard: oauth_guard.Guard
) -> mcp_sign_in.SignIn | None:
    """Discover, ask, register, authorize and exchange, in the MCP authorization page's order.

    Args:
        name: The server's name under `mcp.servers`.
        srv: The server's entry.
        flow: `auto`, `browser` or `paste`.
        guard: The guard for this server's sign-in.

    Returns:
        The sign-in; None when the server asks for none.

    Raises:
        RefusedError: The operator declined, or no code came back.
    """
    refused = _first_answer(name, srv.url, guard)
    if refused is None:
        return None
    challenge = challenge_header.parse_challenge(refused.headers.get("www-authenticate", ""))
    resource = oauth_discovery.find_resource(srv.url, challenge, guard)
    stored = stored_sign_in(name, srv)
    wanted = stored.scope_wanted if stored is not None else ""
    asked = challenge.scope or " ".join(resource.scopes_supported or ())
    if refusal := guard.refusal(resource.issuer, field="issuer"):
        raise RefusedError(shown(refusal))
    print(f"It names this sign-in service: {shown(resource.issuer)}")
    if scopes := oauth_mcp.scope_union(asked, wanted):
        print(f"Scopes asked: {scopes}")
    if (stored is None or stored.issuer != resource.issuer) and not _go_ahead():
        raise RefusedError("stopped; nothing was sent to the sign-in service")
    server = oauth_discovery.find_auth_server(resource.issuer, guard)
    secret = ""
    if srv.oauth_client_id and "none" not in server.auth_methods:
        secret = _client_secret(srv.oauth_client_id)
    registration = oauth_discovery.register(
        server, guard, client_id=srv.oauth_client_id, client_secret=secret
    )
    scope = oauth_mcp.scope_union(oauth_discovery.choose_scope(challenge, resource, server), wanted)
    verifier, pkce = oauth_protocol.pkce_pair()
    state = secrets.token_urlsafe(24)
    url = oauth_protocol.authorization_url(
        server.authorization_endpoint,
        registration.client_id,
        redirect_uri=oauth_discovery.REDIRECT_URI,
        scopes=tuple(scope.split()),
        state=state,
        challenge=pkce,
        extra={"resource": resource.resource},
    )
    if refusal := guard.refusal(url, field="authorization address"):
        raise RefusedError(shown(refusal))
    code = _code(url, state, server, flow)
    grant = oauth_protocol.exchange_code(
        server.token_endpoint,
        registration.client_id,
        code=code,
        verifier=verifier,
        redirect_uri=oauth_discovery.REDIRECT_URI,
        provider=f"mcp.{name}",
        label=server.issuer,
        extra={"resource": resource.resource},
        client_auth=registration.client_auth,
        post=guard.post_form,
    )
    now = time.time()
    return mcp_sign_in.SignIn(
        binding=oauth_mcp.fingerprint(srv.url, srv.oauth_client_id),
        issuer=server.issuer,
        token_endpoint=server.token_endpoint,
        revocation_endpoint=server.revocation_endpoint,
        iss_supported=server.iss_supported,
        resource=resource.resource,
        client_id=registration.client_id,
        client_secret=registration.client_auth.secret,
        client_auth=registration.client_auth.method,
        access_token=grant.access_token,
        refresh_token=grant.refresh_token,
        issued_at=now,
        expires_at=None if grant.expires_in is None else now + grant.expires_in,
        scope=oauth_mcp.scope_union(grant.scope) or scope,
        scope_wanted="",
    )


def _first_answer(name: str, url: str, guard: oauth_guard.Guard) -> httpx2.Response | None:
    """Send the server one `initialize` without a token and return its 401.

    Args:
        name: The server's name.
        url: The server's configured `url`, dialled as a run dials it.
        guard: The guard, for its sender and `http_trust_env`.

    Returns:
        The 401; None when the server asks for no sign-in. Either is said.

    Raises:
        RefusedError: The server could not be reached.
    """
    payload: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": protocol.HANDSHAKE_VERSIONS[0],
            "capabilities": {},
            "clientInfo": protocol.client_info(),
        },
    }
    headers = {"content-type": "application/json", "accept": "application/json, text/event-stream"}
    try:
        answer = guard.sender(
            "POST",
            httpx2.URL(url),
            address=None,
            headers=headers,
            content=json.dumps(payload).encode("utf-8"),
            trust_env=guard.trust_env,
        )
    except (httpx2.HTTPError, httpx2.InvalidURL) as exc:
        raise RefusedError(shown(f"could not reach MCP server {name!r}: {exc}")) from exc
    if answer.status_code != 401:
        print(
            f"MCP server {name} at {url} answered HTTP {answer.status_code} without asking for"
            " a sign-in."
        )
        return None
    print(f"MCP server {name} at {url} asks for a sign-in.")
    return answer


def stored_sign_in(name: str, srv: sandbox_config.MCPServerEntry) -> mcp_sign_in.SignIn | None:
    """Return the stored sign-in bound to this server's settings.

    Args:
        name: The server's name under `mcp.servers`.
        srv: The server's entry.

    Returns:
        The sign-in; None when none is stored, or the stored one was made under other settings.

    Raises:
        RefusedError: The secrets file or the entry cannot be read.
    """
    try:
        stored = mcp_sign_in.load(name)
    except (secret_store.SecretsError, OSError) as exc:
        raise RefusedError(str(exc)) from exc
    binding = oauth_mcp.fingerprint(srv.url, srv.oauth_client_id)
    return stored if stored is not None and stored.binding == binding else None


def _go_ahead() -> bool:
    """Return whether the operator answers `y` or `yes` before a new sign-in service is dialled."""
    answer = common.safe_input("Continue? [y/N] ")
    return (answer or "").lower() in ("y", "yes")


def _client_secret(client_id: str) -> str:
    """Ask for the secret of a client registered by hand, with hidden input.

    Args:
        client_id: The client, from `oauth_client_id`.

    Returns:
        The secret; "" signs in as a public client.

    Raises:
        RefusedError: Input ended or was cancelled.
    """
    try:
        return common.read_secret(f"Client secret for {client_id} (hidden): ").strip()
    except (EOFError, KeyboardInterrupt) as exc:
        raise RefusedError("no client secret entered; nothing was stored") from exc


def _code(url: str, state: str, server: oauth_discovery.AuthServer, flow: str) -> str:
    """Show the sign-in address and take the code back by the listener or by paste.

    Args:
        url: The checked authorization address.
        state: The state the callback must carry.
        server: The sign-in service, for its issuer and `iss` promise.
        flow: `auto`, `browser` or `paste`.

    Returns:
        The authorization code.

    Raises:
        RefusedError: The port is taken, or no code came back.
    """
    redirect = parse.urlsplit(oauth_discovery.REDIRECT_URI)
    listener = None
    if flow == "browser" or (flow == "auto" and connect_oauth.gui_browser_available()):
        try:
            listener = connect_oauth.CallbackServer(
                state,
                port=redirect.port or 0,
                path=redirect.path,
                issuer=server.issuer,
                iss_supported=server.iss_supported,
            )
        except OSError as exc:
            raise RefusedError(
                f"port {redirect.port} is taken ({exc}); sign in with --flow paste"
            ) from exc
    print(f"Open this URL to sign in at {shown(server.issuer)}:\n\n  {url}\n")
    code = None
    if listener is not None:
        code = connect_oauth.wait_for_redirect(listener, url)
    else:
        print(
            f"After you approve, the browser lands on a page at {redirect.netloc} that does not"
            " load; that is expected. Paste its address."
        )
    if code is None:
        code = connect_oauth.paste_callback(
            state,
            redirect_uri=oauth_discovery.REDIRECT_URI,
            issuer=server.issuer,
            iss_supported=server.iss_supported,
        )
    if code is None:
        raise RefusedError("no sign-in code came back; nothing was stored")
    return code


def shown(text: str) -> str:
    """Return a remote's text printable and bounded."""
    return oauth_protocol.printable(text, _SHOWN_CAP)
