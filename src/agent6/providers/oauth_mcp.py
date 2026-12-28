# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The sign-in a `url` MCP server's requests carry, refreshed at its stored token endpoint.

The operator's sign-in is stored in `secrets.toml` (`config.mcp_sign_in`). A run sends its access
token and refreshes it close to its expiry or after a 401, at the `token_endpoint` the sign-in
stored. A refresh dials that remote-named address through `oauth_guard`, so the server's
`http_trust_env` plays no part in it. A rotating refresh token is single-use: the refresh, and
the save of its answer, run under the lock beside `secrets.toml`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import threading
import time
from collections.abc import Callable

from agent6 import paths, portable
from agent6.config import mcp_sign_in, secret_store
from agent6.mcp import credential
from agent6.providers import oauth, oauth_guard, oauth_protocol, provider_types

# The provider OAuth default (`refresh_skew_s`), capped at half the lifetime as there.
_REFRESH_SKEW_S = 60.0
# RFC 6749, section 3.3: scope-token = 1*( %x21 / %x23-5B / %x5D-7E ).
_SCOPE_TOKEN = re.compile(r"[\x21\x23-\x5b\x5d-\x7e]+")
# The most characters `scope` or `scope_wanted` stores; a scope that would pass it is dropped.
_SCOPE_CAP = 1024
# The most characters of a sign-in service's text a problem shows.
_REASON_CAP = 300


def fingerprint(url: str, oauth_client_id: str) -> str:
    """Return the fingerprint a stored MCP sign-in is bound to.

    Args:
        url: The server's configured `url`.
        oauth_client_id: The server's configured `oauth_client_id`; "" when agent6 registers.

    Returns:
        A hex digest.
    """
    canonical = json.dumps([url, oauth_client_id], separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def scope_union(*texts: str) -> str:
    """Return the scopes in these space-separated texts, each once, in first-seen order.

    Args:
        *texts: Scope texts, a remote's included.

    Returns:
        The RFC 6749 scope tokens among them, joined by spaces, at most `_SCOPE_CAP`
        characters; any other word, and a scope that would pass the cap, is dropped.
    """
    kept: list[str] = []
    seen: set[str] = set()
    size = -1
    for text in texts:
        for word in text.split():
            if word in seen or not _SCOPE_TOKEN.fullmatch(word):
                continue
            if size + 1 + len(word) > _SCOPE_CAP:
                continue
            kept.append(word)
            seen.add(word)
            size += 1 + len(word)
    return " ".join(kept)


class _UnusableError(Exception):
    """The sign-in gives no token; the message is the problem text."""


class OAuthCredential:
    """A `url` MCP server's stored sign-in: a `credential.Credential`.

    Thread-safe: one lock serializes this object's reads and refreshes, and the lock beside
    `secrets.toml` serializes a refresh with other processes. A stored sign-in bound to
    another `url` or `oauth_client_id` is no sign-in for this server.
    """

    __slots__ = (
        "_binding",
        "_guard",
        "_held",
        "_lock",
        "_name",
        "_now",
        "_private_headers",
        "_read",
        "_user",
    )

    def __init__(
        self,
        name: str,
        url: str,
        oauth_client_id: str,
        *,
        private_headers: bool = False,
        user: paths.RealUser | None = None,
        now: Callable[[], float] = time.time,
    ) -> None:
        """Bind the credential to a server's settings; nothing is read yet.

        Args:
            name: The server's name under `mcp.servers`.
            url: The server's configured `url`.
            oauth_client_id: The server's configured `oauth_client_id`.
            private_headers: Each request carries private headers too, which a 401 can refuse.
            user: The operator; None resolves the effective one.
            now: The clock, as Unix time.
        """
        self._name = name
        self._binding = fingerprint(url, oauth_client_id)
        self._guard = oauth_guard.Guard.for_server(url)
        self._private_headers = private_headers
        self._user = user or paths.effective_user()
        self._now = now
        self._lock = threading.Lock()
        self._held: mcp_sign_in.SignIn | None = None
        self._read = False

    def bearer(self) -> credential.Bearer:
        """Return the stored token, refreshed first when it is close to its expiry.

        Returns:
            The token; no token when no sign-in is stored for this server; a problem when a
            needed refresh fails or the stored sign-in does not parse.
        """
        with self._lock:
            try:
                if not self._read:
                    self._held, self._read = self._stored(), True
                held = self._held
                if held is None:
                    return credential.Bearer()
                if not self._stale(held):
                    return credential.Bearer(held.access_token)
                return self._renew(held.access_token, after_401=False)
            except _UnusableError as exc:
                return credential.Bearer(problem=str(exc))

    def rejected(self, token: str) -> credential.Bearer:
        """Return another stored token, or refresh once, after a 401 to a request with `token`.

        Args:
            token: The token the refused request carried; "" when it carried none.

        Returns:
            A newer stored token, or the refreshed one; else the problem.
        """
        with self._lock:
            try:
                return self._renew(token, after_401=True)
            except _UnusableError as exc:
                return credential.Bearer(problem=str(exc))

    def wants_scope(self, scopes: str) -> str:
        """Store the scopes a 403 `insufficient_scope` named with the granted and earlier ones.

        A sign-in that is missing or cannot be read or written stays as it is.

        Args:
            scopes: The scopes the server named, space-separated.

        Returns:
            The command that signs in anew, stored scopes or not.
        """
        command = credential.sign_in_command(self._name)
        with self._lock:
            path = paths.secrets_path(self._user)
            if not path.exists():
                return command  # before the lock, whose parent walk would create the config dir
            try:
                with portable.locked_file(path) as held:
                    stored = self._stored() if held else None
                    if stored is None:
                        return command
                    wanted = scope_union(stored.scope, stored.scope_wanted, scopes)
                    if wanted == stored.scope_wanted:
                        return command
                    renewed = dataclasses.replace(stored, scope_wanted=wanted)
                    mcp_sign_in.save(self._name, renewed, user=self._user)
                    self._held, self._read = renewed, True
            except (_UnusableError, secret_store.SecretsError, OSError):
                return command
        return command

    def secrets(self) -> tuple[str, ...]:
        """Return the held access token, refresh token and client secret that are not empty."""
        held = self._held  # one reference read, so a redaction never waits on a refresh
        if held is None:
            return ()
        return tuple(v for v in (held.access_token, held.refresh_token, held.client_secret) if v)

    def _stored(self) -> mcp_sign_in.SignIn | None:
        """Return the stored sign-in bound to this server's settings.

        Returns:
            The sign-in; None when none is stored or it is bound to other settings.

        Raises:
            _UnusableError: The file or the entry cannot be read; the text names the table and
                the field, never a value.
        """
        try:
            stored = mcp_sign_in.load(self._name, user=self._user)
        except (secret_store.SecretsError, OSError) as exc:
            raise _UnusableError(str(exc)) from None
        if stored is None or stored.binding != self._binding:
            return None
        return stored

    def _stale(self, sign_in: mcp_sign_in.SignIn) -> bool:
        return oauth.needs_refresh(
            issued_at=sign_in.issued_at,
            expires_at=sign_in.expires_at,
            skew_s=_REFRESH_SKEW_S,
            now=self._now(),
        )

    def _renew(self, sent: str, *, after_401: bool) -> credential.Bearer:
        """Adopt a newer stored token, else refresh once and save, under the secrets lock.

        Args:
            sent: The token this process last sent or holds; "" for none.
            after_401: The server refused `sent`, so no stored sign-in is a problem.

        Returns:
            The token to send next; no token when no sign-in is stored and no 401 came.

        Raises:
            _UnusableError: The lock, the file, the refresh or the save failed.
        """
        path = paths.secrets_path(self._user)
        if path.exists():  # before the lock, whose parent walk would create the config dir
            with portable.locked_file(path) as held:
                if not held:
                    raise _UnusableError(
                        self._cannot_refresh(f"could not take the lock beside {path}")
                    )
                stored = self._held = self._stored()
                self._read = True
                if stored is not None:
                    return self._fresh_token(stored, sent)
        self._held, self._read = None, True
        if not after_401:
            return credential.Bearer()
        if self._private_headers:
            raise _UnusableError(credential.headers_or_sign_in(self._name))
        raise _UnusableError(credential.needs_sign_in(self._name))

    def _fresh_token(self, stored: mcp_sign_in.SignIn, sent: str) -> credential.Bearer:
        """Return the stored token when it is newer and fresh, else refresh and save.

        Args:
            stored: The sign-in read under the lock.
            sent: The token this process last sent or holds; "" for none.

        Returns:
            The token to send next.

        Raises:
            _UnusableError: There is no refresh token, or the refresh or the save failed.
        """
        if stored.access_token != sent and not self._stale(stored):
            return credential.Bearer(stored.access_token)
        if not stored.refresh_token:
            raise _UnusableError(credential.needs_sign_in(self._name))
        renewed = self._refresh(stored)
        try:
            mcp_sign_in.save(self._name, renewed, user=self._user)
        except (secret_store.SecretsError, OSError) as exc:
            raise _UnusableError(self._cannot_refresh(str(exc))) from None
        self._held = renewed
        return credential.Bearer(renewed.access_token)

    def _refresh(self, stored: mcp_sign_in.SignIn) -> mcp_sign_in.SignIn:
        """Trade the stored refresh token for a new grant at the stored token endpoint.

        Args:
            stored: The sign-in read under the lock.

        Returns:
            The sign-in with the new tokens, expiry and granted scopes.

        Raises:
            _UnusableError: The service refused the refresh with an OAuth error (HTTP 400 or
                401, RFC 6749 section 5.2), or the refresh failed otherwise.
        """
        hidden = (stored.access_token, stored.refresh_token, stored.client_secret)
        try:
            fresh = oauth_protocol.refresh_grant(
                stored.token_endpoint,
                stored.client_id,
                stored.refresh_token,
                provider=f"mcp.{self._name}",
                label=stored.issuer,
                extra={"resource": stored.resource},
                client_auth=oauth_protocol.ClientAuth(stored.client_auth, stored.client_secret),
                post=self._guard.post_form,
            )
        except provider_types.ProviderError as exc:
            if exc.status_code in (400, 401):
                raise _UnusableError(credential.needs_sign_in(self._name)) from None
            raise _UnusableError(self._cannot_refresh(str(exc), hidden)) from None
        now = self._now()
        return dataclasses.replace(
            stored,
            access_token=fresh.access_token,
            refresh_token=fresh.refresh_token or stored.refresh_token,
            issued_at=now,
            expires_at=None if fresh.expires_in is None else now + fresh.expires_in,
            scope=scope_union(fresh.scope) or stored.scope,
        )

    def _cannot_refresh(self, reason: str, hidden: tuple[str, ...] = ()) -> str:
        # Filtered before the scrub, so a control character cannot split a secret past it.
        shown = oauth_protocol.scrub(oauth_protocol.printable(reason, len(reason)), hidden)
        return f"server {self._name!r} could not refresh the sign-in: {shown[:_REASON_CAP]}"
