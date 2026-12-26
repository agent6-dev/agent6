# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Dial an address a remote named during an MCP server's sign-in, or refuse it.

The rules are `fetch`'s: https, every address the name resolves to public, the request sent to
the address checked so no second lookup can move it, and no redirect followed. A server whose
configured `url` is on this machine may name this machine too, over plain http.

The server's own origin is dialled as the server is: its sign-in requests (the metadata under
the configured `url`'s origin) follow `mcp.servers.<name>.http_trust_env`. Every address a remote
names (the issuer's metadata, registration, token, refresh, revocation) is dialled directly at the
checked address, whatever the key says: a proxy resolves names itself, beyond the address check.
A network that reaches the sign-in service only through a proxy cannot sign in.
"""

from __future__ import annotations

import dataclasses
import ipaddress
import time
from collections.abc import Mapping
from typing import Any, Protocol
from urllib import parse

import httpx2

from agent6 import net_safety
from agent6.config import oauth_config, surface_config, validation
from agent6.providers import oauth_protocol, provider_types, transport

ACCEPT_JSON = {"accept": "application/json"}
DIRECT = "a sign-in dials the sign-in service directly and uses no proxy from the environment"
# The most characters of a refused address a refusal quotes, so its reason survives a cut line.
_QUOTED = 100


def _quoted(url: str) -> str:
    """Return a remote-named address quoted, cut to `_QUOTED` characters."""
    return f"{url[:_QUOTED]!r}{'...' if len(url) > _QUOTED else ''}"


class NoAnswerError(provider_types.ProviderError):
    """A remote-named address got no answer: its lookup, its connect or its wait failed."""


class Sender(Protocol):
    """Sends one sign-in request and returns the answer with its body read."""

    def __call__(
        self,
        method: str,
        url: httpx2.URL,
        *,
        address: str | None,
        headers: Mapping[str, str],
        content: bytes | None = None,
        timeout_s: float = oauth_protocol.TOKEN_TIMEOUT_S,
        trust_env: bool = False,
    ) -> httpx2.Response:
        """Return the answer to one request, sent to `address` when it is given."""
        ...


def send(
    method: str,
    url: httpx2.URL,
    *,
    address: str | None,
    headers: Mapping[str, str],
    content: bytes | None = None,
    timeout_s: float = oauth_protocol.TOKEN_TIMEOUT_S,
    trust_env: bool = False,
) -> httpx2.Response:
    """Send one request that follows no redirect, and read its answer whole: a `Sender`.

    The answer is read as sent: a compressed one would expand past the size cap before the cap
    saw it.

    Args:
        method: The HTTP method.
        url: The address as named.
        address: The checked address to dial, the URL's host kept in `Host` and TLS; None
            dials the URL's host by name.
        headers: The request headers.
        content: The request body.
        timeout_s: The bound on the whole answer.
        trust_env: Take the proxy, `.netrc` and certificate file from the environment: for the
            server's own origin under `http_trust_env = true` only.

    Returns:
        The response with its body read.

    Raises:
        ProviderError: The answer is compressed, or exceeded `CREDENTIAL_BODY_BYTES` or
            `timeout_s`.
    """
    sent = {**headers, "accept-encoding": "identity"}
    extensions: dict[str, Any] = {}
    target = url
    if address is not None:
        target = url.copy_with(host=address)
        sent["host"] = url.netloc.decode("ascii")
        extensions["sni_hostname"] = url.raw_host.decode("ascii")
    deadline = time.monotonic() + timeout_s
    cap = transport.CREDENTIAL_BODY_BYTES
    with (
        httpx2.Client(
            follow_redirects=False,
            trust_env=trust_env,
            timeout=transport.granular_timeout(timeout_s),
        ) as client,
        client.stream(method, target, headers=sent, content=content, extensions=extensions) as resp,
    ):
        encoding = resp.headers.get("content-encoding", "")
        if encoding.lower() not in ("", "identity"):
            shown = oauth_protocol.printable(encoding, 40)
            raise provider_types.ProviderError(
                f"{url} answered with content-encoding {shown!r}; only identity is read"
            )
        body = bytearray()
        for chunk in resp.iter_raw():
            body.extend(chunk)
            if len(body) > cap:
                raise provider_types.ProviderError(f"{url} answered more than {cap} bytes")
            if time.monotonic() > deadline:
                raise provider_types.ProviderError(f"{url} took more than {timeout_s:g}s")
        # The wire's framing headers do not describe a body rebuilt in memory.
        kept = [
            (k, v)
            for k, v in resp.headers.multi_items()
            if k.lower() not in ("content-encoding", "content-length")
        ]
        return httpx2.Response(resp.status_code, headers=kept, content=bytes(body))


@dataclasses.dataclass(frozen=True, slots=True)
class Guard:
    """The rules for every address a remote names during one server's sign-in.

    Attributes:
        loopback: The server's configured `url` is on this machine, so a remote may name this
            machine too, over plain http: a server under development.
        trust_env: The server's `http_trust_env`: its own origin's requests take the proxy,
            `.netrc` and certificate file from the environment.
        resolve: The resolver.
        sender: Sends each request.
    """

    loopback: bool = False
    trust_env: bool = False
    resolve: net_safety.Resolver = net_safety.lookup
    sender: Sender = send

    @classmethod
    def for_server(cls, url: str, *, trust_env: bool = False) -> Guard:
        """Return the guard for a server's configured `url`.

        Args:
            url: The server's configured `url`.
            trust_env: The server's `http_trust_env`.

        Returns:
            The guard, with the loopback exception when the `url`'s host is this machine.
        """
        host = parse.urlsplit(url).hostname or ""
        return cls(loopback=surface_config.is_loopback_host(host), trust_env=trust_env)

    def _excepted(self, parts: parse.SplitResult) -> bool:
        """Return whether the loopback exception covers the address's host."""
        return self.loopback and surface_config.is_loopback_host(parts.hostname or "")

    def refusal(self, url: str, *, field: str = "address") -> str:
        """Return why a remote-named address may not be dialled or opened, or "".

        Args:
            url: The address.
            field: Where the address came from, for the message.

        Returns:
            A character other than printable ASCII, which a terminal could act on when the
            address is shown; else `credential_url_refusal`'s answer: not https, no host,
            userinfo, a fragment or a bad port. The loopback exception allows plain http to
            this machine. Either quotes at most `_QUOTED` characters of the address, as
            `validation.shown_url` returns it.
        """
        shown = validation.shown_url(url)
        if any(not "!" <= ch <= "~" for ch in url):
            said = field if shown is None else f"{field} {_quoted(shown)}"
            return f"{said} holds a character other than printable ASCII"
        refusal = oauth_config.credential_url_refusal(url, field=field)
        if shown is None or not refusal:
            return refusal
        quoted = repr(shown)
        parts = parse.urlsplit(url)
        if parts.scheme == "http" and self._excepted(parts):
            https = parse.urlunsplit(parts._replace(scheme="https"))
            refusal = oauth_config.credential_url_refusal(https, field=field)
            quoted = repr(validation.shown_url(https))
        return refusal.replace(quoted, _quoted(shown), 1)

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] = ACCEPT_JSON,
        content: bytes | None = None,
        timeout_s: float = oauth_protocol.TOKEN_TIMEOUT_S,
    ) -> httpx2.Response:
        """Send one request to a remote-named address, at the address checked.

        The host resolves once, every address it resolves to must be public, and the request
        dials the first. Under the loopback exception, every address must be this machine's.

        Args:
            method: The HTTP method.
            url: The address.
            headers: The request headers.
            content: The request body.
            timeout_s: The bound on the whole answer.

        Returns:
            The response, a redirect included: none is followed.

        Raises:
            NoAnswerError: The host did not resolve, or the request got no answer in time.
            ProviderError: The address is refused, or the answer exceeded its bounds.
        """
        refusal = self.refusal(url)
        if refusal:
            raise provider_types.ProviderError(refusal)
        try:
            parsed = httpx2.URL(url)
        except httpx2.InvalidURL as exc:
            raise provider_types.ProviderError(f"address {url!r} cannot be sent: {exc}") from exc
        host = parsed.raw_host.decode("ascii")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if self._excepted(parse.urlsplit(url)):
            address = self._loopback_address(url, host, port)
        else:
            try:
                address = net_safety.resolve_public(host, port, self.resolve)[0]
            except net_safety.LookupFailedError as exc:
                raise NoAnswerError(f"could not reach {url}: {exc}") from exc
            except net_safety.AddressRefusedError as exc:
                raise provider_types.ProviderError(
                    f"refused {url}: {exc}; a sign-in service at a private address is not supported"
                ) from exc
        try:
            return self.sender(
                method,
                parsed,
                address=address,
                headers=headers,
                content=content,
                timeout_s=timeout_s,
            )
        except (httpx2.ConnectError, httpx2.TimeoutException) as exc:
            raise NoAnswerError(f"could not reach {url}: {exc}") from exc

    def _loopback_address(self, url: str, host: str, port: int) -> str:
        """Return the first address this machine's host resolves to, once every one is loopback.

        Args:
            url: The address, for the message.
            host: The address's host.
            port: The address's port.

        Returns:
            The first address.

        Raises:
            NoAnswerError: The host does not resolve.
            ProviderError: The host resolves off this machine.
        """
        try:
            answers = self.resolve(host, port)
        except (OSError, UnicodeError) as exc:
            raise NoAnswerError(f"could not reach {url}: {exc}") from exc
        for answer in answers:
            if not ipaddress.ip_address(answer).is_loopback:
                raise provider_types.ProviderError(
                    f"refused {url}: {host} resolves to {answer}, which is not this machine"
                )
        if not answers:
            raise NoAnswerError(f"could not reach {url}: {host} resolves to nothing")
        return answers[0]

    def post_form(
        self,
        url: str,
        data: dict[str, str],
        timeout_s: float,
        headers: Mapping[str, str] | None = None,
    ) -> httpx2.Response:
        """Post a form to a remote-named token endpoint: an `oauth_protocol.Poster`.

        Args:
            url: The endpoint.
            data: The fields.
            timeout_s: The bound on the whole answer.
            headers: More headers, such as the client's Basic authentication.

        Returns:
            The response.
        """
        sent = {
            **(headers or {}),
            "content-type": "application/x-www-form-urlencoded",
            **ACCEPT_JSON,
        }
        content = parse.urlencode(data).encode("ascii")
        return self.request("POST", url, headers=sent, content=content, timeout_s=timeout_s)
