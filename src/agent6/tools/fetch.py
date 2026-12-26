# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Read one URL, for a worker whose commands have no network.

Under the default `network` a jailed command has no network, so the worker cannot read a
linked spec or an API's docs. The fetch runs in the agent process, which has egress, and hands
the bytes back as a tool result.

One URL, GET only, no redirects followed, no header or body the model chose, and no credential
sent. Every refusal is a default-deny (a scheme that is not https, an address that is not
public, a body that is not text), not a list of bad things. It is still an egress channel a
model drives: a GET can encode data in its path, so a host passes `host_gate` first.
"""

from __future__ import annotations

import dataclasses
import ipaddress
import time
from typing import TYPE_CHECKING, Any

import httpx2

from agent6 import net_safety
from agent6.sessions import ipc_approvals
from agent6.tools import host_gate, http_body, results, schema, tool_errors

if TYPE_CHECKING:
    from agent6.tools import dispatch

# Beyond the cap the read is refused, never silently truncated.
MAX_BYTES = 1 << 20
TIMEOUT_S = 20.0
_MAX_PORT = 65535
# A binary blob is refused by what it is, not by extension.
_TEXTUAL = ("text/", "application/json", "application/xml", "application/xhtml+xml")


class FetchRefusedError(Exception):
    """The URL was not fetched, and why."""


@dataclasses.dataclass(frozen=True, slots=True)
class Fetched:
    """One URL's response.

    Attributes:
        url: The URL as vetted.
        status: The HTTP status.
        content_type: The response's content type.
        body: The decoded text.
        location: A 30x's target, handed back for the model to decide on rather than followed.
    """

    url: str
    status: int
    content_type: str
    body: str
    location: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class Checked:
    """A vetted URL that has not touched the network: the gate's input.

    Attributes:
        url: The parsed URL, the one the request is built from.
    """

    url: httpx2.URL

    @property
    def host(self) -> str:
        """The host in the ASCII form the request sends: the name every check is proved against."""
        return self.url.raw_host.decode("ascii")

    def prompt(self) -> str:
        """Return the approval line: the parsed host, a port other than 443, the path and query.

        The host shown is the one the connection is proved against and the one
        `sandbox.hosts` would name. A GET carries data out in its query string, so clipping
        the path or dropping the query is consent to an exfiltration the operator never saw.

        Returns:
            `<host>[:<port>] <path>[?<query>]`, as the request sends them.
        """
        port = "" if self.url.port is None else f":{self.url.port}"
        return f"{self.host}{port} {self.url.raw_path.decode('ascii')}"


def check_url(url: str) -> Checked:
    """Vet a URL without touching the network.

    Everything the string alone can prove: https, no credentials, a real host, and a literal
    address that is public. A name is not resolved here: the DNS query for
    `<data>.attacker.example` delivers its label to that name's authoritative server, so
    resolving ahead of the operator's gate is itself an egress channel. `fetch` resolves behind
    the gate.

    Args:
        url: The URL the model asked for.

    Returns:
        The URL and its host.

    Raises:
        FetchRefusedError: The URL is malformed, not https, carries credentials, has no host,
            or names a literal address that is not public.
    """
    try:
        parsed = httpx2.URL(url)
    except httpx2.InvalidURL as exc:
        # A malformed literal ("https://[::1") reads like every other refusal.
        raise FetchRefusedError(f"the URL cannot be read: {exc}") from exc
    # httpx accepts a port number past 65535, which names no port.
    if parsed.port is not None and parsed.port > _MAX_PORT:
        raise FetchRefusedError(f"the URL cannot be read: port {parsed.port} is out of range")
    if parsed.scheme != "https":
        raise FetchRefusedError(f"only https is fetched, not {parsed.scheme or 'a bare path'!r}")
    if parsed.userinfo:
        # httpx turns userinfo into an Authorization header: a credential the model chose.
        raise FetchRefusedError("a URL with credentials in it is not fetched")
    checked = Checked(url=parsed)
    if not checked.host:
        raise FetchRefusedError("no host in the URL")
    try:
        literal = ipaddress.ip_address(checked.host)
    except ValueError:
        return checked  # a name: resolved behind the gate
    if not net_safety.is_public(literal):
        raise FetchRefusedError(f"{checked.host} is not a public address")
    return checked


def fetch_url(checked: Checked) -> Fetched:
    """GET a vetted URL, refusing anything that is not a bounded text response.

    The host resolves here, behind every gate, to public addresses only, which keeps a fetch
    away from the cloud metadata endpoint (169.254.169.254), a loopback admin port and the
    operator's LAN. The connection dials exactly the address chosen, with the checked name in
    SNI and Host, so the certificate is proved against that name and no second DNS answer can
    move it. The checked name is the URL's host in the ASCII form httpx sends: given
    `ßeta.example.com`, CPython's `getaddrinfo` encodes IDNA2003 and resolves
    `sseta.example.com`, while httpx encodes IDNA2008 and sends `xn--eta-4ka.example.com`.

    Redirects are returned, not followed: a 30x hands its Location back for the model, which
    re-runs every check. Following them is how one allowed host becomes a proxy to every other.

    Args:
        checked: The vetted URL.

    Returns:
        The response's status, content type, decoded body and any redirect target.

    Raises:
        FetchRefusedError: The host does not resolve or resolves to a non-public address, the
            response is not text, the body is compressed, too large or too slow, or the request
            fails.
    """
    port = 443 if checked.url.port is None else checked.url.port
    try:
        address = net_safety.resolve_public(checked.host, port)[0]
    except net_safety.AddressRefusedError as exc:
        raise FetchRefusedError(str(exc)) from exc
    dialled = checked.url.copy_with(host=address)
    try:
        with (
            httpx2.Client(follow_redirects=False, timeout=TIMEOUT_S, verify=True) as client,
            client.stream(
                "GET",
                dialled,
                # Compression is declined here and refused by read_capped if sent anyway.
                headers={"Host": checked.host, "Accept-Encoding": "identity"},
                extensions={"sni_hostname": checked.host},
            ) as response,
        ):
            content_type = response.headers.get("content-type", "")
            if not content_type.startswith(_TEXTUAL):
                raise FetchRefusedError(f"not a text response: content-type {content_type!r}")
            deadline = time.monotonic() + TIMEOUT_S
            body = http_body.read_capped(
                response, cap=MAX_BYTES, deadline=deadline, timeout_s=TIMEOUT_S
            )
            return Fetched(
                url=str(checked.url),
                status=response.status_code,
                content_type=content_type,
                body=body.decode(response.encoding or "utf-8", errors="replace"),
                location=response.headers.get("location", ""),
            )
    except http_body.BodyRefusedError as exc:
        raise FetchRefusedError(str(exc)) from exc
    except httpx2.HTTPError as exc:
        raise FetchRefusedError(f"could not fetch {checked.url}: {exc}") from exc


# A fetch's ask offers this URL once, beside the answers for its host and every unlisted host.
ANSWERS = ipc_approvals.HOST_ANSWERS


def fetch(ctx: dispatch.ToolContext, raw: dict[str, Any]) -> results.FetchResult:
    """Fetch one URL from a host the host gate passes.

    Args:
        ctx: The run's config, the session's answers and the operator approval gate.
        raw: The tool call's arguments.

    Returns:
        The response.

    Raises:
        ToolError: The URL or the response was refused.
        ToolDeniedError: The host gate refused the host, or the operator did not approve.
        ApprovalStoppedError: A stop ended the ask.
    """
    args = schema.FetchInput.model_validate(raw)
    try:
        checked = check_url(args.url)
    except FetchRefusedError as exc:
        raise tool_errors.ToolError(str(exc)) from exc
    # Nothing has resolved yet: the DNS query itself carries the name out.
    verdict = host_gate.check(
        checked.host,
        f"Allow fetch: {checked.prompt()}",
        sandbox=ctx.config.sandbox,
        session_dir=ctx.session_dir,
        prompts=ctx.prompts,
        answers=ANSWERS,
        call_id=ctx.call_id,
    )
    if verdict.stopped:
        raise tool_errors.ApprovalStoppedError("fetch")
    if verdict.refusal:
        raise tool_errors.ToolDeniedError(f"fetch refused for {checked.host}: {verdict.refusal}")
    if not verdict.allowed:
        raise tool_errors.ToolDeniedError(
            f"fetch not approved for {checked.host} (add it to sandbox.hosts to allow it)"
        )
    ctx.check_approval_stop("fetch")
    try:
        got = fetch_url(checked)
    except FetchRefusedError as exc:
        raise tool_errors.ToolError(str(exc)) from exc
    return results.FetchResult(
        url=got.url,
        status=got.status,
        content_type=got.content_type,
        body=got.body,
        location=got.location,
    )
