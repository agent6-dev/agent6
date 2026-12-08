# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Talk to an MCP server the operator is running, over HTTP.

The stdio transport has agent6 spawn the server and own its environment, lifetime and
confinement. A server that wants a browser, a device or a network of its own is run by the
operator however they like, and agent6 only connects.

One POST per JSON-RPC message, with the defences the `fetch` tool carries (no compression, a
streamed cap, a total deadline). A request's answer is one JSON body or an SSE stream, read as
it arrives: the server's own requests and notifications may come before the response.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import re
import time
from collections.abc import Callable, Generator, Iterable, Iterator
from typing import Any

import httpx2

from agent6 import json_input
from agent6.mcp import headers as mcp_headers
from agent6.mcp import protocol
from agent6.tools import http_body

# The stdio reader's bound, applied while the body arrives: `response.content` materializes
# first, so a 400 MiB body reaches 849 MiB of RSS before any check and a 1 MiB gzip bomb 2 GiB.
MAX_BODY_BYTES = 8 << 20

# How much of a non-2xx body rides into the error message.
_MAX_ERROR_DETAIL_CHARS = 2048


def _clean_session_id(value: str) -> str:
    """Return a server-assigned session id the transport can echo in a header, or "".

    The value crosses the wire, so it is untrusted like the token in `providers.wire`.
    A non-ASCII byte makes the HTTP layer raise on the next send with the value in its message
    (which reaches stderr, the launch log and the model's context).
    A control character rides into the outgoing header.

    Args:
        value: The response's `mcp-session-id` header, "" when absent.

    Returns:
        The value when it is visible ASCII (0x21-0x7E), as the spec requires of a session id;
        anything else is dropped, never quoted, and the caller treats the response as stateless.
    """
    if value and all("\x21" <= ch <= "\x7e" for ch in value):
        return value
    return ""


class MCPHttpError(Exception):
    """The server could not be reached, or answered with something unusable."""

    def __init__(
        self, message: str, *, status: int | None = None, rpc_error: dict[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.rpc_error = rpc_error


def _response_error(body: bytes, request_id: object) -> dict[str, Any] | None:
    """Return a 4xx body's JSON-RPC error only when it answers this request."""
    try:
        reply = json_input.loads(body)
    except json.JSONDecodeError:
        return None
    if (
        not isinstance(reply, dict)
        or reply.get("jsonrpc") != "2.0"
        or request_id is None
        or type(reply.get("id")) is not type(request_id)
        or reply["id"] != request_id
        or "result" in reply
        or "method" in reply
    ):
        return None
    error = reply.get("error")
    if (
        isinstance(error, dict)
        and type(error.get("code")) is int
        and isinstance(error.get("message"), str)
    ):
        return error
    return None


class MCPSessionExpiredError(MCPHttpError):
    """A stateful server answered a request carrying this transport's session id with 404.

    That is the spec's signal that it expired the session; the manager re-initializes.
    """


@dataclasses.dataclass(slots=True)
class HttpTransport:
    """A connection to one operator-run MCP server.

    Not frozen: `session_id` is live connection state; the rest is
    config.

    Attributes:
        name: The server's name in config.
        url: The server's endpoint.
        token_env: The env var holding the bearer token; its value is read here and never
            logged, written to a transcript or quoted in an error.
        http_trust_env: Whether httpx honours the ambient HTTP(S)_PROXY; off by default so the
            bearer token never routes to a proxy.
        session_id: The streamable-HTTP session id the server assigns on `initialize`, echoed
            on every later request and cleared on the 404 that means it expired; "" for a
            stateless server.
    """

    name: str
    url: str
    token_env: str = ""
    http_trust_env: bool = False
    session_id: str = ""

    def _auth(self) -> str:
        """Return the bearer header value, or "" when no token is configured.

        Returns:
            `Bearer <token>`; "" when no token is configured.

        Raises:
            MCPHttpError: The token cannot be a header value; a stray CR would make the HTTP
                layer raise with the value in its message, which reaches the model's context.
        """
        token = os.environ.get(self.token_env, "") if self.token_env else ""
        if not token:
            return ""
        if any(ch in token for ch in "\r\n\x00") or not token.isprintable():
            raise MCPHttpError(
                f"the token in ${self.token_env} is not a usable header value"
                " (it contains a newline or a control character)"
            )
        return f"Bearer {token}"

    def _headers(
        self, version: str, payload: dict[str, Any], marks: tuple[mcp_headers.Param, ...]
    ) -> dict[str, str]:
        headers = {
            "content-type": "application/json",
            # Streamable HTTP: a server may answer with either.
            "accept": "application/json, text/event-stream",
            # Compression is declined here and refused by read_capped if sent anyway.
            "accept-encoding": "identity",
        }
        if auth := self._auth():
            headers["authorization"] = auth
        if self.session_id and not protocol.stateless(version):
            headers["mcp-session-id"] = self.session_id
        if version:
            headers["mcp-protocol-version"] = version
        if protocol.stateless(version):
            headers.update(mcp_headers.for_request(payload, marks))
        return headers

    def send(
        self,
        payload: dict[str, Any],
        *,
        timeout_s: float,
        protocol_version: str = "",
        marks: tuple[mcp_headers.Param, ...] = (),
        on_message: Callable[[dict[str, Any], float], None] | None = None,
    ) -> dict[str, Any] | None:
        """POST one JSON-RPC message and return the response the server answers it with.

        A server may send its own requests and notifications before the response; each goes to
        `on_message` as it arrives, so a request the server waits on can be answered while its
        stream is still open. Answering shares `timeout_s` with the request. Reading stops at
        the response.

        `trust_env` is off by default: an ambient `HTTP_PROXY` would otherwise capture this
        connection, loopback included, sending the bearer token to the proxy.
        `[mcp.servers.<name>].http_trust_env` opts a server in.

        Args:
            payload: The JSON-RPC message.
            timeout_s: The total deadline for the request and its body.
            protocol_version: The revision for this request, empty on initialize.
            marks: Validated header annotations for this tool.
            on_message: Takes each request or notification the server sends first, with the
                seconds left of `timeout_s`; None drops them.

        Returns:
            The first message that is neither a request nor a notification, or None when the
            body carries none (an acknowledged notification).

        Raises:
            MCPSessionExpiredError: The server answered the session id with 404.
            MCPHttpError: The server is unreachable, answered outside 2xx or after `timeout_s`,
                or sent a body that is compressed, too large, too slow or not JSON-RPC.
        """
        deadline = time.monotonic() + timeout_s
        late = MCPHttpError(f"server {self.name!r} did not answer within {timeout_s:g}s")
        with contextlib.closing(
            self._messages(payload, protocol_version, marks, deadline=deadline, timeout_s=timeout_s)
        ) as messages:
            for message in messages:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise late
                if "method" not in message:
                    return message
                if on_message is not None:
                    on_message(message, left)
        if time.monotonic() > deadline:
            raise late
        return None

    def _messages(
        self,
        payload: dict[str, Any],
        version: str,
        marks: tuple[mcp_headers.Param, ...],
        *,
        deadline: float,
        timeout_s: float,
    ) -> Generator[dict[str, Any]]:
        """POST one message and yield each message of the answer as it arrives.

        Args:
            payload: The JSON-RPC message.
            version: The revision for this request.
            marks: The tool's header annotations.
            deadline: The `time.monotonic()` reading the headers and the body must arrive by.
            timeout_s: The seconds from the request to `deadline`, for httpx and the errors.

        Yields:
            Each JSON-RPC message, in order.

        Raises:
            MCPSessionExpiredError: The server answered the session id with 404.
            MCPHttpError: The server is unreachable, answered outside 2xx, or sent a body that
                is compressed, too large, too slow or not JSON-RPC.
        """
        try:
            with (
                httpx2.Client(
                    timeout=timeout_s, follow_redirects=False, trust_env=self.http_trust_env
                ) as client,
                client.stream(
                    "POST",
                    self.url,
                    headers=self._headers(version, payload, marks),
                    content=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
                ) as response,
            ):
                if (
                    response.status_code == 404
                    and self.session_id
                    and not protocol.stateless(version)
                ):
                    # Dropped so the transport stops echoing a dead id.
                    self.session_id = ""
                    raise MCPSessionExpiredError(
                        f"server {self.name!r} expired its session (HTTP 404)"
                    )
                chunks = http_body.iter_capped(
                    response,
                    cap=MAX_BODY_BYTES,
                    deadline=deadline,
                    timeout_s=timeout_s,
                )
                if not 200 <= response.status_code < 300:
                    # A 3xx is no JSON-RPC answer either; the body's own words are kept, bounded.
                    body = http_body.gather(chunks)
                    error = (
                        _response_error(body, payload.get("id"))
                        if 400 <= response.status_code < 500
                        else None
                    )
                    detail = (
                        error["message"]
                        if error
                        else body.decode("utf-8", errors="replace").strip()
                    )
                    if len(detail) > _MAX_ERROR_DETAIL_CHARS:
                        detail = detail[:_MAX_ERROR_DETAIL_CHARS] + " …[agent6: truncated]"
                    suffix = f": {detail}" if detail else ""
                    raise MCPHttpError(
                        f"server {self.name!r} returned HTTP {response.status_code}{suffix}",
                        status=response.status_code,
                        rpc_error=error,
                    )
                # The stateless revision sends no initialize, so its session_id stays "".
                if payload.get("method") == "initialize":
                    self.session_id = _clean_session_id(response.headers.get("mcp-session-id", ""))
                content_type = response.headers.get("content-type", "").lower()
                if content_type.startswith("text/event-stream"):
                    for data in _sse_data(chunks):
                        yield from _parse(data, name=self.name)
                    return
                body = http_body.gather(chunks)
                if body.strip():  # an accepted notification has no body
                    yield from _parse(body, name=self.name)
        except (mcp_headers.HeaderError, http_body.BodyRefusedError) as exc:
            raise MCPHttpError(f"server {self.name!r}: {exc}") from exc
        except MCPHttpError:
            raise
        except httpx2.ReadTimeout:
            # The server took the connection and then went silent: it was reached.
            message = f"server {self.name!r} did not answer within {timeout_s:g}s"
            raise MCPHttpError(message) from None
        except Exception as exc:
            # Broad: httpx2.InvalidURL is no HTTPError. The type only: the text can quote a header.
            raise MCPHttpError(f"server {self.name!r} unreachable ({type(exc).__name__})") from None


def _parse(raw: bytes, *, name: str) -> list[dict[str, Any]]:
    """Return the JSON-RPC messages in one JSON body or one SSE event's data.

    Args:
        raw: The bytes.
        name: The server's name, for the error message.

    Returns:
        The one message, or the messages of a 2025-03-26 batch, checked only to be JSON objects.

    Raises:
        MCPHttpError: The bytes are neither a JSON object nor a non-empty array of them.
    """
    text = raw.decode("utf-8", errors="replace").lstrip("\ufeff")
    try:
        message = json_input.loads(text)
    except json.JSONDecodeError as exc:
        raise MCPHttpError(f"server {name!r} sent invalid JSON: {exc}") from exc
    messages = message if isinstance(message, list) else [message]
    if not messages or not all(isinstance(m, dict) for m in messages):
        raise MCPHttpError(f"server {name!r} sent a non-object response")
    return messages


_LINE_END = re.compile(rb"\r\n|\r|\n")
_BOM = b"\xef\xbb\xbf"


def _sse_data(chunks: Iterable[bytes]) -> Iterator[bytes]:
    """Yield the `data` of each SSE event that carries some, as the event completes.

    An event may hold `id:`, `event:`, `retry:` and comment lines, carry `data` across several
    lines joined with newlines, and end lines with CR, LF or CRLF; a CRLF may straddle two
    chunks. Bytes are split, never text: `str.splitlines()` also splits on U+2028, U+2029 and
    U+0085, which are legal inside a JSON string. An event with empty data (a stream's priming
    event) yields nothing, and one the stream cuts off before its blank line is dropped, as SSE
    says.

    Args:
        chunks: The stream's raw chunks.

    Yields:
        Each event's data, without the `data:` field names.
    """
    # One buffer each, not a list of pieces: a line or an event in tiny chunks costs its size.
    line = bytearray()
    data: bytearray | None = None
    after_cr = False
    # The stream's first bytes, held until a byte order mark split across chunks is ruled out.
    start: bytes | None = b""
    for chunk in chunks:
        piece = chunk
        if start is not None:
            start += chunk
            if len(start) < len(_BOM) and _BOM.startswith(start):
                continue
            piece, start = start.removeprefix(_BOM), None
        if not piece:
            continue
        if after_cr:  # the LF of a CRLF whose CR ended the last chunk
            piece = piece.removeprefix(b"\n")
        after_cr = piece.endswith(b"\r")
        head, *ends = _LINE_END.split(piece)
        line += head
        for rest in ends:
            text, line = bytes(line), bytearray(rest)
            if text:
                field, _, value = text.partition(b":")
                if field != b"data":
                    continue
                value = value.removeprefix(b" ")
                if data is None:
                    data = bytearray(value)
                else:
                    data += b"\n" + value
            elif data is not None:
                event, data = bytes(data), None
                if event.strip():
                    yield event
