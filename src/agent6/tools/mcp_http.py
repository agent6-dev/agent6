# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Talk to a configured or editor-supplied MCP server over HTTP.

The stdio transport has agent6 spawn the server and own its environment, lifetime and
confinement. A server that wants a browser, a device or a network of its own is run by the
operator however they like, and agent6 only connects.

One POST per JSON-RPC message, with the defences the `fetch` tool carries (no compression, a
streamed cap, a total deadline). A request's answer is one JSON body or an SSE stream, read as
it arrives: the server's own requests and notifications may come before the response.

Only configured servers can use `token_env` or the operator's sign-in. After a 401 the sign-in
gives a newer token once. An editor endpoint gets only the editor's credentials.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import re
import time
from collections.abc import Callable, Generator, Iterable, Iterator
from typing import Any, TypeIs

import httpx2

from agent6 import json_input, json_shape
from agent6.config import sandbox_config
from agent6.mcp import challenge as challenge_header
from agent6.mcp import credential as mcp_credential
from agent6.mcp import headers as mcp_headers
from agent6.mcp import protocol, redaction
from agent6.tools import http_body

# The stdio reader's bound, applied while the body arrives: `response.content` materializes
# first, so a 400 MiB body reaches 849 MiB of RSS before any check and a 1 MiB gzip bomb 2 GiB.
MAX_BODY_BYTES = 8 << 20

# How much of a non-2xx body rides into the error message.
_MAX_ERROR_DETAIL_CHARS = 2048
# How much of a 403's scopes the error shows.
_MAX_SCOPES_SHOWN = 300
_TRUNCATED = " …[agent6: truncated]"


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
        self, message: str, *, status: int | None = None, rpc_error: dict[str, object] | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.rpc_error = rpc_error


def _header_value(token: str, where: str) -> str:
    """Return the token after the check every header value passes.

    Args:
        token: The token; "" for none.
        where: Where it came from, for the error.

    Returns:
        The token.

    Raises:
        MCPHttpError: The token cannot be a header value; a stray CR would make the HTTP
            layer raise with the value in its message, which reaches the model's context.
    """
    if not mcp_headers.printable(token):
        raise MCPHttpError(
            f"{where} is not a usable header value (it contains a newline or a control character)"
        )
    return token


def _response_error(body: bytes, request_id: object) -> dict[str, object] | None:
    """Return a 4xx body's JSON-RPC error only when it answers this request."""
    try:
        reply: object = json_input.loads(body, preserve_number_text=True)
    except json.JSONDecodeError:
        return None
    if (
        not json_shape.is_object(reply)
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
        json_shape.is_object(error)
        and type(error.get("code")) is int
        and isinstance(error.get("message"), str)
    ):
        return error
    return None


class MCPSessionExpiredError(MCPHttpError):
    """A stateful server answered a request carrying this transport's session id with 404.

    That is the spec's signal that it expired the session; the manager re-initializes.
    """


@dataclasses.dataclass(frozen=True, slots=True)
class Answered:
    """What the headers of one answer say about a sign-in.

    Attributes:
        status: The HTTP status.
        challenge: The `WWW-Authenticate` header; "" when absent.
    """

    status: int
    challenge: str


@dataclasses.dataclass(slots=True, repr=False)
class HttpTransport:
    """A connection to one MCP server.

    Not frozen: `session_id` and `answered` are live connection state; the rest is
    config.

    Attributes:
        name: The server's name.
        url: The server's endpoint.
        token_env: The env var holding the bearer token; its value is read here and never
            logged, written to a transcript or quoted in an error.
        http_trust_env: Whether httpx honours the ambient HTTP(S)_PROXY; off by default so the
            bearer token never routes to a proxy.
        credential: The operator's sign-in, absent for editor servers, `token_env` servers
            and plain HTTP off this machine.
        session_id: The streamable-HTTP session id the server assigns on `initialize`, echoed
            on every later request and cleared on the 404 that means it expired; "" for a
            stateless server.
        editor_headers: The editor's validated fields, None for configured servers.
        private_headers: The configured server's fields from secrets.toml.
        answered: The answer to the last request or notification; None before the first, and
            when none came or its body could not be read. A 401 counts by its headers alone.
            A reply to a server's own request leaves it alone.
    """

    name: str
    url: str
    token_env: str = ""
    http_trust_env: bool = False
    credential: mcp_credential.Credential | None = None
    session_id: str = ""
    editor_headers: tuple[tuple[str, str], ...] | None = None
    private_headers: tuple[tuple[str, str], ...] = ()
    # Another call can refresh the token while this one waits for its response.
    _sent: set[str] = dataclasses.field(default_factory=set, init=False)
    answered: Answered | None = dataclasses.field(default=None, init=False)

    @property
    def credentials(self) -> redaction.Redactor:
        """Cover private and editor fields and sent tokens, even after a refresh."""
        values = self._sent.copy()
        for _, header in (
            self.editor_headers if self.editor_headers is not None else self.private_headers
        ):
            values.add(header)
            scheme, _, token = header.partition(" ")
            if scheme.lower() == "bearer":
                values.add(token.strip())
        if self.token_env:
            values.add(os.environ.get(self.token_env, ""))
        if self.credential is not None:
            values.update(self.credential.secrets())
        return redaction.EMPTY.including(values)

    @property
    def redactor(self) -> redaction.Redactor:
        """Failure text also excludes the endpoint's query values."""
        return self.credentials.including(redaction.query_values(self.url))

    def _token(self) -> str:
        """Return the token the next request carries, or "" for none.

        Returns:
            `token_env`'s value, else the sign-in's token; "" when there is neither.

        Raises:
            MCPHttpError: The sign-in has a problem, or the token cannot be a header value.
        """
        if self.credential is None:
            token = os.environ.get(self.token_env, "") if self.token_env else ""
            return _header_value(token, f"the token in ${self.token_env}")
        bearer = self.credential.bearer()
        if bearer.problem:
            raise MCPHttpError(bearer.problem)
        return _header_value(bearer.token, f"the sign-in token of server {self.name!r}")

    def _headers(
        self,
        version: str,
        payload: dict[str, Any],
        marks: tuple[mcp_headers.Param, ...],
        token: str,
    ) -> list[tuple[str, str]]:
        headers = {
            "content-type": "application/json",
            # Streamable HTTP: a server may answer with either.
            "accept": "application/json, text/event-stream",
            # Compression is declined here and refused by read_capped if sent anyway.
            "accept-encoding": "identity",
        }
        if token:
            headers["authorization"] = f"Bearer {token}"
        if self.session_id and not protocol.stateless(version):
            headers["mcp-session-id"] = self.session_id
        if version:
            headers["mcp-protocol-version"] = version
        if protocol.stateless(version):
            headers.update(mcp_headers.for_request(payload, marks))
        fields = list(headers.items())
        if self.editor_headers is None:
            fields.extend(self.private_headers)
            return fields
        fields.extend(
            (name, value)
            for name, value in self.editor_headers
            if not mcp_headers.transport_owns(name)
        )
        return fields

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
            token = self._token()
            content = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            with httpx2.Client(
                timeout=timeout_s, follow_redirects=False, trust_env=self.http_trust_env
            ) as client:
                for resent in (False, True):
                    if token:
                        self._sent.update((token, f"Bearer {token}"))
                    if "method" in payload:
                        self.answered = None
                    with client.stream(
                        "POST",
                        self.url,
                        headers=self._headers(version, payload, marks, token),
                        content=content,
                    ) as response:
                        if "method" in payload:
                            challenge = response.headers.get("www-authenticate", "")
                            self.answered = Answered(response.status_code, challenge)
                        if response.status_code == 401 and self.credential is not None:
                            token = self._after_401(self.credential, token, resent=resent)
                            continue
                        yield from self._answer(
                            response,
                            payload,
                            version,
                            deadline=deadline,
                            timeout_s=timeout_s,
                            redact=self.redactor,
                        )
                        return
        except (mcp_headers.HeaderError, http_body.BodyRefusedError) as exc:
            self._drop_unread(payload)
            raise MCPHttpError(f"server {self.name!r}: {exc}") from exc
        except MCPHttpError:
            raise
        except httpx2.ReadTimeout:
            # The server took the connection and then went silent: it was reached.
            self._drop_unread(payload)
            message = f"server {self.name!r} did not answer within {timeout_s:g}s"
            raise MCPHttpError(message) from None
        except Exception as exc:
            # Broad: httpx2.InvalidURL is no HTTPError. The type only: the text can quote a header.
            self._drop_unread(payload)
            raise MCPHttpError(f"server {self.name!r} unreachable ({type(exc).__name__})") from None

    def _drop_unread(self, payload: dict[str, Any]) -> None:
        """Forget the answer to `payload`, whose body could not be read, unless it is a 401."""
        if "method" in payload and self.answered is not None and self.answered.status != 401:
            self.answered = None

    def _after_401(self, credential: mcp_credential.Credential, sent: str, *, resent: bool) -> str:
        """Return the token to send once more after a 401, or fail the call.

        Args:
            credential: The server's sign-in.
            sent: The token the refused request carried; "" for none.
            resent: The refused request was already the second.

        Returns:
            A token other than `sent`.

        Raises:
            MCPHttpError: The request was the second, the sign-in has a problem, or it has no
                newer token.
        """
        if not resent:
            again = credential.rejected(sent)
            if again.problem:
                raise MCPHttpError(again.problem, status=401)
            if again.token and again.token != sent:
                return _header_value(again.token, f"the sign-in token of server {self.name!r}")
        raise MCPHttpError(mcp_credential.needs_sign_in(self.name), status=401)

    def _answer(
        self,
        response: httpx2.Response,
        payload: dict[str, Any],
        version: str,
        *,
        deadline: float,
        timeout_s: float,
        redact: redaction.Redactor,
    ) -> Generator[dict[str, Any]]:
        """Yield each message of one answer as it arrives.

        Args:
            response: The answer, its body unread.
            payload: The JSON-RPC message it answers.
            version: The revision of the request.
            deadline: The `time.monotonic()` reading the body must arrive by.
            timeout_s: The seconds from the request to `deadline`, for the errors.
            redact: The private values to keep out of diagnostics.

        Yields:
            Each JSON-RPC message, in order.

        Raises:
            MCPSessionExpiredError: The server answered the session id with 404.
            MCPHttpError: The server answered outside 2xx, or sent a body that is not JSON-RPC.
        """
        if response.status_code == 404 and self.session_id and not protocol.stateless(version):
            # Dropped so the transport stops echoing a dead id.
            self.session_id = ""
            raise MCPSessionExpiredError(f"server {self.name!r} expired its session (HTTP 404)")
        if response.status_code == 403 and self.credential is not None:
            found = challenge_header.parse_challenge(response.headers.get("www-authenticate", ""))
            if found.error == "insufficient_scope":
                raise self._wants_more(self.credential, found.scope, redact)
        chunks = http_body.iter_capped(
            response, cap=MAX_BODY_BYTES, deadline=deadline, timeout_s=timeout_s
        )
        if not 200 <= response.status_code < 300:
            raise self._status_error(
                response.status_code, http_body.gather(chunks), payload.get("id"), redact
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

    def _status_error(
        self, status: int, body: bytes, request_id: object, redact: redaction.Redactor
    ) -> MCPHttpError:
        """Return the error of an answer outside 2xx, keeping the body's own words, bounded.

        Args:
            status: The HTTP status; a 3xx is no JSON-RPC answer either.
            body: The answer's body.
            request_id: The request's id, which a 4xx's JSON-RPC error must answer.
            redact: The private values to keep out of the error.

        Returns:
            The error.
        """
        error = _response_error(body, request_id) if 400 <= status < 500 else None
        if error is not None:
            detail = redact.text(str(error["message"]))
        else:
            detail = redact.text(body.decode("utf-8", errors="replace")).strip()
            # A non-RPC body can still be JSON, with quotes and newlines escaped.
            if redact.values:
                with contextlib.suppress(json.JSONDecodeError):
                    raw = json_input.loads(body, preserve_number_text=True)
                    if (clean := redact.diagnostic(raw)) != raw:
                        detail = json.dumps(clean, ensure_ascii=False)
        if len(detail) > _MAX_ERROR_DETAIL_CHARS:
            detail = detail[:_MAX_ERROR_DETAIL_CHARS] + _TRUNCATED
        text = f"server {self.name!r} returned HTTP {status}{f': {detail}' if detail else ''}"
        if (
            status == 401
            and self.editor_headers is None
            and self.credential is None
            and not self.token_env
            and sandbox_config.is_cleartext_url(self.url)
            and not sandbox_config.is_loopback_url(self.url)
        ):
            # No sign-in's token travels plain http off this machine (`mcp_server_spec`).
            return MCPHttpError(f"{text}; a sign-in needs an https url", status=status)
        return MCPHttpError(text, status=status, rpc_error=error)

    def _wants_more(
        self, credential: mcp_credential.Credential, scope: str, redact: redaction.Redactor
    ) -> MCPHttpError:
        """Record the scopes a 403 `insufficient_scope` names and return the call's error.

        Args:
            credential: The server's sign-in.
            scope: The challenge's scopes, space-separated; "" for none.
            redact: Removes private values from the displayed scopes.

        Returns:
            The error, naming the scopes printable and bounded, and the credential's command.
        """
        command = credential.wants_scope(scope)
        shown = "".join(ch for ch in redact.text(scope) if ch.isprintable())
        if len(shown) > _MAX_SCOPES_SHOWN:
            shown = shown[:_MAX_SCOPES_SHOWN] + _TRUNCATED
        named = f" (scopes: {shown})" if shown else ""
        step = f": {command}" if command else ""
        return MCPHttpError(f"server {self.name!r} wants more access{named}{step}", status=403)


def _is_message_array(value: object) -> TypeIs[list[dict[str, object]]]:
    return json_shape.is_array(value) and all(json_shape.is_object(item) for item in value)


def _parse(raw: bytes, *, name: str) -> list[dict[str, object]]:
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
        message: object = json_input.loads(text, preserve_number_text=True)
    except json.JSONDecodeError as exc:
        raise MCPHttpError(f"server {name!r} sent invalid JSON: {exc}") from exc
    if json_shape.is_object(message):
        return [message]
    if _is_message_array(message) and message:
        return message
    raise MCPHttpError(f"server {name!r} sent a non-object response")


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
