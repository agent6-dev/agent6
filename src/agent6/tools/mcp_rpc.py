# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""JSON-RPC for the MCP client: error codes, errors, and bounds on what a server sends.

It reads a server's responses and answers a server's own requests.
"""

from __future__ import annotations

import base64
import dataclasses
import json
from collections.abc import Iterator, Mapping
from typing import Any, TypeIs

from agent6 import json_shape
from agent6.mcp import protocol, redaction

# JSON-RPC 2.0's error codes, as the MCP schema names them.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

# A server's request is answered only under an id agent6 would hold at most this large.
MAX_REQUEST_ID_CHARS = 256

# A description rides in every provider request and a result floods the context, so both are
# bounded at this trust boundary; the result cap matches fetch.MAX_BYTES.
MAX_INLINE_TEXT_CHARS = 2048  # tool descriptions and error detail
MAX_RESULT_CHARS = 1 << 20


def bounded_inline_text(text: str) -> str:
    """Return the text cut at the inline cap, with a marker saying so."""
    if len(text) <= MAX_INLINE_TEXT_CHARS:
        return text
    return text[:MAX_INLINE_TEXT_CHARS] + " …[agent6: truncated]"


def content_texts(content: object) -> Iterator[str]:
    """Yield the text fields of content blocks in order."""
    if json_shape.is_array(content):
        for block in content:
            if json_shape.is_object(block) and isinstance(text := block.get("text"), str):
                yield text


def _display_block(block: object, credentials: redaction.Redactor) -> object:
    """Return the filtered block or a summary of its original binary payload."""
    if not json_shape.is_object(block):
        return credentials.clean(block)
    kind = block.get("type")
    resource = block.get("resource")
    if kind in ("image", "audio"):
        mime, data = block.get("mimeType"), block.get("data")
    elif kind == "resource" and json_shape.is_object(resource) and "blob" in resource:
        mime, data = resource.get("mimeType"), resource["blob"]
        kind = "application/octet-stream"
    else:
        return credentials.clean(block)
    label = mime if isinstance(mime, str) and mime and mime.isprintable() else kind
    label = bounded_inline_text(credentials.text(label))
    size = "invalid base64"
    if isinstance(data, str):
        try:
            n = len(base64.b64decode(data, validate=True))
        except ValueError:
            pass  # No decoded size to report.
        else:
            size = f"{n} byte{'' if n == 1 else 's'}"
    return {"type": "text", "text": f"[{label}, {size}: not shown]"}


def bounded_result(
    result: dict[str, Any], credentials: redaction.Redactor = redaction.EMPTY
) -> dict[str, Any]:
    """Return the tools/call result with binary blocks summarized before filtering text.

    Args:
        result: The server's unfiltered result.
        credentials: The values to remove before clipping.

    Returns:
        The bounded result.

    Raises:
        MCPError: A key contains a credential and cannot be safely rewritten.
    """
    if credentials.contains(result, keys_only=True):
        raise MCPError("MCP tool result withheld: a JSON key contains a credential")
    for key, value in result.items():
        if key == "content" and json_shape.is_array(value):
            result[key] = [_display_block(block, credentials) for block in value]
        else:
            result[key] = credentials.clean(value)
    blob = json.dumps(result, ensure_ascii=False, default=str)
    if len(blob) <= MAX_RESULT_CHARS:
        return result
    note = (
        f"[agent6: this result was {len(blob)} chars serialized; text content kept up"
        f" to {MAX_RESULT_CHARS} chars, everything else dropped]"
    )
    kept = "\n".join(content_texts(result.get("content")))[:MAX_RESULT_CHARS]
    return {"content": [{"type": "text", "text": f"{note}\n{kept}".rstrip()}]}


class MCPError(RuntimeError):
    """Anything the MCP client refuses to do or could not complete."""


class ResponseError(MCPError):
    """A protocol or HTTP rejection, distinct from an unreachable server."""

    def __init__(self, message: str, *, code: object, data: object, status: int | None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data if json_shape.is_object(data) else {}
        self.status = status


class LegacyPeerError(MCPError):
    """The probe got no discover result. Try the handshake."""


class EndOfStreamError(MCPError):
    """The stdio server closed its output."""


class MCPTimeoutError(MCPError):
    """A request the server did not answer within its timeout."""


class MCPRestarted(MCPError):  # noqa: N818  # a signal, not an error
    """A request cut short because another caller's timeout replaced the server."""


@dataclasses.dataclass(frozen=True, slots=True)
class CallState:
    """The opaque state for a retry of this call only."""

    value: str


def continuation(name: str, result: dict[str, object]) -> CallState:
    """Return the state the client can echo without asking for input.

    Args:
        name: The server's name, for the error.
        result: An `input_required` result.

    Returns:
        The `requestState` to echo on the retry.

    Raises:
        MCPError: The call needs client input, or did not supply an opaque string.
    """
    if "inputRequests" in result:
        kinds = set[str]()
        requests = result["inputRequests"]
        if json_shape.is_object(requests):
            for request in requests.values():
                if json_shape.is_object(request) and isinstance(
                    method := request.get("method"), str
                ):
                    family = method.partition("/")[0]
                    if family in ("elicitation", "roots", "sampling"):
                        kinds.add(family)
        detail = f" ({', '.join(sorted(kinds))})" if kinds else ""
        raise MCPError(f"server {name!r} asked for input agent6 does not provide{detail}")
    state = result.get("requestState")
    if not isinstance(state, str):
        raise MCPError(f"server {name!r} returned input_required without a string requestState")
    return CallState(state)


def reply_to(request: dict[str, object]) -> dict[str, object] | None:
    """Return agent6's response to a request a server sent: `ping` is the one it serves.

    Args:
        request: The server's request or notification.

    Returns:
        An empty result for `ping`, else a method-not-found error; None for a notification, and
        for an id that is neither an integer nor a string of at most 256 characters.
    """
    req_id = request.get("id")
    if not (
        (isinstance(req_id, int) and not isinstance(req_id, bool))
        or (isinstance(req_id, str) and len(req_id) <= MAX_REQUEST_ID_CHARS)
    ):
        return None  # a line may be 8 MiB, and the echo would hold that much per request
    if request.get("method") == "ping":
        return {"jsonrpc": "2.0", "id": request["id"], "result": {}}
    error = {"code": METHOD_NOT_FOUND, "message": "Method not found"}
    return {"jsonrpc": "2.0", "id": request["id"], "error": error}


def result_of(
    response: Mapping[str, object],
    *,
    name: str,
    method: str,
    redact: redaction.Redactor = redaction.EMPTY,
    status: int | None = None,
) -> object:
    """Return the `result` of a JSON-RPC response.

    Args:
        response: The message.
        name: The server's name, for the error.
        method: The method called, for the error.
        status: The HTTP status of an error body, if any.
        redact: Strips private values from the error text, not the negotiation fields.

    Returns:
        The result, or None when the response carries none.

    Raises:
        ResponseError: The response carries an `error`.
    """
    if "error" in response:
        err = response["error"]
        if json_shape.is_object(err):
            message = err.get("message", "(no message)")
            code = err.get("code")
            data = err.get("data")
        else:
            message = err
            code = data = None
        text = str(redact.diagnostic(message))
        if code == protocol.MISSING_CAPABILITY and json_shape.is_object(data):
            required = data.get("requiredCapabilities", "(not listed)")
            text += f"; required client capabilities: {redact.diagnostic(required)}"
        text = bounded_inline_text(text)
        http = f" (HTTP {status})" if status else ""
        raise ResponseError(
            f"server {name!r} {method} returned error{http}: {text}",
            code=code,
            data=data if code == protocol.UNSUPPORTED_VERSION else None,
            status=status,
        )
    return response.get("result")


def is_version_list(value: object) -> TypeIs[list[str]]:
    """Return whether a parsed value is an array of strings."""
    return json_shape.is_array(value) and all(isinstance(v, str) for v in value)
