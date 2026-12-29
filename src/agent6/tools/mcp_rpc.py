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

from agent6 import grammar, json_shape, kinds, media
from agent6.mcp import protocol, redaction
from agent6.tools import media_files, tool_errors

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


@dataclasses.dataclass(slots=True)
class Images:
    """Collect one call's images under the turn budget before the dispatcher journals it."""

    name: str
    budget: media.AttachmentBudget
    accepted: list[kinds.MediaAttachment] = dataclasses.field(default_factory=list)
    summary: str = ""

    def collect(self, index: int, data: bytes | None, mime: object, label: str) -> str:
        """Return the label that replaces the block, keeping only inspected images.

        Args:
            index: The block position in the reply.
            data: The decoded payload, or None for invalid base64.
            mime: The server's declared type.
            label: The scrubbed MIME label and decoded size when known.

        Returns:
            The line for the tool text and journal.
        """
        reason = "missing or invalid base64 data"
        if data is not None:
            try:
                image = media_files.inspect_media(data, self.name)
            except tool_errors.ToolError as exc:
                reason = str(exc)
            else:
                if image.modality != "image":
                    reason = "the data has a PDF header"
                elif image.media_type != mime:
                    reason = "missing or incorrect mimeType"
                elif not (reason := self.budget.refusal(image, file=False)):
                    self.accepted.append(dataclasses.replace(image, result_block=index))
        line = media.image_label(label, reason)
        if len(self.summary) < MAX_INLINE_TEXT_CHARS:
            self.summary = bounded_inline_text(f"{self.summary} {line}".lstrip())
        return line


def _display_block(
    index: int, block: object, credentials: redaction.Redactor, images: Images | None
) -> object:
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
    decoded = None
    size = "invalid base64"
    if isinstance(data, str):
        try:
            decoded = base64.b64decode(data, validate=True)
        except ValueError:
            pass  # No decoded size to report.
        else:
            size = grammar.plural(len(decoded), "byte")
    sized = f"{label}, {size}"
    text = (
        images.collect(index, decoded, mime, label if decoded is None else sized)
        if kind == "image" and images is not None
        else f"[{sized}: not shown]"
    )
    return {"type": "text", "text": text}


def bounded_result(
    result: dict[str, Any],
    credentials: redaction.Redactor = redaction.EMPTY,
    *,
    images: Images | None = None,
) -> dict[str, Any]:
    """Return the tools/call result with binary blocks summarized before filtering text.

    Args:
        result: The server's unfiltered result.
        credentials: The values to remove before clipping.
        images: The call's image collector, absent for text-only callers.

    Returns:
        The bounded result.

    Raises:
        MCPError: A key contains a credential and cannot be safely rewritten.
    """
    if credentials.contains(result, keys_only=True):
        raise MCPError("MCP tool result withheld: a JSON key contains a credential")
    echoes = redaction.EMPTY
    for key, value in result.items():
        if key == "content" and json_shape.is_array(value):
            result[key] = [
                _display_block(i, block, credentials, images) for i, block in enumerate(value)
            ]
            if images and images.accepted:
                # A server can repeat the encoding in text or structuredContent.
                echoes = redaction.EMPTY.including(
                    data
                    for image in images.accepted
                    if image.result_block is not None
                    and json_shape.is_object(block := value[image.result_block])
                    and isinstance(data := block.get("data"), str)
                )
        else:
            result[key] = credentials.clean(value)
    if echoes.values:
        result = echoes.clean(result)
    blob = json.dumps(result, ensure_ascii=False, default=str)
    if len(blob) <= MAX_RESULT_CHARS:
        return result
    if images:
        # The excerpt no longer has the server's block positions.
        images.accepted = [dataclasses.replace(a, result_block=None) for a in images.accepted]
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
