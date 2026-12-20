# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Minimal MCP (Model Context Protocol) client over stdio or HTTP.

agent6 spawns each configured stdio server as a long-lived subprocess and speaks JSON-RPC 2.0
over its pipes. It probes with `server/discover` and uses per-request metadata or an older
`initialize` handshake. It advertises no client capabilities. Only handshake servers can send
requests: `ping` gets `{}` and other requests get -32601. Notifications are dropped.

Threat model: a server is a jailed child by default (its own `[mcp.servers.<name>.sandbox]`
policy; `unconfined = true` opts out) under a curated env that never carries the provider API
keys; `pass_env` adds named vars, and config refuses one naming a provider key. The execution
roster supplies the argv. The LLM influences only the arguments of `tools/call`, which
the server validates and agent6 forwards verbatim. A crashing, hanging, malformed or oversized
server never takes the agent down: every call has a timeout and surfaces an `MCPError`, which
the dispatcher turns into a failed tool result.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import math
import os
import pathlib
import queue
import re
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import IO, Any, Literal, TypeIs

from agent6 import child_env, json_input, json_shape, kinds, portable
from agent6.mcp import headers as mcp_headers
from agent6.mcp import names, protocol, redaction
from agent6.sandbox import jail
from agent6.sessions import ipc
from agent6.tools import mcp_http

# JSON-RPC 2.0's error codes, as the MCP schema names them.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

# A longer line is a protocol error and is dropped; 8 MiB covers a tools/list of dozens of tools.
_MAX_LINE_BYTES = 8 * 1024 * 1024
# A server's request is answered only under an id agent6 would hold at most this large.
_MAX_REQUEST_ID_CHARS = 256
# At this many messages waiting, a stdio server has stopped reading: its request is dropped.
_MAX_QUEUED_ANSWERS = 64

# A description rides in every provider request and a result floods the context, so both are
# bounded at this trust boundary; the result cap matches fetch.MAX_BYTES.
_MAX_INLINE_TEXT_CHARS = 2048  # tool descriptions and error detail
_MAX_RESULT_CHARS = 1 << 20


# The JSON type of a parsed value other than an integer, for a diagnostic that cannot show it.
_JSON_TYPES: dict[type, str] = {
    bool: "a boolean",
    dict: "an object",
    float: "a number",
    list: "an array",
    str: "a string",
    type(None): "null",
}


def _bounded_inline_text(text: str) -> str:
    """Return the text cut at the inline cap, with a marker saying so."""
    if len(text) <= _MAX_INLINE_TEXT_CHARS:
        return text
    return text[:_MAX_INLINE_TEXT_CHARS] + " …[agent6: truncated]"


def _content_texts(content: object) -> Iterator[str]:
    """Yield the text fields of content blocks in order."""
    if json_shape.is_array(content):
        for block in content:
            if json_shape.is_object(block) and isinstance(text := block.get("text"), str):
                yield text


def _bounded_result(result: dict[str, Any]) -> dict[str, Any]:
    """Return the tools/call result with binary blocks summarized before applying the text cap."""
    content: object = result.get("content")
    if json_shape.is_array(content):
        for i, block in enumerate(content):
            if not json_shape.is_object(block):
                continue
            kind = block.get("type")
            resource = block.get("resource")
            if kind in ("image", "audio"):
                mime, data = block.get("mimeType"), block.get("data")
            elif kind == "resource" and json_shape.is_object(resource) and "blob" in resource:
                mime, data = resource.get("mimeType"), resource["blob"]
                kind = "application/octet-stream"
            else:
                continue
            label = (
                _bounded_inline_text(mime)
                if isinstance(mime, str) and mime and mime.isprintable()
                else kind
            )
            size = "invalid base64"
            if isinstance(data, str):
                try:
                    n = len(base64.b64decode(data, validate=True))
                except ValueError:
                    pass  # No decoded size to report.
                else:
                    size = f"{n} byte{'' if n == 1 else 's'}"
            content[i] = {"type": "text", "text": f"[{label}, {size}: not shown]"}
    blob = json.dumps(result, ensure_ascii=False, default=str)
    if len(blob) <= _MAX_RESULT_CHARS:
        return result
    note = (
        f"[agent6: this result was {len(blob)} chars serialized; text content kept up"
        f" to {_MAX_RESULT_CHARS} chars, everything else dropped]"
    )
    kept = "\n".join(_content_texts(content))[:_MAX_RESULT_CHARS]
    return {"content": [{"type": "text", "text": f"{note}\n{kept}".rstrip()}]}


# The prefix plus the server name makes a collision with a built-in or another server impossible.
MCP_TOOL_PREFIX = "mcp__"


def tool_count(n: int) -> str:
    """Return "N tool" or "N tools"."""
    return f"{n} tool{'' if n == 1 else 's'}"


def server_of(qualified_name: str) -> str:
    """Return the server of a `mcp__<server>__<tool>` name.

    The split is on the first double underscore after the prefix, so a tool name containing
    "__" survives; a server name cannot contain one or end in "_" (`mcp_server_name_refusal`).
    The tool half is the model's spelling: the server's own name comes from the registered
    descriptor.

    Args:
        qualified_name: The tool name the model called.

    Returns:
        The server name.

    Raises:
        MCPError: The name lacks the prefix or the separator.
    """
    if not qualified_name.startswith(MCP_TOOL_PREFIX):
        raise MCPError(f"not an MCP tool name: {qualified_name!r}")
    server_name, separator, _ = qualified_name[len(MCP_TOOL_PREFIX) :].partition("__")
    if not separator:
        raise MCPError(f"malformed MCP tool name: {qualified_name!r}")
    return server_name


# The characters MCP allows in a tool name; a tool outside them is skipped at registration.
# Matched with fullmatch, since `$` also matches before a terminal newline.
_VALID_MCP_TOOL_NAME = re.compile(r"[A-Za-z0-9_.-]+")

# The cross-provider bound on the whole qualified name; one over-limit entry breaks the tools array.
_MAX_QUALIFIED_TOOL_NAME_LEN = 64
# A server minting fresh cursors forever would otherwise hold the handshake.
_MAX_TOOL_PAGES = 64
# Duplicate and invalid entries count too.
_MAX_LISTED_TOOLS = 1000
_MAX_STATE_RETRIES = 4
# Under `json_input.MAX_DEPTH`, so a deep schema skips its tool where the ceiling drops the listing.
_MAX_SCHEMA_DEPTH = 64
_MAX_SCHEMA_BYTES = 64 * 1024


def _depth(value: object) -> int:
    """Return how many arrays and objects deep a JSON value nests, without recursing."""
    deepest = 0
    stack: list[tuple[object, int]] = [(value, 1)]
    while stack:
        node, depth = stack.pop()
        if json_shape.is_object(node):
            children = node.values()
        elif json_shape.is_array(node):
            children = node
        else:
            continue
        deepest = max(deepest, depth)
        stack.extend((child, depth + 1) for child in children)
    return deepest


class MCPError(RuntimeError):
    """Anything the MCP client refuses to do or could not complete."""


class _ResponseError(MCPError):
    """A protocol or HTTP rejection, distinct from an unreachable server."""

    def __init__(self, message: str, *, code: object, data: object, status: int | None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data if json_shape.is_object(data) else {}
        self.status = status


class _LegacyPeerError(MCPError):
    """The probe got no discover result. Try the handshake."""


class _EndOfStreamError(MCPError):
    """The stdio server closed its output."""


class MCPTimeoutError(MCPError):
    """A request the server did not answer within its timeout."""


class MCPRestarted(MCPError):  # noqa: N818  # a signal, not an error
    """A request cut short because another caller's timeout replaced the server."""


@dataclasses.dataclass(frozen=True, slots=True)
class MCPToolDescriptor:
    """One tool advertised by one MCP server.

    Attributes:
        server_name: The server's name in config.
        tool_name: The name the server advertised.
        description: The server's description, bounded.
        input_schema: The JSON schema of the arguments.
    """

    server_name: str
    tool_name: str
    description: str
    input_schema: dict[str, object]
    header_marks: tuple[mcp_headers.Param, ...] = ()

    @property
    def qualified_name(self) -> str:
        """The `mcp__<server>__<tool>` name the LLM sees and the dispatcher routes on.

        Anthropic and OpenAI take only `[A-Za-z0-9_-]` in a tool name, so a dot becomes `_`.
        """
        return f"{MCP_TOOL_PREFIX}{self.server_name}__{self.tool_name.replace('.', '_')}"


@dataclasses.dataclass(frozen=True, slots=True)
class MCPToolSkip:
    """A tool a server listed that agent6 does not offer the model.

    Attributes:
        server_name: The server's name in config.
        tool_name: The name the server listed, bounded; "" when it listed none.
        reason: Why the tool is not offered.
    """

    server_name: str
    tool_name: str
    reason: str

    @property
    def notice(self) -> str:
        """The line every surface shows."""
        return (
            f"tool {self.tool_name!r} of MCP server {self.server_name!r} is not offered to the"
            f" model: {self.reason}"
        )


# How many skipped tools of one server a surface names; the rest are counted.
SKIPS_SHOWN = 20


def skip_notices(skips: tuple[MCPToolSkip, ...]) -> list[str]:
    """Return a line per skipped tool of one server, at most `SKIPS_SHOWN`, then the rest counted.

    A server listing thousands of unusable names would otherwise flood every surface.

    Args:
        skips: One server's skipped tools, in listing order.

    Returns:
        The lines to show.
    """
    lines = [skip.notice for skip in skips[:SKIPS_SHOWN]]
    if len(skips) > SKIPS_SHOWN:
        lines.append(
            f"and {len(skips) - SKIPS_SHOWN} more tools of MCP server {skips[0].server_name!r}"
            " are not offered to the model"
        )
    return lines


def _offered_tools(  # noqa: PLR0912  # one skip reason per check, in listing order
    server_name: str, listed: list[object], redact: redaction.Redactor, *, mirror_headers: bool
) -> tuple[tuple[MCPToolDescriptor, ...], tuple[MCPToolSkip, ...]]:
    """Return the tools of a `tools/list` agent6 offers the model, and the ones it skips.

    One bad entry would break the provider's whole tools array, so a tool without a usable name,
    one over the length bound, one whose model name another tool already holds, and one whose
    schema exceeds the size or depth bound or is no object schema are skipped; of two that
    collide, the first listed wins.

    Args:
        server_name: The server's name in config.
        listed: Every page's tool entries, unvalidated.
        mirror_headers: Validate header marks for stateless HTTP.
        redact: Strips private values from descriptors and skips before any text or schema cap.

    Returns:
        The offered tools in listing order, then each skipped tool with its reason.
    """
    offered: dict[str, MCPToolDescriptor] = {}
    skipped: list[MCPToolSkip] = []
    for raw in listed:
        entry = raw if json_shape.is_object(raw) else {}
        raw_name = entry.get("name")
        name = raw_name if isinstance(raw_name, str) else ""
        if not name:
            reason = "it has no name"
        elif redact.text(name) != name:
            reason = "its name contains a private value"
        elif not _VALID_MCP_TOOL_NAME.fullmatch(name):
            reason = "its name has a character outside A-Z, a-z, 0-9, '_', '-' and '.'"
        else:
            desc = redact.clean(entry.get("description"))
            raw_schema = entry.get("inputSchema")
            schema = redact.clean(raw_schema)
            tool = MCPToolDescriptor(
                server_name=server_name,
                tool_name=name,
                description=_bounded_inline_text(str(desc) if desc is not None else ""),
                input_schema=schema if json_shape.is_object(schema) else {"type": "object"},
            )
            qualified = tool.qualified_name
            holder = offered.get(qualified)
            if len(qualified) > _MAX_QUALIFIED_TOOL_NAME_LEN:
                reason = (
                    f"its model name would be {len(qualified)} characters, over the"
                    f" cross-provider limit of {_MAX_QUALIFIED_TOOL_NAME_LEN}"
                )
            elif holder is not None and holder.tool_name == name:
                reason = "the server lists this name twice"
            elif holder is not None:
                reason = f"tool {holder.tool_name!r} already reaches the model as {qualified}"
            elif _depth(tool.input_schema) > _MAX_SCHEMA_DEPTH:
                reason = f"its input schema nests more than {_MAX_SCHEMA_DEPTH} levels deep"
            elif tool.input_schema.get("type", "object") != "object":
                # MCP requires it, and `tools/call` sends the arguments as an object.
                reason = "its input schema's type is not 'object'"
            elif (
                len(
                    json.dumps(tool.input_schema, ensure_ascii=False, separators=(",", ":")).encode(
                        "utf-8", errors="backslashreplace"
                    )
                )
                > _MAX_SCHEMA_BYTES
            ):
                reason = f"its input schema exceeds {_MAX_SCHEMA_BYTES >> 10}KiB of compact JSON"
            else:
                try:
                    marks = mcp_headers.parameters(tool.input_schema) if mirror_headers else ()
                    changed = (
                        mirror_headers
                        and raw_schema != schema
                        and json_shape.is_object(raw_schema)
                        and mcp_headers.parameters(raw_schema) != marks
                    )
                except mcp_headers.HeaderError as exc:
                    reason = str(exc)
                else:
                    if not changed:
                        offered[qualified] = (
                            dataclasses.replace(tool, header_marks=marks) if marks else tool
                        )
                        continue
                    reason = "redacting the input schema changes an x-mcp-header mapping"
        skipped.append(
            MCPToolSkip(server_name, _bounded_inline_text(redact.text(name)), redact.text(reason))
        )
    return tuple(offered.values()), tuple(skipped)


@dataclasses.dataclass(frozen=True, slots=True)
class _CallState:
    """The opaque state for a retry of this call only."""

    value: str


def _continuation(name: str, result: dict[str, object]) -> _CallState:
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
    return _CallState(state)


@dataclasses.dataclass(frozen=True, slots=True)
class MCPStartFailure:
    """A server that did not start.

    Recorded rather than only logged: under an editor, stderr is a pane nobody watches.
    """

    name: str
    error: str


def _spawn_server(
    command: tuple[str, ...],
    policy: kinds.JailPolicy | None,
    pass_env: tuple[str, ...],
    session_net: jail.SessionNetwork | None = None,
) -> jail.JailedProcess:
    """Start one stdio server through the jail, or at the `none` level when opted out.

    Both paths are `spawn_in_jail`, the launcher and policy a jailed command gets; a second
    confinement stack would drift. Stderr is a pipe the caller drains, capped: everything that
    goes wrong before the handshake says so there and nowhere else, and an undrained pipe blocks
    the writer at 64 KB.

    Args:
        command: The server's argv from config.
        policy: The sandbox policy, or None for a `url` or `unconfined` server.
        pass_env: The env vars an unconfined server keeps by name.
        session_net: The run's session network, for a policy that joins it.

    Returns:
        The running process.

    Raises:
        JailUnavailableError: The jail cannot confine the server.
        OSError: The command could not be started.
    """
    if policy is not None:
        return jail.spawn_in_jail(
            policy,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            session_net=session_net,
        )
    # The opt-out is the same spawner's `none` level: its own session, tied to the agent by
    # PDEATHSIG, registered so a sibling's sweep spares it. A curated env keeps provider keys out.
    unconfined = kinds.JailPolicy(
        cwd=pathlib.Path.cwd(),
        argv=command,
        isolation="none",
        env=tuple(sorted(child_env.curated_env(passthrough=pass_env, desktop=True).items())),
    )
    return jail.spawn_in_jail(
        unconfined, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )


# A stdio server's stdin queue: a message, a 2025-03-26 array of answers, or None to stop.
type _Outbox = queue.SimpleQueue[dict[str, Any] | list[dict[str, Any]] | None]


def _write_outbox(stdin: IO[bytes], outbox: _Outbox) -> None:
    """Write one process's queued messages until told to stop or the process is gone.

    The pipe's one writer: a server that stops reading fills it, and a write blocked there must
    not hold back the reader or outlast a call's timeout.

    Args:
        stdin: That process's stdin; a restart's new process never gets the old messages.
        outbox: The messages, in order; None ends the writer.
    """
    while (message := outbox.get()) is not None:
        line = json.dumps(message, separators=(",", ":")).encode("utf-8") + b"\n"
        try:
            stdin.write(line)
            stdin.flush()
        except (OSError, ValueError):
            return  # the process is gone; ValueError is a closed stream


def _reply_to(request: dict[str, object]) -> dict[str, object] | None:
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
        or (isinstance(req_id, str) and len(req_id) <= _MAX_REQUEST_ID_CHARS)
    ):
        return None  # a line may be 8 MiB, and the echo would hold that much per request
    if request.get("method") == "ping":
        return {"jsonrpc": "2.0", "id": request["id"], "result": {}}
    error = {"code": METHOD_NOT_FOUND, "message": "Method not found"}
    return {"jsonrpc": "2.0", "id": request["id"], "error": error}


def _result_of(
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
        redact: Strips credential values from the error text.

    Returns:
        The result, or None when the response carries none.

    Raises:
        _ResponseError: The response carries an `error`.
    """
    if "error" in response:
        err = redact.clean(response["error"])
        if json_shape.is_object(err):
            text = str(err.get("message", "(no message)"))
            code = err.get("code")
            data = err.get("data")
        else:
            text = str(err)
            code = data = None
        if code == protocol.MISSING_CAPABILITY and json_shape.is_object(data):
            required = data.get("requiredCapabilities", "(not listed)")
            text += f"; required client capabilities: {required}"
        text = _bounded_inline_text(text)
        http = f" (HTTP {status})" if status else ""
        raise _ResponseError(
            f"server {name!r} {method} returned error{http}: {text}",
            code=code,
            data=data,
            status=status,
        )
    return response.get("result")


def _is_version_list(value: object) -> TypeIs[list[str]]:
    return json_shape.is_array(value) and all(isinstance(v, str) for v in value)


type MCPOrigin = Literal["config", "editor"]


@dataclasses.dataclass(frozen=True, slots=True, repr=False)
class MCPServerSpec:
    """The startup and approval policy for one MCP server.

    Attributes:
        name: The server's tool namespace.
        origin: Who supplied the server.
        approve: The call policy after execution overrides.
        command: The argv to spawn.
        startup_timeout_s: The handshake's timeout.
        call_timeout_s: Each tool call's timeout.
        pass_env: The env vars the server needs by name; naming each keeps a provider key out.
        env_values: The editor's literal environment values to strip from output.
        http: The transport for a server the operator runs, in place of `command`.
        policy: The sandbox policy, built by the caller from the same `jail_policy` a command
            uses; None for a `url` server or `[mcp.servers.<n>.sandbox].unconfined`.
    """

    name: str
    command: tuple[str, ...]
    startup_timeout_s: float
    call_timeout_s: float
    pass_env: tuple[str, ...] = ()
    http: mcp_http.HttpTransport | None = None
    policy: kinds.JailPolicy | None = None
    protocol_version: str = "auto"
    origin: MCPOrigin = "config"
    approve: Literal["ask", "allow"] = "ask"
    env_values: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if problem := names.server_name_problem(self.name):
            raise MCPError(problem)
        if self.origin == "editor" and self.approve != "ask":
            raise MCPError("Editor MCP servers require approval")

    @property
    def scope(self) -> str:
        """The standing answer belongs to this origin and this name."""
        prefix = ipc.EDITOR_MCP_SCOPE_PREFIX if self.origin == "editor" else ipc.MCP_SCOPE_PREFIX
        return prefix + self.name


@dataclasses.dataclass(repr=False)
class _MCPServer:
    """One running MCP server: its process, an id counter and a reader thread.

    Attributes:
        name: The server's name in config.
        command: The argv to spawn.
        startup_timeout_s: The handshake's timeout.
        call_timeout_s: Each tool call's timeout.
        pass_env: The env vars the server keeps by name.
        policy: The sandbox policy; None for a `url` server or an explicit `unconfined = true`.
        session_net: The run's session network, for a policy that joins it.
        http: The transport for a server the operator runs; agent6 then owns none of its
            environment, lifetime or confinement.
    """

    name: str
    command: tuple[str, ...]
    startup_timeout_s: float
    call_timeout_s: float
    pass_env: tuple[str, ...] = ()
    policy: kinds.JailPolicy | None = None
    session_net: jail.SessionNetwork | None = None
    http: mcp_http.HttpTransport | None = None
    version_setting: str = "auto"
    protocol_version: str = ""
    logger: Callable[[str], None] | None = None
    probe_notice: str = ""
    _private: redaction.Redactor = redaction.EMPTY
    # Set once `notifications/initialized` is sent; a handshake revision takes requests only then.
    _handshake_finished: bool = False
    _proc: jail.JailedProcess | None = None
    # The tail of stderr, drained by a thread and read only to explain a failure.
    _errors: list[bytes] = dataclasses.field(default_factory=list)
    # Pids the sweep of each close could not kill, handed to the manager with the last close's.
    _survivors: set[int] = dataclasses.field(default_factory=set)
    _next_id: int = 1
    _id_lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    # One slot per in-flight request, registered before the write and filled only while
    # registered, so a late or unsolicited reply is dropped and the map stays bounded.
    _pending: dict[int, dict[str, object] | None] = dataclasses.field(default_factory=dict)
    _pending_cv: threading.Condition = dataclasses.field(default_factory=threading.Condition)
    # A request snapshots the counter at registration: only a later drop explains its timeout.
    _last_dropped_line: tuple[int, str] = (0, "")
    _reader: threading.Thread | None = None
    # Every message for a stdio server's stdin, in order, for its one writer; None ends it.
    _outbox: _Outbox | None = None
    _stderr_reader: threading.Thread | None = None
    _reader_stop: threading.Event = dataclasses.field(default_factory=threading.Event)
    _tools: tuple[MCPToolDescriptor, ...] = ()
    _skipped: tuple[MCPToolSkip, ...] = ()
    # Bumped under `_restart_lock` by the caller that replaces the process: a request in flight
    # under another caller ends as MCPRestarted the moment it changes.
    _generation: int = 0
    _restart_lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    _needs_start: bool = False  # a failed or deferred restart, not an explicit close
    # Releases the keeper thread a restart spawned the process from; set by `close`.
    _keeper_release: threading.Event | None = None

    @property
    def redactor(self) -> redaction.Redactor:
        """Use the values passed to this process or the credentials of this connection."""
        if self.http is not None:
            return self.http.redactor
        return self._private

    def _quoted(self, text: str) -> str:
        """Return a peer's string redacted, then quoted and bounded.

        Quoting first escapes a backslash or a newline, which a credential then no longer matches.

        Args:
            text: A string the peer sent.

        Returns:
            The string to show.
        """
        return _bounded_inline_text(repr(self.redactor.text(text)))

    def _stderr_tail(self, *, settle: bool = False) -> str:
        """Return the redacted tail of stderr, after a short join of its drainer when asked."""
        if settle and self._stderr_reader is not None:
            self._stderr_reader.join(timeout=0.1)
        # The drainer can lose the start of a value. A live writer can still hold its end.
        if self._private.values:
            return redaction.REDACTED if self._errors else ""
        return portable.stderr_tail(self._errors)

    def start(self) -> None:
        """Spawn the process, or connect over HTTP, and run the handshake.

        Raises:
            MCPError: The server is already started, could not be spawned, or failed the
                handshake; the process is terminated.
        """
        if self._proc is not None:
            raise MCPError(f"server {self.name!r} already started")
        try:
            if self.http is None:
                self._spawn()
            if self.version_setting == "auto":
                self._negotiate()
            elif protocol.stateless(self.version_setting):
                self.protocol_version = self.version_setting
            else:
                self._initialize(self.version_setting)
            self._refresh_tools()
        except MCPError:
            self.close()
            raise

    def _spawn(self) -> None:
        """Open the stdio pipes and start their readers and writer.

        Raises:
            MCPError: The process could not start.
        """
        self._reader_stop.clear()
        self._errors = []
        if self.pass_env:
            env = dict(self.policy.env) if self.policy is not None else os.environ
            self._private = self._private.including(env.get(key, "") for key in self.pass_env)
        try:
            self._proc = _spawn_server(
                self.command, self.policy, self.pass_env, session_net=self.session_net
            )
        except (OSError, jail.JailUnavailableError) as exc:
            # The OS can already have quoted a private argument in the exception text.
            detail = type(exc).__name__ if self._private.values else str(exc)
            raise MCPError(f"could not spawn MCP server {self.name!r}: {detail}") from None
        if self._proc.stderr is not None:
            self._stderr_reader = threading.Thread(
                target=portable.drain_stderr,
                args=(self._proc.stderr, self._errors),
                name=f"mcp-stderr[{self.name}]",
                daemon=True,
            )
            self._stderr_reader.start()
        if self._proc.stdin is not None:
            self._outbox = queue.SimpleQueue()
            threading.Thread(
                target=_write_outbox,
                args=(self._proc.stdin, self._outbox),
                name=f"mcp-writer[{self.name}]",
                daemon=True,
            ).start()
        # The reader starts before the first request so the initialize response cannot race it.
        self._reader = threading.Thread(
            target=self._read_loop,
            name=f"mcp-reader[{self.name}]",
            daemon=True,
        )
        self._reader.start()

    def _refresh_tools(self, deadline: float = math.inf) -> None:
        """Replace the roster and its header marks from one complete listing."""
        self._tools, self._skipped = _offered_tools(
            self.name,
            self._list_tools(deadline),
            self.redactor,
            mirror_headers=self.http is not None and protocol.stateless(self.protocol_version),
        )

    def _list_tools(self, deadline: float) -> list[object]:
        """Return every page of `tools/list`, followed through `nextCursor`.

        Args:
            deadline: The `time.monotonic()` reading the listing must end by; each page also
                gets at most `startup_timeout_s`.

        Returns:
            Every page's tool entries in order, unvalidated.

        Raises:
            MCPError: A page has no tools array or an invalid cursor, or the listing exceeds the
                page or entry cap.
        """
        tools_raw: list[object] = []
        cursor = ""
        seen_cursors: set[str] = set()
        while True:
            params: dict[str, object] = {"cursor": cursor} if cursor else {}
            left = self._left(deadline, "tools/list", self.call_timeout_s)
            listed = self._request(
                "tools/list", params, timeout_s=min(left, self.startup_timeout_s)
            )
            if not json_shape.is_object(listed) or not json_shape.is_array(
                page := listed.get("tools")
            ):
                raise MCPError(f"server {self.name!r} tools/list returned no tools array")
            tools_raw.extend(page)
            if len(tools_raw) > _MAX_LISTED_TOOLS:
                raise MCPError(
                    f"server {self.name!r} tools/list listed more than {_MAX_LISTED_TOOLS:,} tools"
                )
            next_cursor = listed.get("nextCursor")
            if next_cursor is None:
                return tools_raw
            if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen_cursors:
                raise MCPError(f"server {self.name!r} tools/list returned an invalid nextCursor")
            if len(seen_cursors) + 1 >= _MAX_TOOL_PAGES:
                raise MCPError(
                    f"server {self.name!r} tools/list paged past {_MAX_TOOL_PAGES} pages"
                )
            seen_cursors.add(next_cursor)
            cursor = next_cursor

    def _select_version(self, supported: object) -> str:
        """Return the newest shared revision.

        Args:
            supported: The revisions the server listed, unvalidated.

        Returns:
            The first revision of `protocol.PROTOCOL_VERSIONS` the server lists.

        Raises:
            _LegacyPeerError: The server did not list revisions.
            MCPError: No revision is shared.
        """
        if not _is_version_list(supported):
            raise _LegacyPeerError(f"server {self.name!r} did not list supported revisions")
        for version in protocol.PROTOCOL_VERSIONS:
            if version in supported:
                return version
        listed = _bounded_inline_text(self.redactor.text(", ".join(supported))) or "(none)"
        raise MCPError(
            f"server {self.name!r} speaks {listed};"
            f" agent6 speaks {', '.join(protocol.PROTOCOL_VERSIONS)}"
        )

    def _discover(self, version: str, within_s: float = math.inf) -> str:
        """Return the newest shared revision from one discovery request.

        Args:
            version: The revision the request carries.
            within_s: The time the caller has left.

        Returns:
            The newest revision the server and agent6 share.

        Raises:
            _LegacyPeerError: The answer is not a discovery result.
        """
        self.protocol_version = version
        timeout_s = min(self.startup_timeout_s, within_s)
        if self.http is None:
            # Silence is how an older stdio server answers; the official Python SDK waits 10 s.
            timeout_s = min(timeout_s, protocol.DISCOVER_WAIT_S)
        result = self._exchange("server/discover", {}, timeout_s=timeout_s)
        if not json_shape.is_object(result) or not json_shape.is_object(result.get("capabilities")):
            raise _LegacyPeerError(f"server {self.name!r} returned no discovery result")
        return self._select_version(result.get("supportedVersions"))

    def _negotiate(self) -> None:
        """Probe before falling back to a handshake on a legacy answer.

        Raises:
            MCPError: Restarting a peer that exited during the probe failed.
        """
        legacy = protocol.HANDSHAKE_VERSIONS[0]
        timed_out = False
        try:
            selected = self._probe()
        except MCPTimeoutError as exc:
            timed_out = True
            reason = (
                f"{exc}; trying initialize. Pin mcp.servers.{self.name}.protocol_version"
                " to skip the server/discover wait"
            )
            self.probe_notice = reason
            if self.logger is not None:
                self.logger(f"[mcp] {reason}")
        except _EndOfStreamError as exc:
            reason = str(exc)
            self._close_process()
            try:
                self._spawn()
            except MCPError as failed:
                raise MCPError(f"{reason}; restarting for initialize failed: {failed}") from failed
        except _LegacyPeerError as exc:
            reason = str(exc)
        else:
            if protocol.stateless(selected):
                self.protocol_version = selected
                return
            reason = f"server/discover listed handshake revision {selected}"
            legacy = selected
        self._fallback(legacy, reason, rediscover=timed_out)

    def _probe(self) -> str:
        """Return the shared revision, retrying one recognized version error.

        Returns:
            The newest shared revision, which may be a handshake revision.

        Raises:
            _LegacyPeerError: The reply did not identify a stateless server.
            _ResponseError: The server refused authorization or a stateless request.
        """
        version = protocol.PROTOCOL_VERSIONS[0]
        retried = False
        while True:
            try:
                return self._discover(version)
            except _ResponseError as exc:
                if exc.status == 401 or exc.code in (
                    protocol.HEADER_MISMATCH,
                    protocol.MISSING_CAPABILITY,
                ):
                    raise
                if exc.code != protocol.UNSUPPORTED_VERSION:
                    raise _LegacyPeerError(str(exc)) from exc
                version = self._select_version(exc.data.get("supported"))
                if not protocol.stateless(version):
                    return version
                if retried:
                    raise
                retried = True

    def _fallback(self, legacy: str, reason: str, *, rediscover: bool) -> None:
        """Try a handshake, preserving the probe's answer if both fail.

        Args:
            legacy: The handshake revision to request.
            reason: Why the probe settled no revision, kept in the error.
            rediscover: The probe timed out, so a server that refuses `initialize` may be a slow
                stateless one: it gets `server/discover` once more, whatever the error code.

        Raises:
            MCPError: Neither request established a protocol revision.
        """
        try:
            self._initialize(legacy)
        except MCPError as exc:
            failure = f"{reason}; initialize failed: {exc}"
            if (
                isinstance(exc, _ResponseError)
                and (rediscover or exc.code == protocol.UNSUPPORTED_VERSION)
                and exc.status != 401
            ):
                try:
                    version = (
                        protocol.PROTOCOL_VERSIONS[0]
                        if rediscover
                        else self._select_version(exc.data.get("supported"))
                    )
                    if protocol.stateless(version):
                        self.protocol_version = self._discover(version)
                        if protocol.stateless(self.protocol_version):
                            return
                except MCPError as retry:
                    raise MCPError(f"{failure}; server/discover failed: {retry}") from retry
            raise MCPError(failure) from exc

    @property
    def tools(self) -> tuple[MCPToolDescriptor, ...]:
        """The tools registered at the handshake."""
        return self._tools

    @property
    def skipped(self) -> tuple[MCPToolSkip, ...]:
        """The listed tools the handshake did not register, with why."""
        return self._skipped

    def call_tool(self, qualified_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Call one advertised tool, starting a replacement if the server exited.

        Args:
            qualified_name: The name the model called; one outside the registered set is
                refused before any request leaves agent6.
            arguments: The LLM's arguments, forwarded verbatim.

        Returns:
            The tools/call result, bounded.

        Raises:
            MCPError: The tool is not advertised, the server is not running, a restart gave the
                name to another tool, the call timed out, the tool reported an error, or the
                server was restarted under the call twice.
        """
        tool_name = ""  # the server tool the name stood for when the call began

        def same_tool() -> str:
            for tool in self._tools:
                if tool.qualified_name != qualified_name:
                    continue
                if tool_name and tool.tool_name != tool_name:
                    raise MCPError(
                        f"tool {qualified_name!r} stood for {tool_name!r} and stands for"
                        f" {tool.tool_name!r} since server {self.name!r} restarted;"
                        " the call was not sent"
                    )
                return tool.tool_name
            raise MCPError(f"server {self.name!r} did not advertise {qualified_name!r}")

        # Once more when another caller's timeout replaced the server under this call.
        started = False
        for _ in range(2):
            with self._restart_lock:
                tool_name = same_tool()
                if self._needs_start or (
                    self._proc is not None and self._proc.popen.poll() is not None
                ):
                    if started:
                        raise MCPError(f"server {self.name!r} is not running")
                    status = self._restart(self._generation)
                    if self._needs_start:
                        raise MCPError(f"server {self.name!r}: {status}")
                    started = True
                    tool_name = same_tool()
                if self._proc is None and self.http is None:
                    raise MCPError(f"server {self.name!r} is not running")
                generation = self._generation
            try:
                return self._call(tool_name, arguments)
            except MCPTimeoutError as exc:
                with self._restart_lock:
                    status = self._restart(generation, defer=started)
                raise MCPError(f"{exc}; {status}") from exc
            except MCPRestarted:
                continue
        raise MCPError(f"server {self.name!r} was restarted under tools/call twice; giving up")

    def _restart(self, generation: int, *, defer: bool = False) -> str:
        """Replace the process once per generation, under the caller's restart lock.

        A stdio server still busy with the call it never answered cannot take the next one.

        Args:
            generation: The generation the timed-out call ran under; a later one means another
                call already restarted the server.
            defer: This call already started one replacement; leave the next start to the next call.

        Returns:
            What happened, for the call's error.
        """
        if self._generation != generation:
            return "the server was already restarted by another call"
        self._generation += 1
        self.close()
        if defer:
            self._needs_start = True
            return "restart deferred until the next call"
        # PDEATHSIG ties a child to the thread that forked it, and this caller may be a
        # pool worker about to end: the spawn runs on a keeper thread that outlives it.
        release = threading.Event()
        spawned = threading.Event()
        failure: list[MCPError] = []

        def keep() -> None:
            try:
                self.start()
            except MCPError as exc:
                failure.append(exc)
            spawned.set()
            release.wait()

        self._keeper_release = release
        threading.Thread(target=keep, name=f"mcp-keeper[{self.name}]", daemon=True).start()
        spawned.wait()
        if failure:
            self._needs_start = True
            return f"restarting it failed ({failure[0]})"
        return "the server was restarted"

    def _call(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Send one tools/call.

        Args:
            tool_name: The name the server advertised.
            arguments: The LLM's arguments, forwarded verbatim.

        Returns:
            The result, bounded.

        Raises:
            _ResponseError: The server refused the call.
            MCPError: The result is not a dict, or the tool reported an error.
        """
        result = self._call_result(tool_name, arguments)
        if not json_shape.is_object(result):
            raise MCPError(f"server {self.name!r} tools/call returned non-dict result")
        if result.get("isError") is True:
            # The spec reports a tool failure as a successful result with isError=true.
            text = " ".join(_content_texts(result.get("content")))
            detail = _bounded_inline_text(self.redactor.text(text).strip()) or "(no detail)"
            raise MCPError(f"server {self.name!r} tool {tool_name!r} reported error: {detail}")
        return _bounded_result(self.redactor.clean(result))

    def _call_result(self, tool_name: str, arguments: dict[str, object]) -> object:
        """Return the final result, sharing one deadline across all continuation requests.

        Args:
            tool_name: The name the server advertised.
            arguments: The LLM's arguments, forwarded verbatim.

        Returns:
            The first result that is not an `input_required` continuation, unvalidated.

        Raises:
            _ResponseError: The server refused the call.
            MCPError: The tool disappeared or the server kept returning more state.
        """
        params: dict[str, object] = {"name": tool_name, "arguments": arguments}
        deadline = time.monotonic() + self.call_timeout_s
        retries = 0
        refreshed = False
        while True:
            try:
                left = self._left(deadline, "tools/call", self.call_timeout_s)
                result = self._request("tools/call", params, timeout_s=left)
            except _ResponseError as exc:
                if (
                    refreshed
                    or exc.code != protocol.HEADER_MISMATCH
                    or exc.status == 401
                    or self.http is None
                    or not protocol.stateless(self.protocol_version)
                ):
                    raise
                self._refresh_tools(deadline)
                if not any(d.tool_name == tool_name for d in self._tools):
                    raise MCPError(f"server {self.name!r} no longer offers {tool_name!r}") from exc
                refreshed = True
                continue
            if not isinstance(result, _CallState):
                return result
            if retries == _MAX_STATE_RETRIES:
                raise MCPError(
                    f"server {self.name!r} still returned input_required after {retries} retries"
                )
            params["requestState"] = result.value
            retries += 1

    def close(self) -> frozenset[int]:
        """Shut the server down; idempotent, never raises.

        An HTTP server is the operator's and is not stopped; each request already closed its
        connection.

        Returns:
            The pids the escapee sweep of this and every earlier close could not kill.
        """
        self._needs_start = False
        if self._keeper_release is not None:
            self._keeper_release.set()
            self._keeper_release = None
        return self._close_process()

    def _close_process(self) -> frozenset[int]:
        """Return the survivors after closing the pipes and reaping the old process."""
        self._reader_stop.set()
        if self._outbox is not None:
            self._outbox.put(None)
            self._outbox = None
        proc = self._proc
        self._proc = None
        if proc is None:
            return frozenset(self._survivors)
        try:
            # The handle takes the process group down and sweeps the setsid escapees.
            self._survivors |= proc.close()
            return frozenset(self._survivors)
        finally:
            # A thread blocked on a request must not hang on a server this teardown killed.
            with self._pending_cv:
                self._pending_cv.notify_all()

    def _allocate_id(self) -> int:
        """Return the next request id."""
        with self._id_lock:
            req_id = self._next_id
            self._next_id += 1
            return req_id

    def _pin_refused(self, supported: object) -> MCPError:
        """Return the setting that refused to negotiate and the server's advertised revisions."""
        listed = ", ".join(supported) if _is_version_list(supported) else "(not listed)"
        listed = _bounded_inline_text(self.redactor.text(listed)) or "(none)"
        return MCPError(
            f"mcp.servers.{self.name}.protocol_version = {self.version_setting!r} refused;"
            f" server {self.name!r} speaks {listed}"
        )

    def _initialize(self, requested: str, within_s: float = math.inf) -> None:
        """Run `initialize` and `notifications/initialized`, agreeing on a protocol version.

        Args:
            requested: The handshake revision to request.
            within_s: The time the caller has left; both messages share the smaller of it and
                `startup_timeout_s`.

        Raises:
            MCPError: A request failed or ran out of time, or the server answered a version
                agent6 does not speak.
        """
        timeout_s = min(self.startup_timeout_s, within_s)
        deadline = time.monotonic() + timeout_s
        self.protocol_version = ""
        self._handshake_finished = False
        if self.http is not None:
            self.http.session_id = ""
        init = self._exchange(
            "initialize",
            {
                "protocolVersion": requested,
                "capabilities": {},
                "clientInfo": protocol.client_info(),
            },
            timeout_s=timeout_s,
        )
        if not json_shape.is_object(init):
            raise MCPError(f"server {self.name!r} returned non-dict initialize result")
        version = init.get("protocolVersion")
        if self.version_setting not in ("auto", version):
            raise self._pin_refused([version])
        if version not in protocol.HANDSHAKE_VERSIONS:
            answered = (
                f"protocol version {self._quoted(version)}"
                if isinstance(version, str)
                else "a protocol version that is not a string"
            )
            raise MCPError(
                f"server {self.name!r} answered {answered};"
                f" agent6 speaks {', '.join(protocol.HANDSHAKE_VERSIONS)}"
            )
        self.protocol_version = version
        self._send_one_way(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            timeout_s=self._left(deadline, "initialize", timeout_s),
        )
        self._handshake_finished = True

    def _left(self, deadline: float, method: str, timeout_s: float) -> float:
        """Return the seconds left of a request's `timeout_s`, which ends at `deadline`.

        Args:
            deadline: The `time.monotonic()` reading at which the request times out.
            method: The request's method, named in the error.
            timeout_s: The request's timeout, named in the error.

        Returns:
            The seconds left.

        Raises:
            MCPError: None are left.
        """
        left = deadline - time.monotonic()
        if left <= 0:
            raise MCPError(f"server {self.name!r} did not answer {method} within {timeout_s:g}s")
        return left

    def _request(
        self,
        method: str,
        params: dict[str, object],
        *,
        timeout_s: float,
    ) -> object:
        """Send one request and wait for its response.

        Args:
            method: The JSON-RPC method.
            params: The parameters.
            timeout_s: How long to wait.

        Returns:
            The response's `result`.

        Raises:
            _ResponseError: The peer refused the request.
            MCPTimeoutError: No response arrived in time.
            MCPRestarted: Another caller replaced the server while this request was in flight.
            MCPError: The server died, sent no or someone else's response, or returned an error.
        """
        deadline = time.monotonic() + timeout_s
        legacy = (
            self.version_setting
            if self.version_setting != "auto"
            else protocol.HANDSHAKE_VERSIONS[0]
        )
        if (
            self.http is not None
            and not protocol.stateless(self.protocol_version)
            and not self._handshake_finished
        ):
            self._initialize(legacy, self._left(deadline, method, timeout_s))
        try:
            return self._exchange(method, params, timeout_s=self._left(deadline, method, timeout_s))
        except mcp_http.MCPSessionExpiredError:
            self._initialize(legacy, self._left(deadline, method, timeout_s))
        except _ResponseError as exc:
            if exc.code != protocol.UNSUPPORTED_VERSION or exc.status == 401:
                raise
            selected = self._select_version(exc.data.get("supported"))
            if protocol.stateless(selected):
                selected = self._discover(selected, self._left(deadline, method, timeout_s))
            if protocol.stateless(selected):
                self.protocol_version = selected
            else:
                self._initialize(selected, self._left(deadline, method, timeout_s))
        try:
            return self._exchange(method, params, timeout_s=self._left(deadline, method, timeout_s))
        except mcp_http.MCPSessionExpiredError as exc:
            raise self._http_error(exc) from exc

    def _exchange(self, method: str, params: dict[str, object], *, timeout_s: float) -> object:
        """Return the result of one request under a fresh id, without retrying.

        Args:
            method: The JSON-RPC method.
            params: The parameters, without the stateless metadata.
            timeout_s: How long to wait.

        Returns:
            The response's `result`; a `_CallState` for a stateless `input_required` tool call.

        Raises:
            MCPError: The answer is missing, mismatched or not supported.
            MCPSessionExpiredError: The session expired.
        """
        version = self.protocol_version
        stateless = protocol.stateless(version)
        req_id = self._allocate_id()
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": {**params, "_meta": protocol.metadata(version)} if stateless else params,
        }
        status = None
        if self.http is None:
            response = self._stdio_response(payload, req_id, method, timeout_s)
        else:
            try:
                response = self.http.send(
                    payload,
                    protocol_version=version,
                    marks=next(
                        (d.header_marks for d in self._tools if d.tool_name == params.get("name")),
                        (),
                    )
                    if method == "tools/call"
                    else (),
                    timeout_s=timeout_s,
                    on_message=None if stateless else self._answer_server,
                )
            except mcp_http.MCPSessionExpiredError:
                raise
            except mcp_http.MCPHttpError as exc:
                if exc.rpc_error is None:
                    raise self._http_error(exc) from exc
                status = exc.status
                response = {"id": req_id, "error": exc.rpc_error}
            if response is None:
                raise MCPError(f"server {self.name!r} sent no response to {method}")
            reply_id = response.get("id")
            if type(reply_id) is not int or reply_id != req_id:
                # Only an integer is shown: any other id could carry a secret the peer echoes.
                shown = (
                    f"to id {reply_id}"
                    if type(reply_id) is int
                    else f"whose id is {_JSON_TYPES[type(reply_id)]}"
                )
                raise MCPError(
                    f"server {self.name!r} answered {method} with a response {shown},"
                    f" not to {req_id}"
                )
        error = response.get("error")
        if (
            self.version_setting != "auto"
            and status != 401
            and json_shape.is_object(error)
            and error.get("code") == protocol.UNSUPPORTED_VERSION
        ):
            data = error.get("data")
            raise self._pin_refused(data.get("supported") if json_shape.is_object(data) else None)
        result = _result_of(
            response, name=self.name, method=method, redact=self.redactor, status=status
        )
        if (
            stateless
            and json_shape.is_object(result)
            and result.get("resultType", "complete") != "complete"
        ):
            if method == "tools/call" and result["resultType"] == "input_required":
                return _continuation(self.name, result)
            kind = result["resultType"]
            named = (
                f"unsupported resultType {self._quoted(kind)}"
                if isinstance(kind, str)
                else "a resultType that is not a string"
            )
            raise MCPError(f"server {self.name!r} {method} returned {named}")
        return result

    def _stdio_response(
        self, payload: dict[str, Any], req_id: int, method: str, timeout_s: float
    ) -> dict[str, object]:
        """Return the stdio response for this id.

        Args:
            payload: The request.
            req_id: The request's id, which the response must carry.
            method: The request's method, for the error.
            timeout_s: How long to wait.

        Returns:
            The response message.

        Raises:
            MCPRestarted: Another call replaced the process.
            MCPTimeoutError: The deadline passed.
            _EndOfStreamError: The server closed stdout.
        """
        generation = self._generation
        outbox = self._outbox
        with self._pending_cv:
            self._pending[req_id] = None
            drops_before = self._last_dropped_line[0]
        try:
            self._queue_line(payload)
            deadline = time.monotonic() + timeout_s
            with self._pending_cv:
                while (response := self._pending[req_id]) is None:
                    if self._generation != generation:
                        raise MCPRestarted(f"server {self.name!r} was restarted under {method}")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        # Never cancel initialize, or enqueue an old id on a replacement process.
                        if method != "initialize" and outbox is not None:
                            outbox.put(
                                {
                                    "jsonrpc": "2.0",
                                    "method": "notifications/cancelled",
                                    "params": {"requestId": req_id},
                                }
                            )
                        # A server that logs its reason then waits on stdin would read as a timeout.
                        said = self._stderr_tail()
                        detail = f": {said}" if said else ""
                        drops, reason = self._last_dropped_line
                        if drops != drops_before:
                            detail += f"; {reason}"
                        raise MCPTimeoutError(
                            f"server {self.name!r} timed out after"
                            f" {timeout_s:.1f}s on {method}{detail}"
                        )
                    # A server that crashed mid-call would otherwise cost the full timeout.
                    if self._reader is not None and not self._reader.is_alive():
                        said = self._stderr_tail(settle=True)
                        detail = f": {said}" if said else ""
                        raise _EndOfStreamError(
                            f"server {self.name!r} died before responding to {method}{detail}"
                        )
                    self._pending_cv.wait(timeout=min(remaining, 0.25))
        finally:
            with self._pending_cv:
                self._pending.pop(req_id, None)
        return response

    def _send_one_way(self, message: dict[str, Any], *, timeout_s: float) -> None:
        """Send a message that gets no response: a notification, or an answer to the server.

        Args:
            message: The JSON-RPC message.
            timeout_s: How long an HTTP send may take.

        Raises:
            MCPError: The transport failed.
        """
        if self.http is not None:
            try:
                self.http.send(message, timeout_s=timeout_s, protocol_version=self.protocol_version)
            except mcp_http.MCPHttpError as exc:
                raise self._http_error(exc) from exc
            return
        self._queue_line(message)

    def _answer_server(self, message: dict[str, object], timeout_s: float) -> None:
        """Answer a request an HTTP server sent before its response; drop a notification.

        Args:
            message: A JSON-RPC message carrying a `method`.
            timeout_s: What is left of the request that carried it, so answers never stretch a
                call past its timeout.

        Raises:
            MCPError: The answer could not be sent.
        """
        if (reply := _reply_to(message)) is not None:
            self._send_one_way(reply, timeout_s=timeout_s)

    def _http_error(self, exc: mcp_http.MCPHttpError) -> MCPError:
        """Return a transport failure as the MCPError every caller handles, its text redacted."""
        text = self.redactor.text(str(exc))
        if exc.status is not None and 400 <= exc.status < 500:
            return _ResponseError(text, code=None, data=None, status=exc.status)
        return MCPError(text)

    def _queue_line(self, obj: dict[str, Any]) -> None:
        """Queue one JSON-RPC message for the server's stdin.

        Args:
            obj: The message.

        Raises:
            MCPError: The server is HTTP, or gone.
        """
        if self.http is not None:
            raise MCPError(f"server {self.name!r} is HTTP; _queue_line is the stdio path")
        outbox = self._outbox
        if outbox is None:
            raise MCPError(f"server {self.name!r} is not writable (process gone)")
        outbox.put(obj)

    def _note_dropped_line(self, proc: jail.JailedProcess, reason: str) -> None:
        """Keep the last drop from this process for requests that time out waiting on it."""
        with self._pending_cv:
            if proc is self._proc:
                self._last_dropped_line = self._last_dropped_line[0] + 1, reason

    def _read_loop(self) -> None:
        """Publish each response line into its pending slot until EOF or stop."""
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        stream = proc.stdout
        outbox = self._outbox
        while not self._reader_stop.is_set():
            try:
                # Bounded: an unbounded readline() would buffer a multi-GiB line before any check.
                raw = stream.readline(_MAX_LINE_BYTES + 1)
            except (OSError, ValueError):
                break
            if not raw:
                break  # EOF
            if len(raw) > _MAX_LINE_BYTES:
                self._note_dropped_line(
                    proc,
                    f"the server sent a line over {_MAX_LINE_BYTES >> 20} MiB, which agent6"
                    " dropped",
                )
                # The rest of the line is drained in bounded chunks and the payload dropped.
                while raw and not raw.endswith(b"\n"):
                    raw = stream.readline(_MAX_LINE_BYTES + 1)
                continue
            try:
                msg: object = json_input.loads(raw.decode("utf-8", errors="replace"))
            except json.JSONDecodeError as exc:
                reason = _bounded_inline_text(self.redactor.text(str(exc)))
                self._note_dropped_line(
                    proc, f"the server's last line was not valid JSON: {reason}"
                )
                continue
            # A 2025-03-26 server may send a batch: an array of messages on one line.
            replies = [
                reply
                for one in (msg if json_shape.is_array(msg) else [msg])
                if json_shape.is_object(one) and (reply := self._take(one)) is not None
            ]
            # Only that revision answers with one array; past 64 answers it is dropped, as a full
            # queue drops an answer.
            if json_shape.is_array(msg) and self.protocol_version == protocol.BATCH_VERSION:
                answers = [replies] if 0 < len(replies) <= _MAX_QUEUED_ANSWERS else []
            else:
                answers = replies
            for answer in answers:
                if outbox is not None and outbox.qsize() < _MAX_QUEUED_ANSWERS:
                    outbox.put(answer)

    def _take(self, msg: dict[str, object]) -> dict[str, object] | None:
        """Publish the response to one of ours, or return the answer to the server's request.

        Args:
            msg: One message the server sent.

        Returns:
            agent6's answer; None for a response, a notification or an id it does not echo.
        """
        if "method" in msg:
            # The server's own request, whose id can collide with one of ours, or a
            # notification, which gets no answer.
            return None if protocol.stateless(self.protocol_version) else _reply_to(msg)
        req_id = msg.get("id")
        if type(req_id) is int:
            with self._pending_cv:
                if req_id in self._pending and self._pending[req_id] is None:
                    self._pending[req_id] = msg
                    self._pending_cv.notify_all()


@dataclasses.dataclass
class MCPManager:
    """The MCP servers of one run, closed by the lifecycle that built it.

    Attributes:
        failures: The servers that failed during startup, in roster order.
        networks: The network each started server got, by name: the resolved word,
            `unconfined`, or `remote (not jailed)` for a `url` server.
    """

    _servers: dict[str, _MCPServer] = dataclasses.field(default_factory=dict)
    _roster: dict[str, MCPServerSpec] = dataclasses.field(default_factory=dict)
    # A failed start's survivors, handed back by the next close.
    _survivors: set[int] = dataclasses.field(default_factory=set)
    failures: tuple[MCPStartFailure, ...] = ()
    networks: dict[str, str] = dataclasses.field(default_factory=dict)

    @classmethod
    def start(
        cls,
        configs: Iterable[MCPServerSpec],
        *,
        logger: Callable[[str], None] | None = None,
        session_net: jail.SessionNetwork | None = None,
    ) -> MCPManager:
        """Start every configured server, recording the ones that fail.

        Args:
            configs: One spec per server, so a caller can build one without the config
                validator.
            logger: Takes one line per server started or failed.
            session_net: The run's session network, for a policy that joins it.

        Returns:
            The manager.

        Raises:
            MCPError: Two servers share a name.
        """
        mgr = cls()
        failures: list[MCPStartFailure] = []
        for spec in configs:
            name = spec.name
            if name in mgr._servers:
                raise MCPError(f"duplicate MCP server name {name!r}")
            srv = _MCPServer(
                name=name,
                command=spec.command,
                startup_timeout_s=spec.startup_timeout_s,
                call_timeout_s=spec.call_timeout_s,
                pass_env=spec.pass_env,
                http=spec.http,
                policy=spec.policy,
                session_net=session_net,
                logger=logger,
                version_setting=spec.protocol_version,
                _private=redaction.EMPTY.including(
                    (*spec.env_values, *redaction.arguments(spec.command))
                )
                if spec.origin == "editor"
                else redaction.EMPTY,
            )
            try:
                srv.start()
            except MCPError as exc:
                # Recorded and skipped; the caller turns the record into a journal event.
                failures.append(MCPStartFailure(name=name, error=str(exc)))
                if logger is not None:
                    logger(f"[mcp] failed to start {name!r}: {exc}")
                mgr._survivors |= srv.close()
                continue
            mgr._servers[name] = srv
            mgr._roster[name] = spec
            mgr.networks[name] = (
                "remote (not jailed)"
                if srv.http is not None
                else "unconfined"
                if srv.policy is None
                else srv.policy.network
            )
            if logger is not None:
                logger(
                    f"[mcp] started {name!r} ({tool_count(len(srv.tools))},"
                    f" protocol {srv.protocol_version}, network: {mgr.networks[name]},"
                    f" source: {spec.origin})"
                )
                for line in skip_notices(srv.skipped):
                    logger(f"[mcp] {line}")
        mgr.failures = tuple(failures)
        return mgr

    def server_spec(self, name: str) -> MCPServerSpec | None:
        """Return the spec the running server started with, never one for a failed start."""
        return self._roster.get(name)

    def protocol_version(self, name: str) -> str:
        """Return the revision in use by a started server."""
        return self._servers[name].protocol_version

    def probe_notice(self, name: str) -> str:
        """Return the notice for a stdio probe that waited out its timeout."""
        return self._servers[name].probe_notice

    def descriptors(self) -> tuple[MCPToolDescriptor, ...]:
        """Return every started server's tools."""
        out: list[MCPToolDescriptor] = []
        for srv in self._servers.values():
            out.extend(srv.tools)
        return tuple(out)

    def skipped(self) -> dict[str, tuple[MCPToolSkip, ...]]:
        """Return each started server's listed tools that it did not register, with why."""
        return {name: srv.skipped for name, srv in self._servers.items() if srv.skipped}

    def call(self, qualified_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Route a qualified tool name to its server and call the tool.

        Args:
            qualified_name: The `mcp__<server>__<tool>` name.
            arguments: The LLM's arguments.

        Returns:
            The tools/call result, bounded.

        Raises:
            MCPError: The name is malformed, the server is unknown, or the call failed.
        """
        server_name = server_of(qualified_name)
        srv = self._servers.get(server_name)
        if srv is None:
            raise MCPError(f"unknown MCP server: {server_name!r}")
        return srv.call_tool(qualified_name, arguments)

    def close(self) -> frozenset[int]:
        """Close every server.

        Returns:
            The pids the sweeps could not kill, a failed start's included, reported once.
        """
        for srv in self._servers.values():
            self._survivors |= srv.close()
        self._servers.clear()
        self._roster.clear()
        out = frozenset(self._survivors)
        self._survivors.clear()
        return out
