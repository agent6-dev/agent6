# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Exchange JSON-RPC messages with one MCP server over stdio or HTTP."""

from __future__ import annotations

import contextlib
import functools
import json
import queue
import subprocess
import time
from typing import IO, TYPE_CHECKING, Any

from agent6 import json_input, json_shape, portable
from agent6.mcp import protocol
from agent6.tools import mcp_http, mcp_rpc

if TYPE_CHECKING:
    from agent6.sandbox import jail
    from agent6.tools import mcp_client

# A longer line is a protocol error and is dropped; 8 MiB covers a tools/list of dozens of tools.
MAX_LINE_BYTES = 8 * 1024 * 1024
# At this many messages waiting, a stdio server has stopped reading: its request is dropped.
MAX_QUEUED_ANSWERS = 64


# The JSON type of a parsed value other than an integer, for a diagnostic that cannot show it.
JSON_TYPES: dict[type, str] = {
    bool: "a boolean",
    dict: "an object",
    list: "an array",
    str: "a string",
    type(None): "null",
}


# A stdio server's stdin queue: a message, a 2025-03-26 array of answers, or None to stop.
type Outbox = queue.SimpleQueue[dict[str, Any] | list[dict[str, Any]] | None]


def write_outbox(stdin: IO[bytes], outbox: Outbox) -> None:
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


def quoted(server: mcp_client._MCPServer, text: str) -> str:
    """Return a peer's string redacted, then quoted and bounded.

    Quoting first escapes a backslash or a newline, which a credential then no longer matches.

    Args:
        server: The running server.
        text: A string the peer sent.

    Returns:
        The string to show.
    """
    return mcp_rpc.bounded_inline_text(repr(server.redactor.text(text)))


def stderr_tail(server: mcp_client._MCPServer, *, limit: int = 400) -> str:
    """Return complete stderr lines, filtering private values before the display cut."""
    # Check before the snapshot: the drainer can finish between the two reads.
    live = server.stderr_reader is not None and server.stderr_reader.is_alive()
    raw = b"".join(server.errors)
    if not raw:
        return ""
    start = len(raw) - portable.STDERR_KEEP_BYTES
    clipped = start > 0
    if start > 0:
        partial = raw[start - 1] != ord("\n")
        raw = raw[start:]
        if partial:
            raw = raw.partition(b"\n")[2]
    if live and not raw.endswith(b"\n"):
        clipped = True
        raw = raw.rpartition(b"\n")[0]
    text = server.private.text(raw.decode(errors="replace")).strip()
    if len(text) > limit:
        clipped = True
        start = len(text) - limit
        text = text[start:] if text[start - 1] == "\n" else text[start:].partition("\n")[2]
    # Even a complete last line can be the first half of a value while the pipe is open.
    if (clipped or live) and any("\n" in v or "\r" in v for v in server.private.values):
        reason = "the capture was clipped" if clipped else "the stream is still open"
        return f"stderr withheld: {reason} and a private value spans lines"
    return f"[agent6: stderr clipped]\n{text}".rstrip() if clipped else text


def _failure_detail(server: mcp_client._MCPServer, *, settle: bool) -> str:
    """Return the exit code when available and any stderr, even on a timeout."""
    proc = server.proc
    if settle:
        if proc is not None:
            # A server can close stdout without exiting.
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.popen.wait(timeout=0.1)
        if server.stderr_reader is not None:
            server.stderr_reader.join(timeout=0.1)
    code = proc.popen.poll() if proc is not None else None
    status = f" (exit code {code})" if code is not None else ""
    said = stderr_tail(server)
    return f"{status}: {said}" if said else status


def allocate_id(server: mcp_client._MCPServer) -> int:
    """Return the next request id."""
    with server.id_lock:
        req_id = server.next_id
        server.next_id += 1
        return req_id


def pin_refused(server: mcp_client._MCPServer, supported: object) -> mcp_rpc.MCPError:
    """Return the setting that refused to negotiate and the server's advertised revisions."""
    listed = ", ".join(supported) if mcp_rpc.is_version_list(supported) else "(not listed)"
    listed = mcp_rpc.bounded_inline_text(server.redactor.text(listed)) or "(none)"
    return mcp_rpc.MCPError(
        f"mcp.servers.{server.name}.protocol_version = {server.version_setting!r} refused;"
        f" server {server.name!r} speaks {listed}"
    )


def left(server: mcp_client._MCPServer, deadline: float, method: str, timeout_s: float) -> float:
    """Return the seconds left of a request's `timeout_s`, which ends at `deadline`.

    Args:
        server: The running server.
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
        raise mcp_rpc.MCPError(
            f"server {server.name!r} did not answer {method} within {timeout_s:g}s"
        )
    return left


def exchange(
    server: mcp_client._MCPServer, method: str, params: dict[str, object], *, timeout_s: float
) -> object:
    """Return the result of one request under a fresh id, without retrying.

    Args:
        server: The running server.
        method: The JSON-RPC method.
        params: The parameters, without the stateless metadata.
        timeout_s: How long to wait.

    Returns:
        The response's `result`; a `CallState` for a stateless `input_required` tool call.

    Raises:
        MCPError: The answer is missing, mismatched or not supported.
        MCPSessionExpiredError: The session expired.
    """  # noqa: DOC501  # `http_error` and `pin_refused` build MCPError instances
    version = server.protocol_version
    stateless = protocol.stateless(version)
    req_id = allocate_id(server)
    payload = {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": method,
        "params": {**params, "_meta": protocol.metadata(version)} if stateless else params,
    }
    status = None
    if server.http is None:
        response = stdio_response(server, payload, req_id, method, timeout_s)
    else:
        try:
            response = server.http.send(
                payload,
                protocol_version=version,
                marks=next(
                    (d.header_marks for d in server.tools if d.tool_name == params.get("name")),
                    (),
                )
                if method == "tools/call"
                else (),
                timeout_s=timeout_s,
                on_message=None if stateless else functools.partial(answer_server, server),
            )
        except mcp_http.MCPSessionExpiredError:
            raise
        except mcp_http.MCPHttpError as exc:
            if exc.rpc_error is None:
                raise http_error(server, exc) from exc
            status = exc.status
            response = {"id": req_id, "error": exc.rpc_error}
        if response is None:
            raise mcp_rpc.MCPError(f"server {server.name!r} sent no response to {method}")
        reply_id = response.get("id")
        if type(reply_id) is not int or reply_id != req_id:
            # Only an integer is shown: any other id could carry a secret the peer echoes.
            shown = (
                f"to id {server.redactor.clean(reply_id)}"
                if type(reply_id) is int
                else f"whose id is {JSON_TYPES.get(type(reply_id), 'a number')}"
            )
            raise mcp_rpc.MCPError(
                f"server {server.name!r} answered {method} with a response {shown}, not to {req_id}"
            )
    error = response.get("error")
    if (
        server.version_setting != "auto"
        and status != 401
        and json_shape.is_object(error)
        and error.get("code") == protocol.UNSUPPORTED_VERSION
    ):
        data = error.get("data")
        raise pin_refused(server, data.get("supported") if json_shape.is_object(data) else None)
    result = mcp_rpc.result_of(
        response, name=server.name, method=method, redact=server.redactor, status=status
    )
    if (
        stateless
        and json_shape.is_object(result)
        and result.get("resultType", "complete") != "complete"
    ):
        if method == "tools/call" and result["resultType"] == "input_required":
            return mcp_rpc.continuation(server.name, result)
        kind = result["resultType"]
        named = (
            f"unsupported resultType {quoted(server, kind)}"
            if isinstance(kind, str)
            else "a resultType that is not a string"
        )
        raise mcp_rpc.MCPError(f"server {server.name!r} {method} returned {named}")
    return result


def stdio_response(
    server: mcp_client._MCPServer,
    payload: dict[str, Any],
    req_id: int,
    method: str,
    timeout_s: float,
) -> dict[str, object]:
    """Return the stdio response for this id.

    Args:
        server: The running server.
        payload: The request.
        req_id: The request's id, which the response must carry.
        method: The request's method, for the error.
        timeout_s: How long to wait.

    Returns:
        The response message.

    Raises:
        MCPRestarted: Another call replaced the process.
        MCPTimeoutError: The deadline passed.
        EndOfStreamError: The server closed stdout.
    """
    generation = server.generation
    outbox = server.outbox
    with server.pending_cv:
        server.pending[req_id] = None
        drops_before = server.last_dropped_line[0]
    try:
        queue_line(server, payload)
        deadline = time.monotonic() + timeout_s
        with server.pending_cv:
            while (response := server.pending[req_id]) is None:
                if server.generation != generation:
                    raise mcp_rpc.MCPRestarted(
                        f"server {server.name!r} was restarted under {method}"
                    )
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
                    detail = _failure_detail(server, settle=False)
                    drops, reason = server.last_dropped_line
                    if drops != drops_before:
                        detail += f"; {reason}"
                    raise mcp_rpc.MCPTimeoutError(
                        f"server {server.name!r} timed out after"
                        f" {timeout_s:.1f}s on {method}{detail}"
                    )
                # A server that crashed mid-call would otherwise cost the full timeout.
                if server.reader is not None and not server.reader.is_alive():
                    detail = _failure_detail(server, settle=True)
                    raise mcp_rpc.EndOfStreamError(
                        f"server {server.name!r} died before responding to {method}{detail}"
                    )
                server.pending_cv.wait(timeout=min(remaining, 0.25))
    finally:
        with server.pending_cv:
            server.pending.pop(req_id, None)
    return response


def send_one_way(
    server: mcp_client._MCPServer, message: dict[str, Any], *, timeout_s: float
) -> None:
    """Send a message that gets no response: a notification, or an answer to the server.

    Args:
        server: The running server.
        message: The JSON-RPC message.
        timeout_s: How long an HTTP send may take.

    Raises:
        MCPError: The transport failed.
    """  # noqa: DOC501  # `http_error` builds the MCPError named above
    if server.http is not None:
        try:
            server.http.send(message, timeout_s=timeout_s, protocol_version=server.protocol_version)
        except mcp_http.MCPHttpError as exc:
            raise http_error(server, exc) from exc
        return
    queue_line(server, message)


def answer_server(
    server: mcp_client._MCPServer, message: dict[str, object], timeout_s: float
) -> None:
    """Answer a request an HTTP server sent before its response; drop a notification.

    Args:
        server: The running server.
        message: A JSON-RPC message carrying a `method`.
        timeout_s: What is left of the request that carried it, so answers never stretch a
            call past its timeout.

    Raises:
        MCPError: The answer could not be sent.
    """
    if (reply := mcp_rpc.reply_to(message)) is not None:
        send_one_way(server, reply, timeout_s=timeout_s)


def http_error(server: mcp_client._MCPServer, exc: mcp_http.MCPHttpError) -> mcp_rpc.MCPError:
    """Return a transport failure as the MCPError every caller handles, its text redacted."""
    # The transport already filtered the body or challenge before adding the HTTP status.
    text = str(exc) if exc.status is not None else server.redactor.text(str(exc))
    if exc.status is not None and 400 <= exc.status < 500:
        return mcp_rpc.ResponseError(text, code=None, data=None, status=exc.status)
    return mcp_rpc.MCPError(text)


def queue_line(server: mcp_client._MCPServer, obj: dict[str, Any]) -> None:
    """Queue one JSON-RPC message for the server's stdin.

    Args:
        server: The running server.
        obj: The message.

    Raises:
        MCPError: The server is HTTP, or gone.
    """
    if server.http is not None:
        raise mcp_rpc.MCPError(f"server {server.name!r} is HTTP; queue_line is the stdio path")
    outbox = server.outbox
    if outbox is None:
        raise mcp_rpc.MCPError(f"server {server.name!r} is not writable (process gone)")
    outbox.put(obj)


def note_dropped_line(server: mcp_client._MCPServer, proc: jail.JailedProcess, reason: str) -> None:
    """Keep the last drop from this process for requests that time out waiting on it."""
    with server.pending_cv:
        if proc is server.proc:
            server.last_dropped_line = server.last_dropped_line[0] + 1, reason


def read_loop(server: mcp_client._MCPServer) -> None:
    """Publish each response line into its pending slot until EOF or stop."""
    proc = server.proc
    if proc is None or proc.stdout is None:
        return
    stream = proc.stdout
    outbox = server.outbox
    while not server.reader_stop.is_set():
        try:
            # Bounded: an unbounded readline() would buffer a multi-GiB line before any check.
            raw = stream.readline(MAX_LINE_BYTES + 1)
        except (OSError, ValueError):
            break
        if not raw:
            break  # EOF
        if len(raw) > MAX_LINE_BYTES:
            note_dropped_line(
                server,
                proc,
                f"the server sent a line over {MAX_LINE_BYTES >> 20} MiB, which agent6 dropped",
            )
            # The rest of the line is drained in bounded chunks and the payload dropped.
            while raw and not raw.endswith(b"\n"):
                raw = stream.readline(MAX_LINE_BYTES + 1)
            continue
        try:
            msg: object = json_input.loads(
                raw.decode("utf-8", errors="replace"), preserve_number_text=True
            )
        except json.JSONDecodeError as exc:
            reason = mcp_rpc.bounded_inline_text(server.redactor.text(str(exc)))
            note_dropped_line(server, proc, f"the server's last line was not valid JSON: {reason}")
            continue
        # A 2025-03-26 server may send a batch: an array of messages on one line.
        replies = [
            reply
            for one in (msg if json_shape.is_array(msg) else [msg])
            if json_shape.is_object(one) and (reply := take(server, one)) is not None
        ]
        # Only that revision answers with one array; past 64 answers it is dropped, as a full
        # queue drops an answer.
        if json_shape.is_array(msg) and server.protocol_version == protocol.BATCH_VERSION:
            answers = [replies] if 0 < len(replies) <= MAX_QUEUED_ANSWERS else []
        else:
            answers = replies
        for answer in answers:
            if outbox is not None and outbox.qsize() < MAX_QUEUED_ANSWERS:
                outbox.put(answer)


def take(server: mcp_client._MCPServer, msg: dict[str, object]) -> dict[str, object] | None:
    """Publish the response to one of ours, or return the answer to the server's request.

    Args:
        server: The running server.
        msg: One message the server sent.

    Returns:
        agent6's answer; None for a response, a notification or an id it does not echo.
    """
    if "method" in msg:
        # The server's own request, whose id can collide with one of ours, or a
        # notification, which gets no answer.
        return None if protocol.stateless(server.protocol_version) else mcp_rpc.reply_to(msg)
    req_id = msg.get("id")
    if type(req_id) is int:
        with server.pending_cv:
            if req_id in server.pending and server.pending[req_id] is None:
                server.pending[req_id] = msg
                server.pending_cv.notify_all()
