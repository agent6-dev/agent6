# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Negotiate the MCP protocol and retry requests after a version or session change."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

from agent6 import json_shape
from agent6.mcp import protocol
from agent6.tools import mcp_http, mcp_rpc, mcp_wire

if TYPE_CHECKING:
    from agent6.tools import mcp_client


def select_version(server: mcp_client._MCPServer, supported: object) -> str:
    """Return the newest shared revision.

    Args:
        server: The running server.
        supported: The revisions the server listed, unvalidated.

    Returns:
        The first revision of `protocol.PROTOCOL_VERSIONS` the server lists.

    Raises:
        LegacyPeerError: The server did not list revisions.
        MCPError: No revision is shared.
    """
    if not mcp_rpc.is_version_list(supported):
        raise mcp_rpc.LegacyPeerError(f"server {server.name!r} did not list supported revisions")
    for version in protocol.PROTOCOL_VERSIONS:
        if version in supported:
            return version
    listed = mcp_rpc.bounded_inline_text(server.redactor.text(", ".join(supported))) or "(none)"
    raise mcp_rpc.MCPError(
        f"server {server.name!r} speaks {listed};"
        f" agent6 speaks {', '.join(protocol.PROTOCOL_VERSIONS)}"
    )


def discover(server: mcp_client._MCPServer, version: str, within_s: float = math.inf) -> str:
    """Return the newest shared revision from one discovery request.

    Args:
        server: The running server.
        version: The revision the request carries.
        within_s: The time the caller has left.

    Returns:
        The newest revision the server and agent6 share.

    Raises:
        LegacyPeerError: The answer is not a discovery result.
    """
    server.protocol_version = version
    timeout_s = min(server.startup_timeout_s, within_s)
    if server.http is None:
        # Silence is how an older stdio server answers; the official Python SDK waits 10 s.
        timeout_s = min(timeout_s, protocol.DISCOVER_WAIT_S)
    result = mcp_wire.exchange(server, "server/discover", {}, timeout_s=timeout_s)
    if not json_shape.is_object(result) or not json_shape.is_object(result.get("capabilities")):
        raise mcp_rpc.LegacyPeerError(f"server {server.name!r} returned no discovery result")
    return select_version(server, result.get("supportedVersions"))


def negotiate(server: mcp_client._MCPServer) -> None:
    """Probe before falling back to a handshake on a legacy answer.

    Args:
        server: The running server.

    Raises:
        MCPError: Restarting a peer that exited during the probe failed.
    """
    legacy = protocol.HANDSHAKE_VERSIONS[0]
    timed_out = False
    try:
        selected = probe(server)
    except mcp_rpc.MCPTimeoutError as exc:
        timed_out = True
        reason = (
            f"{exc}; trying initialize. Pin mcp.servers.{server.name}.protocol_version"
            " to skip the server/discover wait"
        )
        server.probe_notice = reason
        if server.logger is not None:
            server.logger(f"[mcp] {reason}")
    except mcp_rpc.EndOfStreamError as exc:
        reason = str(exc)
        server._close_process()  # pyrefly: ignore[protected-access]
        try:
            server._spawn()  # pyrefly: ignore[protected-access]
        except mcp_rpc.MCPError as failed:
            raise mcp_rpc.MCPError(
                f"{reason}; restarting for initialize failed: {failed}"
            ) from failed
    except mcp_rpc.LegacyPeerError as exc:
        reason = str(exc)
    else:
        if protocol.stateless(selected):
            server.protocol_version = selected
            return
        reason = f"server/discover listed handshake revision {selected}"
        legacy = selected
    fallback(server, legacy, reason, rediscover=timed_out)


def probe(server: mcp_client._MCPServer) -> str:
    """Return the shared revision, retrying one recognized version error.

    Args:
        server: The running server.

    Returns:
        The newest shared revision, which may be a handshake revision.

    Raises:
        LegacyPeerError: The reply did not identify a stateless server.
        ResponseError: The server refused authorization or a stateless request.
    """
    version = protocol.PROTOCOL_VERSIONS[0]
    retried = False
    while True:
        try:
            return discover(server, version)
        except mcp_rpc.ResponseError as exc:
            if exc.status == 401 or exc.code in (
                protocol.HEADER_MISMATCH,
                protocol.MISSING_CAPABILITY,
            ):
                raise
            if exc.code != protocol.UNSUPPORTED_VERSION:
                raise mcp_rpc.LegacyPeerError(str(exc)) from exc
            version = select_version(server, exc.data.get("supported"))
            if not protocol.stateless(version):
                return version
            if retried:
                raise
            retried = True


def fallback(server: mcp_client._MCPServer, legacy: str, reason: str, *, rediscover: bool) -> None:
    """Try a handshake, preserving the probe's answer if both fail.

    Args:
        server: The running server.
        legacy: The handshake revision to request.
        reason: Why the probe settled no revision, kept in the error.
        rediscover: The probe timed out, so a server that refuses `initialize` may be a slow
            stateless one: it gets `server/discover` once more, whatever the error code.

    Raises:
        MCPError: Neither request established a protocol revision.
    """
    try:
        initialize(server, legacy)
    except mcp_rpc.MCPError as exc:
        failure = f"{reason}; initialize failed: {exc}"
        if (
            isinstance(exc, mcp_rpc.ResponseError)
            and (rediscover or exc.code == protocol.UNSUPPORTED_VERSION)
            and exc.status != 401
        ):
            try:
                version = (
                    protocol.PROTOCOL_VERSIONS[0]
                    if rediscover
                    else select_version(server, exc.data.get("supported"))
                )
                if protocol.stateless(version):
                    server.protocol_version = discover(server, version)
                    if protocol.stateless(server.protocol_version):
                        return
            except mcp_rpc.MCPError as retry:
                raise mcp_rpc.MCPError(f"{failure}; server/discover failed: {retry}") from retry
        raise mcp_rpc.MCPError(failure) from exc


def initialize(server: mcp_client._MCPServer, requested: str, within_s: float = math.inf) -> None:
    """Run `initialize` and `notifications/initialized`, agreeing on a protocol version.

    Args:
        server: The running server.
        requested: The handshake revision to request.
        within_s: The time the caller has left; both messages share the smaller of it and
            `startup_timeout_s`.

    Raises:
        MCPError: A request failed or ran out of time, or the server answered a version
            agent6 does not speak.
    """  # noqa: DOC501  # `pin_refused` builds the MCPError named above
    timeout_s = min(server.startup_timeout_s, within_s)
    deadline = time.monotonic() + timeout_s
    server.protocol_version = ""
    server.handshake_finished = False
    if server.http is not None:
        server.http.session_id = ""
    init = mcp_wire.exchange(
        server,
        "initialize",
        {
            "protocolVersion": requested,
            "capabilities": {},
            "clientInfo": protocol.client_info(),
        },
        timeout_s=timeout_s,
    )
    if not json_shape.is_object(init):
        raise mcp_rpc.MCPError(f"server {server.name!r} returned non-dict initialize result")
    version = init.get("protocolVersion")
    if server.version_setting not in ("auto", version):
        raise mcp_wire.pin_refused(server, [version])
    if version not in protocol.HANDSHAKE_VERSIONS:
        answered = (
            f"protocol version {mcp_wire.quoted(server, version)}"
            if isinstance(version, str)
            else "a protocol version that is not a string"
        )
        raise mcp_rpc.MCPError(
            f"server {server.name!r} answered {answered};"
            f" agent6 speaks {', '.join(protocol.HANDSHAKE_VERSIONS)}"
        )
    server.protocol_version = version
    mcp_wire.send_one_way(
        server,
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        timeout_s=mcp_wire.left(server, deadline, "initialize", timeout_s),
    )
    server.handshake_finished = True


def request(
    server: mcp_client._MCPServer,
    method: str,
    params: dict[str, object],
    *,
    timeout_s: float,
) -> object:
    """Send one request and wait for its response.

    Args:
        server: The running server.
        method: The JSON-RPC method.
        params: The parameters.
        timeout_s: How long to wait.

    Returns:
        The response's `result`.

    Raises:
        ResponseError: The peer refused the request.
        MCPTimeoutError: No response arrived in time.
        MCPRestarted: Another caller replaced the server while this request was in flight.
        MCPError: The server died, sent no or someone else's response, or returned an error.
    """  # noqa: DOC501  # `http_error` builds the MCPError named above
    deadline = time.monotonic() + timeout_s
    legacy = (
        server.version_setting
        if server.version_setting != "auto"
        else protocol.HANDSHAKE_VERSIONS[0]
    )
    if (
        server.http is not None
        and not protocol.stateless(server.protocol_version)
        and not server.handshake_finished
    ):
        initialize(server, legacy, mcp_wire.left(server, deadline, method, timeout_s))
    try:
        return mcp_wire.exchange(
            server, method, params, timeout_s=mcp_wire.left(server, deadline, method, timeout_s)
        )
    except mcp_http.MCPSessionExpiredError:
        initialize(server, legacy, mcp_wire.left(server, deadline, method, timeout_s))
    except mcp_rpc.ResponseError as exc:
        if exc.code != protocol.UNSUPPORTED_VERSION or exc.status == 401:
            raise
        selected = select_version(server, exc.data.get("supported"))
        if protocol.stateless(selected):
            selected = discover(
                server, selected, mcp_wire.left(server, deadline, method, timeout_s)
            )
        if protocol.stateless(selected):
            server.protocol_version = selected
        else:
            initialize(server, selected, mcp_wire.left(server, deadline, method, timeout_s))
    try:
        return mcp_wire.exchange(
            server, method, params, timeout_s=mcp_wire.left(server, deadline, method, timeout_s)
        )
    except mcp_http.MCPSessionExpiredError as exc:
        raise mcp_wire.http_error(server, exc) from exc
