# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""List and call the tools offered by one MCP server."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any

from agent6 import json_shape
from agent6.mcp import protocol
from agent6.tools import mcp_catalog, mcp_handshake, mcp_rpc, mcp_wire

if TYPE_CHECKING:
    from agent6.tools import mcp_client

MAX_STATE_RETRIES = 4


def refresh_tools(server: mcp_client._MCPServer, deadline: float = math.inf) -> None:
    """Replace the roster and its header marks from one complete listing."""
    server._tools, server._skipped = mcp_catalog.offered_tools(
        server.name,
        list_tools(server, deadline),
        server.redactor,
        selected_tools=server.selected_tools,
        credentials=server.credentials,
        editor=server.origin == "editor",
        mirror_headers=server.http is not None and protocol.stateless(server.protocol_version),
    )


def list_tools(server: mcp_client._MCPServer, deadline: float) -> list[object]:
    """Return every page of `tools/list`, followed through `nextCursor`.

    Args:
        server: The running server.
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
        left = mcp_wire.left(server, deadline, "tools/list", server.call_timeout_s)
        listed = mcp_handshake.request(
            server, "tools/list", params, timeout_s=min(left, server.startup_timeout_s)
        )
        if not json_shape.is_object(listed) or not json_shape.is_array(page := listed.get("tools")):
            raise mcp_rpc.MCPError(f"server {server.name!r} tools/list returned no tools array")
        tools_raw.extend(page)
        if len(tools_raw) > mcp_catalog.MAX_LISTED_TOOLS:
            raise mcp_rpc.MCPError(
                f"server {server.name!r} tools/list listed more than"
                f" {mcp_catalog.MAX_LISTED_TOOLS:,} tools"
            )
        next_cursor = listed.get("nextCursor")
        if next_cursor is None:
            return tools_raw
        if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen_cursors:
            raise mcp_rpc.MCPError(
                f"server {server.name!r} tools/list returned an invalid nextCursor"
            )
        if len(seen_cursors) + 1 >= mcp_catalog.MAX_TOOL_PAGES:
            raise mcp_rpc.MCPError(
                f"server {server.name!r} tools/list paged past {mcp_catalog.MAX_TOOL_PAGES} pages"
            )
        seen_cursors.add(next_cursor)
        cursor = next_cursor


def call(
    server: mcp_client._MCPServer,
    tool_name: str,
    arguments: dict[str, Any],
    *,
    images: mcp_rpc.Images | None = None,
) -> dict[str, Any]:
    """Send one tools/call.

    Args:
        server: The running server.
        tool_name: The name the server advertised.
        arguments: The LLM's arguments, forwarded verbatim.
        images: The call's image collector, absent for text-only callers.

    Returns:
        The result, bounded.

    Raises:
        ResponseError: The server refused the call.
        MCPError: The result is not a dict, or the tool reported an error.
    """
    result = call_result(server, tool_name, arguments)
    if not json_shape.is_object(result):
        raise mcp_rpc.MCPError(f"server {server.name!r} tools/call returned non-dict result")
    if result.get("isError") is True:
        # The spec reports a tool failure as a successful result with isError=true.
        text = " ".join(mcp_rpc.content_texts(result.get("content")))
        detail = mcp_rpc.bounded_inline_text(server.redactor.text(text).strip()) or "(no detail)"
        raise mcp_rpc.MCPError(
            f"server {server.name!r} tool {mcp_wire.quoted(server, tool_name)} reported error:"
            f" {detail}"
        )
    return mcp_rpc.bounded_result(result, server.credentials, images=images)


def call_result(
    server: mcp_client._MCPServer, tool_name: str, arguments: dict[str, object]
) -> object:
    """Return the final result, sharing one deadline across all continuation requests.

    Args:
        server: The running server.
        tool_name: The name the server advertised.
        arguments: The LLM's arguments, forwarded verbatim.

    Returns:
        The first result that is not an `input_required` continuation, unvalidated.

    Raises:
        ResponseError: The server refused the call.
        MCPError: The tool disappeared or the server kept returning more state.
    """
    params: dict[str, object] = {"name": tool_name, "arguments": arguments}
    deadline = time.monotonic() + server.call_timeout_s
    retries = 0
    refreshed = False
    while True:
        try:
            left = mcp_wire.left(server, deadline, "tools/call", server.call_timeout_s)
            result = mcp_handshake.request(server, "tools/call", params, timeout_s=left)
        except mcp_rpc.ResponseError as exc:
            if (
                refreshed
                or exc.code != protocol.HEADER_MISMATCH
                or exc.status == 401
                or server.http is None
                or not protocol.stateless(server.protocol_version)
            ):
                raise
            refresh_tools(server, deadline)
            if not any(d.tool_name == tool_name for d in server.tools):
                raise mcp_rpc.MCPError(
                    f"server {server.name!r} no longer offers {mcp_wire.quoted(server, tool_name)}"
                ) from exc
            refreshed = True
            continue
        if not isinstance(result, mcp_rpc.CallState):
            return result
        if retries == MAX_STATE_RETRIES:
            raise mcp_rpc.MCPError(
                f"server {server.name!r} still returned input_required after {retries} retries"
            )
        params["requestState"] = result.value
        retries += 1
