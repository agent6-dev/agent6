# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""MCP tool listings: the tools offered to the model, their names, and the tools skipped."""

from __future__ import annotations

import dataclasses
import json
import re

from agent6 import json_shape
from agent6.mcp import headers as mcp_headers
from agent6.mcp import redaction
from agent6.tools import mcp_rpc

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
        raise mcp_rpc.MCPError(f"not an MCP tool name: {qualified_name!r}")
    server_name, separator, _ = qualified_name[len(MCP_TOOL_PREFIX) :].partition("__")
    if not separator:
        raise mcp_rpc.MCPError(f"malformed MCP tool name: {qualified_name!r}")
    return server_name


# The characters MCP allows in a tool name; a tool outside them is skipped at registration.
# Matched with fullmatch, since `$` also matches before a terminal newline.
VALID_MCP_TOOL_NAME = re.compile(r"[A-Za-z0-9_.-]+")

# The cross-provider bound on the whole qualified name; one over-limit entry breaks the tools array.
MAX_QUALIFIED_TOOL_NAME_LEN = 64
# A server minting fresh cursors forever would otherwise hold the handshake.
MAX_TOOL_PAGES = 64
# Duplicate and invalid entries count too.
MAX_LISTED_TOOLS = 1000
# Under `json_input.MAX_DEPTH`, so a deep schema skips its tool where the ceiling drops the listing.
MAX_SCHEMA_DEPTH = 64
MAX_SCHEMA_BYTES = 64 * 1024


def depth(value: object) -> int:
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
    """A selected tool that agent6 cannot offer the model.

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


def offered_tools(  # noqa: PLR0912  # one skip reason per check, in listing order
    server_name: str,
    listed: list[object],
    redact: redaction.Redactor,
    *,
    selected_tools: frozenset[str] | None,
    credentials: redaction.Redactor,
    editor: bool,
    mirror_headers: bool,
) -> tuple[tuple[MCPToolDescriptor, ...], tuple[MCPToolSkip, ...]]:
    """Return the tools of a `tools/list` agent6 offers the model, and the ones it skips.

    One bad entry would break the provider's whole tools array, so a tool without a usable name,
    one over the length bound, one whose model name another tool already holds, and one whose
    schema exceeds the size or depth bound or is no object schema are skipped; of two that
    collide, the first selected tool in listing order wins.

    Args:
        server_name: The server's name in config.
        listed: Every page's tool entries, unvalidated.
        selected_tools: Exact names from `tools/list`, or None for every tool.
        mirror_headers: Validate header marks for stateless HTTP.
        redact: Strips both credentials and other inputs from skip notices.
        credentials: Strips only credentials from descriptors.
        editor: The server came from the editor rather than config.

    Returns:
        The offered tools in listing order, then each skipped tool with its reason.

    Raises:
        MCPError: The server did not list a selected name.
    """
    offered: dict[str, MCPToolDescriptor] = {}
    skipped: list[MCPToolSkip] = []
    missing = set(selected_tools or ())
    source = "the editor's server" if editor else "the configured server"
    for raw in listed:
        entry = raw if json_shape.is_object(raw) else {}
        raw_name = entry.get("name")
        name = raw_name if isinstance(raw_name, str) else ""
        if selected_tools is not None:
            if name not in selected_tools:
                continue
            missing.discard(name)
        schema = entry.get("inputSchema")
        if not name:
            reason = "it has no name"
        elif credentials.contains(name):
            reason = f"{source} listed a tool name containing a credential"
        elif credentials.contains(schema):
            reason = f"{source} listed an input schema containing a credential"
        elif not VALID_MCP_TOOL_NAME.fullmatch(name):
            reason = "its name has a character outside A-Z, a-z, 0-9, '_', '-' and '.'"
        else:
            desc = credentials.diagnostic(entry.get("description"))
            tool = MCPToolDescriptor(
                server_name=server_name,
                tool_name=name,
                description=mcp_rpc.bounded_inline_text(str(desc) if desc is not None else ""),
                input_schema=schema if json_shape.is_object(schema) else {"type": "object"},
            )
            qualified = tool.qualified_name
            holder = offered.get(qualified)
            if len(qualified) > MAX_QUALIFIED_TOOL_NAME_LEN:
                reason = (
                    f"its model name would be {len(qualified)} characters, over the"
                    f" cross-provider limit of {MAX_QUALIFIED_TOOL_NAME_LEN}"
                )
            elif holder is not None and holder.tool_name == name:
                reason = "the server lists this name twice"
            elif holder is not None:
                reason = (
                    f"tool {redact.text(holder.tool_name)!r} already reaches the model as"
                    f" {redact.text(qualified)}"
                )
            elif depth(tool.input_schema) > MAX_SCHEMA_DEPTH:
                reason = f"its input schema nests more than {MAX_SCHEMA_DEPTH} levels deep"
            elif tool.input_schema.get("type", "object") != "object":
                # MCP requires it, and `tools/call` sends the arguments as an object.
                reason = "its input schema's type is not 'object'"
            elif (
                len(
                    json.dumps(tool.input_schema, ensure_ascii=False, separators=(",", ":")).encode(
                        "utf-8", errors="backslashreplace"
                    )
                )
                > MAX_SCHEMA_BYTES
            ):
                reason = f"its input schema exceeds {MAX_SCHEMA_BYTES >> 10}KiB of compact JSON"
            else:
                try:
                    marks = mcp_headers.parameters(tool.input_schema) if mirror_headers else ()
                except mcp_headers.HeaderError as exc:
                    reason = str(exc)
                else:
                    offered[qualified] = (
                        dataclasses.replace(tool, header_marks=marks) if marks else tool
                    )
                    continue
        skipped.append(
            MCPToolSkip(server_name, mcp_rpc.bounded_inline_text(redact.text(name)), reason)
        )
    if missing:
        names = ", ".join(repr(redact.text(name)) for name in sorted(missing))
        raise mcp_rpc.MCPError(
            f"server {server_name!r} did not advertise every tool in"
            f" mcp.servers.{server_name}.tools; missing: {mcp_rpc.bounded_inline_text(names)}"
        )
    return tuple(offered.values()), tuple(skipped)
