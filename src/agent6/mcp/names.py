"""MCP server names must work as table keys and tool prefixes."""

from __future__ import annotations

import re


def server_name_problem(name: str) -> str:
    """Check an MCP server name for tool routing.

    Routing splits `mcp__<server>__<tool>` at the first `__` after the prefix.
    A leading `_` works, but `a_` makes `mcp__a___t`, which splits as `a`.

    Args:
        name: The server name from config or the ACP client.

    Returns:
        The broken rule without the submitted name, or an empty string for a valid name.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        return "[mcp.servers.<name>] keys must be [A-Za-z0-9_-]+"
    if "__" in name or name.endswith("_"):
        return (
            "[mcp] server name must not contain '__' or end in '_' (the model's tool name"
            " mcp__<server>__<tool> splits at the first '__')"
        )
    return ""
