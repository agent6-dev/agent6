"""Select the MCP servers for one execution without adding editor data to config."""

from __future__ import annotations

import collections
import dataclasses
import pathlib

import pydantic

from agent6 import kinds
from agent6.config import model as config_model
from agent6.config import sandbox_config
from agent6.sessions import journal
from agent6.tools import mcp_client


@dataclasses.dataclass(frozen=True, slots=True)
class Server:
    """A server admitted to startup under its own approval policy."""

    name: str
    origin: mcp_client.MCPOrigin
    entry: sandbox_config.MCPServerEntry


@dataclasses.dataclass(frozen=True, slots=True)
class Roster:
    """Only starts can own tool names. A skip can share a name with a start."""

    starts: tuple[Server, ...]
    skips: tuple[mcp_client.MCPStartFailure, ...]


def observations(
    servers: tuple[kinds.AcpMcpServer, ...],
) -> tuple[journal.SettingObservation, ...]:
    """Return one transport per editor input, including skips, without recording raw names."""
    return tuple(
        journal.SettingObservation(
            key=f"mcpServers[{index}].transport", value=server.transport, source="editor"
        )
        for index, server in enumerate(servers)
    )


def build(cfg: config_model.Config, editor_servers: tuple[kinds.AcpMcpServer, ...] = ()) -> Roster:
    """Reserve every configured name, even when its server is off.

    Args:
        cfg: The effective config, including approval overrides.
        editor_servers: This execution's front-end input, in request order.

    Returns:
        The servers to start and the refusals safe to journal.
    """
    mcp = cfg.mcp
    starts = [Server(name, "config", entry) for name, entry in mcp.enabled_servers.items()]
    skips: list[mcp_client.MCPStartFailure] = []
    counts = collections.Counter(server.name for server in editor_servers)
    for index, server in enumerate(editor_servers):
        name = server.name
        allowed = mcp.acp_stdio_servers if server.transport == "stdio" else mcp.acp_http_servers
        entry: sandbox_config.MCPServerEntry | str
        if not mcp.enabled:
            entry = "mcp.enabled is false"
        elif not allowed:
            entry = f"mcp.acp_{server.transport}_servers is false"
        elif sandbox_config.mcp_server_name_refusal(name):
            entry = "invalid MCP server name"
        elif name in mcp.servers:
            entry = f"config reserves the name {name!r}"
        elif counts[name] > 1:
            entry = f"duplicate name {name!r}"
        else:
            entry = _editor_entry(cfg, server)
        if isinstance(entry, str):
            label = f"mcpServers[{index}]"
            skips.append(mcp_client.MCPStartFailure(label, f"Editor MCP server {label}: {entry}"))
        else:
            starts.append(Server(name, "editor", entry))
    return Roster(tuple(starts), tuple(skips))


def _editor_entry(
    cfg: config_model.Config, server: kinds.AcpMcpServer
) -> sandbox_config.MCPServerEntry | str:
    """Return a server with default grants and approval, or a refusal safe to journal."""
    if server.env or server.headers:
        return "editor environment variables and HTTP headers are unsupported"
    if server.transport == "http":
        try:
            return sandbox_config.MCPServerEntry(url=server.url)
        except pydantic.ValidationError:
            return "invalid HTTP URL"
    return _stdio_entry(cfg, server)


def _stdio_entry(
    cfg: config_model.Config, server: kinds.AcpMcpServer
) -> sandbox_config.MCPServerEntry | str:
    """Return the stdio entry or the reason it cannot start under this sandbox."""
    if cfg.sandbox.isolation == "container":
        return "agent6 cannot start a stdio server inside the container"
    if not pathlib.PurePath(server.command).is_absolute():
        return "the command must be an absolute path"
    argv = (server.command, *server.args)
    if any("\0" in arg for arg in argv):
        return "the command or an argument contains a NUL character"
    try:
        return sandbox_config.MCPServerEntry(command=argv)
    except pydantic.ValidationError:
        # Validation errors quote the input, which can include credentials.
        return "invalid command arguments"
