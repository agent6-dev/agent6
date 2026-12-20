"""Select the MCP servers for one execution without adding editor data to config."""

from __future__ import annotations

import collections
import dataclasses
import pathlib
from typing import Literal

import pydantic

from agent6 import child_env, kinds
from agent6.config import model as config_model
from agent6.config import sandbox_config
from agent6.mcp import headers as mcp_headers
from agent6.sessions import journal
from agent6.tools import mcp_client


@dataclasses.dataclass(frozen=True, slots=True)
class Skipped:
    """Keep a rejected editor entry's position without its name or launch data."""

    transport: Literal["stdio", "http", "sse", "unknown"]
    reason: str


type EditorEntry = kinds.AcpMcpServer | Skipped


@dataclasses.dataclass(frozen=True, slots=True)
class Server:
    """A server admitted to startup under its own approval policy."""

    name: str
    origin: mcp_client.MCPOrigin
    entry: sandbox_config.MCPServerEntry = dataclasses.field(repr=False)
    env: tuple[tuple[str, str], ...] = dataclasses.field(default=(), repr=False)
    headers: tuple[tuple[str, str], ...] = dataclasses.field(default=(), repr=False)


@dataclasses.dataclass(frozen=True, slots=True)
class Roster:
    """Only starts can own tool names. A skip can share a name with a start."""

    starts: tuple[Server, ...]
    skips: tuple[mcp_client.MCPStartFailure, ...]


def observations(servers: tuple[EditorEntry, ...]) -> tuple[journal.SettingObservation, ...]:
    """Return one transport per editor input, including skips, without recording raw names."""
    return tuple(
        journal.SettingObservation(
            key=f"mcpServers[{index}].transport", value=server.transport, source="editor"
        )
        for index, server in enumerate(servers)
    )


def build(cfg: config_model.Config, editor_servers: tuple[EditorEntry, ...] = ()) -> Roster:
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
    counts = collections.Counter(s.name for s in editor_servers if not isinstance(s, Skipped))
    for index, server in enumerate(editor_servers):
        if isinstance(server, Skipped):
            reason = server.reason
        else:
            entry = editor_refusal(cfg, server, duplicate=counts[server.name] > 1) or _editor_entry(
                cfg, server
            )
            if not isinstance(entry, str):
                starts.append(Server(server.name, "editor", entry, server.env, server.headers))
                continue
            reason = entry
        label = f"mcpServers[{index}]"
        skips.append(mcp_client.MCPStartFailure(label, f"Editor MCP server {label}: {reason}"))
    return Roster(tuple(starts), tuple(skips))


def editor_refusal(cfg: config_model.Config, server: kinds.AcpMcpServer, *, duplicate: bool) -> str:
    """Return the switch or name refusal safe to journal, or an empty string."""
    mcp = cfg.mcp
    if not mcp.enabled:
        return "mcp.enabled is false"
    if not (mcp.acp_stdio_servers if server.transport == "stdio" else mcp.acp_http_servers):
        return f"mcp.acp_{server.transport}_servers is false"
    if sandbox_config.mcp_server_name_refusal(server.name):
        return "invalid MCP server name"
    if server.name in mcp.servers:
        return f"config reserves the name {server.name!r}"
    if duplicate:
        return f"duplicate name {server.name!r}"
    return ""


def _editor_entry(
    cfg: config_model.Config, server: kinds.AcpMcpServer
) -> sandbox_config.MCPServerEntry | str:
    """Return a server with default grants and approval, or a refusal safe to journal."""
    if server.transport == "http":
        if server.env:
            return "only a stdio server accepts env"
        if problem := mcp_headers.editor_problem(server.headers):
            return problem
        try:
            return sandbox_config.MCPServerEntry(url=server.url)
        except pydantic.ValidationError:
            return "invalid HTTP URL"
    if server.headers:
        return "only an HTTP server accepts headers"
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
    if problem := _env_problem(server.env):
        return problem
    try:
        return sandbox_config.MCPServerEntry(command=argv)
    except pydantic.ValidationError:
        # Validation errors quote the input, which can include credentials.
        return "invalid command arguments"


def _env_problem(env: tuple[tuple[str, str], ...]) -> str:
    """Return the first unusable field without quoting the editor's input."""
    for index, (name, value) in enumerate(env):
        if not name or "=" in name or "\0" in name:
            return f"env[{index}].name must be nonempty and contain neither '=' nor NUL"
        if name in child_env.DESKTOP:
            return f"env[{index}].name identifies a desktop address the jail excludes"
        if "\0" in value:
            return f"env[{index}].value contains a NUL character"
    return ""
