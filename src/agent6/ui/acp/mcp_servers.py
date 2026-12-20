"""Read the ACP client's MCP server list for one conversation."""

from __future__ import annotations

import collections
import pathlib
from urllib import parse

import pydantic

from agent6 import json_shape, kinds
from agent6.app.session import mcp_roster
from agent6.config import layer, sandbox_config, validation
from agent6.config import model as config_model
from agent6.mcp import headers as mcp_headers
from agent6.ui.acp import rpc

_HTTP_URL = pydantic.TypeAdapter(pydantic.AnyHttpUrl)


def offer(
    cwd: pathlib.Path, config_paths: tuple[pathlib.Path, ...], version: int
) -> tuple[str, ...]:
    """Return the transports the launch config permits this handshake to advertise."""
    try:
        mcp = layer.load_effective(cwd, config_paths).config.mcp
    except validation.ConfigError:
        return ()
    if not mcp.enabled:
        return ()
    transports: list[str] = []
    if mcp.acp_http_servers:
        transports.append("http")
    if version == 2 and mcp.acp_stdio_servers:
        transports.append("stdio")
    return tuple(transports)


class _Pair(pydantic.BaseModel):
    name: str
    value: str


class _Stdio(pydantic.BaseModel):
    name: str
    command: str
    args: list[str] | None = None
    env: list[_Pair] | None = None


class _Http(pydantic.BaseModel):
    name: str
    url: str
    headers: list[_Pair] | None = None

    @pydantic.field_validator("url")
    @classmethod
    def _endpoint(cls, value: str) -> str:
        # Check the endpoint without normalizing the client's URL.
        _HTTP_URL.validate_python(value, strict=True)
        sandbox_config.validate_base_url(value, "url")
        if parse.urlsplit(value).netloc.endswith(":"):
            raise ValueError("empty port")
        return value

    def server(self, path: str) -> kinds.AcpMcpServer:
        """Return an endpoint with validated headers.

        Args:
            path: The server's position in the request.

        Returns:
            The server for this conversation.

        Raises:
            RpcError: A header name or value is invalid.
        """
        headers = tuple((pair.name, pair.value) for pair in self.headers or ())
        if problem := mcp_headers.editor_problem(headers):
            raise rpc.RpcError(rpc.INVALID_PARAMS, f"{path}.{problem}")
        return kinds.AcpMcpServer(name=self.name, transport="http", url=self.url, headers=headers)


def _validate[T: pydantic.BaseModel](
    model: type[T], raw: dict[str, object], path: str, version: int
) -> T:
    """Validate a transport's fields without copying input into errors.

    Args:
        model: The selected transport's wire shape.
        raw: The server object.
        path: The server's position in the request.
        version: Only v1 requires the array keys, even when their values are null.

    Returns:
        The fields the transport understands.

    Raises:
        RpcError: A field is malformed or absent.
    """
    if version == 1:
        required = ("args", "env") if model is _Stdio else ("headers",)
        for field in required:
            if field not in raw:
                raise rpc.RpcError(rpc.INVALID_PARAMS, f"{path}.{field} is required in ACP v1")
    try:
        return model.model_validate(raw, strict=True)
    except pydantic.ValidationError as exc:
        error = exc.errors(include_input=False, include_context=False, include_url=False)[0]
    # Raise outside the handler: a chained validation error includes the client's input.
    for part in error["loc"]:
        path += f"[{part}]" if isinstance(part, int) else f".{part}"
    reason = {
        "missing": "is required",
        "model_type": "must be an object",
        "string_type": "must be a string",
        "list_type": "must be an array",
    }.get(error["type"], "is invalid")
    if path.endswith(".url") and error["type"] not in ("missing", "string_type"):
        reason = (
            "must be an HTTP or HTTPS URL with a host, an optional port from 1 to 65535"
            " and no userinfo or fragment"
        )
    raise rpc.RpcError(rpc.INVALID_PARAMS, f"{path} {reason}")


def read(
    raw: object, version: int, *, unavailable: dict[str, str] | None = None
) -> tuple[mcp_roster.EditorEntry, ...]:
    """Read one request's `mcpServers` in order, without retaining the request.

    Args:
        raw: The array, or None when absent or null.
        version: Only v1 permits untagged stdio and requires the arrays.
        unavailable: Transports to refuse without decoding their credentials, and why.

    Returns:
        The servers for this conversation only.

    Raises:
        RpcError: A malformed field, or a v2 transport, command or name violation.
    """
    if raw is None:
        return ()
    if not json_shape.is_array(raw):
        raise rpc.RpcError(rpc.INVALID_PARAMS, "mcpServers must be an array")
    unavailable = unavailable or {}
    servers: list[mcp_roster.EditorEntry] = []
    names: set[str] = set()
    for index, item in enumerate(raw):
        path = f"mcpServers[{index}]"
        if not json_shape.is_object(item):
            raise rpc.RpcError(rpc.INVALID_PARAMS, f"{path} must be an object")
        transport = item.get("type", "stdio" if version == 1 else None)
        if not isinstance(transport, str) or not transport:
            raise rpc.RpcError(rpc.INVALID_PARAMS, f"{path}.type must be a nonempty string")
        if transport not in ("stdio", "http") or transport in unavailable:
            if version == 2:
                reason = unavailable.get(transport, "was not advertised by initialize")
                raise rpc.RpcError(rpc.INVALID_PARAMS, f"{path}.type {reason}")
            label = transport if transport in ("stdio", "http", "sse") else "unknown"
            reason = unavailable.get(transport, "unsupported MCP transport")
            servers.append(mcp_roster.Skipped(label, reason))
            continue
        if transport == "http":
            server = _validate(_Http, item, path, version).server(path)
        else:
            command = item.get("command")
            if isinstance(command, str) and not pathlib.PurePath(command).is_absolute():
                if version == 2:
                    raise rpc.RpcError(
                        rpc.INVALID_PARAMS, f"{path}.command must be an absolute path"
                    )
                servers.append(mcp_roster.Skipped("stdio", "the command must be an absolute path"))
                continue
            stdio = _validate(_Stdio, item, path, version)
            env = {pair.name: pair.value for pair in stdio.env or ()}
            server = kinds.AcpMcpServer(
                name=stdio.name,
                transport="stdio",
                command=stdio.command,
                args=tuple(stdio.args or ()),
                env=tuple(env.items()),
            )
        if version == 2 and server.name in names:
            raise rpc.RpcError(rpc.INVALID_PARAMS, f"{path}.name is a duplicate server name")
        names.add(server.name)
        servers.append(server)
    return tuple(servers)


def for_session(
    raw: object, version: int, cfg: config_model.Config, *, declared: tuple[str, ...]
) -> tuple[mcp_roster.EditorEntry, ...]:
    """Check the complete request before retaining any servers.

    Args:
        raw: The request's mcpServers.
        version: The protocol version.
        cfg: The session directory's effective config.
        declared: The transports in the connection's initialize reply.

    Returns:
        One server or refusal per input, in order.

    Raises:
        RpcError: A wire error or a transport not offered to a v2 client.
    """
    unavailable: dict[str, str] = {}
    mcp = cfg.mcp
    for transport, enabled, setting in (
        ("stdio", mcp.acp_stdio_servers, "mcp.acp_stdio_servers"),
        ("http", mcp.acp_http_servers, "mcp.acp_http_servers"),
    ):
        # Only v1 stdio has no declaration.
        if (version == 2 or transport == "http") and transport not in declared:
            unavailable[transport] = (
                "was not advertised by initialize"
                if version == 2
                else "initialize did not advertise HTTP"
            )
        elif not mcp.enabled or not enabled:
            key = setting if mcp.enabled else "mcp.enabled"
            reason = f"{key} was false at session setup"
            unavailable[transport] = f"is disabled: {reason}" if version == 2 else reason
    entries = read(raw, version, unavailable=unavailable)
    # A v1 duplicate on an unsupported transport still disqualifies the other entry.
    counts = (
        collections.Counter(
            name
            for item in raw
            if json_shape.is_object(item) and isinstance(name := item.get("name"), str)
        )
        if json_shape.is_array(raw)
        else {}
    )
    result: list[mcp_roster.EditorEntry] = []
    for entry in entries:
        if isinstance(entry, mcp_roster.Skipped):
            result.append(entry)
            continue
        reason = mcp_roster.editor_refusal(cfg, entry, duplicate=counts[entry.name] > 1)
        result.append(mcp_roster.Skipped(entry.transport, reason) if reason else entry)
    return tuple(result)
