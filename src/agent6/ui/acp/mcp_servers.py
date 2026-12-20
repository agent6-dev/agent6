"""Read the ACP client's MCP server list for one conversation."""

from __future__ import annotations

import pathlib

import pydantic

from agent6 import json_shape, kinds
from agent6.mcp import names
from agent6.ui.acp import rpc

_HTTP_URL = pydantic.TypeAdapter(pydantic.AnyHttpUrl)


class UnsupportedTransportError(rpc.RpcError):
    """The request names a transport the reader does not support."""


class LocalNameError(Exception):
    """A wire-valid server name cannot form an agent6 tool prefix."""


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
        return value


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
    }.get(error["type"], "must be an HTTP or HTTPS URL" if path.endswith(".url") else "is invalid")
    raise rpc.RpcError(rpc.INVALID_PARAMS, f"{path} {reason}")


def read(raw: object, version: int) -> tuple[kinds.AcpMcpServer, ...]:
    """Read one request's `mcpServers` in order, without retaining the request.

    Args:
        raw: The array, or None when absent or null.
        version: Only v1 permits untagged stdio and requires the arrays.

    Returns:
        The servers for this conversation only.

    Raises:
        UnsupportedTransportError: A transport other than stdio or HTTP.
        RpcError: A malformed field, relative command or duplicate name.
        LocalNameError: The list is valid but a name breaks a local routing rule.
    """
    if raw is None:
        return ()
    if not json_shape.is_array(raw):
        raise rpc.RpcError(rpc.INVALID_PARAMS, "mcpServers must be an array")
    servers: dict[str, kinds.AcpMcpServer] = {}
    for index, item in enumerate(raw):
        path = f"mcpServers[{index}]"
        if not json_shape.is_object(item):
            raise rpc.RpcError(rpc.INVALID_PARAMS, f"{path} must be an object")
        transport = item.get("type", "stdio" if version == 1 else None)
        if not isinstance(transport, str) or not transport:
            raise rpc.RpcError(rpc.INVALID_PARAMS, f"{path}.type must be a nonempty string")
        if transport not in ("stdio", "http"):
            raise UnsupportedTransportError(
                rpc.INVALID_PARAMS, f"{path}.type names an unsupported transport; use stdio or http"
            )
        if transport == "http":
            http = _validate(_Http, item, path, version)
            server = kinds.AcpMcpServer(
                name=http.name,
                transport="http",
                url=http.url,
                headers=tuple((pair.name, pair.value) for pair in http.headers or ()),
            )
        else:
            stdio = _validate(_Stdio, item, path, version)
            if not pathlib.PurePath(stdio.command).is_absolute():
                raise rpc.RpcError(rpc.INVALID_PARAMS, f"{path}.command must be an absolute path")
            env = {pair.name: pair.value for pair in stdio.env or ()}
            server = kinds.AcpMcpServer(
                name=stdio.name,
                transport="stdio",
                command=stdio.command,
                args=tuple(stdio.args or ()),
                env=tuple(env.items()),
            )
        if server.name in servers:
            raise rpc.RpcError(rpc.INVALID_PARAMS, f"{path}.name is a duplicate server name")
        servers[server.name] = server
    # A local routing refusal must not hide an invalid request.
    for index, name in enumerate(servers):
        if problem := names.server_name_problem(name):
            raise LocalNameError(f"mcpServers[{index}].name: {problem}")
    return tuple(servers.values())
