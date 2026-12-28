"""Keep private and editor fields separate from HTTP framing and MCP request headers."""

from __future__ import annotations

import base64
import dataclasses
import re
from typing import Any, TypeIs

_TOKEN = re.compile(r"[A-Za-z0-9!#$%&'*+.^_`|~-]+")
_SAFE_INTEGER = 2**53 - 1
_TRANSPORT = frozenset(
    {
        "accept",
        "connection",
        "expect",
        "host",
        "keep-alive",
        "last-event-id",
        "origin",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "user-agent",
    }
)


def valid_name(name: str) -> bool:
    """Return whether the name is an HTTP field-name token."""
    return _TOKEN.fullmatch(name) is not None


def printable(value: str) -> bool:
    """Return whether the credential is empty or contains only printable characters."""
    return not value or value.isprintable()


def valid_value(value: str) -> bool:
    """Return whether the value is printable ASCII without leading or trailing spaces."""
    return value.isascii() and printable(value) and value == value.strip()


def editor_problem(headers: tuple[tuple[str, str], ...]) -> str:
    """Return the first invalid header's position, never its name or value."""
    for index, (name, value) in enumerate(headers):
        if not valid_name(name):
            return f"headers[{index}].name must be a nonempty HTTP field-name token"
        if not valid_value(value):
            return (
                f"headers[{index}].value must be printable ASCII without leading or trailing spaces"
            )
    return ""


def transport_owns(name: str) -> bool:
    """Return whether the transport owns this field even on requests that omit it."""
    field = name.lower()
    return field in _TRANSPORT or field.startswith(("accept-", "content-", "mcp-"))


class HeaderError(ValueError):
    """A schema annotation or argument cannot be carried in an MCP header."""


def _is_dict(value: object) -> TypeIs[dict[object, object]]:
    return isinstance(value, dict)


@dataclasses.dataclass(frozen=True, slots=True)
class Param:
    """One validated header annotation and its path in the call arguments."""

    path: tuple[str, ...]
    name: str
    kind: str

    def value(self, arguments: object) -> str | None:
        """Return the encoded argument, or None for a missing or null value.

        Args:
            arguments: The call's arguments, walked along `path`.

        Returns:
            The header value; None when the argument is missing or null.

        Raises:
            HeaderError: The value does not have the annotated primitive type or range.
        """
        value = arguments
        for key in self.path:
            value = value.get(key) if _is_dict(value) else None
        if value is None:
            return None
        if self.kind == "string" and isinstance(value, str):
            return _encode(value)
        if self.kind == "boolean" and isinstance(value, bool):
            return "true" if value else "false"
        if (
            self.kind == "integer"
            and (type(value) is int or (isinstance(value, float) and value.is_integer()))
            and abs(value) <= _SAFE_INTEGER
        ):
            return str(int(value))
        raise HeaderError(f"Mcp-Param-{self.name} requires a header-safe {self.kind} argument")


def parameters(schema: dict[str, object]) -> tuple[Param, ...]:
    """Return the marks in a depth-bounded schema, without resolving references.

    Args:
        schema: A tool's input schema.

    Returns:
        One mark per `x-mcp-header`, in the order found.

    Raises:
        HeaderError: A mark is invalid, duplicated or not reachable through properties alone.
    """
    found: dict[str, Param] = {}

    def visit(node: object, path: tuple[str, ...] | None) -> None:
        if isinstance(node, list):
            items: list[object] = node
            for item in items:
                visit(item, None)
            return
        if not _is_dict(node):
            return
        if "x-mcp-header" in node:
            name = node["x-mcp-header"]
            if not path:
                raise HeaderError("x-mcp-header is only allowed on a chain of properties")
            if not isinstance(name, str) or not valid_name(name):
                raise HeaderError("x-mcp-header must be a nonempty HTTP field-name token")
            if name.lower() in found:
                raise HeaderError("x-mcp-header names must be unique ignoring case")
            kind = node.get("type")
            if not isinstance(kind, str) or kind not in ("string", "integer", "boolean"):
                raise HeaderError("x-mcp-header needs a string, integer or boolean property")
            found[name.lower()] = Param(path, name, kind)
        for key, child in node.items():
            if key in (
                "properties",
                "patternProperties",
                "$defs",
                "definitions",
                "dependentSchemas",
            ) and _is_dict(child):
                base = path if key == "properties" else None
                for prop, sub in child.items():
                    visit(
                        sub, (*base, prop) if base is not None and isinstance(prop, str) else None
                    )
            elif key not in ("enum", "const", "examples", "default"):
                visit(child, None)

    visit(schema, ())
    return tuple(found.values())


def _encode(value: str) -> str:
    """Return header-safe text, escaping even a literal Base64 sentinel.

    Args:
        value: The text to carry.

    Returns:
        The text unchanged when it is printable ASCII with no edge space and no sentinel
        shape, else its `=?base64?...?=` form.

    Raises:
        HeaderError: The string does not encode to UTF-8.
    """
    if valid_value(value) and not (value.startswith("=?base64?") and value.endswith("?=")):
        return value
    try:
        return "=?base64?" + base64.b64encode(value.encode("utf-8")).decode("ascii") + "?="
    except UnicodeEncodeError as exc:
        raise HeaderError("MCP header value is not UTF-8 text") from exc


def for_request(payload: dict[str, Any], marks: tuple[Param, ...]) -> dict[str, str]:
    """Return the headers derived from this stateless request's body."""
    method = payload["method"]
    headers = {"mcp-method": method}
    if method == "tools/call":
        params = payload["params"]
        headers["mcp-name"] = _encode(params["name"])
        for mark in marks:
            if (value := mark.value(params.get("arguments"))) is not None:
                headers[f"mcp-param-{mark.name}"] = value
    return headers
