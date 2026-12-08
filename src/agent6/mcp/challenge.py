# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Read the Bearer challenge of an MCP server's 401 or 403 answer (RFC 6750, RFC 9728)."""

from __future__ import annotations

import dataclasses
import re

# A `WWW-Authenticate` header item (RFC 9110 section 11.2): an auth-param, or a scheme name.
_WORD = r"[!#$%&'*+.^_`|~0-9A-Za-z-]+"
_ITEM = re.compile(
    rf'[\s,]*(?:(?P<name>{_WORD})\s*=\s*(?P<value>"(?:[^"\\]|\\.)*"|[^\s,]*)|(?P<scheme>{_WORD}))'
)


@dataclasses.dataclass(frozen=True, slots=True)
class Challenge:
    """What a 401 or 403 answer's `WWW-Authenticate: Bearer` challenge says.

    Attributes:
        resource_metadata: Where the server's metadata is; "" when the challenge names none.
        scope: The scopes the server asks for, space-separated; "" when none.
        error: The error code, such as `insufficient_scope`; "" when none.
    """

    resource_metadata: str = ""
    scope: str = ""
    error: str = ""


def parse_challenge(header: str) -> Challenge:
    """Read the Bearer challenge out of a `WWW-Authenticate` header value.

    Args:
        header: The header value; several challenges may share it.

    Returns:
        The Bearer challenge's parameters; all empty when it has none.
    """
    params: dict[str, str] = {}
    bearer = False
    pos = 0
    while match := _ITEM.match(header, pos):
        pos = match.end()
        if match["scheme"]:
            bearer = match["scheme"].lower() == "bearer"
        elif bearer:
            value = match["value"]
            if value.startswith('"'):
                value = re.sub(r"\\(.)", r"\1", value[1:-1])
            params.setdefault(match["name"].lower(), value)
    return Challenge(
        resource_metadata=params.get("resource_metadata", ""),
        scope=params.get("scope", ""),
        error=params.get("error", ""),
    )
