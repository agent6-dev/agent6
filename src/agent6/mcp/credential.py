# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The credential a `url` MCP server's requests carry: the contract the HTTP transport holds."""

from __future__ import annotations

import dataclasses
from typing import Protocol


@dataclasses.dataclass(frozen=True, slots=True)
class Bearer:
    """What the next request carries: a token, a problem, or neither.

    Attributes:
        token: The access token to send; "" sends none.
        problem: Why the call fails at once, naming the server; "" when the request may go.
    """

    token: str = dataclasses.field(default="", repr=False)
    problem: str = ""

    def __post_init__(self) -> None:
        """Refuse a token and a problem together.

        Raises:
            ValueError: Both are set.
        """
        if self.token and self.problem:
            raise ValueError("a bearer carries a token or a problem, never both")


def sign_in_command(name: str) -> str:
    """Return the words that end an error text with the command that signs in to a server."""
    return f"run agent6 connect mcp.{name}"


def needs_sign_in(name: str) -> str:
    """Return the text of a call that fails because the server wants a sign-in agent6 lacks.

    Args:
        name: The server's name under `mcp.servers`.

    Returns:
        The text, naming the command that signs in.
    """
    return f"server {name!r} needs a sign-in: {sign_in_command(name)}"


def headers_or_sign_in(name: str) -> str:
    """Return the text of a 401 from a server with private headers and no stored sign-in.

    A header the server refuses and a sign-in agent6 lacks give the same 401.

    Args:
        name: The server's name under `mcp.servers`.

    Returns:
        The text, naming the headers' table and the command that signs in.
    """
    return (
        f"server {name!r} returned HTTP 401: check [mcp.servers.{name}.headers] in secrets.toml;"
        f" if the server supports OAuth, {sign_in_command(name)}"
    )


class Credential(Protocol):
    """A server's sign-in as its requests see it.

    No method raises for anything a server, a sign-in service or the stored file can cause:
    a failure is a problem text. Two tool calls may use one credential at once.
    """

    def bearer(self) -> Bearer:
        """Return what the next request carries, refreshing a token close to its expiry first."""
        ...

    def rejected(self, token: str) -> Bearer:
        """Return what to carry after the server answered 401 to a request.

        Args:
            token: The token the refused request carried; "" when it carried none.
        """
        ...

    def wants_scope(self, scopes: str) -> str:
        """Record the scopes a 403 `insufficient_scope` named, for the next sign-in to ask for.

        Args:
            scopes: The scopes the server named, space-separated.

        Returns:
            The `sign_in_command` that asks for them; "" when there is none to name.
        """
        ...

    def secrets(self) -> tuple[str, ...]:
        """Return every value an error text must never show, as they are now."""
        ...
