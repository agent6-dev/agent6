"""Remove one MCP server's private inputs from its output, before quoting or clipping."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from typing import Any
from urllib import parse

from agent6 import json_shape

REDACTED = "<REDACTED>"


def arguments(argv: tuple[str, ...]) -> tuple[str, ...]:
    """Return the argv and each option value a server can echo separately."""
    return (*argv, *(arg.partition("=")[2] for arg in argv if arg.startswith("-")))


def query_values(url: str) -> tuple[str, ...]:
    """Return the raw query and each value as sent or decoded by the server."""
    query = url.partition("?")[2]
    values = [query]
    for field in query.split("&"):
        value = field.split("=", 1)[-1]
        values.extend((value, parse.unquote(value), parse.unquote_plus(value)))
    return tuple(values)


@dataclasses.dataclass(frozen=True, slots=True, repr=False)
class Redactor:
    """A snapshot of one server's nonempty private values, longest first."""

    values: tuple[str, ...] = ()

    def including(self, values: Iterable[str]) -> Redactor:
        """Return a snapshot that also covers these values."""
        unique = set(self.values).union(values)
        unique.discard("")
        return Redactor(tuple(sorted(unique, key=len, reverse=True)))

    def text(self, text: str) -> str:
        """Return text without literal echoes before the caller escapes or bounds it."""
        # Insert markers last: even a letter of the marker can be a private value.
        parts = [text]
        for value in self.values:
            if value in text:
                parts = [piece for part in parts for piece in part.split(value)]
        return REDACTED.join(parts)

    def clean(self, value: object) -> Any:
        """Return JSON with strings and keys scrubbed, leaving the wire message intact."""
        if not self.values:
            return value
        if isinstance(value, str):
            return self.text(value)
        if json_shape.is_array(value):
            return [self.clean(item) for item in value]
        if json_shape.is_object(value):
            return {self.text(k): self.clean(v) for k, v in value.items()}
        return value


EMPTY = Redactor()
