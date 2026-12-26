"""Remove one MCP server's private inputs from its output, before quoting or clipping."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from typing import Any
from urllib import parse

from agent6 import json_shape

REDACTED = "<REDACTED>"


def arguments(args: tuple[str, ...]) -> tuple[str, ...]:
    """Return the editor's arguments and each value after the first '='."""
    return (*args, *(arg.partition("=")[2] for arg in args))


def display_url(url: str) -> str:
    """Return the endpoint for a notice without printing the server's query."""
    endpoint, _, query = url.partition("?")
    return f"{endpoint}?{REDACTED}" if query else url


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

    def contains(self, value: object, *, keys_only: bool = False) -> bool:
        """Return whether a JSON key or, unless keys_only, a string or number has a match."""
        if not self.values:
            return False
        if json_shape.is_object(value):
            return any(
                self.contains(k) or self.contains(v, keys_only=keys_only) for k, v in value.items()
            )
        if json_shape.is_array(value):
            return any(self.contains(item, keys_only=keys_only) for item in value)
        if keys_only or value is None or isinstance(value, bool):
            return False
        text = str(value)
        return any(v in text for v in self.values)

    def clean(self, value: object) -> Any:
        """Return filtered values without changing keys or normalizing number matches."""
        if not self.values:
            return value
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return REDACTED if str(value) in self.values else value
        if json_shape.is_array(value):
            return [self.clean(item) for item in value]
        if json_shape.is_object(value):
            return {k: self.clean(v) for k, v in value.items()}
        return value

    def diagnostic(self, value: object) -> Any:
        """Return a marker for JSON with private keys rather than merging fields."""
        return REDACTED if self.contains(value, keys_only=True) else self.clean(value)


EMPTY = Redactor()
