# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
r"""Make text that enters a run or a session valid Unicode.

A JSON `\udXXX` escape and a name decoded with `surrogateescape` give Python strings that
hold lone surrogates, which `model_dump_json`, a UTF-8 file write and the jail's protocol
refuse.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import cast


def _valid_dict(value: Mapping[object, object]) -> dict[object, object]:
    return {valid_unicode(k): valid_unicode(v) for k, v in value.items()}


def _valid_items(values: Iterable[object]) -> Iterator[object]:
    return map(valid_unicode, values)


def valid_unicode[T](value: T) -> T:
    """Return the value with every string in it valid Unicode.

    A high surrogate followed by a low one joins into their character, as a pair split
    across two streamed pieces arrives; every other surrogate becomes U+FFFD. Lists,
    tuples, and dict keys and values are walked; any other value returns unchanged.

    Args:
        value: A string, or a JSON-shaped value holding strings.

    Returns:
        The value with valid strings: the same string when it was valid, new containers.
    """
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            text = value.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
            return cast(T, text)
        return value
    if isinstance(value, dict):
        return cast(T, _valid_dict(value))
    if isinstance(value, list):
        return cast(T, list(_valid_items(value)))
    if isinstance(value, tuple):
        return cast(T, tuple(_valid_items(value)))
    return value
