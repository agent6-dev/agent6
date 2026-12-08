# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Parse JSON that agent6 did not write, refusing what Python cannot hold as malformed JSON.

`json.loads` raises a plain `ValueError` for an integer past `sys.get_int_max_str_digits()`
digits, `RecursionError` for deep nesting and `UnicodeDecodeError` for bytes in no encoding
JSON allows. A site that catches `json.JSONDecodeError` for bad syntax crashes on each;
through `loads` all three arrive as a `json.JSONDecodeError`.
"""

from __future__ import annotations

import contextlib
import json
import sys
from collections.abc import Callable, Iterator
from typing import Any, NoReturn


class JSONLimitError(json.JSONDecodeError):
    """The text is JSON, but it nests too deeply or holds an integer too long for Python.

    A `json.JSONDecodeError`, so every site takes the path bad syntax takes.
    """

    def __init__(self, msg: str, doc: str | bytes) -> None:
        super().__init__(msg, doc if isinstance(doc, str) else "", 0)
        self.args = (msg,)  # no line and column: the limit is not at a position


class _LongIntegerError(Exception):
    """An integer `int` refuses to convert, carrying its digit count."""

    def __init__(self, digits: int) -> None:
        super().__init__(digits)
        self.digits = digits


def _parse_int(text: str) -> int:
    """Return a JSON integer.

    Raises:
        _LongIntegerError: The integer has more digits than `int` converts.
    """
    try:
        return int(text)
    except ValueError as exc:
        raise _LongIntegerError(len(text.lstrip("-"))) from exc


def refuse_constant(constant: str) -> NoReturn:
    """Refuse `NaN`, `Infinity` and `-Infinity`, which `json.loads` accepts and JSON lacks.

    Pass it as `parse_constant`.

    Raises:
        ValueError: Always.
    """
    raise ValueError(f"{constant} is not a JSON value")


@contextlib.contextmanager
def _limits_as_malformed(text: str | bytes) -> Iterator[None]:
    """Raise Python's nesting and integer limits as `JSONLimitError`.

    Raises:
        JSONLimitError: The text nests too deeply or holds an integer too long for Python.
    """
    try:
        yield
    except RecursionError as exc:
        raise JSONLimitError("the value nests too deeply to parse", text) from exc
    except _LongIntegerError as exc:
        limit = sys.get_int_max_str_digits()
        raise JSONLimitError(
            f"an integer has {exc.digits} digits; the limit is {limit}", text
        ) from exc


def loads(text: str | bytes, *, parse_constant: Callable[[str], Any] | None = None) -> Any:
    """Parse JSON as `json.loads` does.

    Args:
        text: The JSON text.
        parse_constant: Called for `NaN`, `Infinity` and `-Infinity`, as `json.loads` calls it.

    Returns:
        The value.

    Raises:
        JSONDecodeError: The text is not JSON, as `json.loads` raises it, or bytes that do not
            decode.
        JSONLimitError: The text nests too deeply or holds an integer too long for Python.
    """
    if isinstance(text, bytes):
        try:
            text = text.decode(json.detect_encoding(text), "surrogatepass")  # as `json.loads` does
        except UnicodeDecodeError as exc:
            valid = exc.object[: exc.start].decode(exc.encoding, "surrogatepass")
            name = exc.encoding.removesuffix("-sig").upper()
            raise json.JSONDecodeError(f"Invalid {name}", valid, len(valid)) from exc
    elif text.startswith("\ufeff"):  # Python's own text advises utf-8-sig
        raise json.JSONDecodeError("Unexpected byte order mark (U+FEFF)", text, 0)
    with _limits_as_malformed(text):
        return json.loads(text, parse_int=_parse_int, parse_constant=parse_constant)


def raw_decode(text: str, index: int = 0, *, strict: bool = True) -> tuple[Any, int]:
    """Parse the JSON value that starts at `index`, as `json.JSONDecoder.raw_decode` does.

    Args:
        text: The text holding the value.
        index: Where the value starts.
        strict: False lets a raw control character into a string.

    Returns:
        The value and the index just past it; what follows is not read.

    Raises:
        JSONDecodeError: No JSON value starts at `index`, as `raw_decode` raises it.
        JSONLimitError: The value nests too deeply or holds an integer too long for Python.
    """
    decoder = json.JSONDecoder(parse_int=_parse_int, strict=strict)
    with _limits_as_malformed(text):
        return decoder.raw_decode(text, index)
