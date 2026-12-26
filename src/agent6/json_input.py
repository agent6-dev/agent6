# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Parse JSON that agent6 did not write, refusing what Python cannot hold as malformed JSON.

`json.loads` raises a plain `ValueError` for an integer past `sys.get_int_max_str_digits()`
digits, `RecursionError` for deep nesting and `UnicodeDecodeError` for bytes in no encoding
JSON allows. A site that catches `json.JSONDecodeError` for bad syntax crashes on each;
through `loads` all three arrive as a `json.JSONDecodeError`, and so does a value nested
deeper than `MAX_DEPTH`, which the recursive readers after the parse cannot hold.
"""

from __future__ import annotations

import contextlib
import json
import re
import sys
from collections.abc import Callable, Generator, Iterable
from typing import Any, NoReturn, override

# pydantic reads a journal record 200 levels deep and `copy.deepcopy` overflows near 500.
MAX_DEPTH = 100


class JSONLimitError(json.JSONDecodeError):
    """The text is JSON, but it nests too deeply or holds an integer too long for Python.

    A `json.JSONDecodeError`, so every site takes the path bad syntax takes.
    """

    def __init__(self, msg: str, doc: str) -> None:
        super().__init__(msg, doc, 0)
        self.args = (msg,)  # no line and column: the limit is not at a position


class JSONDepthError(JSONLimitError):
    """The value nests deeper than `MAX_DEPTH`.

    Attributes:
        problem: The depth and the limit without a subject, as `nesting_problem` words them.
    """

    def __init__(self, problem: str, doc: str) -> None:
        super().__init__(f"the value {problem}", doc)
        self.problem = problem


def _children(value: object) -> Iterable[object] | None:
    """Return the children of a container, or None for a scalar."""
    if isinstance(value, dict):
        return value.values()
    if isinstance(value, list):
        return value
    return None


def nesting_problem(value: object) -> str | None:
    """Return why a parsed JSON value nests deeper than `MAX_DEPTH`.

    Args:
        value: The value; a scalar nests 0 levels, a flat list or object 1.

    Returns:
        The problem, naming the depth and the limit; None when the value fits.
    """
    deepest = 0
    pending: list[tuple[object, int]] = [(value, 0)]
    while pending:  # a loop, not recursion: the values it refuses outrun Python's recursion limit
        item, depth = pending.pop()
        children = _children(item)
        if children is None:
            continue
        deepest = max(deepest, depth + 1)
        pending.extend((child, depth + 1) for child in children)
    return None if deepest <= MAX_DEPTH else _nested(deepest)


def _nested(deepest: int) -> str:
    """Return the problem of a value nested `deepest` levels, as every surface words it."""
    return f"is nested {deepest} levels deep; the limit is {MAX_DEPTH}"


_STRING_OR_BRACKET = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"|[][{}]', re.DOTALL)


def _text_depth(text: str, start: int) -> int:
    """Return how deep the brackets of the JSON value at `start` nest, strings skipped.

    Args:
        text: The JSON text.
        start: Where the value starts.

    Returns:
        The deepest level the value opens.
    """
    depth = deepest = 0
    for token in _STRING_OR_BRACKET.finditer(text, start):
        if token[0] in ("[", "{"):
            depth += 1
            deepest = max(deepest, depth)
        elif token[0] in ("]", "}"):
            depth -= 1
            if depth <= 0:  # the value ended
                break
    return deepest


def _within_depth(value: Any, text: str, start: int = 0, end: int | None = None) -> Any:
    """Return the parsed value, refusing one that nests deeper than `MAX_DEPTH`.

    Args:
        value: The value parsed from `text[start:end]`.
        text: The JSON text.
        start: Where the value starts.
        end: Where it ends; None for the end of the text.

    Returns:
        The value.

    Raises:
        JSONDepthError: The value nests deeper than `MAX_DEPTH`.
    """
    # Each level opens a bracket, so a text with few of them skips the walk for two C scans.
    if text.count("[", start, end) + text.count("{", start, end) <= MAX_DEPTH:
        return value
    problem = nesting_problem(value)
    if problem is not None:
        raise JSONDepthError(problem, text)
    return value


class _LongIntegerError(Exception):
    """An integer `int` refuses to convert, carrying its digit count."""

    def __init__(self, digits: int) -> None:
        super().__init__(digits)
        self.digits = digits


def _parse_int(text: str) -> int:
    """Return a JSON integer.

    Args:
        text: The integer's digits, as `json.loads` passes them.

    Returns:
        The integer.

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

    Args:
        constant: The name `json.loads` read.

    Raises:
        ValueError: Always.
    """
    raise ValueError(f"{constant} is not a JSON value")


@contextlib.contextmanager
def _limits_as_malformed(text: str, start: int = 0) -> Generator[None]:
    """Raise Python's nesting and integer limits as `JSONLimitError`.

    Args:
        text: The text being parsed, kept on the error.
        start: Where the parsed value starts.

    Yields:
        Nothing; the parse runs inside.

    Raises:
        JSONDepthError: The parser's stack ran out on a value nested deeper than `MAX_DEPTH`.
        JSONLimitError: The text holds an integer too long for Python.
        RecursionError: The stack ran out on a value within `MAX_DEPTH`.
    """
    try:
        yield
    except RecursionError as exc:
        # The parser's own limit follows the Python version and the stack size; the reason must not.
        deepest = _text_depth(text, start)
        if deepest <= MAX_DEPTH:
            raise
        raise JSONDepthError(_nested(deepest), text) from exc
    except _LongIntegerError as exc:
        limit = sys.get_int_max_str_digits()
        raise JSONLimitError(
            f"an integer has {exc.digits} digits; the limit is {limit}", text
        ) from exc


class _WireFloat(float):
    """A number whose spelling survives rounding and exponent conversion."""

    __slots__ = ("text",)

    def __init__(self, text: str) -> None:
        self.text = text

    @override
    def __str__(self) -> str:
        return self.text


class _NegativeZero(int):
    """The only JSON integer whose spelling int loses."""

    @override
    def __str__(self) -> str:
        return "-0"


def _wire_int(text: str) -> int:
    return _NegativeZero(0) if text == "-0" else _parse_int(text)


def loads(
    text: str | bytes,
    *,
    parse_constant: Callable[[str], Any] | None = None,
    preserve_number_text: bool = False,
) -> Any:
    """Parse JSON as `json.loads` does.

    Args:
        text: The JSON text.
        parse_constant: Called for `NaN`, `Infinity` and `-Infinity`, as `json.loads` calls it.
        preserve_number_text: Make `str(number)` return the input spelling for literal matches.

    Returns:
        The value.

    Raises:
        JSONDecodeError: The text is not JSON, as `json.loads` raises it, or bytes that do not
            decode.
        JSONLimitError: The text nests deeper than `MAX_DEPTH` or holds an integer too long for
            Python.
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
        value = json.loads(
            text,
            parse_int=_wire_int if preserve_number_text else _parse_int,
            parse_float=_WireFloat if preserve_number_text else None,
            parse_constant=parse_constant,
        )
    return _within_depth(value, text)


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
        JSONLimitError: The value nests deeper than `MAX_DEPTH` or holds an integer too long for
            Python.
    """
    decoder = json.JSONDecoder(parse_int=_parse_int, strict=strict)
    with _limits_as_malformed(text, index):
        value, end = decoder.raw_decode(text, index)
    return _within_depth(value, text, index, end), end
