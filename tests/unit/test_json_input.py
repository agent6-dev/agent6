# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for agent6.json_input: Python's JSON limits arrive as malformed JSON."""

from __future__ import annotations

import json

import pytest

from agent6 import json_input


def test_loads_returns_what_json_loads_returns() -> None:
    text = '{"a": [1, 2.5, "x", null, true], "b": -7}'
    assert json_input.loads(text) == json.loads(text)
    assert json_input.loads(text.encode()) == json.loads(text)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("1" * 5000, "an integer has 5000 digits; the limit is 4300"),
        ("[-" + "1" * 4301 + "]", "an integer has 4301 digits; the limit is 4300"),
        ("[" * 100_000 + "]" * 100_000, "the value nests too deeply to parse"),
    ],
    ids=["long-int", "long-negative-int", "deep-nesting"],
)
def test_a_limit_is_a_json_decode_error_without_a_position(text: str, message: str) -> None:
    """`json.loads` raises ValueError past 4,300 digits and RecursionError on deep nesting."""
    with pytest.raises(json.JSONDecodeError) as raised:
        json_input.loads(text)
    assert str(raised.value) == message


def test_bad_syntax_raises_as_json_loads_raises() -> None:
    with pytest.raises(json.JSONDecodeError, match="Expecting value: line 1 column 1"):
        json_input.loads("nope")


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b'{"a": "\xff"}', "Invalid UTF-8: line 1 column 8 (char 7)"),
        (b'{"a":\n "\xc3"}', "Invalid UTF-8: line 2 column 3 (char 8)"),
    ],
    ids=["first-line", "second-line"],
)
def test_bytes_that_do_not_decode_are_a_json_decode_error_at_their_place(
    data: bytes, message: str
) -> None:
    """`json.loads` raises UnicodeDecodeError, which a `json.JSONDecodeError` handler misses."""
    with pytest.raises(json.JSONDecodeError) as raised:
        json_input.loads(data)
    assert str(raised.value) == message


def test_bytes_decode_as_json_loads_decodes_them() -> None:
    """A UTF-8 byte order mark and UTF-16 decode, as `json.loads` decodes them."""
    for data in (b'\xef\xbb\xbf{"a": 1}', '{"a": 1}'.encode("utf-16")):
        assert json_input.loads(data) == {"a": 1}


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("1" * 5000, "an integer has 5000 digits; the limit is 4300"),
        ("[" * 100_000 + "]" * 100_000, "the value nests too deeply to parse"),
    ],
    ids=["long-int", "deep-nesting"],
)
def test_raw_decode_refuses_a_limit_as_malformed(text: str, message: str) -> None:
    """`raw_decode` raised ValueError and RecursionError past a `json.JSONDecodeError` handler."""
    with pytest.raises(json.JSONDecodeError) as raised:
        json_input.raw_decode(f"x {text} y", 2)
    assert str(raised.value) == message


def test_raw_decode_returns_the_value_and_where_it_ends() -> None:
    assert json_input.raw_decode('x {"a": "\t"} y', 2, strict=False) == ({"a": "\t"}, 12)
