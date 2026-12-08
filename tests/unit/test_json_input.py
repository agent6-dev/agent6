# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for agent6.json_input: Python's JSON limits arrive as malformed JSON."""

from __future__ import annotations

import json
from typing import NoReturn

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
        ("[" * 100_000 + "]" * 100_000, "the value is nested 100000 levels deep; the limit is 100"),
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
        ("[" * 100_000 + "]" * 100_000, "the value is nested 100000 levels deep; the limit is 100"),
    ],
    ids=["long-int", "deep-nesting"],
)
def test_raw_decode_refuses_a_limit_as_malformed(text: str, message: str) -> None:
    """`raw_decode` raised ValueError and RecursionError past a `json.JSONDecodeError` handler."""
    with pytest.raises(json.JSONDecodeError) as raised:
        json_input.raw_decode(f"x {text} y", 2)
    assert str(raised.value) == message


def _overflow(*_args: object, **_kwargs: object) -> NoReturn:
    raise RecursionError


@pytest.mark.parametrize(
    ("text", "depth"),
    [("[" * 500 + "]" * 500, 500), ('{"a": "[[[", "b": ' + "[" * 200 + "]" * 200 + "}", 201)],
    ids=["arrays", "brackets-in-a-string"],
)
def test_a_parser_overflow_names_the_depth_the_text_holds(
    monkeypatch: pytest.MonkeyPatch, text: str, depth: int
) -> None:
    """An 8 MiB stack read `nests too deeply to parse` where a 16 MiB stack named the depth."""
    monkeypatch.setattr(json, "loads", _overflow)
    with pytest.raises(json_input.JSONDepthError) as raised:
        json_input.loads(text)
    assert str(raised.value) == f"the value is nested {depth} levels deep; the limit is 100"


def test_a_parser_overflow_in_raw_decode_measures_the_value_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(json.JSONDecoder, "raw_decode", _overflow)
    text = "x " + "[" * 150 + "]" * 150 + " " + "[" * 300
    with pytest.raises(json_input.JSONDepthError) as raised:
        json_input.raw_decode(text, 2)
    assert str(raised.value) == "the value is nested 150 levels deep; the limit is 100"


def test_an_overflow_on_a_text_within_the_limit_stays_a_recursion_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The text is not why the stack ran out, so it is not refused as malformed."""
    monkeypatch.setattr(json, "loads", _overflow)
    with pytest.raises(RecursionError):
        json_input.loads('["' + "[" * 500 + '"]')


def test_raw_decode_returns_the_value_and_where_it_ends() -> None:
    assert json_input.raw_decode('x {"a": "\t"} y', 2, strict=False) == ({"a": "\t"}, 12)


@pytest.mark.parametrize(
    ("text", "depth"), [("[" * 101 + "]" * 101, 101), ('{"a": ' + "[" * 150 + "]" * 150 + "}", 151)]
)
def test_a_value_nested_past_max_depth_is_a_json_decode_error(text: str, depth: int) -> None:
    """A value Python parses still overflowed a recursive reader after the parse."""
    message = f"the value is nested {depth} levels deep; the limit is 100"
    with pytest.raises(json_input.JSONDepthError) as raised:
        json_input.loads(text)
    assert str(raised.value) == message and isinstance(raised.value, json.JSONDecodeError)
    with pytest.raises(json_input.JSONDepthError, match=message):
        json_input.raw_decode(f"x {text} y", 2)


def test_a_value_at_max_depth_parses() -> None:
    text = "[" * json_input.MAX_DEPTH + "]" * json_input.MAX_DEPTH
    assert json_input.loads(text) == json.loads(text)
    assert json_input.raw_decode(text + "{" * 200) == (json.loads(text), len(text))


def test_a_text_with_few_brackets_is_not_walked(monkeypatch: pytest.MonkeyPatch) -> None:
    """At most `MAX_DEPTH` opening brackets bounds the depth, so the walk is skipped."""
    walked: list[object] = []

    def walk(value: object) -> None:
        walked.append(value)

    monkeypatch.setattr(json_input, "nesting_problem", walk)
    few = json.dumps({"rows": [[i] for i in range(98)]})  # 100 brackets
    assert json_input.loads(few)["rows"][97] == [97]
    assert json_input.raw_decode(few + " [" * 200)[0]["rows"][0] == [0]
    assert walked == []
    many = json.dumps({"rows": [[i] for i in range(99)]})
    json_input.loads(many)
    assert len(walked) == 1
