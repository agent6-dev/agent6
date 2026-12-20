# SPDX-License-Identifier: Apache-2.0
"""Check decoded containers without inspecting their values."""

from __future__ import annotations

import collections
from collections.abc import Mapping
from typing import assert_type

import pytest

from agent6 import json_shape


class _Object(dict[str, object]):
    pass


class _Array(list[object]):
    pass


@pytest.mark.parametrize(
    ("value", "is_object", "is_mapping", "is_array", "is_sequence"),
    [
        ({}, True, True, False, False),
        (_Object(nested={1: None}), True, True, False, False),
        (collections.UserDict({"key": object()}), False, True, False, False),
        ({"key": 0, 1: None}, False, False, False, False),
        (collections.UserDict({"key": 0, 1: None}), False, False, False, False),
        ([], False, False, True, True),
        (_Array([{1: None}]), False, False, True, True),
        ((), False, False, False, True),
        ((object(),), False, False, False, True),
        ("text", False, False, False, False),
        (b"bytes", False, False, False, False),
        (42, False, False, False, False),
        (None, False, False, False, False),
    ],
)
def test_container_shapes(
    value: object, is_object: bool, is_mapping: bool, is_array: bool, is_sequence: bool
) -> None:
    assert json_shape.is_object(value) is is_object
    assert json_shape.is_mapping(value) is is_mapping
    assert json_shape.is_array(value) is is_array
    assert json_shape.is_sequence(value) is is_sequence


def test_narrowing_keeps_values_opaque() -> None:
    value: object = {"key": [1]}
    assert json_shape.is_object(value)
    assert_type(value, dict[str, object])
    items = value["key"]
    assert json_shape.is_array(items)
    assert_type(items, list[object])
    assert items == [1]

    mapping: object = collections.UserDict({"key": (2,)})
    assert json_shape.is_mapping(mapping)
    assert_type(mapping, Mapping[str, object])
    sequence = mapping["key"]
    assert json_shape.is_sequence(sequence)
    assert_type(sequence, list[object] | tuple[object, ...])
    assert sequence == (2,)
