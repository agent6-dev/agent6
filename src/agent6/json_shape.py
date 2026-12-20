# SPDX-License-Identifier: Apache-2.0
"""Narrow decoded containers without assuming the types of their values."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TypeIs


def is_object(value: object) -> TypeIs[dict[str, object]]:
    """Return whether value is a dict with only string keys."""
    return isinstance(value, dict) and _string_keys(value)


def is_array(value: object) -> TypeIs[list[object]]:
    """Return whether value is a list."""
    return isinstance(value, list)


def is_sequence(value: object) -> TypeIs[list[object] | tuple[object, ...]]:
    """Return whether value is a list or tuple."""
    return isinstance(value, (list, tuple))


def is_mapping(value: object) -> TypeIs[Mapping[str, object]]:
    """Return whether value is a mapping with only string keys."""
    return isinstance(value, Mapping) and _string_keys(value)


def _string_keys(keys: Iterable[object]) -> bool:
    return all(isinstance(key, str) for key in keys)
