# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`valid_unicode` joins a split surrogate pair and replaces a lone surrogate with U+FFFD."""

from __future__ import annotations

import os

import pytest

from agent6 import unicode_text


@pytest.mark.parametrize(
    ("text", "valid"),
    [
        ("hi \ud800 there", "hi \ufffd there"),
        ("tail \ud83d", "tail \ufffd"),
        ("\ude00 head", "\ufffd head"),
        ("done " + "\ud83d" + "\ude00", "done \U0001f600"),
        ("\ude00\ud83d", "\ufffd\ufffd"),
        (os.fsdecode(b"bad\xffname.txt"), "bad\ufffdname.txt"),
    ],
)
def test_a_string_comes_back_valid(text: str, valid: str) -> None:
    """A lone surrogate crashed every UTF-8 writer of the run: the snapshot, the jail, the cap."""
    assert unicode_text.valid_unicode(text) == valid
    valid.encode("utf-8")


def test_a_valid_string_is_the_same_object() -> None:
    text = "plain é \U0001f600"
    assert unicode_text.valid_unicode(text) is text


def test_containers_are_walked_and_other_values_kept() -> None:
    value = {"k\ud800": ["a\ud800", ("b\udcff", 3)], "n": None, "f": 1.5}
    assert unicode_text.valid_unicode(value) == {
        "k\ufffd": ["a\ufffd", ("b\ufffd", 3)],
        "n": None,
        "f": 1.5,
    }
