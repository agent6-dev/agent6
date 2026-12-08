"""Counts agree with regular and irregular nouns."""

from __future__ import annotations

from agent6 import grammar


def test_plural() -> None:
    assert grammar.plural(1, "path") == "1 path"
    assert grammar.plural(2, "path") == "2 paths"
    assert grammar.plural(0, "entry", "entries") == "0 entries"
    assert grammar.plural(1, "entry", "entries") == "1 entry"
