# SPDX-License-Identifier: Apache-2.0
"""Format counts for operator-facing text."""

from __future__ import annotations


def plural(n: int, singular: str, plural: str | None = None) -> str:
    """Return the count with the right noun form."""
    word = singular if n == 1 else (plural or singular + "s")
    return f"{n} {word}"
