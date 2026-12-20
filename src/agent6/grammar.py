# SPDX-License-Identifier: Apache-2.0
"""Format counts for operator-facing text."""

from __future__ import annotations


def plural(n: int, singular: str, plural: str | None = None) -> str:
    """Return the count with the right noun form."""
    word = singular if n == 1 else (plural or singular + "s")
    return f"{n} {word}"


def clear_line(dropped: int, *, reason: str, kept: list[str]) -> str:
    """Return the clear notice with the counts available live or on replay."""
    cause = " at task start" if reason == "task" else ""
    items = ", ".join(["the task", *kept])
    return (
        f"context cleared{cause}: {plural(dropped, 'message')} dropped; "
        f"kept {items}. The session continues."
    )
