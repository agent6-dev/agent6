# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A command's output as the launcher keeps it (`jail/src/capture.rs`), and its gap marker."""

from __future__ import annotations

import collections
import dataclasses
import re

# Where the middle of a stream past 8 MiB was dropped; the group is the bytes omitted.
GAP = re.compile(
    r"^\[agent6-jail] output over the retained cap; (\d+) bytes omitted here(?:\n|$)", re.MULTILINE
)
# The most one read of a stream returns.
READ_BYTES = 64 * 1024
# The first bytes kept of both streams together, and again the last.
_RETAIN_BYTES = 4 * 1024 * 1024


@dataclasses.dataclass(slots=True)
class Excerpt:
    """The head and the tail of a command's two streams, for a command the launcher does not run.

    Attributes:
        head: The first reads, each with the index of its stream.
        head_bytes: Their size.
        tail: The last reads.
        tail_bytes: Their size.
        dropped: The bytes each stream lost between them.
    """

    head: list[tuple[int, bytes]] = dataclasses.field(default_factory=list)
    head_bytes: int = 0
    tail: collections.deque[tuple[int, bytes]] = dataclasses.field(
        default_factory=collections.deque
    )
    tail_bytes: int = 0
    dropped: list[int] = dataclasses.field(default_factory=lambda: [0, 0])

    def add(self, stream: int, read: bytes) -> None:
        """Keep one read of a stream, dropping the oldest reads of a full tail."""
        if self.head_bytes < _RETAIN_BYTES:
            self.head_bytes += len(read)
            self.head.append((stream, read))
            return
        self.tail_bytes += len(read)
        self.tail.append((stream, read))
        while self.tail_bytes > _RETAIN_BYTES:
            source, lost = self.tail.popleft()
            self.tail_bytes -= len(lost)
            self.dropped[source] += len(lost)

    def text(self, stream: int) -> str:
        """Return what is kept of a stream, decoded lossily, with a marker where it was cut."""
        head, tail = (
            b"".join(r for s, r in kept if s == stream) for kept in (self.head, self.tail)
        )
        lost = self.dropped[stream]
        gap = f"\n[agent6-jail] output over the retained cap; {lost} bytes omitted here\n"
        return (head + (gap.encode() if lost else b"") + tail).decode(errors="replace")
