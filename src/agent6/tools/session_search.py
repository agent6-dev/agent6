# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Fit a session search and its matching memory facts on one page."""

from __future__ import annotations

import dataclasses
import io
import pathlib
from collections.abc import Iterator

from agent6 import terminal
from agent6.context import memory

_FACT_MAX = 10
_PREVIEW = 200


@dataclasses.dataclass(frozen=True, slots=True)
class Groups:
    """Ranked blocks of lines and the notes that travel with them."""

    blocks: tuple[str, ...]
    order: str
    more: bool = False
    note: str = ""

    def _notes(self, count: int) -> tuple[str, ...]:
        cut = self.more or count < len(self.blocks)
        limit = f"(only the {count} {self.order} are shown; narrow with `query`)" if cut else ""
        return tuple(line for line in (limit, self.note) if line)

    def page(self, max_chars: int) -> tuple[tuple[str, ...], int]:
        """Return whole blocks that fit, clipping only an oversized first block."""
        count = len(self.blocks)
        size = sum(len(b) + 1 for b in self.blocks) - 1
        while count:
            notes = self._notes(count)
            room = max_chars - sum(len(note) + 1 for note in notes)
            if size <= room:
                text = "\n".join(self.blocks[:count])
                break
            if count == 1:
                text = self.blocks[0][: room - 1] + "…"
                break
            count -= 1
            size -= len(self.blocks[count]) + 1
        else:
            return self._notes(0), 0
        return (*text.split("\n"), *notes), count

    def first_line_cost(self) -> int:
        """Return the space reserved for the first header and any notices."""
        header = self.blocks[0].partition("\n")[0] if self.blocks else ""
        return len(header) + self.notice_cost()

    def notice_cost(self) -> int:
        """Return the space for notices when at most the first block fits."""
        notes = self._notes(min(1, len(self.blocks)))
        return len("\n".join(notes)) + bool(notes and self.blocks)


def _matching_lines(text: io.TextIOWrapper, words: set[str]) -> Iterator[tuple[str, set[str]]]:
    """Yield each matching line's preview and words, even across chunk boundaries."""
    overlap = max(map(len, words)) - 1
    carry = prefix = ""
    hits: set[str] = set()
    while chunk := text.read(64 << 10):
        for part in chunk.splitlines(keepends=True):
            line = part.rstrip("\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029")
            folded = carry + line.casefold()
            hits.update(word for word in words if word in folded)
            if len(prefix) <= _PREVIEW:
                prefix += terminal.scrub_terminal_controls(line)[: _PREVIEW + 1 - len(prefix)]
            if line == part:
                carry = folded[-overlap:] if overlap else ""
                continue
            if hits:
                yield terminal.line_preview(prefix, limit=_PREVIEW), hits
            carry = prefix = ""
            hits = set()
    if hits:
        yield terminal.line_preview(prefix, limit=_PREVIEW), hits


def _fact_preview(path: pathlib.Path, words: set[str]) -> str | None:
    """Return the first line matching all words, else the first partial hit of a matching fact."""
    seen: set[str] = set()
    first = None
    try:
        with memory.open_fact(path) as file:
            if file is not None:
                with io.TextIOWrapper(file, encoding="utf-8", errors="replace") as text:
                    for preview, hits in _matching_lines(text, words):
                        if hits == words:
                            return preview
                        seen.update(hits)
                        if first is None:
                            first = preview
    except OSError:
        return None
    return first if seen == words else None


def memory_matches(state_dir: pathlib.Path, query: str) -> Groups:
    """Return up to ten matching facts from the run's own store, most recent write first."""
    words = set(query.casefold().split())
    lines: list[str] = []
    if words:
        use = memory.read_use(state_dir)
        stamps = {name: touch for name, item in use.items() if (touch := item.updated)}
        files = memory.store_entries(state_dir)
        files.sort(key=lambda p: stamps[p.stem].at if p.stem in stamps else "", reverse=True)
        for path in files:
            if (preview := _fact_preview(path, words)) is None:
                continue
            stamp = stamps.get(path.stem)
            by = f"written {stamp.at[:10]} by {stamp.session}" if stamp else "no write recorded"
            lines.append(f"{path.name} ({by}): {preview}")
            if len(lines) > _FACT_MAX:
                break
    return Groups(tuple(lines[:_FACT_MAX]), "last written", more=len(lines) > _FACT_MAX)
