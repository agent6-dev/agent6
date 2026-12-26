# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Fit a session search and its matching memory facts on one page, and run its ripgrep."""

from __future__ import annotations

import bisect
import dataclasses
import io
import os
import pathlib
import subprocess
import time
from collections.abc import Callable, Iterable, Iterator

from agent6 import terminal
from agent6.context import memory
from agent6.sandbox import ripgrep
from agent6.tools import tool_errors

_FACT_MAX = 10
_PREVIEW = 200

# The limits hold `rg` at 42 MB where one pattern took 535 MB.
LIMITS = ("--regex-size-limit=10M", "--dfa-size-limit=10M")
_BATCH_BYTES = 4 << 20
_CONTINUATION = bytes(range(0x80, 0xC0))  # the bytes of a UTF-8 character after its first
# agent6's own `full` jail has no /dev/fd: /proc/self/fd names the same descriptors there.
_FD_DIR = "/dev/fd" if pathlib.Path("/dev/fd").is_dir() else "/proc/self/fd"
_NO_TIME = "ripgrep used the 10 s one search gets; an id, kinds or a simpler pattern shortens it"


@dataclasses.dataclass(slots=True)
class Regex:
    """One `read_session` call's ripgrep pattern, and the run time the call has left."""

    pattern: str
    rg: str
    left: float = 10.0  # seconds of ripgrep run time this call has left

    def find[T](self, items: Iterable[T], text: Callable[[T], str]) -> Iterator[tuple[T, int]]:
        """Yield each matching item, in order, with the character offset of its first match.

        Lazy: `rg` runs once on each batch of up to 4 MiB of text, and not after the caller stops.

        Args:
            items: The items to search.
            text: An item's text; each of its lines is a line for `rg`.

        Yields:
            A matching item and the offset, from 0, in its whole text.

        Raises:
            ToolError: `rg` did not start, failed, or used up the call's time.
        """
        batch: list[tuple[T, str]] = []
        lines: list[bytes] = []
        size = 0
        for item in items:
            body = text(item)
            # A text's own final newline ends its last line; an empty text is one empty line.
            raw = body.encode("utf-8", "surrogatepass") + (b"" if body.endswith("\n") else b"\n")
            if batch and size + len(raw) > _BATCH_BYTES:
                yield from self._matches(batch, lines)
                batch.clear()
                lines.clear()
                size = 0
            batch.append((item, body))
            lines.append(raw)
            size += len(raw)
        if batch:
            yield from self._matches(batch, lines)

    def _matches[T](
        self, batch: list[tuple[T, str]], lines: list[bytes]
    ) -> Iterator[tuple[T, int]]:
        """Yield a batch's matching items from the `LINE:COLUMN:text` rows of one run."""
        firsts: list[int] = []
        line = 1
        for raw in lines:
            firsts.append(line)
            line += raw.count(b"\n")
        last = -1
        # A row ends at `\n` alone, and its text can hold `\r` and `:`.
        for row in io.BytesIO(self._run(b"".join(lines))):
            number, column, shown = row.split(b":", 2)
            index = bisect.bisect_right(firsts, int(number)) - 1
            if index == last:
                continue
            last = index
            item, body = batch[index]
            start = 0
            for _ in range(int(number) - firsts[index]):
                start = body.index("\n", start) + 1
            # COLUMN counts bytes from 1: the characters before it are the bytes that start one.
            yield item, start + len(shown[: int(column) - 1].translate(None, _CONTINUATION))

    def _run(self, data: bytes) -> bytes:
        """Return ripgrep's rows for one batch, the pattern on a pipe and the batch on stdin.

        Args:
            data: The batch's lines.

        Returns:
            ripgrep's standard output.

        Raises:
            ToolError: `rg` did not start, exited above 1, was killed, or used up the call's time.
        """
        if self.left <= 0:
            raise tool_errors.ToolError(_NO_TIME)
        started = time.monotonic()
        try:
            r, w = os.pipe()
            try:
                try:
                    # At most 4,001 bytes: an empty pipe takes them before any reader starts.
                    os.write(w, self.pattern.encode() + b"\n")
                finally:
                    os.close(w)
                argv = [self.rg, *ripgrep.ARGS, *LIMITS, "--line-number", "--column", "--file"]
                process = subprocess.Popen(
                    [*argv, f"{_FD_DIR}/{r}", "-"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env={},
                    pass_fds=(r,),
                )
            finally:
                os.close(r)
        except OSError as exc:
            # Not an OSError: a reader of journals and facts takes one for a file it cannot read.
            raise tool_errors.ToolError(
                f"ripgrep did not start: {self.rg}: {exc.strerror or exc};"
                " without regex, query matches words"
            ) from exc
        with process:
            try:
                rows, errors = process.communicate(data, timeout=self.left)
            except subprocess.TimeoutExpired:
                self.left = 0.0
                raise tool_errors.ToolError(_NO_TIME) from None
            finally:
                process.kill()  # does nothing once ripgrep has exited
        self.left -= time.monotonic() - started
        code = process.returncode
        if code < 0:
            raise tool_errors.ToolError(f"ripgrep was killed by signal {-code}")
        if code > 1:
            detail = errors.decode("utf-8", "replace").strip().partition("\n\n")[0][:500]
            raise tool_errors.ToolError(f"ripgrep exit {code}" + (f": {detail}" if detail else ""))
        return rows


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


def _fact_texts(files: list[pathlib.Path]) -> Iterator[tuple[pathlib.Path, str]]:
    """Yield each fact that can be read, with its whole text."""
    for path in files:
        try:
            with memory.open_fact(path) as file:
                if file is None:
                    continue
                with io.TextIOWrapper(file, encoding="utf-8", errors="replace") as text:
                    whole = text.read()
        except OSError:
            continue
        yield path, whole


def _previews(
    files: list[pathlib.Path], words: set[str], regex: Regex | None
) -> Iterator[tuple[pathlib.Path, str]]:
    """Yield each matching fact with the line that shows its match."""
    if regex is None:
        for path in files:
            if (preview := _fact_preview(path, words)) is not None:
                yield path, preview
        return
    for (path, whole), offset in regex.find(_fact_texts(files), lambda fact: fact[1]):
        end = whole.find("\n", offset)
        line = whole[whole.rfind("\n", 0, offset) + 1 : len(whole) if end < 0 else end]
        cut = terminal.scrub_terminal_controls(line)[: _PREVIEW + 1]
        yield path, terminal.line_preview(cut, limit=_PREVIEW)


def memory_matches(state_dir: pathlib.Path, query: str, regex: Regex | None = None) -> Groups:
    """Return up to ten matching facts from the run's own store, most recent write first."""
    words = set(query.casefold().split())
    lines: list[str] = []
    if words or regex is not None:
        use = memory.read_use(state_dir)
        stamps = {name: touch for name, item in use.items() if (touch := item.updated)}
        files = memory.store_entries(state_dir)
        files.sort(key=lambda p: stamps[p.stem].at if p.stem in stamps else "", reverse=True)
        for path, preview in _previews(files, words, regex):
            stamp = stamps.get(path.stem)
            by = f"written {stamp.at[:10]} by {stamp.session}" if stamp else "no write recorded"
            lines.append(f"{path.name} ({by}): {preview}")
            if len(lines) > _FACT_MAX:
                break
    return Groups(tuple(lines[:_FACT_MAX]), "last written", more=len(lines) > _FACT_MAX)
