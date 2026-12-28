# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A small fish-style line reader for the CLI message prompts.

Tab previews the matching slash commands with their descriptions below the line
and cycles them; Up and Down recall history; Ctrl-R searches it with the line as
the query; Esc restores what was typed. Enter accepts, Ctrl-C interrupts and
Ctrl-D on an empty line ends input. Hand-rolled on termios: GNU readline's
menu-complete cycles blind and libedit has only plain completion. Unix only;
callers gate on `menu_capable`. The rendering uses CR, erase-below, cursor
movement, reverse and dim only, and never wraps a row, which would break the
cursor-up arithmetic.
"""

from __future__ import annotations

import bisect
import contextlib
import functools
import os
import select
import signal
import sys
from collections.abc import Callable
from typing import Any

from rich import cells

from agent6 import terminal
from agent6.ui import directive_completion
from agent6.ui.cli import terminal_guard

try:
    import termios
    import tty
except ImportError:  # pragma: no cover  # Windows callers gate on menu_capable()
    termios = None
    tty = None

_CSI_FINAL = {
    b"A": "up",
    b"B": "down",
    b"C": "right",
    b"D": "left",
    b"Z": "backtab",
    b"H": "home",
    b"F": "end",
}
_TILDE_SEQ = {b"1~": "home", b"7~": "home", b"4~": "end", b"8~": "end", b"3~": "delete"}
_PASTE_END = b"\x1b[201~"
_CTRL = {
    b"\r": "enter",
    b"\n": "enter",
    b"\t": "tab",
    b"\x7f": "backspace",
    b"\x08": "backspace",
    b"\x03": "interrupt",
    b"\x04": "eof",
    b"\x01": "home",  # Ctrl-A
    b"\x05": "end",  # Ctrl-E
    b"\x15": "kill-line",  # Ctrl-U
    b"\x17": "kill-word",  # Ctrl-W
    b"\x0b": "kill-to-end",  # Ctrl-K
    b"\x0c": "redraw",  # Ctrl-L
    b"\x12": "history-search",  # Ctrl-R
    b"\x1a": "suspend",  # Ctrl-Z
}
# Bracketed paste begins. Closing leaves the last window in scrollback and erases the preview.
_OPEN = "\x1b[?2004h"
_CLOSE = "\r\n\x1b[J\x1b[?2004l"

# History search renders only the newest matches; typing narrows to the rest.
_SEARCH_ROWS = 8
_SEARCH_PROMPT = "search: "


def menu_capable() -> bool:
    """Return whether the reader can own the line: termios exists and both std streams are a tty."""
    return termios is not None and sys.stdin.isatty() and sys.stdout.isatty()


class LineSuperseded(Exception):  # noqa: N818  # a signal, not an error
    """The line being read was answered by another route: `until` held while it waited."""


def read_line_until(fd: int, until: Callable[[], bool] | None) -> str | None:
    """Read one line, a byte at a time, until a newline, EOF or `until` holds.

    A paste's later lines stay in the descriptor for the next prompt; a partial line
    is dropped once `until` holds, since it was aimed at a prompt that is over.

    Args:
        fd: The descriptor to read.
        until: Polled every 0.2 s while nothing is typed.

    Returns:
        The line, or None at EOF or once `until` held.
    """
    line = b""
    while True:
        if select.select([fd], [], [], 0)[0]:
            byte = os.read(fd, 1)
            if not byte:
                return line.decode("utf-8", errors="replace") if line else None
            if byte == b"\n":
                return line.decode("utf-8", errors="replace").rstrip("\r")
            line += byte
            continue
        if until is not None and until():
            return None
        select.select([fd], (), (), 0.2 if until is not None else None)


def _read_byte(fd: int, until: Callable[[], bool] | None) -> bytes:
    """Return one byte, polling `until` even while waiting for the rest of a paste.

    Args:
        fd: The terminal, with raw input.
        until: Holds once another route answered the line.

    Returns:
        The byte, empty at EOF.

    Raises:
        LineSuperseded: `until` held first.
    """
    while until is not None and not select.select([fd], [], [], 0.2)[0]:
        if until():
            raise LineSuperseded
    return os.read(fd, 1)


def message_text(text: str) -> str:
    """Return a paste or recorded message with line breaks and tabs, no other terminal control."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Drop Escape itself, not the text following it as a terminal sequence.
    return terminal.scrub_terminal_controls(text.replace("\x1b", ""))


def _read_paste(fd: int, until: Callable[[], bool] | None) -> str:
    """Return the paste as one insert, leaving the next key in the descriptor.

    Args:
        fd: The terminal after the opening bracket.
        until: Holds once another route answered the line.

    Returns:
        The pasted text.

    Raises:
        EOFError: The terminal closed before the ending bracket.
    """
    data = bytearray()
    while not data.endswith(_PASTE_END):
        byte = _read_byte(fd, until)
        if not byte:
            raise EOFError
        data += byte
    del data[-len(_PASTE_END) :]
    return message_text(data.decode("utf-8", errors="replace"))


def _read_escape(fd: int, until: Callable[[], bool] | None) -> str:
    """Return the rest of an ESC-initiated key: a name, "esc" for a bare Escape, "" if ignored."""
    # Distinguish a bare Esc from an escape sequence by a short poll.
    ready = select.select([fd], [], [], 0.03)[0]
    if not ready:
        return "esc"
    lead = os.read(fd, 1)
    if lead not in (b"[", b"O"):
        if lead and lead[0] >= 0xC0:  # an Alt-chord on a multibyte character
            _read_exactly(fd, _continuation_bytes(lead[0]))
        return "esc"
    seq = b""
    while True:
        ch = os.read(fd, 1)
        if not ch:
            break
        seq += ch
        if 0x40 <= ch[0] <= 0x7E:  # a CSI final byte
            break
    if lead == b"[" and seq == b"200~":
        return "char:" + _read_paste(fd, until)
    if seq[-1:] == b"~":
        return _TILDE_SEQ.get(seq, "")
    return _CSI_FINAL.get(seq[-1:], "")


def _read_key(fd: int, until: Callable[[], bool] | None = None) -> str:
    """Return a key name, `char:<text>` for a character or paste, or "" if ignored."""
    data = _read_byte(fd, until)
    if not data:
        return "eof"
    if data in _CTRL:
        return _CTRL[data]
    b = data[0]
    if b == 0x1B:
        return _read_escape(fd, until)
    if b < 0x20:
        return ""
    if b >= 0xC0:  # a UTF-8 lead byte
        data += _read_exactly(fd, _continuation_bytes(b))
    return "char:" + data.decode("utf-8", errors="replace")


def _continuation_bytes(lead: int) -> int:
    """Return how many bytes follow a UTF-8 lead byte."""
    return 1 if lead < 0xE0 else 2 if lead < 0xF0 else 3


def _read_exactly(fd: int, n: int) -> bytes:
    """Return exactly n bytes, so a split character leaves no byte behind; short only at EOF."""
    data = b""
    while len(data) < n:
        chunk = os.read(fd, n - len(data))
        if not chunk:
            break
        data += chunk
    return data


def _suspend(fd: int, saved: list[Any], raw: list[Any], write: Callable[[str], None]) -> None:
    """Stop the job at Ctrl-Z as the terminal does with ISIG on, and return once it runs again.

    The terminal has the mode the reader found while the job is stopped. Where SIGTSTP has
    no default action the signal is raised and nothing else changes.

    Args:
        fd: The terminal.
        saved: The mode the reader found.
        raw: The mode the reader set.
        write: The terminal writer.
    """
    if signal.getsignal(signal.SIGTSTP) != signal.SIG_DFL:
        # A handler, such as a live run's status line, stops nothing: the row and the mode stay.
        signal.raise_signal(signal.SIGTSTP)
        return
    assert termios is not None
    write(_CLOSE)
    termios.tcsetattr(fd, termios.TCSADRAIN, saved)
    # The whole job stops: a parent that only waits for this process would keep the shell waiting.
    os.killpg(os.getpgrp(), signal.SIGTSTP)
    termios.tcsetattr(fd, termios.TCSADRAIN, raw)
    write(_OPEN)


def _width() -> int:
    """Return the terminal width, 80 without a terminal."""
    try:
        cols = os.get_terminal_size(sys.stdout.fileno()).columns
    except OSError:
        return 80
    # A pty with no winsize set reports 0.
    return cols if cols > 0 else 80


def _marked(text: str) -> str:
    """Return the text as one row draws it, a mark in place of each line break and each tab."""
    return text.replace("\n", "↵").replace("\t", "⇥")


def _row_text(data: str) -> str:
    """Return the data of a row under the input as that row draws it."""
    # Scrubbed here: the reader's writer bypasses the stream's scrubber.
    return _marked(terminal.scrub_terminal_controls(data))


def _fit(text: str, room: int) -> str:
    """Return the longest start of the text that fills at most `room` cells.

    A character that does not fit whole is left out.

    Args:
        text: The text, with its marks.
        room: The cells, zero or more.

    Returns:
        The start.
    """
    # The sizes double from `room` characters, so a long text is measured near its start only.
    most = max(room, 1)
    while most < len(text) and cells.cell_len(text[:most]) <= room:
        most *= 2
    sizes = range(min(most, len(text)) + 1)
    return text[: bisect.bisect_right(sizes, room, key=lambda n: cells.cell_len(text[:n])) - 1]


def _draws_alone(text: str, at: int) -> bool:
    """Return whether the character at an index is drawn apart from the one before it.

    A character with no cells of its own (an accent, a variation selector, a skin tone) and a
    character after a joiner are drawn with the one before them. Where such a character
    starts a text, `cell_len` does not give the cells that a terminal draws.
    """
    return at in (0, len(text)) or (cells.cell_len(text[at]) > 0 and text[at - 1] != "\u200d")


def _window_start(text: str, cur: int, room: int) -> int:
    """Return the index where the drawn window of the text starts.

    Args:
        text: The line, with its marks.
        cur: The cursor's index.
        room: The cells for the text before the cursor, zero or more.

    Returns:
        The lowest index whose character `_draws_alone` and from which the text up to the
        cursor fills at most `room` cells. Where no index does, the highest index at or before
        the cursor whose character `_draws_alone`.
    """
    start = cur
    while not _draws_alone(text, start):
        start -= 1
    at = start
    while at > 0:
        at -= 1
        if _draws_alone(text, at):
            if cells.cell_len(text[at:cur]) > room:
                break
            start = at
    return start


class _Reader:
    """One `menu_input` call's state, with one small method per key."""

    def __init__(self, prompt: str, commands: dict[str, str], history: list[str]) -> None:
        self.prompt = prompt
        self.commands = commands
        self.history = history
        self.line = ""
        self.cur = 0  # the cursor's index into the line
        self.menu: list[str] | None = None
        self.arguments: Callable[[str], tuple[str, ...]] | None = None
        self.fragment: directive_completion.Fragment | None = None
        self.stem_cur = 0
        self.sel = 0
        self.stem = ""  # what was typed before the menu opened; Esc restores it
        self.hist_idx = len(history)
        self.draft = ""  # the unsubmitted line saved when history recall starts
        self.searching = False  # Ctrl-R mode: the line is the query
        self.hits: list[str] = []
        self.more = 0  # matches beyond the rendered cap
        self.saved = ""  # the line before search began; Esc restores it

    def render(self, write: Callable[[str], None]) -> None:
        """Redraw the input row and the rows under it, each at most the width minus one cell."""
        room = _width() - 1
        # The prompt is clamped first, then the line windowed into the remainder.
        prompt = _fit(_SEARCH_PROMPT if self.searching else self.prompt, room)
        avail = room - cells.cell_len(prompt)
        text = _marked(self.line)
        # The window holds the cursor's cell, or both cells of a wide character under it.
        under = max(1, cells.cell_len(text[self.cur : self.cur + 1]))
        start = _window_start(text, self.cur, max(0, avail - under))
        shown = _fit(text[start:], avail)
        out = ["\r\x1b[J", prompt, shown]
        rows, highlight = self._rows()
        if rows:
            indent = "  "[:room]
            inner = room - len(indent)
            rows = [(_fit(_row_text(label), inner), _row_text(dim)) for label, dim in rows]
            pad = max(cells.cell_len(label) for label, _dim in rows)
            for i, (label, dim) in enumerate(rows):
                used = cells.cell_len(label)
                # A label ends in spaces up to two cells past the widest, as many as fit.
                gap = min(pad - used + 2, inner - used) if label else 0
                tail = _fit(dim, inner - used - gap)
                # The SGR codes take no columns and are never sliced through.
                row = f"{indent}{label}{' ' * gap}\x1b[2m{tail}\x1b[22m"
                if i == highlight:
                    row = f"\x1b[7m{row}\x1b[27m"
                out.append("\r\n" + row)
            out.append(f"\x1b[{len(rows)}A")
        col = cells.cell_len(prompt) + cells.cell_len(shown[: self.cur - start])
        out.append("\r" + (f"\x1b[{col}C" if col else ""))
        write("".join(out))

    def _rows(self) -> tuple[list[tuple[str, str]], int]:
        """Return the rows under the input line as (label, dim tail) pairs and the highlight.

        Returns:
            The rows and the highlighted row's index, -1 for none; a search marker is all
            dim, with an empty label.
        """
        if self.searching:
            if not self.hits:
                return [("", "(no match)")], -1
            rows: list[tuple[str, str]] = [(hit, "") for hit in self.hits]
            if self.more:
                rows.append(("", f"… {self.more} more (type to narrow)"))
            return rows, self.sel
        if self.menu is not None:
            if self.fragment:
                start = self.sel // _SEARCH_ROWS * _SEARCH_ROWS
                return [(v, "") for v in self.menu[start : start + _SEARCH_ROWS]], self.sel - start
            return [(cmd, self.commands[cmd]) for cmd in self.menu], self.sel
        return [], -1

    def open_menu(self, write: Callable[[str], None]) -> None:
        """Complete the command word or the argument under the caret."""
        fragment = None
        if self.arguments and (
            fragment := directive_completion.argument_fragment(self.line, self.cur, "pause")
        ):
            matches = fragment.matches(self.arguments(fragment.kind))
        else:
            matches = [c for c in self.commands if c.startswith(self.line)]
        if not matches:
            write("\a")
            return
        self.fragment = fragment
        self.stem = self.line
        self.stem_cur = self.cur
        self.menu = matches
        self.select(0)
        if len(matches) == 1:
            self.dismiss_menu(restore=False)

    def select(self, i: int) -> None:
        """Select the i-th menu entry, wrapping, and put it on the line."""
        assert self.menu is not None
        self.sel = i % len(self.menu)
        value = self.menu[self.sel]
        if f := self.fragment:
            self.line = self.stem[: f.start] + value + self.stem[f.end :]
            self.cur = f.start + len(value)
        else:
            self.line = value
            self.cur = len(value)

    def dismiss_menu(self, *, restore: bool) -> None:
        """Close the menu, restoring the typed stem when asked."""
        if restore:
            self.line = self.stem
            self.cur = self.stem_cur
        self.menu = None
        self.fragment = None

    def open_search(self, write: Callable[[str], None]) -> None:
        """Start a history search with the line as the live query."""
        if not self.history:
            write("\a")
            return
        if self.menu is not None:
            self.dismiss_menu(restore=False)
        self.saved = self.line
        self.line = ""
        self.cur = 0
        self.searching = True
        self.refilter()

    def refilter(self) -> None:
        """Refresh the hits: newest-first case-insensitive substring matches, repeats collapsed."""
        q = self.line.lower()
        matches = list(dict.fromkeys(h for h in reversed(self.history) if q in h.lower()))
        self.hits = matches[:_SEARCH_ROWS]
        self.more = len(matches) - len(self.hits)
        self.sel = 0

    def close_search(self, line: str) -> None:
        """End the search with the given line."""
        self.line = line
        self.cur = len(line)
        self.searching = False
        self.hits = []
        self.more = 0

    def _search_key(self, key: str) -> None:
        """Apply a key while searching; Enter and Tab keep the highlighted match, Esc restores."""
        if key in ("enter", "tab"):
            self.close_search(self.hits[self.sel] if self.hits else self.line)
        elif key in ("esc", "eof"):
            self.close_search(self.saved)
        elif key in ("history-search", "down"):
            if self.hits:
                self.sel = (self.sel + 1) % len(self.hits)
        elif key in ("up", "backtab"):
            if self.hits:
                self.sel = (self.sel - 1) % len(self.hits)
        elif key.startswith("char:"):
            self.insert(key[5:])
            self.refilter()
        elif key in self._EDIT_KEYS:
            self.edit(key)
            self.refilter()

    def insert(self, text: str) -> None:
        """Insert text at the cursor."""
        self.line = self.line[: self.cur] + text + self.line[self.cur :]
        self.cur += len(text)

    def edit(self, key: str) -> None:
        """Apply an editing key to the line."""
        if key == "backspace" and self.cur:
            self.line = self.line[: self.cur - 1] + self.line[self.cur :]
            self.cur -= 1
        elif key == "delete":
            self.line = self.line[: self.cur] + self.line[self.cur + 1 :]
        elif key == "left":
            self.cur = max(0, self.cur - 1)
        elif key == "right":
            self.cur = min(len(self.line), self.cur + 1)
        elif key == "home":
            self.cur = 0
        elif key == "end":
            self.cur = len(self.line)
        elif key == "kill-line":
            self.line = self.line[self.cur :]
            self.cur = 0
        elif key == "kill-to-end":
            self.line = self.line[: self.cur]
        elif key == "kill-word":
            head = self.line[: self.cur].rstrip()
            cut = max(head.rfind(" "), head.rfind("\t")) + 1
            self.line = self.line[:cut] + self.line[self.cur :]
            self.cur = cut

    def recall(self, step: int) -> None:
        """Move through history by step, the draft saved at the newest end."""
        if not self.history:
            return
        if self.hist_idx == len(self.history):
            self.draft = self.line
        self.hist_idx = max(0, min(len(self.history), self.hist_idx + step))
        self.line = (
            self.draft if self.hist_idx == len(self.history) else self.history[self.hist_idx]
        )
        self.cur = len(self.line)

    _EDIT_KEYS = (
        "backspace",
        "delete",
        "left",
        "right",
        "home",
        "end",
        "kill-line",
        "kill-to-end",
        "kill-word",
    )

    def handle_key(self, key: str, write: Callable[[str], None]) -> bool:
        """Apply one key.

        Args:
            key: The key, as `_read_key` names it.
            write: The terminal writer.

        Returns:
            Whether Enter accepted the line, now in `self.line`.

        Raises:
            KeyboardInterrupt: Ctrl-C.
            EOFError: Ctrl-D on an empty line.
        """
        if key == "interrupt":
            raise KeyboardInterrupt
        if self.searching:
            self._search_key(key)
            return False
        if key == "eof":
            if self.menu is not None or self.line:
                write("\a")
                return False
            raise EOFError
        if key == "enter":
            if self.line.strip() and (not self.history or self.history[-1] != self.line):
                self.history.append(self.line)
            return True
        self._apply(key, write)
        return False

    def _apply(self, key: str, write: Callable[[str], None]) -> None:
        """Apply a non-terminal key: menu navigation, history recall, or an edit."""
        if key == "history-search":
            self.open_search(write)
        elif key == "tab" or (key == "backtab" and self.menu is None):
            if self.menu is None:
                self.open_menu(write)
            else:
                self.select(self.sel + 1)
        elif self.menu is not None and key in ("backtab", "up", "down", "esc"):
            if key == "esc":
                self.dismiss_menu(restore=True)
            else:
                self.select(self.sel + (1 if key == "down" else -1))
        elif key in ("up", "down"):
            self.recall(-1 if key == "up" else 1)
        elif key.startswith("char:") or key in self._EDIT_KEYS:
            # Typing keeps the selected candidate and edits from there.
            self.dismiss_menu(restore=False)
            if key.startswith("char:"):
                self.insert(key[5:])
            else:
                self.edit(key)


def read_line(
    prompt: str,
    commands: dict[str, str],
    history: list[str],
    *,
    arguments: Callable[[str], tuple[str, ...]] | None = None,
    read_key: Callable[[], str] | None = None,
    write: Callable[[str], None] | None = None,
    until: Callable[[], bool] | None = None,
) -> str:
    """Read one line with a fish-style command preview, on `input()`'s contract.

    Args:
        prompt: The prompt.
        commands: The slash commands and their descriptions.
        arguments: The values for a registered completion kind.
        history: The recallable lines; an accepted non-empty line is appended, deduped
            against the last entry.
        read_key: Reads one key; raw input from the terminal when None.
        write: The terminal writer; stdout when None.
        until: Polled while nothing is typed.

    Returns:
        The message with pasted line breaks, without the submitting newline.

    Raises:
        EOFError: Ctrl-D on an empty line or EOF during a paste.
        KeyboardInterrupt: Ctrl-C.
        LineSuperseded: `until` held while nothing was typed.
    """
    if write is None:

        def _stdout_write(text: str) -> None:
            """Write and flush past stdout's scrubber."""
            out = terminal_guard.raw_stream(sys.stdout)
            out.write(text)
            out.flush()

        write = _stdout_write

    r = _Reader(prompt, commands, history)
    r.arguments = arguments
    # Scripted keys come with no terminal mode to restore: their Ctrl-Z only raises the signal.
    suspend: Callable[[], object] = functools.partial(signal.raise_signal, signal.SIGTSTP)
    with contextlib.ExitStack() as restore:
        if read_key is None:
            assert termios is not None and tty is not None, "menu_input needs a Unix terminal"
            fd = sys.stdin.fileno()
            old = termios.tcgetattr(fd)
            mode = old.copy()
            # Receive CR and signal keys literally, but keep normal output for Ctrl-Z status.
            tty.cfmakeraw(mode)
            mode[1] = old[1]
            restore.callback(termios.tcsetattr, fd, termios.TCSADRAIN, old)
            termios.tcsetattr(fd, termios.TCSADRAIN, mode)
            read_key = functools.partial(_read_key, fd, until)
            suspend = functools.partial(_suspend, fd, old, mode, write)
        restore.callback(write, _CLOSE)
        write(_OPEN)
        while True:
            r.render(write)
            key = read_key()
            if key == "suspend":
                suspend()
            elif r.handle_key(key, write):
                return r.line
