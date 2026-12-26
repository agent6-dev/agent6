# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Literal search across the conversation's selectable chunks."""

from __future__ import annotations

import re
from typing import override

from rich import text
from textual import app, containers, events, widget, widgets


class FindBar(containers.Horizontal):
    """Mark one occurrence and reveal its actual wrapped row."""

    DEFAULT_CSS = """
    FindBar { display: none; height: 1; padding: 0 1; }
    FindBar Input, FindBar Input:focus { border: none; height: 1; width: 1fr; padding: 0 1; }
    FindBar Static { width: auto; }
    """

    def __init__(self, scroll: containers.VerticalScroll) -> None:
        super().__init__()
        self.scroll = scroll
        self.live = widgets.Static(classes="conv-chunk")
        self.live.display = False
        self.previous: widget.Widget | None = None
        self.field = widgets.Input(id="find-text")
        self.count = widgets.Static(id="find-count")
        self._index = 0
        self._marked: tuple[widgets.Static, text.Text, text.Text] | None = None
        self._revealed_y: float | None = None  # where the last reveal left the scroll

    @override
    def compose(self) -> app.ComposeResult:
        """Yield the query, position and navigation keys on one line."""
        yield widgets.Static("Find ")
        yield self.field
        yield self.count
        yield widgets.Static("  ↑ ↓  Esc close")

    def on_input_changed(self, event: widgets.Input.Changed) -> None:
        """Start a new search at the first match."""
        event.stop()
        self._index = 0
        self.locate()

    def on_key(self, event: events.Key) -> None:
        """Step between matches without changing the query."""
        if event.key in ("up", "down", "shift+enter"):
            event.stop()
            self._index += 1 if event.key == "down" else -1
            self.locate()

    def on_input_submitted(self, event: widgets.Input.Submitted) -> None:
        """Move forward on Enter."""
        event.stop()
        self._index += 1
        self.locate()

    def locate(self, *, live: bool = False) -> None:
        """Refresh the count and highlight without editing the transcript used for copy.

        Args:
            live: Whether the scrollback changed under the search; the match is then revealed
                only while the scroll is where the last reveal left it.
        """
        if self._marked:
            chunk, original, marked = self._marked
            if chunk.content is marked:
                chunk.update(original)
            self._marked = None
        if not self.field.value:
            self.count.update("")
            return
        pattern = re.compile(re.escape(self.field.value), re.IGNORECASE)
        matches = [
            (chunk, match.span())
            for chunk in self.scroll.query(widgets.Static)
            for match in pattern.finditer(str(chunk.content))
        ]
        if not matches:
            self.count.update("No matches")
            return
        self._index %= len(matches)
        self.count.update(f"{self._index + 1} of {len(matches)}")
        chunk, (start, end) = matches[self._index]
        original = chunk.content
        assert isinstance(original, text.Text)
        marked = original.copy()
        marked.stylize("reverse bold", start, end)
        self._marked = chunk, original, marked
        chunk.update(marked)
        if not live or self.scroll.scroll_y == self._revealed_y:
            self.call_after_refresh(self._reveal)

    def _reveal(self) -> None:
        if not self._marked:
            return
        chunk, _, _ = self._marked
        for y in range(chunk.content_size.height):
            if any(s.style and s.style.reverse for s in chunk.render_line(y)):
                self.scroll.scroll_to(
                    y=chunk.virtual_region.y + y - self.scroll.size.height // 2,
                    animate=False,
                    immediate=True,
                )
                self._revealed_y = self.scroll.scroll_y
                break
