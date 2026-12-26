# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The dashboard's task tree."""

from __future__ import annotations

from typing import override

from rich import segment, text
from textual import strip, widgets

from agent6 import terminal
from agent6.graph import order
from agent6.viewmodel.session import records


class TaskTree(widgets.Tree[str]):
    """Show the graph at the chosen commit and mark the operator's selection."""

    def __init__(self) -> None:
        super().__init__("tasks", id="plan")
        self.show_root = False
        self._tasks: tuple[records.TaskNodeView, ...] | None = None
        self._selection: tuple[str | None, str] = (None, "")

    def show_tasks(
        self, tasks: tuple[records.TaskNodeView, ...], selected: str | None, as_of: str
    ) -> None:
        """Rebuild only when the graph, selection or commit changes."""
        if tasks is self._tasks and (selected, as_of) == self._selection:
            return
        self._tasks, self._selection = tasks, (selected, as_of)
        cursor = self.cursor_node.data if self.cursor_node is not None else None
        self.clear()
        done = sum(t.status in order.DONE_STATUSES for t in tasks)
        self.border_title = (f"tasks: {done}/{len(tasks)}" if tasks else "tasks") + as_of
        self.root.expand()
        cursor_line = None
        for line, task in enumerate(tasks):
            indent = "  " * task.depth
            title = terminal.scrub_terminal_controls(task.title)
            label = text.Text(f"{task.short_id:>3} {indent}{task.glyph} {title}")
            if task.note:
                # A tree shows the first line of a label alone.
                label.append(f"  {' '.join(task.note.split())}", style="dim italic")
            if task.id == selected:
                label.stylize("bold reverse")
            self.root.add_leaf(label, data=task.id)
            if task.id == cursor:
                cursor_line = line
        if cursor_line is not None:
            self.move_cursor_to_line(cursor_line)

    @override
    def render_line(self, y: int) -> strip.Strip:
        """Render a row of the pane, marking a line that goes on past the edge.

        The label stays whole: the pane scrolls sideways to the rest of it.

        Args:
            y: The row, counted from the top of the pane.

        Returns:
            The row, ending in an ellipsis where its line goes on past the edge.
        """
        row = super().render_line(y)
        left, top = self.scroll_offset
        node, width = self.get_node_at_line(y + top), self.scrollable_content_region.width
        if node is None or self.get_label_width(node) <= left + width:
            return row
        edge = [segment.Segment("…", cell.style) for cell in row.crop(width - 1, width)]
        return strip.Strip.join([row.crop(0, width - 1), strip.Strip(edge)])
