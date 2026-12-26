# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Show a session's children in the run dashboard."""

from __future__ import annotations

import pathlib
import time
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Literal, cast, override

from rich import text
from textual import events, widgets

from agent6 import budget_usage, task_text
from agent6.app import stop
from agent6.sessions import ipc_steer, layout, manifest, process
from agent6.ui.tui import modals, theme
from agent6.viewmodel import children, format, merges
from agent6.viewmodel.session import status as session_status

if TYPE_CHECKING:
    from agent6.ui.tui import app


ChildAction = Literal["stop_child", "message_child"]


def actions_of(child: children.ChildView) -> tuple[ChildAction, ...]:
    """Return what the row's child takes: a live one a stop or a message, a queued one a stop."""
    if child.status == "queued":
        return ("stop_child",)
    live = child.status in session_status.LIVE_STATUS_WORDS
    return ("stop_child", "message_child") if child.launched and not child.end and live else ()


_COLUMNS = (
    "child",
    "id",
    "status",
    "task",
    "tool",
    "turn",
    "tokens",
    "spend",
    "elapsed",
    "model",
    "result",
)
# The columns kept in view where the screen has room; the keys scroll to the others.
_IN_VIEW = _COLUMNS[: _COLUMNS.index("spend") + 1]
# How they give way: the status down to `plan · running`, then the id, which `child` tells apart.
_STEPS = (("status", 14), ("id", 28))


def child_cells(
    child: children.ChildView, widths: Mapping[str, int] | None = None
) -> tuple[text.Text, ...]:
    """Return the child row as literal text, including the reason for its status.

    Args:
        child: The parent's view of the child.
        widths: The widths of the status and id columns; None cuts neither.

    Returns:
        One line per cell, in column order. The result starts with a status its column cuts.
    """
    whole = " ".join(child.status_label.split())
    ident, status = child.session_id, whole
    if widths is not None:
        ident = format.clip_cell(ident, widths["id"])
        status = format.clip_cell(whole, widths["status"])
    result = [whole] if status != whole else []
    if child.holds_task:
        result.append(f"holds task {child.holds_task}")
    if child.commit_count_text:
        result.append(child.commit_count_text)
    if child.end is not None and child.end.ref:
        result.append(child.end.ref)
    if child.error:
        result.append(child.error)
    if child.verdict_order:
        result.append(" > ".join(child.verdict_order))
    if child.verdict_summary:
        result.append(child.verdict_summary)
    return (
        text.Text(child.number_label),
        text.Text(ident),
        text.Text(status, style=theme.status_style(child.status)),
        text.Text(session_status.task_snippet(child.task, max_chars=28)),
        text.Text(child.current_tool),
        text.Text(str(child.turn) if child.turn is not None else ""),
        text.Text(str(child.tokens) if child.tokens is not None else ""),
        text.Text(
            budget_usage.format_usd(child.spend_usd, partial=child.usd_partial)
            if child.spend_usd is not None and (child.launched or child.settled)
            else ""
        ),
        text.Text(f"{child.elapsed_s}s" if child.elapsed_s is not None else ""),
        text.Text(child.model_text),
        text.Text(" ".join(" · ".join(result).split())),
    )


class ChildTable(widgets.DataTable[text.Text]):
    """Keep the dashboard's child rows current even while the parent's journal is quiet."""

    DEFAULT_CSS = """
    ChildTable { border: round $primary; max-height: 9; }
    ChildTable:focus { border: round $accent; }
    DashboardScreen.-compact ChildTable { max-height: 7; }
    """

    def __init__(self, session_dir: pathlib.Path) -> None:
        """Point the table at the parent whose dashboard is open."""
        super().__init__(id="children", cursor_type="row", fixed_columns=1)
        self.session_dir = session_dir
        self._views: dict[str, children.ChildView] = {}
        self._rows: dict[str, tuple[text.Text, ...]] = {}
        self._branch_tips: dict[str, str] | None = None
        self._tips_due = 0.0

    @override
    def on_mount(self) -> None:
        """Start polling for children, including the first dispatch after mount."""
        self.add_columns(*_COLUMNS)
        self.border_subtitle = "Enter opens · ← → columns"
        self.load_rows()
        self.set_interval(1.0, self.load_rows)

    def on_resize(self, _event: events.Resize) -> None:
        """Fit the columns to the new width."""
        self.load_rows()

    @property
    def selected_child(self) -> children.ChildView | None:
        """Return the highlighted child, or None in an empty table."""
        if not self.row_count:
            return None
        key = self.coordinate_to_cell_key(self.cursor_coordinate).row_key.value
        return self._views.get(key) if key is not None else None

    def _read_children(self) -> tuple[children.ChildView, ...]:
        """Return the children, with refs read when one ends and then every five seconds.

        Reading refs starts git, and only an ended work child has one to check.

        Returns:
            The session's children, in dispatch then child order.
        """
        rows = children.children_of(self.session_dir, branch_tips=self._branch_tips)
        ended = {c.session_id for c in rows if c.end is not None and c.source != "panel"}
        known = {sid for sid, c in self._views.items() if c.end is not None}
        if ended - known or (ended and time.monotonic() >= self._tips_due):
            self._tips_due = time.monotonic() + 5.0
            self._branch_tips = merges.read_branch_tips(pathlib.Path.cwd())
            rows = children.children_of(self.session_dir, branch_tips=self._branch_tips)
        return rows

    def _fit(self, views: Iterable[children.ChildView]) -> dict[str, int] | None:
        """Return the widths that keep the columns up to spend in view; None before a layout."""
        if not self.size.width:
            return None
        rows = [child_cells(child) for child in views]
        widths = {
            label: max(len(label), *(row[i].cell_len for row in rows), 0)
            for i, label in enumerate(_IN_VIEW)
        }
        # A blank cell stands on each side of a column.
        return format.fit_columns(widths, _STEPS, self.size.width - 2 * len(_IN_VIEW))

    def load_rows(self) -> None:
        """Refresh changed cells in place and keep the selected id when rows move."""
        selected = self.selected_child
        views = {c.session_id: c for c in self._read_children()}
        self.display = bool(views)
        widths = self._fit(views.values())
        rows = {sid: child_cells(child, widths) for sid, child in views.items()}
        if tuple(views) != tuple(self._views):
            self.clear()
            for sid, row in rows.items():
                self.add_row(*row, key=sid)
            if selected is not None and selected.session_id in views:
                self.move_cursor(row=self.get_row_index(selected.session_id))
            self.border_title = f"children: {len(views)}"
            self.styles.height = len(views) + 4
        else:
            for sid, row in rows.items():
                if row != self._rows[sid]:
                    for key, cell in zip(self.columns, row, strict=True):
                        if cell != self.get_cell(sid, key):
                            self.update_cell(sid, key, cell, update_width=True)
        self._views, self._rows = views, rows
        current = self.selected_child
        if (actions_of(selected) if selected else None) != (
            actions_of(current) if current else None
        ):
            self.screen.refresh_bindings()

    def on_data_table_row_highlighted(self, event: widgets.DataTable.RowHighlighted) -> None:
        """Update the footer when the cursor moves between children that take other actions."""
        event.stop()
        self.screen.refresh_bindings()

    def _directory(self, child: children.ChildView) -> pathlib.Path | None:
        """Return the child's exact directory for inspection, even with only its log."""
        if not child.launched or not layout.is_safe_session_id(child.session_id):
            return None
        bucket = layout.EVIDENCE_BUCKET if child.source == "panel" else "runs"
        target = (
            layout.bucket_dir(layout.layout_of(self.session_dir).state_dir, bucket)
            / child.session_id
        )
        return target if target != self.session_dir and target.is_dir() else None

    def _live_target(
        self, child: children.ChildView
    ) -> tuple[pathlib.Path, process.WorkerIdentity] | None:
        """Check both the parent's current roster and the child's worker identity.

        Args:
            child: The child named by the prompt.

        Returns:
            The verified directory and worker, or None when either has gone.
        """
        current = next(
            (
                row
                for row in children.children_of(self.session_dir)
                if row.session_id == child.session_id
                and row.group == child.group
                and row.source == child.source
            ),
            None,
        )
        if current is None or "message_child" not in actions_of(current):
            return None
        directory = self._directory(current)
        if directory is None:
            return None
        try:
            record = manifest.read_manifest(directory)
        except manifest.ManifestError:
            return None
        # A reviewer's lineage names its batch. Its row belongs to the whole panel.
        if (
            record.session_id != child.session_id
            or record.parallel is None
            or record.parallel.parent != self.session_dir.name
        ):
            return None
        worker = process.read_live_worker_identity(directory)
        return (directory, worker) if worker is not None else None

    def prompt_child(self, action: ChildAction) -> None:
        """Name the selected child in the prompt and check the same worker before writing.

        A queued child has no worker: the stop reads where it stands once confirmed.

        Args:
            action: The dashboard action for the highlighted row.
        """
        child = self.selected_child
        if child is None or action not in actions_of(child):
            return
        target = self._live_target(child)
        if target is None and child.launched:
            self.notify(
                f"Cannot verify a live worker for child {child.session_id}.", severity="warning"
            )
            return

        changed = f"Child {child.session_id} changed or ended. Nothing sent."

        def send_stop(confirmed: bool | None) -> None:
            if not confirmed:
                return
            outcome = (
                stop.stop_child(self.session_dir, child.session_id, request_only=True)
                if target is None or self._live_target(child) == target
                else None
            )
            if outcome is None:
                self.notify(changed, severity="warning")
            else:
                self.notify(outcome.message, severity="information" if outcome.ok else "warning")

        def send_message(text: str | None) -> None:
            if not text or not text.strip():
                return
            if target is None or self._live_target(child) != target:
                self.notify(changed, severity="warning")
            elif ipc_steer.submit_steer(target[0], f"{task_text.MESSAGE_PREAMBLE}\n{text.strip()}"):
                self.notify(f"Message queued for child {child.session_id}.")
            else:
                self.notify(f"Could not message child {child.session_id}.", severity="warning")

        if action == "stop_child":
            self.app.push_screen(
                modals.ConfirmModal(
                    f"Stop child {child.session_id}?",
                    "Request an immediate stop for this child.",
                    confirm_label="Stop child",
                    danger=True,
                ),
                send_stop,
            )
        else:
            self.app.push_screen(
                modals.TextInputModal(
                    f"Message child {child.session_id}", "Instruction for its next turn"
                ),
                send_message,
            )

    def on_data_table_row_selected(self, event: widgets.DataTable.RowSelected) -> None:
        """Open the exact session, never an id that a missing child prefixes."""
        event.stop()
        sid = event.row_key.value
        child = self._views.get(sid) if sid is not None else None
        if child is not None and (target := self._directory(child)) is not None:
            cast("app.Agent6TUI", self.app).open_session(target)
            return
        self.notify(f"No session to open for child {sid}.", severity="warning")
