# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The `agent6 tui` hub: browse recent sessions and start new work.

The hub never reimplements the harness: starting a session spawns the `agent6`
CLI detached and opens the read-only dashboard on the directory it creates, and
every other verb shells out to the CLI the same way.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Callable, Collection
from typing import ClassVar, override

from agent6.config import layer_presets

try:
    from rich import cells as rich_cells
    from rich import text
    from textual import app, events, widgets
    from textual import screen as textual_screen
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "agent6 TUI requires the 'textual' package (part of the base install)."
        " Reinstall agent6, or `pip install textual`."
    ) from e

# Reached only once the textual guard above passed.
from agent6 import errors, pack
from agent6.app import merge_plan
from agent6.config import layer, validation
from agent6.sessions import layout, manifest
from agent6.ui import keymap, notify, spawn
from agent6.ui.tui import app as tui_app
from agent6.ui.tui import (
    config_page,
    files,
    logview,
    machines,
    menubar,
    modals,
    new_work,
    questions,
    review,
    screen_chrome,
    theme,
)
from agent6.viewmodel import format
from agent6.viewmodel import listing as viewmodel_listing
from agent6.viewmodel import questions as viewmodel_questions
from agent6.viewmodel.session import status as session_status

# What to do next, as the CLI and the web say it.
_NO_SESSIONS = 'no sessions yet\nNew session: n or agent6 run "<task>"'

# The poll cadence, the web hub's, so a session that ends while watched stops reading as running.
_HUB_POLL_S = 4.0


# Below the first width `updated` shortens and a status drops its reason; below the second the
# cost column hides too. From the third up a run's branch gets a column.
_NARROW_COLS = 100
_NARROWEST_COLS = 80
_WIDE_COLS = 140
# A cost that leaves the task less than this hides at any width.
_LEAST_TASK_COLS = 16
# A status takes the task's room down to this before it drops a part.
_SHORT_TASK_COLS = 12


@dataclasses.dataclass(frozen=True, slots=True)
class _Row:
    """One row of the table.

    Attributes:
        cells: The cells before the task but the status, by their column's heading.
        statuses: The status cell, whole first, then with one part less each.
        task: The task.
        id_cols: The width of its id, the nesting included.
    """

    cells: dict[str, str | text.Text]
    statuses: tuple[text.Text, ...]
    task: session_status.TaskLabel
    id_cols: int


def _fill_table(
    table: widgets.DataTable[str | text.Text], labels: list[str], rows: list[_Row]
) -> None:
    """Measure the cells before painting, so the first frame fits their contents."""
    table.clear(columns=True)
    width = table.scrollable_content_region.width
    id_cols = max((row.id_cols for row in rows), default=0)

    def fit(shown: list[str]) -> tuple[dict[str, int], int]:
        """Return the widths of the columns, and what they leave the task."""
        widths = {
            label: max(
                len(label),
                *(rich_cells.cell_len(str(row.cells.get(label, row.statuses[0]))) for row in rows),
                0,
            )
            for label in shown
        }
        if not width:  # not laid out yet
            return widths, format.TASK_COLS
        room = width - 2 * (len(shown) + 1)  # a blank cell stands on each side of a column
        widths = format.fit_session_columns(widths, id_cols, room)
        return widths, max(len("task"), room - sum(widths.values()))

    widths, task_w = fit(labels)
    if task_w < _LEAST_TASK_COLS:
        widths, task_w = fit([label for label in labels if label != "usage"])
    # The task gives a status its room first; a status still too long drops its last parts whole.
    most = widths["status"] + max(0, task_w - _SHORT_TASK_COLS)
    statuses = [
        next((cell for cell in row.statuses if cell.cell_len <= most), row.statuses[-1])
        for row in rows
    ]
    status_w = max([len("status"), *(cell.cell_len for cell in statuses)])
    task_w += widths["status"] - status_w
    widths["status"] = status_w
    for label, column in (widths | {"task": task_w}).items():
        table.add_column(label, width=column)
    for row, status in zip(rows, statuses, strict=True):
        # A Text cell: the task is typed input and may carry markup brackets.
        lines = row.task.line(max_chars=task_w).splitlines()
        table.add_row(
            *(row.cells.get(label, status) for label in widths),
            text.Text("\n".join(lines), no_wrap=True, overflow="ellipsis"),
            height=max(1, len(lines)),
        )


def attention_notice(
    before: str, summary: viewmodel_listing.SessionSummary
) -> tuple[str, str] | None:
    """Return the title and body announcing a session's transition, or None for none.

    Args:
        before: The session's status at the last poll.
        summary: The session now.

    Returns:
        `needs you` when it started waiting on an answer; its end label when a live session
        ended; None otherwise.
    """
    now = summary.status
    if before == now:
        return None
    if now == "waiting":
        return questions.needs_you(summary.session_id), str(summary.detail)
    if before in session_status.LIVE_STATUS_WORDS and now not in session_status.LIVE_STATUS_WORDS:
        ended = _status_cells(summary)[0].plain
        return f"{summary.session_id} {ended}", summary.task_label.task[:200]
    return None


def _status_cells(
    summary: viewmodel_listing.SessionSummary, *, narrow: bool = False
) -> tuple[text.Text, ...]:
    """Return `SessionSummary.status_cells` in its colour, each cell on one line."""
    style = theme.status_style(summary.status)
    # A queued steer may hold several lines.
    return tuple(
        _cell(" ".join(cell.split()), style=style) for cell in summary.status_cells(narrow=narrow)
    )


def _cell(content: str, *, style: str = "") -> text.Text:
    """Return a one-line cell, never read as markup, that its column cuts with an ellipsis."""
    return text.Text(content, style=style, no_wrap=True, overflow="ellipsis")


class HomeScreen(screen_chrome.ScreenChrome, textual_screen.Screen[None]):
    """The hub view: browse recent sessions, start new work, open the config editor.

    Its bindings live on the screen, not the app, so a pushed screen's footer shows
    only that screen's keys.
    """

    MENUS: ClassVar = (
        menubar.Menu(
            "File",
            (
                menubar.MenuItem("New session…", "new_work"),
                menubar.MenuItem("Open selected", "open_selected"),
                menubar.MenuItem("Merge selected session…", "merge_selected"),
                menubar.MenuItem("Review selected session's branch…", "review_selected"),
                menubar.MenuItem("Delete selected session…", "delete_selected", danger=True),
                menubar.MenuItem("Prune merged sessions…", "prune", danger=True),
                menubar.MenuItem(
                    "Prune merged sessions, squash-merged too…", "prune_squashed", danger=True
                ),
                menubar.MenuItem("Clear saved asks…", "clear_asks", danger=True),
                menubar.MenuItem("Refresh", "refresh"),
                menubar.MenuItem("Quit", "quit"),
            ),
        ),
        menubar.Menu("Config", (menubar.MenuItem("Open config", "open_config"),)),
        menubar.Menu("State machines", (menubar.MenuItem("Open machines", "open_machines"),)),
        menubar.Menu(
            "View",
            (
                menubar.MenuItem("Open files", "open_files"),
                menubar.MenuItem("Questions", "open_questions"),
                menubar.MenuItem("View logs", "view_logs"),
                menubar.MenuItem(keymap.FINDINGS, "view_findings"),
                menubar.MenuItem("Fold/expand children", "toggle_children"),
                menubar.MenuItem("Theme…", "choose_theme"),
                menubar.MenuItem("Copy method…", "choose_copy_method"),
            ),
        ),
        menubar.Menu(
            "Help",
            (
                menubar.MenuItem("Keys & actions", "help"),
                menubar.MenuItem("Command palette", "command_palette"),
            ),
        ),
    )
    FOOTER: ClassVar = (
        ("new_work", "New session"),
        ("open_selected", "Open"),
        ("toggle_children", "Children"),
        ("merge_selected", "Merge session"),
        ("delete_selected", "Delete session"),
        ("open_config", "Config"),
        ("open_machines", "State machines"),
        ("open_files", "Files"),
        ("help", "Help"),
        ("quit", "Quit"),
    )
    BINDINGS: ClassVar = menubar.menu_bindings("hub", MENUS, footer=FOOTER)
    COMMANDS: ClassVar = textual_screen.Screen.COMMANDS | {screen_chrome.MenuCommands}
    HELP_HINTS: ClassVar = (
        "Enter opens the selected session",
        "Space folds or expands a group's children",
        "Pickers: ↑↓ highlight · Space selects",
    )

    def __init__(
        self,
        agent6_dir: pathlib.Path,
        repo_cwd: pathlib.Path,
        config_paths: tuple[pathlib.Path, ...] = (),
    ) -> None:
        """Bind the hub to the state dir, the repo new sessions launch in and the config path."""
        super().__init__()
        self.agent6_dir = agent6_dir
        self.repo_cwd = repo_cwd  # not derivable from the state dir, which is out of the workspace
        self.config_paths = config_paths  # stamped into everything the hub spawns or loads
        self._runs: list[pathlib.Path] = []
        # The poll's rows by session id, so `check_action` never re-folds a session.
        self._summaries: dict[str, viewmodel_listing.SessionSummary] = {}
        # The last poll's status per session; None before the first, which announces nothing.
        self._statuses: dict[str, str] | None = None
        self._marks_missing = False  # the last rows had no unmerged marks, and a notice said why
        self._config_error = ""  # why the config did not load at the last refresh
        # The groups listed, by parent id, and the ones the operator expanded.
        self._groups: dict[str, viewmodel_listing.ListingRow] = {}
        self._filled: tuple[int, list[str], list[_Row]] | None = None
        self._expanded: set[str] = set()

    @override
    def compose(self) -> app.ComposeResult:
        """Lay out the hub.

        Yields:
            The menu bar, the sessions table, the lines shown when it is empty and the footer.
        """
        yield menubar.MenuBar(self.MENUS, whole_parts=True)
        yield screen_chrome.ActionTable(id="sessions")
        empty = widgets.Static(_NO_SESSIONS, id="no-sessions")
        empty.border_title = "sessions"
        yield empty
        yield screen_chrome.Footer()

    def on_mount(self) -> None:
        """Fill the table, focus it and start the poll."""
        table = self.query_one("#sessions", widgets.DataTable)
        table.border_title = "sessions"
        table.cursor_type = "row"
        self.action_refresh()
        table.focus()
        self.set_interval(_HUB_POLL_S, self._poll)

    def on_resize(self, _event: events.Resize) -> None:
        """Refill: the task column is sized to the width, which the mount-time fill lacked."""
        self._poll()

    def on_screen_resume(self) -> None:
        """Refill on return from a pushed screen, which also restores the sub-title."""
        self.action_refresh()

    def _announce(self, rows: dict[str, viewmodel_listing.SessionSummary]) -> None:
        """Toast and desktop-notify a session that started waiting or ended since the last poll."""
        if self._statuses is not None:
            for session_dir in self._runs:
                summary = rows[session_dir.name]
                before = self._statuses.get(session_dir.name)
                notice = attention_notice(before, summary) if before is not None else None
                # A child whose question its parent's model can answer does not need the operator.
                if notice is None or (
                    summary.status == "waiting" and viewmodel_questions.waits_on_parent(session_dir)
                ):
                    continue
                title, body = notice
                self.app.notify(body or title, title=title, timeout=8.0)
                notify.desktop_notify(f"agent6: {title}", body)
        self._statuses = {sid: s.status for sid, s in rows.items()}

    def _poll(self) -> None:
        """Refill while the hub is the top screen; a rebuild under a modal would shift its rows."""
        if self.app.screen is self:
            self.action_refresh()

    def action_refresh(self) -> None:
        """Rebuild the table, keeping the selection by session id, since activity reorders rows."""
        bar = self.query_one(menubar.MenuBar)
        try:
            pack.check_session_read(self.repo_cwd, warn=self.app.notify)
        except errors.PackError as exc:
            bar.whole_parts = False  # only the title shows the refusal: cut it, never drop it
            self.app.sub_title = str(exc)
            return
        bar.whole_parts = True
        self._check_config()
        self._refresh_table()

    def _check_config(self) -> None:
        """Show once why the config does not load; the rows need only the git policy in force."""
        said = ""
        try:
            layer.load_effective(self.repo_cwd, self.config_paths)
        except validation.ConfigError as exc:
            said = str(exc)
        # Each refresh repeats a reason that still holds.
        if said and said != self._config_error:
            self.app.notify(said, severity="error", timeout=15.0)
        self._config_error = said

    def _read_rows(
        self, dirs: Collection[pathlib.Path]
    ) -> tuple[list[viewmodel_listing.ListingRow], set[str]]:
        """Return the rows and the winners' ids, saying once why the unmerged marks are missing."""
        missing: list[str] = []
        listed = viewmodel_listing.rows_for(self.repo_cwd, dirs, warn=missing.append)
        # Each refresh repeats a reason that still holds.
        if missing and not self._marks_missing:
            self.app.notify(missing[0], severity="warning", timeout=15.0)
        self._marks_missing = bool(missing)
        return listed

    def _refresh_table(self) -> None:
        """Keep the cursor on the same session as activity reorders the rows."""
        table = self.query_one("#sessions", widgets.DataTable)
        selected = ""
        if self._runs and 0 <= table.cursor_row < len(self._runs):
            selected = self._runs[table.cursor_row].name
        # A zero width is the mount-time fill before layout: laid out as wide.
        width = self.size.width or _NARROW_COLS
        narrow = width < _NARROW_COLS
        labels = ["updated", "status"]
        if width >= _NARROWEST_COLS:
            labels.append("usage")
        labels.append("id")
        if width >= _WIDE_COLS:
            labels.append("branch")
        # `_runs` stays 1:1 with the rows: a dir that vanished since the listing is dropped from
        # both, or every cursor-indexed action past the gap maps to the wrong session.
        survivors: list[pathlib.Path] = []
        rows: dict[str, viewmodel_listing.SessionSummary] = {}
        dirs = {
            rd.name: rd for rd in viewmodel_listing.session_dirs(self.agent6_dir) if rd.is_dir()
        }
        listing, winners = self._read_rows(dirs.values())
        self._groups = {row.summary.session_id: row for row in listing if row.children}

        pending: list[_Row] = []

        def add(row: viewmodel_listing.ListingRow, id_cell: str) -> None:
            # The time is the row's: a group's latest child activity, as `sessions list` shows it.
            s = row.summary
            cells: dict[str, str | text.Text] = {
                "updated": format.format_when(row.group_last_activity, short=narrow),
                "usage": s.usage_cell,
                "id": _cell(id_cell),
                "branch": _cell(s.branch),
            }
            pending.append(
                _Row(
                    cells,
                    _status_cells(s, narrow=narrow),
                    s.task_label,
                    id_cell.index(s.session_id) + len(s.session_id),
                )
            )
            # Keep the cursor on the reserved id; a queued row has no session to open.
            survivors.append(
                dirs[s.parent].with_name(s.session_id)
                if s.status == "queued"
                else dirs[s.session_id]
            )
            rows[s.session_id] = s

        def emit(row: viewmodel_listing.ListingRow, depth: int) -> None:
            s = row.summary
            marked = s.id_cell(winner=s.status != "queued" and s.session_id in winners, column=True)
            if depth:
                add(row, format.child_id_cell(marked, depth))
                for child in row.children:
                    emit(child, depth + 1)
                return
            expanded = s.session_id in self._expanded
            folded = (
                f" ({format.child_count(len(row.children))})"
                if row.children and not expanded
                else ""
            )
            add(row, marked + folded)
            if expanded:
                for child in row.children:
                    emit(child, 1)

        for row in listing:
            emit(row, 0)
        # An unchanged list keeps its table: a refill scrolls the view back to the cursor.
        fill = (table.scrollable_content_region.width, labels, pending)
        refilled, self._filled = fill != self._filled, fill
        if refilled:
            _fill_table(table, labels, pending)
        self._runs = survivors
        self._summaries = rows
        self._announce(rows)
        if selected and refilled:
            row = next((i for i, rd in enumerate(survivors) if rd.name == selected), None)
            if row is not None:
                table.move_cursor(row=row)
        self._show_tally(len(listing))
        table.show_cursor = table.row_count > 0  # no full-height cursor over an empty body

    def _show_tally(self, count: int) -> None:
        """Name the repository in the title and count its sessions; the body says if it has none."""
        tally = f" · {count} session{'' if count == 1 else 's'}" if count else ""
        self.app.sub_title = f"{self.repo_cwd.name}{tally}"
        table = self.query_one("#sessions", widgets.DataTable)
        table.display = bool(count)
        self.query_one("#no-sessions").display = not count
        if count and self.focused is None:
            table.focus()  # a table loses the focus as it hides, and the arrow keys with it

    def action_toggle_children(self) -> None:
        """Expand or fold the selected group's children; the cursor stays on the group's row."""
        target = self._selected_group()
        if target is None:
            return
        if target in self._expanded:
            self._expanded.discard(target)
        else:
            self._expanded.add(target)
        self.action_refresh()
        table = self.query_one("#sessions", widgets.DataTable)
        row = next((i for i, rd in enumerate(self._runs) if rd.name == target), None)
        if row is not None:
            table.move_cursor(row=row)

    def _selected_group(self) -> str | None:
        """Return the group the cursor's row belongs to, its own or a child's; else None."""
        rd = self._selected_dir()
        if rd is None:
            return None
        sid = rd.name
        while sid not in self._groups:
            s = self._summaries.get(sid)
            if s is None or not s.parent or s.parent == sid:
                return None
            sid = s.parent
        return sid

    def action_open_selected(self) -> None:
        """Exit the hub with the selected session, for the run view to open."""
        if session_dir := self._selected_dir():
            self.app.exit(session_dir)

    def action_view_findings(self) -> None:
        """Open the selected session's stored findings."""
        if session_dir := self._selected_dir():
            self.app.push_screen(
                review.FindingsScreen(session_dir, self.repo_cwd, self.config_paths)
            )

    def action_view_logs(self) -> None:
        """Push the selected session's log view."""
        if not (session_dir := self._selected_dir()):
            return
        self.app.push_screen(
            logview.LogScreen(
                session_dir / layout.LOGS_NAME, title=lambda: f"logs · {session_dir.name}"
            )
        )

    def on_data_table_row_selected(self, _event: widgets.DataTable.RowSelected) -> None:
        """Open the row a click lands on when it is already selected; Enter is the screen's."""
        self.action_open_selected()

    def action_quit(self) -> None:
        """Quit; the app's built-in `quit` is not reached from a screen binding."""
        self.app.exit()

    def action_new_work(self) -> None:
        """Push the new-session screen."""
        self.app.push_screen(
            new_work.NewWorkScreen(
                self.repo_cwd,
                self.config_paths,
                presets=layer_presets.available_preset_names(self.repo_cwd, self.config_paths),
                plans=new_work.plan_choices(self._summaries.values()),
            )
        )

    @override
    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Grey unavailable actions and hide Children without a group.

        None greys a key where False would hide it, and a missing key reads as a
        capability the hub lacks. A run under model-owned git or with an unreadable manifest
        cannot merge.
        The CLI makes the other refusals (no commits, already merged).
        The summary's `merge.unmerged` mark is branch-derived and
        reads False for a session whose commits live only on its chain ref.

        Args:
            action: The action's name, from a key binding or a menu item.
            parameters: The action's arguments, unused.

        Returns:
            True, None to grey the key, or False to hide it.
        """
        del parameters
        if action == "toggle_children":
            return self._selected_group() is not None
        if action == "review_selected":
            rd = self._selected_dir()
            s = self._summaries.get(rd.name) if rd is not None else None
            return (
                None
                if s is None or not s.branch or s.status in session_status.LIVE_STATUS_WORDS
                else True
            )
        if action in ("merge_selected", "delete_selected"):
            return self._merge_or_delete_applies(action)
        if action in ("open_selected", "view_findings", "view_logs"):
            return None if self._selected_dir() is None else True
        return True

    def _merge_or_delete_applies(self, action: str) -> bool | None:
        """Return whether Merge or Delete applies to the selected run: hidden, greyed or offered."""
        rd = self._selected_dir()
        if rd is None:
            return None
        if action == "merge_selected":
            try:
                if manifest.read_manifest(rd).git_control == "model":
                    return None
            except manifest.ManifestError as exc:
                if viewmodel_listing.unreadable_reason(rd, exc):
                    return None
        s = self._summaries.get(rd.name)
        return None if s is not None and s.status in session_status.LIVE_STATUS_WORDS else True

    def on_data_table_row_highlighted(self, _event: widgets.DataTable.RowHighlighted) -> None:
        """Re-ask `check_action`, which textual does only on a bindings refresh."""
        self.refresh_bindings()

    def _selected_dir(self) -> pathlib.Path | None:
        """Return the session dir under the cursor, or None on an empty table."""
        table = self.query_one("#sessions", widgets.DataTable)
        if not (self._runs and 0 <= table.cursor_row < len(self._runs)):
            return None
        selected = self._runs[table.cursor_row]
        return None if self._summaries[selected.name].status == "queued" else selected

    def action_review_selected(self) -> None:
        """Open the new-session composer with `/review <branch>` for the selected run."""
        rd = self._selected_dir()
        s = self._summaries.get(rd.name) if rd is not None else None
        if s is None or not s.branch:
            self.notify("the selected session has no branch to review", severity="warning")
            return
        self.app.push_screen(
            new_work.NewWorkScreen(
                self.repo_cwd,
                self.config_paths,
                presets=layer_presets.available_preset_names(self.repo_cwd, self.config_paths),
                plans=new_work.plan_choices(self._summaries.values()),
                task=f"/review {s.branch}",
            )
        )

    def action_merge_selected(self) -> None:
        """Merge the selected session's branch into its base, after a confirm."""
        if not (session_dir := self._selected_dir()):
            return
        try:
            same = merge_plan.same_paths_note(self.repo_cwd, session_dir)
            preview = merge_plan.merge_preview(
                self.repo_cwd, session_dir, config_paths=self.config_paths
            )
        except errors.GitError as exc:
            self.app.notify(str(exc), severity="error", timeout=15.0)
            return
        if preview.refusal is not None:
            why = spawn.capture_message(preview.refusal)
            if preview.resolve_with:
                self._offer_to_resolve(session_dir, preview.resolve_with, why)
                return
            title = f"Session {session_dir.name} cannot be merged"
            self.app.push_screen(modals.MergeModal(title, why, None))
            return
        self.app.push_screen(
            modals.MergeModal(
                f"Merge session {session_dir.name}?",
                "Merges this session's branch into its base using your git.merge_method, as"
                " `agent6 sessions merge` does. If the base is checked out, its files are updated"
                " too; a file with uncommitted changes keeps them. No checkout switches branch."
                + (f"\n\n{same}" if same else ""),
                preview.titles,
            ),
            self._on_merge_confirm(session_dir),
        )

    def action_delete_selected(self) -> None:
        """Delete the selected session's history through the CLI, after a confirm.

        History only: the branch and its commits are `sessions prune`'s.
        """
        if not (session_dir := self._selected_dir()):
            return
        session_id = session_dir.name
        self.app.push_screen(
            modals.ConfirmModal(
                f"Delete session {session_id}'s history?",
                "Runs `agent6 sessions remove`: removes its transcripts, events and manifest from"
                " the state dir. The run branch and its commits are kept.",
                confirm_label="Delete",
                danger=True,
            ),
            self._on_delete_confirm(session_id),
        )

    def _on_delete_confirm(self, session_id: str) -> Callable[[bool | None], None]:
        """Return the confirm callback that runs the delete and refreshes."""

        def cb(confirmed: bool | None) -> None:
            if not confirmed:
                return
            ok, msg = _run_delete_cli(self.repo_cwd, session_id, self.config_paths)
            self.app.notify(msg, severity="information" if ok else "error", timeout=10.0)
            self.action_refresh()

        return cb

    def _on_merge_confirm(
        self, session_dir: pathlib.Path
    ) -> Callable[[tuple[str, ...] | None], None]:
        """Return the confirm callback that runs the merge and refreshes."""

        def cb(titles: tuple[str, ...] | None) -> None:
            if titles is None:
                return
            end, msg = _merge_run(self.repo_cwd, session_dir, self.config_paths, titles)
            if end.resolve_with:
                self._offer_to_resolve(session_dir, end.resolve_with, msg)
                return
            ok = end.code == 0
            self.app.notify(msg, severity="information" if ok else "error", timeout=10.0)
            self.action_refresh()

        return cb

    def _offer_to_resolve(self, session_dir: pathlib.Path, branch: str, said: str) -> None:
        """Ask to resume the session with the branch merged in, for a conflict in its worktree.

        Args:
            session_dir: The session.
            branch: The branch its merge conflicts with.
            said: What the merge says of the conflict; its first line names the paths.
        """
        self.app.push_screen(
            modals.ConfirmModal(
                f"Merge conflict in session {session_dir.name}",
                f"{said.splitlines()[0]}\n\nResume the session to resolve it: agent6 merges"
                f" {branch} into the session's work in its own worktree, the"
                " session resolves the conflicts, and you merge again.",
                confirm_label="Resume and resolve",
            ),
            self._on_resolve_confirm(session_dir, branch),
        )

    def _on_resolve_confirm(
        self, session_dir: pathlib.Path, branch: str
    ) -> Callable[[bool | None], None]:
        """Return the confirm callback that resumes the run with the branch merged in."""

        def cb(confirmed: bool | None) -> None:
            if not confirmed:
                return
            err = spawn.spawn_detached_resume(
                self.repo_cwd,
                session_dir.name,
                config_paths=self.config_paths,
                flags=(f"--merge={branch}",),
            )
            self.app.notify(
                err or f"resuming {session_dir.name} with {branch} merged in",
                severity="error" if err else "information",
                timeout=10.0,
            )
            self.action_refresh()

        return cb

    def action_prune(self) -> None:
        """Run `agent6 sessions prune` after a confirm; the dialog names what it removes."""
        title, body, action = keymap.PRUNE_MERGED_CONFIRM
        self.app.push_screen(
            modals.ConfirmModal(title, body, confirm_label=action, danger=True),
            self._on_prune_confirm(delete_squashed=False),
        )

    def action_prune_squashed(self) -> None:
        """Run `agent6 sessions prune --delete-squashed` after a confirm."""
        self.app.push_screen(
            modals.ConfirmModal(
                "Prune merged sessions, squash-merged too?",
                "Runs `agent6 sessions prune --delete-squashed`: also force-deletes branches"
                " and chain refs the manifest confirms were squash-merged into a base that"
                " still holds the merged work. Each deletion prints its undelete command.",
                confirm_label="Prune",
                danger=True,
            ),
            self._on_prune_confirm(delete_squashed=True),
        )

    def _on_prune_confirm(self, *, delete_squashed: bool) -> Callable[[bool | None], None]:
        """Return the confirm callback that runs the prune and refreshes."""

        def cb(confirmed: bool | None) -> None:
            if not confirmed:
                return
            ok, msg = _run_prune_cli(
                self.repo_cwd, delete_squashed=delete_squashed, config_paths=self.config_paths
            )
            self.app.notify(msg, severity="information" if ok else "error", timeout=10.0)
            self.action_refresh()

        return cb

    def action_clear_asks(self) -> None:
        """Run `agent6 sessions remove --asks` after a confirm."""

        def cb(confirmed: bool | None) -> None:
            if not confirmed:
                return
            ok, msg = _run_clear_asks_cli(self.repo_cwd, self.config_paths)
            self.app.notify(msg, severity="information" if ok else "error", timeout=10.0)
            self.action_refresh()

        self.app.push_screen(
            modals.ConfirmModal(
                "Clear this directory's saved asks?",
                "Runs `agent6 sessions remove --asks`: removes every saved `agent6 ask` transcript"
                " for this directory. Asks run elsewhere are untouched.",
                confirm_label="Clear",
                danger=True,
            ),
            cb,
        )

    def action_open_config(self) -> None:
        """Push the config editor, or name `agent6 config fix` when the config is invalid."""
        try:
            layer.load_effective(self.repo_cwd, self.config_paths)
        except validation.ConfigError as exc:
            self.app.notify(
                "Config is invalid, so it can't be opened. Run `agent6 config fix` in a"
                f" terminal to drop invalid entries, then reopen.\n{exc}",
                severity="error",
                timeout=15.0,
            )
            return
        self.app.push_screen(config_page.ConfigScreen(self.repo_cwd, self.config_paths))

    def action_open_files(self) -> None:
        """Push the working-tree file browser."""
        try:
            page = files.FilesScreen(self.repo_cwd)
        except errors.GitError as exc:
            self.app.notify(f"Could not open files: {exc}", severity="error")
            return
        self.app.push_screen(page)

    def action_open_machines(self) -> None:
        """Push the machines screen."""
        self.app.push_screen(
            machines.MachinesScreen(self.agent6_dir, self.repo_cwd, self.config_paths)
        )

    def action_open_questions(self) -> None:
        """Push the Questions screen."""
        self.app.push_screen(questions.QuestionsScreen(self.repo_cwd))


class Agent6HomeApp(tui_app.Agent6TUI):
    """The hub opens newly started sessions in its own terminal."""

    CSS = """
    #sessions, #no-sessions { height: 1fr; border: round $primary; background: $surface; }
    #no-sessions { padding: 0 1; }
    #sessions:focus { border: round $accent; }
    /* A panel-coloured header, and a selection bar only when focused. */
    #sessions > .datatable--header { background: $panel; color: $foreground; text-style: bold; }
    #sessions > .datatable--cursor { background: transparent; color: $foreground; }
    #sessions:focus > .datatable--cursor {
        background: $primary 40%; color: $text; text-style: bold;
    }
    """

    def __init__(
        self,
        agent6_dir: pathlib.Path,
        repo_cwd: pathlib.Path,
        config_paths: tuple[pathlib.Path, ...] = (),
        opened: list[pathlib.Path] | None = None,
    ) -> None:
        """Bind the app to the state dir, the repo, the config path and the hub loop's record."""
        super().__init__(None, from_hub=True, config_paths=config_paths, opened=opened)
        self.agent6_dir = agent6_dir
        self.repo_cwd = repo_cwd

    @override
    async def on_mount(self) -> None:
        """Push the hub."""
        self.push_screen(HomeScreen(self.agent6_dir, self.repo_cwd, self.config_paths))
        notify.idle()


def _merge_run(
    repo_cwd: pathlib.Path,
    session_dir: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...] = (),
    titles: tuple[str, ...] = (),
) -> tuple[merge_plan.MergeEnd, str]:
    """Return how the session's merge ended, and what it said; no child process."""
    end, said = merge_plan.merge_session_dir(
        repo_cwd, session_dir, method=None, config_paths=config_paths, titles=titles
    )
    return end, spawn.capture_message(said)


def _run_delete_cli(
    repo_cwd: pathlib.Path, session_id: str, config_paths: tuple[pathlib.Path, ...] = ()
) -> tuple[bool, str]:
    """Return whether `agent6 sessions remove` succeeded on the session, and its output."""
    argv = [*spawn.agent6_argv(config_paths), "sessions", "remove", "--yes", "--", session_id]
    ok, msg = spawn.run_cli_capture(argv, repo_cwd)
    return ok, msg or ("removed" if ok else "could not remove")


def _run_prune_cli(
    repo_cwd: pathlib.Path, *, delete_squashed: bool, config_paths: tuple[pathlib.Path, ...] = ()
) -> tuple[bool, str]:
    """Return whether `agent6 sessions prune` succeeded, and its output."""
    argv = [*spawn.agent6_argv(config_paths), "sessions", "prune"]
    if delete_squashed:
        argv.append("--delete-squashed")
    ok, msg = spawn.run_cli_capture(argv, repo_cwd)
    return ok, msg or ("pruned" if ok else "prune failed")


def _run_clear_asks_cli(
    repo_cwd: pathlib.Path, config_paths: tuple[pathlib.Path, ...] = ()
) -> tuple[bool, str]:
    """Return whether `agent6 sessions remove --asks` succeeded, and its output."""
    ok, msg = spawn.run_cli_capture(
        [*spawn.agent6_argv(config_paths), "sessions", "remove", "--asks", "--yes"], repo_cwd
    )
    return ok, msg or ("saved asks cleared" if ok else "could not clear the saved asks")


def run_home(
    agent6_dir: pathlib.Path,
    repo_cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...] = (),
    opened: list[pathlib.Path] | None = None,
) -> tui_app.TuiExit | None:
    """Run the hub until the operator picks a session or quits.

    Args:
        agent6_dir: The repo's state dir.
        repo_cwd: The repo.
        config_paths: The invocation's `--config`.
        opened: Gains each session that the hub shows in its own app, as it does one started there.

    Returns:
        The exit that names the session to open next, or None to quit.
    """
    while True:
        result = tui_app.run_view(Agent6HomeApp(agent6_dir, repo_cwd, config_paths, opened))
        if result is not None and not isinstance(result, tui_app.TuiExit):
            result = tui_app.TuiExit(open_next=result)  # a session picked on a screen of the hub
        if result is None or result.quit_hub:
            return None
        if result.open_next is not None:
            return result
