# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The Questions screen: every open question set of the repository, answered in place.

Enter opens a set in the question dialog the run views use; Esc in the dialog keeps the draft.
"""

from __future__ import annotations

import pathlib
import time
from typing import ClassVar, override

try:
    from rich import text as rich_text
    from textual import app as textual_app
    from textual import screen
    from textual import widgets as textual_widgets
except ImportError as e:  # pragma: no cover - clear runtime message
    raise ImportError(
        "agent6 TUI requires the 'textual' package (part of the base install)."
        " Reinstall agent6, or `pip install textual`."
    ) from e

from agent6 import terminal
from agent6.sessions import ipc_questions
from agent6.ui import keymap
from agent6.ui.tui import menubar, screen_chrome, theme
from agent6.ui.tui import prompts as tui_prompts
from agent6.viewmodel import listing, questions
from agent6.viewmodel.machine import state as machine_state

# How often the list rereads what each journal gained.
_POLL_S = 2.0
# Narrower than this, the status column is cut to _STATUS_CUT cells so the question shows.
_NARROW_COLS = 120
_STATUS_CUT = 20
_COLUMNS = ("asked", "status", "session")


def needs_you(session_id: str) -> str:
    """Return the title of the hub's toast for a session that waits on the operator."""
    return f"{session_id} needs you"


class QuestionsScreen(screen_chrome.ScreenChrome, screen.Screen[None]):
    """The open question sets: those a run waits on first, then the rest, oldest first."""

    CSS = (
        theme.PALETTE_CSS
        + """
    QuestionsScreen { layers: base dropdown; }
    #questions, #none-open { height: 1fr; border: round $primary; background: $surface; }
    #questions:focus { border: round $accent; }
    #none-open { padding: 0 1; }
    #questions > .datatable--header { background: $panel; color: $foreground; text-style: bold; }
    #questions > .datatable--cursor { background: transparent; color: $foreground; }
    #questions:focus > .datatable--cursor {
        background: $primary 40%; color: $text; text-style: bold;
    }
    """
    )
    MENUS: ClassVar = (
        menubar.Menu(
            "File",
            (
                menubar.MenuItem("Back", "close"),
                menubar.MenuItem("Quit", "quit"),
            ),
        ),
        menubar.Menu(
            "Questions",
            (
                menubar.MenuItem(keymap.ANSWER_QUESTION, "answer_question"),
                menubar.MenuItem("Refresh", "refresh"),
            ),
        ),
        menubar.Menu(
            "View",
            (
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
        ("answer_question", "Answer"),
        ("refresh", "Refresh"),
        ("help", "Help"),
        ("close", "Back"),
    )
    BINDINGS: ClassVar = menubar.menu_bindings("questions", MENUS, footer=FOOTER)
    COMMANDS: ClassVar = screen.Screen.COMMANDS | {screen_chrome.MenuCommands}
    HELP_TITLE: ClassVar = "agent6 questions: keys & actions"
    HELP_HINTS: ClassVar = ("Enter answers the selected set; Esc in its dialog keeps the draft",)

    def __init__(self, repo_cwd: pathlib.Path) -> None:
        """Bind the screen to the repository whose sessions it lists."""
        super().__init__()
        self.repo_cwd = repo_cwd
        self._folds = questions.Folds()
        self._sets: tuple[questions.OpenSet, ...] = ()
        # One dispatcher per answer dir: each knows whether its run reads an answer now.
        self._dispatchers: dict[pathlib.Path, tui_prompts.PromptDispatcher] = {}

    @override
    def compose(self) -> textual_app.ComposeResult:
        """Yield the menu bar, the list, the line shown when it is empty, and the footer."""
        yield menubar.MenuBar(self.MENUS)
        table = screen_chrome.ActionTable(id="questions", cursor_type="row")
        table.border_title = "questions"
        yield table
        empty = textual_widgets.Static(questions.NONE_OPEN, id="none-open")
        empty.border_title = "questions"
        yield empty
        yield screen_chrome.Footer()

    def on_mount(self) -> None:
        """Fill the list and start the poll."""
        self.action_refresh()
        self.query_one("#questions", textual_widgets.DataTable).focus()
        self.set_interval(_POLL_S, self.action_refresh)

    def on_resize(self) -> None:
        """Refill: the question column takes the width the other columns leave."""
        self.action_refresh()

    def action_refresh(self) -> None:
        """Reread the open sets, mark a closed set, and refill the list.

        The cursor stays on the set it was on, wherever its row moved.
        """
        table = self.query_one("#questions", textual_widgets.DataTable)
        selected = self._selected()
        self._sets = questions.open_sets(self.repo_cwd, self._folds)
        for answer_dir, dispatcher in self._dispatchers.items():
            still = {s.prompt.id for s in self._sets if s.answer_dir == answer_dir}
            dispatcher.mark_gone(answer_dir, still)
        now = time.time()
        rows = [self._cells(s, now) for s in self._sets]
        widths = [
            max([len(label)] + [r[i].cell_len for r in rows]) for i, label in enumerate(_COLUMNS)
        ]
        # A zero width is the mount-time fill before layout: laid out as wide.
        if (self.size.width or _NARROW_COLS) < _NARROW_COLS:
            widths[1] = min(widths[1], _STATUS_CUT)
        table.clear(columns=True)
        for label, width in zip(_COLUMNS, widths, strict=True):
            table.add_column(label, width=width)
        fixed = sum(width + 2 for width in widths)
        table.add_column(
            "question", width=max(24, table.scrollable_content_region.width - fixed - 2)
        )
        for cells in rows:
            table.add_row(*cells)
        empty = not self._sets
        table.display = not empty
        self.query_one("#none-open").display = empty
        keys = [(s.answer_dir, s.prompt.id) for s in self._sets]
        if selected is not None and (selected.answer_dir, selected.prompt.id) in keys:
            table.move_cursor(row=keys.index((selected.answer_dir, selected.prompt.id)))

    @staticmethod
    def _cells(s: questions.OpenSet, now: float) -> tuple[rich_text.Text, ...]:
        """Return a set's row: its age, status, asker and first question, cut with an ellipsis."""
        status = s.status() + (f"; {ipc_questions.DRAFT_SAVED}" if s.drafted else "")
        first = (
            terminal.escape_unprintable(s.prompt.questions[0].question)
            if s.prompt.questions
            else ""
        )
        more = len(s.prompt.questions) - 1
        cells = (
            rich_text.Text(s.age(now)),
            rich_text.Text(status, style=theme.status_style("waiting") if s.waits else ""),
            rich_text.Text(s.asker),
            rich_text.Text(first + (f" (+{more} more)" if more else "")),
        )
        for cell in cells:
            cell.no_wrap, cell.overflow = True, "ellipsis"
        return cells

    def _selected(self) -> questions.OpenSet | None:
        """Return the set under the cursor."""
        table = self.query_one("#questions", textual_widgets.DataTable)
        if self._sets and 0 <= table.cursor_row < len(self._sets):
            return self._sets[table.cursor_row]
        return None

    def on_data_table_row_selected(self, _event: textual_widgets.DataTable.RowSelected) -> None:
        """Answer the row a click lands on when it is already selected; Enter is the screen's."""
        self.action_answer_question()

    def action_answer_question(self) -> None:
        """Open the selected set in the question dialog, filled from its draft."""
        chosen = self._selected()
        if chosen is None:
            return
        theme.withdraw(self.app, needs_you(chosen.session_id))
        self._dispatcher(chosen).open_set(chosen.answer_dir, chosen.prompt, live=chosen.live)

    def _dispatcher(self, chosen: questions.OpenSet) -> tui_prompts.PromptDispatcher:
        """Return the dispatcher of the set's answer dir, made on first use."""
        answer_dir = chosen.answer_dir
        held = self._dispatchers.get(answer_dir)
        if held is not None:
            return held
        if chosen.machine:
            machine_dir = answer_dir.parent.parent

            def answerable() -> bool:
                return not machine_state.machine_verb_refusal(machine_dir, chosen.machine, "answer")

            lost = tui_prompts.MACHINE_ANSWER_LOST
        else:

            def answerable() -> bool:
                return listing.session_is_live(answer_dir)

            lost = tui_prompts.SESSION_ANSWER_LOST
        made = tui_prompts.PromptDispatcher(
            self.app, answerable=answerable, lost=lost, menu="Questions"
        )
        self._dispatchers[answer_dir] = made
        return made

    def action_quit(self) -> None:
        """Quit the app."""
        self.app.exit()

    def action_close(self) -> None:
        """Return to the hub."""
        self.dismiss()
