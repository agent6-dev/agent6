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

from agent6.sessions import ipc
from agent6.ui import keymap
from agent6.ui.tui import menubar, screen_chrome, theme
from agent6.ui.tui import prompts as tui_prompts
from agent6.viewmodel import listing, questions
from agent6.viewmodel.machine import state as machine_state

# How often the list rereads what each journal gained.
_POLL_S = 2.0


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
    HELP_TITLE: ClassVar = "agent6 questions — keys & actions"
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
        table = textual_widgets.DataTable(id="questions", cursor_type="row")
        table.border_title = "Questions"
        yield table
        empty = textual_widgets.Static(questions.NONE_OPEN, id="none-open")
        empty.border_title = "Questions"
        yield empty
        yield screen_chrome.Footer()

    def on_mount(self) -> None:
        """Set the columns, fill the list and start the poll."""
        table = self.query_one("#questions", textual_widgets.DataTable)
        table.add_columns("asked", "status", "session", "question")
        self.action_refresh()
        table.focus()
        self.set_interval(_POLL_S, self.action_refresh)

    def action_refresh(self) -> None:
        """Reread the open sets, close a dialog whose set closed, and refill the list.

        The cursor stays on the set it was on, wherever its row moved.
        """
        table = self.query_one("#questions", textual_widgets.DataTable)
        selected = self._selected()
        self._sets = questions.open_sets(self.repo_cwd, self._folds)
        for answer_dir, dispatcher in self._dispatchers.items():
            still = {s.prompt.id for s in self._sets if s.answer_dir == answer_dir}
            dispatcher.close_gone(answer_dir, still)
        table.clear()
        now = time.time()
        for s in self._sets:
            status = s.status() + (f"; {ipc.DRAFT_SAVED}" if s.drafted else "")
            first = s.prompt.questions[0].question if s.prompt.questions else ""
            more = len(s.prompt.questions) - 1
            table.add_row(
                s.age(now),
                rich_text.Text(status, style=theme.status_style("waiting") if s.waits else ""),
                rich_text.Text(s.asker),
                rich_text.Text(first + (f" (+{more} more)" if more else "")),
            )
        empty = not self._sets
        table.display = not empty
        self.query_one("#none-open").display = empty
        keys = [(s.answer_dir, s.prompt.id) for s in self._sets]
        if selected is not None and (selected.answer_dir, selected.prompt.id) in keys:
            table.move_cursor(row=keys.index((selected.answer_dir, selected.prompt.id)))

    def _selected(self) -> questions.OpenSet | None:
        """Return the set under the cursor."""
        table = self.query_one("#questions", textual_widgets.DataTable)
        if self._sets and 0 <= table.cursor_row < len(self._sets):
            return self._sets[table.cursor_row]
        return None

    def on_data_table_row_selected(self, _event: textual_widgets.DataTable.RowSelected) -> None:
        """Answer the row on Enter or a double click; the table consumes Enter itself."""
        self.action_answer_question()

    def action_answer_question(self) -> None:
        """Open the selected set in the question dialog, filled from its draft."""
        chosen = self._selected()
        if chosen is None:
            return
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
