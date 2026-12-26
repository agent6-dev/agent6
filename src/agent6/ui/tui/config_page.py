# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The config page: a renderer over the shared config view and the shared edit path.

The config logic lives in `viewmodel.config_view`, `config.write` and `config.write_entries`.
One registry, `CONFIG_ACTIONS`, feeds the footer labels and the palette descriptions;
the keys are the keymap's.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Iterator
from typing import ClassVar, override

import textual
from rich import cells, markup, text
from textual import app, containers, events, geometry
from textual import screen as textual_screen
from textual import widgets as textual_widgets
from textual.widget import Widget

from agent6 import errors
from agent6.app import confine
from agent6.app.session import setup as session_setup
from agent6.config import io, layer, layer_data, notices, validation, write, write_entries
from agent6.ui.tui import config_forms, config_model, menubar, modals, screen_chrome
from agent6.viewmodel import config_view


@dataclasses.dataclass(frozen=True, slots=True)
class Action:
    """A page action, reachable from the footer, the menus and the command palette.

    Attributes:
        id: The action name the handler `action_<id>` answers to.
        label: The footer word.
        description: The palette's help text.
    """

    id: str
    label: str
    description: str


def _entry_label(key: str) -> str:
    """Return the entry table a setting belongs to, as the edit popup names it, or ""."""
    if key == "review.reviewers":
        return "reviewer"
    entry = write_entries.entry_of(key)
    return entry[0].label if entry is not None else ""


# The one registry of the page's actions.
CONFIG_ACTIONS: tuple[Action, ...] = (
    Action("search", "Filter", "Filter settings by name"),
    Action("toggle_modified", "Modified only", "Show only settings a config layer set"),
    Action("edit", "Edit", "Edit the selected setting (dropdown for choices)"),
    *(
        Action(
            f"add_{table.label.lower().replace(' ', '_')}",
            f"Add {table.label}…",
            f"Add a {table.path}.<name> entry via a form",
        )
        for table in write_entries.ENTRY_TABLES
    ),
    Action("add_reviewer", "Add reviewer…", "Append a reviewer to the ordered panel roster"),
    Action("add_preset", "Add preset…", "Create an empty [presets.<name>] table and select it"),
    Action(
        "remove_preset",
        "Remove preset…",
        "Remove the selected preset's table from both layers and reset preset",
    ),
    Action("choose_preset", "Preset…", "Set preset; the page shows and edits the selected preset"),
    Action(
        "remove_entry",
        "Remove entry…",
        "Remove the selected provider, MCP server or skill entry, or a reviewer of the roster",
    ),
    # The labels match the home and run footers.
    Action("reset", "Unset override…", "Unset the selected setting in its source config layer"),
    Action("reload", "Refresh", "Re-read config from disk"),
    # Menu and palette only; the built-in "Theme" is filtered out app-wide.
    Action("choose_theme", "Theme…", "Choose a colour theme"),
    Action("help", "Help", "Show all actions and shortcuts"),
    Action("close", "Back", "Back to the hub"),
)


def _leaf(s: config_view.ConfigSetting) -> str:
    """Return the key under its section, as a row shows it."""
    parts = io.split_key(s.key)
    return io.render_key(parts[1:] if len(parts) > 1 else parts)


class _NavTable(textual_widgets.DataTable[str]):
    """A settings table whose arrow keys hand off to the section headers at its edges.

    With the headers arrow-navigable too, the whole config reads as one list.
    """

    @override
    def action_cursor_down(self) -> None:
        """Move down, or hand off to the next section's header at the bottom row."""
        if self.cursor_row >= self.row_count - 1:
            self._hand_off(1)
        else:
            super().action_cursor_down()
            self._keep_in_view()

    @override
    def action_cursor_up(self) -> None:
        """Move up, or hand off to this section's header at the top row."""
        if self.cursor_row <= 0:
            self._hand_off(-1)
        else:
            super().action_cursor_up()
            self._keep_in_view()

    def _keep_in_view(self) -> None:
        """Scroll the page just enough to show the cursor row."""
        if isinstance(self.screen, ConfigScreen):
            self.screen.scroll_focused_into_view()

    def _hand_off(self, direction: int) -> None:
        """Pass the arrow at an edge to the screen's section navigation."""
        screen = self.screen
        section = self.id[4:] if self.id else ""
        if isinstance(screen, ConfigScreen):
            screen.nav_from_table(section, direction)


class ConfigScreen(screen_chrome.ScreenChrome, textual_screen.Screen[None]):
    """The config viewer and editor: per-section tables, a filter, provenance, edit and unset."""

    CSS = """
    ConfigScreen { layers: base dropdown; background: $surface; }
    /* One slim row: inline filter (left) + count/modified tag (right). */
    #topbar { height: 1; padding: 0 1; }
    #search { width: 1fr; height: 1; border: none; background: transparent; padding: 0; }
    #search:focus { background: $primary 25%; }  /* $boost is transparent */
    #status { width: auto; height: 1; color: $text-muted; content-align: right middle; }
    /* Sections sit on a surface card; the panel-coloured bars (the one pinned
       column header + each section's title row) carry the structure -- the same
       colour as the top menu bar and footer. No zebra. */
    /* The header + sections share ONE rounded card (matching the home runs table
       and the dashboard panels); the border tracks focus via :focus-within. */
    #config-card { height: 1fr; border: round $primary; background: $surface; }
    #config-card:focus-within { border: round $accent; }
    #settings { height: 1fr; background: $surface; }
    .section-table { height: auto; margin: 0; background: transparent; }
    #status { height: auto; padding: 0 1; color: $text-muted; }
    /* The ONE pinned column header (a panel bar) -- section tables hide theirs. */
    #col-header { height: 1; background: $panel; }
    #col-header > .datatable--header {
        background: $panel; color: $foreground; text-style: bold;
    }
    /* A selection bar marks only the focused table's row. */
    .section-table > .datatable--cursor { background: transparent; color: $foreground; }
    .section-table:focus > .datatable--cursor {
        background: $primary 40%; color: $text; text-style: bold;
    }
    /* Flat sections; each title is a panel bar (matching the column header) that
       separates the sections. The title gets its OWN focus bar so arrow nav onto
       a header stays visible (otherwise focus there looks "lost"). */
    ConfigScreen Collapsible {
        background: transparent; border: none; padding: 0; margin: 0;
    }
    ConfigScreen CollapsibleTitle {
        padding: 0 1; color: $foreground; text-style: bold; background: $panel;
    }
    ConfigScreen CollapsibleTitle:focus { background: $primary 40%; color: $text; }
    ConfigScreen Collapsible > Contents { padding: 0; }
    """
    MENUS: ClassVar = (
        menubar.Menu(
            "Config",
            (
                menubar.MenuItem("Refresh", "reload"),
                menubar.MenuItem("Back", "close"),
                menubar.MenuItem("Quit", "quit"),
            ),
        ),
        menubar.Menu(
            "Edit",
            (
                menubar.MenuItem("Edit setting…", "edit"),
                *(
                    menubar.MenuItem(a.label, a.id)
                    for a in CONFIG_ACTIONS
                    if a.id.startswith("add_")
                ),
                menubar.MenuItem("Remove entry…", "remove_entry", danger=True),
                menubar.MenuItem("Remove preset…", "remove_preset", danger=True),
                menubar.MenuItem("Unset override…", "reset"),
            ),
        ),
        menubar.Menu(
            "View",
            (
                menubar.MenuItem("Filter", "search"),
                menubar.MenuItem("Modified only", "toggle_modified"),
                menubar.MenuItem("Preset…", "choose_preset"),
                menubar.MenuItem("Theme…", "choose_theme"),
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
    # Page actions first, then Help and Back, the order of the home and run footers.
    FOOTER: ClassVar = tuple(
        (a.id, a.label)
        for a in CONFIG_ACTIONS
        if a.id not in {"reset", "choose_theme", "add_preset", "remove_preset"}
    )
    BINDINGS: ClassVar = menubar.menu_bindings("config", MENUS, footer=FOOTER)
    COMMANDS: ClassVar = textual_screen.Screen.COMMANDS | {screen_chrome.MenuCommands}
    HELP_TITLE: ClassVar = "agent6 config: keys & actions"
    HELP_HINTS: ClassVar = ("Enter edits the selected setting",)

    def __init__(
        self, repo_root: pathlib.Path, config_paths: tuple[pathlib.Path, ...] = ()
    ) -> None:
        super().__init__()
        self.repo_root = repo_root
        self.config_paths = config_paths
        self._eff: layer_data.EffectiveConfig | None = None
        self._view: config_view.ConfigView | None = None
        self._table_rows: dict[
            str, list[config_view.ConfigSetting]
        ] = {}  # per section, in row order
        self._modified_only = False

    @override
    def palette_commands(self) -> Iterator[screen_chrome.PaletteCommand]:
        """Yield the menu actions with the registry's descriptions as their help."""
        descriptions = {a.id: a.description for a in CONFIG_ACTIONS}
        for item, handler, menu_title in screen_chrome.menu_palette_commands(self, self.MENUS):
            yield item, handler, descriptions.get(item.action, menu_title)

    @override
    def compose(self) -> app.ComposeResult:
        """Yield the menu bar, the filter row, the pinned header and one table per section.

        The sections are fixed once the view loads; a reload only repopulates rows.

        Yields:
            The widgets top to bottom, the footer last.
        """
        self._rebuild_view()
        yield menubar.MenuBar(self.MENUS)
        with containers.Horizontal(id="topbar"):
            yield textual_widgets.Input(placeholder="/  filter settings…", id="search")
            yield textual_widgets.Static("", id="status")
        # One pinned column header; the section tables hide theirs and share its widths.
        with containers.Vertical(id="config-card"):
            yield textual_widgets.DataTable(id="col-header")
            with containers.VerticalScroll(id="settings"):
                for section in self._sections():
                    table = _NavTable(id=f"tbl-{section}", classes="section-table")
                    yield textual_widgets.Collapsible(
                        table,
                        title=markup.escape(f"[{section}]"),
                        collapsed=False,
                        id=f"sec-{section}",
                    )
        yield screen_chrome.Footer()

    def _sections(self) -> tuple[str, ...]:
        """Return the view's sections, in order."""
        return self._view.sections if self._view is not None else ()

    @property
    def _selected_preset(self) -> str:
        """The preset the page edits: the effective `agent6.preset`, "" for `none`."""
        return write.selected_preset(self._eff) if self._eff is not None else ""

    def _rebuild_view(self) -> None:
        """Load the effective config, run this process's git under it, and build the view."""
        eff = layer.load_effective(self.repo_root, self.config_paths)
        session_setup.apply_git_ops_policy(eff.config)
        self._eff = eff
        resolved: dict[str, config_view.Resolved] = {}
        try:
            resolved = confine.resolved_config_values(eff.config, self.repo_root)
        except errors.GitJailUnavailableError as exc:
            # The page stays: the setting the reason names can be changed on it.
            self.notify(
                f"The page leaves out what `auto` settings resolve to: {exc}",
                severity="warning",
                timeout=15.0,
            )
        self._view = config_view.build_config_view(eff, resolved=resolved)

    def _entry_source(self, key: str) -> str:
        """Return the highest layer holding this entry or any of its leaves."""
        if self._eff is not None:
            for source in reversed(self._eff.layers):
                if any(
                    leaf == key or leaf.startswith(key + ".")
                    for leaf in layer_data.flatten_leaves(source.data)
                ):
                    return source.source
        return "default"

    def _reload(self) -> bool:
        """Re-read the config and repaint; a config invalid on disk keeps the last-good view.

        Returns:
            Whether the re-read succeeded.
        """
        try:
            self._rebuild_view()
        except validation.ConfigError as exc:
            self.notify(
                f"config is invalid on disk; showing the last-loaded values."
                f" Run `agent6 config fix` (or edit the file). {exc}",
                severity="error",
                timeout=10.0,
            )
            return False
        self._fit_columns()
        self._refresh()
        return True

    def on_mount(self) -> None:
        """Set the shared columns, fill the rows and focus the first table."""
        self.query_one("#config-card").border_title = "settings"
        header = self.query_one("#col-header", textual_widgets.DataTable)
        header.show_cursor = False
        header.can_focus = False
        for table in self.query(_NavTable):
            table.cursor_type = "row"
            table.show_header = False
        self._fit_columns()
        self._refresh()
        self.app.sub_title = f"config · {self.repo_root.name}"
        tables = list(self.query(_NavTable))
        if tables:
            tables[0].focus()

    def _fit_columns(self) -> bool:
        """Size the pinned header and section tables to the same viewport.

        Returns:
            Whether the tables need their rows back.
        """
        if self._view is None:
            return False
        header = self.query_one("#col-header", textual_widgets.DataTable)
        settings = self.query_one("#settings", containers.VerticalScroll)
        # Reserve the card border, the list's scrollbar and both sides of each cell.
        room = (
            self.app.size.width
            - self.query_one("#config-card").styles.gutter.width
            - settings.styles.scrollbar_size_vertical
            - 6 * header.cell_padding
        )
        longest = max((cells.cell_len(_leaf(s)) for s in self._view.settings), default=7)
        key = max(7, min(longest, room - 24))
        widths = [key, max(5, min(28, room - key - 12)), 12]
        if [c.width for c in header.ordered_columns] == widths:
            return False
        for table in self.query(textual_widgets.DataTable):
            table.clear(columns=True)
            for label, width in zip(("setting", "value", "source"), widths, strict=True):
                table.add_column(label, width=width)
        return True

    def on_resize(self) -> None:
        """Keep the cursor on its setting when the columns change width."""
        cursors = [(t, t.cursor_row) for t in self.query(_NavTable)]
        if self._fit_columns():
            self._refresh()
            for table, row in cursors:
                table.move_cursor(row=row)

    def _matches(self, s: config_view.ConfigSetting, query: str) -> bool:
        """Return whether a setting passes the filter box and the modified-only toggle."""
        if self._modified_only and not s.modified:
            return False
        return query in s.key.lower() if query else True

    def _refresh(self) -> None:
        """Repopulate every section's rows from the view through the filters."""
        if self._view is None:
            return
        focused = self.focused
        parent = getattr(focused, "parent", None)
        focused_section: str | None = None
        if isinstance(focused, _NavTable) and focused.id:
            focused_section = focused.id[4:]
        elif (
            isinstance(parent, textual_widgets.Collapsible)
            and parent.id
            and parent.id.startswith("sec-")
        ):
            focused_section = parent.id[4:]
        query = self.query_one("#search", textual_widgets.Input).value.strip().lower()
        by_section: dict[str, list[config_view.ConfigSetting]] = {}
        for s in self._view.settings:
            if self._matches(s, query):
                by_section.setdefault(s.section, []).append(s)
        shown = 0
        for section in self._view.sections:
            rows = by_section.get(section, [])
            self._table_rows[section] = rows
            table = self.query_one(f"#tbl-{section}", textual_widgets.DataTable)
            table.clear()
            for s in rows:
                leaf = _leaf(s)
                src = s.source_label + (" *" if s.modified else "")
                # Text, never markup: a value or key may carry brackets.
                table.add_row(
                    text.Text(leaf, no_wrap=True, overflow="ellipsis"),
                    text.Text(config_view.display_value(s), no_wrap=True, overflow="ellipsis"),
                    text.Text(src, no_wrap=True, overflow="ellipsis"),
                    key=s.key,
                )
            # Pinned to its row count so only #settings scrolls; height:auto clamps to the
            # viewport in a short window and gives a second scrollbar.
            table.styles.height = max(1, len(rows))
            self.query_one(f"#sec-{section}", textual_widgets.Collapsible).display = bool(rows)
            shown += len(rows)
        flt = "   ·   modified only" if self._modified_only else ""
        selected = self._selected_preset
        under = f"   ·   preset {selected}: saves write [presets.{selected}]" if selected else ""
        self.query_one("#status", textual_widgets.Static).update(
            f"{shown} setting{'' if shown == 1 else 's'}{flt}{under}"
        )
        if focused_section is not None and focused_section not in self._ordered_sections():
            self._focus_first_setting()

    def _current_setting(self) -> config_view.ConfigSetting | None:
        """Return the setting under the focused table's cursor."""
        focused = self.focused
        if (
            isinstance(focused, textual_widgets.DataTable)
            and focused.id
            and focused.id.startswith("tbl-")
        ):
            section = focused.id[4:]
            rows = self._table_rows.get(section, [])
            row = focused.cursor_row
            if 0 <= row < len(rows):
                return rows[row]
        return None

    def _ordered_sections(self) -> list[str]:
        """Return the sections with a visible Collapsible, in display order."""
        return [
            s
            for s in self._sections()
            if self.query_one(f"#sec-{s}", textual_widgets.Collapsible).display
        ]

    def _section_has_rows(self, section: str) -> bool:
        """Return whether the section is expanded with rows to step into."""
        col = self.query_one(f"#sec-{section}", textual_widgets.Collapsible)
        return not col.collapsed and self.query_one(f"#tbl-{section}", _NavTable).row_count > 0

    def _focus_title(self, section: str) -> None:
        """Focus a section's header, scrolling it into view by one row."""
        col = self.query_one(f"#sec-{section}", textual_widgets.Collapsible)
        title = next(iter(col.query("CollapsibleTitle")), None)
        if title is not None:
            title.focus(scroll_visible=False)
            self.scroll_focused_into_view(title)  # passed: .focused updates async

    def _focus_table(self, section: str, *, top: bool) -> None:
        """Focus a section's table at its top or bottom row."""
        table = self.query_one(f"#tbl-{section}", _NavTable)
        table.move_cursor(row=0 if top else table.row_count - 1)
        table.focus(scroll_visible=False)
        self.scroll_focused_into_view(table)

    def scroll_focused_into_view(self, target: Widget | None = None) -> None:
        """Scroll the settings just enough to show one row, a table cursor or a section header.

        Textual's focus auto-scroll brings a whole section into view and jumps at the edges.

        Args:
            target: The row just focused; `focus()` updates `self.focused` asynchronously,
                so reading it here would scroll the old row.
        """
        settings = self.query_one("#settings", containers.VerticalScroll)
        focused = target if target is not None else self.focused
        if focused is None:
            return
        if isinstance(focused, _NavTable):
            screen_y = focused.region.y + focused.cursor_row  # the header is hidden
        elif isinstance(focused.parent, textual_widgets.Collapsible):
            # scroll_to_region leaves the topmost header a line off the top: pin to home.
            first = next((c for c in self.query("#settings Collapsible") if c.display), None)
            if focused.parent is first:
                settings.scroll_home(animate=False)
                return
            screen_y = focused.region.y
        else:
            return
        content_y = screen_y - settings.region.y + settings.scroll_offset.y
        settings.scroll_to_region(geometry.Region(0, content_y, 1, 1), animate=False)

    def nav_from_table(self, section: str, direction: int) -> None:
        """Take an arrow from a table's edge: Down to the next header, Up to this section's."""
        order = self._ordered_sections()
        if section not in order:
            return
        i = order.index(section)
        if direction > 0:
            if i + 1 < len(order):
                self._focus_title(order[i + 1])
        else:
            self._focus_title(section)

    def _nav_from_title(self, section: str, direction: int) -> None:
        """Take an arrow on a header: Down into its rows, Up to the previous section's."""
        order = self._ordered_sections()
        if section not in order:
            return
        i = order.index(section)
        if direction > 0:
            if self._section_has_rows(section):
                self._focus_table(section, top=True)
            elif i + 1 < len(order):
                self._focus_title(order[i + 1])
        elif i - 1 >= 0:
            prev = order[i - 1]
            if self._section_has_rows(prev):
                self._focus_table(prev, top=False)
            else:
                self._focus_title(prev)
        else:  # Up at the topmost header goes back to the filter box
            self.query_one("#search", textual_widgets.Input).focus()

    def on_key(self, event: events.Key) -> None:
        """Step Down out of the filter box; on a header, arrows flow through and Space toggles."""
        focused = self.focused
        if isinstance(focused, textual_widgets.Input) and focused.id == "search":
            if event.key == "down":
                self._focus_first_setting()
                event.stop()
            return
        parent = getattr(focused, "parent", None)
        if not (
            isinstance(parent, textual_widgets.Collapsible)
            and parent.id
            and parent.id.startswith("sec-")
        ):
            return
        if event.key in ("up", "down"):
            self._nav_from_title(parent.id[4:], 1 if event.key == "down" else -1)
            event.stop()
        elif event.key == "space":
            parent.collapsed = not parent.collapsed
            event.stop()

    def action_search(self) -> None:
        """Focus the filter box."""
        self.query_one("#search", textual_widgets.Input).focus()

    def _focus_first_setting(self) -> None:
        """Focus the first visible section's first row, or its header."""
        order = self._ordered_sections()
        if order:
            first = order[0]
            if self._section_has_rows(first):
                self._focus_table(first, top=True)
            else:
                self._focus_title(first)
        else:
            self.query_one("#search", textual_widgets.Input).focus()

    def _cancel_search(self) -> bool:
        """Clear an active filter and drop back to the settings.

        Returns:
            Whether there was a filter to back out of; False lets Esc close the page.
        """
        box = self.query_one("#search", textual_widgets.Input)
        if not box.value and (self.focused is not box or not self._ordered_sections()):
            return False
        box.value = ""
        self._refresh()
        self._focus_first_setting()
        return True

    def action_toggle_modified(self) -> None:
        """Flip the modified-only filter."""
        self._modified_only = not self._modified_only
        self._refresh()

    def action_reload(self) -> None:
        """Re-read the config from disk."""
        if self._reload():
            self.notify("Config reloaded.")

    def action_quit(self) -> None:
        """Quit the app; `quit` is not built into a Screen."""
        self.app.exit()

    def action_close(self) -> None:
        """Back out of an active filter first, then leave the page."""
        if self._cancel_search():
            return
        self.dismiss(None)

    def action_choose_preset(self) -> None:
        """Open the `agent6.preset` setting: the page shows and edits the selected preset."""
        if self._view is not None:
            self._edit(next(s for s in self._view.settings if s.key == "agent6.preset"))

    def action_add_preset(self) -> None:
        """Create an empty preset table and select it; the page then shows it."""
        self.app.push_screen(
            config_forms.AddPresetModal(self.repo_root, self.config_paths), self._form_closed
        )

    def action_remove_preset(self) -> None:
        """Remove the selected preset's table from both layers and reset the selector."""
        name = self._selected_preset
        if not name:
            self.notify("No preset is selected (preset = none).", severity="warning")
            return
        had_table = write.preset_layer(self.repo_root, name) is not None

        def remove(confirmed: bool | None) -> None:
            if not confirmed:
                return
            try:
                result = write.remove_preset(self.repo_root, name)
            except errors.OperatorError as exc:
                self.notify(str(exc), severity="error", timeout=8.0)
                return
            if result.error:
                self.notify(result.error, severity="error", timeout=8.0)
                return
            if not result.removed:
                self.notify(f"[presets.{name}] is not in the global or repo config.")
            elif had_table:
                self.notify(f"Removed [presets.{name}]; preset is none.")
            else:
                self.notify(f"preset is none; {name} is a built-in preset and has no table.")
            self._reload()

        self.app.push_screen(
            modals.ConfirmModal(
                "Remove preset?",
                f"Remove [presets.{name}] and every value under it from the global and repo"
                " config, and reset preset to none.",
                confirm_label="Remove",
                danger=True,
            ),
            remove,
        )

    def _unset_in_preset(self, setting: config_view.ConfigSetting) -> None:
        """Remove the leaf from the selected preset's table, in the repo layer then the global."""
        key = write.preset_key(self._selected_preset, setting.key)
        for to_repo in (True, False):
            try:
                result = write.unset_config_value(self.repo_root, key, to_repo=to_repo)
            except errors.OperatorError as exc:
                self.notify(str(exc), severity="error", timeout=8.0)
                return
            if result.error:
                self.notify(result.error, severity="error", timeout=8.0)
                return
            if result.removed:
                self.notify(f"Unset {key} in the {'repo' if to_repo else 'global'} config.")
                self._reload()
                return
        self.notify(f"{key} is not set in the global or repo config.")

    def action_add_provider(self) -> None:
        """Open the provider form."""
        self._add_entry("providers")

    def action_add_mcp_server(self) -> None:
        """Open the MCP server form."""
        self._add_entry("mcp.servers")

    def action_add_skill(self) -> None:
        """Open the skill state form."""
        self._add_entry("skills.state")

    def _add_for(self, setting: config_view.ConfigSetting) -> None:
        """Open the add form of the table the setting belongs to."""
        if setting.key == "review.reviewers":
            self.action_add_reviewer()
        elif (entry := write_entries.entry_of(setting.key)) is not None:
            self._add_entry(entry[0].path)

    def _add_entry(self, path: str) -> None:
        """Open the entry form and reload after it."""
        table = next(t for t in write_entries.ENTRY_TABLES if t.path == path)
        self.app.push_screen(
            config_forms.EntryModal(
                self.repo_root, table, self.config_paths, preset=self._selected_preset
            ),
            self._form_closed,
        )

    def _form_closed(self, _: object) -> None:
        """Refresh the roster or entries after a form closes."""
        self._reload()

    def action_add_reviewer(self) -> None:
        """Open the reviewer form and reload after it."""
        self.app.push_screen(
            config_forms.ReviewerModal(
                self.repo_root, self.config_paths, preset=self._selected_preset
            ),
            self._form_closed,
        )

    def _remove_reviewer(self, setting: config_view.ConfigSetting) -> None:
        """Open a positional chooser over the roster row."""
        if self._eff is None:
            return
        roster = self._eff.config.review.reviewers
        if not roster:
            self.notify("The reviewer roster is empty.")
            return
        selected = self._selected_preset
        if selected:
            to_repo = bool(write.preset_layer(self.repo_root, selected))
        elif setting.source in ("global", "repo"):
            to_repo = setting.source == "repo"
        else:
            self.notify(
                f"The roster comes from the {setting.source} layer;"
                " Remove reviewer edits only the global and repo config.",
                severity="warning",
            )
            return
        self.app.push_screen(
            config_forms.RemoveReviewerModal(
                self.repo_root,
                tuple(reviewer.focus for reviewer in roster),
                to_repo=to_repo,
                config_paths=self.config_paths,
                preset=selected,
            ),
            self._form_closed,
        )

    def action_remove_entry(self) -> None:
        """Confirm removal of the selected entry from its highest config layer.

        On the reviewer roster the entry is a reviewer, chosen by position.
        """
        setting = self._current_setting()
        if setting is not None and setting.key == "review.reviewers":
            self._remove_reviewer(setting)
            return
        entry = write_entries.entry_of(setting.key) if setting is not None else None
        if entry is None:
            self.notify(
                "Select a row of a provider, MCP server, skill or the reviewer roster first.",
                severity="warning",
            )
            return
        table, name = entry
        selected = self._selected_preset
        key = write.preset_key(selected, io.render_key((*io.split_key(table.path), name)))
        if selected:
            source = "repo" if write.preset_layer(self.repo_root, selected) else "global"
        else:
            source = self._entry_source(key)
        if source not in ("global", "repo"):
            self.notify(
                f"{key} comes from the {source} layer;"
                " Remove entry edits only the global and repo config.",
                severity="warning",
            )
            return

        def remove(confirmed: bool | None) -> None:
            if not confirmed:
                return
            try:
                result = write_entries.remove_entry(
                    self.repo_root, table, name, to_repo=source == "repo", preset=selected
                )
            except errors.OperatorError as exc:
                self.notify(str(exc), severity="error", timeout=8.0)
                return
            if result.error:
                self.notify(result.error, severity="error", timeout=8.0)
                return
            message = (
                f"Removed {key} from {source} config."
                if result.removed
                else f"{key} is not set in {source} config."
            )
            self.notify(
                notices.write_message(
                    self.repo_root,
                    [key],
                    message,
                    to_repo=source == "repo",
                    config_paths=self.config_paths,
                )
            )
            self._reload()

        self.app.push_screen(
            modals.ConfirmModal(
                f"Remove {table.label} '{name}'?",
                f"Remove {key} and all its values from {source} config.\n"
                "Values from lower layers may become visible.",
                confirm_label="Remove",
                danger=True,
            ),
            remove,
        )

    def on_data_table_row_selected(self, _event: textual_widgets.DataTable.RowSelected) -> None:
        """Edit the row on Enter or a double click."""
        self.action_edit()

    def action_edit(self) -> None:
        """Open the editor on the selected setting and write its result."""
        setting = self._current_setting()
        if setting is None:
            self.notify(
                "Select a setting first (click a row or Tab into a table).", severity="warning"
            )
            return
        self._edit(setting)

    def _edit(self, setting: config_view.ConfigSetting) -> None:
        """Open the editor on a setting; its result is written under the selected preset."""
        if setting.model_role and self._eff is not None:
            self.app.push_screen(
                config_model.ModelModal(
                    self.repo_root,
                    self._eff,
                    setting.model_role,
                    setting.source,
                    self.config_paths,
                    preset=self._selected_preset,
                ),
                self._form_closed,
            )
            return

        def _done(result: tuple[str, str, bool] | None) -> None:
            if result is None:
                return
            action, raw, to_repo = result
            if action == "unset":
                self._unset(setting)
                return
            if action == "open" and self._view is not None:
                self._edit(next(s for s in self._view.settings if s.key == raw))
                return
            if action == "add_entry":
                self._add_for(setting)
                return
            if action == "remove_entry":
                self.action_remove_entry()
                return
            key = write.preset_key(self._selected_preset, setting.key)
            try:
                err = write.set_config_value(self.repo_root, key, raw, to_repo=to_repo)
            except errors.OperatorError as exc:
                err = str(exc)
            if err:
                self.notify(err, severity="error", timeout=8.0)
            else:
                self.notify(
                    notices.write_message(
                        self.repo_root,
                        [key],
                        f"Set {key}",
                        to_repo=to_repo,
                        config_paths=self.config_paths,
                    )
                )
                self._reload()

        self.app.push_screen(
            config_forms.EditModal(setting, entry_label=_entry_label(setting.key)), _done
        )

    def action_reset(self) -> None:
        """Unset the selected setting, after a confirm."""
        setting = self._current_setting()
        if setting is None:
            self.notify("Select a setting first.", severity="warning")
            return
        self._unset(setting)

    def _unset(self, setting: config_view.ConfigSetting) -> None:
        """Confirm, then remove the setting from the layer that set it, and say so.

        A leaf from a preset or a `--config` file is modified but outside the two
        files an unset writes.

        Args:
            setting: The selected setting.
        """
        if not setting.modified:
            self.notify(f"{setting.key} is already at its default.")
            return
        preset = self._selected_preset
        if not preset and setting.source_key != setting.key:
            self.notify(f"{setting.key} is not set; its value comes from {setting.source_label}.")
            return
        if not preset and setting.source not in ("global", "repo"):
            self.notify(
                f"{setting.key} comes from the {setting.source} layer;"
                " unset edits only the global and repo config.",
                severity="warning",
            )
            return
        key = write.preset_key(preset, setting.key)
        where = "the repo or global config" if preset else f"the {setting.source} config"

        def confirmed(yes: bool | None) -> None:
            if not yes:
                return
            if preset:
                self._unset_in_preset(setting)
            else:
                self._write_unset(setting)

        self.app.push_screen(
            modals.ConfirmModal(
                f"Unset {key}?",
                f"Remove {key} from {where}. A lower layer or the default then applies."
                " agent6 keeps no copy of the value.",
                confirm_label="Unset",
            ),
            confirmed,
        )

    def _write_unset(self, setting: config_view.ConfigSetting) -> None:
        """Remove the setting from the global or repo config that set it, and say so."""
        try:
            result = write.unset_config_value(
                self.repo_root, setting.key, to_repo=setting.source == "repo"
            )
            err, removed = result.error, result.removed
        except errors.OperatorError as exc:
            err, removed = str(exc), False
        if err:
            self.notify(err, severity="error", timeout=8.0)
        elif not removed:
            self.notify(f"{setting.key} is not set in the {setting.source} config.")
        else:
            self.notify(
                notices.write_message(
                    self.repo_root,
                    [setting.key],
                    f"Unset {setting.key} from {setting.source} config",
                    to_repo=setting.source == "repo",
                    config_paths=self.config_paths,
                )
            )
            self._reload()

    @textual.on(textual_widgets.Input.Changed, "#search")
    def _on_search(self) -> None:
        """Refilter as the box changes."""
        self._refresh()

    @textual.on(textual_widgets.Input.Submitted, "#search")
    def _on_search_submit(self) -> None:
        """Step into the settings on Enter, keeping the filter."""
        self._focus_first_setting()
