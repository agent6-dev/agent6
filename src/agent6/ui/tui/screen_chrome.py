# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What every screen with a menu bar shares.

The palette source over its menus, the footer of key hints, and the actions each
menu bar offers: open a menu by mnemonic, the help page, the theme and copy-method pickers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, ClassVar, cast, override

from textual import app, command, content, widget, widgets
from textual import screen as textual_screen

from agent6.ui.tui import copy_method, menubar, theme

PaletteCommand = tuple[menubar.MenuItem, Callable[[], Any], str]  # (item, runnable, help)


def menu_palette_commands(
    screen: textual_screen.Screen[Any], menus: tuple[menubar.Menu, ...]
) -> Iterator[PaletteCommand]:
    """Yield the Ctrl+P palette commands for a screen's menus.

    The same registry as the menu bar and the key bindings, so the surfaces never
    drift: an action the screen's `check_action` disables or hides is left out, as
    the bar dims it. The handler is the screen's, else the app's; the palette
    opener and Quit are textual's own.

    Args:
        screen: The screen whose actions the handlers resolve on.
        menus: The screen's menus.

    Yields:
        An item, runnable and help text per offered menu action.
    """
    for menu in menus:
        for item in menu.items:
            if item.action in ("command_palette", "quit"):
                continue
            if not screen.check_action(item.action, ()):
                continue
            handler = getattr(screen, f"action_{item.action}", None) or getattr(
                screen.app, f"action_{item.action}", None
            )
            if handler is not None:
                yield (item, handler, menu.title)


class MenuCommands(command.Provider):
    """The one Ctrl+P palette provider; hits are the screen's `palette_commands()`."""

    def _commands(self) -> Iterator[PaletteCommand]:
        source = getattr(self.screen, "palette_commands", None)
        if not callable(source):
            return iter(())
        return iter(cast(Iterator[PaletteCommand], source()))

    def _display(self, item: menubar.MenuItem, label: content.Content) -> content.Content:
        if item.danger:
            colours = self.screen.app.get_css_variables()
            return label.stylize(f"underline {colours['error']} on {colours['surface']}")
        return label

    @override
    async def discover(self) -> command.Hits:
        """Yield every command for the empty query."""
        for item, runnable, help_text in self._commands():
            label = self._display(item, content.Content(item.label))
            yield command.DiscoveryHit(label, runnable, help=help_text)

    async def search(self, query: str) -> command.Hits:
        """Yield the commands whose label matches the query, scored."""
        matcher = self.matcher(query)
        for item, runnable, help_text in self._commands():
            score = matcher.match(item.label)
            if score > 0:
                label = self._display(item, matcher.highlight(item.label))
                yield command.Hit(score, label, runnable, help=help_text)


class ActionTable[CellType](widgets.DataTable[CellType]):
    """A row table whose Enter runs the screen's Enter binding, which the footer names.

    The table's own Enter (`select_cursor`, unshown) masked the screen's hint in the footer.
    """

    @override
    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Refuse `select_cursor`, so Enter reaches the screen; a click still selects a row.

        Args:
            action: The action's name.
            parameters: Its parameters.

        Returns:
            False for `select_cursor`, else what the table answers.
        """
        if action == "select_cursor":
            return False
        return super().check_action(action, parameters)


class Footer(widgets.Footer):
    """The key hints, each one whole.

    The hints keep the footer's order; when the row runs out, the rightmost give way first.
    """

    DEFAULT_CSS = """
    Footer .danger .footer-key--description { color: $error; background: $surface; }
    """

    @override
    def compose(self) -> app.ComposeResult:
        """Mark the hints for dangerous menu actions without changing their keys.

        Yields:
            The footer hints in binding order.
        """
        menus = self.screen.menus() if isinstance(self.screen, ScreenChrome) else ()
        danger = {item.action for menu in menus for item in menu.items if item.danger}
        for hint in super().compose():
            if getattr(hint, "action", None) in danger:
                hint.add_class("danger")
            yield hint

    @override
    async def recompose(self) -> None:
        """Recompose the hints for new bindings, then fit them."""
        await super().recompose()
        self._fit()

    def on_resize(self) -> None:
        """Fit the hints to the new width."""
        self._fit()

    def _fit(self) -> None:
        """Show each hint that fits whole beside the docked ones, up to the first that does not."""
        viewport = self.app.size

        def width(hint: widget.Widget) -> int:
            return hint.get_content_width(self.size, viewport) + hint.styles.gutter.width

        docked = [h for h in self.children if h.styles.is_docked]
        room = self.size.width - sum(width(h) + h.styles.margin.width for h in docked)
        end, margin, fits = 0, 0, True
        for hint in self.children:
            if hint.styles.is_docked:
                continue
            end += max(margin, hint.styles.margin.left) + width(hint)
            fits = fits and end <= room
            hint.display = fits
            margin = hint.styles.margin.right


class ScreenChrome:
    """The mixin for a screen that composes a `MenuBar`; listed before `Screen` in the bases.

    The screen declares `MENUS` or overrides `menus()` for per-instance menus;
    `HELP_TITLE` and `HELP_HINTS` feed its help page.
    """

    MENUS: ClassVar[tuple[menubar.Menu, ...]] = ()
    HELP_TITLE: ClassVar[str] = "agent6 — keys & actions"
    HELP_HINTS: ClassVar[tuple[str, ...]] = ()

    def menus(self) -> tuple[menubar.Menu, ...]:
        """Return the screen's menus."""
        return self.MENUS

    def palette_commands(self) -> Iterator[PaletteCommand]:
        """Return the palette commands over the screen's menus."""
        return menu_palette_commands(cast(textual_screen.Screen[Any], self), self.menus())

    def close_open_list(self) -> bool:
        """Close the open menu or dropdown list, if any.

        A screen's Esc binding fires before the list's own, so Back calls this
        first and leaves only when nothing closed.

        Returns:
            Whether one was open.
        """
        screen = cast(textual_screen.Screen[Any], self)
        bar = screen.query_one(menubar.MenuBar)
        if bar.opened:
            bar.close_menu()
            return True
        for select in screen.query(widgets.Select):
            if select.expanded:
                select.expanded = False
                select.focus()
                return True
        return False

    def action_menu(self, mnemonic: str) -> None:
        """Open the menu with the mnemonic."""
        cast(textual_screen.Screen[Any], self).query_one(menubar.MenuBar).open(mnemonic)

    def action_help(self, commands: list[tuple[str, str]] | None = None) -> None:
        """Push the help page with command rows when opened from a composer."""
        screen = cast(textual_screen.Screen[Any], self)
        screen.app.push_screen(
            menubar.HelpScreen(
                self.menus(),
                screen,
                title=self.HELP_TITLE,
                hints=self.HELP_HINTS,
                commands=commands,
            )
        )

    def action_choose_theme(self) -> None:
        """Push the theme picker."""
        theme.open_theme_picker(cast(textual_screen.Screen[Any], self).app)

    def action_choose_copy_method(self) -> None:
        """Push the copy-method picker."""
        copy_method.open_copy_method_picker(cast(textual_screen.Screen[Any], self).app)
