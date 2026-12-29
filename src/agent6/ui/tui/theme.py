# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""TUI theming: the built-in themes, the live-previewing picker and the saved choice.

One quiet accent for focus and a calm, low-contrast resting state. Every widget's
CSS uses textual's theme variables, so switching the theme re-skins everything;
this module only chooses the palettes and remembers the choice in `ui.toml`,
never the agent config.
"""

from __future__ import annotations

import json
import math
from typing import Any, ClassVar, cast, override

try:
    import textual
    from rich import text
    from rich.color import Color
    from rich.segment import Segment, Segments
    from rich.style import Style
    from rich.terminal_theme import TerminalTheme
    from textual import app as textual_app
    from textual import binding, containers, events, screen
    from textual import widgets as textual_widgets
    from textual.notifications import SeverityLevel
    from textual.scrollbar import ScrollBar, ScrollBarRender
    from textual.theme import Theme
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "The TUI theme support needs textual, a required dependency; reinstall agent6."
    ) from e

from agent6.ui.tui import clipboard, forms, settings
from agent6.viewmodel import format

# The branded pair: a deep, low-saturation dark and a soft light.
AGENT6_DARK = Theme(
    name="agent6-dark",
    primary="#7AA2F7",  # selection, cursor, resting card borders
    secondary="#9ECE6A",  # a textual palette slot no agent6 widget styles directly
    accent="#06F5F3",  # focus borders, action text, key hints
    foreground="#C0CAF5",
    # Near-black teal, screen < card < panel, so panels read as raised surfaces.
    background="#0f1414",
    surface="#161c1c",
    panel="#1e2626",
    success="#9ECE6A",
    warning="#E0AF68",
    error="#F7768E",
    dark=True,
    variables={
        "footer-key-foreground": "#FFA62B",  # warm amber keys, neutral labels
        "footer-foreground": "#E0E0E0",
        "footer-description-foreground": "#E0E0E0",
        # Tracks default to near-black; matching the surface leaves only the thumb showing.
        "scrollbar-background": "#161c1c",
        "scrollbar-background-hover": "#161c1c",
        "scrollbar-background-active": "#161c1c",
        "scrollbar-corner-color": "#161c1c",
    },
)

AGENT6_LIGHT = Theme(
    name="agent6-light",
    primary="#2E5BA8",
    secondary="#1E6FA8",
    accent="#456F2B",
    foreground="#2A2E3F",
    background="#F4F5F8",
    surface="#EAECF2",
    panel="#DEE1EA",
    success="#456F2B",
    warning="#835E00",
    error="#C0392B",
    dark=False,
    variables={
        "footer-key-foreground": "#B13B0B",  # on the panel, the footer's ground
        "scrollbar-background": "#EAECF2",  # the surface, as in agent6-dark
        "scrollbar-background-hover": "#EAECF2",
        "scrollbar-background-active": "#EAECF2",
        "scrollbar-corner-color": "#EAECF2",
    },
)

# Two light storybook palettes (alice, snow) and two dark (rose, grimm).
ALICE = Theme(
    name="alice",
    primary="#D3A129",
    secondary="#3B78D0",
    accent="#6F87A8",
    foreground="#25272C",
    background="#FFFDF7",
    surface="#FFF7E6",
    panel="#F4EBCF",
    success="#2E7D57",
    warning="#B77900",
    error="#B83F48",
    dark=False,
    variables={
        "border": "#B77900",
        "border-blurred": "#D8CBA7",
        "footer-key-foreground": "#3B78D0",
        "input-selection-background": "#3B78D0 25%",
        "block-cursor-background": "#D3A129",
        "block-cursor-foreground": "#25272C",
    },
)

SNOW = Theme(
    name="snow",
    primary="#4D91B2",
    secondary="#315D8C",
    accent="#7CC6D8",
    foreground="#152733",
    background="#F6FBFD",
    surface="#EAF4F8",
    panel="#D9EAF1",
    success="#3B8C73",
    warning="#A96E21",
    error="#B8444A",
    dark=False,
    variables={
        "border": "#315D8C",
        "border-blurred": "#B4CCD8",
        "footer-key-foreground": "#315D8C",
        "input-selection-background": "#7CC6D8 35%",
        "block-cursor-background": "#315D8C",
        "block-cursor-foreground": "#F6FBFD",
    },
)

ROSE = Theme(
    name="rose",
    primary="#D4494F",
    secondary="#58AE9E",
    accent="#4E86C4",
    foreground="#E8ECEF",
    background="#171A1E",
    surface="#20252A",
    panel="#2A3036",
    success="#58AE9E",
    warning="#D1A33B",
    error="#E2555A",
    dark=True,
    variables={
        "border": "#D4494F",
        "border-blurred": "#465057",
        "footer-key-foreground": "#D1A33B",
        "input-selection-background": "#4E86C4 35%",
        "block-cursor-background": "#58AE9E",
        "block-cursor-foreground": "#171A1E",
    },
)

GRIMM = Theme(
    name="grimm",
    primary="#C34D55",
    secondary="#D2A33F",
    accent="#8E5A78",
    foreground="#F2E9E4",
    background="#160F13",
    surface="#24161C",
    panel="#311C24",
    success="#4C936B",
    warning="#D2A33F",
    error="#E45A62",
    dark=True,
    variables={
        "border": "#C34D55",
        "border-blurred": "#59343F",
        "footer-key-foreground": "#D2A33F",
        "input-selection-background": "#C34D55 35%",
        "block-cursor-background": "#D2A33F",
        "block-cursor-foreground": "#160F13",
    },
)

# The light ANSI theme: each colour at 4.5:1 or more on agent6's light backgrounds and surfaces.
ANSI_THEME_LIGHT = TerminalTheme(
    (247, 247, 247),
    (0, 0, 0),
    [
        (0, 0, 0),  # black
        (170, 55, 49),  # red
        (48, 120, 10),  # green
        (140, 98, 5),  # yellow
        (50, 92, 192),  # blue
        (122, 62, 157),  # magenta
        (4, 116, 131),  # cyan
        (105, 105, 105),  # white
    ],
    [
        (105, 105, 105),  # bright black
        (202, 40, 49),  # bright red
        (54, 120, 1),  # bright green
        (145, 95, 3),  # bright yellow
        (4, 108, 181),  # bright blue
        (186, 13, 187),  # bright magenta
        (8, 115, 138),  # bright cyan
        (105, 105, 105),  # bright white
    ],
)

# Dark ANSI black is a background; text colours clear 4.5:1 on the background and surface.
ANSI_THEME_DARK = TerminalTheme(
    (12, 12, 12),
    (217, 217, 217),
    [
        (26, 26, 26),  # black
        (255, 55, 133),  # red
        (152, 224, 36),  # green
        (253, 151, 31),  # yellow
        (157, 101, 255),  # blue
        (180, 142, 173),  # magenta: the web's mauve, so a commit never reads as red
        (88, 209, 235),  # cyan
        (196, 197, 181),  # white
    ],
    [
        (135, 131, 113),  # bright black, minimum equal-channel lift for 4.5:1 on the surface
        (255, 55, 133),  # bright red
        (152, 224, 36),  # bright green
        (224, 213, 97),  # bright yellow
        (157, 101, 255),  # bright blue
        (180, 142, 173),  # bright magenta
        (88, 209, 235),  # bright cyan
        (246, 246, 239),  # bright white
    ],
)

# The recording terminal's colours are independent of the TUI's ANSI text colours.
VHS_THEME_DARK = {
    "name": "agent6-dark",
    "background": "#0f1414",
    "foreground": "#c0caf5",
    "cursor": "#06F5F3",
    "selection": "#1e2626",
    "black": "#161c1c",
    "red": "#f7768e",
    "green": "#9ece6a",
    "yellow": "#e0af68",
    "blue": "#7aa2f7",
    "magenta": "#bb9af7",
    "cyan": "#06f5f3",
    "white": "#c0caf5",
    "brightBlack": "#6e6e78",
    "brightRed": "#ff8fa3",
    "brightGreen": "#b4e07f",
    "brightYellow": "#ffa62b",
    "brightBlue": "#9cbcff",
    "brightMagenta": "#d3b4ff",
    "brightCyan": "#66fffd",
    "brightWhite": "#f2f4ff",
}


def render_vhs_theme() -> str:
    """Render the recording terminal palette as a VHS Set Theme JSON object.

    Returns:
        The theme JSON, without the Set Theme prefix.
    """
    return json.dumps(VHS_THEME_DARK)


# The command palette restyled as a dialog; added to an App's CSS, since the palette is pushed
# on the App. Targets textual-internal ids.
PALETTE_CSS = """
CommandPalette > Vertical { background: $surface; border: round $accent; }
CommandPalette #--input { border: none; background: $panel; }
CommandPalette #--input.--list-visible { border: none; }
"""

# The upstream render_bar defaults, as module singletons.
_SCROLLBAR_BACK = Color.parse("#555555")
_SCROLLBAR_BAR = Color.parse("bright_magenta")


class ThinScrollBarRender(ScrollBarRender):
    """Horizontal scrollbar thumbs at half cell height; vertical bars keep the default.

    A terminal cell is about twice as tall as it is wide, so a full-cell horizontal
    thumb reads twice as heavy as a vertical one. The thumb is a lower half-block
    band with quadrant end caps for half-cell granularity.
    """

    @classmethod
    @override
    def render_bar(
        cls,
        size: int = 25,
        virtual_size: float = 50,
        window_size: float = 20,
        position: float = 0,
        thickness: int = 1,
        vertical: bool = True,
        back_color: Color = _SCROLLBAR_BACK,
        bar_color: Color = _SCROLLBAR_BAR,
    ) -> Segments:
        """Render the bar; the upstream signature.

        Args:
            size: The bar's length in cells.
            virtual_size: The content's length along the bar.
            window_size: The visible part's length along the bar.
            position: The scroll offset.
            thickness: How many cells thick the bar is.
            vertical: A vertical bar keeps the default rendering.
            back_color: The bar's background color.
            bar_color: The thumb's color.

        Returns:
            The bar's segments.
        """
        if vertical or not (window_size and size and virtual_size and size != virtual_size):
            return super().render_bar(
                size=size,
                virtual_size=virtual_size,
                window_size=window_size,
                position=position,
                thickness=thickness,
                vertical=vertical,
                back_color=back_color,
                bar_color=bar_color,
            )
        bar_ratio = virtual_size / size
        thumb_size = max(1.0, window_size / bar_ratio)
        position_ratio = position / (virtual_size - window_size)
        start = int((size - thumb_size) * position_ratio * 2)  # half-cell units
        end = start + max(2, math.ceil(thumb_size * 2))  # the thumb spans >= one cell
        before = {"@mouse.down": "scroll_up"}
        after = {"@mouse.down": "scroll_down"}
        grab = {"@mouse.down": "grab"}
        segments: list[Segment] = []
        for cell in range(size):
            left, right = 2 * cell, 2 * cell + 1
            left_in = start <= left < end
            right_in = start <= right < end
            if left_in or right_in:
                glyph = "▄" if (left_in and right_in) else ("▗" if right_in else "▖")
                segments.append(
                    Segment(glyph, Style(color=bar_color, bgcolor=back_color, meta=grab))
                )
            else:
                meta = before if right < start else after
                segments.append(Segment(" ", Style(bgcolor=back_color, meta=meta)))
        return Segments([*segments, Segment.line()] * thickness, new_lines=False)


# The Rich style per status level; the CLI's SGR map and the web's pill classes are its siblings.
STATUS_LEVEL_STYLE: dict[format.StatusLevel, str] = {
    "ok": "",
    "info": "",
    "active": "bold cyan",
    "warn": "yellow",
    "error": "bold red",
    "neutral": "",
}


def status_style(status: str) -> str:
    """Return the Rich style a status word renders in, on every TUI surface."""
    return STATUS_LEVEL_STYLE[format.status_level(status)]


class PlainNotify:
    """The App mixin whose notifications carry text, never markup.

    Every toast relays a message assembled elsewhere, and textual's markup parse
    would eat a bracketed part such as `[git].dirty_tree`.
    """

    def notify(
        self,
        message: str,
        *,
        title: str = "",
        severity: SeverityLevel = "information",
        timeout: float | None = None,
        markup: bool = False,
    ) -> None:
        """Show a toast, with markup off by default."""
        textual_app.App.notify(
            cast(textual_app.App[Any], self),
            message,
            title=title,
            severity=severity,
            timeout=timeout,
            markup=markup,
        )


def withdraw(app: textual_app.App[Any], *texts: str) -> None:
    """Take back the toasts whose message or title is one of the texts."""
    for notice in list(app._notifications):  # pyrefly: ignore[protected-access]
        if notice.message in texts or notice.title in texts:
            app._unnotify(notice)  # pyrefly: ignore[protected-access]


class MuxPointerShapes:
    """The App mixin that wraps the pointer-shape escape for a multiplexer's passthrough.

    textual writes the kitty OSC 22 bare, which tmux and screen swallow, so the
    I-beam over text never reaches the outer terminal.
    """

    def _set_pointer_shape(self, shape: str) -> None:
        """Emit the pointer-shape escape through the driver, wrapped."""
        driver = getattr(self, "_driver", None)
        if driver is not None:
            driver.write(clipboard.mux_passthrough(f"\x1b]22;{shape}\x07"))


def setup_theme(app: textual_app.App[Any]) -> None:
    """Register the built-in themes, apply the saved one, and persist every change.

    Called from `App.on_mount`. The `theme_changed_signal` subscription remembers a
    change from any path, the picker or the command palette. Sets the app's ANSI
    themes to `ANSI_THEME_DARK` and `ANSI_THEME_LIGHT`. Also installs the half-height
    horizontal scrollbar renderer, a class-level hook over every bar.

    Args:
        app: The app to theme.
    """
    ScrollBar.renderer = ThinScrollBarRender
    app.ansi_theme_dark = ANSI_THEME_DARK
    app.ansi_theme_light = ANSI_THEME_LIGHT
    for theme in (AGENT6_DARK, AGENT6_LIGHT, ALICE, SNOW, ROSE, GRIMM):
        if theme.name not in app.available_themes:
            app.register_theme(theme)
    wanted = settings.get_theme()
    app.theme = wanted if wanted in app.available_themes else settings.DEFAULT_THEME
    app.theme_changed_signal.subscribe(app, lambda theme: settings.save_theme(theme.name))


def open_theme_picker(app: textual_app.App[Any]) -> None:
    """Push the theme picker."""
    app.push_screen(ThemePicker(app.theme))


class ThemePicker(screen.ModalScreen[None]):
    """A live-previewing theme chooser; Enter keeps the theme and Esc restores it.

    `setup_theme`'s signal hook persists the choice, so nothing here writes to disk.
    """

    BINDINGS: ClassVar = [
        binding.Binding("escape", "cancel", "Cancel"),
        binding.Binding("enter", "confirm", "Use theme"),
    ]
    CSS = (
        forms.FORM_CSS
        + """
    ThemePicker { align: center middle; }
    #theme-box {
        width: 44; height: auto; max-height: 90%;
        border: round $accent; padding: 1 2; background: $surface;
    }
    #theme-title { text-style: bold; }
    /* The list scrolls (all themes) while the title + hint stay put. */
    #theme-scroll { height: auto; max-height: 16; scrollbar-size-vertical: 1; }
    #theme-hint { color: $text-muted; padding-top: 1; }
    """
    )

    def __init__(self, opening_theme: str) -> None:
        """Remember the theme to restore on cancel."""
        super().__init__()
        self._opening_theme = opening_theme

    def on_mount(self) -> None:
        """Focus the list without scrolling it, so it opens at the top."""
        self.query_one(forms.ChoiceField).focus(scroll_visible=False)

    @override
    def compose(self) -> textual_app.ComposeResult:
        """Lay out the picker over every registered theme, sorted.

        Yields:
            The title, the choice list and the hint.
        """
        current = self._opening_theme
        names = sorted(self.app.available_themes)
        if current not in names:
            names.insert(0, current)
        with containers.Vertical(id="theme-box"):
            yield textual_widgets.Static("Theme", id="theme-title")
            with containers.VerticalScroll(
                id="theme-scroll"
            ):  # no button: it would add a focus stop
                yield forms.ChoiceField(tuple(names), current, id="theme-list")
            # Two lines: the 44-wide box would wrap one mid-phrase.
            yield textual_widgets.Static(
                text.Text("↑↓ highlight · Space select\nEsc or click outside cancels", style="dim"),
                id="theme-hint",
            )

    @textual.on(forms.ChoiceField.Changed)
    def _preview(self, event: forms.ChoiceField.Changed) -> None:
        self.app.theme = event.field.value

    def action_confirm(self) -> None:
        """Close, keeping the previewed theme."""
        self.dismiss(None)

    def action_cancel(self) -> None:
        """Restore the theme in force when the picker opened."""
        self.app.theme = self._opening_theme
        self.dismiss(None)

    def on_click(self, event: events.Click) -> None:
        """Close on a click outside the box."""
        if event.widget is self:
            self.action_cancel()
