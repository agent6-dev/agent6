# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The conversation view before there is a conversation.

The hub's `n` opens it, and so does a plan's `Run this plan…`: a run's chrome with
the transcript pane empty and the picker rows above the composer (mode, checkout,
preset and model; the plan to run from and a spend cap). Enter starts the session
detached and hands it to the live view; a refusal renders where the transcript
will be, and the typed text stays in the composer to fix and resend.
"""

from __future__ import annotations

import contextlib
import pathlib
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, ClassVar, cast, override

import textual
from rich import text as rich_text
from textual import app as textual_app
from textual import containers, screen, widgets
from textual.css import query

from agent6 import directive, kinds
from agent6.models import choices
from agent6.ui import parallel_preview, path_completion, spawn
from agent6.ui.tui import composer, forms, menubar, screen_chrome
from agent6.viewmodel import listing
from agent6.viewmodel.session import status as session_status

if TYPE_CHECKING:
    from agent6.ui.tui import app as tui_app

_INTRO = (
    "Describe the task (or the question, for ask).\n"
    "Tab reaches the pickers below: mode, checkout, preset and model, then the plan to run"
    " from and a spend cap in USD.\n"
    "A run from a plan needs no task."
)
_WORKTREE = "worktree"


def model_suggestions(models: list[str], text: str, *, limit: int = 8) -> rich_text.Text | None:
    """Return the suggestion line for a `/parallel` spec fragment under the caret.

    Args:
        models: The routes the config can run.
        text: The composer's text.
        limit: How many matches to show.

    Returns:
        The matching routes, prefix matches first; None when the caret is not in a
        spec or there is nothing to offer.
    """
    frag = directive.spec_fragment(text)
    if frag is None or not models:
        return None
    q = frag.lower()
    starts = [m for m in models if m.lower().startswith(q)]
    rest = [m for m in models if q in m.lower() and not m.lower().startswith(q)]
    shown = (starts + rest)[:limit]
    if not shown:
        return rich_text.Text("no matching model ids", style="dim")
    total = len(starts) + len(rest)
    more = f"  (+{total - len(shown)} more, keep typing)" if total > len(shown) else ""
    return rich_text.Text.assemble(("models: ", "dim"), "  ".join(shown), (more, "dim"))


def plan_choices(summaries: Iterable[listing.SessionSummary]) -> list[tuple[str, str]]:
    """Return the plans a run can start from, newest first, as (label, session id) rows.

    Args:
        summaries: The listed sessions.

    Returns:
        Every plan that is not live, labelled by its id and its task's first line.
    """
    plans = sorted(
        (
            s
            for s in summaries
            if s.mode == "plan" and s.status not in session_status.LIVE_STATUS_WORDS
        ),
        key=lambda s: s.last_activity,
        reverse=True,
    )
    return [
        (f"{s.session_id} · {s.task_label.line().splitlines()[0][:40]}", s.session_id)
        for s in plans
    ]


class NewWorkScreen(screen_chrome.ScreenChrome, screen.Screen[None]):
    """Type a task, pick a mode, a preset and a model; Enter starts it.

    The hub follows the located session in place. The
    preset and model pickers open on the config's own choice, which adds no flag;
    any other pick rides as `--preset` or `--model`.
    """

    CSS = """
    NewWorkScreen { background: $surface; }
    #draft-main { height: 1fr; }
    #draft-scroll { height: 1fr; }
    #draft-notice { height: auto; padding: 0 1; pointer: text; }
    #draft-options, #draft-advanced { padding: 0 1; }
    #draft-options Picker { margin-right: 1; }
    #draft-model { margin-right: 0; }
    #draft-checkout, #draft-preset { max-width: 17%; }
    #draft-seed { max-width: 25%; }
    #draft-advanced .picker-input { height: 1; width: 1fr; border: none; padding: 0 1; }
    """

    # The composer has the focus: Esc and Ctrl+Q fire before it.
    MENUS: ClassVar = (
        menubar.Menu(
            "File",
            (
                menubar.MenuItem("Back", "close", priority=True),
                menubar.MenuItem("Quit", "quit_hub", priority=True),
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
    BINDINGS: ClassVar = menubar.menu_bindings("new work", MENUS, footer=(("close", "Back"),))
    COMMANDS: ClassVar = screen.Screen.COMMANDS | {screen_chrome.MenuCommands}
    HELP_TITLE: ClassVar = "agent6: new session"
    HELP_HINTS: ClassVar = (
        "Enter starts the task; Ctrl-J or Shift+Enter inserts a newline",
        "Tab moves between the text, the mode, the checkout, the preset and the model, then"
        " the plan to run from and the spend cap",
    )

    def __init__(
        self,
        repo_cwd: pathlib.Path,
        config_paths: tuple[pathlib.Path, ...] = (),
        *,
        presets: list[str] | None = None,
        routes: list[str] | None = None,
        plans: list[tuple[str, str]] | None = None,
        seed_from: str = "",
        task: str = "",
        on_started: Callable[[pathlib.Path], None] | None = None,
    ) -> None:
        """Bind the screen to the repo, its config and the preset, route and plan choices.

        Args:
            repo_cwd: The checkout new work starts in.
            config_paths: The front-end's `--config` files.
            presets: The preset names the picker offers.
            routes: The provider/model routes the picker offers.
            plans: The plans the run can start from, as (label, session id) rows.
            seed_from: The plan picked on opening, "" for none.
            task: The composer's initial text.
            on_started: Receives the started session's dir; None opens it in the hub.
        """
        super().__init__()
        self.repo_cwd = repo_cwd
        self.config_paths = config_paths
        self._presets = presets if presets is not None else []
        self._routes = routes if routes is not None else []
        self._plans = plans if plans is not None else []
        self._seed_from = seed_from
        self._starting = False
        self._initial_task = task
        self._on_started = on_started

    @override
    def compose(self) -> textual_app.ComposeResult:
        """Lay out the screen.

        Yields:
            The menu bar, the notice pane, the suggestion line, the picker row, the
            composer and the footer.
        """
        yield menubar.MenuBar(self.MENUS)
        # The empty pane is no tab stop, so Tab reaches the pickers as the intro says.
        with (
            containers.Vertical(id="draft-main"),
            containers.VerticalScroll(id="draft-scroll", can_focus=False),
        ):
            yield widgets.Static(rich_text.Text(_INTRO, style="dim italic"), id="draft-notice")
        yield composer.SteerSuggest(id="draft-suggest")
        with forms.PickerRow(id="draft-options"):
            yield widgets.Static("mode", classes="picker-label")
            yield forms.Picker(
                [(m, m) for m in kinds.OPERATOR_MODES],
                value="run",
                allow_blank=False,
                id="draft-mode",
            )
            yield widgets.Static("checkout", classes="picker-label")
            yield forms.Picker(
                [("this checkout", ""), ("a new worktree", _WORKTREE)],
                value="",
                allow_blank=False,
                id="draft-checkout",
            )
            yield widgets.Static("preset", classes="picker-label")
            preset = choices.default_preset(self.repo_cwd, self.config_paths)
            yield forms.Picker(
                [(choices.default_label(preset), ""), *((p, p) for p in self._presets)],
                value="",
                allow_blank=False,
                id="draft-preset",
            )
            yield widgets.Static("model", classes="picker-label")
            route = choices.default_route(self.repo_cwd, self.config_paths, "run", "")
            yield forms.Picker(
                self._model_options(route), value="", allow_blank=False, id="draft-model"
            )
        with forms.PickerRow(id="draft-advanced"):
            yield widgets.Static("from plan", classes="picker-label")
            yield forms.Picker(
                [("none", ""), *self._plans],
                value=self._seed_from if any(i == self._seed_from for _, i in self._plans) else "",
                allow_blank=False,
                id="draft-seed",
            )
            yield widgets.Static("max USD", classes="picker-label")
            yield widgets.Input(
                placeholder=choices.cap_label(self.repo_cwd, self.config_paths, ""),
                type="number",
                id="draft-max-usd",
                classes="picker-input",
            )
        yield composer.SteerInput(
            id="draft-input",
            workspace=lambda: path_completion.session_workspace(self.repo_cwd, self.config_paths),
        )
        yield screen_chrome.Footer()

    def on_mount(self) -> None:
        """Focus the composer in start mode."""
        self.app.sub_title = "new session"
        bar = self.query_one("#draft-input", composer.SteerInput)
        bar.set_mode(mode="start")
        bar.load_text(self._initial_task)
        bar.allow_empty = bool(self.query_one("#draft-seed", widgets.Select).value)
        bar.focus()

    @textual.on(widgets.Select.Changed, "#draft-seed")
    def _follow_seed(self) -> None:
        """Let an empty composer line submit once a plan seeds the run."""
        bar = self.query_one("#draft-input", composer.SteerInput)
        bar.allow_empty = bool(self.query_one("#draft-seed", widgets.Select).value)

    def _model_options(self, route: str) -> list[tuple[str, str]]:
        """Return the model picker's rows: the config default, then every route."""
        return [(choices.default_label(route), ""), *((r, r) for r in self._routes)]

    @textual.on(widgets.Select.Changed, "#draft-mode")
    @textual.on(widgets.Select.Changed, "#draft-preset")
    def _follow_route(self) -> None:
        """Refresh the model default and cap placeholder for the mode and preset."""
        mode = str(self.query_one("#draft-mode", widgets.Select).value)
        preset = str(self.query_one("#draft-preset", widgets.Select).value)
        route = choices.default_route(self.repo_cwd, self.config_paths, mode, preset)
        self.query_one("#draft-input", composer.SteerInput).set_mode(
            mode="start" if mode == "run" else "plan/ask"
        )
        self.query_one("#draft-model", widgets.Select).set_options(self._model_options(route))
        self.query_one("#draft-max-usd", widgets.Input).placeholder = choices.cap_label(
            self.repo_cwd, self.config_paths, preset
        )
        self._on_task_changed()

    def action_close(self) -> None:
        """Close an open list, else return to the hub."""
        if not self.close_open_list():
            self.dismiss(None)

    def action_quit_hub(self) -> None:
        """Quit the hub."""
        self.app.exit(None)

    @textual.on(widgets.TextArea.Changed, "#draft-input")
    def _on_task_changed(self) -> None:
        """Describe the draft and keep the model matches under the caret."""
        bar = self.query_one("#draft-input", composer.SteerInput)
        if self._starting:
            self.query_one("#draft-suggest", composer.SteerSuggest).show_text(None)
            return
        text = bar.text
        hint = model_suggestions(self._routes, text)
        if hint is None and (refs := bar.ref_suggestions()) is not None:
            hint = composer.ref_suggestion_line(refs)
        if self.query_one("#draft-mode", widgets.Select).value == "run":
            preset = str(self.query_one("#draft-preset", widgets.Select).value)
            preview = parallel_preview.describe(
                text, self.repo_cwd, self.config_paths, preset=preset, new_work=True
            )
            if preview is not None:
                hint = (
                    rich_text.Text.assemble(preview.text, "\n", hint)
                    if hint
                    else rich_text.Text(preview.text)
                )
        self.query_one("#draft-suggest", composer.SteerSuggest).show_text(hint)

    def on_steer_input_submitted(self, message: composer.SteerInput.Submitted) -> None:
        """Start the session with the picked mode, checkout, preset, model, plan and cap."""
        if self._starting:
            self.query_one("#draft-input", composer.SteerInput).insert(message.text)
            return
        mode = str(self.query_one("#draft-mode", widgets.Select).value)
        preset = str(self.query_one("#draft-preset", widgets.Select).value)
        model = str(self.query_one("#draft-model", widgets.Select).value)
        cap = self.query_one("#draft-max-usd", widgets.Input).value.strip()
        try:
            max_usd = float(cap) if cap else None
        except ValueError:
            self._notice(f"max USD must be a number, not {cap!r}", "bold red")
            return
        options = spawn.RunOptions(
            worktree=self.query_one("#draft-checkout", widgets.Select).value == _WORKTREE,
            seed_from=str(self.query_one("#draft-seed", widgets.Select).value),
            max_usd=max_usd,
        )
        self._starting = True
        if self._on_started is None:
            self.app.sub_title = "conversation"
            self.query_one("#draft-options").display = False
            self.query_one("#draft-advanced").display = False
            bar = self.query_one("#draft-input", composer.SteerInput)
            bar.set_mode(mode="steer")
            bar.allow_empty = False
        self._notice(f"starting the {mode}…", "bold cyan")
        self._start(self.app, mode, message.text, preset, model, options)

    @textual.work(thread=True, exclusive=True)
    def _start(
        self,
        app: textual_app.App[object],
        mode: str,
        task: str,
        preset: str,
        model: str,
        options: spawn.RunOptions,
    ) -> None:
        """Spawn the session detached and locate it, off the UI thread.

        The locate waits for the first event, which can take seconds.

        Args:
            app: The hub app; a screen dismissed mid-spawn has no parent to reach it through.
            mode: The picked mode, such as run or ask.
            task: The typed text; a refusal loads it back into the composer.
            preset: The picked preset, "" for the config's own.
            model: The picked route, "" for the config's own.
            options: The picked checkout, plan and spend cap.
        """
        session_dir, message = spawn.spawn_new_work(
            self.repo_cwd,
            mode,
            task,
            preset=preset,
            model=model,
            options=options,
            config_paths=self.config_paths,
        )
        app.call_from_thread(self._started, session_dir, message, task)

    def _started(self, session_dir: pathlib.Path | None, message: str, task: str) -> None:
        self._starting = False
        if session_dir is not None:
            if message and (self._on_started is not None or not self.is_attached):
                self.app.notify(message, markup=False)
            if self._on_started is None:
                if not self.is_attached:
                    self.app.exit(session_dir)
                    return
                host = cast("tui_app.Agent6TUI", self.app)
                host.call_next(
                    host.follow_start,
                    session_dir,
                    self.query_one("#draft-input", composer.SteerInput),
                )
                if message:
                    # Start the toast's lifetime after the conversation paints.
                    host.call_next(host.call_after_refresh, host.notify, message, markup=False)
            else:
                self._on_started(session_dir)
                self.dismiss(None)
            return
        if not self.is_attached:  # left mid-spawn: no composer to hand the text back to
            self.app.notify(message or "could not start", severity="error", timeout=8.0)
            return
        # The refusal renders selectable, above the text it refused, back in the composer.
        self._notice(message or "could not start", "bold red")
        with contextlib.suppress(query.NoMatches):
            bar = self.query_one("#draft-input", composer.SteerInput)
            self.app.sub_title = "new session"
            self.query_one("#draft-options").display = True
            self.query_one("#draft-advanced").display = True
            self._follow_seed()
            mode = self.query_one("#draft-mode", widgets.Select).value
            bar.set_mode(mode="start" if mode == "run" else "plan/ask")
            bar.load_text(f"{task}\n{bar.text}" if bar.text else task)
            bar.move_cursor(bar.document.end)
            bar.focus()

    def _notice(self, text: str, style: str) -> None:
        # A span: textual paints a base style's colour as fixed CSS, not the theme's ANSI colour.
        self.query_one("#draft-notice", widgets.Static).update(
            rich_text.Text.assemble((text, style))
        )
