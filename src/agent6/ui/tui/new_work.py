# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The conversation view before there is a conversation.

The hub's `n` opens it, and so does a plan's `Run this plan…`: a run's chrome with
the transcript pane empty and the picker rows above the composer (mode, checkout,
preset and model; effort, the plan to run from and a spend cap). Enter starts the session
detached and hands it to the live view; a refusal renders where the transcript
will be, and the typed text stays in the composer to fix and resend.
"""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import pathlib
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, ClassVar, cast, override

import textual
from rich import cells
from rich import text as rich_text
from textual import app as textual_app
from textual import containers, geometry, reactive, screen, widgets
from textual import layout as textual_layout
from textual.css import query

from agent6 import directive, kinds
from agent6.models import choices
from agent6.ui import parallel_preview, path_completion, spawn, typed_picks
from agent6.ui.tui import composer, forms, menubar, screen_chrome
from agent6.viewmodel import listing
from agent6.viewmodel.session import status as session_status

if TYPE_CHECKING:
    from agent6.ui.tui import app as tui_app

_INTRO = (
    "Describe the task (or the question, for ask).\n"
    "Tab reaches the pickers below: mode, checkout, preset and model, then the effort, the plan"
    " to run from and a spend cap in USD.\n"
    "A run from a plan needs no task."
)
_WORKTREE = "worktree"
_NAME_CELLS = 6  # what a name keeps while another can give, so 80 columns show the checkout whole
_AMOUNT_CELLS = 8  # what the cap's field keeps, to type an amount in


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


def _without_layer(label: str, value: str = "") -> str:
    """Return the name in a label, without the layer or the role's model in brackets after it.

    Args:
        label: The label, such as `none (config default)` or `small (provider/model)`.
        value: What the label's row gives its flag; "" on the row that adds no flag.

    Returns:
        The name, such as `none` or `small`. A bracket in a plan's task is part of the name.
    """
    if value:
        return value if label.startswith(f"{value} (") else label
    return label.rpartition(" (")[0] or label


def _fitted(labels: Sequence[tuple[str, str]], cuts: Iterable[int], room: int) -> list[str]:
    """Return what a row shows of its labels.

    Every name comes first, then each layer that still fits, from the right. Names are cut only
    where they alone are too wide.

    Args:
        labels: Each label and the name in it, left to right.
        cuts: The names that can be cut, by index, in the order they give.
        room: The cells that the labels share.

    Returns:
        The text to show for each label.
    """
    texts = [name for _label, name in labels]
    free = room - sum(cells.cell_len(text) for text in texts)
    for i in reversed(range(len(labels))):
        label, name = labels[i]
        layer = cells.cell_len(label) - cells.cell_len(name)
        if layer <= free:
            texts[i] = label
            free -= layer
    for keeps, i in itertools.product((_NAME_CELLS, 1), cuts):
        if free < 0:
            text = rich_text.Text(texts[i])
            width = text.cell_len
            text.truncate(max(width + free, keeps), overflow="ellipsis")
            texts[i] = text.plain
            free += width - text.cell_len
    return texts


class _CapInput(widgets.Input):
    """The spend cap's field; its placeholder is what the row shows of the cap's label."""

    label: reactive.reactive[str] = reactive.reactive("", layout=True)

    def __init__(self, label: str, *, id: str, classes: str) -> None:
        """Create the field with the cap's label."""
        super().__init__(placeholder=label, type="number", id=id, classes=classes)
        self.set_reactive(_CapInput.label, label)

    def show_text(self, text: str) -> None:
        """Show a text in the label's place."""
        self.placeholder = text


class _FittedRow(forms.PickerRow):
    """A picker row that shortens its labels to its width; the open lists show them whole."""

    def __init__(self, *, id: str, cuts: tuple[str, ...]) -> None:
        """Create the row with the ids of the pickers whose names can be cut, first to last."""
        super().__init__(id=id)
        self._cuts = cuts

    @override
    def arrange(
        self, size: geometry.Size, optimal: bool = False
    ) -> textual_layout.DockArrangeResult:
        """Fit the labels to the width that a layout gives the row, then place the controls.

        A resize event comes a frame too late: that frame shows the labels cut or off the row.

        Args:
            size: The row's size.
            optimal: Whether the call only measures the row.

        Returns:
            Where each control goes.
        """
        if not optimal:
            self._fit(size.width)
        return super().arrange(size, optimal)

    def _fit(self, room: int) -> None:
        """Show of each label what a row of so many cells has room for."""
        controls: list[forms.Picker | _CapInput] = []
        labels: list[tuple[str, str]] = []
        for child in self.children:
            room -= child.styles.margin.width + child.styles.gutter.width
            if isinstance(child, forms.Picker):
                room -= child.FRAME
                controls.append(child)
                labels.append((child.label, _without_layer(child.label, str(child.value))))
            elif isinstance(child, _CapInput):
                controls.append(child)
                labels.append((child.label, _without_layer(child.label).ljust(_AMOUNT_CELLS)))
            else:
                room -= child.get_content_width(self.size, self.app.size)
        ids = [control.id for control in controls]
        texts = _fitted(labels, [ids.index(cut) for cut in self._cuts], room)
        for control, text in zip(controls, texts, strict=True):
            control.show_text(text)


class NewWorkScreen(screen_chrome.ScreenChrome, screen.Screen[None]):
    """Type a task, pick a mode, a preset, a model and an effort; Enter starts it.

    The hub follows the located session in place. The
    preset, model and effort pickers open on the config's own choice, which adds no
    flag; any other pick rides as `--preset`, `--model` or `--effort`.
    """

    CSS = """
    NewWorkScreen { background: $surface; }
    #draft-main { height: 1fr; }
    #draft-scroll { height: 1fr; }
    #draft-notice { height: auto; padding: 0 1; pointer: text; }
    #draft-options, #draft-advanced { padding: 0 1; }
    #draft-options Picker { margin-right: 1; }
    #draft-options #draft-model { margin-right: 0; }
    #draft-advanced Picker { margin-right: 1; }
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
        " the effort, the plan to run from and the spend cap",
    )

    def __init__(
        self,
        repo_cwd: pathlib.Path,
        config_paths: tuple[pathlib.Path, ...] = (),
        *,
        presets: list[str] | None = None,
        plans: list[tuple[str, str]] | None = None,
        seed_from: str = "",
        task: str = "",
        on_started: Callable[[pathlib.Path], None] | None = None,
    ) -> None:
        """Bind the screen to the repo, its config and the preset and plan choices.

        Args:
            repo_cwd: The checkout new work starts in.
            config_paths: The front-end's `--config` files.
            presets: The preset names the picker offers.
            plans: The plans the run can start from, as (label, session id) rows.
            seed_from: The plan picked on opening, "" for none.
            task: The composer's initial text.
            on_started: Receives the started session's dir; None opens it in the hub.
        """
        super().__init__()
        self.repo_cwd = repo_cwd
        self.config_paths = config_paths
        self._presets = presets if presets is not None else []
        self._plans = plans if plans is not None else []
        self._seed_from = seed_from
        self._starting = False
        self._initial_task = task
        self._on_started = on_started

    @override
    def compose(self) -> textual_app.ComposeResult:
        """Lay out the screen.

        Yields:
            The menu bar, the notice pane, the completion line, the picker row, the
            composer and the footer.
        """
        yield menubar.MenuBar(self.MENUS)
        # The empty pane is no tab stop, so Tab reaches the pickers as the intro says.
        with (
            containers.Vertical(id="draft-main"),
            containers.VerticalScroll(id="draft-scroll", can_focus=False),
        ):
            yield widgets.Static(rich_text.Text(_INTRO, style="dim italic"), id="draft-notice")
        yield composer.SteerCompletions(id="draft-completions")
        with _FittedRow(id="draft-options", cuts=("draft-preset", "draft-model", "draft-checkout")):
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
            yield forms.Picker(
                self._preset_options(), value="", allow_blank=False, id="draft-preset"
            )
            yield widgets.Static("model", classes="picker-label")
            yield forms.Picker(
                self._model_options("run", choices.Picks()),
                value="",
                allow_blank=False,
                id="draft-model",
            )
        with _FittedRow(id="draft-advanced", cuts=("draft-seed",)):
            yield widgets.Static("effort", classes="picker-label")
            yield forms.Picker(
                self._effort_options("run", choices.Picks()),
                value="",
                allow_blank=False,
                id="draft-effort",
            )
            yield widgets.Static("from plan", classes="picker-label")
            yield forms.Picker(
                [("none", ""), *self._plans],
                value=self._seed_from if any(i == self._seed_from for _, i in self._plans) else "",
                allow_blank=False,
                id="draft-seed",
            )
            yield widgets.Static("max USD", classes="picker-label")
            yield _CapInput(
                choices.cap_label(self.repo_cwd, self.config_paths, ""),
                id="draft-max-usd",
                classes="picker-input",
            )
        yield composer.SteerInput(
            config_paths=self.config_paths,
            preset=lambda: str(self.query_one("#draft-preset", widgets.Select).value),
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

    def _picks(self) -> choices.Picks:
        """Return what the preset, the model and the effort pickers hold."""
        preset, model, effort = (
            str(self.query_one(f"#draft-{name}", widgets.Select).value)
            for name in ("preset", "model", "effort")
        )
        return choices.Picks(preset, model, effort)

    def _preset_options(self) -> list[tuple[str, str]]:
        """Return the preset picker's rows."""
        preset = choices.default_preset(self.repo_cwd, self.config_paths)
        return [(choices.default_label(preset), ""), *((p, p) for p in self._presets)]

    def _model_options(self, mode: str, picks: choices.Picks) -> list[tuple[str, str]]:
        """Return the model picker's rows for a mode, a preset and the picked model."""
        return forms.row_options(
            choices.model_rows(
                self.repo_cwd,
                self.config_paths,
                mode=mode,
                preset=picks.preset,
                picked=picks.model,
            )
        )

    def _effort_options(self, mode: str, picks: choices.Picks) -> list[tuple[str, str]]:
        """Return the effort picker's rows for a mode, a preset and a model."""
        return forms.row_options(
            choices.effort_rows(
                self.repo_cwd, self.config_paths, mode=mode, preset=picks.preset, model=picks.model
            )
        )

    def _refill(self, name: str, options: list[tuple[str, str]], pick: str) -> None:
        """Show a picker's new rows, on the pick while they hold it."""
        picker = self.query_one(f"#draft-{name}", widgets.Select)
        picker.set_options(options)
        if any(value == pick for _label, value in options):
            picker.value = pick

    @textual.on(widgets.Select.Changed, "#draft-model")
    def _follow_model(self) -> None:
        """Read the effort's rows for the model, which a mode or a preset resets; its pick stays."""
        mode, picks = str(self.query_one("#draft-mode", widgets.Select).value), self._picks()
        self._refill("effort", self._effort_options(mode, picks), picks.effort)

    @textual.on(widgets.Select.Changed, "#draft-mode")
    @textual.on(widgets.Select.Changed, "#draft-preset")
    def _follow_route(self) -> None:
        """Refresh the model's rows and the cap placeholder for the mode and preset."""
        self._show_route()

    def _show_route(self, model: str = "") -> None:
        """Show the rows of the picked mode and preset, on a model or on the one they run."""
        mode = str(self.query_one("#draft-mode", widgets.Select).value)
        picks = dataclasses.replace(self._picks(), model=model)
        self.query_one("#draft-input", composer.SteerInput).set_mode(
            mode="start" if mode == "run" else "plan/ask"
        )
        self._refill("model", self._model_options(mode, picks), model)
        self._follow_model()
        self.query_one("#draft-max-usd", _CapInput).label = choices.cap_label(
            self.repo_cwd, self.config_paths, picks.preset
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
            self.query_one("#draft-completions", composer.SteerCompletions).show_text(None)
            return
        text = bar.text
        hint = bar.argument_hint()
        if hint is None and (paths := bar.path_completions()) is not None:
            hint = composer.path_completion_line(paths)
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
        self.query_one("#draft-completions", composer.SteerCompletions).show_text(hint)

    def on_steer_input_submitted(self, message: composer.SteerInput.Submitted) -> None:
        """Start the session under what the pickers hold, or set the picker that a line names."""
        if self._starting:
            self.query_one("#draft-input", composer.SteerInput).insert(message.text)
            return
        mode = str(self.query_one("#draft-mode", widgets.Select).value)
        if (typed := directive.parse_pick(message.text)) is not None:
            self._type_pick(typed, mode, message.text)
            return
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
        self._start(self.app, mode, message.text, self._picks(), options)

    def _type_pick(self, typed: tuple[str, str], mode: str, line: str) -> None:
        """Set the picker that a typed line names, or keep a refused line in the composer.

        Args:
            typed: The word and its value, as `directive.parse_pick` returns them.
            mode: The picked mode.
            line: The line.
        """
        name, value = typed
        outcome = typed_picks.next_pick(
            name, value, self._picks(), cwd=self.repo_cwd, config_paths=self.config_paths, mode=mode
        )
        self._notice(outcome.said, "bold cyan" if outcome.did else "bold red")
        if not outcome.did:
            bar = self.query_one("#draft-input", composer.SteerInput)
            bar.load_text(line)
            bar.move_cursor(bar.document.end)
        elif value and name == "preset":
            self._presets = sorted({*self._presets, value})
            with self.prevent(widgets.Select.Changed):  # which would reset a typed model
                self._refill(name, self._preset_options(), value)
            self._show_route(outcome.picks.model)
        elif value and name == "model":
            self._refill(name, self._model_options(mode, outcome.picks), value)
        elif value:
            self.query_one("#draft-effort", widgets.Select).value = value

    @textual.work(thread=True, exclusive=True)
    def _start(
        self,
        app: textual_app.App[object],
        mode: str,
        task: str,
        picks: choices.Picks,
        options: spawn.RunOptions,
    ) -> None:
        """Spawn the session detached and locate it, off the UI thread.

        The locate waits for the first event, which can take seconds.

        Args:
            app: The hub app; a screen dismissed mid-spawn has no parent to reach it through.
            mode: The picked mode, such as run or ask.
            task: The typed text; a refusal loads it back into the composer.
            picks: The picked preset, model and effort; "" for the config's own.
            options: The picked checkout, plan and spend cap.
        """
        session_dir, message = spawn.spawn_new_work(
            self.repo_cwd,
            mode,
            task,
            preset=picks.preset,
            model=picks.model,
            effort=picks.effort,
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
