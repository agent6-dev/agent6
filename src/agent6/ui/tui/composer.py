# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The composer every conversation surface shares.

The steer input and its mode labels, the slash-command completions, the resume
picker row, the history search, the inline approval row and the waiting question's row.
"""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, cast, override

import textual.widgets.text_area as textual_text_area
from rich import markup
from rich import text as rich_text
from textual import app, binding, containers, content, events, geometry, widget, widgets
from textual import layout as textual_layout
from textual import message as textual_message
from textual import screen as textual_screen
from textual.css import query

from agent6 import directive, terminal
from agent6.config import validation
from agent6.models import choices
from agent6.sessions import ipc, ipc_approvals
from agent6.ui import directive_completion, keymap, parallel_preview, path_completion
from agent6.ui.tui import forms, menubar, modals, screen_chrome
from agent6.viewmodel import policy, tail, transcript
from agent6.viewmodel.session import records as state_types
from agent6.viewmodel.session import state as viewmodel_state

if TYPE_CHECKING:
    from agent6.ui.tui import prompts as tui_prompts

ComposerMode = Literal["steer", "resume", "start", "plan/ask", "draft"]
# The workspace root and the hidden paths for completion.
WorkspaceSource = Callable[[], tuple[pathlib.Path, tuple[str, ...]]]


def composer_labels(
    mode: ComposerMode, *, continue_as: str = "", needs_new_work: bool = False, refusal: str = ""
) -> tuple[str, str]:
    """Return the composer's border title and key hint for a mode.

    One conversation view serves runs, plans and asks, so it says "session".

    Args:
        mode: The composer's mode.
        continue_as: The fork an undone run continues as; a message resumes that session.
        needs_new_work: The agent finished green, so a bare resume has nothing to do.
        refusal: Why every resume of this session refuses; the title says it cannot and
            Enter resumes nothing.

    Returns:
        The border title, then the key hint.
    """
    if mode == "steer":
        return ("message the session", "Enter sends · Ctrl-J newline")
    if mode == "draft":
        return ("describe the machine", "Enter drafts it · Ctrl-J newline · Esc cancels")
    if mode == "resume":
        if continue_as:
            title = f"continue as {continue_as}"
        elif refusal:
            return ("cannot resume", "Ctrl-J newline")
        elif needs_new_work:
            title = "what should it do next"
        else:
            title = "continue this session"
        return (title, "Enter sends · Ctrl-J newline")
    return ("new session", "Enter starts · Ctrl-J newline")


def steer_completion_rows(
    text: str, *, mode: ComposerMode, context: bool = True
) -> list[tuple[str, str]]:
    """Return the (command, help) rows matching a `/…` first word still being typed.

    A draft describes a machine and offers no slash commands.

    Args:
        text: The composer's text.
        mode: The composer's mode.
        context: The session accepts manual context requests.

    Returns:
        The matching rows.
    """
    if not text.startswith("/") or any(ch.isspace() for ch in text):
        return []
    if mode == "draft":
        return []
    return [
        (c.name, keymap.composer_help(c.name, c.help, web=False))
        for c in directive.commands_for(mode)
        if c.name.startswith(text) and (context or c.name not in ("/compact", "/clear"))
    ]


def complete_steer(text: str, *, mode: ComposerMode, context: bool = True) -> str | None:
    """Return the Tab completion of a command word, or None when Tab keeps its focus meaning.

    Args:
        text: The composer's text.
        mode: The composer's mode.
        context: The session accepts manual context requests.

    Returns:
        The unique match and a space, else the matches' common prefix; None without a match.
    """
    rows = steer_completion_rows(text, mode=mode, context=context)
    if not rows:
        return None
    if len(rows) == 1:
        return rows[0][0] + " "
    lcp = path_completion.common_prefix([c for c, _h in rows])
    return lcp if len(lcp) > len(text) else text


def path_completion_line(found: path_completion.PathCompletions) -> rich_text.Text:
    """Return the hint line for the files an `@path` under the caret completes to.

    Args:
        found: The matches.

    Returns:
        The relative paths and how many more match.
    """
    if not found.paths:
        return rich_text.Text("no matching files", style="dim")
    more = f"  (+{found.more} more, keep typing)" if found.more else ""
    shown = "  ".join(found.paths)
    return rich_text.Text.assemble(("files: ", "dim"), shown, (more, "dim"))


class SteerCompletions(widgets.Static):
    """The unsent parallel draft, the matching commands or the matching files above a composer."""

    ALLOW_SELECT = False
    DEFAULT_CSS = """
    SteerCompletions { display: none; height: auto; padding: 0 1; background: $surface; }
    """

    def show_for(
        self,
        text: str,
        *,
        mode: ComposerMode,
        preview: parallel_preview.ParallelPreview | None = None,
        arguments: rich_text.Text | None = None,
        paths: path_completion.PathCompletions | None = None,
    ) -> None:
        """Show the rows matching the composer's text, or hide the line."""
        if preview is not None:
            body = rich_text.Text(preview.text)
            if arguments:
                body.append("\n").append(arguments)
            self.show_text(body)
            return
        rows = steer_completion_rows(
            text, mode=mode, context=mode != "steer" or self.app.check_action("clear", ()) is True
        )
        body = path_completion_line(paths) if paths is not None else arguments
        if rows:
            body = rich_text.Text()
            for i, (cmd, help_) in enumerate(rows):
                if i:
                    body.append("\n")
                body.append(cmd, style="bold")
                body.append(f"  {help_}", style="dim")
        self.show_text(body)

    def show_text(self, body: rich_text.Text | None) -> None:
        """Show the body as the hint line, or hide the line for None."""
        if body is not None:
            self.update(body)
        show = body is not None
        if self.display != show:
            self.display = show


_INPUT_MAX_ROWS = 6  # the steer bar grows to this many rows, then scrolls internally


@dataclasses.dataclass(frozen=True, slots=True)
class ResumePicks:
    """What the resume row's picks give the next message's flags; "" adds no flag.

    Attributes:
        preset: The preset.
        model: The role or the `provider/model`.
        effort: The reasoning effort.
    """

    preset: str = ""
    model: str = ""
    effort: str = ""


class ResumeHost(Protocol):
    """What a resume row reads and writes on its host app."""

    resume_picks: ResumePicks

    def resume_rows(self) -> dict[str, list[choices.Row]]:
        """Return each picker's rows under the picks, by the pick's name."""
        ...


class ResumeOptions(containers.Vertical):
    """The rows above a resume composer: what the next execution runs under, and at which effort.

    Shown only while the composer resumes; the picks live on the host app, so both
    run views agree. Each first entry adds no flag and names what the resume runs
    under. The rows are read again when the row reappears, when a pick changes and
    when the host calls the record they name stale.
    """

    DEFAULT_CSS = """
    ResumeOptions { display: none; height: auto; padding: 0 1; }
    """
    # The pickers of each row: a third one on the first is cut off at 80 columns.
    _LABELS: ClassVar = (
        {"preset": "continue under preset", "model": "model"},
        {"effort": "effort"},
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._rows: dict[str, list[choices.Row]] = {}
        self._read_for: ResumePicks | None = None  # the picks the rows follow; None when stale

    @override
    def compose(self) -> app.ComposeResult:
        """Yield the labelled pickers."""
        host = self._host()
        self._rows, self._read_for = host.resume_rows(), host.resume_picks
        for labels in self._LABELS:
            with forms.PickerRow():
                for name, label in labels.items():
                    yield widgets.Static(label, classes="picker-label")
                    yield forms.Picker(
                        forms.row_options(self._rows[name]),
                        value="",
                        allow_blank=False,
                        id=f"resume-{name}",
                    )

    def _host(self) -> ResumeHost:
        """Return the app the picks live on."""
        return cast(ResumeHost, self.app)

    def on_select_changed(self, event: widgets.Select.Changed) -> None:
        """Write a pick to the host, and read the rows that follow it."""
        host, name = self._host(), str(event.select.id).removeprefix("resume-")
        host.resume_picks = dataclasses.replace(host.resume_picks, **{name: str(event.value)})
        self._reread()

    def show(self, shown: bool) -> None:
        """Show or hide the row; shown, it reads stale rows and syncs after the refresh."""
        if self.display != shown:
            self.display = shown
        if not shown:
            self.stale()
        else:
            # After the refresh: a value written before the Selects mount leaves a label blank.
            if self._read_for != self._host().resume_picks:
                self.call_after_refresh(self._reread)
            self.call_after_refresh(self._sync)

    def stale(self) -> None:
        """Have the next `show` read the rows again: an execution can change the record."""
        self._read_for = None

    def _reread(self) -> None:
        """Read the rows for the host's picks, dropping a pick that its list no longer offers."""
        host, old = self._host(), self._rows
        while self._read_for != host.resume_picks:
            self._rows, self._read_for = host.resume_rows(), host.resume_picks
            gone = {
                name: ""
                for name, rows in self._rows.items()
                if getattr(host.resume_picks, name) not in {row.value for row in rows}
            }
            host.resume_picks = dataclasses.replace(host.resume_picks, **gone)
        with self.prevent(widgets.Select.Changed):  # a new label is no pick
            for name, rows in self._rows.items():
                if rows != old[name]:
                    picker = self.query_one(f"#resume-{name}", widgets.Select)
                    picker.set_options(forms.row_options(rows))
        self._sync()

    def _sync(self) -> None:
        """Move the pickers to the host's picks."""
        picks = self._host().resume_picks
        with self.prevent(widgets.Select.Changed):
            for name, rows in self._rows.items():
                wanted: str = getattr(picks, name)
                picker = self.query_one(f"#resume-{name}", widgets.Select)
                if picker.value != wanted and any(row.value == wanted for row in rows):
                    picker.value = wanted


# The run-control menu both run views share; every action resolves on the app.
RUN_MENU = menubar.Menu(
    "Run",
    (
        menubar.MenuItem("Search past messages…", "history_search", priority=True),
        menubar.MenuItem(keymap.ANSWER_QUESTION, "answer_question"),
        menubar.MenuItem("Compact context now", "compact"),
        menubar.MenuItem("Clear context", "clear"),
        menubar.MenuItem("Stop after this turn…", "stop_turn"),
        menubar.MenuItem("Stop now…", "stop_now", danger=True),
        menubar.MenuItem("Resume this session", "resume"),
        menubar.MenuItem("Run this plan…", "run_plan"),
        menubar.MenuItem("Fork this session", "fork"),
        menubar.MenuItem("Review this session…", "review_run"),
        menubar.MenuItem("Delete this session…", "delete_session", danger=True),
    ),
)
# The app answers for these on both run views.
RUN_ACTIONS = frozenset(item.action for item in RUN_MENU.items)


# A run view lists these in its own BINDINGS; textual takes bindings only from DOM classes.
APPROVAL_KEY_BINDINGS: tuple[binding.Binding, ...] = tuple(
    binding.Binding(entry.key, f"answer('{entry.answer}')", entry.label, show=False)
    for entry in keymap.APPROVAL_ANSWERS
    if entry.key is not None
)


def _text_field_focused(focused: widget.Widget | None) -> bool:
    """Return whether a text field keeps the approval letters."""
    return isinstance(focused, widgets.TextArea | widgets.Input)


class ApprovalKeys:
    """The approval row's lifecycle, mixed into a session view before its Screen base.

    The view lists APPROVAL_KEY_BINDINGS in its BINDINGS. The open approval docks as
    an `ApprovalRow` before the widget `APPROVAL_DOCK_BEFORE` names; its letters
    answer from any focus but a text field, and each answer is a tab stop where
    Enter answers. The host supplies `approval_dir` and `approval_live`.

    Attributes:
        APPROVAL_DOCK_BEFORE: The selector the row mounts before.
        APPROVAL_FOCUS_AFTER: The selector to focus after an answer.
        APPROVAL_ROW_SHOWS_PROMPT: The row carries the command when the screen shows it nowhere.
        APPROVAL_LOST: The notice for an answer to a run that no longer takes one.
    """

    APPROVAL_DOCK_BEFORE: ClassVar[str] = ""
    APPROVAL_FOCUS_AFTER: ClassVar[str] = ""
    APPROVAL_ROW_SHOWS_PROMPT: ClassVar[bool] = True
    APPROVAL_LOST: ClassVar[str] = "the run is gone: the answer reached nothing"

    _prompts: tui_prompts.PromptDispatcher | None = None
    _row: ApprovalRow | None = None
    _row_id: str = ""

    def approval_dir(self) -> pathlib.Path:
        """Return the session dir an answer is written to."""
        raise NotImplementedError

    def approval_live(self) -> bool:
        """Return whether the run still takes an answer, read at the answer."""
        raise NotImplementedError

    def approval_answered(self, verdict: str) -> None:
        """Follow up a written answer: "allowed", "denied" or "answered elsewhere"."""

    def open_approval(self, state: state_types.SessionState) -> state_types.ApprovalPrompt | None:
        """Return the unanswered approval, or None once this view has answered it."""
        prompts = self._prompts
        if prompts is None:
            return viewmodel_state.open_approval_of(state)
        session_dir = self.approval_dir()
        return viewmodel_state.open_approval_of(
            state, taken=lambda aid: prompts.seen(session_dir, aid)
        )

    def sync_approval(
        self, current: state_types.ApprovalPrompt | None, *, policy_line: str = ""
    ) -> None:
        """Dock one row for the open approval, or none.

        Args:
            current: The open approval; None for none, or a run that takes no answer.
            policy_line: The command sandbox on screens that name no policy of the session.
        """
        screen = cast(textual_screen.Screen[Any], self)
        if current is None:
            if self._row is not None:
                self._row.remove()
                self._row, self._row_id = None, ""
            return
        if policy.relays_child(current.prompt, current.sandbox):
            # The session's own policy does not describe its child's command.
            policy_line = policy.approval_line(None, current.scope, current.prompt, current.sandbox)
        if self._row is not None:
            if self._row_id == current.id and self._row.policy_line == policy_line:
                return
            self._row.remove()
        prompt = current.prompt if self.APPROVAL_ROW_SHOWS_PROMPT else ""
        self._row = ApprovalRow(
            choices=keymap.offered(
                current.answers, host=ipc_approvals.is_host_scope(current.scope)
            ),
            prompt=prompt,
            policy_line=policy_line,
        )
        self._row_id = current.id
        screen.mount(self._row, before=screen.query_one(self.APPROVAL_DOCK_BEFORE))

    def on_approval_row_answered(self, message: ApprovalRow.Answered) -> None:
        """Deliver an answer from a label's click or its key."""
        if self._row is None:
            return
        screen = cast(textual_screen.Screen[Any], self)
        verdict = deliver_answer(
            screen,
            session_dir=self.approval_dir(),
            prompt_id=self._row_id,
            answer=message.answer,
            prompts=self._prompts,
            live=self.approval_live(),
            lost=self.APPROVAL_LOST,
        )
        if not verdict:
            return
        self.approval_answered(verdict)
        if self.APPROVAL_FOCUS_AFTER:
            with contextlib.suppress(query.NoMatches):
                screen.query_one(self.APPROVAL_FOCUS_AFTER).focus()

    def action_answer(self, answer: str) -> None:
        """Answer the open approval from a key."""
        cast(textual_screen.Screen[Any], self).post_message(ApprovalRow.Answered(answer))

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Return whether an answer key is live: a row offers it and no text field has focus."""
        if action != "answer":
            return True
        screen = cast(textual_screen.Screen[Any], self)
        rows = screen.query(ApprovalRow)
        if not rows or _text_field_focused(screen.focused):
            return False
        return rows.first().offers(str(parameters[0]))


class SteerInput(widgets.TextArea):
    """The composer bar: submits on Enter, Ctrl+J inserts a newline, grows with its content.

    Its mode says what Enter does: steer a live run, resume a finished one, start
    or draft. An open approval's letters never answer while the focus is here.
    """

    ALLOW_MAXIMIZE = False

    # One style for every screen's composer; a screen adds only its placement.
    DEFAULT_CSS = f"""
    SteerInput {{
        height: auto; max-height: {_INPUT_MAX_ROWS + 2};
        border: round $primary; background: $surface;
    }}
    SteerInput:focus {{ border: round $accent; }}
    """

    BINDINGS: ClassVar = [
        # TextArea's own undo; ctrl+z is the app's Detach.
        binding.Binding("ctrl+underscore", "undo", "Undo", show=False),
    ]

    class Submitted(textual_message.Message):
        """A line the operator sent."""

        def __init__(self, text: str) -> None:
            self.text = text
            super().__init__()

    def __init__(
        self,
        *,
        workspace: WorkspaceSource | None = None,
        config_paths: tuple[pathlib.Path, ...] = (),
        session: Callable[[], pathlib.Path] | None = None,
        preset: Callable[[], str] = lambda: "",
        **kwargs: Any,
    ) -> None:
        """Build the bar.

        Args:
            workspace: Where an `@path` completes; None completes none.
            config_paths: The invocation's `--config` files.
            session: The attached directory, absent for new work.
            preset: The preset picked beside the bar, "" for none.
            **kwargs: The widget's own arguments.
        """
        super().__init__(**kwargs)
        self._workspace = workspace
        self._config_paths = config_paths
        self._session = session
        self._preset = preset

    def argument_completions(self) -> tuple[directive_completion.Fragment, list[str]] | None:
        """Return the argument under the caret and the choices matching it."""
        if self.mode == "draft":
            return None
        caret = len(self.get_text_range((0, 0), self.cursor_location))
        fragment = directive_completion.argument_fragment(self.text, caret, self.mode)
        if fragment is None:
            return None
        values = directive_completion.complete_arguments(
            fragment.kind,
            cwd=pathlib.Path.cwd(),
            config_paths=self._config_paths,
            session_dir=self._session() if self._session else None,
            preset=self._preset(),
        )
        return (fragment, fragment.matches(values)) if values else None

    def argument_hint(self) -> rich_text.Text | None:
        """Return the matching choices for the hint above the bar."""
        if not (found := self.argument_completions()):
            return None
        fragment, matches = found
        if not matches:
            return rich_text.Text(
                "no matching role or model id" if fragment.kind == "models" else "no matching ids",
                style="dim",
            )
        shown = matches[:8]
        more = (
            f"  (+{len(matches) - len(shown)} more, keep typing)"
            if len(matches) > len(shown)
            else ""
        )
        return rich_text.Text.assemble(
            (f"{fragment.kind}: ", "dim"), "  ".join(shown), (more, "dim")
        )

    def _complete_argument(self) -> bool:
        """Return whether Tab completed an argument or held an ambiguous prefix."""
        if not (found := self.argument_completions()):
            return False
        fragment, matches = found
        if not matches:
            return False
        # A role's name can sit inside the ids listed after it, so a match by prefix wins.
        typed = fragment.text.lower()
        nearest = [m for m in matches if m.lower().startswith(typed)] or matches
        value = path_completion.common_prefix(nearest)
        if len(nearest) == 1 or len(value) > len(fragment.text):
            locate = cast(textual_text_area.Document, self.document).get_location_from_index
            self.replace(value, locate(fragment.start), locate(fragment.end))
            self.move_cursor(locate(fragment.start + len(value)))
        return True

    def path_completions(self) -> path_completion.PathCompletions | None:
        """Return the files the `@path` under the caret completes to; None outside one."""
        if self._workspace is None:
            return None
        fragment = path_completion.path_fragment(self.get_text_range((0, 0), self.cursor_location))
        if fragment is None:
            return None
        try:
            root, hide = self._workspace()
        except validation.ConfigError:
            return None  # the hidden paths are unknown, so nothing is offered
        return path_completion.complete_paths(root, hide, fragment)

    def _complete_path(self, found: path_completion.PathCompletions) -> None:
        """Replace the fragment under the caret with the only match, else the shared prefix."""
        row, column = self.cursor_location
        fragment = path_completion.path_fragment(self.get_text_range((0, 0), (row, column))) or ""
        start = column - len(fragment)
        if len(found.paths) == 1 and not found.more:
            self.replace(found.paths[0] + " ", (row, start - 1), (row, column))
        elif len(found.common) > len(fragment):
            self.replace(found.common, (row, start), (row, column))

    @override
    def on_mount(self) -> None:
        """Label for the mode and size to the content."""
        self.set_mode(mode=self.mode)
        self._resize()

    policy = ""  # the session policy's short form, set once the session dir is known
    mode: ComposerMode = "steer"
    allow_empty = False  # Enter on an empty bar submits "": a seeded run needs no task
    _resumes_bare = False  # the Run menu can resume the session without a message

    def set_mode(
        self,
        *,
        mode: ComposerMode,
        context_used_percent: int | None = None,
        continue_as: str = "",
        needs_new_work: bool = False,
        refusal: str = "",
    ) -> None:
        """Relabel the bar for the session's state; a same-value write still costs a refresh.

        Args:
            mode: What Enter does.
            context_used_percent: The context-window fill, when known.
            continue_as: The fork an undone run resumes as.
            needs_new_work: The run finished green, so a bare resume has nothing to do.
            refusal: Why every resume of this session refuses; the empty bar shows it whole.
        """
        self.mode = mode
        self._resumes_bare = mode == "resume" and (
            bool(continue_as) or not (needs_new_work or refusal)
        )
        title, keys = composer_labels(
            mode, continue_as=continue_as, needs_new_work=needs_new_work, refusal=refusal
        )
        # A border title is cut at the bar's width; the placeholder wraps.
        placeholder = refusal if mode == "resume" and not continue_as else ""
        if self.placeholder != placeholder:
            self.placeholder = placeholder
            self._resize()
        ctx = f"ctx {context_used_percent}% · " if context_used_percent is not None else ""
        policy = f"{self.policy} · " if self.policy else ""
        # Border titles are markup: a bracket in a label or a model id would vanish unescaped.
        title = markup.escape(title)
        subtitle = markup.escape(f"{policy}{ctx}{keys}")
        if self.border_title != title:
            self.border_title = title
        if self.border_subtitle != subtitle:
            self.border_subtitle = subtitle

    def on_key(self, event: events.Key) -> None:
        """Submit on Enter, insert a newline on Ctrl+J, complete a command or an `@path` on Tab."""
        if event.key == keymap.TUI_SEND_KEY.lower():
            event.prevent_default()
            event.stop()
            text = self.text.strip()
            if (
                text == "/help"
                and self.mode != "draft"
                and isinstance(self.screen, screen_chrome.ScreenChrome)
            ):
                rows = steer_completion_rows(
                    "/",
                    mode=self.mode,
                    context=self.mode != "steer" or self.app.check_action("clear", ()) is True,
                )
                self.clear()
                self.screen.action_help(rows)
            elif text or self.allow_empty:
                self.post_message(self.Submitted(text))
                self.clear()
            else:
                said = "nothing to send: the message box is empty"
                if self._resumes_bare:
                    said += "\nRun menu: Resume this session needs no message"
                self.notify(said, severity="warning")
        elif event.key in ("ctrl+j", "shift+enter"):
            event.prevent_default()
            event.stop()
            self.insert("\n")
        elif event.key == "tab":
            completed = complete_steer(
                self.text,
                mode=self.mode,
                context=self.mode != "steer" or self.app.check_action("clear", ()) is True,
            )
            if completed is not None:
                event.prevent_default()
                event.stop()
                if completed != self.text:
                    self.load_text(completed)
                    self.move_cursor(self.document.end)
            elif (found := self.path_completions()) is not None and found.paths:
                event.prevent_default()
                event.stop()
                self._complete_path(found)
            elif self._complete_argument():
                event.prevent_default()
                event.stop()

    def on_text_area_changed(self, _event: widgets.TextArea.Changed) -> None:
        """Grow or shrink with the content."""
        self._resize()

    def on_resize(self, _event: events.Resize) -> None:
        """Rewrap the placeholder at the bar's new width."""
        self._resize()

    def _resize(self) -> None:
        """Set the height to the line count plus the border, only on a real change.

        An empty bar counts its placeholder's lines, wrapped at the bar's width.
        """
        lines = self.document.line_count
        if self.placeholder and self.content_size.width and not self.text:
            lines = len(content.Content.from_text(self.placeholder).wrap(self.content_size.width))
        rows = min(max(lines, 1), _INPUT_MAX_ROWS)
        height = rows + 2
        current = self.styles.height
        if current is None or current.value != height:
            self.styles.height = height


def open_history_search(
    screen: textual_screen.Screen[Any], field: SteerInput, logs_path: pathlib.Path
) -> None:
    """Pick one of the session's past messages into the composer for editing.

    The task, then every steer, read from the journal; newest first, one line
    each, repeats collapsed, the same list every surface's search shows.

    Args:
        screen: The screen the modal is pushed over.
        field: The composer to fill.
        logs_path: The session's log.
    """
    if not field.display:
        screen.notify("this view has no composer to fill", severity="warning")
        return
    recorded = transcript.operator_inputs(tail.tail_events(logs_path, follow=False))
    entries = list(dict.fromkeys(" ".join(t.split()) for t in reversed(recorded)))
    if not entries:
        screen.notify("no past messages this session yet", severity="warning")
        return

    def fill(text: str | None) -> None:
        if text:
            field.load_text(text)
            field.move_cursor(field.document.end)
            field.focus()

    screen.app.push_screen(modals.HistorySearchModal(entries), fill)


_PROMPT_INDENT = "    "


def _prompt_text(
    head: str, note: str, lines: Sequence[str], *, dim: bool = False
) -> rich_text.Text:
    """Return `? <head>: <note>` over the indented lines, the form of a prompt a run waits on."""
    if dim:
        body = rich_text.Text(f"? {head}: {note}", style="dim")
    else:
        # Spans: a style passed to Text() is the base of the whole text, the lines included.
        body = rich_text.Text.assemble(("? ", "bold yellow"), (f"{head}: {note}", "bold"))
    for line in lines:
        body.append(f"\n{_PROMPT_INDENT}{line}")
    return body


def approval_text(
    prompt: str, note: str = "approval needed", *, dim: bool = False
) -> rich_text.Text:
    """Return an approval as every view shows it: its head and the note over the command.

    Args:
        prompt: The approval's prompt.
        note: The words after the head.
        dim: Nobody can answer this one.

    Returns:
        The text, each payload line indented four spaces.
    """
    head, payload = state_types.approval_parts(prompt)
    return _prompt_text(head, note, payload.splitlines(), dim=dim)


def question_text(asked: state_types.QuestionPrompt, width: int) -> rich_text.Text:
    """Return the row for the question set a run waits on, with the key that opens it.

    Args:
        asked: The set.
        width: The columns a line of the row has.

    Returns:
        The head and the key over the first question's first line, cut to the width, and the
        count of the questions after it.
    """
    lines: list[str] = []
    if asked.questions:
        question = terminal.escape_unprintable(asked.questions[0].question).strip()
        first = rich_text.Text(question.partition("\n")[0].expandtabs(1))
        first.truncate(width - len(_PROMPT_INDENT), overflow="ellipsis")
        lines.append(first.plain)
    if more := len(asked.questions[1:]):
        lines.append(f"+{more} more")
    return _prompt_text("question waiting", "Tab from the message box opens it", lines)


class _AnswerLabel(widgets.Static, can_focus=True):
    """One answer of the row, `[key] label` or the label alone: a click, Enter or Space answers."""

    BINDINGS: ClassVar = [
        binding.Binding("enter", "answer", "Answer", show=False),
        binding.Binding("space", "answer", "Answer", show=False),
    ]

    def __init__(self, choice: keymap.Answer) -> None:
        text = choice.display_label
        if choice.key is not None:
            text = f"[{choice.key}] {text}"
        super().__init__(rich_text.Text(text), classes=f"answer-{choice.answer}")
        self.set_class(not choice.grants, "danger")
        self.answer = choice.answer

    def on_click(self) -> None:
        """Answer on a click."""
        self.post_message(ApprovalRow.Answered(self.answer))

    def action_answer(self) -> None:
        """Answer on Enter or Space."""
        self.post_message(ApprovalRow.Answered(self.answer))


class _Wrap(textual_layout.Layout):
    """Lay one-line widgets left to right, starting a line where the next would pass the edge.

    Margins are not read: each widget takes its content and gutter width.
    """

    name = "wrap"

    @override
    def arrange(
        self,
        parent: widget.Widget,
        children: list[widget.Widget],
        size: geometry.Size,
        greedy: bool = True,
    ) -> textual_layout.ArrangeResult:
        """Place each child after the last, on a new line when it would not fit.

        Args:
            parent: The container.
            children: The widgets to place, in order.
            size: The container's content size; only its width bounds a line.
            greedy: Unused: each child takes its own width.

        Returns:
            One placement per child, one row tall.
        """
        placements: list[textual_layout.WidgetPlacement] = []
        x = y = 0
        for child in children:
            width = child.get_content_width(size, parent.app.size) + child.styles.gutter.width
            if x and x + width > size.width:
                x, y = 0, y + 1
            region = geometry.Region(x, y, width, 1)
            placements.append(
                textual_layout.WidgetPlacement(
                    region, geometry.NULL_OFFSET, geometry.NULL_SPACING, child
                )
            )
            x += width
        return placements


class _Answers(containers.Container):
    """The answers in a row that wraps, so a narrow terminal cuts none and drops none."""

    DEFAULT_CSS = "_Answers { height: auto; }"
    _WRAP = _Wrap()

    @property
    @override
    def layout(self) -> textual_layout.Layout:
        """Wrap the answers; textual reads a container's layout here."""
        return self._WRAP


class ApprovalRow(containers.Vertical):
    """The open approval docked above the composer: the command, when carried, over the answers.

    Nothing here takes the focus; Tab or a click moves it in, where every answer is
    a tab stop. An answer returns focus to the composer when there is one.
    """

    DEFAULT_CSS = """
    ApprovalRow { height: auto; padding: 0 1; background: $surface; }
    ApprovalRow _AnswerLabel { width: auto; padding: 0 2 0 0; }
    ApprovalRow .answer-yes { color: ansi_green; text-style: bold; }
    ApprovalRow .answer-session { color: ansi_green; }
    ApprovalRow .answer-no { text-style: bold; }
    ApprovalRow .danger { color: $error; }
    ApprovalRow _AnswerLabel:focus { background: $primary; color: $text; text-style: bold; }
    ApprovalRow _AnswerLabel:hover { background: $primary 30%; }
    ApprovalRow .danger:hover { background: $surface; text-style: underline; }
    ApprovalRow .danger:focus { background: $surface; color: $error; text-style: bold underline; }
    """

    class Answered(textual_message.Message):
        """An answer chosen on the row."""

        def __init__(self, answer: str) -> None:
            super().__init__()
            self.answer = answer

    def __init__(
        self, *, choices: tuple[keymap.Answer, ...], prompt: str = "", policy_line: str = ""
    ) -> None:
        super().__init__()  # no fixed id: a superseded row may still be unmounting
        self._choices = choices
        self._prompt = prompt
        self.policy_line = policy_line
        self._hint = widgets.Static(classes="answer-hint")

    @override
    def compose(self) -> app.ComposeResult:
        """Yield the command, when carried, and the answers the prompt offers."""
        if self._prompt:
            yield widgets.Static(approval_text(self._prompt))
        if self.policy_line:
            yield widgets.Static(rich_text.Text(self.policy_line))
        yield _Answers(*(_AnswerLabel(e) for e in self._choices), id="approval-answers")
        yield self._hint

    def on_mount(self) -> None:
        """Keep the hint in step with the screen's focus."""
        self.watch(self.screen, "focused", self._update_hint)

    def _update_hint(self, focused: widget.Widget | None) -> None:
        hint = (
            "(Press Tab to shift focus from the message box, then the answer key; "
            "or click an answer.)"
            if _text_field_focused(focused)
            else "(Press the answer key; or click an answer.)"
        )
        self._hint.update(rich_text.Text(hint, style="dim"))

    def offers(self, answer: str) -> bool:
        """Return whether the prompt offers the answer."""
        return any(entry.answer == answer for entry in self._choices)


def deliver_answer(
    screen: textual_screen.Screen[Any],
    *,
    session_dir: pathlib.Path,
    prompt_id: str,
    answer: str,
    prompts: Any = None,
    live: bool = True,
    lost: str = ApprovalKeys.APPROVAL_LOST,
) -> str:
    """Write an approval answer and notify the screen; one owner, so every view answers alike.

    Args:
        screen: The screen to notify.
        session_dir: The dir the answer file is written under.
        prompt_id: The approval's id.
        answer: The answer word.
        prompts: The dispatcher that records the claim, when there is one.
        live: The run still takes an answer.
        lost: The notice when it does not.

    Returns:
        "allowed", "denied", "answered elsewhere", or "" for a run that no longer takes it.
    """
    if not live:
        screen.notify(lost, severity="warning")
        return ""
    if prompts is not None:
        prompts.claim(session_dir, prompt_id)
    if ipc_approvals.write_answer(session_dir, prompt_id, answer):
        entry = keymap.answer_entry(answer)
        screen.notify(f"answered: {entry.label}")
        return "allowed" if entry.grants else "denied"
    screen.notify(ipc.ANSWERED_ELSEWHERE, severity="warning")
    return "answered elsewhere"
