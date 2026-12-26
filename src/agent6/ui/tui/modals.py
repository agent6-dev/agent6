# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The TUI's modal screens: confirm, steer, question, history search and the read-only views.

Each takes a prompt and dismisses a result; the app wires the result to the file
bridge. A consequential prompt closes only by a key or a button, never a backdrop
click, so an accidental click cannot answer it.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import ClassVar, override

from rich import text as rich_text
from textual import app, binding, containers, events, screen, widgets
from textual import timer as textual_timer

from agent6 import terminal
from agent6.ui.tui import forms
from agent6.viewmodel import questions
from agent6.viewmodel.session import records as state_types

# The arrows move focus like Tab; a focused Input consumes left and right for its cursor.
_ARROW_NAV = (
    binding.Binding("down", "app.focus_next", "next", show=False),
    binding.Binding("up", "app.focus_previous", "prev", show=False),
    binding.Binding("right", "app.focus_next", "next", show=False),
    binding.Binding("left", "app.focus_previous", "prev", show=False),
)


# A modal's frame is the focused accent border: a modal always owns the focus.
class ConfirmModal(screen.ModalScreen[bool]):
    """A yes/no confirmation; focus defaults to Cancel, so an accidental Enter is safe."""

    DEFAULT_CSS = """
    ConfirmModal { align: center middle; }
    #confirm-box {
        width: 80%; max-width: 100; height: auto;
        border: round $accent; padding: 1 2; background: $surface;
    }
    #confirm-buttons { height: auto; align: center middle; margin-top: 1; }
    #confirm-buttons Button {
        margin: 0 2; min-width: 16; height: 1; border: none;
        background: transparent; color: $accent;
    }
    #confirm-buttons Button:focus { background: $primary; color: $text; text-style: bold; }
    #confirm-buttons Button.danger { color: $error; }
    #confirm-buttons Button.danger:hover { background: $surface; text-style: underline; }
    #confirm-buttons Button.danger:focus {
        background: $surface; color: $error; text-style: bold underline;
    }
    """

    BINDINGS: ClassVar = [
        *_ARROW_NAV,
        binding.Binding("n", "cancel", "No", show=True),
        binding.Binding("N", "cancel", "No", show=False),
        binding.Binding("escape", "cancel", "No", show=False),
        binding.Binding(
            "q", "cancel", "No", show=False
        ),  # the footer under a modal reads "Esc/q Back"
    ]

    def __init__(
        self, title: str, body: str, *, confirm_label: str = "Confirm", danger: bool = False
    ) -> None:
        """Create the dialog with its title, body and the confirm button's label."""
        super().__init__()
        self._title = title
        self._body = body
        self._confirm_label = confirm_label
        self._danger = danger

    @override
    def compose(self) -> app.ComposeResult:
        """Lay out the dialog.

        Yields:
            The text and the two buttons.
        """
        with containers.Container(id="confirm-box"):
            text = rich_text.Text()
            text.append(f"{self._title}\n\n", style="bold")
            text.append(self._body)  # never parsed as markup
            yield widgets.Static(text)
            with containers.Horizontal(id="confirm-buttons"):
                yield widgets.Button(
                    self._confirm_label,
                    id="yes",
                    variant="success",
                    classes="danger" if self._danger else None,
                )
                yield widgets.Button("Cancel (n)", id="no", variant="error")

    def on_mount(self) -> None:
        """Focus Cancel."""
        self.query_one("#no", widgets.Button).focus()

    def on_button_pressed(self, event: widgets.Button.Pressed) -> None:
        """Dismiss with the button's answer."""
        self.dismiss(event.button.id == "yes")

    def action_cancel(self) -> None:
        """Dismiss with no."""
        self.dismiss(False)


class MergeModal(screen.ModalScreen["tuple[str, ...] | None"]):
    """A merge confirmation with a field for each commit's title; focus defaults to Cancel.

    The result is the title of each commit, "" where it keeps its own; an empty tuple when
    none changed; None when cancelled. Enter in a field merges nothing. For a merge that cannot
    happen the dialog says why, and Cancel is its one button.
    """

    DEFAULT_CSS = """
    MergeModal { align: center middle; }
    #merge-box {
        width: 80%; max-width: 100; height: auto;
        border: round $accent; padding: 1 2; background: $surface;
    }
    #merge-box Label { margin-top: 1; color: $text-muted; }
    #merge-box Input { height: 1; padding: 0 1; border: none; background: $panel; }
    #merge-box Input:focus { border: none; background: $primary 25%; }
    /* The text and the fields scroll; the buttons stay in view under them. */
    #merge-scroll { height: auto; max-height: 70vh; }
    #merge-buttons { height: auto; align: center middle; margin-top: 1; }
    #merge-buttons Button {
        margin: 0 2; min-width: 16; height: 1; border: none;
        background: transparent; color: $accent;
    }
    #merge-buttons Button:focus { background: $primary; color: $text; text-style: bold; }
    """

    # Never a field, not even until the dialog has mounted.
    AUTO_FOCUS = "#no"
    # Inside a field each letter is text, and left and right move its cursor.
    BINDINGS: ClassVar = [
        *_ARROW_NAV,
        binding.Binding("n", "cancel", "No", show=True),
        binding.Binding("N", "cancel", "No", show=False),
        binding.Binding("escape", "cancel", "No", show=False),
        binding.Binding("q", "cancel", "No", show=False),
    ]

    def __init__(self, title: str, body: str, titles: Sequence[str | None] | None) -> None:
        """Create the dialog.

        Args:
            title: The question, or that the merge cannot happen.
            body: What the merge does, or why it cannot happen.
            titles: The title of each commit it writes, None where a model writes it; None in
                place of them all for a merge that cannot happen.
        """
        super().__init__()
        self._title = title
        self._body = body
        self._titles = titles or ()
        self._offered = titles is not None

    @override
    def compose(self) -> app.ComposeResult:
        """Lay out the dialog.

        Yields:
            The text, a labelled field for each title and the buttons.
        """
        one = len(self._titles) == 1
        with containers.Container(id="merge-box"):
            with containers.VerticalScroll(id="merge-scroll", can_focus=False):
                text = rich_text.Text()
                text.append(f"{self._title}\n\n", style="bold")
                text.append(self._body)  # never parsed as markup
                yield widgets.Static(text)
                if None in self._titles:
                    what = "the title" if one else "each title"
                    yield widgets.Label(f"The model writes {what} at the merge.")
                for number, title in enumerate(self._titles, 1):
                    yield widgets.Label("Commit title" if one else f"Commit title {number}")
                    yield widgets.Input(title or "", select_on_focus=False)
            with containers.Horizontal(id="merge-buttons"):
                if self._offered:
                    yield widgets.Button("Merge", id="yes", variant="success")
                yield widgets.Button("Cancel (n)", id="no", variant="error")

    def on_button_pressed(self, event: widgets.Button.Pressed) -> None:
        """Dismiss with the changed titles, or with None on Cancel."""
        if event.button.id != "yes":
            self.dismiss(None)
            return
        typed = [field.value for field in self.query(widgets.Input)]
        changed = tuple(
            value if value.strip() and value != own else ""
            for value, own in zip(typed, self._titles, strict=True)
        )
        self.dismiss(changed if any(changed) else ())

    def action_cancel(self) -> None:
        """Dismiss without a merge."""
        self.dismiss(None)


class SteerModal(screen.ModalScreen[str]):
    """Steer the run with a multi-line instruction, or continue as is.

    The result is the instruction, or "" to continue; the dialog never stops the run.
    """

    DEFAULT_CSS = """
    SteerModal { align: center middle; }
    #steer-box {
        width: 80%; max-width: 100; height: auto;
        border: round $accent; padding: 1 2; background: $surface;
    }
    #steer-input { height: 8; margin-top: 1; border: round $primary; background: $surface; }
    #steer-buttons { height: auto; align: center middle; margin-top: 1; }
    #steer-buttons Button {
        margin: 0 2; min-width: 16; height: 1; border: none;
        background: transparent; color: $accent;
    }
    #steer-buttons Button:focus { background: $primary; color: $text; text-style: bold; }
    """

    BINDINGS: ClassVar = [
        *_ARROW_NAV,
        binding.Binding("ctrl+s", "send", "Send", show=False),
        binding.Binding("escape", "cont", "Continue", show=False),
        binding.Binding(
            "ctrl+underscore", "undo_text", "Undo", show=False
        ),  # the composer's undo key
    ]

    @override
    def compose(self) -> app.ComposeResult:
        """Lay out the dialog.

        Yields:
            The text, the input and the two buttons.
        """
        with containers.Container(id="steer-box"):
            body = rich_text.Text()
            body.append("Steer this session\n\n", style="bold")
            body.append("Type an instruction (multi-line).")
            yield widgets.Static(body)
            yield widgets.TextArea(id="steer-input", soft_wrap=True)
            with containers.Horizontal(id="steer-buttons"):
                yield widgets.Button("Send (Ctrl+S)", id="send", variant="primary")
                yield widgets.Button("Continue", id="continue", variant="success")

    def on_mount(self) -> None:
        """Focus the input."""
        self.query_one("#steer-input", widgets.TextArea).focus()

    def _text(self) -> str:
        """Return the typed instruction, stripped."""
        return self.query_one("#steer-input", widgets.TextArea).text.strip()

    def on_button_pressed(self, event: widgets.Button.Pressed) -> None:
        """Send or continue, by the button."""
        self.dismiss(self._text() if event.button.id == "send" else "")

    def action_send(self) -> None:
        """Dismiss with the instruction."""
        self.dismiss(self._text())

    def action_cont(self) -> None:
        """Dismiss with continue."""
        self.dismiss("")

    def action_undo_text(self) -> None:
        """Undo the last edit."""
        self.query_one("#steer-input", widgets.TextArea).undo()


class ToolCallDetailModal(screen.ModalScreen[None]):
    """Show the recorded argument preview and result summary for one call."""

    DEFAULT_CSS = """
    ToolCallDetailModal { align: center middle; }
    #toolcall-box {
        width: 90%; max-width: 120; height: auto; max-height: 85%;
        border: round $accent; padding: 1 2; background: $surface;
    }
    #toolcall-box .tc-label { color: $accent; text-style: bold; margin-top: 1; }
    #toolcall-box TextArea {
        height: auto; max-height: 24; border: none; background: $surface;
    }
    /* No caret: it would read as an editable field. */
    #toolcall-box TextArea .text-area--cursor { background: transparent; color: $foreground; }
    """

    BINDINGS: ClassVar = [
        binding.Binding(
            "escape", "close", "Close", show=True
        ),  # the one key the text area never swallows
        binding.Binding("enter", "close", "Close", show=False),
        binding.Binding("q", "close", "Close", show=False),
    ]

    def __init__(self, name: str, ok: bool | None, args: str, summary: str) -> None:
        """Create the view for a tool call's name, verdict, args and summary."""
        super().__init__()
        self._tool_name = name
        self._ok = ok
        self._args = args or "(no args)"
        self._summary = summary or "(no summary)"

    @override
    def compose(self) -> app.ComposeResult:
        """Lay out the view.

        Yields:
            The header, then the args and the summary, each labelled.
        """
        status = "… in flight" if self._ok is None else ("✓ ok" if self._ok else "✗ failed")
        with containers.Vertical(id="toolcall-box"):
            header = rich_text.Text()
            header.append(self._tool_name, style="bold")
            header.append(f"   {status}", style="dim")
            yield widgets.Static(header)
            yield widgets.Static("args", classes="tc-label")
            yield widgets.TextArea(self._args, read_only=True, soft_wrap=True, id="tc-args")
            yield widgets.Static("summary", classes="tc-label")
            yield widgets.TextArea(self._summary, read_only=True, soft_wrap=True, id="tc-summary")

    def on_mount(self) -> None:
        """Focus the args, so the page keys scroll them at once."""
        self.query_one("#tc-args", widgets.TextArea).focus()

    def on_click(self, event: events.Click) -> None:
        """Close on a click outside the box."""
        if event.widget is self:
            self.dismiss(None)

    def action_close(self) -> None:
        """Close."""
        self.dismiss(None)


class TextModal(screen.ModalScreen[None]):
    """A titled read-only text view, selectable; Esc or the backdrop closes."""

    DEFAULT_CSS = """
    TextModal { align: center middle; }
    #text-box {
        width: 90%; max-width: 120; height: auto; max-height: 85%;
        border: round $accent; padding: 1 2; background: $surface;
    }
    #text-box TextArea {
        height: auto; max-height: 32; border: none; background: $surface;
    }
    /* No caret: it would read as an editable field. */
    #text-box TextArea .text-area--cursor { background: transparent; color: $foreground; }
    """

    BINDINGS: ClassVar = [
        binding.Binding("escape", "close", "Close", show=True),
        binding.Binding("q", "close", "Close", show=False),
    ]

    def __init__(self, title: str, text: str) -> None:
        """Create the view for a title and its text."""
        super().__init__()
        self._title = title
        self._text = text

    @override
    def compose(self) -> app.ComposeResult:
        """Lay out the view.

        Yields:
            The title and the text.
        """
        with containers.Vertical(id="text-box"):
            yield widgets.Static(rich_text.Text(self._title, style="bold"))
            yield widgets.TextArea(self._text, read_only=True, soft_wrap=True, id="text-view")

    def on_mount(self) -> None:
        """Focus the text."""
        self.query_one("#text-view", widgets.TextArea).focus()

    def on_click(self, event: events.Click) -> None:
        """Close on a click outside the box."""
        if event.widget is self:
            self.dismiss(None)

    def action_close(self) -> None:
        """Close."""
        self.dismiss(None)


class TextInputModal(screen.ModalScreen[str | None]):
    """A one-line text prompt; Enter submits the text, Esc dismisses with None."""

    DEFAULT_CSS = """
    TextInputModal { align: center middle; }
    #ti-box {
        width: 80%; max-width: 100; height: auto;
        border: round $accent; padding: 1 2; background: $surface;
    }
    #ti-input { margin-top: 1; }
    """

    BINDINGS: ClassVar = [binding.Binding("escape", "cancel", "Cancel", show=False)]

    def __init__(self, title: str, placeholder: str = "") -> None:
        """Create the prompt with its title and the input's placeholder."""
        super().__init__()
        self._title = title
        self._placeholder = placeholder

    @override
    def compose(self) -> app.ComposeResult:
        """Lay out the prompt.

        Yields:
            The title and the input.
        """
        with containers.Container(id="ti-box"):
            yield widgets.Static(rich_text.Text(self._title, style="bold"))
            yield widgets.Input(placeholder=self._placeholder, id="ti-input")

    def on_mount(self) -> None:
        """Focus the input."""
        self.query_one("#ti-input", widgets.Input).focus()

    def on_input_submitted(self, event: widgets.Input.Submitted) -> None:
        """Dismiss with the text."""
        self.dismiss(event.value)

    def action_cancel(self) -> None:
        """Dismiss with None."""
        self.dismiss(None)


class HistorySearchModal(screen.ModalScreen[str | None]):
    """Pick one of the session's past messages to edit and resend.

    Enter keeps the highlighted match, or the typed text when none is; Esc or the
    backdrop cancels, since a pick is not consequential: sending still takes Enter
    in the composer.
    """

    DEFAULT_CSS = """
    HistorySearchModal { align: center middle; }
    #hs-box {
        width: 80%; max-width: 100; height: auto;
        border: round $accent; padding: 1 2; background: $surface;
    }
    #hs-field { margin-top: 1; }
    #hs-hint { margin-top: 1; color: $text-muted; }
    """

    BINDINGS: ClassVar = [
        binding.Binding("escape", "cancel", "Cancel", show=False),
        binding.Binding("enter", "submit", "Use", show=False),
    ]

    def __init__(self, entries: list[str]) -> None:
        """Create the search over the past messages."""
        super().__init__()
        self._entries = entries

    @override
    def compose(self) -> app.ComposeResult:
        """Lay out the search.

        Yields:
            The title, the typeahead field and the hint.
        """
        with containers.Container(id="hs-box"):
            yield widgets.Static(rich_text.Text("Search past messages", style="bold"))
            yield forms.TypeaheadField("", self._entries, id="hs-field")
            yield widgets.Static(
                "↑↓ highlight · Enter fills the composer · Esc closes", id="hs-hint"
            )

    def on_mount(self) -> None:
        """Focus the field."""
        self.query_one("#hs-field", forms.TypeaheadField).focus()

    def on_click(self, event: events.Click) -> None:
        """Cancel on a click outside the box."""
        if event.widget is self:
            self.dismiss(None)

    def action_submit(self) -> None:
        """Dismiss with the field's value, or None when empty."""
        self.dismiss(self.query_one("#hs-field", forms.TypeaheadField).value or None)

    def action_cancel(self) -> None:
        """Dismiss with None."""
        self.dismiss(None)


class QuestionModal(screen.ModalScreen["tuple[str, ...] | None"]):
    """An `ask_user` prompt: related questions answered together and sent at once.

    Each question has an answer field its option buttons fill, filled from the set's draft.
    A change saves the draft after a short pause; Esc saves it at once and closes, leaving
    the set pending. Send returns the answers aligned to the questions; a Send with every
    field empty asks first, and Enter with every field empty does nothing. Once another surface
    answers, Esc and Send close the dialog and nothing else does.
    """

    DEFAULT_CSS = """
    QuestionModal { align: center middle; }
    #question-box {
        width: 80%; max-width: 100; height: auto; max-height: 90%;
        border: round $accent; padding: 1 2; background: $surface;
    }
    .q-text { margin-top: 1; text-style: bold; }
    .q-opts { margin-top: 1; }
    #question-box .q-opts Button {
        width: auto; min-width: 0; max-width: 100%; height: auto; padding: 0 1;
        background: $panel; color: $foreground; text-style: none;
    }
    #question-box .q-opts Button:hover { background: $primary 30%; }
    #question-box .q-opts Button:focus { background: $primary; color: $text; text-style: bold; }
    #question-box .q-ans {
        height: 1; margin-top: 1; padding: 0 1; border: none; background: $panel;
    }
    #question-box .q-ans:focus { border: none; background: $primary 25%; }
    #question-box #question-submit {
        width: auto; min-width: 0; height: 1; margin-top: 1; padding: 0 2;
        background: transparent; color: $accent;
    }
    #question-box #question-submit:hover { background: $primary 30%; }
    #question-box #question-submit:focus { background: $primary; color: $text; text-style: bold; }
    #question-hint { margin-top: 1; color: $text-muted; }
    #question-closed { display: none; }
    QuestionModal.-answered #question-hint { display: none; }
    QuestionModal.-answered #question-box > #question-closed { display: block; dock: bottom; }
    QuestionModal.-answered.-empty #question-box > * { display: none; }
    QuestionModal.-answered.-empty #question-box > #question-closed { display: block; dock: none; }
    """

    BINDINGS: ClassVar = [
        *_ARROW_NAV,
        binding.Binding("ctrl+s", "submit", "Send", show=False),
        binding.Binding("escape", "keep_draft", "Keep draft", show=False),
    ]
    # How long the fields rest before a change is saved as the draft.
    DRAFT_PAUSE_S: ClassVar = 0.5

    def __init__(
        self,
        question_id: str,
        questions: tuple[state_types.Question, ...],
        *,
        from_harness: bool = False,
        queued: bool = False,
        live: bool = True,
        parent_answers: bool = False,
        draft: tuple[str, ...] = (),
        save_draft: Callable[[tuple[str, ...]], None] | None = None,
    ) -> None:
        """Create the prompt for a question id and its questions.

        Args:
            question_id: The prompt's id.
            questions: The questions.
            from_harness: Whether agent6 itself asked.
            queued: Whether the answer waits for a turn or a resume.
            live: Whether the run can read the answer without a resume.
            parent_answers: Whether the model of the run's parent can answer too.
            draft: The set's draft, one entry per question, or empty.
            save_draft: Saves the fields as the set's draft; None keeps no draft.
        """
        super().__init__()
        self.question_id = question_id
        self.questions = questions
        self.from_harness = from_harness
        self.queued = queued
        self.live = live
        self.parent_answers = parent_answers
        # Two options can look identical once escaped. Keep the original until the field is edited.
        self._originals = (
            {f"ans-{i}": value for i, value in enumerate(draft)}
            if len(draft) == len(questions)
            else {}
        )
        self._save_draft = save_draft
        self._draft_timer: textual_timer.Timer | None = None
        # What the closed dialog says; "" while its set takes an answer.
        self.closed_by = ""

    def mark_answered_elsewhere(self, said: str) -> None:
        """Close the form: typed text stays, read-only, and an empty form shows only the notice.

        The dialog stays open, so the next keystroke never reaches the screen beneath it.

        Args:
            said: The notice: that somebody answered, and the parent where its model did.
        """
        self._stop_draft_timer()
        self._save_draft = None
        self.closed_by = said
        for notice in self.query("#question-closed").results(widgets.Static):
            notice.update(said)
        self.set_class(not any(self._fields()), "-empty")
        self.add_class("-answered")
        for field in self.query(widgets.Input):
            # Every edit of an Input passes `restrict`; an empty pattern would allow them all.
            field.restrict = f"(?:{re.escape(field.value)})"
        focused = self.focused.id or "" if self.focused else ""
        if focused.startswith("opt-"):  # disabling the focused button drops the focus
            self.query_one(f"#ans-{focused.split('-')[1]}", widgets.Input).focus()
        self.query(".q-opts Button").set(disabled=True)

    @override
    def compose(self) -> app.ComposeResult:
        """Lay out the prompt.

        Yields:
            The header, then per question its text, its option chips and its answer
            field, then Submit and the hint.
        """
        multi = len(self.questions) > 1
        with containers.VerticalScroll(id="question-box", can_focus=False):
            head = rich_text.Text()
            head.append(
                "agent6 is asking" if self.from_harness else "The agent is asking", style="bold"
            )
            notes: list[str] = []
            if self.queued:
                notes.append(
                    "queued: the session went on; it reads the answer at its next turn"
                    if self.live
                    else questions.ENDED_NOTE
                )
            if self.parent_answers:
                notes.append(questions.PARENT_NOTE)
            head.append(f" ({'; '.join(notes)}):" if notes else ":")
            yield widgets.Static(head)
            for qi, q in enumerate(self.questions):
                body = rich_text.Text()
                if multi:
                    body.append(f"{qi + 1}. ", style="bold")
                body.append(terminal.escape_unprintable(q.question))  # never parsed as markup
                yield widgets.Static(body, classes="q-text")
                if q.options:
                    # Text labels, so an option holding brackets is not parsed as markup.
                    with containers.VerticalGroup(classes="q-opts"):
                        for oi, opt in enumerate(q.options):
                            yield widgets.Button(
                                rich_text.Text(terminal.escape_unprintable(opt)),
                                id=f"opt-{qi}-{oi}",
                                compact=True,
                            )
                pick = "pick above or " if q.options else ""
                yield widgets.Input(
                    terminal.escape_unprintable(self._originals.get(f"ans-{qi}", "")),
                    placeholder=f"{pick}type an answer",
                    id=f"ans-{qi}",
                    classes="q-ans",
                )
            yield widgets.Button("Send (ctrl+s)", id="question-submit", compact=True)
            yield widgets.Static(id="question-hint")
            yield widgets.Static(self.closed_by, id="question-closed")

    def on_mount(self) -> None:
        """Focus the first answer field, leaving its question in view."""
        self.query_one("#ans-0", widgets.Input).focus(scroll_visible=False)
        self.watch(self, "focused", self._update_hint)

    def _update_hint(self) -> None:
        """Say what Enter does in the focused field; on a button, its label says it."""
        enter = ""
        if isinstance(self.focused, widgets.Input):
            if self.focused.id != f"ans-{len(self.questions) - 1}":
                enter = "Enter next field · "
            elif any(text.strip() for text in self._fields()):
                enter = "Enter sends · "
        self.query_one("#question-hint", widgets.Static).update(f"{enter}Esc keep as draft")

    def on_button_pressed(self, event: widgets.Button.Pressed) -> None:
        """Submit, or fill a question's field with the pressed option."""
        bid = event.button.id or ""
        if bid == "question-submit":
            self.action_submit()
        elif bid.startswith("opt-"):
            _, qi, oi = bid.split("-")
            option = self.questions[int(qi)].options[int(oi)]
            key = f"ans-{qi}"
            self._originals[key] = option
            field = self.query_one(f"#{key}", widgets.Input)
            shown = terminal.escape_unprintable(option)
            if field.value == shown:
                self._schedule_draft()  # no Input.Changed for identical labels
            else:
                field.value = shown

    def on_input_changed(self, event: widgets.Input.Changed) -> None:
        """Show the field being typed in, and save the draft after `DRAFT_PAUSE_S` of rest."""
        if event.input.has_focus:
            event.input.scroll_visible(animate=False)  # it can open below the edge
        key = event.input.id or ""
        original = self._originals.get(key)
        if original is not None and event.value != terminal.escape_unprintable(original):
            del self._originals[key]
        self._update_hint()
        self._schedule_draft()

    def _schedule_draft(self) -> None:
        """Save the new answer after the last change."""
        if self._save_draft is None:
            return
        self._stop_draft_timer()
        self._draft_timer = self.set_timer(self.DRAFT_PAUSE_S, self._keep_draft)

    def _fields(self) -> tuple[str, ...]:
        """Return each original pick or draft until edited, then the text as typed."""
        return tuple(
            self._originals.get(field.id or "", field.value) for field in self.query(widgets.Input)
        )

    def _keep_draft(self) -> None:
        """Save the fields as the set's draft."""
        self._draft_timer = None
        if self._save_draft is not None:
            self._save_draft(self._fields())

    def _stop_draft_timer(self) -> None:
        """Cancel a pending draft save."""
        if self._draft_timer is not None:
            self._draft_timer.stop()
            self._draft_timer = None

    def on_input_submitted(self, event: widgets.Input.Submitted) -> None:
        """Advance to the next field on Enter, or send from the last one unless all are empty.

        Args:
            event: The Enter in an answer field.
        """
        idx = int((event.input.id or "ans-0").removeprefix("ans-"))
        if idx + 1 < len(self.questions):
            self.query_one(f"#ans-{idx + 1}", widgets.Input).focus(scroll_visible=False)
            self.query(".q-text")[idx + 1].scroll_visible(animate=False, top=True)
        elif not self.closed_by and any(field.strip() for field in self._fields()):
            self.action_submit()

    def action_submit(self) -> None:
        """Send: dismiss with every answer, stripped; an all-empty Send asks first."""
        if self.closed_by:
            self.dismiss(None)
            return
        answers = tuple(field.strip() for field in self._fields())
        if not any(answers):
            self._confirm_empty()
            return
        self._stop_draft_timer()
        self.dismiss(answers)

    def action_keep_draft(self) -> None:
        """Save the fields as the draft now and close; the set stays pending."""
        self._stop_draft_timer()
        self._keep_draft()
        self.dismiss(None)

    def _confirm_empty(self) -> None:
        """Ask before the agent gets an empty answer to every question."""
        many = len(self.questions) > 1

        def skip(yes: bool | None) -> None:
            if yes and self.is_active and not self.closed_by:
                self._stop_draft_timer()
                self.dismiss(tuple("" for _ in self.questions))

        self.app.push_screen(
            ConfirmModal(
                "Skip these questions?" if many else "Skip this question?",
                "The agent gets empty answers. agent6 cannot take them back."
                if many
                else "The agent gets an empty answer. agent6 cannot take it back.",
                confirm_label="Skip",
                danger=True,
            ),
            skip,
        )
