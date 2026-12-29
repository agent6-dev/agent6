# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Headless drive of the textual dashboard via textual's run_test Pilot.

textual ships in the base install, so these run in CI. They cover what only a human could
check otherwise: streamed reasoning and markup-hostile model output render without crashing,
the approval is keyboard-answerable, and the steer composer writes the right bridge file.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import pathlib
import re
import time
from typing import Any

import pytest
from rich import text as rich_text
from textual import app as textual_app
from textual import screen as textual_screen
from textual import widgets

from agent6.app import stop as app_stop
from agent6.sessions import ipc, ipc_questions, ipc_steer, manifest, process
from agent6.ui import spawn
from agent6.ui.tui import app as tui_app
from agent6.ui.tui import composer, dashboard_header, modals, prompts
from agent6.viewmodel.session import records as state_types
from agent6.viewmodel.session import state
from tests.tui import waits


def _ev(**fields: Any) -> dict[str, object]:
    return dict(fields)


def _screen_is(app: tui_app.Agent6TUI, name: str) -> bool:
    """`app.screen` raising on a transiently empty stack reads as "not yet", never an error."""
    try:
        current = app.screen
    except textual_app.ScreenStackError:
        return False
    return current is getattr(app, name)


async def _show_dashboard(pilot: Any) -> None:
    """Open on the conversation, then flip to the dashboard and wait for it to be on top.

    Startup pushes the screens asynchronously; a Ctrl+D fired early types into the wrong screen.
    """
    app = pilot.app
    await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")
    await pilot.press("ctrl+d")
    await waits.wait_for(pilot, lambda: _screen_is(app, "_dash"), "the dashboard screen")


async def _settle_focus(pilot: Any, widget: Any) -> None:
    """Wait for a deferred focus() (Widget.focus defers via call_later) to land."""
    await waits.wait_for(pilot, lambda: pilot.app.focused is widget, f"focus on {widget}")


class _ModalHost(textual_app.App[None]):
    def __init__(self, modal: textual_screen.ModalScreen[Any]) -> None:
        super().__init__()
        self.modal = modal
        self.results: list[object] = []

    def on_mount(self) -> None:
        self.push_screen(self.modal, self.results.append)


def test_question_modal_digit_in_freetext_is_not_hijacked() -> None:
    """A digit typed into an answer field is plain text; an option button fills its field.

    The multi-question modal has no digit quick-select; ctrl+s submits the answers as a tuple.
    """
    result: dict[str, tuple[str, ...] | None] = {}

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(
                modals.QuestionModal(
                    "q1", (state_types.Question(question="pick?", options=("alpha", "beta")),)
                ),
                lambda v: result.__setitem__("v", v),
            )

    async def scenario() -> None:
        app = _Host()
        async with app.run_test() as pilot:
            await pilot.pause()
            modal = app.screen
            assert isinstance(modal, modals.QuestionModal)
            modal.query_one("#ans-0", widgets.Input).focus()
            await pilot.pause()
            await pilot.press("2")  # a digit is text, not an option pick
            await pilot.pause()
            assert isinstance(app.screen, modals.QuestionModal)  # still open (no digit-select)
            assert "v" not in result
            assert modal.query_one("#ans-0", widgets.Input).value == "2"  # digit typed as text
            # An option button fills that question's field; it does not dismiss.
            modal.query_one("#opt-0-0", widgets.Button).press()
            await pilot.pause()
            assert isinstance(app.screen, modals.QuestionModal)  # still open (fill, not submit)
            assert (
                modal.query_one("#ans-0", widgets.Input).value == "alpha"
            )  # filled from the option
            await pilot.press("ctrl+s")  # submit collects the answers
            await pilot.pause()
            assert result.get("v") == ("alpha",)  # tuple of answers, aligned to questions

    asyncio.run(scenario())


def test_a_question_without_options_asks_only_for_typed_text() -> None:
    """A question with no options read "pick above or type an answer", with nothing above."""

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(
                modals.QuestionModal(
                    "q1",
                    (
                        state_types.Question(question="Which port?", options=("8080", "9090")),
                        state_types.Question(question="Anything else?"),
                    ),
                )
            )

    async def scenario() -> None:
        app = _Host()
        async with app.run_test() as pilot:
            await pilot.pause()
            modal = app.screen
            assert isinstance(modal, modals.QuestionModal)
            fields = [modal.query_one(f"#ans-{i}", widgets.Input).placeholder for i in (0, 1)]
            assert fields == ["pick above or type an answer", "type an answer"]

    asyncio.run(scenario())


def test_diff_colors_content_with_header_like_prefixes(tmp_path: pathlib.Path) -> None:
    """Added and removed content stays colored when its text begins with a file header."""
    (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await _show_dashboard(pilot)
            app._handle_event(
                _ev(
                    type="diff.updated",
                    patch="--- a/file\n+++ b/file\n@@ -1 +1 @@\n----old\n++++new",
                )
            )
            app._tick()
            await pilot.pause()
            content = app._dash.query_one("#diff-body", widgets.Static).content
            assert isinstance(content, rich_text.Text)
            assert content.plain.startswith("--- a/file\n")
            removed_style = content.get_style_at_offset(app.console, content.plain.index("----old"))
            added_style = content.get_style_at_offset(app.console, content.plain.index("++++new"))
            assert str(removed_style) == "red"
            assert str(added_style) == "green"

    asyncio.run(scenario())


def test_modal_arrow_keys_move_focus() -> None:
    """Arrow keys move focus in a modal like Tab (the app.focus_next fix).

    Tested on the button-only confirm dialog, where no text field consumes the arrows.
    """

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(modals.ConfirmModal("Confirm", "Proceed?"), lambda _v: None)

    async def scenario() -> None:
        app = _Host()
        async with app.run_test() as pilot:
            await pilot.pause()
            modal = app.screen
            assert isinstance(modal, modals.ConfirmModal)
            first = modal.focused
            assert isinstance(first, widgets.Button)
            await pilot.press("right")  # arrow moves focus to the other button
            await pilot.pause()
            assert isinstance(modal.focused, widgets.Button) and modal.focused is not first
            await pilot.press("left")  # and back
            await pilot.pause()
            assert modal.focused is first

    asyncio.run(scenario())


def test_only_the_question_button_names_the_send_key() -> None:
    """Even a multi-question form shows its send shortcut just once."""

    async def scenario() -> None:
        modal = modals.QuestionModal(
            "q", tuple(state_types.Question(question=q) for q in ("A?", "B?"))
        )
        app = _ModalHost(modal)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            rendered = "\n".join(line.text for line in app.screen._compositor.render_strips())
            assert rendered.lower().count("ctrl+s") == 1
            assert "Enter" in rendered and "Esc" in rendered

    asyncio.run(scenario())


def test_consequential_modal_buttons_name_their_answers() -> None:
    async def labels(modal: textual_screen.ModalScreen[Any]) -> list[str]:
        app = _ModalHost(modal)
        async with app.run_test() as pilot:
            await pilot.pause()
            return [str(button.label) for button in modal.query(widgets.Button)]

    async def scenario() -> None:
        assert await labels(modals.ConfirmModal("Confirm", "Proceed?", confirm_label="Delete")) == [
            "Delete",
            "Cancel (n)",
        ]
        assert await labels(modals.SteerModal()) == ["Send (Ctrl+S)", "Continue"]
        assert await labels(
            modals.QuestionModal(
                "q",
                (state_types.Question(question="Choose one", options=("literal [one]", "two")),),
            )
        ) == ["literal [one]", "two", "Send (ctrl+s)"]

    asyncio.run(scenario())


def test_question_choices_fit_the_modal_at_80_columns() -> None:
    """A later choice must be readable and clickable even after two long labels."""
    options = ("Use the existing 設計 notes", "Write a separate migration guide", "Keep [both]")
    question = state_types.Question(question="What should the change include?", options=options)
    app = _ModalHost(modals.QuestionModal("q", (question,)))

    async def scenario() -> None:
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            drawn = "\n".join(line.text for line in app.screen._compositor.render_strips())
            assert all(label in drawn for label in options)
            assert await pilot.click("#opt-0-2")
            await pilot.press("ctrl+s")
            assert app.results == [("Keep [both]",)]

    asyncio.run(scenario())


@pytest.mark.parametrize("count", [1, 2])
def test_the_question_hint_says_what_enter_does_in_the_focused_field(count: int) -> None:
    """The hint read `Enter next field` in the last field, where Enter sends the answers."""
    asked = state_types.Question(question="Which DB?", options=("SQLite", "DuckDB"))
    modal = modals.QuestionModal("q", (asked,) * count)
    host = _ModalHost(modal)

    async def hinted(pilot: Any, text: str) -> None:
        hint = modal.query_one("#question-hint", widgets.Static)
        await waits.wait_for(pilot, lambda: str(hint.content) == text, f"the hint {text!r}")

    async def scenario() -> None:
        async with host.run_test(size=(80, 40)) as pilot:
            await waits.mounted(pilot, modals.QuestionModal)
            if count > 1:
                await hinted(pilot, "Enter next field · Esc keep as draft")
                await pilot.press("enter")
            await hinted(pilot, "Esc keep as draft")  # nothing to send: Enter does nothing
            await pilot.press("enter", "x")
            await hinted(pilot, "Enter sends · Esc keep as draft")
            await pilot.press("up")  # a choice: its label says what Enter takes
            assert isinstance(modal.focused, widgets.Button)
            await hinted(pilot, "Esc keep as draft")
            await pilot.press("down", "enter")
            await waits.wait_for(pilot, lambda: bool(host.results), "the answers")
            assert host.results == [("",) * (count - 1) + ("x",)]

    asyncio.run(scenario())


@pytest.mark.parametrize("draft", [(), ("", "later")])
def test_a_question_dialog_shows_the_question_it_asks(draft: tuple[str, ...]) -> None:
    """At 80x24 the dialog opened on its choices: the focused field scrolled the question away.

    Enter hid the next question the same way. A field below the edge shows once it is typed in.
    """
    options = tuple(f"choice {n}" for n in range(1, 15))
    asked = tuple(
        state_types.Question(question=f"{name}: what should it include?", options=options)
        for name in ("First", "Second")
    )
    modal = modals.QuestionModal("q", asked, draft=draft)
    host = _ModalHost(modal)

    def drawn() -> str:
        return "\n".join(line.text for line in modal._compositor.render_strips())

    async def scenario() -> None:
        async with host.run_test(size=(80, 24)) as pilot:
            await waits.wait_for(pilot, lambda: isinstance(modal.focused, widgets.Input), "focus")
            await pilot.pause()
            assert "The agent is asking:" in drawn() and "1. First: what" in drawn()
            await pilot.press("o", "n", "e")
            await waits.wait_for(pilot, lambda: " one " in drawn(), "the typed answer")
            await pilot.press("enter")
            await waits.wait_for(pilot, lambda: "2. Second: what" in drawn(), "the next question")
            assert modal.focused is modal.query_one("#ans-1")

    asyncio.run(scenario())


@pytest.mark.parametrize("danger", [False, True])
@pytest.mark.parametrize("key", ["y", "Y"])
def test_stray_letter_leaves_cancel_focused(danger: bool, key: str) -> None:
    """Neither case of y can confirm while Cancel has focus."""
    modal = modals.ConfirmModal("Confirm", "Proceed?", danger=danger)
    host = _ModalHost(modal)

    async def scenario() -> None:
        async with host.run_test() as pilot:
            await pilot.pause()
            cancel = modal.query_one("#no")
            assert host.focused is cancel
            await pilot.press(key)
            assert host.results == [] and host.focused is cancel
            await pilot.press("enter")
            assert host.results == [False]

    asyncio.run(scenario())


@pytest.mark.parametrize("mouse", [False, True])
def test_confirm_button_accepts_keyboard_and_mouse(mouse: bool) -> None:
    """The affirmative button works without a shortcut."""
    host = _ModalHost(modals.ConfirmModal("Confirm", "Proceed?", danger=True))

    async def scenario() -> None:
        async with host.run_test() as pilot:
            await pilot.pause()
            if mouse:
                assert await pilot.click("#yes")
            else:
                await pilot.press("left", "enter")
            assert host.results == [True]

    asyncio.run(scenario())


def test_each_consequential_modal_delivers_one_result() -> None:
    async def scenario() -> None:
        confirmation = _ModalHost(modals.ConfirmModal("Confirm", "Proceed?"))
        async with confirmation.run_test() as pilot:
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            assert confirmation.results == [False]

        steer_modal = modals.SteerModal()
        steer = _ModalHost(steer_modal)
        async with steer.run_test() as pilot:
            await pilot.pause()
            steer_modal.query_one(widgets.TextArea).insert("go")
            await pilot.press("ctrl+s")
            await pilot.pause()
            assert steer.results == ["go"]

        question_modal = modals.QuestionModal(
            "q",
            (state_types.Question(question="Choose one", options=("literal [one]", "two")),),
        )
        question = _ModalHost(question_modal)
        async with question.run_test() as pilot:
            await pilot.pause()
            question_modal.query_one("#opt-0-0", widgets.Button).press()
            await pilot.pause()
            question_modal.query_one("#question-submit", widgets.Button).press()
            await pilot.pause()
            assert question.results == [("literal [one]",)]

    asyncio.run(scenario())


@pytest.mark.parametrize("key", ["ctrl+s", "send"])
@pytest.mark.parametrize("from_harness", [False, True])
def test_an_empty_answer_asks_before_the_agent_gets_it(key: str, from_harness: bool) -> None:
    """Ctrl+S or Send with every field empty never answers alone; Enter keeps asking."""
    modal = modals.QuestionModal(
        "q", (state_types.Question(question="Which DB?"),), from_harness=from_harness
    )
    host = _ModalHost(modal)

    async def send(pilot: Any) -> None:
        if key == "send":
            modal.query_one("#question-submit", widgets.Button).press()
        else:
            await pilot.press(key)
        await pilot.pause()

    async def scenario() -> None:
        async with host.run_test() as pilot:
            await pilot.pause()
            await send(pilot)
            confirm = host.screen
            assert isinstance(confirm, modals.ConfirmModal)
            said = str(confirm.query_one("#confirm-box > Static", widgets.Static).render())
            assert said == (
                "Skip this question?\n\nSkipping sends an empty answer. agent6 cannot take it back."
            )
            assert confirm.focused is confirm.query_one("#no")
            await pilot.press("enter")
            await pilot.pause()
            assert host.screen is modal and host.results == []
            await send(pilot)
            await pilot.press("left", "enter")
            await pilot.pause()
            assert host.results == [("",)]

    asyncio.run(scenario())


def test_enter_in_an_empty_last_field_does_nothing() -> None:
    """Enter with every field empty keeps focus in the answer field."""
    modal = modals.QuestionModal(
        "q", (state_types.Question(question="Which DB?"), state_types.Question(question="Why?"))
    )
    host = _ModalHost(modal)

    async def scenario() -> None:
        async with host.run_test() as pilot:
            await pilot.pause()
            await pilot.press("enter")  # the first field hands on to the last
            await pilot.pause()
            last = modal.query_one("#ans-1", widgets.Input)
            assert modal.focused is last
            await pilot.press("enter")
            await pilot.pause()
            assert host.screen is modal and modal.focused is last and host.results == []
            await pilot.press("y", "e", "s")
            await pilot.pause()
            assert host.screen is modal and last.value == "yes"
            await pilot.press("enter")
            await pilot.pause()
            assert host.results == [("", "yes")]

    asyncio.run(scenario())


def test_tools_table_shows_the_call_in_flight(tmp_path: pathlib.Path) -> None:
    """A long tool history left the running command below the visible rows."""
    (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            for i in range(28):
                app._handle_event(_ev(type="tool.call", name="read_file", call_id=i))
                app._handle_event(_ev(type="tool.result", name="read_file", call_id=i, ok=True))
            await _show_dashboard(pilot)
            app._handle_event(
                _ev(
                    type="tool.call",
                    name="run_command",
                    call_id=28,
                    args_preview={"argv": ["sleep", "30"]},
                )
            )
            app._tick()
            await pilot.pause()
            table = app._dash.query_one("#tools", widgets.DataTable)
            rows = [table.render_line(y).text for y in range(table.size.height)]
            assert any("sleep 30" in row and "…" in row for row in rows), rows

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("name", "ok", "exit_code", "summary", "verdict"),
    [
        ("run_verify_command", True, 1, "exit=1 in 1.2s", "✓ ok"),
        ("run_verify_command", True, 0, "exit=0 in 1.2s", "✓ ok"),
        ("run_command", True, -15, "terminated by signal 15", "✓ ok"),
        ("run_command", False, None, "approval denied", "✗ failed"),
        ("run_command", None, None, "", "… in flight"),
        ("run_command", True, None, "still running as bg1 after 1.2s", "✓ ok"),
        ("read_file", True, None, "read exit=1.txt", "✓ ok"),
    ],
)
def test_dashboard_tool_verdict_is_the_handler_verdict(
    tmp_path: pathlib.Path,
    name: str,
    ok: bool | None,
    exit_code: int | None,
    summary: str,
    verdict: str,
) -> None:
    """A nonzero exit is a result the summary shows: the cross marks a call agent6 could not run."""

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(100, 24)) as pilot:
            await _show_dashboard(pilot)
            app._handle_event(_ev(type="tool.call", name=name, call_id=1, args_preview={}))
            if ok is not None:
                app._handle_event(
                    _ev(
                        type="tool.result",
                        name=name,
                        call_id=1,
                        ok=ok,
                        exit_code=exit_code,
                        summary=summary,
                    )
                )
            app._tick()
            call = app.state.tool_calls[-1]
            assert call.ok is ok and call.exit_code == exit_code
            table = app._dash.query_one("#tools", widgets.DataTable)
            table.focus()
            await _settle_focus(pilot, table)
            row = table.get_row_at(0)
            last = str(app._dash.query_one("#summary", widgets.Static).content)
            await pilot.press("enter")
            assert isinstance(app.screen, modals.ToolCallDetailModal)
            header = str(app.screen.query_one("#toolcall-box Static", widgets.Static).content)
            assert row[2] == verdict[0] and str(row[3]) == summary
            assert f"last {name} {verdict[0]}" in last
            assert header.endswith(verdict)
            assert app.screen.query_one("#tc-summary", widgets.TextArea).text == (
                summary or "(no summary)"
            )

    asyncio.run(scenario())


def test_tools_table_maximizes_to_full_height(tmp_path: pathlib.Path) -> None:
    """`f` on the focused tool table fills the screen, not its 20% resting height."""
    (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(100, 40)) as pilot:
            await _show_dashboard(pilot)
            app._handle_event(_ev(type="tool.call", name="grep", args={"pattern": "x"}))
            app._tick()
            await pilot.pause()
            table = app._dash.query_one("#tools", widgets.DataTable)
            table.focus()
            await _settle_focus(pilot, table)
            resting_h = table.size.height
            app._dash.action_fullscreen()  # View menu / palette action (no bare letter)
            await pilot.pause()
            assert app.screen.maximized is table
            assert table.has_class("-maximized")
            maxed_h = table.size.height
            assert maxed_h > resting_h * 2  # fills the screen, not the 20% resting band
            assert maxed_h >= 25  # ~full of a 40-row screen (minus menu + footer)

    asyncio.run(scenario())


def test_plan_tree_maximizes_to_full_width(tmp_path: pathlib.Path) -> None:
    """`f` on the focused task-graph pane fills the screen width, not its 32% resting width."""
    (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(100, 40)) as pilot:
            await _show_dashboard(pilot)
            app._handle_event(
                _ev(
                    type="graph.update",
                    cursor="t1",
                    nodes={
                        "t1": {
                            "title": "do the thing",
                            "parent_id": None,
                            "status": "in_progress",
                            "children": [],
                        }
                    },
                )
            )
            app._tick()
            await pilot.pause()
            tree = app._dash.query_one("#plan", widgets.Tree)
            tree.focus()
            await _settle_focus(pilot, tree)
            resting_w = tree.size.width
            app._dash.action_fullscreen()  # View menu / palette action (no bare letter)
            await pilot.pause()
            assert app.screen.maximized is tree
            assert tree.has_class("-maximized")
            maxed_w = tree.size.width
            assert maxed_w > resting_w * 2  # fills the screen, not the 32% resting column
            assert maxed_w >= 90  # ~full of a 100-col screen

    asyncio.run(scenario())


def test_tool_row_enter_opens_its_recorded_argument_preview(tmp_path: pathlib.Path) -> None:
    """Enter on a tool row shows its recorded argument preview without further clipping."""
    (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
    long_val = "abc/" * 1500 + "LAST ARGUMENT BYTE"

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test() as pilot:
            await _show_dashboard(pilot)
            app._handle_event(_ev(type="tool.call", name="run_command", args={"cmd": long_val}))
            app._handle_event(
                _ev(type="tool.result", name="run_command", ok=True, summary="lots of output")
            )
            app._tick()
            await pilot.pause()
            app._dash.query_one("#tools", widgets.DataTable).focus()
            await pilot.pause()
            await pilot.press("enter")  # select the single row
            await pilot.pause()
            assert isinstance(app.screen, modals.ToolCallDetailModal)
            args_text = app.screen.query_one("#tc-args", widgets.TextArea).text
            assert long_val in args_text
            await pilot.press("escape")  # closes past the focused read-only TextArea
            await pilot.pause()
            assert not isinstance(app.screen, modals.ToolCallDetailModal)

    asyncio.run(scenario())


def test_the_tool_call_modal_keeps_the_widget_name_textual_gave_it() -> None:
    """The modal stored the tool's name in `_name`, the attribute textual's `name` reads."""
    assert modals.ToolCallDetailModal("run_command", True, "", "").name is None


def test_render_and_modals(tmp_path: pathlib.Path) -> None:
    # These drive a live run, so its pid belongs on disk as it would be.
    (tmp_path / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test() as pilot:
            await _show_dashboard(pilot)
            # Markup-hostile model output in every pane must not parse as Rich markup.
            for ev in (
                _ev(type="session.start", user_task="do [a] thing", mode="run"),
                _ev(
                    type="graph.update",
                    cursor="t1",
                    nodes={
                        "t1": {
                            "title": "fix [the] bug",
                            "parent_id": None,
                            "status": "in_progress",
                            "children": ["t2"],
                        },
                        "t2": {
                            "title": "add [/close] tag",
                            "parent_id": "t1",
                            "status": "pending",
                            "children": [],
                        },
                    },
                ),
                _ev(type="model.call", actor="worker", model="kimi-k2.6"),
                _ev(type="model.thinking_delta", actor="worker", text="let me [check]"),
                _ev(type="model.text_delta", actor="worker", text="answer is [x]"),
                _ev(type="tool.call", name="grep", args={"pattern": "[a-z]+", "path": "x.py"}),
                _ev(type="tool.result", name="grep", ok=True, summary="3 matches in [src]"),
                _ev(type="diff.updated", index=1, patch="--- a\n+++ b\n@@ [x] @@"),
            ):
                app._handle_event(ev)
                if ev["type"] == "model.thinking_delta":
                    app._dash.render_heartbeat()
                    body = app._dash.query_one("#stream-body", widgets.Static).content
                    assert isinstance(body, rich_text.Text) and "· let me [check]" in body.plain
            app._tick()  # the coalesced repaint happens in the tick, not per event
            await pilot.pause()

            # The dashboard answers inline (never a modal): focus the row, key.
            app._handle_event(_ev(type="approval.prompt", id="ap1", prompt="run_command(['ls'])"))
            app._tick()
            await pilot.pause()
            assert not isinstance(app.screen, textual_screen.ModalScreen)
            await waits.focus_answers(app._dash, pilot)
            await pilot.press("y")
            assert await waits.answer_written(tmp_path, pilot) == "yes"

            app._handle_event(_ev(type="approval.answer", id="ap1", approved=True))
            app._handle_event(_ev(type="approval.prompt", id="ap2", prompt="rm -rf"))
            app._tick()
            await pilot.pause()
            await waits.focus_answers(app._dash, pilot)
            await pilot.press("n")
            assert await waits.answer_written(tmp_path, pilot, "ap2") == "no"

            # An external steer request leaves the focused bar ready for a message.

            app._handle_event(_ev(type="steer.signalled", source="sigint"))
            app._tick()
            bar = app._dash.query_one("#dash-input", composer.SteerInput)
            await _settle_focus(pilot, bar)
            assert app.focused is bar
            await pilot.press("f", "i", "x")
            await pilot.press("enter")
            await pilot.pause()
            assert (tmp_path / "steer.answer").read_text(encoding="utf-8") == "fix"

            # Markup-hostile options render; a click fills its field, ctrl+s writes the file.
            app._handle_event(
                _ev(
                    type="question.prompt",
                    id="q1",
                    questions=[
                        {"question": "which [approach]?", "options": ["use [A]", "use [B]"]}
                    ],
                )
            )
            app._tick()
            app.action_answer_question()
            await pilot.pause()
            assert isinstance(app.screen, modals.QuestionModal)
            app.screen.query_one(
                "#opt-0-1", widgets.Button
            ).press()  # fill ans-0 with the 2nd option
            await pilot.pause()
            await pilot.press("ctrl+s")  # submit
            await pilot.pause()
            assert (tmp_path / "questions" / "q1.answer").read_text(encoding="utf-8") == json.dumps(
                ["use [B]"]
            )

            # Question modal: a typed free-text answer is sent verbatim.
            app._handle_event(
                _ev(
                    type="question.prompt",
                    id="q2",
                    questions=[{"question": "name?", "options": []}],
                )
            )
            app._tick()
            app.action_answer_question()
            await pilot.pause()
            await pilot.press("z", "z")
            await pilot.press("enter")
            await pilot.pause()
            assert (tmp_path / "questions" / "q2.answer").read_text(encoding="utf-8") == json.dumps(
                ["zz"]
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("dashboard", [False, True])
@pytest.mark.parametrize("draft", ["", "hi"])
def test_waiting_question_keeps_the_message_box_until_tab(
    tmp_path: pathlib.Path, dashboard: bool, draft: str
) -> None:
    """A waiting question took the next message and Enter as its answer."""
    process.write_worker_pid(tmp_path, os.getpid())
    (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(110, 34)) as pilot:
            if dashboard:
                await _show_dashboard(pilot)
            else:
                await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "conversation")
            app._handle_event(_ev(type="session.start", mode="run", user_task="task"))
            bar = app.screen.query_one(composer.SteerInput)
            await _settle_focus(pilot, bar)
            if draft:
                await pilot.press(*draft)
            app._handle_event(
                _ev(type="question.prompt", id="q1", questions=[{"question": "Which DB?"}])
            )
            app._tick()
            await pilot.pause()
            await pilot.press("y")
            await pilot.press("enter")
            assert not ipc_questions.question_answers_written(tmp_path, "q1")
            assert (tmp_path / "steer.answer").read_text(encoding="utf-8") == draft + "y"
            await pilot.press("x", "tab")
            await waits.mounted(pilot, modals.QuestionModal)
            await pilot.press("p", "g", "enter")
            assert ipc_questions.read_question_answers(tmp_path, "q1", timeout_s=1.0) == ("pg",)
            await _settle_focus(pilot, bar)
            await pilot.press("y")
            assert bar.text == "xy"

    asyncio.run(scenario())


def test_start_question_before_session_start_is_answerable(tmp_path: pathlib.Path) -> None:
    """A run asking about uncommitted changes before session.start reads as waiting.

    The TUI shows the question and answers over the bridge, the ask_user channel.
    """
    (tmp_path / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(
        json.dumps({"mode": "run", "session_id": tmp_path.name, "user_task": "t"}),
        encoding="utf-8",
    )
    (tmp_path / "logs.jsonl").write_text(
        json.dumps(
            {
                "type": "question.prompt",
                "id": "question-1",
                "questions": [
                    {
                        "question": "1 tracked file has uncommitted changes:\n    seed.txt\n"
                        "How should this run treat them?",
                        "options": ["stash", "include", "cancel"],
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.wait_for(pilot, lambda: bool(app.state.questions), "waiting question")
            app.action_answer_question()
            await waits.wait_for(
                pilot,
                lambda: (
                    isinstance(app.screen, modals.QuestionModal)
                    and bool(app.screen.query("#opt-0-0"))
                ),
                "the question modal",
            )
            app._heartbeat_at = 0.0
            app._tick()
            assert app.dir_status == ("waiting", "needs answer")
            app.screen.query_one("#opt-0-0", widgets.Button).press()  # stash
            await pilot.pause()
            await pilot.press("ctrl+s")
            await pilot.pause()
            assert (tmp_path / "questions" / "question-1.answer").read_text(
                encoding="utf-8"
            ) == json.dumps(["stash"])

    asyncio.run(scenario())


@pytest.mark.parametrize("draft", ["", "/cle"])
def test_answer_elsewhere_cannot_send_the_underlying_draft(
    tmp_path: pathlib.Path, draft: str
) -> None:
    """Another surface answering sent the next keystrokes to the message box."""
    (tmp_path / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(
        json.dumps({"mode": "run", "session_id": tmp_path.name, "user_task": "t"}),
        encoding="utf-8",
    )
    events = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {
            "type": "question.prompt",
            "id": "question-1",
            "questions": [{"question": "Which name?", "options": ["left", "right"]}],
        },
    ]
    logs = tmp_path / "logs.jsonl"
    logs.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    answer = {
        "type": "question.answer",
        "id": "question-1",
        "answers": ["left"],
        "source": "frontend",
    }

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.wait_for(pilot, lambda: bool(app.state.questions), "waiting question")
            bar = app.screen.query_one(composer.SteerInput)
            await _settle_focus(pilot, bar)
            if draft:
                await pilot.press(*draft)
            app.action_answer_question()
            await waits.wait_for(
                pilot,
                lambda: (
                    isinstance(app.screen, modals.QuestionModal)
                    and bool(app.screen.query("#opt-0-0"))
                ),
                "the question modal",
            )
            await pilot.pause()
            assert "Which name?" in app.export_screenshot().replace("&#160;", " ")
            with logs.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(answer) + "\n")
            await waits.wait_for(pilot, lambda: app.state.questions[0].answered, "remote answer")
            app._tick()
            await pilot.pause()
            await pilot.press("a", "r")
            await pilot.press("enter")
            assert not ipc.clear_requested(tmp_path)
            assert not (tmp_path / "steer.answer").exists()
            assert not ipc_questions.question_answers_written(tmp_path, "question-1")
            assert isinstance(app.screen, modals.QuestionModal)
            assert ipc.ANSWERED_ELSEWHERE in app.export_screenshot().replace("&#160;", " ")
            await pilot.press("escape")
            await _settle_focus(pilot, bar)
            assert bar.text == draft

    asyncio.run(scenario())


def test_a_submit_on_a_question_answered_elsewhere_writes_nothing(tmp_path: pathlib.Path) -> None:
    """A modal under another screen when its question closes writes nothing on its submit.

    The submit wrote an answer file for a prompt the journal records as answered.
    """
    said: list[str] = []
    callbacks: list[Any] = []

    class _App:
        screen = object()  # some other screen is on top

        def push_screen(self, _modal: object, callback: Any) -> None:
            callbacks.append(callback)

        def notify(self, message: str, **_kw: object) -> None:
            said.append(message)

    dispatcher = prompts.PromptDispatcher(
        _App(),  # pyrefly: ignore[bad-argument-type]
        answerable=lambda: True,
        lost="lost",
        menu="Session",
    )
    question = state_types.QuestionPrompt(
        id="question-1", questions=(state_types.Question("Which?"),)
    )
    fold = state.initial_state()
    assert dispatcher.open_set(tmp_path, question, live=True)
    closed = dataclasses.replace(question, answered=True)
    dispatcher.dispatch(tmp_path, dataclasses.replace(fold, questions=(closed,)))

    callbacks[0](("late",))

    assert said == [ipc.ANSWERED_ELSEWHERE]
    assert not (tmp_path / "questions" / "question-1.answer").exists()


def test_a_covered_question_answered_elsewhere_returns_to_a_notice(
    tmp_path: pathlib.Path,
) -> None:
    """An answer elsewhere must not uncover a stale form or skip past it to a command."""

    class _Host(textual_app.App[None]):
        pass

    async def scenario() -> None:
        app = _Host()
        async with app.run_test() as pilot:
            dispatcher = prompts.PromptDispatcher(
                app, answerable=lambda: True, lost="lost", menu="Session"
            )
            question = state_types.QuestionPrompt(
                id="question-1", questions=(state_types.Question("Which?"),)
            )
            fold = state.initial_state()
            assert dispatcher.open_set(tmp_path, question, live=True)
            await pilot.pause()
            assert isinstance(app.screen, modals.QuestionModal)
            app.push_screen(textual_screen.Screen())
            await pilot.pause()
            closed = dataclasses.replace(question, answered=True)
            dispatcher.dispatch(tmp_path, dataclasses.replace(fold, questions=(closed,)))
            await pilot.pause()
            assert not isinstance(app.screen, modals.QuestionModal)  # the cover stays on top
            app.pop_screen()
            await pilot.pause()
            await pilot.pause()
            assert isinstance(app.screen, modals.QuestionModal)
            assert ipc.ANSWERED_ELSEWHERE in app.export_screenshot().replace("&#160;", " ")
            await pilot.press("escape")
            assert not any(isinstance(s, modals.QuestionModal) for s in app.screen_stack)

    asyncio.run(scenario())


def test_back_and_quit_exit_codes(tmp_path: pathlib.Path) -> None:
    """Esc leaves the run view for the hub from both views; Ctrl+Q quits from anywhere.

    The composer bars own plain letters, so there is no q alias; standalone, each just closes.
    """

    async def press(from_hub: bool, *keys: str) -> tui_app.TuiExit | None:
        (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
        app = tui_app.Agent6TUI(tmp_path, from_hub=from_hub)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            for key in keys:
                await pilot.press(key)
                await pilot.pause()
        return app.return_value

    assert asyncio.run(press(True, "escape")) == tui_app.TuiExit()  # conversation Esc -> the hub
    assert (
        asyncio.run(press(True, "ctrl+d", "escape")) == tui_app.TuiExit()
    )  # dashboard Esc -> the hub
    # Ctrl+K is the switcher key both views share with the web: back to the hub.
    assert asyncio.run(press(True, "ctrl+k")) == tui_app.TuiExit()
    assert asyncio.run(press(True, "ctrl+d", "ctrl+k")) == tui_app.TuiExit()
    assert asyncio.run(press(True, "ctrl+q")) == tui_app.TuiExit(quit_hub=True)  # only Ctrl+Q quits
    assert asyncio.run(press(False, "escape")) == tui_app.TuiExit()  # standalone: just close
    assert asyncio.run(press(False, "ctrl+q")) == tui_app.TuiExit()  # standalone: just close


def test_dashboard_pane_maximize_and_restore(tmp_path: pathlib.Path) -> None:
    """F maximizes the focused pane to full screen; Esc and f both restore it.

    Esc while maximized must minimize (not also back out to the hub), and a non-default pane like
    the diff must be focusable for this to work.
    """

    async def scenario() -> None:
        (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
        app = tui_app.Agent6TUI(tmp_path, from_hub=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await _show_dashboard(pilot)
            await pilot.pause()
            diff = app._dash.query_one("#diff")
            diff.focus()
            await _settle_focus(pilot, diff)
            app._dash.action_fullscreen()  # maximize the focused pane
            await pilot.pause()
            assert app.screen.maximized is diff
            await pilot.press("escape")  # Esc restores, does NOT exit to the hub
            await pilot.pause()
            assert app.screen.maximized is None
            assert app.return_value is None  # still running; Esc was consumed by minimize
            diff.focus()
            await _settle_focus(pilot, diff)
            app._dash.action_fullscreen()
            await pilot.pause()
            assert app.screen.maximized is diff
            app._dash.action_fullscreen()  # the action toggles back too
            await pilot.pause()
            assert app.screen.maximized is None

    asyncio.run(scenario())


def test_dashboard_diff_pane_scrolls(tmp_path: pathlib.Path) -> None:
    """A long diff scrolls in the diff pane, inline and while maximized."""

    async def scenario() -> None:
        (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await _show_dashboard(pilot)
            await pilot.pause()
            long_patch = "--- a\n+++ b\n" + "".join(f"+added line {i}\n" for i in range(200))
            app._handle_event(_ev(type="diff.updated", index=1, patch=long_patch))
            app._tick()
            await pilot.pause()
            diff = app._dash.query_one("#diff")
            assert diff.max_scroll_y > 0  # content overflows the pane -> scrollable
            diff.focus()
            await _settle_focus(pilot, diff)  # focus() defers; land it before maximizing
            app._dash.action_fullscreen()  # maximize, then it must still scroll
            await pilot.pause()
            assert app.screen.maximized is diff
            assert diff.max_scroll_y > 0

    asyncio.run(scenario())


def test_dashboard_inline_log_is_a_bounded_gapless_window(tmp_path: pathlib.Path) -> None:
    """Coalescing folds many events between paints.

    The inline log must stay a bounded window: feed a pre-burst, then a burst larger than the window
    in one tick, and the RichLog caps at MAX_LOG_TAIL: the gap-causing pre-burst lines are
    evicted, so it is the gapless recent window, not pre-burst lines + a hole + the tail.
    """

    async def scenario() -> None:
        (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await _show_dashboard(pilot)
            await pilot.pause()
            for i in range(100):
                app._handle_event(_ev(type="tool.call", name=f"pre{i}"))
            app._tick()
            await pilot.pause()
            for i in range(state.MAX_LOG_TAIL + 100):
                app._handle_event(_ev(type="tool.call", name=f"burst{i}"))
            app._tick()
            await pilot.pause()
            log = app._dash.query_one("#log", widgets.RichLog)
            assert len(log.lines) == state.MAX_LOG_TAIL  # bounded; pre-burst lines evicted

    asyncio.run(scenario())


def test_conversation_and_dashboard_footers_match(tmp_path: pathlib.Path) -> None:
    """The two run views share one footer scheme, Ctrl+D leftmost, no plain-letter keys.

    The conversation's one extra is ^t Detail, since the dashboard has no transcript.
    """
    from textual.widgets._footer import FooterKey

    async def scenario() -> None:
        (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
        app = tui_app.Agent6TUI(tmp_path, from_hub=True)

        async def footer_keys(pilot: Any, what: str) -> list[tuple[str, str]]:
            """The footer's entries once it renders its screen's bindings in their own order.

            The first render carries every key already, in an order of its own,
            and settles a frame later. The set, the count and two equal reads
            all read as ready during it; the screen's own `active_bindings` is
            the order it is settling towards, so that is what says when.
            """

            def settled() -> bool:
                shown = [k for k, b in app.screen.active_bindings.items() if b.binding.show]
                keys = [fk.key for fk in app.screen.query(FooterKey)]
                # The footer adds the palette itself; compare only the keys the screen offers.
                return bool(shown) and [k for k in keys if k in shown] == shown

            await waits.wait_for(pilot, settled, what)
            return [(fk.key_display, fk.description) for fk in app.screen.query(FooterKey)]

        async with app.run_test(size=(120, 30)) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")
            conv = await footer_keys(pilot, "the conversation footer")
            await _show_dashboard(pilot)
            dash = await footer_keys(pilot, "the dashboard footer")
            shared = [(k, d) for k, d in conv if d != "Detail"]
            assert [k for k, _ in shared] == [k for k, _ in dash]  # same keys, same order
            assert conv[0][0] == "^d" and conv[0][1] == "Dashboard"  # leftmost toggle
            assert dash[0][1] == "Conversation"
            toggles = ("Dashboard", "Conversation")
            assert [lbl for _, lbl in shared if lbl not in toggles] == [
                lbl for _, lbl in dash if lbl not in toggles
            ]
            # No plain single-letter shortcuts on either view.
            assert all(len(k) > 1 for k, _ in conv + dash)

    asyncio.run(scenario())


def test_dashboard_claims_are_per_process(tmp_path: pathlib.Path) -> None:
    """Concurrent front-ends hold independent claims; unmount removes only ours."""
    import os
    import subprocess
    import sys

    (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
    peer = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        # a live web viewer's claim
        process.register_frontend(tmp_path, peer.pid)

        async def scenario() -> None:
            app = tui_app.Agent6TUI(tmp_path)
            async with app.run_test() as pilot:
                await pilot.pause()
                assert (tmp_path / "frontends" / str(os.getpid())).exists()  # ours
                assert (tmp_path / "frontends" / str(peer.pid)).exists()  # peer intact
            # Unmount removed only our claim; the peer keeps bridging.
            assert not (tmp_path / "frontends" / str(os.getpid())).exists()
            assert (tmp_path / "frontends" / str(peer.pid)).exists()
            assert process.frontend_is_live(tmp_path)

        asyncio.run(scenario())
    finally:
        peer.kill()
        peer.wait()


def test_dead_peer_claim_does_not_mask_the_live_dashboard(tmp_path: pathlib.Path) -> None:
    """A hard-killed viewer's stale claim does not affect liveness; the probe prunes it."""
    import os

    (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")

    # dead
    process.register_frontend(tmp_path, 999999999)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            # our claim carries it
            assert process.frontend_is_live(tmp_path)
            assert not (tmp_path / "frontends" / "999999999").exists()  # pruned
            assert (tmp_path / "frontends" / str(os.getpid())).exists()

    asyncio.run(scenario())


def test_a_dashboard_held_across_a_resume_docks_the_new_approval(tmp_path: pathlib.Path) -> None:
    """The next execution's approval gets a row of its own, and its answer the next id's file."""
    # These drive a live run, so its pid belongs on disk as it would be.
    (tmp_path / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test() as pilot:
            app._handle_event(_ev(type="session.start", user_task="session one", mode="run"))
            app._handle_event(_ev(type="approval.prompt", id="approval-1", prompt="first?"))
            app._tick()
            app._conv._poll()
            await pilot.pause()
            assert app._conv.query(composer.ApprovalRow)
            await waits.focus_answers(app._conv, pilot)
            await pilot.press("y")
            assert await waits.answer_written(tmp_path, pilot, "approval-1") == "yes"
            app._handle_event(_ev(type="approval.answer", id="approval-1", approved=True))
            # A resumed execution emits only session.resume, never a second session.start.
            app._handle_event(_ev(type="session.resume", turn=2, messages=4))
            app._handle_event(_ev(type="approval.prompt", id="approval-2", prompt="again?"))
            app._tick()
            app._conv._poll()
            await pilot.pause()
            assert app._conv.query(composer.ApprovalRow)  # re-shown, not swallowed
            await waits.focus_answers(app._conv, pilot)
            await pilot.press("n")
            assert await waits.answer_written(tmp_path, pilot, "approval-2") == "no"

    asyncio.run(scenario())


def test_steer_request_marker_round_trip(tmp_path: pathlib.Path) -> None:
    assert not ipc_steer.steer_request_pending(tmp_path)
    ipc_steer.request_steer(tmp_path)
    assert ipc_steer.steer_request_pending(tmp_path)  # the run's requested() sees this
    ipc_steer.clear_steer_request(tmp_path)
    assert not ipc_steer.steer_request_pending(tmp_path)


@pytest.mark.parametrize("text", ["go", "abort"])
def test_dashboard_bar_is_default_focus_and_steers(tmp_path: pathlib.Path, text: str) -> None:
    """The dashboard opens with the composer focused, and Enter drops the steer marker and text.

    The run must be live: a dir with no worker routes the composer to resume instead.
    """
    import os

    async def scenario() -> None:
        (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
        process.write_worker_pid(tmp_path, os.getpid())
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await _show_dashboard(pilot)
            bar = app._dash.query_one("#dash-input", composer.SteerInput)
            await _settle_focus(pilot, bar)
            assert app.focused is bar  # default focus: type at once, no popup
            assert not ipc_steer.steer_request_pending(tmp_path)
            await pilot.press(*text)
            await pilot.press("enter")
            await pilot.pause()
            if text == "abort":
                assert (stop := ipc.worker_stop(tmp_path)()) and stop.now
                assert not ipc_steer.steer_request_pending(
                    tmp_path
                ) and not ipc_steer.steer_answer_written(tmp_path)
                return
            assert ipc_steer.steer_request_pending(tmp_path)  # marker dropped for the run
            assert (tmp_path / "steer.answer").read_text(encoding="utf-8") == "go"

    asyncio.run(scenario())


def test_finished_run_bar_resumes_with_the_instruction(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """Typing into the composer of a finished run spawns a detached `agent6 resume --steer=<text>`.

    The follow-up rides the flag, since resume's stale-state clear would wipe a seeded file.
    """
    spawned: list[tuple[str, str]] = []

    def _fake_resume(
        _cwd: pathlib.Path,
        rid: str,
        *,
        steer: str = "",
        preset: str = "",
        model: str = "",
        effort: str = "",
        config_paths: object = (),
        flags: object = (),
    ) -> str:
        spawned.append((rid, steer))
        return ""

    monkeypatch.setattr(spawn, "spawn_detached_resume", _fake_resume)
    (tmp_path / "logs.jsonl").write_text(
        "".join(
            json.dumps(e) + "\n"
            for e in (
                _ev(type="session.start", user_task="x", mode="run"),
                _ev(type="session.stop", reason="completed", verification="passed"),
            )
        ),
        encoding="utf-8",
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            for _ in range(50):
                await pilot.pause()
                if app.state.finished:
                    break
            await pilot.pause()
            bar = app._conv.query_one("#conv-input", composer.SteerInput)
            assert bar.display  # the primary view keeps the bar after session.stop
            assert bar.border_title == "continue this session"  # relabelled for resume
            bar.post_message(composer.SteerInput.Submitted("also add tests"))
            await pilot.pause()
            await pilot.pause()
            # The instruction rides --steer on the detached resume.
            await app.workers.wait_for_complete()
            assert spawned == [(tmp_path.name, "also add tests")]

    asyncio.run(scenario())


def test_end_hold_follows_the_resumed_execution(tmp_path: pathlib.Path, monkeypatch: Any) -> None:
    """Continuing from the foreground run's end hold keeps the same view live."""
    events = (
        _ev(type="session.start", user_task="finish the parser", mode="run"),
        _ev(type="session.stop", reason="finish_session", verification="passed"),
    )
    (tmp_path / "logs.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    spawned: list[tuple[str, str]] = []

    def _fake_resume(
        _cwd: pathlib.Path,
        rid: str,
        *,
        steer: str = "",
        preset: str = "",
        model: str = "",
        effort: str = "",
        config_paths: object = (),
        flags: object = (),
    ) -> str:
        spawned.append((rid, steer))
        (tmp_path / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
        with (tmp_path / "logs.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(_ev(type="session.resume", turn=2)) + "\n")
            log.write(json.dumps(_ev(type="model.call", actor="worker", model="m")) + "\n")
        return ""

    monkeypatch.setattr(spawn, "spawn_detached_resume", _fake_resume)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path, exit_on_end=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.wait_for(pilot, lambda: app._end_hold, "the end hold")
            conv_row = app._conv.query_one("#conv-resume", composer.ResumeOptions)
            assert conv_row.display
            app._conv.query_one("#conv-input", composer.SteerInput).post_message(
                composer.SteerInput.Submitted("also add tests")
            )
            await app.workers.wait_for_complete()
            await waits.wait_for(pilot, lambda: not app.state.finished, "the resumed execution")
            assert spawned == [(tmp_path.name, "also add tests")]
            assert app.dir_status[0] == "running"
            assert not app._end_hold
            assert app._conv.query_one("#conv-input", composer.SteerInput).mode == "steer"
            assert not conv_row.display
            await _show_dashboard(pilot)
            assert not app._dash.query_one("#dash-resume", composer.ResumeOptions).display
            assert "Ctrl+Q to leave" not in app.sub_title

    asyncio.run(scenario())


def _no_kill(_session_dir: pathlib.Path, _worker: object, _grace_s: float) -> tuple[bool, int]:
    """The escalation stubbed out: a test's worker pid is its own process."""
    return False, 0


def test_stop_now_aborts_via_bridge(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Session > Stop now… on a live run confirms, then lands only the stop record."""
    import os

    from agent6.app import stop as stop_mod

    monkeypatch.setattr(stop_mod, "STOP_WAIT_S", 0.5)
    monkeypatch.setattr(stop_mod, "_kill", _no_kill)  # never this process

    async def scenario() -> None:
        (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
        process.write_worker_pid(tmp_path, os.getpid())
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.action_stop_now()
            await pilot.pause()
            assert isinstance(app.screen, modals.ConfirmModal)  # confirms before stopping
            await pilot.press("left", "enter")  # confirm
            for _ in range(50):  # the stop runs on a thread
                await pilot.pause()
                if ipc.read_stop_request(tmp_path) is not None:
                    break
            assert not ipc_steer.steer_answer_written(
                tmp_path
            ) and not ipc_steer.steer_request_pending(tmp_path)
            assert ipc.read_stop_request(tmp_path) is not None
            await app.workers.wait_for_complete()
            notes = [n.message for n in app._notifications]
            assert any("did not answer" in note for note in notes)

    asyncio.run(scenario())


def test_ctrl_z_on_the_run_spawned_view_detaches_the_run_itself(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ctrl-Z on the view `agent6 run --tui` spawns steers a detach; a plain viewer leaves the run.

    That view fronts a run in the terminal's own process, so leaving it alone left the run
    streaming in the foreground.
    """
    import os

    async def spawned_view() -> None:
        (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
        # A follow-up typed in the view: its worker is not the command that opened the view.
        process.write_worker_pid(tmp_path, os.getpid())
        app = tui_app.Agent6TUI(tmp_path, exit_on_end=True)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press("ctrl+z")
            await pilot.pause()
        assert app.detached and not ipc_steer.steer_request_pending(tmp_path)
        app.print_detach_hint()
        name = tmp_path.name
        assert capsys.readouterr().out.splitlines() == [
            f"[agent6] detached: {name} keeps running.",
            f"          reattach:  agent6 attach {name}",
        ]
        process.write_worker_pid(tmp_path, os.getppid())
        app = tui_app.Agent6TUI(tmp_path, exit_on_end=True)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press("ctrl+z")
            await pilot.pause()
        assert app.detached
        app.print_detach_hint()
        assert "detaches to the background after this turn" in capsys.readouterr().out
        assert (tmp_path / "steer.answer").read_text(encoding="utf-8") == "detach"
        assert ipc_steer.steer_request_pending(tmp_path)

    async def viewer() -> None:
        (tmp_path / "steer.answer").unlink()
        (tmp_path / "steer.request").unlink()
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press("ctrl+z")
            await pilot.pause()
        assert app.detached
        assert not ipc_steer.steer_request_pending(tmp_path)

    async def hub_viewer() -> None:
        app = tui_app.Agent6TUI(tmp_path, from_hub=True)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press("ctrl+z")
            await pilot.pause()
        assert app.detached
        assert app.return_value == tui_app.TuiExit()  # reopen the hub, do not quit its loop

    asyncio.run(spawned_view())
    asyncio.run(viewer())
    asyncio.run(hub_viewer())


def test_detach_prints_only_the_session_and_reattach_command(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import functools

    async def detach(pilot: Any) -> None:
        await pilot.pause()
        await pilot.press("ctrl+z")

    process.write_worker_pid(tmp_path, os.getpid())
    (tmp_path / "logs.jsonl").touch()
    monkeypatch.setattr(
        tui_app.Agent6TUI,
        "run",
        functools.partialmethod(tui_app.Agent6TUI.run, headless=True, auto_pilot=detach),
    )
    tui_app.run_tui(tmp_path)
    assert capsys.readouterr().out.splitlines() == [
        f"[agent6] detached: {tmp_path.name} keeps running.",
        f"          reattach:  agent6 attach {tmp_path.name}",
    ]


@pytest.mark.parametrize("exit_on_end", [False, True])
def test_ctrl_z_leaves_an_ended_run_without_a_detach(
    tmp_path: pathlib.Path, exit_on_end: bool
) -> None:
    """There is no worker to detach or to reattach to after the end hold."""
    (tmp_path / "logs.jsonl").write_text(
        '{"type":"session.start","mode":"run","user_task":"read the guide"}\n'
        '{"type":"session.stop","reason":"completed","verification":"passed"}\n'
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path, exit_on_end=exit_on_end)
        async with app.run_test(size=(80, 24)) as pilot:
            await waits.wait_for(pilot, lambda: app.state.finished, "the recorded stop")
            await pilot.press("ctrl+z")
        assert app.return_value == tui_app.TuiExit()
        assert not ipc_steer.steer_request_pending(tmp_path)
        assert not app.detached  # run_tui prints the reattach hint for a detach

    asyncio.run(scenario())


def test_a_typed_stop_is_the_one_stop(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/stop` in the composer on a live run stops without a confirm; a dead session says so."""
    import os

    from agent6.app import stop

    calls: list[bool] = []

    def _fake(session_dir: pathlib.Path, *, after_turn: bool = False) -> stop.StopOutcome:
        calls.append(after_turn)
        return stop.StopOutcome(session_dir.name, True, "stopped", f"{session_dir.name} stopped")

    monkeypatch.setattr(app_stop, "stop_session", _fake)

    async def scenario() -> None:
        (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
        process.write_worker_pid(tmp_path, os.getpid())
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.submit_instruction("/stop")
            await app.workers.wait_for_complete()
            assert calls == [False]
            notes = [(n.message, n.severity) for n in app._notifications]
            assert (f"{tmp_path.name} stopped", "information") in notes

    async def finished() -> None:
        (tmp_path / "logs.jsonl").write_text(
            json.dumps(_ev(type="session.stop", reason="finish_session")) + "\n",
            encoding="utf-8",
        )
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.submit_instruction("/stop")
            await pilot.pause()
            assert calls == [False]
            notes = [(n.message, n.severity) for n in app._notifications]
            assert ("nothing to stop: the session is not live", "warning") in notes

    asyncio.run(scenario())
    asyncio.run(finished())


def test_stop_after_turn_drops_the_marker(tmp_path: pathlib.Path) -> None:
    """Session > Stop after this turn… on a live run confirms, then drops a stop.request marker."""
    import os

    async def scenario() -> None:
        (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
        process.write_worker_pid(tmp_path, os.getpid())
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            assert ipc.read_stop_request(tmp_path) is None
            app.action_stop_turn()
            await pilot.pause()
            assert isinstance(app.screen, modals.ConfirmModal)  # confirms before stopping
            await pilot.press("left", "enter")  # confirm
            for _ in range(50):  # the stop runs on a thread
                await pilot.pause()
                if ipc.read_stop_request(tmp_path) is not None:
                    break
            assert ipc.read_stop_request(tmp_path) is not None  # marker for the boundary stop
            assert not (tmp_path / "steer.answer").exists()  # no mid-turn abort

    asyncio.run(scenario())


def test_context_used_percent_readout_in_top_line_and_bar(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """With the context window known, the composer subtitle shows `ctx NN%`, once on the screen."""

    def _window(_provider: str, _model: str, **_config: object) -> int:
        return 100_000

    monkeypatch.setattr("agent6.viewmodel.session.view.cached_context_window", _window)
    (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(150, 40)) as pilot:
            await _show_dashboard(pilot)
            app._handle_event(_ev(type="session.start", user_task="x", mode="run"))
            app._handle_event(_ev(type="model.call", actor="worker", model="m", provider="p"))
            app._handle_event(
                _ev(
                    type="model.result",
                    actor="worker",
                    ok=True,
                    input_tokens=1_000,
                    cache_read_tokens=40_000,
                    cache_write_tokens=0,
                )
            )
            app._tick()
            await pilot.pause()
            assert app.context_used_percent() == 41
            top = str(app._dash.query_one("#top", widgets.Static).render())
            assert "ctx" not in top
            bar = app._dash.query_one("#dash-input", composer.SteerInput)
            assert "ctx 41%" in (bar.border_subtitle or "")
            await pilot.press("ctrl+d")
            await pilot.pause()
            conv_bar = app._conv.query_one("#conv-input", composer.SteerInput)
            assert "ctx 41%" in (conv_bar.border_subtitle or "")

    asyncio.run(scenario())


def test_working_timer_anchors_to_the_last_events_ts_not_the_attach(tmp_path: pathlib.Path) -> None:
    """The idle anchor is the last event's own ts, so a wedged run reads as wedged.

    Replayed history bumped the anchor, so a run wedged 40 minutes read "working… 3s".
    """

    async def scenario() -> None:

        (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
        # alive-but-wedged, not stale
        process.write_worker_pid(tmp_path, os.getpid())
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(150, 40)) as pilot:
            await _show_dashboard(pilot)
            wedged_at = time.time() - 2400
            app._handle_event(
                _ev(type="session.start", user_task="x", mode="run", ts=wedged_at - 5)
            )
            app._handle_event(_ev(type="model.call", actor="worker", model="m", ts=wedged_at))
            app._tick()
            await pilot.pause()
            assert app.seconds_since_event() >= 2399
            top = str(app._dash.query_one("#top", widgets.Static).render())
            import re

            assert re.search(r" 2[34]\d\ds", top), top  # the visible beat reads the helper

    asyncio.run(scenario())


@pytest.mark.parametrize("context_window", [None, 327680])
def test_subscription_header_separates_every_segment(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, context_window: int | None
) -> None:
    """A subscription run keeps the same gap around status, cost and budget segments."""
    from agent6.viewmodel.session import view as state_view

    def cached_context_window(_provider: str, _model: str, **_config: object) -> int | None:
        return context_window

    monkeypatch.setattr(state_view, "cached_context_window", cached_context_window)
    fixture = pathlib.Path(__file__).parent / "fixtures" / "subscription_run.jsonl"
    (tmp_path / "logs.jsonl").write_text(fixture.read_text(encoding="utf-8"), encoding="utf-8")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(150, 40)) as pilot:
            await waits.wait_for(pilot, lambda: app.state.finished, "the saved run")
            await _show_dashboard(pilot)
            app._tick()
            await pilot.pause()
            top = str(app._dash.query_one("#top", widgets.Static).render()).splitlines()[0]
            # The saved reading's window has reset since it was read; both facts are said.
            assert re.fullmatch(
                r"passed  usage: 0pt  budget: 0%"
                r"  plan: 52% · window reset since · read \d+d \d+h ago"
                r" \(moved 0/10pt this run\)",
                top,
            ), top
            assert app._dash.query_one("#plan", widgets.Tree).border_title == "tasks: 1/1"
            assert app._dash.query_one("#top").border_title == f"session: {tmp_path.name}"

    asyncio.run(scenario())


def test_plan_meter_reads_this_executions_points_after_a_resume(tmp_path: pathlib.Path) -> None:
    """The header meters this execution's plan points against the cap it re-armed.

    The points are summed across executions, and the sum against the cap would read a
    resumed run as over it.
    """

    async def scenario() -> None:
        (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
        app = tui_app.Agent6TUI(tmp_path)
        plan = {"type": "budget.update", "plan_used_percent": 40.0, "plan_cap": 2.0}
        async with app.run_test(size=(150, 40)) as pilot:
            await _show_dashboard(pilot)
            app._handle_event(_ev(type="session.start", user_task="x", mode="run"))
            app._handle_event(_ev(type="model.call", actor="worker", model="m"))
            app._handle_event(_ev(**plan, plan_observed_points=2.0))
            app._handle_event(_ev(type="session.resume"))
            app._handle_event(_ev(**plan, plan_observed_points=0.5))
            app._tick()
            await pilot.pause()
            top = str(app._dash.query_one("#top", widgets.Static).render())
            assert "(moved 0.5/2pt this run)" in top, top

    asyncio.run(scenario())


def test_budget_meter_reads_this_executions_spend_not_the_runs_total(
    tmp_path: pathlib.Path,
) -> None:
    """The budget percentage divides the execution's own spend by its cap.

    The cap re-arms each resume while usd_total stays cumulative.
    """

    async def scenario() -> None:
        (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(150, 40)) as pilot:
            await _show_dashboard(pilot)
            app._handle_event(_ev(type="session.start", user_task="x", mode="run"))
            app._handle_event(_ev(type="model.call", actor="worker", model="m"))
            app._handle_event(_ev(type="budget.update", usd_total=2.0, usd_cap=2.5))
            app._handle_event(_ev(type="session.resume"))
            app._handle_event(_ev(type="budget.update", usd_total=0.5, usd_cap=2.5))
            app._tick()
            await pilot.pause()
            top = str(app._dash.query_one("#top", widgets.Static).render())
            assert "budget: 20%" in top, top
            assert "$2.50" in top  # the cost figure stays cumulative

    asyncio.run(scenario())


def test_compact_now_drops_the_marker_for_a_live_run(tmp_path: pathlib.Path) -> None:
    """Session > Compact context now drops the compact.request marker; a finished run refuses."""
    import os

    async def scenario() -> None:
        (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
        (tmp_path / "manifest.json").write_text("{}")
        process.write_worker_pid(tmp_path, os.getpid())
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            assert ipc.read_compact_request(tmp_path) is None
            app.action_compact()
            await pilot.pause()
            assert ipc.read_compact_request(tmp_path) is not None  # marker dropped for the run
            app.action_clear()
            assert ipc.take_clear_request(tmp_path)
            # A finished run: the action refuses instead of dropping a marker.
            (tmp_path / "compact.request").unlink()
            app._handle_event(_ev(type="session.stop", reason="completed", verification="passed"))
            app.action_compact()
            app.action_clear()
            assert not ipc.clear_requested(tmp_path)
            await pilot.pause()
            assert ipc.read_compact_request(tmp_path) is None

    asyncio.run(scenario())


@pytest.mark.parametrize("draft", ["", "/cle"])
def test_external_steer_cannot_send_a_search(tmp_path: pathlib.Path, draft: str) -> None:
    """Enter to find the next match sent a message or ran /clear after a steer signal."""
    (tmp_path / "manifest.json").write_text(
        json.dumps({"mode": "run", "session_id": tmp_path.name})
    )
    process.write_worker_pid(tmp_path, os.getpid())
    (tmp_path / "logs.jsonl").write_text(
        json.dumps(_ev(type="session.start", mode="run", user_task="art")) + "\n",
        encoding="utf-8",
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test() as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "conversation")
            bar = app.screen.query_one(composer.SteerInput)
            await _settle_focus(pilot, bar)
            await pilot.press(*draft, "ctrl+f")
            field = app.screen.query_one("#find-text", widgets.Input)
            await _settle_focus(pilot, field)
            app._handle_event(_ev(type="steer.signalled", source="sigint"))
            app._tick()
            await pilot.pause()
            await pilot.press("a", "r")
            await pilot.press("enter")
            assert not ipc.clear_requested(tmp_path)
            assert not (tmp_path / "steer.answer").exists()
            assert app.focused is field and field.value == "ar"
            await pilot.press("escape")
            await _settle_focus(pilot, bar)
            assert bar.text == draft

    asyncio.run(scenario())


def test_payload_literal_does_not_swallow_a_real_steer(tmp_path: pathlib.Path) -> None:
    # The seed counts steers as the fold does: a payload quoting the event name must not inflate it.

    (tmp_path / "logs.jsonl").write_text(
        "".join(
            json.dumps(e) + "\n"
            for e in (
                _ev(type="session.start", user_task="x"),
                _ev(
                    type="tool.call",
                    name="run_command",
                    args={"argv": ["rg", "steer.signalled", "src/"]},
                ),
                _ev(type="model.call", actor="worker", model="kimi"),
            )
        ),
        encoding="utf-8",
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test() as pilot:
            await _show_dashboard(pilot)
            app._dash.query_one("#log").focus()
            await pilot.pause()
            for _ in range(50):  # let the reader thread replay the existing log
                await pilot.pause()
            assert app._seen_steer == 0
            assert app.state.steer_requests == 0
            app._handle_event(_ev(type="steer.signalled", source="sigint"))
            app._tick()
            await pilot.pause()
            assert app.focused is app._dash.query_one("#log")
            assert any(n.message.startswith("steering requested") for n in app._notifications)

    asyncio.run(scenario())


def test_historical_steer_request_does_not_grab_the_bar_on_open(tmp_path: pathlib.Path) -> None:
    # A stale steer request left by a detached Ctrl-C is not live; only one arriving later notifies.

    (tmp_path / "logs.jsonl").write_text(
        "".join(
            json.dumps(e) + "\n"
            for e in (
                _ev(type="session.start", user_task="fix it"),
                _ev(type="steer.signalled", source="sigint"),
                _ev(type="model.call", actor="worker", model="kimi"),
            )
        ),
        encoding="utf-8",
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test() as pilot:
            await _show_dashboard(pilot)
            app._dash.query_one("#log").focus()  # park focus off the default-focused bar
            await pilot.pause()
            for _ in range(50):  # let the reader thread replay the existing log
                await pilot.pause()
                if app.state.steer_requests >= 1:
                    break
            app._tick()
            await pilot.pause()
            assert app.state.steer_requests == 1  # the historical event WAS folded
            bar = app._dash.query_one("#dash-input", composer.SteerInput)
            assert app.focused is not bar  # but it did NOT grab the composer
            assert not any(n.message.startswith("steering requested") for n in app._notifications)
            app._handle_event(_ev(type="steer.signalled", source="sigint"))
            app._tick()
            await pilot.pause()
            assert app.focused is app._dash.query_one("#log")
            assert any(n.message.startswith("steering requested") for n in app._notifications)

    asyncio.run(scenario())


def test_toggle_and_log_viewer_keys(tmp_path: pathlib.Path) -> None:
    # Ctrl+D flips the views with a composer focused; the log viewer opens from the View menu.
    from agent6.ui.tui import dashboard, logview

    (tmp_path / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "user_task": "x"}) + "\n", encoding="utf-8"
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            assert app.screen is app._conv  # the conversation is the primary view
            await pilot.press("ctrl+d")  # show the dashboard
            await pilot.pause()
            assert isinstance(app.screen, dashboard.DashboardScreen)

            assert isinstance(app.focused, composer.SteerInput)  # the bar is the default focus
            depth = len(app.screen_stack)
            app._dash.action_view_logs()  # View menu / palette action (no bare letters)
            await pilot.pause()
            assert isinstance(app.screen, logview.LogScreen)
            await pilot.press("l")  # LogScreen (no input box) keeps its letters
            await pilot.pause()
            assert isinstance(app.screen, dashboard.DashboardScreen)
            assert len(app.screen_stack) == depth
            await pilot.press("ctrl+d")  # flip back to the conversation (bar focused)
            await pilot.pause()
            assert app.screen is app._conv
            await pilot.press("ctrl+d")  # and again to the dashboard
            await pilot.pause()
            assert isinstance(app.screen, dashboard.DashboardScreen)

    asyncio.run(scenario())


def test_task_filter_scopes_tools_log_and_diff(tmp_path: pathlib.Path) -> None:
    # Two tasks, each with a tool call and a commit; selecting one filters to its activity.
    def _nodes(cur_status: dict[str, str]) -> dict[str, object]:
        return {
            tid: {"title": t, "status": cur_status[tid], "parent_id": None, "children": []}
            for tid, t in (("t1", "Task one"), ("t2", "Task two"))
        }

    events = [
        {"type": "session.start", "user_task": "x"},
        {
            "type": "graph.update",
            "nodes": _nodes({"t1": "in_progress", "t2": "pending"}),
            "cursor": "t1",
        },
        {"type": "tool.call", "name": "read_file", "args_preview": {"path": "a.py"}},
        {"type": "diff.updated", "sha": "aaa", "patch": "diff --git a/a.py b/a.py\n+one"},
        {
            "type": "graph.update",
            "nodes": _nodes({"t1": "passed", "t2": "in_progress"}),
            "cursor": "t2",
        },
        {"type": "tool.call", "name": "apply_edit", "args_preview": {"path": "b.py"}},
        {"type": "diff.updated", "sha": "bbb", "patch": "diff --git a/b.py b/b.py\n+two"},
    ]
    (tmp_path / "logs.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(150, 42)) as pilot:
            for _ in range(60):
                await pilot.pause()
                if len(app.state.recent_diffs) >= 2:  # the last events emitted
                    break
            # Fold stamped each tool call + diff with the task in focus at the time.
            assert [tc.task_id for tc in app.state.tool_calls] == ["t1", "t2"]
            assert [d.task_id for d in app.state.recent_diffs] == ["t1", "t2"]

            dash = app._dash
            dash.render_state()  # the dashboard renders on demand while covered
            await pilot.pause()
            assert len(dash._visible_tools) == 2  # unfiltered: both

            def log_text() -> str:
                return " ".join(
                    strip.text for strip in dash.query_one("#log", widgets.RichLog).lines
                )

            def diff_text() -> str:
                return str(dash.query_one("#diff-body", widgets.Static).content)

            dash._selected_task_id = "t1"  # filter to task one (the handler re-renders)
            dash.render_state()
            await pilot.pause()
            assert [tc.name for tc in dash._visible_tools] == ["read_file"]
            assert "read_file" in log_text() and "apply_edit" not in log_text()
            assert "+one" in diff_text() and "+two" not in diff_text()

            dash._selected_task_id = "t2"
            dash.render_state()
            await pilot.pause()
            assert [tc.name for tc in dash._visible_tools] == ["apply_edit"]
            assert "apply_edit" in log_text() and "read_file" not in log_text()
            assert "+two" in diff_text() and "+one" not in diff_text()
            app._handle_event(_ev(type="diff.updated", sha="ccc", patch="", error="bad object"))
            dash.render_state()
            assert "bad object" in diff_text() and "+two" not in diff_text()

    asyncio.run(scenario())


def test_question_modal_multi_collects_all_answers() -> None:
    """A multi-question prompt returns every answer as a tuple aligned to the questions."""
    result: dict[str, tuple[str, ...] | None] = {}
    qs = (
        state_types.Question(question="Framework?", options=("React", "Vue")),
        state_types.Question(question="Component name?", options=()),
    )

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(modals.QuestionModal("q1", qs), lambda v: result.__setitem__("v", v))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test() as pilot:
            await pilot.pause()
            modal = app.screen
            assert isinstance(modal, modals.QuestionModal)
            modal.query_one("#opt-0-1", widgets.Button).press()  # pick "Vue" for the first question
            await pilot.pause()
            assert modal.query_one("#ans-0", widgets.Input).value == "Vue"
            modal.query_one("#ans-1", widgets.Input).value = "widget"  # type the second answer
            await pilot.press("ctrl+s")
            await pilot.pause()
            assert result.get("v") == ("Vue", "widget")  # both, aligned to the questions

    asyncio.run(scenario())


def test_conversation_is_the_primary_view(tmp_path: pathlib.Path) -> None:
    """Ctrl+D toggles the dashboard and back with the same conversation instance; Esc leaves."""
    from agent6.ui.tui import conversation, dashboard

    (tmp_path / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "user_task": "x"}) + "\n", encoding="utf-8"
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path, from_hub=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            assert isinstance(app.screen, conversation.ConversationScreen)
            first = app.screen
            await pilot.press("ctrl+d")
            await pilot.pause()
            assert isinstance(app.screen, dashboard.DashboardScreen)
            await pilot.press("ctrl+d")
            await pilot.pause()
            assert app.screen is first  # the same instance: nothing was rebuilt
            await pilot.press("escape")  # Esc on the primary view leaves for the hub
            await pilot.pause()
        assert app.return_value == tui_app.TuiExit()

    asyncio.run(scenario())


def test_dashboard_detects_a_dead_worker_and_tells_the_truth(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """A worker killed without a session.stop reads dead, and the composer routes to resume.

    The heartbeat probe flips the dir status; without it the dashboard spun "working…" forever,
    accepted steer with a toast and refused resume, the one correct action.
    """
    import json

    events = [
        {"type": "session.start", "session_id": "dead-01", "mode": "run", "user_task": "t"},
        {"type": "model.call", "actor": "worker", "model": "m", "provider": "p"},
    ]
    (tmp_path / "logs.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
    )
    (tmp_path / "worker.pid").write_text("999999999\nturn", encoding="utf-8")  # dead pid

    spawned: list[tuple[str, str]] = []

    def _fake_resume(
        _cwd: pathlib.Path,
        rid: str,
        *,
        steer: str = "",
        preset: str = "",
        model: str = "",
        effort: str = "",
        config_paths: object = (),
        flags: object = (),
    ) -> str:
        spawned.append((rid, steer))
        return ""

    monkeypatch.setattr(spawn, "spawn_detached_resume", _fake_resume)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await _show_dashboard(pilot)
            app._heartbeat_at = 0.0  # age the throttle so the probe fires
            app._tick()
            await pilot.pause()
            assert app.worker_lost is True
            assert app.session_controllable() is False
            body = str(app._dash.query_one("#stream-body", widgets.Static).render())
            assert "worker exited" in body
            assert "working…" not in body
            # The composer routes to resume (not a steer nobody will read).
            app.submit_instruction("carry on")
            await app.workers.wait_for_complete()
            assert spawned == [(tmp_path.name, "carry on")]
            # And action_resume resumes instead of refusing "still going".
            app.action_resume()
            await app.workers.wait_for_complete()
            assert len(spawned) == 2

    asyncio.run(scenario())


def test_dashboard_heartbeat_ticks_while_active(tmp_path: pathlib.Path) -> None:
    """A live but silent run shows a ticking "working… Ns" heartbeat."""
    import json

    events = [
        {"type": "session.start", "session_id": "live-01", "mode": "run", "user_task": "t"},
        {"type": "model.call", "actor": "worker", "model": "m", "provider": "p"},
    ]
    (tmp_path / "logs.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
    )
    # A run with no worker.pid is one whose worker exited, and it shows no ticking heartbeat.
    (tmp_path / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")

    import re

    def _seconds(text: str) -> int:
        m = re.search(r"working… (\d+)s", text)
        return int(m.group(1)) if m else 0

    async def scenario() -> str:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await _show_dashboard(pilot)

            def advanced() -> bool:
                app._tick()
                return (
                    _seconds(str(app._dash.query_one("#stream-body", widgets.Static).render())) >= 1
                )

            # The heartbeat needs real wall time (at least 1s since the last event), so poll for it.
            await waits.wait_for(pilot, advanced, "the working… heartbeat to advance", timeout=15.0)
            return str(app._dash.query_one("#stream-body", widgets.Static).render())

    text = asyncio.run(scenario())
    assert "working…" in text
    assert _seconds(text) >= 1  # the heartbeat advanced


def test_tick_survives_an_empty_screen_stack(tmp_path: pathlib.Path) -> None:
    """A tick on an empty screen stack is a no-op, the steer-request routing path included.

    A tick landing in teardown's window hit the raising App.screen property and crashed the app.
    """

    async def scenario() -> None:
        (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            # Empty the stack only around the synchronous tick, so teardown still finds its screens.
            stack = app._screen_stack
            saved = list(stack)
            stack.clear()
            app._seen_steer = -1
            app._tick()
            stack.extend(saved)

    asyncio.run(scenario())


def test_dashboard_follows_live_appends_after_attach(tmp_path: pathlib.Path) -> None:
    """Events appended after attach appear; the view is not a frozen snapshot."""
    import json

    logs = tmp_path / "logs.jsonl"

    def append(events: list[dict[str, object]]) -> None:
        with logs.open("a", encoding="utf-8") as fh:
            for e in events:
                fh.write(json.dumps(e) + "\n")

    logs.write_text("", encoding="utf-8")
    append(
        [
            {"type": "session.start", "session_id": "live-02", "mode": "run", "user_task": "t"},
            {"type": "tool.call", "name": "read_file", "args_preview": {"path": "a.py"}},
            {"type": "tool.result", "name": "read_file", "ok": True, "summary": "1 byte"},
        ]
    )

    async def scenario() -> int:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await _show_dashboard(pilot)

            def rows() -> int:
                app._tick()
                return app._dash.query_one("#tools", widgets.DataTable).row_count

            # Wait through the reader thread's initial fold, not a fixed budget.
            await waits.wait_for(pilot, lambda: rows() >= 1, "the attach-time fold", timeout=15.0)
            before = app._dash.query_one("#tools", widgets.DataTable).row_count
            # The background process appends a new turn AFTER we attached.
            append(
                [
                    {"type": "tool.call", "name": "apply_edit", "args_preview": {"path": "a.py"}},
                    {"type": "tool.result", "name": "apply_edit", "ok": True, "summary": "applied"},
                ]
            )
            await waits.wait_for(pilot, lambda: rows() > before, "the appended turn", timeout=15.0)
            return app._dash.query_one("#tools", widgets.DataTable).row_count

    assert asyncio.run(scenario()) == 2


def test_composer_compact_directive_routes_to_compact_request(tmp_path: pathlib.Path) -> None:
    """A composer `/compact <focus>` on a live run is a compact request; `/pin` stays a steer."""
    import json
    import os

    events = [
        {"type": "session.start", "session_id": "live-01", "mode": "run", "user_task": "t"},
        {"type": "model.call", "actor": "worker", "model": "m", "provider": "p"},
    ]
    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "logs.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
    )
    (tmp_path / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")  # live

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await _show_dashboard(pilot)
            app.submit_instruction("/compact keep the auth decisions")
            await pilot.pause()
            assert (tmp_path / "compact.request").read_text(encoding="utf-8") == (
                "keep the auth decisions"
            )
            assert not (tmp_path / "steer.answer").exists()
            assert not (tmp_path / "steer.request").exists()
            app.submit_instruction("/pin keep the API stable")
            await pilot.pause()
            assert (tmp_path / "steer.answer").read_text(encoding="utf-8") == (
                "/pin keep the API stable"
            )

    asyncio.run(scenario())


def test_the_composer_title_shows_its_brackets(tmp_path: pathlib.Path) -> None:
    """A continuation label must not lose its brackets to border markup."""
    import os

    from rich import markup

    async def scenario() -> None:
        (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
        (tmp_path / "manifest.json").write_text("{}")
        process.write_worker_pid(tmp_path, os.getpid())
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            bar = app._conv.query_one("#conv-input", composer.SteerInput)
            bar.set_mode(mode="resume", continue_as="fork [test]")
            assert bar.border_title == markup.escape("continue as fork [test]")

    asyncio.run(scenario())


@pytest.mark.parametrize("exit_on_end", [False, True])
def test_the_menu_bar_title_keeps_the_tasks_brackets(
    tmp_path: pathlib.Path, exit_on_end: bool
) -> None:
    """The first conversation frame names the visible screen and treats the task as text."""

    async def scenario() -> None:
        (tmp_path / "logs.jsonl").write_text(
            json.dumps(_ev(type="session.start", user_task="fix [wip] parser", mode="run"))
            + "\n"
            + json.dumps(_ev(type="session.stop", reason="finish_session", verification="passed"))
            + "\n",
            encoding="utf-8",
        )
        app = tui_app.Agent6TUI(tmp_path, exit_on_end=exit_on_end)
        async with app.run_test(size=(120, 30)) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation")
            if exit_on_end:
                await waits.wait_for(pilot, lambda: app._end_hold, "the end hold")
            await pilot.pause()
            title = app.screen._compositor.render_strips()[0].text
            assert "conversation · fix [wip] parser" in title
            if exit_on_end:
                assert "passed · Ctrl+Q to leave" in title

    asyncio.run(scenario())


def test_the_hidden_detail_level_says_what_it_hides(tmp_path: pathlib.Path) -> None:
    """At detail "hidden" the view says what is hidden and the key that shows it.

    It painted the empty-conversation placeholder over a run in its first minutes.
    """
    import json

    events = [
        {"type": "session.start", "mode": "run", "user_task": "look"},
        {"type": "model.thinking_delta", "text": "let me look"},
        {"type": "tool.call", "name": "read_file", "args_preview": {"path": "a.py"}},
        {"type": "tool.result", "name": "read_file", "ok": True, "summary": "40 lines"},
    ]
    (tmp_path / "logs.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            screen = app._conv
            screen._detail = "hidden"
            screen._reload()
            await pilot.pause()
            tail = str(screen._tail_widget().render())
            assert "no conversation" not in tail
            assert "hidden at this detail level" in tail and "Ctrl+T" in tail
            assert "crashed or killed" in tail  # no worker wrote the end: both hold
            # A call in flight renders no sealed line at any level; the note is for hidden alone.
            (tmp_path / "logs.jsonl").write_text(
                json.dumps(events[0]) + "\n" + json.dumps(events[2]) + "\n", encoding="utf-8"
            )
            screen._detail = "collapsed"
            screen._reload()
            await pilot.pause()
            assert "hidden at this detail level" not in str(screen._tail_widget().render())

    asyncio.run(scenario())


def test_dashboard_names_the_manifests_driver_before_the_first_call(tmp_path: pathlib.Path) -> None:
    """Before any model.call the header names the driver and says the worker is starting.

    The first call then supplies the actor and model shown with its in-flight beat.
    """
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "mode": "plan",
                "session_id": tmp_path.name,
                "user_task": "t",
                "models": {"driver": {"provider": "p", "model": "m0"}},
            }
        ),
        encoding="utf-8",
    )
    logs = tmp_path / "logs.jsonl"
    logs.write_text("", encoding="utf-8")
    (tmp_path / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(150, 40)) as pilot:
            await _show_dashboard(pilot)
            top = str(app._dash.query_one("#top", widgets.Static).render())
            body = str(app._dash.query_one("#stream-body", widgets.Static).render())
            assert "actor: planner / m0" in top
            assert "starting" in top and "starting" in body
            with logs.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(_ev(type="session.start", user_task="t", mode="plan")) + "\n")
                fh.write(
                    json.dumps(_ev(type="model.call", actor="planner", model="m1", provider="p"))
                    + "\n"
                )
            await waits.wait_for(
                pilot,
                lambda: (
                    app.state.last_model_call is not None and app.state.last_model_call.in_flight
                ),
                "the first model call",
            )
            app._tick()
            await pilot.pause()
            top = str(app._dash.query_one("#top", widgets.Static).render())
            assert "actor: planner / m1" in top
            app._handle_event(_ev(type="model.result", actor="planner", ok=True))
            app._tick()
            body = str(app._dash.query_one("#stream-body", widgets.Static).render())
            assert "Model idle" in body

    asyncio.run(scenario())


def test_the_header_names_the_role_a_session_runs_as_beside_its_own_calls(
    tmp_path: pathlib.Path,
) -> None:
    """The actor stays the mode's role; a helper's call names none; a resume can pick another."""

    def runs_as(role: str, model: str) -> None:
        driver = {"provider": "p", "model": model}
        models = {"driver": driver, "driver_role": role}
        record = {"mode": "run", "session_id": tmp_path.name, "user_task": "t", "models": models}
        (tmp_path / "manifest.json").write_text(json.dumps(record), encoding="utf-8")

    runs_as("small", "gpt-6.1-terra")
    (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(150, 40)) as pilot:
            await _show_dashboard(pilot)

            def actor_after(*events: dict[str, Any]) -> str:
                for event in events:
                    app._handle_event(event)
                app._tick()
                top = str(app._dash.query_one("#top", widgets.Static).render())
                return top.partition("actor: ")[2].partition(" · ")[0]

            def call(actor: str, model: str, execution: str) -> dict[str, Any]:
                return _ev(
                    type="model.call",
                    actor=actor,
                    model=model,
                    provider="p",
                    execution_id=execution,
                )

            assert actor_after() == "worker / gpt-6.1-terra (small)"
            begun = _ev(type="session.start", user_task="t", mode="run", execution_id="one")
            own = call("worker", "gpt-6.1-terra", "one")
            assert actor_after(begun, own).startswith("worker / gpt-6.1-terra (small)")
            side = call("helper:gist", "claude-base", "one")
            assert "(small)" not in actor_after(side)
            assert actor_after(own).startswith("worker / gpt-6.1-terra (small)")
            runs_as("deep", "claude-opus-5-6")
            again = _ev(type="session.resume", user_task="t", execution_id="two")
            assert actor_after(again) == "worker / claude-opus-5-6 (deep)"
            other = call("worker", "claude-opus-5-6", "two")
            assert actor_after(other).startswith("worker / claude-opus-5-6 (deep)")

    asyncio.run(scenario())


def test_dashboard_does_not_call_a_dead_driverless_run_idle(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing driver supplies no actor label, not an idle state.

    A worker that died launching reads dead, while the unknown actor label is cached from the
    manifest rather than a manifest read on every heartbeat.
    """
    (tmp_path / "manifest.json").write_text(
        json.dumps({"mode": "run", "session_id": tmp_path.name, "user_task": "t"}),
        encoding="utf-8",
    )
    (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "worker.pid").write_text("999999999\nturn", encoding="utf-8")
    real = manifest.read_manifest
    reads: list[int] = []

    def _counted(session_dir: pathlib.Path) -> object:
        reads.append(1)
        return real(session_dir)

    monkeypatch.setattr(manifest, "read_manifest", _counted)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(150, 40)) as pilot:
            await _show_dashboard(pilot)
            before = len(reads)
            header = app._dash.query_one(dashboard_header.RunHeader)
            assert {header._driver() for _ in range(4)} == {("(unknown)", "")}
            assert len(reads) - before <= 1
            top = str(app._dash.query_one("#top", widgets.Static).render())
            assert "dead" in top
            assert "idle" not in top

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["local", "container"])
def test_every_dashboard_pane_is_titled_and_the_run_widget_stays_short(
    tmp_path: pathlib.Path, transport: str
) -> None:
    """Pin the titles: the top was loose actor and environment lines, and panes had no names."""

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(140, 40)) as pilot:
            await _show_dashboard(pilot)
            target: dict[str, Any] = {
                "transport": transport,
                "host_root": "/repo",
                "command_root": "/repo",
                "user": "1000:1000",
                "home": "/home/u",
                "environment": {"inherit": True, "variable_names": []},
                "controls": [],
            }
            run = {"execution_id": "e1"}
            app._handle_event(_ev(type="session.start", user_task="t", mode="run", **run))
            app._handle_event(_ev(type="execution.target", target_id="abc", target=target, **run))
            app._handle_event(_ev(type="model.call", actor="worker", model="m", provider="p"))
            app._tick()
            await pilot.pause()
            assert app.state.targets.current is not None
            dash = app._dash
            dash.render_state()
            await pilot.pause()
            panes = ("#top", "#plan", "#stream", "#tools", "#log", "#diff")
            assert {name: str(dash.query_one(name).border_title) for name in panes} == {
                "#top": f"session: {tmp_path.name}",
                "#plan": "tasks",
                "#stream": "worker output",
                "#tools": "tools: 0",
                "#log": "log",
                "#diff": "diff",
            }
            assert not dash.query_one("#plan", widgets.Tree).show_root
            lines = str(dash.query_one("#top", widgets.Static).render()).split("\n")
            # A run on the local host needs no line for where its commands run.
            where = "environment: container · commands /repo"
            assert lines[2:] == ([where] if transport == "container" else [])
            assert lines[1].startswith("actor: worker / m")

    asyncio.run(scenario())


def test_the_dashboard_header_leads_with_the_status_and_never_wraps(tmp_path: pathlib.Path) -> None:
    """A long model id pushed "stopped · max turns" onto a line of its own, split mid-phrase.

    The status leads line 1 and every header line ends in an ellipsis before it would wrap.
    """

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(100, 40)) as pilot:
            await _show_dashboard(pilot)
            model = "moonshotai/kimi-k2.7-code-20260612-with-a-very-long-suffix"
            app._handle_event(_ev(type="session.start", user_task="t " * 80, mode="run"))
            app._handle_event(_ev(type="model.call", actor="worker", model=model, provider="p"))
            app._handle_event(
                _ev(type="session.stop", verification="unverified", reason="max_turns")
            )
            app._tick()
            await pilot.pause()
            await pilot.pause()
            top = app._dash.query_one("#top", widgets.Static)
            lines = str(top.render()).split("\n")
            assert lines[0].startswith("stopped · max turns")
            assert lines[1].startswith("actor: worker / moonshotai/kimi")
            assert all(len(line) <= top.content_size.width for line in lines)
            assert lines[1].endswith("…")

    asyncio.run(scenario())


def test_a_short_dashboard_keeps_the_opening_job_above_the_log(tmp_path: pathlib.Path) -> None:
    """The message box folded the task list into a count, even for a lone job."""

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await _show_dashboard(pilot)
            dash = app._dash
            bar = dash.query_one("#dash-input", composer.SteerInput)
            bar.focus()
            await _settle_focus(pilot, bar)
            tree = dash.query_one("#plan", widgets.Tree)
            nodes: dict[str, object] = {}
            for i, title in enumerate(("Open the index", "Check links"), 1):
                nodes[str(i)] = {
                    "title": title,
                    "status": "in_progress" if i == 1 else "pending",
                    "children": [],
                    "parent_id": None,
                }
                app._handle_event(_ev(type="graph.update", cursor="1", nodes=nodes))
                app._tick()
                await pilot.pause()
                assert app.focused is bar
                lines = dash._compositor.render_strips()
                assert "Open the index" in lines[tree.region.y + 1].text
                assert title in lines[tree.region.y + i].text
                assert tree.region.height == 4
                assert dash.query_one("#log").region.height > 3
            tree.focus()
            await _settle_focus(pilot, tree)
            await pilot.press("end", "enter")
            assert dash._selected_task_id == "2"
            dash.query_one("#tools").focus()
            await waits.wait_for(pilot, lambda: dash.query_one("#tools").region.height > 3, "tools")
            assert tree.region.height == 4
            bar.focus()
            await _settle_focus(pilot, bar)
            await pilot.press("x")
            assert bar.text == "x"
            assert dash._selected_task_id == "2"

    asyncio.run(scenario())


def test_a_short_terminal_dashboard_shows_one_pane_row_at_a_time(tmp_path: pathlib.Path) -> None:
    """At 80x24 every pane got a line or two.

    Below 28 rows the dashboard folds to the row holding focus (the log and diff otherwise) plus a
    summary line, and Tab still reaches a folded pane, which unfolds it.
    """

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await _show_dashboard(pilot)
            app._handle_event(_ev(type="session.start", user_task="x", mode="run"))
            app._handle_event(_ev(type="tool.call", name="read_file", args={"path": "a.py"}))
            app._tick()
            await pilot.pause()
            dash = app._dash
            assert dash.has_class("-compact")
            tools = dash.query_one("#tools", widgets.DataTable)
            assert tools.region.height == 0 and dash.query_one("#log").region.height > 3
            summary = str(dash.query_one("#summary", widgets.Static).render())
            assert "1 tool call · last read_file" in summary
            tools.focus()
            # The fold follows the focus through a relayout, a frame or more away under load.
            await waits.wait_for(pilot, lambda: tools.region.height > 3, "the tools pane unfolded")
            assert dash.query_one("#body").region.height == 0
            await pilot.resize_terminal(120, 40)
            await waits.wait_for(pilot, lambda: not dash.has_class("-compact"), "the wide layout")
            assert dash.query_one("#log").region.height > 3

    asyncio.run(scenario())


def test_the_compact_summary_counts_the_runs_tool_calls_not_the_window(
    tmp_path: pathlib.Path,
) -> None:
    """The compact summary counts the run's calls past the bounded window, finish call excluded."""
    events: list[dict[str, object]] = [
        _ev(type="session.start", session_id=tmp_path.name, mode="run", user_task="t"),
        _ev(type="model.call", actor="worker", model="m", provider="p"),
        _ev(type="model.result", actor="worker", ok=True),
    ]
    for i in range(60):
        events.append(_ev(type="tool.call", name="read_file", args={"path": f"f{i}.py"}))
        events.append(_ev(type="tool.result", name="read_file", ok=True, summary="12 bytes"))
    events += [
        _ev(type="tool.call", name="finish_session", args={"summary": "Read it all."}),
        _ev(type="tool.result", name="finish_session", ok=True, summary="finish_session"),
        _ev(type="session.stop", verification="passed", reason="finish_session"),
    ]
    (tmp_path / "logs.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")
            await pilot.pause()
            body = "\n".join(
                str(w.content) for w in app._conv.query(".conv-chunk").results(widgets.Static)
            )
            assert "60 tool calls" in body
            await pilot.press("ctrl+d")
            await waits.wait_for(pilot, lambda: _screen_is(app, "_dash"), "the dashboard screen")
            app._tick()
            await pilot.pause()
            dash = app._dash
            assert dash.has_class("-compact")
            summary = str(dash.query_one("#summary", widgets.Static).render())
            assert "60 tool calls · last finish_session ✓" in summary

    asyncio.run(scenario())


def test_a_queued_question_pops_no_modal_until_asked_for(tmp_path: pathlib.Path) -> None:
    """A queued question is announced, opened on request, kept by Esc and answered by Send."""
    folded = state.fold_session(
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {
                "type": "question.prompt",
                "id": "question-2",
                "questions": [{"question": "Which DB?", "options": ["pg", "sqlite"]}],
                "wait": False,
            },
        ]
    )

    class _Host(textual_app.App[None]):
        def __init__(self) -> None:
            super().__init__()
            self.dispatcher = prompts.PromptDispatcher(
                self, answerable=lambda: False, lost="lost", menu="Session"
            )
            self.notices: list[str] = []

        def notify(self, message: Any, **kwargs: Any) -> None:  # pyrefly: ignore[missing-override-decorator]
            self.notices.append(str(message))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test() as pilot:
            await pilot.pause()
            app.dispatcher.dispatch(tmp_path, folded)
            app.dispatcher.dispatch(tmp_path, folded)
            await pilot.pause()
            assert not isinstance(app.screen, modals.QuestionModal)
            assert [n for n in app.notices if "question-2 queued" in n] == [
                "question-2 queued: Which DB?\nSession menu: Answer a question"
            ]
            assert app.dispatcher.open_pending(tmp_path, folded) is True
            await pilot.pause()
            assert isinstance(app.screen, modals.QuestionModal) and app.screen.queued
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, modals.QuestionModal)
            assert not ipc_questions.question_answers_written(tmp_path, "question-2")
            # Esc names the set and where it opens again, with no draft to keep.
            assert app.notices[-1] == "question-2 left unanswered\nSession menu: Answer a question"
            assert app.dispatcher.open_pending(tmp_path, folded) is True
            await pilot.pause()
            modal = app.screen
            assert isinstance(modal, modals.QuestionModal)
            modal.query_one("#opt-0-0", widgets.Button).press()
            await pilot.pause()
            await pilot.press("ctrl+s")
            await pilot.pause()
            assert "question-2 answer saved; the resume delivers it" in app.notices
            # The answer file is on disk until the run reads it: the question is not offered again.
            assert app.dispatcher.open_pending(tmp_path, folded) is False
            assert ipc_questions.read_question_answers(tmp_path, "question-2", timeout_s=1.0) == (
                "pg",
            )

    asyncio.run(scenario())


def test_a_waiting_question_of_a_dead_run_is_answered_for_the_resume(
    tmp_path: pathlib.Path,
) -> None:
    """A question a dead worker left waiting opens no modal on its own.

    The Session menu answers it.
    """
    folded = state.fold_session(
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {
                "type": "question.prompt",
                "id": "question-1",
                "questions": [{"question": "Which DB?", "options": ["pg", "sqlite"]}],
            },
        ]
    )

    class _Host(textual_app.App[None]):
        def __init__(self) -> None:
            super().__init__()
            self.dispatcher = prompts.PromptDispatcher(
                self, answerable=lambda: False, lost="lost", menu="Session"
            )
            self.notices: list[str] = []

        def notify(self, message: Any, **kwargs: Any) -> None:  # pyrefly: ignore[missing-override-decorator]
            self.notices.append(str(message))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test() as pilot:
            await pilot.pause()
            app.dispatcher.dispatch(tmp_path, folded)
            app.dispatcher.dispatch(tmp_path, folded)
            await pilot.pause()
            assert not isinstance(app.screen, modals.QuestionModal)
            assert len([n for n in app.notices if "Session menu: Answer a question" in n]) == 1
            assert app.dispatcher.open_pending(tmp_path, folded) is True
            await pilot.pause()
            modal = app.screen
            assert isinstance(modal, modals.QuestionModal) and modal.queued
            modal.query_one("#opt-0-0", widgets.Button).press()
            await pilot.pause()
            await pilot.press("ctrl+s")
            await pilot.pause()
            assert app.dispatcher.open_pending(tmp_path, folded) is False  # the file waits
            assert ipc_questions.read_question_answers(tmp_path, "question-1", timeout_s=1.0) == (
                "pg",
            )

    asyncio.run(scenario())


def test_child_header_reads_the_parents_rationale(tmp_path: pathlib.Path) -> None:
    """The rendered child header reads group facts from the parent's manifest."""
    runs = tmp_path / "sessions" / "runs"
    child = runs / "child"
    parent = runs / "fan"
    child.mkdir(parents=True)
    parent.mkdir()
    (child / "manifest.json").write_text(
        json.dumps(
            {
                "mode": "run",
                "placement": {"group": "fan", "rank": 1, "of": 2, "winner": True},
            }
        ),
        encoding="utf-8",
    )
    (parent / "manifest.json").write_text(
        json.dumps(
            {
                "comparison": {
                    "group": "fan",
                    "ranking": ["child", "other"],
                    "ranked_by": "judge",
                    "rationale": "covers the edge case",
                    "judge_cost_usd": 0.0123,
                }
            }
        ),
        encoding="utf-8",
    )
    (child / "logs.jsonl").write_text("", encoding="utf-8")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(child)
        async with app.run_test(size=(140, 40)) as pilot:
            await _show_dashboard(pilot)
            app._tick()
            await pilot.pause()
            top = str(app._dash.query_one("#top", widgets.Static).render())
            assert "rank 1/2 · winner · judge ($0.01)" in top
            assert "covers the edge case" in top

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "modal",
    [
        modals.TextModal("Detail", "Text"),
        modals.ToolCallDetailModal("read_file", True, "path", "ok"),
    ],
)
def test_read_only_views_have_one_frame(modal: textual_screen.ModalScreen[None]) -> None:
    """The dialog frame encloses the text without a frame around each read-only field."""

    async def scenario() -> None:
        app = _ModalHost(modal)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            rows = app.screen._compositor.render_strips()
            assert sum(row.text.count("╭") for row in rows) == 1

    asyncio.run(scenario())


def test_child_cannot_clear_or_compact(tmp_path: pathlib.Path) -> None:
    (tmp_path / "manifest.json").write_text('{"parallel":{"parent":"source-AAAA11"}}')
    app = tui_app.Agent6TUI(tmp_path)
    assert not app.check_action("clear", ())
    assert not app.check_action("compact", ())


def test_child_composer_does_not_offer_context_commands(tmp_path: pathlib.Path) -> None:
    import os

    (tmp_path / "manifest.json").write_text('{"parallel":{"parent":"source-AAAA11"}}')
    (tmp_path / "logs.jsonl").write_text("")
    process.write_worker_pid(tmp_path, os.getpid())

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await _show_dashboard(pilot)
            bar = app._dash.query_one("#dash-input", widgets.TextArea)
            assert "/clear" not in str(bar.border_title) and "/compact" not in str(bar.border_title)
            bar.focus()
            await pilot.press("/", "c", "l", "tab")
            assert bar.text == "/cl"

    asyncio.run(scenario())
