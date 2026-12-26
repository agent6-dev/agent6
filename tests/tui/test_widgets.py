# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Shared form widgets keep their keyboard and mouse state visible."""

from __future__ import annotations

import asyncio
from typing import override

from textual import app as textual_app
from textual import containers, widgets
from textual.widgets._select import SelectCurrent, SelectOverlay

from agent6.ui.tui import dashboard_tasks, forms
from agent6.viewmodel.session import records
from tests.tui import waits


class _ChoiceScrollHost(textual_app.App[None]):
    CSS = "#scroll { height: 6; width: 40; } #before { height: 10; }"

    @override
    def compose(self) -> textual_app.ComposeResult:
        with containers.VerticalScroll(id="scroll"):
            yield widgets.Static("before", id="before")
            yield forms.ChoiceField(tuple(f"option-{i}" for i in range(12)), "option-0")

    def on_mount(self) -> None:
        self.query_one(forms.ChoiceField).focus()


def test_choice_cursor_stays_visible_below_prior_content() -> None:
    async def scenario() -> None:
        app = _ChoiceScrollHost()
        async with app.run_test(size=(50, 15)) as pilot:
            await pilot.pause()
            await pilot.press("down")
            await pilot.pause()
            field = app.query_one(forms.ChoiceField)
            scroll = app.query_one("#scroll", containers.VerticalScroll)
            cursor_y = field.content_region.y + field._cursor
            assert (
                scroll.scrollable_content_region.y
                <= cursor_y
                < scroll.scrollable_content_region.bottom
            )

    asyncio.run(scenario())


class _ChoiceWidthHost(textual_app.App[None]):
    CSS = "ChoiceField { width: 12; }"

    @override
    def compose(self) -> textual_app.ComposeResult:
        yield forms.ChoiceField(
            ("abcdefghijklmnopqrstuvwxyz", "second"), "abcdefghijklmnopqrstuvwxyz"
        )


def test_choice_options_each_use_one_screen_row() -> None:
    async def scenario() -> None:
        app = _ChoiceWidthHost()
        async with app.run_test(size=(30, 10)) as pilot:
            await pilot.pause()
            field = app.query_one(forms.ChoiceField)
            assert field.region.height == field._row_count

    asyncio.run(scenario())


class _ChoiceChangeHost(textual_app.App[None]):
    def __init__(self) -> None:
        super().__init__()
        self.changes = 0

    @override
    def compose(self) -> textual_app.ComposeResult:
        yield forms.ChoiceField(("first", "second"), "first")

    def on_mount(self) -> None:
        self.query_one(forms.ChoiceField).focus()

    def on_choice_field_changed(self) -> None:
        self.changes += 1


def test_choice_posts_changed_only_when_the_selection_changes() -> None:
    async def scenario() -> None:
        app = _ChoiceChangeHost()
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("space")
            await pilot.pause()
            assert app.changes == 0
            await pilot.press("down", "space")
            await pilot.pause()
            assert app.query_one(forms.ChoiceField).value == "second"
            assert app.changes == 1

    asyncio.run(scenario())


class _ChoiceCustomHost(textual_app.App[None]):
    @override
    def compose(self) -> textual_app.ComposeResult:
        yield forms.ChoiceField(("fixed",), "abc", allow_custom=True)

    def on_mount(self) -> None:
        self.query_one(forms.ChoiceField).focus()


def test_choice_custom_caret_follows_left_and_right() -> None:
    async def scenario() -> None:
        app = _ChoiceCustomHost()
        async with app.run_test() as pilot:
            await pilot.pause()
            field = app.query_one(forms.ChoiceField)
            await pilot.press("left")
            await pilot.pause()
            assert "[x] ab▌c" in field.render().plain
            await pilot.press("X")
            await pilot.pause()
            assert field.value == "abXc"
            assert "[x] abX▌c" in field.render().plain
            await pilot.press("right")
            await pilot.pause()
            assert "[x] abXc▌" in field.render().plain

    asyncio.run(scenario())


class _TypeaheadScrollHost(textual_app.App[None]):
    CSS = "#scroll { height: 6; width: 40; } #before { height: 10; }"

    @override
    def compose(self) -> textual_app.ComposeResult:
        with containers.VerticalScroll(id="scroll"):
            yield widgets.Static("before", id="before")
            yield forms.TypeaheadField("", [f"option-{i}" for i in range(10)])

    def on_mount(self) -> None:
        self.query_one(forms.TypeaheadField).focus()


def test_typeahead_highlight_stays_visible_when_completions_expand() -> None:
    async def scenario() -> None:
        app = _TypeaheadScrollHost()
        async with app.run_test(size=(50, 15)) as pilot:
            await pilot.pause()
            await pilot.press("down")
            await pilot.pause()
            field = app.query_one(forms.TypeaheadField)
            scroll = app.query_one("#scroll", containers.VerticalScroll)
            highlight_y = field.content_region.y + field._index + 1
            assert (
                scroll.scrollable_content_region.y
                <= highlight_y
                < scroll.scrollable_content_region.bottom
            )

    asyncio.run(scenario())


class _TypeaheadWidthHost(textual_app.App[None]):
    CSS = "TypeaheadField { width: 12; }"

    @override
    def compose(self) -> textual_app.ComposeResult:
        yield forms.TypeaheadField("abcdefghijklmnopqrstuvwxyz", ["one"])

    def on_mount(self) -> None:
        self.query_one(forms.TypeaheadField).focus()


def test_typeahead_text_line_never_wraps() -> None:
    async def scenario() -> None:
        app = _TypeaheadWidthHost()
        async with app.run_test(size=(30, 10)) as pilot:
            await pilot.pause()
            field = app.query_one(forms.TypeaheadField)
            assert field.region.height == 2  # text line plus one completion

    asyncio.run(scenario())


def test_typeahead_caret_follows_left_and_right() -> None:
    async def scenario() -> None:
        app = _TypeaheadRefreshHost()
        async with app.run_test() as pilot:
            await pilot.pause()
            field = app.query_one(forms.TypeaheadField)
            await pilot.press("left")
            await pilot.pause()
            assert field.render().plain.startswith("curren▌t\n")
            await pilot.press("right")
            await pilot.pause()
            assert field.render().plain.startswith("current▌\n")

    asyncio.run(scenario())


class _TypeaheadRefreshHost(textual_app.App[None]):
    @override
    def compose(self) -> textual_app.ComposeResult:
        yield forms.TypeaheadField("current", ["alpha", "beta"])

    def on_mount(self) -> None:
        self.query_one(forms.TypeaheadField).focus()


def test_typeahead_live_refresh_preserves_highlighted_value() -> None:
    async def scenario() -> None:
        app = _TypeaheadRefreshHost()
        async with app.run_test() as pilot:
            await pilot.pause()
            field = app.query_one(forms.TypeaheadField)
            await pilot.press("down")
            assert field.value == "alpha"
            field.set_completions(["zeta", "alpha", "beta"])
            await pilot.pause()
            assert field.value == "alpha"

    asyncio.run(scenario())


def test_a_value_longer_than_the_row_scrolls_under_the_caret() -> None:
    """The row shows the slice around the cursor, so the caret of a long value stays visible."""
    import asyncio

    from textual import geometry

    value = "anthropic/claude-opus-4-1"

    class Host(textual_app.App[None]):
        CSS = "TypeaheadField { width: 16; }"

        @override
        def compose(self) -> textual_app.ComposeResult:
            yield forms.TypeaheadField(value, ["one"])

        def on_mount(self) -> None:
            self.query_one(forms.TypeaheadField).focus()

    async def scenario() -> list[str]:
        app = Host()
        async with app.run_test(size=(40, 12)) as pilot:
            await pilot.pause()
            field = app.query_one(forms.TypeaheadField)
            await pilot.press("left")
            await pilot.pause()
            strips = field.render_lines(geometry.Region(0, 0, field.size.width, field.size.height))
            return ["".join(segment.text for segment in strip) for strip in strips]

    rows = asyncio.run(scenario())
    assert any("\u258c" in row for row in rows), rows
    assert all(len(row) <= 16 for row in rows), rows


class _TypeaheadRowsHost(textual_app.App[None]):
    @override
    def compose(self) -> textual_app.ComposeResult:
        yield forms.TypeaheadField("gpt", ["gpt-5", "gpt-6"])

    def on_mount(self) -> None:
        self.query_one(forms.TypeaheadField).focus()


def test_typeahead_rows_sit_under_the_text_line() -> None:
    """The completion rows start in the text line's first column; the bar marks the chosen row."""

    async def scenario() -> None:
        app = _TypeaheadRowsHost()
        async with app.run_test(size=(40, 10)) as pilot:
            await pilot.pause()
            field = app.query_one(forms.TypeaheadField)
            lines = field.render().plain.splitlines()
            assert lines[0].startswith("gpt▌")
            assert [line.rstrip() for line in lines[1:]] == ["gpt-5", "gpt-6"]

    asyncio.run(scenario())


class _PickerRowHost(textual_app.App[None]):
    CSS = "#row { dock: bottom; height: 1; margin-bottom: 3; padding: 0 1; }"

    @override
    def compose(self) -> textual_app.ComposeResult:
        modes = [("run", "run"), ("plan", "plan"), ("ask", "ask")]
        with containers.Horizontal(id="row"):
            yield forms.Picker(modes, value="run", allow_blank=False, id="a")
            yield forms.Picker(
                [(_LONG, _LONG), ("o/b", "o/b")], value=_LONG, allow_blank=False, id="b"
            )


_LONG = "provider/a-model-name-far-too-long-for-the-row"


def test_picker_list_opens_above_its_field() -> None:
    """The list opens upward, clear of the field and the composer, in the field's column."""

    async def scenario() -> None:
        app = _PickerRowHost()
        async with app.run_test(size=(80, 20)) as pilot:
            picker = app.query_one("#a", forms.Picker)
            picker.focus()
            await pilot.press("enter")
            await pilot.pause()
            field = picker.query_one(SelectCurrent).region
            overlay = picker.query_one(SelectOverlay).region
            assert overlay.bottom == field.y
            assert overlay.height == 3 + 2
            assert overlay.x == field.x - 1
            assert overlay.width >= field.width + 2

    asyncio.run(scenario())


def test_the_last_picker_in_a_row_ends_its_value_in_an_ellipsis() -> None:
    """A value too long for the row shortens with its arrow still shown."""

    async def scenario() -> None:
        app = _PickerRowHost()
        async with app.run_test(size=(40, 20)) as pilot:
            await pilot.pause()
            picker = app.query_one("#b", forms.Picker)
            field = picker.query_one(SelectCurrent).region
            arrow = picker.query_one(".down-arrow").region
            assert field.right <= 40
            assert field.x < arrow.x and arrow.right <= field.right

    asyncio.run(scenario())


class _PickerTopHost(textual_app.App[None]):
    CSS = "#row { dock: top; height: 1; margin-top: 2; padding: 0 1; }"

    @override
    def compose(self) -> textual_app.ComposeResult:
        modes = [("run", "run"), ("plan", "plan"), ("ask", "ask")]
        with containers.Horizontal(id="row"):
            yield forms.Picker(modes, value="run", allow_blank=False, opens="down", id="a")


def test_a_picker_at_the_top_of_a_pane_opens_its_list_downward() -> None:
    """`opens="down"` puts the list right under the field, in its column."""

    async def scenario() -> None:
        app = _PickerTopHost()
        async with app.run_test(size=(40, 20)) as pilot:
            picker = app.query_one("#a", forms.Picker)
            picker.focus()
            await pilot.press("enter")
            await pilot.pause()
            field = picker.query_one(SelectCurrent).region
            overlay = picker.query_one(SelectOverlay).region
            assert (overlay.y, overlay.x) == (field.bottom, field.x - 1)

    asyncio.run(scenario())


class _TaskHost(textual_app.App[None]):
    CSS = "#plan { width: 32; height: 6; border: round; }"

    @override
    def compose(self) -> textual_app.ComposeResult:
        yield dashboard_tasks.TaskTree()


def test_a_task_line_that_goes_on_past_its_pane_ends_in_an_ellipsis() -> None:
    """A long note ended mid-word at the edge of the pane, and one of two lines lost the second."""
    note = "waits for the parser fix\nand for the release notes"
    tasks = (
        records.TaskNodeView(id="a", short_id="1", title="Short", note="in focus"),
        records.TaskNodeView(id="b", short_id="2", title="Port the caller", note=note),
    )

    async def scenario() -> None:
        app = _TaskHost()
        async with app.run_test(size=(40, 10)) as pilot:
            tree = app.query_one(dashboard_tasks.TaskTree)
            tree.show_tasks(tasks, None, "")

            def rows() -> list[str]:
                return [tree.render_line(y).text for y in range(2)]

            await waits.wait_for(pilot, lambda: "Port" in rows()[1], "the tasks")
            width = tree.scrollable_content_region.width
            assert rows()[0].rstrip() == "  1 · Short  in focus"
            assert rows()[1] == "  2 · Port the caller  waits for the"[: width - 1] + "…"
            await waits.wait_for(
                pilot,
                lambda: rows()[1].rstrip().endswith("and for the release notes"),
                "the note's end",
                pump=tree.scroll_right,  # what the right arrow does
            )

    asyncio.run(scenario())
