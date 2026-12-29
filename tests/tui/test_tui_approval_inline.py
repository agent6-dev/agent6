# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""An approval on the conversation screen is an inline item plus a docked key row, never a modal.

The conversation stays scrollable, one key answers, and the item collapses once answered.
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import threading
import time
from typing import Any
from unittest import mock

import pytest
from rich import color as rich_color
from textual import color as textual_color
from textual import screen, widgets

from agent6.sessions import event_log, ipc_approvals, layout
from agent6.tools import operator_prompts
from agent6.ui.cli import interact
from agent6.ui.tui import app as tui_app
from agent6.ui.tui import composer
from tests.tui import waits


def _live_run(d: pathlib.Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "approvals").mkdir(exist_ok=True)
    (d / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    evs = [
        {"type": "session.start", "session_id": d.name, "mode": "run", "user_task": "add it"},
        {"type": "model.call", "actor": "worker", "model": "m"},
    ]
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")


def _append(d: pathlib.Path, ev: dict[str, object]) -> None:
    with (d / "logs.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(ev) + "\n")


# textual paints a span's colour as the ANSI colour a theme maps, and a base style's as CSS.
_ANSI_YELLOW = rich_color.Color.parse("color(3)")
_ANSI_GREEN = rich_color.Color.parse("color(2)")


def test_an_approval_is_an_inline_item_with_a_key_row(tmp_path: pathlib.Path) -> None:
    """An approval is an inline item answered from a key row, and only its `?` paints yellow.

    A style passed to `Text(...)` is the base of the whole text, so the head and the command
    under judgment painted bold yellow too.
    """
    run = tmp_path / "live-run-AAAAAA"
    _live_run(run)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.pause()
            _append(
                run,
                {
                    "type": "approval.prompt",
                    "id": "ap1",
                    "prompt": "Allow run_command: pytest -q tests/unit/test_x.py",
                    "answers": ["yes", "session", "no", "session-deny"],
                },
            )
            app._conv._poll()
            await pilot.pause()
            await pilot.pause()
            assert not isinstance(app.screen, screen.ModalScreen)
            assert await _row_shown(app, pilot)
            item = app._conv.query_one("#conv-approval", widgets.Static)
            assert item.display
            text = str(item.render())
            assert "approval needed" in text and "pytest -q tests/unit/test_x.py" in text
            mark, head, command = await waits.painted(
                pilot,
                item,
                "?",
                "Allow run_command: approval needed",
                "pytest -q tests/unit/test_x.py",
            )
            assert mark.bold and head.bold and not command.bold
            assert mark.color == _ANSI_YELLOW
            assert head.color == command.color != mark.color
            assert app.focused is app._conv.query_one("#conv-input", composer.SteerInput)
            await waits.focus_answers(app._conv, pilot)
            await pilot.press("y")
            assert await waits.answer_written(run, pilot) == "yes"
            _append(run, {"type": "approval.answer", "id": "ap1", "approved": True})
            app._conv._poll()
            await pilot.pause()
            await pilot.pause(0.3)
            app._tick()
            app._conv._poll()
            assert await waits.row_gone(app._conv, pilot)
            assert "allowed" in str(item.render())
            assert app.focused is app._conv.query_one("#conv-input", composer.SteerInput)

    asyncio.run(scenario())


async def _row_shown(app: tui_app.Agent6TUI, pilot: Any) -> bool:
    """Whether the approval row is up and answerable.

    The host folds the journal in its own thread, so the row follows within a few ticks rather than
    one pause.
    """
    deadline = time.monotonic() + waits.TIMEOUT_S
    while not waits.answerable(app._conv):
        if time.monotonic() >= deadline:
            return False
        app._conv._poll()
        await pilot.pause(0.05)
    return True


async def _open_approval(app: tui_app.Agent6TUI, pilot: Any, run: pathlib.Path) -> None:
    await pilot.pause()
    await pilot.pause()
    prompt = {"type": "approval.prompt", "id": "ap1", "prompt": "Allow run_command: ls"}
    _append(run, {**prompt, "answers": ["yes", "session", "no", "session-deny"]})
    app._conv._poll()
    await pilot.pause()
    await pilot.pause()
    assert await _row_shown(app, pilot)


_TYPING_HINT = (
    "(Press Tab to shift focus from the message box, then the answer key; or click an answer.)"
)
_ANSWER_HINT = "(Press the answer key; or click an answer.)"


async def _check_wrapped_hint(row: composer.ApprovalRow, pilot: Any) -> widgets.Static:
    hint = row.query_one(".answer-hint", widgets.Static)
    await waits.wait_for(pilot, lambda: hint.region.height == 2, "the hint on two lines")
    lines = row.screen._compositor.render_strips()[hint.region.y : hint.region.bottom]
    assert " ".join(line.text.strip() for line in lines) == _TYPING_HINT
    return hint


def test_a_narrow_approval_shows_how_to_answer(tmp_path: pathlib.Path) -> None:
    """The end of the keyboard hint must not disappear beyond the answer row."""
    _live_run(tmp_path)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await _open_approval(app, pilot, tmp_path)
            await _check_wrapped_hint(app._conv.query_one(composer.ApprovalRow), pilot)

    asyncio.run(scenario())


@pytest.mark.parametrize("dashboard", [False, True], ids=["conversation", "dashboard"])
@pytest.mark.parametrize(
    ("prompt", "line"),
    [
        (
            {
                "prompt": "[attempt 1 x-p1-l1] Allow run_command: ls",
                "sandbox": {"isolation": "full", "network": "session"},
            },
            "runs under isolation full · network session",
        ),
        (
            {"prompt": "[attempt 1 x-p1-l1] Allow run_command: ls"},
            "command sandbox: isolation unknown · network unknown",
        ),
        ({"prompt": "Allow run_command: ls"}, ""),
    ],
    ids=["child", "child of an older journal", "own"],
)
def test_a_childs_approval_names_the_childs_sandbox(
    tmp_path: pathlib.Path, prompt: dict[str, object], line: str, dashboard: bool
) -> None:
    """Both views named the parent's sandbox alone, beside a command that its child runs.

    The session's own approval needs no line: the views show its policy.
    """
    run = tmp_path / "live-run-AAAAAA"
    _live_run(run)
    _append(
        run,
        {
            "type": "approval.prompt",
            "id": "ap1",
            "answers": ["yes", "session", "no", "session-deny"],
            "scope": "command",
            **prompt,
        },
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            if dashboard:
                await pilot.press("ctrl+d")
            shown = app._dash if dashboard else app._conv
            await waits.wait_for(
                pilot,
                lambda: app.screen is shown and waits.answerable(shown),
                "the approval row of the view",
                pump=app._tick,
            )
            assert shown.query(composer.ApprovalRow).first().policy_line == line
            painted = [strip.text for strip in shown._compositor.render_strips()]
            assert sum("network" in text and "isolation" in text for text in painted) == bool(line)
            assert any(line in text for text in painted)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("size", "children", "header_lines", "unchanged"),
    [
        ((137, 37), 1, 3, (8, 8, 5, 3, 3)),
        ((137, 37), 2, 3, (8, 8, 5, 2, 2)),
        # With a full header even the undocked log and diff need more room.
        ((137, 37), 1, 6, None),
        ((137, 37), 2, 6, None),
        ((160, 50), 2, 3, (11, 11, 8, 9, 9)),
    ],
)
def test_dashboard_panes_make_room_for_a_childs_approval(
    tmp_path: pathlib.Path,
    size: tuple[int, int],
    children: int,
    header_lines: int,
    unchanged: tuple[int, ...] | None,
) -> None:
    """With children, every pane shows content before, during and after an approval."""
    run = layout.SessionLayout(tmp_path, "atlas").session_dir
    _live_run(run)
    pin = "Keep the change minimal."
    if header_lines == 6:
        pin += "\nUse Python.\nAdd a test.\nRun the suite."
    _append(run, {"type": "pin.restored", "pins": [pin], "count": 1})
    for number in range(1, children + 1):
        child = run.with_name(f"atlas-p1-l{number}")
        _live_run(child)
        lineage = {"parent": run.name, "group": "atlas-p1", "number": number}
        (child / "manifest.json").write_text(
            json.dumps({"version": 0, "mode": "run", "session_id": child.name, "parallel": lineage})
        )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=size) as pilot:
            await pilot.press("ctrl+d")
            dash = app._dash
            await waits.wait_for(
                pilot,
                lambda: (
                    dash.is_mounted and dash.query_one("#top").content_size.height == header_lines
                ),
                "the session header",
            )
            assert dash.query_one("#children", widgets.DataTable).row_count == children

            def heights() -> tuple[int, ...]:
                return tuple(
                    dash.query_one(f"#{name}").content_size.height
                    for name in ("plan", "stream", "tools", "log", "diff")
                )

            resting = heights()
            assert min(resting) >= 2
            if unchanged is not None:
                assert resting == unchanged
            _append(
                run,
                {
                    "type": "approval.prompt",
                    "id": "ap1",
                    "prompt": "[attempt 1 atlas-p1-l1] Allow run_command: pytest -q",
                    "answers": ["yes", "session", "no", "session-deny"],
                    "scope": "command",
                    "sandbox": {"isolation": "full", "network": "session"},
                },
            )
            await waits.wait_for(
                pilot, lambda: waits.answerable(dash), "the approval", pump=app._tick
            )
            await pilot.pause()
            assert dash.query_one(composer.ApprovalRow).region.height == 5
            plan, stream, tools, log, diff = heights()
            assert min(log, diff) >= 2
            assert 2 <= plan == stream < resting[0]
            assert 2 <= tools < resting[2]
            assert dash.query_one("#dash-input").region.bottom == size[1] - 1
            _append(run, {"type": "approval.answer", "id": "ap1", "approved": True})
            assert await waits.row_gone(dash, pilot, pump=app._tick)
            await pilot.pause()
            assert heights() == resting

    asyncio.run(scenario())


def test_the_waiting_line_under_an_approval_paints_ansi_yellow(tmp_path: pathlib.Path) -> None:
    """The `waiting · needs answer` line paints the ANSI yellow of the approval's `?`.

    textual reads a base style's `yellow` as #ffff00, at 1.1:1 contrast on agent6-light.
    """
    run = tmp_path / "live-run-MMMMMM"
    _live_run(run)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_approval(app, pilot, run)
            conv = app._conv
            live = conv.query_one("#conv-live", widgets.Static)
            (label,) = await waits.painted(
                pilot,
                live,
                "waiting · needs answer",
                pump=conv._poll,
            )
            assert label.bold and label.color == _ANSI_YELLOW

    asyncio.run(scenario())


@pytest.mark.parametrize("theme", ["agent6-light", "agent6-dark"])
def test_denials_keep_the_error_colour_on_focus(tmp_path: pathlib.Path, theme: str) -> None:
    """Focus underlines a denial without replacing the error colour with ordinary text."""
    run = tmp_path / "live-run-NNNNNN"
    _live_run(run)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_approval(app, pilot, run)
            app.theme = theme
            await pilot.pause()
            row = app._conv.query_one(composer.ApprovalRow)
            colours: dict[str, object] = {}
            for answer, text in (
                ("yes", "[y] allow"),
                ("session", "[a] allow all for this session"),
                ("no", "[n] deny"),
                ("session-deny", "[d] deny all for this session"),
            ):
                label = row.query_one(f".answer-{answer}", widgets.Static)
                (style,) = await waits.painted(pilot, label, text)
                assert bool(style.bold) is (answer in ("yes", "no"))
                colours[answer] = style.color
            error = rich_color.Color.parse(app.get_css_variables()["error"])
            assert colours == {
                "yes": _ANSI_GREEN,
                "session": _ANSI_GREEN,
                "no": error,
                "session-deny": error,
            }
            deny = row.query_one(".answer-no", widgets.Static)
            deny.focus()
            await pilot.pause()
            (focused,) = await waits.painted(pilot, deny, "[n] deny")
            assert focused.underline and focused.color == error

    asyncio.run(scenario())


@pytest.mark.parametrize("theme", ["agent6-light", "agent6-dark"])
@pytest.mark.parametrize("answer", ["yes", "session", "no", "session-deny"])
def test_focused_answer_paints_readable_theme_text(
    tmp_path: pathlib.Path, theme: str, answer: str
) -> None:
    """A focused answer kept its green or red on $primary, at 1.04:1 to 2.04:1."""
    run = tmp_path / "live-run-FOCUS1"
    _live_run(run)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_approval(app, pilot, run)
            app.theme = theme
            label = app.screen.query_one(f".answer-{answer}", widgets.Static)
            label.focus()
            await pilot.pause()
            assert app.focused is label
            (style,) = await waits.painted(pilot, label, str(label.render()))
            variables = app.get_css_variables()
            foreground = label.rich_style.color
            ground = "surface" if answer in ("no", "session-deny") else "primary"
            background = textual_color.Color.parse(variables[ground])
            assert style.color == foreground
            assert style.bgcolor == background.rich_color
            assert style.color is not None and style.bgcolor is not None

            def luminance(colour: rich_color.Color) -> float:
                rgb = colour.get_truecolor(app.ansi_theme)
                linear = [
                    c / 255 / 12.92 if c / 255 <= 0.04045 else ((c / 255 + 0.055) / 1.055) ** 2.4
                    for c in rgb
                ]
                return sum(c * w for c, w in zip(linear, (0.2126, 0.7152, 0.0722), strict=True))

            light, dark = sorted((luminance(style.color), luminance(style.bgcolor)), reverse=True)
            assert (light + 0.05) / (dark + 0.05) >= 4.5

    asyncio.run(scenario())


def test_a_typed_message_never_answers_the_approval(tmp_path: pathlib.Path) -> None:
    """The composer keeps focus, and the answer keys fire only while it is empty.

    With the row focused, a sentence typed at the composer answered on its first letter.
    """
    run = tmp_path / "live-run-CCCCCC"
    _live_run(run)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_approval(app, pilot, run)
            await pilot.press("slash", "b", "t", "w", "space", "y", "e", "s", "space", "a", "n")
            await pilot.pause()
            assert not (run / "approvals" / "ap1.answer").exists()
            bar = app._conv.query_one("#conv-input", composer.SteerInput)
            assert bar.text == "/btw yes an"
            assert await _row_shown(app, pilot)

    asyncio.run(scenario())


def test_a_resumed_execution_drops_the_previous_executions_approval(tmp_path: pathlib.Path) -> None:
    """An execution boundary must withdraw an unanswered approval from the dead execution."""
    run = tmp_path / "live-run-HHHHHH"
    _live_run(run)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            prompt: dict[str, object] = {
                "type": "approval.prompt",
                "id": "ap1",
                "prompt": "Allow run_command: ls",
            }
            # The journal is the one feed; a hand-fed app re-delivered the prompt under load.
            _append(run, prompt)
            app._conv._poll()
            await pilot.pause()
            assert await _row_shown(app, pilot)
            boundary: dict[str, object] = {"type": "session.resume", "turn": 2}
            _append(run, boundary)
            # The withdrawal is an async DOM prune after the boundary; the poll feeds the fold.
            conv = app._conv
            assert await waits.row_gone(conv, pilot, conv._poll)

    asyncio.run(scenario())


def test_an_answered_approval_stays_closed_on_reload(tmp_path: pathlib.Path) -> None:
    """Reload before the worker journals its answer must not reopen the row."""
    run = tmp_path / "live-run-GGGGGG"
    _live_run(run)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_approval(app, pilot, run)
            await waits.focus_answers(app._conv, pilot)
            await pilot.press("y")
            assert await waits.row_gone(app._conv, pilot)
            app._conv.action_reload()
            await pilot.pause()
            assert not app._conv.query(composer.ApprovalRow)

    asyncio.run(scenario())


def test_a_click_on_a_row_label_answers(tmp_path: pathlib.Path) -> None:
    run = tmp_path / "live-run-DDDDDD"
    _live_run(run)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_approval(app, pilot, run)
            label = app._conv.query_one(".answer-yes", widgets.Static)
            # A click needs the label laid out, which is past mounted.
            await waits.wait_for(pilot, lambda: label.region.width > 0, "the answer label laid out")
            await pilot.click(label)
            assert await waits.answer_written(run, pilot) == "yes"

    asyncio.run(scenario())


def test_a_click_after_another_surface_answered_is_refused(tmp_path: pathlib.Path) -> None:
    """An answer that landed elsewhere stands: the click writes nothing and the screen says so."""
    run = tmp_path / "live-run-EEEEEE"
    _live_run(run)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_approval(app, pilot, run)
            (run / "approvals").mkdir(exist_ok=True)
            (run / "approvals" / "ap1.answer").write_text("no", encoding="utf-8")
            with mock.patch.object(app._conv, "notify") as notify:
                app._conv.on_approval_row_answered(composer.ApprovalRow.Answered("yes"))
            assert (run / "approvals" / "ap1.answer").read_text(encoding="utf-8") == "no"
            assert "already answered" in str(notify.call_args)
            # The row settles as an answer does: nothing left to click.
            assert app._conv._approval is None
            assert str(app._conv._approval_done).startswith("answered elsewhere")
            assert await waits.row_gone(app._conv, pilot)

    asyncio.run(scenario())


def test_a_dead_runs_approval_is_shown_but_notanswerable(tmp_path: pathlib.Path) -> None:
    """A run killed with its prompt open keeps the fact on the surface and offers no key row."""
    run = tmp_path / "dead-run-AAAAAA"
    _live_run(run)
    (run / "worker.pid").write_text("4194304", encoding="utf-8")  # past pid_max: gone
    _append(
        run,
        {"type": "approval.prompt", "id": "ap1", "prompt": "Allow run_command: rm -rf build"},
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.pause()
            app._conv._poll()
            await pilot.pause()
            assert not app.session_controllable()
            item = app._conv.query_one("#conv-approval", widgets.Static)
            assert item.display
            text = str(item.render())
            assert "approval pending when the execution ended" in text and "rm -rf build" in text
            assert not app._conv.query(composer.ApprovalRow)

    asyncio.run(scenario())


def test_escape_with_a_menu_open_closes_the_menu_not_the_view(tmp_path: pathlib.Path) -> None:
    run = tmp_path / "live-run-BBBBBB"
    _live_run(run)

    async def scenario() -> None:
        from agent6.ui.tui import menubar

        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            bar = app._conv.query_one(menubar.MenuBar)
            bar.open("s")
            await pilot.pause()
            assert bar.opened
            await pilot.press("escape")
            await pilot.pause()
            assert not bar.opened
            assert app.is_running and app.screen is app._conv

    asyncio.run(scenario())


def test_a_hosts_ask_names_the_host_on_its_standing_answers(tmp_path: pathlib.Path) -> None:
    """A fetch's ask offers the answers its row lists, "allow host" in place of "allow all".

    Its fifth answer, "deny unlisted", paints red as the other standing deny does.
    """
    run = tmp_path / "live-run-HHHHHH"
    _live_run(run)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.pause()
            _append(
                run,
                {
                    "type": "approval.prompt",
                    "id": "ap1",
                    "prompt": "Allow fetch: pypi.org /simple/",
                    "answers": ["yes", "session", "no", "session-deny", "deny-unlisted"],
                    "scope": "host.pypi.org",
                },
            )
            app._conv._poll()
            assert await _row_shown(app, pilot)
            row = app._conv.query_one(composer.ApprovalRow)
            shown = [str(label.render()) for label in row.query(composer._AnswerLabel)]
            assert shown == [
                "[y] allow",
                "[a] allow host for this session",
                "[n] deny",
                "[d] deny host for this session",
                "deny unlisted for this session",
            ]
            label = row.query_one(".answer-deny-unlisted", widgets.Static)
            (style,) = await waits.painted(pilot, label, "deny unlisted for this session")
            assert style.color == rich_color.Color.parse(app.get_css_variables()["error"])
            # It has no letter: a tab stop that Enter or Space answers, or a click.
            label.focus()
            await pilot.pause()
            assert app.focused is label
            await pilot.press("enter")
            assert await waits.answer_written(run, pilot) == "deny-unlisted"

    asyncio.run(scenario())


def test_y_answers_nothing_on_a_commands_host_ask(tmp_path: pathlib.Path) -> None:
    """A command's host ask offers four answers and no one-call allow: `y` writes no answer."""
    run = tmp_path / "live-run-YYYYYY"
    _live_run(run)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.pause()
            _append(
                run,
                {
                    "type": "approval.prompt",
                    "id": "ap1",
                    "prompt": "Allow host: pypi.org, wanted inside this run's sandbox",
                    "answers": ["session", "no", "session-deny", "deny-unlisted"],
                    "scope": "host.pypi.org",
                },
            )
            await waits.wait_for(
                pilot,
                lambda: bool(app._conv.query(".answer-no")),
                "the row's answers mounted",
                pump=app._conv._poll,
            )
            row = app._conv.query_one(composer.ApprovalRow)
            shown = [str(label.render()) for label in row.query(composer._AnswerLabel)]
            assert shown == [
                "[a] allow host for this session",
                "[n] deny",
                "[d] deny host for this session",
                "deny unlisted for this session",
            ]
            app._conv.query_one("#conv-scroll").focus()
            await pilot.pause()
            await pilot.press("y")
            await pilot.pause()
            assert not (run / "approvals" / "ap1.answer").exists()
            await pilot.press("n")
            assert await waits.answer_written(run, pilot) == "no"

    asyncio.run(scenario())


def test_deny_unlisted_answers_on_a_click_and_binds_no_key(tmp_path: pathlib.Path) -> None:
    run = tmp_path / "live-run-UUUUUU"
    _live_run(run)
    assert {b.key for b in composer.APPROVAL_KEY_BINDINGS} == {"y", "a", "n", "d"}

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.pause()
            _append(
                run,
                {
                    "type": "approval.prompt",
                    "id": "ap1",
                    "prompt": "Allow fetch: pypi.org /simple/",
                    "answers": ["yes", "session", "no", "session-deny", "deny-unlisted"],
                    "scope": "host.pypi.org",
                },
            )
            app._conv._poll()
            assert await _row_shown(app, pilot)
            label = app._conv.query_one(".answer-deny-unlisted", widgets.Static)
            await waits.wait_for(pilot, lambda: label.region.width > 0, "the answer label laid out")
            await pilot.click(label)
            assert await waits.answer_written(run, pilot) == "deny-unlisted"

    asyncio.run(scenario())


@pytest.mark.parametrize("width", [60, 80])
def test_a_hosts_ask_wraps_between_answers_above_the_hint(
    tmp_path: pathlib.Path, width: int
) -> None:
    """A standing answer must fit with its key and duration on the same line."""
    run = tmp_path / "live-run-NNNNNN"
    _live_run(run)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(width, 24)) as pilot:
            await pilot.pause()
            await pilot.pause()
            _append(
                run,
                {
                    "type": "approval.prompt",
                    "id": "ap1",
                    "prompt": "Allow fetch: pypi.org /simple/",
                    "answers": ["yes", "session", "no", "session-deny", "deny-unlisted"],
                    "scope": "host.pypi.org",
                },
            )
            app._conv._poll()
            assert await _row_shown(app, pilot)
            row = app._conv.query_one(composer.ApprovalRow)
            hint = await _check_wrapped_hint(row, pilot)
            answers = list(row.query(composer._AnswerLabel))
            assert len(answers) == 5
            drawn = [strip.text for strip in app.screen._compositor.render_strips()]
            for label in answers:
                assert label.region.right <= row.content_region.right, label.region
                text = str(label.render())
                assert text in drawn[label.region.y], (text, drawn[label.region.y])
            expected = ["[y] allow [a] allow host for this session [n] deny"]
            denies = ["[d] deny host for this session", "deny unlisted for this session"]
            expected.extend(denies if width == 60 else [" ".join(denies)])
            shown = drawn[answers[0].region.y : hint.region.y]
            assert [" ".join(line.split()) for line in shown] == expected
            assert app.focused is app._conv.query_one("#conv-input")
            await waits.focus_answers(app._conv, pilot)
            await pilot.press("d")
            assert await waits.answer_written(run, pilot) == "session-deny"

    asyncio.run(scenario())


def test_a_non_standing_approvals_session_keys_type_the_letter(tmp_path: pathlib.Path) -> None:
    """An approval nobody may answer for the session offers no `a`/`d`; the letter is typed."""
    run = tmp_path / "live-run-EEEEEE"
    _live_run(run)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.pause()
            prompt = {"type": "approval.prompt", "id": "ap1", "prompt": "Allow fetch: x.io"}
            _append(run, {**prompt, "answers": ["yes", "no"]})
            app._conv._poll()
            await pilot.pause()
            await pilot.pause()
            assert await _row_shown(app, pilot)
            await pilot.press("a", "d")
            await pilot.pause()
            assert not (run / "approvals" / "ap1.answer").exists()
            bar = app._conv.query_one("#conv-input", composer.SteerInput)
            assert bar.text == "ad"

    asyncio.run(scenario())


@pytest.mark.parametrize("tab", [False, True])
def test_a_key_answers_outside_the_message_box(tmp_path: pathlib.Path, tab: bool) -> None:
    """The hint drops Tab when letters answer, even from the transcript."""
    run = tmp_path / "live-run-FFFFFF"
    _live_run(run)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_approval(app, pilot, run)
            row = app._conv.query_one(composer.ApprovalRow)
            if tab:
                await pilot.press("tab")
            else:
                app._conv.query_one("#conv-scroll").focus()
                await pilot.pause()
                assert app.focused is app._conv.query_one("#conv-scroll")
            assert app._conv.query_one(composer.ApprovalRow) is row
            await waits.painted(pilot, row.query_one(".answer-hint", widgets.Static), _ANSWER_HINT)
            await pilot.press("y")
            assert await waits.answer_written(run, pilot) == "yes"
            bar = app._conv.query_one("#conv-input", composer.SteerInput)
            assert bar.text == ""  # the transcript types nothing

    asyncio.run(scenario())


@pytest.mark.parametrize("return_to_input", [False, True])
def test_a_letter_typed_in_the_message_box_does_not_answer(
    tmp_path: pathlib.Path, return_to_input: bool
) -> None:
    """An approval takes neither the focus nor the keys: `yes…` into the composer is a message."""
    run = tmp_path / "live-run-JJJJJJ"
    _live_run(run)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_approval(app, pilot, run)
            row = app._conv.query_one(composer.ApprovalRow)
            bar = app._conv.query_one("#conv-input", composer.SteerInput)
            if return_to_input:
                await pilot.press("tab")
                assert app.focused is not bar
                await pilot.click(bar)
            assert app.focused is bar
            assert app._conv.query_one(composer.ApprovalRow) is row
            await waits.painted(pilot, row.query_one(".answer-hint", widgets.Static), _TYPING_HINT)
            await pilot.press("y", "e", "s")
            await pilot.pause()
            assert not (run / "approvals" / "ap1.answer").exists()
            assert bar.text == "yes"

    asyncio.run(scenario())


def test_tab_reaches_the_answers_and_enter_answers(tmp_path: pathlib.Path) -> None:
    """The answers are tab stops: Tab walks to one and Enter answers it."""
    run = tmp_path / "live-run-LLLLLL"
    _live_run(run)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_approval(app, pilot, run)
            bar = app._conv.query_one("#conv-input", composer.SteerInput)
            assert app.focused is bar
            for _ in range(8):  # Tab walks the screen; stop on the first answer
                await pilot.press("tab")
                await pilot.pause()
                if isinstance(app.focused, widgets.Static) and "answer-yes" in app.focused.classes:
                    break
            assert app.focused is not None and "answer-yes" in app.focused.classes
            await pilot.press("enter")
            assert await waits.answer_written(run, pilot) == "yes"

    asyncio.run(scenario())


def _stamp(run: pathlib.Path, run_commands: str) -> None:
    """Record the policy an execution of the session starts under."""
    policy = {"run_commands": run_commands, "isolation": "partial", "network": "host"}
    saved = {"session_id": run.name, "mode": "run", "user_task": "add it", "policy": policy}
    (run / "manifest.json").write_text(json.dumps(saved), encoding="utf-8")


async def _border_says(app: tui_app.Agent6TUI, pilot: Any, mode: str) -> None:
    """Wait until the border of the visible message box names a commands mode."""
    said = f"isolation partial · network host · run_commands {mode} · Enter sends"
    await waits.wait_for(
        pilot,
        lambda: str(app.screen.query_one(composer.SteerInput).border_subtitle).startswith(said),
        f"the border to say {said!r}",
    )


@pytest.mark.parametrize(("key", "holds"), [("a", "allow"), ("d", "deny")])
def test_the_message_box_names_what_an_answer_for_the_session_left(
    tmp_path: pathlib.Path, key: str, holds: str
) -> None:
    """The border read `run_commands ask` while the next command no longer asked.

    A resume in the same view shows what the resumed session holds.
    """
    run = tmp_path / "live-run-MMMMMM"
    _live_run(run)
    _stamp(run, "ask")
    gate = operator_prompts.OperatorPrompts(
        approver=interact.build_approver(run),
        journal=event_log.EventSink(run / "logs.jsonl").emit,
        session_dir=run,
    )
    asks = threading.Thread(
        target=gate.approve,
        args=("Allow run_command: ls",),
        kwargs={"scope": ipc_approvals.COMMAND_SCOPE},
        daemon=True,
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.wait_for(pilot, lambda: app.screen is app._conv, "the conversation")
            await _border_says(app, pilot, "ask")
            asks.start()
            assert await _row_shown(app, pilot)
            await waits.focus_answers(app._conv, pilot)
            await pilot.press(key)
            await _border_says(app, pilot, f"{holds} (this session)")
            await pilot.press("ctrl+d")
            await waits.wait_for(pilot, lambda: app.screen is app._dash, "the dashboard")
            await _border_says(app, pilot, f"{holds} (this session)")
            # A resume under a config that has changed: no answer moves its `allow`.
            _stamp(run, "allow")
            _append(run, {"type": "session.resume", "turn": 2})
            await _border_says(app, pilot, "allow")

    asyncio.run(scenario())


def test_a_view_that_continues_as_a_fork_names_the_forks_commands_mode(
    tmp_path: pathlib.Path,
) -> None:
    """An answer for the session stands for no fork of it, and the next message goes to the fork."""
    run, fork = tmp_path / "live-run-NNNNNN", tmp_path / "live-run-NNNNNN-fork"
    _live_run(run)
    fork.mkdir()
    for session in (run, fork):
        _stamp(session, "ask")
    ipc_approvals.set_session_allow(run, ipc_approvals.COMMAND_SCOPE)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.wait_for(pilot, lambda: app.screen is app._conv, "the conversation")
            await _border_says(app, pilot, "allow (this session)")
            _append(run, {"type": "session.undone", "new_session_id": fork.name})
            (run / "worker.pid").unlink()
            _append(run, {"type": "session.stop", "reason": "undone"})
            await _border_says(app, pilot, "ask")

    asyncio.run(scenario())


def test_the_dashboard_returns_focus_to_the_composer_after_an_answer(
    tmp_path: pathlib.Path,
) -> None:
    """The next approval stole focus from the operator typing a follow-up."""
    run = tmp_path / "live-run-KKKKKK"
    _live_run(run)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.press("ctrl+d")
            await pilot.pause()
            bar = app._dash.query_one("#dash-input", composer.SteerInput)
            bar.focus()
            _append(
                run, {"type": "approval.prompt", "id": "ap1", "prompt": "Allow run_command: ls"}
            )
            await waits.wait_for(
                pilot,
                lambda: waits.answerable(app._dash),
                "the dashboard row",
                pump=app._tick,
            )
            row = app._dash.query(composer.ApprovalRow).first()
            assert not isinstance(app.screen, screen.ModalScreen)
            assert app.focused is bar  # the row took nothing
            shown = str(row.query_one(widgets.Static).render())
            assert "Allow run_command" in shown and "ls" in shown
            await waits.focus_answers(app._dash, pilot)
            await pilot.press("y")
            assert await waits.answer_written(run, pilot) == "yes"
            _append(run, {"type": "approval.answer", "id": "ap1", "approved": True})
            _append(
                run, {"type": "approval.prompt", "id": "ap2", "prompt": "Allow run_command: rm"}
            )
            await waits.wait_for(
                pilot,
                lambda: app._dash._row_id == "ap2" and waits.answerable(app._dash),
                "the next approval",
                pump=app._tick,
            )
            assert app.focused is bar
            await waits.focus_answers(app._dash, pilot)
            await pilot.press("n")
            assert await waits.answer_written(run, pilot, "ap2") == "no"

    asyncio.run(scenario())
