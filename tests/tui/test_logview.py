# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Headless drive of the scrollable run-log viewer (LogScreen)."""

from __future__ import annotations

import asyncio
import json
import pathlib

from textual import app as textual_app
from textual import widgets

from agent6.ui.tui import logview
from agent6.viewmodel import log_line


class _Host(textual_app.App[None]):
    def __init__(self, logs_path: pathlib.Path) -> None:
        super().__init__()
        self._logs = logs_path

    def on_mount(self) -> None:
        self.push_screen(logview.LogScreen(self._logs, title=lambda: "logs · test"))


def _write_log(path: pathlib.Path, events: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")


def _lines(screen: logview.LogScreen) -> list[str]:
    # The body is a Static (selectable, unlike RichLog); its text is the renderable.
    body = screen.query_one("#logview-body", widgets.Static)
    return [ln for ln in str(body.content).splitlines() if ln.strip()]


def test_logscreen_renders_structural_events(tmp_path: pathlib.Path) -> None:
    logs = tmp_path / "logs.jsonl"
    events: list[dict[str, object]] = [
        {
            "type": "session.start",
            "mode": "run",
            "user_task": "do x",
            "ts": "2026-06-22T01:02:03.4Z",
        },
        {"type": "tool.call", "name": "read_file", "args_preview": {"path": "a.py"}, "ts": "t"},
        {"type": "verify.end", "exit_code": 0, "duration_s": 1.2, "ts": "t"},
        {"type": "session.stop", "verification": "passed", "ts": "t"},
    ]
    _write_log(logs, events)

    async def scenario() -> None:
        app = _Host(logs)
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, logview.LogScreen)
            assert len(_lines(screen)) == len(events)  # one line per structural event

    asyncio.run(scenario())


def test_logscreen_distinguishes_away_from_attached(tmp_path: pathlib.Path) -> None:
    """A presence transition shows what changed, not just the event type twice."""
    logs = tmp_path / "logs.jsonl"
    states = ("no front-end or terminal attached; away mode wait", "a front-end is attached")
    _write_log(logs, [{"type": "operator.presence", "presence": state} for state in states])

    async def scenario() -> None:
        app = _Host(logs)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            drawn = [line.text for line in app.screen._compositor.render_strips()]
            for state in states:
                assert any("operator.presence" in line and state in line for line in drawn)

    asyncio.run(scenario())


def test_logscreen_skips_streaming_deltas(tmp_path: pathlib.Path) -> None:
    # Thousands of model.thinking_delta events are live-stream noise, not audit-log lines.
    logs = tmp_path / "logs.jsonl"
    _write_log(
        logs,
        [
            {"type": "model.call", "actor": "worker", "ts": "t"},
            {"type": "model.thinking_delta", "text": "hmm", "ts": "t"},
            {"type": "model.thinking_delta", "text": " let me", "ts": "t"},
            {"type": "model.text_delta", "text": "ok", "ts": "t"},
            {"type": "model.result", "ts": "t"},
        ],
    )

    async def scenario() -> None:
        app = _Host(logs)
        async with app.run_test() as pilot:
            await pilot.pause()
            lines = _lines(app.screen)  # pyrefly: ignore[bad-argument-type]
            assert len(lines) == 2  # model.call + model.result; the 3 deltas are dropped
            assert not any("delta" in ln for ln in lines)

    asyncio.run(scenario())


def test_logscreen_skips_the_loop_mirrors_like_the_dashboard_tail(tmp_path: pathlib.Path) -> None:
    """Events that format to an empty detail are dropped from the full log view as from the tail."""
    logs = tmp_path / "logs.jsonl"
    _write_log(
        logs,
        [
            {"type": "tool.call", "name": "read_file", "args_preview": {"path": "a"}, "ts": "t"},
            {"type": "budget.turn", "turn": 1, "ts": "t"},
            {"type": "budget.update", "input_total": 1, "output_total": 2, "ts": "t"},
        ],
    )

    async def scenario() -> None:
        app = _Host(logs)
        async with app.run_test() as pilot:
            await pilot.pause()
            lines = _lines(app.screen)  # pyrefly: ignore[bad-argument-type]
            assert len(lines) == 2
            assert not any("loop." in ln for ln in lines)

    asyncio.run(scenario())


def test_logscreen_reload_picks_up_appended_lines(tmp_path: pathlib.Path) -> None:
    logs = tmp_path / "logs.jsonl"
    _write_log(logs, [{"type": "session.start", "mode": "run", "user_task": "x", "ts": "t"}])

    async def scenario() -> None:
        app = _Host(logs)
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, logview.LogScreen)
            assert len(_lines(screen)) == 1
            # A live run keeps appending; reload pulls the new lines in.
            with logs.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps({"type": "session.stop", "verification": "passed", "ts": "t"}) + "\n"
                )
            screen.action_reload()
            await pilot.pause()
            assert len(_lines(screen)) == 2

    asyncio.run(scenario())


def test_logscreen_empty_log(tmp_path: pathlib.Path) -> None:
    logs = tmp_path / "logs.jsonl"  # does not exist

    async def scenario() -> None:
        app = _Host(logs)
        async with app.run_test() as pilot:
            await pilot.pause()
            body = app.screen.query_one("#logview-body", widgets.Static)
            assert "no events yet" in str(body.content)

    asyncio.run(scenario())


def test_terminal_questions_in_the_log_escape_the_preview_and_prompt() -> None:
    """The log echoed a bidi override in both rows for the same question."""
    questions = [{"question": "A\u202eB?"}]
    for row in (
        {"type": "tool.call", "name": "ask_user", "args_preview": {"questions": questions}},
        {"type": "question.prompt", "questions": questions},
    ):
        assert r"A\u202eB?" in log_line.format_log_line(row)


def test_format_log_line_is_public_and_compact() -> None:
    line = log_line.format_log_line(
        {"type": "tool.call", "name": "grep", "args_preview": {}, "ts": "t"}
    )
    assert "tool.call" in line and "grep" in line
