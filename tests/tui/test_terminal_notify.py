# SPDX-License-Identifier: Apache-2.0
"""A hub and the dashboards it opens share one terminal."""

from __future__ import annotations

import argparse
import contextvars
import functools
import os
import pathlib
from typing import Any

import pytest
from textual import app as textual_app

from agent6 import paths
from agent6.app import preflight
from agent6.app.session import prepare
from agent6.sessions import layout, process
from agent6.ui.cli import entry, interact, live
from agent6.ui.cli import run as cli_run
from agent6.ui.tui import __main__ as tui_entry
from agent6.ui.tui import app as tui_app
from tests.unit import test_cli_sessions_list, test_watch_frontend
from tests.unit import test_terminal_notify as recording


def test_home_sessions_and_back_share_one_release(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session switch reports the new id even at the same status, and Esc does not release."""
    monkeypatch.chdir(tmp_path)
    recording.foreground(monkeypatch)
    monkeypatch.setattr(live, "tui_has_terminal", lambda: True)
    runs = paths.state_dir(tmp_path) / "sessions" / "runs"
    first, other = runs / "first", runs / "other"
    for directory in (first, other):
        test_cli_sessions_list._run(runs, directory.name)
    actions = iter([first, other, None, first, "quit"])

    async def move(pilot: Any) -> None:
        await pilot.pause()
        action = next(actions)
        if action == "quit":
            pilot.app.action_quit_hub()
        elif action is None:
            pilot.app.action_to_hub()
        else:
            pilot.app.open_session(action)

    monkeypatch.setattr(
        textual_app.App,
        "run",
        functools.partialmethod(textual_app.App.run, headless=True, auto_pilot=move),
    )
    assert entry.main(["--config", str(recording.hook(tmp_path)), "tui"]) == 0
    assert recording.calls(tmp_path) == [
        *(recording.row("idle", d) for d in [None, first, other, None, first]),
        recording.row("exit", first),
    ]


def test_attached_dashboard_reports_only_the_present_then_detaches(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A live prompt after the previous stop outranks the stop; a parked worker is idle."""
    monkeypatch.chdir(tmp_path)
    recording.foreground(monkeypatch)
    directory = tmp_path / "view"
    directory.mkdir()
    test_watch_frontend._write_log(
        directory / layout.LOGS_NAME,
        [
            {"type": "session.start", "execution_id": "first"},
            {"type": "session.stop", "execution_id": "first", "reason": "finish_session"},
        ],
    )
    process.write_worker_pid(directory, os.getpid(), execution="second")
    test_watch_frontend._append_log(
        directory / layout.LOGS_NAME,
        {"type": "question.prompt", "id": "q", "wait": True, "questions": [{"question": "why?"}]},
    )

    async def follow(pilot: Any) -> None:
        view = pilot.app
        assert recording.calls(tmp_path, 1) == [recording.row("blocked", directory)]
        for i, event in enumerate(
            [
                {"type": "question.answer", "id": "q"},
                {"type": "session.resume", "execution_id": "second"},
                {"type": "loop.parked"},
                {"type": "loop.parked.resumed"},
            ]
        ):
            view._handle_event(event)
            view._refresh_dir_status()
            recording.calls(tmp_path, max(2, i + 1))
        view.action_detach_exit()

    monkeypatch.setattr(
        textual_app.App,
        "run",
        functools.partialmethod(textual_app.App.run, headless=True, auto_pilot=follow),
    )
    assert (
        tui_entry.main(["--config", str(recording.hook(tmp_path)), "--watch", str(directory)]) == 0
    )
    assert recording.calls(tmp_path) == [
        recording.row(event, directory)
        for event in ("blocked", "working", "idle", "working", "exit")
    ]


@pytest.mark.parametrize(
    "startup", ["claims", "claims after question", "exits after claim", "spawn fails"]
)
def test_only_a_failed_dashboard_leaves_the_parent_reporting(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, startup: str
) -> None:
    """The parent sees all the same journal events but only takes over on spawn failure."""
    record = layout.SessionLayout(tmp_path, "work")
    directory = record.session_dir
    directory.mkdir(parents=True)
    process.write_worker_pid(directory, os.getpid())
    cfg = recording.hook(tmp_path, enabled=False)
    preset = paths.repo_config_path(tmp_path)
    preset.parent.mkdir(parents=True, exist_ok=True)
    preset.write_text("[presets.pane.notify]\nterminal_events = true\n")
    dashboard_args: list[str] = []
    before = (
        [recording.row(event, directory) for event in ("blocked", "working")]
        if startup == "claims after question"
        else []
    )
    expected = before + [recording.row(event, directory) for event in ("working", "exit")]

    def answer(*_args: object, **_kwargs: object) -> tuple[str]:
        assert recording.calls(tmp_path, 1) == before[:1]
        return ("include",)

    class Dashboard:
        returncode: int | None = None

        def poll(self) -> int | None:
            if startup == "exits after claim":
                before, self.returncode = self.returncode, 0
                return before
            return None

        def wait(self) -> int:
            return 0

    def start(argv: list[str], **_kwargs: object) -> Dashboard:
        if startup == "spawn fails":
            raise OSError("no dashboard")
        dashboard_args.extend(argv[argv.index("agent6.ui.tui") + 1 :])
        process.register_frontend(directory, os.getpid())
        return Dashboard()

    def drive(args: argparse.Namespace) -> int:
        front = cli_run.session_frontend(args.config)
        assert front.should_spawn_tui(args.tui, args.interactive, "run")
        channels = prepare.operator_channels(record, front)
        if before:
            channels.prompts.ask((preflight.dirty_tree_question(["tracked"]),))
            assert recording.calls(tmp_path, 2) == before
        sink = channels.events
        front.make_steer_state(sink, directory, pytest.fail)
        with front.tui_session(directory, True):
            sink.emit(recording._start())
            if startup != "spawn fails":

                async def detach(pilot: Any) -> None:
                    await pilot.pause()
                    pilot.app.action_detach_exit()

                monkeypatch.setattr(
                    tui_app.Agent6TUI,
                    "run",
                    functools.partialmethod(textual_app.App.run, headless=True, auto_pilot=detach),
                )
                assert contextvars.Context().run(tui_entry.main, dashboard_args) == 0
                assert recording.calls(tmp_path) == expected
            sink.emit(recording._turn(1))
        front.leave_view("run")
        return 0

    monkeypatch.setattr(live, "subprocess", argparse.Namespace(Popen=start))
    monkeypatch.setattr(live, "tui_has_terminal", lambda: True)
    monkeypatch.setattr(interact.portable, "has_controlling_tty", lambda: True)
    monkeypatch.setattr(interact, "default_stdin_questioner", answer)
    assert recording.command(monkeypatch, cfg, drive, "--preset", "pane", "--tui") == 0
    assert recording.calls(tmp_path) == expected
