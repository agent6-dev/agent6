# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""/undo in the TUI: the fork is the continuation, and the message taken back is editable.

The fold's `undone_to` and this view's own `undo_fork` both route the composer there.
"""

from __future__ import annotations

import asyncio
import functools
import json
import os
import pathlib
import threading
import time
from typing import Any

import pytest
from textual import widgets

from agent6 import errors, paths
from agent6.app import fork, reporter, undo
from agent6.models import choices
from agent6.sessions import layout as sessions_layout
from agent6.sessions import process
from agent6.ui import spawn
from agent6.ui.tui import app as app_mod
from agent6.ui.tui import composer, logview, modals, new_work
from tests import child_env
from tests.tui import waits


def _undone_run(d: pathlib.Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    evs = [
        {"type": "session.start", "session_id": d.name, "mode": "run", "user_task": "add it"},
        {"type": "steer.injected", "chars": 14, "text": "name it better"},
        {
            "type": "session.undone",
            "new_session_id": "fork-child-AAAAAA",
            "undone_text": "name it better",
        },
        {"type": "session.stop", "reason": "undone", "verification": "unverified"},
    ]
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")


def _started(monkeypatch: pytest.MonkeyPatch, *, refusal: str = "") -> list[tuple[str, ...]]:
    """Stand in for the detached resume: record each start's id, message and picks."""
    spawned: list[tuple[str, ...]] = []

    def start(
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
        spawned.append((rid, steer, preset, model))
        return refusal

    monkeypatch.setattr(spawn, "spawn_detached_resume", start)
    return spawned


async def _closed(app: app_mod.Agent6TUI, pilot: Any) -> app_mod.TuiExit:
    """Return how the view ended, once it has."""
    await waits.wait_for(pilot, lambda: app.return_value is not None, "the view to close")
    assert app.return_value is not None
    return app.return_value


@pytest.mark.parametrize("text", ["name it much better", ""], ids=["a message", "a bare resume"])
def test_a_live_undo_hands_the_resume_to_the_fork_under_the_picks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    """The composer holds the undone text, its title names the fork, and Enter continues it.

    The view stayed on the undone run, while the fork ran, edited and committed out of sight.
    """
    spawned = _started(monkeypatch)
    run = tmp_path / "undone-run-AAAAAA"
    _undone_run(run)
    config = tmp_path / "flag.toml"
    config.write_text(
        '[providers.o]\nbackend = "openai"\nbase_url = "https://x/v1"\n'
        '[models.default]\nmodel = "o/m"\n'
    )
    picks = choices.Picks(preset="no_review", model="o/m")

    async def scenario() -> None:
        app = app_mod.Agent6TUI(run, config_paths=(config,))
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.pause()
            bar = app._conv.query_one("#conv-input", composer.SteerInput)
            assert app.continue_as == "fork-child-AAAAAA"
            assert bar.text == "name it better"
            assert "continue as fork-child-AAAAAA" in str(bar.border_title)
            # The dashboard's bar agrees.
            await pilot.press("ctrl+d")
            await pilot.pause()
            app._heartbeat_at = 0.0
            app._tick()
            await pilot.pause()
            dash_bar = app._dash.query_one("#dash-input", composer.SteerInput)
            assert "continue as fork-child-AAAAAA" in str(dash_bar.border_title)
            assert isinstance(app._dash.query_one("#top", widgets.Static), widgets.Static)
            await pilot.press("ctrl+d")
            app.resume_picks = picks
            if text:
                bar.load_text(text)
                bar.focus()
                await pilot.press("enter")
            else:
                app.action_resume()
            closed = await _closed(app, pilot)
        fork_dir = run.with_name("fork-child-AAAAAA")
        assert closed == app_mod.TuiExit(
            open_next=fork_dir,
            sent=app_mod._Sent(picks, fork_dir, before="", text=text),
            draft="" if text else "name it better",
        )

    asyncio.run(scenario())
    assert spawned == [("fork-child-AAAAAA", text, "no_review", "o/m")]


def test_a_refused_start_of_a_fork_keeps_the_view_and_the_message(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawned = _started(monkeypatch, refusal="cannot resume: no")
    run = tmp_path / "undone-run-AAAAAA"
    _undone_run(run)

    async def scenario() -> None:
        app = app_mod.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            bar = app._conv.query_one("#conv-input", composer.SteerInput)
            await waits.wait_for(pilot, lambda: bar.text == "name it better", "the undone text")
            bar.focus()
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            await waits.wait_for(pilot, lambda: bar.text == "name it better", "the message")
            app._heartbeat_at = 0.0
            await pilot.pause(0.6)  # past the tick that would close the view
            assert "cannot resume: no" in [n.message for n in app._notifications]
            assert app.return_value is None and app.continue_as == "fork-child-AAAAAA"

    asyncio.run(scenario())
    assert len(spawned) == 1


def test_a_start_of_the_views_own_session_keeps_the_view(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawned = _started(monkeypatch)
    run = tmp_path / "stopped-run-AAAAAA"
    run.mkdir()
    evs = [
        {"type": "session.start", "session_id": run.name, "mode": "run", "user_task": "t"},
        {"type": "session.stop", "reason": "steer_abort"},
    ]
    (run / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")

    async def scenario() -> None:
        app = app_mod.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.wait_for(pilot, lambda: app.screen is app._conv, "the conversation")
            app.resume_with_instruction("go on")
            await app.workers.wait_for_complete()
            await pilot.pause(0.6)  # past the tick that closes the view for a fork
            assert app.return_value is None

    asyncio.run(scenario())
    assert spawned == [(run.name, "go on", "", "")]


@pytest.mark.parametrize("cover", ["a dialog", "the log"])
def test_a_covered_view_waits_to_open_the_fork(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, cover: str
) -> None:
    """The start lands while the operator reads something else; closing that opens the fork."""
    _started(monkeypatch)
    run = tmp_path / "undone-run-AAAAAA"
    _undone_run(run)

    async def scenario() -> None:
        app = app_mod.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.wait_for(pilot, lambda: app.screen is app._conv, "the conversation")
            covering = (
                modals.TextModal("notes", "text")
                if cover == "a dialog"
                else logview.LogScreen(run / "logs.jsonl", title=lambda: "logs")
            )
            await app.push_screen(covering)
            app.resume_with_instruction("name it much better")
            await app.workers.wait_for_complete()
            app._heartbeat_at = 0.0  # a heartbeat settles the messages of this view
            await pilot.pause(0.6)
            assert app.return_value is None and app.screen is covering
            await pilot.press("escape")
            closed = await _closed(app, pilot)
        assert closed.sent is not None
        assert (closed.open_next, closed.sent.text) == (
            run.with_name("fork-child-AAAAAA"),
            "name it much better",
        )

    asyncio.run(scenario())


def test_the_forks_view_takes_the_message_the_picks_and_the_draft(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run_tui` opens the fork after the view that started it, and nothing typed is lost."""
    gate = threading.Event()
    run = tmp_path / "undone-run-AAAAAA"
    _undone_run(run)
    fork_dir = run.with_name("fork-child-AAAAAA")
    fork_dir.mkdir()
    (fork_dir / "logs.jsonl").touch()
    picks = choices.Picks(preset="no_review", effort="high")

    def start(*_a: object, **_k: object) -> str:
        assert gate.wait(10)
        process.write_worker_pid(fork_dir, os.getpid())  # the start waits at a question
        return ""

    monkeypatch.setattr(spawn, "spawn_detached_resume", start)
    views: list[pathlib.Path] = []

    async def drive(pilot: Any) -> None:
        app: app_mod.Agent6TUI = pilot.app
        views.append(app.session_dir)
        await waits.wait_for(pilot, lambda: app.screen is app._conv, "the conversation")
        bar = app._conv.query_one("#conv-input", composer.SteerInput)
        if app.session_dir == run:
            await waits.wait_for(pilot, lambda: bar.text == "name it better", "the undone text")
            app.resume_picks = picks
            bar.focus()
            await pilot.press("enter", *"next")
            gate.set()
            await _closed(app, pilot)
            return
        await waits.wait_for(pilot, lambda: bar.text == "next", "the draft")
        assert app._dash.query_one("#dash-input", composer.SteerInput).text == "next"
        sent = app._sent_message
        assert sent is not None and (sent.text, sent.bar) == ("name it better", bar)
        assert app.resume_picks == picks
        # An execution took the message: its picks go, as in the view it was sent from.
        row = {"type": "session.resume", "mode": "run", "execution_id": "e1", "steer": sent.text}
        (fork_dir / "logs.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        await waits.wait_for(pilot, lambda: app.resume_picks == choices.Picks(), "the start")
        assert bar.text == "next"
        app.action_quit_hub()

    monkeypatch.setattr(
        app_mod.Agent6TUI,
        "run",
        functools.partialmethod(app_mod.Agent6TUI.run, headless=True, auto_pilot=drive),
    )
    assert app_mod.run_tui(run) == app_mod.TuiExit()
    assert views == [run, fork_dir]


def test_a_forks_conversation_holds_its_sources_turns_above_its_own(
    tmp_path: pathlib.Path,
) -> None:
    """A fork's view showed none of the turns that its model holds.

    A prompt that its source left open is not one of the fork.
    """
    held: list[dict[str, Any]] = [
        {"type": "session.start", "mode": "run", "user_task": "add ten()"},
        {"type": "model.result", "actor": "worker", "text": "I added ten()."},
        {"type": "approval.prompt", "id": "a1", "prompt": "run a command?"},
    ]
    later = {"type": "steer.injected", "text": "taken back"}
    own: list[dict[str, Any]] = [
        {"type": "session.resume", "mode": "run", "steer": "and nine()"},
        {"type": "model.result", "actor": "worker", "text": "I added nine()."},
        {"type": "session.stop", "reason": "finish_session"},
    ]
    lines = [json.dumps(row) + "\n" for row in (*held, later)]
    source, fork_dir = tmp_path / "source-run-AAAAAA", tmp_path / "fork-run-BBBBBB"
    source.mkdir()
    (source / "logs.jsonl").write_text("".join(lines), encoding="utf-8")
    fork_dir.mkdir()
    lineage = {
        "forked_from_session_id": source.name,
        "forked_from_journal_size": sum(map(len, lines[: len(held)])),
    }
    (fork_dir / "manifest.json").write_text(
        json.dumps({"mode": "run", **lineage}), encoding="utf-8"
    )

    async def scenario() -> None:
        app = app_mod.Agent6TUI(fork_dir)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.wait_for(pilot, lambda: app.screen is app._conv, "the conversation")

            def shown() -> str:
                return str(app._conv.query_one("#conv-tail", widgets.Static).content)

            assert shown().index("I added ten().") < shown().index("the session has not started")
            assert not app._conv.query_one("#conv-approval").display
            with (fork_dir / "logs.jsonl").open("a", encoding="utf-8") as journal:
                journal.write("".join(json.dumps(row) + "\n" for row in own))
            await waits.wait_for(pilot, lambda: "I added nine()." in shown(), "the fork's own turn")
            for detail in ("collapsed", "expanded", "hidden"):
                assert app._conv._detail == detail
                said = [shown().index(text) for text in ("add ten()", "I added ten().", "nine()")]
                assert said == sorted(said)
                assert "taken back" not in shown()
                await pilot.press("ctrl+t")
                await pilot.pause()

    asyncio.run(scenario())


def test_a_view_drops_the_undone_opening_once_the_fork_starts_on_another(
    tmp_path: pathlib.Path,
) -> None:
    """The open view kept the message taken back above the one that took its place."""
    source, fork_dir = tmp_path / "source-run-AAAAAA", tmp_path / "fork-run-BBBBBB"
    opening = json.dumps({"type": "session.start", "mode": "run", "user_task": "add ten()"}) + "\n"
    source.mkdir()
    (source / "logs.jsonl").write_text(opening, encoding="utf-8")
    fork_dir.mkdir()
    lineage = {"mode": "run", "forked_from_session_id": source.name}

    def record(held: int | None) -> None:
        manifest = {**lineage, "forked_from_journal_size": held}
        (fork_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def journal(*rows: dict[str, Any]) -> None:
        with (fork_dir / "logs.jsonl").open("a", encoding="utf-8") as log:
            log.write("".join(json.dumps(row) + "\n" for row in rows))

    record(len(opening))

    async def scenario() -> None:
        app = app_mod.Agent6TUI(fork_dir)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.wait_for(pilot, lambda: app.screen is app._conv, "the conversation")

            def shown() -> str:
                return str(app._conv.query_one("#conv-tail", widgets.Static).content)

            assert "add ten()" in shown()
            # The resume records the new task before its start row.
            record(None)
            journal({"type": "session.start", "mode": "run", "user_task": "add nine()"})
            await waits.wait_for(pilot, lambda: "add nine()" in shown(), "the new first message")
            assert "add ten()" not in shown()
            journal({"type": "model.result", "actor": "worker", "text": "I added nine()."})
            await waits.wait_for(pilot, lambda: "I added nine()." in shown(), "the next turn")
            assert "add ten()" not in shown() and shown().count("add nine()") == 1

    asyncio.run(scenario())


def test_undo_of_a_finished_run_fills_the_composer_and_routes_to_the_child(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """The non-live path forks in-process, and the view still hands the follow-up to the child.

    The fork is stamped under the view's `--config`, so it records the models the view runs on.
    """
    spawned = _started(monkeypatch)
    forked_under: list[object] = []

    def _fake_undo_fork(config_paths: object, *_a: object, **_k: object) -> tuple[str, str]:
        forked_under.append(config_paths)
        rep = _k["reporter"]
        assert isinstance(rep, reporter.Reporter)
        rep.note("put 2 paths back to turn 1 (abc123): a.txt (HEAD and the index are untouched)")
        return ("fork-child-BBBBBB", "the message taken back")

    monkeypatch.setattr(undo, "undo_fork", _fake_undo_fork)
    run = tmp_path / "done-run-AAAAAA"
    run.mkdir()
    evs = [
        {"type": "session.start", "session_id": run.name, "mode": "run", "user_task": "t"},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    (run / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")

    async def scenario() -> None:
        app = app_mod.Agent6TUI(run, config_paths=(tmp_path / "custom.toml",))
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.pause()
            app.submit_instruction("/undo")
            await pilot.pause()
            bar = app._conv.query_one("#conv-input", composer.SteerInput)
            assert bar.text == "the message taken back"
            assert app.continue_as == "fork-child-BBBBBB"
            assert forked_under == [(tmp_path / "custom.toml",)]
            # The rewind notice reaches the screen, as it reaches a `run -i` terminal.
            shown = [n.message for n in app._notifications]
            assert any("put 2 paths back to turn 1" in m for m in shown), shown
            bar.load_text("the message, edited")
            bar.focus()
            await pilot.press("enter")
            closed = await _closed(app, pilot)
        assert spawned == [("fork-child-BBBBBB", "the message, edited", "", "")]
        assert closed.open_next == run.with_name("fork-child-BBBBBB")
        assert closed.sent is not None and closed.sent.text == "the message, edited"

    asyncio.run(scenario())


@pytest.mark.parametrize("undone", ["in this view", "before it opened"])
def test_typing_goes_on_after_the_text_that_undo_gives_back(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, undone: str
) -> None:
    """The cursor stood before the text, so what the operator added went out in front of it."""
    text = "add nine()\nand a test"

    def undo_fork(*_a: object, **_k: object) -> tuple[str, str]:
        return "fork-child-AAAAAA", text

    monkeypatch.setattr(undo, "undo_fork", undo_fork)
    run = tmp_path / "done-run-AAAAAA"
    run.mkdir()
    evs = [
        {"type": "session.start", "session_id": run.name, "mode": "run", "user_task": "t"},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    if undone == "before it opened":
        fork_id = "fork-child-AAAAAA"
        evs += [
            {"type": "session.undone", "new_session_id": fork_id, "undone_text": text},
            {"type": "session.stop", "reason": "undone"},
        ]
    (run / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")

    async def scenario() -> None:
        app = app_mod.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.wait_for(pilot, lambda: app.screen is app._conv, "the conversation")
            if undone == "in this view":
                app.submit_instruction("/undo")
            for screen, bar_id in ((app._conv, "#conv-input"), (app._dash, "#dash-input")):
                if app.screen is not screen:
                    await pilot.press("ctrl+d")
                    await waits.wait_for(pilot, lambda s=screen: app.screen is s, "the dashboard")
                bar = screen.query_one(bar_id, composer.SteerInput)
                await waits.wait_for(pilot, lambda b=bar: b.text == text, "the undone text")
                bar.focus()
                await pilot.press("o", "k")
                assert bar.text == text + "ok"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("engine", "name", "action"),
    [(undo, "undo_fork", "_undo_session"), (fork, "create_fork", "action_fork")],
)
def test_an_undo_or_fork_says_why_agent6s_git_cannot_run(
    tmp_path: pathlib.Path, monkeypatch: Any, engine: Any, name: str, action: str
) -> None:
    """An undo or a fork ended the view when agent6's git could not run in the jail."""
    reason = "agent6's git cannot run in the jail of /repo: no launcher"

    def _refuse(*_a: object, **_k: object) -> None:
        raise errors.GitJailUnavailableError(reason)

    monkeypatch.setattr(engine, name, _refuse)
    run = tmp_path / "done-run-AAAAAA"
    run.mkdir()
    evs = [
        {"type": "session.start", "session_id": run.name, "mode": "run", "user_task": "t"},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    (run / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")

    async def scenario() -> None:
        app = app_mod.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            getattr(app, action)()
            await pilot.pause()
            assert [n.message for n in app._notifications] == [reason]
            assert not app.continue_as

    asyncio.run(scenario())


@pytest.mark.parametrize("continue_as", ["", "fork-child-AAAAAA"])
def test_composer_labels_name_the_fork(continue_as: str) -> None:
    title, _ = composer.composer_labels("resume", continue_as=continue_as)
    assert title == ("continue as fork-child-AAAAAA" if continue_as else "continue this session")


def test_fork_of_a_finished_run_hands_the_composer_to_the_unstarted_fork(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """Session > Fork creates the fork unstarted; on a finished run the composer routes to it.

    A fork continued at once with no direction re-read a done conversation and ended silently.
    """
    spawned = _started(monkeypatch)

    def _fake_create_fork(*_a: object, **_k: object) -> tuple[str, int]:
        return ("fork-child-CCCCCC", 0)

    monkeypatch.setattr(fork, "create_fork", _fake_create_fork)
    run = tmp_path / "done-run-AAAAAA"
    run.mkdir()
    evs = [
        {"type": "session.start", "session_id": run.name, "mode": "run", "user_task": "t"},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    (run / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")

    async def scenario() -> None:
        app = app_mod.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.pause()
            app.action_fork()
            await pilot.pause()
            assert app.continue_as == "fork-child-CCCCCC"
            bar = app._conv.query_one("#conv-input", composer.SteerInput)
            assert "continue as fork-child-CCCCCC" in str(bar.border_title)
            assert app.return_value is None
            bar.load_text("try the other design")
            await pilot.press("enter")
            closed = await _closed(app, pilot)
        assert spawned == [("fork-child-CCCCCC", "try the other design", "", "")]
        assert closed.open_next == run.with_name("fork-child-CCCCCC")
        assert closed.sent is not None and closed.sent.text == "try the other design"

    asyncio.run(scenario())


def test_fork_of_a_live_run_leaves_the_composer_steering_this_run(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """The live composer steers this run; a fork made while live is created unstarted."""

    def _fake_create_fork(*_a: object, **_k: object) -> tuple[str, int]:
        return ("fork-child-DDDDDD", 0)

    monkeypatch.setattr(fork, "create_fork", _fake_create_fork)
    run = tmp_path / "live-run-AAAAAA"
    run.mkdir()
    (run / "logs.jsonl").write_text(
        json.dumps(
            {"type": "session.start", "session_id": run.name, "mode": "run", "user_task": "t"}
        )
        + "\n",
        encoding="utf-8",
    )
    process.write_worker_pid(run, os.getpid())

    async def scenario() -> None:
        app = app_mod.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app.action_fork()
            await pilot.pause()
            assert app.continue_as == ""
            assert app.session_controllable()

    asyncio.run(scenario())


def test_resume_of_a_finished_run_refuses_here_and_points_at_the_composer(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """Session > Resume on a run the agent ended lands a refusal here; the composer gives new work.

    The detached child refused on a stderr nobody read while the toast said "resuming…"; a
    stopped or crashed run still resumes.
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
    run = tmp_path / "done-run-AAAAAA"
    run.mkdir()
    evs = [
        {"type": "session.start", "session_id": run.name, "mode": "run", "user_task": "t"},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    (run / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")
    notes: list[str] = []

    async def scenario() -> None:
        app = app_mod.Agent6TUI(run)
        original = app.notify

        def spy(message: Any, *a: Any, **k: Any) -> None:
            notes.append(str(message))
            original(message, *a, **k)

        monkeypatch.setattr(app, "notify", spy)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.pause()
            app.action_resume()
            await pilot.pause()
            assert spawned == []
            assert notes == ["this session finished; type what to do next below (Enter sends it)"]
            bar = app._conv.query_one("#conv-input", composer.SteerInput)
            assert "Enter sends" in str(bar.border_subtitle)
            # Stopped by the operator: resume is the continuation.
            (run / "logs.jsonl").write_text(
                "".join(
                    json.dumps(e) + "\n"
                    for e in (
                        evs[0],
                        {
                            "type": "session.stop",
                            "reason": "steer_abort",
                            "verification": "unverified",
                        },
                    )
                ),
                encoding="utf-8",
            )
            app.action_resume()
            await app.workers.wait_for_complete()
            assert spawned == [(run.name, "")]

    asyncio.run(scenario())


def test_run_this_plan_opens_the_composer_with_the_plan_chosen(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """Session > Run this plan… opens the new-session composer seeded with the plan.

    Enter on the empty composer spawns `agent6 run --from <id>` detached. From the hub the
    view ends with the new run; standalone it names the run to attach to.
    """
    seen: dict[str, Any] = {}
    child = tmp_path / "sessions" / "runs" / "fresh-run-CCCCCC"

    def _fake_spawn(
        argv: list[str], _cwd: pathlib.Path, **kw: Any
    ) -> tuple[pathlib.Path | None, str]:
        seen["argv"] = argv
        seen["env"] = kw.get("env")
        return child, ""

    monkeypatch.setattr(spawn, "spawn_and_locate", _fake_spawn)
    plan = tmp_path / "sessions" / "plans" / "planny-one-AAAAAA"
    plan.mkdir(parents=True)
    (plan / "manifest.json").write_text(
        json.dumps({"version": 0, "session_id": plan.name, "mode": "plan", "user_task": "t"}),
        encoding="utf-8",
    )
    (plan / "logs.jsonl").write_text("", encoding="utf-8")
    (plan / "plan.md").write_text("# Plan\n", encoding="utf-8")

    async def scenario() -> None:
        app = app_mod.Agent6TUI(plan, from_hub=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app.action_run_plan()
            await pilot.pause()
            assert isinstance(app.screen, new_work.NewWorkScreen)
            assert str(app.screen.query_one("#draft-seed", widgets.Select).value) == plan.name
            await pilot.press("enter")  # no task: the plan is the task
            deadline = time.monotonic() + 5
            while app.return_value is None and time.monotonic() < deadline:
                await pilot.pause(0.05)
        assert app.return_value == app_mod.TuiExit(open_next=child)

    asyncio.run(scenario())
    assert seen["argv"][-3:] == ["run", "--from", "planny-one-AAAAAA"]
    assert seen["env"]["AGENT6_DETACHED_AWAY"] == "wait"

    async def standalone() -> None:
        notes: list[str] = []
        app = app_mod.Agent6TUI(plan)
        original = app.notify

        def spy(message: Any, *args: Any, **kwargs: Any) -> None:
            notes.append(str(message))
            original(message, *args, **kwargs)

        monkeypatch.setattr(app, "notify", spy)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app.action_run_plan()
            await pilot.pause()
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert app.return_value is None
        assert any("agent6 attach fresh-run-CCCCCC" in note for note in notes)

    asyncio.run(standalone())

    seen.clear()
    run = tmp_path / "sessions" / "runs" / "runny-one-AAAAAA"
    run.mkdir(parents=True)
    (run / "logs.jsonl").write_text("", encoding="utf-8")

    async def refuse() -> None:
        app = app_mod.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app.action_run_plan()
            await pilot.pause()
            assert not isinstance(app.screen, new_work.NewWorkScreen)

    asyncio.run(refuse())
    assert not seen


def test_a_refused_btw_toasts_as_a_warning(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused side question toasts at the error severity, like every other refusal."""

    def refused(
        _session_dir: pathlib.Path,
        _question: str,
        *,
        config_paths: tuple[pathlib.Path, ...] = (),
    ) -> tuple[bool, str]:
        return False, "no live run to ask beside"

    def controllable(_app: app_mod.Agent6TUI) -> bool:
        return True

    # The one directive owner spawns the side ask, so the patch goes where the name is read.
    monkeypatch.setattr("agent6.ui.btw.open_btw", refused)
    monkeypatch.setattr(app_mod.Agent6TUI, "session_controllable", controllable)
    run = tmp_path / "sessions" / "runs" / "runny-two-BBBBBB"
    run.mkdir(parents=True)
    (run / "logs.jsonl").write_text("", encoding="utf-8")

    async def scenario() -> list[tuple[str, str]]:
        app = app_mod.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app.submit_instruction("/btw why?")
            await pilot.pause()
            notes = app._notifications
            return [(n.message, n.severity) for n in notes]

    assert ("no live run to ask beside", "warning") in asyncio.run(scenario())


@pytest.mark.parametrize(
    ("action", "said"),
    [
        ("action_fork", "failed to load checkpoint for damaged-run-AAAAAA: "),
        ("_undo_session", "cannot read checkpoint 1 of damaged-run-AAAAAA: "),
    ],
    ids=("fork", "undo"),
)
def test_a_failed_fork_or_undo_notice_drops_the_error_mark(
    tmp_path: pathlib.Path, monkeypatch: Any, action: str, said: str
) -> None:
    """The fork and undo notices carried the console's `ERROR: ` mark, which the web drops."""
    child_env.git(tmp_path, "init", "-q")
    monkeypatch.chdir(tmp_path)
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="damaged-run-AAAAAA"
    )
    layout.ensure()
    layout.manifest_path.write_text(
        json.dumps(
            {"version": 0, "session_id": layout.session_id, "mode": "run", "user_task": "t"}
        ),
        encoding="utf-8",
    )
    layout.checkpoint_path(1).parent.mkdir(parents=True, exist_ok=True)
    layout.checkpoint_path(1).write_text("not a checkpoint", encoding="utf-8")
    evs = [
        {"type": "session.start", "session_id": layout.session_id, "mode": "run", "user_task": "t"},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    layout.logs_path.write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")
    notes: list[str] = []

    async def scenario() -> None:
        app = app_mod.Agent6TUI(layout.session_dir)
        original = app.notify

        def spy(message: Any, *a: Any, **k: Any) -> None:
            notes.append(str(message))
            original(message, *a, **k)

        monkeypatch.setattr(app, "notify", spy)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.pause()
            getattr(app, action)()
            await pilot.pause()

    asyncio.run(scenario())
    assert notes, notes
    assert notes[-1].startswith(said), notes
