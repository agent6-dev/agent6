# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for the `agent6 tui` hub helpers + the ask_user question bridge."""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import shutil
import subprocess
import time
from collections.abc import Collection
from typing import Any

import pytest
from rich import color as rich_color
from textual.widgets._select import SelectCurrent

from agent6 import paths
from agent6.app import merge_plan
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.models import choices
from agent6.sessions import ipc_approvals, ipc_questions, ipc_steer, process
from agent6.ui import spawn
from agent6.viewmodel import listing
from tests.tui import waits
from tests.unit import test_cli_sessions_list

# textual paints a span's colour as the ANSI colour a theme maps, and a base style's as CSS.
_ANSI_RED = rich_color.Color.parse("color(1)")
_ANSI_CYAN = rich_color.Color.parse("color(6)")


def _write_run(
    agent6_dir: pathlib.Path, sub: str, session_id: str, events: list[dict[str, object]]
) -> pathlib.Path:
    rd = agent6_dir / "sessions" / sub / session_id
    rd.mkdir(parents=True)
    (rd / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return rd


def test_list_runs_spans_runs_and_asks(tmp_path: pathlib.Path) -> None:
    a6 = tmp_path / ".agent6"
    _write_run(a6, "runs", "r1", [{"type": "session.start", "mode": "run"}])
    _write_run(a6, "asks", "a1", [{"type": "session.start", "mode": "ask"}])
    names = {p.name for p in listing.session_dirs(a6)}
    assert names == {"r1", "a1"}


def test_run_mtime_is_log_activity_not_dir_mtime(tmp_path: pathlib.Path) -> None:
    """A run's listed time is its logs.jsonl mtime, so a front-end claim never moves it.

    Opening a run writes the claim into the dir, bumping the dir mtime.
    """
    import os

    a6 = tmp_path / ".agent6"
    rd = _write_run(a6, "runs", "r1", [{"type": "session.start", "mode": "run"}])
    os.utime(rd / "logs.jsonl", (1000, 1000))  # last real activity
    # Opening the dashboard writes a front-end claim, bumping the dir mtime well past the log's.
    process.register_frontend(rd, 123)
    os.utime(rd, (5000, 5000))
    assert listing.session_mtime(rd) == 1000.0


def test_run_mtime_falls_back_to_dir_before_log_exists(tmp_path: pathlib.Path) -> None:
    import os

    rd = tmp_path / "sessions" / "runs" / "fresh"
    rd.mkdir(parents=True)
    os.utime(rd, (2000, 2000))
    assert listing.session_mtime(rd) == 2000.0  # no log yet -> dir mtime


def test_question_bridge_round_trip(tmp_path: pathlib.Path) -> None:
    # No front-end claim: consumption is claim-free; liveness only paces the wait for an answer.
    ipc_questions.write_question_answers(tmp_path, "q1", ["use B"])
    assert ipc_questions.read_question_answers(tmp_path, "q1", timeout_s=1.0) == ("use B",)


def test_read_question_answer_returns_none_when_no_tui(tmp_path: pathlib.Path) -> None:
    # With no front-end claim the read gives up after dead_grace_s, not the full timeout.
    start = time.monotonic()
    assert (
        ipc_questions.read_question_answers(tmp_path, "q1", timeout_s=10.0, dead_grace_s=0.05)
        is None
    )
    assert time.monotonic() - start < 5.0, "the dead-front-end grace never broke the wait"


def test_read_question_answer_consumes_the_file(tmp_path: pathlib.Path) -> None:
    # The answer file is unlinked after reading, so a later prompt with the same id cannot re-read.
    ipc_questions.write_question_answers(tmp_path, "q1", ["first"])
    assert ipc_questions.read_question_answers(tmp_path, "q1", timeout_s=1.0) == ("first",)
    assert not (ipc_questions.questions_dir(tmp_path) / "q1.answer").exists()


def test_clear_pending_answers_wipes_stale_state(tmp_path: pathlib.Path) -> None:
    ipc_approvals.write_answer(tmp_path, "approval-1", "yes")
    ipc_questions.write_question_answers(tmp_path, "question-1", ["stale"])
    process.register_frontend(tmp_path, 12345)
    ipc_steer.clear_pending_answers(tmp_path, started_at=time.time() + 60)
    assert not (ipc_approvals.approvals_dir(tmp_path) / "approval-1.answer").exists()
    assert not (ipc_questions.questions_dir(tmp_path) / "question-1.answer").exists()


def test_an_open_home_sets_aside_a_running_sessions_pack(tmp_path: pathlib.Path) -> None:
    """A session read applies the pack check without closing the home screen."""
    from agent6.ui.tui import home

    state = paths.state_dir(tmp_path)
    session = _write_run(state, "runs", "active", [{"type": "session.start", "mode": "run"}])
    process.write_worker_pid(session, os.getpid())

    async def scenario() -> None:
        app = home.Agent6HomeApp(state, tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, home.HomeScreen)
            directory = tmp_path / ".agent6"
            directory.mkdir(exist_ok=True)
            (directory / "pack.json").write_text("{}", encoding="utf-8")
            screen.action_refresh()
            assert (directory / "pack.invalid/pack.json.invalid").is_file()

    asyncio.run(scenario())


def test_refresh_keeps_runs_list_aligned_with_table_when_a_run_vanishes(
    tmp_path: pathlib.Path,
) -> None:
    """A session dir gone between the listing and its stat() leaves both the table and `_runs`.

    Desynced, every cursor_row-indexed action maps to the wrong run past the gap.
    """
    import asyncio
    import shutil

    from textual import widgets

    from agent6.ui.tui import home as tui_home

    a6 = tmp_path / ".agent6"
    for rid in ("r1", "r2", "r3"):
        _write_run(a6, "runs", rid, [{"type": "session.start", "mode": "run", "user_task": rid}])

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, tui_home.HomeScreen)
            table = screen.query_one("#sessions", widgets.DataTable)
            assert table.row_count == 3
            # Delete the run currently shown in the MIDDLE row, then refresh.
            vanished = screen._runs[1]
            shutil.rmtree(vanished)
            screen.action_refresh()
            await pilot.pause()
            runs = screen._runs
            assert table.row_count == 2
            assert len(runs) == 2  # pre-fix this stayed 3 (the vanished run kept)
            assert vanished not in runs
            assert all(rd.exists() for rd in runs)  # every selectable row maps to a live run

    asyncio.run(scenario())


def test_a_session_that_vanishes_during_a_refresh_keeps_the_rows_and_dirs_matched(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dir removed while the rows are read must not shift `_runs` against the table."""
    from textual import widgets

    from agent6.ui.tui import home

    state = paths.state_dir(tmp_path)
    start: dict[str, object] = {"type": "session.start", "mode": "run", "user_task": "t"}
    dirs = [_write_run(state, "runs", rid, [start]) for rid in ("r1", "r2", "r3")]
    read, vanished = listing.rows_for, list[pathlib.Path]()

    def vanish(
        cwd: pathlib.Path, listed: Collection[pathlib.Path], **kw: Any
    ) -> tuple[list[listing.ListingRow], set[str]]:
        shutil.rmtree(dirs[1])
        vanished.append(dirs[1])
        return read(cwd, listed, **kw)

    async def scenario() -> None:
        app = home.Agent6HomeApp(state, tmp_path)
        async with app.run_test(size=(140, 40)) as pilot:
            screen = await waits.mounted(pilot, home.HomeScreen)
            table = screen.query_one("#sessions", widgets.DataTable)
            assert table.row_count == 3
            with monkeypatch.context() as patch:
                patch.setattr(listing, "rows_for", vanish)
                screen.action_refresh()
            assert vanished == [dirs[1]]
            shown = [str(table.get_row_at(i)[3]) for i in range(table.row_count)]
            assert shown == [rd.name for rd in screen._runs]
            screen.action_refresh()
            assert {rd.name for rd in screen._runs} == {"r1", "r3"} and table.row_count == 2

    asyncio.run(scenario())


def test_the_hub_stays_open_where_agent6s_git_cannot_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hub ended when agent6's git could not run in the checkout's jail.

    One notice says why its rows carry no unmerged mark, and it stays away while each refresh
    repeats the reason. It shows again when the marks come back and go missing again. An action
    that needs git gives the reason too.
    """
    from textual import widgets

    from agent6.ui.tui import config_page, home

    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    test_cli_sessions_list._run(state / "sessions" / "runs", "solo")
    record = test_cli_sessions_list._close_git_jail(repo, tmp_path, monkeypatch)
    session_setup.apply_git_ops_policy(config_model.Config())
    reason = f"agent6's git cannot run in the jail of {repo}: "

    async def scenario() -> None:
        app = home.Agent6HomeApp(state, repo)
        async with app.run_test(size=(140, 40)) as pilot:
            screen = await waits.mounted(pilot, home.HomeScreen)

            def said() -> list[tuple[str, str]]:
                return [(n.message.partition(reason)[0], n.severity) for n in app._notifications]

            marks = ("The list leaves out the unmerged marks: ", "warning")
            assert screen.query_one("#sessions", widgets.DataTable).row_count == 1
            assert said() == [marks]
            screen.action_refresh()
            await pilot.pause()
            assert said() == [marks]
            record.unlink()
            screen.action_refresh()
            record.write_text("partial\n", encoding="utf-8")
            screen.action_refresh()
            await pilot.pause()
            assert said() == [marks, marks]
            app.clear_notifications()
            await pilot.press("m")
            await pilot.pause()
            assert app.screen is screen  # the reason stands in for the merge dialog
            assert said() == [("", "error")]
            screen.action_open_config()
            await waits.mounted(pilot, config_page.ConfigScreen)
            values = ("The page leaves out what `auto` settings resolve to: ", "warning")
            assert said() == [("", "error"), values]

    asyncio.run(scenario())


def test_a_config_that_breaks_under_the_open_hub_is_shown_and_the_list_stays(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hub ended when the config broke, with a traceback that held the config's values.

    The hub opens on an empty list, which runs no git: agent6 reads its git policy from the
    config at the first git call, here the one the first session brings.
    """
    import functools

    from textual import widgets

    from agent6.ui.tui import home

    monkeypatch.chdir(tmp_path)
    state = paths.state_dir(tmp_path)
    config = paths.repo_config_path(tmp_path)
    config.parent.mkdir(parents=True)
    session_setup.defer_git_ops_policy(tmp_path, ())  # as `agent6` does for every command
    seen: list[list[tuple[str, str]]] = []

    async def scenario(pilot: Any) -> None:
        screen = await waits.mounted(pilot, home.HomeScreen)

        async def refresh(text: str) -> None:
            config.write_text(text, encoding="utf-8")
            screen.action_refresh()
            await pilot.pause()
            seen.append([(n.message, n.severity) for n in pilot.app._notifications])
            pilot.app.clear_notifications()

        _write_run(state, "runs", "r1", [{"type": "session.start", "mode": "run"}])
        bad = "[sandbox]\nno_such_key = 1\n"
        for text in (bad, bad, "", bad):
            await refresh(text)
        assert screen.query_one("#sessions", widgets.DataTable).row_count == 1
        pilot.app.exit()

    monkeypatch.setattr(
        home.Agent6HomeApp,
        "run",
        functools.partialmethod(home.Agent6HomeApp.run, headless=True, auto_pilot=scenario),
    )
    assert home.run_home(state, tmp_path) is None
    # Once per break: each refresh repeats a reason that still holds.
    shown, repeated, fixed, again = seen
    ((message, severity),) = shown
    assert "sandbox.no_such_key: unknown key\n" in message
    assert "fix: agent6 config fix" in message and severity == "error"
    assert (repeated, fixed, again) == ([], [], shown)


def test_home_app_lists_runs_and_opens_the_new_task_view(tmp_path: pathlib.Path) -> None:
    import asyncio

    from agent6.ui.tui import home as tui_home
    from agent6.ui.tui import new_work as tui_new_work

    a6 = tmp_path / ".agent6"
    _write_run(a6, "runs", "r1", [{"type": "session.start", "mode": "run", "user_task": "do [x]"}])

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test() as pilot:
            from textual import widgets

            await pilot.pause()  # let on_mount push the HomeScreen
            assert isinstance(app.screen, tui_home.HomeScreen)  # hub lives on its own screen
            table = app.screen.query_one("#sessions", widgets.DataTable)
            assert table.row_count == 1  # the one run is listed
            # 'n' opens the new-task view (an empty conversation); Esc backs out.
            await pilot.press("n")
            await pilot.pause()
            assert isinstance(app.screen, tui_new_work.NewWorkScreen)
            intro = str(app.screen.query_one("#draft-notice", widgets.Static).render())
            assert "A run from a plan needs no task." in intro
            assert "/parallel" not in intro and "SPEC" not in intro
            await pilot.press("escape")
            await pilot.pause()
            assert isinstance(app.screen, tui_home.HomeScreen)

    asyncio.run(scenario())


def test_new_task_view_esc_closes_an_open_list_before_the_view(tmp_path: pathlib.Path) -> None:
    """Esc with a picker's list or a menu open closes just that, keeping the view and the task."""
    import asyncio

    from textual import widgets

    from agent6.ui.tui import composer, menubar
    from agent6.ui.tui import home as tui_home
    from agent6.ui.tui import new_work as tui_new_work

    a6 = tmp_path / ".agent6"
    _write_run(a6, "runs", "r1", [{"type": "session.start", "mode": "run", "user_task": "x"}])

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            app.push_screen(tui_new_work.NewWorkScreen(tmp_path, presets=["review"]))
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, tui_new_work.NewWorkScreen)
            await pilot.press("k", "e", "e", "p")
            picker = screen.query_one("#draft-preset", widgets.Select)
            picker.focus()
            await pilot.press("enter")
            await pilot.pause()
            assert picker.expanded
            await pilot.press("escape")
            await pilot.pause()
            assert not picker.expanded and picker.has_focus
            screen.query_one(menubar.MenuBar).open("f")
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()
            assert not screen.query_one(menubar.MenuBar).opened
            assert app.screen is screen
            assert screen.query_one("#draft-input", composer.SteerInput).text == "keep"

    asyncio.run(scenario())


def test_the_model_hint_dims_its_label_not_the_model_ids(tmp_path: pathlib.Path) -> None:
    """The `/parallel` model hint dims its `models:` label, never the ids it offers.

    `Text("models: ", style="dim") + Text(ids)` keeps the left part's base style over the whole
    sum, so the ids painted dim too. The new-task composer completed the model picker's routes,
    which hold no role.
    """
    from rich import segment

    from agent6.ui.tui import composer
    from agent6.ui.tui import home as tui_home
    from agent6.ui.tui import new_work as tui_new_work

    config = tmp_path / "flag.toml"
    config.write_text(
        '[providers.o]\nbackend="openai"\nbase_url="http://localhost"\n[models.default]\n'
        'model="o/alpha"\n[models.helper]\nmodel="o/beta"\n'
        '[models.small]\nmodel="o/mistral-small"\n'
    )

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(tmp_path / ".agent6", tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            app.push_screen(tui_new_work.NewWorkScreen(tmp_path, (config,)))
            await pilot.pause()
            bar = app.screen.query_one("#draft-input", composer.SteerInput)
            await pilot.press(*"/parallel low:sm", "tab")
            assert bar.text == "/parallel low:small"
            bar.load_text("")
            await pilot.press(*"/parallel o")
            hint = app.screen.query_one("#draft-completions", composer.SteerCompletions)

            def segments() -> list[segment.Segment]:
                # A widget shown this frame has no size, so no lines, until the next layout.
                return [seg for y in range(hint.size.height) for seg in hint.render_line(y)]

            await waits.wait_for(
                pilot, lambda: any("o/alpha" in seg.text for seg in segments()), "the model hint"
            )
            label = next(seg.style for seg in segments() if "models:" in seg.text)
            ids = next(seg.style for seg in segments() if "o/alpha" in seg.text)
            assert label is not None and label.dim
            assert ids is not None and not ids.dim
            await pilot.press(*"/alpha, ")
            await waits.wait_for(
                pilot, lambda: any("o/beta" in seg.text for seg in segments()), "the next model"
            )
            await pilot.press(*"o/beta -- ")
            await waits.wait_for(
                pilot, lambda: "needs a task after --" in str(hint.render()), "the incomplete task"
            )
            await pilot.press(*"check parser /parallel check CLI")
            output = "\n".join(hint.render_line(y).text for y in range(hint.size.height))
            assert "3 children for 2 tasks" in output, output
            assert "2 attempts (o/alpha, o/beta): check parser" in output
            assert "1 attempt (default): check CLI" in output

    asyncio.run(scenario())


def test_new_task_view_starts_the_chosen_mode_and_preset(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enter in the draft composer starts `<mode>` under the picked preset; Ctrl-J is a newline.

    The hub follows the located session.
    """
    import asyncio

    from textual import widgets

    from agent6.ui.tui import composer
    from agent6.ui.tui import home as tui_home
    from agent6.ui.tui import new_work as tui_new_work

    a6 = tmp_path / ".agent6"
    _write_run(a6, "runs", "r1", [{"type": "session.start", "mode": "run", "user_task": "x"}])
    started: list[tuple[str, str, str]] = []

    def _spawn(
        cwd: pathlib.Path,
        mode: str,
        task: str,
        *,
        preset: str = "",
        model: str = "",
        effort: str = "",
        options: object = None,
        config_paths: object = (),
    ):
        started.append((mode, task, preset))
        return tmp_path / "located", ""

    monkeypatch.setattr(spawn, "spawn_new_work", _spawn)

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            app.push_screen(tui_new_work.NewWorkScreen(tmp_path, presets=["review"]))
            await pilot.pause()
            assert isinstance(app.screen, tui_new_work.NewWorkScreen)
            bar = app.screen.query_one("#draft-input", composer.SteerInput)
            assert bar.border_title == "new session"
            app.screen.query_one("#draft-mode", widgets.Select).value = "plan"
            app.screen.query_one("#draft-preset", widgets.Select).value = "review"
            bar.focus()
            await pilot.pause()
            assert composer.complete_steer("/pa", mode=bar.mode) is None
            assert composer.complete_steer("/r", mode=bar.mode) == "/review "
            await pilot.press("a", "ctrl+j", "b", "enter")
            deadline = time.monotonic() + 10
            while (
                app.screen is bar.screen or not app.screen.is_mounted
            ) and time.monotonic() < deadline:
                await pilot.pause(0.05)
            assert started == [("plan", "a\nb", "review")]
            assert app.session_dir == tmp_path / "located"

    asyncio.run(scenario())


def test_a_start_whose_screen_was_left_still_opens_the_session(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The start worker reaches the app it was handed on the UI thread.

    Reading `self.app` from the thread died once the screen was popped, so the hub never opened it.
    """
    import asyncio
    import threading

    from agent6.ui.tui import composer
    from agent6.ui.tui import home as tui_home
    from agent6.ui.tui import new_work as tui_new_work

    a6 = tmp_path / ".agent6"
    entered = threading.Event()
    gate = threading.Event()

    def _spawn(
        cwd: pathlib.Path,
        mode: str,
        task: str,
        *,
        preset: str = "",
        model: str = "",
        effort: str = "",
        options: object = None,
        config_paths: object = (),
    ):
        entered.set()
        if not gate.wait(timeout=5.0):
            return None, "the test never released the spawn"
        return tmp_path / "located", ""

    monkeypatch.setattr(spawn, "spawn_new_work", _spawn)

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            app.push_screen(tui_new_work.NewWorkScreen(tmp_path))
            await pilot.pause()
            bar = app.screen.query_one("#draft-input", composer.SteerInput)
            bar.focus()
            await pilot.pause()
            await pilot.press("f", "i", "x", "enter")
            await pilot.pause()
            assert entered.wait(2.0), "the spawn never ran"
            app.pop_screen()  # Esc while the start is still locating
            await pilot.pause()
            gate.set()
            deadline = time.monotonic() + 10
            while app.return_value is None and time.monotonic() < deadline:
                await pilot.pause(0.05)
            assert app.return_value == tmp_path / "located"

    asyncio.run(scenario())


def test_a_refusal_after_the_screen_was_left_still_reaches_the_operator(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refusal reaching a popped screen toasts instead of writing into a widget it lost."""
    import asyncio
    import threading

    from agent6.ui.tui import composer
    from agent6.ui.tui import home as tui_home
    from agent6.ui.tui import new_work as tui_new_work

    a6 = tmp_path / ".agent6"
    entered = threading.Event()
    gate = threading.Event()

    def _spawn(
        cwd: pathlib.Path,
        mode: str,
        task: str,
        *,
        preset: str = "",
        model: str = "",
        effort: str = "",
        options: object = None,
        config_paths: object = (),
    ):
        entered.set()
        gate.wait(timeout=5.0)
        return None, "REFUSING: the tree is dirty"

    monkeypatch.setattr(spawn, "spawn_new_work", _spawn)

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            app.push_screen(tui_new_work.NewWorkScreen(tmp_path))
            await pilot.pause()
            app.screen.query_one("#draft-input", composer.SteerInput).focus()
            await pilot.pause()
            await pilot.press("f", "i", "x", "enter")
            await pilot.pause()
            assert entered.wait(2.0), "the spawn never ran"
            app.pop_screen()  # Esc while the start is still locating
            await pilot.pause()
            gate.set()
            deadline = time.monotonic() + 10
            toasts: list[tuple[str, str]] = []
            while not toasts and time.monotonic() < deadline:
                await pilot.pause(0.05)
                toasts = [(n.message, n.severity) for n in app._notifications]
            assert ("REFUSING: the tree is dirty", "error") in toasts, toasts

    asyncio.run(scenario())


def test_new_task_view_keeps_the_text_on_a_refusal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused start renders its reason and hands the typed text back to the composer."""
    import asyncio

    from textual import widgets

    from agent6.ui.tui import composer
    from agent6.ui.tui import home as tui_home
    from agent6.ui.tui import new_work as tui_new_work

    a6 = tmp_path / ".agent6"

    def _spawn(
        cwd: pathlib.Path,
        mode: str,
        task: str,
        *,
        preset: str = "",
        model: str = "",
        effort: str = "",
        options: object = None,
        config_paths: object = (),
    ):
        return None, "REFUSING: 1 tracked file has uncommitted changes:\n- [git] seed.txt"

    monkeypatch.setattr(spawn, "spawn_new_work", _spawn)

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            app.push_screen(tui_new_work.NewWorkScreen(tmp_path))
            await pilot.pause()
            bar = app.screen.query_one("#draft-input", composer.SteerInput)
            bar.focus()
            await pilot.pause()
            await pilot.press("f", "i", "x", "enter")
            deadline = time.monotonic() + 10
            notice = app.screen.query_one("#draft-notice", widgets.Static)
            while "REFUSING" not in str(notice.render()) and time.monotonic() < deadline:
                await pilot.pause(0.05)
            shown = str(notice.render())
            assert "REFUSING" in shown and "[git] seed.txt" in shown  # markup-safe
            assert bar.text == "fix"  # back in the composer, not lost
            assert app.return_value is None and isinstance(app.screen, tui_new_work.NewWorkScreen)

    asyncio.run(scenario())


@pytest.mark.parametrize("text", ["/undo", "/pin short"])
def test_a_command_for_a_session_is_refused_in_the_new_session_box(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    """`/undo` or `/pin TEXT` typed as a first message became the task of a run."""
    from textual import widgets

    from agent6.ui.tui import composer
    from agent6.ui.tui import home as tui_home
    from agent6.ui.tui import new_work as tui_new_work

    started: list[object] = []

    def locate(*args: object, **_kwargs: object) -> tuple[pathlib.Path | None, str]:
        started.append(args)
        return None, "not started"

    monkeypatch.setattr(spawn, "spawn_and_locate", locate)

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(tmp_path / ".agent6", tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            app.push_screen(tui_new_work.NewWorkScreen(tmp_path))
            screen = await waits.mounted(pilot, tui_new_work.NewWorkScreen)
            await pilot.press(*("space" if char == " " else char for char in text), "enter")
            notice = screen.query_one("#draft-notice", widgets.Static)
            refusal = f"{text.split(maxsplit=1)[0]} is a composer command, not an instruction"
            await waits.painted(pilot, notice, refusal)
            assert screen.query_one("#draft-input", composer.SteerInput).text == text
            assert started == []

    asyncio.run(scenario())


def test_typing_during_a_slow_start_reaches_the_conversation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The new session takes input before its worker writes the first event."""
    import threading

    from agent6.ui.tui import composer, conversation, home

    root = tmp_path / ".agent6"
    gate = threading.Event()

    def start(cwd: pathlib.Path, mode: str, task: str, **kwargs: object):
        assert gate.wait(5)
        return _write_run(root, "runs", "r1", [{"type": "session.start", "user_task": task}]), ""

    monkeypatch.setattr(spawn, "spawn_new_work", start)

    async def scenario() -> None:
        app = home.Agent6HomeApp(root, tmp_path)
        async with app.run_test() as pilot:
            try:
                await pilot.press("n", "x", "enter", "a", "b", "c")
                bar = app.screen.query_one(composer.SteerInput)
                assert bar.has_focus and bar.text == "abc"
                assert bar.mode == "steer" and app.sub_title.startswith("conversation")
            finally:
                gate.set()
            await waits.wait_for(
                pilot, lambda: isinstance(app.screen, conversation.ConversationScreen), "live view"
            )
            await pilot.press("d")
            assert app.screen.query_one("#conv-input", composer.SteerInput).text == "abcd"

    asyncio.run(scenario())


def test_the_starting_notice_paints_ansi_cyan(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`starting the run…` paints ANSI cyan, which the theme maps to its own shade.

    As a base style it painted CSS #00ffff on every theme, 1.1:1 on agent6-light.
    """
    import threading

    from textual import widgets

    from agent6.ui.tui import composer
    from agent6.ui.tui import home as tui_home
    from agent6.ui.tui import new_work as tui_new_work

    gate = threading.Event()

    def _spawn(
        cwd: pathlib.Path,
        mode: str,
        task: str,
        *,
        preset: str = "",
        model: str = "",
        effort: str = "",
        options: object = None,
        config_paths: object = (),
    ):
        gate.wait(timeout=5.0)
        return tmp_path / "located", ""

    monkeypatch.setattr(spawn, "spawn_new_work", _spawn)

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(tmp_path / ".agent6", tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            app.push_screen(tui_new_work.NewWorkScreen(tmp_path))
            await pilot.pause()
            app.screen.query_one("#draft-input", composer.SteerInput).focus()
            await pilot.pause()
            await pilot.press("f", "i", "x", "enter")
            notice = app.screen.query_one("#draft-notice", widgets.Static)
            try:
                (style,) = await waits.painted(pilot, notice, "starting the run…")
            finally:
                gate.set()
            assert style.bold and style.color == _ANSI_CYAN
            await waits.wait_for(
                pilot,
                lambda: app.screen is not notice.screen and app.screen.is_mounted,
                "the start to finish",
            )

    asyncio.run(scenario())


def test_the_refusal_notice_paints_ansi_red(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused start's reason paints ANSI red, which the theme maps to its own shade.

    As a base style it painted CSS #ff0000 on every theme, 3.4:1 on agent6-light.
    """
    from textual import widgets

    from agent6.ui.tui import composer
    from agent6.ui.tui import home as tui_home
    from agent6.ui.tui import new_work as tui_new_work

    def _spawn(
        cwd: pathlib.Path,
        mode: str,
        task: str,
        *,
        preset: str = "",
        model: str = "",
        effort: str = "",
        options: object = None,
        config_paths: object = (),
    ):
        return None, "REFUSING: the tree is dirty"

    monkeypatch.setattr(spawn, "spawn_new_work", _spawn)

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(tmp_path / ".agent6", tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            app.push_screen(tui_new_work.NewWorkScreen(tmp_path))
            await pilot.pause()
            app.screen.query_one("#draft-input", composer.SteerInput).focus()
            await pilot.pause()
            await pilot.press("f", "i", "x", "enter")
            notice = app.screen.query_one("#draft-notice", widgets.Static)
            (style,) = await waits.painted(pilot, notice, "REFUSING: the tree is dirty")
            assert style.bold and style.color == _ANSI_RED

    asyncio.run(scenario())


def test_the_hub_merges_the_run_in_this_process(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hub's merge runs `sessions merge`'s own code and reports what it said, mark dropped."""
    from agent6.ui.tui import home
    from tests.unit import test_cli_sessions_merge as merge_tests

    merge_tests._setup_run(
        tmp_path, "r1-AAAAAA", commits=[("a.txt", "a\n", "agent6 turn 1: add a")]
    )

    def _no_child(*_a: object, **_k: object) -> tuple[bool, str]:
        raise AssertionError("the hub's merge spawned a child")

    monkeypatch.setattr(spawn, "run_cli_capture", _no_child)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "r1-AAAAAA"

    end, msg = home._merge_run(tmp_path, session_dir)

    assert end.code == 0
    assert msg.startswith("merged agent6/r1-AAAAAA into main (")
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "a\n"


@pytest.mark.parametrize("conflict", [False, True])
def test_merge_action_confirms_then_merges(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, conflict: bool
) -> None:
    """`m` opens a confirm modal; confirming merges the selected run.

    A conflict in a run with its own worktree named a terminal command; the hub offers the
    resume that merges the base into the run's work.
    """
    import asyncio
    import subprocess

    from textual import widgets

    from agent6.ui.tui import home, modals
    from agent6.ui.tui import home as tui_home

    a6 = tmp_path / ".agent6"
    rd = _write_run(a6, "runs", "r1", [{"type": "session.start", "mode": "run", "user_task": "x"}])
    # Merge is offered only for a run whose branch holds commits its base does not.
    repo = tmp_path
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "seed.txt").write_text("seed\n")
    subprocess.run(["git", "add", "seed.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repo, check=True)
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    (repo / "work.txt").write_text("work\n")
    subprocess.run(["git", "add", "work.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "work"], cwd=repo, check=True)
    subprocess.run(["git", "branch", "agent6/r1"], cwd=repo, check=True)
    subprocess.run(["git", "reset", "-q", "--hard", base], cwd=repo, check=True)
    (rd / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "r1",
                "mode": "run",
                "user_task": "x",
                "base_sha": base,
                "base_branch": "main",
                "run_branch": "agent6/r1",
            }
        ),
        encoding="utf-8",
    )

    calls: list[str] = []

    def _fake_merge(
        cwd: pathlib.Path, session_dir: pathlib.Path, config_paths: object, titles: object
    ) -> tuple[merge_plan.MergeEnd, str]:
        assert titles == ()
        calls.append(session_dir.name)
        if conflict:
            return merge_plan.MergeEnd(1, resolve_with="main"), "CONFLICT: in a.py.\nOr by hand: x"
        return merge_plan.MergeEnd(0), "merged"

    resumed: list[tuple[str, tuple[str, ...]]] = []

    def _fake_resume(_cwd: pathlib.Path, session_id: str, **kw: Any) -> str:
        resumed.append((session_id, kw["flags"]))
        return ""

    monkeypatch.setattr(spawn, "spawn_detached_resume", _fake_resume)
    monkeypatch.setattr(home, "_merge_run", _fake_merge)
    same = "unmerged sessions that changed some of the same paths: r2 (work.txt)"

    def _same_paths(cwd: pathlib.Path, session_dir: pathlib.Path) -> str:
        return same if session_dir.name == "r1" else ""

    # The note's own content is pinned where a merge prints it; here the confirm shows it.
    monkeypatch.setattr(home.merge_plan, "same_paths_note", _same_paths)

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            tbl = app.screen.query_one("#sessions", widgets.DataTable)
            tbl.focus()
            tbl.move_cursor(row=0)
            await pilot.press("m")
            await pilot.pause()
            assert isinstance(app.screen, modals.MergeModal)
            said = str(app.screen.query_one("#merge-scroll > Static", widgets.Static).content)
            assert said.startswith("Merge session r1?") and said.endswith(f"\n\n{same}"), said
            await pilot.press("left", "enter")  # confirm
            await pilot.pause()
            assert calls == ["r1"]  # merged the selected run
            if conflict:
                assert isinstance(app.screen, modals.ConfirmModal)
                said = str(app.screen.query_one("#confirm-box > Static", widgets.Static).content)
                assert said.startswith("Merge conflict in session r1\n\nCONFLICT: in a.py.\n\n"), (
                    said
                )
                assert "Or by hand" not in said
                await pilot.press("left", "enter")
                await pilot.pause()
            assert resumed == ([("r1", ("--merge=main",))] if conflict else [])

    asyncio.run(scenario())


def test_a_conflict_in_a_worktree_offers_the_resume_before_any_merge(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hub asked to merge first, and offered the resume that resolves it after the click."""
    from textual import widgets

    from agent6 import paths
    from agent6.ui.tui import home, modals
    from tests.unit import test_merge_titles as titles_env

    monkeypatch.chdir(tmp_path)
    titles_env._run(tmp_path)
    titles_env._worktree_conflict(tmp_path)
    resumed: list[tuple[str, tuple[str, ...]]] = []

    def resume(_cwd: pathlib.Path, session_id: str, **kw: Any) -> str:
        resumed.append((session_id, kw["flags"]))
        return ""

    monkeypatch.setattr(spawn, "spawn_detached_resume", resume)

    async def scenario() -> None:
        app = home.Agent6HomeApp(paths.state_dir(tmp_path), tmp_path)
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            app.screen.query_one("#sessions", widgets.DataTable).focus()
            await pilot.press("m")
            dialog = await waits.mounted(pilot, modals.ConfirmModal)
            said = str(dialog.query_one("#confirm-box > Static", widgets.Static).content)
            assert said.startswith(f"Merge conflict in session {titles_env.SID}\n\nCONFLICT: ")
            labels = [str(button.label) for button in dialog.query(widgets.Button)]
            assert labels[0].startswith("Resume and resolve") and labels[1].startswith("Cancel")
            assert len(labels) == 2
            await pilot.press("left", "enter")
            await pilot.pause()

    asyncio.run(scenario())
    assert resumed == [(titles_env.SID, ("--merge=main",))]


def test_home_open_run_returns_its_dir(tmp_path: pathlib.Path) -> None:
    """Enter on a hub row opens the run: the app exits returning that session directory."""
    import asyncio

    from textual import widgets

    from agent6.ui.tui import home as tui_home

    a6 = tmp_path / ".agent6"
    rd = _write_run(a6, "runs", "r1", [{"type": "session.start", "mode": "run", "user_task": "x"}])

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            tbl = app.screen.query_one("#sessions", widgets.DataTable)
            tbl.focus()
            tbl.move_cursor(row=0)
            await pilot.press("enter")
            await pilot.pause()
        assert app.return_value == rd  # opened the selected run

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("reason", "verification", "label"),
    [
        ("provider_error", "unverified", "failed · provider error"),
        ("silent_finish", "passed", "finished · no finish call"),
        ("metric_plateau", "passed", "finished · metric plateau"),
    ],
)
def test_hub_status_label_matches_the_cli_and_web_for_the_same_dir(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
    verification: str,
    label: str,
) -> None:
    """The TUI hub must keep a harness end's label, matching the CLI and web hubs."""
    import asyncio

    from textual import widgets

    from agent6.ui.tui import home as tui_home
    from agent6.ui.web import model as web_model
    from agent6.viewmodel import listing

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    a6 = paths.state_dir(repo)
    rd = _write_run(
        a6,
        "runs",
        reason,
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "session.stop", "verification": verification, "reason": reason},
        ],
    )
    cli_row = listing.summary_row(listing.summarize_session_dir(rd))
    (web_row,) = web_model.hub_payload(repo)["sessions"]

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, repo)
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            table = app.screen.query_one("#sessions", widgets.DataTable)
            tui_label = str(table.get_row_at(0)[1])
            assert (web_row["status"], web_row["status_label"]) == (
                cli_row["status"],
                cli_row["status_label"],
            )
            assert tui_label == cli_row["status_label"] == label

    asyncio.run(scenario())


def test_hub_repaints_a_dying_run_without_a_keypress(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hub polls, so a run that dies while listed does not keep its last word."""
    from textual import widgets

    from agent6.ui.tui import home as home_mod
    from agent6.ui.tui import home as tui_home

    monkeypatch.setattr(home_mod, "_HUB_POLL_S", 0.2)
    a6 = tmp_path / ".agent6"
    rd = _write_run(a6, "runs", "r1", [{"type": "session.start", "mode": "run"}])
    (rd / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test(size=(140, 40)) as pilot:

            def status_cell() -> str:
                table = app.screen.query_one("#sessions", widgets.DataTable)
                if table.row_count == 0:
                    return ""
                return str(table.get_row_at(0)[1])

            await waits.wait_for(pilot, lambda: "running" in status_cell(), "the running row")
            (rd / "worker.pid").write_text("999999999", encoding="utf-8")  # dies
            # No keypress, no screen change: the poll alone must repaint.
            await waits.wait_for(pilot, lambda: "dead" in status_cell(), "the dead repaint")

    asyncio.run(scenario())


def test_attention_notice_names_a_wait_and_an_end() -> None:
    """The hub announces a session that starts waiting, or a live one that ended; nothing else."""
    from agent6.ui.tui import home as tui_home
    from agent6.viewmodel import listing as viewmodel_listing
    from agent6.viewmodel.session import status as session_status

    def summary(status: str, detail: str = "") -> viewmodel_listing.SessionSummary:
        return viewmodel_listing.SessionSummary(
            session_id="r1",
            mode="run",
            task_label=session_status.TaskLabel("fix the clock"),
            status=status,
            detail=detail,
            cost_usd=0.0,
            usd_partial=False,
            last_activity=0.0,
        )

    assert tui_home.attention_notice("running", summary("running")) is None
    assert tui_home.attention_notice("running", summary("waiting", "needs answer")) == (
        "r1 needs you",
        "needs answer",
    )
    ended = tui_home.attention_notice("running", summary("passed"))
    assert tui_home._status_cells(summary("passed"))[0].style == ""
    assert ended is not None and ended[0] == "r1 passed"
    assert tui_home.attention_notice("passed", summary("dead")) is None


def test_the_hub_announces_a_run_that_starts_waiting(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A poll that finds a running session now waiting toasts and sends a desktop notice."""
    from textual import widgets

    from agent6.ui.tui import home as tui_home

    monkeypatch.setattr(tui_home, "_HUB_POLL_S", 0.2)
    sent: list[tuple[str, str]] = []

    def record(title: str, body: str = "") -> bool:
        sent.append((title, body))
        return True

    monkeypatch.setattr(tui_home.notify, "desktop_notify", record)
    a6 = tmp_path / ".agent6"
    rd = _write_run(a6, "runs", "r1", [{"type": "session.start", "mode": "run", "user_task": "t"}])
    (rd / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test(size=(140, 40)) as pilot:

            def status_cell() -> str:
                table = app.screen.query_one("#sessions", widgets.DataTable)
                return str(table.get_row_at(0)[1]) if table.row_count else ""

            await waits.wait_for(pilot, lambda: "running" in status_cell(), "the running row")
            assert sent == []  # the first poll seeds, it announces nothing
            with (rd / "logs.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {"type": "approval.prompt", "id": "approval-1", "prompt": "run tests?"}
                    )
                    + "\n"
                )
            await waits.wait_for(pilot, lambda: bool(sent), "the desktop notice")
            assert sent[0][0] == "agent6: r1 needs you"
            assert "waiting" in status_cell()

    asyncio.run(scenario())


def test_hub_refresh_keeps_the_selected_run_as_rows_reorder(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The poll rebuilds the table, and the selection follows the run it was on by id."""
    from textual import widgets

    from agent6.ui.tui import home as home_mod
    from agent6.ui.tui import home as tui_home

    monkeypatch.setattr(home_mod, "_HUB_POLL_S", 3600.0)  # manual refresh only
    a6 = tmp_path / ".agent6"
    for name, ts in (("r1", 1000), ("r2", 2000), ("r3", 3000)):
        rd = _write_run(a6, "runs", name, [{"type": "session.start", "mode": "run"}])
        os.utime(rd / "logs.jsonl", (ts, ts))

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test(size=(140, 40)) as pilot:

            def table() -> widgets.DataTable[Any]:  # newest first: r3, r2, r1
                return app.screen.query_one("#sessions", widgets.DataTable)

            await waits.wait_for(pilot, lambda: table().row_count == 3, "the three rows")
            await pilot.press("down")  # cursor onto r2
            scr = app.screen
            assert isinstance(scr, tui_home.HomeScreen)
            runs = scr._runs
            assert runs[table().cursor_row].name == "r2"
            # r1 gets fresh activity and jumps to the top: order becomes r1, r3, r2.
            os.utime(runs[2] / "logs.jsonl", (9000, 9000))
            await pilot.press("r")
            await pilot.pause()
            runs = scr._runs
            assert runs[table().cursor_row].name == "r2"

    asyncio.run(scenario())


def test_hub_cost_cell_uses_plan_points_for_a_plan_metered_run(tmp_path: pathlib.Path) -> None:
    import asyncio

    from textual import widgets

    from agent6.ui.tui import home as tui_home

    a6 = tmp_path / ".agent6"
    _write_run(
        a6,
        "runs",
        "plan-metered",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {
                "type": "budget.update",
                "usd_total": 0.0,
                "plan_observed_points": 2.5,
                "plan_cap": 6.0,
            },
            {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
        ],
    )

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            table = app.screen.query_one("#sessions", widgets.DataTable)
            cost = [str(c.label) for c in table.columns.values()].index("usage")
            assert str(table.get_row_at(0)[cost]) == "2.5pt"

    asyncio.run(scenario())


def test_cost_cell_marks_partial_and_spells_a_zero() -> None:
    """The listing rows render the `~` lower-bound marker as `sessions show` does.

    A run that spent nothing read blank, and an all-unpriced run `~$0.0000`, a zero for a cost
    nothing priced.
    """
    from agent6.viewmodel import format

    assert format.format_usage_cell(0.0123, partial=True) == "~$0.01"
    assert format.format_usage_cell(0.0, partial=True) == "$?"
    assert format.format_usage_cell(0.0, partial=False) == "$0"
    assert format.format_usage_cell(0.0123, partial=False) == "$0.01"
    # A run that spent plan points and dollars shows both: the dollars were hidden.
    assert format.format_usage_cell(0.0, plan_points=1) == "1pt"
    assert format.format_usage_cell(0.0, partial=True, plan_points=1) == "1pt + $?"
    assert format.format_usage_cell(0.03, plan_points=1) == "1pt + $0.03"
    assert format.format_usage_cell(0.03, partial=True, plan_points=1) == "1pt + ~$0.03"


def test_tui_hub_is_pointed_at_the_state_dir_not_the_sessions_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """`agent6 tui` hands `run_home` the STATE dir, the base every bucket lookup is relative to.

    Handing it `<state>/sessions` made `bucket_dir` append `sessions/` a second
    time, so the hub listed nothing while the CLI and the web listed every
    session, and the TUI's machine watch read the authoring bucket instead of
    the instance dir. Every other test calls `session_dirs` directly, so
    nothing covered the argument.
    """
    from agent6.ui.cli import live, plan_watch
    from agent6.ui.tui import home

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(live, "tui_has_terminal", lambda: True)
    seen: list[pathlib.Path] = []

    def _capture(base: pathlib.Path, *_rest: object) -> None:
        seen.append(base)

    monkeypatch.setattr(home, "run_home", _capture)
    assert plan_watch._cmd_tui() == 0
    assert seen == [paths.state_dir(tmp_path)]


def test_the_hub_opens_the_fork_that_its_own_view_has_started(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hub's app shows a session it started itself; a message there can start a fork.

    The fork opens with its message, and Esc from it leads back to the hub, where a row opens
    its session without one.
    """
    import functools

    from agent6.ui.cli import live, plan_watch
    from agent6.ui.tui import app as tui_app
    from agent6.ui.tui import composer, home

    monkeypatch.chdir(tmp_path)
    root = paths.state_dir(tmp_path)
    undone: list[dict[str, Any]] = [
        {"type": "session.start", "mode": "run", "user_task": "x"},
        {"type": "session.undone", "new_session_id": "fork-BBBBBB", "undone_text": "x"},
        {"type": "session.stop", "reason": "undone"},
    ]
    source = root / "sessions" / "runs" / "source-AAAAAA"

    def start(*_a: object, **_k: object) -> tuple[pathlib.Path, str]:
        return _write_run(root, "runs", source.name, undone), ""

    def resume(*_a: object, **_k: object) -> str:
        return ""

    monkeypatch.setattr(live, "tui_has_terminal", lambda: True)
    monkeypatch.setattr(spawn, "spawn_new_work", start)
    monkeypatch.setattr(spawn, "spawn_detached_resume", resume)
    hubs: list[str] = []

    async def drive(pilot: Any) -> None:
        app = pilot.app
        await waits.mounted(pilot, home.HomeScreen)
        if hubs:  # Esc from the fork's view: the hub again
            hubs.append("back")
            await pilot.press("enter")
            return
        hubs.append("first")
        await pilot.press("n", "x", "enter")
        await waits.wait_for(pilot, lambda: app._session_dir is not None, "the session's view")
        await waits.wait_for(pilot, lambda: app.screen is app._conv, "the conversation")
        bar = app._conv.query_one("#conv-input", composer.SteerInput)
        await waits.wait_for(pilot, lambda: app.continue_as == "fork-BBBBBB", "the undo")
        await waits.wait_for(pilot, lambda: bar.text == "x", "the undone text")
        bar.load_text("y")
        await pilot.press("enter")
        await waits.wait_for(pilot, lambda: app.return_value is not None, "the view to close")

    monkeypatch.setattr(
        home.Agent6HomeApp,
        "run",
        functools.partialmethod(home.Agent6HomeApp.run, headless=True, auto_pilot=drive),
    )
    opened: list[tuple[pathlib.Path, object, object]] = []

    def view(session_dir: pathlib.Path, **options: object) -> tui_app.TuiExit:
        opened.append((session_dir, options["sent"], options["draft"]))
        return tui_app.TuiExit(quit_hub=len(opened) == 2)

    monkeypatch.setattr(tui_app, "run_tui", view)
    assert plan_watch._cmd_tui() == 0
    fork = source.with_name("fork-BBBBBB")
    assert opened == [
        (fork, tui_app._Sent(choices.Picks(), fork, before="", text="y"), ""),
        (source, None, ""),
    ]
    assert hubs == ["first", "back"]


def test_a_quit_on_the_hub_names_each_session_it_leaves_running(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The sessions this terminal UI had open or started went on spending without a word.

    One that has ended by the quit is not named, nor one of another terminal that the hub only
    lists.
    """
    import functools

    from textual import app as textual_app
    from textual import widgets

    from agent6.ui.cli import live, plan_watch
    from agent6.ui.tui import home

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(live, "tui_has_terminal", lambda: True)
    root = paths.state_dir(tmp_path)

    def write(name: str, worker_pid: int) -> pathlib.Path:
        rows: list[dict[str, object]] = [{"type": "session.start", "mode": "run", "user_task": "x"}]
        run = _write_run(root, "runs", f"{name}-AAAAAA", rows)
        process.write_worker_pid(run, worker_pid)
        return run

    # A worker that this process has started, as a resume from the hub does.
    worker = subprocess.Popen(["sleep", "60"])
    opened, over = write("opened", os.getpid()), write("over", os.getpid())
    started = write("started", worker.pid)
    write("beside", os.getppid())

    def start(*_a: object, **_k: object) -> tuple[pathlib.Path, str]:
        return write("in-place", os.getpid()), ""

    monkeypatch.setattr(spawn, "spawn_new_work", start)
    visits: list[pathlib.Path | None] = [None, opened, over]

    async def drive(pilot: Any) -> None:
        app = pilot.app
        if isinstance(app, home.Agent6HomeApp):
            hub = await waits.mounted(pilot, home.HomeScreen)
            if not visits:
                await pilot.press("q")
                return
            if (visit := visits.pop(0)) is not None:
                table = hub.query_one("#sessions", widgets.DataTable)
                table.move_cursor(row=hub._runs.index(visit))
                await pilot.press("enter")
                return
            await pilot.press("n", "x", "enter")
            await waits.wait_for(pilot, lambda: app._session_dir is not None, "the new session")
        await waits.wait_for(pilot, lambda: app.screen is app._conv, "the conversation")
        if app.session_dir == over:
            process.clear_worker_pid(over)
        await pilot.press("escape")

    monkeypatch.setattr(
        textual_app.App,
        "run",
        functools.partialmethod(textual_app.App.run, headless=True, auto_pilot=drive),
    )
    try:
        assert plan_watch._cmd_tui() == 0
    finally:
        worker.kill()
        worker.wait()
    assert capsys.readouterr().out.splitlines() == [
        line
        for name in ("in-place-AAAAAA", opened.name, started.name)
        for line in (
            f"[agent6] detached: {name} keeps running.",
            f"          reattach:  agent6 attach {name}",
        )
    ]


def test_a_wide_hub_names_the_branch_and_r_opens_the_review_composer(
    tmp_path: pathlib.Path,
) -> None:
    """From 140 columns the table adds a run's branch; `R` opens new work on `/review <branch>`."""
    import asyncio
    import subprocess

    from textual import widgets

    from agent6.ui.tui import composer
    from agent6.ui.tui import home as tui_home
    from agent6.ui.tui import new_work as tui_new_work

    a6 = tmp_path / ".agent6"
    rd = _write_run(
        a6,
        "runs",
        "r1",
        [
            {"type": "session.start", "mode": "run", "user_task": "x"},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    repo = tmp_path
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "seed.txt").write_text("seed\n")
    subprocess.run(["git", "add", "seed.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repo, check=True)
    subprocess.run(["git", "branch", "agent6/r1"], cwd=repo, check=True)
    (rd / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "r1",
                "mode": "run",
                "user_task": "x",
                "base_branch": "main",
                "run_branch": "agent6/r1",
            }
        ),
        encoding="utf-8",
    )

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test(size=(160, 40)) as pilot:
            screen = app.screen
            assert isinstance(screen, tui_home.HomeScreen)
            table = screen.query_one("#sessions", widgets.DataTable)
            await waits.wait_for(pilot, lambda: table.row_count == 1, "the row")
            labels = [str(column.label) for column in table.columns.values()]
            assert labels[-2:] == ["branch", "task"]
            row = [str(cell) for cell in table.get_row_at(0)]
            assert row[labels.index("branch")] == "agent6/r1"
            await pilot.press("R")
            await pilot.pause()
            assert isinstance(app.screen, tui_new_work.NewWorkScreen)
            assert app.screen.query_one("#draft-input", composer.SteerInput).text == (
                "/review agent6/r1"
            )

    asyncio.run(scenario())


def test_merge_is_greyed_out_for_a_live_run(tmp_path: pathlib.Path) -> None:
    """The hub greys Merge on a live run, since `sessions merge` always refuses one.

    None greys it; False would hide it, and a missing key reads as a missing capability.
    """
    import asyncio
    import os

    from agent6.ui.tui import home as tui_home

    a6 = tmp_path / ".agent6"
    live = _write_run(
        a6, "runs", "r-live", [{"type": "session.start", "mode": "run", "user_task": "x"}]
    )
    (live / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            assert screen.check_action("merge_selected", ()) is None
            assert screen.check_action("refresh", ()) is True

    asyncio.run(scenario())


def test_hub_folded_group_shows_its_latest_activity(tmp_path: pathlib.Path) -> None:
    """A folded group's row time is the group's latest activity, as `sessions list` shows it.

    The parent's own journal is quiet while its children run.
    """
    import asyncio

    from textual import widgets

    from agent6.ui.tui import home as tui_home
    from agent6.viewmodel import format

    a6 = tmp_path / ".agent6"
    parent = _write_run(
        a6, "runs", "fan", [{"type": "session.start", "mode": "run", "user_task": "t"}]
    )
    (parent / "manifest.json").write_text(json.dumps({"mode": "run"}), encoding="utf-8")
    for child in (1, 2):
        ld = _write_run(
            a6,
            "runs",
            f"fan-l{child}",
            [{"type": "session.start", "mode": "run", "user_task": "t"}],
        )
        (ld / "manifest.json").write_text(
            json.dumps(
                {"mode": "run", "parallel": {"group": "fan", "number": child, "parent": "fan"}}
            ),
            encoding="utf-8",
        )
    old, new = 1_700_000_000, 1_700_007_200
    os.utime(parent / "logs.jsonl", (old, old))
    for child in (1, 2):
        os.utime(a6 / "sessions" / "runs" / f"fan-l{child}" / "logs.jsonl", (new, new))

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test(size=(120, 30)) as pilot:  # wide: the full date and time
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, tui_home.HomeScreen)
            table = screen.query_one("#sessions", widgets.DataTable)
            assert table.row_count == 1  # folded: one row for the group
            assert str(table.get_row_at(0)[0]) == format.format_when(new)

    asyncio.run(scenario())


def test_the_hub_table_names_its_columns_like_the_cli(tmp_path: pathlib.Path) -> None:
    """The time column has one name across the CLI, TUI and web hubs."""
    import asyncio

    from textual import widgets

    from agent6.ui.tui import home as tui_home

    a6 = tmp_path / ".agent6"
    _write_run(a6, "runs", "r1", [{"type": "session.start", "mode": "run", "user_task": "r1"}])

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, tui_home.HomeScreen)
            table = screen.query_one("#sessions", widgets.DataTable)
            labels = [str(column.label) for column in table.columns.values()]
            assert labels == ["updated", "status", "usage", "id", "task"]

    asyncio.run(scenario())


def test_delete_action_confirms_then_shells_out(
    tmp_path: pathlib.Path, monkeypatch: object
) -> None:
    """`d` opens a confirm modal; confirming runs `agent6 sessions remove` for the selected run."""
    import asyncio

    from textual import widgets

    from agent6.ui.tui import home, modals
    from agent6.ui.tui import home as tui_home

    a6 = tmp_path / ".agent6"
    _write_run(a6, "runs", "r1", [{"type": "session.start", "mode": "run", "user_task": "x"}])
    calls: list[str] = []

    def _fake_delete(
        cwd: pathlib.Path, session_id: str, config_paths: object = ()
    ) -> tuple[bool, str]:
        calls.append(session_id)
        return True, "removed"

    monkeypatch.setattr(home, "_run_delete_cli", _fake_delete)  # pyrefly: ignore[missing-attribute]

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            tbl = app.screen.query_one("#sessions", widgets.DataTable)
            tbl.focus()
            tbl.move_cursor(row=0)
            await pilot.press("d")
            await pilot.pause()
            assert isinstance(app.screen, modals.ConfirmModal)
            await pilot.press("left", "enter")
            await pilot.pause()
            assert calls == ["r1"]

    asyncio.run(scenario())


@pytest.mark.parametrize("deleted", [False, True], ids=["never-any", "last-one-deleted"])
def test_a_hub_without_a_session_dims_each_action_that_needs_one(
    tmp_path: pathlib.Path, deleted: bool
) -> None:
    """Open, View logs and Findings were offered, did nothing and said nothing."""
    from textual.widgets._footer import FooterKey

    from agent6.ui.tui import home, menubar

    a6 = tmp_path / "state"
    ended: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "session.stop", "reason": "completed", "verification": "passed"},
    ]
    needs_one = {
        "open_selected": "Open selected",
        "merge_selected": "Merge selected session…",
        "review_selected": "Review selected session's branch…",
        "delete_selected": "Delete selected session…",
        "view_logs": "View logs",
        "view_findings": "Findings",
        "toggle_children": "Fold/expand children",
    }

    async def scenario() -> None:
        app = home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test(size=(160, 40)) as pilot:
            screen = await waits.mounted(pilot, home.HomeScreen)

            def dimmed() -> set[str]:
                return {k.action for k in screen.query(FooterKey) if k.has_class("-disabled")}

            if deleted:
                await waits.wait_for(pilot, lambda: not dimmed(), "the session's actions")
                assert screen.check_action("open_selected", ()) is True
                shutil.rmtree(session)
                screen.action_refresh()
            shown = {action for action, _ in screen.FOOTER} & set(needs_one) - {"toggle_children"}
            await waits.wait_for(pilot, lambda: dimmed() == shown, "the dimmed footer")
            options = [o for m in screen.MENUS for o in menubar._menu_options(m.items, {}, screen)]
            assert {o.id for o in options if o.disabled} == set(needs_one)
            offered = {item.label for item, _handler, _help in screen.palette_commands()}
            assert not offered & set(needs_one.values())
            assert {"New session…", "Prune merged sessions…", "Questions"} <= offered

    session = _write_run(a6, "runs", "done-AAAAAA", ended) if deleted else a6
    asyncio.run(scenario())


def test_delete_is_greyed_out_for_a_live_run(tmp_path: pathlib.Path) -> None:
    import asyncio
    import os

    from agent6.ui.tui import home as tui_home

    a6 = tmp_path / ".agent6"
    live = _write_run(
        a6, "runs", "r-live", [{"type": "session.start", "mode": "run", "user_task": "x"}]
    )
    (live / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            assert app.screen.check_action("delete_selected", ()) is None

    asyncio.run(scenario())


def test_file_menu_marks_delete_prune_and_clear(tmp_path: pathlib.Path) -> None:
    """Maintenance actions use the theme's error colour; Refresh does not."""
    from rich import console, text
    from textual import widgets

    from agent6.ui.tui import home, theme

    a6 = tmp_path / ".agent6"
    _write_run(a6, "runs", "r1", [{"type": "session.start", "mode": "run", "user_task": "x"}])

    async def scenario() -> None:
        app = home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test(size=(100, 28)) as pilot:
            app.theme = theme.AGENT6_DARK.name
            await pilot.press("f10")
            await pilot.pause()
            menu = app.screen.query_one(widgets.OptionList)
            if directory := os.environ.get("TUI_CAPTURES"):
                app.save_screenshot("danger-menu-100x28.svg", path=directory)
            error = rich_color.Color.parse(app.get_css_variables()["error"])
            terminal = console.Console()
            marked = set()
            for index in range(menu.option_count):
                option = menu.get_option_at_index(index)
                assert isinstance(option.prompt, text.Text)
                if option.prompt.get_style_at_offset(terminal, 0).color == error:
                    marked.add(option.id)
            assert marked == {"delete_selected", "prune", "prune_squashed", "clear_asks"}

    asyncio.run(scenario())


def test_prune_confirmation_marks_prune_not_cancel(tmp_path: pathlib.Path) -> None:
    """The consequential button uses the error colour, while Cancel keeps focus."""
    from textual import color, widgets

    from agent6.ui.tui import home, modals

    async def scenario() -> None:
        app = home.Agent6HomeApp(tmp_path / ".agent6", tmp_path)
        async with app.run_test() as pilot:
            await pilot.press("f10")
            menu = app.screen.query_one(widgets.OptionList)
            menu.highlighted = menu.get_option_index("prune")
            await pilot.pause()
            assert menu.highlighted is not None
            label = next(seg for seg in menu.render_line(menu.highlighted) if "Prune" in seg.text)
            assert label.style and label.style.underline
            assert label.style.bgcolor == rich_color.Color.parse(app.get_css_variables()["surface"])
            await pilot.press("enter")
            assert isinstance(app.screen, modals.ConfirmModal)
            error = color.Color.parse(app.get_css_variables()["error"])
            yes = app.screen.query_one("#yes", widgets.Button)
            cancel = app.screen.query_one("#no", widgets.Button)
            assert yes.styles.color == error
            assert cancel.styles.color != error
            assert app.screen.focused is cancel
            await pilot.press("left")
            assert app.screen.focused is yes
            assert yes.styles.color == error
            assert yes.styles.text_style.underline

    asyncio.run(scenario())


def test_delete_is_on_the_hubs_file_menu_like_its_sibling_verbs() -> None:
    """The File menu offers Delete, so the one destructive verb is not footer-only."""
    from agent6.ui.tui import home as tui_home

    file_menu = tui_home.HomeScreen.MENUS[0]
    assert file_menu.title == "File"
    assert "delete_selected" in {item.action for item in file_menu.items}


def test_prune_and_clear_asks_are_hub_actions_that_shell_the_cli(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The TUI hub prunes and clears saved asks from the File menu, as the web hub does.

    Each confirms, then shells the same fixed argv the CLI takes.
    """
    import asyncio

    from agent6.ui.tui import home, modals
    from agent6.ui.tui import home as tui_home

    a6 = tmp_path / ".agent6"
    _write_run(a6, "runs", "r1", [{"type": "session.start", "mode": "run", "user_task": "x"}])
    calls: list[tuple[str, bool]] = []

    def _fake_prune(
        cwd: pathlib.Path, *, delete_squashed: bool, config_paths: object = ()
    ) -> tuple[bool, str]:
        calls.append(("prune", delete_squashed))
        return True, "pruned"

    def _fake_clear(cwd: pathlib.Path, config_paths: object = ()) -> tuple[bool, str]:
        calls.append(("asks", False))
        return True, "cleared"

    monkeypatch.setattr(home, "_run_prune_cli", _fake_prune)
    monkeypatch.setattr(home, "_run_clear_asks_cli", _fake_clear)
    actions = {item.action for item in tui_home.HomeScreen.MENUS[0].items}
    assert {"prune", "prune_squashed", "clear_asks"} <= actions

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            for action in ("prune", "prune_squashed", "clear_asks"):
                screen = app.screen
                assert isinstance(screen, tui_home.HomeScreen)
                getattr(screen, f"action_{action}")()
                await pilot.pause()
                assert isinstance(app.screen, modals.ConfirmModal)
                await pilot.press("left", "enter")
                await pilot.pause()
            assert calls == [("prune", False), ("prune", True), ("asks", False)]

    asyncio.run(scenario())


def test_the_hub_folds_a_groups_children_and_space_expands_them(tmp_path: pathlib.Path) -> None:
    """A group is one row with its child count; Space lists its children, Space again folds."""
    import asyncio

    from textual import widgets

    from agent6.ui.tui import home as tui_home

    a6 = tmp_path / ".agent6"
    start: dict[str, object] = {"type": "session.start", "mode": "run", "user_task": "t"}
    fan = _write_run(a6, "runs", "fan", [start])
    (fan / "manifest.json").write_text(json.dumps({"mode": "run"}), encoding="utf-8")
    for child in (1, 2):
        d = _write_run(a6, "runs", f"fan-l{child}", [start])
        (d / "manifest.json").write_text(
            json.dumps(
                {"mode": "run", "parallel": {"group": "fan", "number": child, "parent": "fan"}}
            ),
            encoding="utf-8",
        )

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, tui_home.HomeScreen)
            table = screen.query_one("#sessions", widgets.DataTable)
            runs = screen._runs
            assert table.row_count == 1 and [rd.name for rd in runs] == ["fan"]
            ids = [str(c.label) for c in table.columns.values()].index("id")
            assert "(2 children)" in str(table.get_row_at(0)[ids])
            screen.action_toggle_children()
            await pilot.pause()
            runs = screen._runs
            assert [rd.name for rd in runs] == ["fan", "fan-l1", "fan-l2"]
            assert "(2 children)" not in str(table.get_row_at(0)[ids])
            assert "└ fan-l1" in str(table.get_row_at(1)[ids])
            screen.action_toggle_children()
            await pilot.pause()
            assert table.row_count == 1

    asyncio.run(scenario())


def test_the_new_work_pickers_leave_room_for_the_model_and_cap(tmp_path: pathlib.Path) -> None:
    """Long picks must not push the last control off either row."""
    import asyncio

    from textual import widgets

    from agent6.ui.tui import home as tui_home
    from agent6.ui.tui import new_work

    config = tmp_path / "flag.toml"
    config.write_text(
        '[providers.local]\nbackend="openai"\nbase_url="http://localhost"\n[models.default]\n'
        'model="local/tool"\n[presets.a-preset-with-a-long-name]\n'
    )

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(tmp_path / ".agent6", tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app.push_screen(
                new_work.NewWorkScreen(
                    tmp_path,
                    (config,),
                    presets=["a-preset-with-a-long-name"],
                    plans=[("saved-plan · Write a test covering every case in the guide", "plan")],
                    seed_from="plan",
                )
            )
            await pilot.pause()
            app.screen.query_one(
                "#draft-preset", widgets.Select
            ).value = "a-preset-with-a-long-name"
            await pilot.pause()
            app.screen.query_one("#draft-model", widgets.Select).value = "local/tool"
            await pilot.pause()
            lines = [line.text for line in app.screen._compositor.render_strips()]
            assert any("model" in line and "local/tool" in line for line in lines)
            assert any("from plan" in line and "max USD  10 " in line for line in lines)

    asyncio.run(scenario())


def test_new_task_view_model_box_follows_the_mode_and_preset(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The preset and model pickers open on the config default, named for what it is.

    The model's is re-resolved on a mode or preset change and resets the pick; the default adds
    no flag, and a pick rides to the spawn as `--model`.
    """
    import asyncio

    from textual import widgets

    from agent6.ui.tui import composer
    from agent6.ui.tui import home as tui_home
    from agent6.ui.tui import new_work as tui_new_work

    a6 = tmp_path / ".agent6"
    _write_run(a6, "runs", "r1", [{"type": "session.start", "mode": "run", "user_task": "x"}])
    resolved = {("run", ""): "o/a", ("plan", ""): "o/b", ("plan", "review"): "o/c"}

    def _rows(
        _cwd: pathlib.Path,
        _cp: object,
        *,
        mode: str = "run",
        preset: str = "",
        picked: str = "",
        session_dir: pathlib.Path | None = None,
    ) -> list[choices.Row]:
        del picked, session_dir
        first = choices.default_label(resolved.get((mode, preset), ""))
        return [choices.Row("", first), choices.Row("o/a", "o/a"), choices.Row("o/b", "o/b")]

    def _preset(cwd: pathlib.Path, config_paths: object) -> str:
        return "no_review"

    monkeypatch.setattr(choices, "model_rows", _rows)
    monkeypatch.setattr(choices, "default_preset", _preset)
    started: list[tuple[str, str, str, str]] = []

    def _spawn(
        cwd: pathlib.Path,
        mode: str,
        task: str,
        *,
        preset: str = "",
        model: str = "",
        effort: str = "",
        options: object = None,
        config_paths: object = (),
    ):
        started.append((mode, task, preset, model))
        return tmp_path / "located", ""

    monkeypatch.setattr(spawn, "spawn_new_work", _spawn)

    def label(picker: widgets.Select[str]) -> str:
        return str(picker.query_one(SelectCurrent).label)

    async def scenario(pick: str) -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            app.push_screen(tui_new_work.NewWorkScreen(tmp_path, presets=["review"]))
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, tui_new_work.NewWorkScreen)
            preset = screen.query_one("#draft-preset", widgets.Select)
            picker = screen.query_one("#draft-model", widgets.Select)
            assert (preset.value, label(preset)) == ("", "no_review (config default)")
            assert (picker.value, label(picker)) == ("", "o/a (config default)")
            picker.value = "o/b"
            screen.query_one("#draft-mode", widgets.Select).value = "plan"
            await pilot.pause()
            assert (picker.value, label(picker)) == ("", "o/b (config default)")
            preset.value = "review"
            await pilot.pause()
            assert (picker.value, label(picker)) == ("", "o/c (config default)")
            picker.value = pick
            bar = screen.query_one("#draft-input", composer.SteerInput)
            bar.focus()
            await pilot.pause()
            await pilot.press("t", "enter")
            deadline = time.monotonic() + 10
            while (
                app.screen is screen or not app.screen.is_mounted
            ) and time.monotonic() < deadline:
                await pilot.pause(0.05)

    asyncio.run(scenario("o/a"))
    asyncio.run(scenario(""))
    assert started == [("plan", "t", "review", "o/a"), ("plan", "t", "review", "")]


def test_new_task_view_model_box_says_none_when_no_route_resolves(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No route names the model default `none` and spawns without `--model`.

    Never a crash on an empty list, never the first route passed off as the choice.
    """
    import asyncio

    from textual import widgets

    from agent6.ui.tui import composer
    from agent6.ui.tui import home as tui_home
    from agent6.ui.tui import new_work as tui_new_work

    a6 = tmp_path / ".agent6"
    _write_run(a6, "runs", "r1", [{"type": "session.start", "mode": "run", "user_task": "x"}])
    resolved = {("run", ""): "o/a"}
    real_rows = choices.model_rows

    def _rows(
        _cwd: pathlib.Path,
        _cp: object,
        *,
        mode: str = "run",
        preset: str = "",
        picked: str = "",
        session_dir: pathlib.Path | None = None,
    ) -> list[choices.Row]:
        del picked, session_dir
        first = choices.default_label(resolved.get((mode, preset), ""))
        return [choices.Row("", first), choices.Row("o/a", "o/a"), choices.Row("o/b", "o/b")]

    monkeypatch.setattr(choices, "model_rows", _rows)
    started: list[tuple[str, str, str, str]] = []

    def _spawn(
        cwd: pathlib.Path,
        mode: str,
        task: str,
        *,
        preset: str = "",
        model: str = "",
        effort: str = "",
        options: object = None,
        config_paths: object = (),
    ):
        started.append((mode, task, preset, model))
        return tmp_path / "located", ""

    monkeypatch.setattr(spawn, "spawn_new_work", _spawn)

    def label(picker: widgets.Select[str]) -> str:
        return str(picker.query_one(SelectCurrent).label)

    async def empty_list() -> None:
        # No routes and no default (a config naming no provider) opens too.
        monkeypatch.setattr(choices, "model_rows", real_rows)
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            app.push_screen(tui_new_work.NewWorkScreen(tmp_path, presets=[]))
            await pilot.pause()
            assert isinstance(app.screen, tui_new_work.NewWorkScreen)
            picker = app.screen.query_one("#draft-model", widgets.Select)
            assert (picker.value, label(picker)) == ("", "none (config default)")

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            app.push_screen(tui_new_work.NewWorkScreen(tmp_path, presets=["bad"]))
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, tui_new_work.NewWorkScreen)
            picker = screen.query_one("#draft-model", widgets.Select)
            assert label(picker) == "o/a (config default)"
            screen.query_one("#draft-preset", widgets.Select).value = "bad"
            await pilot.pause()
            await pilot.pause()
            assert (picker.value, label(picker)) == ("", "none (config default)")
            bar = screen.query_one("#draft-input", composer.SteerInput)
            bar.focus()
            await pilot.pause()
            await pilot.press("t", "enter")
            deadline = time.monotonic() + 10
            while (
                app.screen is screen or not app.screen.is_mounted
            ) and time.monotonic() < deadline:
                await pilot.pause(0.05)
            assert started == [("run", "t", "bad", "")]

    asyncio.run(scenario())
    asyncio.run(empty_list())


def test_new_task_view_tab_reaches_the_mode_picker_first(tmp_path: pathlib.Path) -> None:
    """Tab from the composer walks the mode, preset and model pickers, never the pane."""
    import asyncio

    from agent6.ui.tui import home as tui_home
    from agent6.ui.tui import new_work as tui_new_work

    a6 = tmp_path / ".agent6"
    _write_run(a6, "runs", "r1", [{"type": "session.start", "mode": "run", "user_task": "x"}])

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            app.push_screen(tui_new_work.NewWorkScreen(tmp_path, presets=["review"]))
            await pilot.pause()
            first = app.focused
            assert first is not None and first.id == "draft-input"
            stops: list[str | None] = []
            for _ in range(7):
                await pilot.press("tab")
                await pilot.pause()
                focused = app.focused
                assert focused is not None
                stops.append(focused.id)
            assert stops == [
                "draft-mode",
                "draft-checkout",
                "draft-preset",
                "draft-model",
                "draft-effort",
                "draft-seed",
                "draft-max-usd",
            ]

    asyncio.run(scenario())


def test_the_task_column_fits_the_terminal_instead_of_scrolling(tmp_path: pathlib.Path) -> None:
    """The task column takes what the width leaves, as `sessions list` sizes it.

    A fixed 60-character snippet overflowed the table at 100 columns.
    """
    from textual import widgets

    from agent6.ui.tui import home as tui_home

    a6 = tmp_path / ".agent6"
    _write_run(
        a6, "runs", "long-task-run-AAAAAA", [{"type": "session.start", "user_task": "x" * 200}]
    )

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            table = app.screen.query_one("#sessions", widgets.DataTable)
            await waits.wait_for(pilot, lambda: table.row_count == 1, "the row")
            await pilot.pause()
            assert table.virtual_size.width <= table.scrollable_content_region.width
            task = [str(c.label) for c in table.columns.values()].index("task")
            narrow = str(table.get_row_at(0)[task])
            assert narrow.endswith("…") and len(narrow) < 60
            await pilot.resize_terminal(160, 30)
            await waits.wait_for(
                pilot, lambda: len(str(table.get_row_at(0)[-1])) > len(narrow), "wider"
            )
            assert table.virtual_size.width <= table.scrollable_content_region.width

    asyncio.run(scenario())


def test_the_hub_gives_the_task_room_on_a_narrow_terminal(tmp_path: pathlib.Path) -> None:
    """At 80 columns the task column got 7 characters and a horizontal scrollbar.

    A narrow hub shortens `updated` to a time or date and drops a status's reason; below 80 columns,
    cost hides.
    """
    from textual import widgets

    from agent6.ui.tui import home as tui_home

    a6 = tmp_path / ".agent6"
    events: list[dict[str, object]] = [
        {"type": "session.start", "user_task": "implement the parser " * 10},
        {"type": "session.stop", "verification": "unverified", "reason": "max_turns"},
    ]
    _write_run(a6, "runs", "friendly-crane-1X3ER0", events)

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            table = app.screen.query_one("#sessions", widgets.DataTable)
            await waits.wait_for(pilot, lambda: table.row_count == 1, "the row")
            await pilot.pause()
            assert [str(c.label) for c in table.columns.values()] == [
                "updated",
                "status",
                "usage",
                "id",
                "task",
            ]
            assert table.virtual_size.width <= table.scrollable_content_region.width
            row = [str(cell) for cell in table.get_row_at(0)]
            assert row[1] == "stopped" and len(row[0]) == 5 and len(row[4]) >= 24
            # Before the first poll, the id and task must paint wider than their headers.
            drawn = "\n".join(line.text for line in app.screen._compositor.render_strips())
            assert "friendly-crane-1X3ER0" in drawn and "implement the parser" in drawn
            await pilot.resize_terminal(79, 24)
            await waits.wait_for(pilot, lambda: len(table.columns) == 4, "cost hidden")
            assert table.virtual_size.width <= table.scrollable_content_region.width

    asyncio.run(scenario())


def test_a_narrow_hub_leaves_the_reason_and_the_findings_out_of_the_status() -> None:
    """A narrow table keeps the status word and the unmerged mark, which fit beside the task."""
    from agent6.ui.tui import home as tui_home
    from agent6.viewmodel import listing, merges, review
    from agent6.viewmodel.session import status as session_status

    summary = listing.SessionSummary(
        session_id="r1",
        mode="run",
        task_label=session_status.TaskLabel("fix the clock"),
        status="failed",
        detail="no reply",
        cost_usd=0.0,
        usd_partial=False,
        last_activity=0.0,
        merge=merges.MergeState(unmerged=True),
        open_findings=review.SeverityCounts(block=1),
    )
    whole = tui_home._status_cells(summary)[0]
    assert whole.plain == "failed · no reply · unmerged · open findings: 1 block"
    assert tui_home._status_cells(summary, narrow=True)[0].plain == "failed · unmerged"


def test_the_hub_cuts_no_status_inside_a_word(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At 80 columns `finished · unmerged` read `finished · un…`, as `unverified` would have.

    The task gives its room first, down to 12 cells. Then a status goes without whole parts.
    """
    from textual import widgets

    from agent6.ui.tui import home
    from agent6.viewmodel import merges, review
    from agent6.viewmodel.session import status as session_status

    unmerged = merges.MergeState(unmerged=True)
    statuses: dict[str, tuple[str, str, str, merges.MergeState, int]] = {
        "honest-fjord-3145DN": ("run", "finished", "gate red", unmerged, 0),
        "plucky-spruce-NDVQEF": ("run", "finished", "unverified", unmerged, 2),
        "sound-elder-3P2B1M": (
            "run",
            "finished",
            "unverified · 1 question pending",
            merges.MergeState(),
            0,
        ),
        "steered-otter-AAAAAA": (
            "plan",
            "running",
            "steer queued: " + "mind the rounding " * 9,
            merges.MergeState(),
            0,
        ),
        "tidy-heron-4QK2ZT": ("reviewer", "finished", "", merges.MergeState(), 0),
    }
    listed = [
        listing.ListingRow(
            listing.SessionSummary(
                session_id=sid,
                mode=mode,
                task_label=session_status.TaskLabel("Fix median, then run the tests."),
                status=word,
                detail=detail,
                cost_usd=0.0065,
                usd_partial=False,
                last_activity=1_798_000_000.0 - i,
                merge=merge,
                open_findings=review.SeverityCounts(block=blocks),
            )
        )
        for i, (sid, (mode, word, detail, merge, blocks)) in enumerate(statuses.items())
    ]
    for sid in statuses:
        _write_run(tmp_path, "runs", sid, [{"type": "session.start", "user_task": "t"}])

    def rows(_screen: object, _dirs: object) -> tuple[list[listing.ListingRow], set[str]]:
        return listed, set()

    monkeypatch.setattr(home.HomeScreen, "_read_rows", rows)
    seen: dict[int, list[str]] = {}

    async def scenario() -> None:
        app = home.Agent6HomeApp(tmp_path, tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            screen = await waits.mounted(pilot, home.HomeScreen)
            table = screen.query_one("#sessions", widgets.DataTable)

            def drawn() -> list[str]:
                """Return the status column as the terminal shows it, the heading first."""
                lines = [row.text for row in app.screen._compositor.render_strips()]
                head = next(i for i, line in enumerate(lines) if " updated " in line)
                left = lines[head].index("status")
                right = min(lines[head].index(name, left) for name in ("usage", " id "))
                return [line[left:right].strip() for line in lines[head : head + 6]]

            for columns in range(80, 201, 10):
                await pilot.resize_terminal(columns, 24)
                await waits.wait_for(
                    pilot, lambda c=columns: table.size.width == c - 2, f"{columns} columns"
                )
                screen.action_refresh()
                await pilot.pause()
                assert table.virtual_size.width <= table.scrollable_content_region.width
                task = next(c for c in table.columns.values() if str(c.label) == "task")
                assert task.width >= 12
                seen[columns] = drawn()[1:]

    asyncio.run(scenario())
    whole = [row.summary.status_cell().split(" · ") for row in listed]
    for columns, shown in seen.items():
        for status, parts in zip(shown, whole, strict=True):
            whole_parts = {*parts, *(part.partition(": ")[0] for part in parts)}
            assert set(status.split(" · ")) <= whole_parts, (columns, status)
    assert seen[80] == ["finished · unmerged"] * 2 + [
        "finished",
        "plan · running",
        "reviewer · finished",
    ]
    assert seen[100][:3] == [
        "finished · gate red · unmerged",
        "finished · unverified · unmerged",
        "finished · unverified",
    ]
    assert seen[200][1] == "finished · unverified · unmerged · open findings: 2 block"


@pytest.mark.parametrize("columns", [80, 120, 140])
def test_no_long_cell_hides_the_task_of_a_hub_row(tmp_path: pathlib.Path, columns: int) -> None:
    """A queued steer or a missing worktree pushed the task off the screen.

    The sessions then looked alike: each row showed its status, usage and id alone.
    """
    from agent6.ui.tui import home

    a6 = tmp_path / ".agent6"
    tasks = {
        "steered-otter-AAAAAA": "Round the totals of every cart",
        "orphan-badger-BBBBBB": "Write one line for each flag",
    }
    for sid, task in tasks.items():
        _write_run(a6, "runs", sid, [{"type": "session.start", "mode": "run", "user_task": task}])
    runs = a6 / "sessions" / "runs"
    (runs / "orphan-badger-BBBBBB" / "manifest.json").write_text(
        json.dumps({"mode": "run", "worktree": str(tmp_path / ("deep" * 20) / "gone")}),
        encoding="utf-8",
    )
    steered = runs / "steered-otter-AAAAAA"
    process.write_worker_pid(steered, os.getpid())
    assert ipc_steer.submit_steer(steered, "Then check the tax.\n" + "Mind the rounding. " * 9)

    async def scenario() -> None:
        app = home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test(size=(columns, 24)) as pilot:
            await waits.mounted(pilot, home.HomeScreen)
            await pilot.pause()
            drawn = [line.text for line in app.screen._compositor.render_strips()]
            for sid, task in tasks.items():
                (row,) = [line for line in drawn if sid in line]
                assert task[:16] in row, row
                assert ("running" if sid.startswith("steered") else "dead") in row
            (orphan,) = [line for line in drawn if "orphan-badger" in line]
            assert "(worktree not found)" in orphan or columns == 80
            assert "deep" not in orphan

    asyncio.run(scenario())


@pytest.mark.parametrize("key,title", [(None, "sessions"), ("M", "machines"), ("c", "settings")])
def test_full_screen_table_names_its_contents_on_the_border(
    tmp_path: pathlib.Path, key: str | None, title: str
) -> None:
    """The table title sits on the top edge, not on another row of the screen."""
    from agent6.ui.tui import home as tui_home

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(tmp_path / ".agent6", tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            if key:
                await pilot.press(key)
            await pilot.pause()
            assert any(
                line.text.startswith(f"╭─ {title} ─")
                for line in app.screen._compositor.render_strips()
            )

    asyncio.run(scenario())


def test_a_resize_does_not_stamp_the_hub_title_over_config(tmp_path: pathlib.Path) -> None:
    import asyncio

    from agent6.ui.tui import home as tui_home

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(tmp_path / ".agent6", tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await pilot.press("c")
            await pilot.pause()
            await pilot.resize_terminal(120, 40)
            await pilot.pause()
            assert "config ·" in app.screen._compositor.render_strips()[0].text

    asyncio.run(scenario())


def test_the_hubs_columns_narrow_with_the_terminal(tmp_path: pathlib.Path) -> None:
    """A refill kept each column as wide as its widest past cell, so a narrower hub scrolled."""
    from textual import widgets

    from agent6.ui.tui import home as tui_home

    a6 = tmp_path / ".agent6"
    events: list[dict[str, object]] = [
        {"type": "session.start", "user_task": "implement the parser " * 10},
        {"type": "session.stop", "verification": "unverified", "reason": "max_turns"},
    ]
    _write_run(a6, "runs", "friendly-crane-1X3ER0", events)

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test(size=(120, 24)) as pilot:
            table = app.screen.query_one("#sessions", widgets.DataTable)
            # The long task takes more room than the narrower terminal will hold.
            await waits.wait_for(pilot, lambda: table.virtual_size.width > 108, "the wide task")
            await pilot.resize_terminal(110, 24)
            await waits.wait_for(
                pilot,
                lambda: (
                    table.scrollable_content_region.width == 108 and table.virtual_size.width <= 108
                ),
                "the columns to fit 110 columns",
            )

    asyncio.run(scenario())


def test_home_continuation_has_two_visible_lines(tmp_path: pathlib.Path) -> None:
    """The home table allocates a second row line for the latest resume steer."""
    from textual import widgets

    from agent6.ui.tui import home as tui_home

    a6 = tmp_path / ".agent6"
    _write_run(
        a6,
        "runs",
        "continued",
        [
            {"type": "session.start", "mode": "run", "user_task": "original task"},
            {"type": "session.stop", "verification": "passed"},
            {"type": "session.resume", "steer": "write docs"},
        ],
    )

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            table = app.screen.query_one("#sessions", widgets.DataTable)
            assert str(table.get_row_at(0)[-1]) == "original task\ncontinued: write docs"
            assert table.ordered_rows[0].height == 2

    asyncio.run(scenario())


def test_delete_keeps_its_mark_in_footer_and_palette(tmp_path: pathlib.Path) -> None:
    """Delete carries its menu colour into key hints and matching commands."""
    from rich import segment
    from textual import widgets
    from textual.widgets._footer import FooterKey

    from agent6.ui.tui import home

    a6 = tmp_path / ".agent6"
    _write_run(a6, "runs", "r1", [{"type": "session.start", "mode": "run", "user_task": "x"}])

    async def scenario() -> None:
        app = home.Agent6HomeApp(a6, tmp_path)
        async with app.run_test(size=(100, 28)) as pilot:
            await pilot.pause()
            error = rich_color.Color.parse(app.get_css_variables()["error"])
            hub = app.screen

            def painted() -> list[segment.Segment]:
                keys = [k for k in hub.query(FooterKey) if k.action == "delete_selected"]
                return [seg for k in keys for seg in k.render_line(0) if "Delete" in seg.text]

            await waits.wait_for(pilot, lambda: bool(painted()), "Delete in the footer")
            desc = painted()[0]
            await pilot.press("ctrl+p", "d", "e", "l")
            hits = app.screen.query_one(widgets.OptionList)
            await waits.wait_for(pilot, lambda: hits.option_count == 1, "Delete result")
            await pilot.pause()
            label = next(seg for seg in hits.render_line(0) if "selected" in seg.text)
            assert label.style and label.style.color == error and label.style.underline
            assert desc.style and desc.style.color == error

    asyncio.run(scenario())
