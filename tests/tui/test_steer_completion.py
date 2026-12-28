# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Composer completion is honest to what the composer parses: commands and `@path` files."""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import subprocess
import warnings

import pytest
from textual import widgets

from agent6 import directive, paths
from agent6.models import choices
from agent6.ui.tui import app as tui_app
from agent6.ui.tui import composer, home, menubar, new_work
from tests.tui import waits
from tests.web import session_logs


def test_each_composer_offers_its_registered_rows() -> None:
    for mode in ("start", "plan/ask", "steer", "resume"):
        rows = dict(composer.steer_completion_rows("/", mode=mode))
        for c in directive.commands_for(mode):
            assert rows.pop(c.name) == (
                "interrupt the model call, or move the running command to the background:"
                " /now <text>, then Enter"
                if c.name == "/now"
                else c.help
            )
        assert not rows
    assert not composer.steer_completion_rows("/", mode="draft")


def test_rows_match_the_typed_prefix() -> None:
    assert [c for c, _ in composer.steer_completion_rows("/p", mode="steer")] == [
        "/pin",
        "/parallel",
    ]
    assert composer.steer_completion_rows("fix it", mode="steer") == []
    assert (
        composer.steer_completion_rows("/pin keep this", mode="steer") == []
    )  # args typed: hints gone


def test_compact_and_btw_are_live_only() -> None:
    assert [c for c, _ in composer.steer_completion_rows("/", mode="resume")] == [
        "/pin",
        "/parallel",
        "/restate",
        "/review",
        "/undo",
        "/task",
        "/model",
        "/effort",
        "/preset",
        "/shells",
        "/help",
    ]
    assert composer.complete_steer("/c", mode="resume") is None  # Tab keeps its focus-move meaning
    assert composer.complete_steer("/c", mode="steer") == "/c"
    assert composer.complete_steer("/cl", mode="steer") == "/clear "
    assert composer.complete_steer("/co", mode="steer") == "/compact "


def test_a_start_offers_parallel_review_the_picks_and_help() -> None:
    assert [c for c, _ in composer.steer_completion_rows("/", mode="start")] == [
        "/parallel",
        "/review",
        "/model",
        "/effort",
        "/preset",
        "/help",
    ]
    assert composer.complete_steer("/pa", mode="start") == "/parallel "
    assert composer.complete_steer("/pr", mode="start") == "/preset "
    assert composer.complete_steer("/rev", mode="start") == "/review "


def test_tab_completes_unique_and_stalls_ambiguous() -> None:
    assert composer.complete_steer("/pa", mode="steer") == "/parallel "
    assert composer.complete_steer("/pin", mode="steer") == "/pin "
    # Ambiguous with no common-prefix progress: consumed but unchanged, so Tab never yanks focus.
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)  # os.path.commonprefix warns on 3.15
        assert composer.complete_steer("/p", mode="steer") == "/p"
    assert composer.complete_steer("q", mode="steer") is None


def test_typing_slash_shows_hints_and_tab_completes(tmp_path: pathlib.Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text("{}")
    (run / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )
    (run / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")  # live

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("slash")
            await pilot.pause()
            completions = app.screen.query_one("#conv-completions", composer.SteerCompletions)
            assert completions.display is True
            shown = str(completions.render())
            assert "/parallel" in shown and "/compact" in shown
            await pilot.press("p", "i", "tab")
            await pilot.pause()
            assert app.screen.query_one("#conv-input", composer.SteerInput).text == "/pin "
            assert not completions.display  # a space follows the word: hints gone
            bar = app.screen.query_one("#conv-input", composer.SteerInput)
            bar.load_text("/help")
            await pilot.press("enter")
            await pilot.pause()
            assert isinstance(app.screen, menubar.HelpScreen)
            shown = "\n".join(str(w.render()) for w in app.screen.query(widgets.Static))
            for cmd, description in composer.steer_completion_rows("/", mode="steer"):
                assert cmd in shown and description in shown
            assert "F10" in shown and "/exit" not in shown
            await pilot.press("escape")
            assert not bar.text and bar.has_focus

    asyncio.run(scenario())


def test_unsent_parallel_shows_each_task_in_the_conversation(tmp_path: pathlib.Path) -> None:
    """A spec repeats one task. A second directive starts another task."""
    config = paths.global_config_dir() / "config.toml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text('[providers.p]\nbackend = "openai"\nbase_url = "http://127.0.0.1:1/v1"\n')
    run = tmp_path / "run"
    run.mkdir()
    (run / "logs.jsonl").write_text('{"type":"session.start","mode":"run","user_task":"t"}\n')
    (run / "worker.pid").write_text(f"{os.getpid()}\nturn")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(100, 35)) as pilot:
            await pilot.pause()
            bar = app.screen.query_one("#conv-input", composer.SteerInput)
            bar.load_text("/parallel 2 -- fix parser /parallel p/m -- test CLI")
            await pilot.pause()
            hint = app.screen.query_one("#conv-completions", composer.SteerCompletions)
            rendered = "\n".join(hint.render_line(y).text for y in range(hint.size.height))
            assert "3 children for 2 tasks" in rendered, rendered
            assert "2 attempts (2): fix parser" in rendered
            assert "1 attempt (p/m): test CLI" in rendered
            bar.load_text("plain instruction")
            await pilot.pause()
            assert not hint.display

    asyncio.run(scenario())


def test_an_at_reference_lists_files_and_tab_accepts_one(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tab extends an ambiguous fragment and replaces a unique one with the plain path."""
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    for name in ("notes.md", "src/main.py", "src/model.py"):
        (repo / name).parent.mkdir(exist_ok=True)
        (repo / name).write_text("", encoding="utf-8")
    monkeypatch.chdir(repo)
    run = tmp_path / "run"
    run.mkdir()
    (run / "logs.jsonl").write_text('{"type":"session.start","mode":"run","user_task":"t"}\n')
    (run / "worker.pid").write_text(f"{os.getpid()}\nturn")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(100, 35)) as pilot:
            await pilot.pause()
            bar = app.screen.query_one("#conv-input", composer.SteerInput)
            hint = app.screen.query_one("#conv-completions", composer.SteerCompletions)
            bar.insert("read @src")
            await pilot.pause()
            assert hint.display
            assert "files: src/main.py  src/model.py" in str(hint.render())
            await pilot.press("tab")  # two matches: Tab keeps what they share
            assert bar.text == "read @src/m"
            await pilot.press("a", "tab")
            await pilot.pause()
            assert bar.text == "read src/main.py "
            assert not hint.display
            bar.insert("and mail a@no")  # an address is no reference
            await pilot.pause()
            assert not hint.display

    asyncio.run(scenario())


def test_metric_completion_fits_on_one_line() -> None:
    ((_, help_text),) = composer.steer_completion_rows("/met", mode="steer")
    assert help_text == "show, set, or turn off the run metric"


def test_tab_completes_the_model_under_the_caret(tmp_path: pathlib.Path) -> None:
    """A comma or effort keeps completing, a count or the task does not.

    `small` sits inside `o/mistral-small` and `o` inside `worker`, so Tab on `sm` or `o` held
    the line: no prefix is common to a match by prefix and one by substring.
    """
    run = session_logs.write_run(tmp_path, "sample", [], live=True)
    config = tmp_path / "config.toml"
    config.write_text(
        '[providers.o]\nbackend="openai"\nbase_url="http://localhost"\n'
        '[models.worker]\nmodel="o/alpha"\n[models.helper]\nmodel="o/beta"\n'
        '[models.small]\nmodel="o/mistral-small"\n'
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run, config_paths=(config,))
        async with app.run_test() as pilot:
            bar = app.screen.query_one("#conv-input", composer.SteerInput)
            for typed, completed in (("sm", "small"), ("o/alpha,low:sm", "o/alpha,low:small")):
                bar.load_text(f"/parallel {typed}")
                bar.move_cursor(bar.document.end)
                await pilot.press("tab")
                assert bar.text == f"/parallel {completed}"
            bar.load_text("")
            bar.insert("/parallel o")
            await pilot.press("tab")
            assert bar.text == "/parallel o/"
            hint = str(
                app.screen.query_one("#conv-completions", composer.SteerCompletions).render()
            )
            assert "o/alpha" in hint and "o/beta" in hint
            bar.insert("alpha, low:o/bTAIL -- task")
            bar.move_cursor((0, bar.text.index("TAIL")))
            await pilot.press("tab")
            assert bar.text == "/parallel o/alpha, low:o/beta -- task"
            bar.load_text("/parallel zz")
            bar.move_cursor(bar.document.end)
            assert str(bar.argument_hint()) == "no matching role or model id"
            bar.load_text("/parallel fix the parser")
            bar.move_cursor((0, len("/parallel ")))
            await pilot.press("tab")
            assert bar.text == "/parallel fix the parser"
            for text in ("/parallel 2 ", "/parallel o/alpha -- o/b", "/parallel fix the bug"):
                bar.load_text(text)
                bar.move_cursor(bar.document.end)
                assert bar.argument_completions() is None

    asyncio.run(scenario())


def _team_config(tmp_path: pathlib.Path) -> pathlib.Path:
    """Write a config whose preset `team` holds the role `tester`; no other name holds `te`."""
    config = tmp_path / "config.toml"
    config.write_text(
        '[providers.o]\nbackend="openai"\nbase_url="http://localhost"\n'
        '[models.default]\nmodel="o/alpha"\n[presets.team.models.tester]\neffort="low"\n'
    )
    return config


def test_a_new_session_completes_a_role_of_the_picked_preset(tmp_path: pathlib.Path) -> None:
    """The completion read the config without the pick, and kept its first list."""
    config = _team_config(tmp_path)

    async def scenario() -> None:
        app = home.Agent6HomeApp(tmp_path / ".agent6", tmp_path)
        async with app.run_test(size=(120, 35)) as pilot:
            await pilot.pause()
            app.push_screen(new_work.NewWorkScreen(tmp_path, (config,), presets=["team"]))
            screen = await waits.mounted(pilot, new_work.NewWorkScreen)
            hint = screen.query_one("#draft-completions", composer.SteerCompletions)
            screen.query_one("#draft-input", composer.SteerInput).insert("/parallel te")
            for picked, shown in (("team", "models: tester"), ("", "no matching")):
                screen.query_one("#draft-preset", widgets.Select).value = picked
                await waits.wait_for(
                    pilot, lambda want=shown: want in str(hint.render()), f"{shown} for {picked!r}"
                )

    asyncio.run(scenario())


@pytest.mark.parametrize("view", ["conv", "dash"])
def test_a_resume_completes_a_role_of_the_preset_it_runs_under(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, view: str
) -> None:
    """With no pick the next execution replays the recorded `--preset`; a pick replaces it."""
    monkeypatch.chdir(tmp_path)
    run = session_logs.write_run(tmp_path, "ended", [{"type": "session.stop", "reason": "stopped"}])
    recorded = {"preset": "team", "preset_source": "flag"}
    (run / "manifest.json").write_text(json.dumps({"mode": "run", "harness": recorded}))
    config = _team_config(tmp_path)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run, config_paths=(config,))
        async with app.run_test(size=(120, 40)) as pilot:
            if view == "dash":
                app.action_toggle_dashboard()
            row = app.screen.query_one(f"#{view}-resume", composer.ResumeOptions)
            await waits.wait_for(pilot, lambda: row.display, "the resume row")
            await pilot.pause()
            hint = app.screen.query_one(f"#{view}-completions", composer.SteerCompletions)
            app.screen.query_one(f"#{view}-input", composer.SteerInput).insert("/parallel te")
            for picked, shown in (
                ("", "models: tester"),
                ("none", "no matching"),
                ("", "models: tester"),
            ):
                row.query_one("#resume-preset", widgets.Select).value = picked
                await waits.wait_for(
                    pilot, lambda want=shown: want in str(hint.render()), f"{shown} for {picked!r}"
                )

    asyncio.run(scenario())


@pytest.mark.parametrize(("typed_in", "picked_in"), [("conv", "dash"), ("dash", "conv")])
def test_a_pick_in_one_run_view_reaches_the_hints_of_the_other(
    tmp_path: pathlib.Path, typed_in: str, picked_in: str
) -> None:
    """The views share the pick, and each keeps its own text and hint line."""
    run = session_logs.write_run(tmp_path, "ended", [{"type": "session.stop", "reason": "stopped"}])
    config = _team_config(tmp_path)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run, config_paths=(config,))
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            views = {"conv": app._conv, "dash": app._dash}
            if typed_in == "dash":
                app.action_toggle_dashboard()
                await waits.wait_for(pilot, lambda: app.screen is app._dash, "the dashboard")
            hint = views[typed_in].query_one(f"#{typed_in}-completions", composer.SteerCompletions)
            views[typed_in].query_one(f"#{typed_in}-input", composer.SteerInput).insert(
                "/parallel te"
            )
            await waits.wait_for(pilot, lambda: "no matching" in str(hint.render()), "no role yet")
            app.action_toggle_dashboard()
            await waits.wait_for(pilot, lambda: app.screen is views[picked_in], "the other view")
            app.screen.query_one("#resume-preset", widgets.Select).value = "team"
            await waits.wait_for(pilot, lambda: app.resume_picks.preset == "team", "the pick")
            app.action_toggle_dashboard()
            await waits.wait_for(
                pilot, lambda: "models: tester" in str(hint.render()), "the preset's role"
            )

    asyncio.run(scenario())


def test_a_live_run_completes_the_roles_of_its_own_preset(tmp_path: pathlib.Path) -> None:
    """A child of a live run takes the run's config: a pick left for the next resume is not its."""
    run = session_logs.write_run(tmp_path, "live", [], live=True)
    recorded = {"preset": "team", "preset_source": "flag"}
    (run / "manifest.json").write_text(json.dumps({"mode": "run", "harness": recorded}))
    config = _team_config(tmp_path)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run, config_paths=(config,))
        app.resume_picks = choices.Picks(preset="none")
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app.screen.query_one("#conv-input", composer.SteerInput).insert("/parallel te")
            hint = app.screen.query_one("#conv-completions", composer.SteerCompletions)
            await waits.wait_for(
                pilot, lambda: "models: tester" in str(hint.render()), "the run's own role"
            )

    asyncio.run(scenario())


def test_stop_offers_the_live_roster_and_keeps_a_mistyped_id(tmp_path: pathlib.Path) -> None:
    from agent6.sessions import ipc, ipc_steer
    from tests import stop_env

    run = stop_env.family(tmp_path)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(130, 35)) as pilot:
            bar = app.screen.query_one("#conv-input", composer.SteerInput)
            bar.insert("/stop nonsense")
            await pilot.press("enter")
            assert bar.text == "/stop nonsense" and not ipc_steer.steer_request_pending(run)
            assert stop_env.refusal("nonsense") in [n.message for n in app._notifications]
            assert str(bar.argument_hint()) == "no matching ids"
            bar.clear()
            bar.insert("/stop ")
            await pilot.press("tab")
            hint = app.screen.query_one("#conv-completions", composer.SteerCompletions)
            assert hint.display and "  ".join(stop_env.IDS) in str(hint.render())
            await pilot.press("b", "g", "2", "tab", "enter")
            assert ipc.read_background_stops(run) == {"bg2"}

    asyncio.run(scenario())


@pytest.mark.parametrize(("mode", "article"), [("plan", "a"), ("ask", "an")])
def test_parallel_in_an_ended_plan_or_ask_shows_why_it_starts_nothing(
    tmp_path: pathlib.Path, mode: str, article: str
) -> None:
    """The conversation described the children of a run alone, so the line stood without a word."""
    run = session_logs.write_run(tmp_path, "ended", [{"type": "session.stop", "reason": "stopped"}])
    (run / "manifest.json").write_text(json.dumps({"mode": mode}))

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            hint = app._conv.query_one("#conv-completions", composer.SteerCompletions)
            app._conv.query_one("#conv-input", composer.SteerInput).insert("/parallel 2 -- fix it")
            said = (
                f"{article} {mode} session starts no children;"
                ' agent6 run "/parallel TASK" starts them'
            )
            await waits.wait_for(pilot, lambda: said in str(hint.render()), "the reason")

    asyncio.run(scenario())
