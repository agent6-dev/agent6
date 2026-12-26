# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The roles the operator added, in the pickers of a new session and of a resume.

A pick goes out with one message, and stays in the row until an execution has started with it.
"""

from __future__ import annotations

import asyncio
import json
import pathlib
from typing import Any

import pytest
from textual import widgets
from textual.widgets._select import SelectCurrent

from agent6 import paths
from agent6.models import choices
from agent6.ui import spawn
from agent6.ui.tui import app as tui_app
from agent6.ui.tui import composer, home, new_work
from tests.tui import waits
from tests.unit import test_picker_rows

REFUSED = "the checkout is busy"
RECORDED = "small (chatgpt/gpt-6.1-terra, as recorded)"


@pytest.fixture
def repo(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> pathlib.Path:
    for name in ("CONFIG", "STATE", "CACHE"):
        monkeypatch.setenv(f"XDG_{name}_HOME", str(tmp_path / name.lower()))
    config = test_picker_rows.CONFIG + test_picker_rows.ROLES + test_picker_rows.PRESET
    test_picker_rows.configure(tmp_path, config)
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    return repo


def _ended(repo: pathlib.Path, name: str, route: str, role: str) -> pathlib.Path:
    """Write a session that ran out of turns on a route, as a role."""
    session = paths.state_dir(repo) / "sessions" / "runs" / name
    session.mkdir(parents=True)
    _stamp(session, route, role)
    _journal(session, "session.start", "first")
    return session


def _stamp(session: pathlib.Path, route: str, role: str, effort: str | None = None) -> None:
    models = test_picker_rows.drove(route, role, effort)
    body = {"session_id": session.name, "mode": "run", "user_task": "port it", "models": models}
    (session / "manifest.json").write_text(json.dumps(body), encoding="utf-8")


def _journal(session: pathlib.Path, start: str, execution: str) -> None:
    """Append one whole execution to the journal."""
    rows = (
        {"type": start, "mode": "run", "user_task": "port it", "execution_id": execution},
        {"type": "session.stop", "reason": "max_turns", "execution_id": execution},
    )
    with (session / "logs.jsonl").open("a", encoding="utf-8") as log:
        log.writelines(json.dumps(row) + "\n" for row in rows)


def _picker(row: Any, name: str) -> widgets.Select[str]:
    return row.query_one(f"#resume-{name}", widgets.Select)


def _shown(picker: widgets.Select[str]) -> str:
    return str(picker.query_one(SelectCurrent).label)


def _values(picker: widgets.Select[str]) -> list[object]:
    return [value for _label, value in picker._options]


async def _resume_row(app: tui_app.Agent6TUI, pilot: Any) -> composer.ResumeOptions:
    await waits.wait_for(pilot, lambda: app.screen is app._conv, "the conversation screen")
    row = app._conv.query_one("#conv-resume", composer.ResumeOptions)
    await waits.wait_for(pilot, lambda: row.display and bool(_shown(_picker(row, "model"))), "row")
    return row


async def _send(app: tui_app.Agent6TUI, pilot: Any, text: str) -> None:
    app.submit_instruction(text, app._conv.query_one("#conv-input", composer.SteerInput))
    await app.workers.wait_for_complete()
    await pilot.pause()


def test_a_new_session_starts_as_a_picked_role(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The picker listed models only, so no pick could name a role the operator added."""
    argvs: list[list[str]] = []

    def _locate(argv: list[str], _cwd: pathlib.Path, **_kwargs: object) -> tuple[None, str]:
        argvs.append(argv)
        return None, REFUSED

    monkeypatch.setattr(spawn, "spawn_and_locate", _locate)

    async def scenario() -> None:
        app = home.Agent6HomeApp(paths.state_dir(repo), repo)
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            await pilot.press("n")
            screen = await waits.mounted(pilot, new_work.NewWorkScreen)
            preset = screen.query_one("#draft-preset", widgets.Select)
            model = screen.query_one("#draft-model", widgets.Select)
            assert _shown(model) == "chatgpt/gpt-6.3-astra (config default)"
            assert _values(model)[:3] == ["", "deep", "small"]
            preset.value = "cheap"  # the preset adds a role and moves the default
            await waits.wait_for(pilot, lambda: "tiny" in _values(model), "the preset's roles")
            assert _shown(model) == "chatgpt/gpt-6.1-terra (config default)"
            preset.value = ""
            await waits.wait_for(pilot, lambda: "tiny" not in _values(model), "the config's roles")
            effort = screen.query_one("#draft-effort", widgets.Select)
            assert _shown(effort) == "auto (config default)"
            assert _values(effort)[1:] == ["auto", "off", "low", "medium", "high", "xhigh", "max"]
            model.value = "small"
            await waits.wait_for(
                pilot, lambda: _shown(effort) == "low (config default)", "the role's effort"
            )
            assert _shown(model) == "small (chatgpt/gpt-6.1-terra)"
            effort.value = "high"
            model.value = "deep"  # the pick stays while the first row follows the model
            await waits.wait_for(
                pilot,
                lambda: str(effort._options[0][0]) == "high (config default)",
                "the other role's effort",
            )
            model.value = "small"
            await pilot.pause()
            assert effort.value == "high"
            screen.query_one("#draft-input", composer.SteerInput).load_text("port it")
            for _ in range(2):  # a refused start leaves the task and the pick to send again
                screen.query_one("#draft-input", composer.SteerInput).focus()
                sent = len(argvs) + 1
                await pilot.press("enter")
                await waits.wait_for(pilot, lambda n=sent: len(argvs) >= n, "the start")
                await app.workers.wait_for_complete()
                await pilot.pause()
                assert (model.value, effort.value) == ("small", "high")

    asyncio.run(scenario())
    assert len(argvs) == 2
    flags = ["--model=small", "--effort=high"]
    assert all(argv[1:] == ["run", *flags, "--", "port it"] for argv in argvs)


def test_a_pick_in_the_resume_row_goes_out_with_one_message(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pick stayed in the row, so every later message changed the session to it again."""
    session = _ended(repo, "own-AAA111", "chatgpt/gpt-6.3-astra", "worker")
    flags: list[list[str]] = []
    outcome = ["refused"]

    def _confirm(argv: list[str], _cwd: pathlib.Path, **_kwargs: object) -> str:
        picked = ("--preset", "--model", "--effort")
        flags.append([word for word in argv if word.startswith(picked)])
        if outcome[0] == "refused":
            return REFUSED
        if outcome[0] == "started":
            _stamp(session, "chatgpt/gpt-6.1-terra", "small", "high")
            _journal(session, "session.resume", f"e{len(flags)}")
        return ""

    monkeypatch.setattr(spawn, "spawn_and_confirm", _confirm)
    picks = ["--preset=none", "--model=small", "--effort=high"]
    notes: list[str] = []

    def _note(said: object, **_kwargs: object) -> None:
        notes.append(str(said))

    async def scenario() -> None:
        app = tui_app.Agent6TUI(session)
        async with app.run_test(size=(140, 40)) as pilot:
            row = await _resume_row(app, pilot)
            assert _shown(_picker(row, "model")) == "chatgpt/gpt-6.3-astra (as recorded)"
            assert _shown(_picker(row, "effort")) == "auto (as recorded)"
            _picker(row, "preset").value = "none"
            _picker(row, "model").value = "small"
            await waits.wait_for(
                pilot,
                lambda: _shown(_picker(row, "effort")) == "low (config default)",
                "the picked role's effort",
            )
            _picker(row, "effort").value = "high"
            await pilot.pause()

            # A message the resume refuses leaves the picks, and the text, to send again.
            await _send(app, pilot, "go on")
            assert flags[-1] == picks
            assert (_picker(row, "preset").value, _picker(row, "model").value) == ("none", "small")
            assert app._conv.query_one("#conv-input", composer.SteerInput).text == "go on"

            # So does one whose execution ends before its start: the operator cancelled at the
            # question about the changed tree.
            outcome[0] = "cancelled"
            app._conv.query_one("#conv-input", composer.SteerInput).clear()
            await _send(app, pilot, "go on")
            assert flags[-1] == picks
            app._heartbeat_at = 0.0  # age the throttle: the beat looks for the execution's start
            app._tick()
            await pilot.pause()
            assert _picker(row, "model").value == "small"

            outcome[0] = "started"
            await _send(app, pilot, "go on")
            assert flags[-1] == picks
            await waits.wait_for(
                pilot,
                lambda: (
                    _shown(_picker(row, "model")) == "small (chatgpt/gpt-6.1-terra, as recorded)"
                ),
                "the row to show the record",
            )
            assert _shown(_picker(row, "effort")) == "high (as recorded)"
            assert app.resume_picks == choices.Picks()
            await _send(app, pilot, "and the tests")
            assert flags[-1] == []

            # The notice of a bare resume names each pick.
            monkeypatch.setattr(app, "notify", _note)
            _picker(row, "effort").value = "max"
            await pilot.pause()
            app.action_resume()
            await app.workers.wait_for_complete()
            assert flags[-1] == ["--effort=max"]
            assert f"resuming {session.name} under effort max in the background…" in notes

    asyncio.run(scenario())


def test_a_pick_made_after_the_send_waits_for_the_next_message(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The start of one message's execution takes no pick that another message is to carry."""
    session = _ended(repo, "own-AAA111", "chatgpt/gpt-6.3-astra", "worker")

    def _confirm(_argv: list[str], _cwd: pathlib.Path, **_kwargs: object) -> str:
        return ""

    monkeypatch.setattr(spawn, "spawn_and_confirm", _confirm)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(session)
        async with app.run_test(size=(140, 40)) as pilot:
            row = await _resume_row(app, pilot)
            _picker(row, "model").value = "small"
            await pilot.pause()
            await _send(app, pilot, "go on")
            _picker(row, "model").value = "deep"
            await pilot.pause()
            _stamp(session, "chatgpt/gpt-6.1-terra", "small")
            _journal(session, "session.resume", "second")
            await waits.wait_for(pilot, lambda: app.state.execution_id == "second", "the start")
            await waits.wait_for(
                pilot,
                lambda: str(_picker(row, "model")._options[0][0]) == RECORDED,
                "the row to read the record",
            )
            assert _picker(row, "model").value == "deep"

    asyncio.run(scenario())


def test_a_fork_takes_the_picks_and_the_row_then_shows_its_record(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The row went on naming the source's model after the fork had recorded another.

    The fork's own view shows the row from the start of the fork on.
    """
    session = _ended(repo, "own-AAA111", "chatgpt/gpt-6.3-astra", "worker")
    fork = _ended(repo, "fork-AAA111", "chatgpt/gpt-6.3-astra", "worker")
    flags: list[list[str]] = []

    def _confirm(argv: list[str], _cwd: pathlib.Path, **_kwargs: object) -> str:
        flags.append([word for word in argv if word.startswith("--model")])
        _stamp(fork, "chatgpt/gpt-6.1-terra", "small")
        _journal(fork, "session.resume", f"e{len(flags)}")
        return ""

    monkeypatch.setattr(spawn, "spawn_and_confirm", _confirm)

    async def start() -> tui_app.TuiExit:
        app = tui_app.Agent6TUI(session)
        async with app.run_test(size=(140, 40)) as pilot:
            row = await _resume_row(app, pilot)
            app._continue_child = fork.name
            _picker(row, "model").value = "small"
            await pilot.pause()
            await _send(app, pilot, "go on")
            await waits.wait_for(pilot, lambda: app.return_value is not None, "the view to close")
        assert app.return_value is not None and app.return_value.open_next == fork
        return app.return_value

    async def go_on(started: tui_app.TuiExit) -> None:
        app = tui_app.Agent6TUI(started.open_next, sent=started.sent, draft=started.draft)
        async with app.run_test(size=(140, 40)) as pilot:
            row = await _resume_row(app, pilot)
            await waits.wait_for(
                pilot,
                lambda: (
                    _shown(_picker(row, "model")) == "small (chatgpt/gpt-6.1-terra, as recorded)"
                ),
                "the row to show the fork's record",
            )
            assert _picker(row, "model").value == ""
            await _send(app, pilot, "and the tests")
            assert flags == [["--model=small"], []]

    asyncio.run(go_on(asyncio.run(start())))


def test_a_role_only_the_picked_preset_has_leaves_with_it(repo: pathlib.Path) -> None:
    """A pick the list no longer offers was sent all the same, behind a row that showed none."""
    session = _ended(repo, "own-AAA111", "chatgpt/gpt-6.3-astra", "worker")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(session)
        async with app.run_test(size=(140, 40)) as pilot:
            row = await _resume_row(app, pilot)
            _picker(row, "preset").value = "cheap"
            await waits.wait_for(
                pilot, lambda: "tiny" in _values(_picker(row, "model")), "the preset's roles"
            )
            _picker(row, "model").value = "tiny"
            await pilot.pause()
            assert app.resume_picks == choices.Picks(preset="cheap", model="tiny")
            _picker(row, "preset").value = "none"
            await waits.wait_for(
                pilot, lambda: "tiny" not in _values(_picker(row, "model")), "the config's roles"
            )
            assert _shown(_picker(row, "model")) == "chatgpt/gpt-6.3-astra (as recorded)"
            assert app.resume_picks == choices.Picks(preset="none")

    asyncio.run(scenario())


@pytest.mark.parametrize("width", [80, 100, 120])
def test_the_effort_picker_stands_whole_on_a_second_row(repo: pathlib.Path, width: int) -> None:
    """A fifth picker on the first row was cut off at 80 and at 100 columns."""
    session = _ended(repo, "own-AAA111", "chatgpt/gpt-6.3-astra", "worker")

    async def scenario() -> None:
        app = home.Agent6HomeApp(paths.state_dir(repo), repo)
        async with app.run_test(size=(width, 30)) as pilot:
            await pilot.pause()
            await pilot.press("n")
            screen = await waits.mounted(pilot, new_work.NewWorkScreen)
            effort, seed = (screen.query_one(i) for i in ("#draft-effort", "#draft-seed"))
            await waits.wait_for(pilot, lambda: effort.region.width > 0, "the layout")
            assert effort.region.y == seed.region.y == screen.query_one("#draft-model").region.y + 1
            assert effort.region.x < seed.region.x
            assert _painted(screen, "effort  auto (config default)")
        view = tui_app.Agent6TUI(session)
        async with view.run_test(size=(width, 30)) as pilot:
            row = await _resume_row(view, pilot)
            assert _picker(row, "effort").region.y == _picker(row, "model").region.y + 1
            assert _painted(view.screen, "effort  auto (as recorded)")

    asyncio.run(scenario())


def _painted(screen: Any, text: str) -> bool:
    return any(text in line.text for line in screen._compositor.render_strips())
