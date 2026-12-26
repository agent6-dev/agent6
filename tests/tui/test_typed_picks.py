# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`/model`, `/effort` and `/preset`, typed in the composers of the terminal UI."""

from __future__ import annotations

import asyncio
import os
import pathlib
from typing import Any

import pytest
from textual import widgets

from agent6 import paths
from agent6.models import choices
from agent6.sessions import ipc_requests, ipc_steer, process
from agent6.ui import spawn
from agent6.ui.tui import app as tui_app
from agent6.ui.tui import composer, home, new_work
from tests.tui import test_role_pickers as pickers
from tests.tui import waits
from tests.tui.test_role_pickers import repo  # noqa: F401  # fixture


def _noted(app: tui_app.Agent6TUI, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Return the notices the app shows from now on, each with its severity."""
    notes: list[tuple[str, str]] = []

    def note(said: object, *, severity: str = "information", **_kwargs: object) -> None:
        notes.append((str(said), severity))

    monkeypatch.setattr(app, "notify", note)
    return notes


async def _type(app: tui_app.Agent6TUI, pilot: Any, line: str) -> composer.SteerInput:
    """Type a line in the conversation's composer and send it with Enter."""
    bar = app._conv.query_one("#conv-input", composer.SteerInput)
    bar.focus()
    bar.load_text(line)
    await pilot.press("enter")
    await app.workers.wait_for_complete()
    await pilot.pause()
    return bar


def test_a_line_to_a_running_session_queues_the_pick_and_keeps_a_refused_one(
    repo: pathlib.Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/model small` typed to a running session went to the model as an instruction."""
    session = pickers._ended(repo, "live-AAA111", "chatgpt/gpt-6.3-astra", "small")
    rows = (session / "logs.jsonl").read_text(encoding="utf-8").splitlines()
    (session / "logs.jsonl").write_text(rows[0] + "\n", encoding="utf-8")
    process.write_worker_pid(session, os.getpid())

    async def scenario() -> None:
        app = tui_app.Agent6TUI(session)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.wait_for(pilot, lambda: app.screen is app._conv, "the conversation")
            assert app.session_controllable()
            notes = _noted(app, monkeypatch)
            for line, said in (
                ("/model deep", "model deep: applies before the next model call"),
                ("/Effort max", "effort max: applies before the next model call"),
                ("/model", "model: chatgpt/gpt-6.3-astra (small)"),
                ("/effort", "effort: auto"),
                ("/preset", "preset: none"),
            ):
                bar = await _type(app, pilot, line)
                assert (notes[-1], bar.text) == ((said, "information"), "")
            for line, said in (
                (
                    "/model high:small",
                    "'high:small': /model takes a role or provider/model;"
                    " set the effort with /effort",
                ),
                ("/effort hi", "'hi': /effort takes auto, off, low, medium, high, xhigh or max"),
                (
                    "/preset cheap",
                    "/preset applies at a start, and the session is running: stop it, then resume"
                    " it with --preset cheap, or type /preset cheap before its next message",
                ),
            ):
                bar = await _type(app, pilot, line)
                assert (notes[-1], bar.text) == ((said, "warning"), line)
                bar.clear()

    asyncio.run(scenario())
    assert ipc_requests.take_driver_pick(session) == ipc_requests.DriverPick(
        "deep", "max", ("model deep", "effort max")
    )
    assert not ipc_steer.steer_request_pending(session)


def test_lines_to_an_ended_session_set_the_resume_row(
    repo: pathlib.Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each line became a refused message; it sets the picker, and one message takes them all."""
    session = pickers._ended(repo, "own-AAA111", "chatgpt/gpt-6.3-astra", "worker")
    flags: list[list[str]] = []

    def confirm(argv: list[str], _cwd: pathlib.Path, **_kwargs: object) -> str:
        picked = ("--preset", "--model", "--effort")
        flags.append([word for word in argv if word.startswith(picked)])
        pickers._stamp(session, "chatgpt/gpt-6.1-terra", "reviewer", "high")
        pickers._journal(session, "session.resume", f"e{len(flags)}")
        return ""

    monkeypatch.setattr(spawn, "spawn_and_confirm", confirm)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(session)
        async with app.run_test(size=(120, 40)) as pilot:
            row = await pickers._resume_row(app, pilot)
            notes = _noted(app, monkeypatch)
            for line, said in (
                ("/model", "model: chatgpt/gpt-6.3-astra (as recorded)"),
                ("/model small", "model small: goes out with the next message"),
                # A role the list does not hold joins it, labelled as an added one.
                ("/Model reviewer", "model reviewer: goes out with the next message"),
                ("/preset cheap", "preset cheap: goes out with the next message"),
                ("/effort high", "effort high: goes out with the next message"),
                ("/model", "model: reviewer (chatgpt/gpt-6.3-astra)"),
                ("/effort", "effort: high"),
                ("/preset", "preset: cheap"),
            ):
                bar = await _type(app, pilot, line)
                assert (notes[-1], bar.text) == ((said, "information"), "")
            model = pickers._picker(row, "model")
            await waits.wait_for(
                pilot,
                lambda: pickers._shown(model) == "reviewer (chatgpt/gpt-6.3-astra)",
                "the row of the role",
            )
            assert pickers._picker(row, "preset").value == "cheap"
            assert pickers._picker(row, "effort").value == "high"
            assert flags == [], "a pick starts no execution"
            for line, said in (
                ("/model nosuch", '"nosuch": no such role (roles: '),
                (
                    "/model high:small",
                    "'high:small': /model takes a role or provider/model;"
                    " set the effort with /effort",
                ),
                ("/effort hi", "'hi': /effort takes auto, off, low, medium, high, xhigh or max"),
                ("/preset nosuch", "unknown preset 'nosuch'. Known presets: "),
            ):
                bar = await _type(app, pilot, line)
                assert notes[-1][0].startswith(said) and notes[-1][1] == "warning"
                assert bar.text == line
            await _type(app, pilot, "go on")
            assert flags == [["--preset=cheap", "--model=reviewer", "--effort=high"]]
            recorded = "reviewer (chatgpt/gpt-6.1-terra, as recorded)"
            await waits.wait_for(
                pilot, lambda: pickers._shown(model) == recorded, "the row to show the record"
            )
            await _type(app, pilot, "and the tests")
            assert flags[1:] == [[]], "the picks went out once"

    asyncio.run(scenario())


def test_a_session_that_cannot_resume_takes_no_pick(
    repo: pathlib.Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its resume row is hidden, so a pick would stand nowhere."""
    session = pickers._ended(repo, "own-AAA111", "chatgpt/gpt-6.3-astra", "worker")
    (session / "manifest.json").write_text("{", encoding="utf-8")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(session)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.wait_for(pilot, lambda: app.screen is app._conv, "the conversation")
            notes = _noted(app, monkeypatch)
            bar = await _type(app, pilot, "/model small")
            assert notes[-1][0].startswith(f"cannot resume {session.name}: ")
            assert (bar.text, app.resume_picks) == ("/model small", choices.Picks())

    asyncio.run(scenario())


def test_lines_in_a_new_session_set_its_pickers(
    repo: pathlib.Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each line became the refused task of a start; a later preset kept no typed model."""
    argvs: list[list[str]] = []

    def locate(argv: list[str], _cwd: pathlib.Path, **_kwargs: object) -> tuple[None, str]:
        argvs.append(argv[1:])
        return None, pickers.REFUSED

    monkeypatch.setattr(spawn, "spawn_and_locate", locate)

    async def scenario() -> None:
        app = home.Agent6HomeApp(paths.state_dir(repo), repo)
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            await pilot.press("n")
            screen = await waits.mounted(pilot, new_work.NewWorkScreen)
            bar = screen.query_one("#draft-input", composer.SteerInput)
            notice = screen.query_one("#draft-notice", widgets.Static)
            model, effort, preset = (
                screen.query_one(f"#draft-{name}", widgets.Select)
                for name in ("model", "effort", "preset")
            )

            async def typed(line: str) -> str:
                bar.focus()
                bar.load_text(line)
                await pilot.press("enter")
                await app.workers.wait_for_complete()
                await pilot.pause()
                return str(notice.render())

            for line, said in (
                ("/model", "model: chatgpt/gpt-6.3-astra (config default)"),
                ("/model reviewer", "model reviewer: goes out with the next message"),
                ("/preset cheap", "preset cheap: goes out with the next message"),
                ("/EFFORT max", "effort max: goes out with the next message"),
                ("/model", "model: reviewer (chatgpt/gpt-6.3-astra)"),
            ):
                assert (await typed(line), bar.text) == (said, "")
            assert (model.value, effort.value, preset.value) == ("reviewer", "max", "cheap")
            assert pickers._shown(model) == "reviewer (chatgpt/gpt-6.3-astra)"
            said = await typed("/effort hi")
            assert said == "'hi': /effort takes auto, off, low, medium, high, xhigh or max"
            assert (bar.text, argvs) == ("/effort hi", [])
            await typed("port it")

    asyncio.run(scenario())
    flags = ["--preset", "cheap", "--model=reviewer", "--effort=max", "--", "port it"]
    assert argvs == [["run", *flags]]


def test_tab_completes_the_word_after_each_command(
    repo: pathlib.Path,  # noqa: F811
) -> None:
    """Tab left the composer, and the hint line showed nothing for the three."""
    session = pickers._ended(repo, "own-AAA111", "chatgpt/gpt-6.3-astra", "worker")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(session)
        async with app.run_test(size=(120, 40)) as pilot:
            await pickers._resume_row(app, pilot)
            bar = app._conv.query_one("#conv-input", composer.SteerInput)
            hint = app._conv.query_one("#conv-completions", composer.SteerCompletions)
            for typed, shown, completed in (
                ("/model sm", "models: small", "/model small"),
                ("/effort hi", "efforts: high  xhigh", "/effort high"),
                ("/preset ch", "presets: cheap", "/preset cheap"),
                ("/model nosuch", "no matching role or model id", "/model nosuch"),
                ("/effort nosuch", "no matching effort", "/effort nosuch"),
                ("/preset nosuch", "no matching preset", "/preset nosuch"),
            ):
                bar.focus()
                bar.clear()
                bar.insert(typed)
                await waits.wait_for(
                    pilot, lambda want=shown: str(hint.render()).startswith(want), shown
                )
                if completed != typed:
                    await pilot.press("tab")
                    assert (bar.text, app.focused) == (completed, bar)

    asyncio.run(scenario())
