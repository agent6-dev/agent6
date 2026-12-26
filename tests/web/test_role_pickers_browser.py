# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The roles the operator added, in the web's pickers of a new session and of a resume.

A pick goes out with one message, and stays in the row until an execution has started with it.
"""

from __future__ import annotations

import json
import os
import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest

from agent6 import paths
from agent6.sessions import process
from agent6.ui import spawn
from tests.unit import test_picker_rows
from tests.web import test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page

pytestmark = pytest.mark.browser
browser = test_web_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port

OpenPage = Callable[[int], tuple["Page", list[str]]]
REFUSED = "the checkout is busy"
NAME = "ended-AAA111"


@pytest.fixture
def session(tmp_path: pathlib.Path) -> pathlib.Path:
    """An ended session on the config's own model, in a config with the roles `deep` and `small`."""
    config = paths.global_config_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(test_picker_rows.CONFIG + test_picker_rows.ROLES + test_picker_rows.PRESET)
    session = paths.state_dir(tmp_path) / "sessions" / "runs" / NAME
    session.mkdir(parents=True)
    _stamp(session, "chatgpt/gpt-6.3-astra", "worker")
    _journal(session, "session.start", "first")
    return session


def _stamp(session: pathlib.Path, route: str, role: str, effort: str | None = None) -> None:
    models = test_picker_rows.drove(route, role, effort)
    body = {"session_id": NAME, "mode": "run", "user_task": "port it", "models": models}
    (session / "manifest.json").write_text(json.dumps(body))


def _journal(session: pathlib.Path, start: str, execution: str) -> None:
    """Append one whole execution to the journal."""
    _write(
        session,
        {"type": start, "mode": "run", "user_task": "port it", "execution_id": execution},
        {"type": "session.stop", "reason": "max_turns", "execution_id": execution},
    )


def _write(session: pathlib.Path, *rows: dict[str, object]) -> None:
    with (session / "logs.jsonl").open("a") as log:
        log.writelines(json.dumps(row) + "\n" for row in rows)


def _pickers(page: Page) -> tuple[Locator, Locator, Locator]:
    """Return the resume row's preset, model and effort pickers."""
    selects = page.locator(".composer select")
    return selects.nth(0), selects.nth(1), selects.nth(2)


def _flags(argv: list[str]) -> list[str]:
    return [word for word in argv if word.startswith(("--preset", "--model", "--effort"))]


@pytest.mark.parametrize("width", [1280, 390])
def test_a_new_session_starts_as_a_picked_role(
    open_page: OpenPage,
    port: int,
    session: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    width: int,
) -> None:
    """The picker listed models only, so no pick could name a role the operator added."""
    from playwright.sync_api import expect

    argvs: list[list[str]] = []

    def _locate(argv: list[str], _cwd: pathlib.Path, **_kwargs: object) -> tuple[None, str]:
        argvs.append(argv)
        return None, REFUSED

    monkeypatch.setattr(spawn, "spawn_and_locate", _locate)
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(f"http://127.0.0.1:{port}/#/")
    model = page.locator(".dock select[title^='the model']")
    preset = page.locator(".dock select[title^='config preset']")
    default = model.locator("option").first
    expect(default).to_have_text("chatgpt/gpt-6.3-astra (config default)")
    expect(model.locator("option:not([value*='/'])")).to_have_text(
        [
            "chatgpt/gpt-6.3-astra (config default)",
            "deep (anthropic/claude-opus-5-6)",
            "small (chatgpt/gpt-6.1-terra)",
        ]
    )
    summary = page.locator(".dock .picker-summary")
    if width == 390:
        expect(summary).to_contain_text("· preset: none · gpt-6.3-astra · effort: auto · max USD")
        summary.click()
    preset.select_option("cheap")  # the preset adds a role and moves the default
    expect(model.locator("option[value='tiny']")).to_have_count(1)
    expect(default).to_have_text("chatgpt/gpt-6.1-terra (config default)")
    preset.select_option("")
    expect(model.locator("option[value='tiny']")).to_have_count(0)
    effort = page.get_by_role("combobox", name="effort", exact=True)
    levels = ["auto", "off", "low", "medium", "high", "xhigh", "max"]
    expect(effort.locator("option")).to_have_text(["auto (config default)", *levels])
    model.select_option("small")
    expect(effort.locator("option").first).to_have_text("low (config default)")
    effort.select_option("high")
    model.select_option("deep")  # the pick stays while the first row follows the model
    expect(effort.locator("option").first).to_have_text("high (config default)")
    model.select_option("small")
    expect(effort.locator("option").first).to_have_text("low (config default)")
    if width == 390:
        expect(summary).to_contain_text("run · preset: none · small · effort: high · max USD")
    page.locator(".dock textarea").fill("port it")
    page.get_by_role("button", name="Start", exact=True).click()
    expect(page.locator(".toast.bad")).to_contain_text(REFUSED)
    expect(model).to_have_value("small")
    expect(effort).to_have_value("high")
    started = ["run", "--model=small", "--effort=high", "--", "port it"]
    assert [argv[1:] for argv in argvs] == [started]
    page.reload()  # the draft keeps the picks with the task
    if width == 390:
        summary.click()
    expect(model).to_have_value("small")
    expect(effort).to_have_value("high")
    expect(effort.locator("option").first).to_have_text("low (config default)")
    errors[:] = [e for e in errors if "422" not in e]  # the refused start's console line
    assert not errors


@pytest.mark.parametrize("seen", ["asks first", "over at once"])
def test_a_pick_in_the_resume_row_goes_out_with_one_message(
    open_page: OpenPage,
    port: int,
    session: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    seen: str,
) -> None:
    """A pick stayed in the row where the execution was over before the page saw it live.

    The page also said that the resume had not started.
    """
    from playwright.sync_api import expect

    flags: list[list[str]] = []
    outcome = ["refused"]

    def _confirm(argv: list[str], _cwd: pathlib.Path, **_kwargs: object) -> str:
        flags.append(_flags(argv))
        if outcome[0] == "refused":
            return REFUSED
        if outcome[0] == "asks first":  # about the changed tree, before its execution starts
            process.write_worker_pid(session, os.getpid())
            asked = {"question": "Stash them?", "options": ["stash", "cancel"]}
            _write(session, {"type": "question.prompt", "id": "q1", "questions": [asked]})
        if outcome[0] == "over at once":
            _stamp(session, "chatgpt/gpt-6.1-terra", "small", "high")
            _journal(session, "session.resume", f"e{len(flags)}")
        return ""

    monkeypatch.setattr(spawn, "spawn_and_confirm", _confirm)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/{NAME}")
    preset, model, effort = _pickers(page)
    entry = page.locator(".composer textarea")
    first = model.locator("option").first
    expect(first).to_have_text("chatgpt/gpt-6.3-astra (as recorded)")
    expect(preset.locator("option[value='none']")).to_have_count(1)
    expect(effort.locator("option").first).to_have_text("auto (as recorded)")
    preset.select_option("none")
    model.select_option("small")
    expect(effort.locator("option").first).to_have_text("low (config default)")
    effort.select_option("high")

    # A message the resume refuses leaves the picks, and the text, to send again.
    entry.fill("go on")
    entry.press("Enter")
    expect(page.locator(".toast.bad")).to_contain_text(REFUSED)
    expect(preset).to_have_value("none")
    expect(model).to_have_value("small")
    expect(entry).to_have_value("go on")

    outcome[0] = seen
    entry.press("Enter")
    if seen == "asks first":
        expect(page.locator(".composer .pickers")).to_be_hidden()
        _write(session, {"type": "question.answer", "id": "q1", "answers": ["cancel"]})
        (session / "worker.pid").unlink()  # the operator cancelled: no execution starts
        expect(page.locator(".composer .pickers")).to_be_visible()
        expect(preset).to_have_value("none")
        expect(model).to_have_value("small")
        expect(effort).to_have_value("high")
        expect(model.locator("option:checked")).to_have_text("small (chatgpt/gpt-6.1-terra)")
        outcome[0] = "over at once"
        entry.fill("go on")
        entry.press("Enter")
    expect(first).to_have_text("small (chatgpt/gpt-6.1-terra, as recorded)")
    expect(effort.locator("option").first).to_have_text("high (as recorded)")
    for picker in (preset, model, effort):
        expect(picker).to_have_value("")
    entry.fill("and the tests")
    entry.press("Enter")
    expect(entry).to_have_value("")
    picks = ["--preset=none", "--model=small", "--effort=high"]
    assert flags == [picks] * (3 if seen == "asks first" else 2) + [[]]
    errors[:] = [e for e in errors if "422" not in e]  # the refused resume's console line
    assert not errors


def test_a_role_only_the_picked_preset_has_leaves_with_it(
    open_page: OpenPage, port: int, session: pathlib.Path
) -> None:
    """The resume row read its models once, under the config's own preset."""
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/{NAME}")
    preset, model, effort = _pickers(page)
    expect(preset.locator("option[value='cheap']")).to_have_count(1)
    preset.select_option("cheap")
    expect(model.locator("option[value='tiny']")).to_have_text("tiny (chatgpt/gpt-6.1-terra-mini)")
    model.select_option("tiny")
    expect(effort.locator("option").first).to_have_text("auto (config default)")
    preset.select_option("none")
    expect(model.locator("option[value='tiny']")).to_have_count(0)
    expect(model).to_have_value("")
    expect(effort.locator("option").first).to_have_text("auto (as recorded)")
    assert not errors


def test_a_phones_folded_line_names_a_recorded_role(
    open_page: OpenPage, port: int, session: pathlib.Path
) -> None:
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.set_viewport_size({"width": 390, "height": 844})
    for role, said in (("small", "small"), ("tester", "tester (not in the config)")):
        _stamp(session, "chatgpt/gpt-6.1-terra", role, "max")
        page.goto(f"http://127.0.0.1:{port}/#/session/{NAME}")
        page.reload()
        expect(page.locator(".composer .picker-summary")).to_have_text(
            f"preset: none · {said} · effort: max"
        )
    assert not errors


def test_the_pickers_wait_with_the_message_that_takes_their_picks(
    open_page: OpenPage, port: int, session: pathlib.Path
) -> None:
    """A pick made while the message was on its way passed for the one it had taken along."""
    from playwright.sync_api import Route, expect

    held: list[Route] = []
    page, errors = open_page(port)
    page.route("**/api/session/*/resume", held.append)
    page.goto(f"http://127.0.0.1:{port}/#/session/{NAME}")
    pickers = _pickers(page)
    expect(pickers[1].locator("option[value='small']")).to_have_count(1)
    pickers[1].select_option("small")
    entry = page.locator(".composer textarea")
    entry.fill("go on")
    with page.expect_request("**/api/session/*/resume"):
        entry.press("Enter")
    for picker in pickers:
        expect(picker).to_be_disabled()
    held[0].fulfill(status=422, json={"ok": False, "error": REFUSED})
    for picker in pickers:
        expect(picker).to_be_enabled()
    expect(pickers[1]).to_have_value("small")
    errors[:] = [e for e in errors if "422" not in e]  # the refused resume's console line
    assert not errors
