# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`/model`, `/effort` and `/preset`, typed in the web's composers."""

from __future__ import annotations

import base64
import json
import pathlib
from typing import TYPE_CHECKING, Any

import pytest

from agent6.ui import spawn
from tests.web import signin
from tests.web import test_role_pickers_browser as pickers
from tests.web.test_role_pickers_browser import (  # noqa: F401  # fixtures
    OpenPage,
    browser,
    open_page,
    port,
    session,
)

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page

pytestmark = pytest.mark.browser
_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)
_GOES = "goes out with the next message"
_LEVELS = "auto, off, low, medium, high, xhigh or max"


def _post(port: int, body: dict[str, object]) -> tuple[int, dict[str, Any]]:  # noqa: F811
    """Post a line to the one route of the picks."""
    conn = signin.SignedIn(port, timeout=10)
    try:
        payload = json.dumps(body).encode()
        conn.request("POST", "/api/pick", payload, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


@pytest.mark.usefixtures("session")
def test_one_route_answers_for_new_work_and_for_a_resume(port: int) -> None:  # noqa: F811
    """The answer names the picker, its value, its label and the line to show."""
    ended = {"session_id": pickers.NAME}
    assert _post(port, {"text": "/model reviewer", **ended}) == (
        200,
        {
            "ok": True,
            "picker": "model",
            "value": "reviewer",
            "label": "reviewer (chatgpt/gpt-6.3-astra)",
            "text": f"model reviewer: {_GOES}",
        },
    )
    assert _post(port, {"text": "/model", **ended}) == (
        200,
        {
            "ok": True,
            "picker": "model",
            "value": "",
            "label": "chatgpt/gpt-6.3-astra (as recorded)",
            "text": "model: chatgpt/gpt-6.3-astra (as recorded)",
        },
    )
    # New work reads the mode, and each line is checked under the picks beside it.
    status, planned = _post(port, {"text": "/model", "mode": "plan"})
    assert (status, planned["label"]) == (200, "anthropic/claude-fable-5 (config default)")
    assert _post(port, {"text": "/model tiny"})[0] == 422
    status, tiny = _post(port, {"text": "/model tiny", "preset": "cheap"})
    assert (status, tiny["label"]) == (200, "tiny (chatgpt/gpt-6.1-terra-mini)")
    assert _post(port, {"text": "/effort hi"}) == (
        422,
        {"ok": False, "error": f"'hi': /effort takes {_LEVELS}"},
    )
    assert _post(port, {"text": "go on"})[0] == 422
    assert _post(port, {"text": "/model", "session_id": "nosuch"})[0] == 404


def _type(page: Page, entry: Locator, line: str) -> None:
    entry.fill(line)
    page.keyboard.press("Escape")  # the completions
    entry.press("Enter")


@pytest.mark.parametrize("width", [1280, 390])
def test_lines_to_an_ended_session_set_its_pickers(
    open_page: OpenPage,  # noqa: F811
    port: int,  # noqa: F811
    session: pathlib.Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    width: int,
) -> None:
    """Each line went out as the message of a resume, which refused it."""
    from playwright.sync_api import expect

    flags: list[list[str]] = []

    def confirm(argv: list[str], _cwd: pathlib.Path, **_kwargs: object) -> str:
        flags.append(pickers._flags(argv))
        pickers._stamp(session, "chatgpt/gpt-6.3-astra", "reviewer", "high")
        pickers._journal(session, "session.resume", f"e{len(flags)}")
        return ""

    monkeypatch.setattr(spawn, "spawn_and_confirm", confirm)
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(f"http://127.0.0.1:{port}/#/session/{pickers.NAME}")
    entry = page.locator(".composer textarea")
    preset, model, effort = pickers._pickers(page)
    recorded = "chatgpt/gpt-6.3-astra (as recorded)"
    expect(model.locator("option").first).to_have_text(recorded)
    toast = page.locator(".toast").first
    # An image waits for a message: the lines leave it where it is.
    page.locator(".composer input[type=file]").set_input_files(
        [{"name": "shot.png", "mimeType": "image/png", "buffer": _PNG}]
    )
    chips = page.locator(".composer .attachment")
    expect(chips).to_have_count(1)
    for line, said in (
        ("/model", f"model: {recorded}"),
        ("/Model reviewer", f"model reviewer: {_GOES}"),
        ("/preset cheap", f"preset cheap: {_GOES}"),
        ("/effort high", f"effort high: {_GOES}"),
        ("/model", "model: reviewer (chatgpt/gpt-6.3-astra)"),
    ):
        _type(page, entry, line)
        expect(toast).to_contain_text(said)
        expect(entry).to_have_value("")
    expect(model).to_have_value("reviewer")
    expect(model.locator("option:checked")).to_have_text("reviewer (chatgpt/gpt-6.3-astra)")
    expect(preset).to_have_value("cheap")
    expect(effort).to_have_value("high")
    if width == 390:
        summary = page.locator(".composer .picker-summary")
        expect(summary).to_contain_text("preset: cheap · reviewer · effort: high")
    for line, said in (
        ("/model nosuch", '"nosuch": no such role (roles: '),
        ("/effort hi", f"'hi': /effort takes {_LEVELS}"),
        ("/preset nosuch", "unknown preset 'nosuch'. Known presets: "),
    ):
        _type(page, entry, line)
        expect(page.locator(".toast.bad").first).to_contain_text(said)
        expect(entry).to_have_value(line)
    assert flags == [], "a pick starts no execution"
    expect(chips).to_have_count(1)
    _type(page, entry, "go on")
    expect(entry).to_have_value("")
    assert flags == [["--preset=cheap", "--model=reviewer", "--effort=high"]]
    expect(model).to_have_value("")
    expect(model.locator("option").first).to_have_text(
        "reviewer (chatgpt/gpt-6.3-astra, as recorded)"
    )
    _type(page, entry, "and the tests")
    expect(entry).to_have_value("")
    assert flags[1:] == [[]], "the picks went out once"
    errors[:] = [e for e in errors if "422" not in e]  # the refused lines
    assert not errors


@pytest.mark.usefixtures("session")
def test_lines_in_new_work_set_its_pickers(
    open_page: OpenPage,  # noqa: F811
    port: int,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each line was the refused task of a start; a later preset kept no typed model."""
    from playwright.sync_api import expect

    argvs: list[list[str]] = []

    def locate(argv: list[str], _cwd: pathlib.Path, **_kwargs: object) -> tuple[None, str]:
        argvs.append(argv[1:])
        return None, pickers.REFUSED

    monkeypatch.setattr(spawn, "spawn_and_locate", locate)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    entry = page.locator(".dock textarea")
    model = page.locator(".dock select[title^='the model']")
    preset = page.locator(".dock select[title^='config preset']")
    effort = page.get_by_role("combobox", name="effort", exact=True)
    default = "chatgpt/gpt-6.3-astra (config default)"
    expect(model.locator("option").first).to_have_text(default)
    toast = page.locator(".toast").first
    for line, said in (
        ("/model", f"model: {default}"),
        ("/model reviewer", f"model reviewer: {_GOES}"),
        ("/preset cheap", f"preset cheap: {_GOES}"),
        ("/EFFORT max", f"effort max: {_GOES}"),
    ):
        _type(page, entry, line)
        expect(toast).to_contain_text(said)
        expect(entry).to_have_value("")
    expect(preset).to_have_value("cheap")
    expect(model.locator("option").first).to_have_text("chatgpt/gpt-6.1-terra (config default)")
    expect(model).to_have_value("reviewer")
    expect(effort).to_have_value("max")
    _type(page, entry, "/effort hi")
    expect(page.locator(".toast.bad").first).to_contain_text(f"'hi': /effort takes {_LEVELS}")
    expect(entry).to_have_value("/effort hi")
    entry.fill("port it")
    page.reload()  # the draft keeps a role that the list alone does not hold
    expect(model).to_have_value("reviewer")
    expect(effort).to_have_value("max")
    page.get_by_role("button", name="Start", exact=True).click()
    expect(page.locator(".toast.bad").first).to_contain_text(pickers.REFUSED)
    flags = ["--preset", "cheap", "--model=reviewer", "--effort=max"]
    assert argvs == [["run", *flags, "--", "port it"]]
    errors[:] = [e for e in errors if "422" not in e]
    assert not errors


@pytest.mark.usefixtures("session")
def test_the_word_after_each_command_completes(
    open_page: OpenPage,  # noqa: F811
    port: int,  # noqa: F811
) -> None:
    """The popup offered nothing after the three words."""
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/{pickers.NAME}")
    entry = page.locator(".composer textarea")
    expect(page.locator(".composer .pickers")).to_be_visible()
    for typed, name, options, completed in (
        ("/model sm", "Roles and model ids", ["small"], "/model small"),
        ("/effort hi", "Efforts", ["high", "xhigh"], "/effort high"),
        ("/preset ch", "Presets", ["cheap"], "/preset cheap"),
    ):
        entry.fill("")
        entry.press_sequentially(typed)
        popup = page.get_by_role("listbox", name=name)
        expect(popup.get_by_role("option")).to_have_text(options)
        entry.press("Tab")
        expect(entry).to_have_value(completed)
    # One word: no list of models and no effort before a colon.
    for typed in ("/model deep,sm", "/model high:sm", "/model small no"):
        entry.fill("")
        entry.press_sequentially(typed)
        page.wait_for_timeout(300)
        expect(page.locator(".ac-pop")).to_have_count(0)
    assert not errors
