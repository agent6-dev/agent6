# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The first model saved from each new-session form."""

from __future__ import annotations

import asyncio
import pathlib
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

import pytest
from textual import widgets

from agent6 import paths
from agent6.models import cache
from agent6.ui import spawn
from agent6.ui.tui import composer, home, new_work
from tests import launch_env
from tests.tui import waits
from tests.unit import test_after_answer
from tests.web import test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page

open_page = test_web_browser.open_page


@pytest.fixture
def browser() -> Iterator[Browser]:
    """A Chromium for the one test here that needs it."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw, pw.chromium.launch() as chromium:
        yield chromium


@pytest.fixture
def first_pick(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[pathlib.Path]:
    """Run the submitted command to completion before handing the session to the form."""

    def cached(provider: str) -> list[str]:
        return ["smoke"] if provider == "test" else []

    def start(
        argv: list[str], cwd: pathlib.Path, **_kwargs: object
    ) -> tuple[pathlib.Path | None, str]:
        err = test_after_answer._resume(argv, cwd)
        if err:
            return None, err
        return next((paths.state_dir(cwd) / "sessions/runs").iterdir()), ""

    with launch_env.scripted_provider() as (url, calls):
        test_after_answer._prepare(tmp_path, monkeypatch, url)
        config = paths.global_config_path()
        config.write_text(
            config.read_text().replace('[models.default]\nmodel = "test/smoke"\n', "")
        )
        monkeypatch.setattr(cache, "cached_models", cached)
        monkeypatch.setattr(spawn, "spawn_and_locate", start)
        yield pathlib.Path.cwd()
        assert calls[0]["model"] == "smoke"


def test_terminal_first_pick(first_pick: pathlib.Path) -> None:
    """Opening the session hid the global config edit."""

    async def scenario() -> None:
        app = home.Agent6HomeApp(paths.state_dir(first_pick), first_pick)
        async with app.run_test(size=(132, 36), notifications=True) as pilot:
            await pilot.pause()
            screen = new_work.NewWorkScreen(first_pick)
            app.push_screen(screen)
            await pilot.pause()
            screen.query_one("#draft-model", widgets.Select).value = "test/smoke"
            bar = screen.query_one("#draft-input", composer.SteerInput)
            bar.load_text("Read the index")
            bar.focus()
            await pilot.press("enter")
            # The fixture waits for the child to exit before the conversation can open.
            await app.workers.wait_for_complete()
            await waits.wait_for(
                pilot, lambda: bool(app.screen.query("#conv-input")), "conversation"
            )
            expected = f"Set [models.default] = test/smoke in {paths.global_config_path()}."
            await waits.wait_for(
                pilot,
                lambda: (
                    expected in [n.message for n in app._notifications]
                    and any(
                        "Set [models.default]" in line.text
                        for line in app.screen._compositor.render_strips()
                    )
                ),
                "save notice",
            )

    asyncio.run(scenario())


@pytest.mark.browser
def test_browser_first_pick(
    first_pick: pathlib.Path, open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """Navigating to the run hid the global config edit."""
    from playwright.sync_api import expect

    for port in test_web_browser._serve(first_pick):
        page, errors = open_page(port)
        page.goto(f"http://127.0.0.1:{port}/#/")
        page.locator(".dock select[title^='the model']").select_option("test/smoke")
        page.locator(".dock textarea").fill("Read the index")
        page.get_by_role("button", name="Start", exact=True).click()
        page.wait_for_url("**/#/session/*")
        expect(page.locator("body")).to_contain_text("Read the index")
        expect(page.locator("body")).to_contain_text("Local child completed.")
        expect(page.locator("#toasts")).to_contain_text(
            f"Set [models.default] = test/smoke in {paths.global_config_path()}."
        )
        assert not errors
