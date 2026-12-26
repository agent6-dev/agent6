# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The hub's merge dialog: a field for each commit's title, on a real run and a real merge."""

from __future__ import annotations

import asyncio
import pathlib
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from textual import events, pilot, widgets

from agent6 import paths
from agent6.app import merge_plan
from agent6.ui import spawn
from agent6.ui.tui import home, modals
from tests.tui import waits
from tests.unit import test_merge_titles as titles_env

type Step = Callable[[pilot.Pilot[Any], modals.MergeModal], Awaitable[None]]


def _in_dialog(
    repo: pathlib.Path, step: Step, *, size: tuple[int, int] = (100, 40)
) -> list[tuple[str, ...] | None]:
    """Open the merge dialog of the hub's run, take the step, and return each dialog result."""
    results: list[tuple[str, ...] | None] = []

    async def scenario() -> None:
        app = home.Agent6HomeApp(paths.state_dir(repo), repo)
        async with app.run_test(size=size) as driver:
            await driver.pause()
            app.screen.query_one("#sessions", widgets.DataTable).focus()
            await driver.press("m")
            dialog = await waits.mounted(driver, modals.MergeModal)
            merge = dialog.dismiss

            def dismiss(result: tuple[str, ...] | None = None) -> object:
                results.append(result)
                return merge(result)

            dialog.dismiss = dismiss  # type: ignore[method-assign]
            await step(driver, dialog)
            await driver.pause()

    asyncio.run(scenario())
    return results


def _labels(dialog: modals.MergeModal) -> list[str]:
    return [str(label.content) for label in dialog.query(widgets.Label)]


def _values(dialog: modals.MergeModal) -> list[str]:
    return [field.value for field in dialog.query(widgets.Input)]


def test_a_typed_title_reaches_its_own_commit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`n`, `q` and a space are text in a field; Enter there and a pasted line break do nothing."""
    monkeypatch.chdir(tmp_path)
    titles_env._run(tmp_path)

    async def step(driver: pilot.Pilot[Any], dialog: modals.MergeModal) -> None:
        assert _labels(dialog) == ["Commit title 1", "Commit title 2", "Commit title 3"]
        assert _values(dialog) == list(titles_env._titles(tmp_path))
        assert driver.app.focused is dialog.query_one("#no", widgets.Button)
        field = list(dialog.query(widgets.Input))[1]
        field.focus()
        await driver.press("home", "shift+end", "n", "q", "space", "left", "right", "enter")
        field.post_message(events.Paste("in the CLI\nand more"))
        await driver.pause()
        assert driver.app.screen is dialog and field.value == "nq in the CLI"
        await driver.click("#yes")

    assert _in_dialog(tmp_path, step) == [("", "nq in the CLI", "")]
    assert titles_env._messages(tmp_path) == [
        "Add the parser\n\nAdd the parser is in place",
        "nq in the CLI\n\nWire it into the CLI is in place",
        "The test suite fails\n\n- agent6 turn: notes.md",
    ]


def test_an_untouched_dialog_sends_no_title(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An emptied field and one typed back to its own title keep the commits' titles too."""
    monkeypatch.chdir(tmp_path)
    titles_env._run(tmp_path)
    own = titles_env._titles(tmp_path)

    async def step(driver: pilot.Pilot[Any], dialog: modals.MergeModal) -> None:
        first, second, _third = dialog.query(widgets.Input)
        first.value = "  "
        second.value = "changed"
        second.value = own[1] or ""
        await driver.click("#yes")

    assert _in_dialog(tmp_path, step) == [()]
    assert [m.partition("\n")[0] for m in titles_env._messages(tmp_path)] == list(own)


def test_enter_on_the_opened_dialog_cancels(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    titles_env._run(tmp_path, method="squash")

    async def step(driver: pilot.Pilot[Any], dialog: modals.MergeModal) -> None:
        assert _labels(dialog) == ["Commit title"]
        await driver.press("enter")

    assert _in_dialog(tmp_path, step) == [None]
    assert titles_env._messages(tmp_path) == []


@pytest.mark.parametrize(
    ("method", "line"),
    [
        ("tasks", "The model writes each title at the merge."),
        ("squash", "The model writes the title at the merge."),
    ],
)
def test_the_fields_are_empty_where_a_model_writes_the_titles(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, method: str, line: str
) -> None:
    monkeypatch.chdir(tmp_path)
    titles_env._run(tmp_path, style="model", method=method)
    sent: list[tuple[str, ...]] = []

    def merge(*_args: object, titles: tuple[str, ...], **_kw: object) -> object:
        sent.append(titles)
        return merge_plan.MergeEnd(0), "merged"

    monkeypatch.setattr(merge_plan, "merge_session_dir", merge)

    async def step(driver: pilot.Pilot[Any], dialog: modals.MergeModal) -> None:
        assert _labels(dialog)[0] == line
        assert set(_values(dialog)) == {""}
        dialog.query(widgets.Input).last().value = "Mine"
        await driver.click("#yes")

    _in_dialog(tmp_path, step)
    assert sent == [("", "", "Mine") if method == "tasks" else ("Mine",)]


def test_a_fast_forward_shows_no_field(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    titles_env._run(tmp_path, method="ff_only")

    async def step(driver: pilot.Pilot[Any], dialog: modals.MergeModal) -> None:
        assert _labels(dialog) == _values(dialog) == []
        await driver.click("#yes")

    assert _in_dialog(tmp_path, step) == [()]


def test_the_buttons_stay_in_view_under_many_fields(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dialog opens at its question, scrolls its fields and keeps both buttons on screen."""
    monkeypatch.chdir(tmp_path)
    titles_env._run(tmp_path)
    many = tuple(f"Title {number}" for number in range(30))

    def merge_preview(*_args: object, **_kw: object) -> merge_plan.MergePreview:
        return merge_plan.MergePreview(many)

    monkeypatch.setattr(merge_plan, "merge_preview", merge_preview)

    async def step(driver: pilot.Pilot[Any], dialog: modals.MergeModal) -> None:
        scroll = dialog.query_one("#merge-scroll")
        assert scroll.scroll_y == 0 and scroll.max_scroll_y > 0
        dialog.query(widgets.Input).last().focus()
        await driver.pause()
        assert scroll.scroll_y > 0
        for button in dialog.query(widgets.Button):
            assert dialog.region.contains_region(button.region)
        await driver.press("escape")

    assert _in_dialog(tmp_path, step, size=(100, 24)) == [None]


@pytest.mark.parametrize("close", ["escape", "enter", "click"])
def test_a_merge_that_cannot_happen_says_why_and_offers_no_merge(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, close: str
) -> None:
    """The dialog asked `Merge session ID?` and gave the reason after the click."""
    monkeypatch.chdir(tmp_path)
    titles_env._run(tmp_path)
    titles_env._conflict(tmp_path)
    refusal = titles_env._preview(tmp_path).refusal
    assert refusal is not None

    async def step(driver: pilot.Pilot[Any], dialog: modals.MergeModal) -> None:
        said = str(dialog.query_one("#merge-scroll > Static", widgets.Static).content)
        assert said == f"Session {titles_env.SID} cannot be merged\n\n" + spawn.capture_message(
            refusal
        )
        assert _labels(dialog) == _values(dialog) == []
        (cancel,) = dialog.query(widgets.Button)
        assert (cancel.id, str(cancel.label), cancel.has_focus) == ("no", "Cancel (n)", True)
        await (driver.click("#no") if close == "click" else driver.press(close))

    assert _in_dialog(tmp_path, step) == [None]


def test_a_session_without_a_branch_says_once_that_it_cannot_be_merged(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reason under the title began with `REFUSING: `, which the title had said."""
    monkeypatch.chdir(tmp_path)
    titles_env._run(tmp_path)
    titles_env._no_branch(tmp_path)

    async def step(driver: pilot.Pilot[Any], dialog: modals.MergeModal) -> None:
        said = str(dialog.query_one("#merge-scroll > Static", widgets.Static).content)
        assert said == (
            f"Session {titles_env.SID} cannot be merged\n\n"
            "this session has no branch to merge (this session recorded no commits)."
        )
        await driver.press("escape")

    assert _in_dialog(tmp_path, step) == [None]
