# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The footer on a narrow terminal shows whole key hints; the menus keep the rest.

Textual's footer clipped the row at the right edge, so 80 columns ended in a cut hint.
"""

from __future__ import annotations

import asyncio
import json
import pathlib
import subprocess

from textual import widgets
from textual.widgets._footer import FooterKey

from agent6.ui.tui import app, conversation, dashboard, home
from tests.tui import waits


def _row(view: app.Agent6TUI | home.Agent6HomeApp) -> str:
    """Return the drawn bottom row, empty before the screen's first frame."""
    strips = view.screen._compositor.render_strips()
    return strips[-1].text if strips else ""


def _footer_seen(
    view: app.Agent6TUI | home.Agent6HomeApp, name: str
) -> tuple[str, list[str], list[str]]:
    """Return a view's drawn footer row, its shown hints and its left-out hints."""
    footer = view.screen.query_one(widgets.Footer)
    row = _row(view)
    assert footer.virtual_size.width <= footer.size.width, f"{name}: the footer runs past {row!r}"
    hints = [k for k in footer.query_children(FooterKey) if not k.has_class("-command-palette")]
    shown = [f"{k.key_display} {k.description}" for k in hints if k.display]
    left_out = [f"{k.key_display} {k.description}" for k in hints if not k.display]
    assert hints[: len(shown)] == [k for k in hints if k.display], f"{name}: {shown} {left_out}"
    for hint in shown:
        assert hint in row, f"{name}: {hint!r} is cut in {row!r}"
    return row, shown, left_out


def test_every_footer_shows_whole_hints_at_80_columns(tmp_path: pathlib.Path) -> None:
    """A hint that does not fit is left out, the rightmost first, so no footer ends cut."""
    run = tmp_path / "sessions" / "runs" / "narrow-run-AAAAAA"
    run.mkdir(parents=True)
    (run / "logs.jsonl").write_text(
        json.dumps(
            {"type": "session.start", "session_id": run.name, "mode": "run", "user_task": "t"}
        )
        + "\n",
        encoding="utf-8",
    )
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)  # Files needs a work tree
    left_out: dict[str, list[str]] = {}

    async def hub_views() -> None:
        hub = home.Agent6HomeApp(tmp_path, repo)
        async with hub.run_test(size=(80, 24)) as pilot:
            await waits.mounted(pilot, home.HomeScreen)
            for key in ("", "l", "c", "F", "M", "v"):
                if key:
                    await pilot.press(key)
                    await waits.wait_for(
                        pilot, lambda: not isinstance(hub.screen, home.HomeScreen), key
                    )
                await waits.wait_for(
                    pilot,
                    lambda: "palette" in _row(hub),
                    "the footer",
                )
                left_out[type(hub.screen).__name__] = _footer_seen(hub, key or "hub")[2]
                if key:
                    await pilot.press("escape")
                    await waits.mounted(pilot, home.HomeScreen)

    async def run_views() -> None:
        view = app.Agent6TUI(run)
        async with view.run_test(size=(80, 24)) as pilot:
            for kind in (conversation.ConversationScreen, dashboard.DashboardScreen):
                if kind is dashboard.DashboardScreen:
                    await pilot.press("ctrl+d")
                await waits.mounted(pilot, kind)
                await waits.wait_for(
                    pilot,
                    lambda: "palette" in _row(view),
                    "the footer",
                )
                left_out[kind.__name__] = _footer_seen(view, kind.__name__)[2]

    asyncio.run(hub_views())
    asyncio.run(run_views())
    assert len(left_out) == 8, left_out
    assert left_out["ConversationScreen"], "nothing left out: the pin is moot"


def _hub_with_a_group(a6: pathlib.Path) -> None:
    start = {"type": "session.start", "mode": "run", "user_task": "t"}
    for name, manifest in (
        ("plain-run-AAAAAA", {"mode": "run"}),
        ("fan", {"mode": "run"}),
        ("fan-l1", {"mode": "run", "parallel": {"group": "fan", "number": 1, "parent": "fan"}}),
    ):
        d = a6 / "sessions" / "runs" / name
        d.mkdir(parents=True)
        (d / "logs.jsonl").write_text(json.dumps(start) + "\n", encoding="utf-8")
        (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_the_hub_footer_shows_children_only_on_a_group_and_keeps_logs_and_refresh_off_it(
    tmp_path: pathlib.Path,
) -> None:
    """Children, View logs and Refresh stay in the menus, so the row actions fit at 100 columns."""
    a6 = tmp_path / ".agent6"
    _hub_with_a_group(a6)

    async def scenario() -> None:
        hub = home.Agent6HomeApp(a6, tmp_path)
        async with hub.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            screen = hub.screen
            assert isinstance(screen, home.HomeScreen)
            table = screen.query_one("#sessions", widgets.DataTable)

            async def select(name: str) -> None:
                runs = screen._runs
                table.move_cursor(row=[rd.name for rd in runs].index(name))
                await pilot.pause()
                await pilot.pause()

            await select("plain-run-AAAAAA")
            keys = screen.active_bindings
            assert "space" not in keys
            assert keys["l"].binding.show is False and keys["r"].binding.show is False
            await select("fan")
            keys = screen.active_bindings
            assert "space" in keys and keys["space"].enabled

    asyncio.run(scenario())


def test_the_hub_footer_names_the_enter_action_of_its_focused_table(tmp_path: pathlib.Path) -> None:
    """The table's own unshown Enter binding masked the hub's, so the footer named no Open.

    Enter still opens the selected run.
    """
    a6 = tmp_path / ".agent6"
    _hub_with_a_group(a6)

    async def scenario() -> pathlib.Path | None:
        hub = home.Agent6HomeApp(a6, tmp_path)
        async with hub.run_test(size=(160, 30)) as pilot:
            screen = await waits.mounted(pilot, home.HomeScreen)
            assert screen.query_one("#sessions", widgets.DataTable).has_focus
            await waits.wait_for(pilot, lambda: "palette" in _row(hub), "the footer")
            shown = _footer_seen(hub, "hub")[1]
            assert [h for h in shown if h.endswith(" Open")], shown
            await pilot.press("enter")
            await pilot.pause()
        assert isinstance(hub.return_value, pathlib.Path)
        return hub.return_value

    opened = asyncio.run(scenario())
    assert opened is not None and opened.parent.parent == a6 / "sessions"
