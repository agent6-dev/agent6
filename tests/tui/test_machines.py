# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for the `agent6 tui` Machines page."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import os
import pathlib
import shutil
from collections.abc import AsyncGenerator, Callable
from typing import override

import pytest
from textual import app as textual_app
from textual import widgets
from textual.widgets._footer import FooterKey

from agent6 import paths
from agent6.app.machine import listing
from agent6.machine import journal as machine_journal
from agent6.machine import schema, semantics
from agent6.sessions import process
from agent6.ui import notify, spawn
from agent6.ui.tui import composer, modals
from agent6.ui.tui import machines as machmod
from agent6.ui.tui import prompts as tui_prompts
from agent6.viewmodel.machine import logs as machine_logs
from agent6.viewmodel.machine import state as machine_state
from tests.tui import waits
from tests.unit.test_git_history import _git

# A no-I/O machine that reaches a terminal at once, so `machine run` finishes with no model or jail.
TINY = """
machine = "tiny"
version = 1
initial = "route"

[budget]
max_transitions = 10

[vars.code]
n = { type = "int", default = 0 }

[states.route]
kind = "branch"
when = [
  { if = "n == 0", goto = "done" },
  { else = true, goto = "done" },
]

[states.done]
kind = "terminal"
status = "ok"
reason = "routed"
"""

WAITER = """
machine = "waiter-demo"
version = 1
initial = "poll"

[budget]
max_usd = 1.0
max_transitions = 100

[vars.operator]
secs = { type = "int", value = 3600 }

[states.poll]
kind = "wait"
delay_s = "{{ secs }}"
on = { tick = "done", signal = "woken" }

[states.done]
kind = "terminal"
status = "ok"
reason = "ticked"

[states.woken]
kind = "terminal"
status = "ok"
reason = "signalled"
"""


def _write(path: pathlib.Path, body: str = WAITER) -> pathlib.Path:
    path.write_text(body, encoding="utf-8")
    return path


def test_machine_files_cwd_and_subdir(tmp_path: pathlib.Path) -> None:
    _write(tmp_path / "a.asm.toml")
    (tmp_path / "machines").mkdir()
    _write(tmp_path / "machines" / "b.asm.toml")
    (tmp_path / "not-a-machine.toml").write_text("x = 1\n", encoding="utf-8")
    names = {p.name for p in machine_state.machine_files(tmp_path)}
    assert names == {"a.asm.toml", "b.asm.toml"}


def test_machine_detail_text_parses_a_valid_machine(tmp_path: pathlib.Path) -> None:
    text = machmod.machine_detail_text(_write(tmp_path / "m.asm.toml"))
    assert "machine: waiter-demo" in text
    assert "initial: poll" in text
    # Named for what it ran: this view checks semantics, not the script bundle.
    assert "semantics: OK" in text
    assert "graph (mermaid):" in text
    # States read as the user's kind word, matching the watch screen and web, not the class name.
    assert "poll  (wait)" in text and "done  (terminal)" in text
    assert "State)" not in text


def test_machine_detail_text_reports_a_bad_file(tmp_path: pathlib.Path) -> None:
    bad = tmp_path / "bad.asm.toml"
    bad.write_text("this is not = valid [[[\n", encoding="utf-8")
    assert "failed to load bad.asm.toml" in machmod.machine_detail_text(bad)


async def _spawn_settled(app: textual_app.App[None]) -> None:
    """Wait for a spawn worker.

    One that hands its draft to `app.exit` cancels the worker group on the way out, so its
    completion reads as cancelled.
    """
    from textual.worker import WorkerCancelled

    with contextlib.suppress(WorkerCancelled):
        await app.workers.wait_for_complete()


class _Host(textual_app.App[None]):
    def __init__(self, repo_cwd: pathlib.Path) -> None:
        super().__init__()
        self._repo = repo_cwd

    def on_mount(self) -> None:
        self.push_screen(machmod.MachinesScreen(self._repo / ".agent6", self._repo))


def test_machines_menu_items_all_resolve(tmp_path: pathlib.Path) -> None:
    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachinesScreen)
            for menu in screen.MENUS:
                for item in menu.items:
                    resolved = getattr(screen, f"action_{item.action}", None) or getattr(
                        app, f"action_{item.action}", None
                    )
                    assert resolved is not None, f"no handler for {item.action}"

    asyncio.run(scenario())


def test_row_actions_are_dimmed_on_an_empty_machines_page(tmp_path: pathlib.Path) -> None:
    """View, Run and Watch need a row; with none they refuse instead of silently doing nothing."""

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachinesScreen)
            # None greys the key; False would hide it, reading as a missing capability.
            assert [screen.check_action(a, ()) for a in ("view", "run", "watch")] == [
                None,
                None,
                None,
            ]
            assert screen.check_action("create", ()) is True

    asyncio.run(scenario())


def test_watch_is_dimmed_for_an_authored_machine_that_has_not_run(tmp_path: pathlib.Path) -> None:
    """Watch is not offered for a file-only row.

    It attaches to an instance; offered, it created an empty instance dir and a stopped machine.
    """
    _write(tmp_path / "tiny.asm.toml", TINY)

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachinesScreen)
            assert screen.check_action("watch", ()) is None
            await pilot.press("w")
            await pilot.pause()
            assert isinstance(app.screen, machmod.MachinesScreen)
            assert not (tmp_path / ".agent6" / "machines" / "tiny").exists()

    asyncio.run(scenario())


def test_watch_screen_carries_the_menu_bar_and_its_items_resolve(
    tmp_path: pathlib.Path, monkeypatch: object
) -> None:
    """The watch screen has every screen's chrome, and every menu item resolves to an action."""
    from agent6.machine import semantics
    from agent6.ui.tui import menubar

    monkeypatch.chdir(tmp_path)  # pyrefly: ignore[missing-attribute]
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    spec = semantics.load_machine(f)
    instance = tmp_path / "instance"
    instance.mkdir()

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachineWatchScreen)
            assert screen.query(menubar.MenuBar) and screen.query(widgets.Footer)
            for menu in screen.MENUS:
                for item in menu.items:
                    assert getattr(screen, f"action_{item.action}", None) or getattr(
                        app, f"action_{item.action}", None
                    ), f"no handler for {item.action}"
            await pilot.press("question_mark")
            page = await waits.mounted(pilot, menubar.HelpScreen)
            await pilot.pause()
            assert (
                page._compositor.render_strips()[0].text.strip() == "agent6 machine: keys & actions"
            )

    asyncio.run(scenario())


def test_watch_screen_shows_states_transitions_and_end(
    tmp_path: pathlib.Path, monkeypatch: object
) -> None:
    """The watch screen renders the state overview, the log transition and the ended status."""
    from agent6.machine import semantics
    from agent6.ui.cli import entry

    monkeypatch.chdir(tmp_path)  # pyrefly: ignore[missing-attribute]
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    assert entry.main(["machine", "run", str(f)]) == 0
    instance = paths.state_dir(tmp_path) / "machines" / "tiny"
    spec = semantics.load_machine(f)

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            for _ in range(3):  # let a poll or two run
                await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachineWatchScreen)
            table = screen.query_one("#mw-states", widgets.DataTable)
            assert table.row_count == len(spec.states)
            assert table.get_cell("done", "mark") == "▸"  # current (terminal) state
            assert table.get_cell("route", "mark") == "·"  # visited

            log = screen.query_one("#mw-log", widgets.RichLog)
            assert len(log.lines) >= 1  # the route->done transition was logged

    asyncio.run(scenario())


def test_watch_screen_does_not_reannounce_a_stale_end(
    tmp_path: pathlib.Path, monkeypatch: object
) -> None:
    """Reviewing a machine that finished long ago pops no toast or desktop notification.

    The end flag seeds from the fold that seeds notification history; a machine ending while
    watched still announces.
    """
    from agent6.machine import semantics
    from agent6.ui.cli import entry

    monkeypatch.chdir(tmp_path)  # pyrefly: ignore[missing-attribute]
    fired: list[tuple[str, str]] = []

    def fake_notify(title: str, body: str) -> None:
        fired.append((title, body))

    monkeypatch.setattr(notify, "desktop_notify", fake_notify)  # pyrefly: ignore[missing-attribute]
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    assert entry.main(["machine", "run", str(f)]) == 0
    instance = paths.state_dir(tmp_path) / "machines" / "tiny"
    spec = semantics.load_machine(f)

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            for _ in range(4):  # let a few polls run
                await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachineWatchScreen)
            assert screen._end_notified is True
            assert fired == []  # no desktop notification for the day-old end
            notes = [n.message for n in app._notifications]
            assert not any(m == "ok" or m.endswith(" ok") for m in notes), notes

    asyncio.run(scenario())


def test_watch_screen_disables_steer_and_message_when_ended(
    tmp_path: pathlib.Path, monkeypatch: object
) -> None:
    """An ended machine takes no input: Steer and Message dim and their actions are no-ops."""
    from agent6.machine import semantics
    from agent6.ui.cli import entry

    monkeypatch.chdir(tmp_path)  # pyrefly: ignore[missing-attribute]
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    assert entry.main(["machine", "run", str(f)]) == 0
    instance = paths.state_dir(tmp_path) / "machines" / "tiny"
    spec = semantics.load_machine(f)
    # A per-state dir so _current_state_dir() resolves: the dead dir a steer would hit.
    state = instance / "states" / "0000-route"
    state.mkdir(parents=True)
    (state / "logs.jsonl").write_text("", encoding="utf-8")

    class _WatchHost(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _WatchHost()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            for _ in range(3):  # let a poll set _ended
                await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachineWatchScreen)
            assert screen._ended
            assert screen.check_action("steer", ()) is None
            assert screen.check_action("poke", ()) is None
            screen.action_steer()  # no-op when ended
            await pilot.pause()
            assert not (state / "steer.request").exists()  # nothing dropped in the dead dir
            screen.action_poke()  # a direct call: the action itself answers
            await pilot.pause()
            toasts = [(n.message, n.severity) for n in app._notifications]
            # The CLI's refusal, word for word.
            assert (
                machine_state.machine_verb_refusal(instance, "tiny", "poke"),
                "warning",
            ) in toasts, toasts

    asyncio.run(scenario())


def test_watch_screen_suppresses_phantom_thinking_on_an_ended_machine(
    tmp_path: pathlib.Path, monkeypatch: object
) -> None:
    """An ended machine's log ending on a model.call renders no live thinking line."""
    from agent6.machine import semantics
    from agent6.ui.cli import entry

    monkeypatch.chdir(tmp_path)  # pyrefly: ignore[missing-attribute]
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    assert entry.main(["machine", "run", str(f)]) == 0  # terminates at once -> ended
    instance = paths.state_dir(tmp_path) / "machines" / "tiny"
    spec = semantics.load_machine(f)
    state = instance / "states" / "0000-route"
    state.mkdir(parents=True)
    (state / "logs.jsonl").write_text(
        '{"type": "model.call", "actor": "worker", "model": "kimi"}\n', encoding="utf-8"
    )

    class _WatchHost(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _WatchHost()
        async with app.run_test(size=(120, 40)) as pilot:
            for _ in range(4):
                await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachineWatchScreen)
            assert screen._ended
            log = screen.query_one("#mw-log", widgets.RichLog)
            assert not any("effort" in strip.text for strip in log.lines)

    asyncio.run(scenario())


def test_discrete_log_line_renders_tool_events_only() -> None:
    # The journal fold is covered in test_viewmodel_machine_state; this is the TUI helper.

    # A tool call renders compactly; a thinking delta is not a discrete line.
    assert machmod._discrete_log_line({"type": "role.effort_delta", "text": "hm"}) is None
    line = machmod._discrete_log_line(
        {"type": "tool.call", "name": "grep", "args_preview": {"q": "x"}}
    )
    assert line is not None and line.plain.startswith("  → grep ")
    # The verdict goes through tool_result_ok, never bool(): "False" is not a green tick.
    bad = machmod._discrete_log_line({"type": "tool.result", "ok": "False", "summary": "boom"})
    assert bad is not None and "✗" in bad.plain
    good = machmod._discrete_log_line({"type": "tool.result", "ok": "True", "summary": "fine"})
    assert good is not None and "✓" in good.plain


def test_create_opens_dashboard_on_the_draft(tmp_path: pathlib.Path, monkeypatch: object) -> None:
    """Creating a machine spawns `machine create`, locates the draft and hands it to the dashboard.

    The machine is watchable live, not fire-and-forget.
    """
    draft = tmp_path / "draft"
    draft.mkdir()

    def _fake_locate(*_a: object, **_k: object) -> tuple[pathlib.Path, str]:
        return draft, ""

    monkeypatch.setattr(spawn, "spawn_and_locate", _fake_locate)  # pyrefly: ignore[missing-attribute]

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachinesScreen)
            screen._on_create("make a greeter")
            await _spawn_settled(app)
            await pilot.pause()
        assert app.return_value == draft  # handed the draft to the dashboard

    asyncio.run(scenario())


def test_create_spawns_off_the_ui_thread(tmp_path: pathlib.Path, monkeypatch: object) -> None:
    """The create spawns run off the event loop, so the TUI does not freeze for the locate.

    The handler returns at once; the spawn's answer lands from a worker thread.
    """
    import threading

    draft = tmp_path / "draft"
    draft.mkdir()
    entered = threading.Event()
    gate = threading.Event()
    ran_on: list[int] = []

    def _slow_locate(*_a: object, **_k: object) -> tuple[pathlib.Path | None, str]:
        ran_on.append(threading.get_ident())
        entered.set()
        if not gate.wait(timeout=5.0):
            return None, "the test never released the spawn"
        return draft, ""

    monkeypatch.setattr(spawn, "spawn_and_locate", _slow_locate)  # pyrefly: ignore[missing-attribute]

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachinesScreen)
            screen._on_create("make a greeter")
            await pilot.pause()  # the worker starts from the loop
            assert entered.wait(2.0), "the spawn never ran"
            # The loop runs this line while the locate blocks on another thread.
            assert ran_on != [threading.get_ident()], "the spawn ran on the event loop"
            gate.set()
            await _spawn_settled(app)
            await pilot.pause()
        assert app.return_value == draft

    asyncio.run(scenario())


def test_machines_page_lists_and_views(tmp_path: pathlib.Path) -> None:
    _write(tmp_path / "m.asm.toml")

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachinesScreen)
            table = screen.query_one("#machines", widgets.DataTable)
            assert table.row_count == 1
            table.focus()
            table.move_cursor(row=0)
            await pilot.press("v")  # view -> parsed detail screen
            await pilot.pause()
            assert isinstance(app.screen, machmod.MachineDetailScreen)

    asyncio.run(scenario())


def test_machines_page_title_counts_or_names_the_empty_case(tmp_path: pathlib.Path) -> None:
    """An empty machines table says so, and the title carries the count, like the hub's."""

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            assert app.sub_title.endswith("· no machines yet (c creates one)")
            _write(tmp_path / "m.asm.toml")
            screen = app.screen
            assert isinstance(screen, machmod.MachinesScreen)
            screen.action_refresh()
            await pilot.pause()
            assert app.sub_title.endswith("· 1 machine")

    asyncio.run(scenario())


def test_machines_menu_bar_dispatches_an_item(tmp_path: pathlib.Path) -> None:
    """Selecting an item from the menu bar runs its action, not only the key binding."""
    from agent6.ui.tui import menubar

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachinesScreen)
            screen.query_one(menubar.MenuBar).open("m")  # the "Machines" menu
            await pilot.pause()
            dd = next(iter(screen.query(menubar._Dropdown)))
            idx = next(
                i for i in range(dd.option_count) if dd.get_option_at_index(i).id == "create"
            )
            dd.highlighted = idx
            await pilot.press("enter")
            await pilot.pause()
            assert isinstance(app.screen, machmod.CreateMachineModal)  # the menu actually fired

    asyncio.run(scenario())


def test_machine_run_confirms_then_spawns(tmp_path: pathlib.Path, monkeypatch: object) -> None:
    path = _write(tmp_path / "m.asm.toml")
    captured: list[list[str]] = []

    def _fake_spawn(argv: list[str], cwd: pathlib.Path, **_k: object) -> str:
        captured.append(list(argv))
        return ""

    monkeypatch.setattr(spawn, "spawn_and_confirm", _fake_spawn)  # pyrefly: ignore[missing-attribute]

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            table = app.screen.query_one("#machines", widgets.DataTable)
            table.focus()
            table.move_cursor(row=0)
            await pilot.press("R")  # run -> confirm modal (r refreshes, as everywhere)
            await pilot.pause()
            assert isinstance(app.screen, modals.ConfirmModal)
            await pilot.press("left", "enter")  # confirm
            await app.workers.wait_for_complete()
            assert captured and captured[-1][-3:] == ["machine", "run", str(path)]

    asyncio.run(scenario())


@pytest.mark.parametrize("status", ["stopped", "dead"])
def test_a_machine_without_a_worker_offers_resume_and_confirms_restart(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    path = _write(tmp_path / "renamed.asm.toml")
    instance = tmp_path / ".agent6" / "machines" / "waiter-demo"
    instance.mkdir(parents=True)
    _write(instance / "machine.asm.toml")
    (instance / "journal.jsonl").write_text(
        '{"type":"machine.begin","machine":"waiter-demo","version":1,"ts":"t"}\n'
    )
    if status == "dead":
        (instance / "worker.pid").write_text("999999999\nturn", encoding="utf-8")
    captured: list[list[str]] = []

    def record(argv: list[str], *_a: object, **_k: object) -> str:
        captured.append(argv)
        return "REFUSING: cannot restart. Keep it (`git merge agent6/machine-waiter-demo`)."

    monkeypatch.setattr(spawn, "spawn_and_confirm", record)

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test(size=(130, 35)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachinesScreen)
            table = screen.query_one("#machines", widgets.DataTable)
            assert str(table.get_row_at(0)[1]) == status
            assert [a for a in ("run", "resume", "restart") if screen.check_action(a, ())] == [
                "resume",
                "restart",
            ]
            await pilot.press("S")
            confirm = await waits.mounted(pilot, modals.ConfirmModal)
            assert confirm.query_one("#no").has_focus
            assert "archive" in confirm._body.lower()
            await pilot.press("escape")
            assert not captured
            await waits.mounted(pilot, machmod.MachinesScreen)
            await pilot.press("S")
            await waits.mounted(pilot, modals.ConfirmModal)
            await pilot.press("left", "enter")
            await app.workers.wait_for_complete()
            await waits.mounted(pilot, modals.TextModal)
            assert "git merge" in app.screen.query_one("#text-view", widgets.TextArea).text
            await pilot.press("escape")
            assert app.screen is screen
            assert [argv[-4:] for argv in captured] == [["machine", "run", str(path), "--restart"]]

    asyncio.run(scenario())


def test_the_list_shows_a_machine_started_while_another_screen_was_open(
    tmp_path: pathlib.Path,
) -> None:
    """Back from a started machine's watch, its row still read as never run and offered Run.

    The rows were read when the page opened and at Refresh alone; the reload keeps the cursor
    on the machine it was on.
    """
    _write(tmp_path / "tiny.asm.toml", TINY)
    _write(tmp_path / "waiter.asm.toml")

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test(size=(130, 35)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachinesScreen)
            table = screen.query_one("#machines", widgets.DataTable)
            table.move_cursor(row=[row.name for row in screen._machines].index("waiter-demo"))
            await pilot.pause()
            assert screen.check_action("run", ()) is True
            instance = tmp_path / ".agent6" / "machines" / "waiter-demo"
            instance.mkdir(parents=True)
            _write(instance / "machine.asm.toml")
            (instance / "journal.jsonl").write_text(
                '{"type":"machine.begin","machine":"waiter-demo","version":1,"ts":"t"}\n'
            )
            await pilot.press("v")
            await waits.mounted(pilot, machmod.MachineDetailScreen)
            await pilot.press("escape")
            await pilot.pause()
            assert app.screen is screen
            selected = screen._selected_row()
            assert selected is not None and selected.name == "waiter-demo"
            assert [a for a in ("run", "resume", "restart") if screen.check_action(a, ())] == [
                "resume",
                "restart",
            ]

    asyncio.run(scenario())


def test_the_list_shows_a_machine_started_elsewhere_without_a_key(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A machine started in another terminal kept its old row, and the footer its Run, until `r`.

    A list that empties highlights no row, so only the reload itself repaints the footer then.
    """
    monkeypatch.setattr(machmod, "_LIST_POLL_S", 0.2)
    _write(tmp_path / "waiter.asm.toml")

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test(size=(130, 35)) as pilot:
            screen = await waits.mounted(pilot, machmod.MachinesScreen)
            table = screen.query_one("#machines", widgets.DataTable)

            def status() -> str:
                return str(table.get_row_at(0)[1])

            def starts() -> list[str]:
                return [a for a in ("run", "resume", "restart") if screen.check_action(a, ())]

            def footer() -> list[str]:
                shown = [key.action for key in screen.query(FooterKey)]
                return [a for a in ("run", "resume", "restart") if a in shown]

            await waits.wait_for(pilot, lambda: footer() == ["run"], "the footer's Run")
            assert (status(), starts()) == ("-", ["run"])
            instance = tmp_path / ".agent6" / "machines" / "waiter-demo"
            instance.mkdir(parents=True)
            _write(instance / "machine.asm.toml")
            (instance / "journal.jsonl").write_text(
                '{"type":"machine.begin","machine":"waiter-demo","version":1,"ts":"t"}\n'
            )
            await waits.wait_for(pilot, lambda: status() != "-", "the started machine's status")
            assert starts() == ["resume", "restart"]
            await waits.wait_for(
                pilot, lambda: footer() == ["resume", "restart"], "the footer's Resume and Restart"
            )
            shutil.rmtree(instance)
            (tmp_path / "waiter.asm.toml").unlink()
            await waits.wait_for(pilot, lambda: not table.row_count, "the empty list")
            await waits.wait_for(pilot, lambda: footer() == ["run"], "the footer of an empty list")

    asyncio.run(scenario())


def _count_reads(monkeypatch: pytest.MonkeyPatch) -> list[pathlib.Path]:
    """Poll the list every 0.2 s and return a list that grows by one with each read of its rows."""
    monkeypatch.setattr(machmod, "_LIST_POLL_S", 0.2)
    reads: list[pathlib.Path] = []
    machine_rows = listing.machine_rows

    def counted(
        cwd: pathlib.Path, state_dir: pathlib.Path, config_paths: tuple[pathlib.Path, ...]
    ) -> list[listing.MachineRow]:
        reads.append(cwd)
        return machine_rows(cwd, state_dir, config_paths)

    monkeypatch.setattr(listing, "machine_rows", counted)
    return reads


def test_a_poll_keeps_the_cursor_on_the_second_unparsable_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both files are named `-`, so a cursor kept by name alone moved to the first."""
    reads = _count_reads(monkeypatch)
    for name in ("a", "b"):
        _write(tmp_path / f"{name}.asm.toml", "not a machine")

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test(size=(130, 35)) as pilot:
            screen = await waits.mounted(pilot, machmod.MachinesScreen)
            assert [row.name for row in screen._machines] == ["-", "-"]
            screen.query_one("#machines", widgets.DataTable).move_cursor(row=1)
            before = len(reads)
            await waits.wait_for(pilot, lambda: len(reads) >= before + 2, "two polls")
            selected = screen._selected_row()
            assert selected is not None and selected.file == tmp_path / "b.asm.toml"

    asyncio.run(scenario())


def test_the_list_does_not_refill_under_a_dialog(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rebuild under the open confirm would shift the rows; the polls resume after it."""
    reads = _count_reads(monkeypatch)
    _write(tmp_path / "waiter.asm.toml")

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test(size=(130, 35)) as pilot:
            screen = await waits.mounted(pilot, machmod.MachinesScreen)
            screen.query_one("#machines", widgets.DataTable).focus()
            await pilot.press("R")
            await waits.mounted(pilot, modals.ConfirmModal)
            before = len(reads)
            await pilot.pause(1.0)
            assert len(reads) == before
            await pilot.press("escape")
            # The return itself reads the rows once.
            await waits.wait_for(pilot, lambda: len(reads) >= before + 2, "a poll after it")

    asyncio.run(scenario())


def test_machine_run_refusal_notifies_and_skips_watch(
    tmp_path: pathlib.Path, monkeypatch: object
) -> None:
    """A `machine run` refusal surfaces as an error notification, not a watch screen on nothing."""
    _write(tmp_path / "m.asm.toml")

    def _fake_spawn(argv: list[str], cwd: pathlib.Path, **_k: object) -> str:
        return "agent6 machine exited (1) before starting:\nERROR: lock held"

    monkeypatch.setattr(spawn, "spawn_and_confirm", _fake_spawn)  # pyrefly: ignore[missing-attribute]

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            table = app.screen.query_one("#machines", widgets.DataTable)
            table.focus()
            table.move_cursor(row=0)
            await pilot.press("R")
            await pilot.pause()
            await pilot.press("left", "enter")  # confirm the run
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert not isinstance(app.screen, machmod.MachineWatchScreen)  # no watch on nothing
            notes = [n.message for n in app._notifications]
            assert any("lock held" in n for n in notes)

    asyncio.run(scenario())


def test_watch_screen_survives_corrupt_journal(tmp_path: pathlib.Path) -> None:
    """A corrupt journal line does not crash the watch screen.

    The header shows the corruption and polling continues.
    """
    from agent6.machine import semantics

    f = _write(tmp_path / "m.asm.toml", TINY)
    spec = semantics.load_machine(f)
    instance = tmp_path / ".agent6" / "machines" / "tiny"
    instance.mkdir(parents=True)
    (instance / "journal.jsonl").write_text('{"type": "step", "bogus": 1}\n', encoding="utf-8")

    class _WatchHost(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _WatchHost()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            for _ in range(3):
                await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachineWatchScreen)  # still alive, not crashed
            head = screen.query_one("#mw-head", widgets.Static)
            assert "journal unreadable" in str(head.render())

    asyncio.run(scenario())


def test_watch_screen_tolerates_torn_utf8_state_log(tmp_path: pathlib.Path) -> None:
    """A state log whose tail ends mid multibyte sequence renders its complete prefix.

    The writer flushes long lines in several syscalls; the torn tail is picked up once complete.
    """
    import json

    from agent6.machine import semantics

    f = _write(tmp_path / "m.asm.toml", TINY)
    spec = semantics.load_machine(f)
    instance = tmp_path / ".agent6" / "machines" / "tiny"
    state = instance / "states" / "0000-route"
    state.mkdir(parents=True)
    (instance / "journal.jsonl").write_text("", encoding="utf-8")
    full = json.dumps({"type": "tool.call", "name": "café", "args_preview": {}}, ensure_ascii=False)
    raw = full.encode("utf-8")
    cut = raw.rindex(b"\xc3\xa9") + 1  # keep only the first byte of the é sequence
    (state / "logs.jsonl").write_bytes(
        json.dumps({"type": "tool.call", "name": "grep", "args_preview": {}}).encode()
        + b"\n"
        + raw[:cut]
    )

    class _WatchHost(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _WatchHost()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            for _ in range(3):
                await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachineWatchScreen)  # no UnicodeDecodeError crash
            log = screen.query_one("#mw-log", widgets.RichLog)
            assert any("grep" in line.text for line in log.lines)
            assert not any("café" in line.text for line in log.lines)  # torn line held back
            # Completing the line delivers it on a later poll.
            with (state / "logs.jsonl").open("ab") as fh:
                fh.write(raw[cut:] + b"\n")
            for _ in range(4):
                await pilot.pause()
            screen._poll()
            await pilot.pause()
            assert any("café" in line.text for line in log.lines)

    asyncio.run(scenario())


def test_machine_create_spawns_with_task(tmp_path: pathlib.Path, monkeypatch: object) -> None:
    """The create modal threads the typed task into `agent6 machine create <task>`."""
    captured: list[list[str]] = []
    draft = tmp_path / "d"
    draft.mkdir()

    def _fake_locate(argv: list[str], cwd: pathlib.Path, **_k: object) -> tuple[pathlib.Path, str]:
        captured.append(list(argv))
        return draft, ""

    monkeypatch.setattr(spawn, "spawn_and_locate", _fake_locate)  # pyrefly: ignore[missing-attribute]

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("c")  # create -> task modal
            await pilot.pause()
            assert isinstance(app.screen, machmod.CreateMachineModal)
            app.screen.query_one("#create-input", composer.SteerInput).load_text("nightly sweep")
            await pilot.press("enter")  # submit
            await _spawn_settled(app)
            assert captured and captured[-1][-3:] == ["create", "--", "nightly sweep"]

    asyncio.run(scenario())


def test_watch_screen_refuses_a_steer_no_state_would_read(
    tmp_path: pathlib.Path, monkeypatch: object
) -> None:
    """Steering a parked machine is refused with a reason, as the web refuses it.

    Its worker is gone and its newest state dir is a finished agent state, so nothing polls
    the marker; writing it reported success and dropped the course-correction.
    """
    from agent6.machine import semantics

    monkeypatch.chdir(tmp_path)  # pyrefly: ignore[missing-attribute]
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    spec = semantics.load_machine(f)
    instance = tmp_path / "machines" / "parked"
    instance.mkdir(parents=True)
    # A begun-but-not-ended journal: not `_ended`, and no worker.pid -> dead.
    (instance / "journal.jsonl").write_text(
        '{"kind": "machine.begin", "ts": "t", "machine": "tiny", "version": 1}\n',
        encoding="utf-8",
    )
    state = instance / "states" / "0001-work"
    state.mkdir(parents=True)
    (state / "logs.jsonl").write_text("", encoding="utf-8")

    class _WatchHost(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _WatchHost()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            for _ in range(3):
                await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachineWatchScreen)
            assert not screen._ended
            assert screen.check_action("steer", ()) is None
            screen.action_steer()
            await pilot.pause()
            assert not (state / "steer.request").exists()
            # A refusal is a warning, not a success-coloured toast.
            notes = app._notifications
            assert [n.severity for n in notes] == ["warning"]

    asyncio.run(scenario())


def test_watch_header_reads_a_corrupt_wait_as_waiting(tmp_path: pathlib.Path) -> None:
    """A corrupt pending-wait file counts as parked, so the watch header says "waiting"."""
    from agent6.machine import semantics

    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    spec = semantics.load_machine(f)
    instance = tmp_path / "machines" / "tiny"
    instance.mkdir(parents=True)
    (instance / "journal.jsonl").write_text("", encoding="utf-8")  # started, not ended
    (instance / "wait.json").write_text("{ not json", encoding="utf-8")
    (instance / "worker.pid").write_text("999999999\nturn", encoding="utf-8")  # dead

    class _WaitHost(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _WaitHost()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            for _ in range(3):
                await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachineWatchScreen)
            head = str(screen.query_one("#mw-head", widgets.Static).render())
            assert "waiting" in head
            assert "dead" not in head

    asyncio.run(scenario())


def test_watch_header_names_the_reason_and_when_a_parked_machine_wakes(
    tmp_path: pathlib.Path,
) -> None:
    """The header read "waiting · route" where the list read "waiting · no worker".

    Nothing said when the parked machine wakes; the header's second line says it, as `machine
    status` and the web page do.
    """
    from agent6.machine import journal as machine_journal
    from agent6.machine import semantics

    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    spec = semantics.load_machine(f)
    instance = tmp_path / "machines" / "tiny"
    instance.mkdir(parents=True)
    journal = machine_journal.MachineJournal(instance)
    journal.begin(machine="tiny", version=1)
    wait = machine_journal.PendingWait(state="route", wake_epoch=4102444800.0)
    journal.write_pending_wait(wait)
    (instance / "worker.pid").write_text("999999999\nturn", encoding="utf-8")  # dead

    class _WaitHost(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _WaitHost()
        async with app.run_test(size=(160, 40)) as pilot:
            await pilot.pause()
            for _ in range(3):
                await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachineWatchScreen)
            head = screen.query_one("#mw-head", widgets.Static)
            first, second = str(head.render()).splitlines()
            assert "waiting · no worker   current: route" in first
            assert second.startswith("parked in 'route' with no worker running (due at 2100-01-01")
            assert head.size.height == 2

    asyncio.run(scenario())


def test_watch_header_names_the_branch_that_holds_an_ended_machines_work(
    tmp_path: pathlib.Path,
) -> None:
    """Only the run's ending in the terminal named the branch and its merge command."""
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "seed")
    work = _git(tmp_path, "commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "work").strip()
    _git(tmp_path, "update-ref", "refs/heads/agent6/machine-pair", work)
    commits = PAIR.replace('kind = "agent"', 'kind = "agent"\nmode = "run"')
    spec = semantics.load_machine(_write(tmp_path / "pair.asm.toml", commits))
    instance = tmp_path / "machines" / "pair"
    journal = machine_journal.MachineJournal(instance)
    journal.ensure_dirs()
    journal.begin(machine="pair", version=1)
    end = machine_journal.MachineEnd(ts="t", status="ok", reason="r", state="done", transitions=2)
    journal.append(end)

    async def scenario() -> None:
        app = machmod._MachineWatchApp(instance, spec, tmp_path)
        async with app.run_test(size=(160, 40)) as pilot:
            screen = await waits.mounted(pilot, machmod.MachineWatchScreen)
            first, last = str(screen.query_one("#mw-head", widgets.Static).render()).splitlines()
            assert "ended: ok (r)" in first
            branch = "agent6/machine-pair"
            assert last == f"changes are on {branch}; merge with: `git merge {branch}`"

    asyncio.run(scenario())


def test_watch_footer_steer_key_follows_liveness(tmp_path: pathlib.Path) -> None:
    """The footer's Steer key follows steerability, refreshing when it flips.

    Refreshed only on the ended edge, a killed worker kept Steer lit for a machine nobody can steer.
    """
    import os

    from agent6.machine import semantics

    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    spec = semantics.load_machine(f)
    instance = tmp_path / "machines" / "tiny"
    instance.mkdir(parents=True)
    (instance / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    (instance / "journal.jsonl").write_text("", encoding="utf-8")  # started, not ended
    log = instance / "states" / "0000-route" / "logs.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text('{"type":"session.start","mode":"run","user_task":"t"}\n', encoding="utf-8")
    (log.parent / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    (instance / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")  # live

    class _LiveHost(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _LiveHost()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachineWatchScreen)
            assert screen.check_action("steer", ()) is True  # live: the key is real
            (instance / "worker.pid").write_text("999999999\nturn", encoding="utf-8")  # dies
            await waits.wait_for(
                pilot, lambda: screen.check_action("steer", ()) is None, "Steer to dim"
            )
            assert all(screen.check_action(a, ()) is None for a in ("steer", "poke", "stop"))

    asyncio.run(scenario())


def _blocked_machine(
    tmp_path: pathlib.Path, *, alive: bool, prompt: dict[str, object] | None = None
) -> tuple[pathlib.Path, schema.MachineSpec]:
    """A machine instance whose newest agent state is blocked on an unanswered prompt."""
    import json
    import os

    from agent6.machine import semantics

    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    spec = semantics.load_machine(f)
    instance = tmp_path / "machines" / "tiny"
    state = instance / "states" / "0000-route"
    state.mkdir(parents=True)
    instance.joinpath("machine.asm.toml").write_text(TINY, encoding="utf-8")
    instance.joinpath("journal.jsonl").write_text("", encoding="utf-8")  # started, not ended
    for owner in (instance, state):
        owner.joinpath("worker.pid").write_text(
            f"{os.getpid()}\nturn" if alive else "999999999\nturn", encoding="utf-8"
        )
    (state / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"})
        + "\n"
        + json.dumps(prompt or {"type": "approval.prompt", "id": "ap1", "prompt": "Allow rm -rf"})
        + "\n",
        encoding="utf-8",
    )
    return instance, spec


def test_watch_screen_offers_no_approval_on_a_dead_machine(tmp_path: pathlib.Path) -> None:
    """Allow/Deny is not offered over a machine nobody can answer.

    The fold keeps an unanswered prompt past a worker death, so the watch screen wrote the
    answer into a per-state dir whose loop has exited: the machine twin of the run views' gate.
    """
    instance, spec = _blocked_machine(tmp_path, alive=False)

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            for _ in range(4):  # let several polls run
                await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachineWatchScreen)
            assert not screen.query(composer.ApprovalRow), "docked a row on a dead machine"
            head = str(screen.query_one("#mw-head", widgets.Static).render())
            assert head.startswith("machine: tiny   dead   current: route "), head

    asyncio.run(scenario())


def test_watch_approval_follows_the_state_even_when_prompt_ids_repeat(
    tmp_path: pathlib.Path,
) -> None:
    """A machine approval lacked its sandbox and kept the first state's row on a reused id."""
    from agent6 import kinds
    from agent6.sessions import event_log, ipc_approvals, journal, journal_operator

    instance, spec = _blocked_machine(tmp_path, alive=True)

    def ask(name: str, isolation: str, network: str) -> pathlib.Path:
        state = instance / "states" / name
        state.mkdir(exist_ok=True)
        (state / "worker.pid").write_bytes((instance / "worker.pid").read_bytes())
        log = state / "logs.jsonl"
        log.unlink(missing_ok=True)
        events = event_log.EventSink(log)
        events.emit(journal.SessionStart(user_task="check", mode="run", execution_id=name))
        target = kinds.ExecutionTargetStamp(
            transport="local",
            host_root=tmp_path,
            command_root=tmp_path,
            user=None,
            home=None,
            environment=kinds.ExecutionEnvironmentPolicy(inherit=False, variable_names=()),
            controls=(
                kinds.EffectiveControl("sandbox.isolation", "auto", isolation, "", "agent6"),
                kinds.EffectiveControl("sandbox.network", "auto", network, "", "agent6"),
            ),
        )
        events.emit(journal.ExecutionTarget(target_id=name, execution_id=name, target=target))
        events.emit(
            journal_operator.ApprovalPrompt(
                id="ap1",
                prompt="Allow run_command: pwd",
                answers=ipc_approvals.SCOPE_ANSWERS,
                scope=ipc_approvals.COMMAND_SCOPE,
            )
        )
        return state

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _Host()
        ask("0000-route", "full", "session")
        async with app.run_test(size=(80, 24)) as pilot:
            screen = await waits.mounted(pilot, machmod.MachineWatchScreen)

            def lines() -> list[str]:
                return [strip.text.strip() for strip in screen._compositor.render_strips()]

            first = "runs under isolation full · network session"
            second = "runs unsandboxed on this machine · network host"
            await waits.wait_for(pilot, lambda: waits.answerable(screen), "the approval row")
            await pilot.pause()
            shown = lines()
            assert shown.count(first) == 1
            assert shown[shown.index("pwd") + 1] == first
            assert shown[shown.index(first) + 1].startswith("[y] allow")
            assert app.focused is screen.query_one("#mw-states")
            await waits.focus_answers(screen, pilot)
            state = ask("0001-next", "none", "host")
            await waits.wait_for(pilot, lambda: second in lines(), "the next state's sandbox")
            assert first not in lines() and lines().count(second) == 1
            assert not waits.holds_focus(screen)
            await waits.focus_answers(screen, pilot)
            await pilot.press("n")
            assert await waits.answer_written(state, pilot) == "no"
            assert await waits.row_gone(screen, pilot)
            assert second not in lines()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("pane", "key", "answer"),
    [
        ("#mw-states", "y", "yes"),
        ("#mw-log", "y", "yes"),
        ("#mw-states", "d", "session-deny"),
        ("#mw-log", "a", "session"),
    ],
)
def test_an_answer_key_answers_a_watch_approval_from_either_pane(
    tmp_path: pathlib.Path, pane: str, key: str, answer: str
) -> None:
    """The hint said "Press the answer key", and the keys acted only on a focused answer."""
    call: dict[str, object] = {"type": "model.call", "actor": "worker", "model": "m"}
    instance, spec = _blocked_machine(tmp_path, alive=True, prompt=call)
    state = instance / "states" / "0000-route"

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test(size=(120, 40)) as pilot:
            screen = await waits.mounted(pilot, machmod.MachineWatchScreen)
            states = screen.query_one("#mw-states")
            await waits.wait_for(pilot, lambda: app.focused is states, "the state table's focus")
            if pane == "#mw-log":
                await pilot.press("tab")
            with (state / "logs.jsonl").open("a", encoding="utf-8") as log:
                log.write(
                    '{"type":"approval.prompt","id":"ap1","prompt":"Allow rm -rf",'
                    '"answers":["yes","session","no","session-deny"]}\n'
                )
            await waits.wait_for(pilot, lambda: waits.answerable(screen), "the approval row")
            hint = screen.query_one(".answer-hint", widgets.Static)
            await waits.painted(pilot, hint, "(Press the answer key; or click an answer.)")
            assert app.focused is screen.query_one(pane)  # the arrival moved nothing
            await pilot.press(key)
            assert await waits.answer_written(state, pilot) == answer
            assert app.focused is states

    asyncio.run(scenario())


def test_a_second_press_reaches_no_answered_watch_approval(tmp_path: pathlib.Path) -> None:
    """The answered row stayed until the next poll: a double press read "from another surface"."""
    instance, spec = _blocked_machine(tmp_path, alive=True)
    state = instance / "states" / "0000-route"

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test(size=(120, 40)) as pilot:
            screen = await waits.mounted(pilot, machmod.MachineWatchScreen)
            await waits.wait_for(pilot, lambda: waits.answerable(screen), "the approval row")
            assert screen._poll_timer is not None
            screen._poll_timer.pause()  # the next poll would withdraw the row
            await pilot.press("y", "n")
            assert await waits.answer_written(state, pilot) == "yes"
            await pilot.pause()
            assert [n.message for n in app._notifications] == ["answered: allow"]
            assert await waits.row_gone(screen, pilot)

    asyncio.run(scenario())


def test_enter_grants_a_watch_approval_only_on_a_selected_answer(tmp_path: pathlib.Path) -> None:
    """Enter after the last answer must not grant the next approval."""
    instance, spec = _blocked_machine(tmp_path, alive=True)
    state = instance / "states" / "0000-route"

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test(size=(120, 40)) as pilot:
            screen = await waits.mounted(pilot, machmod.MachineWatchScreen)
            await waits.wait_for(pilot, lambda: waits.answerable(screen), "the approval row")
            await waits.focus_answers(screen, pilot)
            await pilot.press("y")
            assert await waits.answer_written(state, pilot) == "yes"
            with (state / "logs.jsonl").open("a", encoding="utf-8") as log:
                log.write('{"type":"approval.answer","id":"ap1","approved":true}\n')
                log.write('{"type":"approval.prompt","id":"ap2","prompt":"Next?"}\n')
            await waits.wait_for(pilot, lambda: screen._row_id == "ap2", "next approval")
            await pilot.pause()
            await pilot.press("enter")
            assert not (state / "approvals" / "ap2.answer").exists()
            assert app.focused is screen.query_one("#mw-states")
            await pilot.press("tab", "tab")
            assert waits.holds_focus(screen)
            await pilot.press("enter")
            assert await waits.answer_written(state, pilot, "ap2") == "yes"
            assert app.focused is screen.query_one("#mw-states")

    asyncio.run(scenario())


@pytest.mark.parametrize("key", ["s", "m"], ids=["steer", "message"])
def test_a_letter_typed_in_a_box_over_the_watch_screen_is_text(
    tmp_path: pathlib.Path, key: str
) -> None:
    """A `y` typed in the Steer or Message box never answers the approval docked behind it."""
    from agent6.machine import journal as machine_journal

    instance, spec = _blocked_machine(tmp_path, alive=True)
    state = instance / "states" / "0000-route"
    journal = machine_journal.MachineJournal(instance)
    if key == "m":  # Message opens on a wait; the approval docks once the machine moves on
        journal.write_pending_wait(machine_journal.PendingWait(state="route", wake_epoch=None))

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test(size=(120, 40)) as pilot:
            watch = await waits.mounted(pilot, machmod.MachineWatchScreen)
            await pilot.press(key)
            box = await waits.mounted(
                pilot, modals.SteerModal if key == "s" else modals.TextInputModal
            )
            journal.clear_pending_wait()
            await waits.wait_for(pilot, lambda: waits.answerable(watch), "the approval row")
            await pilot.press("y")
            await pilot.pause()
            field = box.focused
            assert isinstance(field, widgets.Input | widgets.TextArea)
            assert (field.value if isinstance(field, widgets.Input) else field.text) == "y"
            assert not (state / "approvals").exists()
            await pilot.press("escape")
            await waits.mounted(pilot, machmod.MachineWatchScreen)
            await pilot.press("y")
            assert await waits.answer_written(state, pilot) == "yes"

    asyncio.run(scenario())


def test_watch_screen_reopens_a_question_esc_kept_as_a_draft(tmp_path: pathlib.Path) -> None:
    """At 120x40: Esc keeps the draft in the agent state's dir; the Machine menu reopens it.

    Esc sent an empty answer per question, and the watch screen had no way back to the question.
    Its notice named the Session menu, which the watch screen does not have.
    """
    from agent6.sessions import ipc_questions

    question: dict[str, object] = {
        "type": "question.prompt",
        "id": "question-1",
        "questions": [{"question": "Which DB?", "options": ["pg", "sqlite"]}],
    }
    instance, spec = _blocked_machine(tmp_path, alive=True, prompt=question)
    state = instance / "states" / "0000-route"

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    def field(app: _Host) -> widgets.Input:
        return app.screen.query_one("#ans-0", widgets.Input)

    async def scenario() -> None:
        app = _Host()
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.mounted(pilot, machmod.MachineWatchScreen)
            watch = app.screen
            assert isinstance(watch, machmod.MachineWatchScreen)
            await waits.wait_for(
                pilot, lambda: bool(watch._execution_fold.state.questions), "waiting question"
            )
            watch.action_answer_question()
            await waits.mounted(pilot, modals.QuestionModal)
            field(app).value = "postgres"
            await pilot.press("escape")
            await waits.wait_for(
                pilot,
                lambda: isinstance(app.screen, machmod.MachineWatchScreen),
                "Esc to close the dialog",
            )
            assert ipc_questions.read_question_draft(state, "question-1", 1) == ("postgres",)
            assert not ipc_questions.question_answers_written(state, "question-1")
            notes = [n.message for n in app._notifications]
            assert "question-1 left unanswered; draft saved\nMachine menu: Answer a question" in (
                notes
            )
            watch = app.screen
            assert isinstance(watch, machmod.MachineWatchScreen)
            watch.action_answer_question()
            await waits.mounted(pilot, modals.QuestionModal)
            assert field(app).value == "postgres"

    asyncio.run(scenario())


def test_machines_page_lists_instances_with_their_files(
    tmp_path: pathlib.Path, monkeypatch: object
) -> None:
    """The page shows the rows `agent6 machine` lists: instances with their file, then bare files.

    An instance's status and current state join its authored file; a file no instance ran has
    a blank status.
    """
    from agent6.ui.cli import entry

    monkeypatch.chdir(tmp_path)  # pyrefly: ignore[missing-attribute]
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    (tmp_path / "other.asm.toml").write_text(TINY.replace('"tiny"', '"other"'), encoding="utf-8")
    assert entry.main(["machine", "run", str(f)]) == 0
    state = paths.state_dir(tmp_path)

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachinesScreen(state, tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachinesScreen)
            table = screen.query_one("#machines", widgets.DataTable)
            assert table.row_count == 2
            rows = [[str(cell) for cell in table.get_row_at(i)] for i in range(table.row_count)]
            ran = next(r for r in rows if r[0] == "tiny")
            assert ran[1] == "ok" and ran[2] == "done" and ran[5] == "valid"
            never = next(r for r in rows if r[0] == "other")
            assert never[1] == "-" and never[2] == "-" and never[3] == "-"
            assert (ran[6], never[6]) == ("tiny.asm.toml", "other.asm.toml")

    asyncio.run(scenario())


def test_an_unparsable_file_offers_no_run(tmp_path: pathlib.Path) -> None:
    """R on an unparsable file's row asked "Run machine -?" for a start that could only fail."""
    _write(tmp_path / "broken.asm.toml", "this is not toml {{{")

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test(size=(130, 35)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachinesScreen)
            row = screen._selected_row()
            assert row is not None and row.file_label == "broken.asm.toml"
            assert screen.check_action("run", ()) is False
            await pilot.press("R")
            await pilot.pause()
            assert app.screen is screen

    asyncio.run(scenario())


def test_machines_page_lists_an_installed_machine_by_its_origin(
    tmp_path: pathlib.Path, monkeypatch: object
) -> None:
    """The file column of an installed machine is the CLI's: `installed` and its origin."""
    from agent6 import installs
    from agent6.machine import installed

    monkeypatch.chdir(tmp_path)  # pyrefly: ignore[missing-attribute]
    home = installed.root() / "tiny"
    staging = installed.root() / ".staging-tiny"
    staging.mkdir(parents=True)
    (staging / installed.FILE).write_text(TINY, encoding="utf-8")
    installs.publish_staged(
        staging, home, url="https://example.com/m.git", kind="git", source_sha="", sha256=""
    )
    state = paths.state_dir(tmp_path)

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachinesScreen(state, tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            table = app.screen.query_one("#machines", widgets.DataTable)
            (row,) = [[str(cell) for cell in table.get_row_at(i)] for i in range(table.row_count)]
            assert (row[0], row[5], row[6]) == ("tiny", "valid", "installed: example.com/m")

    asyncio.run(scenario())


def test_a_create_whose_screen_was_left_still_opens_its_draft(
    tmp_path: pathlib.Path, monkeypatch: object
) -> None:
    """The create worker reaches the app it was handed on the UI thread.

    Reading `self.app` from the thread died once the screen was popped, so the draft never opened.
    """
    import threading

    draft = tmp_path / "draft"
    draft.mkdir()
    entered = threading.Event()
    gate = threading.Event()

    def _slow_locate(*_a: object, **_k: object) -> tuple[pathlib.Path | None, str]:
        entered.set()
        if not gate.wait(timeout=5.0):
            return None, "the test never released the spawn"
        return draft, ""

    monkeypatch.setattr(spawn, "spawn_and_locate", _slow_locate)  # pyrefly: ignore[missing-attribute]

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachinesScreen)
            screen._on_create("make a greeter")
            await pilot.pause()
            assert entered.wait(2.0), "the spawn never ran"
            app.pop_screen()  # Esc while the create is still locating
            await pilot.pause()
            gate.set()
            await _spawn_settled(app)
            await pilot.pause()
        assert app.return_value == draft

    asyncio.run(scenario())


def test_a_run_whose_screen_was_left_still_opens_its_watch(
    tmp_path: pathlib.Path, monkeypatch: object
) -> None:
    """The run worker reaches the app it was handed on the UI thread.

    Reading `self.app` from the thread died once the page was popped, so the watch never opened.
    """
    import threading

    path = _write(tmp_path / "m.asm.toml")
    entered = threading.Event()
    gate = threading.Event()

    def _slow_confirm(*_a: object, **_k: object) -> str:
        entered.set()
        if not gate.wait(timeout=5.0):
            return "the test never released the spawn"
        return ""

    monkeypatch.setattr(spawn, "spawn_and_confirm", _slow_confirm)  # pyrefly: ignore[missing-attribute]

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachinesScreen)
            screen._on_run_confirm(path)(True)
            await pilot.pause()
            assert entered.wait(2.0), "the spawn never ran"
            app.pop_screen()  # Esc while the run is still starting
            await pilot.pause()
            gate.set()
            await _spawn_settled(app)
            await pilot.pause()
            assert isinstance(app.screen, machmod.MachineWatchScreen)

    asyncio.run(scenario())


def test_watch_screen_stop_on_a_parked_machine_says_why(
    tmp_path: pathlib.Path, monkeypatch: object
) -> None:
    """`x` on a machine with no live worker prints the CLI's refusal.

    Disabling the binding made it a silent no-op that Help still listed.
    """
    from agent6.machine import semantics
    from agent6.ui.cli import entry

    monkeypatch.chdir(tmp_path)  # pyrefly: ignore[missing-attribute]
    f = _write(tmp_path / "waiter.asm.toml")
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0  # parks, worker gone
    instance = paths.state_dir(tmp_path) / "machines" / "waiter-demo"
    spec = semantics.load_machine(f)

    class _WatchHost(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _WatchHost()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.press("x")
            await pilot.pause()
            toasts = [(n.message, n.severity) for n in app._notifications]
            # Nothing to stop is the note, not a warning: the CLI's answer.
            assert any("not running" in m and s == "information" for m, s in toasts), toasts
            assert not (instance / "stop").exists()

    asyncio.run(scenario())


def test_watch_screen_asks_before_it_stops_a_machine(tmp_path: pathlib.Path) -> None:
    """`x` alone never stops a live machine; Enter in its dialog keeps it running."""
    import os

    from agent6.machine import journal as machine_journal
    from agent6.machine import semantics

    spec = semantics.load_machine(_write(tmp_path / "tiny.asm.toml", TINY))
    instance = tmp_path / "machines" / "tiny"
    instance.mkdir(parents=True)
    (instance / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    machine_journal.MachineJournal(instance).begin(machine="tiny", version=1)
    process.write_worker_pid(instance, os.getpid())

    class _WatchHost(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _WatchHost()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.press("x")
            confirm = await waits.mounted(pilot, modals.ConfirmModal)
            said = str(confirm.query_one("#confirm-box > Static", widgets.Static).render())
            assert said == (
                "Stop tiny?\n\nIt parks at its next transition,"
                " and `agent6 machine run tiny` resumes it."
            )
            assert confirm.focused is confirm.query_one("#no")
            await pilot.press("enter")
            await waits.mounted(pilot, machmod.MachineWatchScreen)
            assert not (instance / "stop").exists()
            await pilot.press("x")
            await waits.mounted(pilot, modals.ConfirmModal)
            await pilot.press("left", "enter")
            await pilot.pause()
            assert (instance / "stop").exists()

    asyncio.run(scenario())


def test_machine_run_confirm_backs_out_on_q(tmp_path: pathlib.Path, monkeypatch: object) -> None:
    """The footer under the confirm reads "Esc/q Back": q backs out like Esc."""
    _write(tmp_path / "m.asm.toml")
    captured: list[list[str]] = []

    def _fake_spawn(argv: list[str], cwd: pathlib.Path, **_k: object) -> str:
        captured.append(list(argv))
        return ""

    monkeypatch.setattr(spawn, "spawn_and_confirm", _fake_spawn)  # pyrefly: ignore[missing-attribute]

    async def scenario() -> None:
        app = _Host(tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            table = app.screen.query_one("#machines", widgets.DataTable)
            table.focus()
            table.move_cursor(row=0)
            await pilot.press("R")
            await pilot.pause()
            assert isinstance(app.screen, modals.ConfirmModal)
            await pilot.press("q")
            await pilot.pause()
            assert not isinstance(app.screen, modals.ConfirmModal), "q did not back out"
            assert captured == []

    asyncio.run(scenario())


def test_a_live_machine_marks_only_the_turn_in_flight(tmp_path: pathlib.Path) -> None:
    """Replaying the state log marks only an open `model.call` as thinking, and only when live.

    Three finished turns and one in flight read as four live markers.
    """
    import json
    import os
    from typing import Any

    from agent6.machine import journal as machine_journal
    from agent6.machine import semantics

    root = tmp_path / "hunt"
    root.mkdir()
    (root / "machine.asm.toml").write_text(
        """machine = "hunt"
version = 1
initial = "work"

[budget]
max_usd = 1.0
max_transitions = 100

[schemas.verdict]
approved = "bool"

[vars.agent]
verdict = { type = "verdict" }

[states.work]
kind = "agent"
prompt = "do the thing"
output = "verdict"
timeout_s = 600
on = { ok = "done", failed = "done", budget_exhausted = "done", timeout = "done" }

[states.done]
kind = "terminal"
status = "ok"
reason = "done"
""",
        encoding="utf-8",
    )
    j = machine_journal.MachineJournal(root)
    j.ensure_dirs()
    j.begin(machine="hunt", version=1)
    sd = root / "states" / "0000-work"
    sd.mkdir(parents=True)
    evs: list[dict[str, Any]] = [{"type": "session.start", "mode": "run", "user_task": "t"}]
    for i in (1, 2, 3):  # three COMPLETED turns
        evs += [
            {"type": "model.call", "actor": "worker", "model": "m1"},
            {"type": "model.thinking_delta", "text": f"turn {i} reasoning. "},
            {"type": "model.result", "actor": "worker", "input_tokens": 10, "output_tokens": 5},
        ]
    evs.append({"type": "model.call", "actor": "worker", "model": "m1"})  # in flight
    (sd / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")
    (sd / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    (root / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")  # live

    class WatchApp(textual_app.App[int]):
        @override
        def compose(self) -> textual_app.ComposeResult:
            return iter(())

        def on_mount(self) -> None:
            self.push_screen(
                machmod.MachineWatchScreen(
                    root, semantics.load_machine(root / "machine.asm.toml"), tmp_path
                )
            )

    out: list[str] = []

    async def scenario() -> None:
        app = WatchApp()
        async with app.run_test(size=(140, 40)) as pilot:
            for _ in range(14):
                await pilot.pause(0.25)
            log = app.screen.query_one("#mw-log", widgets.RichLog)
            out.append("\n".join("".join(seg.text for seg in line._segments) for line in log.lines))

    asyncio.run(scenario())
    assert out[0].count("thinking…") == 1, out[0]


PAIR = """
machine = "pair"
version = 1
initial = "work"

[budget]
max_usd = 1.0
max_transitions = 10

[schemas.verdict]
approved = "bool"

[vars.agent]
verdict = { type = "verdict" }

[states.work]
kind = "agent"
prompt = "do the thing"
output = "verdict"
timeout_s = 600
on = { ok = "check", failed = "done", budget_exhausted = "done", timeout = "done" }

[states.check]
kind = "agent"
prompt = "check the thing"
output = "verdict"
timeout_s = 600
on = { ok = "done", failed = "done", budget_exhausted = "done", timeout = "done" }

[states.done]
kind = "terminal"
status = "ok"
reason = "done"
"""


class _Pair:
    """A live machine of two agent states, whose journals a test writes as its worker would."""

    def __init__(self, tmp_path: pathlib.Path) -> None:
        self.spec = semantics.load_machine(_write(tmp_path / "pair.asm.toml", PAIR))
        self.root = tmp_path / "machines" / "pair"
        self.journal = machine_journal.MachineJournal(self.root)
        self.journal.ensure_dirs()
        _write(self.root / "machine.asm.toml", PAIR)
        self.journal.begin(machine="pair", version=1)
        process.write_worker_pid(self.root, os.getpid())

    def enter(self, state: str) -> None:
        """Start the state's agent and its first model call."""
        folder = self.root / "states" / state
        folder.mkdir(parents=True)
        process.write_worker_pid(folder, os.getpid())
        self.log(state, {"type": "session.start", "mode": "run", "user_task": "t"})
        self.log(state, {"type": "model.call", "actor": "worker", "model": "m1"})

    def log(self, state: str, *events: dict[str, object]) -> None:
        """Append events to the state's log."""
        with (self.root / "states" / state / "logs.jsonl").open("a", encoding="utf-8") as log:
            log.writelines(json.dumps(event) + "\n" for event in events)

    def leave(self, seq: int, state: str, goto: str) -> None:
        """Journal the state's transition."""
        fact = machine_journal.AgentFact(outcome="ok", reason="finish_session")
        step = machine_journal.StepEvent(
            ts="2026-01-01T00:00:00Z", seq=seq, state=state, label="ok", goto=goto, fact=fact
        )
        self.journal.append(step)


@contextlib.asynccontextmanager
async def _watching(
    pair: _Pair, size: tuple[int, int]
) -> AsyncGenerator[tuple[machmod.MachineWatchScreen, Callable[[], list[str]]]]:
    """Open the watch with its timer stopped, so a test polls it; yield it and its log's rows."""
    app = machmod._MachineWatchApp(pair.root, pair.spec, pair.root)
    async with app.run_test(size=size) as pilot:
        screen = await waits.mounted(pilot, machmod.MachineWatchScreen)
        assert screen._poll_timer is not None
        screen._poll_timer.stop()
        log = screen.query_one("#mw-log", widgets.RichLog)
        await waits.wait_for(pilot, lambda: bool(log.size.width and log.lines), "the log's size")
        yield screen, lambda: [strip.text.rstrip() for strip in log.lines]


def test_streamed_reasoning_reads_as_running_text_to_its_last_piece(tmp_path: pathlib.Path) -> None:
    """Each half second's piece of live reasoning stood on a line of its own.

    What a state wrote after the last poll was never shown once the next agent state had begun.
    """
    pair = _Pair(tmp_path)
    pair.enter("0000-work")
    thought = (
        "First I read the failing test and the module it imports, then I look for the caller that"
        " passes the old flag, because the change has to keep it working until the next release."
    )
    words = thought.split()
    answer = "The flag stays, with a note."

    async def scenario() -> None:
        async with _watching(pair, (120, 40)) as (screen, rows):
            width = screen.query_one("#mw-log").scrollable_content_region.width
            (call,) = rows()[1:]
            for at in range(0, len(words), 4):
                piece = " ".join(words[at : at + 4]) + " "
                pair.log("0000-work", {"type": "model.thinking_delta", "text": piece})
                screen._poll()
            streamed = rows()[2:]
            assert streamed, "full rows show while the call is in flight"
            pair.log("0000-work", {"type": "model.text_delta", "text": answer[:10]})
            screen._poll()
            shown = rows()[2:]
            assert " ".join(row.strip() for row in shown) == thought
            assert shown[: len(streamed)] == streamed
            for row, following in itertools.pairwise(shown):
                assert len(row) + 1 + len(following.split()[0]) > width, (row, following)
            # The rest of the answer, the state's end and the next state's start in one poll.
            pair.log("0000-work", {"type": "model.text_delta", "text": answer[10:]})
            pair.log("0000-work", {"type": "model.result"}, {"type": "session.stop"})
            pair.leave(0, "work", "check")
            pair.enter("0001-check")
            screen._poll()
            ended = rows()[2 + len(shown) :]
            assert [row.strip() for row in ended[:1]] == [answer]
            assert ended[1].endswith("check") and "work" in ended[1]
            assert ended[2:] == ["-- agent state: 0001-check --", call]

    asyncio.run(scenario())


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
def test_a_reopened_watch_shows_every_word_of_a_long_line(
    tmp_path: pathlib.Path, size: tuple[int, int]
) -> None:
    """The log wrapped at 78 columns whatever its pane had: seven words were cut at 80x24."""
    pair = _Pair(tmp_path)
    pair.enter("0000-work")
    # Lengths that vary, so some row ends at each of the last columns.
    thought = " ".join(f"{n}{'x' * (n % 7)}" for n in range(300))
    summary = " ".join(f"{n}{'y' * (n % 7)}" for n in range(300))
    pair.log(
        "0000-work",
        {"type": "model.thinking_delta", "text": thought},
        {"type": "model.result"},
        {"type": "tool.result", "ok": True, "summary": summary},
    )

    async def scenario() -> None:
        async with _watching(pair, size) as (screen, rows):
            width = screen.query_one("#mw-log").scrollable_content_region.width
            assert [row for row in rows() if len(row) > width] == []
            shown = " ".join(rows()).split()
            assert [word for word in f"{thought} {summary}".split() if word not in shown] == []

    asyncio.run(scenario())


def test_watch_footer_keeps_every_machine_verb_visible_and_gates_it(tmp_path: pathlib.Path) -> None:
    """An ended machine's footer shows Steer, Message and Stop all as unavailable."""
    from textual.widgets._footer import FooterKey

    from agent6.machine import journal as machine_journal
    from agent6.machine import semantics

    f = _write(tmp_path / "tiny.asm.toml", TINY)
    spec = semantics.load_machine(f)
    instance = tmp_path / "machines" / "tiny"
    instance.mkdir(parents=True)
    (instance / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    journal = machine_journal.MachineJournal(instance)
    journal.begin(machine="tiny", version=1)
    journal.append(
        machine_journal.MachineEnd(ts="t", status="ok", reason="done", state="done", transitions=1)
    )

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()

            def placed() -> dict[str, FooterKey]:
                # A redraw mounts its keys before the layout gives them a place to click.
                keys = app.screen.query(FooterKey)
                return {key.description: key for key in keys if key.region.height}

            verbs = {"Steer", "Message", "Stop"}
            await waits.wait_for(pilot, lambda: verbs <= placed().keys(), "the verbs in the footer")
            keys = placed()
            assert all(keys[label].has_class("-disabled") for label in verbs)
            # A click on a dimmed key shows the refusal the key shows, not only the bell.
            await pilot.click(keys["Steer"])
            await pilot.pause()
            notes = [(n.message, n.severity) for n in app._notifications]
            assert (
                machine_state.machine_verb_refusal(instance, "tiny", "steer"),
                "warning",
            ) in notes

    asyncio.run(scenario())


def test_watch_footer_refreshes_when_only_poke_availability_changes(tmp_path: pathlib.Path) -> None:
    """Consuming an armed wait disables Message even though steerability stays false."""
    from textual.widgets._footer import FooterKey

    from agent6.machine import journal as machine_journal
    from agent6.machine import semantics

    f = _write(tmp_path / "tiny.asm.toml", TINY)
    spec = semantics.load_machine(f)
    instance = tmp_path / "machines" / "tiny"
    instance.mkdir(parents=True)
    (instance / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    journal = machine_journal.MachineJournal(instance)
    journal.begin(machine="tiny", version=1)
    journal.write_pending_wait(machine_journal.PendingWait(state="route", wake_epoch=None))

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test(size=(120, 40)) as pilot:
            screen = await waits.mounted(pilot, machmod.MachineWatchScreen)

            def dimmed() -> list[bool]:
                keys = [k for k in screen.query(FooterKey) if k.description == "Message"]
                return [k.has_class("-disabled") for k in keys]

            await waits.wait_for(pilot, lambda: bool(dimmed()), "Message in the footer")
            assert dimmed() == [False]
            journal.clear_pending_wait()
            # A redraw left from the screen's opening would paint the change unasked.
            asked: list[object] = []
            screen.bindings_updated_signal.subscribe(screen, asked.append, immediate=True)
            screen._poll()
            assert asked, "the poll that sees the change asks for the redraw"
            await waits.wait_for(pilot, lambda: dimmed() == [True], "Message dimmed in the footer")

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("typed", "said"),
    [
        ("turn left", "steer sent; the agent state reads it at its next step"),
        ("", "nothing sent; the agent state goes on"),
        ("Abort", "stop requested for 0000-work"),
    ],
)
def test_a_steer_to_a_machine_says_what_became_of_it(
    tmp_path: pathlib.Path, typed: str, said: str
) -> None:
    """The dialog closed and nothing said that the steer was sent; a poke beside it did."""
    pair = _Pair(tmp_path)
    pair.enter("0000-work")
    state = pair.root / "states" / "0000-work"

    async def scenario() -> None:
        app = machmod._MachineWatchApp(pair.root, pair.spec, pair.root)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.mounted(pilot, machmod.MachineWatchScreen)
            await pilot.press("s")
            box = await waits.mounted(pilot, modals.SteerModal)
            box.query_one(widgets.TextArea).insert(typed)
            await pilot.press("ctrl+s")
            await waits.wait_for(pilot, lambda: bool(app._notifications), "the notice")
            assert [n.message for n in app._notifications] == [said]
            assert (state / "stop.request").exists() == (typed == "Abort")
            if typed != "Abort":
                assert (state / "steer.answer").read_text(encoding="utf-8") == typed

    asyncio.run(scenario())


def test_a_steer_refused_while_its_modal_is_open_writes_nothing(tmp_path: pathlib.Path) -> None:
    """A steer submitted after the worker died re-checks the gate and shows its exact refusal."""
    import json
    import os

    from agent6.machine import journal as machine_journal
    from agent6.machine import semantics

    f = _write(tmp_path / "tiny.asm.toml", TINY)
    spec = semantics.load_machine(f)
    instance = tmp_path / "machines" / "tiny"
    state = instance / "states" / "0000-route"
    state.mkdir(parents=True)
    (instance / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    machine_journal.MachineJournal(instance).begin(machine="tiny", version=1)
    for owner in (instance, state):
        (owner / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    (state / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"})
        + "\n"
        + json.dumps({"type": "model.call", "actor": "worker", "model": "m"})
        + "\n",
        encoding="utf-8",
    )

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            assert isinstance(app.screen, modals.SteerModal)
            app.screen.query_one(widgets.TextArea).insert("turn left")
            (instance / "worker.pid").write_text("999999999\nturn", encoding="utf-8")
            refusal = machine_state.machine_verb_refusal(instance, "tiny", "steer")
            await pilot.press("ctrl+s")
            await pilot.pause()
            assert not (state / "steer.answer").exists()
            notes = [(n.message, n.severity) for n in app._notifications]
            assert (refusal, "warning") in notes

    asyncio.run(scenario())


def test_a_poke_refused_while_its_modal_is_open_writes_nothing(tmp_path: pathlib.Path) -> None:
    """A message submitted after the armed wait closed re-checks the gate.

    Otherwise it leaves an unconsumable signal.
    """
    from agent6.machine import journal as machine_journal
    from agent6.machine import semantics

    f = _write(tmp_path / "tiny.asm.toml", TINY)
    spec = semantics.load_machine(f)
    instance = tmp_path / "machines" / "tiny"
    instance.mkdir(parents=True)
    (instance / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    journal = machine_journal.MachineJournal(instance)
    journal.begin(machine="tiny", version=1)
    journal.write_pending_wait(machine_journal.PendingWait(state="route", wake_epoch=None))

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.press("m")
            await pilot.pause()
            assert isinstance(app.screen, modals.TextInputModal)
            journal.clear_pending_wait()
            refusal = machine_state.machine_verb_refusal(instance, "tiny", "poke")
            app.screen.query_one(widgets.Input).value = "wake up"
            await pilot.press("enter")
            await pilot.pause()
            assert not journal.signal_path.exists()
            notes = [(n.message, n.severity) for n in app._notifications]
            assert (refusal, "warning") in notes

    asyncio.run(scenario())


def test_an_answer_submitted_after_the_worker_died_writes_nothing(tmp_path: pathlib.Path) -> None:
    """The answer gate is re-read at submit, as a steer's and a poke's are.

    Read from the poll's cache, an approval submitted after the worker died landed in a dead dir.
    """
    instance, spec = _blocked_machine(tmp_path, alive=True)
    state = instance / "states" / "0000-route"

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachineWatchScreen)
            await waits.wait_for(pilot, lambda: waits.answerable(screen), "the approval row")
            await waits.focus_answers(screen, pilot)
            # The next poll would withdraw the dead machine's row; the answer lands first.
            assert screen._poll_timer is not None
            screen._poll_timer.pause()
            (instance / "worker.pid").write_text("999999999\nturn", encoding="utf-8")  # dies
            await pilot.press("y")
            await pilot.pause()
            assert not (state / "approvals").exists()
            notes = [(n.message, n.severity) for n in app._notifications]
            assert (tui_prompts.MACHINE_ANSWER_LOST, "warning") in notes

    asyncio.run(scenario())


def test_the_watch_poll_folds_the_machine_and_its_execution_once(tmp_path: pathlib.Path) -> None:
    """One poll folds the journal once and reads the newest state log incrementally."""
    import os

    from agent6.machine import semantics

    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    spec = semantics.load_machine(f)
    instance = tmp_path / "machines" / "tiny"
    instance.mkdir(parents=True)
    (instance / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    (instance / "journal.jsonl").write_text("", encoding="utf-8")  # started, not ended
    log = instance / "states" / "0000-route" / "logs.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text('{"type":"session.start","mode":"run","user_task":"t"}\n', encoding="utf-8")
    (instance / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")  # live
    counts = {"fold": 0, "execution": 0}
    real_fold, real_execution = machine_state.fold_machine, machine_logs.newest_agent_execution

    def counting_fold(*args: object, **kwargs: object) -> object:
        counts["fold"] += 1
        return real_fold(*args, **kwargs)  # pyrefly: ignore[bad-argument-type]

    def counting_execution(*args: object, **kwargs: object) -> object:
        counts["execution"] += 1
        return real_execution(*args, **kwargs)  # pyrefly: ignore[bad-argument-type]

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachineWatchScreen)
            machine_state.fold_machine = counting_fold  # pyrefly: ignore[bad-assignment]
            machine_logs.newest_agent_execution = counting_execution  # pyrefly: ignore[bad-assignment]
            try:
                screen._poll()
            finally:
                machine_state.fold_machine = real_fold
                machine_logs.newest_agent_execution = real_execution
            assert counts == {"fold": 1, "execution": 0}

    asyncio.run(scenario())


def test_the_machine_watch_title_is_agent6(tmp_path: pathlib.Path) -> None:
    """`agent6 attach NAME --tui` on a machine showed the app's class name in its menu bar."""
    from agent6.machine import journal as machine_journal
    from agent6.machine import semantics

    spec = semantics.load_machine(_write(tmp_path / "tiny.asm.toml", TINY))
    instance = tmp_path / "machines" / "tiny"
    instance.mkdir(parents=True)
    (instance / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    machine_journal.MachineJournal(instance).begin(machine="tiny", version=1)

    async def scenario() -> None:
        app = machmod._MachineWatchApp(instance, spec, tmp_path)
        async with app.run_test() as pilot:
            screen = await waits.mounted(pilot, machmod.MachineWatchScreen)
            assert str(screen.query_one(".app-title", widgets.Static).render()) == "agent6"

    asyncio.run(scenario())


def test_a_click_on_a_stale_lit_verb_explains_itself_once(tmp_path: pathlib.Path) -> None:
    """A footer click on a refused key explains it once.

    An unfocused terminal keeps the footer as painted, so a click can land on a refused key; the
    footer simulates the key, which on_key explains.
    """
    import os

    from textual.widgets._footer import FooterKey

    from agent6.machine import journal as machine_journal
    from agent6.machine import semantics

    f = _write(tmp_path / "tiny.asm.toml", TINY)
    spec = semantics.load_machine(f)
    instance = tmp_path / "machines" / "tiny"
    instance.mkdir(parents=True)
    (instance / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    machine_journal.MachineJournal(instance).begin(machine="tiny", version=1)
    process.write_worker_pid(instance, os.getpid())

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(machmod.MachineWatchScreen(instance, spec, tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, machmod.MachineWatchScreen)
            app.app_focus = False  # the operator clicked away to another window
            await pilot.pause()
            (instance / "worker.pid").unlink()  # the worker exits
            await waits.wait_for(
                pilot, lambda: screen.check_action("stop", ()) is None, "Stop to be refused"
            )
            stop = next(k for k in screen.query(FooterKey) if k.description == "Stop")
            assert not stop.has_class("-disabled"), "the blurred footer keeps its paint"
            app._notifications.clear()
            await pilot.click(stop)
            await pilot.pause()
            notes = [n.message for n in app._notifications]
            assert notes == [machine_state.machine_verb_refusal(instance, "tiny", "stop")]

    asyncio.run(scenario())
