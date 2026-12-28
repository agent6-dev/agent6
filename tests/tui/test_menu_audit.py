# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Every menu item on every screen resolves to a real action handler.

An unawaited coroutine made Quit do nothing; the quit tests below cover the dispatch.
"""

from __future__ import annotations

import asyncio
import functools
import json
import os
import pathlib
import tempfile
import time
from collections.abc import Callable
from typing import cast

import pytest
from rich import text
from textual import _xterm_parser, events, widgets
from textual import app as textual_app

from agent6.sessions import process
from agent6.ui.tui import app as tui_app
from agent6.ui.tui import (
    composer,
    config_page,
    conversation,
    dashboard,
    home,
    logview,
    machines,
    menubar,
    new_work,
    questions,
    review,
    screen_chrome,
)
from tests.tui import waits


def _resolve(host: object, action: str) -> Callable[..., object] | None:
    # Exactly the real dispatcher: getattr on the screen, then the app, no dotted-namespace parsing.
    app = getattr(host, "app", host)
    return getattr(host, f"action_{action}", None) or getattr(app, f"action_{action}", None)


def _assert_all_items_resolve(host: object, menus: tuple[menubar.Menu, ...]) -> None:
    missing = [
        item.action for menu in menus for item in menu.items if _resolve(host, item.action) is None
    ]
    assert not missing, f"menu items with no action handler: {missing}"


def test_home_menu_items_all_resolve() -> None:
    adir, repo = pathlib.Path(tempfile.mkdtemp()), pathlib.Path(tempfile.mkdtemp())

    async def scenario() -> None:
        app = home.Agent6HomeApp(adir, repo)
        async with app.run_test() as pilot:
            await pilot.pause()
            _assert_all_items_resolve(app.screen, app.screen.MENUS)  # pyrefly: ignore[missing-attribute]

    asyncio.run(scenario())


def test_config_menu_items_all_resolve(tmp_path: pathlib.Path) -> None:
    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(config_page.ConfigScreen(tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, config_page.ConfigScreen)
            _assert_all_items_resolve(screen, screen.MENUS)

    asyncio.run(scenario())


def test_questions_menu_items_all_resolve(tmp_path: pathlib.Path) -> None:
    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(questions.QuestionsScreen(tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, questions.QuestionsScreen)
            _assert_all_items_resolve(screen, screen.MENUS)

    asyncio.run(scenario())


def test_dashboard_menu_items_all_resolve(tmp_path: pathlib.Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "x"}) + "\n",
        encoding="utf-8",
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test() as pilot:
            await pilot.pause()
            # Both sibling views of the run app: the dashboard's menus resolve even while covered.
            _assert_all_items_resolve(app._conv, app._conv.MENUS)
            assert isinstance(app._dash, dashboard.DashboardScreen)
            _assert_all_items_resolve(app._dash, app._dash.MENUS)

    asyncio.run(scenario())


def test_quit_from_menu_exits_home() -> None:
    """Selecting Quit runs the whole chain to an awaited action_quit and the app exits."""
    adir, repo = pathlib.Path(tempfile.mkdtemp()), pathlib.Path(tempfile.mkdtemp())

    async def scenario() -> None:

        app = home.Agent6HomeApp(adir, repo)
        async with app.run_test() as pilot:
            await pilot.pause()
            mb = app.screen.query_one(menubar.MenuBar)
            mb.open("f")
            await pilot.pause()
            dd = next(iter(app.screen.query(menubar._Dropdown)))
            qi = next(i for i in range(dd.option_count) if dd.get_option_at_index(i).id == "quit")
            dd.highlighted = qi
            await pilot.press("enter")
            await pilot.pause()
            await pilot.pause()
            assert app._running is False

    asyncio.run(scenario())


def test_f10_opens_menu_bar(tmp_path: pathlib.Path) -> None:
    """F10 opens the menu bar (terminal-robust: some terminals eat Alt+f)."""

    class _Host(textual_app.App[None]):
        def on_mount(self) -> None:
            self.push_screen(config_page.ConfigScreen(tmp_path))

    async def scenario() -> None:
        app = _Host()
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("f10")
            await pilot.pause()
            assert len(list(app.screen.query(menubar._Dropdown))) == 1

    asyncio.run(scenario())


def _keys_read(typed: str) -> list[events.Key]:
    """Return the keys textual reads when a terminal sends these bytes."""
    parser = _xterm_parser.XTermParser()
    read = list(parser.feed(typed))
    # A lone escape prefix is a key of its own once the parser's delay passes.
    deadline = time.monotonic() + waits.TIMEOUT_S
    while not read and time.monotonic() < deadline:
        read = list(parser.tick())
    return [event for event in read if isinstance(event, events.Key)]


@pytest.mark.parametrize("view", ["new session", "conversation", "dashboard"])
def test_each_menu_key_help_names_opens_its_menu_from_the_message_box(
    tmp_path: pathlib.Path, view: str
) -> None:
    """Alt+V typed a v into the message box, and Help named Alt+F, which moves the cursor."""
    run = tmp_path / "some-run"
    run.mkdir()
    ended = [{"type": "session.start", "mode": "run"}, {"type": "session.stop"}]
    (run / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ended), "utf-8")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(100, 30)) as pilot:
            shown: screen_chrome.ScreenChrome = await waits.mounted(
                pilot, conversation.ConversationScreen
            )
            if view == "dashboard":
                await pilot.press("ctrl+d")
                shown = await waits.mounted(pilot, dashboard.DashboardScreen)
            elif view == "new session":
                app.push_screen(new_work.NewWorkScreen(tmp_path))
                shown = await waits.mounted(pilot, new_work.NewWorkScreen)
            box = app.screen.query_one(composer.SteerInput)
            box.focus()
            await pilot.pause()
            bar = app.screen.query_one(menubar.MenuBar)
            first, *others = shown.MENUS
            for typed, menu in (("\x1b[21~", first), *((f"\x1b{m.mnemonic}", m) for m in others)):
                for key in _keys_read(typed):
                    app.post_message(key)
                await waits.wait_for(
                    pilot, functools.partial(bar.is_open, menu.mnemonic), f"the {menu.title} menu"
                )
                bar.close_menu()
                assert app.focused is box and box.text == ""
            shown.action_help()
            page = await waits.mounted(pilot, menubar.HelpScreen)
            foot = str(page.query_one("#help-foot", widgets.Static).content)
            assert foot.startswith("F10 opens the first menu · Alt+<letter> opens another")

    asyncio.run(scenario())


def test_a_terminal_can_send_the_alt_key_of_each_menu_after_the_first() -> None:
    """Esc f and esc b read as a word motion, so F10 alone opens a menu named with F or B."""
    assert [key.key for key in _keys_read("\x1bf")] == ["ctrl+right"]
    unread = [
        (screen.__name__, menu.title)
        for screen in screen_chrome.ScreenChrome.__subclasses__()
        for menu in screen.MENUS[1:]
        if [key.key for key in _keys_read(f"\x1b{menu.mnemonic}")] != [f"alt+{menu.mnemonic}"]
    ]
    assert unread == []


def test_q_key_quits_home() -> None:
    """The footer's 'q Quit' must actually quit.

    A Screen doesn't inherit the App's built-in action_quit and the binding doesn't bubble to it, so
    HomeScreen defines its own, else only Ctrl+Q (an app default) would work.
    """
    adir, repo = pathlib.Path(tempfile.mkdtemp()), pathlib.Path(tempfile.mkdtemp())

    async def scenario() -> None:
        app = home.Agent6HomeApp(adir, repo)
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("q")
            await pilot.pause()
            assert app._running is False

    asyncio.run(scenario())


def test_menu_dropdown_keys_right_align_to_common_edge() -> None:
    """Dropdown shortcut keys share a right edge, lining up in a column."""
    items = (
        menubar.MenuItem("New run/plan/ask", "a"),
        menubar.MenuItem("Open selected", "b"),
        menubar.MenuItem("Theme…", "c"),  # keyless
        menubar.MenuItem("Quit", "d"),
    )
    keys = {"a": "n", "b": "Enter", "d": "q"}  # the live bindings' labels
    opts = {o.id: cast(text.Text, o.prompt).plain for o in menubar._menu_options(items, keys, None)}
    keyed = [opts["a"], opts["b"], opts["d"]]
    assert len({len(r) for r in keyed}) == 1  # all padded to one width => shared right edge
    assert opts["a"].endswith(" n") and opts["b"].endswith("Enter") and opts["d"].endswith(" q")
    assert opts["c"] == "Theme…"  # keyless row is just the label


def test_scroll_destinations_read_as_words() -> None:
    """The shared View menu names the top and end in words."""
    opts = menubar._menu_options(menubar.SCROLL_ITEMS, {}, None)
    labels = {opt.id: cast(text.Text, opt.prompt).plain for opt in opts}
    assert labels["scroll_top"] == "Scroll to top"
    assert labels["scroll_bottom"] == "Scroll to end"


def test_help_titles_on_the_hub_and_its_pages(tmp_path: pathlib.Path) -> None:
    """The shared title and the page titles use a colon before the subject."""
    state = tmp_path / "state"
    state.mkdir()

    async def scenario() -> None:
        app = home.Agent6HomeApp(state, tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            hub = await waits.mounted(pilot, home.HomeScreen)
            titles: list[str] = []
            for page in (
                hub,
                config_page.ConfigScreen(tmp_path),
                logview.LogScreen(tmp_path / "logs.jsonl", title=lambda: "logs"),
                machines.MachinesScreen(state, tmp_path),
                new_work.NewWorkScreen(tmp_path),
                questions.QuestionsScreen(tmp_path),
            ):
                if page is not hub:
                    await app.push_screen(page)
                page.action_help()
                help_page = await waits.mounted(pilot, menubar.HelpScreen)
                await pilot.pause()
                titles.append(help_page._compositor.render_strips()[0].text.strip())
                await pilot.press("escape")
                if page is not hub:
                    await app.pop_screen()
            assert titles == [
                "agent6: keys & actions",
                "agent6 config: keys & actions",
                "agent6: log",
                "agent6 machines: keys & actions",
                "agent6: new session",
                "agent6 questions: keys & actions",
            ]

    asyncio.run(scenario())


def test_help_screen_closes_after_resize_reflow() -> None:
    """The help page reflows on resize via recompose, which replaces the focused #help-scroll.

    Focus moves to the new instance: left on the detached old one, its binding chain cannot reach
    the screen and Esc, q and ? stop closing the page (ttyd and vhs resize right after mount).
    """
    adir, repo = pathlib.Path(tempfile.mkdtemp()), pathlib.Path(tempfile.mkdtemp())

    async def scenario() -> None:
        app = home.Agent6HomeApp(adir, repo)
        async with app.run_test(size=(190, 50)) as pilot:
            await pilot.pause()
            await pilot.press("question_mark")
            await pilot.pause()
            assert type(app.screen).__name__ == "HelpScreen"
            await pilot.resize_terminal(150, 40)  # triggers the reflow recompose
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()
            assert type(app.screen).__name__ == "HomeScreen"

    asyncio.run(scenario())


def test_a_menu_item_the_footer_greys_out_is_not_clickable_either() -> None:
    """A dropdown option is disabled exactly when its key binding is.

    The File dropdown offered Merge on a live run the footer had greyed.
    """
    import os

    a6, repo = pathlib.Path(tempfile.mkdtemp()), pathlib.Path(tempfile.mkdtemp())
    live = a6 / "sessions" / "runs" / "r-live"
    live.mkdir(parents=True)
    (live / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "x"}) + "\n",
        encoding="utf-8",
    )
    (live / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")

    async def scenario() -> None:
        app = home.Agent6HomeApp(a6, repo)
        async with app.run_test() as pilot:
            await pilot.pause()
            mb = app.screen.query_one(menubar.MenuBar)
            mb.open("f")
            await pilot.pause()
            dd = next(iter(app.screen.query(menubar._Dropdown)))
            ids = [dd.get_option_at_index(i).id for i in range(dd.option_count)]
            idx = ids.index("merge_selected")
            assert dd.get_option_at_index(idx).disabled, (
                "the menu offers a merge the footer's key refuses"
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("control", ["model", "agent6", "torn"])
def test_model_git_or_a_torn_manifest_disables_fork_and_merge(
    tmp_path: pathlib.Path, control: str
) -> None:
    """Both session views refuse Fork; the home menu refuses Merge, not Delete.

    A manifest that cannot be read refuses both, as model-owned git does: each reads it first.
    """
    run = tmp_path / "state" / "sessions" / "runs" / "model-run"
    run.mkdir(parents=True)
    text = json.dumps({"version": 0, "git_control": control})
    (run / "manifest.json").write_text(text[: len(text) // 2] if control == "torn" else text)
    (run / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run"})
        + "\n"
        + json.dumps({"type": "session.stop", "reason": "finish_session"})
        + "\n"
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test() as pilot:
            await pilot.pause()
            for dashboard_view in (False, True):
                if dashboard_view:
                    await pilot.press("ctrl+d")
                    await pilot.pause()
                app.screen.query_one(menubar.MenuBar).open("s")
                await pilot.pause()
                dd = next(iter(app.screen.query(menubar._Dropdown)))
                assert dd.get_option("fork").disabled == (control != "agent6")
                await pilot.press("escape")
        hub = home.Agent6HomeApp(tmp_path / "state", tmp_path)
        async with hub.run_test() as pilot:
            await pilot.pause()
            mb = hub.screen.query_one(menubar.MenuBar)
            mb.open("f")
            await pilot.pause()
            dd = next(iter(hub.screen.query(menubar._Dropdown)))
            assert dd.get_option("merge_selected").disabled == (control != "agent6")
            assert not dd.get_option("delete_selected").disabled

    asyncio.run(scenario())


_LIVE_ONLY = {"background_command", "compact", "clear", "stop_turn", "stop_now"}


@pytest.mark.parametrize(
    ("state", "dimmed"),
    [
        ("ended", _LIVE_ONLY | {"answer_question", "run_plan"}),
        ("ended, a question open", _LIVE_ONLY | {"run_plan"}),
        ("ended plan", _LIVE_ONLY | {"answer_question"}),
        ("live", {"answer_question", "resume", "run_plan", "review_run", "delete_session"}),
    ],
)
def test_the_run_menu_dims_what_the_session_cannot_take(
    tmp_path: pathlib.Path, state: str, dimmed: set[str]
) -> None:
    """An ended session offered Answer, Compact, Clear and both stops.

    Each said in a toast that there was nothing to do, and the palette offered them too.
    """
    run = tmp_path / "some-run"
    run.mkdir()
    mode = "plan" if "plan" in state else "run"
    (run / "manifest.json").write_text(json.dumps({"version": 0, "mode": mode}), encoding="utf-8")
    ask = {"type": "question.prompt", "id": "question-1", "questions": [{"question": "Which?"}]}
    events: list[dict[str, object]] = [
        {"type": "session.start", "mode": mode, "user_task": "x"},
        *([{**ask, "wait": False}] if "question" in state else []),
        *([] if state == "live" else [{"type": "session.stop", "reason": "finish_session"}]),
    ]
    (run / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), "utf-8")
    if state == "live":
        process.write_worker_pid(run, os.getpid())
    actions = {item.action for item in composer.RUN_MENU.items}

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test() as pilot:
            await waits.mounted(pilot, conversation.ConversationScreen)
            for view in (app._conv, app._dash):
                if app.screen is not view:
                    await pilot.press("ctrl+d")
                    await waits.mounted(pilot, dashboard.DashboardScreen)
                view.query_one(menubar.MenuBar).open("s")
                await pilot.pause()
                (dropdown,) = view.query(menubar._Dropdown)
                shown = [dropdown.get_option_at_index(i) for i in range(dropdown.option_count)]
                assert {o.id for o in shown if o.disabled and o.id in actions} == dimmed
                offered = {item.action for item, _, _ in view.palette_commands()}
                assert offered & actions == actions - dimmed
                await pilot.press("escape")

    asyncio.run(scenario())


# Per screen, the menu actions that open a dialog or composer before they act.
_INPUT_FIRST = {
    home.HomeScreen: (
        "new_work",
        "merge_selected",
        "review_selected",
        "delete_selected",
        "prune",
        "prune_squashed",
        "clear_asks",
    ),
    conversation.ConversationScreen: (
        "answer_question",
        "stop_turn",
        "stop_now",
        "run_plan",
        "delete_session",
    ),
    dashboard.DashboardScreen: (
        "message_child",
        "stop_child",
        "retire_task",
        "stop_now",
        "run_plan",
    ),
    config_page.ConfigScreen: ("edit", "remove_entry", "remove_preset", "reset", "choose_preset"),
    review.FindingsScreen: ("fix", "fix_all", "resolve", "reopen"),
    machines.MachineWatchScreen: ("steer", "poke", "answer_question", "stop"),
    machines.MachinesScreen: ("run", "resume", "restart", "create"),
    questions.QuestionsScreen: ("answer_question",),
}


def test_a_menu_item_that_asks_for_input_ends_with_an_ellipsis() -> None:
    """Merge selected session and Unset override asked first, and their labels did not say so."""
    plain = [
        (screen.__name__, label)
        for screen, actions in _INPUT_FIRST.items()
        for action in actions
        for label in [next(i.label for m in screen.MENUS for i in m.items if i.action == action)]
        if not label.endswith("…")
    ]
    assert plain == []
