from __future__ import annotations

import asyncio
import contextlib
import json
import pathlib
from collections.abc import AsyncGenerator
from typing import Any

import pytest
from textual import widgets

from agent6 import paths
from agent6.models import choices
from agent6.sessions import layout
from agent6.ui import spawn
from agent6.ui.tui import home, modals, new_work
from tests.tui import waits


def _session(cwd: pathlib.Path, mode: str) -> layout.SessionLayout:
    saved = layout.SessionLayout(paths.state_dir(cwd), f"saved-{mode}", f"{mode}s")
    saved.ensure()
    task = "Write a test covering every case in the guide"
    event = dict(type="session.start", mode=mode, user_task=task)
    saved.logs_path.write_text(json.dumps(event) + "\n")
    return saved


def test_cap_label_follows_the_winning_layer(tmp_path: pathlib.Path) -> None:
    """The cap names its source even when the value equals the default."""
    assert choices.cap_label(tmp_path, (), "") == "10 (default)"
    global_path = paths.global_config_path()
    global_path.parent.mkdir(parents=True, exist_ok=True)
    global_path.write_text("[budget]\nmax_usd = 10.00\n")
    assert choices.cap_label(tmp_path, (), "") == "10 (global)"
    repo_path = paths.repo_config_path(tmp_path)
    repo_path.parent.mkdir(parents=True, exist_ok=True)
    repo_path.write_text("[budget]\nmax_usd = 0\n")
    assert choices.cap_label(tmp_path, (), "") == "0 (repo)"
    flag = tmp_path / "limits.toml"
    flag.write_text("[budget]\nmax_usd = -1\n")
    assert choices.cap_label(tmp_path, (flag,), "") == "unlimited (--config)"
    flag.write_text("[budget]\nmax_usd = 'invalid'\n")
    assert choices.cap_label(tmp_path, (flag,), "") == "config error"


@pytest.mark.parametrize("typed", ["", "2.5"])
def test_new_work_cap_is_only_a_placeholder(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, typed: str
) -> None:
    """A preset updates the visible cap without submitting it or replacing a typed override."""
    plan = _session(tmp_path, "plan")
    flag = tmp_path / "limits.toml"
    flag.write_text("[presets.bounded.budget]\nmax_usd = 12.34567890\n")
    started: list[spawn.RunOptions] = []

    def start(
        cwd: pathlib.Path, mode: str, task: str, *, options: spawn.RunOptions, **kwargs: object
    ) -> tuple[None, str]:
        started.append(options)
        return None, "refused"

    monkeypatch.setattr(spawn, "spawn_new_work", start)

    async def scenario() -> None:
        app = home.Agent6HomeApp(plan.state_dir, tmp_path, (flag,))
        async with app.run_test(size=(120, 24)) as pilot:
            await waits.mounted(pilot, home.HomeScreen)
            await pilot.press("n")
            draft = await waits.mounted(pilot, new_work.NewWorkScreen)
            cap = draft.query_one("#draft-max-usd", widgets.Input)
            assert (cap.placeholder, cap.value) == ("10 (default)", "")
            draft.query_one("#draft-seed", widgets.Select).value = plan.session_id
            if typed:
                cap.focus()
                await pilot.press(*typed)
            draft.query_one("#draft-preset", widgets.Select).value = "bounded"
            await pilot.pause()
            assert (cap.placeholder, cap.value) == ("12.3456789 (preset)", typed)
            assert any(
                plan.session_id in row.text
                and "max USD" in row.text
                and (typed or cap.placeholder) in row.text
                for row in draft._compositor.render_strips()
            )
            draft.query_one("#draft-input", widgets.TextArea).focus()
            await pilot.press("x", "enter")
            await waits.wait_for(pilot, lambda: bool(started), "new session submission")
            assert started[0].max_usd == (float(typed) if typed else None)

    asyncio.run(scenario())


_PRESET = "careful-review-of-every-change"  # 30 cells
_PLAN = "wise-buzzing-plan-7Q2F · Write [a] test for every case (again)"  # 62 cells
_ASTRA = f"""\
[providers.chatgpt]
backend = "openai"
base_url = "http://localhost"
[models.default]
model = "chatgpt/gpt-6.3-astra"
[models.small]
model = "chatgpt/gpt-6.3-astra"
[presets.{_PRESET}]
"""
_WHOLE = "effort  auto (config default) ▼  from plan  none ▼  max USD  10 (default)"


@contextlib.asynccontextmanager
async def _draft(
    tmp_path: pathlib.Path, columns: int, config: str = ""
) -> AsyncGenerator[tuple[Any, new_work.NewWorkScreen]]:
    """Open the new-session screen over a config, with one preset and one plan to pick."""
    flag = tmp_path / "flag.toml"
    flag.write_text(config)
    app = home.Agent6HomeApp(tmp_path / "state", tmp_path, (flag,))
    async with app.run_test(size=(columns, 24)) as pilot:
        await waits.mounted(pilot, home.HomeScreen)
        app.push_screen(
            new_work.NewWorkScreen(
                tmp_path,
                (flag,),
                presets=[_PRESET],
                plans=[(_PLAN.replace(" test", "\ttest"), "plan")],  # a task can hold a tab
            )
        )
        yield pilot, await waits.mounted(pilot, new_work.NewWorkScreen)


def _rows(draft: new_work.NewWorkScreen) -> tuple[str, ...]:
    """Return the two picker rows as painted, or nothing before their first layout."""
    top = next((row.region.y for row in draft.query("#draft-options")), 0)
    strips = draft._compositor.render_strips()[top : top + 2] if top else []
    return tuple(strip.text.strip() for strip in strips)


async def _settle(pilot: Any, draft: new_work.NewWorkScreen, *wanted: str) -> tuple[str, ...]:
    """Return the rows once they read as wanted, or as they are when the wait ends."""
    with contextlib.suppress(AssertionError):
        await waits.wait_for(pilot, lambda: _rows(draft) == wanted, "the rows")
    return _rows(draft)


def _pick(draft: new_work.NewWorkScreen, **picks: str) -> None:
    for name, value in picks.items():
        draft.query_one(f"#draft-{name}", widgets.Select).value = value


def test_a_label_is_whole_while_its_row_has_room_and_loses_its_layer_after(
    tmp_path: pathlib.Path,
) -> None:
    """A share of the width cut the preset at 120 columns, beside cells that nothing used."""
    name, whole = "none", "none (config default)"
    wanted = {
        columns: (
            f"mode  run ▼  checkout  this checkout ▼  preset  {preset} ▼  model  {model} ▼",
            _WHOLE,
        )
        for columns, preset, model in (
            (120, whole, whole),
            (106, whole, whole),
            (105, name, whole),
            (89, name, whole),
            (88, name, name),
            (80, name, name),
        )
    }

    async def scenario() -> None:
        async with _draft(tmp_path, 120) as (pilot, draft):
            seen: dict[int, tuple[str, ...]] = {}
            for columns, rows in wanted.items():
                await pilot.resize_terminal(columns, 24)
                seen[columns] = await _settle(pilot, draft, *rows)
            assert seen == wanted

    asyncio.run(scenario())


def test_a_name_is_cut_only_when_no_layer_is_left(tmp_path: pathlib.Path) -> None:
    """The plan was cut to `wise-bu…` beside a whole `auto (config default)`.

    A bracket in the plan's task is no layer: it is cut with the task, never dropped.
    """
    astra, layer = "chatgpt/gpt-6.3-astra", " (config default)"
    wanted = {
        columns: (
            f"mode  run ▼  checkout  this checkout ▼  preset  {preset} ▼  model  {model} ▼",
            f"effort  {effort} ▼  from plan  {plan} ▼  max USD  {cap}",
        )
        for columns, preset, model, effort, plan, cap in (
            (80, "caref…", "chatgpt/g…", "auto", f"{_PLAN[:28]}…", "10"),
            (100, "careful-review…", astra, "auto", f"{_PLAN[:48]}…", "10"),
            (112, f"{_PRESET[:26]}…", astra, "auto", f"{_PLAN[:60]}…", "10"),
            (117, _PRESET, astra, "auto", _PLAN, "10 (default)"),
            (132, _PRESET, astra + layer, "auto", _PLAN, "10 (default)"),
            (134, _PRESET, astra + layer, "auto" + layer, _PLAN, "10 (default)"),
            (79, "caref…", "chatgpt/…", "auto", f"{_PLAN[:27]}…", "10"),
        )
    }

    async def scenario() -> None:
        async with _draft(tmp_path, 80, _ASTRA) as (pilot, draft):
            _pick(draft, preset=_PRESET, seed="plan")
            seen: dict[int, tuple[str, ...]] = {}
            for columns, rows in wanted.items():
                await pilot.resize_terminal(columns, 24)
                seen[columns] = await _settle(pilot, draft, *rows)
            assert seen == wanted

    asyncio.run(scenario())


def test_the_checkout_is_whole_at_80_columns_and_every_picker_stays_on_a_narrow_row(
    tmp_path: pathlib.Path,
) -> None:
    """The first row's widest picks cut the checkout at 80 columns; at 60 the model was gone."""

    async def scenario() -> None:
        async with _draft(tmp_path, 80, _ASTRA) as (pilot, draft):
            _pick(draft, mode="plan", checkout="worktree", preset=_PRESET)
            first = (
                "mode  plan ▼  checkout  a new worktree ▼  preset  caref… ▼  model  chatgpt… ▼",
                _WHOLE,
            )
            assert await _settle(pilot, draft, *first) == first
            _pick(draft, model="small")  # its label is `small (chatgpt/gpt-6.3-astra)`
            role = (
                "mode  plan ▼  checkout  a new worktree ▼  preset  careful-… ▼  model  small ▼",
                _WHOLE,
            )
            assert await _settle(pilot, draft, *role) == role
            await pilot.resize_terminal(60, 24)
            narrow = (
                "mode  plan ▼  checkout  a new… ▼  preset  … ▼  model  … ▼",
                "effort  auto ▼  from plan  none ▼  max USD  10 (default)",
            )
            assert await _settle(pilot, draft, *narrow) == narrow

    asyncio.run(scenario())


def test_a_short_field_opens_a_list_of_whole_labels(tmp_path: pathlib.Path) -> None:
    """The list that a shortened field opens is the one place that still names the layer."""

    async def scenario() -> None:
        async with _draft(tmp_path, 80, _ASTRA) as (pilot, draft):
            for name, short, whole in (
                ("preset", "none", "none (config default)"),
                ("model", "chatgpt/gpt…", "chatgpt/gpt-6.3-astra (config default)"),
            ):
                draft.query_one(f"#draft-{name}", widgets.Select).focus()
                await pilot.press("enter")

                def listed(row: str = f"│ {whole} ") -> bool:
                    return any(row in strip.text for strip in draft._compositor.render_strips())

                await waits.wait_for(pilot, listed, f"the {name} list")
                assert f"{name}  {short} ▲" in _rows(draft)[0]
                await pilot.press("escape")

    asyncio.run(scenario())


def test_the_cap_keeps_room_for_an_amount_beside_a_long_plan(tmp_path: pathlib.Path) -> None:
    """A plan that took every free cell left the field as wide as `10`, so an amount scrolled."""

    async def scenario() -> None:
        async with _draft(tmp_path, 80) as (pilot, draft):
            _pick(draft, seed="plan")
            draft.query_one("#draft-max-usd", widgets.Input).focus()
            await pilot.press(*"1000.50")
            second = f"effort  auto ▼  from plan  {_PLAN[:28]}… ▼  max USD  1000.50"
            await waits.wait_for(pilot, lambda: _rows(draft)[1:] == (second,), second)

    asyncio.run(scenario())


def test_a_pick_or_a_new_width_lays_the_rows_out_right_at_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Labels fitted after a layout showed for a frame cut, or with the model off the row."""
    layouts = 0
    frames: list[tuple[str, ...]] = []  # each that differs from the one before it
    lay_out = new_work.NewWorkScreen._refresh_layout

    def recorded(draft: new_work.NewWorkScreen, *args: Any, **kwargs: Any) -> None:
        nonlocal layouts
        lay_out(draft, *args, **kwargs)
        layouts += 1
        if (rows := _rows(draft)) and frames[-1:] != [rows]:
            frames.append(rows)

    monkeypatch.setattr(new_work.NewWorkScreen, "_refresh_layout", recorded)
    narrow, picked, wide = (
        (f"mode  run ▼  checkout  this checkout ▼  preset  {preset} ▼  model  {model} ▼", _WHOLE)
        for preset, model in (
            ("none", "chatgpt/gpt…"),
            ("caref…", "chatgpt/g…"),
            ("none", "chatgpt/gpt-6.3-astra (config default)"),
        )
    )

    async def scenario() -> None:
        async with _draft(tmp_path, 80, _ASTRA) as (pilot, draft):

            async def shows(rows: tuple[str, ...]) -> None:
                looks = [-1]

                def ended() -> bool:
                    looks.append(layouts)
                    return looks[-1] == looks[-2]

                assert await _settle(pilot, draft, *rows) == rows
                await waits.wait_for(pilot, ended, "the layouts to end")

            await shows(narrow)
            _pick(draft, preset=_PRESET)
            await shows(picked)
            _pick(draft, preset="")
            await shows(narrow)
            await pilot.resize_terminal(120, 24)
            await shows(wide)
            await pilot.resize_terminal(80, 24)
            await shows(narrow)
            assert frames == [narrow, picked, narrow, wide, narrow]

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["plan", "ask", "run"])
def test_delete_names_the_session_and_cancel_keeps_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Delete targets the selected session's history in every mode and defaults to Cancel."""
    saved = _session(tmp_path, mode)

    def unexpected_delete(*args: object, **kwargs: object) -> None:
        pytest.fail("Cancel called sessions remove")

    monkeypatch.setattr(home, "_run_delete_cli", unexpected_delete)

    async def scenario() -> None:
        app = home.Agent6HomeApp(saved.state_dir, tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await waits.mounted(pilot, home.HomeScreen)
            await pilot.press("f10")
            await pilot.pause()
            menu = [row.text for row in app.screen._compositor.render_strips()]
            await pilot.press("escape", "d")
            dialog = await waits.mounted(pilot, modals.ConfirmModal)
            await pilot.pause()
            lines = [row.text for row in dialog._compositor.render_strips()]
            await pilot.press("enter")
            await waits.mounted(pilot, home.HomeScreen)
            assert saved.logs_path.exists()
            assert any(f"Delete session {saved.session_id}'s history?" in row for row in lines)
            assert any("Delete selected session…" in row for row in menu)
            assert any("d Delete session" in row for row in menu)

    asyncio.run(scenario())
