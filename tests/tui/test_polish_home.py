from __future__ import annotations

import asyncio
import json
import pathlib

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


def test_the_cap_drops_its_layer_whole_when_it_does_not_fit(tmp_path: pathlib.Path) -> None:
    """A field one cell too narrow for `10 (default)` cut the closing parenthesis."""
    flag = tmp_path / "effort.toml"
    flag.write_text(
        '[providers.local]\nbackend = "openai"\nbase_url = "http://localhost"\n'
        '[models.default]\nmodel = "local/tool"\neffort = "xhigh"\n'
    )

    async def scenario() -> None:
        app = home.Agent6HomeApp(tmp_path / "state", tmp_path, (flag,))
        async with app.run_test(size=(80, 24)) as pilot:
            await waits.mounted(pilot, home.HomeScreen)
            app.push_screen(
                new_work.NewWorkScreen(
                    tmp_path,
                    (flag,),
                    plans=[("wise-buzzing-plan · Write a test", "plan")],
                    seed_from="plan",
                )
            )
            draft = await waits.mounted(pilot, new_work.NewWorkScreen)
            cap = draft.query_one("#draft-max-usd", widgets.Input)

            def shown() -> str:
                rows = [row.text for row in draft._compositor.render_strips()]
                return next((r.partition("max USD")[2].strip() for r in rows if "max USD" in r), "")

            def narrow() -> bool:
                return cap.scrollable_content_region.width == 11

            await waits.wait_for(pilot, narrow, "a cap field of 11 cells")
            await waits.wait_for(pilot, lambda: shown() == "10", "the amount alone")
            await pilot.resize_terminal(120, 24)
            await waits.wait_for(pilot, lambda: shown() == "10 (default)", "the whole label")
            await pilot.resize_terminal(80, 24)
            await waits.wait_for(pilot, narrow, "a cap field of 11 cells again")
            await waits.wait_for(pilot, lambda: shown() == "10", "the amount alone again")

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
