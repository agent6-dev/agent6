# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The TUI run views read run status from THE dir decision (status_for_session_dir).

Before this, the TUI derived status three separate ways (a pure event fold for
the label, a one-way run_ended latch for liveness, the conversation's own
event-tracked _live) and each lied somewhere: a parked run rendered a blank
label over "(waiting for the model…)" with a steer composer nobody would ever
read; a dead worker was labelled "worker exited" where the hub says "dead";
a crash->resume kept "worker exited" painted over the live execution forever; and
the two composer bars disagreed with each other live.
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import subprocess
import threading
import time
from typing import Any

import pytest
from textual import app as textual_app
from textual import screen, widgets

from agent6 import paths
from agent6.app.session import setup as session_setup
from agent6.config import layer_presets
from agent6.config import model as config_model
from agent6.models import choices
from agent6.sessions import ipc_steer, process
from agent6.sessions import manifest as sessions_manifest
from agent6.ui import spawn
from agent6.ui.cli import entry
from agent6.ui.tui import app as tui_app
from agent6.ui.tui import composer, dashboard_header
from agent6.ui.tui import home as tui_home
from agent6.ui.web import model as web_model
from agent6.viewmodel import format, tail
from agent6.viewmodel.session import view as state_view
from tests.tui import waits
from tests.unit import test_cli_sessions_list


def _mk_parked(d: pathlib.Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": d.name,
                "mode": "run",
                "user_task": "fix the flaky test",
                "parked": {"task": "fix the flaky test", "reason": "checkout busy"},
            }
        ),
        encoding="utf-8",
    )


def _mk_crashed(d: pathlib.Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    evs = [
        {"type": "session.start", "session_id": d.name, "mode": "run", "user_task": "t"},
        {"type": "model.call", "actor": "worker", "model": "m", "provider": "p"},
    ]
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")
    (d / "worker.pid").write_text("999999999", encoding="utf-8")


def _mk_unreadable(d: pathlib.Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text("{not json", encoding="utf-8")


def _screen_is(app: tui_app.Agent6TUI, name: str) -> bool:
    """`app.screen` raising on a transiently empty stack reads as "not yet", never an error."""
    try:
        current = app.screen
    except textual_app.ScreenStackError:
        return False
    return current is getattr(app, name)


async def _open_dash(app: tui_app.Agent6TUI, pilot: Any) -> None:
    await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")
    await pilot.press("ctrl+d")
    await waits.wait_for(pilot, lambda: _screen_is(app, "_dash"), "the dashboard screen")
    app._heartbeat_at = 0.0  # age the throttle so the dir-status probe fires
    app._tick()
    await pilot.pause()


def test_the_dashboard_title_word_is_the_sessions_mode(tmp_path: pathlib.Path) -> None:
    """The menu-bar title leads with the manifest's mode, as the web panel heading does."""
    d = tmp_path / "plan1"
    d.mkdir()
    (d / "manifest.json").write_text(
        json.dumps({"version": 0, "session_id": d.name, "mode": "plan", "user_task": "lay it out"}),
        encoding="utf-8",
    )
    (d / "logs.jsonl").write_text(
        json.dumps(
            {
                "type": "session.start",
                "session_id": d.name,
                "mode": "plan",
                "user_task": "lay it out",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_dash(app, pilot)
            assert app.run_title().startswith("plan · lay it out")
            title = app.screen.query_one(".app-title", widgets.Static)
            assert str(title.render()) == f"agent6 · {app.run_title()}"

    asyncio.run(scenario())


@pytest.mark.parametrize("unreadable", [False, True])
def test_end_hold_title_uses_the_listing_label(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *, unreadable: bool
) -> None:
    """A finished TUI title includes the unmerged mark its hub row shows."""
    from agent6.sessions import manifest
    from agent6.vcs.git import ref_read

    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    (tmp_path / "a").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "a"], check=True)
    subprocess.run(["git", "commit", "-qm", "base"], check=True)
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (tmp_path / "a").write_text("work\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-qam", "work"], check=True)
    tip = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    d = tmp_path / "session"
    d.mkdir()
    (d / "manifest.json").write_text(
        manifest.SessionManifest(session_id=d.name, mode="run", base_sha=base).model_dump_json(),
        encoding="utf-8",
    )
    subprocess.run(["git", "update-ref", ref_read.chain_ref_for(d.name), tip], check=True)
    (d / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "user_task": "work"})
        + "\n"
        + json.dumps({"type": "session.stop", "reason": "finish_session", "verification": "passed"})
        + "\n",
        encoding="utf-8",
    )
    app = tui_app.Agent6TUI(d)
    app._seed_from_disk()
    app._end_hold = True
    assert "passed · unmerged" in app.screen_title("conversation")
    (d / "manifest.json").write_text(
        manifest.SessionManifest(
            session_id=d.name,
            mode="run",
            base_sha=base,
            merged=manifest.MergeStamp(into="main", sha=tip, tip=tip),
        ).model_dump_json(),
        encoding="utf-8",
    )
    if unreadable:
        (d / "manifest.json").write_text("not JSON")
    app._refresh_dir_status()
    if unreadable:  # the status reads the record on every beat
        assert "work · unreadable · Expecting value: " in app.screen_title("conversation")
        return
    assert "unmerged" in app.screen_title("conversation")  # re-read every few beats, not each
    app._manifest_due = 0.0
    app._refresh_dir_status()
    assert "unmerged" not in app.screen_title("conversation")


def test_the_task_count_credits_an_obsolete_task_as_done(tmp_path: pathlib.Path) -> None:
    """The tasks title's `N/M` counts a retired task as done, like a skipped one."""
    d = tmp_path / "obsolete1"
    d.mkdir()
    evs = [
        {"type": "session.start", "session_id": d.name, "mode": "run", "user_task": "t"},
        {
            "type": "graph.update",
            "cursor": "t3",
            "nodes": {
                "t1": {
                    "title": "first",
                    "parent_id": None,
                    "status": "obsolete",
                    "children": list[str](),
                },
                "t2": {
                    "title": "second",
                    "parent_id": None,
                    "status": "passed",
                    "children": list[str](),
                },
                "t3": {
                    "title": "third",
                    "parent_id": None,
                    "status": "pending",
                    "children": list[str](),
                },
            },
        },
    ]
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_dash(app, pilot)
            for _ in range(80):  # the reader thread folds the graph
                if len(app.state.tasks) == 3:
                    break
                await pilot.pause(0.05)
            await pilot.pause()
            assert app._dash.query_one("#plan", widgets.Tree).border_title == "tasks: 2/3"

    asyncio.run(scenario())


def test_the_dashboard_and_the_conversation_count_the_same_tool_calls(
    tmp_path: pathlib.Path,
) -> None:
    """The end line said `6 tool calls` and the table `tools: 7`: it counted the finish.

    The table holds a window of the calls, so its rows are no count of a longer run's either.
    """
    run = tmp_path / "counted"
    run.mkdir()
    nodes = {
        tid: {"title": tid, "status": "passed", "parent_id": None, "children": list[str]()}
        for tid in ("t1", "t2")
    }
    calls: list[dict[str, Any]] = [
        {"type": "tool.call", "name": "read_file", "call_id": n, "args_preview": {"path": "a"}}
        for n in range(60)
    ]
    finish = {"type": "tool.call", "name": "finish_session", "args_preview": {"summary": "ok"}}
    rows: list[dict[str, Any]] = [
        {"type": "session.start", "user_task": "t", "mode": "run"},
        {"type": "graph.update", "nodes": nodes, "cursor": "t1"},
        *calls[:58],
        {"type": "graph.update", "nodes": nodes, "cursor": "t2"},
        *calls[58:],
        {**finish, "call_id": 60},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    (run / "logs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            assert "60 tool calls" in app._conv._content.plain
            table = app._dash.query_one("#tools", widgets.DataTable)
            app._dash.render_state()
            assert table.border_title == "tools: 60"
            # A selected task counts its own, the finish made during it apart.
            app._dash._selected_task_id = "t2"
            app._dash.render_state()
            assert str(table.border_title).startswith("tools: 2 ")
            app._dash._selected_task_id = None
            # Each execution counts its own calls, in both views.
            with (run / "logs.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"type": "session.resume", "mode": "run"}) + "\n")
            await waits.wait_for(
                pilot,
                lambda: table.border_title == "tools: 0",
                "the new execution's count",
                pump=app._dash.render_state,
            )

    asyncio.run(scenario())


def test_a_finished_plans_deliverable_is_in_the_stream_pane(tmp_path: pathlib.Path) -> None:
    """A plan's end story shows plan.md, as the CLI and the web do."""
    d = tmp_path / "plan2"
    d.mkdir()
    (d / "manifest.json").write_text(
        json.dumps({"version": 0, "session_id": d.name, "mode": "plan", "user_task": "lay it out"}),
        encoding="utf-8",
    )
    evs = [
        {"type": "session.start", "session_id": d.name, "mode": "plan", "user_task": "lay it out"},
        {
            "type": "tool.call",
            "name": "finish_planning",
            "args_preview": {"summary": "Plan seeded."},
        },
        {"type": "tool.result", "name": "finish_planning", "ok": True, "summary": "ok"},
        {"type": "session.stop", "reason": "finish_planning", "verification": "passed"},
    ]
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")
    (d / "plan.md").write_text(
        "# Plan: lay it out\n\n## Tasks\n1. do the thing\n", encoding="utf-8"
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_dash(app, pilot)
            body = str(app._dash.query_one("#stream-body", widgets.Static).render())
            assert "planned" in body
            assert "Plan seeded." in body
            assert "1. do the thing" in body

    asyncio.run(scenario())


def test_a_finished_plans_conversation_ends_with_the_plan(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It ended at the summary, and only the dashboard showed the plan.

    The copy of the whole transcript holds it too. A follow-up takes it off the end: the new
    execution has not finished.
    """
    d = tmp_path / "plan3"
    d.mkdir()
    (d / "manifest.json").write_text(
        json.dumps({"version": 0, "session_id": d.name, "mode": "plan", "user_task": "lay it out"}),
        encoding="utf-8",
    )
    _append(
        d,
        {"type": "session.start", "session_id": d.name, "mode": "plan", "user_task": "lay it out"},
        {"type": "model.text_delta", "text": "I read the code."},
        {"type": "model.result", "actor": "worker"},
    )
    process.write_worker_pid(d, os.getpid())
    # The escape is one the terminal would obey.
    (d / "plan.md").write_text("# Plan: lay it out\n\n1. do \x1b[2Jthe thing\n", encoding="utf-8")
    plan = ["# Plan: lay it out", "1. do the thing"]
    copied: list[str] = []

    def copy(text: str, *, method: str) -> str:
        copied.append(text)
        return method

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")
            await pilot.pause()
            assert _said(app)[-1] == "I read the code."  # not finished: no plan yet
            _append(
                d, {"type": "session.stop", "reason": "finish_planning", "verification": "passed"}
            )
            process.clear_worker_pid(d)
            await waits.wait_for(pilot, lambda: _said(app)[-2:] == plan, "the plan")
            assert any(line.startswith("● planned") for line in _said(app))
            for _detail in range(3):
                app._conv.action_cycle_detail()
                await pilot.pause()
                assert _said(app)[-2:] == plan
            monkeypatch.setattr(app._conv, "_copy_text", copy)
            app._conv.action_copy()
            assert copied[0].split("\n")[-4:] == [plan[0], "", plan[1], ""]
            process.write_worker_pid(d, os.getpid())
            _append(d, {"type": "session.resume", "turn": 2, "mode": "plan"})
            await waits.wait_for(pilot, lambda: plan[1] not in _said(app), "the plan to go")

    asyncio.run(scenario())


def test_a_failed_finish_attempt_is_not_the_runs_end_story(tmp_path: pathlib.Path) -> None:
    """A rejected finish tool carries a proposed summary, not the run's end.

    When the execution later fails, the stream pane shows the failure without presenting that
    abandoned summary as its closing story.
    """
    d = tmp_path / "failed-finish"
    d.mkdir()
    events = [
        {"type": "session.start", "session_id": d.name, "mode": "run", "user_task": "t"},
        {"type": "model.call", "actor": "worker", "model": "m", "provider": "p"},
        {"type": "model.result", "actor": "worker", "ok": True, "text": "done"},
        {
            "type": "tool.call",
            "name": "finish_session",
            "args_preview": {"summary": "Everything passed."},
        },
        {
            "type": "tool.result",
            "name": "finish_session",
            "ok": False,
            "summary": "the verify gate failed",
        },
        {"type": "model.result", "actor": "worker", "ok": False, "error": "bad\nmodel name"},
        {
            "type": "session.stop",
            "reason": "provider_error",
            "summary": "provider error at turn 1 (HTTP 400)",
            "verification": "unverified",
        },
    ]
    (d / "logs.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_dash(app, pilot)
            body = str(app._dash.query_one("#stream-body", widgets.Static).render())
            assert "failed · provider error" in body
            assert "HTTP 400): bad model name" in body
            assert "Everything passed." not in body

    asyncio.run(scenario())


def test_the_header_names_the_pins_in_force(tmp_path: pathlib.Path) -> None:
    """The dashboard header lists the pinned instructions, as the web header does."""
    d = tmp_path / "pinned1"
    d.mkdir()
    evs = [
        {"type": "session.start", "session_id": d.name, "mode": "run", "user_task": "t"},
        {"type": "pin.restored", "pins": ["never touch tests"], "count": 1},
        {"type": "pin.added", "text": "keep the API stable", "chars": 19, "count": 2},
    ]
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_dash(app, pilot)
            top = str(app._dash.query_one("#top", widgets.Static).render())
            assert "pins: never touch tests | keep the API stable" in top

    asyncio.run(scenario())


def test_parked_run_tells_the_truth_on_every_pane(tmp_path: pathlib.Path, monkeypatch: Any) -> None:
    """A parked run's dashboard leads with the hub's words, and the composer routes to resume.

    The stream pane says parked, never "(waiting for the model…)".
    """
    spawned: list[tuple[str, str]] = []

    def _fake_resume(
        _cwd: pathlib.Path,
        rid: str,
        *,
        steer: str = "",
        preset: str = "",
        model: str = "",
        effort: str = "",
        config_paths: object = (),
        flags: object = (),
    ) -> str:
        spawned.append((rid, steer))
        return ""

    monkeypatch.setattr(spawn, "spawn_detached_resume", _fake_resume)
    _mk_parked(tmp_path / "parked1")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path / "parked1")
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_dash(app, pilot)
            assert app.session_controllable() is False  # resume is the one action
            top = str(app._dash.query_one("#top", widgets.Static).render())
            assert "parked · checkout busy" in top
            assert "task: fix the flaky test" in top  # manifest fallback, not a blank line
            body = str(app._dash.query_one("#stream-body", widgets.Static).render())
            assert "parked" in body
            assert "waiting for the model" not in body
            assert "working…" not in body
            # Both composer bars offer the resume action, not a dead-end steer.
            assert app._dash.query_one("#dash-input", composer.SteerInput).border_title == (
                "continue this session"
            )
            app.submit_instruction("go ahead")
            await app.workers.wait_for_complete()
            assert spawned == [("parked1", "go ahead")]

    asyncio.run(scenario())


def test_an_unreadable_run_tells_the_truth_on_the_stream_pane(tmp_path: pathlib.Path) -> None:
    """A session whose manifest will not parse reads "unreadable" on the header and the pane."""
    _mk_unreadable(tmp_path / "corrupt1")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path / "corrupt1")
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_dash(app, pilot)
            top = str(app._dash.query_one("#top", widgets.Static).render())
            assert "unreadable" in top
            body = str(app._dash.query_one("#stream-body", widgets.Static).render())
            assert "unreadable" in body
            assert "waiting for the model" not in body
            assert "working…" not in body

    asyncio.run(scenario())


@pytest.mark.parametrize("state", ["ran", "unstarted", "live"])
@pytest.mark.parametrize("damage", ["newer", "torn", "wrong"])
def test_every_surface_says_that_a_session_has_a_manifest_it_cannot_read(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    damage: str,
    state: str,
) -> None:
    """A session that ran read `failed` or `running`, with no word about its broken record."""
    from tests.unit import test_viewmodel_listing

    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    session = paths.state_dir(repo) / "sessions" / "runs" / "stuck-AAA111"
    test_viewmodel_listing.unreadable_record(session, damage)
    journal = session / "logs.jsonl"
    if state == "unstarted":
        journal.unlink()
    elif state == "live":
        journal.write_text('{"type": "session.start", "mode": "run", "user_task": "t"}\n')
        process.write_worker_pid(session, os.getpid())
    with pytest.raises(sessions_manifest.ManifestError) as raised:
        sessions_manifest.read_manifest(session)
    whole = str(raised.value)
    assert damage != "wrong" or whole == "base_sha: Input should be a valid string"
    lead = "running · unreadable manifest: " if state == "live" else "unreadable · "
    # The views share one status, whose reason is cut to 60 characters.
    label = lead + format.clip_cell(whole, 60)

    assert entry.main(["sessions", "list"]) == 0
    assert f"  {label}  " in capsys.readouterr().out
    (row,) = web_model.hub_payload(repo)["sessions"]
    assert row["status_label"] == label

    async def scenario() -> None:
        app = tui_home.Agent6HomeApp(paths.state_dir(repo), repo)
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            table = app.screen.query_one("#sessions", widgets.DataTable)
            # Where the reason does not fit, the words before its colon stand.
            assert str(table.get_row_at(0)[1]) in (label, lead.removesuffix(": "))

    asyncio.run(scenario())

    assert entry.main(["sessions", "show", session.name]) == 0
    out = capsys.readouterr().out
    (line,) = [text for text in out.splitlines() if text.startswith("status:")]
    worker = f"  (worker pid {os.getpid()} alive)" if state == "live" else ""
    assert line == f"status:     {lead}{whole}{worker}"
    assert out.count(whole) == 1 and "\nresume" not in out
    assert entry.main(["sessions", "show", session.name, "--json"]) == 0
    facts = json.loads(capsys.readouterr().out)
    assert (facts["status"], facts["status_label"]) == (lead.partition(" ")[0], lead + whole)
    assert facts["status_detail"] == ("" if state == "live" else whole)


@pytest.mark.parametrize("width", [80, 60])
@pytest.mark.parametrize("damage", ["newer", "torn", "wrong"])
def test_a_run_whose_manifest_cannot_be_read_says_why_in_its_composer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, damage: str, width: int
) -> None:
    """Its composer offered "continue this session", and Enter spawned a resume that refused.

    The refusal then sat in the border title, which an 80-column terminal cut before the remedy;
    the empty bar holds it whole, wrapped. Session > Fork, which reads the manifest too, is dimmed.
    """
    from tests.unit import test_viewmodel_listing

    spawned: list[str] = []
    notes: list[str] = []

    def _fake_resume(_cwd: pathlib.Path, rid: str, **_kw: object) -> str:
        spawned.append(rid)
        return ""

    monkeypatch.setattr(spawn, "spawn_detached_resume", _fake_resume)
    d = tmp_path / "stuck-run"
    test_viewmodel_listing.unreadable_record(d, damage)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        original = app.notify

        def spy(message: Any, *args: Any, **kwargs: Any) -> None:
            notes.append(str(message))
            original(message, *args, **kwargs)

        monkeypatch.setattr(app, "notify", spy)
        async with app.run_test(size=(width, 24)) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")
            bar = app._conv.query_one("#conv-input", composer.SteerInput)
            await waits.wait_for(
                pilot, lambda: str(bar.border_title) == "cannot resume", "the refusal title"
            )
            refusal = str(bar.placeholder)
            assert refusal.startswith("unreadable manifest: ")
            await pilot.pause()
            shown = " ".join(bar.render_line(y).text for y in range(bar.content_size.height))
            assert " ".join(shown.split()) == refusal
            assert not app._conv.query_one("#conv-resume", composer.ResumeOptions).display
            assert app._conv.check_action("resume", ()) is None
            assert app._conv.check_action("fork", ()) is None
            app.submit_instruction("carry on")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert spawned == []
            assert f"cannot resume stuck-run: {refusal}" in notes
            await _open_dash(app, pilot)
            dash = app._dash.query_one("#dash-input", composer.SteerInput)
            assert (str(dash.border_title), dash.placeholder) == ("cannot resume", refusal)
            assert not app._dash.query_one("#dash-resume", composer.ResumeOptions).display

    asyncio.run(scenario())


def test_an_ended_child_closes_its_composer_with_the_reason_sessions_show_prints(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its composer offered "continue this session", and Enter spawned a resume that refused.

    Session > Fork, which the reason names, stays offered.
    """
    from agent6.viewmodel import listing
    from tests.unit import test_viewmodel_listing

    spawned: list[str] = []
    notes: list[str] = []

    def _fake_resume(_cwd: pathlib.Path, rid: str, **_kw: object) -> str:
        spawned.append(rid)
        return ""

    monkeypatch.setattr(spawn, "spawn_detached_resume", _fake_resume)
    d = tmp_path / "child-run"
    test_viewmodel_listing.ended_record(d, child_of="parent-run")
    blocker = listing.resume_blocker(d)
    assert '`agent6 fork child-run --steer "..."`' in blocker

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        original = app.notify

        def spy(message: Any, *args: Any, **kwargs: Any) -> None:
            notes.append(str(message))
            original(message, *args, **kwargs)

        monkeypatch.setattr(app, "notify", spy)
        async with app.run_test(size=(120, 24)) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")
            bar = app._conv.query_one("#conv-input", composer.SteerInput)
            await waits.wait_for(
                pilot, lambda: str(bar.border_title) == "cannot resume", "the refusal title"
            )
            assert bar.placeholder == blocker
            assert not app._conv.query_one("#conv-resume", composer.ResumeOptions).display
            assert app._conv.check_action("resume", ()) is None
            assert app._conv.check_action("fork", ())
            app.submit_instruction("carry on")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert spawned == []
            assert f"cannot resume child-run: {blocker}" in notes
            await _open_dash(app, pilot)
            dash = app._dash.query_one("#dash-input", composer.SteerInput)
            assert (str(dash.border_title), dash.placeholder) == ("cannot resume", blocker)

    asyncio.run(scenario())


def test_the_palette_leaves_out_an_action_the_menu_dims(tmp_path: pathlib.Path) -> None:
    """Ctrl+P offered Session > Resume this session, dimmed on a record whose resume refuses."""
    from tests.unit import test_viewmodel_listing

    d = tmp_path / "stuck-run"
    test_viewmodel_listing.unreadable_record(d, "torn")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")
            assert app._conv.check_action("resume", ()) is None
            offered = [item.label for item, _, _ in app._conv.palette_commands()]
            assert "Resume this session" not in offered
            assert "Delete this session…" in offered

    asyncio.run(scenario())


def test_a_resume_from_the_composer_carries_the_picked_preset(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """A run that is not live shows the preset and model pickers above its composer.

    The picks ride the detached resume as `--preset` and `--model`; a refused spawn says why.
    """
    spawned: list[tuple[str, str, str, str]] = []
    notes: list[str] = []

    def _fake_resume(
        _cwd: pathlib.Path,
        rid: str,
        *,
        steer: str = "",
        preset: str = "",
        model: str = "",
        effort: str = "",
        config_paths: object = (),
        flags: object = (),
    ) -> str:
        spawned.append((rid, steer, preset, model))
        return "the checkout is busy" if steer == "refuse me" else ""

    monkeypatch.setattr(spawn, "spawn_detached_resume", _fake_resume)

    def _presets(_cwd: pathlib.Path, _cp: object) -> list[str]:
        return ["no_review", "review"]

    def _rows(
        _cwd: pathlib.Path,
        _cp: object,
        *,
        preset: str = "",
        picked: str = "",
        session_dir: pathlib.Path | None = None,
    ) -> list[choices.Row]:
        del picked, session_dir
        first = f"o/{preset or 'a'} (config default)"
        return [choices.Row("", first), choices.Row("o/a", "o/a"), choices.Row("o/b", "o/b")]

    monkeypatch.setattr(layer_presets, "available_preset_names", _presets)
    monkeypatch.setattr(choices, "model_rows", _rows)
    _mk_parked(tmp_path / "parked2")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path / "parked2")
        original = app.notify

        def spy(message: Any, *args: Any, **kwargs: Any) -> None:
            notes.append(str(message))
            original(message, *args, **kwargs)

        monkeypatch.setattr(app, "notify", spy)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")
            row = app._conv.query_one("#conv-resume", composer.ResumeOptions)
            await waits.wait_for(pilot, lambda: row.display, "the resume row")
            preset_options = row.query_one("#resume-preset", widgets.Select)._options
            assert [value for _label, value in preset_options] == ["", "no_review", "review"]
            model_options = row.query_one("#resume-model", widgets.Select)._options
            assert [value for _label, value in model_options] == ["", "o/a", "o/b"]
            row.query_one("#resume-preset", widgets.Select).value = "no_review"
            row.query_one("#resume-model", widgets.Select).value = "o/b"
            await pilot.pause()
            assert app.resume_picks == choices.Picks("no_review", "o/b")
            app.submit_instruction("go ahead")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert spawned == [("parked2", "go ahead", "no_review", "o/b")]
            assert not any("resuming parked2" in note for note in notes)
            app.action_resume()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert spawned[-1] == ("parked2", "", "no_review", "o/b")
            assert any(
                "under preset no_review, model o/b in the background" in note for note in notes
            )
            # The dashboard's pickers show the same choices.
            await _open_dash(app, pilot)
            dash_row = app._dash.query_one("#dash-resume", composer.ResumeOptions)
            await waits.wait_for(pilot, lambda: dash_row.display, "the dashboard's row")
            preset = dash_row.query_one("#resume-preset", widgets.Select)
            model = dash_row.query_one("#resume-model", widgets.Select)
            assert preset.value == "no_review"
            assert model.value == "o/b"
            preset.value = ""
            model.value = ""
            await pilot.pause()
            app.submit_instruction("use the recorded choices")
            await app.workers.wait_for_complete()
            assert spawned[-1] == ("parked2", "use the recorded choices", "", "")
            app.submit_instruction("refuse me")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert any("the checkout is busy" in note for note in notes)
            assert dash_row.display
            assert app._dash.query_one("#dash-input", composer.SteerInput).mode == "resume"

    asyncio.run(scenario())


def test_resume_row_keeps_a_config_selected_recorded_model(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The resume row selects the recorded model and offers the current config route."""
    config = tmp_path / "config.toml"
    config.write_text(
        '[providers.o]\nbackend = "openai"\nbase_url = "https://x/v1"\n'
        '[models.worker]\nmodel = "o/configured"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    session = tmp_path / "recorded1"
    _mk_parked(session)
    manifest = session / "manifest.json"
    body = json.loads(manifest.read_text())
    body["models"] = {"driver": {"provider": "o", "model": "recorded"}}
    manifest.write_text(json.dumps(body))

    async def scenario() -> None:
        app = tui_app.Agent6TUI(session, config_paths=(config,))
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "conversation")
            row = app._conv.query_one("#conv-resume", composer.ResumeOptions)
            await waits.wait_for(pilot, lambda: row.display, "resume row")
            picker = row.query_one("#resume-model", widgets.Select)
            assert picker.value == ""
            options = picker._options
            assert str(options[0][0]) == "o/recorded (as recorded)"
            assert "o/configured" in [value for _, value in options]

    asyncio.run(scenario())


def test_the_resume_rows_name_what_a_bare_resume_runs_under(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """Each resume picker's first entry names what a resume without the flag runs under."""
    from textual.widgets._select import SelectCurrent

    def _presets(_cwd: pathlib.Path, _cp: object) -> list[str]:
        return ["no_review"]

    def _label(_cwd: pathlib.Path, _cp: object, _dir: pathlib.Path) -> str:
        return "fast (as recorded)"

    def _rows(
        _cwd: pathlib.Path,
        _cp: object,
        *,
        preset: str = "",
        picked: str = "",
        session_dir: pathlib.Path | None = None,
    ) -> list[choices.Row]:
        del picked, session_dir
        first = f"o/{preset or 'a'} (config default)"
        return [choices.Row("", first), choices.Row("o/a", "o/a"), choices.Row("o/b", "o/b")]

    monkeypatch.setattr(layer_presets, "available_preset_names", _presets)
    monkeypatch.setattr(choices, "model_rows", _rows)
    monkeypatch.setattr(choices, "resume_preset_label", _label)
    _mk_parked(tmp_path / "parked3")

    def labels(row: composer.ResumeOptions) -> tuple[str, str]:
        """Each picker's first entry, whatever is picked."""
        pickers = (row.query_one(f"#resume-{name}", widgets.Select) for name in ("preset", "model"))
        first = tuple(str(p._options[0][0]) for p in pickers)
        return first[0], first[1]

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path / "parked3")
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")
            row = app._conv.query_one("#conv-resume", composer.ResumeOptions)
            await waits.wait_for(pilot, lambda: row.display, "the resume row")
            await pilot.pause()
            assert labels(row) == ("fast (as recorded)", "o/a (config default)")
            preset = row.query_one("#resume-preset", widgets.Select)
            assert str(preset.query_one(SelectCurrent).label) == "fast (as recorded)"
            row.query_one("#resume-model", widgets.Select).value = "o/b"
            row.query_one("#resume-preset", widgets.Select).value = "no_review"
            await pilot.pause()
            await pilot.pause()
            assert labels(row) == ("fast (as recorded)", "o/no_review (config default)")
            assert app.resume_picks == choices.Picks("no_review", "o/b")
            assert row.query_one("#resume-model", widgets.Select).value == "o/b"
            await _open_dash(app, pilot)
            dash_row = app._dash.query_one("#dash-resume", composer.ResumeOptions)
            await waits.wait_for(pilot, lambda: dash_row.display, "the dashboard's row")
            await pilot.pause()
            assert labels(dash_row) == ("fast (as recorded)", "o/no_review (config default)")
            assert dash_row.query_one("#resume-model", widgets.Select).value == "o/b"

    asyncio.run(scenario())


def test_dead_worker_leads_with_the_hub_word_dead(tmp_path: pathlib.Path) -> None:
    """The top-line label for a lost worker is "dead", the hub row's word for the same probe."""
    _mk_crashed(tmp_path / "crashed1")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path / "crashed1")
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_dash(app, pilot)
            await waits.wait_for(pilot, lambda: app.worker_lost, "the dead-worker probe")
            app._tick()
            await pilot.pause()
            top = str(app._dash.query_one("#top", widgets.Static).render())
            assert "dead" in top
            assert "worker exited" not in top  # the label is the hub's word
            body = str(app._dash.query_one("#stream-body", widgets.Static).render())
            assert "worker exited without finishing" in body  # the detail stays

    asyncio.run(scenario())


def test_dead_worker_stream_pane_drops_stale_partial_text(tmp_path: pathlib.Path) -> None:
    """A partial response left in flight by a worker death is not live output."""
    d = tmp_path / "crashed-stream"
    _mk_crashed(d)
    with (d / "logs.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {"type": "model.text_delta", "actor": "worker", "text": "partial stale answer"}
            )
            + "\n"
        )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_dash(app, pilot)
            await waits.wait_for(pilot, lambda: app.worker_lost, "the dead-worker probe")
            await waits.wait_for(
                pilot,
                lambda: (
                    app.state.last_model_call is not None
                    and bool(app.state.last_model_call.streamed_text)
                ),
                "the partial response",
            )
            app._dash.render_heartbeat()
            await pilot.pause()
            body = str(app._dash.query_one("#stream-body", widgets.Static).render())
            assert "worker exited without finishing" in body
            assert "partial stale answer" not in body

    asyncio.run(scenario())


def test_words_that_a_row_takes_along_mid_call_show_once(tmp_path: pathlib.Path) -> None:
    """A child's end moved the words before it to the scrollback, and the live pane kept them."""
    d = tmp_path / "parts-AAA111"
    _mk_crashed(d)
    (d / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")  # its call streams

    def say(*rows: dict[str, object]) -> None:
        with (d / "logs.jsonl").open("a", encoding="utf-8") as fh:
            fh.writelines(json.dumps({"actor": "worker", **row}) + "\n" for row in rows)

    say({"type": "model.text_delta", "text": "First part."})
    child: dict[str, object] = {"type": "parallel.child_activity", "child": "kid-AAA111"}
    child["activity"] = "finished"

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(100, 30)) as pilot:
            live = app._conv.query_one("#conv-live", widgets.Static)
            await waits.wait_for(pilot, lambda: str(live.render()) == "First part.", "the words")
            say(child, {"type": "model.text_delta", "text": " Second part."})
            await waits.wait_for(
                pilot, lambda: "kid-AAA111" in app._conv._content.plain, "the child's end"
            )
            assert app._conv._content.plain.count("First part.") == 1
            await waits.wait_for(
                pilot, lambda: str(live.render()) == "Second part.", "only the words after it"
            )
            say({"type": "model.result", "ok": True, "text": "First part. Second part."})
            await waits.wait_for(
                pilot, lambda: "Second part." in app._conv._content.plain, "the rest of the words"
            )
            assert app._conv._content.plain.count("part.") == 2

    asyncio.run(scenario())


def test_crash_then_resume_recovers_liveness(tmp_path: pathlib.Path) -> None:
    """The dead-worker state is derived, not latched: a resume in place clears it.

    A one-way latch kept "worker exited" painted over the live execution and dropped input.
    """
    d = tmp_path / "revived1"
    _mk_crashed(d)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_dash(app, pilot)
            await waits.wait_for(pilot, lambda: app.worker_lost, "the dead-worker probe")
            # The operator resumes: a new execution appends to the log with a live worker pid.
            with (d / "logs.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"type": "session.resume", "turn": 2}) + "\n")
                fh.write(json.dumps({"type": "model.call", "actor": "worker", "model": "m"}) + "\n")
            (d / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
            await waits.wait_for(
                pilot, lambda: not app.worker_lost, "liveness to recover after resume"
            )
            assert app.session_controllable() is True
            app._heartbeat_at = 0.0
            app._tick()
            await pilot.pause()
            top = str(app._dash.query_one("#top", widgets.Static).render())
            assert "dead" not in top and "worker exited" not in top
            # Both bars agree on the live mode, the covered conversation's too.
            assert app._dash.query_one("#dash-input", composer.SteerInput).mode == "steer"
            assert app._conv.query_one("#conv-input", composer.SteerInput).mode == "steer"

    asyncio.run(scenario())


def test_the_notice_of_a_stop_to_come_goes_when_the_session_ends(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`ID stops after its current turn` stood beside the end line of the stopped session."""
    d = tmp_path / "stopping-run"
    _mk_crashed(d)
    process.write_worker_pid(d, os.getpid(), "execution-1")
    # No notice leaves by its own clock here.
    monkeypatch.setattr(tui_app.Agent6TUI, "NOTIFICATION_TIMEOUT", 60.0)
    notice = "stopping-run stops after its current turn"

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(120, 40), notifications=True) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")

            def shown() -> list[str]:
                return [str(toast.render()) for toast in app.screen.query("Toast")]

            app.notify("some other notice")
            app._stop_session(after_turn=True)
            app._stop_session(after_turn=True)
            await waits.wait_for(pilot, lambda: shown().count(notice) == 2, "both stop notices")
            _append(d, {"type": "session.stop", "reason": "steer_abort", "last_turn": 1})
            process.clear_worker_pid(d)
            await waits.wait_for(pilot, lambda: notice not in shown(), "the stop notices to go")
            assert shown() == ["some other notice"]

    asyncio.run(scenario())


def test_conversation_bar_tells_the_truth_about_a_dead_worker(tmp_path: pathlib.Path) -> None:
    """The conversation view keys its composer on the host's liveness, not its own events.

    A worker killed without a session.stop relabels the bar to resume.
    """
    d = tmp_path / "convdead1"
    _mk_crashed(d)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")
            app._heartbeat_at = 0.0
            app._tick()
            await waits.wait_for(pilot, lambda: app.worker_lost, "the dead-worker probe")
            app._heartbeat_at = 0.0
            app._tick()
            await pilot.pause()
            bar = app._conv.query_one("#conv-input", composer.SteerInput)
            assert bar.border_title == "continue this session"

    asyncio.run(scenario())


def test_a_dead_workers_open_call_settles_into_the_scrollback(tmp_path: pathlib.Path) -> None:
    """A worker killed mid-command settles its open call as one that never returned."""
    d = tmp_path / "convdead2"
    _mk_crashed(d)
    with (d / "logs.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "type": "tool.call",
                    "name": "run_command",
                    "args_preview": {"argv": ["sleep", "60"]},
                }
            )
            + "\n"
        )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")
            app._heartbeat_at = 0.0
            app._tick()
            await waits.wait_for(pilot, lambda: app.worker_lost, "the dead-worker probe")
            app._conv._poll()
            await pilot.pause()
            body = "\n".join(
                str(w.content) for w in app._conv.query(".conv-chunk").results(widgets.Static)
            )
            assert "→ run_command  sleep 60" in body
            assert "no result (the execution died)" in body
            assert "running" not in body

    asyncio.run(scenario())


def test_conversation_composer_routes_through_the_host_parser(tmp_path: pathlib.Path) -> None:
    """A composer line on the conversation view routes through the host's submit_instruction.

    `/compact <focus>` becomes a compaction request, not a literal steer.
    """
    d = tmp_path / "convcompact1"
    d.mkdir()
    (d / "manifest.json").write_text("{}")
    (d / "logs.jsonl").write_text(
        "".join(
            json.dumps(e) + "\n"
            for e in (
                {"type": "session.start", "session_id": d.name, "mode": "run", "user_task": "t"},
                {"type": "model.call", "actor": "worker", "model": "m", "provider": "p"},
            )
        ),
        encoding="utf-8",
    )
    (d / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")  # live

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")
            app._heartbeat_at = 0.0
            app._tick()
            await pilot.pause()
            bar = app._conv.query_one("#conv-input", composer.SteerInput)
            bar.post_message(composer.SteerInput.Submitted("/compact keep the auth decisions"))
            await pilot.pause()
            await pilot.pause()
            assert (d / "compact.request").read_text(encoding="utf-8") == (
                "keep the auth decisions"
            )
            assert not (d / "steer.answer").exists()
            assert not (d / "steer.request").exists()

    asyncio.run(scenario())


def _mk_blocked(d: pathlib.Path, *, alive: bool) -> None:
    """A run blocked on an unanswered approval, with a live or dead worker."""
    d.mkdir(parents=True, exist_ok=True)
    evs = [
        {"type": "session.start", "session_id": d.name, "mode": "run", "user_task": "t"},
        {"type": "approval.prompt", "id": "ap1", "prompt": "Allow run_command: pytest"},
    ]
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")
    (d / "worker.pid").write_text(
        f"{os.getpid()}\nturn" if alive else "999999999", encoding="utf-8"
    )


def test_dead_run_pops_no_approval_modal(tmp_path: pathlib.Path) -> None:
    """Allow/Deny is not offered over a dead worker's unanswered prompt.

    The fold keeps the prompt past the death, clearing only on an answer or an execution boundary.
    """
    d = tmp_path / "ghost1"
    _mk_blocked(d, alive=False)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")
            await waits.wait_for(pilot, lambda: bool(app.state.approvals), "the prompt to fold")
            app._heartbeat_at = 0.0
            app._tick()
            await pilot.pause()
            assert not isinstance(app.screen, screen.ModalScreen)
            assert not (d / "approvals" / "ap1.answer").exists()

    asyncio.run(scenario())


def _approval_ready(app: tui_app.Agent6TUI) -> bool:
    # The conversation screen renders an approval inline, the composer keeping focus.
    bar = app._conv.query_one("#conv-input", composer.SteerInput)
    return _screen_is(app, "_conv") and waits.answerable(app._conv) and app.focused is bar


def test_screen_probe_tolerates_an_empty_stack(tmp_path: pathlib.Path) -> None:
    """`app.screen` raising ScreenStackError inside a poll reads as "not yet"."""
    app = tui_app.Agent6TUI(tmp_path)  # never run: the screen stack is empty
    with pytest.raises(textual_app.ScreenStackError):
        _ = app.screen
    assert _screen_is(app, "_conv") is False
    # The app's own probe answers None instead of raising.
    assert app._screen_or_none() is None


def test_live_run_still_gets_the_inline_approval(tmp_path: pathlib.Path) -> None:
    # The converse: gating on liveness must not cost the live run its approval row.
    d = tmp_path / "blocked1"
    _mk_blocked(d, alive=True)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: _approval_ready(app), "the approval row")

    asyncio.run(scenario())


def test_answer_after_death_reports_instead_of_writing(tmp_path: pathlib.Path) -> None:
    """The approval row is withdrawn when the worker dies; the prompt stays visible as a fact."""
    d = tmp_path / "dies-mid-modal"
    _mk_blocked(d, alive=True)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: _approval_ready(app), "the approval row")
            (d / "worker.pid").write_text("999999999", encoding="utf-8")
            app._heartbeat_at = 0.0
            app._tick()
            await waits.wait_for(pilot, lambda: app.worker_lost, "the dead-worker probe")
            app._conv._poll()
            await pilot.pause()
            await pilot.press("a")  # the row is gone: the key answers nothing
            await pilot.pause()
            assert not (d / "approvals" / "ap1.answer").exists()
            assert not app._conv.query(composer.ApprovalRow)
            item = app._conv.query_one("#conv-approval", widgets.Static)
            assert "approval pending when the execution ended" in str(item.render())

    asyncio.run(scenario())


def test_exit_on_end_holds_over_a_ghost_prompt_and_ctrl_q_leaves(tmp_path: pathlib.Path) -> None:
    """A dead run's dashboard holds deliberately: the header names the state and the leave key."""
    d = tmp_path / "ghost2"
    _mk_blocked(d, alive=False)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d, exit_on_end=True)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: app._end_hold, "the end hold")
            assert "Ctrl+Q to leave" in app.sub_title
            assert app.is_running
            await pilot.press("ctrl+q")
            deadline = time.monotonic() + 5.0
            while app.is_running and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            assert not app.is_running, "ctrl+q did not leave the held dashboard"

    asyncio.run(scenario())


def test_end_hold_header_keeps_the_shared_status_reason(tmp_path: pathlib.Path) -> None:
    """The run header cannot shorten the hub's qualified status to one word."""
    d = tmp_path / "failed"
    d.mkdir()
    app = tui_app.Agent6TUI(d)
    app.dir_status = ("failed", format.StopCode("provider_error"))
    app._end_hold = True

    assert "failed · provider error" in app.run_title()


def test_finished_run_holds_the_dashboard_until_the_user_leaves(tmp_path: pathlib.Path) -> None:
    """The dashboard holds on session.stop, so the payoff stays on screen.

    The header says how to leave, and the composer routes a typed follow-up to resume.
    """
    d = tmp_path / "done1"
    d.mkdir(parents=True)
    evs = [
        {"type": "session.start", "session_id": d.name, "mode": "run", "user_task": "t"},
        {
            "type": "session.stop",
            "reason": "finish_session",
            "last_turn": 2,
            "verification": "passed",
        },
    ]
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d, exit_on_end=True)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: app._end_hold, "the end hold")
            assert app.is_running
            # The hold leads with the hub's own status word ("passed" here).
            assert "passed" in app.sub_title and "Ctrl+Q to leave" in app.sub_title
            # A screen stamping its title AFTER the hold began (the mount /
            # A title stamped after the hold began must not wipe it: titles compute at stamp time.
            app._conv.on_screen_resume()
            assert "passed" in app.sub_title and "Ctrl+Q to leave" in app.sub_title
            assert "· t ·" in app.sub_title, "the live task name, not the dir fallback"
            await _open_dash(app, pilot)
            assert app._dash.query_one("#dash-input", composer.SteerInput).border_title == (
                "what should it do next"  # finish_session over a green tree: new work only
            )

    asyncio.run(scenario())


def test_a_finished_log_is_folded_before_the_first_paint(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A finished run opens with its last actor and end story.

    Before the reader replays the journal, the header already names the last call's actor and model.
    """
    d = tmp_path / "seeded"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "mode": "run",
                "session_id": d.name,
                "user_task": "t",
                "models": {"driver": {"provider": "p", "model": "manifest-model"}},
            }
        ),
        encoding="utf-8",
    )
    evs = [
        {"type": "session.start", "session_id": d.name, "mode": "run", "user_task": "t"},
        {"type": "model.call", "actor": "worker", "model": "last-model", "provider": "p"},
        {"type": "model.result", "actor": "worker", "ok": True, "text": "done"},
        {"type": "tool.call", "name": "finish_session", "args_preview": {"summary": "All done."}},
        {"type": "tool.result", "name": "finish_session", "ok": True, "summary": "ok"},
        {
            "type": "session.stop",
            "reason": "finish_session",
            "last_turn": 1,
            "verification": "passed",
        },
    ]
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")

    reader_go = threading.Event()
    real_tail_events = tail.tail_events

    def held_reader(path: pathlib.Path, **kwargs: Any) -> Any:
        if kwargs.get("follow"):
            reader_go.wait(timeout=5)
        yield from real_tail_events(path, **kwargs)

    monkeypatch.setattr(tail, "tail_events", held_reader)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d, exit_on_end=True)
        try:
            async with app.run_test(size=(140, 40)) as pilot:
                await _open_dash(app, pilot)
                assert state_view.status_facts(app.state).finished
                top = str(app._dash.query_one("#top", widgets.Static).render())
                body = str(app._dash.query_one("#stream-body", widgets.Static).render())
                assert "actor: worker / last-model" in top
                assert "passed" in top
                assert "passed" in body and "All done." in body
                assert "waiting for the model" not in body
                reader_go.set()
        finally:
            reader_go.set()

    asyncio.run(scenario())


def test_a_resumed_execution_drops_the_prior_executions_actor_and_finish_story(
    tmp_path: pathlib.Path,
) -> None:
    """An execution boundary makes the prior call and finish summary historical.

    Until the resumed execution calls a model, its header falls back to the manifest; if the new
    execution then stops, its end story does not repeat the prior execution's summary.
    """
    d = tmp_path / "resumed-story"
    d.mkdir()
    logs = d / "logs.jsonl"
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "mode": "run",
                "session_id": d.name,
                "user_task": "t",
                "models": {"driver": {"provider": "p", "model": "next-model"}},
            }
        ),
        encoding="utf-8",
    )
    first_execution = [
        {"type": "session.start", "session_id": d.name, "mode": "run", "user_task": "t"},
        {"type": "model.call", "actor": "worker", "model": "old-model", "provider": "p"},
        {"type": "model.result", "actor": "worker", "ok": True, "text": "done"},
        {
            "type": "tool.call",
            "name": "finish_session",
            "args_preview": {"summary": "First execution done."},
        },
        {"type": "tool.result", "name": "finish_session", "ok": True, "summary": "ok"},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    logs.write_text(
        "".join(json.dumps(event) + "\n" for event in first_execution), encoding="utf-8"
    )

    def append(*events: dict[str, object]) -> None:
        with logs.open("a", encoding="utf-8") as fh:
            for event in events:
                fh.write(json.dumps(event) + "\n")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_dash(app, pilot)
            assert "First execution done." in str(
                app._dash.query_one("#stream-body", widgets.Static).render()
            )

            (d / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
            append({"type": "session.resume", "turn": 2, "mode": "run"})
            await waits.wait_for(pilot, lambda: not app.state.finished, "the resumed execution")
            app._tick()
            await pilot.pause()
            top = str(app._dash.query_one("#top", widgets.Static).render())
            body = str(app._dash.query_one("#stream-body", widgets.Static).render())
            assert "actor: worker / next-model" in top
            assert "old-model" not in top
            assert "First execution done." not in body

            append(
                {"type": "model.call", "actor": "worker", "model": "new-model", "provider": "p"},
                {"type": "model.result", "actor": "worker", "ok": True, "text": "stopping"},
                {"type": "session.stop", "reason": "steer_abort", "verification": "not_applicable"},
            )
            await waits.wait_for(pilot, lambda: app.state.finished, "the resumed execution's end")
            app._tick()
            await pilot.pause()
            top = str(app._dash.query_one("#top", widgets.Static).render())
            body = str(app._dash.query_one("#stream-body", widgets.Static).render())
            assert "actor: worker / new-model" in top
            assert "stopped" in body
            assert "First execution done." not in body

    asyncio.run(scenario())


def test_dead_pane_hints_point_at_controls_that_exist(tmp_path: pathlib.Path) -> None:
    """The dead, parked and created hints point at the composer's Enter, not a removed r key."""
    d = tmp_path / "crashed-hint"
    _mk_crashed(d)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_dash(app, pilot)
            await waits.wait_for(pilot, lambda: app.worker_lost, "the dead-worker probe")
            app._tick()
            await pilot.pause()
            body = str(app._dash.query_one("#stream-body", widgets.Static).render())
            assert "press r" not in body
            assert "Enter resumes" in body

    asyncio.run(scenario())


def test_spinners_run_only_during_a_model_call_and_the_composer_follows_liveness(
    tmp_path: pathlib.Path,
) -> None:
    """A live worker is not proof that a model call is running.

    Before its first call and after its last result, both views stay still; session.stop, not
    model.result, changes both composers from steer to resume.
    """
    d = tmp_path / "call-edges"
    d.mkdir()
    logs = d / "logs.jsonl"
    logs.write_text("", encoding="utf-8")
    (d / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "mode": "run",
                "session_id": d.name,
                "user_task": "t",
                "models": {"driver": {"provider": "p", "model": "m"}},
            }
        ),
        encoding="utf-8",
    )

    def append(*events: dict[str, object]) -> None:
        with logs.open("a", encoding="utf-8") as fh:
            for event in events:
                fh.write(json.dumps(event) + "\n")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")
            conv_live = app._conv.query_one("#conv-live", widgets.Static)
            conv_bar = app._conv.query_one("#conv-input", composer.SteerInput)
            await waits.wait_for(pilot, lambda: conv_bar.mode == "steer", "the starting steer bar")
            assert conv_bar.border_title == "message the session"
            app._conv._poll()
            assert not conv_live.display
            conv_spin = app._conv._spin
            app._conv._poll()
            assert app._conv._spin == conv_spin
            dash_spin = app.spin
            app._heartbeat_at = 0.0
            app._tick()
            assert app.spin == dash_spin

            append(
                {"type": "session.start", "session_id": d.name, "mode": "run", "user_task": "t"},
                {"type": "model.call", "actor": "worker", "model": "m", "provider": "p"},
            )
            await waits.wait_for(
                pilot,
                lambda: (
                    app.state.last_model_call is not None and app.state.last_model_call.in_flight
                ),
                "the model call",
            )
            dash_spin = app.spin
            app._heartbeat_at = 0.0
            app._tick()
            assert app.spin == dash_spin + 1
            conv_spin = app._conv._spin
            app._conv._poll()
            assert app._conv._spin == conv_spin + 1

            append({"type": "model.result", "actor": "worker", "ok": True, "text": "done"})
            await waits.wait_for(
                pilot,
                lambda: (
                    app.state.last_model_call is not None
                    and not app.state.last_model_call.in_flight
                ),
                "the model result",
            )
            assert conv_bar.mode == "steer"
            dash_spin = app.spin
            app._heartbeat_at = 0.0
            app._tick()
            assert app.spin == dash_spin
            app._conv._poll()
            assert not conv_live.display

            append(
                {
                    "type": "session.stop",
                    "reason": "finish_session",
                    "last_turn": 1,
                    "verification": "passed",
                }
            )
            await waits.wait_for(pilot, lambda: app.state.finished, "the session end")
            assert conv_bar.mode == "resume"
            await _open_dash(app, pilot)
            assert app._dash.query_one("#dash-input", composer.SteerInput).mode == "resume"

    asyncio.run(scenario())


def test_waiting_run_pane_says_waiting_not_working(tmp_path: pathlib.Path) -> None:
    """A run blocked on a prompt says it is waiting on the operator in the stream pane too."""
    d = tmp_path / "blocked-pane"
    _mk_blocked(d, alive=True)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            # Deny writes only the bridge file; no answer event lands, so the run stays waiting.
            await waits.wait_for(pilot, lambda: _approval_ready(app), "the approval row")
            await waits.focus_answers(app._conv, pilot)
            await pilot.press("d")
            await _open_dash(app, pilot)
            await waits.wait_for(pilot, lambda: app.dir_status[0] == "waiting", "the waiting word")

            def pane() -> str:
                # The fold lands in the reader thread, so the pane follows a tick later.
                app._tick()
                return str(app._dash.query_one("#stream-body", widgets.Static).render())

            await waits.wait_for(
                pilot, lambda: "waiting · needs answer" in pane(), "the waiting pane"
            )
            assert "working…" not in pane()

    asyncio.run(scenario())


def test_prompt_and_answer_events_update_the_chip_immediately(tmp_path: pathlib.Path) -> None:
    """The header chip flips on the prompt/answer event itself, never a heartbeat later.

    Filmed on the dashboard: the log pane already showed approval.answer + verify.end while the chip
    still read "waiting · needs answer": the synchronous dir-status refresh covered only session
    boundaries, so the chip (and both composer bars) lagged the fold by up to ~1s. Asserted with NO
    awaits between the event and the read, so the heartbeat cannot mask the regression.
    """
    d = tmp_path / "live1"
    d.mkdir(parents=True)
    evs = [
        {"type": "session.start", "session_id": d.name, "mode": "run", "user_task": "t"},
        {"type": "model.call", "actor": "worker", "model": "m", "provider": "p"},
    ]
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")
    (d / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")  # a live worker

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_dash(app, pilot)
            assert app.dir_status[1] != "needs answer"
            # The prompt arrives: the chip says so at once.
            app._handle_event({"type": "approval.prompt", "id": "approval-1", "prompt": "run x?"})
            assert app.dir_status == ("waiting", "needs answer")
            # The answer lands: the chip clears at once.
            app._handle_event({"type": "approval.answer", "id": "approval-1", "approved": True})
            assert app.dir_status[1] != "needs answer"

    asyncio.run(scenario())


def test_dashboard_header_says_where_the_changes_are(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The header carries the run's branch line, as the web header and `sessions show` do."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-C", str(repo)]
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t"}
    env["GIT_COMMITTER_EMAIL"] = "t@t"
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "base"], check=True, env=env)
    monkeypatch.chdir(repo)  # the dashboard reads the branch facts from the cwd checkout
    d = tmp_path / "branched"
    d.mkdir()
    evs = [
        {"type": "session.start", "session_id": d.name, "mode": "run", "user_task": "t"},
        {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
    ]
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")
    manifest: dict[str, Any] = {
        "mode": "run",
        "run_branch": "agent6/branched",
        "base_branch": "main",
    }
    (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    async def header() -> str:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_dash(app, pilot)
            return str(app._dash.query_one("#top", widgets.Static).render())

    assert "branch:" not in asyncio.run(header())  # no commit yet: no branch to name
    subprocess.run([*git, "branch", "agent6/branched"], check=True)
    assert "branch: agent6/branched → merges into main" in asyncio.run(header())
    tip = subprocess.run(
        [*git, "rev-parse", "agent6/branched"], check=True, capture_output=True, text=True
    ).stdout.strip()

    async def held_header() -> tuple[str, str, str]:
        """The merge stamp lands while the finished screen is held, and the header re-reads it.

        A resume in place then commits past the stamp, and the header follows.
        """
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_dash(app, pilot)
            before = str(app._dash.query_one("#top", widgets.Static).render())
            manifest["merged"] = {"into": "main", "sha": tip, "tip": tip}
            (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            app._dash.query_one(dashboard_header.RunHeader)._branch_recheck_at = 0.0
            app._dash.render_heartbeat()
            await pilot.pause()
            after = str(app._dash.query_one("#top", widgets.Static).render())
            with (d / "logs.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"type": "session.resume", "turn": 2}) + "\n")
            subprocess.run([*git, "checkout", "-q", "agent6/branched"], check=True)
            subprocess.run(
                [*git, "commit", "-q", "--allow-empty", "-m", "past the stamp"], check=True, env=env
            )
            subprocess.run([*git, "checkout", "-q", "main"], check=True)
            await waits.wait_for(pilot, lambda: not app.state.finished, "the resume to fold")
            app._dash.render_heartbeat()
            await pilot.pause()
            return before, after, str(app._dash.query_one("#top", widgets.Static).render())

    before, after, resumed = asyncio.run(held_header())
    assert "branch: agent6/branched → merges into main" in before
    assert "branch: agent6/branched (merged into main)" in after
    assert "branch: agent6/branched → merges into main" in resumed
    assert "branch: agent6/branched → merges into main" in asyncio.run(header())  # a reopen agrees


@pytest.mark.parametrize("ended", [True, False])
def test_a_run_view_stays_open_where_agent6s_git_cannot_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *, ended: bool
) -> None:
    """The view ended when agent6's git could not run in the checkout's jail.

    An ended session's status goes without the unmerged mark, and one notice says why. The
    header gives the branch the manifest records as not checked, and checks it once git runs.
    """
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    monkeypatch.chdir(repo)
    d = tmp_path / "solo"
    d.mkdir()
    evs = [{"type": "session.start", "session_id": d.name, "mode": "run", "user_task": "t"}]
    if ended:
        evs.append({"type": "session.stop", "verification": "passed", "reason": "finish_session"})
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")
    manifest = {"mode": "run", "run_branch": "agent6/solo", "base_branch": "main"}
    (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    process.write_worker_pid(d, os.getpid())
    record = test_cli_sessions_list._close_git_jail(repo, tmp_path, monkeypatch)
    session_setup.apply_git_ops_policy(config_model.Config())
    reason = f"agent6's git cannot run in the jail of {repo}: "

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(240, 40)) as pilot:
            await _open_dash(app, pilot)
            header = app._dash.query_one(dashboard_header.RunHeader)
            unchecked = f"branch: agent6/solo → merges into main (not checked: {reason}"
            assert unchecked in str(header.render())
            app._manifest_due = 0.0
            app._refresh_dir_status()
            await pilot.pause()
            said = [n.message.partition(reason)[0] for n in app._notifications]
            assert said == (["The status leaves out the unmerged mark: "] if ended else [])
            record.unlink()
            header._branch_recheck_at = 0.0
            app._dash.render_heartbeat()
            await pilot.pause()
            assert "branch:" not in str(header.render())  # no commit yet: no branch to name

    asyncio.run(scenario())


def test_dashboard_header_says_what_the_run_serves(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The header names the ports that the session serves and the command that reaches one.

    The ports are the test's own: every test process shares one network, whose ports fill the line.
    """
    d = tmp_path / "serving"
    d.mkdir()
    evs = [{"type": "session.start", "session_id": d.name, "mode": "run", "user_task": "t"}]
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")

    def ports(_session_dir: pathlib.Path) -> list[int]:
        return [2468, 24686]

    monkeypatch.setattr(process, "listening_ports", ports)

    async def header() -> str:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_dash(app, pilot)
            return str(app._dash.query_one("#top", widgets.Static).render())

    lines = asyncio.run(header()).splitlines()
    assert "serving: 2468, 24686 · agent6 forward serving 2468" in [line.strip() for line in lines]


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
def test_a_long_status_stands_above_the_usage_in_the_run_pane(
    tmp_path: pathlib.Path, size: tuple[int, int]
) -> None:
    """A queued steer cut itself at the first line and took the usage off the pane.

    The lists cut a status, so here it reads whole. A short terminal has one line for it.
    """
    d = tmp_path / "steered-run"
    _mk_crashed(d)
    process.write_worker_pid(d, os.getpid())
    steer = "Then check the tax for shipping,\nmind the rounding of each line " + "and report " * 9
    assert ipc_steer.submit_steer(d, steer)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=size) as pilot:
            await _open_dash(app, pilot)
            pane = app._dash.query_one("#top", widgets.Static)
            lines = [line.rstrip() for line in str(pane.render()).splitlines()]
            assert lines[0].startswith("running · steer queued, not yet delivered: Then check")
            usage = next(i for i, line in enumerate(lines) if line.startswith("usage: "))
            assert "task: t" in lines[usage + 1]
            # What the pane has room for, its border left out.
            assert usage + 2 <= pane.content_size.height
            whole = " ".join(" ".join(lines[:usage]).split())
            if size[1] < 28:
                assert usage == 1 and whole.endswith("…")
            else:
                assert whole.endswith(" ".join(steer.split()))

    asyncio.run(scenario())


def test_a_clipped_table_cell_says_it_was_clipped() -> None:
    """The tools table marks sliced args, so `background=True` and `preview=True` stay visible."""
    assert (
        format.clip_cell("argv=/bin/sh -c 'echo hi', background=True", 20)
        == "argv=/bin/sh -c 'ec\u2026"
    )
    assert format.clip_cell("short", 20) == "short"
    assert format.clip_cell("two\nlines", 20) == "two lines"


def _said(app: tui_app.Agent6TUI) -> list[str]:
    """Return the conversation's lines, without the blank ones."""
    chunks = app._conv.query(".conv-chunk").results(widgets.Static)
    text = "\n".join(str(chunk.content) for chunk in chunks if chunk.display)
    return [line.strip() for line in text.splitlines() if line.strip()]


def _append(d: pathlib.Path, *events: dict[str, object]) -> None:
    with (d / "logs.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(event) + "\n" for event in events))


def _turns(count: int) -> list[dict[str, object]]:
    """Return turns of one line each, then the next turn's open model call."""
    events: list[dict[str, object]] = []
    for n in range(count):
        events += [
            {"type": "model.text_delta", "text": f"step {n}"},
            {"type": "model.result", "actor": "worker"},
            {"type": "model.call", "actor": "worker", "model": "m"},
        ]
    return events


_DIED = (
    "worker exited without finishing (crashed or killed): type a follow-up below (Enter resumes)"
)


@pytest.mark.parametrize("turns", [1, 150])
def test_a_reopened_killed_run_ends_with_the_note_that_it_died(
    tmp_path: pathlib.Path, turns: int
) -> None:
    """Its conversation ended at the last item, and only the list said `dead`.

    The long one fills a chunk, which the note stays out of.
    """
    d = tmp_path / "killed-run"
    _mk_crashed(d)
    _append(d, *_turns(turns))

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")
            for _detail in range(3):
                await pilot.pause()
                said = _said(app)
                assert said[-2:] == [f"step {turns - 1}", _DIED]
                assert said.count(_DIED) == 1
                app._conv.action_cycle_detail()

    asyncio.run(scenario())


def test_a_run_that_dies_under_the_view_says_so_until_it_is_resumed(tmp_path: pathlib.Path) -> None:
    """The view of a run that was killed while watched stayed at the last item."""
    d = tmp_path / "watched-run"
    _mk_crashed(d)
    _append(d, *_turns(1))
    process.write_worker_pid(d, os.getpid())

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")
            await pilot.pause()
            assert _said(app)[-1] == "step 0"
            (d / "worker.pid").write_text("999999999", encoding="utf-8")
            await waits.wait_for(pilot, lambda: _said(app)[-1] == _DIED, "the note")
            process.write_worker_pid(d, os.getpid())
            _append(d, {"type": "session.resume", "turn": 2})
            await waits.wait_for(pilot, lambda: _DIED not in _said(app), "the note to go")

    asyncio.run(scenario())


def test_a_session_watched_while_it_parks_says_it_is_parked(tmp_path: pathlib.Path) -> None:
    """It kept `it appears as the session streams`, and no stream would come."""
    d = tmp_path / "parking-run"
    d.mkdir()
    process.write_worker_pid(d, os.getpid())

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")
            await pilot.pause()
            assert _said(app) == ["(no conversation yet; it appears as the session streams)"]
            _mk_parked(d)
            process.clear_worker_pid(d)
            parked = "parked at submission (checkout busy): type the go-ahead below (Enter resumes)"
            await waits.wait_for(pilot, lambda: _said(app) == [parked], "the parked note")

    asyncio.run(scenario())


def test_a_dead_run_whose_resume_refuses_is_offered_none(tmp_path: pathlib.Path) -> None:
    """The dashboard said `Enter resumes` over a composer that says `cannot resume`."""
    from tests.unit import test_viewmodel_listing

    d = tmp_path / "child-run"
    test_viewmodel_listing.ended_record(d, child_of="parent-run")
    _mk_crashed(d)
    _append(d, *_turns(1))

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await waits.wait_for(pilot, lambda: _screen_is(app, "_conv"), "the conversation screen")
            await pilot.pause()
            state = "worker exited without finishing (crashed or killed)"
            assert _said(app)[-1] == state
            await _open_dash(app, pilot)
            stream = app._dash.query_one("#stream-body", widgets.Static)
            assert str(stream.render()).strip() == state

    asyncio.run(scenario())


def _mk_created(d: pathlib.Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(
        json.dumps({"version": 0, "session_id": d.name, "mode": "run", "user_task": "t"}),
        encoding="utf-8",
    )


@pytest.mark.parametrize("make", [_mk_created, _mk_parked, _mk_crashed])
def test_both_run_views_word_a_dead_state_the_same(tmp_path: pathlib.Path, make: Any) -> None:
    """One owner words a created, parked or crashed run for the dashboard and the conversation."""
    d = tmp_path / "dead1"
    make(d)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_dash(app, pilot)
            assert app.dir_status[0] in ("created", "parked", "dead")
            stream = str(app._dash.query_one("#stream-body", widgets.Static).render())
            state, action = stream.splitlines()
            assert _said(app)[-1] == f"{state.strip()}: {action.strip()}"

    asyncio.run(scenario())


def test_a_session_that_never_commits_shows_no_commit_pane(tmp_path: pathlib.Path) -> None:
    """An ask or a plan has no diff pane; the log pane takes the width."""
    for mode, name in (("ask", "asks"), ("run", "runs")):
        d = tmp_path / name / f"{mode}-one-AAAAAA"
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(
            json.dumps({"version": 0, "session_id": d.name, "mode": mode, "user_task": "t"}),
            encoding="utf-8",
        )
        evs = [
            {"type": "session.start", "session_id": d.name, "mode": mode, "user_task": "t"},
            {
                "type": "session.stop",
                "reason": "answered",
                "last_turn": 1,
                "verification": "not_applicable",
            },
        ]
        (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")

        async def scenario(d: pathlib.Path = d, mode: str = mode) -> None:
            app = tui_app.Agent6TUI(d)
            async with app.run_test(size=(140, 40)) as pilot:
                await _open_dash(app, pilot)
                assert app._dash.query_one("#diff").display is (mode == "run")

        asyncio.run(scenario())


def test_header_continuation_keeps_original_task(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The title and header retain the original label across two executions."""
    from agent6.viewmodel import listing

    def no_scan(*_args: object, **_kwargs: object) -> None:
        pytest.fail("a live header must not rescan the journal")

    monkeypatch.setattr(listing, "summarize_session_dir", no_scan)

    d = tmp_path / "continued-run"
    d.mkdir()
    journal = [
        {"type": "session.start", "mode": "run", "user_task": "original task"},
        {"type": "session.stop", "verification": "passed"},
        {"type": "session.resume", "steer": "do more"},
        {"type": "session.stop", "verification": "passed"},
    ]
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in journal))
    (d / "manifest.json").write_text(
        json.dumps({"version": 0, "session_id": d.name, "mode": "run", "user_task": "do more"})
    )

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_dash(app, pilot)
            rendered = str(app._dash.query_one("#top", widgets.Static).render())
            assert "task: original task" in rendered
            assert "continued: do more" in rendered
            lines = rendered.splitlines()
            task_line = next(line for line in lines if "task: original task" in line)
            continued_line = next(line for line in lines if "continued:" in line)
            assert continued_line.index("continued:") == task_line.index("original task")

            assert "original task" in app.screen_title("conversation")
            from agent6.sessions import manifest

            original = manifest.read_manifest
            reads = 0

            def counted(path: pathlib.Path) -> manifest.SessionManifest:
                nonlocal reads
                reads += 1
                return original(path)

            monkeypatch.setattr(manifest, "read_manifest", counted)
            app._manifest_due = 0.0
            app._refresh_dir_status()
            app._refresh_dir_status()
            assert reads == 3  # the status on each beat, the header on one

    asyncio.run(scenario())


def test_header_keeps_fallback_before_first_start(tmp_path: pathlib.Path) -> None:
    """The header keeps its known task while the first start and manifest are unavailable."""
    _mk_parked(tmp_path)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        (tmp_path / "manifest.json").unlink()
        async with app.run_test(size=(140, 40)) as pilot:
            await _open_dash(app, pilot)
            rendered = str(app._dash.query_one("#top", widgets.Static).render())
            assert "task: fix the flaky test" in rendered
            assert "fix the flaky test" in app.screen_title("conversation")

    asyncio.run(scenario())
