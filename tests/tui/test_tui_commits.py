# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The dashboard's commit selector time-travels the task tree and the cost line."""

from __future__ import annotations

import asyncio
import json
import pathlib

import pytest
from textual import widgets

from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.ui.tui import app as tui_app
from agent6.ui.tui import diff_pane
from tests import child_env, child_patch_env
from tests.unit import test_cli_sessions_list, test_git_history


def _mk(d: pathlib.Path) -> None:
    d.mkdir(parents=True)
    events = [
        {"type": "session.start", "session_id": d.name, "mode": "run", "user_task": "t"},
        {"type": "checkpoint.committed", "turn": 1, "sha": "a" * 40, "subject": "one"},
        {"type": "checkpoint.committed", "turn": 2, "sha": "b" * 40, "subject": "two"},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


def _no_patch(self: diff_pane.DiffPane, sha: str) -> str:
    return "(no diff)"  # the diff pane's git read is not under test


def test_a_selected_commit_relabels_the_details_as_of_that_turn(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = tmp_path / "s1"
    _mk(d)
    monkeypatch.setattr(diff_pane.DiffPane, "_commit_patch", _no_patch)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            dash = app._dash
            dash.diff.commit_sel = "a" * 40
            dash.render_state()
            await pilot.pause()
            tree = dash.query_one("#plan", widgets.Tree)
            assert str(tree.border_title).startswith("tasks") and not tree.show_root
            assert str(tree.border_title).endswith(" · as of turn 1")
            assert "as of turn 1" in str(dash.query_one("#top", widgets.Static).render())
            dash.diff.commit_sel = ""
            dash.render_state()
            await pilot.pause()
            assert "as of turn" not in str(dash.query_one("#plan", widgets.Tree).border_title)

    asyncio.run(scenario())


def test_the_top_line_counts_tasks_as_of_the_selected_commit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a commit selected, `tasks:` and `cost:` follow it and only `ctx:` is live."""
    d = tmp_path / "s2"
    d.mkdir(parents=True)
    events = [
        {"type": "session.start", "session_id": d.name, "mode": "run", "user_task": "t"},
        {
            "type": "graph.update",
            "cursor": "t1",
            "nodes": {
                "t1": {
                    "title": "first",
                    "parent_id": None,
                    "status": "pending",
                    "children": list[str](),
                }
            },
        },
        {"type": "checkpoint.committed", "turn": 1, "sha": "a" * 40, "subject": "one"},
        {
            "type": "graph.update",
            "cursor": "t2",
            "nodes": {
                "t1": {
                    "title": "first",
                    "parent_id": None,
                    "status": "passed",
                    "children": list[str](),
                },
                "t2": {
                    "title": "second",
                    "parent_id": None,
                    "status": "pending",
                    "children": list[str](),
                },
            },
        },
        {"type": "checkpoint.committed", "turn": 2, "sha": "b" * 40, "subject": "two"},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    monkeypatch.setattr(diff_pane.DiffPane, "_commit_patch", _no_patch)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            dash = app._dash
            dash.render_state()
            await pilot.pause()
            live = str(dash.query_one("#top", widgets.Static).render())
            tree = dash.query_one("#plan", widgets.Tree)
            assert tree.border_title == "tasks: 1/2" and "as of turn" not in live
            dash.diff.commit_sel = "a" * 40
            dash.render_state()
            await pilot.pause()
            top = str(dash.query_one("#top", widgets.Static).render())
            assert tree.border_title == "tasks: 0/1 · as of turn 1"
            assert top.index("usage:") < top.index("as of turn 1")

    asyncio.run(scenario())


def test_the_diff_pane_keeps_saying_the_model_owns_git(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `[git].control = "model"` the diff pane's title survives every paint."""
    d = tmp_path / "s3"
    _mk(d)
    monkeypatch.setattr(diff_pane.DiffPane, "_commit_patch", _no_patch)

    def model_owns_git(_self: diff_pane.DiffPane) -> str:
        return "model"

    monkeypatch.setattr(diff_pane.DiffPane, "git_control", model_owns_git)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(d)
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            dash = app._dash
            dash.render_state()
            await pilot.pause()
            assert dash.query_one("#diff").border_title == "diff · the model owns git"
            dash._selected_task_id = "t1"
            dash.render_state()
            await pilot.pause()
            assert dash.query_one("#diff").border_title == "diff · the model owns git"

    asyncio.run(scenario())


def test_latest_failed_diff_shows_the_reason(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unreadable latest patch does not mean there are no diffs yet."""
    monkeypatch.chdir(tmp_path)
    child = child_patch_env.recorded_child(tmp_path, monkeypatch)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(child.directory)
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            body = app._dash.diff.query_one("#diff-body", widgets.Static)
            assert f"bad object {31:040x}" in str(body.render())

    asyncio.run(scenario())


def test_the_diff_pane_names_the_children_merged_when_the_run_committed_nothing(
    tmp_path: pathlib.Path,
) -> None:
    """`(no diffs yet)` denied the child's work that the run's branch held."""
    run = tmp_path / "s4"
    run.mkdir()
    merged: dict[str, object] = {
        "type": "parallel.child_merged",
        "child": "kid",
        "status": "merged",
        "sha": "a" * 40,
    }
    rows: list[dict[str, object]] = [{"type": "session.start", "user_task": "t", "mode": "run"}]

    async def shown(*more: dict[str, object]) -> str:
        rows.extend(more)
        (run / "logs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            app._dash.render_state()
            return str(app._dash.diff.query_one("#diff-body", widgets.Static).render())

    assert asyncio.run(shown()) == "(no diffs yet)"
    body = asyncio.run(shown(merged))
    assert "no diffs yet" not in body and "kid" in body and "sessions diff" in body
    # The run's own diff is its latest change to show, and a resume keeps the merge.
    assert "kid" in asyncio.run(shown({"type": "session.resume", "mode": "run"}))
    assert "+own" in asyncio.run(shown({"type": "diff.updated", "patch": "+own", "sha": "b" * 40}))


def test_the_picker_reads_the_child_record_until_import(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An older pick still has its patch while the child's clone owns the commits."""
    monkeypatch.chdir(tmp_path)
    child = child_patch_env.recorded_child(tmp_path, monkeypatch)

    async def scenario() -> None:
        app = tui_app.Agent6TUI(child.directory)
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            pane = app._dash.diff
            pane.commit_sel = child.sha
            app._dash.render_state()
            body = pane.query_one("#diff-body", widgets.Static)
            assert "+preview 1\n" in str(body.render()) and "Recorded patch truncated" in str(
                body.render()
            )
            pane.commit_sel = f"{5:040x}"
            app._dash.render_state()
            assert f"bad object {pane.commit_sel}" in str(body.render())
            pane.commit_sel = f"{32:040x}"
            app._dash.render_state()
            assert f"No patch recorded for {pane.commit_sel}" in str(body.render())
            pane.commit_sel, pane.cumulative = child.sha, True
            app._dash.render_state()
            assert "Cumulative diff available after the parent imports this child's commits" in str(
                body.render()
            )
            branch = f"agent6/{child.directory.name}"
            child_env.git(tmp_path, "fetch", str(child.clone), f"{branch}:{branch}")
            app._dash.render_state()
            assert "+committed text" in str(body.render())

    asyncio.run(scenario())


@pytest.mark.parametrize("base", ["", "first"])
def test_a_cumulative_pick_holds_the_whole_change_since_the_start(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, base: str
) -> None:
    """A session that started with no commit showed one commit under `cumulative to`."""
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    test_git_history._git(repo, "init", "-q")
    shas: list[str] = []
    for name in ("first", "second", "third"):
        (repo / f"{name}.txt").write_text(f"{name}\n")
        shas.append(test_git_history._commit(repo, name))
    run = tmp_path / "s5"
    run.mkdir()
    base_sha = shas[0] if base else ""
    (run / "manifest.json").write_text(
        json.dumps({"version": 0, "mode": "run", "base_sha": base_sha, "git_control": "agent6"})
    )
    rows = [{"type": "session.start", "user_task": "t", "mode": "run"}]
    rows += [{"type": "checkpoint.committed", "sha": sha, "subject": sha[:7]} for sha in shas]
    (run / "logs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    async def scenario() -> None:
        app = tui_app.Agent6TUI(run)
        async with app.run_test(size=(140, 60)) as pilot:
            await pilot.pause()
            pane = app._dash.diff
            pane.query_one("#diff-commit", widgets.Select).value = shas[-1]
            await pilot.pause()
            box = pane.query_one("#diff-cumulative", widgets.Checkbox)
            box.value = True
            await pilot.pause()
            said = str(pane.query_one("#diff-body", widgets.Static).render())
            assert said.startswith("cumulative to ") and box.value
            shown = [name for name in ("first", "second", "third") if f"+{name}\n" in said]
            assert shown == (["second", "third"] if base else ["first", "second", "third"])

    asyncio.run(scenario())


def test_a_child_pick_says_why_agent6s_git_cannot_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Picking a child's commit ended the view when agent6's git could not run in the jail."""
    monkeypatch.chdir(tmp_path)
    child = child_patch_env.recorded_child(tmp_path, monkeypatch)
    test_cli_sessions_list._close_git_jail(tmp_path, tmp_path, monkeypatch)
    session_setup.apply_git_ops_policy(config_model.Config())
    pane = diff_pane.DiffPane(child.directory, id="diff")
    said = pane._commit_patch(child.sha).plain
    assert said.startswith("git could not read the diff: agent6's git cannot run in the jail of ")


def test_a_clipped_diff_pane_marks_the_cut() -> None:
    """A patch cut at the byte cap is marked, per the clip_cell rule."""
    from rich import text

    patch = "+" + "x" * 5000
    dt = text.Text()
    diff_pane.append_colored_diff(dt, patch, cap=2000)
    rendered = dt.plain
    assert "truncated" in rendered
    assert len(rendered) < len(patch)

    whole = text.Text()
    diff_pane.append_colored_diff(whole, "+small\n", cap=2000)
    assert "truncated" not in whole.plain  # a patch under the cap is unmarked


def test_failed_pick_prefers_recorded_reason(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A local failure must not replace the writer's diagnostic for the picked commit."""
    from agent6.vcs.git import command

    monkeypatch.chdir(tmp_path)
    (tmp_path / "logs.jsonl").write_text(
        '{"type":"diff.updated","sha":"deadbeef","patch":"","error":"bad object"}\n'
    )
    monkeypatch.setattr(command, "GIT_TIMEOUT_S", 0)
    pane = diff_pane.DiffPane(tmp_path, id="diff")
    assert pane._commit_patch("deadbeef").plain == "bad object"
    assert "timed out" in pane._commit_patch("deadface").plain
