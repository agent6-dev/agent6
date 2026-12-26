# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 run` with no task: the newest-run/plan fallbacks and refusals."""

from __future__ import annotations

import os
import pathlib
from collections.abc import Iterator

import pytest

from agent6 import paths
from agent6.ui.cli import common, entry, plan_watch
from agent6.viewmodel import listing


def test_newest_run_dir_none_for_missing_bucket(tmp_path: pathlib.Path) -> None:
    assert listing.newest_session_dir([tmp_path / "missing"]) is None


def test_newest_run_dir_none_when_empty(tmp_path: pathlib.Path) -> None:
    runs = paths.state_dir(tmp_path) / "sessions" / "runs"
    runs.mkdir(parents=True)
    assert listing.newest_session_dir([runs]) is None


def test_newest_run_dir_uses_log_activity_not_frontend_dir_touch(tmp_path: pathlib.Path) -> None:
    runs = paths.state_dir(tmp_path) / "sessions" / "runs"
    runs.mkdir(parents=True)
    older = runs / "alpha-bravo-charlie"
    newer = runs / "delta-echo-foxtrot"
    older.mkdir()
    newer.mkdir()
    (older / "logs.jsonl").write_text('{"type":"session.start"}\n', encoding="utf-8")
    (newer / "logs.jsonl").write_text('{"type":"session.start"}\n', encoding="utf-8")
    os.utime(older / "logs.jsonl", (100, 100))
    os.utime(newer / "logs.jsonl", (1000, 1000))
    (older / "frontend.pid").write_text("12345", encoding="utf-8")
    newest = listing.newest_session_dir([runs])
    assert newest is not None
    assert newest.name == "delta-echo-foxtrot"


def test_most_recent_plan_run_id_uses_log_activity_not_frontend_dir_touch(
    tmp_path: pathlib.Path,
) -> None:
    plans = paths.state_dir(tmp_path) / "sessions" / "plans"
    plans.mkdir(parents=True)
    older = plans / "older-plan"
    newer = plans / "newer-plan"
    older.mkdir()
    newer.mkdir()
    for session_dir in (older, newer):
        (session_dir / "plan.md").write_text("# Plan\n", encoding="utf-8")
        (session_dir / "logs.jsonl").write_text('{"type":"session.start"}\n', encoding="utf-8")
    os.utime(older / "logs.jsonl", (100, 100))
    os.utime(newer / "logs.jsonl", (1000, 1000))
    (older / "frontend.pid").write_text("12345", encoding="utf-8")
    assert plan_watch._most_recent_plan_session_id(plans) == "newer-plan"


def test_run_without_task_errors(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "agent6.toml").write_text("# placeholder\n", encoding="utf-8")
    rc = entry.main(["run"])
    assert rc == 2
    # With no task AND no prior plan to fall back to, name both ways to start.
    err = capsys.readouterr().err
    assert 'agent6 run "TASK"' in err
    assert 'agent6 plan "TASK"' in err


def test_run_no_task_points_at_most_recent_plan(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # No task but a prior plan, non-interactively: refuse and point at the plan and the --from form.
    monkeypatch.chdir(tmp_path)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "plans" / "tidy-otter-AB12CD"
    session_dir.mkdir(parents=True)
    (session_dir / "plan.md").write_text("# Plan: wire up the thing\n", encoding="utf-8")
    rc = entry.main(["run"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "tidy-otter-AB12CD" in err
    assert "--from" in err


def test_run_no_task_terminal_offer_names_the_newest_updated_plan(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:

    monkeypatch.chdir(tmp_path)
    plans = paths.state_dir(tmp_path) / "sessions" / "plans"
    old = plans / "zebra-plan-OLD111"
    new = plans / "alpha-plan-NEW222"
    for session_dir, title in ((old, "old work"), (new, "new work")):
        session_dir.mkdir(parents=True)
        (session_dir / "plan.md").write_text(f"# Plan: {title}\n", encoding="utf-8")
        (session_dir / "logs.jsonl").write_text("{}\n", encoding="utf-8")
    os.utime(old / "logs.jsonl", (100, 100))
    os.utime(new / "logs.jsonl", (1000, 1000))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    def decline(_prompt: str) -> str:
        return "n"

    monkeypatch.setattr(common, "safe_input", decline)

    assert entry.main(["run"]) == 0

    out = capsys.readouterr().out
    assert "alpha-plan-NEW222  (new work)" in out
    assert "zebra-plan-OLD111" not in out


def test_run_no_task_at_a_terminal_executes_the_plan_on_enter(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`Execute it now? [Y/n]` defaults to yes: Enter runs the plan, `n` and an EOF abort."""
    from agent6.ui.cli import run as run_mod

    monkeypatch.chdir(tmp_path)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "plans" / "tidy-otter-AB12CD"
    session_dir.mkdir(parents=True)
    (session_dir / "plan.md").write_text("# Plan: wire up the thing\n", encoding="utf-8")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    ran: list[str] = []

    def fake_run(config: object, task: str, **kwargs: object) -> int:
        ran.append(str(kwargs["context"]))
        return 0

    monkeypatch.setattr(run_mod, "_cmd_run", fake_run)
    for typed, executes in (("", True), ("y", True), ("n", False), (None, False)):

        def answer(prompt: str, typed: str | None = typed) -> str | None:
            return typed

        monkeypatch.setattr(common, "safe_input", answer)
        ran.clear()
        assert entry.main(["run"]) == 0
        assert (len(ran) == 1) is executes, typed
        out = capsys.readouterr().out
        assert ("Aborted" in out) is not executes, typed
    assert "wire up the thing" in ran[0] if ran else True


def test_run_no_task_asks_again_at_a_word_it_does_not_know(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`nope` at `Execute it now? [Y/n]` ran the plan: only `n` and `no` stopped it."""
    from agent6.ui.cli import run as run_mod

    monkeypatch.chdir(tmp_path)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "plans" / "tidy-otter-AB12CD"
    session_dir.mkdir(parents=True)
    (session_dir / "plan.md").write_text("# Plan: wire up the thing\n", encoding="utf-8")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    ran: list[str] = []
    asked: list[str] = []

    def fake_run(config: object, task: str, **kwargs: object) -> int:
        ran.append(str(kwargs["context"]))
        return 0

    monkeypatch.setattr(run_mod, "_cmd_run", fake_run)
    for lines, executes in ((["nope", "n"], False), (["wait", "YES"], True)):
        typed = iter(lines)

        def answer(prompt: str, typed: Iterator[str] = typed) -> str:
            asked.append(prompt)
            return next(typed)

        monkeypatch.setattr("builtins.input", answer)
        ran.clear()
        asked.clear()
        assert entry.main(["run"]) == 0
        assert asked == ["Execute it now? [Y/n]: ", "give one option: [Y/n]: "]
        assert len(ran) == executes
        assert ("Aborted" in capsys.readouterr().out) is not executes


@pytest.mark.parametrize(
    ("argv", "planned"),
    [
        (("run",), False),
        (("run",), True),
        (("run", "--image", "shot.png"), True),
        (("plan",), False),
        (("ask",), False),
    ],
    ids=["run", "run-with-a-plan", "run-image", "plan", "ask"],
)
def test_a_blank_task_is_refused_as_an_empty_one(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: tuple[str, ...],
    planned: bool,
) -> None:
    """A task of white space only started a session."""
    from agent6.ui.cli import run as run_mod

    monkeypatch.chdir(tmp_path)
    sessions = paths.state_dir(tmp_path) / "sessions"
    if planned:
        plan = sessions / "plans" / "tidy-otter-AB12CD"
        plan.mkdir(parents=True)
        (plan / "plan.md").write_text("# Plan: wire up the thing\n", encoding="utf-8")
    before = sorted(sessions.rglob("*"))

    def must_not_run(*_a: object, **_k: object) -> int:
        pytest.fail("a blank task started a session")

    monkeypatch.setattr(run_mod, "_cmd_run", must_not_run)
    refused: list[tuple[int, str]] = []
    for task in ("", "  ", "\n\t "):
        rc = entry.main([argv[0], task, *argv[1:]])
        refused.append((rc, capsys.readouterr().err))
    assert refused == [refused[0]] * 3
    assert refused[0][0] == 2 and "ERROR: " in refused[0][1]
    assert sorted(sessions.rglob("*")) == before


@pytest.mark.parametrize(
    ("argv", "task", "context"),
    [
        (("run", "  ", "--from", "tidy-otter"), "", "wire up the thing"),
        (("ask", "  ", "--image", "shot.png"), "", ""),
        (("run", "  fix\n it "), "  fix\n it ", ""),
    ],
    ids=["run-from-a-plan", "ask-image", "words-keep-their-spaces"],
)
def test_a_blank_task_beside_other_work_is_no_task(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: tuple[str, ...],
    task: str,
    context: str,
) -> None:
    """`run --from PLAN '  '` seeded a blank task with the plan instead of running the plan."""
    from agent6.ui.cli import run as run_mod

    monkeypatch.chdir(tmp_path)
    plan = paths.state_dir(tmp_path) / "sessions" / "plans" / "tidy-otter-AB12CD"
    plan.mkdir(parents=True)
    (plan / "plan.md").write_text("# Plan: wire up the thing\n", encoding="utf-8")
    ran: list[tuple[str, str, object]] = []

    def fake_run(_config: object, sent: str, **kwargs: object) -> int:
        ran.append((sent, str(kwargs["context"]), kwargs.get("seed_from", "")))
        return 0

    monkeypatch.setattr(run_mod, "_cmd_run", fake_run)
    assert entry.main(list(argv)) == 0
    ((sent, held, seeded),) = ran
    assert (sent, seeded) == (task, "")
    assert context in held


def test_run_continue_flag_is_gone(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # `run --continue` was a subset of `resume`; argparse refuses it like any unknown flag.
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        entry.main(["run", "--continue"])
    assert exc.value.code == 2


def test_parallel_refuses_a_standing_goal(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--parallel` refuses `--standing`, which reaches no child."""
    monkeypatch.chdir(tmp_path)
    rc = entry.main(["run", "--parallel", "2", "--standing", "keep tests green", "task"])
    assert rc == 2
    assert "--standing" in capsys.readouterr().err


def test_parallel_takes_the_tui_like_any_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--parallel --tui` was refused while a group had no session of its own to show."""
    from agent6.ui.cli import run as run_mod

    monkeypatch.chdir(tmp_path)
    seen: list[tuple[object, object]] = []

    def fake_run(*_a: object, **kw: object) -> int:
        seen.append((kw.get("parallel_spec"), kw.get("tui")))
        return 0

    monkeypatch.setattr(run_mod, "_cmd_run", fake_run)

    assert entry.main(["run", "--parallel", "2", "--tui", "task"]) == 0
    assert seen == [("2", True)]
