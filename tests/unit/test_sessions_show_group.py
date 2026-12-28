# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`sessions show` lists a parent's children and names a child's parent."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess

import pytest

from agent6 import child_records, paths
from agent6.sessions import child_dispatch, completion, ipc, ipc_steer, process
from agent6.sessions import layout as sessions_layout
from agent6.ui.cli import entry


def _session(repo: pathlib.Path, session_id: str, manifest: dict[str, object]) -> None:
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id=session_id)
    layout.ensure()
    layout.manifest_path.write_text(
        json.dumps({"version": 0, "session_id": session_id, "mode": "run", **manifest}),
        encoding="utf-8",
    )
    layout.logs_path.write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"})
        + "\n"
        + json.dumps({"type": "session.stop", "verification": "passed", "reason": "finish_session"})
        + "\n",
        encoding="utf-8",
    )


@pytest.fixture
def group(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _session(
        repo,
        "fan",
        {
            "comparison": {
                "group": "fan",
                "ranking": ["fan-l2", "fan-l1"],
                "ranked_by": "judge",
                "rationale": "covers the edge case",
                "judge_cost_usd": 0.0123,
                "judge_cost_partial": True,
            },
        },
    )
    for child in (1, 2):
        _session(
            repo,
            f"fan-l{child}",
            {
                "models": {
                    "driver": {"provider": "openai", "model": f"child-{child}"},
                    "driver_role": "small",
                },
                "parallel": {"group": "fan", "number": child, "parent": "fan"},
                "placement": {"rank": 3 - child, "of": 2, "winner": child == 2, "group": "fan"},
            },
        )
    return repo


def test_show_names_the_driving_route_and_its_role(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _session(
        repo,
        "picked",
        {
            "mode": "run",
            "models": {
                "driver": {"provider": "openrouter", "model": "moonshotai/kimi-k2.6"},
                "driver_role": "small",
            },
        },
    )

    assert entry.main(["sessions", "show", "picked"]) == 0
    assert "model:      openrouter/moonshotai/kimi-k2.6 (small)\n" in capsys.readouterr().out
    assert entry.main(["sessions", "show", "picked", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["model"] == "openrouter/moonshotai/kimi-k2.6"
    assert data["role"] == "small"


def test_show_names_the_preset_the_run_continues_under(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _session(repo, "preset", {"harness": {"preset": "deep_review", "preset_source": "flag"}})

    assert entry.main(["sessions", "show", "preset"]) == 0
    assert "preset:     deep_review" in capsys.readouterr().out
    assert entry.main(["sessions", "show", "preset", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["preset"] == "deep_review"


def test_show_labels_the_session_status(
    group: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Text and JSON call the session's lifecycle result status."""
    assert entry.main(["sessions", "show", "fan-l1"]) == 0
    out = capsys.readouterr().out
    assert "status:     passed" in out
    assert "state:" not in out
    assert entry.main(["sessions", "show", "fan-l1", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "passed"


def test_show_on_a_parent_lists_its_children(
    group: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert entry.main(["sessions", "show", "fan"]) == 0
    out = capsys.readouterr().out
    assert "children:      2\n" in out
    children = [ln for ln in out.splitlines() if "fan-l" in ln]
    assert len(children) == 2 and "fan-l1" in children[0] and "fan-l2" in children[1]
    assert children[1].split()[:2] == ["rank", "1/2"] and "passed" in children[1]
    assert entry.main(["sessions", "show", "fan", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [ln["session_id"] for ln in data["children"]] == ["fan-l1", "fan-l2"]
    assert data["children"][1]["winner"] is True


def test_show_on_a_parent_lists_each_children_route(
    group: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert entry.main(["sessions", "show", "fan"]) == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "fan-l" in ln]
    assert "openai/child-1" in lines[0]
    assert "openai/child-2" in lines[1]

    assert entry.main(["sessions", "show", "fan", "--json"]) == 0
    children = json.loads(capsys.readouterr().out)["children"]
    assert [child["model"] for child in children] == ["openai/child-1", "openai/child-2"]
    assert [child["role"] for child in children] == ["small", "small"]


def test_dead_parent_does_not_offer_resume(
    group: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dead group parent has no loop for a resume command to continue."""
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(group), session_id="fan")
    layout.logs_path.write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )

    assert entry.main(["sessions", "show", "fan"]) == 0

    out = capsys.readouterr().out
    assert "status:     dead" in out
    assert "resume with:" not in out


def test_show_keeps_a_failed_setups_output_and_network_diagnostic(
    group: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A child's setup failure remains readable when the clone and child streams are gone."""
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(group), session_id="fan-l1")
    problem = (
        "the setup command failed (exit 1): uv sync --offline\n"
        "    no cached package\n"
        "  the command ran with no route off this machine (sandbox.network), so it has to"
        " work offline. See docs/security.md."
    )
    events = [
        {"type": "session.start", "mode": "run"},
        {"type": "worktree.setup", "command": ["uv", "sync", "--offline"], "exit_code": 1},
        {
            "type": "session.stop",
            "reason": "setup_command_failed",
            "verification": "unverified",
            "summary": problem,
        },
    ]
    layout.logs_path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")

    assert entry.main(["sessions", "show", "fan-l1"]) == 0
    shown = capsys.readouterr().out
    assert "failed · setup command failed" in shown
    assert "ended:      the setup command failed (exit 1): uv sync --offline\n" in shown
    assert "setup:      no cached package\n" in shown and "(sandbox.network)" in shown
    assert entry.main(["sessions", "show", "fan-l1", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["setup_output"] == problem


def test_show_on_a_child_names_its_parent(
    group: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert entry.main(["sessions", "show", "fan-l1"]) == 0
    out = capsys.readouterr().out
    assert "child of:    fan (attempt 1 of group fan)" in out
    assert entry.main(["sessions", "show", "fan-l1", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["parallel"] == {"group": "fan", "number": 1, "parent": "fan"}
    assert data["children"] == []


def test_show_marks_a_child_unmerged_like_the_listing(
    group: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A child whose branch holds commits its base lacks reads unmerged in the group view."""
    import subprocess

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(group), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q", "-b", "main")
    (group / "a.txt").write_text("a\n", encoding="utf-8")
    git("add", "a.txt")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "base")
    base = git("rev-parse", "HEAD")
    git("branch", "agent6/fan-l1", base)
    git("checkout", "-q", "agent6/fan-l1")
    (group / "b.txt").write_text("b\n", encoding="utf-8")
    git("add", "b.txt")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "child work")
    git("checkout", "-q", "main")
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(group), session_id="fan-l1")
    manifest = json.loads(layout.manifest_path.read_text(encoding="utf-8"))
    manifest.update({"base_sha": base, "base_branch": "main", "run_branch": "agent6/fan-l1"})
    layout.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert entry.main(["sessions", "show", "fan"]) == 0
    out = capsys.readouterr().out
    (line,) = [ln for ln in out.splitlines() if "fan-l1" in ln]
    assert "unmerged" in line
    assert entry.main(["sessions", "show", "fan", "--json"]) == 0
    children = json.loads(capsys.readouterr().out)["children"]
    assert children[0]["session_id"] == "fan-l1" and children[0]["unmerged"] is True


def test_show_usage_carries_the_cached_tokens_and_the_listings_cost_cell(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The usage line carries the cached input side and the listing's usage cell.

    It kept only the uncached `in=` (a 500k-token run read as `in=18`), and a run that spent
    nothing showed no figure.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _session(repo, "cached", {})
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id="cached")
    budget = {
        "type": "budget.update",
        "input_total": 18,
        "output_total": 2194,
        "cache_read_total": 42486,
        "cache_write_total": 22617,
        "usd_total": 0.0,
    }
    lines = layout.logs_path.read_text(encoding="utf-8").splitlines()
    layout.logs_path.write_text(
        "\n".join([lines[0], json.dumps(budget), *lines[1:]]) + "\n", encoding="utf-8"
    )
    assert entry.main(["sessions", "show", "cached"]) == 0
    usage = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("usage:"))
    assert usage.split(None, 1)[1] == "in=18 out=2194 cache_r=42486 cache_w=22617  usage $0"
    layout.logs_path.write_text(
        "\n".join([lines[0], json.dumps({**budget, "usd_total": 0.5}), *lines[1:]]) + "\n",
        encoding="utf-8",
    )
    assert entry.main(["sessions", "show", "cached"]) == 0
    usage = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("usage:"))
    assert usage.endswith("cache_w=22617  usage $0.50")


def test_show_usage_reads_nothing_spent_without_a_budget_row(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run that ended before its first model call printed no usage line, beside a `$0` row."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _session(repo, "refused", {})
    assert entry.main(["sessions", "show", "refused"]) == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("usage:")]
    assert lines == ["usage:      in=0 out=0  usage $0"]


def test_show_usage_and_json_carry_the_plan_points(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A plan-metered run shows the points this execution consumed outside the live views.

    The usage line and the JSON carry them against [budget].max_plan_points; a dollar-metered run
    shows none. One execution printed the same points twice, as `plan moved` and as `usage`.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _session(repo, "capped", {})
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id="capped")
    budget = {
        "type": "budget.update",
        "input_total": 18,
        "output_total": 2194,
        "usd_total": 0.0,
        "plan_used_percent": 13.0,
        "plan_observed_points": 2.5,
        "plan_cap": 6.0,
    }
    lines = layout.logs_path.read_text(encoding="utf-8").splitlines()
    layout.logs_path.write_text(
        "\n".join([lines[0], json.dumps(budget), *lines[1:]]) + "\n", encoding="utf-8"
    )
    assert entry.main(["sessions", "show", "capped"]) == 0
    usage = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("usage:"))
    assert usage.split(None, 1)[1] == "in=18 out=2194 plan moved=2.5/6pt"
    assert entry.main(["sessions", "show", "capped", "--json"]) == 0
    obj = json.loads(capsys.readouterr().out)
    budget_json = obj["budget"]
    assert budget_json["session"]["plan_observed_points"] == 2.5
    assert budget_json["tracker"]["plan_cap"] == 6.0
    layout.logs_path.write_text(
        "\n".join([lines[0], json.dumps({**budget, "plan_cap": 0.0}), *lines[1:]]) + "\n",
        encoding="utf-8",
    )
    assert entry.main(["sessions", "show", "capped"]) == 0
    usage = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("usage:"))
    assert "plan" not in usage


def test_show_leads_with_the_status_and_the_end_before_the_task(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A sixty-line task printed before `status:`, so the state of a run scrolled off the screen."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _session(repo, "long", {})
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id="long")
    start, stop = layout.logs_path.read_text(encoding="utf-8").splitlines()
    task = "\n".join(f"line {i}" for i in range(60))
    layout.logs_path.write_text(
        json.dumps({**json.loads(start), "user_task": task}) + "\n" + stop + "\n", encoding="utf-8"
    )
    assert entry.main(["sessions", "show", "long"]) == 0
    keys = [ln.split(":")[0] for ln in capsys.readouterr().out.splitlines() if ln[:1].isalpha()]
    assert keys[:2] == ["session", "status"]
    assert keys.index("verify") < keys.index("task") < keys.index("model")


def test_show_says_a_live_run_has_not_settled_instead_of_unknown(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A live run read `Run job settlement unknown`; its end has recorded nothing yet."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _session(repo, "ended", {})
    _session(repo, "live", {})
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id="live")
    start = layout.logs_path.read_text(encoding="utf-8").splitlines()[0]
    layout.logs_path.write_text(start + "\n", encoding="utf-8")
    process.write_worker_pid(layout.session_dir, os.getpid())
    assert entry.main(["sessions", "show", "live"]) == 0
    live = capsys.readouterr().out
    assert "Run jobs not settled: the session is live" in live
    assert "Environment lifecycle not recorded: the session is live" in live
    assert "unknown" not in live
    assert entry.main(["sessions", "show", "ended"]) == 0
    ended = capsys.readouterr().out
    assert "Environment: not recorded" in ended
    assert "Run job settlement" not in ended and "Environment lifecycle" not in ended
    assert "No record" not in ended  # with no environment recorded, one line says so


def test_show_names_the_session_that_seeded_a_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions show` prints a `--from` seed as `seeded from` and carries it in the JSON."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _session(repo, "seeded", {"source_session_id": "seed-src-AAAAAA"})
    assert entry.main(["sessions", "show", "seeded"]) == 0
    assert "seeded from: seed-src-AAAAAA" in capsys.readouterr().out
    assert entry.main(["sessions", "show", "seeded", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["source_session_id"] == "seed-src-AAAAAA"


def test_show_names_the_questions_nobody_answered(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions show` counts a question that ended unanswered, and gives no reason for it.

    It said that nobody was attached, and a stop ends a question's wait too, with somebody there.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _session(repo, "asked", {})
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id="asked")
    lines = layout.logs_path.read_text(encoding="utf-8").splitlines()
    asked = [
        {"type": "question.prompt", "id": "q1", "questions": [{"question": "Which?"}]},
        {
            "type": "question.answer",
            "id": "q1",
            "answers": [""],
            "source": "headless-default",
            "unseen": True,
        },
    ]
    layout.logs_path.write_text(
        "\n".join([lines[0], *(json.dumps(e) for e in asked), *lines[1:]]) + "\n", encoding="utf-8"
    )
    assert entry.main(["sessions", "show", "asked"]) == 0
    out = capsys.readouterr().out
    assert "\nquestions:  1 unanswered: agent6 sessions transcript asked\n" in out
    assert entry.main(["sessions", "show", "asked", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["unattended_questions"] == 1


def test_show_drops_the_questions_line_after_a_resume(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions show` counts the questions nobody saw in the current execution.

    A run resumed after such a question kept its `questions:` line and its JSON count.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _session(repo, "asked", {})
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id="asked")
    lines = layout.logs_path.read_text(encoding="utf-8").splitlines()
    asked = [
        {"type": "question.prompt", "id": "q1", "questions": [{"question": "Which?"}]},
        {
            "type": "question.answer",
            "id": "q1",
            "answers": [""],
            "source": "headless-default",
            "unseen": True,
        },
    ]
    resumed = [
        {"type": "session.resume", "turn": 3},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    layout.logs_path.write_text(
        "\n".join([lines[0], *(json.dumps(e) for e in asked), *lines[1:]])
        + "\n"
        + "".join(json.dumps(e) + "\n" for e in resumed),
        encoding="utf-8",
    )
    assert entry.main(["sessions", "show", "asked"]) == 0
    assert "questions:" not in capsys.readouterr().out
    assert entry.main(["sessions", "show", "asked", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["unattended_questions"] == 0


def test_show_names_a_failed_end_once_beside_the_unanswered_count(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The state line of a failed run carries the unanswered count, and its reason once.

    The count was dropped beside any other detail; joined on, the raw end reason must not
    follow the label that already spells it.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _session(repo, "capped", {})
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id="capped")
    events: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "question.prompt", "id": "q1", "questions": [{"question": "Which?"}]},
        {
            "type": "question.answer",
            "id": "q1",
            "answers": [""],
            "source": "headless-default",
            "unseen": True,
        },
        {"type": "session.stop", "verification": "unverified", "reason": "max_turns"},
    ]
    layout.logs_path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    assert entry.main(["sessions", "show", "capped"]) == 0
    line = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("status:"))
    assert line == "status:     stopped · max turns · 1 question unanswered"


def test_show_offers_plan_show_only_once_the_plan_is_written(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A plan stopped before it wrote plan.md gets no `plan show` line it cannot honour."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(repo), session_id="plan-AAAA11", subdir="plans"
    )
    layout.ensure()
    layout.manifest_path.write_text(
        json.dumps({"version": 0, "session_id": "plan-AAAA11", "mode": "plan"}), encoding="utf-8"
    )
    layout.logs_path.write_text(
        json.dumps({"type": "session.start", "mode": "plan", "user_task": "t"})
        + "\n"
        + json.dumps(
            {"type": "session.stop", "verification": "unverified", "reason": "steer_abort"}
        )
        + "\n",
        encoding="utf-8",
    )

    assert entry.main(["sessions", "show", "plan-AAAA11"]) == 0
    assert "plan show" not in capsys.readouterr().out

    (layout.session_dir / "plan.md").write_text("# Plan\n", encoding="utf-8")
    assert entry.main(["sessions", "show", "plan-AAAA11"]) == 0
    assert "plan:       agent6 plan show plan-AAAA11" in capsys.readouterr().out


def _log(repo: pathlib.Path, session_id: str, events: list[dict[str, object]]) -> None:
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id=session_id)
    layout.logs_path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


def _stopped_short(repo: pathlib.Path, session_id: str, reason: str) -> None:
    _log(
        repo,
        session_id,
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "session.stop", "verification": "unverified", "reason": reason},
        ],
    )
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id=session_id)
    (layout.session_dir / "loop_state.json").write_text("{}", encoding="utf-8")  # a turn ran


@pytest.mark.parametrize("reason", ["steer_abort", "budget_exhausted"])
def test_show_offers_resume_for_a_run_that_stopped_short(
    group: pathlib.Path, capsys: pytest.CaptureFixture[str], reason: str
) -> None:
    """A stopped or failed run prints the resume command, as a dead one does."""
    _session(group, "solo-1", {})
    _stopped_short(group, "solo-1", reason)

    assert entry.main(["sessions", "show", "solo-1"]) == 0

    assert "resume with:  agent6 resume solo-1" in capsys.readouterr().out


def test_show_offers_fork_for_a_child_that_stopped_short(
    group: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A stopped child offers parent continuation or independent work, not direct resume."""
    _stopped_short(group, "fan-l1", "steer_abort")

    assert entry.main(["sessions", "show", "fan-l1"]) == 0

    out = capsys.readouterr().out
    assert "resume with:" not in out
    assert "resume:     fan-l1 is a child of fan" in out
    assert "its parent can continue it with steer_child after it stops" in out
    assert "Direct child resume is unavailable" in out
    assert '`agent6 fork fan-l1 --steer "..."` starts independent work.' in out


@pytest.mark.parametrize(
    ("reason", "row"),
    [("budget_exhausted", "resume:     "), ("steer_abort", "resume:     "), ("finish_session", "")],
    ids=["failed", "stopped", "finished"],
)
def test_show_says_once_that_the_worktree_is_gone(
    group: pathlib.Path, capsys: pytest.CaptureFixture[str], reason: str, row: str
) -> None:
    """A session that stopped short said it in the `resume:` row and again on a line of its own."""
    gone = group / "gone"
    _session(group, "solo-1", {"worktree": str(gone)})
    _stopped_short(group, "solo-1", reason)

    assert entry.main(["sessions", "show", "solo-1"]) == 0

    said = [line for line in capsys.readouterr().out.splitlines() if str(gone) in line]
    assert said == [f"{row}worktree {gone} not found; resume needs it"]


def test_show_json_and_the_listing_name_the_stop_reason_alike(
    group: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Both JSON forms carry `stop_reason`; the listing's `reason` stays the label's detail."""
    assert entry.main(["sessions", "show", "fan-l1", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["stop_reason"] == "finish_session" and "reason" not in shown

    assert entry.main(["sessions", "list", "--json"]) == 0
    children = {r["session_id"]: r for r in json.loads(capsys.readouterr().out)[0]["children"]}
    assert (children["fan-l1"]["stop_reason"], children["fan-l1"]["status_detail"]) == (
        "finish_session",
        "",
    )


def test_show_nests_attempts_directly_under_the_verify_field(
    group: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verification attempts stay with their summary instead of trailing the other fields."""
    _log(
        group,
        "fan-l1",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "verify.end", "exit_code": 1, "duration_s": 2.5},
            {"type": "verify.end", "exit_code": 0, "duration_s": 1.2},
            {"type": "pin.added", "text": "Keep the regression checks"},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    assert entry.main(["sessions", "show", "fan-l1"]) == 0
    out = capsys.readouterr().out
    assert (
        "verify:     green on the final tree\n"
        "            ✗ exit 1 · 2.5s\n"
        "            ✓ pass · 1.2s\n"
    ) in out
    assert out.count("verify:") == 1
    assert out.index("✓ pass") < out.index("pins:       Keep the regression checks")


def test_show_keeps_verify_in_the_command_and_the_reason(
    group: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only the transcript's leading label belongs to the heading."""
    events: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "verify.start", "command": ["echo", "verify: build"]},
    ]
    _log(group, "fan-l1", events)
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(group), session_id="fan-l1")
    process.write_worker_pid(layout.session_dir, os.getpid())
    assert entry.main(["sessions", "show", "fan-l1"]) == 0
    assert "verify:\n            running `echo 'verify: build'`\n" in capsys.readouterr().out

    events.extend(
        [
            {
                "type": "verify.end",
                "exit_code": 1,
                "reason": "verify: build failed\nverify: missing target",
                "duration_s": 1.5,
            },
            {"type": "session.stop", "reason": "finish_session", "verification": "failed"},
        ]
    )
    _log(group, "fan-l1", events)
    assert entry.main(["sessions", "show", "fan-l1"]) == 0
    assert (
        "verify:     red on the final tree\n"
        "            ✗ exit 1: verify: build failed\n"
        "            verify: missing target · 1.5s\n"
    ) in capsys.readouterr().out


def test_show_names_the_start_gates_verdict_beside_the_final_one(
    group: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The verify line says what the gate made of the tree before the run's first turn."""
    _log(
        group,
        "fan-l1",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "verify.baseline", "ok": False, "turn": 0},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )

    assert entry.main(["sessions", "show", "fan-l1"]) == 0
    out = capsys.readouterr().out
    assert "verify:     green on the final tree (red before the run)\ntask:" in out
    assert out.count("verify:") == 1

    assert entry.main(["sessions", "show", "fan-l1", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["baseline_ok"] is False


def test_status_json_keeps_comparison_on_its_owner(
    group: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Child status names the group; parent status carries its ranking and judge cost."""
    assert entry.main(["sessions", "show", "fan-l2", "--json"]) == 0
    child = json.loads(capsys.readouterr().out)
    assert child["placement"] == {"group": "fan", "rank": 1, "of": 2, "winner": True}
    assert child["comparison"] is None
    assert entry.main(["sessions", "show", "fan", "--json"]) == 0
    parent = json.loads(capsys.readouterr().out)
    assert parent["placement"] is None
    assert parent["comparison"] == {
        "group": "fan",
        "ranking": ["fan-l2", "fan-l1"],
        "ranked_by": "judge",
        "rationale": "covers the edge case",
        "judge_cost_usd": 0.0123,
        "judge_cost_partial": True,
    }
    assert entry.main(["sessions", "show", "fan-l2"]) == 0
    assert "judge: covers the edge case" in capsys.readouterr().out


@pytest.fixture
def ordinary_parent(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """A run that used `/parallel` once: no group stamp, two children by lineage, one record."""
    from agent6.sessions import child_dispatch

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _session(repo, "co", {})
    for child in (1, 2):
        _session(
            repo,
            f"co-p1-l{child}",
            {
                "models": {"driver": {"provider": "openai", "model": f"child-{child}"}},
                "parallel": {"group": "co-p1", "number": child, "parent": "co"},
            },
        )
    parent = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id="co")
    child_dispatch.write_record(
        parent.session_dir,
        child_dispatch.DispatchRecord(
            identity="co-p1",
            source="operator",
            owner="exec-1",
            turn=2,
            base="a" * 40,
            spec="2",
            children=(
                child_dispatch.ChildRecord(
                    session_id="co-p1-l1",
                    number=1,
                    task="audit",
                    end=child_records.ChildEnd("finished", ref="agent6/co-p1-l1", commits=1),
                    merge=child_records.ChildMerge("merged", sha="b" * 40),
                    usage=child_dispatch.UsageRecord(usd=0.5),
                    settled=True,
                ),
                child_dispatch.ChildRecord(
                    session_id="co-p1-l2",
                    number=2,
                    task="audit",
                    end=child_records.ChildEnd("finished"),
                    merge=child_records.ChildMerge("no_changes"),
                    usage=child_dispatch.UsageRecord(usd=0.25),
                    settled=True,
                ),
            ),
            state="complete",
            message="[parallel] group co-p1 complete",
            delivered=True,
        ),
        now=1.0,
    )
    return repo


def test_show_on_an_ordinary_parent_lists_its_children_with_their_merges(
    ordinary_parent: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A `/parallel` run is no group: no group line, its children listed with their outcomes."""
    assert entry.main(["sessions", "show", "co"]) == 0
    out = capsys.readouterr().out
    assert "group:" not in out
    assert "children:      2" in out
    assert "co-p1 attempt 1" in out and "co-p1-l1" in out and "openai/child-1" in out
    assert "passed · merged into co's chain at bbbbbbbbbbbb" in out
    assert "co-p1 attempt 2" in out and "passed · no changes" in out


def test_show_on_a_child_of_an_ordinary_parent_names_it(
    ordinary_parent: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert entry.main(["sessions", "show", "co-p1-l1"]) == 0
    assert "child of:    co (attempt 1 of group co-p1)" in capsys.readouterr().out


@pytest.fixture
def child_roster(ordinary_parent: pathlib.Path) -> pathlib.Path:
    """Record a live child, two retained refs, a launch failure and a reviewer's verdict."""
    git = ["git", "-C", str(ordinary_parent)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "base"], check=True)
    state = paths.state_dir(ordinary_parent)
    root = sessions_layout.SessionLayout(state, "co").session_dir
    for i, outcome in enumerate(("running", "stopped", "retained", "failed", "panel"), start=2):
        group = f"co-p{i}"
        sid = f"{group}-l1"
        task = f"check {outcome} case"
        child = child_dispatch.ChildRecord(session_id=sid, number=1, task=task, model="fast")
        if outcome == "failed":
            never = child_records.ChildEnd("never_started", error="route unavailable")
            child = child.model_copy(update={"end": never})
        else:
            _session(
                ordinary_parent,
                sid,
                {
                    "parallel": {"group": group, "parent": "co", "number": 1},
                    "models": {"driver": {"provider": "p", "model": "small"}},
                    "mode": "reviewer" if outcome == "panel" else "run",
                },
            )
        directory = root.parent / sid
        if outcome == "running":
            process.write_worker_pid(directory, os.getpid())
            _log(
                ordinary_parent,
                sid,
                [
                    {"type": "session.start", "ts": 100, "mode": "run"},
                    {
                        "type": "budget.update",
                        "input_total": 100,
                        "output_total": 23,
                        "usd_total": 0.25,
                    },
                    {"type": "tool.call", "turn": 4, "name": "read_file", "call_id": 1},
                ],
            )
        elif outcome in ("stopped", "retained"):
            subprocess.run([*git, "branch", f"agent6/{sid}"], check=True)
            if outcome == "stopped":
                _log(
                    ordinary_parent,
                    sid,
                    [
                        {"type": "session.start", "mode": "run", "user_task": task},
                        {
                            "type": "session.stop",
                            "reason": "steer_abort",
                            "stopped_by": "parent",
                            "summary": "stopped by its parent after turn 2",
                            "verification": "unverified",
                        },
                    ],
                )
            child = child.model_copy(
                update={
                    "end": child_records.ChildEnd(
                        "stopped" if outcome == "stopped" else "finished",
                        stopped_by="parent" if outcome == "stopped" else "",
                        ref=f"agent6/{sid}",
                        commits=i,
                    ),
                    "merge": child_records.ChildMerge("retained"),
                }
            )
        elif outcome == "panel":
            reviewer = sessions_layout.SessionLayout(state, sid, "reviewers").session_dir
            reviewer.parent.mkdir(exist_ok=True)
            directory.rename(reviewer)
            completion.write_completion(
                reviewer,
                completion.CompletionRecord(
                    text='{"order":["b","a"],"summary":"b checks more paths"}',
                    stop_reason="answered",
                    output_tokens=12,
                    calls=1,
                ),
            )
        child_dispatch.write_record(
            root,
            child_dispatch.DispatchRecord(
                identity=group,
                source="panel" if outcome == "panel" else "model",
                owner="exec-1",
                base="a" * 40,
                turn=i,
                children=(child,),
                state="running" if outcome == "running" else "complete",
                message="dispatch failed: route unavailable" if outcome == "failed" else "",
            ),
            now=i,
        )
    return root


@pytest.mark.parametrize("surface", ["show", "list", "attach"])
def test_cli_child_roster_text(
    child_roster: pathlib.Path, capsys: pytest.CaptureFixture[str], surface: str
) -> None:
    """Each parent view includes children with no run row and names the retained work."""
    args = {
        "show": ["sessions", "show", "co"],
        "list": ["sessions", "list", "--children"],
        "attach": ["attach", "co"],
    }[surface]
    assert entry.main(args) == 0
    out = capsys.readouterr().out
    for words in (
        "co-p2 attempt 1",
        "co-p2-l1",
        "check running case",
        "p/small",
        "fast",
        "running",
        "read_file",
        "turn 4",
        "123 tokens",
        "$0.25",
        "elapsed",
        "stopped by its parent · not merged; retained",
        "agent6/co-p3-l1",
        "3 commits",
        "retained",
        "agent6/co-p4-l1",
        "4 commits",
        "co-p5-l1",
        "never started",
        "route unavailable",
        "reviewer 1",
        "b > a",
        "b checks more paths",
    ):
        assert words in out, out


@pytest.mark.parametrize("surface", ["show", "list", "attach"])
def test_cli_child_roster_json(
    child_roster: pathlib.Path, capsys: pytest.CaptureFixture[str], surface: str
) -> None:
    """The CLI reports the dispatch facts even when the child has no manifest."""
    args = {
        "show": ["sessions", "show", "co"],
        "list": ["sessions", "list"],
        "attach": ["attach", "co"],
    }[surface]
    assert entry.main([*args, "--json"]) == 0
    obj = json.loads(capsys.readouterr().out)
    rows = (obj[0] if surface == "list" else obj)["children"]
    assert len(rows) == 7
    merged, _, live, stopped, held, absent, reviewer = rows
    assert (merged["status"], merged["merge"]["status"], merged["merged_into_parent"]) == (
        "passed",
        "merged",
        "co",
    )
    assert tuple(
        live[k]
        for k in (
            "number",
            "task",
            "session_id",
            "route",
            "model",
            "status",
            "current_tool",
            "turn",
            "tokens",
            "spend_usd",
        )
    ) == (
        1,
        "check running case",
        "co-p2-l1",
        "p/small",
        "fast",
        "running",
        "read_file",
        4,
        123,
        0.25,
    )
    assert live["elapsed_s"] > 0
    assert (stopped["status"], stopped["end"]["stopped_by"]) == ("stopped", "parent")
    assert held["status"] == "passed" and not held["end"].get("stopped_by")
    for row, end_status, sid, commits in [
        (stopped, "stopped", "co-p3-l1", 3),
        (held, "finished", "co-p4-l1", 4),
    ]:
        assert (row["end"]["status"], row["merge"]["status"]) == (end_status, "retained")
        assert (row["end"]["ref"], row["commits"]) == (f"agent6/{sid}", commits)
    assert (
        not absent["launched"]
        and absent["status"] == "never started"
        and "route unavailable" in absent["error"]
    )
    assert (reviewer["verdict_order"], reviewer["verdict_summary"]) == (
        ["b", "a"],
        "b checks more paths",
    )


@pytest.mark.parametrize("command", ["show", "receipt"])
def test_a_queued_steer_stays_on_its_childs_status_line(
    child_roster: pathlib.Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    """A line break in a steer cannot start a second row on the roster or receipt."""
    sid = "co-p2-l1"
    assert ipc_steer.submit_steer(
        child_roster.parent / sid, "Read the tests.\nPlease check the documentation."
    )
    assert entry.main(["sessions", command, "co"]) == 0
    line = next(line for line in capsys.readouterr().out.splitlines() if sid in line)
    assert (
        "running · steer queued, not yet delivered: Read the tests. Please check the documentation."
        in line
    )


def test_steer_and_stop_address_only_the_named_child(child_roster: pathlib.Path) -> None:
    """An explicit child id never steers or stops the parent."""
    sid = "co-p2-l1"
    assert entry.main(["steer", sid, "keep the change small"]) == 0
    assert ipc_steer.take_steer_answer(child_roster.parent / sid) == "keep the change small"
    assert not ipc_steer.steer_answer_written(child_roster)
    assert entry.main(["stop", sid, "--after-turn"]) == 0
    assert ipc.read_stop_request(child_roster.parent / sid) is not None
    assert ipc.read_stop_request(child_roster) is None


def test_list_counts_recorded_children_and_nests_their_reviewers(
    child_roster: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A reviewer of a child stays under that child at both listing depths."""
    child = child_roster.parent / "co-p2-l1"
    child_dispatch.write_record(
        child,
        child_dispatch.DispatchRecord(
            identity="co-p2-l1-r1",
            source="panel",
            owner="sub",
            base="a" * 40,
            turn=1,
            children=(
                child_dispatch.ChildRecord(session_id="nested-reviewer", number=1, task="review"),
            ),
            state="complete",
            message="no reviewer route",
        ),
        now=3,
    )
    assert entry.main(["sessions", "list"]) == 0
    assert "co (7 children)" in capsys.readouterr().out
    assert entry.main(["sessions", "list", "--children"]) == 0
    out = capsys.readouterr().out
    assert "    └ nested-reviewer" in out and "no reviewer route" in out
    assert entry.main(["sessions", "list", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["children"][2]["children"][0]["session_id"] == "nested-reviewer"
