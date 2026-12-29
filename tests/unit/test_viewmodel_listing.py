# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The shared run-listing helpers (session_mtime, task_snippet, summarize_session_dir)."""

from __future__ import annotations

import dataclasses
import datetime
import json
import os
import pathlib
import time
from typing import Any

import pytest

from agent6.sessions import ipc_questions, ipc_steer
from agent6.sessions import manifest as sessions_manifest
from agent6.viewmodel import comparison, format, listing, merges, review, wire
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import status as session_status
from agent6.viewmodel.session import view as state_view


def test_continuation_keeps_original_task(tmp_path: pathlib.Path) -> None:
    """Two executions keep the original label and show the latest work below it."""
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {"version": 0, "session_id": tmp_path.name, "mode": "run", "user_task": "do more"}
        )
    )
    journal = [
        {"type": "session.start", "mode": "run", "user_task": "original task"},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        {"type": "session.resume", "steer": "do more"},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    (tmp_path / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in journal))
    summary = listing.summarize_session_dir(tmp_path)
    assert summary.task_label.task == "original task"
    assert listing.summary_row(summary)["task_line"] == "original task\ncontinued: do more"
    (tmp_path / "manifest.json").write_text(
        json.dumps({"version": 0, "mode": "run", "user_task": "latest work"})
    )
    with (tmp_path / "logs.jsonl").open("a") as log:
        log.write(json.dumps({"type": "session.resume", "steer": "latest work"}) + "\n")
    summary = listing.summarize_session_dir(tmp_path)
    assert summary.task_label.line() == "original task\ncontinued: latest work"


def test_run_mtime_prefers_log_over_dir(tmp_path: pathlib.Path) -> None:
    d = tmp_path / "run"
    d.mkdir()
    log = d / "logs.jsonl"
    log.write_text("{}\n", encoding="utf-8")
    os.utime(log, (1000.0, 1000.0))
    os.utime(d, (5000.0, 5000.0))  # dir bumped later (a viewer wrote frontend.pid)
    assert listing.session_mtime(d) == 1000.0  # keyed off the log, not the dir


def test_run_mtime_of_a_log_less_session_is_its_manifest(tmp_path: pathlib.Path) -> None:
    """Opening a parked run or a `fork --no-run` in a viewer never floats it to the top of a list.

    Both have no log, and the `frontends/` claim the viewer writes bumped the dir mtime.
    """
    d = tmp_path / "run"
    d.mkdir()
    manifest = d / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    os.utime(manifest, (2000.0, 2000.0))
    os.utime(d, (9000.0, 9000.0))  # a viewer's claim bumped the dir

    assert listing.session_mtime(d) == 2000.0

    bare = tmp_path / "husk"
    bare.mkdir()
    os.utime(bare, (2000.0, 2000.0))
    assert listing.session_mtime(bare) == 2000.0  # nothing but the dir -> the dir


def test_task_snippet_skips_seeded_file_block() -> None:
    task = (
        "# agent6 ask\n\n## Question\n\n"
        '<file path="a.py">\ndef f(): pass\nSHOULD NOT SHOW\n</file>\n\n'
        "why is the broker slow?\n\n## Answer\n"
    )
    assert session_status.task_snippet(task) == "why is the broker slow?"


def test_task_snippet_is_the_operators_words_under_a_from_seed_and_skills() -> None:
    """The headline everywhere is what the operator typed, not the prepended skill or digest block.

    A clipped copy that cuts inside the block drops the open block instead of showing its opener.
    """
    from agent6 import task_text

    seeded = (
        '<prior-run id="agile-echo-H2EWX5">\nThis digest describes an earlier agent6 session.\n'
        "## Task\nhow many functions?\n</prior-run>\n\n"
        "add a module docstring to calc.py"
    )
    assert session_status.task_snippet(seeded) == "add a module docstring to calc.py"
    skilled = (
        "Apply the operator-installed skill(s) below to this task.\n\n"
        '<skill name="tdd">\nwrite the test first\n</skill>\n\n---\n\n'
        "add a --json flag\nmore detail"
    )
    assert session_status.task_snippet(skilled) == "add a --json flag"
    assert task_text.operator_task_text(skilled) == "add a --json flag\nmore detail"
    assert (
        task_text.operator_task_text(seeded[:60]) == ""
    )  # clipped inside the block: nothing invented
    assert session_status.task_snippet("plain words") == "plain words"


def test_task_snippet_plain_task() -> None:
    assert session_status.task_snippet("add a --json flag\nmore detail") == "add a --json flag"


def test_task_snippet_drops_a_markdown_heading_mark() -> None:
    """A task pasted from a TASK.md opens with `# Title`; every listing and card showed the marks.

    A `#` with no space after it (`#include`) is not a heading.
    """
    assert session_status.task_snippet("# Implement `parse_url` per RFC 3986\n\nbody") == (
        "Implement `parse_url` per RFC 3986"
    )
    assert session_status.task_snippet("### deep heading") == "deep heading"
    assert (
        session_status.task_snippet("#include <stdio.h> fails, why?")
        == "#include <stdio.h> fails, why?"
    )


def test_task_snippet_falls_back_to_stripped_text() -> None:
    assert session_status.task_snippet("   ") == ""


def test_task_snippet_of_a_task_that_is_only_a_file_block_is_its_first_line() -> None:
    """With no words of the operator's, the headline is the block's opener naming the file."""
    task = '<file path="question.md">\nWhy is the broker slow?\n</file>'
    assert session_status.task_snippet(task) == '<file path="question.md">'


def _stamp(session_dir: pathlib.Path, placement: object) -> None:
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "manifest.json").write_text(
        json.dumps({"placement": placement}), encoding="utf-8"
    )


def test_run_compare_and_is_winner_read_the_manifest_block(tmp_path: pathlib.Path) -> None:
    """A child keeps its placement and group reference without the group facts."""
    win = tmp_path / "win"
    _stamp(win, {"group": "fan", "rank": 1, "of": 2, "winner": True})
    assert comparison.is_winner(win) is True
    assert isinstance(comparison.session_placement(win), sessions_manifest.PlacementStamp)
    loser = tmp_path / "loser"
    _stamp(loser, {"group": "fan", "rank": 2, "of": 2, "winner": False})
    assert comparison.is_winner(loser) is False
    # A run outside any group (no manifest / no placement block) reads as None.
    plain = tmp_path / "plain"
    plain.mkdir()
    assert comparison.session_placement(plain) is None and comparison.is_winner(plain) is False


def test_group_facts_require_the_recorded_owner_and_group(tmp_path: pathlib.Path) -> None:
    """A missing or mismatched owner leaves the child's placement readable without group facts."""
    from agent6.viewmodel import comparison

    runs = tmp_path / "sessions" / "runs"
    child = runs / "child"
    _stamp(child, {"group": "fan", "rank": 1, "of": 2, "winner": True})
    placement = comparison.session_placement(child)
    assert comparison.session_comparison(child) is None
    assert format.format_compare(placement) == ("rank 1/2 · winner", "")
    owner = runs / "fan-longer"
    owner.mkdir()
    (owner / "manifest.json").write_text(
        json.dumps({"comparison": {"group": "fan", "rationale": "not this owner"}}),
        encoding="utf-8",
    )
    assert comparison.session_comparison(child) is None
    owner.rename(runs / "fan")
    owner = runs / "fan"
    (owner / "manifest.json").write_text("{", encoding="utf-8")
    assert comparison.session_comparison(child) is None
    (owner / "manifest.json").write_text(
        json.dumps({"comparison": {"group": "other", "rationale": "not this group"}}),
        encoding="utf-8",
    )
    assert comparison.session_comparison(child) is None
    (owner / "manifest.json").write_text(
        json.dumps({"comparison": {"group": "fan", "rationale": "the group's reason"}}),
        encoding="utf-8",
    )
    record = comparison.session_comparison(child)
    assert record is not None and record.rationale == "the group's reason"
    assert comparison.session_comparison(owner) == record


def test_format_compare_headline_and_rationale() -> None:
    won = format.format_compare(
        sessions_manifest.PlacementStamp(rank=1, of=3, winner=True, group="fan"),
        sessions_manifest.ComparisonStamp(
            group="fan", ranked_by="judge", rationale="cleanest diff"
        ),
    )
    assert won == ("rank 1/3 · winner · judge", "cleanest diff")
    # A loser, mechanical, no rationale.
    lost = format.format_compare(
        sessions_manifest.PlacementStamp(rank=2, of=3, winner=False, group="fan"),
        sessions_manifest.ComparisonStamp(group="fan"),
    )
    assert lost == ("rank 2/3 · mechanical", "")
    # No stamp -> None.
    assert format.format_compare(None) is None


def test_format_branch_is_the_one_wording_and_manifest_branches_carries_it(
    tmp_path: pathlib.Path,
) -> None:
    """`branch_line` names the checkout merge if recorded, else the intended merge target.

    "" without a run branch; `manifest_branches` hands it to every header.
    """
    import json

    assert format.format_branch("agent6/x", "main", "") == "agent6/x → merges into main"
    assert format.format_branch("agent6/x", "main", "main") == "agent6/x (merged into main)"
    assert format.format_branch("agent6/x", "", "") == "agent6/x"
    assert format.format_branch("", "main", "") == ""
    d = tmp_path / "run-x"
    d.mkdir()
    (d / "manifest.json").write_text(
        json.dumps({"mode": "run", "run_branch": "agent6/x", "base_branch": "main"})
    )
    assert wire.manifest_branches(d) == {
        "run_branch": "agent6/x",
        "base_branch": "main",
        "branch_line": "agent6/x → merges into main",
    }
    (d / "manifest.json").write_text(json.dumps({"mode": "ask"}))
    assert wire.manifest_branches(d) == {}


def test_manifest_header_carries_the_fork_lineage_in_one_wording(tmp_path: pathlib.Path) -> None:
    """`forked_from` is `<parent>@turn <n> (<sha12>)` on every header of a fork, else absent."""
    import json

    from agent6.viewmodel import wire

    assert (
        format.format_lineage("orig-run-AAAAAA", 3, "a" * 40)
        == "orig-run-AAAAAA@turn 3 (aaaaaaaaaaaa)"
    )
    assert format.format_lineage("orig-run-AAAAAA", 3, None) == "orig-run-AAAAAA@turn 3"
    assert format.format_lineage(None, None, None) == ""
    d = tmp_path / "fork-x"
    d.mkdir()
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "mode": "run",
                "forked_from_session_id": "orig-run-AAAAAA",
                "forked_from_turn": 3,
                "forked_from_sha": "b" * 40,
            }
        )
    )
    assert wire.manifest_header(d)["forked_from"] == "orig-run-AAAAAA@turn 3 (bbbbbbbbbbbb)"
    (d / "manifest.json").write_text(json.dumps({"mode": "run"}))
    assert "forked_from" not in wire.manifest_header(d)


def test_manifest_branches_claims_merged_only_while_the_stamp_holds(tmp_path: pathlib.Path) -> None:
    """A run resumed after its merge reads as awaiting a merge again, with the repo at hand.

    The web Merge button read the raw stamp and stayed disabled over unmerged commits.
    """
    import json
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t"}
    env["GIT_COMMITTER_EMAIL"] = "t@t"
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "base"], check=True, env=env)
    subprocess.run([*git, "branch", "agent6/x"], check=True)
    tip = subprocess.run(
        [*git, "rev-parse", "agent6/x"], check=True, capture_output=True, text=True
    ).stdout.strip()
    d = tmp_path / "run-x"
    d.mkdir()
    stamped = {
        "mode": "run",
        "run_branch": "agent6/x",
        "base_branch": "main",
        "merged": {"into": "main", "sha": tip, "tip": tip},
    }
    (d / "manifest.json").write_text(json.dumps(stamped))
    assert wire.manifest_branches(d, repo=repo)["branch_line"] == "agent6/x (merged into main)"
    # A later commit on the run branch: the stamp no longer describes it.
    subprocess.run([*git, "checkout", "-q", "agent6/x"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "more"], check=True, env=env)
    got = wire.manifest_branches(d, repo=repo)
    assert "merged_into_checkout" not in got
    assert got["branch_line"] == "agent6/x → merges into main"
    # Without the repo the manifest fact stands as recorded.
    assert wire.manifest_branches(d)["merged_into_checkout"] == "main"


def test_manifest_branches_names_the_ref_holding_the_commits(tmp_path: pathlib.Path) -> None:
    """`commits_ref` is the ref a merge or diff reads: run branch, else chain ref, else none.

    The web Merge button gated on `run_branch`, so a `branch_per_run = false` run read "no branch
    to merge" while `sessions merge` could merge it.
    """
    import subprocess

    from agent6.vcs.git import ref_read

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    (repo / "a.txt").write_text("x", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "a.txt"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "i"],
        check=True,
    )
    d = tmp_path / "s"
    d.mkdir()
    (d / "manifest.json").write_text(
        json.dumps({"session_id": "x", "run_branch": None, "base_branch": "main"}), encoding="utf-8"
    )
    assert "commits_ref" not in wire.manifest_branches(d, repo=repo)
    chain = ref_read.chain_ref_for("x")
    subprocess.run(["git", "-C", str(repo), "update-ref", chain, "HEAD"], check=True)
    assert wire.manifest_branches(d, repo=repo)["commits_ref"] == chain
    (d / "manifest.json").write_text(
        json.dumps({"session_id": "x", "run_branch": "agent6/x", "base_branch": "main"}),
        encoding="utf-8",
    )
    assert wire.manifest_branches(d, repo=repo)["commits_ref"] == chain  # the branch does not exist
    subprocess.run(["git", "-C", str(repo), "branch", "agent6/x"], check=True)
    assert wire.manifest_branches(d, repo=repo)["commits_ref"] == "agent6/x"


def test_manifest_branches_names_a_branch_only_once_it_exists(tmp_path: pathlib.Path) -> None:
    """The manifest names the run branch at run start; git creates it at the first commit.

    A run stopped before one (or parked before starting) had a header reading `agent6/x → merges
    into main` and an enabled Merge that the CLI then refused with "no branch to merge"; `sessions
    show --json` already reported `run_branch` null. One rule, `existing_run_branch`, for both.
    """
    import json
    import subprocess

    from agent6.viewmodel import wire

    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True)
    d = tmp_path / "run-x"
    d.mkdir()
    (d / "manifest.json").write_text(
        json.dumps({"mode": "run", "run_branch": "agent6/x", "base_branch": "main"})
    )
    (d / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "user_task": "t"})
        + "\n"
        + json.dumps({"type": "session.stop", "reason": "steer_abort"})
        + "\n"
    )
    assert wire.existing_run_branch(sessions_manifest.read_manifest(d), repo) == ""
    assert wire.manifest_branches(d, repo=repo) == {"base_branch": "main"}
    snap = wire.session_snapshot(d, repo=repo)
    assert "run_branch" not in snap and "branch_line" not in snap
    # The first commit creates it: from here the header names it and Merge works.
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t"}
    env["GIT_COMMITTER_EMAIL"] = "t@t"
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "base"], check=True, env=env)
    subprocess.run([*git, "branch", "agent6/x"], check=True)
    assert wire.existing_run_branch(sessions_manifest.read_manifest(d), repo) == "agent6/x"
    assert wire.session_snapshot(d, repo=repo)["branch_line"] == "agent6/x → merges into main"


# --- summarize_session_dir / status_word (shared by TUI hub, web hub, runs list) --


def _write_run(
    base: pathlib.Path, sub: str, session_id: str, events: list[dict[str, object]]
) -> pathlib.Path:
    """A session dir as one looks on disk: a started session has a live worker.pid.

    Tests that model a death overwrite or unlink it.
    """
    import json
    import os

    rd = base / "sessions" / sub / session_id
    rd.mkdir(parents=True)
    (rd / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    if any(e.get("type") in ("session.start", "session.resume") for e in events):
        (rd / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    return rd


def test_summary_reads_mode_task_and_passed(tmp_path: pathlib.Path) -> None:
    rd = _write_run(
        tmp_path,
        "runs",
        "r1",
        [
            {"type": "session.start", "mode": "run", "user_task": "fix [the] bug"},
            {"type": "tool.call", "name": "read_file"},
            {"type": "budget.update", "usd_total": 0.12},
            {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
        ],
    )
    s = listing.summarize_session_dir(rd)
    assert (s.mode, s.task_label.task, s.status, s.detail) == ("run", "fix [the] bug", "passed", "")
    assert s.cost_usd == 0.12


def test_the_row_names_the_branch_while_the_tips_hold_it(tmp_path: pathlib.Path) -> None:
    """A run's branch is a row fact once a commit created it; no snapshot, no branch."""
    rd = _write_run(
        tmp_path, "runs", "r1", [{"type": "session.start", "mode": "run", "user_task": "t"}]
    )
    (rd / "manifest.json").write_text(
        json.dumps(
            {"session_id": "r1", "mode": "run", "run_branch": "agent6/r1", "base_branch": "main"}
        ),
        encoding="utf-8",
    )
    assert listing.summarize_session_dir(rd).branch == ""
    assert listing.summarize_session_dir(rd, branch_tips={}).branch == ""
    held = listing.summarize_session_dir(rd, branch_tips={"agent6/r1": "a" * 40})
    assert held.branch == "agent6/r1"
    assert listing.summary_row(held)["branch"] == "agent6/r1"
    assert listing.summary_row(listing.summarize_session_dir(rd))["branch"] is None


def test_verify_verdict_reads_the_gate_facts_not_the_status_word(tmp_path: pathlib.Path) -> None:
    """The judge's verify tri-state reads the gate facts, not the folded status word.

    finish_session over a red gate folds to "finished", so an all-red group crowned a rank 1
    and exited 0.
    """
    red_finish: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "verify.end", "command": ["pytest"], "exit_code": 1},
        {"type": "session.stop", "verification": "failed", "reason": "finish_session"},
    ]
    rd = _write_run(tmp_path, "runs", "r-red", red_finish)
    assert listing.summarize_session_dir(rd).verification == "failed", (
        "a red gate read as no-verify"
    )

    green: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "verify.end", "command": ["pytest"], "exit_code": 1},
        {"type": "verify.end", "command": ["pytest"], "exit_code": 0},
        {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
    ]
    assert (
        listing.summarize_session_dir(_write_run(tmp_path, "runs", "r-green", green)).verification
        == "passed"
    )

    gateless: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "session.stop", "verification": "not_applicable", "reason": "settled"},
    ]
    assert (
        listing.summarize_session_dir(_write_run(tmp_path, "runs", "r-none", gateless)).verification
        == "not_applicable"
    )

    # A plan never runs its (inferred) gate: no verdict to claim.
    plan: list[dict[str, object]] = [
        {"type": "session.start", "mode": "plan", "user_task": "t"},
        {"type": "session.stop", "verification": "not_applicable", "reason": "finish_planning"},
    ]
    assert (
        listing.summarize_session_dir(_write_run(tmp_path, "plans", "p1", plan)).verification
        == "not_applicable"
    )

    # A prior execution's red is not this execution's: the observation is execution-scoped, like
    # the token counters (the resumed execution may never run the gate at all).
    resumed: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "verify.end", "command": ["pytest"], "exit_code": 1},
        {"type": "session.resume"},
        {"type": "session.stop", "verification": None, "reason": "finish_session"},
    ]
    rd = _write_run(tmp_path, "runs", "r-executions", resumed)
    assert listing.summarize_session_dir(rd).verification is None


def test_a_finish_over_a_red_gate_resumes_plainly(tmp_path: pathlib.Path) -> None:
    """A finish_session over an observed red gate takes a plain resume.

    `finished_needs_new_work` read only the end reason, against its own rule that a red verify is
    what resume is for.
    """
    red: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "verify.end", "command": ["pytest"], "exit_code": 1},
        {"type": "session.stop", "verification": "unverified", "reason": "finish_session"},
    ]
    assert listing.finished_needs_new_work(_write_run(tmp_path, "runs", "r-red", red)) is False
    green: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
    ]
    assert listing.finished_needs_new_work(_write_run(tmp_path, "runs", "r-green", green)) is True
    gateless: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "session.stop", "verification": "not_applicable", "reason": "finish_session"},
    ]
    assert listing.finished_needs_new_work(_write_run(tmp_path, "runs", "r-none", gateless)) is True


def test_a_saved_answer_is_new_work_for_a_finished_run(tmp_path: pathlib.Path) -> None:
    """A finished run whose question got its answer on disk takes a plain resume: it delivers it."""
    green: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "question.prompt", "id": "question-1", "questions": [{"question": "a?"}]},
        {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
    ]
    rd = _write_run(tmp_path, "runs", "r-answered", green)
    assert listing.finished_needs_new_work(rd) is True
    assert ipc_questions.write_question_answers(rd, "question-1", ["yes"])
    assert listing.finished_needs_new_work(rd) is False
    assert (
        listing.needs_new_work(
            finished=True, stop_reason="finish_session", verification="passed", session_dir=rd
        )
        is False
    )


@pytest.mark.parametrize("message_id", ["", "m1"])
def test_a_waiting_instruction_is_new_work_for_a_finished_run(
    tmp_path: pathlib.Path, message_id: str
) -> None:
    """Bare resume must accept both a steer in the slot and one waiting only in the inbox."""
    from agent6.viewmodel.session import state

    events: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
    ]
    rd = _write_run(tmp_path, "runs", "r-steered", events)
    folded = state.fold_session(events)
    assert ipc_steer.submit_steer(rd, "detach")
    assert listing.finished_needs_new_work(rd)
    assert state_view.session_state_as_dict(folded, rd)["needs_new_work"]
    ipc_steer.clear_steer_answer(rd)
    ipc_steer.clear_steer_request(rd)
    assert ipc_steer.submit_steer(rd, "Review the tests.", message_id=message_id)
    assert not listing.finished_needs_new_work(rd)
    assert not state_view.session_state_as_dict(folded, rd)["needs_new_work"]


def test_needs_new_work_is_one_predicate_for_every_surface() -> None:
    """One predicate decides "needs new work"; resume's refusal and the wire both call it.

    The web composer re-derived it without the verification clause.
    """
    fin = "finish_session"
    assert listing.needs_new_work(finished=True, stop_reason=fin, verification="passed") is True
    assert (
        listing.needs_new_work(finished=True, stop_reason=fin, verification="not_applicable")
        is True
    )  # gateless
    assert (
        listing.needs_new_work(finished=True, stop_reason=fin, verification="unverified") is False
    )  # red gate
    assert (
        listing.needs_new_work(finished=True, stop_reason="budget_exhausted", verification="passed")
        is False
    )
    assert listing.needs_new_work(finished=False, stop_reason=fin, verification="passed") is False


def test_a_finish_over_a_red_gate_reads_gate_red(tmp_path: pathlib.Path) -> None:
    """A finish_session over an observed red gate reads "finished · gate red"."""
    red: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "verify.end", "command": ["pytest"], "exit_code": 1},
        {"type": "session.stop", "verification": "failed", "reason": "finish_session"},
    ]
    s = listing.summarize_session_dir(_write_run(tmp_path, "runs", "r-red", red))
    assert (s.status, s.detail) == ("finished", "gate red")
    gateless: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "session.stop", "verification": "not_applicable", "reason": "finish_session"},
    ]
    s = listing.summarize_session_dir(_write_run(tmp_path, "runs", "r-none", gateless))
    assert (s.status, s.detail) == ("finished", "")


@pytest.mark.parametrize(
    ("reason", "verify_exit", "detail"),
    [
        ("silent_finish", 1, "gate red"),
        ("metric_plateau", 0, "unverified"),
    ],
)
def test_implicit_clean_ends_do_not_read_as_failures(
    tmp_path: pathlib.Path, reason: str, verify_exit: int, detail: str
) -> None:
    """Silent and metric-driven completion are clean ends; a not-green tree qualifies them."""
    events: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "verify.end", "command": ["pytest"], "exit_code": verify_exit},
        {
            "type": "session.stop",
            "verification": "failed" if verify_exit else "unverified",
            "reason": reason,
        },
    ]
    s = listing.summarize_session_dir(_write_run(tmp_path, "runs", reason, events))
    assert (s.status, s.detail) == ("finished", detail)


def test_summary_ask_reads_answered_not_passed(tmp_path: pathlib.Path) -> None:
    # An ask verifies nothing; "passed" for a Q&A is a category error. The ask
    # flow's own banner already says "answered", so listings must agree.
    rd = _write_run(
        tmp_path,
        "asks",
        "a1",
        [
            {"type": "session.start", "mode": "ask", "user_task": "what does x do?"},
            {"type": "session.stop", "verification": "passed", "reason": "answered"},
        ],
    )
    s = listing.summarize_session_dir(rd)
    assert (s.mode, s.status, s.detail) == ("ask", "answered", "")


def test_summary_failure_carries_its_reason(tmp_path: pathlib.Path) -> None:
    """A provider_error death reads 'failed · provider_error', never a neutral 'done'."""
    rd = _write_run(
        tmp_path,
        "runs",
        "r1",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "session.stop", "verification": "unverified", "reason": "provider_error"},
        ],
    )
    s = listing.summarize_session_dir(rd)
    assert (s.status, s.detail) == ("failed", format.StopCode("provider_error"))


def test_summary_stop_is_not_a_failure(tmp_path: pathlib.Path) -> None:
    rd = _write_run(
        tmp_path,
        "runs",
        "r1",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "session.stop", "verification": "unverified", "reason": "steer_abort"},
        ],
    )
    assert listing.summarize_session_dir(rd).status == "stopped"


def test_summary_interrupt_reads_as_stopped(tmp_path: pathlib.Path) -> None:
    # A Ctrl-C interrupt is the operator's own act, like steer_abort -- not a
    # failure the listing should flag red.
    rd = _write_run(
        tmp_path,
        "runs",
        "r1",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "session.stop", "verification": "unverified", "reason": "interrupted"},
        ],
    )
    assert listing.summarize_session_dir(rd).status == "stopped"


def test_summary_undone_reads_undone_and_never_unmerged(tmp_path: pathlib.Path) -> None:
    """/undo ends a run with reason "undone", its own word everywhere, never the unmerged mark."""
    rd = _write_run(
        tmp_path,
        "runs",
        "r-undone",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "session.stop", "reason": "undone", "verification": "unverified"},
        ],
    )
    (rd / "manifest.json").write_text(
        json.dumps(
            {"mode": "run", "user_task": "t", "base_sha": "b" * 40, "run_branch": "agent6/r"}
        ),
        encoding="utf-8",
    )
    s = listing.summarize_session_dir(rd, branch_tips={"agent6/r": "c" * 40})
    assert (s.status, s.detail, s.unmerged) == ("undone", "", False)
    assert format.listing_status_label(s.mode, s.status, s.detail, unmerged=s.unmerged) == "undone"


def test_summary_task_is_the_journals_operator_words(tmp_path: pathlib.Path) -> None:
    """The journal owns the listing task, even when the manifest holds a longer copy."""
    from agent6 import task_text
    from agent6.app import stamps
    from agent6.config import model as config_model
    from agent6.sessions import layout

    words = "fix the bug in the parser " * 12
    composed = f'{task_text.SKILLS_PREAMBLE}\n<skill name="tidy">be tidy</skill>\n---\n{words}'
    rd = _write_run(
        tmp_path,
        "runs",
        "r-long",
        [
            {
                "type": "session.start",
                "mode": "run",
                "user_task": task_text.operator_task_text(composed)[: task_text.TASK_DISPLAY_CHARS],
            },
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    stamps.write_session_manifest(
        layout.layout_of(rd),
        session_id="r-long",
        user_task=composed,
        base_sha="",
        base_branch="main",
        run_branch=None,
        cfg=config_model.Config(),
        mode="run",
    )
    s = listing.summarize_session_dir(rd)
    assert (s.mode, s.task_label.task, s.status) == (
        "run",
        task_text.operator_task_text(composed)[: task_text.TASK_DISPLAY_CHARS],
        "passed",
    )


def test_summary_resume_unfinishes(tmp_path: pathlib.Path) -> None:
    """A detached resume appending past the first session.stop reads running again."""
    rd = _write_run(
        tmp_path,
        "runs",
        "r1",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "session.stop", "verification": "unverified", "reason": "steer_abort"},
            {"type": "session.resume", "turn": 2},
        ],
    )
    assert listing.summarize_session_dir(rd).status == "running"


def test_summary_running_and_dead(tmp_path: pathlib.Path) -> None:
    """Liveness is the worker, not log silence: a live pid file separates running from dead."""
    rd = _write_run(tmp_path, "runs", "r2", [{"type": "session.start", "mode": "plan"}])
    assert listing.summarize_session_dir(rd).status == "running"
    (rd / "worker.pid").unlink()  # the worker's finally cleared it on the way out
    assert listing.summarize_session_dir(rd).status == "dead"


def test_summary_unanswered_approval_reads_waiting(tmp_path: pathlib.Path) -> None:
    # A live run whose LAST event is an unanswered approval (or ask_user
    # question) is blocked on the operator; "running" read as busy, and an
    # approval-parked child sat invisible in every hub for hours.
    rd = _write_run(
        tmp_path,
        "runs",
        "r5",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "approval.prompt", "id": "a1", "prompt": "Allow run_command: pytest"},
        ],
    )
    s = listing.summarize_session_dir(rd)
    assert (s.status, s.detail) == ("waiting", "needs answer")
    # Once answered, the run is running again (the approver appends the answer).
    with (rd / "logs.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{"type": "approval.answer", "id": "a1", "approved": true}\n')
    assert listing.summarize_session_dir(rd).status == "running"


def test_summary_dead_worker_reads_dead_at_once(tmp_path: pathlib.Path) -> None:
    # A killed run (worker.pid points at a dead process, no session.stop) must not
    # read "running" for the whole silence window; the pid probe settles it now.
    rd = _write_run(tmp_path, "runs", "r3", [{"type": "session.start", "mode": "run"}])
    (rd / "worker.pid").write_text(
        "999999999\nturn", encoding="utf-8"
    )  # beyond pid_max: never alive
    assert listing.summarize_session_dir(rd).status == "dead"


def test_summary_live_worker_with_a_silent_log_stays_running(tmp_path: pathlib.Path) -> None:
    # The converse: a live worker blocked in a long provider call emits no
    # events for minutes, and must not read dead for it.
    import os

    rd = _write_run(tmp_path, "runs", "r4", [{"type": "session.start", "mode": "run"}])
    (rd / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    assert listing.summarize_session_dir(rd).status == "running"


def test_summary_carries_the_partial_cost_marker(tmp_path: pathlib.Path) -> None:
    """LogScan's sticky usd_partial reaches SessionSummary, so listings print the run page's ~$."""
    rd = _write_run(
        tmp_path,
        "runs",
        "r1",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "budget.update", "usd_total": 0.0123, "usd_partial": True},
            {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
        ],
    )
    assert listing.summarize_session_dir(rd).usd_partial is True
    clean = _write_run(
        tmp_path,
        "runs",
        "r2",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "budget.update", "usd_total": 0.0123},
            {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
        ],
    )
    assert listing.summarize_session_dir(clean).usd_partial is False


def test_run_is_live_finished_run_with_lingering_pid_is_not_live(tmp_path: pathlib.Path) -> None:
    """A finished run whose worker.pid survives into teardown is not live.

    session_is_live folds the log facts; fed empty facts it degenerated to worker_is_alive and
    called this run "starting".
    """
    rd = _write_run(
        tmp_path,
        "runs",
        "r1",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
        ],
    )
    (rd / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    assert listing.session_is_live(rd) is False


def test_run_is_live_waiting_on_an_answer_is_live(tmp_path: pathlib.Path) -> None:
    # Blocked on an unanswered approval with a live worker: the answer WILL be
    # read, so the prompt buttons and the composer stay live.
    rd = _write_run(
        tmp_path,
        "runs",
        "r1",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "approval.prompt", "id": "a1", "prompt": "Allow run_command: pytest"},
        ],
    )
    (rd / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    assert listing.session_is_live(rd) is True


def test_run_is_live_dead_worker_is_not_live(tmp_path: pathlib.Path) -> None:
    rd = _write_run(tmp_path, "runs", "r1", [{"type": "session.start", "mode": "run"}])
    (rd / "worker.pid").write_text("999999999\nturn", encoding="utf-8")  # beyond pid_max
    assert listing.session_is_live(rd) is False


def test_run_is_live_unstarted_dirs(tmp_path: pathlib.Path) -> None:
    # A parked submission or fork --no-session dir: nothing polls markers -> not
    # live (resume is the offer). A launching worker (pid, no events yet) is.
    rd = tmp_path / "sessions" / "runs" / "parked"
    rd.mkdir(parents=True)
    (rd / "manifest.json").write_text(
        json.dumps({"version": 0, "parked": {"task": "queued work"}}), encoding="utf-8"
    )
    assert listing.session_is_live(rd) is False
    live = _write_run(tmp_path, "runs", "launching", [])
    (live / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    assert listing.session_is_live(live) is True


def test_summary_ask_task_comes_from_journal(tmp_path: pathlib.Path) -> None:
    rd = _write_run(
        tmp_path,
        "asks",
        "a1",
        [
            {"type": "session.start", "mode": "ask", "user_task": "what is the default port?"},
            {"type": "session.stop", "verification": "passed"},
        ],
    )
    (rd / "transcript.md").write_text(
        "# agent6 ask\n\n## Question\n\nwhat is the default port?\n", encoding="utf-8"
    )
    s = listing.summarize_session_dir(rd)
    assert session_status.task_snippet(s.task_label.task) == "what is the default port?"


def test_summary_ask_task_is_the_question_behind_a_prior_run_block(tmp_path: pathlib.Path) -> None:
    """A `/btw` or `ask --from` transcript listed as `<prior-run id="...">`, not its question."""
    rd = _write_run(
        tmp_path,
        "asks",
        "a3",
        [
            {
                "type": "session.start",
                "mode": "ask",
                "user_task": "in one line, what does __all__ do?",
            },
            {"type": "session.stop", "verification": "passed"},
        ],
    )
    (rd / "transcript.md").write_text(
        '# agent6 ask\n\n## Question\n\n<prior-run id="run-AAAA11">\n## Task\nadd x\n'
        "</prior-run>\nin one line, what does __all__ do?\n\n## Answer\n\nThe export list.\n",
        encoding="utf-8",
    )
    s = listing.summarize_session_dir(rd)
    assert s.task_label.task == "in one line, what does __all__ do?"
    (rd / "transcript.md").write_text(
        "# agent6 ask\n\n## Question\n\n<div> is not centered, why?\n\n## Answer\n\nFlex.\n",
        encoding="utf-8",
    )
    assert listing.summarize_session_dir(rd).task_label.task == "in one line, what does __all__ do?"


def test_summary_ask_task_is_the_question_even_when_it_starts_with_a_hash(
    tmp_path: pathlib.Path,
) -> None:
    """Only the leading `#` comment lines are skipped, never the question itself."""
    rd = _write_run(
        tmp_path,
        "asks",
        "a2",
        [
            {
                "type": "session.start",
                "mode": "ask",
                "user_task": "#include <stdio.h> fails to compile, why?",
            },
            {"type": "session.stop", "verification": "passed"},
        ],
    )
    (rd / "transcript.md").write_text(
        "# agent6 ask\n\n## Question\n\n#include <stdio.h> fails to compile, why?\n\n"
        "## Answer\n\nThe header search path is wrong.\n",
        encoding="utf-8",
    )
    s = listing.summarize_session_dir(rd)
    assert (
        session_status.task_snippet(s.task_label.task)
        == "#include <stdio.h> fails to compile, why?"
    )


def test_summary_no_logs(tmp_path: pathlib.Path) -> None:
    rd = tmp_path / "sessions" / "runs" / "empty"
    rd.mkdir(parents=True)
    s = listing.summarize_session_dir(rd)
    assert (s.status, s.task_label.task) == ("created", "(no logs)")


def test_summary_torn_manifest_reads_unreadable_not_created(tmp_path: pathlib.Path) -> None:
    """A manifest that exists but fails to parse is damage, never the "created" word.

    "created" reads as "never started" and offers to resume garbage; a dir with no manifest yet
    is a legitimate created.
    """
    rd = tmp_path / "sessions" / "runs" / "torn"
    rd.mkdir(parents=True)
    (rd / "manifest.json").write_text("{not json", encoding="utf-8")
    s = listing.summarize_session_dir(rd)
    assert s.status == "unreadable"
    # The reason is a status cell on every surface: a four-line pydantic
    # report widened every row's column and put a URL in the state line.
    (rd / "manifest.json").write_text('{"mode": 5}', encoding="utf-8")
    s = listing.summarize_session_dir(rd)
    assert s.status == "unreadable"
    assert isinstance(s.detail, str)
    assert "\n" not in s.detail and 0 < len(s.detail) <= 60


def test_summary_plan_reads_planned_not_passed(tmp_path: pathlib.Path) -> None:
    # A plan pass ends via finish_planning (its only clean exit) with
    # verification="passed"; it gates nothing, so it must read "planned", not "passed".
    rd = _write_run(
        tmp_path,
        "runs",
        "p1",
        [
            {"type": "session.start", "mode": "plan", "user_task": "plan the refactor"},
            {"type": "session.stop", "verification": "passed", "reason": "finish_planning"},
        ],
    )
    s = listing.summarize_session_dir(rd)
    assert (s.mode, s.status, s.detail) == ("plan", "planned", "")
    # A real run still reads "passed" (finish_session + verification) -- unchanged.
    rd2 = _write_run(
        tmp_path,
        "runs",
        "r1",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
        ],
    )
    assert listing.summarize_session_dir(rd2).status == "passed"


def test_summary_manifest_only_fork_shows_mode_and_task(tmp_path: pathlib.Path) -> None:
    # A `fork --no-run` fork has a manifest (mode + task) but no logs yet; the
    # listing must show them, not a blank "? ? (no logs)".
    rd = tmp_path / "sessions" / "runs" / "child"
    rd.mkdir(parents=True)
    (rd / "manifest.json").write_text(
        json.dumps({"mode": "plan", "user_task": "carry this forward"}), encoding="utf-8"
    )
    s = listing.summarize_session_dir(rd)
    assert (s.mode, s.task_label.task, s.status) == ("plan", "carry this forward", "created")


def test_summary_launching_run_reads_starting(tmp_path: pathlib.Path) -> None:
    # A run with no verify_command spends ~80s inferring one BEFORE session.start.
    # During it the log has a model.call (the inference LLM call) but no session.start,
    # and the worker is alive -- it must read "starting" (its real mode+task from
    # the manifest), not a blank "? / (no task) / running" that looks missing.
    rd = _write_run(
        tmp_path, "runs", "boot", [{"type": "model.call", "actor": "helper:verify_inferer"}]
    )
    (rd / "manifest.json").write_text(
        json.dumps({"mode": "run", "user_task": "refactor the loop"}), encoding="utf-8"
    )
    (rd / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")  # a live worker
    s = listing.summarize_session_dir(rd)
    assert (s.mode, s.task_label.task, s.status) == ("run", "refactor the loop", "starting")


def test_summary_pre_start_dead_worker_says_it_died_launching(tmp_path: pathlib.Path) -> None:
    """A worker killed during preflight reads with its own reason, not "created" or a bare "dead".

    Its pid file survives with preflight events and real spend; a dir with no pid file ever stays
    "created".
    """
    rd = _write_run(
        tmp_path, "runs", "dead", [{"type": "model.call", "actor": "helper:verify_inferer"}]
    )
    (rd / "manifest.json").write_text(
        json.dumps({"mode": "run", "user_task": "t"}), encoding="utf-8"
    )
    (rd / "worker.pid").write_text("999999999\nturn", encoding="utf-8")  # never alive
    s = listing.summarize_session_dir(rd)
    assert (s.status, s.detail) == ("dead", "died launching")

    never_launched = _write_run(tmp_path, "runs", "husk", [])
    (never_launched / "worker.pid").unlink(missing_ok=True)
    assert listing.summarize_session_dir(never_launched).status == "created"


def test_a_forks_single_execution_is_one_execution(tmp_path: pathlib.Path) -> None:
    """The first execution-start of any kind begins execution 1.

    A fork's log opens with session.resume, and the unconditional increment counted its single
    execution as two.
    """
    rd = _write_run(
        tmp_path,
        "runs",
        "fork-1",
        [
            {"type": "session.resume", "turn": 1},
            {"type": "budget.update", "usd_total": 0.05},
            {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
        ],
    )
    scan = session_log.scan_session_log(rd / "logs.jsonl")
    assert scan.executions == 1
    assert scan.budget.session.usd == 0.05

    # A real second execution still counts (and banks the first execution's spend).
    rd2 = _write_run(
        tmp_path,
        "runs",
        "fork-2",
        [
            {"type": "session.resume", "turn": 1},
            {"type": "budget.update", "usd_total": 0.05},
            {"type": "session.resume", "turn": 5},
            {"type": "budget.update", "usd_total": 0.01},
        ],
    )
    scan2 = session_log.scan_session_log(rd2 / "logs.jsonl")
    assert scan2.executions == 2
    assert scan2.budget.session.usd == pytest.approx(0.06)


def test_a_forks_log_carries_its_mode_so_its_gate_verdict_is_read(tmp_path: pathlib.Path) -> None:
    """The scan reads `mode` off session.resume as off session.start.

    A passed fork listed `verification: null`, ranked below any `true` by `sessions compare`.
    """
    import json

    rd = _write_run(
        tmp_path,
        "runs",
        "fork-3",
        [
            {"type": "session.resume", "mode": "run", "turn": 1},
            {"type": "verify.end", "command": ["pytest"], "exit_code": 0, "duration_s": 1.0},
            {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
        ],
    )
    (rd / "manifest.json").write_text(
        json.dumps({"session_id": "fork-3", "mode": "run", "user_task": "t", "base_sha": ""}),
        encoding="utf-8",
    )
    scan = session_log.scan_session_log(rd / "logs.jsonl")
    assert scan.mode == "run"
    assert scan.verification == "passed"
    assert listing.summary_row(listing.summarize_session_dir(rd))["verification"] == "passed"


def test_summary_cost_sums_across_resume_executions(tmp_path: pathlib.Path) -> None:
    # Each resume execution starts a fresh budget (usd_total resets to 0). The listing
    # total must be the cumulative spend across executions, not just the latest execution's.
    rd = _write_run(
        tmp_path,
        "runs",
        "r1",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "budget.update", "usd_total": 0.01},
            {"type": "budget.update", "usd_total": 0.02},  # execution 1 ends at $0.02
            {"type": "session.stop", "verification": "unverified", "reason": "budget_exhausted"},
            {"type": "session.resume", "turn": 3},
            {"type": "budget.update", "usd_total": 0.003},
            {"type": "budget.update", "usd_total": 0.007},  # execution 2 ends at $0.007
            {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
        ],
    )
    s = listing.summarize_session_dir(rd)
    assert abs(s.cost_usd - 0.027) < 1e-9  # 0.02 (execution 1) + 0.007 (execution 2), not 0.007


def test_summary_plan_points_sum_across_resume_executions(tmp_path: pathlib.Path) -> None:
    """A resumed plan run's cost cell holds every execution's points, as it does dollars.

    The points reset at each resume, so a 1pt run read 0pt after a resume that consumed none.
    """
    rd = _write_run(
        tmp_path,
        "runs",
        "r1",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {
                "type": "budget.update",
                "plan_used_percent": 40.0,
                "plan_observed_points": 1.0,
                "plan_cap": 2.0,
            },
            {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
            {"type": "session.resume", "turn": 3},
            {
                "type": "budget.update",
                "plan_used_percent": 40.0,
                "plan_observed_points": 0.0,
                "plan_cap": 2.0,
            },
            {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
        ],
    )
    s = listing.summarize_session_dir(rd)
    assert s.usage_cell == "1pt"
    assert listing.summary_row(s)["plan_observed_points"] == 1.0


def test_cost_cell_keeps_points_between_a_resume_and_its_first_budget_update(
    tmp_path: pathlib.Path,
) -> None:
    """A resumed plan run reads its points before the new execution's first call.

    The reset at the resume left no plan reading, so the cell went blank.
    """
    rd = _write_run(
        tmp_path,
        "runs",
        "r1",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {
                "type": "budget.update",
                "plan_used_percent": 40.0,
                "plan_observed_points": 1.0,
                "plan_cap": 2.0,
            },
            {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
            {"type": "session.resume", "turn": 3},
        ],
    )
    assert listing.summarize_session_dir(rd).usage_cell == "1pt"


def test_is_run_husk(tmp_path: pathlib.Path) -> None:
    # Neither manifest nor logs: never started, a husk.
    husk = tmp_path / "husk"
    husk.mkdir()
    assert listing.is_session_husk(husk)
    # Either file makes it a real run.
    with_logs = tmp_path / "with-logs"
    with_logs.mkdir()
    (with_logs / "logs.jsonl").write_text("", encoding="utf-8")
    assert not listing.is_session_husk(with_logs)
    with_manifest = tmp_path / "with-manifest"
    with_manifest.mkdir()
    (with_manifest / "manifest.json").write_text("{}", encoding="utf-8")
    assert not listing.is_session_husk(with_manifest)
    # A dir with neither file but a LIVE worker.pid is a launching run in its
    # pre-manifest preflight window, not a husk -- keep it listed (as "starting").
    launching = tmp_path / "launching"
    launching.mkdir()
    (launching / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    assert not listing.is_session_husk(launching)
    # ... but a dead worker.pid with no files is still a husk.
    dead = tmp_path / "dead-husk"
    dead.mkdir()
    (dead / "worker.pid").write_text("999999999\nturn", encoding="utf-8")
    assert listing.is_session_husk(dead)


def test_summary_survives_a_valid_json_non_object_line(tmp_path: pathlib.Path) -> None:
    # A valid-JSON line that isn't an object (a torn or adversarial writer) must
    # not crash the listing fold -- one bad line otherwise took down the whole
    # hub / `sessions list` / TUI home. It's skipped like an unparseable line.
    rd = tmp_path / "sessions" / "runs" / "weird"
    rd.mkdir(parents=True)
    (rd / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "user_task": "do a thing"})
        + "\n"
        + "[1, 2, 3]\n"  # valid JSON, not a dict
        + '"a bare string"\n'
        + json.dumps({"type": "session.stop", "verification": "passed", "reason": "finish_session"})
        + "\n",
        encoding="utf-8",
    )
    s = listing.summarize_session_dir(rd)  # must not raise
    assert s.task_label.task == "do a thing"
    assert s.status == "passed"


def test_summary_survives_a_malformed_usd_total(tmp_path: pathlib.Path) -> None:
    # budget.update is agent6-written, but a torn write or hand-edited log can
    # leave usd_total non-numeric; the scan keeps the last good figure instead
    # of aborting the whole listing (same degradation the typed fold applies).
    # Falsy junk ('', False) counts: an `or 0.0` fallback silently reset it.
    rd = tmp_path / "sessions" / "runs" / "torn-usd"
    rd.mkdir(parents=True)
    (rd / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "user_task": "t"})
        + "\n"
        + json.dumps({"type": "budget.update", "usd_total": 0.25})
        + "\n"
        + json.dumps({"type": "budget.update", "usd_total": "garbage"})
        + "\n"
        + json.dumps({"type": "budget.update", "usd_total": [1, 2]})
        + "\n"
        + json.dumps({"type": "budget.update", "usd_total": ""})
        + "\n"
        + json.dumps({"type": "budget.update", "usd_total": False})
        + "\n"
        + json.dumps({"type": "session.stop", "verification": "passed", "reason": "finish_session"})
        + "\n",
        encoding="utf-8",
    )
    s = listing.summarize_session_dir(rd)  # must not raise
    assert s.status == "passed"
    assert s.cost_usd == 0.25  # the last good figure, not 0 and not a crash


def test_summary_gateless_settle_reads_finished_unverified(tmp_path: pathlib.Path) -> None:
    # A gateless run's quiet finish committed real work but nothing verified
    # it: "finished · unverified", deliberately neither green nor "failed".
    # ("unverified", not "no verify": a command may exist via mid-run adoption
    # and simply never have passed.)
    rd = _write_run(
        tmp_path,
        "runs",
        "g1",
        [
            {"type": "session.start", "mode": "run", "user_task": "build it"},
            {"type": "session.stop", "verification": "unverified", "reason": "settled"},
        ],
    )
    s = listing.summarize_session_dir(rd)
    assert (s.status, s.detail) == ("finished", "unverified")


def test_summary_settle_after_a_red_gate_reads_gate_red(tmp_path: pathlib.Path) -> None:
    """Settling after a failed reverify is a deliberate red-gated end, not an unverified one."""
    rd = _write_run(
        tmp_path,
        "runs",
        "red-settle",
        [
            {"type": "session.start", "mode": "run", "user_task": "fix it"},
            {"type": "verify.end", "command": ["pytest"], "exit_code": 1},
            {"type": "session.stop", "verification": "failed", "reason": "settled"},
        ],
    )
    s = listing.summarize_session_dir(rd)
    assert (s.status, s.detail, s.verification) == ("finished", "gate red", "failed")


def test_summary_second_run_start_reads_running(tmp_path: pathlib.Path) -> None:
    """A second start on a log an earlier ask REPL wrote reads "running", not "answered"."""
    rd = _write_run(
        tmp_path,
        "asks",
        "ask-repl",
        [
            {"type": "session.start", "mode": "ask", "user_task": "q"},
            {"type": "session.stop", "verification": "passed", "reason": "answered"},
            {"type": "session.start", "mode": "ask", "user_task": "q2"},
            {"type": "model.call", "actor": "worker", "model": "m"},
        ],
    )
    assert listing.summarize_session_dir(rd).status == "running"


def test_newest_run_dir_skips_husks_that_no_listing_shows(tmp_path: pathlib.Path) -> None:
    """The recency query hides a husk like every listing does.

    A bare `attach`, `sessions show` or `stop` targeted a phantom and could miss a live run.
    """
    bucket = tmp_path / "sessions" / "runs"
    bucket.mkdir(parents=True)
    real = bucket / "real-run-0001"
    real.mkdir()
    (real / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )
    os.utime(real, (time.time() - 7200, time.time() - 7200))
    os.utime(real / "logs.jsonl", (time.time() - 7200, time.time() - 7200))
    husk = bucket / "zz-husk-0002"  # newer, but nothing ever ran
    husk.mkdir()

    assert listing.newest_session_dir([bucket]) == real


def test_summary_forked_execution_reads_mode_and_task_from_manifest(tmp_path: pathlib.Path) -> None:
    """The manifest fallback gates on a missing mode, not on saw_start.

    A resumed execution's log holds only session.resume, so the row blanked to "? (no logs)".
    """
    rd = _write_run(tmp_path, "runs", "forked-0001", [{"type": "session.resume"}])
    (rd / "manifest.json").write_text(
        json.dumps(
            {"version": 0, "session_id": "forked-0001", "mode": "run", "user_task": "carry on"}
        ),
        encoding="utf-8",
    )
    s = listing.summarize_session_dir(rd)
    assert (s.mode, s.task_label.task) == ("run", "carry on")


def test_scan_counts_a_non_string_prompt_id_as_blocking(tmp_path: pathlib.Path) -> None:
    """The prompt side coerces ids to str like the answer side, so an int id never reads running."""
    log = tmp_path / "logs.jsonl"
    log.write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"})
        + "\n"
        + json.dumps({"type": "approval.prompt", "id": 7})
        + "\n",
        encoding="utf-8",
    )
    assert session_log.scan_session_log(
        log
    ).operator_blocked  # the int id still registers as unanswered

    log.write_text(
        log.read_text(encoding="utf-8") + json.dumps({"type": "approval.answer", "id": 7}) + "\n",
        encoding="utf-8",
    )
    assert not session_log.scan_session_log(log).operator_blocked  # answered by the same int id


def test_a_crashed_run_reads_dead_at_once(tmp_path: pathlib.Path) -> None:
    """A loop that escaped records session.stop reason=crashed, so every surface agrees.

    Without it the dying process cleared worker.pid and every surface showed a dead run as
    "running" for ten minutes; a SIGKILLed run leaves its pid file and reads dead at once.
    """
    session_dir = tmp_path / "sessions" / "runs" / "gone"
    session_dir.mkdir(parents=True)
    (session_dir / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"})
        + "\n"
        + json.dumps({"type": "session.stop", "reason": "crashed", "verification": "unverified"})
        + "\n",
        encoding="utf-8",
    )
    summary = listing.summarize_session_dir(session_dir)
    assert (summary.status, summary.detail) == ("failed", format.StopCode("crashed"))
    assert listing.session_is_live(session_dir) is False


def test_summary_ungated_end_reads_finished_and_absent_key_reads_as_before(
    tmp_path: pathlib.Path,
) -> None:
    """A gateless silent end names the missing finish call; an absent verification stays False.

    A gateless silent finish listed as "passed" for a tree nothing verified.
    """
    ungated = _write_run(
        tmp_path,
        "runs",
        "r-ungated",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "session.stop", "reason": "silent_finish", "verification": "not_applicable"},
        ],
    )
    assert (
        listing.summarize_session_dir(ungated).status,
        listing.summarize_session_dir(ungated).detail,
    ) == (
        "finished",
        "no finish call",
    )
    legacy = _write_run(
        tmp_path,
        "runs",
        "r-legacy",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "session.stop", "reason": "went_quiet"},
        ],
    )
    assert listing.summarize_session_dir(legacy).status == "failed"


def _summary(session_id: str, *, mtime: float, parent: str = "", number: int | None = None):
    return listing.SessionSummary(
        session_id=session_id,
        mode="run",
        task_label=session_status.TaskLabel("t"),
        status="passed",
        detail="",
        cost_usd=0.0,
        usd_partial=False,
        last_activity=mtime,
        parent=parent,
        number=number,
    )


def test_a_child_nests_under_its_parent_and_an_orphan_stays_a_row() -> None:
    """A child nests under the session that dispatched it, and the group sorts by its latest child.

    A child whose parent is not listed has nothing to nest under; a child that dispatched
    its own group carries its children one level deeper, every session once.
    """
    rows = listing.nested_rows(
        [
            _summary("other", mtime=50.0),
            _summary("fan", mtime=10.0),
            _summary("fan-l2", mtime=30.0, parent="fan", number=2),
            _summary("fan-l1", mtime=20.0, parent="fan", number=1),
            _summary("gone-l1", mtime=40.0, parent="gone", number=1),
            _summary("fan-l1-p1-l1", mtime=35.0, parent="fan-l1", number=1),
        ]
    )

    def shape(row: object) -> object:

        assert isinstance(row, listing.ListingRow)
        return (row.summary.session_id, [shape(ln) for ln in row.children])

    assert [shape(r) for r in rows] == [
        ("other", []),
        ("gone-l1", []),
        ("fan", [("fan-l1", [("fan-l1-p1-l1", [])]), ("fan-l2", [])]),
    ]
    assert [r.group_last_activity for r in rows] == [50.0, 40.0, 35.0]
    fan = listing.row_json(rows[2], winners={"fan-l2"})
    assert fan.get("group_last_activity") == 35.0  # the group's latest activity, as the row sorts
    children: Any = fan["children"]
    assert [ln["session_id"] for ln in children] == ["fan-l1", "fan-l2"]
    assert children[1]["winner"] is True and children[1]["number"] == 2
    assert children[1]["parent"] == "fan" and children[1]["children"] == []
    assert children[0]["children"][0]["session_id"] == "fan-l1-p1-l1"
    assert fan["number"] is None and fan["parent"] == ""


def test_a_never_started_run_reads_at_the_parked_level() -> None:
    """A `fork --no-run` dir's word warns like "parked" does."""
    assert format.status_level("created") == format.status_level("parked") == "warn"


def test_scan_carries_the_cached_tokens_the_budget_reports(tmp_path: pathlib.Path) -> None:
    """The scan keeps the cached input side, so a 500k-token run never reads as a few dozen tokens.

    Journals written before the fields existed read as None.
    """
    logs = tmp_path / "logs.jsonl"
    logs.write_text(
        json.dumps({"type": "session.start", "session_id": "s", "mode": "run", "user_task": "t"})
        + "\n"
        + json.dumps(
            {
                "type": "budget.update",
                "input_total": 18,
                "output_total": 2194,
                "cache_read_total": 42486,
                "cache_write_total": 22617,
                "usd_total": 0.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    scan = session_log.scan_session_log(logs)
    run = scan.budget.tracker
    assert (run.input_tokens, run.output_tokens) == (18, 2194)
    assert (run.cache_read_tokens, run.cache_write_tokens) == (42486, 22617)
    logs.write_text(
        json.dumps({"type": "budget.update", "input_total": 1, "output_total": 2}) + "\n",
        encoding="utf-8",
    )
    old = session_log.scan_session_log(logs).budget.tracker
    assert (old.cache_read_tokens, old.cache_write_tokens) == (None, None)
    # The four travel as one group: an aggregate event without the cached side
    # (a draft's summed attempts) shows none, not an earlier event's figures.
    logs.write_text(
        json.dumps(
            {
                "type": "budget.update",
                "input_total": 18,
                "output_total": 2194,
                "cache_read_total": 42486,
                "cache_write_total": 22617,
            }
        )
        + "\n"
        + json.dumps({"type": "budget.update", "input_total": 250, "output_total": 50})
        + "\n",
        encoding="utf-8",
    )
    aggregate = session_log.scan_session_log(logs).budget.tracker
    assert (aggregate.input_tokens, aggregate.output_tokens) == (250, 50)
    assert (aggregate.cache_read_tokens, aggregate.cache_write_tokens) == (None, None)


def test_summary_names_the_questions_nobody_answered(tmp_path: pathlib.Path) -> None:
    """A row names a question that waited unanswered in the transcript, not a bare "passed"."""
    rd = _write_run(
        tmp_path,
        "runs",
        "r9",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "question.prompt", "id": "q1", "questions": [{"question": "Which?"}]},
            {
                "type": "question.answer",
                "id": "q1",
                "answers": [""],
                "source": "headless-default",
                "unseen": True,
            },
            {"type": "question.prompt", "id": "q2", "questions": [{"question": "And?"}]},
            {
                "type": "question.answer",
                "id": "q2",
                "answers": ["b"],
                "source": "frontend",
                "unseen": False,
            },
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )

    (rd / "worker.pid").unlink()
    assert session_log.scan_session_log(rd / "logs.jsonl").unattended_questions == 1
    s = listing.summarize_session_dir(rd)
    assert (s.status, s.detail) == ("passed", "1 question unanswered")


def test_a_resume_starts_the_unanswered_count_again(tmp_path: pathlib.Path) -> None:
    """The unanswered count covers the current execution.

    It ran over the whole log, so a run resumed with a steer still read `1 question
    unanswered` beside the steer's task.
    """
    rd = _write_run(
        tmp_path,
        "runs",
        "r9",
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "question.prompt", "id": "q1", "questions": [{"question": "Which?"}]},
            {
                "type": "question.answer",
                "id": "q1",
                "answers": [""],
                "source": "headless-default",
                "unseen": True,
            },
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
            {"type": "session.resume", "turn": 3},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    (rd / "worker.pid").unlink()
    assert session_log.scan_session_log(rd / "logs.jsonl").unattended_questions == 0
    s = listing.summarize_session_dir(rd)
    assert (s.status, s.detail) == ("passed", "")


def test_summary_keeps_the_unanswered_count_beside_another_reason(tmp_path: pathlib.Path) -> None:
    """The unanswered count joins a detail the end already has, a failure's reason included.

    Added only to a bare label, it vanished under "gate red at base" and every failed end.
    """
    asked: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "question.prompt", "id": "q1", "questions": [{"question": "Which?"}]},
        {
            "type": "question.answer",
            "id": "q1",
            "answers": [""],
            "source": "headless-default",
            "unseen": True,
        },
    ]
    ends = {
        "gate_red_at_base": ("finished", "gate red at base · 1 question unanswered"),
        "max_turns": ("stopped", format.StopCode("max_turns", "1 question unanswered")),
    }
    for reason, expected in ends.items():
        rd = _write_run(
            tmp_path,
            "runs",
            reason,
            [*asked, {"type": "session.stop", "reason": reason, "verification": "unverified"}],
        )
        (rd / "worker.pid").unlink()
        s = listing.summarize_session_dir(rd)
        assert (s.status, s.detail) == expected
        if reason == "max_turns":
            row = listing.summary_row(s)
            assert row["status_detail"] == "max_turns · 1 question unanswered"
            assert row["status_label"] == "stopped · max turns · 1 question unanswered"


def test_a_timed_out_gate_reads_gate_timed_out_beside_gate_red_and_unverified() -> None:
    """A finish names the timeout even though the gate gave no verdict."""
    for reason in ("finish_session", "silent_finish", "settled"):
        assert session_status.status_word(
            finished=True,
            verification="unverified",
            stop_reason=reason,
            gate_red=True,
            gate_timed_out=True,
        ) == ("finished", "gate timed out")
        assert session_status.status_word(
            finished=True, verification="failed", stop_reason=reason, gate_red=True
        ) == ("finished", "gate red")
        assert session_status.status_word(
            finished=True, verification="unverified", stop_reason=reason
        ) == (
            "finished",
            "unverified",
        )


def test_the_three_finishes_over_a_red_gate_share_a_word() -> None:
    """A finish_session over a red gate is "finished" whatever the worker said about the gate."""
    for reason in ("finish_session", "gate_red_at_base", "gate_stale"):
        word, _detail = session_status.status_word(
            finished=True, verification="unverified", gate_red=True, stop_reason=reason
        )
        assert word == "finished", reason


def test_the_scan_reads_the_gates_word_and_tolerates_its_absence(tmp_path: pathlib.Path) -> None:
    """The scan preserves the final word and clears it when another execution starts."""
    log = tmp_path / "logs.jsonl"
    start = {"type": "session.start", "mode": "run", "user_task": "t"}
    end = {"type": "session.stop", "reason": "steer_abort"}
    log.write_text(json.dumps(start) + "\n" + json.dumps(end) + "\n", encoding="utf-8")
    assert session_log.scan_session_log(log).verification is None
    worded = {**end, "verification": "unverified"}
    log.write_text(json.dumps(start) + "\n" + json.dumps(worded) + "\n", encoding="utf-8")
    assert session_log.scan_session_log(log).verification == "unverified"
    # A later execution has not ended, so it has no word yet.
    resumed = [start, worded, {"type": "session.resume", "mode": "run"}]
    log.write_text("".join(json.dumps(e) + "\n" for e in resumed), encoding="utf-8")
    assert session_log.scan_session_log(log).verification is None


def test_the_scan_names_the_fork_an_undo_continues_as(tmp_path: pathlib.Path) -> None:
    """`session.undone` names the child; a verb refusing an undone run points there."""
    log = tmp_path / "logs.jsonl"
    events = [
        {"type": "session.start", "session_id": "src-AAAA11", "mode": "run", "user_task": "t"},
        {"type": "session.undone", "new_session_id": "child-BBBB22", "undone_text": "again"},
        {"type": "session.stop", "reason": "undone", "last_turn": 3, "verification": "unverified"},
    ]
    log.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    scan = session_log.scan_session_log(log)
    assert (scan.stop_reason, scan.undone_to) == ("undone", "child-BBBB22")
    assert listing.undone_refusal("src-AAAA11", scan) == (
        "session 'src-AAAA11' was taken back by /undo; its continuation is child-BBBB22:\n"
        '    agent6 resume child-BBBB22 --steer "<the message, edited>"'
    )


def test_branch_facts_name_a_forks_worktree(tmp_path: pathlib.Path) -> None:
    """The run view learns the worktree a delete removes with the record."""
    from agent6.sessions import manifest as sessions_manifest
    from agent6.viewmodel import wire

    m = sessions_manifest.SessionManifest(
        session_id="fork-AAAA11", mode="run", worktree=tmp_path / "wt", base_branch="main"
    )
    assert wire.branch_facts(m, None)["worktree"] == str(tmp_path / "wt")
    bare = sessions_manifest.SessionManifest(session_id="run-AAAA11", mode="run")
    assert "worktree" not in wire.branch_facts(bare, None)


@pytest.mark.parametrize(
    ("stop_reason", "detail"),
    [
        ("verify_settled", "settled · not committed"),
        ("silent_finish", "no finish call · not committed"),
        ("metric_plateau", "metric plateau · not committed"),
    ],
)
def test_a_stranded_harness_end_says_not_committed(stop_reason: str, detail: str) -> None:
    """These ends exit 5 when no commit holds the edits; the label said nothing of it."""
    assert session_status.status_word(
        finished=True, verification="passed", stop_reason=stop_reason, stranded=True
    ) == (
        "finished",
        detail,
    )
    assert session_status.status_word(
        finished=True, verification="passed", stop_reason=stop_reason
    ) == (
        "finished",
        detail.removesuffix(" · not committed"),
    )


@pytest.mark.parametrize(
    "task",
    ["original task", "first line\nsecond line", "x" * 240],
    ids=["short", "multiline", "long"],
)
def test_unsteered_resume_keeps_one_task_line(tmp_path: pathlib.Path, task: str) -> None:
    """The journal clip and embedded newlines do not invent a continuation."""
    from agent6 import task_text

    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "mode": "run",
                "user_task": task,
            }
        )
    )
    journal = [
        {"type": "session.start", "mode": "run", "user_task": task[: task_text.TASK_DISPLAY_CHARS]},
        {"type": "session.stop"},
        {"type": "session.resume"},
    ]
    (tmp_path / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in journal))
    summary = listing.summarize_session_dir(tmp_path)
    assert (
        summary.task_label.task
        == task_text.operator_task_text(task)[: task_text.TASK_DISPLAY_CHARS]
    )
    assert summary.task_label.continued_task == ""
    assert (
        summary.task_label.line(300)
        == task_text.operator_task_text(task)[: task_text.TASK_DISPLAY_CHARS].splitlines()[0]
    )


def test_a_short_task_prefix_is_not_the_journal_clip() -> None:
    """A resumed execution names its steer even when it extends the original words."""
    label = session_status.TaskLabel("fix bug").resume("fix bug", "fix bug again")
    assert label == session_status.TaskLabel("fix bug", "fix bug again")


@pytest.mark.parametrize(
    "manifest_task", ["", "original task", "<prior-run>context</prior-run>\nlatest work"]
)
def test_empty_start_does_not_claim_the_task(tmp_path: pathlib.Path, manifest_task: str) -> None:
    """Both folds retain the first non-empty task and the latest later start."""
    from agent6.viewmodel.session import state

    journal = [
        {"type": "session.start", "user_task": "", "mode": "run"},
        {"type": "session.start", "user_task": "original task", "mode": "run"},
        {"type": "session.resume", "steer": "latest work", "mode": "run"},
    ]
    (tmp_path / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in journal))
    (tmp_path / "manifest.json").write_text(json.dumps({"user_task": manifest_task}))
    summary = listing.summarize_session_dir(tmp_path)
    assert summary.task_label == session_status.TaskLabel("original task", "latest work")
    folded = state.fold_session(journal)
    assert folded.task_label.task == "original task"
    assert folded.task_label.continued_task == "latest work"
    payload = state_view.session_state_as_dict(folded, tmp_path)
    assert payload["task"] == "original task"
    assert payload["continued_task"] == "latest work"
    assert "original_task" not in payload


def test_manifest_and_journal_use_the_same_task_derivation() -> None:
    """Context blocks, whitespace and the writer's clip do not create a continuation."""
    from agent6 import task_text

    raw = "<prior-run>context</prior-run>\n  " + "x" * 240 + "\n---\n"
    label = session_status.TaskLabel(
        task_text.operator_task_text(raw)[: task_text.TASK_DISPLAY_CHARS]
    ).fallback(raw)
    assert label == session_status.TaskLabel("x" * task_text.TASK_DISPLAY_CHARS)


def test_ask_repl_questions_are_not_continuations(tmp_path: pathlib.Path) -> None:
    """Two starts an earlier ask REPL wrote retain one task line, whatever the manifest's task."""
    from agent6.viewmodel.session import state

    journal = [
        {"type": "session.start", "mode": "ask", "user_task": "first question"},
        {"type": "session.stop", "verification": "passed"},
        {"type": "session.start", "mode": "ask", "user_task": "second question"},
        {"type": "session.stop", "verification": "passed"},
    ]
    (tmp_path / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in journal))
    (tmp_path / "manifest.json").write_text(
        json.dumps({"mode": "ask", "user_task": "second question"})
    )
    summary = listing.summarize_session_dir(tmp_path)
    assert summary.task_label.line() == "first question"
    payload = state_view.session_state_as_dict(state.fold_session(journal), tmp_path)
    assert payload["task_line"] == "first question"
    assert payload["continued_task"] == ""


@pytest.mark.parametrize("started", [False, True])
def test_old_journals_keep_their_clip_and_missing_journals_use_the_manifest(
    tmp_path: pathlib.Path, *, started: bool
) -> None:
    """A manifest fallback stays whole; a clipped old journal is never reconstructed."""
    from agent6 import task_text
    from agent6.viewmodel.session import state

    task = "<prior-run>context</prior-run>\n" + "x" * 240
    clipped = task_text.operator_task_text(task)[: task_text.TASK_DISPLAY_CHARS]
    (tmp_path / "manifest.json").write_text(json.dumps({"mode": "run", "user_task": task}))
    journal = [{"type": "session.start", "user_task": clipped}] if started else []
    (tmp_path / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in journal))
    summary = listing.summarize_session_dir(tmp_path)
    row = listing.summary_row(summary)
    assert row["task"] == "x" * (200 if started else 240)
    assert "task_clipped" not in row
    payload = state_view.session_state_as_dict(state.fold_session(journal), tmp_path)
    assert payload["task"] == row["task"]


def test_unsteered_resume_clears_previous_continuation(tmp_path: pathlib.Path) -> None:
    """Both folds clear the prior steer when the latest resume carries none."""
    from agent6.viewmodel.session import state

    journal = [
        {"type": "session.start", "user_task": "original"},
        {"type": "session.stop", "verification": "passed"},
        {"type": "session.resume", "user_task": "original", "steer": "follow up"},
        {"type": "session.stop", "verification": "passed"},
        {"type": "session.resume", "user_task": "follow up", "steer": ""},
    ]
    (tmp_path / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in journal))
    assert listing.summarize_session_dir(tmp_path).task_label.line() == "original"
    assert state.fold_session(journal).task_label.line() == "original"


def test_older_journal_keeps_raw_task_blocks(tmp_path: pathlib.Path) -> None:
    """Older journals show block text rather than substituting a manifest or transcript task."""
    from agent6.viewmodel.session import state

    raw = '<file path="a.py">\nx'
    journal = [{"type": "session.start", "mode": "ask", "user_task": raw}]
    (tmp_path / "logs.jsonl").write_text(json.dumps(journal[0]) + "\n")
    (tmp_path / "manifest.json").write_text(json.dumps({"user_task": "question"}))
    label = listing.summarize_session_dir(tmp_path).task_label
    assert label.task == raw
    assert label.line() == '<file path="a.py">'
    assert state.fold_session(journal).task_label == label


def test_a_plan_reading_carries_its_own_time(tmp_path: pathlib.Path) -> None:
    """A group picked its newest child reading by journal mtime, which any later event moves."""
    window = {"name": "primary", "used_percent": 40.0, "window_minutes": 10080, "resets_at": 1.0}
    events = [
        {"ts": "2026-10-20T10:00:00+00:00", "type": "budget.update", "plan_windows": [window]},
        {
            "ts": "2026-10-20T11:00:00+00:00",
            "type": "budget.update",
            "plan_windows": [dict(window, used_percent=41.0)],
        },
        {"ts": "2026-10-20T12:00:00+00:00", "type": "tool.call", "name": "read_file"},
    ]
    log = tmp_path / "logs.jsonl"
    log.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    scan = session_log.scan_session_log(log)
    account = scan.budget.account
    assert account is not None and account.windows[0].used_percent == 41.0
    taken = datetime.datetime(2026, 10, 20, 11, tzinfo=datetime.UTC)
    assert account.observed_at == taken.timestamp()


def test_a_journal_written_before_the_turn_rename_keeps_its_end_turn(
    tmp_path: pathlib.Path,
) -> None:
    """A stop stamped `iterations`, and events stamped `iteration`, still give the turn."""
    from agent6.viewmodel.session import log as session_log

    journal = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "tool.call", "name": "read_file", "iteration": 4},
        {
            "type": "session.stop",
            "reason": "finish_session",
            "verification": "passed",
            "iterations": 7,
        },
    ]
    (tmp_path / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in journal))
    assert session_log.scan_session_log(tmp_path / "logs.jsonl").turn == 7


@pytest.mark.parametrize(("mode", "offered"), [("reviewer", False), ("ask", True)])
def test_a_review_reviewers_record_offers_no_action(
    tmp_path: pathlib.Path, mode: str, offered: bool
) -> None:
    """The findings card links a reviewer's page, where Fork and the composer could only refuse."""
    (tmp_path / "manifest.json").write_text(json.dumps({"mode": mode}), encoding="utf-8")

    from agent6.viewmodel import wire

    actions = wire.manifest_header(tmp_path, repo=None)["session_actions"]

    assert actions == dict.fromkeys(
        ("clear", "compact", "fork", "merge", "resume", "review"), offered
    )


def ended_record(session_dir: pathlib.Path, *, child_of: str = "") -> None:
    """Write an ended run's record as agent6 does; with `child_of`, a child's imported record."""
    from agent6.app import stamps

    session_dir.mkdir(parents=True, exist_ok=True)
    lineage = sessions_manifest.ParallelLineage(group=f"{child_of}-p1", number=1, parent=child_of)
    stamps.write_manifest(
        session_dir / sessions_manifest.MANIFEST_NAME,
        sessions_manifest.SessionManifest(
            session_id=session_dir.name,
            mode="run",
            user_task="t",
            parallel=lineage if child_of else None,
        ),
    )
    rows = [
        {"type": "session.start", "session_id": session_dir.name, "mode": "run", "user_task": "t"},
        {"type": "budget.update", "usd_total": 0.0},
        {"type": "session.stop", "reason": "provider_error", "verification": "unverified"},
    ]
    (session_dir / "logs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (session_dir / "loop_state.json").write_text("{}")  # a turn ran: a resume has its snapshot


def unreadable_record(session_dir: pathlib.Path, damage: str) -> None:
    """Write an ended run's record as agent6 does, then make its manifest unreadable.

    `newer` claims the next format version, as a newer agent6 writes it; `torn` cuts the file
    in half, as a crash in the middle of a write leaves it; `wrong` gives a key another type.
    """
    ended_record(session_dir)
    path = session_dir / sessions_manifest.MANIFEST_NAME
    text = path.read_text(encoding="utf-8")
    if damage == "newer":
        record = json.loads(text)
        record["version"] = sessions_manifest.MANIFEST_VERSION + 1
        record["agent6_version"] = "99.0.0"
        text = json.dumps(record, indent=2) + "\n"
    elif damage == "wrong":
        text = json.dumps(json.loads(text) | {"base_sha": 5})
    else:
        text = text[: len(text) // 2]
    path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize("damage", ["newer", "torn", "wrong"])
def test_a_record_whose_manifest_cannot_be_read_refuses_resume_and_says_why(
    tmp_path: pathlib.Path, damage: str
) -> None:
    """Its header was empty, so every surface offered a resume that `agent6 resume` refuses."""
    from agent6.viewmodel import wire

    session = tmp_path / "sessions" / "runs" / "stuck-run"
    unreadable_record(session, damage)
    reason = listing.resume_blocker(session)
    if damage == "newer":
        newer = sessions_manifest.MANIFEST_VERSION + 1
        assert reason == (
            f"unreadable manifest: newer record: upgrade agent6 (manifest version {newer} from"
            f" agent6 99.0.0; this agent6 reads version {sessions_manifest.MANIFEST_VERSION})"
        )
    if damage == "wrong":
        assert reason == "unreadable manifest: base_sha: Input should be a valid string"
    assert reason.startswith("unreadable manifest: ")
    assert wire.manifest_header(session, repo=None) == {"unreadable": reason}
    assert wire.session_snapshot(session)["unreadable"] == reason


def test_the_session_header_carries_the_resume_blocker_of_an_ended_child(
    tmp_path: pathlib.Path,
) -> None:
    """Its header named no blocker, so the web and the TUI offered a resume that always refuses."""
    from agent6.viewmodel import wire

    child = tmp_path / "sessions" / "runs" / "child-AAA111"
    ended_record(child, child_of="parent-BBB222")
    reason = listing.resume_blocker(child)
    assert '`agent6 fork child-AAA111 --steer "..."`' in reason
    assert wire.manifest_header(child, repo=None)["manifest_resume_blocker"] == reason
    assert wire.session_snapshot(child)["manifest_resume_blocker"] == reason
    plain = tmp_path / "sessions" / "runs" / "plain-CCC333"
    ended_record(plain)
    assert "manifest_resume_blocker" not in wire.session_snapshot(plain)


@pytest.mark.parametrize("merged", [False, True])
def test_a_merged_sessions_pruned_worktree_is_not_a_resume_problem(
    tmp_path: pathlib.Path, merged: bool
) -> None:
    """`sessions list` said "worktree not found; resume needs it" beside a merged session."""
    gone = tmp_path / "worktrees" / "wt-run"
    record: dict[str, object] = {"mode": "run", "session_id": "wt-run", "worktree": str(gone)}
    if merged:
        record["merged"] = {"into": "main", "sha": "a" * 40, "tip": "b" * 40}
    session = tmp_path / "sessions" / "runs" / "wt-run"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text(json.dumps(record), encoding="utf-8")
    (session / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"})
        + "\n"
        + json.dumps({"type": "session.stop", "reason": "finish_session"})
        + "\n",
        encoding="utf-8",
    )

    cell = listing.summarize_session_dir(session).id_cell(winner=False)

    assert cell == ("wt-run" if merged else f"wt-run (worktree {gone} not found; resume needs it)")


@pytest.mark.parametrize(
    ("mode", "detail", "narrow", "cells"),
    [
        (
            "run",
            "no reply",
            False,
            (
                "failed · no reply · unmerged · open findings: 1 block",
                "failed · no reply · unmerged",
                "failed · unmerged",
                "failed",
            ),
        ),
        ("run", "no reply", True, ("failed · unmerged", "failed")),
        (
            "run",
            "unreadable manifest: a: b",
            False,
            (
                "failed · unreadable manifest: a: b · unmerged · open findings: 1 block",
                "failed · unreadable manifest: a: b · unmerged",
                "failed · unreadable manifest · unmerged",
                "failed · unmerged",
                "failed",
            ),
        ),
        (
            "plan",
            "a · b",
            False,
            (
                "plan · failed · a · b · unmerged · open findings: 1 block",
                "plan · failed · a · b · unmerged",
                "plan · failed · a · unmerged",
                "plan · failed · unmerged",
                "plan · failed",
                "failed",
            ),
        ),
    ],
    ids=["run", "narrow", "colon", "plan"],
)
def test_a_status_cell_shortens_by_a_whole_part(
    mode: str, detail: str, narrow: bool, cells: tuple[str, ...]
) -> None:
    """A column cut a status inside a word: the findings, the reason, the mark and the mode go."""
    summary = dataclasses.replace(
        _summary("r1", mtime=0.0),
        mode=mode,
        status="failed",
        detail=detail,
        merge=merges.MergeState(unmerged=True),
        open_findings=review.SeverityCounts(block=1),
    )
    assert summary.status_cells(narrow=narrow) == cells
