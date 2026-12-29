# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The end-of-run console headline folds the same session.stop `agent6 sessions` reads.

A finish_session over a red or stale verify is verification=false, so both read "finished".
"""

from __future__ import annotations

import json
import pathlib

import pytest

from agent6 import budget, budget_usage, errors, kinds
from agent6.app import finalize as _finalize
from agent6.app import reporter
from agent6.harness import advice, loop_snapshot
from agent6.sessions import layout as sessions_layout
from agent6.vcs.git import ref_read, status_read, worktree_ops


def _layout(
    tmp_path: pathlib.Path, session_id: str, events: list[dict[str, object]]
) -> sessions_layout.SessionLayout:
    rd = tmp_path / "sessions" / "runs" / session_id
    rd.mkdir(parents=True)
    (rd / "loop_state.json").write_text("{}", encoding="utf-8")
    (rd / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return sessions_layout.SessionLayout(state_dir=tmp_path, session_id=session_id)


def test_the_settled_reading_reaches_the_journal_and_the_end_block(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The end block printed the settled movement; `sessions show` kept the earlier figure."""
    from agent6.sessions import event_log
    from agent6.viewmodel.session import log as session_log

    layout = _layout(
        tmp_path,
        "r2",
        [
            {"type": "session.start", "session_id": "r2", "user_task": "t"},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    tracker = budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)
    tracker.register_plan_reader(
        "m",
        lambda: budget_usage.PlanUsage.single(
            used_percent=30.0, window_minutes=10080, resets_at=2e9
        ),
    )
    tracker.record_plan_preflight(
        "m", budget_usage.PlanUsage.single(used_percent=20.0, window_minutes=10080, resets_at=2e9)
    )
    _finalize.settle_budget(tracker, event_log.EventSink(layout.logs_path))
    _finalize.print_session_end(
        loop_snapshot.SessionResult(
            completed=True, reason="finish_session", summary="done", turns=1, tool_calls=0
        ),
        layout=layout,
        cwd=tmp_path,
        budget=tracker,
        console_stream=False,
        reporter=reporter.STDIO_REPORTER,
    )
    assert "window moved ~10 points" in capsys.readouterr().out
    scan = session_log.scan_session_log(layout.logs_path)
    assert scan.budget.session.plan_observed_points == 10.0


def test_finish_session_over_red_verify_is_not_headlined_passed(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = _layout(
        tmp_path,
        "r1",
        [
            {"type": "session.start", "session_id": "r1", "user_task": "t"},
            {"type": "session.stop", "reason": "finish_session", "verification": "unverified"},
        ],
    )
    result = loop_snapshot.SessionResult(
        completed=True,
        reason="finish_session",
        summary="all tests pass",
        turns=3,
        tool_calls=5,
    )
    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.STDIO_REPORTER,
    )
    out = capsys.readouterr().out
    assert "finished" in out
    assert "passed" not in out.split("\n")[1]  # the headline line, not the agent's summary


def test_all_green_finish_is_headlined_passed(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = _layout(
        tmp_path,
        "r2",
        [
            {"type": "session.start", "session_id": "r2", "user_task": "t"},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    result = loop_snapshot.SessionResult(
        completed=True, reason="finish_session", summary="done", turns=2, tool_calls=3
    )
    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.STDIO_REPORTER,
    )
    out = capsys.readouterr().out
    assert "passed" in out


@pytest.mark.parametrize("console_stream", [False, True])
def test_a_budget_stop_prints_its_detail_once(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], console_stream: bool
) -> None:
    """A budget stop repeated the tracker reason after the end summary."""
    layout = _layout(
        tmp_path,
        "r-budget",
        [
            {"type": "session.start", "session_id": "r-budget", "user_task": "t"},
            {"type": "session.stop", "reason": "budget_exhausted", "verification": "unverified"},
        ],
    )
    tracker = budget.BudgetTracker(max_usd=-1, max_tokens_fallback=5, max_plan_points=-1)
    tracker.record(
        route=kinds.ModelRoute("unpriced", "unpriced"),
        input_tokens=5,
        output_tokens=0,
        cache_read_tokens=0,
        cache_write_tokens=0,
    )
    result = loop_snapshot.SessionResult(
        completed=False,
        reason="budget_exhausted",
        summary=f"{tracker.snapshot().exhausted_reason} (at turn 2)",
        turns=2,
        tool_calls=1,
    )
    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=tmp_path,
        budget=tracker,
        console_stream=console_stream,
        reporter=reporter.STDIO_REPORTER,
    )
    out = capsys.readouterr().out
    assert out.count("5 unmetered tokens >= 5") == 1
    assert _finalize.session_exit_code(result, harness_gate=True) == 3


@pytest.mark.parametrize(
    ("reason", "headline"),
    [
        ("silent_finish", "finished · no finish call"),
        ("metric_plateau", "finished · metric plateau"),
    ],
)
@pytest.mark.parametrize("verification", ["passed", None])
def test_silent_and_plateau_ends_are_not_headlined_passed(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    reason: loop_snapshot.SessionEndReason,
    headline: str,
    verification: str | None,
) -> None:
    """A silent or plateau end names its cause over a green or absent gate, never passed."""
    layout = _layout(
        tmp_path,
        "r-harness",
        [
            {"type": "session.start", "session_id": "r-harness", "user_task": "t"},
            {"type": "session.stop", "reason": reason, "verification": verification},
        ],
    )
    result = loop_snapshot.SessionResult(
        completed=True, reason=reason, summary="done", turns=2, tool_calls=3
    )
    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.STDIO_REPORTER,
    )
    assert capsys.readouterr().out.split("\n")[1] == headline


@pytest.mark.parametrize(
    ("reason", "headline", "code"),
    [
        ("finish_session", "finished · gate timed out", 4),
        ("budget_exhausted", "stopped · budget exhausted", 3),
        ("loop_guard_killed", "failed · loop guard killed", 1),
        ("max_turns", "stopped · max turns", 1),
        ("provider_error", "failed · provider error", 1),
        ("steer_abort", "stopped", 130),
        ("steer_exit", "stopped", 130),
        ("tool_error_stuck", "failed · tool error stuck", 1),
        ("verify_command_unexecutable", "failed · verify command unexecutable", 1),
        ("went_quiet", "failed · went quiet", 1),
    ],
)
def test_a_timed_out_gate_names_the_timeout_key_not_the_base_commit_check(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    reason: loop_snapshot.SessionEndReason,
    headline: str,
    code: int,
) -> None:
    """A timeout explains the missing verdict even when another event ended the run."""
    layout = _layout(
        tmp_path,
        "r-slow",
        [
            {"type": "session.start", "session_id": "r-slow", "user_task": "t"},
            {
                "type": "verify.end",
                "command": ["pytest"],
                "exit_code": 124,
                "outcome": "timed_out",
                "timeout_s": 300.0,
            },
            {"type": "session.stop", "reason": reason, "verification": "unverified"},
        ],
    )
    manifest = {
        "version": 0,
        "session_id": "r-slow",
        "mode": "run",
        "user_task": "t",
        "base_sha": "a" * 40,
        "harness": {"gate": {"command": ["pytest"], "source": "configured"}},
    }
    (layout.session_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = loop_snapshot.SessionResult(
        completed=reason == "finish_session",
        reason=reason,
        summary="",
        turns=1,
        tool_calls=1,
        verification="unverified",
    )
    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.STDIO_REPORTER,
    )
    out = capsys.readouterr().out
    assert out.split("\n")[1] == headline
    assert (
        "the verify gate ran out its 300s limit (harness.verify.timeout_s),"
        " so it gave no verdict on the final tree."
    ) in out
    assert "agent6 config set --repo harness.verify.timeout_s <seconds>" in out
    assert "check out the base commit" not in out
    assert "no verify ran" not in out
    if not result.completed:
        assert "resume with:  agent6 resume r-slow" in out
    assert _finalize.session_exit_code(result, harness_gate=True) == code


def _end_output(
    tmp_path: pathlib.Path,
    session_id: str,
    result: loop_snapshot.SessionResult,
    capsys: pytest.CaptureFixture[str],
    manifest: dict[str, object] | None = None,
    cwd: pathlib.Path | None = None,
) -> str:
    layout = _layout(
        tmp_path,
        session_id,
        [
            {"type": "session.start", "session_id": session_id, "user_task": "t"},
            {"type": "session.stop", "reason": result.reason, "verification": "unverified"},
        ],
    )
    if manifest is not None:
        (layout.session_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=cwd or tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.STDIO_REPORTER,
    )
    return capsys.readouterr().out


def test_the_red_gate_errand_is_only_printed_over_a_real_red(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The red gate note needs a verify that ran and failed.

    An unverified finish says what is missing instead.
    """
    manifest: dict[str, object] = {
        "version": 0,
        "session_id": "r-red",
        "mode": "run",
        "user_task": "t",
        "base_sha": "a" * 40,
        "harness": {"gate": {"command": ["pytest", "-q"], "source": "configured"}},
    }
    result = loop_snapshot.SessionResult(
        completed=True,
        reason="finish_session",
        summary="",
        turns=1,
        tool_calls=1,
        verification="failed",
    )
    out = _end_output(tmp_path, "r-red", result, capsys, manifest)
    assert "the gate is red" in out

    unverified = loop_snapshot.SessionResult(
        completed=True,
        reason="finish_session",
        summary="",
        turns=1,
        tool_calls=1,
        verification="unverified",
    )
    # The errand needs a tree of the run's own: a chain commit under harness git control.
    import subprocess

    repo = _seeded_repo(tmp_path)
    chain = ref_read.chain_ref_for("r-unv")
    subprocess.run(["git", "update-ref", chain, "HEAD"], cwd=repo, check=True)
    out = _end_output(
        tmp_path, "r-unv", unverified, capsys, {**manifest, "session_id": "r-unv"}, cwd=repo
    )
    assert "the gate is red" not in out
    assert "no verify ran this execution" in out


def test_the_stale_gate_proposal_survives_an_unverified_verdict(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], jail_bin: pathlib.Path
) -> None:
    """A gate declared stale with no verify observation still prints the proposal."""
    result = loop_snapshot.SessionResult(
        completed=True,
        reason="gate_stale",
        summary="",
        turns=1,
        tool_calls=1,
        stale_gate="pytest -q tests/",
        verification="unverified",
    )
    out = _end_output(tmp_path, "r-stale", result, capsys)
    assert "it says: pytest -q tests/" in out


def test_end_banner_does_not_claim_merged_from_a_prior_executions_stamp(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The end block claims a merge only while the branch still points at the stamped tip.

    A resumed run keeps committing under the first execution's merged stamp; the comparison is the
    one `sessions prune` trusts.
    """
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    (repo / "a.txt").write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "seed"], cwd=repo, check=True)
    subprocess.run(["git", "switch", "-qc", "agent6/r-leg2"], cwd=repo, check=True)
    merged_tip = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    (repo / "a.txt").write_text("execution 2 work\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-qam", "execution 2"], cwd=repo, check=True)
    monkeypatch.chdir(repo)

    layout = _layout(
        tmp_path,
        "r-leg2",
        [
            {"type": "session.start", "session_id": "r-leg2", "user_task": "t"},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    layout.manifest_path.write_text(
        json.dumps(
            {
                "run_branch": "agent6/r-leg2",
                "base_branch": "main",
                "merged": {
                    "into": "main",
                    "sha": "abc123def456",
                    "ts": "2026-01-01T00:00:00Z",
                    "tip": merged_tip,
                },
            }
        ),
        encoding="utf-8",
    )
    result = loop_snapshot.SessionResult(
        completed=True, reason="finish_session", summary="done", turns=1, tool_calls=1
    )
    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=repo,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.STDIO_REPORTER,
    )
    out = capsys.readouterr().out
    assert "changes merged into" not in out
    assert "merge with:" in out


def test_end_banner_does_not_offer_merge_for_an_auto_merged_branch(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """After auto_merge the footer says it merged, never `sessions merge` on a gone branch."""
    layout = _layout(
        tmp_path,
        "r-merged",
        [
            {"type": "session.start", "session_id": "r-merged", "user_task": "t"},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    layout.manifest_path.write_text(
        json.dumps(
            {
                "run_branch": "agent6/r-merged",
                "base_branch": "main",
                "merged": {"into": "main", "sha": "abc123def456", "ts": "2026-01-01T00:00:00Z"},
            }
        ),
        encoding="utf-8",
    )
    result = loop_snapshot.SessionResult(
        completed=True, reason="finish_session", summary="done", turns=1, tool_calls=1
    )
    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.STDIO_REPORTER,
    )
    out = capsys.readouterr().out
    assert "changes merged into main" in out
    assert "runs merge" not in out


def test_end_banner_does_not_advertise_a_run_branch_that_never_got_a_commit(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run branch that never received a commit is reported as such, not as holding changes."""
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "seed"], cwd=repo, check=True)
    # The agent's edit is left in the tree; no agent6/miss branch was ever cut.
    (repo / "work.txt").write_text("stranded agent work\n", encoding="utf-8")
    monkeypatch.chdir(repo)

    layout = _layout(
        tmp_path,
        "miss",
        [
            {"type": "session.start", "session_id": "miss", "user_task": "t"},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    layout.manifest_path.write_text(
        json.dumps({"mode": "run", "run_branch": "agent6/miss", "base_branch": "main"}),
        encoding="utf-8",
    )
    result = loop_snapshot.SessionResult(
        completed=True, reason="finish_session", summary="done", turns=1, tool_calls=1
    )
    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=repo,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.STDIO_REPORTER,
    )
    out = capsys.readouterr().out
    assert "changes are on agent6/miss" not in out
    assert "sessions merge" not in out  # never advertise merge for a missing branch
    assert "no commit on agent6/miss" in out  # the truthful warning
    assert "uncommitted in the working tree" in out


def _seeded_repo(tmp_path: pathlib.Path) -> pathlib.Path:
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "seed"], cwd=repo, check=True)
    return repo


def _end_footer(
    tmp_path: pathlib.Path,
    repo: pathlib.Path,
    session_id: str,
    manifest: dict[str, object],
    capsys: pytest.CaptureFixture[str],
    verification: kinds.Verification = "not_applicable",
) -> str:
    layout = _layout(
        tmp_path,
        session_id,
        [
            {"type": "session.start", "session_id": session_id, "user_task": "t"},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    layout.manifest_path.write_text(json.dumps({"mode": "run", **manifest}), encoding="utf-8")
    result = loop_snapshot.SessionResult(
        completed=True,
        reason="finish_session",
        summary="done",
        turns=1,
        tool_calls=1,
        verification=verification,
    )
    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=repo,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.STDIO_REPORTER,
    )
    return capsys.readouterr().out


def test_end_banner_of_a_branchless_run_names_its_chain_ref(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `branch_per_run = false` run gets the where-are-my-changes footer, naming its chain ref.

    A branchless run that made no commit gets the same WARNING a branchful one does.
    """
    import subprocess

    repo = _seeded_repo(tmp_path)
    monkeypatch.chdir(repo)
    (repo / "work.txt").write_text("agent work\n", encoding="utf-8")
    chain = ref_read.chain_ref_for("nobranch")
    subprocess.run(["git", "update-ref", chain, "HEAD"], cwd=repo, check=True)
    manifest: dict[str, object] = {
        "session_id": "nobranch",
        "run_branch": None,
        "base_branch": "main",
    }
    out = _end_footer(tmp_path, repo, "nobranch", manifest, capsys)
    assert f"changes are on {chain}" in out
    assert "agent6 sessions merge nobranch" in out and "agent6 sessions diff nobranch" in out
    assert "WARNING" not in out
    # No chain either: the run made no commit, and the footer says so.
    subprocess.run(["git", "update-ref", "-d", chain], cwd=repo, check=True)
    out = _end_footer(tmp_path, repo, "nobranch2", {**manifest, "session_id": "nobranch2"}, capsys)
    assert "WARNING: the run finished with no commit" in out
    assert "uncommitted in the working tree" in out


def test_end_banner_of_a_merged_branchless_run_says_merged(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A merged branchless run prints the merged footer."""
    import subprocess

    repo = _seeded_repo(tmp_path)
    monkeypatch.chdir(repo)
    chain = ref_read.chain_ref_for("nbmerged")
    subprocess.run(["git", "update-ref", chain, "HEAD"], cwd=repo, check=True)
    tip = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout
    manifest: dict[str, object] = {
        "session_id": "nbmerged",
        "run_branch": None,
        "base_branch": "main",
        "merged": {"into": "main", "tip": tip.strip(), "sha": tip.strip()},
    }
    out = _end_footer(tmp_path, repo, "nbmerged", manifest, capsys)
    assert "changes merged into main" in out
    assert "sessions merge" not in out


def test_end_banner_of_a_run_that_never_commits_by_design_is_no_warning(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`commit_per_turn = false` leaves every edit in the tree by design, not as a failed commit."""
    repo = _seeded_repo(tmp_path)
    monkeypatch.chdir(repo)
    (repo / "work.txt").write_text("agent work\n", encoding="utf-8")
    manifest: dict[str, object] = {
        "session_id": "nocommit",
        "run_branch": "agent6/nocommit",
        "base_branch": "main",
        "policy": {"commit_per_turn": False},
    }
    out = _end_footer(tmp_path, repo, "nocommit", manifest, capsys)
    assert "WARNING" not in out and "commit failed" not in out
    assert "commit_per_turn" in out and "working tree" in out


def test_end_banner_warns_when_checkout_is_parked_on_the_run_branch(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The checkout is still on the run branch, so the footer names it and how to leave it."""
    import subprocess

    repo = _seeded_repo(tmp_path)
    subprocess.run(["git", "switch", "-q", "-c", "agent6/r3"], cwd=repo, check=True)
    monkeypatch.chdir(repo)
    manifest: dict[str, object] = {
        "session_id": "r3",
        "run_branch": "agent6/r3",
        "base_branch": "main",
    }
    out = _end_footer(tmp_path, repo, "r3", manifest, capsys)
    assert "changes are on agent6/r3" in out
    assert "you are on agent6/r3" in out
    assert "git switch main" in out


def test_end_banner_of_a_run_cut_from_a_detached_head_names_the_into_form(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run started on a detached HEAD has no base branch, so the merge line asks for one.

    The bare `agent6 sessions merge ID` it printed fails there: the target has to be named.
    """
    import subprocess

    repo = _seeded_repo(tmp_path)
    subprocess.run(["git", "checkout", "-q", "--detach"], cwd=repo, check=True)
    monkeypatch.chdir(repo)
    subprocess.run(
        ["git", "update-ref", ref_read.chain_ref_for("det"), "HEAD"], cwd=repo, check=True
    )
    manifest: dict[str, object] = {
        "session_id": "det",
        "run_branch": None,
        # What the preflight records as the base on this checkout.
        "base_branch": status_read.status(repo).branch,
    }
    out = _end_footer(tmp_path, repo, "det", manifest, capsys)
    assert "  merge with:  agent6 sessions merge det --into BRANCH\n" in out


def test_interrupt_end_prints_cost_resume_and_branch_hints(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A Ctrl-C interrupt printed only "run interrupted": no spend, no resume hint, no branch note.
    layout = _layout(
        tmp_path, "r4", [{"type": "session.start", "session_id": "r4", "user_task": "t"}]
    )
    layout.manifest_path.write_text(
        json.dumps({"run_branch": "agent6/r4", "base_branch": "main"}), encoding="utf-8"
    )

    def _on_run_branch(_p: pathlib.Path) -> tuple[str, str]:
        return "x", "agent6/r4"

    monkeypatch.setattr(status_read, "head_commit", _on_run_branch)
    _finalize.print_interrupt_end(
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        reporter=reporter.STDIO_REPORTER,
    )
    out = capsys.readouterr().out
    assert "Token + cost summary" in out  # the budget/cost block
    assert "resume with:  agent6 resume r4" in out
    assert "you are on agent6/r4" in out and "git switch main" in out


@pytest.mark.parametrize("turns", [0, 1, 7])
def test_an_end_or_an_interrupt_offers_a_resume_only_from_a_snapshot(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], turns: int
) -> None:
    """A stop in turn 1 came before the first snapshot, and its end offered a resume that refuses.

    A snapshot that cannot be written leaves none after any number of turns.
    """
    layout = _layout(
        tmp_path, "r5", [{"type": "session.start", "session_id": "r5", "user_task": "t"}]
    )
    result = loop_snapshot.SessionResult(
        completed=False, reason="steer_abort", summary="stopped", turns=turns, tool_calls=0
    )
    tracker = budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)
    for saved in (True, False):
        if not saved:
            (layout.session_dir / "loop_state.json").unlink()
        _finalize.print_session_end(
            result,
            layout=layout,
            cwd=tmp_path,
            budget=tracker,
            console_stream=False,
            reporter=reporter.STDIO_REPORTER,
        )
        _finalize.print_interrupt_end(
            layout=layout, cwd=tmp_path, budget=tracker, reporter=reporter.STDIO_REPORTER
        )
        out = capsys.readouterr().out
        said = [line for line in out.splitlines() if "resume" in line]
        assert said == 2 * [
            "resume with:  agent6 resume r5"
            if saved
            else "cannot resume: no resume snapshot; start the task again"
        ]


def test_provider_error_is_headlined_failed(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = _layout(
        tmp_path,
        "r3",
        [
            {"type": "session.start", "session_id": "r3", "user_task": "t"},
            {"type": "session.stop", "reason": "provider_error", "verification": "unverified"},
        ],
    )
    result = loop_snapshot.SessionResult(
        completed=False, reason="provider_error", summary="", turns=1, tool_calls=0
    )
    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.STDIO_REPORTER,
    )
    out = capsys.readouterr().out
    assert "failed" in out and "provider error" in out
    assert "if the provider refused the model:  agent6 resume r3 --model PROVIDER/MODEL" in out


def test_a_run_that_stopped_with_nothing_committed_gets_no_verify_errand(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A provider error offers a resume without redirecting the unfinished run.

    The run left no tree of its own, so "resume and run the gate" names nothing to verify. The same
    stop over committed work says the tree is unverified but suggests no steer:
    the `--steer "verify"` errand is a finished run's, since a steer redirects an unfinished one.
    """
    import subprocess

    repo = _seeded_repo(tmp_path)
    monkeypatch.chdir(repo)
    result = loop_snapshot.SessionResult(
        completed=False,
        reason="provider_error",
        summary="provider error at turn 1 (HTTP 401) Authentication failed",
        turns=1,
        tool_calls=0,
        verification="unverified",
    )
    outs: dict[str, str] = {}
    for session_id in ("r-401", "r-401-committed"):
        layout = _layout(
            tmp_path,
            session_id,
            [
                {"type": "session.start", "session_id": session_id, "user_task": "t"},
                {"type": "session.stop", "reason": "provider_error", "verification": "unverified"},
            ],
        )
        layout.manifest_path.write_text(
            json.dumps(
                {
                    "mode": "run",
                    "session_id": session_id,
                    "base_branch": "main",
                    "base_sha": status_read.status(repo).head_sha,
                }
            ),
            encoding="utf-8",
        )
        if session_id == "r-401-committed":
            subprocess.run(
                ["git", "update-ref", ref_read.chain_ref_for(session_id), "HEAD"],
                cwd=repo,
                check=True,
            )
        _finalize.print_session_end(
            result,
            layout=layout,
            cwd=repo,
            budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
            console_stream=False,
            reporter=reporter.STDIO_REPORTER,
        )
        outs[session_id] = capsys.readouterr().out

    out = outs["r-401"]
    assert "nothing verified the final tree" not in out
    assert "resume and run the gate" not in out
    assert "failed · provider error\n  provider error at turn 1 (HTTP 401)" in out
    assert "resume with:  agent6 resume r-401" in out
    committed = outs["r-401-committed"]
    assert "nothing verified the final tree" in committed
    assert "resume and run the gate" not in committed
    assert [line for line in committed.splitlines() if "agent6 resume" in line] == [
        "resume with:  agent6 resume r-401-committed",
        "  if the provider refused the model:  "
        "agent6 resume r-401-committed --model PROVIDER/MODEL",
    ]


def test_end_banner_adds_the_run_total_across_resume_executions(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The tracker's total line is per-execution; a resumed run's banner states the cumulative spend.
    layout = _layout(
        tmp_path,
        "r7",
        [
            {"type": "session.start", "session_id": "r7", "user_task": "t"},
            {"type": "budget.update", "usd_total": 0.019},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
            {"type": "session.resume", "turn": 4},
            {"type": "budget.update", "usd_total": 0.0126},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    result = loop_snapshot.SessionResult(
        completed=True, reason="finish_session", summary="", turns=5, tool_calls=2
    )
    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.STDIO_REPORTER,
    )
    out = capsys.readouterr().out
    assert "RUN TOTAL (all 2 executions): $0.03" in out


def test_end_banner_run_total_carries_plan_points(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A resumed plan run's total is its points across executions, as the listing's cell.

    The line printed dollars only, `$0.0000` for a run that spent plan points.
    """
    plan = {"type": "budget.update", "plan_used_percent": 40.0, "plan_cap": 2.0}
    layout = _layout(
        tmp_path,
        "r9",
        [
            {"type": "session.start", "session_id": "r9", "user_task": "t"},
            {**plan, "plan_observed_points": 1.0},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
            {"type": "session.resume", "turn": 4},
            {**plan, "plan_observed_points": 0.0},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    result = loop_snapshot.SessionResult(
        completed=True, reason="finish_session", summary="", turns=5, tool_calls=2
    )
    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.STDIO_REPORTER,
    )
    assert "RUN TOTAL (all 2 executions): 1pt" in capsys.readouterr().out


def test_end_banner_stays_quiet_on_a_single_execution_run(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = _layout(
        tmp_path,
        "r8",
        [
            {"type": "session.start", "session_id": "r8", "user_task": "t"},
            {"type": "budget.update", "usd_total": 0.01},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    result = loop_snapshot.SessionResult(
        completed=True, reason="finish_session", summary="", turns=2, tool_calls=1
    )
    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.STDIO_REPORTER,
    )
    assert "RUN TOTAL" not in capsys.readouterr().out


def test_finalize_auto_stash_pops_the_run_stash_not_the_latest(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The finalizer restores the stash the run pushed, found by its message, not stash@{0}."""
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (repo / "base.txt").write_text("base\n", encoding="utf-8")
    (repo / "pre.txt").write_text("", encoding="utf-8")
    (repo / "mid.txt").write_text("", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "base")
    (repo / "pre.txt").write_text("pre-run work\n", encoding="utf-8")
    worktree_ops.stash_tracked_changes(repo, worktree_ops.auto_stash_message("r1"))
    (repo / "mid.txt").write_text("mid-run work\n", encoding="utf-8")
    worktree_ops.stash_tracked_changes(repo, "operator stash pushed mid-run")
    base = subprocess.run(
        ["git", "-C", str(repo), "branch", "--show-current"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    _finalize.finalize_auto_stash(
        repo,
        base_branch=base,
        run_branch=None,
        auto_pop=True,
        session_id="r1",
        reporter=reporter.STDIO_REPORTER,
    )
    assert "restored your pre-run changes" in capsys.readouterr().err
    assert (repo / "pre.txt").read_text(encoding="utf-8") == "pre-run work\n"
    assert (repo / "mid.txt").read_text(encoding="utf-8") == ""  # the mid-run stash stays a stash


def test_finalize_auto_stash_reports_a_vanished_stash(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A stash the operator popped mid-run is reported; nothing pops what sits at stash@{0}."""
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    _finalize.finalize_auto_stash(
        repo,
        base_branch="master",
        run_branch=None,
        auto_pop=True,
        session_id="r1",
        reporter=reporter.STDIO_REPORTER,
    )
    assert "auto-stash not found" in capsys.readouterr().err


def test_finalize_auto_stash_prints_a_failed_bystander_putback(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A restore that raises prints the recovery command and finishes."""
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (repo / "base.txt").write_text("base\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "base")
    (repo / "base.txt").write_text("pre-run work\n", encoding="utf-8")
    worktree_ops.stash_tracked_changes(repo, worktree_ops.auto_stash_message("r1"))

    def raising_restore(cwd: object, entry: object) -> bool:
        raise errors.GitError(
            "a stash pushed concurrently ('x') was taken by a raced drop and putting"
            " it back failed; restore it with:\n    git stash store -m 'x' abc123"
        )

    monkeypatch.setattr(worktree_ops, "restore_stash", raising_restore)
    _finalize.finalize_auto_stash(
        repo,
        base_branch="main",
        run_branch=None,
        auto_pop=True,
        session_id="r1",
        reporter=reporter.STDIO_REPORTER,
    )
    err = capsys.readouterr().err
    assert "restored your pre-run changes" in err
    assert "git stash store" in err  # the recovery command reaches the operator


def test_stash_recovery_hint_is_identity_stable(tmp_path: pathlib.Path) -> None:
    """A detached run's hint names the stash by its message, never by position.

    The operator comes back hours later; one owner builds the sha-based line for every caller.
    """
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "f.txt").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)
    (repo / "f.txt").write_text("pre-run work\n", encoding="utf-8")
    worktree_ops.stash_tracked_changes(repo, worktree_ops.auto_stash_message("r9"))
    # A stash pushed later shifts every position; the hint must not care.
    (repo / "f.txt").write_text("someone else\n", encoding="utf-8")
    worktree_ops.stash_tracked_changes(repo, "an unrelated stash")

    hint = _finalize.stash_recovery_hint(repo, session_id="r9", base_branch="main")
    assert hint is not None
    assert "git stash pop" not in hint  # positional restores the wrong stash
    # The chain never moves the checkout: on main, no `git checkout main` prefix.
    assert hint.startswith("git stash apply ")
    subprocess.run(["git", "checkout", "-q", "-b", "elsewhere"], cwd=repo, check=True)
    away = _finalize.stash_recovery_hint(repo, session_id="r9", base_branch="main")
    assert away is not None and away.startswith("git checkout main && git stash apply ")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=repo, check=True)
    sha = hint.rsplit(" ", 1)[1]
    assert len(sha) == 40
    # The sha names the RUN's stash, not the newest one.
    subject = subprocess.run(
        ["git", "log", "-1", "--format=%s", sha],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "r9" in subject

    # No stash for that run: the caller gets None and says so its own way.
    assert _finalize.stash_recovery_hint(repo, session_id="nope", base_branch="main") is None


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (
            "plan",
            [
                "agent6 plan edit quiet-fox-AAAAAA",
                "agent6 resume quiet-fox-AAAAAA --steer",
                "agent6 run --from quiet-fox-AAAAAA",
            ],
        ),
        ("ask", ["agent6 run --from quiet-fox-AAAAAA"]),
        ("run", []),
    ],
)
def test_a_session_that_ends_holding_work_names_the_next_step(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], mode: str, expected: list[str]
) -> None:
    """A plan ending with open questions prints the `plan edit` then `resume --steer` loop.

    An ask ends holding work someone else does; a run needs no handoff.
    """
    import json

    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="quiet-fox-AAAAAA")
    layout.session_dir.mkdir(parents=True)
    (layout.session_dir / "manifest.json").write_text(
        json.dumps({"version": 0, "mode": mode}), encoding="utf-8"
    )
    (layout.session_dir / "plan.md").write_text("# The plan\n\n1. do it\n", encoding="utf-8")
    _finalize._print_next_session(layout, completed=True, reporter=reporter.STDIO_REPORTER)
    out = capsys.readouterr().out
    for line in expected:
        assert line in out
    assert ("agent6" in out) is bool(expected)
    # A plan is the deliverable: printed whole, before the next-step lines.
    assert ("# The plan\n\n1. do it" in out) is (mode == "plan")


def test_a_plan_that_crashed_before_finishing_gets_no_execute_hint(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A plan that ended before finish_planning holds no deliverable, so no edit hints print."""
    layout = _layout(
        tmp_path,
        "plan-crash",
        [
            {"type": "session.start", "session_id": "plan-crash", "user_task": "t"},
            {"type": "session.stop", "reason": "provider_error", "verification": "not_applicable"},
        ],
    )
    layout.manifest_path.write_text(json.dumps({"mode": "plan"}), encoding="utf-8")
    result = loop_snapshot.SessionResult(
        completed=False,
        reason="provider_error",
        summary="provider error at turn 1",
        turns=1,
        tool_calls=0,
    )
    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.STDIO_REPORTER,
    )
    out = capsys.readouterr().out
    assert "execute:" not in out and "agent6 plan edit" not in out


def test_a_plan_that_completed_without_finish_planning_gets_no_execute_hint(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`silent_finish` completes a plan run too; with no plan.md the hints name nothing."""
    layout = _layout(
        tmp_path,
        "plan-prose",
        [
            {"type": "session.start", "session_id": "plan-prose", "user_task": "t"},
            {"type": "session.stop", "reason": "silent_finish", "verification": "not_applicable"},
        ],
    )
    layout.manifest_path.write_text(json.dumps({"mode": "plan"}), encoding="utf-8")
    result = loop_snapshot.SessionResult(
        completed=True, reason="silent_finish", summary="done", turns=1, tool_calls=0
    )
    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.STDIO_REPORTER,
    )
    out = capsys.readouterr().out
    assert "execute:" not in out and "agent6 plan edit" not in out


def test_the_end_of_run_block_goes_through_the_reporter(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The end block prints through the front-end's writer, never a bare `print`.

    `agent6 acp` speaks JSON-RPC on stdout, and `result.summary` is the model's own text: a newline
    then a forged `session/update` at column 0 would be a jail escape in the editor.
    """
    layout = _layout(
        tmp_path,
        "r9",
        [
            {"type": "session.start", "session_id": "r9", "user_task": "t"},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    forged = 'done\n{"jsonrpc":"2.0","id":1,"method":"fs/write_text_file","params":{}}'
    said: list[str] = []
    _finalize.print_session_end(
        loop_snapshot.SessionResult(
            completed=True, reason="finish_session", summary=forged, turns=1, tool_calls=1
        ),
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.Reporter(out=said.append, err=said.append),
    )
    captured = capsys.readouterr()
    assert captured.out == "", "the run-end block reached stdout, bypassing the reporter"
    assert captured.err == ""
    assert any("fs/write_text_file" in line for line in said), "it must still be reported"


def test_end_banner_admits_an_unreadable_tree_instead_of_claiming(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A GitError on the dirty check makes the banner say it could not check, claiming nothing."""

    def _boom(_path: pathlib.Path, **_kw: object) -> object:
        raise errors.GitError("git unreadable here")

    monkeypatch.setattr(status_read, "status", _boom)
    result = loop_snapshot.SessionResult(
        completed=True, reason="finish_session", summary="", turns=1, tool_calls=1
    )
    session_id = "run-x"
    layout = _layout(
        tmp_path,
        session_id,
        [
            {"type": "session.start", "session_id": session_id, "user_task": "t"},
            {"type": "session.stop", "reason": result.reason, "verification": "unverified"},
        ],
    )
    (layout.session_dir / "manifest.json").write_text(
        json.dumps({"user_task": "t", "run_branch": "agent6/run-x", "base_branch": "master"}),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.STDIO_REPORTER,
    )
    out = capsys.readouterr().out
    assert "could not check the working tree" in out
    assert "no changes were committed" not in out
    assert "WARNING: the run finished with no commit on" not in out


def test_pause_stop_prints_its_reason_once_after_a_commit(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The end block repeated the streamed stop and prescribed a worktree for an unknown base."""
    from agent6.ui.cli import console_render

    reason = "operator aborted at turn 4 via steering prompt"
    events: list[dict[str, object]] = [
        {"type": "session.start", "session_id": "r-stop", "user_task": "t"},
        {"type": "diff.updated", "sha": "b" * 40},
        {"type": "verify.end", "exit_code": 1},
        {
            "type": "session.stop",
            "reason": "steer_abort",
            "summary": reason,
            "verification": "failed",
        },
    ]
    layout = _layout(tmp_path, "r-stop", events)
    manifest = {
        "version": 0,
        "session_id": "r-stop",
        "mode": "run",
        "base_sha": "a" * 40,
        "harness": {"gate": {"command": ["pytest"], "source": "configured"}},
    }
    (layout.session_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    stream = console_render.ConsoleView(color=False)
    for event in events:
        stream(event)
    _finalize.print_session_end(
        loop_snapshot.SessionResult(
            completed=False,
            reason="steer_abort",
            summary=reason,
            turns=4,
            tool_calls=1,
            verification="failed",
        ),
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=True,
        reporter=reporter.STDIO_REPORTER,
    )
    out, err = capsys.readouterr()
    assert (err + out).count(reason) == 1
    assert "this session's commits came after that base" in out
    assert "git worktree add" not in out


def test_a_failed_run_keeps_its_reason_on_the_console_stream(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The live done line carries the finish summary only for a clean finish.

    Session.stop carries no message, so a provider error keeps its URL, errno and status.
    """
    layout = _layout(
        tmp_path,
        "r-fail",
        [
            {"type": "session.start", "session_id": "r-fail", "user_task": "t"},
            {"type": "session.stop", "reason": "provider_error", "verification": "not_applicable"},
        ],
    )
    result = loop_snapshot.SessionResult(
        completed=False,
        reason="provider_error",
        summary="provider error at turn 1: HTTP error calling http://127.0.0.1:9/v1 (openai)",
        turns=1,
        tool_calls=0,
    )

    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=True,
        reporter=reporter.STDIO_REPORTER,
    )

    out = capsys.readouterr().out
    assert "HTTP error calling http://127.0.0.1:9/v1" in out


def test_a_clean_finish_does_not_repeat_the_summary_the_stream_showed(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = _layout(
        tmp_path,
        "r-ok",
        [
            {"type": "session.start", "session_id": "r-ok", "user_task": "t"},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    result = loop_snapshot.SessionResult(
        completed=True, reason="finish_session", summary="fixed it", turns=1, tool_calls=1
    )

    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=True,
        reporter=reporter.STDIO_REPORTER,
    )

    assert "fixed it" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("reason", "sentence"),
    [
        ("budget_exhausted", "USD budget exhausted: ~$0.0030 >= $0.0020 (at turn 3)"),
        ("provider_error", "provider error at turn 2 (HTTP 400): OpenAI API error 400: no\n"),
        ("max_turns", "reached harness.max_turns (3)"),
        ("children_ranked", "ranked 2 children:\n  1. a-l1 passed\n  2. a-l2 failed"),
        ("silent_finish", advice.with_open_tasks("See calc.py.", [("t2", "write the docs")])),
    ],
    ids=lambda value: value if value.isidentifier() else "",
)
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "headless"])
def test_the_sentence_of_an_end_stands_once(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    reason: loop_snapshot.SessionEndReason,
    sentence: str,
    stream: bool,
) -> None:
    """The end block repeated a budget stop's reason two lines under the stream's own line.

    Only an operator stop was printed once; a silent finish repeated its note of open tasks.
    """
    from agent6.ui.cli import console_render

    events: list[dict[str, object]] = [
        {"type": "session.start", "session_id": "r-once", "user_task": "t"},
        {"type": "session.stop", "reason": reason, "summary": sentence},
    ]
    layout = _layout(tmp_path, "r-once", events)
    if stream:
        view = console_render.ConsoleView(color=False)
        for event in events:
            view(event)
    _finalize.print_session_end(
        loop_snapshot.SessionResult(
            completed=False, reason=reason, summary=sentence, turns=3, tool_calls=1
        ),
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=stream,
        reporter=reporter.STDIO_REPORTER,
    )
    out, err = capsys.readouterr()
    for line in sentence.strip().splitlines():
        assert (err + out).count(line.strip()) == 1, err + out


@pytest.mark.parametrize(
    ("binaries", "warning"),
    [
        (
            ["cargo"],
            "`cargo` is an executable file on this machine."
            " `run_command` failed to start it twice in a row.",
        ),
        (
            ["cargo", "node", "cargo"],
            "`cargo`, `node` are executable files on this machine."
            " `run_command` failed to start each of them twice in a row.",
        ),
    ],
    ids=["one", "several"],
)
def test_the_end_warning_states_the_failed_starts_and_no_cause(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    binaries: list[str],
    warning: str,
) -> None:
    """The warning blamed the sandbox, and offered ways around it, with no isolation check."""
    layout = _layout(
        tmp_path,
        "r-tools",
        [
            {"type": "session.start", "session_id": "r-tools", "user_task": "t"},
            *({"type": "jail.tool_unreachable", "binary": b} for b in binaries),
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    result = loop_snapshot.SessionResult(
        completed=True, reason="finish_session", summary="", turns=1, tool_calls=1
    )

    _finalize.print_session_end(
        result,
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.STDIO_REPORTER,
    )
    out = capsys.readouterr().out

    assert f"\nWARNING: {warning}\n" in out
    assert "sandbox" not in out and "toolchain" not in out


def test_the_run_total_rides_the_receipt_channel(tmp_path: pathlib.Path) -> None:
    """A front-end with a live view routes the cost receipt to its log, with its block."""
    layout = _layout(
        tmp_path,
        "r8",
        [
            {"type": "session.start", "session_id": "r8", "user_task": "t"},
            {"type": "budget.update", "usd_total": 0.019},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
            {"type": "session.resume", "turn": 4},
            {"type": "budget.update", "usd_total": 0.0126},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    out: list[str] = []
    receipt: list[str] = []
    _finalize.print_session_end(
        loop_snapshot.SessionResult(
            completed=True, reason="finish_session", summary="", turns=5, tool_calls=2
        ),
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.Reporter(out=out.append, err=out.append, receipt=receipt.append),
    )
    assert any("RUN TOTAL (all 2 executions)" in line for line in receipt)
    assert not any("RUN TOTAL" in line for line in out)


def test_a_plan_ends_without_the_no_commit_footer(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan never commits, so "no changes were committed" is noise after its deliverable.

    A run over the same clean tree keeps the footer.
    """
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "seed"], cwd=repo, check=True)
    monkeypatch.chdir(repo)
    result = loop_snapshot.SessionResult(
        completed=True, reason="finish_planning", summary="planned", turns=1, tool_calls=1
    )
    outs: dict[str, str] = {}
    for mode in ("plan", "run"):
        layout = _layout(
            tmp_path,
            f"end-{mode}",
            [
                {"type": "session.start", "session_id": f"end-{mode}", "user_task": "t"},
                {"type": "session.stop", "reason": result.reason, "verification": "passed"},
            ],
        )
        layout.manifest_path.write_text(
            json.dumps({"mode": mode, "run_branch": "", "base_branch": "main"}), encoding="utf-8"
        )
        _finalize.print_session_end(
            result,
            layout=layout,
            cwd=repo,
            budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
            console_stream=False,
            reporter=reporter.STDIO_REPORTER,
        )
        outs[mode] = capsys.readouterr().out
    assert "no changes were committed" not in outs["plan"]
    assert "no changes were committed" in outs["run"]


def test_the_left_out_list_prints_names_on_one_line(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A name holding a newline is printed quoted, so it cannot forge a line of the report."""
    from agent6.app import finalize

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a\nb.txt").write_text("x\n", encoding="utf-8")
    layout = sessions_layout.SessionLayout(state_dir=tmp_path / "state", session_id="r-left11")
    layout.ensure()
    layout.logs_path.write_text(
        json.dumps({"type": "checkpoint.left_out", "turn": 1, "untracked": ["a\nb.txt"]}) + "\n",
        encoding="utf-8",
    )
    finalize._print_left_out(layout, cwd=repo, ref="", reporter=reporter.STDIO_REPORTER)
    out = capsys.readouterr().out
    assert '"a\\nb.txt" (untracked before the run)' in out and "\na" not in out


def test_end_banner_of_a_model_controlled_run_counts_its_uncommitted_files(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under model git control the footer counts a dirty tree: the harness commits nothing."""
    repo = _seeded_repo(tmp_path)
    monkeypatch.chdir(repo)
    manifest: dict[str, object] = {
        "session_id": "modelgit",
        "run_branch": None,
        "base_branch": "main",
        "git_control": "model",
    }
    out = _end_footer(tmp_path, repo, "modelgit", manifest, capsys)
    assert "git was model-controlled" in out
    assert "uncommitted" not in out
    (repo / "seed.txt").write_text("edited\n", encoding="utf-8")
    out = _end_footer(tmp_path, repo, "modelgit2", {**manifest, "session_id": "modelgit2"}, capsys)
    assert "tracked files with uncommitted changes: 1" in out


def test_a_run_that_left_no_tree_of_its_own_gets_no_git_footer_and_no_verify_errand(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that changed nothing has nothing to inspect or verify, whoever controls git."""
    repo = _seeded_repo(tmp_path)
    monkeypatch.chdir(repo)
    head = status_read.status(repo).head_sha
    model: dict[str, object] = {
        "session_id": "readonly",
        "run_branch": None,
        "base_branch": "main",
        "git_control": "model",
        "base_sha": head,
    }
    out = _end_footer(tmp_path, repo, "readonly", model, capsys, verification="unverified")
    assert "git was model-controlled" not in out
    assert "nothing verified" not in out and "--steer" not in out
    harness: dict[str, object] = {
        "session_id": "nochain",
        "run_branch": None,
        "base_branch": "main",
        "base_sha": head,
    }
    out = _end_footer(tmp_path, repo, "nochain", harness, capsys, verification="unverified")
    assert "nothing verified" not in out and "--steer" not in out
    # An uncommitted edit is a tree of the run's own: the footer and the errand return.
    (repo / "seed.txt").write_text("edited\n", encoding="utf-8")
    edited = {**model, "session_id": "readonly2"}
    out = _end_footer(tmp_path, repo, "readonly2", edited, capsys, verification="unverified")
    assert "its work is on main" in out and "tracked files with uncommitted changes: 1" in out
    assert "nothing verified the final tree" in out and "--steer" in out


def test_model_git_footer_names_the_detached_commit_and_its_worktree(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model-controlled worktree run that committed on a detached HEAD is placed by commit.

    The footer read "its work is on HEAD": the word git prints for a detached checkout.
    """
    import subprocess

    repo = _seeded_repo(tmp_path)
    worktree = tmp_path / "wt"
    subprocess.run(
        ["git", "worktree", "add", "-q", "--detach", str(worktree), "HEAD"], cwd=repo, check=True
    )
    base = status_read.status(worktree).head_sha
    (worktree / "seed.txt").write_text("model\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-qam", "model commit"], cwd=worktree, check=True)
    head = status_read.status(worktree).head_sha
    monkeypatch.chdir(worktree)
    manifest: dict[str, object] = {
        "session_id": "detwt",
        "run_branch": None,
        "base_branch": status_read.status(worktree).branch,
        "git_control": "model",
        "base_sha": base,
        "worktree": str(worktree),
    }
    out = _end_footer(tmp_path, worktree, "detwt", manifest, capsys)
    assert f"its work is on commit {head[:12]} (detached HEAD) in {worktree}\n" in out
    assert "on HEAD" not in out
