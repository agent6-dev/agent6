# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for `agent6 sessions prune`."""

from __future__ import annotations

import json
import pathlib
import subprocess

import pytest

from agent6 import child_records, paths
from agent6.harness import loop_snapshot
from agent6.sessions import child_dispatch, process
from agent6.sessions import layout as sessions_layout
from agent6.ui.cli import entry
from agent6.vcs.git import merge_ops, ref_read, worktree_ops
from agent6.vcs.git import read as git_read

pytestmark = pytest.mark.usefixtures("linked_worktrees")


@pytest.fixture(autouse=True)
def _no_controlling_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run as CI does, with no controlling terminal: `remove` without `--yes` asks on one."""
    monkeypatch.setattr("agent6.portable.has_controlling_tty", lambda: False)


def _git(repo: pathlib.Path, *args: str, check: bool = True) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=check, capture_output=True, text=True
    ).stdout.strip()


def _branch_exists(repo: pathlib.Path, name: str) -> bool:
    return bool(_git(repo, "branch", "--list", name))


def _make_branch(repo: pathlib.Path, session_id: str, fname: str) -> None:
    _git(repo, "checkout", "-q", "-b", f"agent6/{session_id}", "main")
    (repo / fname).write_text("x\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", f"work {session_id}")
    _git(repo, "checkout", "-q", "main")


def _manifest(
    repo: pathlib.Path,
    session_id: str,
    base: str,
    *,
    merged: bool,
    merged_tip: str = "",
    merged_sha: str | None = None,
) -> None:
    """Stamp the session as merged.

    `merged_sha` defaults to main's tip at stamp time; a merge that added nothing names the all-zero
    sentinel and the base tip it saw (`into_tip`).
    """
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id=session_id)
    layout.ensure()
    data: dict[str, object] = {
        "version": 0,
        "session_id": session_id,
        "mode": "run",
        "base_sha": base,
        "base_branch": "main",
        "run_branch": f"agent6/{session_id}",
        "user_task": "t",
    }
    if merged:
        tip = merged_tip or _git(repo, "rev-parse", f"agent6/{session_id}", check=False)
        sha = merged_sha if merged_sha is not None else _git(repo, "rev-parse", "main", check=False)
        data["merged"] = {"into": "main", "sha": sha or "0" * 40, "tip": tip}
    layout.manifest_path.write_text(json.dumps(data) + "\n", encoding="utf-8")


def test_runs_prune_classifies_branches(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")

    # reachable-merged (--no-ff): git branch -d can delete it
    _make_branch(tmp_path, "reach11", "r.txt")
    _git(tmp_path, "merge", "--no-ff", "-m", "merge reach", "agent6/reach11")
    _manifest(tmp_path, "reach11", base, merged=True)
    # squash-merged: content in main but the branch is unreachable
    _make_branch(tmp_path, "sqush11", "s.txt")
    _git(tmp_path, "merge", "--squash", "agent6/sqush11")
    _git(tmp_path, "commit", "-q", "-m", "squash sqush11")
    _manifest(tmp_path, "sqush11", base, merged=True)
    # genuinely unmerged
    _make_branch(tmp_path, "unmrg11", "u.txt")
    _manifest(tmp_path, "unmrg11", base, merged=False)

    rc = entry.main(["sessions", "prune"])
    cap = capsys.readouterr()
    text = cap.out + cap.err
    assert rc == 0
    assert not _branch_exists(tmp_path, "agent6/reach11")  # safely deleted
    assert _branch_exists(tmp_path, "agent6/sqush11")  # kept (unreachable squash)
    assert _branch_exists(tmp_path, "agent6/unmrg11")  # kept (unmerged)
    assert "deleted agent6/reach11" in text
    assert "squash-merged" in text  # sqush11 classification
    assert "[agent6] kept agent6/unmrg11 (unmerged)\n" in text
    assert cap.out.index("kept agent6/sqush11") < cap.out.index(
        "[agent6] branches: deleted 1; kept 2"
    )


def test_runs_commits_and_diff_after_prune_say_where_the_work_went(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A pruned run branch: diff and commits report the recorded squash merge, not a raw git fatal.
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")
    # The manifest says squash-merged, but the branch itself is gone.
    _manifest(tmp_path, "gone11", base, merged=True, merged_sha="0" * 40)

    assert entry.main(["sessions", "commits", "gone11"]) == 0
    out = capsys.readouterr().out
    # A stamp naming no merge commit reads as the content being on the base.
    assert "was pruned; already on main, no merge commit" in out

    assert entry.main(["sessions", "diff", "gone11"]) == 0
    assert "was pruned" in capsys.readouterr().out


def test_a_run_that_committed_nothing_is_not_reported_as_deleted(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run that committed nothing never cut a branch, so prune does not report one deleted."""
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")
    _manifest(tmp_path, "nocommit1", base, merged=False)  # no branch, no chain ref

    assert entry.main(["sessions", "commits", "nocommit1"]) == 0
    out = capsys.readouterr().out
    assert "committed nothing" in out and "never cut" in out
    assert "no longer exists" not in out

    # Nothing to merge is not a failure (a zero-commit branch says the same).
    assert entry.main(["sessions", "merge", "nocommit1"]) == 0
    assert "nothing to merge: this session committed nothing" in capsys.readouterr().out


def test_a_deleted_branch_names_the_chain_ref_that_still_holds_the_work(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With the run branch deleted by hand, the verb lists the commits from the chain ref.

    It names the ref.
    """
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")
    _make_branch(tmp_path, "gonebr1", "a.txt")
    tip = _git(tmp_path, "rev-parse", "agent6/gonebr1")
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("gonebr1"), tip)
    _git(tmp_path, "branch", "-D", "agent6/gonebr1")
    _manifest(tmp_path, "gonebr1", base, merged=False)

    assert entry.main(["sessions", "commits", "gonebr1"]) == 0
    out, err = capsys.readouterr()
    assert tip[:12] in out and "work gonebr1" in out
    assert ref_read.chain_ref_for("gonebr1") in err
    assert "committed nothing" not in out


def test_a_deleted_branch_with_a_stale_stamp_names_the_chain_ref(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With the branch deleted and the stamp stale, `sessions commits` lists the chain ref.

    The stale stamp covers only the earlier tip and is never trusted unchecked.
    """
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")
    _make_branch(tmp_path, "stale11", "a.txt")
    merged_tip = _git(tmp_path, "rev-parse", "agent6/stale11")
    _git(tmp_path, "checkout", "-q", "agent6/stale11")
    (tmp_path / "b.txt").write_text("later\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "a later execution")
    _git(tmp_path, "checkout", "-q", "main")
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("stale11"), "agent6/stale11")
    _git(tmp_path, "branch", "-D", "agent6/stale11")
    _manifest(tmp_path, "stale11", base, merged=True, merged_tip=merged_tip)

    assert entry.main(["sessions", "commits", "stale11"]) == 0
    out, err = capsys.readouterr()
    assert "work stale11" in out and "a later execution" in out
    assert ref_read.chain_ref_for("stale11") in err
    assert "was pruned" not in out


def test_runs_prune_delete_squashed_removes_only_confirmed_squash_merged(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # --delete-squashed force-deletes a confirmed squash-merged branch and prints an undelete hint.
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")

    _make_branch(tmp_path, "sqush22", "s.txt")
    sha = _git(tmp_path, "rev-parse", "agent6/sqush22")
    _git(tmp_path, "merge", "--squash", "agent6/sqush22")
    _git(tmp_path, "commit", "-q", "-m", "squash sqush22")
    _manifest(tmp_path, "sqush22", base, merged=True)
    _make_branch(tmp_path, "unmrg22", "u.txt")
    _manifest(tmp_path, "unmrg22", base, merged=False)

    rc = entry.main(["sessions", "prune", "--delete-squashed"])
    cap = capsys.readouterr()
    text = cap.out + cap.err
    assert rc == 0
    assert not _branch_exists(tmp_path, "agent6/sqush22")  # force-deleted (content safe)
    assert _branch_exists(tmp_path, "agent6/unmrg22")  # unmerged: never force-deleted
    assert "deleted agent6/sqush22 (squash-merged into main)" in text
    assert f"undelete: git branch agent6/sqush22 {sha[:12]}" in text  # recoverable
    assert "(1 squash-merged)" in text


def test_runs_prune_from_non_base_does_not_mislabel_merge_as_squash(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")
    # merge-merged into main
    _make_branch(tmp_path, "reach22", "r.txt")
    _git(tmp_path, "merge", "--no-ff", "-m", "merge reach", "agent6/reach22")
    _manifest(tmp_path, "reach22", base, merged=True)
    # switch to a branch cut from the ORIGINAL base, so reach22 is unreachable here
    _git(tmp_path, "checkout", "-q", "-b", "feature", base)

    rc = entry.main(["sessions", "prune"])
    cap = capsys.readouterr()
    text = cap.out + cap.err
    assert rc == 0
    assert _branch_exists(tmp_path, "agent6/reach22")  # not reachable from feature, so kept
    assert "not reachable from 'feature'" in text  # accurate reason
    assert "squash-merged" not in text  # the merge must NOT be mislabeled as squash


def test_runs_prune_no_branches(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    rc = entry.main(["sessions", "prune"])
    assert rc == 0
    assert "no agent6/* run branches" in capsys.readouterr().out


def test_runs_prune_delete_squashed_keeps_a_branch_that_advanced_after_the_merge(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--delete-squashed proves the current tip is what was merged.

    A run resumed after its squash merge commits under a stale stamp; a force-delete would destroy
    commits no other ref holds.
    """
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")

    _make_branch(tmp_path, "resmd33", "s.txt")
    merged_tip = _git(tmp_path, "rev-parse", "agent6/resmd33")
    _git(tmp_path, "merge", "--squash", "agent6/resmd33")
    _git(tmp_path, "commit", "-q", "-m", "squash resmd33")
    _manifest(tmp_path, "resmd33", base, merged=True, merged_tip=merged_tip)
    # The operator resumes the run: only the run branch gains a commit.
    _git(tmp_path, "checkout", "-q", "agent6/resmd33")
    (tmp_path / "after.txt").write_text("post-merge work\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "agent6 turn 2: post-merge follow-up work")
    after = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "checkout", "-q", "main")

    rc = entry.main(["sessions", "prune", "--delete-squashed"])
    text = "".join(capsys.readouterr())
    assert rc == 0
    assert _branch_exists(tmp_path, "agent6/resmd33")  # the post-merge commit survives
    assert _git(tmp_path, "rev-parse", "agent6/resmd33") == after
    assert "advanced since the merge" in text


def test_runs_prune_says_why_a_pre_tip_manifest_is_kept(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A pre-tip manifest is kept, and the message says why and names the manual command."""
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")

    _make_branch(tmp_path, "pretip1", "s.txt")
    _git(tmp_path, "merge", "--squash", "agent6/pretip1")
    _git(tmp_path, "commit", "-q", "-m", "squash pretip1")
    # A manifest written before MergeStamp.tip existed: merged, but no tip.
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="pretip1"
    )
    layout.ensure()
    layout.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "pretip1",
                "base_sha": base,
                "base_branch": "main",
                "run_branch": "agent6/pretip1",
                "user_task": "t",
                "merged": {"into": "main", "sha": "0" * 40},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0
    text = "".join(capsys.readouterr())
    assert _branch_exists(tmp_path, "agent6/pretip1")  # unconfirmed: kept
    assert ", but no merge tip was recorded)\n" in text
    assert "git branch -D" not in text
    # It must NOT tell the operator to re-run the command that just skipped it.
    assert "--delete-squashed, or:" not in text


def test_plain_prune_never_points_at_a_flag_that_would_skip_the_branch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Plain prune never advertises --delete-squashed for a branch that flag refuses.

    A manifest written before the tip stamp, or a recorded tip whose base branch is gone, is such a
    branch.
    """
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")

    _make_branch(tmp_path, "pretip2", "s.txt")
    _git(tmp_path, "merge", "--squash", "agent6/pretip2")
    _git(tmp_path, "commit", "-q", "-m", "squash pretip2")
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="pretip2"
    )
    layout.ensure()
    layout.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "pretip2",
                "base_sha": base,
                "base_branch": "main",
                "run_branch": "agent6/pretip2",
                "user_task": "t",
                "merged": {"into": "main", "sha": "0" * 40},  # pre-tip manifest
            }
        )
        + "\n",
        encoding="utf-8",
    )

    assert entry.main(["sessions", "prune"]) == 0
    plain = "".join(capsys.readouterr())
    assert ", but no merge tip was recorded)\n" in plain
    assert "git branch -D" not in plain
    assert "--delete-squashed, or:" not in plain

    # A recorded tip is not enough: --delete-squashed also needs the base branch to confirm.
    _manifest(tmp_path, "pretip2", base, merged=True)
    _git(tmp_path, "checkout", "-q", "-b", "elsewhere")
    _git(tmp_path, "branch", "-q", "-m", "main", "renamed")
    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0
    no_base = "".join(capsys.readouterr())
    assert _branch_exists(tmp_path, "agent6/pretip2")
    assert "--delete-squashed, or:" not in no_base


def test_runs_dir_prints_the_state_dir(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One bare line so it composes: `ls "$(agent6 sessions dir)"`."""
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    assert entry.main(["sessions", "dir"]) == 0
    printed = capsys.readouterr().out.strip()
    assert printed == str(paths.state_dir(repo))
    assert "\n" not in printed


def test_runs_remove_deletes_history_but_refuses_a_live_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`remove` deletes history but refuses a live run, whose worker would keep writing."""
    import os

    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    runs = paths.state_dir(repo) / "sessions" / "runs"
    live, dead = runs / "live-run-AAAA11", runs / "dead-run-BBBB22"
    for d in (live, dead):
        d.mkdir(parents=True)
        (d / "logs.jsonl").write_text(
            '{"type": "session.start", "mode": "run"}\n', encoding="utf-8"
        )
    # this test process is genuinely alive
    process.write_worker_pid(live, os.getpid())
    with (dead / "logs.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{"type": "session.stop", "reason": "finish_session", "verification": "passed"}\n')

    assert entry.main(["sessions", "remove", "live-run"]) == 2
    err = capsys.readouterr().err
    assert "still live" in err and "agent6 stop live-run-AAAA11" in err
    assert live.is_dir()

    # session.stop precedes the worker's finalizer; the pid remains the deletion gate until then.
    with (live / "logs.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{"type": "session.stop", "reason": "finish_session", "verification": "passed"}\n')
    assert entry.main(["sessions", "remove", "live-run"]) == 2
    err = capsys.readouterr().err
    assert "still live" in err and "agent6 stop live-run-AAAA11" in err
    assert live.is_dir()

    assert entry.main(["sessions", "remove", "dead-run"]) == 0
    assert "removed dead-run-BBBB22" in capsys.readouterr().out
    assert not dead.exists()


def test_runs_remove_names_the_kept_branch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`remove` never deletes the visible branch, and says so.

    Only prune's kept-list owns branch deletion.
    """
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=t@t",
            "-c",
            "user.name=t",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "seed",
        ],
        cwd=repo,
        check=True,
    )
    subprocess.run(
        ["git", "update-ref", "refs/agent6/gone-run-CCCC33/head", "HEAD"], cwd=repo, check=True
    )
    subprocess.run(["git", "branch", "agent6/gone-run-CCCC33"], cwd=repo, check=True)
    d = paths.state_dir(repo) / "sessions" / "runs" / "gone-run-CCCC33"
    d.mkdir(parents=True)
    (d / "logs.jsonl").write_text(
        '{"type": "session.start", "mode": "run"}\n'
        '{"type": "session.stop", "reason": "finish_session", "verification": "passed"}\n',
        encoding="utf-8",
    )

    assert entry.main(["sessions", "remove", "gone-run-CCCC33"]) == 0
    out = capsys.readouterr().out
    assert "branch agent6/gone-run-CCCC33 kept" in out
    assert "prune" in out
    ref = subprocess.run(
        ["git", "rev-parse", "--verify", "-q", "refs/agent6/gone-run-CCCC33/head"],
        cwd=repo,
        capture_output=True,
        check=False,
    )
    assert ref.returncode != 0  # the chain ref is gone
    br = subprocess.run(
        ["git", "rev-parse", "--verify", "-q", "refs/heads/agent6/gone-run-CCCC33"],
        cwd=repo,
        capture_output=True,
        check=False,
    )
    assert br.returncode == 0  # the branch survives


def test_remove_names_the_sha_when_the_chain_was_the_only_anchor(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With no visible branch, `remove` names the chain ref's sha: a chain ref has no reflog."""
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    head = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("loose-run111"), head)
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="loose-run111"
    )
    layout.ensure()
    layout.logs_path.write_text(
        '{"type": "session.start", "mode": "run"}\n'
        '{"type": "session.stop", "reason": "finish_session", "verification": "passed"}\n',
        encoding="utf-8",
    )

    assert entry.main(["sessions", "remove", "loose-run111"]) == 0

    out = capsys.readouterr().out
    assert f"git branch <name> {head[:12]}" in out, out


def test_runs_remove_asks_clears_the_bucket(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`remove asks` clears the bucket; mixing it with a run id is refused."""
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    asks = paths.state_dir(repo) / "sessions" / "asks"
    for name in ("ask-one", "ask-two"):
        (asks / name).mkdir(parents=True)
    assert entry.main(["sessions", "remove", "some-id", "--asks"]) == 2
    assert entry.main(["sessions", "remove", "--asks", "--yes"]) == 0
    assert "removed 2 asks" in capsys.readouterr().out
    assert not asks.exists()


def _chain_ref_exists(repo: pathlib.Path, session_id: str) -> bool:
    return bool(_git(repo, "for-each-ref", ref_read.chain_ref_for(session_id), check=False))


def test_prune_drops_chain_refs_of_confirmed_merged_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A merged run's chain ref falls under the same rules as its branch.

    Reachable-merged deletes outright, squash-merged only with --delete-squashed while the ref
    matches the recorded tip; unmerged and manifest-less refs are kept, counted by reason.
    """
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")

    # merged-reachable: work committed on main itself (reachable after a merge).
    _make_branch(tmp_path, "run-RCH111", "a.txt")
    _git(tmp_path, "merge", "-q", "--no-ff", "-m", "merge", "agent6/run-RCH111")
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("run-RCH111"), "agent6/run-RCH111")
    _manifest(tmp_path, "run-RCH111", base, merged=True)
    # squash-merged: content in main via squash; the ref is unreachable.
    _make_branch(tmp_path, "run-SQH111", "b.txt")
    _git(tmp_path, "merge", "--squash", "agent6/run-SQH111")
    _git(tmp_path, "commit", "-q", "-m", "squash SQH111")
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("run-SQH111"), "agent6/run-SQH111")
    _git(tmp_path, "branch", "-D", "agent6/run-SQH111")
    _manifest(
        tmp_path,
        "run-SQH111",
        base,
        merged=True,
        merged_tip=_git(tmp_path, "rev-parse", ref_read.chain_ref_for("run-SQH111")),
    )
    # unmerged: the ref is the work's only anchor; must survive both passes.
    _make_branch(tmp_path, "run-UNM111", "c.txt")
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("run-UNM111"), "agent6/run-UNM111")
    _git(tmp_path, "branch", "-D", "agent6/run-UNM111")
    _manifest(tmp_path, "run-UNM111", base, merged=False)
    # machine chain: no run manifest; never touched, never mentioned.
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("machine-box1"), base)

    assert entry.main(["sessions", "prune"]) == 0
    out = capsys.readouterr().out
    assert not _chain_ref_exists(tmp_path, "run-RCH111")
    assert _chain_ref_exists(tmp_path, "run-SQH111")  # squash needs the flag
    assert _chain_ref_exists(tmp_path, "run-UNM111")
    assert _chain_ref_exists(tmp_path, "machine-box1")
    assert f"deleted {ref_read.chain_ref_for('run-RCH111')}" in out
    assert "machine-box1" not in out
    assert "chain refs: deleted 1, kept 3 (1 machine, 1 squash-merged, 1 unmerged)" in out

    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0
    out = capsys.readouterr().out
    assert not _chain_ref_exists(tmp_path, "run-SQH111")
    assert _chain_ref_exists(tmp_path, "run-UNM111")
    assert _chain_ref_exists(tmp_path, "machine-box1")
    assert "chain refs: deleted 1, kept 2 (1 machine, 1 unmerged)" in out


def test_prune_reaches_chain_refs_with_no_run_branches(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Chain refs are prunable whether or not a run branch survives."""
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")
    # A merged run whose branch is already gone: the chain ref is all that is left.
    _make_branch(tmp_path, "run-NOBR11", "a.txt")
    _git(tmp_path, "merge", "-q", "--no-ff", "-m", "merge", "agent6/run-NOBR11")
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("run-NOBR11"), "agent6/run-NOBR11")
    _git(tmp_path, "branch", "-D", "agent6/run-NOBR11")
    _manifest(tmp_path, "run-NOBR11", base, merged=True)
    assert not _git(tmp_path, "branch", "--list", "agent6/*")

    assert entry.main(["sessions", "prune"]) == 0

    assert not _chain_ref_exists(tmp_path, "run-NOBR11")
    assert f"deleted {ref_read.chain_ref_for('run-NOBR11')}" in capsys.readouterr().out


def test_a_squash_deleted_chain_ref_prints_its_undelete(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A chain ref --delete-squashed deletes prints its undelete sha.

    The flag's help promises an undelete for every deletion.
    """
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")
    _make_branch(tmp_path, "run-SQCH11", "s.txt")
    tip = _git(tmp_path, "rev-parse", "agent6/run-SQCH11")
    _git(tmp_path, "merge", "--squash", "agent6/run-SQCH11")
    _git(tmp_path, "commit", "-q", "-m", "squash")
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("run-SQCH11"), tip)
    _git(tmp_path, "branch", "-D", "agent6/run-SQCH11")
    _manifest(tmp_path, "run-SQCH11", base, merged=True, merged_tip=tip)

    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0

    out = capsys.readouterr().out
    assert not _chain_ref_exists(tmp_path, "run-SQCH11")
    assert f"deleted {ref_read.chain_ref_for('run-SQCH11')} (squash-merged into main)" in out
    assert f"undelete: git update-ref {ref_read.chain_ref_for('run-SQCH11')} {tip[:12]}" in out, out


def test_a_noop_merge_stamp_is_checked_by_the_base_tip_it_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A no-op merge stamp is checked by the base tip it recorded, as a merge commit is.

    A later edit of the same file on the base changes nothing, a reset past it keeps the run, and an
    older record naming no commit is kept too.
    """
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")
    _make_branch(tmp_path, "run-NOOP11", "n.txt")
    (tmp_path / "n.txt").write_text("x\n", encoding="utf-8")  # the same edit, by hand
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "the same edit, by hand")
    held_by = _git(tmp_path, "rev-parse", "HEAD")
    _manifest(tmp_path, "run-NOOP11", base, merged=False)
    assert entry.main(["sessions", "merge", "run-NOOP11"]) == 0
    capsys.readouterr()
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="run-NOOP11"
    )
    stamp = json.loads(layout.manifest_path.read_text(encoding="utf-8"))["merged"]
    assert (stamp["sha"], stamp["into_tip"]) == ("0" * 40, held_by)

    (tmp_path / "n.txt").write_text("y\n", encoding="utf-8")  # the base edits it again
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "edit n again")
    _git(tmp_path, "reset", "-q", "--hard", "HEAD~2")  # main no longer holds either
    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0
    out = capsys.readouterr().out
    assert _branch_exists(tmp_path, "agent6/run-NOOP11")
    assert "main no longer holds its content" in out, out

    _git(tmp_path, "reset", "-q", "--hard", held_by)
    (tmp_path / "n.txt").write_text("y\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "edit n again")
    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0
    assert not _branch_exists(tmp_path, "agent6/run-NOOP11")  # the base still holds it

    _make_branch(tmp_path, "run-OLD11", "o.txt")
    _manifest(tmp_path, "run-OLD11", base, merged=True, merged_sha="0" * 40)  # an older record
    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0
    out = capsys.readouterr().out
    assert _branch_exists(tmp_path, "agent6/run-OLD11")
    assert "the record names no commit to check" in out, out


def test_prune_with_nothing_at_all_says_so(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A repo with neither run branches nor chain refs still answers plainly."""
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")

    assert entry.main(["sessions", "prune"]) == 0
    assert "nothing to prune" in capsys.readouterr().out


def test_remove_reports_a_deletion_failure_instead_of_success(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A deletion failure is rc 1 naming the error; the session dir and its ref stay untouched."""
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    runs = paths.state_dir(repo) / "sessions" / "runs"
    target = runs / "stuck-run-CCCC33"
    target.mkdir(parents=True)
    (target / "logs.jsonl").write_text(
        '{"type": "session.start", "mode": "run"}\n'
        '{"type": "session.stop", "reason": "finish_session", "verification": "passed"}\n',
        encoding="utf-8",
    )
    runs.chmod(0o500)  # the parent refuses the unlink
    try:
        rc = entry.main(["sessions", "remove", "stuck-run"])
    finally:
        runs.chmod(0o700)
    assert rc == 1
    err = capsys.readouterr().err
    assert "could not remove" in err
    assert target.is_dir()  # nothing pretended otherwise


def _fork_with_worktree(
    repo: pathlib.Path, session_id: str, *, merged: bool, record: bool = True
) -> pathlib.Path:
    """A fork session as `create_fork` leaves it.

    A linked worktree of the repo under `[git.worktree].base_dir` and a manifest naming it
    (`record=False`: the worktree of a session whose record `sessions remove` deleted).
    """
    from agent6.app import worktrees
    from agent6.config import model as config_model

    base = _git(repo, "rev-parse", "HEAD")
    worktree = worktrees.child_worktree_root(config_model.Config(), repo, session_id)
    worktree_ops.add_worktree(repo, worktree, base)
    _git(repo, "branch", f"agent6/{session_id}", base)
    worktree_ops.set_ref(repo, ref_read.chain_ref_for(session_id), base)
    if record:
        layout = sessions_layout.SessionLayout(
            state_dir=paths.state_dir(repo), session_id=session_id
        )
        layout.ensure()
        data: dict[str, object] = {
            "version": 0,
            "session_id": session_id,
            "mode": "run",
            "base_sha": base,
            "base_branch": "main",
            "run_branch": f"agent6/{session_id}",
            "user_task": "t",
            "worktree": str(worktree),
        }
        if merged:
            data["merged"] = {"into": "main", "sha": base, "tip": base}
        layout.manifest_path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    return worktree


@pytest.mark.parametrize("delete_squashed", [False, True])
def test_prune_preserves_a_created_fork_at_an_already_reachable_commit(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *,
    delete_squashed: bool,
) -> None:
    """Prune keeps an unstarted fork's branch, chain and worktree when HEAD contains its tip."""
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")
    _manifest(tmp_path, "origin11", base, merged=False)
    source = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="origin11"
    )
    source.logs_path.write_text(
        '{"type": "session.start", "mode": "run"}\n'
        '{"type": "session.stop", "reason": "finish_session"}\n',
        encoding="utf-8",
    )
    source.checkpoint_path(4).write_text(
        loop_snapshot.SessionSnapshot(
            observed=None,
            messages=[{"role": "user", "content": "t"}],
            tool_calls=0,
            next_turn=4,
            root_task_id=None,
            original_task="t",
            verify_command=(),
            head_sha=base,
        ).model_dump_json(),
        encoding="utf-8",
    )
    assert (
        entry.main(["fork", "origin11", "--at-turn", "4", "--no-run", "--session-id", "fresh11"])
        == 0
    )
    capsys.readouterr()
    child = sessions_layout.SessionLayout(state_dir=paths.state_dir(tmp_path), session_id="fresh11")
    worktree = pathlib.Path(json.loads(child.manifest_path.read_text(encoding="utf-8"))["worktree"])
    assert not child.logs_path.exists()

    assert (
        entry.main(["sessions", "prune", *(["--delete-squashed"] if delete_squashed else [])]) == 0
    )

    out = capsys.readouterr().out
    assert _branch_exists(tmp_path, "agent6/fresh11"), out
    assert _chain_ref_exists(tmp_path, "fresh11")
    assert worktree.is_dir()
    assert "kept agent6/fresh11 (unmerged; fork has not started)\n" in out
    assert "kept fresh11's worktree (unmerged)" in out
    assert "deleted agent6/fresh11" not in out
    assert entry.main(["sessions", "show", "fresh11"]) == 0
    shown = capsys.readouterr().out
    assert "created (no events yet)" in shown
    assert "is gone" not in shown


def test_prune_removes_the_worktree_of_a_merged_fork_and_keeps_an_unmerged_one(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Prune removes a merged fork's worktree and git's record of it.

    An unmerged fork's worktree is kept, and prune says so.
    """
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    merged = _fork_with_worktree(tmp_path, "fork-merged11", merged=True)
    kept = _fork_with_worktree(tmp_path, "fork-unmrgd11", merged=False)
    (kept / "wip.txt").write_text("in flight\n", encoding="utf-8")

    assert entry.main(["sessions", "prune"]) == 0
    out = capsys.readouterr().out
    assert not merged.exists()
    assert (kept / "wip.txt").read_text(encoding="utf-8") == "in flight\n"
    listed = _git(tmp_path, "worktree", "list", "--porcelain")
    assert str(merged) not in listed
    assert str(kept) in listed
    assert "removed fork-merged11's worktree (merged)" in out
    assert "kept fork-unmrgd11's worktree (unmerged)" in out


def test_prune_leaves_a_worktree_no_manifest_records_alone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only a worktree a session manifest records is agent6's to remove."""
    from agent6.app import worktrees
    from agent6.config import model as config_model

    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    foreign = worktrees.child_worktree_root(config_model.Config(), tmp_path, "my-experiment")
    worktree_ops.add_worktree(tmp_path, foreign, _git(tmp_path, "rev-parse", "HEAD"))
    (foreign / "draft.txt").write_text("uncommitted\n", encoding="utf-8")
    forgotten = _fork_with_worktree(tmp_path, "fork-forgot11", merged=False, record=False)
    (forgotten / "wip.txt").write_text("in flight\n", encoding="utf-8")

    assert entry.main(["sessions", "prune"]) == 0
    out = capsys.readouterr().out
    assert (foreign / "draft.txt").read_text(encoding="utf-8") == "uncommitted\n"
    assert (forgotten / "wip.txt").read_text(encoding="utf-8") == "in flight\n"
    listed = _git(tmp_path, "worktree", "list", "--porcelain")
    assert str(foreign) in listed and str(forgotten) in listed
    assert "my-experiment" not in out and "fork-forgot11's worktree" not in out


def test_remove_removes_the_worktree_its_manifest_records(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions remove <fork>` removes the worktree with the record, and says so.

    The note sits beside the chain ref's, which must not overwrite it.
    """
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    worktree = _fork_with_worktree(tmp_path, "fork-gone11", merged=False)
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("fork-gone11"), "HEAD")

    assert entry.main(["sessions", "remove", "fork-gone11"]) == 0
    out = capsys.readouterr().out
    assert not worktree.exists()
    assert str(worktree) not in _git(tmp_path, "worktree", "list", "--porcelain")
    assert "removed fork-gone11, its worktree and its chain ref" in out
    assert "branch agent6/fork-gone11 kept" in out


def _record(
    repo: pathlib.Path, session_id: str, worktree: pathlib.Path, *, merged: bool
) -> pathlib.Path:
    """A session manifest naming *worktree* (an `/undo` fork's shares its source's)."""
    base = _git(repo, "rev-parse", "HEAD")
    worktree_ops.set_ref(repo, ref_read.chain_ref_for(session_id), base)
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id=session_id)
    layout.ensure()
    data: dict[str, object] = {
        "version": 0,
        "session_id": session_id,
        "mode": "run",
        "base_sha": base,
        "base_branch": "main",
        "run_branch": f"agent6/{session_id}",
        "user_task": "t",
        "worktree": str(worktree),
    }
    if merged:
        data["merged"] = {"into": "main", "sha": base, "tip": base}
    layout.manifest_path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    return layout.session_dir


def test_a_worktree_stays_while_any_session_naming_it_still_needs_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A worktree stays while any manifest naming it still needs it.

    A merged fork with an unmerged /undo child, one resumed past its stamp, or one still live keeps
    it.
    """
    import os

    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    shared = _fork_with_worktree(tmp_path, "fork-parent11", merged=True)
    _record(tmp_path, "fork-child011", shared, merged=False)
    (shared / "wip.txt").write_text("child's\n", encoding="utf-8")
    moved = _fork_with_worktree(tmp_path, "fork-moved011", merged=True)
    (moved / "later.txt").write_text("after the merge\n", encoding="utf-8")
    base = _git(tmp_path, "rev-parse", "HEAD")
    after = _git(tmp_path, "commit-tree", f"{base}^{{tree}}", "-p", base, "-m", "a later execution")
    _git(tmp_path, "update-ref", "refs/heads/agent6/fork-moved011", after)
    live = _fork_with_worktree(tmp_path, "fork-live0011", merged=True)
    process.write_worker_pid(
        sessions_layout.SessionLayout(
            state_dir=paths.state_dir(tmp_path), session_id="fork-live0011"
        ).session_dir,
        os.getpid(),
    )

    assert entry.main(["sessions", "prune"]) == 0
    out = capsys.readouterr().out
    assert (shared / "wip.txt").exists() and (moved / "later.txt").exists() and live.exists()
    assert "kept fork-child011's worktree (unmerged)" in out
    assert "kept fork-parent11's worktree (shared with fork-child011)" in out
    assert "kept fork-moved011's worktree (unmerged)" in out
    assert "kept fork-live0011's worktree (live)" in out

    _git(tmp_path, "update-ref", ref_read.chain_ref_for("fork-parent11"), "HEAD")
    assert entry.main(["sessions", "remove", "fork-parent11"]) == 0
    out = capsys.readouterr().out
    assert (shared / "wip.txt").exists()
    assert "removed fork-parent11 and its chain ref" in out
    assert "its worktree stays: fork-child011 still names it" in out


def test_removing_a_worktree_deletes_only_its_checkout_lock(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Removing a worktree deletes only its checkout lock in the repository's state dir."""
    from agent6.sessions import lock as sessions_lock

    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    merged = _fork_with_worktree(tmp_path, "fork-merged11", merged=True)
    state = paths.state_dir(tmp_path)
    assert paths.state_dir(merged) == state
    lock = sessions_lock.checkout_lock_path(state, merged)
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("fork-merged11\n", encoding="utf-8")
    planted = state / "sessions" / "runs" / "planted-run-AAAA11"
    planted.mkdir(parents=True)
    (planted / "manifest.json").write_text('{"session_id": "planted-run-AAAA11"}', encoding="utf-8")

    assert entry.main(["sessions", "prune"]) == 0
    out = capsys.readouterr().out
    assert not merged.exists()
    assert not lock.exists()
    assert (planted / "manifest.json").is_file()
    assert "removed fork-merged11's worktree (merged)" in out


def test_prune_keeps_a_merged_worktree_that_holds_uncommitted_work(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Prune keeps a merged worktree that holds uncommitted work, as `git worktree remove` would."""
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    merged = _fork_with_worktree(tmp_path, "fork-dirty111", merged=True)
    (merged / "README.md").write_text("edited, never committed\n", encoding="utf-8")
    (merged / "notes.md").write_text("hours of untracked notes\n", encoding="utf-8")

    assert entry.main(["sessions", "prune"]) == 0

    out = capsys.readouterr().out
    assert merged.is_dir(), "a dirty worktree was deleted"
    assert (merged / "notes.md").exists()
    assert "no commit has" in out


def test_remove_removes_a_record_whose_worktree_is_already_gone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`remove` removes a record whose worktree is already gone.

    The dirt probe runs git with cwd=worktree, so a missing directory must not raise first.
    """
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    worktree = _fork_with_worktree(tmp_path, "fork-swept11", merged=True)
    _git(tmp_path, "worktree", "remove", "--force", str(worktree))
    assert not worktree.exists()

    assert entry.main(["sessions", "remove", "fork-swept11"]) == 0

    assert "removed fork-swept11" in capsys.readouterr().out
    assert not (paths.state_dir(tmp_path) / "sessions" / "runs" / "fork-swept11").exists()


def test_remove_refuses_a_fork_whose_worktree_holds_work_no_commit_has(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`remove` keeps the record that names a fork with uncommitted work."""
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    worktree = _fork_with_worktree(tmp_path, "fork-hold111", merged=True)
    (worktree / "notes.md").write_text("hours of untracked notes\n", encoding="utf-8")

    assert entry.main(["sessions", "remove", "fork-hold111"]) == 2

    err = capsys.readouterr().err
    assert "notes.md" in err and str(worktree) in err
    assert (worktree / "notes.md").exists()
    assert (paths.state_dir(tmp_path) / "sessions" / "runs" / "fork-hold111").is_dir()


def test_prune_removes_a_worktree_whose_content_the_run_committed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Prune removes a worktree whose uncommitted-looking content the run committed to the chain.

    A fork's worktree stays detached at its fork point, so `git status` there reports the merged
    run.
    """
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    worktree = _fork_with_worktree(tmp_path, "fork-merged11", merged=True)
    # The run's own work: in the worktree, and committed on its chain.
    (worktree / "README.md").write_text("the run's edit\n", encoding="utf-8")
    (worktree / "new.md").write_text("added by the run\n", encoding="utf-8")
    base = _git(tmp_path, "rev-parse", "HEAD")
    tip = merge_ops.chain_commit(
        worktree,
        "the run's commit",
        ref=ref_read.chain_ref_for("fork-merged11"),
        fallback_parent=base,
        identity=git_read.CommitIdentity(name="t", email="t@t"),
    )
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="fork-merged11"
    )
    data = json.loads(layout.manifest_path.read_text(encoding="utf-8"))
    data["merged"] = {"into": "main", "sha": "0" * 40, "tip": tip}
    layout.manifest_path.write_text(json.dumps(data) + "\n", encoding="utf-8")

    assert entry.main(["sessions", "prune"]) == 0

    out = capsys.readouterr().out
    assert not worktree.exists(), "a worktree holding only committed work was kept"
    assert "removed fork-merged11's worktree (merged)" in out


def test_delete_squashed_keeps_a_chain_ref_whose_base_is_gone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--delete-squashed keeps a chain ref whose base is gone.

    The stamp is evidence only while the base holds the content.
    """
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "branch", "feature")
    _make_branch(tmp_path, "gonebase1", "a.txt")
    tip = _git(tmp_path, "rev-parse", "agent6/gonebase1")
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("gonebase1"), tip)
    _git(tmp_path, "branch", "-D", "agent6/gonebase1")  # the squash-merge shape
    _manifest(tmp_path, "gonebase1", base, merged=True, merged_tip=tip)
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="gonebase1"
    )
    data = json.loads(layout.manifest_path.read_text(encoding="utf-8"))
    data["merged"]["into"] = "feature"
    layout.manifest_path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    _git(tmp_path, "branch", "-D", "feature")  # the base the stamp names is gone

    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0

    out = capsys.readouterr().out
    assert _git(
        tmp_path, "rev-parse", "--verify", "--quiet", ref_read.chain_ref_for("gonebase1")
    ), "the run's only anchor was deleted over a base that no longer exists"
    assert "deleted refs/agent6" not in out
    # The count says why it stayed: "squash-merged" invites the flag the operator just ran.
    assert "1 base feature is gone" in out


def test_delete_squashed_keeps_a_branch_whose_merge_commit_the_base_lost(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--delete-squashed keeps a branch whose squash commit the base reset away."""
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")
    _make_branch(tmp_path, "lost22", "l.txt")
    _git(tmp_path, "merge", "--squash", "agent6/lost22")
    _git(tmp_path, "commit", "-q", "-m", "squash lost22")
    squash = _git(tmp_path, "rev-parse", "HEAD")
    _manifest(tmp_path, "lost22", base, merged=True, merged_sha=squash)
    _git(tmp_path, "reset", "-q", "--hard", base)

    rc = entry.main(["sessions", "prune", "--delete-squashed"])
    text = capsys.readouterr().out
    assert rc == 0
    assert _branch_exists(tmp_path, "agent6/lost22")
    assert (
        f"kept agent6/lost22 (squash-merged into main at {squash[:12]}, but main no longer"
        " holds the merge commit" in text
    )


def test_delete_squashed_counts_a_chain_ref_whose_merge_commit_the_base_lost_by_reason(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A chain ref kept because the base lost its merge commit is counted under that reason."""
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")
    _make_branch(tmp_path, "reflost1", "r.txt")
    tip = _git(tmp_path, "rev-parse", "agent6/reflost1")
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("reflost1"), tip)
    _git(tmp_path, "branch", "-D", "agent6/reflost1")
    _git(tmp_path, "merge", "--squash", tip)
    _git(tmp_path, "commit", "-q", "-m", "squash reflost1")
    _manifest(
        tmp_path,
        "reflost1",
        base,
        merged=True,
        merged_tip=tip,
        merged_sha=_git(tmp_path, "rev-parse", "HEAD"),
    )
    _git(tmp_path, "reset", "-q", "--hard", base)

    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0
    out = capsys.readouterr().out
    assert _git(tmp_path, "rev-parse", "--verify", "--quiet", ref_read.chain_ref_for("reflost1"))
    assert "1 main no longer holds the merge commit" in out
    assert "1 squash-merged" not in out


def test_remove_says_why_a_worktree_it_could_not_remove_stays(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`remove` says why a worktree it could not remove stays, in the same words prune uses."""
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    wt = _fork_with_worktree(tmp_path, "fork-stuck001", merged=True)
    wt.chmod(0o500)  # clean, and no file in it will unlink
    try:
        assert entry.main(["sessions", "remove", "fork-stuck001"]) == 0
    finally:
        wt.chmod(0o700)
    out = capsys.readouterr().out
    assert wt.is_dir()
    assert (
        "its worktree stays: it could not be removed: not a linked worktree of this"
        " repository, or a file in it would not delete" in out
    )


def test_prune_names_a_chain_ref_that_advanced_since_its_squash_merge(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A chain ref that advanced since its squash merge is counted as such, not as squash-merged."""
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")
    _make_branch(tmp_path, "moved1", "m.txt")
    tip = _git(tmp_path, "rev-parse", "agent6/moved1")
    later = _git(tmp_path, "commit-tree", f"{tip}^{{tree}}", "-p", tip, "-m", "a later execution")
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("moved1"), later)
    _git(tmp_path, "branch", "-D", "agent6/moved1")
    _git(tmp_path, "merge", "--squash", tip)
    _git(tmp_path, "commit", "-q", "-m", "squash moved1")
    _manifest(
        tmp_path,
        "moved1",
        base,
        merged=True,
        merged_tip=tip,
        merged_sha=_git(tmp_path, "rev-parse", "HEAD"),
    )

    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0
    out = capsys.readouterr().out
    assert _git(tmp_path, "rev-parse", "--verify", "--quiet", ref_read.chain_ref_for("moved1"))
    assert "1 advanced since the merge" in out
    assert "squash-merged" not in out


def test_delete_squashed_names_a_chain_ref_whose_merge_tip_was_never_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A chain ref whose merge tip was never recorded is named as such, with or without the flag."""
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")
    _make_branch(tmp_path, "notip1", "n.txt")
    tip = _git(tmp_path, "rev-parse", "agent6/notip1")
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("notip1"), tip)
    _git(tmp_path, "branch", "-D", "agent6/notip1")
    _git(tmp_path, "merge", "--squash", tip)
    _git(tmp_path, "commit", "-q", "-m", "squash notip1")
    _manifest(tmp_path, "notip1", base, merged=True, merged_sha=_git(tmp_path, "rev-parse", "HEAD"))
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(tmp_path), session_id="notip1")
    data = json.loads(layout.manifest_path.read_text(encoding="utf-8"))
    data["merged"]["tip"] = ""
    layout.manifest_path.write_text(json.dumps(data) + "\n", encoding="utf-8")

    for argv in (["sessions", "prune"], ["sessions", "prune", "--delete-squashed"]):
        assert entry.main(argv) == 0
        out = capsys.readouterr().out
        assert _git(tmp_path, "rev-parse", "--verify", "--quiet", ref_read.chain_ref_for("notip1"))
        assert "1 no merge tip was recorded" in out, argv
        assert "advanced" not in out and "squash-merged" not in out, argv


def test_prune_confirms_a_forked_plans_branch_across_buckets(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Prune confirms a forked plan's branch, which lives in plans/, across buckets."""
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")
    _make_branch(tmp_path, "brave-oak-AAAAAA", "p.txt")
    tip = _git(tmp_path, "rev-parse", "agent6/brave-oak-AAAAAA")
    _git(tmp_path, "merge", "--squash", "agent6/brave-oak-AAAAAA")
    _git(tmp_path, "commit", "-q", "-m", "squash the plan")
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="brave-oak-AAAAAA", subdir="plans"
    )
    layout.ensure()
    layout.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "brave-oak-AAAAAA",
                "mode": "plan",
                "base_sha": base,
                "base_branch": "main",
                "run_branch": "agent6/brave-oak-AAAAAA",
                "user_task": "t",
                "merged": {"into": "main", "sha": _git(tmp_path, "rev-parse", "HEAD"), "tip": tip},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0
    assert "deleted agent6/brave-oak-AAAAAA (squash-merged into main)" in capsys.readouterr().out
    assert not _branch_exists(tmp_path, "agent6/brave-oak-AAAAAA")


def test_prune_keeps_a_live_runs_branch_whatever_its_stamp_says(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Prune keeps a live run's branch whatever its stamp says.

    Both halves classify through one decision.
    """
    import os

    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base = _git(tmp_path, "rev-parse", "HEAD")
    _make_branch(tmp_path, "live1", "l.txt")
    tip = _git(tmp_path, "rev-parse", "agent6/live1")
    _git(tmp_path, "merge", "--squash", "agent6/live1")
    _git(tmp_path, "commit", "-q", "-m", "squash live1")
    _manifest(
        tmp_path,
        "live1",
        base,
        merged=True,
        merged_tip=tip,
        merged_sha=_git(tmp_path, "rev-parse", "HEAD"),
    )
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(tmp_path), session_id="live1")
    process.write_worker_pid(layout.session_dir, os.getpid())

    _make_branch(tmp_path, "live2", "m.txt")
    _git(tmp_path, "merge", "--no-ff", "-q", "-m", "merge live2", "agent6/live2")
    _manifest(tmp_path, "live2", base, merged=True, merged_sha=_git(tmp_path, "rev-parse", "HEAD"))
    live2 = sessions_layout.SessionLayout(state_dir=paths.state_dir(tmp_path), session_id="live2")
    process.write_worker_pid(live2.session_dir, os.getpid())
    live2.manifest_path.write_text("{", encoding="utf-8")  # torn: its liveness still counts

    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0
    out = capsys.readouterr().out
    assert _branch_exists(tmp_path, "agent6/live1") and _branch_exists(tmp_path, "agent6/live2")
    assert "kept agent6/live1 (live)" in out and "kept agent6/live2 (live)" in out
    assert "2 live" in out


def test_prune_counts_a_branch_without_a_record_apart_from_the_unmerged(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A squash-merged run whose record is gone is counted as one without a record.

    Nothing can confirm the squash any more, so it is not an unmerged branch either.
    """
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    _make_branch(tmp_path, "norec11", "n.txt")
    _git(tmp_path, "merge", "--squash", "agent6/norec11")
    _git(tmp_path, "commit", "-q", "-m", "squash norec11")

    assert entry.main(["sessions", "prune"]) == 0

    out = capsys.readouterr().out
    assert "kept agent6/norec11 (no session record)\n" in out
    assert "kept 1 (0 merged, 0 unmerged, 1 without a record)" in out


def _repo_with_base(repo: pathlib.Path) -> str:
    """Init a repo on main with one commit; return its sha."""
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    return _git(repo, "rev-parse", "HEAD")


def _recorded_merge(repo: pathlib.Path, session_id: str) -> dict[str, str] | None:
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id=session_id)
    return json.loads(layout.manifest_path.read_text(encoding="utf-8")).get("merged")


def test_prune_records_a_manual_merge(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run whose base already holds its content is recorded as merged, then pruned as one.

    A squash or a cherry-pick by hand left no record: the run read unmerged on every listing
    and prune kept its branch and chain ref for good. A run the base holds part of, or
    changed another way, stays unmerged.
    """
    monkeypatch.chdir(tmp_path)
    base = _repo_with_base(tmp_path)
    _make_branch(tmp_path, "pick11", "p.txt")
    pick_tip = _git(tmp_path, "rev-parse", "agent6/pick11")
    # Squashed onto main by hand; the branch holds it.
    _make_branch(tmp_path, "hand11", "h.txt")
    _git(tmp_path, "merge", "--squash", "agent6/hand11")
    _git(tmp_path, "commit", "-q", "-m", "hand11, by hand")
    _manifest(tmp_path, "hand11", base, merged=False)
    hand_tip = _git(tmp_path, "rev-parse", "agent6/hand11")
    # Cherry-picked onto the moved main; only the chain ref holds it.
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("pick11"), pick_tip)
    _git(tmp_path, "branch", "-D", "agent6/pick11")
    _git(tmp_path, "cherry-pick", pick_tip)
    assert _git(tmp_path, "rev-parse", "HEAD") != pick_tip
    _manifest(tmp_path, "pick11", base, merged=False)
    # Two files, one of them taken by hand.
    _make_branch(tmp_path, "part11", "one.txt")
    _git(tmp_path, "checkout", "-q", "agent6/part11")
    (tmp_path / "two.txt").write_text("x\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "part11 two")
    _git(tmp_path, "checkout", "-q", "main")
    (tmp_path / "one.txt").write_text("x\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "one, by hand")
    _manifest(tmp_path, "part11", base, merged=False)
    # The same file, written another way on main.
    _make_branch(tmp_path, "diff11", "d.txt")
    (tmp_path / "d.txt").write_text("another way\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "d, another way")
    _manifest(tmp_path, "diff11", base, merged=False)
    main_tip = _git(tmp_path, "rev-parse", "main")

    assert entry.main(["sessions", "prune"]) == 0
    out = capsys.readouterr().out
    assert (
        "[agent6] agent6/hand11: main already has its content; recorded as merged into main" in out
    ), out
    pick_ref = ref_read.chain_ref_for("pick11")
    assert f"[agent6] {pick_ref}: main already has its content; recorded as merged" in out
    assert _recorded_merge(tmp_path, "hand11") == {
        "into": "main",
        "sha": "0" * 40,
        "tip": hand_tip,
        "into_tip": main_tip,
        "via": "",
        "method": None,
        "target_before": main_tip,
        "ts": _recorded_merge(tmp_path, "hand11")["ts"],  # pyrefly: ignore[unsupported-operation]
    }
    assert _recorded_merge(tmp_path, "part11") is None
    assert _recorded_merge(tmp_path, "diff11") is None
    # Recorded, the two fall under the squash rule: kept until the flag asks.
    assert _branch_exists(tmp_path, "agent6/hand11") and _chain_ref_exists(tmp_path, "pick11")
    assert "kept agent6/hand11 (squash-merged into main, unreachable" in out
    assert "kept 3 (1 merged, 2 unmerged)" in out
    assert "chain refs: deleted 0, kept 1 (1 squash-merged)" in out

    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0
    out = capsys.readouterr().out
    assert not _branch_exists(tmp_path, "agent6/hand11")
    assert not _chain_ref_exists(tmp_path, "pick11")
    assert _branch_exists(tmp_path, "agent6/part11") and _branch_exists(tmp_path, "agent6/diff11")
    assert "recorded as merged" not in out  # the record is written once


def test_prune_checks_the_checked_out_branch_when_the_runs_base_is_gone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run cut from a branch since deleted is recorded against the checked-out branch.

    Its work reached main through the branch it was cut from, which was then deleted.
    """
    monkeypatch.chdir(tmp_path)
    base = _repo_with_base(tmp_path)
    _make_branch(tmp_path, "gone11", "g.txt")
    _git(tmp_path, "merge", "--squash", "agent6/gone11")
    _git(tmp_path, "commit", "-q", "-m", "gone11, through its feature branch")
    _manifest(tmp_path, "gone11", base, merged=False)
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(tmp_path), session_id="gone11")
    data = json.loads(layout.manifest_path.read_text(encoding="utf-8"))
    layout.manifest_path.write_text(json.dumps({**data, "base_branch": "feature"}) + "\n")

    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0
    out = capsys.readouterr().out
    assert "agent6/gone11: main already has its content; recorded as merged into main" in out
    merged = _recorded_merge(tmp_path, "gone11")
    assert merged is not None and merged["into"] == "main"
    assert not _branch_exists(tmp_path, "agent6/gone11")


def test_delete_squashed_follows_the_content_through_a_rewritten_base(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A recorded squash is proven by the base's content when a rewrite replaced its commit.

    A reword, a rebase or a signing pass gave the merge commit a new sha: the record named a
    commit the base no longer held, and prune kept every merged run for good.
    """
    monkeypatch.chdir(tmp_path)
    base = _repo_with_base(tmp_path)
    _make_branch(tmp_path, "sign11", "s.txt")
    _git(tmp_path, "merge", "--squash", "agent6/sign11")
    _git(tmp_path, "commit", "-q", "-m", "squash sign11")
    squash = _git(tmp_path, "rev-parse", "HEAD")
    _manifest(tmp_path, "sign11", base, merged=True, merged_sha=squash)
    _git(tmp_path, "commit", "-q", "--amend", "-m", "squash sign11, reworded")
    assert _git(tmp_path, "rev-parse", "HEAD") != squash

    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0
    out = capsys.readouterr().out
    assert not _branch_exists(tmp_path, "agent6/sign11"), out
    assert "deleted agent6/sign11 (squash-merged into main)" in out


@pytest.mark.parametrize("how", ["squash", "fast-forward"])
def test_a_pruned_child_reads_merged_in_its_parents_roster(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    how: str,
) -> None:
    """`prune` recorded the merge and deleted the ref; the roster kept `retained` and the ref."""
    monkeypatch.chdir(tmp_path)
    base = _repo_with_base(tmp_path)
    sid = "atlas-p1-l1"
    ref = ref_read.chain_ref_for(sid)
    _make_branch(tmp_path, "work", "w.txt")
    _git(tmp_path, "update-ref", ref, "agent6/work")
    _git(tmp_path, "branch", "-D", "agent6/work")
    for session_id in ("atlas", sid):
        _manifest(tmp_path, session_id, base, merged=False)
        layout = sessions_layout.SessionLayout(paths.state_dir(tmp_path), session_id)
        data = json.loads(layout.manifest_path.read_text(encoding="utf-8"))
        data |= {"git_control": "model", "run_branch": None}
        if session_id == sid:
            data["parallel"] = {"group": "atlas-p1", "number": 1, "parent": "atlas"}
        layout.manifest_path.write_text(json.dumps(data) + "\n", encoding="utf-8")
        layout.logs_path.write_text(
            '{"type":"session.start","mode":"run","user_task":"t"}\n'
            '{"type":"session.stop","reason":"finish_session","verification":"passed"}\n',
            encoding="utf-8",
        )
    parent = sessions_layout.SessionLayout(paths.state_dir(tmp_path), "atlas").session_dir
    child = child_dispatch.ChildRecord(
        session_id=sid,
        number=1,
        task="t",
        end=child_records.ChildEnd("finished", ref=ref, commits=1),
        merge=child_records.ChildMerge("retained"),
    )
    record = child_dispatch.DispatchRecord(
        identity="atlas-p1",
        source="model",
        owner="exec-1",
        turn=1,
        base=base,
        children=(child,),
        state="complete",
    )
    child_dispatch.write_record(parent, record, now=1.0)
    written = child_dispatch.record_path(parent, "atlas-p1").read_bytes()

    def shown() -> list[str]:
        capsys.readouterr()
        pages: list[str] = []
        rosters = (
            ["sessions", "list", "--children"],
            ["sessions", "show", "atlas"],
            ["attach", "atlas"],
        )
        for argv in rosters:
            assert entry.main(argv) == 0
            pages.append(capsys.readouterr().out)
        return pages

    for page in shown():
        assert "passed · retained" in page and f"ref: {ref}" in page
    if how == "squash":
        _git(tmp_path, "merge", "--squash", ref)
        _git(tmp_path, "commit", "-q", "-m", "the child's work")
    else:
        _git(tmp_path, "merge", "--ff-only", ref)
    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0
    assert not _chain_ref_exists(tmp_path, sid)
    for page in shown():
        assert "passed · merged into main" in page
        assert "retained" not in page and "ref:" not in page
    assert child_dispatch.record_path(parent, "atlas-p1").read_bytes() == written
