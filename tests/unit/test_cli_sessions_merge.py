# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for `agent6 sessions merge` and `agent6 sessions commits`."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess

import pytest

from agent6 import child_records, paths
from agent6.app import merge, role_providers
from agent6.providers import provider_calls
from agent6.sessions import event_log, process
from agent6.sessions import layout as sessions_layout
from agent6.ui.cli import entry
from agent6.vcs.git import merge_ops, ref_read, status_read, tree_read
from tests.unit import test_child_tree_cleanup as cleanup


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _setup_run(
    tmp_path: pathlib.Path,
    session_id: str,
    *,
    commits: list[tuple[str, str, str]],
    run_branch: str | None = "<auto>",
) -> str:
    """Init a repo with agent6/<session_id> cut off main and the run manifest written.

    Each commit is a (name, content, message) triple; the checkout returns to main. Returns the base
    sha.
    """
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base_sha = _git(tmp_path, "rev-parse", "HEAD")
    branch = f"agent6/{session_id}"
    _git(tmp_path, "checkout", "-q", "-b", branch)
    for name, content, msg in commits:
        (tmp_path / name).write_text(content, encoding="utf-8")
        _git(tmp_path, "add", "-A")
        _git(tmp_path, "commit", "-q", "-m", msg)
    _git(tmp_path, "checkout", "-q", "main")
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id=session_id
    )
    layout.ensure()
    recorded_branch = branch if run_branch == "<auto>" else run_branch
    layout.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": session_id,
                "base_sha": base_sha,
                "base_branch": "main",
                "run_branch": recorded_branch,
                "user_task": "implement the thing",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return base_sha


def test_merge_follows_the_chain_when_the_branch_stopped_tracking_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The chain is the run's record and the branch a view of it, so a merge follows the chain.

    An operator's commit on the run branch takes it off the chain; every later chain commit goes on
    the chain alone.
    """
    monkeypatch.chdir(tmp_path)
    base = _setup_run(tmp_path, "frozen-branch1", commits=[("a.txt", "one\n", "turn 1")])
    chain = ref_read.chain_ref_for("frozen-branch1")
    _git(tmp_path, "update-ref", chain, "agent6/frozen-branch1")
    # The operator's own commit moves the branch off the chain.
    _git(tmp_path, "checkout", "-q", "agent6/frozen-branch1")
    (tmp_path / "theirs.txt").write_text("the operator's\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "operator work")
    _git(tmp_path, "checkout", "-q", "main")
    # The run keeps committing on the chain, which the branch stopped covering.
    tree = _git(tmp_path, "rev-parse", f"{chain}^{{tree}}")
    later = subprocess.run(
        ["git", "-C", str(tmp_path), "commit-tree", tree, "-p", chain, "-m", "turn 2"],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t"},
    ).stdout.strip()
    _git(tmp_path, "update-ref", chain, later)

    assert entry.main(["sessions", "merge", "frozen-branch1"]) == 0

    out = capsys.readouterr().out
    assert chain in out, out
    assert _git(tmp_path, "log", "--format=%s", "main").splitlines()[0] != "operator work"
    merged = _git(tmp_path, "rev-parse", "main")
    assert _git(tmp_path, "rev-list", "--count", f"{base}..{merged}") == "1"
    assert (tmp_path / "a.txt").name in _git(tmp_path, "show", "--name-only", "--format=", merged)


def test_commits_follows_the_chain_when_the_visible_branch_diverged(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Commits lists the chain when the visible branch diverged, not a pruned branch."""
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "frozen-commits1", commits=[("a.txt", "one\n", "agent6 turn 1")])
    chain = ref_read.chain_ref_for("frozen-commits1")
    _git(tmp_path, "update-ref", chain, "agent6/frozen-commits1")
    _git(tmp_path, "checkout", "-q", "agent6/frozen-commits1")
    (tmp_path / "theirs.txt").write_text("the operator's\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "operator work")
    _git(tmp_path, "checkout", "-q", "main")
    tree = _git(tmp_path, "rev-parse", f"{chain}^{{tree}}")
    later = _git(tmp_path, "commit-tree", tree, "-p", chain, "-m", "agent6 turn 2")
    _git(tmp_path, "update-ref", chain, later)

    assert entry.main(["sessions", "commits", "frozen-commits1"]) == 0

    captured = capsys.readouterr()
    assert "agent6 turn 1" in captured.out and "agent6 turn 2" in captured.out
    assert "is gone" not in captured.out
    assert chain in captured.err


def test_a_fork_of_a_squash_merged_run_merges_only_its_own_work(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """After the parent squash-merges, the fork's merge adds only the fork's line.

    git relates the squash to nothing, so the commit before A would conflict on the file both sides
    added.
    """
    monkeypatch.chdir(tmp_path)
    guarded = "def f(x):\n    if not x:\n        return 0\n    return 1\n"
    base = _setup_run(tmp_path, "parent-run1", commits=[("f.py", guarded, "guard")])
    parent_tip = _git(tmp_path, "rev-parse", "agent6/parent-run1")
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("parent-run1"), parent_tip)
    assert entry.main(["sessions", "merge", "parent-run1"]) == 0
    # The fork continues the parent's chain past its merged tip.
    _git(tmp_path, "checkout", "-q", "-b", "agent6/fork-run1", "agent6/parent-run1")
    documented = guarded.replace("def f(x):\n", 'def f(x):\n    """Zero for empty."""\n')
    (tmp_path / "f.py").write_text(documented, encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "docstring")
    _git(tmp_path, "checkout", "-q", "main")
    fork_tip = _git(tmp_path, "rev-parse", "agent6/fork-run1")
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("fork-run1"), fork_tip)
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="fork-run1"
    )
    layout.ensure()
    layout.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "fork-run1",
                "base_sha": base,
                "base_branch": "main",
                "run_branch": "agent6/fork-run1",
                "user_task": "add the docstring",
                "forked_from_session_id": "parent-run1",
                "forked_from_turn": 3,
                "forked_from_sha": parent_tip,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    assert entry.main(["sessions", "merge", "fork-run1"]) == 0, capsys.readouterr().out

    merged_file = _git(tmp_path, "show", "main:f.py")
    assert '"""Zero for empty."""' in merged_file and "return 0" in merged_file
    assert _git(tmp_path, "rev-list", "--count", f"{base}..main") == "2"
    # The message names the fork's own step; the parent already merged its own step.
    assert _git(tmp_path, "log", "-1", "--format=%B", "main").splitlines() == [
        "add the docstring",
        "",
        "- docstring",
    ]


def test_runs_merge_squash_is_one_commit_and_records_manifest(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    base = _setup_run(
        tmp_path,
        "run-AAAA11",
        commits=[
            ("a.txt", "a\n", "agent6 turn 1: add a"),
            ("b.txt", "b\n", "agent6 turn 2: add b"),
        ],
    )
    rc = entry.main(["sessions", "merge", "run-AAAA11", "--method", "squash"])
    assert rc == 0
    assert (tmp_path / "a.txt").exists() and (tmp_path / "b.txt").exists()
    # exactly one new commit on main (the squash), not the two per-turn commits
    assert _git(tmp_path, "rev-list", "--count", f"{base}..main") == "1"
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="run-AAAA11"
    )
    m = json.loads(layout.manifest_path.read_text(encoding="utf-8"))
    assert m["merged"]["into"] == "main"
    assert m["merged"]["sha"]


def test_a_resumed_runs_squash_names_the_task_and_its_continuation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The squash subject is the run's task; the latest steer follows as a `continued:` line.

    The step bullets stay beneath it when the run left no finish summary.
    """
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-CONT01", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="run-CONT01"
    )
    recorded = json.loads(layout.manifest_path.read_text(encoding="utf-8"))
    recorded["continued_task"] = "do more"
    layout.manifest_path.write_text(json.dumps(recorded) + "\n", encoding="utf-8")
    assert entry.main(["sessions", "merge", "run-CONT01", "--method", "squash"]) == 0
    message = _git(tmp_path, "log", "-1", "--format=%B", "main")
    assert message.splitlines()[0] == "implement the thing"
    assert "continued: do more" in message
    assert "- add a" in message, "the step bullets stay beside the continuation"


def test_runs_merge_with_no_id_names_the_live_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A merge with no id refused "run '' is still live" instead of naming the run it chose."""
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-LIVE12", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="run-LIVE12"
    )
    process.write_worker_pid(layout.session_dir, os.getpid())

    assert entry.main(["sessions", "merge"]) == 2
    assert "run 'run-LIVE12' is still live" in capsys.readouterr().err


def test_runs_merge_refuses_while_the_worker_is_alive(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions merge` refuses while the worker is alive; a stale pid restores the merge.

    A merge switches the shared checkout to the base branch, where the worker's next auto-commit
    would merge unfinished work; every other guard passes on a run's clean tree.
    """
    monkeypatch.chdir(tmp_path)
    base = _setup_run(tmp_path, "run-LIVE11", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="run-LIVE11"
    )
    # this test process = a live worker
    process.write_worker_pid(layout.session_dir, os.getpid())

    rc = entry.main(["sessions", "merge", "run-LIVE11"])
    assert rc == 2
    assert "still live" in capsys.readouterr().err
    assert _git(tmp_path, "rev-list", "--count", f"{base}..main") == "0"  # nothing merged

    # dead pid -> a finished/crashed run merges
    process.write_worker_pid(layout.session_dir, 999_999_999)
    rc = entry.main(["sessions", "merge", "run-LIVE11"])
    assert rc == 0
    assert _git(tmp_path, "rev-list", "--count", f"{base}..main") == "1"


def test_show_offers_no_merge_while_the_worker_is_alive(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions show` named the merge command of a live session, which refuses the merge."""
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-LIVE13", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "run-LIVE13"
    row = "changes:    agent6/run-LIVE13 → merges into main"

    process.write_worker_pid(session_dir, os.getpid())
    assert entry.main(["sessions", "show", "run-LIVE13"]) == 0
    assert f"{row}\n" in capsys.readouterr().out

    process.write_worker_pid(session_dir, 999_999_999)
    assert entry.main(["sessions", "show", "run-LIVE13"]) == 0
    assert f"{row}; merge with: agent6 sessions merge run-LIVE13\n" in capsys.readouterr().out


def test_runs_merge_method_merge_keeps_history(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-MERG11", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    rc = entry.main(["sessions", "merge", "run-MERG11", "--method", "merge"])
    assert rc == 0
    assert (tmp_path / "a.txt").exists()  # main holds the work
    log = _git(tmp_path, "log", "--oneline")
    assert "agent6 turn 1: add a" in log  # --no-ff keeps the per-turn commit reachable


@pytest.mark.parametrize("method", ["merge", "squash", "tasks"])
def test_runs_merge_honors_message(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-MSG111", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    rc = entry.main(["sessions", "merge", "run-MSG111", "--method", method, "-m", "custom subject"])
    assert rc == 0
    assert _git(tmp_path, "log", "-1", "--format=%s", "main") == "custom subject"


@pytest.mark.parametrize("flag", [True, False], ids=["flag", "config"])
def test_a_message_is_refused_with_the_method_that_makes_no_commit(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: bool,
) -> None:
    """`ff_only` dropped the message in silence, and the merge went through without it."""
    monkeypatch.chdir(tmp_path)
    base = _setup_run(tmp_path, "run-MSG222", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    if not flag:
        config = paths.state_dir(tmp_path) / "config.toml"
        config.write_text('[git]\nmerge_method = "ff_only"\n', encoding="utf-8")
    argv = ["sessions", "merge", "run-MSG222", *(["--method", "ff_only"] if flag else [])]

    assert entry.main([*argv, "-m", "custom subject"]) == 2
    assert capsys.readouterr() == (
        "",
        "REFUSING: merge method ff_only makes no commit, so -m has nothing to set; drop -m, or"
        " pass --method merge, squash or tasks.\n",
    )
    assert _git(tmp_path, "rev-parse", "main") == base
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "run-MSG222"
    assert "merged" not in json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))

    assert entry.main(argv) == 0
    assert _git(tmp_path, "rev-parse", "main") == _git(tmp_path, "rev-parse", "agent6/run-MSG222")


def test_runs_merge_refuses_when_no_branch_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-NOBR11", commits=[], run_branch=None)
    rc = entry.main(["sessions", "merge", "run-NOBR11"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "no branch to merge" in err
    assert "this session recorded no commits" in err


def test_runs_merge_accepts_a_worktree_carrying_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The merge is ref plumbing, so it works with a worktree holding the run's uncommitted work."""
    monkeypatch.chdir(tmp_path)
    base = _setup_run(tmp_path, "run-DIRT11", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    (tmp_path / "a.txt").write_text("a\n", encoding="utf-8")  # the run's work, uncommitted
    (tmp_path / "wip.txt").write_text("operator wip\n", encoding="utf-8")
    rc = entry.main(["sessions", "merge", "run-DIRT11"])
    assert rc == 0
    assert _git(tmp_path, "rev-list", "--count", f"{base}..main") == "1"
    assert (tmp_path / "wip.txt").read_text(encoding="utf-8") == "operator wip\n"
    # Only the operator's own file remains as dirt; the merged work is clean.
    assert _git(tmp_path, "status", "--porcelain").split() == ["??", "wip.txt"]


def test_a_conflicting_merge_prints_a_by_hand_command_that_runs_from_this_checkout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The by-hand command for a conflict runs from the checkout as it stands.

    It stashes first, since git refuses `merge` over modified tracked files, and moves a checkout on
    another branch to the target.
    """
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-CONF11", commits=[("README.md", "theirs\n", "agent6 turn 1")])
    (tmp_path / "README.md").write_text("ours\n", encoding="utf-8")
    _git(tmp_path, "commit", "-qam", "main moved")
    (tmp_path / "README.md").write_text("theirs\n", encoding="utf-8")  # the run's work, uncommitted

    assert entry.main(["sessions", "merge", "run-CONF11"]) == 1
    err = capsys.readouterr().err
    assert "CONFLICT" in err and "README.md" in err
    # The only option is not introduced as a second one.
    assert (
        " Your checkout is untouched (no partial merge).\nResolve them by hand:\n"
        "    git stash && git merge --squash agent6/run-CONF11\n"
    ) in err

    _git(tmp_path, "checkout", "-q", "--", "README.md")
    _git(tmp_path, "checkout", "-q", "-b", "elsewhere")
    assert entry.main(["sessions", "merge", "run-CONF11"]) == 1
    err = capsys.readouterr().err
    assert "    git checkout main && git merge --squash agent6/run-CONF11" in err
    # A run in the checkout has no worktree of its own to resolve the conflict in.
    assert "agent6 resume" not in err


def test_a_conflicting_merge_of_a_worktree_run_names_the_resume_that_resolves_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-CONF22", commits=[("README.md", "theirs\n", "agent6 turn 1")])
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="run-CONF22"
    )
    recorded = json.loads(layout.manifest_path.read_text(encoding="utf-8"))
    recorded["worktree"] = str(tmp_path / "worktrees" / "run-CONF22")
    recorded["worktree_git_dir"] = str(tmp_path / ".git")
    layout.manifest_path.write_text(json.dumps(recorded), encoding="utf-8")
    (tmp_path / "README.md").write_text("ours\n", encoding="utf-8")
    _git(tmp_path, "commit", "-qam", "main moved")

    assert entry.main(["sessions", "merge", "run-CONF22"]) == 1
    err = capsys.readouterr().err
    assert "CONFLICT" in err and "README.md" in err
    assert (
        "    agent6 resume run-CONF22 --merge main\nOr by hand:\n"
        "    git merge --squash agent6/run-CONF22\n"
    ) in err


def test_runs_merge_refuses_unknown_into_without_creating_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-INTO11", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    rc = entry.main(["sessions", "merge", "run-INTO11", "--into", "nonexistent-branch"])
    assert rc == 2
    assert "does not exist" in capsys.readouterr().err
    branches = _git(tmp_path, "branch", "--format=%(refname:short)")
    assert "nonexistent-branch" not in branches  # a typo must not fabricate a branch


def test_merge_of_a_run_cut_from_a_detached_head_says_head_is_detached(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run started on a detached HEAD has no base branch; the refusal says so.

    It read "target branch 'HEAD' does not exist", as if a branch had been deleted.
    """
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-DETA11", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    _git(tmp_path, "checkout", "-q", "--detach")
    manifest_path = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="run-DETA11"
    ).manifest_path
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # What the preflight records as the base on this checkout.
    manifest["base_branch"] = status_read.status(tmp_path).branch
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")

    assert entry.main(["sessions", "merge", "run-DETA11"]) == 2
    err = capsys.readouterr().err
    assert "REFUSING: no base branch (the run started on a detached HEAD)" in err
    assert "--into <existing-branch>" in err
    assert "does not exist" not in err
    assert entry.main(["sessions", "merge", "run-DETA11", "--into", "main"]) == 0
    assert "merged agent6/run-DETA11 into main" in capsys.readouterr().out


def test_runs_merge_refuses_self_merge(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-SELF11", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    rc = entry.main(["sessions", "merge", "run-SELF11", "--into", "agent6/run-SELF11"])
    assert rc == 2
    assert "run branch itself" in capsys.readouterr().err


def test_runs_merge_restores_original_checkout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-REST11", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    _git(tmp_path, "checkout", "-q", "-b", "feature")  # user is on a third branch
    rc = entry.main(["sessions", "merge", "run-REST11", "--into", "main"])
    assert rc == 0
    assert _git(tmp_path, "rev-parse", "--abbrev-ref", "HEAD") == "feature"  # restored
    assert "a.txt" in _git(tmp_path, "show", "--stat", "main")  # main still holds the merge


def test_runs_merge_never_switches_the_checkout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The merge is ref plumbing: the operator's checkout stays put while the target gains the work.
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-STRAND1", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    _git(tmp_path, "checkout", "-q", "agent6/run-STRAND1")
    rc = entry.main(["sessions", "merge", "run-STRAND1", "--into", "main"])
    assert rc == 0
    assert _git(tmp_path, "rev-parse", "--abbrev-ref", "HEAD") == "agent6/run-STRAND1"
    assert "a.txt" in _git(tmp_path, "show", "--stat", "main")


def test_runs_merge_without_identity_refuses_with_clean_tree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # No git identity anywhere: isolate from ~/.gitconfig and drop the fixture's local identity.
    monkeypatch.setenv("HOME", str(tmp_path))
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.delenv(f"GIT_{role}_NAME", raising=False)
        monkeypatch.delenv(f"GIT_{role}_EMAIL", raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-NOID11", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    _git(tmp_path, "config", "--unset", "user.name")
    _git(tmp_path, "config", "--unset", "user.email")
    rc = entry.main(["sessions", "merge", "run-NOID11", "--method", "squash"])
    assert rc == 2
    assert "identity not configured" in capsys.readouterr().err.lower()
    assert _git(tmp_path, "status", "--porcelain") == ""  # nothing staged
    assert not (tmp_path / "a.txt").exists()  # nothing leaked onto main


def test_runs_commits_lists_per_step(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _setup_run(
        tmp_path,
        "run-COMM11",
        commits=[
            ("a.txt", "a\n", "agent6 turn 1: add a"),
            ("b.txt", "b\n", "agent6 turn 2: add b"),
        ],
    )
    rc = entry.main(["sessions", "commits", "run-COMM11"])
    output = capsys.readouterr()
    assert rc == 0
    assert "agent6 turn 1: add a" in output.out
    assert "agent6 turn 2: add b" in output.out
    assert "2 commits on " in output.err


def test_runs_merge_zero_commit_branch_is_a_stated_noop(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A run branch with no commits is not reported as a merge.
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-EMPTY1", commits=[])
    head_before = _git(tmp_path, "rev-parse", "main")
    rc = entry.main(["sessions", "merge", "run-EMPTY1"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "nothing to merge" in out
    assert "[agent6] merged" not in out
    assert _git(tmp_path, "rev-parse", "main") == head_before  # no commit made


def test_runs_diff_zero_commit_branch_prints_no_changes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-EMPTY2", commits=[])
    rc = entry.main(["sessions", "diff", "run-EMPTY2"])
    assert rc == 0
    assert "(no changes)" in capfd.readouterr().out


def test_runs_diff_notes_uncommitted_work_on_the_live_run_branch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # A live run's edits are uncommitted, so the diff says the branch is dirty, not "(no changes)".
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-LIVE01", commits=[])
    _git(tmp_path, "checkout", "-q", "agent6/run-LIVE01")  # the run's own checkout
    (tmp_path / "work.py").write_text("in progress\n", encoding="utf-8")  # uncommitted
    rc = entry.main(["sessions", "diff", "run-LIVE01"])
    assert rc == 0
    out = capfd.readouterr().out
    assert "no committed changes yet" in out
    assert "1 file modified" in out


def test_runs_diff_stays_silent_when_dirty_tree_is_a_different_branch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # The note fires only when the current branch is the diffed run's; main's dirt is not the run's.
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-OTHER1", commits=[])
    (tmp_path / "unrelated.py").write_text("x\n", encoding="utf-8")  # dirty, but on main
    rc = entry.main(["sessions", "diff", "run-OTHER1"])
    assert rc == 0
    assert "(no changes)" in capfd.readouterr().out


def test_runs_diff_with_commits_prints_the_patch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-DIFF01", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    rc = entry.main(["sessions", "diff", "run-DIFF01"])
    assert rc == 0
    out = capfd.readouterr().out
    assert "(no changes)" not in out
    assert "+a" in out  # the real patch still prints


def _is_git(argv: list[str]) -> bool:
    """Return whether an argv starts git, which `git_policy.git()` names by its full path."""
    return pathlib.Path(argv[0]).name == "git"


def test_the_repl_diff_keeps_gits_pager_out(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """The REPL's /diff runs `git --no-pager diff`.

    Git's pager never takes over the prompt loop.
    """
    import subprocess

    from agent6.ui.cli import repl

    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-DIFF02", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    seen: list[list[str]] = []
    real_run = subprocess.run

    def _spy(argv: list[str], **kw: object) -> object:
        seen.append(list(argv))
        return real_run(argv, **kw)  # pyrefly: ignore[no-matching-overload]

    monkeypatch.setattr(subprocess, "run", _spy)
    repl.repl_run_diff("run-DIFF02")
    assert "+a" in capfd.readouterr().out
    diffs = [a for a in seen if _is_git(a) and "diff" in a and "--quiet" not in a]
    assert diffs and all(a[1] == "--no-pager" for a in diffs)
    # The plain command keeps the pager (git's own tty rule).
    seen.clear()
    assert entry.main(["sessions", "diff", "run-DIFF02"]) == 0
    capfd.readouterr()
    diffs = [a for a in seen if _is_git(a) and "diff" in a and "--quiet" not in a]
    assert diffs and all("--no-pager" not in a for a in diffs)


def test_runs_diff_neutralizes_poisoned_diff_external(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # `[diff] external = CMD` in .git/config never runs on `sessions diff`; the -c hardening wins.
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-EVIL01", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    marker = tmp_path / "pwned"
    script = tmp_path / "evil.sh"
    script.write_text(f"#!/bin/sh\ntouch {marker}\n", encoding="utf-8")
    script.chmod(0o755)
    _git(tmp_path, "config", "diff.external", str(script))
    rc = entry.main(["sessions", "diff", "run-EVIL01"])
    assert rc == 0
    assert not marker.exists()  # the payload never ran
    assert "+a" in capfd.readouterr().out  # builtin diff still printed the patch


def test_ff_only_merge_of_a_diverged_base_refuses_with_a_reason(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The pre-check refuses with the reason and the way out, not git's fast-forward fatal.
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-FFDIV1", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    # main moves after the branch was cut: ff_only is now impossible.
    (tmp_path / "moved.txt").write_text("m\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "main moves on")
    rc = entry.main(["sessions", "merge", "run-FFDIV1", "--method", "ff_only"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "fast-forward is impossible" in err
    assert "--method merge or squash" in err
    assert "Not possible to fast-forward" not in err  # no raw git spew


def test_ff_only_merge_succeeds_when_the_base_has_not_moved(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Pins is_ancestor's argument order: an unmoved base is an ancestor of the run branch.
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-FFOK1", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    rc = entry.main(["sessions", "merge", "run-FFOK1", "--method", "ff_only"])
    assert rc == 0
    assert "fast-forward is impossible" not in capsys.readouterr().err
    # main now points at the run branch tip: a true fast-forward.
    assert _git(tmp_path, "rev-parse", "main") == _git(tmp_path, "rev-parse", "agent6/run-FFOK1")


def test_ff_only_merge_of_an_already_contained_branch_is_a_clean_no_op(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Already-merged commits with a moved main: `--ff-only` says up to date; the pre-check agrees.
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-FFIN1", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    _git(tmp_path, "merge", "-q", "--ff-only", "agent6/run-FFIN1")  # contain it
    (tmp_path / "moved.txt").write_text("m\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "main moves on")
    before = _git(tmp_path, "rev-parse", "main")
    rc = entry.main(["sessions", "merge", "run-FFIN1", "--method", "ff_only"])
    assert rc == 0
    assert "fast-forward is impossible" not in capsys.readouterr().err
    assert _git(tmp_path, "rev-parse", "main") == before  # no-op, nothing rewound


def test_merging_an_already_merged_run_does_not_claim_a_second_merge(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A second `sessions merge` of the same run is a no-op and says "nothing left to merge".

    `git merge --squash` on an up-to-date branch stages nothing, so the target's current HEAD is not
    a merge sha to print or stamp. "Already merged" would be wrong when the content arrived by
    another route and the branch is not an ancestor.
    """
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-AAAA77", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    assert entry.main(["sessions", "merge", "run-AAAA77", "--method", "squash"]) == 0
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="run-AAAA77"
    )
    real_sha = json.loads(layout.manifest_path.read_text(encoding="utf-8"))["merged"]["sha"]
    capsys.readouterr()

    # The operator commits something of their own on top.
    (tmp_path / "human.txt").write_text("mine\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "human: totally unrelated")
    unrelated = _git(tmp_path, "rev-parse", "HEAD")

    assert entry.main(["sessions", "merge", "run-AAAA77", "--method", "squash"]) == 0
    out = capsys.readouterr().out
    assert "nothing left to merge" in out
    assert unrelated[:12] not in out
    # The real merge record survives; the operator's commit never replaces it.
    stamped = json.loads(layout.manifest_path.read_text(encoding="utf-8"))["merged"]["sha"]
    assert stamped == real_sha


@pytest.mark.parametrize("method", ["ff_only", "merge", "squash"])
@pytest.mark.parametrize("branch_per_run", [False, True])
def test_merging_a_pruned_run_reports_its_recorded_merge(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    method: str,
    *,
    branch_per_run: bool,
) -> None:
    """A repeated merge after prune names the recorded merge, not a run that committed nothing."""
    monkeypatch.chdir(tmp_path)
    _setup_run(
        tmp_path,
        "pruned11",
        commits=[("a.txt", "one\n", "turn 1"), ("b.txt", "two\n", "turn 2")],
        run_branch="<auto>" if branch_per_run else None,
    )
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("pruned11"), "agent6/pruned11")
    if not branch_per_run:
        _git(tmp_path, "branch", "-D", "agent6/pruned11")
    assert entry.main(["sessions", "merge", "pruned11", "--method", method]) == 0
    merged_tip = _git(tmp_path, "rev-parse", "main")
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="pruned11"
    )
    record = layout.manifest_path.read_text(encoding="utf-8")
    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0
    assert ref_read.chain_tip(tmp_path, "agent6/pruned11") is None
    assert ref_read.chain_tip(tmp_path, ref_read.chain_ref_for("pruned11")) is None
    capsys.readouterr()

    assert entry.main(["sessions", "merge", "pruned11"]) == 0

    out = capsys.readouterr().out
    assert "already merged into main" in out
    assert merged_tip[:12] in out
    assert "committed nothing" not in out
    assert _git(tmp_path, "rev-parse", "main") == merged_tip
    assert layout.manifest_path.read_text(encoding="utf-8") == record


def test_a_merge_that_adds_nothing_still_records_the_run_as_merged(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A merge that adds nothing still records the run as merged.

    The stamp names the all-zero sentinel (the target's own tip could be an operator's commit) and
    the branch tip it covers; a later merge leaves the record alone.
    """
    from agent6.sessions import manifest
    from agent6.viewmodel import listing

    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-SAME11", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    (tmp_path / "a.txt").write_text("a\n", encoding="utf-8")  # the same edit, by hand
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "the same edit, by hand")
    main_tip = _git(tmp_path, "rev-parse", "main")
    branch_tip = _git(tmp_path, "rev-parse", "agent6/run-SAME11")

    assert entry.main(["sessions", "merge", "run-SAME11"]) == 0
    out = capsys.readouterr().out
    assert "main already has its content" in out and "recorded as merged into main" in out
    assert _git(tmp_path, "rev-parse", "main") == main_tip  # nothing merged
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="run-SAME11"
    )
    stamp = json.loads(layout.manifest_path.read_text(encoding="utf-8"))["merged"]
    assert (stamp["into"], stamp["sha"], stamp["tip"]) == (
        "main",
        manifest.NO_MERGE_COMMIT,
        branch_tip,
    )
    row = listing.summarize_session_dir(
        layout.session_dir, branch_tips=ref_read.run_ref_tips(tmp_path)
    )
    assert row.unmerged is False

    assert entry.main(["sessions", "merge", "run-SAME11"]) == 0
    assert "nothing left to merge" in capsys.readouterr().out
    assert json.loads(layout.manifest_path.read_text(encoding="utf-8"))["merged"] == stamp

    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0
    capsys.readouterr()
    assert entry.main(["sessions", "commits", "run-SAME11"]) == 0
    out = capsys.readouterr().out
    assert "was pruned; already on main, no merge commit" in out
    assert main_tip[:12] not in out  # the by-hand commit is not the run's


def test_a_noop_merge_over_new_commits_restamps_the_tip_it_covers(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A no-op merge whose branch tip differs from the stamp's re-stamps the tip it covers.

    A no-op over the tip already recorded leaves the record alone.
    """
    from agent6.sessions import manifest
    from agent6.viewmodel import listing

    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-RSTP11", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    assert entry.main(["sessions", "merge", "run-RSTP11", "--method", "squash"]) == 0
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="run-RSTP11"
    )
    first = json.loads(layout.manifest_path.read_text(encoding="utf-8"))["merged"]
    _git(tmp_path, "checkout", "-q", "agent6/run-RSTP11")
    (tmp_path / "b.txt").write_text("b\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "agent6 turn 2: add b")
    tip2 = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "checkout", "-q", "main")
    (tmp_path / "b.txt").write_text("b\n", encoding="utf-8")  # the same edit, by hand
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "the same edit, by hand")
    main_tip = _git(tmp_path, "rev-parse", "main")
    capsys.readouterr()

    assert entry.main(["sessions", "merge", "run-RSTP11", "--method", "squash"]) == 0
    assert "recorded as merged into main" in capsys.readouterr().out
    stamp = json.loads(layout.manifest_path.read_text(encoding="utf-8"))["merged"]
    assert (stamp["into"], stamp["sha"], stamp["tip"]) == ("main", manifest.NO_MERGE_COMMIT, tip2)
    assert stamp["tip"] != first["tip"] and main_tip[:12] not in stamp["sha"]
    row = listing.summarize_session_dir(
        layout.session_dir, branch_tips=ref_read.run_ref_tips(tmp_path)
    )
    assert row.unmerged is False

    assert entry.main(["sessions", "merge", "run-RSTP11", "--method", "squash"]) == 0
    assert "nothing left to merge" in capsys.readouterr().out
    assert json.loads(layout.manifest_path.read_text(encoding="utf-8"))["merged"] == stamp


def test_diff_on_a_session_that_cannot_commit_does_not_show_your_own_work(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Diff on a plan shows no work: it cannot write to the repo.

    `base..HEAD` is the operator's.
    """
    monkeypatch.chdir(tmp_path)
    base = _setup_run(tmp_path, "plan-AAA044", commits=[], run_branch=None)
    (tmp_path / "human.txt").write_text("mine\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "human: my own work")
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="plan-AAA044"
    )
    m = json.loads(layout.manifest_path.read_text(encoding="utf-8"))
    m["mode"] = "plan"
    layout.manifest_path.write_text(json.dumps(m) + "\n", encoding="utf-8")
    assert base

    assert entry.main(["sessions", "diff", "plan-AAA044", "--stat"]) == 0
    out = capsys.readouterr().out
    assert "made no commits" in out
    assert "human.txt" not in out


def test_a_parked_run_does_not_claim_the_run_it_was_parked_behind(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A parked run does not claim the commits of the run it was parked behind.

    It has mode run and no branch; `base..HEAD` is the other run's.
    """
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-PARK01", commits=[], run_branch=None)
    (tmp_path / "other.txt").write_text("theirs\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "the other run's commit")
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="run-PARK01"
    )
    m = json.loads(layout.manifest_path.read_text(encoding="utf-8"))
    m["mode"], m["parked"] = "run", {"task": "do the thing"}
    layout.manifest_path.write_text(json.dumps(m) + "\n", encoding="utf-8")

    assert entry.main(["sessions", "diff", "run-PARK01", "--stat"]) == 0
    assert "parked before it started" in capsys.readouterr().out


def test_commits_explains_a_plan_the_same_way_merge_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions commits` kept the claim its sibling `merge` was corrected for."""
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "plan-AAA055", commits=[], run_branch=None)
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="plan-AAA055"
    )
    m = json.loads(layout.manifest_path.read_text(encoding="utf-8"))
    m["mode"] = "plan"
    layout.manifest_path.write_text(json.dumps(m) + "\n", encoding="utf-8")

    assert entry.main(["sessions", "commits", "plan-AAA055"]) == 2
    err = capsys.readouterr().err
    assert "does not write to the repo" in err
    assert "branch_per_run was off?" not in err


def _set_manifest_field(tmp_path: pathlib.Path, session_id: str, **fields: str) -> None:
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id=session_id
    )
    m = json.loads(layout.manifest_path.read_text(encoding="utf-8"))
    m.update(fields)
    layout.manifest_path.write_text(json.dumps(m) + "\n", encoding="utf-8")


def test_diff_of_a_branch_per_run_off_run_reads_the_chain(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """Diff of a branch_per_run-off run reads base..refs/agent6/<id>, never base..HEAD."""
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-HEADF1", commits=[], run_branch=None)
    _set_manifest_field(tmp_path, "run-HEADF1", mode="run")
    (tmp_path / "work.txt").write_text("w\n", encoding="utf-8")
    merge_ops.chain_commit(
        tmp_path,
        "agent6 turn 1: work",
        ref=ref_read.chain_ref_for("run-HEADF1"),
        fallback_parent="HEAD",
    )

    rc = entry.main(["sessions", "diff", "run-HEADF1"])
    assert rc == 0
    out = capfd.readouterr().out
    assert "+w" in out
    assert "made no commits" not in out


def test_commits_of_a_branch_per_run_off_run_lists_the_chain_like_diff(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions commits` reads a branchless run's chain ref as `sessions diff` does."""
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-HEADF2", commits=[], run_branch=None)
    _set_manifest_field(tmp_path, "run-HEADF2", mode="run")
    (tmp_path / "work.txt").write_text("w\n", encoding="utf-8")
    merge_ops.chain_commit(
        tmp_path,
        "agent6 turn 1: work",
        ref=ref_read.chain_ref_for("run-HEADF2"),
        fallback_parent="HEAD",
    )

    assert entry.main(["sessions", "commits", "run-HEADF2"]) == 0
    captured = capsys.readouterr()
    assert "agent6 turn 1: work" in captured.out
    assert ref_read.chain_ref_for("run-HEADF2") in captured.err


def test_merge_with_no_recorded_base_takes_the_one_git_finds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty base_sha is a session that started with no commit; the target may have some now."""
    monkeypatch.chdir(tmp_path)
    base = _setup_run(tmp_path, "run-NOBASE2", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    _set_manifest_field(tmp_path, "run-NOBASE2", base_sha="")

    assert entry.main(["sessions", "merge", "run-NOBASE2"]) == 0

    assert _git(tmp_path, "rev-parse", "main^") == base
    assert _git(tmp_path, "diff", "--name-only", base, "main") == "a.txt"
    # The message reads its commits from the same base: the first commit is not one of them.
    assert _head_message(tmp_path).splitlines() == ["implement the thing", "", "- add a"]


def test_commits_with_no_recorded_base_lists_from_the_empty_tree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-NOBASE1", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    _set_manifest_field(tmp_path, "run-NOBASE1", base_sha="")

    assert entry.main(["sessions", "commits", "run-NOBASE1"]) == 0
    rows = capsys.readouterr().out.splitlines()
    assert [row.partition("  ")[2] for row in rows] == ["init", "agent6 turn 1: add a"]


def _head_message(repo: pathlib.Path) -> str:
    return _git(repo, "log", "-1", "--format=%B")


def test_merge_squash_combine_style_uses_gits_own_message(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[git.commit].squash_message = combine commits with git's own squash message."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    (tmp_path / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (tmp_path / "g" / "agent6" / "config.toml").write_text(
        '[git.commit]\nsquash_message = "combine"\n', encoding="utf-8"
    )
    _setup_run(
        tmp_path,
        "run-CMB111",
        commits=[("a.txt", "a\n", "agent6 turn 1: add a\n\nThe reason for a.")],
    )
    assert entry.main(["sessions", "merge", "run-CMB111", "--method", "squash"]) == 0
    msg = _head_message(tmp_path)
    assert "Squashed commit of the following" in msg
    assert "agent6 turn 1: add a" in msg
    assert "The reason for a." in msg


def test_merge_squash_conventional_style_derives_the_subject(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    (tmp_path / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (tmp_path / "g" / "agent6" / "config.toml").write_text(
        '[git.commit]\nsquash_message = "conventional"\n', encoding="utf-8"
    )
    _setup_run(tmp_path, "run-CNV111", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    assert entry.main(["sessions", "merge", "run-CNV111", "--method", "squash"]) == 0
    subject = _head_message(tmp_path).splitlines()[0]
    assert subject == "feat: implement the thing"  # an added file, no common scope


def test_merge_squash_default_style_writes_the_run_message(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default `agent6` squash style writes the run's task and its condensed commit subjects."""
    monkeypatch.chdir(tmp_path)
    _setup_run(
        tmp_path,
        "run-DEF222",
        commits=[
            ("a.txt", "a\n", "agent6 turn 1: add a"),
            ("b.txt", "b\n", "agent6 turn 2: add b"),
        ],
    )
    assert entry.main(["sessions", "merge", "run-DEF222", "--method", "squash"]) == 0
    head = _head_message(tmp_path)
    assert head.splitlines()[0] == "implement the thing"
    assert "add a" in head and "add b" in head


def _write_finish_log(tmp_path: pathlib.Path, session_id: str, *, stop_reason: str) -> str:
    """Write a log holding one `finish_session` call and the given end; return its summary."""
    summary = "Added a.txt with one line.\n\nThe unit tests pass."
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id=session_id
    )
    events = [
        {"type": "session.start", "mode": "run"},
        {"type": "tool.call", "name": "finish_session", "args_preview": {"summary": summary}},
        {"type": "session.stop", "reason": stop_reason, "verification": "passed"},
    ]
    layout.logs_path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return summary


def test_merge_squash_body_is_the_finish_summary(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The final summary supplies the squash body, regardless of the commit subjects."""
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-FIN111", commits=[("a.txt", "a\n", "agent6 turn 6: checkpoint")])
    summary = _write_finish_log(tmp_path, "run-FIN111", stop_reason="finish_session")
    assert entry.main(["sessions", "merge", "run-FIN111", "--method", "squash"]) == 0
    assert _head_message(tmp_path) == f"implement the thing\n\n{summary}"


def test_merge_squash_ignores_a_finish_the_run_did_not_end_on(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A finish call the run did not end on supplies no body: the commit subjects do."""
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-FIN222", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    summary = _write_finish_log(tmp_path, "run-FIN222", stop_reason="steer_abort")
    assert entry.main(["sessions", "merge", "run-FIN222", "--method", "squash"]) == 0
    head = _head_message(tmp_path)
    assert "- add a" in head and summary not in head


def test_merge_squash_conventional_cuts_the_task_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A long task under the conventional style is cut once, at a whole word.

    The headline was cut at 72, then cut again behind the prefix, mid-word.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    (tmp_path / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (tmp_path / "g" / "agent6" / "config.toml").write_text(
        '[git.commit]\nsquash_message = "conventional"\n', encoding="utf-8"
    )
    _setup_run(tmp_path, "run-CNV222", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    task = (
        "rename every helper in textkit so the public names read as verbs and the private"
        " ones keep their underscore"
    )
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="run-CNV222"
    )
    manifest = json.loads(layout.manifest_path.read_text(encoding="utf-8"))
    layout.manifest_path.write_text(json.dumps({**manifest, "user_task": task}), encoding="utf-8")
    assert entry.main(["sessions", "merge", "run-CNV222", "--method", "squash"]) == 0
    subject = _head_message(tmp_path).splitlines()[0]
    assert len(subject) <= 72 and subject.count("…") == 1
    assert f"feat: {task}".startswith(subject[:-1] + " ")


@pytest.mark.parametrize(
    ("flag", "value", "error"),
    [
        ("--method", "ff_only", ""),
        ("--strategy", "squash", "unrecognized arguments: --strategy"),
        ("--method", "ff", "invalid choice: 'ff'"),
    ],
)
def test_merge_parser_accepts_method_and_refuses_old_spellings(
    flag: str, value: str, error: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Merge accepts `--method ff_only` without aliases for the old flag or value."""
    from agent6.ui.cli import parser as cli_parser

    parser = cli_parser.build_parser()
    argv = ["sessions", "merge", flag, value]
    if error:
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(argv)
        assert exc.value.code == 2
        assert error in capsys.readouterr().err
    else:
        assert parser.parse_args(argv).method == "ff_only"


def test_merge_help_names_the_default_message(capsys: pytest.CaptureFixture[str]) -> None:
    """`sessions merge --help` says where the default message comes from."""
    with pytest.raises(SystemExit):
        entry.main(["sessions", "merge", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "git.commit.squash_message" in out and "condensed session summary" not in out


def test_merge_squash_model_style_degrades_on_a_budget_fault(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The model squash style degrades with its reason on every fault its setup can raise.

    auto_merge runs the draft in a finished run's teardown, where a BudgetExceededError must not
    escape.
    """
    from agent6 import budget as agent6_budget

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    (tmp_path / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (tmp_path / "g" / "agent6" / "config.toml").write_text(
        '[git.commit]\nsquash_message = "model"\n', encoding="utf-8"
    )

    def over(*_a: object, **_k: object) -> object:
        raise agent6_budget.BudgetExceededError("the ceiling was crossed on the last call")

    monkeypatch.setattr(role_providers, "build_role_provider", over)
    _setup_run(tmp_path, "run-BDG111", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    assert entry.main(["sessions", "merge", "run-BDG111", "--method", "squash"]) == 0
    assert "model squash message failed (the ceiling was crossed" in capsys.readouterr().err
    assert _head_message(tmp_path).splitlines()[0] == "implement the thing"


def test_merge_squash_model_style_degrades_with_a_warning(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With no provider reachable, the model style falls back to the agent6 message and says so."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    (tmp_path / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (tmp_path / "g" / "agent6" / "config.toml").write_text(
        '[git.commit]\nsquash_message = "model"\n', encoding="utf-8"
    )
    _setup_run(tmp_path, "run-MDL111", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    assert entry.main(["sessions", "merge", "run-MDL111", "--method", "squash"]) == 0
    assert "model squash message failed" in capsys.readouterr().err
    assert _head_message(tmp_path).splitlines()[0] == "implement the thing"


def test_merge_squash_model_style_names_the_providers_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A provider at its plan limit read as "the model returned nothing"."""
    from agent6.providers import provider_types

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    (tmp_path / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (tmp_path / "g" / "agent6" / "config.toml").write_text(
        '[git.commit]\nsquash_message = "model"\n', encoding="utf-8"
    )

    class _AtLimit:
        def call(self, **_kw: object) -> object:
            raise provider_types.ProviderError("You've reached your Fable limit.")

    def at_limit(*_a: object, **_k: object) -> object:
        return _AtLimit()

    monkeypatch.setattr(role_providers, "build_role_provider", at_limit)
    _setup_run(tmp_path, "run-LIM111", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    assert entry.main(["sessions", "merge", "run-LIM111", "--method", "squash"]) == 0
    err = capsys.readouterr().err
    assert "model squash message failed (You've reached your Fable limit.)" in err
    assert "returned nothing" not in err


@pytest.mark.parametrize("oversized", [False, True])
@pytest.mark.parametrize("conventions", ["", "Use Conventional Commits: type(scope): subject.\n"])
def test_model_squash_uses_the_whole_run(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    conventions: str,
    oversized: bool,
) -> None:
    """A review execution must not replace the merged diff or the original finish context.

    The request names the manifest's continuation as `Continued:`.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    config_dir = tmp_path / "g" / "agent6"
    config_dir.mkdir(parents=True)
    (config_dir / "config.toml").write_text(
        '[git.commit]\nsquash_message = "model"\n', encoding="utf-8"
    )
    session_id = "run-MDL222"
    _setup_run(
        tmp_path,
        session_id,
        commits=[
            ("window.py", "context_window = 200000\n", "agent6 turn 1: checkpoint"),
            ("review.txt", "Document the fallback.\n", "Address review feedback"),
            ("z.txt", "é" * 100 + "\n" if not oversized else ("é" * 100 + "\n") * 1000, "data"),
        ],
    )
    if conventions:
        (tmp_path / "AGENTS.md").write_text(conventions, encoding="utf-8")
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id=session_id
    )
    recorded = json.loads(layout.manifest_path.read_text(encoding="utf-8"))
    recorded["continued_task"] = "Address review feedback"
    layout.manifest_path.write_text(json.dumps(recorded) + "\n", encoding="utf-8")
    summaries = ["Resolve minor model IDs through the family.", "Add fallback docstrings."]
    events = []
    for event_type, task, summary, reason in (
        ("session.start", "implement the thing", summaries[0], "finish_session"),
        ("session.resume", "Attempt review", "Abandoned finish text.", "steer_abort"),
        ("session.resume", "Address review feedback", summaries[1], "finish_session"),
    ):
        events.extend(
            [
                {"type": event_type, "user_task": task},
                {
                    "type": "tool.call",
                    "name": "finish_session",
                    "args_preview": {"summary": summary},
                },
                {"type": "session.stop", "reason": reason, "verification": "passed"},
            ]
        )
    layout.logs_path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    seen: dict[str, str] = {}

    def draft(_provider: object, *, system: str, user: str, max_tokens: int) -> str:
        seen.update(system=system, user=user)
        return "fix(models): resolve minor model context windows\n\nUse the family fallback."

    def provider(*_args: object, **_kwargs: object) -> object:
        return object()

    monkeypatch.setattr(role_providers, "build_role_provider", provider)
    monkeypatch.setattr(provider_calls, "call_for_text", draft)
    assert entry.main(["sessions", "merge", session_id, "--method", "squash"]) == 0
    assert "+context_window = 200000" in seen["user"]
    assert "+Document the fallback." in seen["user"]
    assert "implement the thing" in seen["user"]
    assert "Continued: Address review feedback" in seen["user"]
    assert all(summary in seen["user"] for summary in summaries)
    assert "Abandoned finish text." not in seen["user"]
    if oversized:
        diff = seen["user"].split("Base-to-tip diff", 1)[1]
        patch, marker = diff.split("\n[diff truncated after ", 1)
        patch = patch.split(":\n", 1)[1]
        assert len(patch.encode("utf-8")) <= 65536
        assert marker == f"{len(patch.splitlines())} lines]"
    else:
        assert "diff truncated after" not in seen["user"]
    if conventions:
        assert conventions in seen["system"]
    else:
        assert "AGENTS.md" not in seen["system"]
        assert "Conventional Commits" not in seen["system"]
    assert _head_message(tmp_path).startswith("fix(models): resolve minor model context windows")


def test_merge_squash_trailer_appears_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    (tmp_path / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (tmp_path / "g" / "agent6" / "config.toml").write_text(
        '[git.commit]\ntrailer = "Assisted-by: agent6:{model}"\n', encoding="utf-8"
    )
    _setup_run(tmp_path, "run-TRL111", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    assert entry.main(["sessions", "merge", "run-TRL111", "--method", "squash"]) == 0
    assert _head_message(tmp_path).count("Assisted-by: agent6:") == 1


def test_merge_squash_trailer_names_every_code_writer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The squash trailer names the journal's worker models in first-seen order.

    The actor writing the squash message does not appear in the trailer.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    (tmp_path / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (tmp_path / "g" / "agent6" / "config.toml").write_text(
        '[git.commit]\ntrailer = "Assisted-by: agent6:{model}"\n', encoding="utf-8"
    )
    _setup_run(tmp_path, "run-TRL222", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="run-TRL222"
    )
    layout.logs_path.write_text(
        "".join(
            json.dumps(e) + "\n"
            for e in (
                {"type": "model.call", "actor": "worker", "model": "m-one"},
                {"type": "model.call", "actor": "worker:squash", "model": "m-squash"},
                {"type": "model.call", "actor": "worker", "model": "m-two"},
                {"type": "model.call", "actor": "worker", "model": "m-one"},
            )
        ),
        encoding="utf-8",
    )
    assert entry.main(["sessions", "merge", "run-TRL222", "--method", "squash"]) == 0
    head = _head_message(tmp_path)
    assert "Assisted-by: agent6:m-one, m-two" in head
    assert "m-squash" not in head


def test_model_squash_message_spends_the_runs_budget_and_reaches_the_log(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inside a run the squash draft spends the run's tracker and is instrumented.

    `sessions merge` passes neither and keeps its per-invocation ceiling.
    """
    import httpx2

    from agent6 import budget as agent6_budget
    from agent6.app import merge_message
    from agent6.config import model as config_model
    from agent6.providers import transport

    cfg = config_model.Config.model_validate(
        {
            "providers": {"p": {"backend": "openai", "auth_style": "none"}},
            "models": {"default": {"model": "p/m"}},
        }
    )

    def post(*_args: object, **_kwargs: object) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "choices": [{"message": {"content": "feat: x\n\nbody"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    def _no_files(*_a: object) -> list[tuple[str, str]]:
        return []

    def _no_diff(*_a: object, **_k: object) -> str:
        return ""

    monkeypatch.setattr(transport, "http_post", post)
    monkeypatch.setattr(tree_read, "range_name_status", _no_files)
    monkeypatch.setattr(tree_read, "diff_range", _no_diff)
    sink = event_log.EventSink(tmp_path / "logs.jsonl")
    transcripts = tmp_path / "transcripts"
    tracker = agent6_budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)
    msg = merge_message.model_squash_message(
        tmp_path,
        cfg,
        (),
        base_sha="0" * 40,
        run_branch="agent6/x",
        task="t",
        transcript_dir=transcripts,
        budget=tracker,
        events=sink,
    )
    assert msg == "feat: x\n\nbody"
    assert tracker.snapshot().input_total == 10, "the squash call minted its own budget"
    rows = [json.loads(line) for line in sink.path.read_text().splitlines()]
    assert any(row["type"] == "budget.update" for row in rows), (
        "the squash spend never reached the log"
    )
    (call,) = [row for row in rows if row["type"] == "model.call"]
    (transcript,) = [json.loads(path.read_text()) for path in transcripts.glob("*.json")]
    assert call["actor"] == transcript["actor"] == "worker:squash"
    assert call["model_call_id"] == transcript["model_call_id"]


def test_merge_adopts_an_orphaned_group_child(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions merge` adopts an orphaned child from its clone and merges it like any run.

    A parent death leaves a finished child's branch only in its clone; `sessions prune` then
    sweeps the clone dir.
    """
    monkeypatch.chdir(tmp_path)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base_sha = _git(tmp_path, "rev-parse", "HEAD")

    # The child clone as the spawner leaves it: workdir cache / repo-id / group / child-1.
    workdir = tmp_path / "cache" / "worktrees"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    (tmp_path / "cfg" / "agent6").mkdir(parents=True, exist_ok=True)
    (tmp_path / "cfg" / "agent6" / "config.toml").write_text(
        f'[git.worktree]\nbase_dir = "{workdir}"\n', encoding="utf-8"
    )
    clone = workdir / paths.repo_id(tmp_path) / "fan" / "child-1"
    clone.parent.mkdir(parents=True)
    _git(tmp_path, "clone", "-q", str(tmp_path), str(clone))
    _git(clone, "config", "user.email", "t@t")
    _git(clone, "config", "user.name", "t")
    _git(clone, "checkout", "-q", "-b", "agent6/fan-l1")
    spec = child_records.ChildSpec(1, "fan-l1", clone, None)
    cleanup._launch(paths.state_dir(tmp_path), spec, parent="fan")
    (clone / "work.txt").write_text("child work\n", encoding="utf-8")
    _git(clone, "add", "-A")
    _git(clone, "commit", "-q", "-m", "agent6 turn 1: work")

    # The child's session dir in the origin's state, lineage stamped.
    origin_runs = paths.state_dir(tmp_path) / "sessions" / "runs"
    child_state = origin_runs / "fan-l1"
    child_state.mkdir(parents=True)
    (child_state / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "fan-l1",
                "mode": "run",
                "user_task": "t",
                "base_sha": base_sha,
                "base_branch": "main",
                "run_branch": "agent6/fan-l1",
                "parallel": {"group": "fan", "number": 1, "parent": "fan"},
            }
        ),
        encoding="utf-8",
    )
    (child_state / "logs.jsonl").write_text(
        json.dumps(
            {"type": "session.stop", "reason": "finish_session", "verification": "unverified"}
        )
        + "\n",
        encoding="utf-8",
    )

    assert entry.main(["sessions", "merge", "fan-l1", "--method", "squash"]) == 0
    out = capsys.readouterr().out
    assert "imported orphaned child branch agent6/fan-l1" in out
    assert (tmp_path / "work.txt").read_text(encoding="utf-8") == "child work\n"

    # The squash stamp covers the tip even after the branch is gone.
    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0
    out = capsys.readouterr().out
    assert "clone groups: swept 1" in out
    assert not clone.parent.exists()


def test_diff_explains_an_ask_the_same_way_merge_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions diff` on an ask says an ask writes nothing, as merge does."""
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "ask-AAA056", commits=[], run_branch=None)
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="ask-AAA056"
    )
    m = json.loads(layout.manifest_path.read_text(encoding="utf-8"))
    m["mode"], m["base_sha"] = "ask", ""
    layout.manifest_path.write_text(json.dumps(m) + "\n", encoding="utf-8")

    assert entry.main(["sessions", "diff", "ask-AAA056"]) == 0
    captured = capsys.readouterr()
    assert "an ask does not write to the repo" in captured.out
    assert "base_sha" not in captured.err


def test_a_resumed_run_merges_again_from_its_own_merged_tip(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A resumed run merges again from its own merged tip.

    The second execution's commits sit on the chain above a tip git relates to nothing on the base.
    """
    monkeypatch.chdir(tmp_path)
    guarded = "def f(x):\n    if not x:\n        return 0\n    return 1\n"
    base = _setup_run(tmp_path, "resume-run1", commits=[("f.py", guarded, "guard")])
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("resume-run1"), "agent6/resume-run1")
    assert entry.main(["sessions", "merge", "resume-run1"]) == 0
    # The resumed execution keeps committing on the same branch and chain.
    _git(tmp_path, "checkout", "-q", "agent6/resume-run1")
    documented = guarded.replace("def f(x):\n", 'def f(x):\n    """Zero for empty."""\n')
    (tmp_path / "f.py").write_text(documented, encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "docstring")
    _git(tmp_path, "checkout", "-q", "main")
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("resume-run1"), "agent6/resume-run1")

    assert entry.main(["sessions", "merge", "resume-run1"]) == 0, capsys.readouterr().out

    merged_file = _git(tmp_path, "show", "main:f.py")
    assert '"""Zero for empty."""' in merged_file and "return 0" in merged_file
    assert _git(tmp_path, "rev-list", "--count", f"{base}..main") == "2"
    # The message names only new work. The first merge already included the first step.
    assert _git(tmp_path, "log", "-1", "--format=%B", "main").splitlines()[1:] == [
        "",
        "- docstring",
    ]


def test_diff_reads_the_chain_ref_when_the_branch_is_gone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """Diff reads the chain ref when the branch is gone, as merge does."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-GONE01", commits=[("a.py", "x = 1\n", "step 1")])
    tip = _git(tmp_path, "rev-parse", "agent6/run-GONE01")
    _git(tmp_path, "update-ref", ref_read.chain_ref_for("run-GONE01"), tip)
    _git(tmp_path, "branch", "-D", "agent6/run-GONE01")

    assert entry.main(["sessions", "diff", "run-GONE01"]) == 0
    out = capfd.readouterr().out
    assert "+x = 1" in out
    assert "is gone" not in out


@pytest.mark.parametrize(
    ("verification", "warning"),
    [
        ("unverified", "nothing verified this session's final tree"),
        ("failed", "the verify gate was red on this session's final tree"),
        ("passed", ""),
        ("not_applicable", ""),
        (None, ""),
    ],
)
def test_merge_warns_before_merging_a_tree_the_gate_did_not_certify(
    verification: str | None,
    warning: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`sessions merge` merged a stopped run's unverified tree without a word.

    The merge still succeeds and exits 0; a green, gateless or unworded end draws no warning.
    """
    monkeypatch.chdir(tmp_path)
    base = _setup_run(tmp_path, "run-VVVV11", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="run-VVVV11"
    )
    end: dict[str, object] = {
        "type": "session.stop",
        "reason": "steer_abort",
        "verification": verification,
    }
    if verification is not None:
        end["verification"] = verification
    events = [{"type": "session.start", "mode": "run", "user_task": "t"}, end]
    layout.logs_path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    assert entry.main(["sessions", "merge", "run-VVVV11"]) == 0
    captured = capsys.readouterr()
    assert _git(tmp_path, "rev-list", "--count", f"{base}..main") == "1"
    assert "merged agent6/run-VVVV11 into main" in captured.out
    warnings = [ln for ln in captured.err.splitlines() if "warning:" in ln]
    assert warnings == ([f"[agent6] warning: {warning}; merging it."] if warning else [])


def test_merge_says_a_timed_out_gate_timed_out(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The merge warning says a gate that ran out its limit timed out."""
    monkeypatch.chdir(tmp_path)
    _setup_run(tmp_path, "run-TTTT11", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="run-TTTT11"
    )
    events: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "verify.end", "exit_code": 124, "outcome": "timed_out", "timeout_s": 300.0},
        {"type": "session.stop", "reason": "finish_session", "verification": "unverified"},
    ]
    layout.logs_path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    assert entry.main(["sessions", "merge", "run-TTTT11"]) == 0
    err = capsys.readouterr().err
    assert (
        "[agent6] warning: the verify gate timed out on this session's final tree; merging it."
        in err
    )


def test_runs_merge_refuses_a_run_undo_took_back(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The taken-back work merged into main under a generic warning, and main's tests failed."""
    monkeypatch.chdir(tmp_path)
    base = _setup_run(tmp_path, "run-UNDO11", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="run-UNDO11"
    )
    events = [
        {"type": "session.start", "session_id": "run-UNDO11", "mode": "run", "user_task": "t"},
        {"type": "session.undone", "new_session_id": "fork-UNDO22", "undone_text": "again"},
        {"type": "session.stop", "reason": "undone", "last_turn": 2, "verification": "unverified"},
    ]
    layout.logs_path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")

    assert entry.main(["sessions", "merge", "run-UNDO11"]) == 2
    err = capsys.readouterr().err
    assert "taken back by /undo" in err and "agent6 resume fork-UNDO22" in err
    assert _git(tmp_path, "rev-list", "--count", f"{base}..main") == "0"


def test_the_left_behind_recipe_keeps_a_binary_edit() -> None:
    """`git diff` without `--binary` saved "Binary files differ", and the checkout lost the edit."""
    outcome = merge.MergeOutcome(status="merged", left_behind=("logo.png",), target_before="a" * 40)
    line = merge.left_behind_line("main", outcome)
    assert "git diff --binary aaaaaaaaaaaa -- logo.png > your-edits.patch" in line


def _journal(session_dir: pathlib.Path, *events: dict[str, object]) -> None:
    session_dir.mkdir(parents=True)
    (session_dir / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


@pytest.mark.parametrize(
    "note", ["1 open task: docs", "2 open tasks: docs, tests", "1 open task(s): docs"]
)
def test_a_silent_finish_supplies_the_squash_body(tmp_path: pathlib.Path, note: str) -> None:
    """A run that ended on its closing answer gave the squash its turn subjects as bullets."""
    from agent6.app import merge_message

    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="run-1")
    _journal(
        layout.session_dir,
        {"type": "session.start", "mode": "run"},
        {
            "type": "session.stop",
            "reason": "silent_finish",
            "summary": f"Added mul and div. ({note})",
        },
        {"type": "session.resume"},
        {"type": "session.stop", "reason": "settled", "summary": "the worker settled"},
    )
    assert merge_message.finish_summaries(layout) == ("Added mul and div.",)


def test_the_merged_child_supplies_a_parallel_runs_squash_body(tmp_path: pathlib.Path) -> None:
    """A `run --parallel` parent ends `children_ranked`; the merged child's summary is the body."""
    from agent6.app import merge_message

    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="par")
    returned = [
        {"session_id": "par-p1-l1", "merge": {"status": "retained"}},
        {"session_id": "par-p1-l2", "merge": {"status": "merged"}},
        {"session_id": "../escape", "merge": {"status": "merged"}},
    ]
    _journal(
        layout.session_dir,
        {"type": "session.start", "mode": "run"},
        {"type": "parallel.returned", "group": "par-p1", "children": returned},
        {"type": "session.stop", "reason": "children_ranked", "summary": "2 of 2 ranked"},
    )
    for child, summary in (("par-p1-l1", "Added stats, slower."), ("par-p1-l2", "Added stats.")):
        _journal(
            layout.session_dir.with_name(child),
            {"type": "session.start", "mode": "run"},
            {"type": "tool.call", "name": "finish_session", "args_preview": {"summary": summary}},
            {"type": "session.stop", "reason": "finish_session", "summary": summary},
        )
    assert merge_message.finish_summaries(layout) == ("Added stats.",)


def test_bad_child_records_do_not_hide_or_reorder_merges(tmp_path: pathlib.Path) -> None:
    """Each child contributes once, at its first successful merge in journal order."""
    from agent6.app import merge_message

    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="parent")
    merged = {"status": "merged"}
    children = [
        None,
        {"session_id": "a", "merge": "merged"},
        {"session_id": "b", "merge": merged},
        {"session_id": "a", "merge": merged},
    ]
    _journal(
        layout.session_dir,
        {"type": "parallel.returned", "children": 2},
        {"type": "parallel.returned", "children": children},
        {"type": "parallel.child_merged", "child": "b", "status": "merged"},
    )
    for child in ("a", "b"):
        _journal(
            layout.session_dir.with_name(child),
            {"type": "session.stop", "reason": "silent_finish", "summary": child},
        )
    assert merge_message.finish_summaries(layout) == ("b", "a")


def test_an_explicit_child_merge_supplies_the_squash_body(tmp_path: pathlib.Path) -> None:
    """Only a successful merge_child contributes a closing statement to the parent."""
    from agent6.app import merge_message

    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="parent")
    merged = {"type": "parallel.child_merged", "group": "p1", "status": "merged"}
    _journal(
        layout.session_dir,
        {**merged, "child": "other", "status": "conflict"},
        {**merged, "child": "chosen"},
    )
    for child in ("other", "chosen"):
        _journal(
            layout.session_dir.with_name(child),
            {"type": "session.stop", "reason": "silent_finish", "summary": f"Work from {child}."},
        )
    assert merge_message.finish_summaries(layout) == ("Work from chosen.",)


def test_a_child_cycle_collects_each_sessions_statement_once(tmp_path: pathlib.Path) -> None:
    """A reference back to the parent must not restart the summary walk."""
    from agent6.app import merge_message

    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="parent")
    for session, child in (("parent", "child"), ("child", "parent")):
        _journal(
            layout.session_dir.with_name(session),
            {
                "type": "parallel.returned",
                "children": [{"session_id": child, "merge": {"status": "merged"}}],
            },
            {"type": "session.stop", "reason": "silent_finish", "summary": f"Work from {session}."},
        )
    assert merge_message.finish_summaries(layout) == ("Work from child.", "Work from parent.")
