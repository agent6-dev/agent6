# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A session in a clone whose copy into the repository git refused, in part or whole.

Driven through `cli_main` with a scripted provider over a real git repository.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
from typing import Any

import pytest

from agent6 import errors, paths
from agent6.app import execution_finish, fork_worktrees
from agent6.harness import run_chain
from agent6.providers import provider_types
from agent6.sessions import manifest as sessions_manifest
from agent6.sessions import process
from agent6.ui.cli import entry
from agent6.vcs.git import ref_read
from agent6.vcs.gitoxide import helper
from tests.unit import test_clone_worktree as clones


@pytest.fixture(autouse=True)
def _no_controlling_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agent6.portable.has_controlling_tty", lambda: False)


@pytest.fixture(
    params=[
        "git",
        pytest.param(
            "gitoxide",
            marks=pytest.mark.skipif(
                not helper.HELPER.is_file(), reason="the agent6-gitoxide helper is not built"
            ),
        ),
    ]
)
def backend(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def _repo(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, backend: str, *settings: str
) -> pathlib.Path:
    """Return a repository, the process cwd, whose sessions run with the `[git]` settings."""
    table = "\n".join(("[git]", f'backend = "{backend}"', *settings))
    return clones._repo(tmp_path, monkeypatch, f"\n{table}\n")


def _said(capfd: pytest.CaptureFixture[str], *argv: str, code: int = 0) -> tuple[str, str]:
    """Run one command and return what it printed to stdout and to stderr."""
    capfd.readouterr()
    assert entry.cli_main(list(argv)) == code
    return capfd.readouterr()


def test_a_refused_branch_leaves_the_chain_in_the_repository(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    backend: str,
) -> None:
    """One update carried both, so a branch named `agent6` lost the session's commits as well."""
    repo = _repo(tmp_path, monkeypatch, backend)
    clones._git(repo, "branch", "agent6")
    worktree = clones._run(repo, monkeypatch, "cl-FLAT01")
    end, said = capfd.readouterr()
    assert said.count(f"WARNING: branch agent6/cl-FLAT01 could not be made in {repo}: ") == 1
    assert "refs/heads/agent6/cl-FLAT01" in said

    chain = ref_read.chain_ref_for("cl-FLAT01")
    assert f"\nchanges are on {chain}\n  merge with:  agent6 sessions merge cl-FLAT01\n" in end
    tip = ref_read.chain_tip(repo, chain)
    assert tip is not None and tip == ref_read.chain_tip(worktree, chain)
    assert not ref_read.branch_exists(repo, "agent6/cl-FLAT01")

    out, _err = _said(capfd, "sessions", "show", "cl-FLAT01")
    assert (
        f"changes:    {chain} (no branch agent6/cl-FLAT01; the commits are kept);"
        " merge with: agent6 sessions merge cl-FLAT01\n"
    ) in out
    if backend == "git":  # `sessions diff` starts git itself, which gitoxide never does
        assert "+made by the run" in _said(capfd, "sessions", "diff", "cl-FLAT01")[0]
    assert tip[:12] in _said(capfd, "sessions", "commits", "cl-FLAT01")[0]
    _said(capfd, "sessions", "merge", "cl-FLAT01")
    assert clones._git(repo, "show", "main:new.txt") == "made by the run\n"


def test_auto_merge_takes_the_chain_where_the_branch_was_refused(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    backend: str,
) -> None:
    """It read the branch alone, and ended without a word where that was missing."""
    repo = _repo(tmp_path, monkeypatch, backend, "auto_merge = true", "auto_delete_branch = true")
    clones._git(repo, "branch", "agent6")
    clones._run(repo, monkeypatch, "cl-AUTO01")
    chain = ref_read.chain_ref_for("cl-AUTO01")
    assert f"auto_merged {chain} into main (tasks) -> " in capfd.readouterr().err
    assert clones._git(repo, "show", "main:new.txt") == "made by the run\n"
    # `git.auto_delete_branch` deletes branches: the chain ref stays as the session's record.
    assert ref_read.chain_tip(repo, chain) is not None


def test_a_last_copy_that_failed_skips_the_automatic_merge(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    backend: str,
) -> None:
    """Every checkpoint was copied, so the merge followed the warning of the failed last copy."""
    repo = _repo(tmp_path, monkeypatch, backend, "auto_merge = true", "auto_delete_branch = true")
    copy = execution_finish._copy_last_commits

    def full(_self: run_chain.RunChain) -> str:
        raise errors.GitError("disk full")

    def last_copy(*args: Any, **kwargs: Any) -> object:
        monkeypatch.setattr(run_chain.RunChain, "mirror", full)
        return copy(*args, **kwargs)

    monkeypatch.setattr(execution_finish, "_copy_last_commits", last_copy)
    before = ref_read.branch_tip_sha(repo, "main")
    worktree = clones._run(repo, monkeypatch, "cl-DISK01")
    said = capfd.readouterr().err

    failed = f"the session's commits could not be copied into {repo}: disk full;"
    assert f"WARNING: {failed} they are in its worktree {worktree}\n" in said
    skipped = f"the last copy of the session's commits into {repo} failed"
    assert f"[agent6] auto_merge skipped: {skipped}\n" in said
    assert "auto_merged" not in said and ref_read.branch_tip_sha(repo, "main") == before
    # `git.auto_delete_branch` deletes only after a merge.
    chain = ref_read.chain_tip(repo, ref_read.chain_ref_for("cl-DISK01"))
    assert chain is not None and chain == ref_read.branch_tip_sha(repo, "agent6/cl-DISK01")


def test_a_resume_refuses_a_clone_that_cannot_hold_the_branch(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    backend: str,
) -> None:
    """The repository's branch goes into the clone before a resume, or the resume does not start."""
    repo = _repo(tmp_path, monkeypatch, backend)
    worktree = clones._run(repo, monkeypatch, "cl-BACK01")
    clones._git(worktree, "branch", "-D", "agent6/cl-BACK01")
    clones._git(worktree, "branch", "agent6")
    clones._script(monkeypatch)
    _out, err = _said(capfd, "resume", "cl-BACK01", "--steer", "go on", code=1)
    assert (
        f"ERROR: cannot resume cl-BACK01: its worktree {worktree} has no copy of its commits and"
        " git could not fetch them: "
    ) in err
    assert "refs/heads/agent6/cl-BACK01" in err


def _locked(repo: pathlib.Path, session_id: str) -> pathlib.Path:
    """Make every copy of the session's chain fail, until the returned file is unlinked."""
    lock = repo / ".git" / f"{ref_read.chain_ref_for(session_id)}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.touch()
    return lock


def _uncopied(repo: pathlib.Path, session_id: str) -> fork_worktrees.UncopiedCommits | None:
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / session_id
    return fork_worktrees.uncopied_commits(
        repo, session_dir, sessions_manifest.read_manifest(session_dir)
    )


def test_every_reader_says_that_the_commits_are_only_in_the_worktree(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    backend: str,
) -> None:
    """The end named a branch that does not exist; the commands said that nothing was committed."""
    repo = _repo(tmp_path, monkeypatch, backend, "auto_merge = true")
    _locked(repo, "cl-LOST01")
    worktree = clones._run(repo, monkeypatch, "cl-LOST01")
    end, said = capfd.readouterr()

    lost = f"1 commit is only in the worktree {worktree}, not in this repository: "
    assert f"\n{lost}" in end
    assert "changes are on" not in end and "merge with:" not in end and "inspect:" not in end
    assert f"auto_merge skipped: {lost}" in said and "could not be copied" not in said
    (text,) = [line for line in end.splitlines() if line.startswith(lost)]
    assert "refs/agent6/cl-LOST01/head" in text.removeprefix(lost)  # git's own reason

    out, _err = _said(capfd, "sessions", "show", "cl-LOST01")
    assert f"changes:    {text}\n" in out
    for command in ("diff", "commits"):
        assert _said(capfd, "sessions", command, "cl-LOST01", code=2) == ("", f"ERROR: {text}\n")
    out, err = _said(capfd, "sessions", "merge", "cl-LOST01", code=2)
    assert (out, err) == ("", f"REFUSING: {text}\n")
    out, _err = _said(capfd, "sessions", "show", "cl-LOST01", "--json")
    assert "only in the worktree" not in out


def test_every_reader_names_the_later_commits_beside_the_copied_one(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    backend: str,
) -> None:
    """The first of three commits reached the repository, and every reader showed that one alone."""
    repo = _repo(tmp_path, monkeypatch, backend)
    worktree = clones._run(repo, monkeypatch, "cl-PART01")
    copied = ref_read.chain_tip(repo, ref_read.chain_ref_for("cl-PART01"))
    assert copied is not None
    _locked(repo, "cl-PART01")
    clones._script(monkeypatch, clones._edit("two.txt", "2\n"), clones._edit("three.txt", "3\n"))
    end, _err = _said(capfd, "resume", "cl-PART01", "--steer", "two more")

    lost = f"2 commits are only in the worktree {worktree}, not in this repository: "
    (text,) = [line for line in end.splitlines() if line.startswith(lost)]
    assert "changes are on" not in end and "merge with:" not in end and "inspect:" not in end
    out, _err = _said(capfd, "sessions", "show", "cl-PART01")
    assert f"changes:    agent6/cl-PART01 \u2192 merges into main; {text}\n" in out
    out, err = _said(capfd, "sessions", "commits", "cl-PART01")
    assert out.startswith(copied[:12]) and out.count("\n") == 1
    assert f"[agent6] WARNING: {text}\n" in err
    if backend == "git":
        out, err = _said(capfd, "sessions", "diff", "cl-PART01")
        assert "new.txt" in out and "two.txt" not in out
        assert f"[agent6] WARNING: {text}\n" in err
    assert _said(capfd, "sessions", "merge", "cl-PART01", code=2)[1] == f"REFUSING: {text}\n"


def test_a_run_that_stops_short_says_it_beside_the_resume(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """An end that is no finish named the resume command alone."""
    repo = _repo(tmp_path, monkeypatch, "git", "[harness]", "max_turns = 2")
    _locked(repo, "cl-STOP01")
    clones._script(monkeypatch, *[clones._edit(f"{n}.txt", "x\n") for n in range(5)])
    entry.cli_main(["run", "--worktree", "--session-id", "cl-STOP01", "add files"])
    out = capfd.readouterr().out
    assert "\n2 commits are only in the worktree " in out
    assert "resume with:  agent6 resume cl-STOP01" in out


def test_an_interrupted_run_says_it_beside_the_resume(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """Ctrl-C ends a run with a block of its own, which named the resume command alone."""
    repo = _repo(tmp_path, monkeypatch, "git")
    _locked(repo, "cl-CTRL01")
    clones._script(monkeypatch, clones._edit("0.txt", "x\n"))
    answer = clones._Scripted.call

    def interrupted(self: clones._Scripted, **kw: Any) -> provider_types.ProviderResponse:
        if self.calls:
            raise KeyboardInterrupt
        return answer(self, **kw)

    monkeypatch.setattr(clones._Scripted, "call", interrupted)
    assert entry.cli_main(["run", "--worktree", "--session-id", "cl-CTRL01", "add it"]) == 130
    out, err = capfd.readouterr()
    assert "\n1 commit is only in the worktree " in out
    assert "resume with:  agent6 resume cl-CTRL01" in out
    assert "could not be copied" not in err


def test_a_session_with_nothing_of_its_own_in_the_worktree_names_no_commit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """A copied, a merged and pruned, a child's and a deleted clone hold no commit to name."""
    repo = _repo(tmp_path, monkeypatch, "git")
    clones._git(repo, "checkout", "-q", "--", "a.py")
    worktree = clones._run(repo, monkeypatch, "cl-NONE01")
    assert _uncopied(repo, "cl-NONE01") is None  # level with the repository

    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "cl-NONE01"
    record = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    _said(capfd, "sessions", "merge", "cl-NONE01", "--method", "squash")
    chain = ref_read.chain_ref_for("cl-NONE01")
    clones._git(repo, "branch", "-D", "agent6/cl-NONE01")
    clones._git(repo, "update-ref", "-d", chain)
    assert worktree.is_dir() and _uncopied(repo, "cl-NONE01") is None  # its chain was pruned

    def rewrite(**changes: object) -> None:
        text = json.dumps({**record, **changes})
        (session_dir / "manifest.json").write_text(text, encoding="utf-8")

    rewrite()
    found = _uncopied(repo, "cl-NONE01")
    assert found == fork_worktrees.UncopiedCommits(1, worktree, "", beside=False)
    assert found.text == f"1 commit is only in the worktree {worktree}, not in this repository"
    process.write_worker_pid(session_dir, os.getpid())
    assert _uncopied(repo, "cl-NONE01") is None  # a live worker's copy may be under way
    process.write_worker_pid(session_dir, 999_999_999)
    rewrite(parallel={"group": "p-p1", "number": 1, "parent": "p"})
    assert _uncopied(repo, "cl-NONE01") is None  # a child's commits wait for its parent
    rewrite()
    shutil.rmtree(worktree)
    assert _uncopied(repo, "cl-NONE01") is None
    out, _err = _said(capfd, "sessions", "show", "cl-NONE01")
    assert "changes:    none (the session made no commit)\n" in out


@pytest.mark.usefixtures("linked_worktrees")
def test_a_linked_worktree_holds_no_commit_of_its_own(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its commits are the repository's as they are made."""
    repo = _repo(tmp_path, monkeypatch, "git")
    clones._run(repo, monkeypatch, "wt-LINK01")
    assert _uncopied(repo, "wt-LINK01") is None


def _chain(where: pathlib.Path, repo: pathlib.Path, session_id: str) -> list[str]:
    """Return the files that the session's chain adds in a repository, a commit each."""
    base = clones._manifest(repo, session_id).base_sha
    log = f"{base}..{ref_read.chain_ref_for(session_id)}"
    return clones._git(where, "log", "--reverse", "--name-only", "--format=", log).split()


@pytest.mark.parametrize("copied", [False, True], ids=["none copied", "one of three copied"])
@pytest.mark.parametrize("mended", [True, False], ids=["cause gone", "cause there"])
def test_a_resume_keeps_the_commits_that_a_failed_copy_left(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    backend: str,
    copied: bool,
    mended: bool,
) -> None:
    """The repository's older chain replaced the clone's, and the later commits left it."""
    repo = _repo(tmp_path, monkeypatch, backend)
    lock = None if copied else _locked(repo, "cl-KEEP01")
    worktree = clones._run(repo, monkeypatch, "cl-KEEP01")
    held = ["new.txt"]
    if lock is None:
        lock = _locked(repo, "cl-KEEP01")
        clones._script(monkeypatch, clones._edit("b.txt", "2\n"), clones._edit("c.txt", "3\n"))
        _said(capfd, "resume", "cl-KEEP01", "--steer", "two more")
        held += ["b.txt", "c.txt"]
    assert _chain(worktree, repo, "cl-KEEP01") == held
    assert ref_read.chain_tip(repo, ref_read.chain_ref_for("cl-KEEP01")) != ref_read.chain_tip(
        worktree, ref_read.chain_ref_for("cl-KEEP01")
    )

    if mended:
        lock.unlink()
    before_the_first_turn: list[list[str]] = []

    def work(clone: pathlib.Path) -> None:
        before_the_first_turn.append(_chain(repo, repo, "cl-KEEP01") if mended else held)
        (clone / "d.txt").write_text("4\n", encoding="utf-8")

    clones._works(monkeypatch, repo, "cl-KEEP01", work)
    end, _err = _said(capfd, "resume", "cl-KEEP01", "--steer", "one more")

    assert before_the_first_turn == [held]
    held.append("d.txt")
    assert _chain(worktree, repo, "cl-KEEP01") == held
    if mended:
        assert _chain(repo, repo, "cl-KEEP01") == held
        assert "\nchanges are on agent6/cl-KEEP01\n" in end
        assert ref_read.branch_tip_sha(repo, "agent6/cl-KEEP01") == ref_read.chain_tip(
            repo, ref_read.chain_ref_for("cl-KEEP01")
        )
    else:
        lost = len(held) - copied
        assert f"\n{lost} commits are only in the worktree {worktree}, not in this" in end


def test_a_resume_of_a_clone_ahead_refuses_an_operators_commit_on_the_branch(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    backend: str,
) -> None:
    """The operator's commit on `agent6/ID` is no older chain: the refusal names it, as ever."""
    repo = _repo(tmp_path, monkeypatch, backend)
    clones._git(repo, "checkout", "-q", "--", "a.py")
    clones._run(repo, monkeypatch, "cl-THEIR1")
    lock = _locked(repo, "cl-THEIR1")
    clones._script(monkeypatch, clones._edit("b.txt", "2\n"))
    _said(capfd, "resume", "cl-THEIR1", "--steer", "one more")
    lock.unlink()
    clones._git(repo, "checkout", "-q", "agent6/cl-THEIR1")
    clones._git(repo, "commit", "-q", "--allow-empty", "-m", "the operator's")
    theirs = clones._git(repo, "rev-parse", "HEAD").strip()
    clones._git(repo, "checkout", "-q", "main")

    clones._script(monkeypatch)
    _out, err = _said(capfd, "resume", "cl-THEIR1", "--steer", "go on", code=2)
    refusal = f"REFUSING: agent6/cl-THEIR1 is at {theirs[:12]}, a commit this session's chain"
    assert refusal in err
