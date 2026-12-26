# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A session in a clone whose copy into the repository git refused, in part or whole.

Driven through `cli_main` with a scripted provider over a real git repository.
"""

from __future__ import annotations

import pathlib

import pytest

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
    said = capfd.readouterr().err
    assert said.count(f"WARNING: branch agent6/cl-FLAT01 could not be made in {repo}: ") == 1
    assert "refs/heads/agent6/cl-FLAT01" in said

    chain = ref_read.chain_ref_for("cl-FLAT01")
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
    repo = _repo(tmp_path, monkeypatch, backend, "auto_merge = true", "auto_prune = true")
    clones._git(repo, "branch", "agent6")
    clones._run(repo, monkeypatch, "cl-AUTO01")
    chain = ref_read.chain_ref_for("cl-AUTO01")
    assert f"auto_merged {chain} into main (tasks) -> " in capfd.readouterr().err
    assert clones._git(repo, "show", "main:new.txt") == "made by the run\n"
    # `git.auto_prune` deletes branches: the chain ref stays as the session's record.
    assert ref_read.chain_tip(repo, chain) is not None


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
