# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Where the gitoxide twins of a local fetch, a clone and a worktree add may open a repository."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest

from agent6 import errors, kinds, paths
from agent6.config import model as config_model
from agent6.tools import git_jail
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import worktree_ops
from agent6.vcs.gitoxide import helper
from tests import jail_cases


def _stub(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Put a helper in place that only marks that it started; return the mark's path."""
    started = tmp_path / "started"
    stub = tmp_path / "agent6-gitoxide"
    stub.write_text(f"#!{sys.executable}\nopen({str(started)!r}, 'w')\n", encoding="utf-8")
    stub.chmod(0o755)
    monkeypatch.setattr(helper, "HELPER", stub)
    return started


@pytest.mark.parametrize("isolation", ["full", "partial"])
def test_a_fetch_git_would_serve_from_a_jail_refuses_and_starts_no_helper(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: kinds.IsolationLevel
) -> None:
    """A workspace's clone is the model's to write; the helper reads on the host, unconfined."""
    started = _stub(tmp_path, monkeypatch)
    sender = kinds.JailPolicy(cwd=tmp_path, argv=(), isolation=isolation)
    with (
        git_policy.use(git_policy.GitPolicy(backend="gitoxide")),
        pytest.raises(errors.OperatorError, match=f'"{isolation}" jail'),
    ):
        worktree_ops.fetch_branch(tmp_path, tmp_path / "clone", "HEAD:refs/x", sender=sender)
    assert not started.exists()


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_fetch_naming_no_sender_from_a_recorded_repository_refuses_and_starts_no_helper(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: kinds.IsolationLevel
) -> None:
    """The helper fetched from a recorded repository on the host and copied what its `.git` names.

    git runs that fetch's sending side in the repository's git jail.
    """
    started = _stub(tmp_path, monkeypatch)
    source = tmp_path / "source"
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    paths.write_git_exposure(source, paths.GitExposure(isolation, None))
    config = config_model.Config.model_validate(
        {"git": {"backend": "gitoxide"}, "sandbox": {"isolation": isolation, "protect_git": "off"}}
    )
    jailed = git_policy.GitPolicy(backend="gitoxide", jail=git_jail.opener(config))

    with git_policy.use(jailed), pytest.raises(errors.OperatorError) as refused:
        worktree_ops.fetch_branch(tmp_path / "into", source, "HEAD:refs/x", sender=None)

    assert str(refused.value) == (
        f'git.backend = "gitoxide" cannot fetch from {source}: git reads that workspace under'
        f' its sandbox.isolation = "{isolation}" jail, and the agent6-gitoxide helper runs on'
        ' the host; set git.backend = "git" to run git'
    )
    assert not started.exists()


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_clone_of_a_recorded_repository_refuses_and_starts_no_helper(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: kinds.IsolationLevel
) -> None:
    """The helper cloned a recorded repository on the host and copied what its `.git` names."""
    started = _stub(tmp_path, monkeypatch)
    origin = tmp_path / "origin"
    subprocess.run(["git", "init", "-q", str(origin)], check=True)
    paths.write_git_exposure(origin, paths.GitExposure(isolation, None))
    config = config_model.Config.model_validate(
        {"git": {"backend": "gitoxide"}, "sandbox": {"isolation": isolation, "protect_git": "off"}}
    )
    jailed = git_policy.GitPolicy(backend="gitoxide", jail=git_jail.opener(config))

    with git_policy.use(jailed), pytest.raises(errors.OperatorError) as refused:
        worktree_ops.clone_repo(origin, tmp_path / "clone")

    assert str(refused.value) == (
        f'git.backend = "gitoxide" cannot clone {origin}: git reads that repository under its'
        f' sandbox.isolation = "{isolation}" jail, and the agent6-gitoxide helper runs on the'
        ' host; set git.backend = "git" to run git'
    )
    assert not started.exists()


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_linked_worktree_of_a_recorded_repository_refuses_and_starts_no_helper(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: kinds.IsolationLevel
) -> None:
    """The helper added a recorded repository's worktree on the host, where its `.git` leads."""
    started = _stub(tmp_path, monkeypatch)
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    paths.write_git_exposure(repo, paths.GitExposure(isolation, None))
    config = config_model.Config.model_validate(
        {"git": {"backend": "gitoxide"}, "sandbox": {"isolation": isolation, "protect_git": "off"}}
    )
    jailed = git_policy.GitPolicy(backend="gitoxide", jail=git_jail.opener(config))
    dest = tmp_path / "worktrees" / "fork"

    with git_policy.use(jailed), pytest.raises(errors.OperatorError) as refused:
        worktree_ops.add_worktree(repo, dest, "HEAD")

    assert str(refused.value) == (
        f'git.backend = "gitoxide" cannot add a linked worktree of {repo}: git writes that'
        f' repository under its sandbox.isolation = "{isolation}" jail, and the agent6-gitoxide'
        ' helper runs on the host; set git.backend = "git" to run git'
    )
    assert not started.exists()
    assert not dest.parent.exists()
