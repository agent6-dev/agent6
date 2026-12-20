"""Git records the run's identity even outside a run commit."""

from __future__ import annotations

import json
import os
import pathlib

import pytest

from agent6 import child_records, paths
from agent6.app import worktrees
from agent6.app.parallel import children, launch
from agent6.app.session import setup
from agent6.config import model
from agent6.harness import loop_snapshot
from agent6.harness.parallel import repo as child_repo
from agent6.ui.cli import parallel
from agent6.vcs.git import fetch, ref_read, worktree_ops
from agent6.vcs.gitoxide import helper
from tests import child_env
from tests.unit import test_children_background as background


@pytest.fixture(params=["git", "gitoxide"])
def cfg(request: pytest.FixtureRequest, tmp_path: pathlib.Path) -> model.Config:
    if request.param == "gitoxide" and not helper.HELPER.is_file():
        pytest.skip("the agent6-gitoxide helper is not built")
    return model.Config.model_validate(
        {
            "git": {
                "backend": request.param,
                "commit": {"name": "Configured", "email": "configured@example.org"},
                "worktree": {"base_dir": str(tmp_path / "clones")},
            },
            "sandbox": {"isolation": "none" if request.param == "gitoxide" else "auto"},
        }
    )


@pytest.mark.parametrize("cfg", ["git"], indirect=True)
@pytest.mark.parametrize("operation", ["tracking", "worktree", "stash", "stash_paths"])
def test_git_ref_identity(tmp_path: pathlib.Path, operation: str, cfg: model.Config) -> None:
    """The receiving reflog must not silently take the host identity."""
    setup.apply_git_ops_policy(cfg)
    repo = tmp_path / "repo"
    background._init_repo(repo)
    clone = tmp_path / "child"
    worktree_ops.clone_repo(repo, clone)
    tip = background._git(repo, "rev-parse", "HEAD")
    if operation == "tracking":
        ref = "refs/remotes/origin/other"
        fetch.move_tracking_refs(clone, "origin", {}, {ref: tip}, [])
    elif operation == "worktree":
        ref = "HEAD"
        linked = tmp_path / "linked"
        worktree_ops.add_worktree(clone, linked, tip)
        clone = linked
    else:
        ref = "refs/stash"
        (clone / "README.md").write_text("edited")
        worktree_ops.stash_tracked_changes(
            clone, "tracked", ["README.md"] if operation == "stash_paths" else []
        )
    assert (
        background._git(clone, "reflog", "-1", "--format=%gn <%ge>", ref)
        == "Configured <configured@example.org>"
    )


def _clear_identity(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for role in ("AUTHOR", "COMMITTER"):
        for field in ("NAME", "EMAIL"):
            monkeypatch.delenv(f"GIT_{role}_{field}")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("HOME", str(tmp_path))


def test_fresh_continuation_fetch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, cfg: model.Config
) -> None:
    """A restored child with a commit writes its chain reflog before bootstrap."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    sid = "co-p1-l1"
    directory = child_env.create_record(repo, sid, parent="co")
    manifest = directory / "manifest.json"
    base = background._git(repo, "rev-parse", "HEAD")
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "base_sha": base}))
    snapshot = loop_snapshot.SessionSnapshot(
        system="",
        messages=[],
        tool_calls=0,
        next_turn=1,
        root_task_id=None,
        original_task="work",
        verify_command=(),
    )
    (directory / "loop_state.json").write_text(snapshot.model_dump_json())
    background._git(repo, "checkout", "-qb", ref_read.run_branch_for(sid))
    background._git(repo, "commit", "-qm", "child", "--allow-empty")
    tip = background._git(repo, "rev-parse", "HEAD")
    background._git(repo, "checkout", "-q", "-")
    _clear_identity(tmp_path, monkeypatch)
    setup.apply_git_ops_policy(cfg)
    checkout = worktree_ops.checkout_detached

    def log_all(root: pathlib.Path, rev: str) -> None:
        checkout(root, rev)
        keys = background._git(root, "config", "--local", "--name-only", "--list").splitlines()
        assert {"user.name", "user.email"}.isdisjoint(keys)
        background._git(root, "config", "core.logAllRefUpdates", "always")

    captured: list[str] = []

    def bootstrap() -> list[str]:
        root = worktrees.child_worktree_root(cfg, repo, "co-p1") / "child-1"
        captured.append(
            background._git(
                root, "reflog", "-1", "--format=%H %gn <%ge>", ref_read.chain_ref_for(sid)
            )
        )
        return [str(tmp_path / "missing")]

    monkeypatch.setattr(worktree_ops, "checkout_detached", log_all)
    monkeypatch.setattr(launch, "bootstrap_argv", bootstrap)
    group = children.build_child_spawner(
        cfg,
        repo,
        paths.state_dir(repo),
        explicit_leaves=frozenset(),
        parent_session_id="co",
        runtime=parallel.child_runtime(),
    )
    try:
        continuation = child_records.ChildContinuation(1, "finish", fresh=True, commits=1)
        (child,) = group([child_records.ChildTask("work", None, continuation=continuation)], "p1")
        result = child.result.result(timeout=15)
    finally:
        group.close()
    assert "failed to start" in result.end.error
    assert captured == [f"{tip} Configured <configured@example.org>"]


@pytest.mark.parametrize("local", [False, True], ids=["no-local", "conflicting-local"])
def test_child_import_ref_identity(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, cfg: model.Config, local: bool
) -> None:
    """The imported branch takes the run's identity even when the parent sets its own."""
    cfg = cfg.with_sandbox_overrides(disable_sandbox=True)
    setup.apply_git_ops_policy(cfg)
    repo = tmp_path / "repo"
    background._init_repo(repo)
    clone = tmp_path / "child"
    child_repo.clone_worktree(repo, clone)
    directory = child_env.create_record(repo, "co-p1-l1", parent="co")
    branch = ref_read.run_branch_for(directory.name)
    background._git(clone, "checkout", "-qb", branch)
    background._git(clone, "commit", "-qm", "child", "--allow-empty")
    tip = background._git(clone, "rev-parse", "HEAD")
    _clear_identity(tmp_path, monkeypatch)
    if not local:
        background._git(repo, "config", "--remove-section", "user")

    imported = child_repo.import_run(repo, clone, branch, directory, cfg)

    assert (imported.ref, imported.tip) == (branch, tip)
    assert (
        background._git(repo, "reflog", "-1", "--format=%gn <%ge>", branch)
        == "Configured <configured@example.org>"
    )
