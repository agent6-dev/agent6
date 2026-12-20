"""Git records the run's identity even outside a run commit."""

from __future__ import annotations

import pathlib

import pytest

from agent6.app.session import setup
from agent6.config import model
from agent6.vcs.git import fetch, ops
from tests.unit import test_children_background as background


@pytest.mark.parametrize("operation", ["fetch", "tracking", "worktree", "stash"])
def test_git_ref_identity(tmp_path: pathlib.Path, operation: str) -> None:
    """The receiving reflog must not silently take the host identity."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    cfg = model.Config.model_validate(
        {
            "git": {
                "backend": "git",
                "commit": {"name": "Configured", "email": "configured@example.org"},
            }
        }
    )
    setup.apply_git_ops_policy(cfg)
    clone = tmp_path / "child"
    ops.clone_repo(repo, clone)
    tip = background._git(repo, "rev-parse", "HEAD")
    if operation == "fetch":
        ref = "refs/agent6/test/head"
        background._git(clone, "config", "core.logAllRefUpdates", "always")
        ops.fetch_branch(clone, repo, f"{tip}:{ref}", sender=None)
    elif operation == "tracking":
        ref = "refs/remotes/origin/other"
        fetch.move_tracking_refs(clone, "origin", {}, {ref: tip}, [])
    elif operation == "worktree":
        ref = "HEAD"
        linked = tmp_path / "linked"
        ops.add_worktree(clone, linked, tip)
        clone = linked
    else:
        ref = "refs/stash"
        (clone / "README.md").write_text("edited")
        ops.stash_tracked_changes(clone, "tracked")
    assert (
        background._git(clone, "reflog", "-1", "--format=%gn <%ge>", ref)
        == "Configured <configured@example.org>"
    )
