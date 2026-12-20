"""A refused launch reports the reason through the parent dispatch."""

from __future__ import annotations

import pathlib

import pytest

from agent6 import child_records, paths
from agent6.app.parallel import children
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.ui.cli import parallel
from agent6.vcs.gitoxide import helper
from tests.unit import test_children_background as background


@pytest.fixture(params=["git", "gitoxide"])
def cfg(request: pytest.FixtureRequest, tmp_path: pathlib.Path) -> config_model.Config:
    if request.param == "gitoxide" and not helper.HELPER.is_file():
        pytest.skip("the agent6-gitoxide helper is not built")
    background._init_repo(tmp_path / "repo")
    config = config_model.Config.model_validate(
        {
            "git": {"backend": request.param, "worktree": {"base_dir": str(tmp_path / "clones")}},
            "models": {"default": {"model": "p/local"}},
            "providers": {"p": {"backend": "openai", "base_url": "http://127.0.0.1:1/v1"}},
        }
    )
    session_setup.apply_git_ops_policy(config)
    return config


def _dispatch(cfg: config_model.Config, repo: pathlib.Path) -> child_records.ChildResult:
    group = children.build_child_spawner(
        cfg,
        repo,
        paths.state_dir(repo),
        explicit_leaves=frozenset(),
        parent_session_id="co",
        runtime=parallel.child_runtime(),
    )
    try:
        (child,) = group([child_records.ChildTask(task="work", model=None)], "p1", at="HEAD")
        return child.result.result(timeout=15)
    finally:
        group.close()


def test_missing_identity_does_not_suggest_configuring_a_disposable_clone(
    cfg: config_model.Config, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The parent's repo-local identity does not travel into a fresh checkout."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AGENT6_ALLOW_ROOT", "1")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.delenv(f"GIT_{role}_NAME")
        monkeypatch.delenv(f"GIT_{role}_EMAIL")
    result = _dispatch(cfg, tmp_path / "repo")
    assert result.end.status == "never_started"
    reason = result.end.error
    assert "Git identity not configured" in reason
    assert "user.name" in reason and "user.email" in reason
    assert "git -C" not in reason
    assert "[git.commit]" in reason
