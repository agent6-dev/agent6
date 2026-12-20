# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Where agent6 puts the worktrees it makes, and how a base inside a repository stays out of git."""

from __future__ import annotations

import pathlib
import subprocess

import pydantic
import pytest

from agent6 import errors, path_safety, paths
from agent6.app import worktrees
from agent6.app.parallel import directories
from agent6.app.parallel import launch as child_launch
from agent6.config import container_config
from agent6.config import model as config_model
from agent6.tools import index
from agent6.ui.cli import entry
from tests.unit import test_child_start as child_start

operator_disk = child_start.operator_disk

_CONTAINER = config_model.Config.model_validate({"sandbox": {"isolation": "container"}})


@pytest.fixture
def repo(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    return root


def test_local_levels_keep_the_cache_base_and_write_nothing_to_the_repository(
    repo: pathlib.Path,
) -> None:
    """Only a base inside the repository is excluded; the default sits in the cache."""
    placed = worktrees.place(config_model.Config(), repo, "run-1")
    assert placed == paths.cache_dir() / "worktrees" / paths.repo_id(repo) / "run-1"
    assert "worktrees" not in (repo / ".git/info/exclude").read_text(encoding="utf-8")


@pytest.mark.parametrize("prune", [False, True])
def test_sibling_base(repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, prune: bool) -> None:
    """Launch and prune accept a worktree base one level above the working directory."""
    monkeypatch.chdir(repo)
    if prune:
        config = repo.parent / "config.toml"
        config.write_text('[git.worktree]\nbase_dir = "../wt"\n')
        assert entry.main(["--config", str(config), "sessions", "prune"]) == 0
    else:
        cfg = config_model.Config.model_validate({"git": {"worktree": {"base_dir": "../wt"}}})
        group = repo.parent / "wt" / paths.repo_id(repo) / "run-1"
        assert worktrees.place(cfg, repo, "run-1") == group
        assert worktrees.child_worktree_root(cfg, repo, "run-1") == group


def test_under_a_container_the_base_is_inside_the_checkout_and_excluded_once(
    repo: pathlib.Path,
) -> None:
    """A tree in the cache has no path inside the container that mounts the workspace."""
    first = worktrees.place(_CONTAINER, repo, "run-1")
    worktrees.place(_CONTAINER, repo, "run-2")
    assert first == repo.resolve() / ".agent6/worktrees" / paths.repo_id(repo) / "run-1"
    exclude = (repo / ".git/info/exclude").read_text(encoding="utf-8").splitlines()
    assert exclude.count("/.agent6/worktrees/") == 1
    assert not (repo / ".gitignore").exists()


def test_a_rule_that_un_ignores_the_base_refuses_naming_its_key(repo: pathlib.Path) -> None:
    """Left visible, the run's own commits would take every worktree in."""
    (repo / ".gitignore").write_text("!/.agent6/\n!/.agent6/**\n", encoding="utf-8")
    with pytest.raises(errors.OperatorError, match=r"\[container\]\.worktree_base_dir"):
        worktrees.place(_CONTAINER, repo, "run-1")


def test_the_mounted_workspace_is_the_checkout_above_every_base(tmp_path: pathlib.Path) -> None:
    """A child of a child sits two bases deep; the container mounts the outermost checkout."""
    root = tmp_path / "repo"
    child = root / ".agent6/worktrees/repo-1/run-p1/child-1"
    reviewer = child / ".agent6/worktrees/child-2/panel/child-3"
    for tree in (child, reviewer):
        assert worktrees.mounted_workspace(_CONTAINER, tree) == root
        assert worktrees.holds(_CONTAINER, tree)
    assert worktrees.mounted_workspace(_CONTAINER, root) == root
    assert not worktrees.holds(_CONTAINER, root)
    assert not worktrees.holds(_CONTAINER, root / ".agent6")


def test_a_nested_session_anchors_at_the_outer_checkout(
    operator_disk: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """A command writing the outer checkout linked a child's group to move its panel's anchor."""
    # Host /tmp is itself an anchor, above any checkout under it.
    repo = child_start._repo_on(operator_disk)
    group = worktrees.place(_CONTAINER, repo, "run-p1")
    child = group / "child-1"
    subprocess.run(["git", "init", "-q", str(child)], check=True)
    other = tmp_path / "other"
    subprocess.run(["git", "init", "-q", str(other)], check=True)
    (other / "sub" / "child-1").mkdir(parents=True)
    panel = worktrees.child_worktree_root(_CONTAINER, child, "panel")
    assert directories.location(_CONTAINER, child, panel)[0] == repo.resolve()
    held = directories.Group(1)
    private = child_launch.launch_dir(paths.state_dir(child), "panel")
    group.rename(group.with_name("moved"))
    group.symlink_to(other / "sub")
    with pytest.raises(OSError, match="resolves to"):
        worktrees.child_worktree_root(_CONTAINER, child, "panel")
    held.open(_CONTAINER, group.with_name("moved") / "child-1", panel, private)
    with pytest.raises(child_launch.LaunchError, match=r"symlink|symbolic link"):
        held.check()
    held.settle(lambda *_: None)
    assert not (other / "sub" / "child-1" / ".agent6").exists()


def test_a_local_run_holds_only_trees_under_its_configured_base(tmp_path: pathlib.Path) -> None:
    cfg = config_model.Config.model_validate(
        {"git": {"worktree": {"base_dir": str(tmp_path / "wt")}}}
    )
    assert worktrees.holds(cfg, tmp_path / "wt/repo-1/run-p1/child-1")
    assert not worktrees.holds(cfg, tmp_path / "repo/.agent6/worktrees/repo-1/run-p1/child-1")


@pytest.mark.parametrize("value", ["", "/abs/trees", "../trees", ".agent6/../../trees"])
def test_the_container_base_must_stay_under_the_project_root(value: str) -> None:
    """The container reaches only the workspace it mounts."""
    with pytest.raises(pydantic.ValidationError, match=r"container\.worktree_base_dir"):
        container_config.ContainerConfig(worktree_base_dir=value)
    assert container_config.ContainerConfig().worktree_base_dir == ".agent6/worktrees"


@pytest.mark.needs_grammar(language="python")
def test_the_symbol_index_skips_the_directory_as_it_skips_git(tmp_path: pathlib.Path) -> None:
    """A parent's index read every child's copy of the repository."""
    (tmp_path / "mod.py").write_text("def kept():\n    pass\n", encoding="utf-8")
    copy = tmp_path / ".agent6/worktrees/repo-1/run-p1/child-1"
    copy.mkdir(parents=True)
    (copy / "mod.py").write_text("def kept():\n    pass\n", encoding="utf-8")
    symbols = index.SymbolIndex(path_safety.Workspace(tmp_path))
    assert [d.path for d in symbols.find_definition("kept")] == [tmp_path / "mod.py"]
    inside = index.SymbolIndex(path_safety.Workspace(copy))
    assert [d.path for d in inside.find_definition("kept")] == [copy / "mod.py"]
