"""Prune inspects child and machine clones only below the launcher's anchors."""

from __future__ import annotations

import os
import pathlib
import sys

import pytest

from agent6 import errors, paths
from agent6.app import worktrees
from agent6.app.parallel import launch, wait
from agent6.config import model as config_model
from agent6.ui.cli import entry
from agent6.vcs.git import read as git_read
from tests.unit import test_child_start as child_start
from tests.unit import test_child_tree_cleanup as cleanup
from tests.unit import test_children_background as background

inside = cleanup.inside
operator_disk = child_start.operator_disk


def _clone(repo: pathlib.Path, group: pathlib.Path, *, machine: bool = False) -> pathlib.Path:
    """Leave a clone whose only tip the origin reaches."""
    clone = group / ("state-0000" if machine else "child-1")
    background._git(repo, "clone", "-q", str(repo), str(clone))
    if machine:
        background._git(clone, "update-ref", "refs/agent6/machine-m1/head", "HEAD")
    else:
        background._git(clone, "branch", f"agent6/{group.name}-l1")
    return clone


@pytest.mark.parametrize("machine", [False, True], ids=["child", "machine"])
@pytest.mark.parametrize("level", ["base", "repo", "group", "clone", ".git"])
def test_prune_stops_at_the_first_link(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    level: str,
    machine: bool,
) -> None:
    """A linked component took both the Git probe and the group deletion outside the base."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    monkeypatch.chdir(repo)
    config = tmp_path / "config.toml"
    config.write_text('[git.worktree]\nbase_dir = "inside"\n')
    base = repo / "inside"
    scoped = base / paths.repo_id(repo)
    group = scoped / ("machine-m1" if machine else "parent-p1")
    clone = _clone(repo, group, machine=machine)
    link = {"base": base, "repo": scoped, "group": group, "clone": clone, ".git": clone / ".git"}[
        level
    ]
    link.symlink_to(link.rename(tmp_path / "outside"))
    branches = git_read.list_run_branches

    def probe(path: pathlib.Path) -> tuple[str, ...]:
        assert path == repo, f"prune reached Git through {link}"
        return branches(path)

    monkeypatch.setattr(git_read, "list_run_branches", probe)
    assert entry.main(["--config", str(config), "sessions", "prune"]) == 0
    out, err = capsys.readouterr()
    if level in {"base", "repo"}:
        assert "sweep skipped" in err and f"{link}:" in err
        assert "nothing to prune" not in out
    else:
        assert "clone groups: swept 0, kept 1" in out
        assert str(group) in out and str(link) in out
    assert "symlink" in out + err or "symbolic link" in out + err
    assert link.is_symlink() and (clone / ".git/HEAD").is_file()


@pytest.mark.parametrize("bad", ["link", "missing"])
def test_unreadable_sibling_keeps_the_group_but_not_another_group(
    inside: tuple[pathlib.Path, config_model.Config], bad: str
) -> None:
    """Filtering out an unreadable .git deleted the clone with its clean sibling."""
    repo, cfg = inside
    group = worktrees.place(cfg, repo, "parent-p1")
    first = _clone(repo, group)
    second = group / "child-2"
    second.mkdir()
    if bad == "link":
        (second / ".git").symlink_to(repo / "absent")
    other = _clone(repo, group.with_name("machine-m1"), machine=True)
    kept: list[tuple[pathlib.Path, str]] = []
    assert worktrees.sweep_group_clones(
        repo, cfg, note_keep=lambda path, why: kept.append((path, why))
    ) == (1, 1)
    assert first.exists() and second.exists() and not other.exists()
    assert kept[0][0] == group and str(second / ".git") in kept[0][1]


@pytest.mark.parametrize("replace_git", [False, True], ids=["clone", ".git"])
def test_prune_cannot_prove_work_safe_in_a_temporary_replacement(
    inside: tuple[pathlib.Path, config_model.Config],
    monkeypatch: pytest.MonkeyPatch,
    replace_git: bool,
) -> None:
    """A link to the origin during the commit check hid the clone's only copy of a commit."""
    repo, cfg = inside
    clone = _clone(repo, worktrees.place(cfg, repo, "machine-m1"), machine=True)
    background._git(clone, "commit", "--allow-empty", "-qm", "only here")
    original, target = (clone / ".git", repo / ".git") if replace_git else (clone, repo)
    tips = git_read.commit_tips

    def swap(path: pathlib.Path) -> tuple[str, ...]:
        moved = original.rename(original.with_name("moved"))
        original.symlink_to(target)
        try:
            return tips(path)
        finally:
            original.unlink()
            moved.rename(original)

    monkeypatch.setattr(git_read, "commit_tips", swap)
    assert worktrees.sweep_group_clones(repo, cfg) == (0, 1)
    assert (clone / ".git/HEAD").exists()


def test_prune_does_not_follow_the_root_reported_by_git(
    inside: tuple[pathlib.Path, config_model.Config], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checking Git's answer by name followed a new link at the clone."""
    repo, cfg = inside
    clone = _clone(repo, worktrees.place(cfg, repo, "parent-p1"))
    toplevel = git_read.toplevel
    stat = pathlib.Path.stat

    def probe(path: pathlib.Path, *, follow_symlinks: bool = True) -> os.stat_result:
        assert path != clone or not follow_symlinks, "prune probed the replacement"
        return stat(path, follow_symlinks=follow_symlinks)

    def swap(path: pathlib.Path) -> pathlib.Path | None:
        root = toplevel(path)
        clone.rename(clone.with_name("moved"))
        clone.symlink_to(repo)
        monkeypatch.setattr(pathlib.Path, "stat", probe)
        return root

    monkeypatch.setattr(git_read, "toplevel", swap)
    assert worktrees.sweep_group_clones(repo, cfg) == (0, 1)


@pytest.mark.parametrize("target", ["repo", "clone", ".git", "homes"])
def test_prune_rechecks_before_removal(
    inside: tuple[pathlib.Path, config_model.Config], monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """A swap after the final Git check redirected group or jail home removal."""
    repo, cfg = inside
    clone = _clone(repo, worktrees.place(cfg, repo, "parent-p1"))
    home = paths.jail_cache_home(clone)
    home.mkdir(parents=True)
    node = {
        "repo": clone.parent.parent,
        "clone": clone,
        ".git": clone / ".git",
        "homes": home.parent,
    }[target]
    reachable = git_read.commit_is_reachable

    def swap(path: pathlib.Path, sha: str) -> bool:
        assert reachable(path, sha)
        node.symlink_to(node.rename(repo.parent / "moved"))
        return True

    monkeypatch.setattr(git_read, "commit_is_reachable", swap)
    assert worktrees.sweep_group_clones(repo, cfg) == (0, 1)
    assert node.is_symlink() and home.is_dir() and (clone / ".git/HEAD").is_file()


@pytest.mark.parametrize("anchor", ["grant", "nested"])
def test_prune_follows_only_the_operator_link(operator_disk: pathlib.Path, anchor: str) -> None:
    """A link above a writable root does not authorize a second one below it."""
    outer = child_start._repo_on(operator_disk)
    root = operator_disk / "grant" if anchor == "grant" else outer
    root.mkdir(exist_ok=True)
    repo = outer
    if anchor == "nested":
        repo = _clone(outer, outer / "trees" / paths.repo_id(outer) / "parent-p1")
    alias = operator_disk / "alias"
    alias.symlink_to(root)
    cfg = config_model.Config.model_validate(
        {
            "git": {"worktree": {"base_dir": str(alias / "wt")}},
            "sandbox": {"extra_write_paths": [str(root)] if anchor == "grant" else []},
        }
    )
    base = root / "wt"
    group = worktrees.place(cfg, repo, "machine-m1")
    assert group == base / paths.repo_id(repo) / "machine-m1"
    assert worktrees.sweep_group_clones(repo, cfg) == (0, 0)
    assert not base.exists()
    other = operator_disk / "other"
    background._init_repo(other)
    foreign = _clone(other, base / paths.repo_id(other) / "machine-m1", machine=True)
    _clone(repo, group, machine=True)
    base.symlink_to(base.rename(operator_disk / "moved"))
    with pytest.raises(launch.LaunchError, match="wt"):
        worktrees.sweep_group_clones(repo, cfg)
    assert group.exists()
    base.unlink()
    (operator_disk / "moved").rename(base)
    assert worktrees.sweep_group_clones(repo, cfg) == (1, 0)
    assert foreign.exists() and not group.exists()


def test_prune_does_not_collapse_a_parent_below_the_checkout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Neither a lexical nor a physical collapse of a/.. identifies a safe base."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    monkeypatch.chdir(repo)
    (tmp_path / "outside/a").mkdir(parents=True)
    (repo / "a").symlink_to(tmp_path / "outside/a")
    config = tmp_path / "config.toml"
    config.write_text('[git.worktree]\nbase_dir = "a/../wt"\n')
    bases = (repo / "wt", tmp_path / "outside/wt", paths.worktree_base("auto"))
    clones = [
        _clone(repo, base / paths.repo_id(repo) / "machine-m1", machine=True) for base in bases
    ]
    assert entry.main(["--config", str(config), "sessions", "prune"]) == 0
    out, err = capsys.readouterr()
    assert "sweep skipped" in err and "git.worktree.base_dir" in err
    assert "a/../wt" in err and '"wt"' in err
    assert "nothing to prune" not in out
    assert all(clone.exists() for clone in clones)
    cfg = config_model.Config.model_validate({"git": {"worktree": {"base_dir": "a/../wt"}}})
    with pytest.raises(errors.OperatorError, match=r"git\.worktree\.base_dir"):
        worktrees.child_worktree_root(cfg, repo, "co-p1")


def test_dispatch_and_prune_use_the_same_sibling_base(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Prune finds a child dispatched under a leading parent and refuses a linked sibling."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    monkeypatch.chdir(repo)
    config = tmp_path / "config.toml"
    config.write_text('[git.worktree]\nbase_dir = "../wt"\n')
    cfg = config_model.Config.model_validate({"git": {"worktree": {"base_dir": "../wt"}}})
    directory = wait.child_dir(paths.state_dir(repo), "co-p1-l1", mode="run")
    monkeypatch.setattr(
        launch,
        "bootstrap_argv",
        lambda: [sys.executable, "-c", child_start._STARTED, str(directory)],
    )
    result = child_start._dispatch(cfg, repo, prepared=True)
    clone = tmp_path / "wt" / paths.repo_id(repo) / "co-p1/child-1"
    assert result.pid > 0 and result.spec.worktree == clone
    assert (clone / "work").read_text() == "keep"
    link = clone.with_name("child-2")
    link.symlink_to(repo / "absent")
    capsys.readouterr()
    assert entry.main(["--config", str(config), "sessions", "prune"]) == 0
    out = capsys.readouterr().out
    assert "clone groups: swept 0, kept 1" in out and str(link) in out
