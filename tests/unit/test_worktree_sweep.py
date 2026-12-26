"""Prune inspects child and machine clones only below the launcher's anchors."""

from __future__ import annotations

import os
import pathlib
import shutil
import sys
from typing import Any

import pytest

from agent6 import child_records, errors, paths
from agent6.app import stop, worktrees
from agent6.app.parallel import launch, wait
from agent6.config import layer
from agent6.config import model as config_model
from agent6.sessions import layout, process
from agent6.sessions import manifest as sessions_manifest
from agent6.ui.cli import entry
from agent6.vcs.git import read as git_read
from agent6.vcs.git import ref_read
from tests import child_env, launch_env
from tests.unit import test_child_start as child_start
from tests.unit import test_child_tree_cleanup as cleanup
from tests.unit import test_children_background as background
from tests.unit import test_children_cli as children_cli
from tests.unit import test_parent_stop as parent_stop
from tests.unit import test_stop_reply as stop_reply

inside = cleanup.inside
operator_disk = child_start.operator_disk


def _clone(repo: pathlib.Path, group: pathlib.Path, *, machine: bool = False) -> pathlib.Path:
    """Leave a clone whose only tip the origin reaches."""
    clone = group / ("state-0000" if machine else "child-1")
    background._git(repo, "clone", "-q", str(repo), str(clone))
    if machine:
        background._git(clone, "update-ref", "refs/agent6/machine-m1/head", "HEAD")
    else:
        sid = f"{group.name}-l1"
        background._git(clone, "branch", f"agent6/{sid}")
        cleanup._launch(paths.state_dir(repo), child_records.ChildSpec(1, sid, clone, None))
        child_env.create_record(repo, sid)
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
    branches = ref_read.list_run_branches

    def probe(path: pathlib.Path) -> tuple[str, ...]:
        assert path == repo, f"prune reached Git through {link}"
        return branches(path)

    monkeypatch.setattr(ref_read, "list_run_branches", probe)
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
    tips = ref_read.commit_tips

    def swap(path: pathlib.Path) -> tuple[str, ...]:
        moved = original.rename(original.with_name("moved"))
        original.symlink_to(target)
        try:
            return tips(path)
        finally:
            original.unlink()
            moved.rename(original)

    monkeypatch.setattr(ref_read, "commit_tips", swap)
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


@pytest.mark.parametrize("target", ["repo", "group", "clone", ".git", "homes", "home"])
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
        "group": clone.parent,
        "clone": clone,
        ".git": clone / ".git",
        "homes": home.parent,
        "home": home,
    }[target]
    reachable = ref_read.commit_is_reachable

    def swap(path: pathlib.Path, sha: str) -> bool:
        assert reachable(path, sha)
        moved = node.rename(repo.parent / "moved")
        if target in ("home", "group"):
            node.mkdir()
            (node / "sentinel").write_text("replacement")
        else:
            node.symlink_to(moved)
        return True

    monkeypatch.setattr(ref_read, "commit_is_reachable", swap)
    assert worktrees.sweep_group_clones(repo, cfg) == (0, 1)
    if target in ("home", "group"):
        assert (node / "sentinel").read_text() == "replacement"
        assert home.is_dir() and (repo.parent / "moved").is_dir()
        original = repo.parent / "moved/child-1" if target == "group" else clone
        assert (original / ".git/HEAD").is_file()
    else:
        assert node.is_symlink() and home.is_dir() and (clone / ".git/HEAD").is_file()


@pytest.mark.parametrize(
    "issue", ["missing", "legacy", "malformed", "session", "foreign", "git", "clone"]
)
def test_prune_requires_the_childs_private_receipt(
    inside: tuple[pathlib.Path, config_model.Config], issue: str
) -> None:
    """A reachable branch and a familiar path authorized removal of another checkout's files."""
    repo, cfg = inside
    group = worktrees.place(cfg, repo, "parent-p1")
    clone = _clone(repo, group)
    private = layout.launch_dir(paths.state_dir(repo), group.name)
    path = private / "child-1.json"
    saved = launch.read_file(path)
    assert saved.clone is not None
    home = paths.jail_cache_home_of(saved.clone.state.name)
    home.mkdir(parents=True)
    foreign = repo.parent / "foreign"
    background._init_repo(foreign)
    other = paths.jail_cache_home(foreign)
    other.mkdir(parents=True)
    if issue == "missing":
        path.unlink()
    elif issue == "legacy":
        launch.write(private, saved.model_copy(update={"clone": None}))
    elif issue == "malformed":
        path.write_text("{not a launch}")
    elif issue == "session":
        launch.write(private, saved.model_copy(update={"session_id": "other"}))
    elif issue == "foreign":
        receipt = saved.clone.model_copy(update={"state": paths.state_dir(foreign)})
        launch.write(private, saved.model_copy(update={"clone": receipt}))
    elif issue == "git":
        git = clone / ".git"
        shutil.copytree(git.rename(repo.parent / "moved"), git)
    else:
        moved = clone.rename(repo.parent / "moved")
        clone.mkdir()
        for item in moved.iterdir():
            item.rename(clone / item.name)
    kept: list[str] = []
    assert worktrees.sweep_group_clones(
        repo, cfg, note_keep=lambda _path, why: kept.append(why)
    ) == (0, 1)
    assert "launch" in kept[0] and str(clone) in kept[0]
    assert home.is_dir() and other.is_dir() and (clone / ".git/HEAD").is_file()


@pytest.mark.parametrize("issue", ["unconfirmed", "prefix", "descendant", "unbound"])
def test_one_unproved_attempt_keeps_all_checkouts_and_homes(
    inside: tuple[pathlib.Path, config_model.Config], issue: str
) -> None:
    """A run ref appeared before a session, and a longer id passed for the missing record."""
    repo, cfg = inside
    first, _, one = cleanup._child(repo, cfg)
    second, private, two = cleanup._child(repo, cfg, 2)
    child_env.create_record(repo, first.session_id)
    background._git(second.worktree, "branch", f"agent6/{second.session_id}")
    reason = "no child session record"
    if issue == "prefix":
        child_env.create_record(repo, second.session_id + "0")
    elif issue in ("descendant", "unbound"):
        child_env.create_record(repo, second.session_id)
        if issue == "descendant":
            reviewer = child_env.create_record(
                repo, "parent-p1-l2-p1-l1", parent=second.session_id, mode="reviewer"
            )
            process.write_worker_pid(reviewer, os.getpid())
            reason = "live child or descendant"
        else:
            (private / "child-2.json").unlink()
            reason = "launch"
    kept: list[str] = []
    assert worktrees.sweep_group_clones(
        repo, cfg, note_keep=lambda _path, why: kept.append(why)
    ) == (0, 1)
    assert reason in kept[0]
    if issue in ("unconfirmed", "prefix"):
        assert "work is saved" in kept[0]
    for spec, receipt in ((first, one), (second, two)):
        assert (spec.worktree / ".git/HEAD").is_file()
        assert paths.jail_cache_home_of(receipt.state.name).is_dir()


@pytest.mark.parametrize("sibling", ["notes", "child-2", "child-backup"])
def test_prune_reports_an_unexpected_sibling_on_each_sweep(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sibling: str,
) -> None:
    """Prune reported a nonempty group as swept and dropped the known clone and home."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    monkeypatch.chdir(repo)
    group = worktrees.place(config_model.Config(), repo, "parent-p1")
    clone = _clone(repo, group)
    home = paths.jail_cache_home(clone)
    home.mkdir(parents=True)
    unknown = group / sibling
    if sibling == "child-backup":
        background._git(repo, "clone", "-q", str(repo), str(unknown))
        background._git(unknown, "branch", "agent6/parent-p1-lbackup")
    else:
        unknown.write_text("keep")
    for _ in range(2):
        assert entry.main(["sessions", "prune"]) == 0
        out = capsys.readouterr().out
        assert "clone groups: swept 0, kept 1" in out and str(unknown) in out
        assert unknown.exists() and home.exists() and (clone / ".git/HEAD").exists()
    unknown.rename(tmp_path / "saved")
    assert entry.main(["sessions", "prune"]) == 0
    assert "clone groups: swept 1, kept 0" in capsys.readouterr().out
    assert not group.exists() and not home.exists()
    assert entry.main(["sessions", "prune"]) == 0
    assert "nothing to prune" in capsys.readouterr().out


@pytest.mark.parametrize("issue", ["late-file", "failed", "group-failed", "swap"])
def test_prune_reports_a_group_that_survives_removal(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    issue: str,
) -> None:
    """A new sibling, a failed removal or a swap during deletion cannot count as a sweep."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    monkeypatch.chdir(repo)
    group = worktrees.place(config_model.Config(), repo, "parent-p1")
    clone = _clone(repo, group)
    home = paths.jail_cache_home(clone)
    home.mkdir(parents=True)
    rmdir = os.rmdir

    def interrupt(name: str, *, dir_fd: int | None = None) -> None:
        if name == home.name and issue == "failed":
            raise PermissionError
        if name == group.name and issue == "group-failed":
            raise PermissionError
        rmdir(name, dir_fd=dir_fd)
        if name == home.name and issue in ("swap", "late-file"):
            if issue == "swap":
                group.rename(tmp_path / "moved")
                clone.mkdir(parents=True)
            (group / "sentinel").write_text("replacement")

    with monkeypatch.context() as patch:
        patch.setattr(os, "rmdir", interrupt)
        assert entry.main(["sessions", "prune"]) == 0
    out = capsys.readouterr().out
    assert "clone groups: swept 0, kept 1" in out and str(group) in out
    if issue == "group-failed":
        assert "PermissionError" in out and group.exists()
    elif issue == "failed":
        assert "PermissionError" in out and str(home) in out
        assert home.exists() and clone.exists()
        assert entry.main(["sessions", "prune"]) == 0
        assert "clone groups: swept 1, kept 0" in capsys.readouterr().out
        assert not home.exists() and not group.exists()
    else:
        assert (group / "sentinel").read_text() == "replacement"
        if issue == "swap":
            assert "replaced" in out and (tmp_path / "moved/child-1/.git/HEAD").exists()
        else:
            assert "not empty" in out


@pytest.mark.parametrize("machine", [False, True], ids=["child", "machine"])
def test_prune_rechecks_idle_workers_after_checking_commits(
    inside: tuple[pathlib.Path, config_model.Config], monkeypatch: pytest.MonkeyPatch, machine: bool
) -> None:
    """A worker resumed while prune checked Git and lost its clone and home."""
    repo, cfg = inside
    group = worktrees.place(cfg, repo, "machine-m1" if machine else "parent-p1")
    clone = _clone(repo, group, machine=machine)
    home = paths.jail_cache_home(clone)
    home.mkdir(parents=True)
    session = paths.state_dir(repo) / ("machines/m1" if machine else "sessions/runs/parent-p1-l1")
    session.mkdir(parents=True, exist_ok=True)
    reachable = ref_read.commit_is_reachable

    def resume(path: pathlib.Path, sha: str) -> bool:
        assert reachable(path, sha)
        process.write_worker_pid(session, os.getpid())
        return True

    monkeypatch.setattr(ref_read, "commit_is_reachable", resume)
    kept: list[str] = []
    assert worktrees.sweep_group_clones(
        repo, cfg, note_keep=lambda _path, why: kept.append(why)
    ) == (0, 1)
    assert "live" in kept[0] and clone.exists() and home.exists()


@pytest.mark.parametrize("lookalike", [False, True], ids=["other-machine", "branch"])
def test_machine_clone_needs_its_own_chain(
    inside: tuple[pathlib.Path, config_model.Config], lookalike: bool
) -> None:
    """An unrelated ref or a branch named like the chain passed as the machine's chain."""
    repo, cfg = inside
    group = worktrees.place(cfg, repo, "machine-m2")
    clone = _clone(repo, group, machine=True)
    if lookalike:
        background._git(clone, "branch", "refs/agent6/machine-m2/head")
    home = paths.jail_cache_home(clone)
    home.mkdir(parents=True)
    kept: list[str] = []
    assert worktrees.sweep_group_clones(
        repo, cfg, note_keep=lambda _path, why: kept.append(why)
    ) == (0, 1)
    assert "chain" in kept[0] and clone.exists() and home.exists()
    background._git(clone, "update-ref", "refs/agent6/machine-m2/head", "HEAD")
    assert worktrees.sweep_group_clones(repo, cfg) == (1, 0)
    assert not group.exists() and not home.exists()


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
    cfg = child_env.clone_config(pathlib.Path("../wt"))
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


def _parent_in_a_worktree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *, stopped: bool
) -> tuple[pathlib.Path, pathlib.Path]:
    """Run a parent in its own worktree and leave the clone of its one child.

    The child stops with its parent, or its work merges and the cleanup of its clone never runs.

    Returns:
        The parent's worktree and the group that holds the child's clone.
    """
    parent = parent_stop.prepare(tmp_path, monkeypatch)

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        turn = children_cli._turn(body)
        if "PARENT:" in children_cli._first_task(body):
            return [
                ("parallel", {"task": "CHILD"}),
                ("read_background", {"id": f"{parent.name}-p1-l1", "wait_s": 120}),
                ("read_file", {"path": "README.md"}),
                [("update_task", {"id": "0002", "status": "passed"}), launch_env.FINISH],
            ][min(turn, 3)]
        if stopped:
            stop.stop_session(parent, request_only=True)
            return launch_env.FINISH
        edit = ("apply_edit", {"path": "child.txt", "new_string": "done\n"})
        return launch_env.FINISH if turn else edit

    def never_runs(*_args: object, **_kwargs: object) -> None:
        return None

    if not stopped:
        monkeypatch.setattr(worktrees, "cleanup", never_runs)
    assert stop_reply.run(parent, reply, "--worktree") == (130 if stopped else 0)
    worktree = sessions_manifest.read_manifest(parent).worktree
    assert worktree is not None
    cfg = layer.load_effective(pathlib.Path.cwd(), (tmp_path / "config.toml",)).config
    return worktree, worktrees.child_worktree_root(cfg, worktree, f"{parent.name}-p1")


@pytest.mark.parametrize(
    ("case", "why"),
    [
        ("finished", ""),
        ("commit", "commits this repo cannot reach; merge or archive the clone first"),
        ("steer", "the parent still needs this clone for its pending or stopped child"),
        ("live", "live child or descendant; stop it before pruning"),
    ],
)
def test_prune_sweeps_the_child_clones_of_a_session_in_its_own_worktree(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: str,
    why: str,
) -> None:
    """Prune removed the worktree a child's clone still needed, and never named the clone.

    The clones of such a session's children are in a folder named for its worktree.
    """
    worktree, group = _parent_in_a_worktree(tmp_path, monkeypatch, stopped=case == "steer")
    clone = group / "child-1"
    assert clone.is_dir()
    if case != "steer":
        assert entry.cli_main(["sessions", "merge", worktree.name, "--method", "squash"]) == 0
    if case == "commit":
        background._git(clone, "commit", "-q", "--allow-empty", "-m", "only here")
    elif case == "live":
        child = paths.state_dir(worktree) / "sessions" / "runs" / f"{group.name}-l1"
        process.write_worker_pid(child, os.getpid())
    capsys.readouterr()

    assert entry.main(["--config", str(tmp_path / "config.toml"), "sessions", "prune"]) == 0

    out = capsys.readouterr().out
    if why:
        assert f"kept clone group at {group} ({why})" in out
        assert f"kept {worktree.name}'s worktree (a child's clone still needs it)" in out
        assert "; clone groups: swept 0, kept 1; worktrees: removed 0, kept 1" in out
    else:
        assert f"removed {worktree.name}'s worktree (merged)" in out
        assert "; clone groups: swept 1, kept 0; worktrees: removed 1, kept 0" in out
    assert (worktree.exists(), clone.exists()) == (bool(why), bool(why))
