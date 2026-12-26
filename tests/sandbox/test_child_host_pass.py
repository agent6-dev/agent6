"""The child directory paths a jailed command can reach, driven through the real jail."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import subprocess
import sys
import tempfile

import pytest

from agent6 import child_records, kinds, paths
from agent6.app import worktrees
from agent6.app.parallel import children, directories, launch
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.harness import loop_snapshot
from agent6.harness.parallel import repo as child_repo
from agent6.sandbox import jail
from agent6.sessions import layout
from agent6.tools import policy as tools_policy
from agent6.ui.cli import parallel
from agent6.vcs.git import ref_read, worktree_ops
from tests import child_env, jail_cases
from tests.unit import test_child_reservations as reservations
from tests.unit import test_child_start as child_start
from tests.unit import test_child_tree_cleanup as tree_cleanup
from tests.unit import test_children_background as background
from tests.unit import test_children_cli as cli

operator_disk = child_start.operator_disk

# Moves a level of the clone's path aside and links its name to another folder.
_PLANT = ("/bin/sh", "-c", 'mv -T "$1" "$1.moved" && ln -sT "$2" "$1"', "plant")


def _jailed(
    root: pathlib.Path,
    cfg: config_model.Config,
    isolation: kinds.IsolationLevel,
    script: str,
    *args: pathlib.Path,
) -> None:
    """Run a shell script as a command of the session at `root`, and require it to succeed."""
    argv = ("/bin/sh", "-ec", script, "sh", *map(str, args))
    built = tools_policy.jail_policy(root, cfg, isolation, argv, network="none", timeout_s=30.0)
    result = jail.run_in_jail(built)
    assert result.returncode == 0, result


@pytest.mark.needs_namespaces
def test_a_parent_command_links_the_group_under_a_review_panel(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, operator_disk: pathlib.Path
) -> None:
    """A parent command moving a child's group cannot move the child's panel out of the checkout."""
    # Host /tmp is itself an anchor, above any checkout under it.
    repo = child_start._repo_on(operator_disk)
    # A relative base follows each session's cwd, so the panel lies in the child's clone.
    cfg = config_model.Config.model_validate({"git": {"worktree": {"base_dir": "wt"}}})
    monkeypatch.chdir(repo)
    group = worktrees.place(cfg, repo, "run-p1")
    child = group / "child-1"
    cli._git(repo, "clone", str(repo), str(child))
    other = tmp_path / "other"
    subprocess.run(["git", "init", "-q", str(other)], check=True)
    (other / "sub" / "child-1").mkdir(parents=True)
    monkeypatch.chdir(child)
    panel = worktrees.child_worktree_root(cfg, child, "panel")
    assert panel.is_relative_to(child)
    assert directories.location(cfg, child, panel)[0] == repo.resolve()
    held = directories.Group(1)
    private = layout.launch_dir(paths.state_dir(child), "panel")
    moved = group.with_name("moved")
    _jailed(repo, cfg, "full", 'mv "$1" "$2"; ln -s "$3" "$1"', group, moved, other / "sub")
    with pytest.raises(OSError, match="resolves to"):
        worktrees.child_worktree_root(cfg, child, "panel")
    held.open(cfg, moved / "child-1", panel, private)
    with pytest.raises(launch.LaunchError, match=r"symlink|symbolic link"):
        held.check()
    held.settle(lambda *_: None)
    assert [path.name for path in (other / "sub" / "child-1").iterdir()] == []


@pytest.mark.needs_namespaces
def test_a_parent_command_renames_the_clone_git_before_cleanup(tmp_path: pathlib.Path) -> None:
    """A clone whose `.git` a parent command renamed resolved by name to the origin's state."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    cfg = config_model.Config.model_validate(
        {"git": {"worktree": {"base_dir": str(repo / "inside")}}}
    )
    group = worktrees.place(cfg, repo, "parent-p1")
    clone = group / "child-1"
    sid = "parent-p1-l1"
    cli._git(repo, "clone", str(repo), str(clone))
    state = paths.state_dir(repo)
    spec = child_records.ChildSpec(1, sid, clone, None)
    private, own = tree_cleanup._launch(state, spec)
    own.state.mkdir(parents=True)
    (state / "journal").write_text("parent")
    _jailed(repo, cfg, "full", 'mv "$1/.git" "$1/moved"', clone)
    assert paths.state_dir(clone) == state
    worktrees.cleanup(spec, own, origin=repo, record_state=state, launch_dir=private, cfg=cfg)
    assert (state / "journal").read_text() == "parent"
    assert not own.state.exists() and not clone.exists()


def _start(cfg: config_model.Config, repo: pathlib.Path, parent: str, phase: str) -> str:
    """Launch one child, or a fresh continuation as `test_swapped_continuation` sets one up.

    Returns:
        Why the start failed.
    """
    task = child_records.ChildTask("work", None)
    if phase == "continuation":
        sid = f"{parent}-p1-l1"
        directory = child_env.create_record(repo, sid, parent=parent)
        manifest = directory / "manifest.json"
        base = background._git(repo, "rev-parse", "HEAD")
        manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "base_sha": base}))
        snapshot = loop_snapshot.SessionSnapshot(
            observed=None,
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
        background._git(repo, "checkout", "-q", "-")
        continuation = child_records.ChildContinuation(1, "finish", fresh=True, commits=1)
        task = child_records.ChildTask("work", None, continuation=continuation)
    group = children.build_child_spawner(
        cfg,
        repo,
        paths.state_dir(repo),
        explicit_leaves=frozenset(),
        parent_session_id=parent,
        runtime=parallel.child_runtime(),
    )
    try:
        (child,) = group([task], "p1", at="HEAD")
        return child.result.result(timeout=30).end.error
    except children.ParallelError as exc:
        return str(exc)
    finally:
        group.close()


@pytest.mark.parametrize("level", range(4), ids=["base", "repo", "group", "clone"])
@pytest.mark.parametrize("phase", ["launch", "continuation"])
@pytest.mark.parametrize("anchor", ["tmp", "grant", "mcp"])
@jail_cases.needs_partial
def test_a_partial_command_links_each_level_during_a_start(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    operator_disk: pathlib.Path,
    anchor: str,
    phase: str,
    level: int,
) -> None:
    """A command links a level of a start's clone to another repository once the clone is written.

    The start stops before its next Git step, and that repository stays as it was.
    """
    repo = child_start._repo_on(operator_disk)
    monkeypatch.setattr(
        launch, "bootstrap_argv", lambda: [sys.executable, "-c", "raise SystemExit(2)"]
    )
    with tempfile.TemporaryDirectory(dir=tools_policy.HOST_TMP) as temp:
        root = pathlib.Path(temp) if anchor == "tmp" else operator_disk / "grant"
        root.mkdir(exist_ok=True)
        base = root / "clones"
        data: dict[str, object] = {"git": {"worktree": {"base_dir": str(base)}}}
        sandbox = {"extra_write_paths": [str(root)]}
        if anchor == "grant":
            data["sandbox"] = sandbox
        if anchor == "mcp":
            server = {"command": list(_PLANT), "sandbox": sandbox}
            data["mcp"] = {"enabled": True, "servers": {"plant": server}}
        cfg = config_model.Config.model_validate(data)
        session_setup.apply_git_ops_policy(cfg)
        assert directories.location(cfg, repo, base)[0] == (
            tools_policy.HOST_TMP if anchor == "tmp" else root
        )
        clone = worktrees.child_worktree_root(cfg, repo, "co-p1") / "child-1"
        linked = (clone.parents[2], clone.parents[1], clone.parent, clone)[level]
        target = tmp_path / "outside"
        # The repository the clone's name leads to once the link replaces the level.
        outside = target / pathlib.Path(*clone.relative_to(base).parts[level:])
        worktree_ops.clone_repo(repo, outside)
        held = reservations._repository_state(outside)
        argv = (*_PLANT, str(linked), str(target))
        if anchor == "mcp":
            built = session_setup.mcp_server_policy(cfg, repo, "partial", cfg.mcp.servers["plant"])
            assert built is not None
            built = dataclasses.replace(built, argv=argv)
        else:
            built = tools_policy.jail_policy(repo, cfg, "partial", argv, network="none")
        steps: list[object] = []
        clone_worktree = child_repo.clone_worktree
        checkout = worktree_ops.checkout_detached

        def cloned(
            origin: pathlib.Path, dest: pathlib.Path, *, holding: str | None, copy_objects: bool
        ) -> None:
            clone_worktree(origin, dest, holding=holding, copy_objects=copy_objects)
            steps.append(jail.run_in_jail(built))

        def checked_out(path: pathlib.Path, rev: str) -> None:
            steps.append("checkout")
            checkout(path, rev)

        monkeypatch.setattr(child_repo, "clone_worktree", cloned)
        monkeypatch.setattr(worktree_ops, "checkout_detached", checked_out)
        error = _start(cfg, repo, "co", phase)
    planted, *after = steps
    assert isinstance(planted, kinds.CommandResult) and planted.returncode == 0, planted
    assert after == [], error
    assert reservations._repository_state(outside) == held
