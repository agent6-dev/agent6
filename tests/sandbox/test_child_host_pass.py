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
from agent6.sandbox import jail
from agent6.tools import policy as tools_policy
from agent6.ui.cli import parallel
from agent6.vcs.git import ops, read
from tests import child_env
from tests.unit import test_child_reservations as reservations
from tests.unit import test_child_start as child_start
from tests.unit import test_child_tree_cleanup as tree_cleanup
from tests.unit import test_children_background as background
from tests.unit import test_children_cli as cli

operator_disk = child_start.operator_disk

# Each pass moves each existing match of a level away, links its name out and back, then
# restores it; the link stays briefly, so most steps of a start find the real directory.
_LOOP = """stop=$1; pattern=$2; target=$3; passes=0
while [ ! -e "$stop" ]; do
  for path in $pattern; do
    if [ -d "$path" ] && [ ! -L "$path" ] && mv -T "$path" "$path.moved" 2>/dev/null; then
      ln -sT "$target" "$path" && sleep 0.005 && rm "$path"
      mv -T "$path.moved" "$path" || true
    fi
  done
  passes=$((passes + 1))
  sleep 0.02
done
echo "$passes"
"""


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
    private = launch.launch_dir(paths.state_dir(child), "panel")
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
    private = tree_cleanup._launch(state, clone, sid)
    own = launch.read_file(private / "child-1.json").clone
    assert own is not None
    own.state.mkdir(parents=True)
    (state / "journal").write_text("parent")
    _jailed(repo, cfg, "full", 'mv "$1/.git" "$1/moved"', clone)
    assert paths.state_dir(clone) == state
    worktrees.cleanup(
        [child_records.ChildSpec(1, sid, clone, None)],
        origin=repo,
        record_state=state,
        worktree_root=group,
        launch_dir=private,
        cfg=cfg,
    )
    assert (state / "journal").read_text() == "parent"
    assert not own.state.exists() and not clone.exists()


def _start(cfg: config_model.Config, repo: pathlib.Path, parent: str, phase: str) -> None:
    """Launch one child, or a fresh continuation as `test_swapped_continuation` sets one up."""
    task = child_records.ChildTask("work", None)
    if phase == "continuation":
        sid = f"{parent}-p1-l1"
        directory = child_env.create_record(repo, sid, parent=parent)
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
        background._git(repo, "checkout", "-qb", read.run_branch_for(sid))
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
        child.result.result(timeout=30)
    except children.ParallelError:
        pass
    finally:
        group.close()


@pytest.mark.parametrize("level", range(4), ids=["base", "repo", "group", "clone"])
@pytest.mark.parametrize("phase", ["launch", "continuation"])
@pytest.mark.parametrize("anchor", ["tmp", "grant", "mcp"])
def test_a_partial_command_links_each_level_during_a_start(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    operator_disk: pathlib.Path,
    anchor: str,
    phase: str,
    level: int,
) -> None:
    """No Git step of a start writes a repository a command linked in at any level."""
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
        loop = ("/bin/sh", "-c", _LOOP, "loop")
        if anchor == "grant":
            data["sandbox"] = sandbox
        if anchor == "mcp":
            server = {"command": list(loop), "sandbox": sandbox}
            data["mcp"] = {"enabled": True, "servers": {"loop": server}}
        cfg = config_model.Config.model_validate(data)
        session_setup.apply_git_ops_policy(cfg)
        assert directories.location(cfg, repo, base)[0] == (
            tools_policy.HOST_TMP if anchor == "tmp" else root
        )
        parents = [f"co{number}" for number in range(3)]
        clones = [
            worktrees.child_worktree_root(cfg, repo, f"{parent}-p1") / "child-1"
            for parent in parents
        ]
        pattern = (base, base / clones[0].parts[-3], base / clones[0].parts[-3] / "co*-p1")
        pattern += (pattern[-1] / "child-1",)
        target = tmp_path / "outside"
        outside: dict[pathlib.Path, tuple[str, str]] = {}
        for clone in clones:
            repository = target / pathlib.Path(*clone.relative_to(base).parts[level:])
            if repository not in outside:
                ops.clone_repo(repo, repository)
                outside[repository] = reservations._repository_state(repository)
        stop = root / "stop"
        argv = (*loop, str(stop), str(pattern[level]), str(target))
        if anchor == "mcp":
            built = session_setup.mcp_server_policy(cfg, repo, "partial", cfg.mcp.servers["loop"])
            assert built is not None
            built = dataclasses.replace(built, argv=argv)
        else:
            built = tools_policy.jail_policy(repo, cfg, "partial", argv, network="none")
        process = jail.spawn_in_jail(built, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            for parent in parents:
                _start(cfg, repo, parent, phase)
            stop.touch()
            out, err = process.popen.communicate(timeout=30)
        finally:
            stop.touch()
            process.close()
        assert process.popen.returncode == 0 and int(out) > 0, err
        for repository, state in outside.items():
            assert reservations._repository_state(repository) == state, repository
