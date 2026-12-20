"""Siblings can share a group even when no worker starts."""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import sys
import threading
from typing import Literal

import pytest

from agent6 import child_records, paths
from agent6.app import worktrees
from agent6.app.parallel import children, directories, launch, wait
from agent6.config import model
from agent6.harness.parallel import repo as child_repo
from agent6.sessions import lock
from agent6.ui.cli import parallel
from agent6.vcs.git import ops
from tests.unit import test_children_background as background


@pytest.mark.parametrize("pause", [False, True])
@pytest.mark.parametrize("started", [False, True])
def test_failed_siblings_release_the_group(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, pause: bool, started: bool
) -> None:
    """A sibling's start is not a cleanup failure for the last launch."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    cfg = model.Config.model_validate({"git": {"worktree": {"base_dir": str(tmp_path / "clones")}}})
    root = worktrees.child_worktree_root(cfg, repo, "co-p1")
    both = threading.Barrier(2, timeout=10)
    first_done = threading.Event()
    reserved = threading.Event()
    directory = directories.directory

    def ordered(
        handles: contextlib.ExitStack,
        parent: int,
        path: pathlib.Path,
        *,
        reserve: Literal["exclusive", "state"] | None = None,
    ) -> tuple[directories.Entry, bool]:
        if path == root / "child-2":
            assert reserved.wait(10)
            if pause:
                both.wait()
                assert first_done.wait(10)
        return directory(handles, parent, path, reserve=reserve)

    monkeypatch.setattr(directories, "directory", ordered)
    clone = child_repo.clone_worktree
    session = wait.child_dir(paths.state_dir(repo), "co-p1-l1", mode="run")
    script = r"""from pathlib import Path
import json, os, sys
p = Path(sys.argv[1]); p.mkdir()
row = {"type": "session.start", "worker_pid": os.getpid()}
(p / "logs.jsonl").write_text(json.dumps(row) + "\n")
"""
    monkeypatch.setattr(
        launch, "bootstrap_argv", lambda: [sys.executable, "-c", script, str(session)]
    )

    def refuse(origin: pathlib.Path, dest: pathlib.Path, *, copy_objects: bool) -> None:
        if dest.resolve().name == "child-1":
            reserved.set()
            both.wait()
            if started:
                clone(origin, dest, copy_objects=copy_objects)
                return
        elif not pause:
            both.wait()
            assert first_done.wait(10)
        raise child_repo.ChildRepoError("clone refused")

    monkeypatch.setattr(child_repo, "clone_worktree", refuse)
    group = children.build_child_spawner(
        cfg,
        repo,
        paths.state_dir(repo),
        explicit_leaves=frozenset(),
        parent_session_id="co",
        runtime=parallel.child_runtime(),
    )
    try:
        children_started = group([child_records.ChildTask("work", None)] * 2, "p1")
        first = children_started[0].result.result(timeout=15)
        first_done.set()
        second = children_started[1].result.result(timeout=15)
    finally:
        group.close()
    assert second.end.error == "clone refused"
    if started:
        assert first.pid and first.spec.worktree.is_dir()
    else:
        assert first.end.error == "clone refused" and not root.exists()


def test_another_dispatch_can_use_the_repo_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second parent can already have opened the new repo directory."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    cfg = model.Config.model_validate({"git": {"worktree": {"base_dir": str(tmp_path / "clones")}}})
    root = worktrees.child_worktree_root(cfg, repo, "co-p1")
    opened: list[int] = []

    def refuse(origin: pathlib.Path, dest: pathlib.Path, *, copy_objects: bool) -> None:
        opened.append(os.open(root.parent, os.O_DIRECTORY))
        raise child_repo.ChildRepoError("clone refused")

    monkeypatch.setattr(child_repo, "clone_worktree", refuse)
    group = children.build_child_spawner(
        cfg,
        repo,
        paths.state_dir(repo),
        explicit_leaves=frozenset(),
        parent_session_id="co",
        runtime=parallel.child_runtime(),
    )
    try:
        (child,) = group([child_records.ChildTask("work", None)], "p1")
        assert child.result.result(timeout=15).end.error == "clone refused"
        os.mkdir("other", dir_fd=opened[0])
        assert (root.parent / "other").is_dir()
    finally:
        group.close()
        for fd in opened:
            os.close(fd)


@pytest.mark.parametrize("when", ["checkout", "receipt"])
def test_swapped_reservation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    """A sibling cannot substitute another independent clone for a reserved tree."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    cfg = model.Config.model_validate({"git": {"worktree": {"base_dir": str(tmp_path / "clones")}}})
    root = worktrees.child_worktree_root(cfg, repo, "co-p1") / "child-1"
    other = tmp_path / "other"
    ops.clone_repo(repo, other)
    checkout = ops.checkout_detached
    clone = child_repo.clone_worktree

    def swap() -> None:
        root.rename(tmp_path / "moved")
        other.rename(root)

    def after_clone(origin: pathlib.Path, dest: pathlib.Path, *, copy_objects: bool) -> None:
        clone(origin, dest, copy_objects=copy_objects)
        if when == "checkout":
            swap()

    def after_checkout(path: pathlib.Path, rev: str) -> None:
        checkout(path, rev)
        if when == "receipt":
            swap()

    monkeypatch.setattr(child_repo, "clone_worktree", after_clone)
    monkeypatch.setattr(ops, "checkout_detached", after_checkout)
    monkeypatch.setattr(launch, "bootstrap_argv", lambda: [str(tmp_path / "missing")])
    group = children.build_child_spawner(
        cfg,
        repo,
        paths.state_dir(repo),
        explicit_leaves=frozenset(),
        parent_session_id="co",
        runtime=parallel.child_runtime(),
    )
    try:
        (child,) = group([child_records.ChildTask("work", None)], "p1", at="HEAD")
        result = child.result.result(timeout=15)
    finally:
        group.close()
    assert background._git(root, "branch", "--show-current")
    assert "reserved checkout was replaced" in result.end.error


def test_another_worker_wins_the_journal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The spawner does not hold the session writer lock while the bootstrap starts."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    cfg = model.Config.model_validate({"git": {"worktree": {"base_dir": str(tmp_path / "clones")}}})
    state = paths.state_dir(repo)
    directory = wait.child_dir(state, "co-p1-l1", mode="run")
    fd: int | None = None

    def other_writer() -> list[str]:
        nonlocal fd
        fd = lock.acquire_single_writer(directory)
        assert fd is not None
        assert lock.acquire_single_writer(directory) is None
        with (directory / "logs.jsonl").open("a") as log:
            log.write(json.dumps({"type": "session.start", "worker_pid": os.getpid()}) + "\n")
            log.write('{"type":"model.call"}\n')
        return [sys.executable, "-c", "raise SystemExit(2)"]

    monkeypatch.setattr(launch, "bootstrap_argv", other_writer)
    group = children.build_child_spawner(
        cfg,
        repo,
        state,
        explicit_leaves=frozenset(),
        parent_session_id="co",
        runtime=parallel.child_runtime(),
    )
    try:
        (child,) = group([child_records.ChildTask("work", None)], "p1")
        result = child.result.result(timeout=15)
    finally:
        group.close()
        lock.release_single_writer(fd)
    assert result.end.status == "failed" and "another worker" in result.end.error
    assert not result.import_error and result.spec.worktree.is_dir()
