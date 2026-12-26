"""Siblings can share a group even when no worker starts."""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import re
import sys
import threading
from typing import Literal
from unittest import mock

import pytest

from agent6 import child_records, kinds, paths
from agent6.app import worktrees
from agent6.app.parallel import (
    child_runtime,
    children,
    directories,
    launch,
    preparation,
    trees,
    wait,
)
from agent6.app.parallel import resume as child_resume
from agent6.app.session import setup
from agent6.config import model
from agent6.harness import loop_snapshot
from agent6.harness.parallel import repo as child_repo
from agent6.sessions import lock
from agent6.ui.cli import parallel
from agent6.vcs.git import index_ops, ref_read, worktree_ops
from agent6.vcs.gitoxide import helper
from tests import child_env
from tests.unit import test_children_background as background

# The receipt refuses a link before it compares identities.
_REFUSED = "reserved checkout was replaced|not an independent child clone"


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

    def refuse(
        origin: pathlib.Path, dest: pathlib.Path, *, holding: str | None, copy_objects: bool
    ) -> None:
        if dest.resolve().name == "child-1":
            reserved.set()
            both.wait()
            if started:
                clone(origin, dest, holding=holding, copy_objects=copy_objects)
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


def test_a_watch_that_cannot_start_leaves_its_started_siblings_in_the_dispatch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later watch thread's failed start raised out of the dispatch.

    The siblings already watched ran on, with no handle in the parent to count or stop them.
    """
    repo = tmp_path / "repo"
    background._init_repo(repo)
    cfg = model.Config.model_validate({"git": {"worktree": {"base_dir": str(tmp_path / "clones")}}})
    root = worktrees.child_worktree_root(cfg, repo, "co-p1")

    def refuse(
        origin: pathlib.Path, dest: pathlib.Path, *, holding: str | None, copy_objects: bool
    ) -> None:
        raise child_repo.ChildRepoError("clone refused")

    monkeypatch.setattr(child_repo, "clone_worktree", refuse)
    start = threading.Thread.start

    def no_second_watch(thread: threading.Thread) -> None:
        if thread.name == "agent6-child-co-p1-l2":
            raise RuntimeError("can't start new thread")
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", no_second_watch)
    group = children.build_child_spawner(
        cfg,
        repo,
        paths.state_dir(repo),
        explicit_leaves=frozenset(),
        parent_session_id="co",
        runtime=parallel.child_runtime(),
    )
    try:
        handles = group([child_records.ChildTask("work", None)] * 2, "p1")
        first = handles[0].result.result(timeout=15)
        second = handles[1].result.result(timeout=15)
    finally:
        group.close()
    assert [handle.session_id for handle in handles] == ["co-p1-l1", "co-p1-l2"]
    assert first.end.error == "clone refused"
    assert second.end.status == "never_started"
    assert second.end.error == (
        "the parent could not start the thread that watches this child: can't start new thread"
    )
    assert not root.exists()


def test_an_imported_child_leaves_the_groups_to_a_sibling_still_launching(
    tmp_path: pathlib.Path,
) -> None:
    """A child imported while its sibling still launched removed the emptied launch directory.

    The sibling then failed its group check.
    """
    repo = tmp_path / "repo"
    background._init_repo(repo)
    cfg = model.Config.model_validate({"git": {"worktree": {"base_dir": str(tmp_path / "clones")}}})
    state = paths.state_dir(repo)
    root = worktrees.child_worktree_root(cfg, repo, "co-p1")
    private = launch.launch_dir(state, "co-p1")
    spec = child_records.ChildSpec(1, "co-p1-l1", root / "child-1", None, mode="reviewer")
    # The second attempt is a sibling that has published nothing yet.
    owner = directories.Group(2)
    owner.open(cfg, repo, root, private)
    session = wait.child_dir(state, spec.session_id, mode=spec.mode)
    workspace = child_resume.Workspace(preparation.Attempt(spec, session, owner))

    def spawn(
        argv: list[str], cwd: pathlib.Path, **kwargs: object
    ) -> tuple[pathlib.Path, int, str]:
        record = child_env.create_record(repo, spec.session_id, parent="co", mode="reviewer")
        with (record / "logs.jsonl").open("a") as log:
            log.write('{"type":"session.stop","reason":"finish_session"}\n')
        return record, 0, ""

    result = child_runtime.run_child_to_completion(
        spec,
        "review",
        cfg=cfg,
        explicit_leaves=frozenset(),
        origin=repo,
        record_state=state,
        group="co-p1",
        parent="co",
        runtime=child_runtime.ChildRuntime(spawn=spawn),
        contract=kinds.ConversationContract(system="Review.", opening="Read.", max_turns=2),
        workspace=workspace,
    )
    assert result.end.status == "finished", result
    assert not spec.worktree.exists()
    owner.check()
    owner.settle(lambda path, why: pytest.fail(f"kept {path}: {why}"))
    assert not root.exists() and not private.exists()


def test_another_dispatch_can_use_the_repo_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second parent can already have opened the new repo directory."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    cfg = model.Config.model_validate({"git": {"worktree": {"base_dir": str(tmp_path / "clones")}}})
    root = worktrees.child_worktree_root(cfg, repo, "co-p1")
    opened: list[int] = []

    def refuse(
        origin: pathlib.Path, dest: pathlib.Path, *, holding: str | None, copy_objects: bool
    ) -> None:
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


@pytest.mark.parametrize("when", ["checkout", "during", "receipt"])
def test_swapped_reservation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    """A sibling cannot substitute another independent clone for a reserved tree."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    cfg = model.Config.model_validate({"git": {"worktree": {"base_dir": str(tmp_path / "clones")}}})
    root = worktrees.child_worktree_root(cfg, repo, "co-p1") / "child-1"
    other = tmp_path / "other"
    worktree_ops.clone_repo(repo, other)
    checkout = worktree_ops.checkout_detached
    clone = child_repo.clone_worktree

    def swap() -> None:
        root.rename(tmp_path / "moved")
        other.rename(root)

    def after_clone(
        origin: pathlib.Path, dest: pathlib.Path, *, holding: str | None, copy_objects: bool
    ) -> None:
        clone(origin, dest, holding=holding, copy_objects=copy_objects)
        if when == "checkout":
            swap()

    def after_checkout(path: pathlib.Path, rev: str) -> None:
        if when == "during":
            root.rename(tmp_path / "moved")
            root.symlink_to(other)
        checkout(path, rev)
        if when == "receipt":
            swap()

    monkeypatch.setattr(child_repo, "clone_worktree", after_clone)
    monkeypatch.setattr(worktree_ops, "checkout_detached", after_checkout)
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
    assert re.search(_REFUSED, result.end.error), result.end.error


def _repository_state(path: pathlib.Path) -> tuple[str, str]:
    refs = background._git(path, "for-each-ref", "--format=%(refname) %(objectname)")
    return refs, background._git(path, "status", "--porcelain", "--branch")


@pytest.mark.parametrize("link", [False, True])
@pytest.mark.parametrize(
    ("backend", "after", "before"),
    [
        ("git", "clone_worktree", "checkout_detached"),
        ("git", "checkout_detached", "fetch_branch"),
        ("git", "fetch_branch", "create_branch_at"),
        ("git", "create_branch_at", "restore_child_trees"),
        ("git", "restore_child_trees", "capture"),
        ("gitoxide", "clone_worktree", "checkout_detached"),
        ("gitoxide", "checkout_detached", "fetch_branch"),
        ("gitoxide", "fetch_branch", "create_branch_at"),
        ("gitoxide", "create_branch_at", "capture"),
    ],
)
def test_swapped_continuation(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    after: str,
    before: str,
    link: bool,
) -> None:
    """No restore step writes a checkout swapped in after the check or during the step."""
    if backend == "gitoxide" and not helper.HELPER.is_file():
        pytest.skip("the agent6-gitoxide helper is not built")
    repo = tmp_path / "repo"
    background._init_repo(repo)
    cfg = model.Config.model_validate(
        {
            "git": {"backend": backend, "worktree": {"base_dir": str(tmp_path / "clones")}},
            "sandbox": {"isolation": "none" if backend == "gitoxide" else "auto"},
        }
    )
    setup.apply_git_ops_policy(cfg)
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
    background._git(repo, "checkout", "-q", "-")
    if backend == "git":
        # Gitoxide cannot verify a pin by ref. A killed child can lack its end tree.
        # The end tree holds a file no commit has, so restoring it writes the checkout.
        (repo / "draft").write_text("restored\n")
        background._git(repo, "add", "draft")
        tree = background._git(repo, "write-tree")
        background._git(repo, "rm", "-q", "--cached", "draft")
        (repo / "draft").unlink()
        background._git(repo, "update-ref", trees.pin(sid, tree), tree)
        with (directory / "logs.jsonl").open("a") as log:
            log.write(json.dumps({"type": "session.stop", "tree": tree}) + "\n")

    root = worktrees.child_worktree_root(cfg, repo, "co-p1") / "child-1"
    other = tmp_path / "other"
    worktree_ops.clone_repo(repo, other)
    held = _repository_state(other)
    modules = {"clone_worktree": child_repo, "restore_child_trees": index_ops}
    source = modules.get(after, worktree_ops)
    target = modules.get(before, worktree_ops)
    operation = getattr(source, after)

    def swap(*args: object, **kwargs: object) -> None:
        if link:
            # The step got its directory before the link appeared.
            root.rename(tmp_path / "moved")
            root.symlink_to(other)
        operation(*args, **kwargs)
        if not link:
            root.rename(tmp_path / "moved")
            other.rename(root)

    monkeypatch.setattr(source, after, swap)
    monkeypatch.setattr(launch, "bootstrap_argv", lambda: [str(tmp_path / "missing")])
    group = children.build_child_spawner(
        cfg,
        repo,
        paths.state_dir(repo),
        explicit_leaves=frozenset(),
        parent_session_id="co",
        runtime=parallel.child_runtime(),
    )
    continuation = child_records.ChildContinuation(1, "finish", fresh=True, commits=1)
    try:
        with (
            mock.patch.object(target, before, wraps=getattr(target, before))
            if before != "capture"
            else contextlib.nullcontext() as write,
            pytest.raises(children.ParallelError, match=_REFUSED),
        ):
            group([child_records.ChildTask("work", None, continuation=continuation)], "p1")
        if write is not None:
            write.assert_not_called()
    finally:
        group.close()
    assert (root / "README.md").is_file()
    assert _repository_state(root) == held
    assert not list((tmp_path / "moved").iterdir())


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
