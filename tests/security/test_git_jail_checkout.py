"""A jail belongs to one checkout, not to every checkout that takes its path."""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from typing import Literal

import pytest

from agent6 import child_records, errors, paths
from agent6.app import fork_worktrees, reporter, worktrees
from agent6.app.machine import agent, create
from agent6.app.parallel import children, directories, launch
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.harness import loop_snapshot
from agent6.sessions import layout
from agent6.tools import git_jail
from agent6.ui.cli import parallel
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import worktree_ops
from tests import child_env, jail_cases
from tests.security import test_git_jail_routing as routing
from tests.unit import test_children_background as background

pytestmark = pytest.mark.parametrize("isolation", jail_cases.CONFINED)


@pytest.fixture
def elsewhere(tmp_path: pathlib.Path) -> Iterator[pathlib.Path]:
    """The host's /tmp grant at partial would hide a stale checkout grant."""
    base = pathlib.Path("/var/tmp")
    if not (base.is_dir() and os.access(base, os.W_OK)):
        base = tmp_path
    if base.resolve().is_relative_to("/tmp"):
        pytest.skip("no writable test directory outside /tmp")
    with tempfile.TemporaryDirectory(dir=base) as folder:
        yield pathlib.Path(folder).resolve()


def _head(checkout: pathlib.Path) -> str:
    argv = [git_policy.git(), "rev-parse", "HEAD"]
    answer = git_policy.fixed_query(argv, cwd=checkout, timeout=30)
    assert answer.returncode == 0, answer.stderr
    return answer.stdout.strip()


def _check_replacement(checkout: pathlib.Path, isolation: str, old: str) -> None:
    routing._repo(checkout)
    routing._git(checkout, "commit", "--allow-empty", "-qm", "replacement")
    new = routing._git(checkout, "rev-parse", "HEAD")
    assert new != old
    routing._record(checkout, isolation)
    assert _head(checkout) == new


@pytest.mark.parametrize("change", ["removed", "reserved", "draft"])
def test_git_reads_the_replacement_checkout(
    elsewhere: pathlib.Path, isolation: str, change: str
) -> None:
    """The old jail denied access to the new directory."""
    checkout = routing._repo(elsewhere / "group" / "checkout")
    routing._record(checkout, isolation)
    routing._jail_policy(isolation)
    old = _head(checkout)
    assert old == routing._git(checkout, "rev-parse", "HEAD")

    if change == "removed":
        agent.drop_clone(checkout)
    elif change == "reserved":
        with contextlib.ExitStack() as handles:
            parent = os.open(checkout.parent, os.O_DIRECTORY)
            handles.callback(os.close, parent)
            entry, _ = directories.directory(handles, parent, checkout)
            entry.remove()
    else:
        create._discard_workspace(checkout, reporter.STDIO_REPORTER)
    assert not checkout.exists()
    _check_replacement(checkout, isolation, old)


def _earlier_child(cfg: config_model.Config, repo: pathlib.Path, sid: str) -> pathlib.Path:
    """Record a child that ran in its clone, and return the clone, one commit past its base."""
    directory = child_env.create_record(repo, sid, parent="co")
    manifest = directory / "manifest.json"
    base = routing._git(repo, "rev-parse", "HEAD")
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
    with (directory / "logs.jsonl").open("a") as log:
        log.write('{"type":"model.call"}\n')
    clone = worktrees.place(cfg, repo, "co-p1") / "child-1"
    worktree_ops.clone_repo(repo, clone)
    routing._git(clone, "commit", "--allow-empty", "-qm", "earlier")
    receipt = launch.CloneReceipt.capture(clone)
    receipt.state.mkdir(parents=True)
    private = layout.launch_dir(paths.state_dir(repo), "co-p1")
    config = private / "child-1-config.toml"
    launch.write(
        private,
        launch.ChildLaunch(
            worktree=clone,
            clone=receipt,
            record_state=paths.state_dir(repo),
            session_id=sid,
            task="work",
            standing_dir=None,
            config=config,
            settings=cfg.role_settings("worker"),
            driver_role="worker",
            parent="co",
            group="co-p1",
            number=1,
        ),
    )
    config.write_text("earlier")
    return clone


def test_a_fresh_continuation_reads_its_new_clone(
    elsewhere: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: str
) -> None:
    """A fresh continuation moves the earlier clone aside and clones again at its name.

    The earlier clone's jail still served that name, and it holds the moved clone, not the new
    one. The new clone reads as its own at that name, and the moved one keeps its HEAD.
    """
    repo = elsewhere / "repo"
    background._init_repo(repo)
    base = routing._git(repo, "rev-parse", "HEAD")
    cfg = config_model.Config.model_validate(
        {
            "git": {"worktree": {"base_dir": str(elsewhere / "clones")}},
            "models": {"default": {"model": "p/local"}},
            "providers": {"p": {"backend": "openai", "base_url": "http://127.0.0.1:1/v1"}},
            "sandbox": {"isolation": isolation, "protect_git": "off"},
        }
    )
    session_setup.apply_git_ops_policy(cfg)
    clone = _earlier_child(cfg, repo, "co-p1-l1")
    routing._record(clone, isolation)
    earlier = _head(clone)
    assert earlier != base
    answers: list[subprocess.CompletedProcess[str] | errors.GitError] = []
    checkout = worktree_ops.checkout_detached

    def checked_out(root: pathlib.Path, rev: str) -> None:
        checkout(root, rev)
        try:
            answers.append(
                git_policy.fixed_query(
                    [git_policy.git(), "rev-parse", "HEAD"], cwd=clone, timeout=30
                )
            )
        except errors.GitError as exc:
            answers.append(exc)

    monkeypatch.setattr(worktree_ops, "checkout_detached", checked_out)
    monkeypatch.setattr(
        launch, "bootstrap_argv", lambda: [sys.executable, "-c", "raise SystemExit(2)"]
    )
    group = children.build_child_spawner(
        cfg,
        repo,
        paths.state_dir(repo),
        explicit_leaves=frozenset(),
        parent_session_id="co",
        runtime=parallel.child_runtime(),
    )
    continuation = child_records.ChildContinuation(1, "finish", fresh=True)
    try:
        (child,) = group([child_records.ChildTask("work", None, continuation=continuation)], "p1")
        child.result.result(timeout=15)
    finally:
        group.close()
    (answer,) = answers
    assert isinstance(answer, subprocess.CompletedProcess), answer
    assert (answer.returncode, answer.stdout.strip()) == (0, base), answer.stderr
    (kept,) = clone.parent.parent.glob("kept-*/*")
    assert routing._git(kept, "rev-parse", "HEAD") == earlier


@pytest.mark.parametrize("kind", ["clone", "linked"])
def test_removing_a_session_worktree_releases_its_jail(
    elsewhere: pathlib.Path, isolation: str, kind: Literal["clone", "linked"]
) -> None:
    """The dirt check left the worktree's jail open after removal."""
    repo = routing._repo(elsewhere / "repo")
    checkout = elsewhere / "worktree"
    old = routing._git(repo, "rev-parse", "HEAD")
    made = fork_worktrees.add_session_worktree(repo, checkout, old, kind)
    paths.write_git_exposure(checkout, paths.GitExposure(isolation, made.git_dir))
    routing._jail_policy(isolation)
    assert _head(checkout) == old
    assert fork_worktrees.remove_fork_worktree(repo, checkout, (old,)) == (True, "")
    _check_replacement(checkout, isolation, old)


def test_rolling_back_a_failed_session_clone_releases_its_jail(
    elsewhere: pathlib.Path, isolation: str
) -> None:
    """A failed checkout in a clone at a recorded path left its jail for the next attempt."""
    repo = routing._repo(elsewhere / "repo")
    checkout = elsewhere / "worktree"
    routing._record(checkout, isolation)
    routing._jail_policy(isolation)
    with pytest.raises(errors.GitError):
        fork_worktrees.add_session_worktree(repo, checkout, "missing-commit", "clone")
    assert not checkout.exists()
    _check_replacement(checkout, isolation, routing._git(repo, "rev-parse", "HEAD"))


def test_recloning_a_machine_state_releases_its_jail(
    elsewhere: pathlib.Path, isolation: str
) -> None:
    """Replacing a leftover clone reused its jail even without a call to drop_clone."""
    origin = routing._repo(elsewhere / "origin")
    clone = elsewhere / "clone"
    chain = "refs/agent6/machine/state"
    agent.clone_at_machine_chain(origin, clone, chain)
    routing._record(clone, isolation)
    routing._jail_policy(isolation)
    old = _head(clone)
    routing._git(origin, "commit", "--allow-empty", "-qm", "replacement")
    agent.clone_at_machine_chain(origin, clone, chain)
    assert _head(clone) == routing._git(origin, "rev-parse", "HEAD") != old


def test_only_the_held_jail_waits_for_its_block(elsewhere: pathlib.Path, isolation: str) -> None:
    """Removal must neither kill a held launcher nor leave any config's jail for reuse."""
    checkout = routing._repo(elsewhere / "checkout")
    sibling = routing._repo(elsewhere / "other")
    routing._record(checkout, isolation)
    routing._record(sibling, isolation)
    routing._jail_policy(isolation)
    sandbox = {"isolation": isolation, "protect_git": "off", "memory_limit_mib": 3000}
    different = git_jail.opener(config_model.Config.model_validate({"sandbox": sandbox}))
    with different(checkout) as idle, different(sibling) as other:
        assert idle is not None and other is not None
    with git_policy.jail_at(checkout) as held:
        assert held is not None
        agent.drop_clone(checkout)
        with held.jail.spawn(["git", "--version"], env={}, cwd=held.jail.temp) as call:
            out, err = call.communicate(timeout=30)
            assert call.returncode == 0, err
            # The jail's PATH starts at /usr/bin: the host's first git can be another version.
            assert out.decode().startswith("git version "), out
        assert held.jail.temp.is_dir()
        assert not idle.temp.exists()
        assert other.temp.is_dir()
        routing._repo(checkout)
        routing._record(checkout, isolation)
        with git_policy.jail_at(checkout) as fresh:
            assert fresh is not None and fresh.jail is not held.jail
    assert not held.jail.temp.exists()
    assert fresh.jail.temp.is_dir()
