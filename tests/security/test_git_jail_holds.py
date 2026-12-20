"""A process keeps at most eight git jails unless every open jail is in use."""

from __future__ import annotations

import concurrent.futures
import contextlib
import gc
import pathlib

import pytest

from agent6 import paths
from agent6.vcs.git import command as git_command
from agent6.vcs.git import policy as git_policy
from tests import jail_cases
from tests.security import test_git_jail_routing as routing

pytestmark = pytest.mark.parametrize("isolation", jail_cases.CONFINED)


def _checkouts(root: pathlib.Path, isolation: str, count: int = 9) -> list[pathlib.Path]:
    repos = [routing._repo(root / str(i)) for i in range(count)]
    for repo in repos:
        routing._record(repo, isolation)
    routing._jail_policy(isolation)
    return repos


def _folders() -> set[pathlib.Path]:
    return set((paths.state_base() / "git-jail").iterdir())


def _query(repo: pathlib.Path) -> None:
    argv = [git_policy.git(), "rev-parse", "--git-dir"]
    answer = git_policy.fixed_query(argv, cwd=repo, timeout=30)
    assert (answer.returncode, answer.stdout.strip()) == (0, ".git"), answer.stderr


def test_only_the_jail_whose_call_ended_closes(tmp_path: pathlib.Path, isolation: str) -> None:
    """Nine running commands need nine launchers until one command ends."""
    repos = _checkouts(tmp_path, isolation)
    with contextlib.ExitStack() as stack:
        cats = [
            stack.enter_context(git_policy.start(["cat"], repo, stdin=True)) for repo in repos[:8]
        ]
        eight = _folders()
        assert len(eight) == 8
        with git_policy.start(["cat"], repos[-1], stdin=True) as last:
            nine = _folders()
            assert len(nine) == 9
            for repo in repos:
                _query(repo)
            assert _folders() == nine
            assert all(cat.poll() is None for cat in [*cats, last])
            assert last.communicate(b"end", timeout=30) == (b"end", b"")
            assert _folders() == eight
        for cat in cats:
            assert cat.communicate(b"alive", timeout=30) == (b"alive", b"")


def test_a_lookup_moves_the_first_jail_past_the_second(
    tmp_path: pathlib.Path, isolation: str
) -> None:
    """The ninth checkout displaces the least recently used jail, not the oldest."""
    repos = _checkouts(tmp_path, isolation)
    _query(repos[0])
    first = _folders()
    _query(repos[1])
    second = _folders() - first
    assert len(second) == 1
    for repo in repos[2:8]:
        _query(repo)
    eight = _folders()
    assert len(eight) == 8
    _query(repos[0])
    _query(repos[8])
    assert len(_folders()) == 8
    assert eight - _folders() == second


def test_a_held_jail_can_still_spawn(tmp_path: pathlib.Path, isolation: str) -> None:
    """A checkout can lose its launcher between lookup and spawn."""
    first, *others = _checkouts(tmp_path, isolation)
    with git_policy.jail_at(first) as found:
        assert found is not None
        for repo in others:
            _query(repo)
        assert len(_folders()) == 8
        with found.jail.spawn(["git", "rev-parse", "--git-dir"], env={}, cwd=first) as proc:
            assert proc.communicate(timeout=30) == (b".git\n", b"")


def test_a_temp_index_keeps_its_jail_between_calls(tmp_path: pathlib.Path, isolation: str) -> None:
    """Eviction between git calls would remove the temporary index."""
    first, *others = _checkouts(tmp_path, isolation)
    with git_command.temp_root(first, prefix="agent6-index-") as folder:
        env = {"GIT_INDEX_FILE": str(folder / "index")}
        git_command.run(first, "read-tree", "HEAD", env_extra=env)
        for repo in others:
            _query(repo)
        listed = git_command.run(first, "ls-files", env_extra=env)
        assert listed.stdout == "app.py\n"
    assert not folder.exists()
    assert len(_folders()) == 8


def test_collection_releases_an_unwaited_call(tmp_path: pathlib.Path, isolation: str) -> None:
    """An abandoned process must not keep the ninth launcher open."""
    first, *others = _checkouts(tmp_path, isolation)
    abandoned = git_policy.start(["cat"], first, stdin=True)
    original = _folders()
    with contextlib.ExitStack() as stack:
        for repo in others:
            stack.enter_context(git_policy.start(["cat"], repo, stdin=True))
        nine = _folders()
        assert len(nine) == 9
        del abandoned
        gc.collect()
        assert _folders() == nine - original


def test_concurrent_calls_share_the_cap(tmp_path: pathlib.Path, isolation: str) -> None:
    """A thread opening a checkout must not close another thread's launcher mid-call."""
    repos = _checkouts(tmp_path, isolation, 12)

    def calls(start: int) -> None:
        for _ in range(10):
            for repo in repos[start::4]:
                _query(repo)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(calls, range(4)))
    assert len(_folders()) == 8
