# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A linked worktree of a recorded repository is added in that repository's git jail.

git there writes the repository's `.git` and the new folder, and nothing else. The new
worktree's git dir and record come from agent6's record of the repository, never from git's
answer, which follows a `commondir` a jailed command planted. Each rig is first shown to reach
its target through the same add with no record, as the clone tests do.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator

import pytest

from agent6 import errors, paths
from agent6.app import fork_worktrees
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import status_read
from tests import jail_cases
from tests.security import test_git_jail_routing as routing

pytestmark = pytest.mark.parametrize("isolation", jail_cases.CONFINED)

# One linked worktree added from a recorded repository at the level named, git's limit cut to 2 s.
_ADD = """
import pathlib, sys
from agent6 import errors
from agent6.app import fork_worktrees
from agent6.config import model as config_model
from agent6.tools import git_jail
from agent6.vcs.git import command, policy
command.GIT_TIMEOUT_S = 2.0
config = config_model.Config.model_validate(
    {"sandbox": {"isolation": sys.argv[4], "protect_git": "off"}}
)
policy.set_policy(policy.GitPolicy(jail=git_jail.opener(config)))
repo, dest = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
try:
    fork_worktrees.add_session_worktree(repo, dest, sys.argv[3], "linked")
except errors.GitError as exc:
    print(exc)
"""


@pytest.fixture
def elsewhere(tmp_path: pathlib.Path) -> Iterator[pathlib.Path]:
    """A directory no isolation level grants: `partial` grants the host's /tmp wholesale."""
    base = pathlib.Path("/var/tmp")
    if not (base.is_dir() and os.access(base, os.W_OK)):
        base = tmp_path
    if base.resolve().is_relative_to("/tmp"):
        pytest.skip("no writable directory outside /tmp")
    made = pathlib.Path(tempfile.mkdtemp(prefix="agent6-worktree-", dir=base)).resolve()
    try:
        yield made
    finally:
        shutil.rmtree(made, ignore_errors=True)


def _head(repo: pathlib.Path) -> str:
    return routing._git(repo, "rev-parse", "HEAD")


def _tree(root: pathlib.Path, *skipped: pathlib.Path) -> dict[pathlib.Path, bytes | None]:
    """Return each path under a folder but the skipped ones, with a regular file's content."""
    return {
        path: path.read_bytes() if path.is_file() and not path.is_symlink() else None
        for path in root.resolve().rglob("*")
        if not any(path.is_relative_to(skip) for skip in skipped)
    }


def _record_text(checkout: pathlib.Path) -> str:
    return paths.git_exposure_record(checkout).read_text(encoding="utf-8")


@pytest.mark.parametrize("source", ["checkout", "linked worktree"])
def test_a_recorded_repository_s_linked_worktree_is_added_used_and_removed(
    tmp_path: pathlib.Path, isolation: str, source: str
) -> None:
    """The add ran in the repository's git jail, where git could not write the new folder.

    git failed: "could not create leading directories of '<dest>/.git': Permission denied".
    From a recorded linked worktree, the new worktree's git dir is that worktree's recorded one.
    """
    main = routing._repo(tmp_path / "main")
    git_dir = main / ".git"
    sha = _head(main)
    repo = main
    if source == "linked worktree":
        routing._git(main, "worktree", "add", "-q", "--detach", str(tmp_path / "wt"))
        repo = (tmp_path / "wt").resolve()
        paths.write_git_exposure(repo, paths.GitExposure(isolation, git_dir))
    else:
        routing._record(main, isolation)
    routing._jail_policy(isolation)
    dest = tmp_path / "worktrees" / "fork"

    made = fork_worktrees.add_session_worktree(repo, dest, sha, "linked")

    assert made == fork_worktrees.Checkout(dest, git_dir)
    assert _record_text(dest) == f"{isolation}\n{git_dir}\n"
    with git_policy.jail_at(dest) as found:
        assert found is not None and git_dir in found.jail.policy.extra_rw_paths
    assert status_read.status(dest).is_clean
    assert _head(dest) == sha
    assert fork_worktrees.remove_fork_worktree(repo, dest, (sha,)) == (True, "")
    assert not dest.exists()
    assert str(dest) not in routing._git(main, "worktree", "list", "--porcelain")


def _commondir_rig(repo: pathlib.Path, other: pathlib.Path) -> str:
    """Point the repository's `.git` at a clone of it elsewhere, as a command could; return HEAD."""
    sha = _head(repo)
    routing._git(repo, "clone", "-q", str(repo), str(other))
    (repo / ".git" / "commondir").write_text(f"{other / '.git'}\n", encoding="utf-8")
    return sha


def test_a_commondir_naming_another_repository_gains_no_grant(
    tmp_path: pathlib.Path, elsewhere: pathlib.Path, isolation: str
) -> None:
    """The common dir git names follows a `commondir` a command planted in `.git`.

    The planted one names a clone of the repository that holds the commit, where no jail writes.
    """
    host = routing._repo(tmp_path / "host")
    sha = _commondir_rig(host, elsewhere / "host")
    fork_worktrees.add_session_worktree(host, tmp_path / "host-fork", sha, "linked")
    assert (elsewhere / "host" / ".git" / "worktrees").is_dir(), "the rig reaches nothing"
    repo = routing._repo(tmp_path / "repo")
    sha = _commondir_rig(repo, elsewhere / "other")
    routing._record(repo, isolation)
    routing._jail_policy(isolation)
    dest = tmp_path / "fork"
    before = _tree(tmp_path, repo, dest), _tree(elsewhere)

    with contextlib.suppress(errors.GitError):
        fork_worktrees.add_session_worktree(repo, dest, sha, "linked")

    assert not (elsewhere / "other" / ".git" / "worktrees").exists()
    assert (_tree(tmp_path, repo, dest), _tree(elsewhere)) == before


def test_a_commondir_inside_the_checkout_gains_no_grant(
    tmp_path: pathlib.Path, isolation: str
) -> None:
    """The new worktree's git dir was git's answer: here a git dir a command made in the checkout.

    The record names the repository's own `.git`, which keeps no entry for the new worktree, so
    agent6's next git call there refuses before git runs.
    """
    repo = routing._repo(tmp_path / "repo")
    sha = _head(repo)
    planted = repo / "planted.git"
    shutil.copytree(repo / ".git", planted)
    (repo / ".git" / "commondir").write_text(f"{planted}\n", encoding="utf-8")
    routing._record(repo, isolation)
    routing._jail_policy(isolation)
    dest = tmp_path / "fork"

    made = fork_worktrees.add_session_worktree(repo, dest, sha, "linked")

    assert (planted / "worktrees" / "fork").is_dir(), "git wrote no planted entry: the rig is dead"
    assert made == fork_worktrees.Checkout(dest, repo / ".git")
    assert _record_text(dest) == f"{isolation}\n{repo / '.git'}\n"
    with pytest.raises(errors.GitJailUnavailableError, match="keeps no worktree entry for it"):
        status_read.status(dest)


def _worktrees_rig(repo: pathlib.Path, other: pathlib.Path) -> str:
    """Link the repository's `.git/worktrees` to a clone's, as a command could; return HEAD.

    The entry's `commondir` then leads into the clone, which holds the commit, so git completes
    the add, and no cleanup of a failed one removes the entry it wrote.
    """
    sha = _head(repo)
    routing._git(repo, "clone", "-q", str(repo), str(other))
    (other / ".git" / "worktrees").mkdir()
    (repo / ".git" / "worktrees").symlink_to(other / ".git" / "worktrees")
    return sha


def test_a_worktrees_folder_linked_elsewhere_gains_no_write(
    tmp_path: pathlib.Path, elsewhere: pathlib.Path, isolation: str
) -> None:
    """The new worktree's entry goes where a `.git/worktrees` link a command planted leads."""
    host = routing._repo(tmp_path / "host")
    sha = _worktrees_rig(host, elsewhere / "host")
    fork_worktrees.add_session_worktree(host, tmp_path / "host-fork", sha, "linked")
    assert (elsewhere / "host" / ".git" / "worktrees" / "host-fork").is_dir(), "the rig is dead"
    repo = routing._repo(tmp_path / "repo")
    sha = _worktrees_rig(repo, elsewhere / "other")
    routing._record(repo, isolation)
    routing._jail_policy(isolation)
    dest = tmp_path / "fork"
    before = _tree(tmp_path, repo, dest), _tree(elsewhere)

    with contextlib.suppress(errors.GitError):
        fork_worktrees.add_session_worktree(repo, dest, sha, "linked")

    assert list((elsewhere / "other" / ".git" / "worktrees").iterdir()) == []
    assert (_tree(tmp_path, repo, dest), _tree(elsewhere)) == before


def _add_in_child(
    repo: pathlib.Path, dest: pathlib.Path, sha: str, isolation: str
) -> tuple[str, str]:
    """Run `_ADD` in a child process; return its output, or fail the test after 60 s."""
    # Its own process group: a caller that never returns is stopped with all it started.
    add = subprocess.Popen(
        [sys.executable, "-P", "-c", _ADD, str(repo), str(dest), sha, isolation],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        return add.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(add.pid, signal.SIGKILL)
        add.communicate()
        pytest.fail("the add's caller never returned")


def test_an_add_whose_git_never_answers_stops_at_git_s_time_limit(
    tmp_path: pathlib.Path, isolation: str
) -> None:
    """The add in the jail ran to the jail policy's 600 s deadline, not git's 120 s limit.

    The commit's object file is a FIFO nobody writes, so git never reads the commit.
    """
    repo = routing._repo(tmp_path / "repo")
    sha = _head(repo)
    # Only the add reads an object; git 2.56 and later read the alternates file in any command.
    commit = repo / ".git" / "objects" / sha[:2] / sha[2:]
    commit.unlink()
    os.mkfifo(commit)
    routing._record(repo, isolation)
    dest = tmp_path / "fork"
    started = time.monotonic()

    out, err = _add_in_child(repo, dest, sha, isolation)

    assert "timed out after 2s" in out, out + err
    assert time.monotonic() - started < 30
    assert not dest.exists()


def test_an_add_whose_config_listing_never_answers_is_refused_at_its_limit(
    tmp_path: pathlib.Path, isolation: str
) -> None:
    """The config listing in the jail is stopped at its 10 s limit, and agent6 refuses the add.

    The repository's config file is a FIFO nobody writes, so git never reads it.
    """
    repo = routing._repo(tmp_path / "repo")
    sha = _head(repo)
    config = repo / ".git" / "config"
    config.unlink()
    os.mkfifo(config)
    routing._record(repo, isolation)
    dest = tmp_path / "fork"

    out, err = _add_in_child(repo, dest, sha, isolation)

    unlisted = "git could not list the repository's config (no answer within 10s)"
    assert out == f"agent6 runs no git in {repo}: {unlisted}\n", out + err
    assert not dest.exists()


def test_a_worktree_whose_record_cannot_be_written_is_removed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: str
) -> None:
    """The worktree outlived its failed add, with no record and no manifest naming it.

    `sessions prune` never removes it, and a start there would take its git dir from the `.git`
    file the jailed git wrote.
    """
    repo = routing._repo(tmp_path / "repo")
    routing._record(repo, isolation)
    routing._jail_policy(isolation)
    dest = tmp_path / "fork"

    def unwritable(checkout: pathlib.Path, exposure: paths.GitExposure) -> None:
        raise OSError(f"no space left for the record of {checkout}")

    monkeypatch.setattr(paths, "write_git_exposure", unwritable)

    with pytest.raises(OSError, match="no space left"):
        fork_worktrees.add_session_worktree(repo, dest, _head(repo), "linked")

    assert not dest.exists()
    assert str(dest) not in routing._git(repo, "worktree", "list", "--porcelain")
