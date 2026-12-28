# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A clone of a recorded repository holds nothing that repository's jailed commands could not read.

A model's commands can write a recorded repository's `.git` and point it at another repository
on the machine. The clone runs the recorded repository's `git upload-pack` in its git jail,
where that other repository is out of reach. Each rigging is first shown to reach the other
repository through the same clone with no record, as the import tests do.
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
from agent6.app import fork_worktrees, role_providers
from agent6.harness import loop, loop_snapshot
from agent6.sessions import manifest as sessions_manifest
from agent6.ui.cli import entry
from agent6.vcs.git import worktree_ops
from tests import jail_cases
from tests.security import test_git_import_boundary as import_boundary
from tests.security import test_git_jail_routing as routing
from tests.unit import test_clone_worktree as clone_tests

feature_repo = clone_tests.feature_repo

# One clone of a recorded repository at the level named, the transfer limit cut to 2 s.
_CLONE = """
import pathlib, sys
from agent6 import errors
from agent6.config import model as config_model
from agent6.tools import git_jail
from agent6.vcs.git import command, policy, worktree_ops
command.GIT_TRANSFER_TIMEOUT_S, command.GIT_TERM_GRACE_S = 2.0, 1.0
config = config_model.Config.model_validate(
    {"sandbox": {"isolation": sys.argv[3], "protect_git": "off"}}
)
policy.set_policy(policy.GitPolicy(jail=git_jail.opener(config)))
try:
    worktree_ops.clone_repo(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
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
    made = pathlib.Path(tempfile.mkdtemp(prefix="agent6-clone-", dir=base)).resolve()
    try:
        yield made
    finally:
        shutil.rmtree(made, ignore_errors=True)


def _origin(tmp_path: pathlib.Path) -> pathlib.Path:
    """Return a repository with one commit and a branch `_rig` can point elsewhere."""
    origin = import_boundary._repo(tmp_path / "origin", "app.py", "print('origin')\n")
    import_boundary._git(origin, "branch", import_boundary._BRANCH)
    return origin


def _recorded(origin: pathlib.Path, isolation: str) -> None:
    """Record that commands could write the origin's `.git`, and give agent6's git its jails."""
    routing._record(origin, isolation)
    routing._jail_policy(isolation)


def _stray(repo: pathlib.Path) -> str:
    """Write an object no ref holds: a local clone copies it, and a clone by transfer does not."""
    return subprocess.run(
        ["git", "-C", str(repo), "hash-object", "-w", "--stdin"],
        input="no ref holds this\n",
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _files(repo: pathlib.Path) -> dict[pathlib.Path, bytes]:
    """Return each file under a repository's `.git` with its content."""
    git_dir = repo / ".git"
    return {p.relative_to(git_dir): p.read_bytes() for p in git_dir.rglob("*") if p.is_file()}


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
@pytest.mark.parametrize("rigging", ["alternates", "symlinked-ref", "gitdir", "commondir"])
def test_a_rigged_origin_s_clone_holds_nothing_of_another_repository(
    tmp_path: pathlib.Path, elsewhere: pathlib.Path, rigging: str, isolation: str
) -> None:
    """A clone of a recorded repository ran `git clone` on the host, which followed its `.git`.

    The clone then held another repository's objects, and the clone's session reads them.
    The other repository lies where neither level's commands can read.
    """
    origin = _origin(tmp_path)
    other = import_boundary._repo(elsewhere / "other", "notes.txt", "another repository's file\n")
    listed = import_boundary._git(other, "rev-list", "--objects", "--all").split("\n")
    theirs = [line.split(" ", 1)[0] for line in listed]
    import_boundary._rig(rigging, origin, other)
    before = _files(other)

    # The rigging is live: the same clone of a repository with no record takes the commit.
    worktree_ops.clone_repo(origin, tmp_path / "host")
    assert import_boundary._has(tmp_path / "host", theirs[0]), "the rigging reaches nothing"

    _recorded(origin, isolation)
    clone = tmp_path / "clone"
    with contextlib.suppress(errors.GitError):
        worktree_ops.clone_repo(origin, clone)
    held = (clone / ".git").is_dir()
    arrived = [sha for sha in theirs if held and import_boundary._has(clone, sha)]
    assert not arrived, f"the clone holds another repository's objects: {arrived}"
    assert _files(other) == before


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_recorded_origin_s_clone_holds_the_commits_of_its_hidden_refs(
    tmp_path: pathlib.Path, isolation: str
) -> None:
    """A clone by transfer took the branches alone, so a commit only `refs/agent6/` held was absent.

    A child's clone then could not check out its parent's chain tip. The clone gains no
    `refs/agent6/` ref, and an object no ref holds stays behind.
    """
    origin = _origin(tmp_path)
    import_boundary._git(origin, "commit", "-q", "--allow-empty", "-m", "a turn on the chain")
    hidden = import_boundary._git(origin, "rev-parse", "HEAD")
    import_boundary._git(origin, "update-ref", "refs/agent6/chains/s1", hidden)
    import_boundary._git(origin, "reset", "-q", "--hard", "HEAD~1")
    stray = _stray(origin)
    _recorded(origin, isolation)
    clone = tmp_path / "clone"

    worktree_ops.clone_repo(origin, clone)
    worktree_ops.checkout_detached(clone, hidden)

    assert import_boundary._git(clone, "rev-parse", "HEAD") == hidden
    assert import_boundary._git(clone, "for-each-ref", "refs/agent6/") == ""
    assert not import_boundary._has(clone, stray), "a local clone: the test pins nothing"


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_fork_s_clone_of_a_recorded_repository_checks_out_an_undone_turn(
    tmp_path: pathlib.Path, isolation: str
) -> None:
    """A clone by transfer took no commit that no ref holds: a fork at an undone turn failed.

    `/undo` moves the chain back and leaves the turn's commit with no ref.
    """
    origin = _origin(tmp_path)
    tree = import_boundary._git(origin, "rev-parse", "HEAD^{tree}")
    undone = import_boundary._git(origin, "commit-tree", "-m", "an undone turn", "-p", "HEAD", tree)
    stray = _stray(origin)
    _recorded(origin, isolation)
    fork = tmp_path / "fork"

    made = fork_worktrees.add_session_worktree(origin, fork, undone, "clone")

    assert made == fork_worktrees.Checkout(fork, None)
    assert import_boundary._git(fork, "rev-parse", "HEAD") == undone
    assert not import_boundary._has(fork, stray), "a local clone: the test pins nothing"


@jail_cases.needs_partial
def test_a_review_s_clone_of_a_recorded_repository_holds_the_base(
    feature_repo: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A review's clone by transfer held its head, and no base only a remote-tracking ref held.

    The reviewer's `git diff <base tree> <head tree>` then failed in the clone.
    """
    repo = feature_repo
    config = tmp_path / "cfg" / "agent6" / "config.toml"
    config.write_text(config.read_text(encoding="utf-8").replace('"none"', '"partial"'))
    import_boundary._git(repo, "switch", "-qc", "upstream")
    (repo / "c.py").write_text("z = 1\n", encoding="utf-8")
    import_boundary._git(repo, "add", "c.py")
    import_boundary._git(repo, "commit", "-qm", "upstream")
    base = import_boundary._git(repo, "rev-parse", "HEAD")
    import_boundary._git(repo, "switch", "-q", "main")
    import_boundary._git(repo, "update-ref", "refs/remotes/upstream/main", base)
    import_boundary._git(repo, "branch", "-qD", "upstream")
    stray = _stray(repo)
    routing._record(repo, "partial")

    def answers(*_a: object, **_k: object) -> clone_tests._Answers:
        return clone_tests._Answers()

    monkeypatch.setattr(role_providers, "build_role_provider", answers)

    assert entry.cli_main(["ask", "/review upstream/main..feature"]) == 0

    (ask,) = (paths.state_dir(repo) / "sessions/asks").iterdir()
    clone = sessions_manifest.read_manifest(ask).worktree
    assert clone is not None and fork_worktrees.is_clone(clone)
    assert not import_boundary._has(clone, stray), "a local clone: the test pins nothing"
    assert import_boundary._has(clone, base)
    trees = [
        import_boundary._git(repo, "rev-parse", f"{rev}^{{tree}}") for rev in (base, "feature")
    ]
    assert "z = 1" in import_boundary._git(clone, "diff", *trees)


@jail_cases.needs_partial
@pytest.mark.parametrize("held", [True, False], ids=["remote-tracking-ref", "no-ref"])
def test_a_fork_of_a_review_by_transfer_holds_the_base(
    feature_repo: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, held: bool
) -> None:
    """A fork's clone by transfer lacked the review's base, and then held its tree alone.

    Its resume read no rule there and said nothing, and the diff the review names failed. With
    the tree alone, `git log` of the reviewed range still failed. A fork of the fork is the same.
    """
    repo = feature_repo
    config = tmp_path / "cfg" / "agent6" / "config.toml"
    config.write_text(config.read_text(encoding="utf-8").replace('"none"', '"partial"'))
    import_boundary._git(repo, "switch", "-qc", "upstream")
    (repo / "AGENTS.md").write_text("Keep the API stable.\n", encoding="utf-8")
    import_boundary._git(repo, "add", "AGENTS.md")
    import_boundary._git(repo, "commit", "-qm", "upstream")
    base = import_boundary._git(repo, "rev-parse", "HEAD")
    import_boundary._git(repo, "switch", "-q", "main")
    import_boundary._git(repo, "update-ref", "refs/remotes/upstream/main", base)
    import_boundary._git(repo, "branch", "-qD", "upstream")
    stray = _stray(repo)
    routing._record(repo, "partial")
    rules: list[str | None] = []
    resume = loop.Harness.resume

    def recorded(self: loop.Harness, *, steer: str = "") -> loop_snapshot.SessionResult:
        rules.append(self.base_rules)
        return resume(self, steer=steer)

    monkeypatch.setattr(loop.Harness, "resume", recorded)
    clone_tests._script(monkeypatch)
    review = ["run", "--session-id", "rv-SRC001", "/review upstream/main..feature"]
    assert entry.cli_main(review) == 0
    if not held:
        import_boundary._git(repo, "update-ref", "-d", "refs/remotes/upstream/main")

    trees = [
        import_boundary._git(repo, "rev-parse", f"{rev}^{{tree}}") for rev in (base, "feature")
    ]
    for source, fork in (("rv-SRC001", "rv-FRK001"), ("rv-FRK001", "rv-FRK002")):
        argv = ["fork", "--session-id", fork, "--steer", "check it again", source]
        assert entry.cli_main(argv) == 0
        clone = clone_tests._manifest(repo, fork).worktree
        assert clone is not None and fork_worktrees.is_clone(clone)
        assert not import_boundary._has(clone, stray), "a local clone: the test pins nothing"
        read = rules.pop()
        assert read is not None and "Keep the API stable." in read
        assert "Keep the API stable." in import_boundary._git(clone, "diff", *trees)
        assert import_boundary._git(clone, "log", "--format=%s", f"{base}..feature") == "feature"


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_review_s_fork_outlives_a_base_its_repository_pruned(
    tmp_path: pathlib.Path, isolation: str
) -> None:
    """Its saved conversation holds the review's rules and patch, so the fork is still made."""
    origin = _origin(tmp_path)
    head = import_boundary._git(origin, "rev-parse", "HEAD")
    _recorded(origin, isolation)
    fork = tmp_path / "fork"

    made = fork_worktrees.add_session_worktree(origin, fork, head, "clone", base="e" * 40)

    assert made == fork_worktrees.Checkout(fork, None)
    assert import_boundary._git(fork, "rev-parse", "HEAD") == head


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
@pytest.mark.parametrize("reserved", [False, True])
def test_a_clone_by_transfer_whose_fetch_fails_leaves_no_checkout(
    tmp_path: pathlib.Path, isolation: str, reserved: bool
) -> None:
    """A clone by transfer whose fetch of the held commit failed left a full checkout behind.

    A fork registers the removal of its clone once `clone_repo` returns, so nothing removed it.
    A folder the caller reserved stays, empty, as `git clone` leaves one.
    """
    origin = _origin(tmp_path)
    _recorded(origin, isolation)
    clone = tmp_path / "clone"
    if reserved:
        clone.mkdir()

    with pytest.raises(errors.GitError, match=r"fetch from .* failed"):
        worktree_ops.clone_repo(origin, clone, holding="e" * 40)

    if reserved:
        assert list(clone.iterdir()) == []
    else:
        assert not clone.exists()


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_clone_by_transfer_leaves_no_trace_of_its_sender(
    tmp_path: pathlib.Path, isolation: str
) -> None:
    """The sender's command in the clone's config would run at the operator's next fetch there.

    The sender's record, the jail policy the command reads, stays in no file either.
    """
    origin = _origin(tmp_path)
    stray = _stray(origin)
    _recorded(origin, isolation)
    clone = tmp_path / "clone"

    worktree_ops.clone_repo(origin, clone)

    assert not import_boundary._has(clone, stray), "a local clone: the test pins nothing"
    keys = import_boundary._git(clone, "config", "--local", "--name-only", "--list").split("\n")
    assert [key for key in keys if "uploadpack" in key.lower()] == []
    assert list(paths.state_base().rglob("sender.json")) == []
    assert import_boundary._git(clone, "config", "remote.origin.url") == str(origin)


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_clone_whose_sender_never_answers_stops_at_the_transfer_limit(
    tmp_path: pathlib.Path, isolation: str
) -> None:
    """A clone by transfer waited for its sender as long as a plain git call, 120 s.

    The origin's config is a FIFO nobody writes, so its `git upload-pack` never answers.
    """
    origin = _origin(tmp_path)
    routing._record(origin, isolation)
    config = origin / ".git" / "config"
    config.unlink()
    os.mkfifo(config)
    started = time.monotonic()
    # Its own process group: a caller that never returns is stopped with all it started.
    clone = subprocess.Popen(
        [sys.executable, "-P", "-c", _CLONE, str(origin), str(tmp_path / "clone"), isolation],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = clone.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(clone.pid, signal.SIGKILL)
        clone.communicate()
        pytest.fail("the clone's caller never returned")
    said = f"the clone of {origin} took longer than the transfer limit of 2s and was stopped"
    assert said in out, out + err
    assert time.monotonic() - started < 30
