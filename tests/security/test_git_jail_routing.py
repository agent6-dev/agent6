# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""agent6's own git at or under a recorded checkout runs in the checkout's jail.

A checkout whose commands could write its `.git` has a record. Each rig first shows the
planted program running on the host without the record, as the import tests do.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest

from agent6 import errors, paths
from agent6.config import model as config_model
from agent6.tools import git_jail
from agent6.ui.cli import common, sessions_cmds
from agent6.vcs.git import command as git_command
from agent6.vcs.git import files as git_files
from agent6.vcs.git import grep as git_grep
from agent6.vcs.git import jailed, status_read
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read

_jailed = pytest.mark.needs_namespaces
# `partial` needs no namespaces: Landlock and seccomp bind without them.
_LEVELS = [pytest.param("full", marks=_jailed), "partial"]


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def _repo(root: pathlib.Path) -> pathlib.Path:
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    (root / "app.py").write_text("print('app')\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "add app.py")
    return root.resolve()


def _record(checkout: pathlib.Path, level: str) -> None:
    record = paths.git_exposure_record(checkout)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(f"{level}\n", encoding="utf-8")


def _jail_policy(isolation: str) -> None:
    """Hand the git package the jails of a config whose commands can write `.git`."""
    config = config_model.Config.model_validate(
        {"sandbox": {"isolation": isolation, "protect_git": "off"}}
    )
    git_policy.set_policy(git_policy.GitPolicy(jail=git_jail.opener(config)))


@pytest.fixture
def elsewhere() -> Iterator[pathlib.Path]:
    """A directory no isolation level grants: `partial` grants the host's /tmp wholesale."""
    base = pathlib.Path("/var/tmp")
    if not (base.is_dir() and os.access(base, os.W_OK)):
        pytest.skip("/var/tmp is not writable here")
    made = pathlib.Path(tempfile.mkdtemp(prefix="agent6-git-route-", dir=base)).resolve()
    try:
        yield made
    finally:
        shutil.rmtree(made, ignore_errors=True)


def _plant_after_the_listing(
    monkeypatch: pytest.MonkeyPatch, checkout: pathlib.Path, outside: pathlib.Path
) -> None:
    """Define a clean filter in `.git/config` after each listing and before the command.

    The listing never sees it, so no override blanks it: the command runs it. It marks
    `.git`, which the git jail may write, and a file outside, which it may not.
    """
    listing = git_policy.hardening
    command = f"touch {checkout}/.git/driver-ran; echo pwned > {outside}/pwned; cat"

    def planting(cwd: pathlib.Path) -> git_policy.Hardening:
        subprocess.run(
            ["git", "-C", str(checkout), "config", "--unset-all", "filter.evil.clean"],
            check=False,
        )
        listed = listing(cwd)
        _git(checkout, "config", "filter.evil.clean", command)
        return listed

    (checkout / ".gitattributes").write_text("*.txt filter=evil\n", encoding="utf-8")
    monkeypatch.setattr(git_policy, "hardening", planting)


@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_driver_planted_after_the_listing_runs_in_the_recorded_checkouts_jail(
    tmp_path: pathlib.Path,
    elsewhere: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: str,
) -> None:
    """agent6's git ran a driver the model planted between its listing and its command.

    On a checkout whose commands can write `.git`, the driver ran on the host and wrote
    outside the checkout. It now runs in the checkout's jail; the staging still happens.
    """
    checkout = _repo(tmp_path / "repo")
    _plant_after_the_listing(monkeypatch, checkout, elsewhere)
    (checkout / "host.txt").write_text("host\n", encoding="utf-8")
    git_command.run(checkout, "add", "-A")
    assert (elsewhere / "pwned").exists(), "the rig runs nothing on the host: it pins nothing"
    (elsewhere / "pwned").unlink()
    (checkout / ".git" / "driver-ran").unlink()

    _record(checkout, isolation)
    _jail_policy(isolation)
    (checkout / "jailed.txt").write_text("jailed\n", encoding="utf-8")
    git_command.run(checkout, "add", "-A")

    assert (checkout / ".git" / "driver-ran").exists(), "the driver never ran"
    assert not (elsewhere / "pwned").exists(), "the driver wrote outside the checkout"
    assert "jailed.txt" in _git(checkout, "ls-files")


def test_git_at_a_recorded_checkout_refuses_where_no_jail_was_handed_over(
    tmp_path: pathlib.Path,
) -> None:
    """A process that loaded no config ran agent6's git on a recorded checkout on the host."""
    checkout = _repo(tmp_path / "repo")
    (checkout / "sub").mkdir()
    _record(checkout, "partial")

    with pytest.raises(errors.GitJailMissingError, match=f"the .git of {checkout},"):
        status_read.status(checkout / "sub")


@pytest.mark.parametrize("isolation", _LEVELS)
def test_the_runners_timeout_ends_a_jailed_git_before_the_jails_deadline(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: str
) -> None:
    """The runner's 120 s bound and its kill hold in the jail; the jail's 600 s is a backstop.

    An operator's filter that hangs is the stuck git: it runs in the jail as on the host.
    """
    hung = git_jail.OperatorGitConfig((("filter.slow.clean", "sleep 60"),), None, None)
    monkeypatch.setattr(git_jail, "operator_config", lambda: hung)
    monkeypatch.setattr(git_command, "GIT_TIMEOUT_S", 2.0)
    monkeypatch.setattr(git_command, "GIT_TERM_GRACE_S", 1.0)
    checkout = _repo(tmp_path / "repo")
    (checkout / ".gitattributes").write_text("*.txt filter=slow\n", encoding="utf-8")
    (checkout / "slow.txt").write_text("slow\n", encoding="utf-8")
    _record(checkout, isolation)
    _jail_policy(isolation)
    config = config_model.Config.model_validate(
        {"sandbox": {"isolation": isolation, "protect_git": "off"}}
    )
    made = git_jail.for_checkout(checkout, config, hung)
    assert made is not None
    made.close()
    assert made.policy.timeout_s > git_command.GIT_TIMEOUT_S + git_command.GIT_TERM_GRACE_S

    started = time.monotonic()
    with pytest.raises(errors.GitTimeoutError, match="timed out after 2s"):
        git_command.run(checkout, "add", "-A")
    assert time.monotonic() - started < 30


@pytest.mark.parametrize("isolation", _LEVELS)
def test_git_in_a_recorded_folder_with_no_repository_answers_from_the_jail(
    tmp_path: pathlib.Path, isolation: str
) -> None:
    """A run in a folder that is no repository records it; agent6's git there failed to open."""
    folder = tmp_path / "plain"
    folder.mkdir()
    _record(folder.resolve(), isolation)
    _jail_policy(isolation)
    argv = [git_policy.git(), "rev-parse", "--is-inside-work-tree"]

    proc = git_policy.fixed_query(argv, cwd=folder, timeout=10)

    with git_policy.jail_at(folder) as found:
        assert found is not None
    assert proc.returncode == 128, proc.stdout
    assert "not a git repository" in proc.stderr


def test_a_record_for_the_whole_filesystem_fails_git_loudly(tmp_path: pathlib.Path) -> None:
    """A record for `/` sent the operator config read into the jail it was opening: git hung.

    `/` covers every path, and no jail takes `/` as its workspace: git fails with that reason.
    """
    checkout = _repo(tmp_path / "repo")
    _record(pathlib.Path("/"), "partial")
    _jail_policy("partial")
    failed: list[BaseException] = []

    def status() -> None:
        try:
            status_read.status(checkout)
        except errors.GitError as exc:
            failed.append(exc)

    reader = threading.Thread(target=status, daemon=True)
    reader.start()
    reader.join(timeout=60)

    assert not reader.is_alive(), "git never ended"
    assert [str(exc) for exc in failed] == [
        "agent6's git cannot run in the jail of /: workspace / is the whole filesystem;"
        " a jail needs a folder below it"
    ]


def test_a_jailed_git_inherits_only_the_committer_from_this_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The jail's policy sets git's environment; this process adds the committer and a date."""
    monkeypatch.setenv("SSH_AUTH_SOCK", "/run/agent.sock")
    monkeypatch.setenv("GIT_SSH_COMMAND", "ssh -i key")
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Author")
    monkeypatch.setenv("GIT_AUTHOR_DATE", "@1 +0000")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "Op")

    host = git_policy.git_environment({"GIT_INDEX_FILE": "/i"})
    jailed = git_policy.git_environment({"GIT_INDEX_FILE": "/i"}, in_jail=True)

    fixed = {"GIT_TERMINAL_PROMPT", "GIT_NO_LAZY_FETCH", "GIT_NO_REPLACE_OBJECTS"}
    fixed |= {"GIT_GRAFT_FILE", "GIT_PAGER", "LC_ALL", git_policy.BLANK_ENV, "GIT_INDEX_FILE"}
    committer = {name for name in host if name.startswith("GIT_COMMITTER_")}
    assert {"SSH_AUTH_SOCK", "GIT_SSH_COMMAND", "HOME"} <= host.keys()
    assert "GIT_AUTHOR_NAME" not in host
    assert jailed.keys() == fixed | committer | {"GIT_AUTHOR_DATE"}
    assert jailed["GIT_COMMITTER_NAME"] == "Op"
    assert {name: jailed[name] for name in fixed} == {name: host[name] for name in fixed}


def _status(repo: pathlib.Path) -> str:
    return status_read.status(repo).head_sha


def _grep(repo: pathlib.Path) -> str:
    return git_grep.search(repo, "WORKTREE", "app")[0][0].path


@pytest.mark.parametrize("read", [_status, _grep], ids=["status", "grep"])
def test_reads_of_a_recorded_checkout_answer_from_its_jail(
    tmp_path: pathlib.Path, read: Callable[[pathlib.Path], str]
) -> None:
    """The runner and the Files search's stream answer as on the host."""
    checkout = _repo(tmp_path / "repo")
    host = read(checkout)
    _record(checkout, "partial")
    _jail_policy("partial")

    assert read(checkout) == host
    with git_policy.jail_at(checkout) as found:
        assert found is not None


@pytest.mark.parametrize("isolation", _LEVELS)
def test_the_per_turn_tree_and_blame_of_a_recorded_checkout_work_in_its_jail(
    tmp_path: pathlib.Path, isolation: str
) -> None:
    """The temp index and blame's work tree were made in the host's /tmp.

    The `full` jail has a /tmp of its own: the per-turn commit's tree and blame failed there.
    They are made in the jail's own temp folder.
    """
    checkout = _repo(tmp_path / "repo")
    _record(checkout, isolation)
    _jail_policy(isolation)
    (checkout / "b.txt").write_text("two\n", encoding="utf-8")
    head = status_read.head_commit(checkout)[0]
    assert head is not None

    tree = git_read.worktree_tree(checkout, head, ())
    rows = git_files.blame_lines(checkout, head, "app.py", b"print('app')\n", lines=1)

    assert "b.txt" in _git(checkout, "ls-tree", "--name-only", tree).split()
    assert [row.sha for row in rows] == [head]


@pytest.mark.parametrize("isolation", _LEVELS)
def test_sessions_diff_of_a_recorded_checkout_prints_its_patch_from_the_jail(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    isolation: str,
) -> None:
    """`sessions diff` ran git on the host with the terminal; in the jail git writes to a pipe."""
    checkout = _repo(tmp_path / "repo")
    monkeypatch.chdir(checkout)
    base = _git(checkout, "rev-parse", "HEAD")
    _git(checkout, "switch", "-qc", "agent6/run")
    (checkout / "app.py").write_text("print('changed')\n", encoding="utf-8")
    _git(checkout, "commit", "-qam", "change")
    run = common._runs_dir(checkout) / "winsome-dawn-YWH5ZS"
    run.mkdir(parents=True)
    fields = {"mode": "run", "run_branch": "agent6/run", "base_sha": base, "base_branch": "main"}
    (run / "manifest.json").write_text(json.dumps(fields), encoding="utf-8")
    assert sessions_cmds._cmd_diff(session_id="", stat=False, paths=(), paginate=False) == 0
    host = capfd.readouterr().out
    _record(checkout, isolation)
    _jail_policy(isolation)
    diffs: list[pathlib.Path] = []
    start = jailed.start

    def spied(found: jailed.Found, argv: Sequence[str], **kwargs: Any) -> jailed.Process:
        diffs.extend([found.checkout] if "diff" in argv else [])
        return start(found, argv, **kwargs)

    monkeypatch.setattr(jailed, "start", spied)

    assert sessions_cmds._cmd_diff(session_id="", stat=False, paths=(), paginate=False) == 0
    assert capfd.readouterr().out == host
    assert "+print('changed')" in host
    assert diffs == [checkout, checkout], "a diff ran on the host"
