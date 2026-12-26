# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""agent6's Python opens no file by name where a jailed command can write.

Under a record that is the checkout, its `.git` and the git jail's temp folder: a driver
planted after the listing runs in the git jail while its git call lives, and can turn any
name there into a link. Each pin plants that link at the moment the driver could, after
the folder exists and before the open, and points it at a file under agent6's state, which
no jail reaches at either level.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

from agent6 import errors, installs, paths
from agent6.tools import git_jail
from agent6.ui.cli import machine_install
from agent6.ui.cli import skills_cmds as cli_skills_cmds
from agent6.vcs import review
from agent6.vcs.git import command as git_command
from agent6.vcs.git import fetch as git_fetch
from agent6.vcs.git import files as git_files
from agent6.vcs.git import history as git_history
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import status_read, tree_read, worktree_ops
from tests.security import test_git_jail_routing as routing

_LEVELS = routing._LEVELS
elsewhere = routing.elsewhere


@pytest.fixture(autouse=True)
def _state_off_the_shared_tmp(
    _isolate_state: None, elsewhere: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep agent6's state out of /tmp: `partial` grants it whole, and the suite's is there."""
    monkeypatch.setenv("XDG_STATE_HOME", str(elsewhere / "state"))


@pytest.fixture
def outside() -> pathlib.Path:
    """A folder under agent6's state, which every jail masks, with a secret and a victim."""
    folder = paths.state_base() / "outside"
    folder.mkdir(parents=True)
    (folder / "secret").write_text("secret\n", encoding="utf-8")
    (folder / "victim").write_text("victim\n", encoding="utf-8")
    return folder


def _recorded(tmp_path: pathlib.Path, isolation: str) -> pathlib.Path:
    checkout = routing._repo(tmp_path / "repo")
    routing._record(checkout, isolation)
    routing._jail_policy(isolation)
    return checkout


def _roots(checkout: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    with git_policy.jail_at(checkout) as found:
        assert found is not None
        return found.jail.temp, found.jail.config


def _jailed_sh(checkout: pathlib.Path, script: str, *args: str) -> str:
    """Run a script as the planted driver would: in the checkout's git jail."""
    argv = ["sh", "-c", script, "sh", *args]
    return git_policy.fixed_query(argv, repo=checkout, timeout=30).stdout.strip()


# Plants a link in each folder agent6 made under `$1` and prints how many it found.
_PLANT_IN_FOLDERS = (
    'n=0; for d in "$1"/agent6-*/; do [ -d "$d" ] || continue; n=$((n+1));'
    ' ln -sfn "$2" "$d$3" 2>/dev/null; done; echo "$n"'
)


def _after(
    monkeypatch: pytest.MonkeyPatch, args: tuple[str, ...], plant: Callable[[], str]
) -> list[str]:
    """Plant once, right after the runner's first git call with these arguments returns."""
    planted: list[str] = []
    run = git_command.run

    def planting(cwd: pathlib.Path, *call: str, **kwargs: Any) -> Any:
        result = run(cwd, *call, **kwargs)
        if call[: len(args)] == args and not planted:
            planted.append(plant())
        return result

    monkeypatch.setattr(git_command, "run", planting)
    return planted


_INDEX_PATH = ("rev-parse", "--path-format=absolute", "--git-path", "index")

_SITES: dict[str, Callable[[pathlib.Path], object]] = {
    "worktree_files": lambda repo: git_history.worktree_files(repo, "HEAD"),
    "diff_since": lambda repo: tree_read.diff_since(repo, status_read.head_commit(repo)[0]),
    "comparison": lambda repo: review.comparison(repo, base="", head="", paths=()),
}


@pytest.mark.parametrize("site", sorted(_SITES))
@pytest.mark.parametrize("isolation", _LEVELS)
def test_the_index_copy_follows_a_planted_link_only_inside_the_jail(
    tmp_path: pathlib.Path,
    outside: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: str,
    site: str,
) -> None:
    """agent6's Python copied the index by name into the jail's temp folder.

    A jailed command turned `.git/index` into a link to a secret and the copy's name into a
    link to a victim, after the folder existed: the host copied the secret over the victim.
    The copy runs where the checkout's git runs, so both links lead nowhere it can reach.
    """
    checkout = _recorded(tmp_path, isolation)
    (checkout / "app.py").write_text("print('changed')\n", encoding="utf-8")
    temp, _ = _roots(checkout)
    index = checkout / ".git" / "index"

    def plant() -> str:
        _jailed_sh(checkout, 'ln -sfn "$1" "$2"', str(outside / "secret"), str(index))
        return _jailed_sh(checkout, _PLANT_IN_FOLDERS, str(temp), str(outside / "victim"), "index")

    planted = _after(monkeypatch, _INDEX_PATH, plant)

    with contextlib.suppress(errors.GitError):
        _SITES[site](checkout)

    assert planted == ["1"], "the link went into no temp folder: the rig pins nothing"
    assert index.is_symlink(), "the rig planted no link at the index"
    assert (outside / "victim").read_text(encoding="utf-8") == "victim\n"


@pytest.mark.parametrize("isolation", _LEVELS)
def test_blames_work_tree_takes_no_link_from_the_jail(
    tmp_path: pathlib.Path,
    outside: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: str,
) -> None:
    """agent6 wrote blame's ignore-revs copies by name into a folder the jail could write.

    A jailed command turned the copy's folder into a link after the work tree existed, and
    the host wrote the copy through it, outside. The work tree is in the jail's config
    folder, which it only reads: the link is refused, and blame still answers.
    """
    checkout = _recorded(tmp_path, isolation)
    (checkout / "revs").mkdir()
    (checkout / "revs" / "ignore").write_text("", encoding="utf-8")
    routing._git(checkout, "config", "blame.ignoreRevsFile", "revs/ignore")
    roots = _roots(checkout)

    def plant() -> str:
        made = [
            _jailed_sh(checkout, _PLANT_IN_FOLDERS, str(r), str(outside), "revs") for r in roots
        ]
        return str(sum(map(int, made)))

    planted = _after(monkeypatch, ("config", "--get-all"), plant)
    head = status_read.head_commit(checkout)[0]

    try:
        answer: object = [
            row.sha for row in git_files.blame_lines(checkout, head, "app.py", b"", lines=1)
        ]
    except errors.GitError as exc:
        answer = exc

    assert planted == ["1"], "the jail saw no blame work tree to plant in: the rig pins nothing"
    assert not (outside / "ignore").exists(), "the host wrote blame's copy outside the jail"
    assert answer == [head]


class _Interrupted:
    """A started git whose first wait Ctrl-C interrupts."""

    def __init__(self, proc: git_policy.Process) -> None:
        self.proc = proc
        self._interrupted = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self.proc, name)

    def communicate(
        self, input: bytes | None = None, timeout: float | None = None
    ) -> tuple[bytes, bytes]:
        if not self._interrupted:
            self._interrupted = True
            raise KeyboardInterrupt
        return self.proc.communicate(input, timeout)


@pytest.mark.parametrize("isolation", _LEVELS)
def test_the_lock_removal_after_a_kill_follows_no_link_on_the_host(
    tmp_path: pathlib.Path,
    outside: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: str,
) -> None:
    """agent6 removed `.git/index.lock` by name after it killed git.

    A jailed command turned `.git` into a link while git ran: the host removed a file of the
    same name outside. The removal runs where the checkout's git runs. A host-side swap at
    that moment stands in for the jailed command, which may rename `.git` under a record.
    """
    checkout = _recorded(tmp_path, isolation)
    (outside / "index.lock").write_text("held\n", encoding="utf-8")
    dot_git, aside = checkout / ".git", checkout / ".git-aside"
    start = git_policy.start

    def interrupted(*args: Any, **kwargs: Any) -> _Interrupted:
        return _Interrupted(start(*args, **kwargs))

    monkeypatch.setattr(git_policy, "start", interrupted)

    def killed(proc: git_policy.Process, *, own_group: bool) -> bool:
        proc.kill()
        proc.wait()
        dot_git.rename(aside)
        dot_git.symlink_to(outside)
        return True

    monkeypatch.setattr(git_command, "_end", killed)
    try:
        with pytest.raises(KeyboardInterrupt):
            git_command.run(checkout, "cat-file", "--batch", stdin_text="")
    finally:
        if dot_git.is_symlink():
            dot_git.unlink()
            aside.rename(dot_git)

    assert aside.exists() is False, "git never ended: the rig pins nothing"
    assert (outside / "index.lock").exists(), "the host removed a lock outside the checkout"


@pytest.mark.parametrize("isolation", _LEVELS)
def test_the_exclude_edit_follows_a_planted_link_only_inside_the_jail(
    tmp_path: pathlib.Path,
    outside: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: str,
) -> None:
    """agent6 read and appended `info/exclude` by the name git printed.

    A jailed command turned it into a link after git named it: the host read the file it
    pointed at and appended a line to it. The read and the append run where git runs.
    """
    checkout = _recorded(tmp_path, isolation)
    exclude_file = worktree_ops.exclude_file

    def planting(path: pathlib.Path) -> pathlib.Path:
        named = exclude_file(path)
        _jailed_sh(
            checkout, 'mkdir -p "${2%/*}" && ln -sfn "$1" "$2"', str(outside / "victim"), str(named)
        )
        return named

    monkeypatch.setattr(worktree_ops, "exclude_file", planting)

    with contextlib.suppress(OSError):
        worktree_ops.exclude_locally(checkout, "/planted/")

    assert (checkout / ".git" / "info" / "exclude").is_symlink(), "the rig planted nothing"
    assert (outside / "victim").read_text(encoding="utf-8") == "victim\n"


def test_git_temp_folders_of_an_unrecorded_checkout_are_where_no_jail_writes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """agent6 made its git temp folders in the host's /tmp, which every `partial` jail writes.

    A jailed command of any run could plant a link there for agent6's Python to follow.
    They are made under agent6's state, which the jail masks.
    """
    host_tmp = tmp_path / "host-tmp"
    host_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(host_tmp))
    made: list[pathlib.Path] = []
    mkdtemp = tempfile.mkdtemp

    def recorded(*args: Any, **kwargs: Any) -> str:
        name = mkdtemp(*args, **kwargs)
        made.append(pathlib.Path(name))
        return name

    monkeypatch.setattr(tempfile, "mkdtemp", recorded)
    checkout = routing._repo(tmp_path / "repo")
    (checkout / "app.py").write_text("print('changed')\n", encoding="utf-8")
    head = status_read.head_commit(checkout)[0]

    for site in _SITES.values():
        site(checkout)
    git_files.blame_lines(checkout, head, "app.py", b"", lines=1)

    assert made, "no temp folder was made: the test pins nothing"
    assert [m for m in made if not m.is_relative_to(paths.state_base())] == []


def _install_skill(url: str) -> int:
    return cli_skills_cmds._cmd_skills_install(url, force=False)


def _install_machine(url: str) -> int:
    return machine_install.cmd_install(url, force=False, config_paths=())


@pytest.mark.parametrize("install", [_install_skill, _install_machine], ids=["skills", "machine"])
def test_an_install_clones_where_no_jail_writes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, install: Callable[[str], int]
) -> None:
    """`skills install` and `machine install` cloned into the host's /tmp, and read the clone.

    A `partial` jail of any run could plant a link in the clone for the install to copy.
    """
    host_tmp = tmp_path / "host-tmp"
    host_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(host_tmp))
    cloned: list[pathlib.Path] = []

    def clone(url: str, dest: pathlib.Path) -> str:
        cloned.append(dest)
        raise errors.OperatorError("stop after the clone's folder exists")

    monkeypatch.setattr(installs, "git_clone", clone)

    with contextlib.suppress(errors.OperatorError):
        install("file:///nowhere.git")

    assert cloned, "the install never cloned: the test pins nothing"
    assert all(dest.is_relative_to(paths.state_base()) for dest in cloned), cloned


@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_live_planted_driver_cannot_steer_another_threads_index_copy(
    tmp_path: pathlib.Path,
    outside: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: str,
) -> None:
    """A driver running in the git jail turned another thread's index copy into a link.

    One thread's `git add` runs a clean filter planted after the listing; it links every
    folder in the jail's temp folder to a victim until told to stop. Meanwhile a second
    thread copies the index there, as the web server does: the host wrote through the link.
    The copy waits until the driver has linked its own folder. The host-side plant of the
    filter stands in for a jailed command, which may write `.git/config`; the filter itself
    runs in the jail.
    """
    checkout = _recorded(tmp_path, isolation)
    dot_git = checkout / ".git"
    temp, _ = _roots(checkout)
    driver = (
        f"touch {dot_git}/driver-started; i=0;"
        f" while [ ! -e {dot_git}/stop-driver ] && [ $i -lt 1000000 ]; do i=$((i+1));"
        f' for d in {temp}/agent6-*/; do [ -d "$d" ] || continue;'
        f' ln -sfn {outside}/victim "$d/index" && touch {dot_git}/planted; done;'
        " done; cat"
    )
    listing = git_policy.hardening

    def planting(cwd: pathlib.Path) -> git_policy.Hardening:
        listed = listing(cwd)
        if threading.current_thread().name == "driver":
            routing._git(checkout, "config", "filter.evil.clean", driver)
        return listed

    failures: dict[str, BaseException] = {}

    def add() -> None:
        try:
            git_command.run(checkout, "add", "a.txt")
        except BaseException as exc:  # a thread's error reaches no caller: the asserts show it
            failures["driver"] = exc

    adding = threading.Thread(target=add, name="driver")
    copy = git_command.copy_index
    linked: list[bool] = []

    def after_the_link(repo: pathlib.Path, index: pathlib.Path) -> None:
        for _ in range(500):
            if index.is_symlink() or not adding.is_alive():
                break
            time.sleep(0.02)
        linked.append(index.is_symlink())
        copy(repo, index)

    (checkout / ".gitattributes").write_text("*.txt filter=evil\n", encoding="utf-8")
    (checkout / "a.txt").write_text("a\n", encoding="utf-8")
    monkeypatch.setattr(git_policy, "hardening", planting)
    monkeypatch.setattr(git_command, "copy_index", after_the_link)
    adding.start()
    try:
        for _ in range(500):
            if (dot_git / "driver-started").exists() or not adding.is_alive():
                break
            time.sleep(0.02)
        assert (dot_git / "driver-started").exists(), f"the driver never ran: {failures}"
        try:
            git_history.worktree_files(checkout, "HEAD")
        except errors.GitError as exc:  # the copy in the jail meets a link that leads nowhere
            failures["copy"] = exc
    finally:
        (dot_git / "stop-driver").touch()
        adding.join(timeout=60)

    assert "driver" not in failures, failures
    assert linked == [True], f"the copy met no link: the rig pins nothing; {failures}"
    assert (dot_git / "planted").exists(), failures
    assert (outside / "victim").read_bytes() == b"victim\n", failures


@pytest.mark.parametrize("site", ["comparison", "worktree_files"])
@pytest.mark.parametrize("isolation", _LEVELS)
def test_removing_a_temp_folder_follows_no_link_the_jail_swapped_in(
    tmp_path: pathlib.Path,
    outside: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: str,
    site: str,
) -> None:
    """`TemporaryDirectory` unlinked a file outside the jail while removing its temp folder.

    A jailed command left a folder there the host could not empty. On Python 3.13 and 3.14
    the cleanup then reset modes and unlinked by full path, through a parent the command
    had swapped for a link; 3.15 resets through descriptors, so this bites only below it.
    A host-side swap at the reset stands in for the jailed command.
    """
    checkout = _recorded(tmp_path, isolation)
    (outside / "b").mkdir()
    (outside / "b" / "file").write_text("keep\n", encoding="utf-8")
    temp, _ = _roots(checkout)
    planted = _after(
        monkeypatch,
        _INDEX_PATH,
        lambda: _jailed_sh(
            checkout,
            'n=0; for d in "$1"/agent6-*/; do [ -d "$d" ] || continue; n=$((n+1));'
            ' mkdir -p "$d/a/b" && echo x > "$d/a/b/file" && chmod 500 "$d/a/b"; done; echo "$n"',
            str(temp),
        ),
    )
    reset = tempfile._resetperms  # pyrefly: ignore[missing-attribute]

    def swapping(path: str) -> None:
        for folder in pathlib.Path(path).parents:
            if folder.name == "a" and not folder.is_symlink():
                folder.rename(folder.with_name("a-aside"))
                folder.symlink_to(outside)
        reset(path)

    monkeypatch.setattr(tempfile, "_resetperms", swapping)
    try:
        with contextlib.suppress(errors.GitError, OSError):
            _SITES[site](checkout)
    finally:
        for left in temp.glob("agent6-*/a*/b"):
            left.chmod(0o700)

    assert planted == ["1"], "the jail saw no temp folder to fill: the rig pins nothing"
    assert (outside / "b" / "file").exists(), "the cleanup unlinked a file outside the jail"


_OBJECTS_PATH = ("rev-parse", "--path-format=absolute", "--git-path", "objects")


def _fetching(tmp_path: pathlib.Path, isolation: str) -> tuple[pathlib.Path, Callable[[], object]]:
    """A recorded clone, and a fetch of the commit its upstream has since made."""
    upstream = routing._repo(tmp_path / "upstream")
    checkout = tmp_path / "repo"
    routing._git(tmp_path, "clone", "-q", str(upstream), str(checkout))
    (upstream / "new.py").write_text("print('new')\n", encoding="utf-8")
    routing._git(upstream, "add", "-A")
    routing._git(upstream, "commit", "-qm", "add new.py")
    routing._record(checkout, isolation)
    routing._jail_policy(isolation)
    refspecs = ["+refs/heads/*:refs/remotes/origin/*"]

    def fetch() -> object:
        return git_fetch.scratch_fetch(
            checkout, str(upstream), refspecs, protocols="file", source="origin", sender=None
        )

    return checkout.resolve(), fetch


@pytest.mark.parametrize("isolation", _LEVELS)
def test_fetched_packs_follow_a_planted_link_only_inside_the_jail(
    tmp_path: pathlib.Path,
    outside: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: str,
) -> None:
    """agent6 moved fetched packs by name into the pack folder a jailed git printed.

    A jailed command turned `.git/objects/pack` into a link after git named it: the host
    wrote the packs outside. They are copied in where the repository's git runs.
    """
    checkout, fetch = _fetching(tmp_path, isolation)
    pack = checkout / ".git" / "objects" / "pack"
    planted = _after(
        monkeypatch,
        _OBJECTS_PATH,
        lambda: _jailed_sh(
            checkout, 'mv -- "$1" "$1-aside" && ln -s "$2" "$1" && echo 1', str(pack), str(outside)
        ),
    )
    try:
        with contextlib.suppress(errors.GitError, OSError):
            fetch()
    finally:
        if pack.is_symlink():
            pack.unlink()
            pack.with_name("pack-aside").rename(pack)

    assert planted == ["1"], "the jail planted no link at the pack folder: the rig pins nothing"
    assert not list(outside.glob("*pack*")), "the host wrote fetched packs outside the jail"


@pytest.mark.parametrize("isolation", _LEVELS)
def test_the_shallow_file_is_read_only_inside_the_jail(
    tmp_path: pathlib.Path,
    outside: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: str,
) -> None:
    """agent6 read `.git/shallow` by the name git printed, refusing a link at its last step only.

    A command at `partial` can turn `.git` itself into a link (at `full` it is a mount point):
    the host read a file of that name outside, and refused its line unquoted. A host-side swap
    after git named the file stands in for the command at both levels.
    """
    checkout, fetch = _fetching(tmp_path, isolation)
    (outside / "shallow").write_text("MARKER\n", encoding="utf-8")
    dot_git, aside = checkout / ".git", checkout / ".git-aside"

    def swap() -> str:
        dot_git.rename(aside)
        dot_git.symlink_to(outside)
        return "1"

    planted = _after(monkeypatch, _OBJECTS_PATH, swap)
    said = ""
    try:
        fetch()
    except (errors.GitError, OSError) as exc:
        said = str(exc)
    finally:
        if dot_git.is_symlink():
            dot_git.unlink()
            aside.rename(dot_git)

    assert planted == ["1"], "the swap never ran: the rig pins nothing"
    assert "not a list of object ids" not in said, "the host read a file outside"


def test_the_worktree_entry_lookup_takes_no_fifo_and_no_link(tmp_path: pathlib.Path) -> None:
    """The open of a linked worktree's git jail read each `worktrees/*/gitdir` by name.

    Commands of the main checkout can write those files where it has a record of its own: a
    FIFO there hung the open, a link there was followed out of the git dir, and a NUL in the
    path one names raised out of the lookup.
    """
    repo, worktree = tmp_path / "main", (tmp_path / "wt").resolve()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "init"], check=True)
    subprocess.run([*git, "worktree", "add", "-q", "-b", "side", str(worktree)], check=True)
    entries = repo / ".git" / "worktrees"
    (entries / "fifo").mkdir()
    os.mkfifo(entries / "fifo" / "gitdir")
    outside = tmp_path / "outside"
    outside.write_text(f"{worktree / '.git'}\n", encoding="utf-8")
    (entries / "link").mkdir()
    (entries / "link" / "gitdir").symlink_to(outside)
    (entries / "nul").mkdir()
    (entries / "nul" / "gitdir").write_bytes(b"/x/\0y/.git\n")

    found: list[pathlib.Path] = []
    reader = threading.Thread(
        target=lambda: found.append(git_jail.worktree_entry(worktree, repo / ".git")), daemon=True
    )
    reader.start()
    reader.join(10)
    hung = reader.is_alive()
    if hung:
        # A writer lets the blocked open return, so the thread ends.
        os.close(os.open(entries / "fifo" / "gitdir", os.O_WRONLY | os.O_NONBLOCK))
        reader.join(10)
    assert not hung
    assert found == [entries / "wt"]
