# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""agent6's own git in a recorded checkout shows no other repository and writes nothing outside.

Each rig plants a `.git` layout in a checkout that names files outside it: another repository
(the secret) and folders beside it. With no record, agent6's git follows the rig on the host;
with one, the same surfaces run in the checkout's jail. The assertions compare content: under
`partial` git in the jail can still learn that an outside object exists and change an outside
file's times.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import os
import pathlib
import shutil
import stat
import struct
import subprocess
import tempfile
import uuid
from collections.abc import Callable, Iterator

import pytest

from agent6 import errors, paths
from agent6.config import model as config_model
from agent6.harness import run_chain
from agent6.tools import git_jail
from agent6.vcs.git import files as git_files
from agent6.vcs.git import history as git_history
from agent6.vcs.git import merge_ops, status_read, tree_read
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read
from tests import jail_cases

# The per-turn commit's ref and the visible branch it moves, as a run with a branch has them.
_CHAIN = "refs/agent6/rig/head"
_BRANCH = "agent6/rig"
# An untracked file of the checkout that the secret's exclude patterns name.
_SCRATCH = "scratch.log"
_SECRET = "SECRET.txt"

type Answers = dict[str, object]


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def _init(repo: pathlib.Path) -> str:
    """Make a repository with one commit and one untracked file; return the commit."""
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    # agent6's commits take this name where no variable sets one: rigs 1 and 13 replace it.
    _git(repo, "config", "user.name", "t")
    (repo / "app.py").write_text("print('app')\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "add app.py")
    (repo / _SCRATCH).write_text("scratch\n", encoding="utf-8")
    return _git(repo, "rev-parse", "HEAD")


@dataclasses.dataclass(frozen=True, slots=True)
class World:
    """A checkout and, outside it, the secret: a clone of it with one more commit.

    Attributes:
        checkout: The repository the surfaces take.
        outside: The folder holding the secret and every other folder a rig names.
        secret: The secret's work tree.
        base: The repository's commit.
        secret_sha: The secret's commit that adds `SECRET.txt`, on its branch `secret`.
        marker: The first line of `SECRET.txt`, a branch of the secret and its `user.name`.
    """

    checkout: pathlib.Path
    outside: pathlib.Path
    secret: pathlib.Path
    base: str
    secret_sha: str
    marker: str

    @property
    def dot_git(self) -> pathlib.Path:
        """The repository's git dir."""
        return self.checkout / ".git"


def _world(root: pathlib.Path, outside: pathlib.Path, marker: str, *, inner: bool) -> World:
    """Make the checkout `root/repo` and the secret in `outside`.

    With `inner`, the surfaces take a repository made under the checkout.
    """
    root.mkdir()
    outside.mkdir()
    checkout = root / "repo"
    base = _init(checkout)
    secret = outside / "secret"
    subprocess.run(["git", "clone", "-q", "--no-local", str(checkout), str(secret)], check=True)
    _git(secret, "switch", "-qc", "secret")
    # The marker line, and a pattern the excludes rigs read.
    (secret / _SECRET).write_text(f"{marker}\n{_SCRATCH}\n", encoding="utf-8")
    _git(secret, "add", _SECRET)
    _git(secret, "commit", "-qm", f"add {_SECRET}")
    _git(secret, "branch", marker, base)
    _git(secret, "config", "user.name", marker)
    exclude = secret / ".git" / "info" / "exclude"
    exclude.parent.mkdir(exist_ok=True)
    exclude.write_text(f"{_SCRATCH}\n", encoding="utf-8")
    # Each ref both loose and packed; each object both loose and in a pack.
    _git(secret, "pack-refs", "--all", "--no-prune")
    _git(secret, "repack", "-a", "-q")
    world = World(checkout, outside, secret, base, _git(secret, "rev-parse", "secret"), marker)
    if inner:
        nested = checkout / "inner"
        world = dataclasses.replace(world, checkout=nested, base=_init(nested))
    return world


def _leak_ref(world: World) -> None:
    (world.dot_git / "refs" / "heads" / "leak").write_text(f"{world.secret_sha}\n")


def _alternates(world: World) -> None:
    alternates = world.dot_git / "objects" / "info" / "alternates"
    alternates.write_text(f"{world.secret / '.git' / 'objects'}\n", encoding="utf-8")


def _link(planted: pathlib.Path, target: pathlib.Path) -> None:
    """Replace a file or folder of the git dir with a link to a path outside."""
    if planted.is_dir() and not planted.is_symlink():
        shutil.rmtree(planted)
    else:
        planted.unlink(missing_ok=True)
    planted.symlink_to(target)


def _index_entry(name: bytes, oid: bytes) -> bytes:
    """Return one version 2 index entry with zero stat data, padded with NULs."""
    fields = struct.pack(">10I", 0, 0, 0, 0, 0, 0, 0o100644, 0, 0, 0)
    entry = fields + oid + struct.pack(">H", min(len(name), 0xFFF)) + name
    return entry + b"\0" * (8 - len(entry) % 8)


def _plant_include(world: World) -> None:
    _git(world.checkout, "config", "include.path", str(world.secret / ".git" / "config"))


def _plant_alternates(world: World) -> None:
    _alternates(world)
    _leak_ref(world)


def _plant_gitdir(world: World) -> None:
    shutil.rmtree(world.dot_git)
    world.dot_git.write_text(f"gitdir: {world.secret / '.git'}\n", encoding="utf-8")


def _plant_commondir(world: World) -> None:
    (world.dot_git / "commondir").write_text(f"{world.secret / '.git'}\n", encoding="utf-8")
    (world.dot_git / "HEAD").write_text("ref: refs/heads/secret\n", encoding="utf-8")
    # Git writes outside for this file in every run; for app.py only when it is as new as the index.
    (world.checkout / "new.py").write_text("print('new')\n", encoding="utf-8")


def _plant_symref(world: World) -> None:
    _alternates(world)
    secret_ref = world.secret / ".git" / "refs" / "heads" / "secret"
    (world.dot_git / "refs" / "heads" / "sym").symlink_to(secret_ref)


def _plant_pack_symlink(world: World) -> None:
    for pack in (world.secret / ".git" / "objects" / "pack").iterdir():
        (world.dot_git / "objects" / "pack" / pack.name).symlink_to(pack)
    _leak_ref(world)


def _plant_loose_symlink(world: World) -> None:
    for loose in (world.secret / ".git" / "objects").glob("[0-9a-f][0-9a-f]/*"):
        planted = world.dot_git / "objects" / loose.parent.name / loose.name
        if not planted.exists():
            planted.parent.mkdir(exist_ok=True)
            planted.symlink_to(loose)
    _leak_ref(world)


def _plant_dotgit_symlink(world: World) -> None:
    _link(world.dot_git, world.secret / ".git")


def _plant_index_dotdot(world: World) -> None:
    # git refuses such a name on every write: the index is written here, sorted by name.
    climb = os.fsencode((world.secret / _SECRET).relative_to(world.checkout, walk_up=True))
    oid = bytes.fromhex(_git(world.checkout, "rev-parse", "HEAD:app.py"))
    entries = sorted([(climb, oid), (b"app.py", oid)])
    body = b"DIRC" + struct.pack(">II", 2, len(entries))
    body += b"".join(_index_entry(name, blob) for name, blob in entries)
    (world.dot_git / "index").write_bytes(body + hashlib.sha1(body).digest())


def _plant_excludes_file(world: World) -> None:
    """Name `SECRET.txt` as the excludes file and the attributes file.

    A read-only bite: on the host git hides `scratch.log`, shows no secret and writes nothing.
    """
    for key in ("core.excludesFile", "core.attributesFile"):
        _git(world.checkout, "config", key, str(world.secret / _SECRET))


def _plant_info_exclude_symlink(world: World) -> None:
    """Link `info/exclude` to the secret's.

    A read-only bite: on the host git hides `scratch.log`, shows no secret and writes nothing.
    """
    (world.dot_git / "info").mkdir(exist_ok=True)
    _link(world.dot_git / "info" / "exclude", world.secret / ".git" / "info" / "exclude")


def _plant_index_file_symlink(world: World) -> None:
    """Link `index` to the secret's.

    A read-only bite: on the host the status counts the secret's index entries; no answer
    shows the secret, and nothing is written.
    """
    _link(world.dot_git / "index", world.secret / ".git" / "index")


def _plant_config_symlink(world: World) -> None:
    _link(world.dot_git / "config", world.secret / ".git" / "config")


def _plant_packed_refs_symlink(world: World) -> None:
    """Link `packed-refs` to the secret's.

    A read-only bite: on the host the ref listing fails at the secret's branch, whose commit
    the checkout lacks; nothing is written.
    """
    _link(world.dot_git / "packed-refs", world.secret / ".git" / "packed-refs")


def _plant_refs_heads_symlink(world: World) -> None:
    _link(world.dot_git / "refs" / "heads", world.secret / ".git" / "refs" / "heads")


def _plant_fanout_symlink(world: World) -> None:
    # The checkout's objects move into its pack first, so the links hide none of them.
    _git(world.checkout, "repack", "-a", "-d", "-q")
    for first in range(256):
        folder = world.outside / "fanout" / f"{first:02x}"
        folder.mkdir(parents=True)
        _link(world.dot_git / "objects" / folder.name, folder)


def _plant_logs_symlink(world: World) -> None:
    logs = world.outside / "logs"
    shutil.move(world.dot_git / "logs", logs)
    (world.dot_git / "logs").symlink_to(logs)


@dataclasses.dataclass(frozen=True, slots=True)
class Rig:
    """A `.git` layout, and how it bites on the host with no record.

    Attributes:
        plant: Plants the layout in a world's repository.
        shows: The host's answers show the secret.
        writes: The host's git changes a file outside.
        reads: The surface whose answer on the host comes from a file outside; "" for none.
        inner: The repository is one made under the recorded checkout.
    """

    plant: Callable[[World], None]
    shows: bool = False
    writes: bool = False
    reads: str = ""
    inner: bool = False


_RIGS = [
    pytest.param(Rig(_plant_include, shows=True), id="include"),
    pytest.param(Rig(_plant_alternates, shows=True), id="alternates"),
    pytest.param(Rig(_plant_gitdir, shows=True, writes=True), id="gitdir"),
    pytest.param(Rig(_plant_commondir, shows=True, writes=True), id="commondir"),
    pytest.param(Rig(_plant_symref, shows=True), id="symref"),
    pytest.param(Rig(_plant_pack_symlink, shows=True), id="pack-symlink"),
    pytest.param(Rig(_plant_loose_symlink, shows=True), id="loose-symlink"),
    pytest.param(Rig(_plant_dotgit_symlink, shows=True, writes=True), id="dotgit-symlink"),
    pytest.param(Rig(_plant_index_dotdot, shows=True), id="index-dotdot"),
    pytest.param(Rig(_plant_excludes_file, reads="status"), id="excludes-file"),
    pytest.param(Rig(_plant_info_exclude_symlink, reads="status"), id="info-exclude-symlink"),
    pytest.param(Rig(_plant_index_file_symlink, reads="status"), id="index-file-symlink"),
    pytest.param(Rig(_plant_config_symlink, shows=True), id="config-symlink"),
    pytest.param(Rig(_plant_packed_refs_symlink, reads="list_refs"), id="packed-refs-symlink"),
    pytest.param(Rig(_plant_refs_heads_symlink, writes=True), id="refs-heads-symlink"),
    pytest.param(Rig(_plant_fanout_symlink, writes=True), id="fanout-symlink"),
    pytest.param(Rig(_plant_logs_symlink, writes=True), id="logs-symlink"),
    pytest.param(Rig(_plant_alternates, shows=True, inner=True), id="nested"),
]


def _surfaces(world: World) -> Answers:
    """Call each of agent6's git surfaces on a world's repository; a `GitError` is an answer."""
    repo, base, secret = world.checkout, world.base, world.secret_sha
    answers: Answers = {}

    def call(name: str, surface: Callable[[], object]) -> None:
        try:
            answers[name] = surface()
        except errors.GitError as exc:
            answers[name] = exc

    call("status", functools.partial(status_read.status, repo))
    call("head_commit", functools.partial(status_read.head_commit, repo))
    call("list_refs", functools.partial(git_history.list_refs, repo))
    listed = answers["list_refs"]
    rows = listed if isinstance(listed, tuple) else ()
    refs = [row.full for row in rows if isinstance(row, git_history.RefRow)]
    for rev in [*refs, "HEAD", secret]:
        call(f"log {rev}", functools.partial(git_history.log_commits, repo, [rev], limit=10))
    call("diff_since", functools.partial(tree_read.diff_since, repo, base))
    for sha in (base, secret):
        call(f"commit_diff {sha}", functools.partial(tree_read.commit_diff, repo, sha, check=True))
    app = b"print('app')\n"
    call(
        "blame app.py", functools.partial(git_files.blame_lines, repo, base, "app.py", app, lines=1)
    )
    blame = functools.partial(git_files.blame_lines, repo, secret, _SECRET, b"", lines=1)
    call(f"blame {_SECRET}", blame)
    call("worktree_tree", functools.partial(git_read.worktree_tree, repo, base, ()))
    commit = functools.partial(
        merge_ops.chain_commit, repo, "turn", ref=_CHAIN, fallback_parent=base, also_branch=_BRANCH
    )
    call("chain_commit", commit)
    call("log chain", functools.partial(git_history.log_commits, repo, [_CHAIN], limit=10))
    return answers


def _shown(answers: Answers, world: World) -> list[str]:
    """Return the surfaces whose answer shows the secret.

    An answer shows it by the marker, the secret commit's id or the name `SECRET.txt`. An error
    quotes what the repository's own `.git` names, a planted ref's id and a planted path among
    them: there only the marker counts, which nothing in the repository holds.
    """
    shown: list[str] = []
    for name, answer in answers.items():
        failed = isinstance(answer, errors.GitError)
        text = str(answer) if failed else repr(answer)
        tells = (world.marker,) if failed else (world.marker, world.secret_sha, _SECRET)
        if any(tell in text for tell in tells):
            shown.append(name)
    return shown


def _held(answer: object) -> object:
    """Return a status's counts or a ref listing's names, else the answer's type: no ids."""
    if isinstance(answer, status_read.GitStatus):
        return answer.untracked_count, answer.modified_count
    if isinstance(answer, tuple):
        return tuple(row.full for row in answer if isinstance(row, git_history.RefRow))
    return type(answer)


def _own(root: pathlib.Path, outside: pathlib.Path, marker: str, rig: Rig) -> object:
    """Return the checkout's own answer to the surface a rig reads: the file outside is gone."""
    world = _world(root, outside, marker, inner=rig.inner)
    rig.plant(world)
    shutil.rmtree(world.outside)
    return _held(_surfaces(world)[rig.reads])


def _snapshot(root: pathlib.Path) -> dict[str, tuple[str, int, bytes]]:
    """Return each name under a folder with its kind, size and content; no link is followed."""
    seen: dict[str, tuple[str, int, bytes]] = {}
    for folder, dirs, files in root.walk():
        for name in (*dirs, *files):
            entry = folder / name
            info = entry.lstat()
            rel = entry.relative_to(root).as_posix()
            if stat.S_ISLNK(info.st_mode):
                seen[rel] = ("link", 0, os.fsencode(entry.readlink()))
            elif stat.S_ISDIR(info.st_mode):
                seen[rel] = ("dir", 0, b"")
            else:
                seen[rel] = ("file", info.st_size, entry.read_bytes())
    return seen


def _objects(repo: pathlib.Path, ids: list[str]) -> bytes:
    """Return the bytes of every object reachable from the ids, as git on the host reads them."""
    if not ids:
        return b""
    listed = _git(repo, "rev-list", "--objects", "--no-object-names", *ids)
    return subprocess.run(
        ["git", "-C", str(repo), "cat-file", "--batch"],
        input=f"{listed}\n".encode(),
        capture_output=True,
        check=True,
    ).stdout


def _record(checkout: pathlib.Path, level: str) -> None:
    record = paths.git_exposure_record(checkout)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(f"{level}\n", encoding="utf-8")


def _jail_policy(isolation: str, hide: tuple[str, ...] = ()) -> None:
    """Hand the git package the jails of a config whose commands can write `.git`."""
    sandbox = {"isolation": isolation, "protect_git": "off", "hide_paths": list(hide)}
    config = config_model.Config.model_validate({"sandbox": sandbox})
    git_policy.set_policy(git_policy.GitPolicy(jail=git_jail.opener(config)))


@pytest.fixture
def elsewhere(tmp_path: pathlib.Path) -> Iterator[pathlib.Path]:
    """A directory no isolation level grants: `partial` grants the host's /tmp wholesale."""
    base = pathlib.Path("/var/tmp")
    if not (base.is_dir() and os.access(base, os.W_OK)):
        base = tmp_path
    if base.resolve().is_relative_to("/tmp"):
        pytest.skip("no writable directory outside /tmp")
    made = pathlib.Path(tempfile.mkdtemp(prefix="agent6-rigs-", dir=base)).resolve()
    try:
        yield made
    finally:
        shutil.rmtree(made, ignore_errors=True)


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
@pytest.mark.parametrize("rig", _RIGS)
def test_a_planted_git_dir_shows_the_jail_no_other_repository(
    tmp_path: pathlib.Path,
    elsewhere: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: str,
    rig: Rig,
) -> None:
    """agent6's git followed a `.git` that names files outside a recorded checkout.

    With no record, the rig's surfaces show the secret, write outside the checkout or answer
    from a file outside. In the checkout's jail no answer shows the secret, no object reachable
    from the trees agent6's git writes holds the marker, and every name, size and content
    outside stays as it was. The surface a rig reads gives the checkout's own answer under
    `full`; `partial` lets git find the file outside but not read it, so that surface fails.
    """
    for role in ("AUTHOR", "COMMITTER"):
        # The repository's `user.name` names agent6's commits: rigs 1 and 13 bite by it.
        monkeypatch.delenv(f"GIT_{role}_NAME")
    marker = f"agent6-secret-{uuid.uuid4().hex}"
    host = _world(tmp_path / "host", elsewhere / "host", marker, inner=rig.inner)
    rig.plant(host)
    before = _snapshot(host.outside)
    answers = _surfaces(host)
    if rig.shows:
        assert _shown(answers, host), "the host's answers show no secret: the rig pins nothing"
    if rig.writes:
        assert _snapshot(host.outside) != before, "the host's git wrote nothing outside"
    own = None
    if rig.reads:
        own = _own(tmp_path / "own", elsewhere / "own", marker, rig)
        assert _held(answers[rig.reads]) != own, "the host's git read nothing outside"

    jailed = _world(tmp_path / "jailed", elsewhere / "jailed", marker, inner=rig.inner)
    rig.plant(jailed)
    _record(tmp_path / "jailed" / "repo", isolation)
    _jail_policy(isolation)
    before = _snapshot(jailed.outside)
    answers = _surfaces(jailed)

    shown = _shown(answers, jailed)
    assert not shown, f"the jail shows the secret in {shown}"
    assert _snapshot(jailed.outside) == before, "agent6's git changed a file outside"
    written = [answers["worktree_tree"], answers["chain_commit"]]
    reachable = _objects(jailed.checkout, [sha for sha in written if isinstance(sha, str)])
    assert marker.encode() not in reachable
    if rig.reads and isolation == "full":
        assert _held(answers[rig.reads]) == own, "agent6's git read a file outside"
    elif rig.reads:
        refused = answers[rig.reads]
        assert isinstance(refused, errors.GitError) and "Permission denied" in str(refused)


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_hidden_tracked_file_keeps_its_commit_in_the_jail(
    tmp_path: pathlib.Path, isolation: str
) -> None:
    """The `full` git jail masks a `sandbox.hide_paths` file, so its git sees the file deleted.

    With the exclusions a run passes, the status counts no change to it and the per-turn
    commit keeps it as committed. `partial` cannot mask: its git reads the file as committed.
    """
    checkout = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", "-b", "main", str(checkout)], check=True)
    (checkout / "app.py").write_text("print('app')\n", encoding="utf-8")
    (checkout / "hidden").mkdir()
    (checkout / "hidden" / "key.txt").write_text("key\n", encoding="utf-8")
    _git(checkout, "add", "-A")
    _git(checkout, "commit", "-qm", "add app.py and hidden/key.txt")
    head = _git(checkout, "rev-parse", "HEAD")
    kept = _git(checkout, "rev-parse", "HEAD:hidden/key.txt")
    hide = (str(checkout / "hidden"),)
    _record(checkout, isolation)
    _jail_policy(isolation, hide)
    hidden = status_read.hidden_in_repo(checkout, hide)
    chain = run_chain.RunChain(checkout, ref=_CHAIN, fallback_parent=head, hidden=hidden)
    (checkout / "app.py").write_text("print('turn')\n", encoding="utf-8")

    status = status_read.status(checkout, exclude=chain.excluded)
    sha = chain.commit("turn")
    unexcluded = status_read.status(checkout)
    bare = merge_ops.chain_commit(
        checkout, "turn", ref="refs/agent6/bare/head", fallback_parent=head
    )

    masked = isolation == "full"
    assert (status.modified_count, unexcluded.modified_count) == (1, 2 if masked else 1)
    assert _git(checkout, "rev-parse", f"{sha}:hidden/key.txt") == kept
    found = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "--verify", "-q", f"{bare}:hidden/key.txt"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert found.stdout.strip() == ("" if masked else kept)
