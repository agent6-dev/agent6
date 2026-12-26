# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A fetch that names no sender brings nothing a recorded source's git jail could not read.

A model's commands can write a recorded repository's `.git` and point it at another repository
on the machine. A fetch from that repository that names no sender, and the Git page's Fetch
of a local remote, run its `git upload-pack` in its git jail, where the other repository is
out of reach. Each rigging is first shown to send the other repository's commit through the
same fetch with no record, as the import tests do.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import shutil
import subprocess
import tempfile
from collections.abc import Iterator

import pytest

from agent6 import errors, kinds, paths
from agent6.vcs.git import fetch as git_fetch
from agent6.vcs.git import upload_pack, worktree_ops
from tests import jail_cases
from tests.security import test_git_clone_boundary as clone_boundary
from tests.security import test_git_import_boundary as import_boundary

_BRANCH = import_boundary._BRANCH
_RIGGINGS = ["alternates", "symlinked-ref", "gitdir", "commondir"]
# The spellings of a local remote's URL; the source's path holds a space.
_URLS = ["relative", "absolute", "file", "file-escaped"]
_SPEC = f"refs/heads/{_BRANCH}:refs/heads/fetched"


@pytest.fixture
def elsewhere(tmp_path: pathlib.Path) -> Iterator[pathlib.Path]:
    """A directory no isolation level grants: `partial` grants the host's /tmp wholesale."""
    base = pathlib.Path("/var/tmp")
    if not (base.is_dir() and os.access(base, os.W_OK)):
        base = tmp_path
    if base.resolve().is_relative_to("/tmp"):
        pytest.skip("no writable directory outside /tmp")
    made = pathlib.Path(tempfile.mkdtemp(prefix="agent6-fetch-", dir=base)).resolve()
    try:
        yield made
    finally:
        shutil.rmtree(made, ignore_errors=True)


def _source(root: pathlib.Path) -> pathlib.Path:
    """Return a repository with one commit and a branch `_rig` can point elsewhere."""
    source = import_boundary._repo(root, "app.py", "print('source')\n")
    import_boundary._git(source, "branch", _BRANCH)
    return source


def _other(elsewhere: pathlib.Path) -> tuple[pathlib.Path, list[str]]:
    """Return a repository no jail reaches, with a branch of `_BRANCH`'s name, and its objects."""
    other = import_boundary._repo(elsewhere / "other", "notes.txt", "another repository's file\n")
    import_boundary._git(other, "branch", _BRANCH)
    listed = import_boundary._git(other, "rev-list", "--objects", "--all").split("\n")
    return other, [line.split(" ", 1)[0] for line in listed]


def _receiver(root: pathlib.Path, url: str | None = None) -> pathlib.Path:
    """Return an empty repository to fetch into, with a remote `origin` at the URL if given."""
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    if url is not None:
        import_boundary._git(root, "remote", "add", "origin", url)
    return root


def _rewrite(monkeypatch: pytest.MonkeyPatch, root: pathlib.Path, to: str, named: str) -> None:
    """Make the operator's global git config rewrite a URL, as `url.<base>.insteadOf` does."""
    config = root / "config-home" / "git" / "config"
    config.parent.mkdir(parents=True)
    config.write_text(f'[url "{to}"]\n\tinsteadOf = {named}\n', encoding="utf-8")
    # agent6's git drops `GIT_CONFIG_GLOBAL`, and reads this file.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(root / "config-home"))


def _url(form: str, source: pathlib.Path) -> str:
    """Return the source's URL in a spelling of `_URLS`; a relative one resolves from a sibling."""
    if form == "relative":
        return f"../{source.name}"
    if form == "absolute":
        return str(source)
    if form == "file":
        return f"file://{source}"
    return "file://" + str(source).replace(" ", "%20")


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
@pytest.mark.parametrize("rigging", _RIGGINGS)
def test_a_rigged_recorded_source_sends_nothing_of_another_repository(
    tmp_path: pathlib.Path, elsewhere: pathlib.Path, rigging: str, isolation: str
) -> None:
    """A fetch that names no sender ran a recorded source's `git upload-pack` on the host.

    It followed the source's `.git` to another repository and sent that repository's commit,
    which the receiving session reads. The other repository lies where neither level's
    commands can read.
    """
    source = _source(tmp_path / "source")
    other, theirs = _other(elsewhere)
    import_boundary._rig(rigging, source, other)

    # The rigging is live: the same fetch from a source with no record brings the commit.
    host = _receiver(tmp_path / "host")
    worktree_ops.fetch_branch(host, source, _SPEC, sender=None)
    assert import_boundary._has(host, theirs[0]), "the rigging sends nothing: the test pins nothing"

    clone_boundary._recorded(source, isolation)
    before = clone_boundary._files(other)
    into = _receiver(tmp_path / "into")
    with contextlib.suppress(errors.GitError):
        worktree_ops.fetch_branch(into, source, _SPEC, sender=None)
    arrived = [sha for sha in theirs if import_boundary._has(into, sha)]
    assert not arrived, f"the fetch brought another repository's objects: {arrived}"
    assert clone_boundary._files(other) == before


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
@pytest.mark.parametrize("rigging", _RIGGINGS)
@pytest.mark.parametrize("form", _URLS)
def test_the_git_page_fetches_nothing_of_another_repository_from_a_rigged_local_remote(
    tmp_path: pathlib.Path, elsewhere: pathlib.Path, form: str, rigging: str, isolation: str
) -> None:
    """The Git page's Fetch ran a recorded local remote's `git upload-pack` on the host.

    The project gained another repository's commit under `refs/remotes/origin/`, whatever
    spelling the remote's URL used for the recorded repository's path.
    """
    source = _source(tmp_path / "the source")
    other, theirs = _other(elsewhere)
    import_boundary._rig(rigging, source, other)
    url = _url(form, source)

    # The rigging is live: the same Fetch of a remote with no record brings the commit.
    host = _receiver(tmp_path / "host", url)
    git_fetch.fetch_remote(host, "origin")
    assert import_boundary._has(host, theirs[0]), "the rigging sends nothing: the test pins nothing"

    clone_boundary._recorded(source, isolation)
    into = _receiver(tmp_path / "into", url)
    with contextlib.suppress(errors.GitError):
        git_fetch.fetch_remote(into, "origin")
    arrived = [sha for sha in theirs if import_boundary._has(into, sha)]
    assert not arrived, f"the Fetch brought another repository's objects: {arrived}"


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
@pytest.mark.parametrize("form", _URLS)
def test_a_clean_recorded_source_sends_from_its_git_jail(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, form: str, isolation: str
) -> None:
    """A fetch that named no sender ran a recorded source's `git upload-pack` on the host.

    Both fetches now hand the sending side to the source's git jail and still bring its
    commits, the Git page's in each spelling of the remote's URL, `%20` for the space included.
    """
    source = _source(tmp_path / "the source")
    tip = import_boundary._git(source, "rev-parse", "main")
    clone_boundary._recorded(source, isolation)
    into = _receiver(tmp_path / "into", _url(form, source))
    served: list[tuple[str, pathlib.Path]] = []
    command = upload_pack.command

    def spying(sender: kinds.JailPolicy, repository: pathlib.Path, record: pathlib.Path) -> str:
        served.append((sender.isolation, repository.resolve()))
        return command(sender, repository, record)

    monkeypatch.setattr(upload_pack, "command", spying)

    worktree_ops.fetch_branch(into, source, "main:refs/heads/fetched", sender=None)
    assert git_fetch.fetch_remote(into, "origin") == f"fetched origin: {_BRANCH}, main"

    assert served == [(isolation, source.resolve())] * 2
    assert import_boundary._git(into, "rev-parse", "fetched") == tip
    assert import_boundary._git(into, "rev-parse", "refs/remotes/origin/main") == tip


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
@pytest.mark.parametrize("named", ["https://mirror.invalid/source", "/mirror.invalid/source"])
def test_a_recorded_source_a_url_rewrite_names_sends_from_its_git_jail(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, named: str, isolation: str
) -> None:
    """The Git page's Fetch of a remote rewritten to a recorded source sent from the host.

    agent6 looked up the record at the URL the remote names, and git fetched from the URL the
    operator's `url.<base>.insteadOf` made of it.
    """
    source = _source(tmp_path / "the source")
    tip = import_boundary._git(source, "rev-parse", "main")
    clone_boundary._recorded(source, isolation)
    _rewrite(monkeypatch, tmp_path, str(source), named)
    into = _receiver(tmp_path / "into", named)
    served: list[tuple[str, pathlib.Path]] = []
    command = upload_pack.command

    def spying(sender: kinds.JailPolicy, repository: pathlib.Path, record: pathlib.Path) -> str:
        served.append((sender.isolation, repository.resolve()))
        return command(sender, repository, record)

    monkeypatch.setattr(upload_pack, "command", spying)

    assert git_fetch.fetch_remote(into, "origin") == f"fetched origin: {_BRANCH}, main"

    assert served == [(isolation, source.resolve())]
    assert import_boundary._git(into, "rev-parse", "refs/remotes/origin/main") == tip


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_url_rewrite_to_a_relative_path_refuses_the_fetch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: str
) -> None:
    """A rewrite to a relative path sent a recorded source from the host.

    git reads that path from the scratch repository's folder, and agent6 looked up no record.
    """
    source = _source(tmp_path / "the source")
    clone_boundary._recorded(source, isolation)
    scratch = (paths.state_base() / "fetch").resolve() / "scratch"
    _rewrite(
        monkeypatch, tmp_path, os.path.relpath(source.resolve(), scratch), "https://x.invalid/"
    )
    into = _receiver(tmp_path / "into", "https://x.invalid/")

    with pytest.raises(errors.GitError, match="transport 'file' not allowed"):
        git_fetch.fetch_remote(into, "origin")

    assert not import_boundary._has(into, import_boundary._git(source, "rev-parse", "main"))


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_recorded_receiver_whose_commondir_names_another_repository_writes_nothing_there(
    tmp_path: pathlib.Path, elsewhere: pathlib.Path, isolation: str
) -> None:
    """agent6's git followed a receiving clone's `commondir` and wrote the fetch there.

    The other repository gained the fetched commit, its pack and the ref. In the clone's git
    jail that repository is out of reach.
    """
    source = _source(tmp_path / "source")
    tip = import_boundary._git(source, "rev-parse", "main")
    other, _theirs = _other(elsewhere)
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(source), str(clone)], check=True)
    (clone / ".git" / "commondir").write_text(f"{other / '.git'}\n", encoding="utf-8")
    clone_boundary._recorded(clone, isolation)
    before = clone_boundary._files(other)
    spec = "main:refs/heads/fetched"

    with contextlib.suppress(errors.GitError):
        worktree_ops.fetch_branch(clone, source, spec, sender=None)

    assert clone_boundary._files(other) == before
    # The rigging is live: with no record the same fetch writes the commit and the ref there.
    paths.git_exposure_record(clone).unlink()
    worktree_ops.fetch_branch(clone, source, spec, sender=None)
    assert import_boundary._has(other, tip), "the rigging writes nothing: the test pins nothing"
    assert import_boundary._git(other, "rev-parse", "fetched") == tip


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "the Git page's Fetch lends a recorded checkout's object store to git on the host, which"
        " lists the refs of each repository an alternate planted there names and sends their"
        " tips to the remote"
    ),
)
@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_the_git_page_sends_no_tip_of_a_repository_a_recorded_receiver_s_alternate_names(
    tmp_path: pathlib.Path,
    elsewhere: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: str,
) -> None:
    """The Git page's Fetch into a recorded checkout sent the remote another repository's tips.

    Its scratch repository borrows the checkout's object store, where a command planted an
    alternate that names another repository. git on the host listed that repository's refs
    (`git for-each-ref`) and sent their tips to the remote as `have` lines. The remote is the
    URL the checkout's `.git/config` names, which the same command can write.
    """
    remote = _source(tmp_path / "remote")
    other, _theirs = _other(elsewhere)
    tip = import_boundary._git(other, "rev-parse", _BRANCH)
    into = import_boundary._repo(tmp_path / "into", "into.txt", "the checkout\n")
    import_boundary._git(into, "remote", "add", "origin", str(remote))
    alternates = into / ".git" / "objects" / "info" / "alternates"
    alternates.write_text(f"{other / '.git' / 'objects'}\n", encoding="utf-8")
    clone_boundary._recorded(into, isolation)
    trace = tmp_path / "packets.txt"
    monkeypatch.setenv("GIT_TRACE_PACKET", str(trace))

    git_fetch.fetch_remote(into, "origin")

    sent = trace.read_text(encoding="utf-8") if trace.exists() else ""
    if f"fetch> want {import_boundary._git(remote, 'rev-parse', 'main')}" not in sent:
        raise RuntimeError("git traced no want line: the test pins nothing")
    assert f"fetch> have {tip}" not in sent, "the remote learned another repository's tip"


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_fetch_git_can_serve_from_a_recorded_dot_git_beside_its_path_refuses(
    tmp_path: pathlib.Path, elsewhere: pathlib.Path, isolation: str
) -> None:
    """A recorded `<path>.git` sent from the host to a fetch that named `<path>`, which held none.

    `git upload-pack` serves `<path>.git` where `<path>` holds no repository, and the record
    lookup named `<path>` alone.
    """
    source = _source(tmp_path / "source.git")
    other, theirs = _other(elsewhere)
    import_boundary._rig("alternates", source, other)
    named = tmp_path / "source"

    # The rigging is live: with no record, the fetch that names the path sends the commit.
    host = _receiver(tmp_path / "host")
    worktree_ops.fetch_branch(host, named, _SPEC, sender=None)
    assert import_boundary._has(host, theirs[0]), (
        "git served no `.git` sibling: the test pins nothing"
    )

    clone_boundary._recorded(source, isolation)
    into = _receiver(tmp_path / "into")
    with pytest.raises(errors.GitError) as refused:
        worktree_ops.fetch_branch(into, named, _SPEC, sender=None)
    assert str(refused.value) == (
        f"fetch from {named} refused: git sends from {source} when {named} holds no repository,"
        f" and {source} has a .git access record; name {source} to send from its git jail"
    )
    assert not [sha for sha in theirs if import_boundary._has(into, sha)]
