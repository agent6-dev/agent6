# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for the Git page's fetch: the project's own config never reaches the network step."""

from __future__ import annotations

import os
import pathlib
import re
import shlex
import shutil
import subprocess

import pytest

from agent6 import errors, paths, terminal
from agent6.vcs.git import command as git_command
from agent6.vcs.git import fetch as git_fetch
from agent6.vcs.git import worktree_ops


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _commit(repo: pathlib.Path, name: str) -> str:
    (repo / name).write_text(f"{name}\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", name)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def pair(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """An upstream holding `main`, `dev` and pull request 7, and a clone of it."""
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-q", "-b", "main")
    _commit(upstream, "a.txt")
    _git(upstream, "checkout", "-q", "-b", "dev")
    _commit(upstream, "d.txt")
    _git(upstream, "checkout", "-q", "main")
    _git(upstream, "update-ref", "refs/pull/7/head", "dev")
    work = tmp_path / "work"
    subprocess.run(["git", "clone", "-q", str(upstream), str(work)], check=True)
    return upstream, work


def test_local_fetch_timeout_ends_its_host_sender(
    pair: tuple[pathlib.Path, pathlib.Path], tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sender holds the stderr pipe until it exits, even after git fetch exits."""
    upstream, work = pair
    sender = tmp_path / "slow-upload-pack"
    started, finished = tmp_path / "started", tmp_path / "finished"
    sender.write_text(
        f"#!/bin/sh\ntouch {shlex.quote(str(started))}\nsleep 6\n"
        f"touch {shlex.quote(str(finished))}\n",
        encoding="utf-8",
    )
    sender.chmod(0o700)
    invocation = git_command.invocation

    def slow_sender(
        cwd: pathlib.Path,
        args: tuple[str, ...],
        env_extra: dict[str, str] | None = None,
        repo: pathlib.Path | None = None,
    ) -> tuple[tuple[str, ...], dict[str, str]]:
        if "fetch" in args:
            at = args.index("--end-of-options")
            args = (*args[:at], f"--upload-pack={shlex.quote(str(sender))}", *args[at:])
        return invocation(cwd, args, env_extra, repo)

    monkeypatch.setattr(git_command, "invocation", slow_sender)
    monkeypatch.setattr(git_command, "GIT_TIMEOUT_S", 1.0)
    monkeypatch.setattr(git_command, "GIT_TERM_GRACE_S", 0.5)
    with pytest.raises(errors.GitError, match="got no answer within 1s"):
        worktree_ops.fetch_branch(work, upstream, "main:refs/remotes/check/main", sender=None)
    assert started.exists()
    assert not finished.exists()


def test_a_fetch_moves_only_the_remotes_tracking_refs(
    pair: tuple[pathlib.Path, pathlib.Path],
) -> None:
    """New branches and commits arrive under `refs/remotes/<name>/`; nothing else moves."""
    upstream, work = pair
    tip = _commit(upstream, "b.txt")
    _git(upstream, "branch", "topic")
    _git(upstream, "tag", "v2")
    local = _git(work, "rev-parse", "main")

    assert (
        git_fetch.fetch_remote(work, "origin", shown_url=str(upstream))
        == "fetched origin: main, topic"
    )

    assert _git(work, "rev-parse", "refs/remotes/origin/main") == tip
    assert _git(work, "rev-parse", "refs/remotes/origin/topic") == tip
    assert _git(work, "rev-parse", "main") == local
    assert _git(work, "tag", "--list") == ""
    assert not (work / ".git" / "FETCH_HEAD").exists()
    assert not list((paths.state_base() / "fetch").iterdir())
    assert _git(work, "fsck", "--no-dangling") == ""
    assert _git(work, "reflog", "show", "--format=%gs", "-1", "origin/main") == (
        "agent6: fetch origin"
    )
    assert git_fetch.fetch_remote(work, "origin", shown_url=str(upstream)) == "origin is up to date"


def test_a_fetch_brings_no_commit_the_checkout_has(
    pair: tuple[pathlib.Path, pathlib.Path], tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fetch that tells the remote no tip of the checkout brings its whole history each time.

    git reads the tips with a shell command that names a file in the state base, here under a
    folder whose name a shell splits.
    """
    upstream, work = pair
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "the state's home"))
    held = _git(work, "rev-parse", "main")
    tip = _commit(upstream, "b.txt")

    git_fetch.fetch_remote(work, "origin", shown_url=str(upstream))

    (index,) = (work / ".git" / "objects" / "pack").glob("*.idx")
    brought = _git(work, "verify-pack", "--verbose", str(index))
    assert tip in brought
    assert held not in brought, "the fetch brought a commit the checkout had"


@pytest.mark.parametrize("suffix", ["topic\u2028notes", os.fsdecode(b"topic-\xff")])
def test_a_fetch_preserves_a_ref_name_byte_for_byte(
    pair: tuple[pathlib.Path, pathlib.Path], suffix: str
) -> None:
    upstream, work = pair
    tip = _git(upstream, "rev-parse", "HEAD")
    _git(upstream, "branch", suffix)
    git_fetch.fetch_remote(work, "origin", shown_url=str(upstream))
    assert _git(work, "rev-parse", "--verify", f"refs/remotes/origin/{suffix}") == tip


def test_a_branch_cannot_use_the_pull_request_namespace(
    pair: tuple[pathlib.Path, pathlib.Path],
) -> None:
    upstream, work = pair
    git_fetch.fetch_remote(work, "origin", shown_url=str(upstream), pull=7)
    before = _git(work, "for-each-ref")
    _git(upstream, "branch", "pr/7", "main")
    _commit(upstream, "later")
    with pytest.raises(errors.GitError, match="reserved"):
        git_fetch.fetch_remote(work, "origin", shown_url=str(upstream))
    assert _git(work, "for-each-ref") == before


def test_a_branch_fetch_prunes_only_vanished_tracking_branches(
    pair: tuple[pathlib.Path, pathlib.Path],
) -> None:
    """A deleted remote branch disappears without deleting PRs, HEAD or local branches."""
    upstream, work = pair
    _git(upstream, "branch", "-D", "dev")
    _git(work, "branch", "dev", "origin/dev")
    git_fetch.fetch_remote(work, "origin", shown_url=str(upstream), pull=7)
    assert _git(work, "rev-parse", "origin/dev") == _git(work, "rev-parse", "dev")
    assert (
        git_fetch.fetch_remote(work, "origin", shown_url=str(upstream))
        == "fetched origin: pruned dev"
    )
    assert _git(work, "branch", "-r", "--list", "origin/dev") == ""
    assert _git(work, "rev-parse", "origin/pr/7") == _git(work, "rev-parse", "dev")
    assert _git(work, "symbolic-ref", "refs/remotes/origin/HEAD") == "refs/remotes/origin/main"


@pytest.mark.parametrize(("name", "pull"), [("origin", None), ("origin/mirror", 7)])
def test_fetch_refuses_overlapping_remote_names(
    pair: tuple[pathlib.Path, pathlib.Path], name: str, pull: int | None
) -> None:
    """A branch name under one remote can be a tracking ref for the other."""
    upstream, work = pair
    _git(work, "config", "remote.origin/mirror.url", str(upstream))
    _git(work, "config", "remote.origin/mirror.fetch", "+refs/heads/*:refs/remotes/origin/mirror/*")
    _git(work, "fetch", "origin/mirror")
    before = _git(work, "for-each-ref", "refs/remotes")
    with pytest.raises(errors.GitError, match="overlapping remote names"):
        git_fetch.fetch_remote(work, name, shown_url=str(upstream), pull=pull)
    assert _git(work, "for-each-ref", "refs/remotes") == before


def test_a_pull_request_is_fetched_under_the_remotes_pr_refs(
    pair: tuple[pathlib.Path, pathlib.Path],
) -> None:
    """`refs/pull/N/head` becomes `<remote>/pr/N`, which `/review` and the graph can name."""
    upstream, work = pair
    dev = _git(upstream, "rev-parse", "dev")
    before = _git(work, "for-each-ref", "refs/remotes/origin")

    assert (
        git_fetch.fetch_remote(work, "origin", shown_url=str(upstream), pull=7)
        == f"fetched origin/pr/7 at {dev[:12]}"
    )

    assert _git(work, "rev-parse", "origin/pr/7") == dev
    assert _git(work, "for-each-ref", "refs/remotes/origin").startswith(before)
    with pytest.raises(errors.GitError, match="couldn't find remote ref refs/pull/404/head"):
        git_fetch.fetch_remote(work, "origin", shown_url=str(upstream), pull=404)
    with pytest.raises(errors.GitError, match="no remote 'upstream'"):
        git_fetch.fetch_remote(work, "upstream", shown_url=str(upstream))


def test_nothing_the_repositorys_config_names_runs_or_redirects_a_fetch(
    pair: tuple[pathlib.Path, pathlib.Path], tmp_path: pathlib.Path
) -> None:
    """A jailed command can write `.git/config` below `full` isolation; the click obeys none of it.

    Git's own fetch over the same config is the control: it runs the upload-pack command.
    """
    upstream, work = pair
    marks = tmp_path / "marks"
    marks.mkdir()
    decoy = tmp_path / "decoy"
    subprocess.run(["git", "clone", "-q", str(upstream), str(decoy)], check=True)
    _commit(decoy, "decoy.txt")
    _git(work, "config", f"url.{decoy}.insteadOf", str(upstream))
    _git(work, "config", "remote.origin.uploadpack", f"touch {marks}/uploadpack; git-upload-pack")
    _git(work, "config", "core.sshCommand", f"touch {marks}/ssh; ssh")
    _git(work, "config", "credential.helper", f"!touch {marks}/credential")
    _git(work, "config", "core.fsmonitor", f"touch {marks}/fsmonitor")
    _git(work, "config", "fetch.bundleURI", f"file://{marks}/bundle")
    _git(work, "config", "remote.origin.fetch", "+refs/heads/*:refs/heads/*")
    # With an alternate object store, git asks the configured command for its refs.
    alternates = work / ".git" / "objects" / "info" / "alternates"
    alternates.write_text(f"{decoy / '.git' / 'objects'}\n", encoding="utf-8")
    _git(work, "config", "core.alternateRefsCommand", f"touch {marks}/alternate-refs;")
    hook = work / ".git" / "hooks" / "reference-transaction"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text(f"#!/bin/sh\ntouch {marks}/hook\n", encoding="utf-8")
    hook.chmod(0o755)
    tip = _commit(upstream, "b.txt")
    local = _git(work, "-c", "core.fsmonitor=false", "rev-parse", "main")

    assert git_fetch.fetch_remote(work, "origin", shown_url=str(upstream)) == "fetched origin: main"

    assert [p.name for p in marks.iterdir()] == []
    assert _git(work, "-c", "core.fsmonitor=false", "rev-parse", "origin/main") == tip
    assert _git(work, "-c", "core.fsmonitor=false", "rev-parse", "main") == local
    subprocess.run(["git", "-C", str(work), "fetch", "origin"], check=False, capture_output=True)
    assert "uploadpack" in {p.name for p in marks.iterdir()}


@pytest.mark.parametrize(("pull", "button"), [(None, "Fetch"), (7, "Fetch PR")])
def test_a_fetch_contacts_no_url_but_the_one_the_page_showed(
    pair: tuple[pathlib.Path, pathlib.Path],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    pull: int | None,
    button: str,
) -> None:
    """A command changed the remote's URL after the page showed it, and the press contacted it.

    `GIT_TRACE` names the sending side that git starts; the fetch of the new URL shows it does.
    """
    upstream, work = pair
    second = tmp_path / "second"
    subprocess.run(["git", "clone", "-q", "--mirror", str(upstream), str(second)], check=True)
    _git(work, "config", "remote.origin.url", str(second))
    trace = tmp_path / "trace"
    monkeypatch.setenv("GIT_TRACE", str(trace))
    refusals = {
        str(upstream): f"the remote's URL changed since this page loaded: it was {upstream}, it is"
        f" {second}. Check it, then press {button} again.",
        "": f"the remote's URL was not in this request: it is {second}. Reload the page, check the"
        f" URL, then press {button} again.",
    }

    for shown, said in refusals.items():
        with pytest.raises(errors.RemoteNotShownError) as refused:
            git_fetch.fetch_remote(work, "origin", shown_url=shown, pull=pull)
        assert str(refused.value) == said
    assert "upload-pack" not in trace.read_text(encoding="utf-8")

    git_fetch.fetch_remote(work, "origin", shown_url=str(second), pull=pull)
    assert f"git upload-pack {second}" in trace.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("url", "named"),
    [
        ("ext::sh -c 'touch {mark}'", "the ext transport"),
        ("http://127.0.0.1:1/x.git", "the http transport"),
        ("git://127.0.0.1:1/x.git", "the git transport"),
        ("-oProxyCommand=touch {mark}", "an option-shaped URL"),
    ],
)
def test_a_transport_other_than_https_ssh_or_a_local_path_is_refused(
    pair: tuple[pathlib.Path, pathlib.Path], tmp_path: pathlib.Path, url: str, named: str
) -> None:
    """The refusal names the transport before git is asked to use it."""
    _, work = pair
    mark = tmp_path / "mark"
    _git(work, "remote", "remove", "origin")
    with (work / ".git" / "config").open("a", encoding="utf-8") as config:
        config.write(f'[remote "origin"]\n\turl = "{url.format(mark=mark)}"\n')

    with pytest.raises(errors.GitError, match=re.escape(f"remote origin uses {named}")):
        git_fetch.fetch_remote(work, "origin", shown_url=url.format(mark=mark))

    assert not mark.exists()


def test_gits_own_protocol_list_refuses_a_transport_the_url_check_missed(
    pair: tuple[pathlib.Path, pathlib.Path], tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rewrite in the operator's own config can change the transport after the URL check."""
    upstream, work = pair
    mark = tmp_path / "mark"

    def rewritten(_path: pathlib.Path, _remote: git_fetch.Remote) -> str:
        return f"ext::sh -c 'touch {mark}'"

    monkeypatch.setattr(git_fetch, "_fetch_url", rewritten)

    with pytest.raises(errors.GitError, match="transport 'ext' not allowed"):
        git_fetch.fetch_remote(work, "origin", shown_url=str(upstream))

    assert not mark.exists()


def test_a_failed_fetch_and_the_remote_list_name_no_http_credentials(
    pair: tuple[pathlib.Path, pathlib.Path],
) -> None:
    """A token in a remote's URL stays out of the page and out of the failure's reason."""
    upstream, work = pair
    shown = "https://127.0.0.1:1/x.git"
    _git(work, "config", "remote.origin.url", "https://bot:s3cret-token@127.0.0.1:1/x.git")

    assert [(r.name, r.shown_url) for r in git_fetch.list_remotes(work)] == [("origin", shown)]
    with pytest.raises(errors.GitError, match="fetch from origin failed: ") as caught:
        git_fetch.fetch_remote(work, "origin", shown_url=shown)
    assert "s3cret-token" not in str(caught.value)
    with pytest.raises(errors.RemoteNotShownError, match=f"it is {shown}") as refused:
        git_fetch.fetch_remote(work, "origin", shown_url=str(upstream))
    assert "s3cret-token" not in str(refused.value)
    assert not list((paths.state_base() / "fetch").iterdir())


def test_a_fetch_works_from_a_linked_worktree_and_in_a_shallow_clone(
    pair: tuple[pathlib.Path, pathlib.Path], tmp_path: pathlib.Path
) -> None:
    """The scratch repository borrows the shared object store and the clone's shallow boundary."""
    upstream, work = pair
    linked = tmp_path / "linked"
    _git(work, "worktree", "add", "-q", str(linked), "-b", "side")
    shallow = tmp_path / "shallow"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1", f"file://{upstream}", str(shallow)], check=True
    )
    tip = _commit(upstream, "b.txt")

    assert (
        git_fetch.fetch_remote(linked, "origin", shown_url=str(upstream)) == "fetched origin: main"
    )
    assert _git(work, "rev-parse", "origin/main") == tip
    assert (
        git_fetch.fetch_remote(shallow, "origin", shown_url=f"file://{upstream}")
        == "fetched origin: dev, main"
    )
    assert _git(shallow, "rev-parse", "origin/main") == tip
    assert _git(shallow, "fsck", "--no-dangling") == ""


def test_a_linked_shallow_file_is_refused(tmp_path: pathlib.Path) -> None:
    """A `.git/shallow` linked to a file of id-like lines was copied for the sender to read.

    A command that can write `.git` makes the link; a 40-character hex secret on a line of
    its own passes for an object id.
    """
    secret = tmp_path / "token"
    secret.write_text("a" * 40 + "\n", encoding="utf-8")
    link = tmp_path / "shallow"
    link.symlink_to(secret)
    copy = tmp_path / "copy"

    with pytest.raises(errors.GitError, match="is a link"):
        git_fetch._copy_shallow(tmp_path, link, copy, "sha1")

    assert not copy.exists()


def test_a_shallow_file_that_is_no_list_of_object_ids_is_refused_unquoted(
    pair: tuple[pathlib.Path, pathlib.Path], tmp_path: pathlib.Path
) -> None:
    """A `.git/shallow` that held anything but object ids put its first line in the failure.

    A command that can write `.git` writes the file. The scratch repository got a copy,
    and git dies on a line that is no object id, quoting it.
    """
    _, work = pair
    del tmp_path
    (work / ".git" / "shallow").write_text(
        "MARKER the first line of the file\nits second\n", encoding="utf-8"
    )

    with pytest.raises(errors.GitError, match="shallow") as caught:
        git_fetch.scratch_fetch(
            work,
            _git(work, "remote", "get-url", "origin"),
            ["+refs/heads/*:refs/remotes/origin/*"],
            protocols="file",
            source="origin",
            sender=None,
        )

    assert "MARKER" not in str(caught.value)
    assert "is not a list of object ids" in str(caught.value)
    assert not list((paths.state_base() / "fetch").iterdir())


def test_a_fetch_that_cannot_start_git_keeps_that_reason(
    pair: tuple[pathlib.Path, pathlib.Path], tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the runner's timeout reads as "no answer": git gone from PATH says so instead.

    The `git` on PATH turns itself off while it makes the scratch repository, so the fetch is
    the first command that finds no git.
    """
    _, work = pair
    url = _git(work, "remote", "get-url", "origin")
    real = shutil.which("git")
    assert real is not None
    bindir = tmp_path / "bin"
    bindir.mkdir()
    shim = bindir / "git"
    shim.write_text(
        f'#!/bin/sh\nfor arg; do [ "$arg" = init ] && /bin/chmod -x "$0"; done\nexec {real} "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir))

    with pytest.raises(errors.GitError) as caught:
        git_fetch.scratch_fetch(
            work,
            url,
            ["+refs/heads/*:refs/remotes/origin/*"],
            protocols="file",
            source="origin",
            sender=None,
        )

    assert str(caught.value) == "git executable not found on PATH"


@pytest.mark.parametrize("name", ["..", ".git"])
def test_a_fetch_refuses_a_tree_git_would_not_check_out(
    pair: tuple[pathlib.Path, pathlib.Path], name: str
) -> None:
    """The fetched pack was copied in unchecked, a tree entry named `..` or `.git` with it."""
    upstream, work = pair

    def made(*args: str, stdin: str) -> str:
        return subprocess.run(
            ["git", "-C", str(upstream), *args],
            check=True,
            capture_output=True,
            text=True,
            input=stdin,
        ).stdout.strip()

    blob = made("hash-object", "-w", "--stdin", stdin="planted\n")
    inner = made("mktree", stdin=f"100644 blob {blob}\tplanted\n")
    tree = made("mktree", stdin=f"040000 tree {inner}\t{name}\n")
    commit = made("commit-tree", tree, "-p", "main", stdin="bad\n")
    _git(upstream, "update-ref", "refs/heads/bad", commit)
    packs = sorted((work / ".git" / "objects" / "pack").iterdir())

    with pytest.raises(errors.GitError, match="fetch from origin failed"):
        git_fetch.fetch_remote(work, "origin", shown_url=str(upstream))

    assert sorted((work / ".git" / "objects" / "pack").iterdir()) == packs
    names = _git(work, "for-each-ref", "--format=%(refname)", "refs/remotes/origin")
    assert "refs/remotes/origin/bad" not in names.split()


def test_a_fetch_keeps_a_file_at_its_packs_temporary_name(
    pair: tuple[pathlib.Path, pathlib.Path], tmp_path: pathlib.Path
) -> None:
    """A fetch wrote over the file at `tmp_agent6_<pack>.<suffix>`, then moved it to the pack's."""
    upstream, work = pair
    twin = tmp_path / "twin"
    subprocess.run(["git", "clone", "-q", str(upstream), str(twin)], check=True)
    _commit(upstream, "new.txt")
    git_fetch.fetch_remote(twin, "origin", shown_url=str(upstream))
    names = {p.name for p in (twin / ".git" / "objects" / "pack").iterdir()}
    folder = work / ".git" / "objects" / "pack"
    beside = {f"tmp_agent6_{name}" for name in names}
    for name in beside:
        (folder / name).write_bytes(b"not the fetch's")

    git_fetch.fetch_remote(work, "origin", shown_url=str(upstream))

    assert {p.name for p in folder.iterdir()} == names | beside
    assert {(folder / name).read_bytes() for name in beside} == {b"not the fetch's"}


def _handed(tmp_path: pathlib.Path, urls: list[str]) -> dict[str, str | None]:
    """Return the path git hands a recording `--upload-pack` per URL; None where it runs none."""
    seen = tmp_path / "seen"
    recorder = tmp_path / "upload-pack"
    recorder.write_text(
        f'#!/bin/sh\nprintf "%s" "$1" > {shlex.quote(str(seen))}\nexit 1\n', encoding="utf-8"
    )
    recorder.chmod(0o755)
    scratch = tmp_path / "scratch.git"
    subprocess.run(["git", "init", "-q", "--bare", str(scratch)], check=True)
    handed: dict[str, str | None] = {}
    for url in urls:
        seen.unlink(missing_ok=True)
        subprocess.run(
            ["git", "-C", str(scratch), "fetch", f"--upload-pack={recorder}", url],
            capture_output=True,
            check=False,
        )
        handed[url] = os.fsdecode(seen.read_bytes()) if seen.exists() else None
    return handed


def test_a_file_url_names_the_path_git_hands_its_sending_side(tmp_path: pathlib.Path) -> None:
    """A record lookup on a path git does not open misses the recorded repository git serves.

    git 2.53 decodes each `%` escape but `%00` before it takes the host off, and a host in
    brackets hides the slashes in it. A recording `--upload-pack` shows the path git hands on.
    """
    urls = [
        "file:///srv/the%20source",
        "file:///srv/a+b%2Fc%2fd",
        "file:///srv/%00%zz%%41%2",
        "file:///srv/%C3%A9%ff",
        "file://host/srv/x",
        "file://%2Fsrv/x",
        "file://[x/y]/srv/x",
        "file:///srv/a@[b/c]/d",
        "file:////srv/x/",
        "file://host",
    ]
    for url, handed in _handed(tmp_path, urls).items():
        assert git_fetch._served_path(url) == handed, url


def test_a_path_git_hands_on_relative_names_no_served_path(tmp_path: pathlib.Path) -> None:
    """For `/srv/a@[b]/srv/x` git hands on `]/srv/x`, and the record lookup read the whole path.

    git cuts an absolute path at the `]` closing its first `@[` and resolves the rest from the
    scratch repository's folder, as it does a relative URL.
    """
    urls = ["/srv/a@[b]/srv/x", "/srv/@[]/q", "/srv/a]b@[c]/d", "/srv/x@[y", "/srv/[x]/y"]
    for url, handed in _handed(tmp_path, urls).items():
        assert handed is not None, url
        assert git_fetch._served_path(url) == (handed if handed.startswith("/") else None), url


def test_a_local_remote_whose_path_is_not_utf8_is_refused(
    pair: tuple[pathlib.Path, pathlib.Path], tmp_path: pathlib.Path
) -> None:
    """The record lookup raised `UnicodeEncodeError`, which the Git page does not catch."""
    _, work = pair
    elsewhere = tmp_path / os.fsdecode(b"up-\xff")
    _git(work, "config", "remote.origin.url", str(elsewhere))

    with pytest.raises(errors.GitError) as refused:
        git_fetch.fetch_remote(work, "origin", shown_url=str(elsewhere))

    shown = terminal.printable_name(str(elsewhere))
    assert str(refused.value) == (
        f"fetch from origin refused: {shown} is not UTF-8, so agent6 cannot look up its .git"
        " access record"
    )


def test_the_scratch_repository_is_out_of_a_jailed_commands_reach(
    pair: tuple[pathlib.Path, pathlib.Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scratch repository sat under `.git`, where a jailed command could write its config."""
    upstream, work = pair
    _commit(upstream, "b.txt")
    scratches: set[pathlib.Path] = set()
    real = git_command.subprocess.Popen

    def spy(*args: object, **kwargs: object) -> object:
        env = kwargs.get("env")
        if isinstance(env, dict) and "GIT_DIR" in env:
            scratches.add(pathlib.Path(env["GIT_DIR"]))
        return real(*args, **kwargs)  # pyrefly: ignore[no-matching-overload]

    monkeypatch.setattr(git_command.subprocess, "Popen", spy)
    git_fetch.fetch_remote(work, "origin", shown_url=str(upstream))
    worktree_ops.fetch_branch(work, upstream, "refs/heads/main:refs/agent6/s/head", sender=None)

    for scratch in scratches:
        assert not scratch.is_relative_to(work)
        assert scratch.parent == paths.state_base() / "fetch"
    assert len(scratches) == 2
