# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Fetch a remote's branches, one pull request, or a local repository's refs.

A fetch runs on the host over a `.git/config` a jailed command can write below `full`
`sandbox.isolation`. Its transport step therefore runs in a scratch repository made for it
in agent6's state base, which no jail reaches. There git reads the operator's global and
system config alone: no key of the project's `.git/config` names a transport command, a
proxy, a credential helper or a URL rewrite. The project lends its objects (an alternate, so
only new history travels). The new pack is then copied in, and the caller writes the refs.
The sending side of a fetch from a workspace's clone runs under that workspace's jail
(`upload_pack`): a jailed command can write the clone's `.git` too.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import re
import shutil
import tempfile

from agent6 import errors, kinds, paths, terminal
from agent6.vcs import backend
from agent6.vcs.git import command as git_command
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import upload_pack

# The transports a fetch may use; `ext::`, `fd::`, `git://`, plain http and every remote
# helper are refused by git itself under this list, whatever a URL rewrite yields.
ALLOWED_PROTOCOLS = "file:https:ssh"

_REMOTE_URL_KEY = re.compile(r"^remote\.(?P<name>.+)\.url$")
_HTTP_USERINFO = re.compile(r"(?i)(https?://)[^/@\s]+@")
# `[user@]host:path`, git's scp-like spelling of an ssh URL.
_SCP_LIKE = re.compile(r"^[A-Za-z0-9._~-]+(@[A-Za-z0-9._-]+)?:")


@dataclasses.dataclass(frozen=True, slots=True)
class Remote:
    """One remote of the repository.

    Attributes:
        name: The remote's name.
        url: Its fetch URL as configured.
    """

    name: str
    url: str

    @property
    def shown_url(self) -> str:
        """The URL for display, an http(s) URL's user and password left out."""
        return redact(self.url)


def redact(text: str) -> str:
    """Return the text with the user and password of every http(s) URL left out."""
    return _HTTP_USERINFO.sub(r"\1", text)


@backend.routed
def list_remotes(path: pathlib.Path) -> tuple[Remote, ...]:
    """Return the repository's remotes, each with the first URL its config names.

    Args:
        path: The repository.

    Returns:
        The remotes in config order; empty when there are none.
    """
    fields = git_command.nul_fields(
        path,
        "config",
        "--local",
        "--includes",
        "-z",
        "--get-regexp",
        r"^remote\..*\.url$",
        check=False,
    )
    remotes: dict[str, Remote] = {}
    for field in fields:
        key, _, url = field.partition("\n")
        match = _REMOTE_URL_KEY.match(key)
        if match is not None and url and match["name"] not in remotes:
            remotes[match["name"]] = Remote(match["name"], url)
    return tuple(remotes.values())


def _fetch_url(path: pathlib.Path, remote: Remote) -> str:
    """Return the URL to hand git, a relative path made absolute against the checkout.

    Args:
        path: The repository.
        remote: The remote.

    Returns:
        The URL.

    Raises:
        GitError: The URL names a transport other than https, ssh or a local path.
    """
    url = remote.url
    scheme, sep, _rest = url.partition("://")
    helper = url.split("/", 1)[0].partition("::")
    if url.startswith("-"):
        named = "an option-shaped URL"
    elif helper[1]:
        named = f"the {helper[0]} transport"
    elif sep and scheme.lower() not in ("https", "ssh", "file"):
        named = f"the {scheme} transport"
    elif sep or _SCP_LIKE.match(url):
        return url
    else:
        return str((path / url).resolve())
    raise errors.GitError(
        f"remote {remote.name} uses {named}; the page fetches over https, ssh or a local"
        " path (run `git fetch` in a terminal for another)"
    )


def fetch_remote(path: pathlib.Path, name: str, *, pull: int | None = None) -> str:
    """Fetch a remote's branches, or one pull request, into its remote-tracking refs.

    Nothing is merged and no checkout, branch or tag moves: the refs written are
    `refs/remotes/<name>/*`, or `refs/remotes/<name>/pr/<pull>` for a pull request
    (the remote's `refs/pull/<pull>/head`, as GitHub, Gitea and Forgejo name it).

    Args:
        path: The repository.
        name: The remote's name.
        pull: The pull request's number; None fetches the remote's branches.

    Returns:
        The one-line outcome.

    Raises:
        GitError: No such remote, a refused transport, a failed or unanswered fetch, or a
            state base or `.git` this process cannot write. The reason carries no http(s)
            credentials.
    """
    remote = next((r for r in list_remotes(path) if r.name == name), None)
    tracking = f"refs/remotes/{name}/"
    if remote is None or not valid_ref_name(f"{tracking}x"):
        raise errors.GitError(f"no remote {name!r}")
    # A nested remote name shares tracking refs with branch names under its parent.
    for other in remote_names(path):
        if name.startswith(other + "/") or other.startswith(name + "/"):
            raise errors.GitError(
                f"overlapping remote names {name!r} and {other!r}; rename one before fetching here"
            )
    url = _fetch_url(path, remote)
    refspec = (
        f"+refs/heads/*:{tracking}*"
        if pull is None
        else f"+refs/pull/{pull}/head:{tracking}pr/{pull}"
    )
    before = refs(path, tracking)
    # The remote's side is the remote's own, on its host or at the local path the page shows.
    after = scratch_fetch(
        path, url, [refspec], protocols=ALLOWED_PROTOCOLS, source=name, sender=None
    )
    if any(not ref.startswith(tracking) for ref in before.keys() | after.keys()):
        raise errors.GitError(f"ref outside {tracking}; no refs changed")
    if pull is not None and set(after) != {f"{tracking}pr/{pull}"}:
        raise errors.GitError(f"unexpected refs for pull request {pull}; no refs changed")
    if pull is None and any(
        ref in (tracking + "HEAD", tracking + "pr") or ref.startswith(tracking + "pr/")
        for ref in after
    ):
        raise errors.GitError(
            f"remote {name} has a branch at a reserved tracking ref; no refs changed"
        )
    moved = {ref: sha for ref, sha in after.items() if before.get(ref) != sha}
    # HEAD is the remote's default branch link. PR refs come from separate fetches.
    stale = sorted(
        ref
        for ref in before.keys() - after.keys()
        if pull is None and ref != tracking + "HEAD" and not ref.startswith(tracking + "pr/")
    )
    if moved or stale:
        move_tracking_refs(path, name, before, moved, stale)
    if pull is not None:
        return f"fetched {name}/pr/{pull} at {after[f'{tracking}pr/{pull}'][:12]}"
    if not moved and not stale:
        return f"{name} is up to date"
    names = [terminal.printable_name(ref.removeprefix(tracking)) for ref in moved]
    names.extend(f"pruned {terminal.printable_name(ref.removeprefix(tracking))}" for ref in stale)
    more = f" and {len(names) - 3} more" if len(names) > 3 else ""
    return f"fetched {name}: {', '.join(names[:3])}{more}"


@backend.routed
def valid_ref_name(ref: str) -> bool:
    """Return whether git accepts a full ref name; no repository is read.

    Args:
        ref: The name, such as `refs/remotes/origin/x`.

    Returns:
        True when `git check-ref-format` accepts it.
    """
    return git_command.run(pathlib.Path("/"), "check-ref-format", ref, check=False).ok


@backend.routed
def remote_names(path: pathlib.Path) -> list[str]:
    """Return the names of the repository's remotes, as `git remote` lists them.

    Args:
        path: The repository.

    Returns:
        The names.

    Raises:
        GitError: git could not list the remotes.
    """
    return _lines(path, "remote")


@backend.routed
def move_tracking_refs(
    path: pathlib.Path,
    name: str,
    before: dict[str, str],
    moved: dict[str, str],
    stale: list[str],
) -> None:
    """Write a fetch's remote-tracking refs in one transaction, each checked against its old tip.

    Args:
        path: The repository.
        name: The remote, for the reflog message.
        before: The tracking refs and their tips before the fetch.
        moved: The refs to set, each to its new tip.
        stale: The refs to delete.

    Raises:
        GitError: A ref moved since `before` was read; no ref changed.
    """
    git_command.run(
        path,
        "update-ref",
        "--no-deref",
        "-m",
        f"agent6: fetch {name}",
        "--stdin",
        "-z",
        env_extra=git_policy.ref_env(),
        stdin_text="".join(
            f"update {ref}\0{sha}\0{before.get(ref, '0' * len(sha))}\0"
            for ref, sha in moved.items()
        )
        + "".join(f"delete {ref}\0{before[ref]}\0" for ref in stale),
    )


@backend.routed
def scratch_fetch(
    path: pathlib.Path,
    url: str,
    refspecs: list[str],
    *,
    protocols: str,
    source: str,
    sender: kinds.JailPolicy | None,
) -> dict[str, str]:
    """Fetch from a URL in a scratch repository and copy the new objects into the repository.

    No ref of the repository moves: the caller applies the refs returned.

    Args:
        path: The repository.
        url: The URL or absolute path fetched from.
        refspecs: What to fetch; a destination names a ref returned.
        protocols: The transports git may use, as `GIT_ALLOW_PROTOCOL` lists them.
        source: What a failure calls the other side.
        sender: The policy the commands of the workspace at `url` run under: its
            `git upload-pack` runs under it. None leaves the sending side to git.

    Returns:
        The full name and sha of each ref the fetch wrote in the scratch repository.

    Raises:
        GitError: A failed fetch, one that ran past its limit (`GIT_TRANSFER_TIMEOUT_S`
            with a sender, else `GIT_TIMEOUT_S`), or a state base or `.git` this process
            cannot write. The reason carries no http(s) credentials.
    """
    objects, common, hashes = git_command.run(
        path,
        "rev-parse",
        "--path-format=absolute",
        "--git-path",
        "objects",
        "--git-common-dir",
        "--show-object-format",
    ).stdout.splitlines()
    try:
        base = paths.state_base() / "fetch"
        paths.mkdir_for_real_user(base)
        scratch = pathlib.Path(tempfile.mkdtemp(prefix="agent6-fetch-", dir=base))
    except OSError as exc:
        raise errors.GitError(f"cannot make a scratch repository to fetch in: {exc}") from exc
    try:
        env = {"GIT_DIR": str(scratch), "GIT_ALLOW_PROTOCOL": protocols}
        git_command.run(
            scratch,
            "init",
            "--quiet",
            "--bare",
            "--template=",
            f"--object-format={hashes}",
            str(scratch),
        )
        (scratch / "objects" / "info" / "alternates").write_text(f"{objects}\n", encoding="utf-8")
        # A shallow clone's boundary: without it git walks into history the clone lacks.
        _copy_shallow(path, pathlib.Path(common, "shallow"), scratch / "shallow", hashes)
        serving = (
            ()
            if sender is None
            else (
                "--upload-pack="
                + upload_pack.command(sender, pathlib.Path(url), scratch / "sender.json"),
            )
        )
        limit = git_command.GIT_TIMEOUT_S if sender is None else git_command.GIT_TRANSFER_TIMEOUT_S
        try:
            # unpackLimit 1 keeps every fetch as one pack, the unit copied in below; git checks
            # the pack's objects first, and refuses a tree holding a `..` or `.git` entry.
            fetched = git_command.run(
                scratch,
                "-c",
                "fetch.unpackLimit=1",
                "-c",
                "fetch.fsckObjects=true",
                "fetch",
                "--quiet",
                "--no-tags",
                "--no-recurse-submodules",
                "--no-write-fetch-head",
                "--no-auto-maintenance",
                *serving,
                "--end-of-options",
                url,
                *refspecs,
                own_group=sender is None and protocols == "file",
                check=False,
                env_extra=env,
                timeout=limit,
            )
        except errors.GitTimeoutError as exc:
            said = (
                f"got no answer within {limit:.0f}s"
                if sender is None
                else f"took longer than the transfer limit of {limit:.0f}s and was stopped"
            )
            raise errors.GitError(f"fetch from {source} {said}") from exc
        if not fetched.ok:
            said = redact(fetched.stderr.strip()) or f"git fetch exited {fetched.returncode}"
            raise errors.GitError(f"fetch from {source} failed: {_with_terminal_note(said)}")
        written = _ref_tips(scratch, env=env)
        try:
            _adopt_packs(path, scratch / "objects" / "pack", pathlib.Path(objects, "pack"))
        except OSError as exc:
            raise errors.GitError(f"cannot write under the repository's .git: {exc}") from exc
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return written


@backend.routed
def clone_shallow(url: str, dest: pathlib.Path) -> str:
    """Clone a URL's default branch at depth one into a new directory; nothing in it runs.

    git runs in the directory's parent, which the caller made, so no checkout's config applies.

    Args:
        url: The repository URL as the operator gave it.
        dest: The clone's directory; it must not exist.

    Returns:
        The clone's HEAD sha.

    Raises:
        GitError: The clone failed, with git's own message redacted, or got no answer.
    """
    args = ("clone", "--depth", "1", "--quiet", "--", url, str(dest))
    try:
        cloned = git_command.run(dest.parent, *args, check=False)
    except errors.GitTimeoutError:  # its reason quotes the argv, the URL's credential with it
        raise errors.GitError(
            f"the clone got no answer within {git_command.GIT_TIMEOUT_S:.0f}s"
        ) from None
    if not cloned.ok:
        note = git_policy.unsupported_note()
        said = _with_terminal_note(
            redact(cloned.stderr.strip()) or f"git clone exited {cloned.returncode}"
        )
        raise errors.GitError(f"{note}\n{said}" if note else said)
    return git_command.run(dest, "rev-parse", "HEAD").stdout.strip()


# What ssh and git print, with `LC_ALL=C`, when they would ask on a terminal and have none.
_WANTED_A_TERMINAL = (
    "Permission denied (",
    "Host key verification failed.",
    "terminal prompts disabled",
)


def _with_terminal_note(said: str) -> str:
    """Return git's words, with a line naming the missing terminal when they say it was wanted.

    Args:
        said: git's error output.

    Returns:
        The words, and the line when one of `_WANTED_A_TERMINAL` is in them.
    """
    if not any(text in said for text in _WANTED_A_TERMINAL):
        return said
    return (
        f"{said}\nagent6's git has no terminal to ask on. Load the key into an ssh agent"
        " (`ssh-add`), or connect to the host once yourself to accept its key."
    )


# Prints `link`, nothing for no file, or `file` and then at most `$2` bytes of it.
_READ_SHALLOW = (
    'if [ -L "$1" ]; then echo link;'
    ' elif [ -f "$1" ]; then echo file; exec head -c "$2" -- "$1"; fi'
)
_SHALLOW_LIMIT = 1 << 24


def _copy_shallow(
    repo: pathlib.Path, source: pathlib.Path, target: pathlib.Path, hashes: str
) -> None:
    """Copy a shallow file's object ids, and refuse a link or a file that holds anything else.

    A jailed command that can write `.git` can link the file, or `.git` itself, to any other:
    it is read where the repository's git runs. Git writes the file itself, never a link, and
    quotes a line it cannot read as an object id.

    Args:
        repo: The repository.
        source: The repository's shallow file.
        target: The scratch repository's.
        hashes: The repository's object format, which sets an id's length.

    Raises:
        GitError: The file is a link, or a line is no object id; the reason quotes no line.
        OSError: The file cannot be read for another reason.
    """
    width = 40 if hashes == "sha1" else 64
    read = git_command.file_command(repo, _READ_SHALLOW, str(source), str(_SHALLOW_LIMIT + 1))
    kind, _, text = read.partition("\n")
    if kind == "link":
        raise errors.GitError(f"{source} is a link; nothing was fetched")
    if kind != "file":
        return
    ids = text.splitlines()
    if len(text) > _SHALLOW_LIMIT or not all(re.fullmatch(f"[0-9a-f]{{{width}}}", i) for i in ids):
        raise errors.GitError(f"{source} is not a list of object ids; nothing was fetched")
    target.write_text("".join(f"{i}\n" for i in ids), encoding="ascii")


@backend.routed
def refs(path: pathlib.Path, *patterns: str) -> dict[str, str]:
    """Return each ref with its tip.

    Args:
        path: The repository.
        *patterns: Ref names or namespaces, as `git for-each-ref` matches them; none lists all.

    Returns:
        The refs' full names and shas.
    """
    return _ref_tips(path, *patterns)


def _ref_tips(
    path: pathlib.Path, *patterns: str, env: dict[str, str] | None = None
) -> dict[str, str]:
    """Return each ref of a repository with its tip.

    Args:
        path: The repository git runs in.
        *patterns: Ref names or namespaces, as `git for-each-ref` matches them; none lists all.
        env: Environment entries naming another git directory.

    Returns:
        The refs' full names and shas.
    """
    rows = _lines(path, "for-each-ref", "--format=%(refname) %(objectname)", *patterns, env=env)
    return dict(line.split(" ", 1) for line in rows)


def _lines(path: pathlib.Path, *args: str, env: dict[str, str] | None = None) -> list[str]:
    """Return Git's LF-delimited names with their original bytes.

    Args:
        path: The repository.
        *args: A Git listing with no LF in its fields.
        env: Environment entries for a scratch repository.

    Returns:
        Each record decoded for use in a filesystem operation.

    Raises:
        GitError: The listing failed.
    """
    argv, code, out, err = git_command.spawn(path, args, env, None)
    if code:
        error = git_command.failure(
            args, code, os.fsdecode(out), os.fsdecode(err), argv=argv, cwd=path
        )
        raise error
    return os.fsdecode(out).removesuffix("\n").split("\n") if out else []


# Copies each pack of `$1` that `$2` lacks into it under a temp name, then renames it.
_ADOPT_PACKS = (
    'mkdir -p -- "$2" || exit; for pack in "$1"/pack-*.pack; do [ -f "$pack" ] || continue;'
    " name=${pack##*/}; name=${name%.pack}; for suffix in pack rev idx; do"
    " part=$1/$name.$suffix; staged=$2/tmp_agent6_$name.$suffix; final=$2/$name.$suffix;"
    ' if [ -f "$part" ] && [ ! -e "$final" ]; then'
    ' cp -- "$part" "$staged" && mv -f -- "$staged" "$final" || exit; fi; done; done'
)


def _adopt_packs(repo: pathlib.Path, source: pathlib.Path, target: pathlib.Path) -> None:
    """Copy every pack of a directory into another, each index last, where the repo's git runs.

    A pack is named for its content, so an existing name is the same pack. Git reads a
    pack once its index exists, so the index lands after the pack it describes. The packs
    first move to a folder that git can read and no jail can write.

    Args:
        repo: The repository.
        source: The scratch repository's pack directory.
        target: The repository's pack directory.

    Raises:
        OSError: A pack cannot be moved or copied.
        GitError: The jail cannot open.
    """
    if not source.is_dir():
        return
    with git_command.read_only_root(repo, prefix="agent6-packs-") as stage:
        shutil.move(source, stage / "pack")
        git_command.file_command(repo, _ADOPT_PACKS, str(stage / "pack"), str(target))
