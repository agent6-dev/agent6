# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Fetch a remote's branches, one pull request, or a local repository's refs.

A fetch runs on the host over a `.git/config` a jailed command can write below `full`
`sandbox.isolation`. Its transport step therefore runs in a scratch repository made for it
in agent6's state base, which no jail reaches. There git reads the operator's global and
system config alone: no key of the project's `.git/config` names a transport command, a
proxy, a credential helper or a URL rewrite. That config does name the remote's URL, so
`fetch_remote` contacts only the one the page showed. The project lends its objects (an
alternate) and the tips of its own refs, so only new history travels. Left to itself, git
sends the remote the tips of every repository an alternate names, and a command can plant an
alternate. The new pack is then copied in, and the caller writes the refs.
A local repository whose `.git` a jailed command can write sends from a jail (`upload_pack`):
an import's clone from its commands' jail, any other recorded repository from its git jail.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import pathlib
import re
import shlex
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


def fetch_remote(path: pathlib.Path, name: str, *, shown_url: str, pull: int | None = None) -> str:
    """Fetch a remote's branches, or one pull request, into its remote-tracking refs.

    Nothing is merged and no checkout, branch or tag moves: the refs written are
    `refs/remotes/<name>/*`, or `refs/remotes/<name>/pr/<pull>` for a pull request
    (the remote's `refs/pull/<pull>/head`, as GitHub, Gitea and Forgejo name it).

    Args:
        path: The repository.
        name: The remote's name.
        shown_url: The `Remote.shown_url` the page showed; "" when its request has none.
        pull: The pull request's number; None fetches the remote's branches.

    Returns:
        The one-line outcome.

    Raises:
        GitError: No such remote, a refused transport, a refused, failed or unanswered fetch,
            a git jail that cannot open, or a state base or `.git` this process cannot write.
            The reason carries no http(s) credentials.
        RemoteNotShownError: The remote's URL is not the one shown; nothing was contacted.
    """
    remote = next((r for r in list_remotes(path) if r.name == name), None)
    tracking = f"refs/remotes/{name}/"
    if remote is None or not valid_ref_name(f"{tracking}x"):
        raise errors.GitError(f"no remote {name!r}")
    now = remote.shown_url
    if shown_url != now:
        said = (
            f"changed since this page loaded: it was {shown_url}, it is {now}. Check it"
            if shown_url
            else f"was not in this request: it is {now}. Reload the page, check the URL"
        )
        button = "Fetch" if pull is None else "Fetch PR"
        raise errors.RemoteNotShownError(f"the remote's URL {said}, then press {button} again.")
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
    # No sender: a recorded repository at a local URL sends from its git jail (`scratch_fetch`).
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
            `git upload-pack` runs under it. None names no sender: where `git_policy.jail_at`
            finds a git jail for the repository at the local URL git fetches from, the
            operator's `url.<base>.insteadOf` rules applied, its `git upload-pack` runs in that
            jail, held until the fetch ends; git runs any other sending side itself.

    Returns:
        The full name and sha of each ref the fetch wrote in the scratch repository.

    Raises:
        GitError: A failed or refused fetch, one that ran past its limit
            (`GIT_TRANSFER_TIMEOUT_S` with a sender or a git jail, else `GIT_TIMEOUT_S`), a
            git jail that cannot open, or a state base or `.git` this process cannot write.
            The reason carries no http(s) credentials.
        GitJailMissingError: A record covers the repository at a local URL, and this process
            set up no jail.
    """
    with contextlib.ExitStack() as held:
        return _fetch_in_scratch(
            path, url, refspecs, held, protocols=protocols, source=source, sender=sender
        )


# `%` and two hex digits: the escapes git decodes in a `file://` URL, `%00` aside.
_ESCAPE = re.compile(rb"%([0-9A-Fa-f]{2})")


def _served_path(url: str) -> str | None:
    """Return the path git hands the sending side of a fetch from a local URL, as git 2.53 does.

    git first decodes each `%` escape of a `file://` URL but `%00`. The path is the rest from the
    first `/` after `file://`, or after the `]` closing the first `@[` (a leading `[` if none).
    Of an absolute path, git hands on the rest from the `]` closing its first `@[`, else all of it.

    Args:
        url: An absolute path, a `file://` URL, or a network URL.

    Returns:
        The path; None for a network URL, for a `file://` URL git finds no path in, and for an
        absolute path git hands on relative.
    """
    if url.startswith("/"):
        bracket = url.find("@[")
        return url if bracket < 0 or url.find("]", bracket + 2) < 0 else None
    if not url.startswith("file://"):
        return None
    decoded = _ESCAPE.sub(
        lambda escape: escape[0] if escape[1] == b"00" else bytes([int(escape[1], 16)]),
        os.fsencode(url).removeprefix(b"file://"),
    )
    bracket = decoded.find(b"@[") + 1  # 0 where there is no `@[`
    close = decoded.find(b"]", bracket + 1) if decoded[bracket : bracket + 1] == b"[" else -1
    slash = decoded.find(b"/", max(close, 0))
    return os.fsdecode(decoded[slash:]) if slash >= 0 else None


def _recorded_sender(
    held: contextlib.ExitStack, served: str, source: str
) -> kinds.JailPolicy | None:
    """Hold the git jail of the recorded repository a local fetch reads, for its sending side.

    `git upload-pack` serves `<path>.git` where the path holds no repository. Which of the two
    it serves can change before it looks, so a recorded `<path>.git` alone refuses the fetch.

    Args:
        held: Holds the jail until the fetch ends.
        served: The path the URL names, as `_served_path` reads it.
        source: What a refusal calls the other side.

    Returns:
        The jail's policy; None where no record covers the path, or where its jail's level
        is `none`.

    Raises:
        GitError: No record covers the path, and one covers `<path>.git` whose jail confines;
            the path is not UTF-8, the encoding `.git` access records are named in; or the
            jail cannot open.
        GitJailMissingError: A record covers the path, and this process set up no jail.
    """
    shown = terminal.printable_name(served)
    try:
        served.encode()
    except UnicodeEncodeError as exc:
        raise errors.GitError(
            f"fetch from {source} refused: {shown} is not UTF-8, so agent6 cannot look up"
            " its .git access record"
        ) from exc
    found = held.enter_context(git_policy.jail_at(pathlib.Path(served)))
    if found is not None:
        return found.jail.policy
    beside = (served.rstrip("/") or "/") + ".git"
    with git_policy.jail_at(pathlib.Path(beside)) as other:
        if other is not None:
            named = terminal.printable_name(beside)
            raise errors.GitError(
                f"fetch from {source} refused: git sends from {named} when {shown} holds no"
                f" repository, and {named} has a .git access record; name {named} to send"
                " from its git jail"
            )
    return None


def _fetch_in_scratch(
    path: pathlib.Path,
    url: str,
    refspecs: list[str],
    held: contextlib.ExitStack,
    *,
    protocols: str,
    source: str,
    sender: kinds.JailPolicy | None,
) -> dict[str, str]:
    """Fetch from a URL in a scratch repository, a sender's side under its policy.

    Args:
        path: The repository.
        url: The URL or absolute path fetched from.
        refspecs: What to fetch; a destination names a ref returned.
        held: Holds the git jail of the recorded repository the fetch reads, until the fetch ends.
        protocols: The transports git may use, as `GIT_ALLOW_PROTOCOL` lists them.
        source: What a failure calls the other side.
        sender: The policy the sending side runs under; None sends from the git jail of a
            recorded repository at the local URL git fetches from, else leaves it to git.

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
    # Listed where the repository's git runs: on the host, a ref that is a link leads anywhere.
    own_tips = git_command.run(path, "for-each-ref", "--format=%(objectname)").stdout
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
        tips = scratch / "tips"
        tips.write_text(own_tips, encoding="utf-8")
        # A shallow clone's boundary: without it git walks into history the clone lacks.
        _copy_shallow(path, pathlib.Path(common, "shallow"), scratch / "shallow", hashes)
        rewritten = _fetched_url(scratch, url, env, source)
        served = _served_path(rewritten)
        if served is None:
            # git also reads a relative path as local, and agent6 looks up no record for one.
            env["GIT_ALLOW_PROTOCOL"] = ":".join(p for p in protocols.split(":") if p != "file")
        elif sender is None:
            sender = _recorded_sender(held, served, source)
        repository = pathlib.Path(rewritten if served is None else served)
        serving = (
            ()
            if sender is None
            else (
                "--upload-pack=" + upload_pack.command(sender, repository, scratch / "sender.json"),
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
                # git runs this for each alternate and appends its repository's path; `:` takes it.
                "-c",
                f"core.alternateRefsCommand=cat {shlex.quote(str(tips))}; :",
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


def _fetched_url(scratch: pathlib.Path, url: str, env: dict[str, str], source: str) -> str:
    """Return the URL git fetches from: `url` with the operator's `url.<base>.insteadOf` applied.

    Args:
        scratch: The scratch repository, whose config the fetch reads.
        url: The URL or absolute path named to fetch from.
        env: The environment entries that name the scratch repository.
        source: What a failure calls the other side.

    Returns:
        The URL; a path that is not UTF-8 keeps its bytes as surrogate escapes.

    Raises:
        GitError: git did not start, failed or got no answer; the reason carries no http(s)
            credentials.
    """
    args = ("ls-remote", "--get-url", "--end-of-options", url)
    try:
        _argv, code, out, err = git_command.spawn(scratch, args, env, None)
    except errors.GitTimeoutError:  # its reason quotes the argv, the URL's credential with it
        limit = git_command.GIT_TIMEOUT_S
        raise errors.GitError(f"fetch from {source} got no answer within {limit:.0f}s") from None
    if code:
        said = redact(err.decode(errors="replace").strip()) or f"git ls-remote exited {code}"
        raise errors.GitError(f"fetch from {source} failed: {said}")
    return os.fsdecode(out).removesuffix("\n")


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


# Copies each pack of `$1` that `$2` lacks into a folder `mktemp` makes in `$2`, so it overwrites no
# file it did not make, and renames the copy to the pack's name. A failed step removes the copy and
# the folder and ends the script. `git prune` removes a stale `tmp_*` folder there.
_ADOPT_PACKS = (
    'mkdir -p -- "$2" && tmp=$(mktemp -d -- "$2/tmp_agent6_XXXXXX") || exit;'
    ' for pack in "$1"/pack-*.pack; do [ -f "$pack" ] || continue;'
    " name=${pack##*/}; name=${name%.pack}; for suffix in pack rev idx; do"
    " part=$1/$name.$suffix; final=$2/$name.$suffix;"
    ' if [ -f "$part" ] && [ ! -e "$final" ] &&'
    ' ! { cp -- "$part" "$tmp/copy" && mv -f -- "$tmp/copy" "$final"; };'
    ' then rm -f -- "$tmp/copy"; rmdir -- "$tmp"; exit 1; fi; done; done; rmdir -- "$tmp"'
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
