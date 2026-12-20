# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twins of `agent6.vcs.git.read` and the shared readers for the gitoxide helper.

Each twin has the name and signature of the git module's routed function and answers as it
does. A name git prints is decoded with surrogateescape, so it goes back to the helper byte for
byte.
"""

from __future__ import annotations

import os
import pathlib
import re
from collections.abc import Collection, Sequence

import pydantic

from agent6 import errors
from agent6.vcs.git import read as git_read
from agent6.vcs.gitoxide import helper

_BYTES = pydantic.TypeAdapter(helper.Bytes)
_BYTES_LIST = pydantic.TypeAdapter(list[helper.Bytes])
_SHA = pydantic.TypeAdapter(helper.Sha)
_SHAS = pydantic.TypeAdapter(list[helper.Sha])
_FLAG = pydantic.TypeAdapter(bool)
_NOTHING = pydantic.TypeAdapter(None)
_HEAD = pydantic.TypeAdapter(helper.Head)
_REFS = pydantic.TypeAdapter(list[helper.Ref])
_LOG = pydantic.TypeAdapter(list[helper.Commit])
_STATUS = pydantic.TypeAdapter(list[helper.StatusRow])
_STASHES = pydantic.TypeAdapter(list[helper.StashEntry])
_WORKTREES = pydantic.TypeAdapter(list[helper.Worktree])

# git's own bound on a chain of symbolic refs.
_SYMREF_DEPTH = 5


def _names(raw: Sequence[bytes]) -> tuple[str, ...]:
    return tuple(os.fsdecode(name) for name in raw)


def _refs(path: pathlib.Path, prefix: str | None) -> list[helper.Ref]:
    """Return the refs under the prefix, or every ref for None; the helper aborts on ""."""
    return helper.run(path, "refs", _REFS, prefix=None if prefix is None else os.fsencode(prefix))


def _resolves(path: pathlib.Path, spec: str) -> str | None:
    """Return the object a revision names, or None where git's `rev-parse --verify` fails."""
    try:
        return helper.run(path, "resolve", _SHA, spec=os.fsencode(spec))
    except (helper.NoAnswer, helper.NotARepository):
        return None


def _log(
    path: pathlib.Path, tips: Sequence[str], hidden: Sequence[str] = (), *, limit: int | None = None
) -> list[helper.Commit]:
    return helper.run(
        path,
        "log",
        _LOG,
        tips=[os.fsencode(t) for t in tips],
        hidden=[os.fsencode(h) for h in hidden],
        limit=limit,
    )


def subject(message: str) -> str:
    """Return git's `%s` of a commit message: the first paragraph, its lines joined by spaces."""
    return " ".join(message.strip("\n").split("\n\n", 1)[0].split("\n")).strip()


def _trailer(message: str, key: str) -> str:
    """Return the first value of a trailer in the message's last paragraph, or ""."""
    last = message.strip().rsplit("\n\n", 1)[-1]
    for line in last.splitlines():
        name, sep, value = line.partition(":")
        if sep and name.strip().lower() == key.lower():
            return value.strip()
    return ""


def verify_git_identity(path: pathlib.Path, identity: git_read.CommitIdentity) -> tuple[str, str]:
    """Resolve the author identity future commits use.

    Per field: the `[git.commit]` override, then `GIT_COMMITTER_*`, then the repository's own
    config. The helper reads no global or system git config.

    Args:
        path: The repository.
        identity: The configured overrides.

    Returns:
        The name and email.

    Raises:
        GitError: Either field is empty after every source.
    """
    found: list[str] = []
    for key, override, variable in (
        ("user.name", identity.name, "GIT_COMMITTER_NAME"),
        ("user.email", identity.email, "GIT_COMMITTER_EMAIL"),
    ):
        value = override or os.environ.get(variable, "").strip()
        if not value:
            values = helper.run(path, "config_values", _BYTES_LIST, key=key.encode())
            value = os.fsdecode(values[-1]).strip() if values else ""
        found.append(value)
    name, email = found
    return git_read.checked_identity(name, email, gitoxide=True)


def request_identity(
    path: pathlib.Path, identity: git_read.CommitIdentity | None = None
) -> tuple[bytes, bytes]:
    """Return the identity a request that writes a commit or a reflog carries.

    The helper takes none from a config file, so it is `verify_git_identity`'s, as bytes.

    Args:
        path: The repository.
        identity: The configured overrides; None has none.

    Returns:
        The name and email.
    """
    name, email = verify_git_identity(path, identity or git_read.CommitIdentity())
    return os.fsencode(name), os.fsencode(email)


def is_git_repo(path: pathlib.Path) -> bool:
    """Return whether the path is inside a git work tree that git can read."""
    return toplevel(path) is not None


def tracked_under(path: pathlib.Path, pathspec: str) -> bool:
    """Return whether the index tracks a path under the pathspec."""
    spec = pathspec.rstrip("/")
    return any(f == spec or f.startswith(f"{spec}/") for f in tracked_files(path))


def is_ignored(path: pathlib.Path, name: str) -> bool:
    """Return whether git would ignore an untracked path of the repository."""
    return not unignored(path, (name,))


def toplevel(path: pathlib.Path) -> pathlib.Path | None:
    """Return the enclosing work tree's root; None outside a readable repo or inside `.git`."""
    try:
        root = helper.run(path, "toplevel", _BYTES)
    except (helper.NotARepository, errors.UnreadableRepositoryError):
        return None
    return pathlib.Path(os.fsdecode(root))


def porcelain_entries(path: pathlib.Path, *, ignored: bool = False) -> list[tuple[str, str]]:
    """Return the status code and repo-relative path of every changed or untracked file."""
    try:
        rows = helper.run(path, "status", _STATUS, ignored=ignored)
    except helper.NotARepository:
        return []
    return [(row.index + row.worktree, os.fsdecode(row.path)) for row in rows]


def stash_subjects(path: pathlib.Path) -> tuple[tuple[git_read.StashEntry, str], ...]:
    """Return every stash, newest first, with its subject."""
    entries = helper.run(path, "stash_list", _STASHES)
    return tuple(
        (git_read.StashEntry(ref=e.ref, sha=e.sha), e.subject.decode(errors="replace"))
        for e in entries
    )


def branch_exists(path: pathlib.Path, name: str) -> bool:
    """Return whether the local branch exists."""
    return _resolves(path, f"refs/heads/{name}") is not None


def named_ref(path: pathlib.Path, rev: str) -> git_read.NamedRev | None:
    """Return the ref a revision starts from, read once, as git's DWIM names it."""
    name = re.split(r"[~^:]|@\{", rev, maxsplit=1)[0]
    suffix = rev[len(name) :]
    if suffix.startswith("@{") or (suffix and not name):
        return None
    name = name or "HEAD"
    rows = {os.fsdecode(r.name): r for r in _refs(path, None)}
    if name == "HEAD":
        referent = helper.run(path, "head", _HEAD).referent
        candidates = [os.fsdecode(referent)] if referent is not None else []
    else:
        candidates = [
            name if name.startswith("refs/") else f"refs/{name}",
            f"refs/tags/{name}",
            f"refs/heads/{name}",
            f"refs/remotes/{name}",
            f"refs/remotes/{name}/HEAD",
        ]
    ref = next((c for c in candidates if c in rows), None)
    # git names the ref a symbolic ref resolves to, as `rev-parse --symbolic-full-name` does.
    for _ in range(_SYMREF_DEPTH):
        row = rows.get(ref or "")
        if row is None or row.symbolic_target is None:
            break
        ref = os.fsdecode(row.symbolic_target)
    row = rows.get(ref or "")
    if ref is None or row is None or row.oid is None:
        return None
    return git_read.NamedRev(ref, row.oid, suffix)


def valid_branch_name(name: str) -> bool:
    """Return whether the name passes `git check-ref-format --branch`."""
    return helper.run(None, "valid_branch_name", _FLAG, name=os.fsencode(name))


def list_run_branches(path: pathlib.Path) -> tuple[str, ...]:
    """Return the local branches under `agent6/`, sorted."""
    try:
        rows = _refs(path, f"refs/heads/{git_read.BRANCH_PREFIX}")
    except errors.GitError:
        return ()
    return tuple(sorted(os.fsdecode(r.name).removeprefix("refs/heads/") for r in rows))


_CHAIN_HEAD = re.compile(rf"{re.escape(git_read.CHAIN_NS)}/[^/]+/{git_read.CHAIN_KIND}")


def run_ref_tips(path: pathlib.Path) -> dict[str, str]:
    """Return the tip sha of every run branch and chain ref."""
    try:
        rows = [
            *_refs(path, f"refs/heads/{git_read.BRANCH_PREFIX}"),
            *_refs(path, f"{git_read.CHAIN_NS}/"),
        ]
    except errors.GitError:
        return {}
    out: dict[str, str] = {}
    for row in sorted(rows, key=lambda r: r.name):
        ref = os.fsdecode(row.name)
        if row.oid and (ref.startswith("refs/heads/") or _CHAIN_HEAD.fullmatch(ref)):
            out[ref.removeprefix("refs/heads/")] = row.oid
    return out


def merge_commit_for(path: pathlib.Path, ref: str, tip: str) -> str | None:
    """Return the merge commit on `ref` whose second parent is `tip`, or None."""
    try:
        # A merge with `tip` as a parent is not reachable from `tip`: the walk stops there.
        commits = _log(path, [ref], [tip])
    except errors.GitError:
        return None
    return next((c.sha for c in commits if len(c.parents) > 1 and tip in c.parents[1:]), None)


def is_ancestor(path: pathlib.Path, maybe_ancestor: str, ref: str) -> bool:
    """Return whether the first commit is reachable from the second."""
    try:
        sha = helper.run(path, "resolve_commit", _SHA, spec=os.fsencode(maybe_ancestor))
        bases = helper.run(
            path,
            "merge_bases",
            _SHAS,
            one=os.fsencode(maybe_ancestor),
            two=os.fsencode(ref),
        )
    except (helper.NoAnswer, helper.NotARepository):
        return False
    return sha in bases


def branch_tip_sha(path: pathlib.Path, branch: str) -> str | None:
    """Return the sha the branch points at, or None when it does not resolve."""
    return _resolves(path, f"refs/heads/{branch}")


def list_chain_refs(path: pathlib.Path) -> tuple[tuple[str, str], ...]:
    """Return the session id and sha of every chain ref, sorted by id."""
    rows: list[tuple[str, str]] = []
    for row in _refs(path, f"{git_read.CHAIN_NS}/"):
        ref = os.fsdecode(row.name)
        if row.oid and _CHAIN_HEAD.fullmatch(ref):
            rows.append(
                (ref[len(git_read.CHAIN_NS) + 1 : -(len(git_read.CHAIN_KIND) + 1)], row.oid)
            )
    return tuple(sorted(rows))


def session_refs(path: pathlib.Path, session_id: str) -> tuple[str, ...]:
    """Return every hidden ref owned by this session, for record cleanup."""
    prefix = f"{git_read.CHAIN_NS}/{session_id}/"
    return tuple(sorted(os.fsdecode(r.name) for r in _refs(path, prefix)))


def git_common_dir(path: pathlib.Path) -> pathlib.Path:
    """Return the repository's shared `.git` directory, absolute: the main checkout's."""
    return pathlib.Path(os.fsdecode(helper.run(path, "common_dir", _BYTES))).resolve()


def worktree_of_branch(path: pathlib.Path, branch: str) -> pathlib.Path | None:
    """Return the checkout that has the branch checked out, or None when none does."""
    wanted = os.fsencode(f"refs/heads/{branch}")
    for tree in helper.run(path, "list_worktrees", _WORKTREES):
        if tree.branch == wanted:
            return pathlib.Path(os.fsdecode(tree.path))
    return None


def unignored(path: pathlib.Path, candidates: tuple[str, ...]) -> tuple[str, ...]:
    """Return the repo-relative candidates git does not ignore."""
    if not candidates:
        return ()
    kept = helper.run(path, "unignored", _BYTES_LIST, paths=[os.fsencode(c) for c in candidates])
    return _names(kept)


def chain_task_ranges(path: pathlib.Path, base: str | None, tip: str) -> list[tuple[str, str]]:
    """Return the chain's commits grouped into consecutive runs of one task, oldest first."""
    ranges: list[tuple[str, str]] = []
    for commit in reversed(_log(path, [tip], [base] if base else [])):
        task = _trailer(commit.message.decode(errors="replace"), git_read.TASK_TRAILER)
        task = task.split()[0] if task.split() else ""
        if ranges and ranges[-1][0] == task:
            ranges[-1] = (task, commit.sha)
        else:
            ranges.append((task, commit.sha))
    return ranges


def chain_tip(path: pathlib.Path, ref: str) -> str | None:
    """Return the commit sha the ref resolves to, or None when it does not exist."""
    return _resolves(path, f"{ref}^{{commit}}")


_FULL_ID = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


def object_exists(path: pathlib.Path, rev: str) -> bool:
    """Return whether the repository holds the object named by a ref or a full object id."""
    sha = rev if _FULL_ID.fullmatch(rev) else _resolves(path, rev)
    if sha is None:
        return False
    try:
        return helper.run(path, "object_exists", _FLAG, sha=sha)
    except (helper.NoAnswer, helper.NotARepository):
        return False


def commit_tips(path: pathlib.Path) -> tuple[str, ...]:
    """Return the commits at HEAD and every ref, for clone cleanup."""
    return tuple(helper.run(path, "commit_tips", _SHAS, head=True))


def commit_is_reachable(path: pathlib.Path, rev: str) -> bool:
    """Return whether any ref reaches the commit named by a ref or a full commit id."""
    sha = rev if _FULL_ID.fullmatch(rev) else chain_tip(path, rev)
    if sha is None:
        return False
    try:
        tips = helper.run(path, "commit_tips", _SHAS, head=False)
        return bool(tips) and any(c.sha == sha for c in _log(path, tips))
    except (helper.NoAnswer, helper.NotARepository):
        return False


def gitlinks(path: pathlib.Path, specs: Sequence[str] = (":/",)) -> tuple[str, ...]:
    """Return the nested repositories the index records under the pathspecs."""
    found = helper.run(path, "gitlinks", _BYTES_LIST, specs=[os.fsencode(s) for s in specs])
    return tuple(sorted(_names(found)))


def add_to_index(
    path: pathlib.Path,
    *flags: str,
    specs: Sequence[str] = (":/",),
    exclude: Collection[str] = (),
    env_extra: dict[str, str] | None = None,
) -> None:
    """Stage the pathspecs, recording a nested repository as its gitlink.

    Args:
        path: Any directory of the checkout.
        *flags: The flags of `git add`.
        specs: The pathspecs to add; the whole tree by default.
        exclude: Paths from the repository root left as the index has them, each with
            everything under it.
        env_extra: Refused when it names a variable: the helper stages into the shared index
            only.

    Raises:
        GitError: `env_extra` names a variable.
    """
    if env_extra:
        raise errors.GitError(
            "agent6-gitoxide add_to_index stages into the shared index only, not "
            + ", ".join(sorted(env_extra))
        )
    if not specs:
        return
    helper.run(
        path,
        "add_to_index",
        _NOTHING,
        specs=[os.fsencode(s) for s in specs],
        exclude=[os.fsencode(e) for e in sorted(exclude)],
        flags=list(flags),
    )


def worktree_tree(path: pathlib.Path, seed: str | None, exclude: Collection[str]) -> str:
    """Return the tree sha of the worktree's content, built in memory from the seed."""
    return helper.run(
        path,
        "worktree_tree",
        _SHA,
        seed=None if seed is None else os.fsencode(seed),
        exclude=[os.fsencode(e) for e in sorted(exclude)],
    )


def tracked_files(path: pathlib.Path) -> tuple[str, ...]:
    """Return the tracked files in git's own order."""
    try:
        return _names(helper.run(path, "tracked_files", _BYTES_LIST))
    except helper.NotARepository:
        return ()
