# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twins of `agent6.vcs.git.history`: refs, the log, a commit and its patches for display."""

from __future__ import annotations

import os
import pathlib
import stat
from collections.abc import Sequence

import pydantic

from agent6 import errors
from agent6.vcs import backend
from agent6.vcs.git import history as git_history
from agent6.vcs.gitoxide import helper, ref_read
from agent6.vcs.gitoxide import read as gitoxide_read

_SHA = pydantic.TypeAdapter(helper.Sha)
_BYTES = pydantic.TypeAdapter(helper.Bytes)
_HEAD = pydantic.TypeAdapter(helper.Head)
_REFS = pydantic.TypeAdapter(list[helper.Ref])
_LOG = pydantic.TypeAdapter(list[helper.Commit])
_COMMIT = pydantic.TypeAdapter(helper.Commit)
_CHANGES = pydantic.TypeAdapter(list[helper.ChangedFile])

_REF_KINDS = (
    (b"refs/heads/", "branch"),
    (b"refs/remotes/", "remote"),
    (b"refs/tags/", "tag"),
    (b"refs/agent6/", "agent6"),
)
# git's `--unified` for every unchanged line.
_FULL_CONTEXT = 2147483647


def _text(raw: bytes) -> str:
    return raw.decode(errors="replace")


def _body(message: str) -> str:
    """Return git's `%b`: the message after the first paragraph and the blank lines after it."""
    lines = message.split("\n")
    start = next((i for i, line in enumerate(lines) if line.strip()), len(lines))
    end = next((i for i in range(start, len(lines)) if not lines[i].strip()), len(lines))
    rest = lines[end:]
    while rest and not rest[0].strip():
        rest = rest[1:]
    return "\n".join(rest)


def _log_row(commit: helper.Commit) -> git_history.LogCommit:
    return git_history.LogCommit(
        commit.sha,
        tuple(commit.parents),
        _text(commit.author.name),
        git_history.strict_iso_date(commit.author.time, commit.author.tz),
        commit.author.time,
        gitoxide_read.subject(_text(commit.message)),
    )


def _log(
    path: pathlib.Path,
    tips: Sequence[str],
    hidden: Sequence[str] = (),
    *,
    limit: int | None = None,
    grep: str = "",
    topo: bool = False,
) -> list[helper.Commit]:
    return helper.run(
        path,
        "log",
        _LOG,
        tips=[os.fsencode(t) for t in tips],
        hidden=[os.fsencode(h) for h in hidden],
        limit=limit,
        grep=os.fsencode(grep) if grep else None,
        topo=topo,
    )


def list_refs(path: pathlib.Path) -> tuple[git_history.RefRow, ...]:
    """Return every branch, remote-tracking ref, tag and agent6 chain ref, in git's order."""
    referent = helper.run(path, "head", _HEAD).referent
    rows: list[git_history.RefRow] = []
    for ref in sorted(helper.run(path, "refs", _REFS, prefix=None), key=lambda r: r.name):
        for prefix, kind in _REF_KINDS:
            if ref.name.startswith(prefix):
                name = ref.name.removeprefix(b"refs/" if kind == "agent6" else prefix)
                sha = ref.peeled or ref.oid or ""
                head = ref.name == referent
                rows.append(git_history.RefRow(_text(name), _text(ref.name), kind, sha, head))
                break
    return tuple(rows)


def resolve_commit(path: pathlib.Path, rev: str) -> str:
    """Return the full sha of the commit a revision names, or "" when it names none."""
    try:
        return helper.run(path, "resolve_commit", _SHA, spec=os.fsencode(rev))
    except (helper.NoAnswer, helper.NotARepository):
        return ""


def ahead_behind(path: pathlib.Path, base: str, head: str) -> tuple[int, int]:
    """Return the head's counts of commits ahead of and behind the base."""
    return len(_log(path, [head], [base])), len(_log(path, [base], [head]))


def log_commits(
    path: pathlib.Path, revs: Sequence[str], *, limit: int, skip: int = 0
) -> tuple[git_history.LogCommit, ...]:
    """Return the given revisions' commits, newest first in topological order."""
    try:
        commits = _log(path, revs, limit=limit + skip, topo=True)
    except (helper.NoAnswer, helper.NotARepository):
        return ()
    return tuple(_log_row(c) for c in commits[skip:])


def search_log(
    path: pathlib.Path, text: str, *, limit: int, regex: bool = False
) -> tuple[git_history.LogCommit, ...]:
    """Return the newest commits on any ref whose message contains the text.

    Args:
        path: The repository.
        text: Case-insensitive literal text; "" matches every commit.
        limit: The most commits returned.
        regex: Refused: the helper matches literal text only.

    Returns:
        The matching commits, newest first.

    Raises:
        OperatorError: `regex` is set.
    """
    if regex:
        error = backend.lacks_patterns("gitoxide")
        raise error
    try:
        tips = ref_read.commit_tips(path)
        commits = _log(path, tips, limit=limit, grep=text) if tips else []
    except (helper.NoAnswer, helper.NotARepository):
        return ()
    return tuple(_log_row(c) for c in commits)


def commit_info(path: pathlib.Path, sha: str) -> git_history.CommitInfo:
    """Return a commit's header and message."""
    commit = helper.run(path, "commit_info", _COMMIT, rev=os.fsencode(sha))
    message = _text(commit.message)
    author, committer = commit.author, commit.committer
    return git_history.CommitInfo(
        commit.sha,
        tuple(commit.parents),
        _text(author.name),
        _text(author.email),
        git_history.strict_iso_date(author.time, author.tz),
        _text(committer.name),
        _text(committer.email),
        git_history.strict_iso_date(committer.time, committer.tz),
        gitoxide_read.subject(message),
        _body(message).rstrip("\n"),
    )


def _rows(changes: Sequence[helper.ChangedFile]) -> list[git_history.ChangedFile]:
    return [
        git_history.ChangedFile(
            c.status,
            os.fsdecode(c.path),
            os.fsdecode(c.old_path) if c.status == "R" and c.old_path is not None else "",
            c.additions,
            c.deletions,
            binary=c.additions is None,
        )
        for c in changes
    ]


def changed_files(path: pathlib.Path, base: str, head: str) -> tuple[git_history.ChangedFile, ...]:
    """Return the files that differ between two trees, renames detected."""
    changes = helper.run(
        path, "changed_files", _CHANGES, base=os.fsencode(base), head=os.fsencode(head)
    )
    return tuple(_rows(changes))


def worktree_files(path: pathlib.Path, base: str) -> tuple[git_history.ChangedFile, ...]:
    """Return the files the working tree changes against a tree, then its untracked files."""
    tracked = helper.run(path, "worktree_changes", _CHANGES, rev=os.fsencode(base), untracked=False)
    everything = helper.run(
        path, "worktree_changes", _CHANGES, rev=os.fsencode(base), untracked=True
    )
    known = {(c.path, c.old_path) for c in tracked}
    untracked = [c for c in everything if (c.path, c.old_path) not in known]
    return tuple(_rows(tracked) + _rows(sorted(untracked, key=lambda c: c.path)))


def _in_worktree(path: pathlib.Path, name: str) -> bool:
    """Return whether the name is a file or symlink of the tree, reached through no link."""
    rel = pathlib.PurePosixPath(name)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        return False
    for depth in range(1, len(rel.parts)):
        if (path / pathlib.Path(*rel.parts[:depth])).is_symlink():
            return False
    try:
        mode = (path / name).lstat().st_mode
    except OSError:
        return False
    return not stat.S_ISDIR(mode)


def worktree_entry(path: pathlib.Path, name: str, *, ignored: bool = False) -> str:
    """Return a working-tree file's Git state, or an empty string when Git lists no file."""
    if name in gitoxide_read.tracked_files(path):
        return "tracked"
    if not _in_worktree(path, name):
        return ""
    if gitoxide_read.unignored(path, (name,)):
        return "untracked"
    return "ignored" if ignored else ""


def _cut(patch: bytes, max_bytes: int | None) -> tuple[str, bool]:
    """Return the patch text, cut at the last line boundary before the cap."""
    if max_bytes is None or len(patch) <= max_bytes:
        return _text(patch), False
    return _text(patch[: patch.rfind(b"\n", 0, max_bytes) + 1]), True


def file_patch(
    path: pathlib.Path,
    base: str,
    head: str,
    name: str,
    old_name: str = "",
    *,
    max_bytes: int | None,
    full_context: bool = False,
) -> tuple[str, bool]:
    """Return one file's unified diff between two trees, cut at a cap."""
    specs = (old_name, name) if old_name else (name,)
    patch = helper.run(
        path,
        "patch",
        _BYTES,
        base=os.fsencode(base),
        head=os.fsencode(head),
        paths=[os.fsencode(s) for s in specs],
        context=_FULL_CONTEXT if full_context else 3,
    )
    return _cut(patch, max_bytes)


def worktree_patch(
    path: pathlib.Path,
    base: str,
    name: str,
    old_name: str = "",
    *,
    untracked: bool = False,
    max_bytes: int | None,
    full_context: bool = False,
) -> tuple[str, bool]:
    """Return one working-tree file's unified diff against a tree, cut at a cap.

    Args:
        path: The repository.
        base: The commit or tree to diff against.
        name: The file's path in the working tree (the tree's for a deletion).
        old_name: The tree's path when renamed, so the rename shows as one.
        untracked: The file is not in the index: it diffs against `/dev/null`.
        max_bytes: Where the patch is cut, at the last line boundary before it; None keeps
            every byte.
        full_context: Include every unchanged line in the hunks.

    Returns:
        The patch text and whether it was cut.

    Raises:
        GitError: The untracked file is outside the working tree.
    """
    if untracked and not _in_worktree(path, name):
        raise errors.GitError(f"{name} is not a file of the working tree")
    specs = (old_name, name) if old_name else (name,)
    patch = helper.run(
        path,
        "worktree_patch",
        _BYTES,
        rev=os.fsencode(base),
        untracked=untracked,
        paths=[os.fsencode(s) for s in specs],
        context=_FULL_CONTEXT if full_context else 3,
    )
    return _cut(patch, max_bytes)
