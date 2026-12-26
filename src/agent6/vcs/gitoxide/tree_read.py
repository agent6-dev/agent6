# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twins of `agent6.vcs.git.tree_read` read trees, commits and diffs through the helper."""

from __future__ import annotations

import os
import pathlib
from collections.abc import Collection

import pydantic

from agent6 import errors
from agent6.vcs import commit_message
from agent6.vcs.git import read as git_read
from agent6.vcs.gitoxide import helper
from agent6.vcs.gitoxide import read as gitoxide_read

MAYBE_BYTES = pydantic.TypeAdapter(helper.Bytes | None)
ENTRIES = pydantic.TypeAdapter(list[helper.TreeEntry])
ENTRY = pydantic.TypeAdapter(helper.TreeEntry | None)
CHANGES = pydantic.TypeAdapter(list[helper.ChangedFile])
NAME_STATUS = pydantic.TypeAdapter(list[helper.NameStatus])

GITLINK = 0o160000
TREE = 0o040000
REGULAR = (0o100644, 0o100755)
# The largest blob read whole: the helper's own object limit.
OBJECT_LIMIT = 64 << 20


def empty_tree(path: pathlib.Path) -> str:
    """Return the id of the repository's empty tree, the diff base where no commit exists yet."""
    return helper.run(path, "empty_tree", gitoxide_read._SHA)


def worktree_matches(path: pathlib.Path, ref: str, paths: Collection[str]) -> bool:
    """Return whether the worktree's content of the paths equals the ref's, ignoring the index."""
    changes = helper.run(path, "worktree_changes", CHANGES, rev=os.fsencode(ref), untracked=False)
    named = set(paths)
    return not any(
        git_read.excluded(os.fsdecode(name), named)
        for c in changes
        for name in (c.path, c.old_path)
        if name is not None
    )


def tree_sha(path: pathlib.Path, rev: str) -> str:
    """Return the tree sha of a commit-ish."""
    return helper.run(path, "resolve", gitoxide_read._SHA, spec=os.fsencode(f"{rev}^{{tree}}"))


def tree_gitlinks(path: pathlib.Path, tree: str) -> dict[str, str]:
    """Return the commit the tree names for each nested repository, by its path."""
    entries = helper.run(path, "tree_entries", ENTRIES, rev=os.fsencode(tree))
    return {os.fsdecode(e.path or b""): e.oid for e in entries if e.mode == GITLINK}


def tree_paths(path: pathlib.Path, ref: str) -> frozenset[str]:
    """Return every path in the ref's tree, spelled as `status -z` spells it."""
    if gitoxide_read._resolves(path, ref) is None:
        return frozenset()
    entries = helper.run(path, "tree_entries", ENTRIES, rev=os.fsencode(ref))
    return frozenset(os.fsdecode(e.path or b"") for e in entries)


def index_tree(path: pathlib.Path) -> str:
    """Return the tree id of the staged content without staging the working copy."""
    return helper.run(path, "index_tree", gitoxide_read._SHA)


def name_status(
    path: pathlib.Path, base: str, head: str, *, renames: bool
) -> list[helper.NameStatus]:
    """Return the changed paths and their status, detecting renames when requested."""
    return helper.run(
        path,
        "name_status",
        NAME_STATUS,
        base=os.fsencode(base),
        head=os.fsencode(head),
        renames=renames,
    )


def tree_diff_paths(path: pathlib.Path, old_tree: str, new_tree: str) -> list[str]:
    """Return the paths whose content differs between two trees, unquoted."""
    return [os.fsdecode(c.path) for c in name_status(path, old_tree, new_tree, renames=False)]


def commit_count(path: pathlib.Path, base: str, tip: str) -> int | None:
    """Return the number of commits reachable from the tip but not the base."""
    try:
        return len(gitoxide_read._log_since(path, base, tip))
    except errors.GitError:
        return None


def list_run_commits(
    path: pathlib.Path, base_sha: str, run_branch: str
) -> tuple[commit_message.CommitRow, ...]:
    """Return the commits on the run branch since the base, oldest first."""
    try:
        commits = gitoxide_read._log_since(path, base_sha, run_branch)
    except errors.GitError:
        return ()
    rows: list[commit_message.CommitRow] = []
    for commit in reversed(commits):
        message = commit.message.decode(errors="replace")
        rows.append(
            commit_message.CommitRow(
                sha=commit.sha, subject=gitoxide_read.subject(message), message=message
            )
        )
    return tuple(rows)


def status_word(change: helper.NameStatus) -> str:
    """Return git's status column: a rename or copy carries its score, `R087`."""
    if change.status in "RC":
        return f"{change.status}{change.similarity:03d}"
    return change.status


def tree_name_status(
    path: pathlib.Path, old_tree: str, new_tree: str
) -> tuple[tuple[str, str], ...]:
    """Return the status and destination path of each change between two trees."""
    changes = name_status(path, old_tree, new_tree, renames=True)
    return tuple((status_word(c), os.fsdecode(c.path)) for c in changes)


def range_name_status(path: pathlib.Path, base: str, head: str) -> tuple[tuple[str, str], ...]:
    """Return the status letter and path of every change in a range, the deriver's squash input."""
    try:
        changes = name_status(path, base, head, renames=True)
    except errors.GitError:
        return ()
    return tuple((c.status, os.fsdecode(c.path)) for c in changes)


def recent_log(path: pathlib.Path, n: int = 20) -> str:
    """Return the last commits as one-line log text; "" when the log cannot be read."""
    try:
        commits = gitoxide_read._log(path, ["HEAD"], limit=n)
    except errors.GitError:
        return ""
    return "".join(
        f"{c.sha[:7]} {gitoxide_read.subject(c.message.decode(errors='replace'))}\n"
        for c in commits
    )


def read_file_at(path: pathlib.Path, ref: str, name: str) -> str:
    """Return a regular file's text at a git ref, or "" when the tree has no such file."""
    entry = helper.run(path, "tree_entry", ENTRY, rev=os.fsencode(ref), path=os.fsencode(name))
    if entry is None or entry.mode not in REGULAR:
        return ""
    data = helper.run(
        path,
        "blob_at",
        MAYBE_BYTES,
        rev=os.fsencode(ref),
        path=os.fsencode(name),
        max_bytes=OBJECT_LIMIT,
    )
    return "" if data is None else data.decode(errors="replace")


def tree_entry(path: pathlib.Path, rev: str, name: str) -> str:
    """Return the `<mode> <type> <sha>` of a tree entry, or "" when the tree has no such entry."""
    entry = helper.run(path, "tree_entry", ENTRY, rev=os.fsencode(rev), path=os.fsencode(name))
    if entry is None:
        return ""
    kind = {TREE: "tree", GITLINK: "commit"}.get(entry.mode, "blob")
    return f"{entry.mode:06o} {kind} {entry.oid}"


def patch_text(patch: bytes) -> str:
    """Return the patch decoded as UTF-8 with invalid bytes replaced."""
    return patch.decode(errors="replace")


def diff_since(path: pathlib.Path, base_sha: str, *, exclude: Collection[str] = ()) -> str:
    """Return the worktree's diff against a base, untracked files included as additions."""
    patch = helper.run(
        path,
        "worktree_patch",
        gitoxide_read._BYTES,
        rev=os.fsencode(base_sha),
        exclude=[os.fsencode(e) for e in sorted(exclude)],
        untracked=True,
    )
    return patch_text(patch)


def diff_range(path: pathlib.Path, base_sha: str, ref: str, *, max_bytes: int | None = None) -> str:
    """Return the diff a committed range introduces; the helper's answer comes whole."""
    patch = helper.run(
        path, "patch", gitoxide_read._BYTES, base=os.fsencode(base_sha), head=os.fsencode(ref)
    )
    return patch_text(patch if max_bytes is None else patch[: max_bytes + 1])


def revision_diff(path: pathlib.Path, revisions: str) -> str:
    """Return `git diff <revisions>`: a range's changes, or the working tree's against a commit.

    Args:
        path: The repository.
        revisions: `A..B`, `A...B` or one commit.

    Returns:
        The patch.

    Raises:
        GitError: `A...B` has no merge base, or the helper failed.
    """
    if "..." in revisions:
        one, _, two = revisions.partition("...")
        bases = helper.run(
            path,
            "merge_bases",
            gitoxide_read._SHAS,
            one=os.fsencode(one or "HEAD"),
            two=os.fsencode(two or "HEAD"),
        )
        if not bases:
            raise errors.GitError(f"agent6-gitoxide: {revisions}: no merge base")
        return diff_range(path, bases[0], two or "HEAD")
    if ".." in revisions:
        base, _, head = revisions.partition("..")
        return diff_range(path, base or "HEAD", head or "HEAD")
    patch = helper.run(
        path, "worktree_patch", gitoxide_read._BYTES, rev=os.fsencode(revisions), untracked=False
    )
    return patch_text(patch)


def commit_diff(
    path: pathlib.Path, sha: str, *, max_chars: int = 16384, check: bool = False
) -> str:
    """Return the patch one commit introduced, without its message.

    Args:
        path: The repository.
        sha: The commit.
        max_chars: The maximum number of decoded characters to return.
        check: Raise on failure so the checkpoint can record the reason.

    Returns:
        The patch text, or an empty string on an unchecked helper failure.

    Raises:
        GitError: The helper failed and `check` is set.
    """
    try:
        patch = helper.run(path, "commit_diff", gitoxide_read._BYTES, rev=os.fsencode(sha))
    except errors.GitError:
        if check:
            raise
        return ""
    return patch_text(patch)[:max_chars]
