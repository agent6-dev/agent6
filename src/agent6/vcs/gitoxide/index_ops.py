# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twins of `agent6.vcs.git.index_ops` run index operations through the helper."""

from __future__ import annotations

import os
import pathlib
from collections.abc import Sequence

from agent6 import errors
from agent6.vcs.git import read as git_read
from agent6.vcs.gitoxide import helper
from agent6.vcs.gitoxide import ops as gitoxide_ops
from agent6.vcs.gitoxide import read as gitoxide_read


def commit_paths(
    path: pathlib.Path,
    message: str,
    paths: tuple[str, ...],
    *,
    trailers: dict[str, str] | None = None,
    identity: git_read.CommitIdentity | None = None,
) -> str:
    """Stage and commit only these repo-relative paths.

    Args:
        path: The repository.
        message: The commit message.
        paths: The repo-relative paths to record.
        trailers: Trailer lines appended to the message.
        identity: The author and committer overrides; None uses the repo's config.

    Returns:
        The new commit's sha.

    Raises:
        GitError: No path is given, or the paths hold no change.
    """
    if not paths:
        raise errors.GitError("commit_paths requires at least one path")
    return helper.run(
        path,
        "commit_paths",
        gitoxide_ops._SHA,
        identity=gitoxide_read.request_identity(path, identity),
        message=os.fsencode(gitoxide_ops._full_message(message, trailers, identity)),
        paths=[os.fsencode(p) for p in paths],
    )


def unstage_paths(path: pathlib.Path, paths: Sequence[str]) -> None:
    """Take these repo-relative paths out of the index; the working tree keeps its content."""
    helper.run(path, "unstage_paths", gitoxide_ops._NOTHING, paths=[os.fsencode(p) for p in paths])


def restore_worktree_file(path: pathlib.Path, rel: str) -> None:
    """Restore one file's working-tree content from the index, dropping its unstaged edits."""
    helper.run(path, "restore_worktree_file", gitoxide_ops._NOTHING, rel=os.fsencode(rel))


def commit_index(
    path: pathlib.Path, message: str, *, identity: git_read.CommitIdentity | None = None
) -> str:
    """Return the sha of a new commit of what the index holds, nothing more."""
    return helper.run(
        path,
        "commit_index",
        gitoxide_ops._SHA,
        identity=gitoxide_read.request_identity(path, identity),
        message=os.fsencode(message),
    )


def restore_child_trees(path: pathlib.Path, end: str, index: str) -> None:
    """Put a saved working tree and index over the fresh checkout without moving HEAD."""
    helper.run(
        path,
        "restore_child_trees",
        gitoxide_ops._NOTHING,
        end=os.fsencode(end),
        index_rev=os.fsencode(index) if index else None,
    )


def tree_with_paths_from(path: pathlib.Path, tree: str, rev: str, paths: Sequence[str]) -> str:
    """Return a tree equal to `tree` with the given paths taken from a commit."""
    return helper.run(
        path,
        "tree_with_paths_from",
        gitoxide_ops._SHA,
        tree=os.fsencode(tree),
        rev=os.fsencode(rev),
        paths=[os.fsencode(p) for p in paths],
    )
