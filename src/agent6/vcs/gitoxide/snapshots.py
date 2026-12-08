# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twin of `agent6.vcs.git.snapshots`: a review snapshot through the helper."""

from __future__ import annotations

import os
import pathlib

import pydantic

from agent6 import errors
from agent6.vcs.git import read as git_read
from agent6.vcs.gitoxide import helper
from agent6.vcs.gitoxide import read as gitoxide_read

_SHA = pydantic.TypeAdapter(helper.Sha)
_NOTHING = pydantic.TypeAdapter(None)


def snapshot_commit(
    path: pathlib.Path,
    tree: str,
    *,
    parents: tuple[str, ...],
    ref: str,
    identity: git_read.CommitIdentity | None = None,
) -> str:
    """Retain an exact tree and its evidence parents without changing a checkout or run chain.

    Args:
        path: The repository.
        tree: The immutable tree, never re-read from the worktree.
        parents: Commits retaining the comparison's base and head history.
        ref: A hidden review ref, created once and never rewritten.
        identity: The snapshot identity; None uses agent6's evidence identity.

    Returns:
        The commit the ref retains.

    Raises:
        GitError: The ref is not a hidden review ref, the tree is not exact, the ref retains
            another tree, an object fails verification, or the ref could not be written.
    """
    if not ref.startswith(f"{git_read.CHAIN_NS}/") or "/review/" not in ref:
        raise errors.GitError("snapshot requires a hidden review ref")
    if gitoxide_read.tree_sha(path, tree) != tree:
        raise errors.GitError("snapshot requires an exact tree id")
    existing = gitoxide_read.chain_tip(path, ref)
    if existing and gitoxide_read.tree_sha(path, existing) != tree:
        raise errors.GitError("snapshot ref already retains a different tree")
    parents = tuple(dict.fromkeys(parents))
    tips = [tree, *parents, *((existing,) if existing else ())]
    helper.run(path, "verify_objects", _NOTHING, tips=[os.fsencode(t) for t in tips])
    if existing:
        return existing
    author = identity or git_read.CommitIdentity()
    who = (os.fsencode(author.name or "agent6"), os.fsencode(author.email or "agent6@localhost"))
    sha = next(
        (
            parent
            for parent in parents
            if gitoxide_read.tree_sha(path, parent) == tree
            and all(
                other == parent or gitoxide_read.is_ancestor(path, other, parent)
                for other in parents
            )
        ),
        "",
    )
    if not sha:
        sha = helper.run(
            path,
            "commit_tree",
            _SHA,
            identity=who,
            tree_rev=os.fsencode(tree),
            parents=[os.fsencode(p) for p in parents],
            message=b"agent6 review snapshot",
        )
    try:
        helper.run(
            path,
            "update_ref",
            _NOTHING,
            identity=who,
            ref_name=os.fsencode(ref),
            new=os.fsencode(sha),
            expected=b"",
        )
    except errors.GitError as exc:
        existing = gitoxide_read.chain_tip(path, ref)
        if existing and gitoxide_read.tree_sha(path, existing) == tree:
            return existing
        raise errors.GitError("could not retain review snapshot ref") from exc
    return sha
