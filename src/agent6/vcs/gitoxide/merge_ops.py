# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twins of `agent6.vcs.git.merge_ops` run chain commits and merges through the helper."""

from __future__ import annotations

import os
import pathlib
from collections.abc import Collection

from agent6 import errors
from agent6.vcs.git import commit_data
from agent6.vcs.git import read as git_read
from agent6.vcs.git import ref_read as git_ref_read
from agent6.vcs.gitoxide import helper, ref_read, tree_read
from agent6.vcs.gitoxide import ops as gitoxide_ops
from agent6.vcs.gitoxide import read as gitoxide_read


def chain_commit(
    path: pathlib.Path,
    message: str,
    *,
    ref: str,
    fallback_parent: str | None,
    trailers: dict[str, str] | None = None,
    identity: git_read.CommitIdentity | None = None,
    also_branch: str | None = None,
    exclude: Collection[str] = (),
) -> str | None:
    """Return the chain's commit of the worktree, or None when the parent holds its tree."""
    parent = ref_read.chain_tip(path, ref) or fallback_parent
    who = gitoxide_read.request_identity(path, identity)
    made = helper.run(
        path,
        "chain_commit",
        gitoxide_ops._CHAIN,
        identity=who,
        ref_name=os.fsencode(ref),
        message=os.fsencode(gitoxide_ops._full_message(message, trailers, identity)),
        fallback=None if fallback_parent is None else os.fsencode(fallback_parent),
        exclude=[os.fsencode(e) for e in sorted(exclude)],
    )
    if made is None:
        return None
    gitoxide_ops._advance_run_branch(path, who, also_branch, made.sha, expected=parent)
    return made.sha


def chain_merge(
    path: pathlib.Path,
    merge_rev: str,
    message: str,
    *,
    ref: str,
    fallback_parent: str | None = None,
    identity: git_read.CommitIdentity | None = None,
    also_branch: str | None = None,
) -> str | None:
    """Return the chain's sha after a rev merges into it, or None on a conflict.

    Args:
        path: The repository.
        merge_rev: The commit to merge in.
        message: The merge commit's message.
        ref: The chain ref, advanced to the result.
        fallback_parent: The base when the ref does not exist yet.
        identity: The author and committer overrides.
        also_branch: A visible branch moved with the ref.

    Returns:
        The new tip, the old one when it already contained the rev, or None on a conflict.

    Raises:
        GitError: The ref does not exist and no fallback parent was given.
    """
    ours = ref_read.chain_tip(path, ref) or fallback_parent
    if ours is None:
        raise errors.GitError(f"chain ref {ref} does not exist and no fallback parent was given")
    merged = gitoxide_ops._merge_onto(
        path, ours, merge_rev, message, identity=identity, keep_conflicts=False
    )
    if merged is None:
        return None
    if merged.merged:
        gitoxide_ops.sync_worktree(path, ours, merged.sha)
        chain_move(path, merged.sha, ref=ref, tip=ours, identity=identity, also_branch=also_branch)
    return merged.sha


def merge_conflicts(path: pathlib.Path, ours: str, theirs: str) -> tuple[str, ...]:
    """Return the paths git cannot merge between two commits, moving nothing."""
    return gitoxide_ops._merge_tree(path, ours, theirs, merge_base=None).paths


def chain_merge_with_markers(
    path: pathlib.Path,
    parent: str,
    merge_rev: str,
    message: str,
    *,
    identity: git_read.CommitIdentity | None = None,
) -> commit_data.ChainMerge:
    """Return a rev's merge onto a chain's commit, a conflict's markers committed."""
    merged = gitoxide_ops._merge_onto(
        path, parent, merge_rev, message, identity=identity, keep_conflicts=True
    )
    assert merged is not None
    return merged


def chain_continue_from(
    path: pathlib.Path,
    head: str,
    message: str,
    *,
    tip: str,
    identity: git_read.CommitIdentity | None = None,
) -> str:
    """Return the commit a chain continues from once a commit holds its merged work."""
    if ref_read.is_ancestor(path, head, tip):
        return tip
    if ref_read.is_ancestor(path, tip, head):
        return head
    who = gitoxide_read.request_identity(path, identity)
    text = gitoxide_ops._full_message(message, None, identity)
    return gitoxide_ops._commit_tree(path, who, f"{head}^{{tree}}", [tip, head], text)


def chain_move(
    path: pathlib.Path,
    sha: str,
    *,
    ref: str,
    tip: str,
    identity: git_read.CommitIdentity | None = None,
    also_branch: str | None = None,
) -> None:
    """Move the chain, and the visible branch still at the tip, to a commit made on that tip."""
    who = gitoxide_read.request_identity(path, identity)
    gitoxide_ops._update_ref(path, who, ref, sha)
    gitoxide_ops._advance_run_branch(path, who, also_branch, sha, expected=tip)


def holds_content(
    path: pathlib.Path, target: str, rev: str, *, merge_base: str | None = None
) -> bool:
    """Return whether merging a rev into the target would leave its tree unchanged."""
    merged = gitoxide_ops._merged_tree(path, target, rev, merge_base)
    return not merged.conflicted and merged.tree == tree_read.tree_sha(path, target)


def merged_tree(
    path: pathlib.Path, ours: str, theirs: str, *, merge_base: str | None = None
) -> commit_data.MergedTree:
    """Return the tree that merging a commit gives, making no commit and moving nothing."""
    if ours and ref_read.chain_tip(path, ours) is None:
        # The helper merges two commits, so one that no ref holds stands for the tree.
        who = gitoxide_read.request_identity(path)
        ours = gitoxide_ops._commit_tree(path, who, ours, [], "")
    return gitoxide_ops._merged_tree(path, ours, theirs, merge_base)


def plumb_merge(
    path: pathlib.Path,
    target: str,
    merge_rev: str,
    *,
    method: str,
    message: str | None = None,
    identity: git_read.CommitIdentity | None = None,
    merge_base: str | None = None,
) -> commit_data.MergeResult:
    """Merge a rev into a branch with plumbing only: no checkout, no clean-tree requirement.

    Args:
        path: The repository.
        target: The target branch; the merge creates one with no commit that a checkout is on.
        merge_rev: The commit to merge.
        method: "merge" (a two-parent commit), "squash" (a single-parent commit) or
            "ff_only" (the ref moves to the rev).
        message: The merge commit's message.
        identity: The author and committer overrides.
        merge_base: The base instead of the one git would find: a run squash-merged
            earlier is content the target holds under a commit unrelated to the chain.

    Returns:
        The merge, or the conflicted paths.

    Raises:
        GitError: The target does not exist, or `ff_only` and it has moved past the rev.
    """
    ours = git_ref_read.target_tip(path, target)
    if ours is None:
        raise errors.GitError(f"branch {target!r} does not exist")
    theirs = gitoxide_ops._commit_of(path, merge_rev)
    if ours and ref_read.is_ancestor(path, theirs, ours):
        return commit_data.MergeResult(ours, False, ())
    if method == "ff_only":
        if ours and not ref_read.is_ancestor(path, ours, theirs):
            raise errors.GitError(
                f"{target!r} has moved; a fast-forward to {merge_rev!r} is impossible"
            )
        sha = theirs
    else:
        made = merge_commit(
            path,
            ours,
            theirs,
            method=method,
            message=message or f"Merge {merge_rev}",
            identity=identity,
            merge_base=merge_base,
        )
        if made.conflicted or made.merged_sha == ours:
            return made
        sha = made.merged_sha
    who = gitoxide_read.request_identity(path, identity)
    gitoxide_ops._update_ref(path, who, f"refs/heads/{target}", sha, ours)
    # The helper compares two commits, so one that no ref holds stands for the empty tree.
    old = ours or gitoxide_ops._commit_tree(path, who, tree_read.empty_tree(path), [], "")
    return commit_data.MergeResult(
        sha, False, (), gitoxide_ops._bring_index_forward(path, target, old, sha)
    )


def merge_commit(
    path: pathlib.Path,
    ours: str,
    theirs: str,
    *,
    method: str,
    message: str,
    identity: git_read.CommitIdentity | None = None,
    merge_base: str | None = None,
) -> commit_data.MergeResult:
    """Return a squash or two-parent merge commit made without moving a ref."""
    merged = gitoxide_ops._merged_tree(path, ours, theirs, merge_base)
    if merged.conflicted:
        return commit_data.MergeResult("", True, merged.paths)
    if merged.tree == (tree_read.tree_sha(path, ours) if ours else tree_read.empty_tree(path)):
        return commit_data.MergeResult(ours, False, ())
    text = message
    trailer = identity.trailer if identity else None
    if trailer and trailer not in text:
        text = f"{text}\n\n{trailer}"
    parents = [p for p in (ours, theirs if method == "merge" else "") if p]
    sha = gitoxide_ops._commit_tree(
        path, gitoxide_read.request_identity(path, identity), merged.tree, parents, text
    )
    return commit_data.MergeResult(sha, False, ())
