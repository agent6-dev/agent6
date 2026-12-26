# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Commit to a run's chain and merge revisions into chains and branches."""

from __future__ import annotations

import pathlib
from collections.abc import Collection

from agent6 import errors
from agent6.vcs import backend
from agent6.vcs.git import command as git_command
from agent6.vcs.git import commit_data, ref_read, tree_read
from agent6.vcs.git import ops as git_ops
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read


@backend.routed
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
    """Record the worktree's content on the run's commit chain, touching no checkout.

    The tree is staged into a temp index and committed parented on the ref's current
    value: the ref is the chain state, so resume and concurrent runs compose without
    bookkeeping.

    Args:
        path: The repository.
        message: The commit message.
        ref: The chain ref, advanced to the new commit.
        fallback_parent: The parent when the ref does not exist yet, HEAD at run start;
            None makes a root commit in an unborn repo.
        trailers: Trailer lines appended to the message.
        identity: The author and committer overrides.
        also_branch: A visible branch moved with the ref; a checked-out one has its
            index brought forward.
        exclude: Repo-relative paths kept out, each with everything under it: the run's
            `untracked_at_start` and its hidden paths.

    Returns:
        The new sha, or None when the tree equals the parent's.
    """
    parent = ref_read.chain_tip(path, ref) or fallback_parent
    tree = git_read.worktree_tree(path, parent, exclude)
    parent_args: list[str] = []
    if parent is not None:
        if tree_read.tree_sha(path, parent) == tree:
            return None
        parent_args = ["-p", parent]
    full_message = commit_data.full_message(message, trailers, identity)
    # The message holds model text, so it goes on stdin; `-F` keeps the bytes `-m` would complete.
    if full_message and not full_message.endswith("\n"):
        full_message += "\n"
    env = git_policy.identity_env(identity)
    sha = git_command.run(
        path,
        "commit-tree",
        tree,
        *parent_args,
        "-F",
        "-",
        env_extra=env,
        stdin_text=full_message,
    ).stdout.strip()
    git_command.run(path, "update-ref", ref, sha, env_extra=env)
    git_ops._advance_run_branch(path, also_branch, sha, expected=parent, env=env)
    return sha


@backend.routed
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
    """Merge a rev into the chain without touching HEAD, and sync the worktree to it.

    A rev descending from the tip fast-forwards instead of stacking an empty merge.

    Args:
        path: The repository.
        merge_rev: The commit to merge in.
        message: The merge commit's message.
        ref: The chain ref, advanced to the result.
        fallback_parent: The base when the ref does not exist yet.
        identity: The author and committer overrides.
        also_branch: A visible branch moved with the ref.

    Returns:
        The new tip, the old one when it already contained the rev, or None on a
        textual conflict, which leaves the chain and worktree untouched.

    Raises:
        GitError: The ref does not exist and no fallback parent was given.
    """
    merged = git_ops._chain_merge(
        path,
        merge_rev,
        message,
        ref=ref,
        fallback_parent=fallback_parent,
        identity=identity,
        also_branch=also_branch,
        keep_conflicts=False,
    )
    return None if merged is None else merged.sha


@backend.routed
def merge_conflicts(path: pathlib.Path, ours: str, theirs: str) -> tuple[str, ...]:
    """Return the paths git cannot merge between two commits, moving nothing.

    Args:
        path: The repository.
        ours: The commit merged onto.
        theirs: The commit merged in.

    Returns:
        The conflicted paths; empty when the two merge clean.
    """
    return git_ops._merge_tree(path, ours, theirs, merge_base=None).paths


@backend.routed
def chain_merge_with_markers(
    path: pathlib.Path,
    merge_rev: str,
    message: str,
    *,
    ref: str,
    fallback_parent: str | None = None,
    identity: git_read.CommitIdentity | None = None,
    also_branch: str | None = None,
) -> commit_data.ChainMerge:
    """Merge a rev into the chain, committing a conflict's markers for the run to resolve.

    The merge commit's tree is what `git merge` would leave in a worktree: the clean merge
    where it merges, both sides between markers where it does not (one side for a binary or
    a modify/delete, named in the notes). The worktree follows it, so the resumed run's first
    task is the conflicts.

    Args:
        path: The repository.
        merge_rev: The commit to merge in.
        message: The merge commit's message.
        ref: The chain ref, advanced to the result.
        fallback_parent: The base when the ref does not exist yet.
        identity: The author and committer overrides.
        also_branch: A visible branch moved with the ref.

    Returns:
        The tip, whether a merge commit was made and the conflicted paths.

    Raises:
        GitError: The ref does not exist and no fallback parent was given, or the worktree
            holds an edit in a file the merge changes (nothing moves then).
    """
    merged = git_ops._chain_merge(
        path,
        merge_rev,
        message,
        ref=ref,
        fallback_parent=fallback_parent,
        identity=identity,
        also_branch=also_branch,
        keep_conflicts=True,
    )
    assert merged is not None  # a kept conflict is a result, never None
    return merged


@backend.routed
def chain_continue_from(
    path: pathlib.Path,
    head: str,
    message: str,
    *,
    ref: str,
    tip: str,
    identity: git_read.CommitIdentity | None = None,
    also_branch: str | None = None,
) -> str:
    """Make the chain continue from a commit that already holds its merged work.

    Refs only move forward: a tip the commit descends from fast-forwards to it, and any other
    tip gets a commit with the head's tree and both as parents, so the run's earlier commits
    stay reachable. No checkout and no working tree is touched.

    Args:
        path: The repository.
        head: The commit to continue from.
        message: The two-parent commit's message, if one is needed.
        ref: The chain ref, moved to the result.
        tip: The run's merged tip.
        identity: The author and committer overrides.
        also_branch: A visible branch moved with the ref.

    Returns:
        The commit the chain continues from; the tip itself when it already holds the head.
    """
    env = git_policy.identity_env(identity)
    if ref_read.is_ancestor(path, head, tip):
        sha = tip
    elif ref_read.is_ancestor(path, tip, head):
        sha = head
    else:
        sha = git_command.run(
            path,
            "commit-tree",
            f"{head}^{{tree}}",
            "-p",
            tip,
            "-p",
            head,
            "-m",
            commit_data.full_message(message, None, identity),
            env_extra=env,
        ).stdout.strip()
    git_command.run(path, "update-ref", ref, sha, env_extra=env)
    git_ops._advance_run_branch(path, also_branch, sha, expected=tip, env=env)
    return sha


@backend.routed
def holds_content(
    path: pathlib.Path, target: str, rev: str, *, merge_base: str | None = None
) -> bool:
    """Return whether merging a rev into the target would leave its tree unchanged.

    True for a rev the target contains, and for work the target took in by hand (a squash,
    a cherry-pick, a rebase). A later change of the same lines on the target conflicts.

    Args:
        path: The repository.
        target: The commit that may hold the content.
        rev: The commit whose changes are looked for.
        merge_base: The base instead of the one git would find.

    Returns:
        False on a conflict or when the merge would change a file.

    Raises:
        GitError: A commit is missing, or git cannot merge trees.
    """
    merged = git_ops._merged_tree(path, target, rev, merge_base)
    return not merged.conflicted and merged.tree == tree_read.tree_sha(path, target)


@backend.routed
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

    The operator's worktree is never the medium, so a worktree carrying the run's own
    work does not block the merge. When the target is checked out, the index entries
    the merge changed and the operator did not are brought forward.

    Args:
        path: The repository.
        target: The target branch.
        merge_rev: The commit to merge.
        method: "merge" (a two-parent commit), "squash" (a single-parent commit) or
            "ff_only" (the ref moves to the rev).
        message: The merge commit's message.
        identity: The author and committer overrides.
        merge_base: The base instead of the one git would find: a run squash-merged
            earlier is content the target holds under a commit unrelated to the chain.

    Returns:
        The result; a rev the target already contains returns the unchanged tip, and a
        conflict moves nothing and lists the paths.

    Raises:
        GitError: The "ff_only" method cannot fast-forward, or the target moved concurrently.
    """
    ref = f"refs/heads/{target}"
    ours = git_command.run(path, "rev-parse", "--verify", f"{ref}^{{commit}}").stdout.strip()
    theirs = git_command.run(
        path, "rev-parse", "--verify", f"{merge_rev}^{{commit}}"
    ).stdout.strip()
    if ref_read.is_ancestor(path, theirs, ours):
        return commit_data.MergeResult(ours, False, ())
    if method == "ff_only":
        if not ref_read.is_ancestor(path, ours, theirs):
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
    # Compare-and-swap: refuses when the target moved concurrently.
    git_command.run(path, "update-ref", ref, sha, ours, env_extra=git_policy.identity_env(identity))
    return commit_data.MergeResult(
        sha, False, (), git_ops._bring_index_forward(path, target, ours, sha)
    )


@backend.routed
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
    """Make a squash or two-parent merge commit without moving any ref.

    `merge_tasks` chains these commits off the target and moves it once at the end, so
    a conflict in a later range leaves the target unchanged.

    Args:
        path: The repository.
        ours: The target commit.
        theirs: The commit to merge into it.
        method: "squash" (one parent) or "merge" (two parents).
        message: The commit message.
        identity: The author and committer overrides.
        merge_base: The base instead of the one git would find.

    Returns:
        The new commit as `merged_sha`; `ours` when theirs adds nothing to it; or the
        conflict, which lists its paths.
    """
    merged = git_ops._merged_tree(path, ours, theirs, merge_base)
    if merged.conflicted:
        return commit_data.MergeResult("", True, merged.paths)
    tree = merged.tree
    if tree == tree_read.tree_sha(path, ours):
        return commit_data.MergeResult(ours, False, ())  # Same content: no new commit.
    text = message
    trailer = identity.trailer if identity else None
    if trailer and trailer not in text:
        text = f"{text}\n\n{trailer}"
    parent_args = ["-p", ours] if method == "squash" else ["-p", ours, "-p", theirs]
    sha = git_command.run(
        path,
        "commit-tree",
        tree,
        *parent_args,
        "-m",
        text,
        env_extra=git_policy.identity_env(identity),
    ).stdout.strip()
    return commit_data.MergeResult(sha, False, ())
