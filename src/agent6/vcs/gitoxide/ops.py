# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twins of `agent6.vcs.git.ops` and shared helpers for gitoxide writes.

The helper takes no identity from a config file, so every request that writes a commit or a
reflog carries the one `verify_git_identity` resolves.
"""

from __future__ import annotations

import os
import pathlib
from collections.abc import Collection, Sequence

import pydantic

from agent6 import errors, kinds
from agent6.vcs.git import commit_data
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read
from agent6.vcs.gitoxide import helper
from agent6.vcs.gitoxide import read as gitoxide_read

_SHA = pydantic.TypeAdapter(helper.Sha)
_MAYBE_SHA = pydantic.TypeAdapter(helper.Sha | None)
_FLAG = pydantic.TypeAdapter(bool)
_NOTHING = pydantic.TypeAdapter(None)
_BYTES = pydantic.TypeAdapter(helper.Bytes)
_BYTES_LIST = pydantic.TypeAdapter(list[helper.Bytes])
_CHAIN = pydantic.TypeAdapter(helper.ChainCommit | None)
_MERGED = pydantic.TypeAdapter(helper.MergedTree)
_FETCHED = pydantic.TypeAdapter(list[helper.NamedId])


type _Who = tuple[bytes, bytes]


def _full_message(
    message: str, trailers: dict[str, str] | None, identity: git_read.CommitIdentity | None
) -> str:
    """Return the message with the identity trailer and any extra trailers appended once."""
    merged = dict(trailers or {})
    if identity is not None and identity.trailer and identity.trailer not in message:
        key, _, value = identity.trailer.partition(": ")
        merged[key] = value
    if not merged:
        return message
    return message + "\n\n" + "\n".join(f"{k}: {v}" for k, v in merged.items())


def _update_ref(
    path: pathlib.Path, who: _Who, ref: str, sha: str, expected: str | None = None
) -> None:
    helper.run(
        path,
        "update_ref",
        _NOTHING,
        identity=who,
        ref_name=os.fsencode(ref),
        new=os.fsencode(sha),
        expected=None if expected is None else os.fsencode(expected),
    )


def _commit_tree(
    path: pathlib.Path, who: _Who, tree: str, parents: Sequence[str], message: str
) -> str:
    return helper.run(
        path,
        "commit_tree",
        _SHA,
        identity=who,
        tree_rev=os.fsencode(tree),
        parents=[os.fsencode(p) for p in parents],
        message=os.fsencode(message),
    )


def _bring_index_forward(
    path: pathlib.Path, target: str, old_tip: str, new_tip: str
) -> tuple[str, ...]:
    """Return the paths whose edits stay after a checked-out branch moves forward."""
    checkout = gitoxide_read.worktree_of_branch(path, target)
    if checkout is None or not checkout.is_dir():
        return ()
    left = helper.run(
        checkout, "bring_forward", _BYTES_LIST, old=os.fsencode(old_tip), new=os.fsencode(new_tip)
    )
    return tuple(os.fsdecode(rel) for rel in left)


def _advance_run_branch(
    path: pathlib.Path, who: _Who, branch: str | None, sha: str, *, expected: str | None
) -> None:
    """Move the run's visible branch to the sha, only from the tip the commit was built on."""
    if not branch:
        return
    ref = f"refs/heads/{branch}"
    current = gitoxide_read.chain_tip(path, ref)
    if current is None:
        _update_ref(path, who, ref, sha)
        return
    if expected is not None and current == expected:
        _update_ref(path, who, ref, sha, expected)
        _bring_index_forward(path, branch, expected, sha)


def _merge_tree(
    path: pathlib.Path, ours: str, theirs: str, merge_base: str | None
) -> commit_data.MergedTree:
    merged = helper.run(
        path,
        "merge_tree",
        _MERGED,
        ours=os.fsencode(ours),
        theirs=os.fsencode(theirs),
        base=None if merge_base is None else os.fsencode(merge_base),
    )
    return commit_data.MergedTree(
        merged.tree,
        merged.conflicted,
        tuple(os.fsdecode(p) for p in merged.paths),
        tuple(n.decode(errors="replace").strip() for n in merged.notes),
    )


def _merged_tree(
    path: pathlib.Path, ours: str, theirs: str, merge_base: str | None
) -> commit_data.MergedTree:
    if gitoxide_read.is_ancestor(path, ours, theirs):
        return commit_data.MergedTree(gitoxide_read.tree_sha(path, theirs), False)
    return _merge_tree(path, ours, theirs, merge_base)


def _commit_of(path: pathlib.Path, rev: str) -> str:
    return helper.run(path, "resolve_commit", _SHA, spec=os.fsencode(rev))


def force_delete_squash_merged_branch(path: pathlib.Path, branch: str) -> bool:
    """Return whether a squash-merged run branch was force-deleted."""
    try:
        return helper.run(path, "force_delete_branch", _FLAG, branch=os.fsencode(branch))
    except helper.NoAnswer:
        return False


def _ref_identity(path: pathlib.Path) -> tuple[bytes, bytes]:
    return gitoxide_read.request_identity(path, git_policy.current_policy().ref_identity)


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
    parent = gitoxide_read.chain_tip(path, ref) or fallback_parent
    who = gitoxide_read.request_identity(path, identity)
    made = helper.run(
        path,
        "chain_commit",
        _CHAIN,
        identity=who,
        ref_name=os.fsencode(ref),
        message=os.fsencode(_full_message(message, trailers, identity)),
        fallback=None if fallback_parent is None else os.fsencode(fallback_parent),
        exclude=[os.fsencode(e) for e in sorted(exclude)],
    )
    if made is None:
        return None
    _advance_run_branch(path, who, also_branch, made.sha, expected=parent)
    return made.sha


def _chain_merge(
    path: pathlib.Path,
    merge_rev: str,
    message: str,
    *,
    ref: str,
    fallback_parent: str | None,
    identity: git_read.CommitIdentity | None,
    also_branch: str | None,
    keep_conflicts: bool,
) -> commit_data.ChainMerge | None:
    ours = gitoxide_read.chain_tip(path, ref) or fallback_parent
    if ours is None:
        raise errors.GitError(f"chain ref {ref} does not exist and no fallback parent was given")
    theirs = _commit_of(path, merge_rev)
    if gitoxide_read.is_ancestor(path, theirs, ours):
        return commit_data.ChainMerge(merge_rev, ours, merged=False)
    who = gitoxide_read.request_identity(path, identity)
    merged = commit_data.MergedTree("", False)
    if gitoxide_read.is_ancestor(path, ours, theirs):
        sha = theirs
    else:
        merged = _merge_tree(path, ours, theirs, merge_base=None)
        if merged.conflicted and not keep_conflicts:
            return None
        text = _full_message(message, None, identity)
        sha = _commit_tree(path, who, merged.tree, [ours, theirs], text)
    sync_worktree(path, ours, sha)
    _update_ref(path, who, ref, sha)
    _advance_run_branch(path, who, also_branch, sha, expected=ours)
    return commit_data.ChainMerge(
        merge_rev, sha, merged=True, conflicts=merged.paths, notes=merged.notes
    )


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
    """Return the chain's sha after a rev merges into it, or None on a conflict."""
    merged = _chain_merge(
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


def merge_conflicts(path: pathlib.Path, ours: str, theirs: str) -> tuple[str, ...]:
    """Return the paths git cannot merge between two commits, moving nothing."""
    return _merge_tree(path, ours, theirs, merge_base=None).paths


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
    """Return a rev's merge into the chain, a conflict's markers committed."""
    merged = _chain_merge(
        path,
        merge_rev,
        message,
        ref=ref,
        fallback_parent=fallback_parent,
        identity=identity,
        also_branch=also_branch,
        keep_conflicts=True,
    )
    assert merged is not None
    return merged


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
    """Return the chain's sha, continued from a commit holding its merged work."""
    who = gitoxide_read.request_identity(path, identity)
    if gitoxide_read.is_ancestor(path, head, tip):
        sha = tip
    elif gitoxide_read.is_ancestor(path, tip, head):
        sha = head
    else:
        text = _full_message(message, None, identity)
        sha = _commit_tree(path, who, f"{head}^{{tree}}", [tip, head], text)
    _update_ref(path, who, ref, sha)
    _advance_run_branch(path, who, also_branch, sha, expected=tip)
    return sha


def sync_worktree(path: pathlib.Path, from_rev: str, to_rev: str) -> None:
    """Move the worktree's files from one tree to another, as git's two-way merge does."""
    helper.run(
        path, "sync_worktree", _NOTHING, from_rev=os.fsencode(from_rev), to_rev=os.fsencode(to_rev)
    )


def _fetch_local(
    path: pathlib.Path,
    source: pathlib.Path,
    refspecs: list[str],
    *,
    sender: kinds.JailPolicy | None,
    update_head_ok: bool = False,
) -> None:
    """Fetch from a repository on this machine, which the helper reads on the host.

    Args:
        path: The repository fetched into.
        source: The repository fetched from.
        refspecs: What to fetch; a refspec with no destination brings objects alone.
        sender: The source's jail policy, as `fetch_branch` takes it.
        update_head_ok: Move a branch that is checked out.

    Raises:
        OperatorError: git would run the sending side under a confining jail: the sender's,
            or with no sender, the git jail of a recorded source.
        GitError: A recorded source's git jail cannot open.
        GitJailMissingError: A record covers the source, and this process set up no jail.
    """
    if sender is None:
        with git_policy.jail_at(source) as found:
            sender = None if found is None else found.jail.policy
    if sender is not None and sender.isolation != "none":
        # The source's `.git` is the model's to write: an alternate there reaches any repository.
        raise errors.OperatorError(
            f'git.backend = "gitoxide" cannot fetch from {source}: git reads that workspace'
            f' under its sandbox.isolation = "{sender.isolation}" jail, and the agent6-gitoxide'
            ' helper runs on the host; set git.backend = "git" to run git'
        )
    helper.run(
        path,
        "fetch_local",
        _FETCHED,
        identity=_ref_identity(path),
        source=source.absolute(),
        refspecs=[os.fsencode(s) for s in refspecs],
        update_head_ok=update_head_ok,
    )


def holds_content(
    path: pathlib.Path, target: str, rev: str, *, merge_base: str | None = None
) -> bool:
    """Return whether merging a rev into the target would leave its tree unchanged."""
    merged = _merged_tree(path, target, rev, merge_base)
    return not merged.conflicted and merged.tree == gitoxide_read.tree_sha(path, target)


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
        target: The target branch.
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
        GitError: `ff_only` and the branch has moved past the rev.
    """
    ref = f"refs/heads/{target}"
    ours = _commit_of(path, ref)
    theirs = _commit_of(path, merge_rev)
    if gitoxide_read.is_ancestor(path, theirs, ours):
        return commit_data.MergeResult(ours, False, ())
    if method == "ff_only":
        if not gitoxide_read.is_ancestor(path, ours, theirs):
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
    _update_ref(path, gitoxide_read.request_identity(path, identity), ref, sha, ours)
    return commit_data.MergeResult(sha, False, (), _bring_index_forward(path, target, ours, sha))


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
    merged = _merged_tree(path, ours, theirs, merge_base)
    if merged.conflicted:
        return commit_data.MergeResult("", True, merged.paths)
    if merged.tree == gitoxide_read.tree_sha(path, ours):
        return commit_data.MergeResult(ours, False, ())
    text = message
    trailer = identity.trailer if identity else None
    if trailer and trailer not in text:
        text = f"{text}\n\n{trailer}"
    parents = [ours] if method == "squash" else [ours, theirs]
    sha = _commit_tree(
        path, gitoxide_read.request_identity(path, identity), merged.tree, parents, text
    )
    return commit_data.MergeResult(sha, False, ())
