# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twins of `agent6.vcs.git.ops`: branches, commits, stashes and merges through the helper.

Each function has the name and signature of the git module's routed function. The helper takes
no identity from a config file, so every request that writes a commit or a reflog carries the
one `verify_git_identity` resolves.
"""

from __future__ import annotations

import os
import pathlib
from collections.abc import Collection, Sequence

import pydantic

from agent6 import errors, kinds
from agent6.vcs.git import ops as git_ops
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
    """Bring a checked-out branch's index and worktree forward after its ref moved.

    Returns:
        The paths whose local edits were left as they were.
    """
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
) -> git_ops.MergedTree:
    merged = helper.run(
        path,
        "merge_tree",
        _MERGED,
        ours=os.fsencode(ours),
        theirs=os.fsencode(theirs),
        base=None if merge_base is None else os.fsencode(merge_base),
    )
    return git_ops.MergedTree(
        merged.tree,
        merged.conflicted,
        tuple(os.fsdecode(p) for p in merged.paths),
        tuple(n.decode(errors="replace").strip() for n in merged.notes),
    )


def _merged_tree(
    path: pathlib.Path, ours: str, theirs: str, merge_base: str | None
) -> git_ops.MergedTree:
    if gitoxide_read.is_ancestor(path, ours, theirs):
        return git_ops.MergedTree(gitoxide_read.tree_sha(path, theirs), False)
    return _merge_tree(path, ours, theirs, merge_base)


def _commit_of(path: pathlib.Path, rev: str) -> str:
    return helper.run(path, "resolve_commit", _SHA, spec=os.fsencode(rev))


def stash_tracked_changes(path: pathlib.Path, message: str, paths: Collection[str] = ()) -> None:
    """Stash the tracked files' uncommitted changes; untracked files stay in place."""
    kept: Collection[str] = ()
    if paths:
        tracked = gitoxide_read.tree_paths(path, "HEAD") | set(gitoxide_read.tracked_files(path))
        kept = tracked - set(paths)
    helper.run(
        path,
        "stash_push",
        _MAYBE_SHA,
        identity=gitoxide_read.request_identity(path),
        message=os.fsencode(message),
        exclude=[os.fsencode(rel) for rel in sorted(kept)],
    )


def restore_stash(path: pathlib.Path, stash: git_read.StashEntry) -> bool:
    """Apply the stash back onto the working tree by sha, dropping it on a clean apply.

    Returns:
        Whether it applied cleanly; a stash that did not stays.
    """
    if not helper.run(path, "stash_apply", _FLAG, sha=stash.sha):
        return False
    helper.run(
        path, "stash_drop", _FLAG, identity=gitoxide_read.request_identity(path), sha=stash.sha
    )
    return True


def exclude_file(path: pathlib.Path) -> pathlib.Path:
    """Return the repository's own exclude file, `info/exclude` under its git dir."""
    return gitoxide_read.git_common_dir(path) / "info" / "exclude"


def delete_branch_if_merged(path: pathlib.Path, branch: str) -> bool:
    """Delete the branch with the safe delete, which git refuses unless it is reachable-merged.

    Returns:
        Whether the branch went.
    """
    try:
        return helper.run(path, "delete_branch_if_merged", _FLAG, branch=os.fsencode(branch))
    except helper.NoAnswer:
        return False


def force_delete_squash_merged_branch(path: pathlib.Path, branch: str) -> bool:
    """Force-delete a squash-merged run branch, the one sanctioned force-delete.

    Returns:
        Whether the branch went.
    """
    try:
        return helper.run(path, "force_delete_branch", _FLAG, branch=os.fsencode(branch))
    except helper.NoAnswer:
        return False


def create_branch(path: pathlib.Path, name: str, *, start_point: str | None = None) -> None:
    """Create the branch and check it out, or only check it out when it exists."""
    if gitoxide_read.branch_exists(path, name):
        switch_branch(path, name)
        return
    helper.run(
        path,
        "create_branch",
        _NOTHING,
        identity=gitoxide_read.request_identity(path),
        name=os.fsencode(name),
        start_point=None if start_point is None else os.fsencode(start_point),
    )


def set_ref(path: pathlib.Path, ref: str, sha: str) -> None:
    """Point a ref at a sha with no checkout."""
    _update_ref(path, gitoxide_read.request_identity(path), ref, sha)


def delete_ref(path: pathlib.Path, ref: str) -> None:
    """Delete the ref; a missing one is a no-op."""
    helper.run(path, "delete_ref", _FLAG, ref_name=os.fsencode(ref))


def checkout_detached(path: pathlib.Path, rev: str) -> None:
    """Check out the rev detached, in an agent6-owned clone, never the operator's checkout."""
    helper.run(
        path,
        "checkout_detached",
        _NOTHING,
        identity=gitoxide_read.request_identity(path),
        rev=os.fsencode(rev),
    )


def add_worktree(path: pathlib.Path, dest: pathlib.Path, sha: str) -> None:
    """Add a linked worktree detached at the sha, a fork's own checkout."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    helper.run(
        path,
        "add_worktree",
        _NOTHING,
        identity=gitoxide_read.request_identity(path),
        dest=dest.absolute(),
        sha=sha,
    )


def remove_worktree(path: pathlib.Path, dest: pathlib.Path) -> bool:
    """Delete a linked worktree of the repository and git's record of it.

    Returns:
        False for a locked or unknown worktree, or one that cannot be removed.
    """
    return helper.run(path, "remove_worktree", _FLAG, dest=dest.resolve())


def add_branch(path: pathlib.Path, name: str, sha: str) -> None:
    """Create a branch at a commit; git refuses a branch that exists."""
    commit = _commit_of(path, sha)
    helper.run(
        path,
        "update_refs",
        _NOTHING,
        identity=gitoxide_read.request_identity(path),
        edits=[
            {"name": os.fsencode(f"refs/heads/{name}"), "new": os.fsencode(commit), "expected": ""}
        ],
        message=f"branch: Created from {sha}".encode(),
    )


def init_repo(path: pathlib.Path) -> None:
    """Initialize a repository at the path, its first branch `main`."""
    helper.run(None, "init_repo", _NOTHING, path=path.absolute(), default_branch=b"main")


def clone_repo(origin: pathlib.Path, dest: pathlib.Path, *, copy_objects: bool = True) -> None:
    """Clone one local repository into a destination; the helper always copies its objects.

    The clone's reflogs take the identity in force in the origin.
    """
    del copy_objects
    helper.run(
        None,
        "clone_repo",
        _NOTHING,
        identity=gitoxide_read.request_identity(origin),
        origin=origin.absolute(),
        dest=dest.absolute(),
        default_branch=b"main",
    )


def commit_paths(
    path: pathlib.Path,
    message: str,
    paths: tuple[str, ...],
    *,
    trailers: dict[str, str] | None = None,
    identity: git_read.CommitIdentity | None = None,
) -> str:
    """Stage and commit only these repo-relative paths.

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
        _SHA,
        identity=gitoxide_read.request_identity(path, identity),
        message=os.fsencode(_full_message(message, trailers, identity)),
        paths=[os.fsencode(p) for p in paths],
    )


def unstage_paths(path: pathlib.Path, paths: Sequence[str]) -> None:
    """Take these repo-relative paths out of the index; the working tree keeps its content."""
    helper.run(path, "unstage_paths", _NOTHING, paths=[os.fsencode(p) for p in paths])


def restore_worktree_file(path: pathlib.Path, rel: str) -> None:
    """Restore one file's working-tree content from the index, dropping its unstaged edits."""
    helper.run(path, "restore_worktree_file", _NOTHING, rel=os.fsencode(rel))


def commit_index(
    path: pathlib.Path, message: str, *, identity: git_read.CommitIdentity | None = None
) -> str:
    """Commit what the index holds, nothing more.

    Returns:
        The new commit's sha.
    """
    return helper.run(
        path,
        "commit_index",
        _SHA,
        identity=gitoxide_read.request_identity(path, identity),
        message=os.fsencode(message),
    )


def switch_branch(path: pathlib.Path, name: str) -> None:
    """Switch the checkout to an existing branch; refused when local changes would be lost."""
    helper.run(
        path,
        "switch_branch",
        _NOTHING,
        identity=gitoxide_read.request_identity(path),
        name=os.fsencode(name),
    )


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

    Returns:
        The new commit's sha, or None when the tree equals the parent's.
    """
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
) -> git_ops.ChainMerge | None:
    ours = gitoxide_read.chain_tip(path, ref) or fallback_parent
    if ours is None:
        raise errors.GitError(f"chain ref {ref} does not exist and no fallback parent was given")
    theirs = _commit_of(path, merge_rev)
    if gitoxide_read.is_ancestor(path, theirs, ours):
        return git_ops.ChainMerge(merge_rev, ours, merged=False)
    who = gitoxide_read.request_identity(path, identity)
    merged = git_ops.MergedTree("", False)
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
    return git_ops.ChainMerge(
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
    """Merge a rev into the chain without touching HEAD, and sync the worktree to it.

    Returns:
        The chain's new sha, or None on a conflict.
    """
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
) -> git_ops.ChainMerge:
    """Merge a rev into the chain, committing a conflict's markers for the run to resolve.

    Returns:
        The merge, its conflicts committed as markers.

    Raises:
        GitError: The chain ref is missing and no fallback parent was given.
    """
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
    """Make the chain continue from a commit that already holds its merged work.

    Returns:
        The chain's new sha.
    """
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


def restore_child_trees(path: pathlib.Path, end: str, index: str) -> None:
    """Put a saved working tree and index over the fresh checkout without moving HEAD."""
    helper.run(
        path,
        "restore_child_trees",
        _NOTHING,
        end=os.fsencode(end),
        index_rev=os.fsencode(index) if index else None,
    )


def sync_worktree(path: pathlib.Path, from_rev: str, to_rev: str) -> None:
    """Move the worktree's files from one tree to another, as git's two-way merge does."""
    helper.run(
        path, "sync_worktree", _NOTHING, from_rev=os.fsencode(from_rev), to_rev=os.fsencode(to_rev)
    )


def tree_with_paths_from(path: pathlib.Path, tree: str, rev: str, paths: Sequence[str]) -> str:
    """Return a tree equal to `tree` with the given paths taken from a commit."""
    return helper.run(
        path,
        "tree_with_paths_from",
        _SHA,
        tree=os.fsencode(tree),
        rev=os.fsencode(rev),
        paths=[os.fsencode(p) for p in paths],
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

    Raises:
        OperatorError: git would run the sending side under a confining jail.
    """
    if sender is not None and sender.isolation != "none":
        # The clone's `.git` is the model's to write: an alternate there reaches any repository.
        raise errors.OperatorError(
            f'git.backend = "gitoxide" cannot fetch from {source}: git reads that workspace'
            f' under its sandbox.isolation = "{sender.isolation}" jail, and the agent6-gitoxide'
            ' helper runs on the host; set git.backend = "git" to run git'
        )
    helper.run(
        path,
        "fetch_local",
        _FETCHED,
        identity=gitoxide_read.request_identity(path),
        source=source.absolute(),
        refspecs=[os.fsencode(s) for s in refspecs],
        update_head_ok=update_head_ok,
    )


def mirror_session(
    path: pathlib.Path,
    clone: pathlib.Path,
    ref: str,
    branch: str | None,
    *,
    sender: kinds.JailPolicy | None,
    head: bool = False,
) -> None:
    """Copy a session's refs from its clone into the repository, as the clone holds them now."""
    space = ref.rsplit("/", 1)[0]
    specs = [f"+HEAD:{ref}"] if head else [f"+{space}/*:{space}/*"]
    if branch and gitoxide_read.branch_exists(clone, branch):
        specs.append(f"+refs/heads/{branch}:refs/heads/{branch}")
    _fetch_local(path, clone, specs, sender=sender, update_head_ok=True)


def fetch_session_refs(
    path: pathlib.Path, clone: pathlib.Path, session_id: str, *, sender: kinds.JailPolicy
) -> None:
    """Fetch the session's retained refs in one transfer, without forcing an update."""
    refs = gitoxide_read.session_refs(clone, session_id)
    if refs:
        _fetch_local(path, clone, [f"{ref}:{ref}" for ref in refs], sender=sender)


def fetch_branch(
    path: pathlib.Path, remote_path: pathlib.Path, refspec: str, *, sender: kinds.JailPolicy | None
) -> None:
    """Fetch a refspec from another repository's path, without adding a remote."""
    _fetch_local(path, remote_path, [refspec], sender=sender)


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
) -> git_ops.MergeResult:
    """Merge a rev into a branch with plumbing only: no checkout, no clean-tree requirement.

    Returns:
        The merge, or the conflicted paths.

    Raises:
        GitError: `ff_only` and the branch has moved past the rev.
    """
    ref = f"refs/heads/{target}"
    ours = _commit_of(path, ref)
    theirs = _commit_of(path, merge_rev)
    if gitoxide_read.is_ancestor(path, theirs, ours):
        return git_ops.MergeResult(ours, False, ())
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
    return git_ops.MergeResult(sha, False, (), _bring_index_forward(path, target, ours, sha))


def merge_commit(
    path: pathlib.Path,
    ours: str,
    theirs: str,
    *,
    method: str,
    message: str,
    identity: git_read.CommitIdentity | None = None,
    merge_base: str | None = None,
) -> git_ops.MergeResult:
    """Make a squash or two-parent merge commit without moving any ref.

    Returns:
        The commit, or the conflicted paths.
    """
    merged = _merged_tree(path, ours, theirs, merge_base)
    if merged.conflicted:
        return git_ops.MergeResult("", True, merged.paths)
    if merged.tree == gitoxide_read.tree_sha(path, ours):
        return git_ops.MergeResult(ours, False, ())
    text = message
    trailer = identity.trailer if identity else None
    if trailer and trailer not in text:
        text = f"{text}\n\n{trailer}"
    parents = [ours] if method == "squash" else [ours, theirs]
    sha = _commit_tree(
        path, gitoxide_read.request_identity(path, identity), merged.tree, parents, text
    )
    return git_ops.MergeResult(sha, False, ())
