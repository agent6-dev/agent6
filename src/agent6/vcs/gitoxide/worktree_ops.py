# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twins of `agent6.vcs.git.worktree_ops` manage checkouts, stashes and refs."""

from __future__ import annotations

import os
import pathlib
from collections.abc import Collection

from agent6 import errors, kinds
from agent6.vcs.git import command as git_command
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import ref_read as git_ref_read
from agent6.vcs.gitoxide import helper, ref_read, tree_read
from agent6.vcs.gitoxide import ops as gitoxide_ops
from agent6.vcs.gitoxide import read as gitoxide_read


def stash_tracked_changes(path: pathlib.Path, message: str, paths: Collection[str] = ()) -> None:
    """Stash the tracked files' uncommitted changes; untracked files stay in place."""
    kept: Collection[str] = ()
    if paths:
        tracked = tree_read.tree_paths(path, "HEAD") | set(gitoxide_read.tracked_files(path))
        kept = tracked - set(paths)
    helper.run(
        path,
        "stash_push",
        gitoxide_ops._MAYBE_SHA,
        identity=gitoxide_read.request_identity(path),
        message=os.fsencode(message),
        exclude=[os.fsencode(rel) for rel in sorted(kept)],
    )


def restore_stash(path: pathlib.Path, stash: git_ref_read.StashEntry) -> bool:
    """Return whether the stash applied cleanly by sha; a clean apply drops it."""
    if not helper.run(path, "stash_apply", gitoxide_ops._FLAG, sha=stash.sha):
        return False
    helper.run(
        path,
        "stash_drop",
        gitoxide_ops._FLAG,
        identity=gitoxide_read.request_identity(path),
        sha=stash.sha,
    )
    return True


def exclude_file(path: pathlib.Path) -> pathlib.Path:
    """Return the repository's own exclude file, `info/exclude` under its git dir."""
    return ref_read.git_common_dir(path) / "info" / "exclude"


def exclude_locally(path: pathlib.Path, pattern: str) -> pathlib.Path | None:
    """Return the exclude file once a pattern is added where agent6's git runs; None if held."""
    target = exclude_file(path).absolute()
    return target if git_command.add_line(path, target, pattern) else None


def delete_branch_if_merged(path: pathlib.Path, branch: str) -> bool:
    """Return whether the safe delete removed the branch."""
    try:
        return helper.run(
            path, "delete_branch_if_merged", gitoxide_ops._FLAG, branch=os.fsencode(branch)
        )
    except helper.NoAnswer:
        return False


def create_branch(path: pathlib.Path, name: str, *, start_point: str | None = None) -> None:
    """Create the branch and check it out, or only check it out when it exists."""
    if ref_read.branch_exists(path, name):
        switch_branch(path, name)
        return
    helper.run(
        path,
        "create_branch",
        gitoxide_ops._NOTHING,
        identity=gitoxide_ops._ref_identity(path),
        name=os.fsencode(name),
        start_point=None if start_point is None else os.fsencode(start_point),
    )


def set_ref(path: pathlib.Path, ref: str, sha: str) -> None:
    """Point a ref at a sha with no checkout."""
    gitoxide_ops._update_ref(path, gitoxide_ops._ref_identity(path), ref, sha)


def delete_ref(path: pathlib.Path, ref: str) -> None:
    """Delete the ref; a missing one is a no-op."""
    helper.run(path, "delete_ref", gitoxide_ops._FLAG, ref_name=os.fsencode(ref))


def checkout_detached(path: pathlib.Path, rev: str) -> None:
    """Check out the rev detached, in an agent6-owned clone, never the operator's checkout."""
    helper.run(
        path,
        "checkout_detached",
        gitoxide_ops._NOTHING,
        identity=gitoxide_ops._ref_identity(path),
        rev=os.fsencode(rev),
    )


def add_worktree(path: pathlib.Path, dest: pathlib.Path, sha: str) -> None:
    """Add a linked worktree detached at the sha, a fork's own checkout.

    Args:
        path: The repository.
        dest: Where the worktree goes.
        sha: The commit to check out.

    Raises:
        OperatorError: A record covers the repository, and its git jail confines: git would add
            the worktree in that jail.
        GitError: The repository's git jail cannot open, or the helper failed.
    """
    with git_policy.jail_at(path) as found:
        if found is not None:
            # The model can write the repository's `.git`: a `commondir` or a link there leads
            # the helper's writes out of that jail.
            raise errors.OperatorError(
                f'git.backend = "gitoxide" cannot add a linked worktree of {path}: git writes that'
                f' repository under its sandbox.isolation = "{found.jail.policy.isolation}" jail,'
                ' and the agent6-gitoxide helper runs on the host; set git.backend = "git" to run'
                " git"
            )
    dest.parent.mkdir(parents=True, exist_ok=True)
    helper.run(
        path,
        "add_worktree",
        gitoxide_ops._NOTHING,
        identity=gitoxide_read.request_identity(path),
        dest=dest.absolute(),
        sha=sha,
    )


def remove_worktree(path: pathlib.Path, dest: pathlib.Path) -> bool:
    """Return whether a linked worktree and git's record of it were deleted."""
    return helper.run(path, "remove_worktree", gitoxide_ops._FLAG, dest=dest.resolve())


def add_branch(path: pathlib.Path, name: str, sha: str) -> None:
    """Create a branch at a commit; git refuses a branch that exists."""
    commit = gitoxide_ops._commit_of(path, sha)
    helper.run(
        path,
        "update_refs",
        gitoxide_ops._NOTHING,
        identity=gitoxide_ops._ref_identity(path),
        edits=[
            {"name": os.fsencode(f"refs/heads/{name}"), "new": os.fsencode(commit), "expected": ""}
        ],
        message=f"branch: Created from {sha}".encode(),
    )


def init_repo(path: pathlib.Path) -> None:
    """Initialize a repository at the path, its first branch `main`."""
    helper.run(
        None, "init_repo", gitoxide_ops._NOTHING, path=path.absolute(), default_branch=b"main"
    )


def clone_repo(
    origin: pathlib.Path,
    dest: pathlib.Path,
    *,
    holding: str | None = None,
    copy_objects: bool = True,
) -> None:
    """Clone one local repository into a destination.

    The clone's reflogs take the identity in force in the origin.

    Args:
        origin: The repository to clone.
        dest: Where the clone goes.
        holding: Unused: the helper copies every object file, so the clone holds every
            commit the origin holds.
        copy_objects: Unused: the helper always copies the object files.

    Raises:
        OperatorError: A record covers the origin, and its git jail confines: git would read
            the origin in that jail.
        GitError: The origin's git jail cannot open, or the helper failed.
    """
    del holding, copy_objects
    with git_policy.jail_at(origin) as found:
        if found is not None:
            # The model can write the origin's `.git`: an alternate there reaches any repository.
            raise errors.OperatorError(
                f'git.backend = "gitoxide" cannot clone {origin}: git reads that repository under'
                f' its sandbox.isolation = "{found.jail.policy.isolation}" jail, and the'
                ' agent6-gitoxide helper runs on the host; set git.backend = "git" to run git'
            )
    helper.run(
        None,
        "clone_repo",
        gitoxide_ops._NOTHING,
        identity=gitoxide_ops._ref_identity(origin),
        origin=origin.absolute(),
        dest=dest.absolute(),
        default_branch=b"main",
    )


def copy_shared_objects(repo: pathlib.Path, objects: pathlib.Path) -> git_command.CopiedObjects:
    """Return what `command.copy_shared_objects` copied: a fixed script, which starts no git."""
    return git_command.copy_shared_objects(repo, objects)


def switch_branch(path: pathlib.Path, name: str) -> None:
    """Switch the checkout to an existing branch; refused when local changes would be lost."""
    helper.run(
        path,
        "switch_branch",
        gitoxide_ops._NOTHING,
        identity=gitoxide_ops._ref_identity(path),
        name=os.fsencode(name),
    )


def mirror_session(
    path: pathlib.Path,
    clone: pathlib.Path,
    ref: str | None,
    branch: str | None,
    *,
    sender: kinds.JailPolicy | None,
    head: bool = False,
) -> str:
    """Return why the branch was refused, the session's hidden refs copied before it."""
    if ref is not None:
        space = ref.rsplit("/", 1)[0]
        hidden = f"+HEAD:{ref}" if head else f"+{space}/*:{space}/*"
        gitoxide_ops._fetch_local(path, clone, [hidden], sender=sender)
    if branch and ref_read.branch_exists(clone, branch):
        spec = f"+refs/heads/{branch}:refs/heads/{branch}"
        try:
            gitoxide_ops._fetch_local(path, clone, [spec], sender=sender, update_head_ok=True)
        except errors.GitError as exc:
            return str(exc)
    return ""


def fetch_session_refs(
    path: pathlib.Path, clone: pathlib.Path, session_id: str, *, sender: kinds.JailPolicy
) -> None:
    """Fetch the session's retained refs in one transfer, without forcing an update."""
    refs = ref_read.session_refs(clone, session_id)
    if refs:
        gitoxide_ops._fetch_local(path, clone, [f"{ref}:{ref}" for ref in refs], sender=sender)


def fetch_branch(
    path: pathlib.Path, remote_path: pathlib.Path, refspec: str, *, sender: kinds.JailPolicy | None
) -> None:
    """Fetch a refspec from another repository's path, without adding a remote."""
    gitoxide_ops._fetch_local(path, remote_path, [refspec], sender=sender)
