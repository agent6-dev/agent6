# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Read HEAD and worktree status and check workspace pack exclusions."""

from __future__ import annotations

import dataclasses
import os
import pathlib
from collections.abc import Collection

from agent6 import errors, paths
from agent6.vcs import backend
from agent6.vcs.git import command as git_command
from agent6.vcs.git import read as git_read


@dataclasses.dataclass(frozen=True, slots=True)
class GitStatus:
    """The worktree against HEAD.

    Attributes:
        branch: The checked-out branch; "" when HEAD is detached.
        head_sha: HEAD's sha; "" on an unborn branch.
        is_clean: No tracked file is modified and no untracked file exists outside the
            caller's exclude set.
        untracked_count: Untracked files outside the exclude set.
        modified_count: Tracked files with uncommitted changes, the operator's work a
            start gate reads.
    """

    branch: str
    head_sha: str
    is_clean: bool
    untracked_count: int
    modified_count: int


def pack_exclusion_error(path: pathlib.Path) -> str | None:
    """Check that a workspace pack is untracked and its manifest would be ignored.

    Args:
        path: The project root.

    Returns:
        The refusal with the tracking or ignore-rule correction, or None.

    Raises:
        GitError: Git cannot inspect the repository.
    """
    if git_read.tracked_under(path, ".agent6"):
        return f"{path / '.agent6'}: tracked paths must be removed from git's index before packing."
    if not pack_is_ignored(path):
        return (
            f"{path / '.agent6/pack.json'} is not ignored: a rule un-ignores it (such as"
            " !.agent6/ in a .gitignore). `git check-ignore -v --no-index .agent6/pack.json`"
            " names the rule; remove it to pack."
        )
    return None


def pack_is_ignored(path: pathlib.Path) -> bool:
    """Return whether git would ignore a workspace pack's manifest.

    Args:
        path: The project root.

    Returns:
        Git's decision over every ignore source: `.gitignore` files, the repository's own
        exclude file and the user's global one.

    Raises:
        GitError: Git cannot inspect the repository.
    """
    return git_read.is_ignored(path, ".agent6/pack.json")


@backend.routed
def is_shallow(path: pathlib.Path) -> bool:
    """Return whether the repository's history is cut short, as a shallow clone's is."""
    return git_command.run(path, "rev-parse", "--is-shallow-repository").stdout.strip() == "true"


@backend.routed
def paths_dirty(path: pathlib.Path, rel_paths: tuple[str, ...]) -> bool:
    """Return whether a path-limited commit of these paths would record something.

    Args:
        path: The repository.
        rel_paths: Repo-relative paths.

    Returns:
        True when any path is untracked, modified or staged; dirt elsewhere is ignored.

    Raises:
        GitError: git could not read the paths.
    """
    if not rel_paths:
        return False
    res = git_command.run(
        path, "status", "--porcelain", "--", *rel_paths, env_extra=git_read.LITERAL_PATHSPECS
    )
    return bool(res.stdout.strip())


def modified_paths(path: pathlib.Path) -> list[str]:
    """Return the tracked files with uncommitted changes; untracked ones are never listed."""
    return [rel for code, rel in git_read.porcelain_entries(path) if code != "??"]


def hidden_in_repo(path: pathlib.Path, hide: Collection[str]) -> frozenset[str]:
    """Return hidden paths inside the repository, including workspace packs, repo-relative.

    Args:
        path: Any directory of the repository.
        hide: The entries, absolute paths.

    Returns:
        The repo-relative paths; an entry outside the repository, or the repository itself,
        is left out.
    """
    root = pathlib.Path(os.path.realpath(git_read.toplevel(path) or path))
    inside: set[str] = set()
    for entry in paths.hidden_paths(pathlib.Path(p) for p in hide):
        real = pathlib.Path(os.path.realpath(entry))
        if real != root and real.is_relative_to(root):
            inside.add(real.relative_to(root).as_posix())
    return frozenset(inside)


def untracked_paths(path: pathlib.Path) -> frozenset[str]:
    """Return every untracked, non-ignored file, repo-relative.

    Taken once at run start as `untracked_at_start`: those files are the operator's,
    so chain commits and dirty checks leave them out.

    Args:
        path: The repository.

    Returns:
        The paths; empty outside a repo.
    """
    return frozenset(rel for code, rel in git_read.porcelain_entries(path) if code == "??")


@backend.routed
def head_commit(path: pathlib.Path) -> tuple[str, str]:
    """Return HEAD's sha and branch, reading no file of the worktree.

    Args:
        path: The repository.

    Returns:
        The sha, "" on an unborn branch, and the branch, "" on a detached HEAD.

    Raises:
        GitError: git could not read HEAD, or HEAD names a commit git cannot read.
    """
    # `branch --show-current` names an unborn branch and prints nothing on a detached HEAD.
    branch = git_command.run(path, "branch", "--show-current").stdout.strip()
    args = ("rev-parse", "--verify", "--quiet", "HEAD^{commit}")
    res = git_command.run(path, *args, check=False)
    # `--verify --quiet` exits 1, silently, when HEAD names no commit or one git cannot read.
    if res.returncode not in (0, 1):
        error = git_command.failure(
            args, res.returncode, res.stdout, res.stderr, argv=res.argv, cwd=path
        )
        raise error
    if res.ok:
        return res.stdout.strip(), branch
    # Unpeeled, HEAD verifies when its ref exists, whatever the object it names.
    unpeeled = ("rev-parse", "--verify", "--quiet", "HEAD")
    named = git_command.run(path, *unpeeled, check=False)
    if named.returncode == 1:
        return "", branch
    error = (
        errors.GitError(f"HEAD names {named.stdout.strip()}, which git cannot read as a commit")
        if named.ok
        else git_command.failure(
            unpeeled, named.returncode, named.stdout, named.stderr, argv=named.argv, cwd=path
        )
    )
    raise error


def status(path: pathlib.Path, *, exclude: Collection[str] = ()) -> GitStatus:
    """Return the worktree's status against HEAD.

    Args:
        path: The repository.
        exclude: Repo-relative paths not counted, untracked or changed, each with everything
            under it: a run's `untracked_at_start` and its hidden paths.

    Returns:
        The status.

    Raises:
        GitError: The path is not a git repository, or git could not read the worktree.
    """
    if not git_read.is_git_repo(path):
        raise errors.GitError(f"Not a git repository: {path}")
    head_sha, branch = head_commit(path)
    untracked = 0
    modified = 0
    for code, rel in git_read.porcelain_entries(path):
        if git_read.excluded(rel, exclude):
            continue
        if code == "??":
            untracked += 1
        else:
            modified += 1
    return GitStatus(
        branch=branch,
        head_sha=head_sha,
        is_clean=(untracked == 0 and modified == 0),
        untracked_count=untracked,
        modified_count=modified,
    )
