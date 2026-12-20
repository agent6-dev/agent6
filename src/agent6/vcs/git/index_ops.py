# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Stage, commit and restore paths through git's index."""

from __future__ import annotations

import os
import pathlib
import tempfile
from collections.abc import Sequence

from agent6 import errors, terminal
from agent6.vcs import backend
from agent6.vcs.git import command as git_command
from agent6.vcs.git import commit_data
from agent6.vcs.git import ops as git_ops
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read


@backend.routed
def commit_paths(
    path: pathlib.Path,
    message: str,
    paths: tuple[str, ...],
    *,
    trailers: dict[str, str] | None = None,
    identity: git_read.CommitIdentity | None = None,
) -> str:
    """Stage and commit only these repo-relative paths.

    Unrelated staged changes stay staged and uncommitted, so `agent6 init`'s scaffold
    commit never folds the operator's work in.

    Args:
        path: The repository.
        message: The commit message.
        paths: The repo-relative paths to record.
        trailers: Trailer lines appended to the message.
        identity: The author and committer overrides; None uses the repo's config.

    Returns:
        The new HEAD sha.

    Raises:
        GitError: No paths were given, or the paths hold nothing to commit.
    """
    if not paths:
        raise errors.GitError("commit_paths requires at least one path")
    stage_paths(path, paths)
    literal = git_read.LITERAL_PATHSPECS
    # git refuses an empty commit with a status, which runs git inside nested repositories.
    if git_command.run(
        path, "diff", "--cached", "--quiet", "--", *paths, check=False, env_extra=literal
    ).ok:
        raise errors.GitError("nothing to commit: the paths hold no change")
    env_extra = {**(git_policy.identity_env(identity) or {}), **literal}
    full_message = commit_data.full_message(message, trailers, identity)
    git_command.run(
        path, "commit", "--allow-empty", "-m", full_message, "--", *paths, env_extra=env_extra
    )
    return git_command.run(path, "rev-parse", "HEAD").stdout.strip()


def stage_paths(path: pathlib.Path, paths: Sequence[str]) -> None:
    """Stage these repo-relative paths, literally named.

    Args:
        path: The repository.
        paths: The paths to add to the index.
    """
    git_read.add_to_index(path, specs=[f":(literal){rel}" for rel in paths])


@backend.routed
def unstage_paths(path: pathlib.Path, paths: Sequence[str]) -> None:
    """Take these repo-relative paths out of the index; the working tree keeps its content.

    Args:
        path: The repository.
        paths: The paths to restore in the index from HEAD.
    """
    git_command.run(path, "restore", "--staged", "--", *paths, env_extra=git_read.LITERAL_PATHSPECS)


@backend.routed
def restore_worktree_file(path: pathlib.Path, rel: str) -> None:
    """Restore one file's working-tree content from the index, dropping its unstaged edits.

    git removes the file before it runs the file's smudge filter, so the file waits beside
    itself while git restores it, and goes back in place when git fails.

    Args:
        path: The repository root.
        rel: The repo-relative path of a tracked file.

    Raises:
        GitError: The file's filter is marked required and agent6 does not run it, so git
            would delete the file and then fail on the filter; the file could not be moved
            aside; or git failed, and the file is as it was or, when it could not be put
            back, at the name the message gives.
    """
    git_ops._check_required_filters(path, (rel,))
    try:
        aside = set_aside(path / rel)
    except OSError as exc:
        kept = put_back(path, rel, None)
        raise errors.GitError(f"{kept}\nIt could not be moved aside: {reason(exc)}.") from exc
    try:
        git_command.run(
            path, "restore", "--worktree", "--", rel, env_extra=git_read.LITERAL_PATHSPECS
        )
    except errors.GitError as exc:
        kept = put_back(path, rel, aside)
        error = errors.GitError(f"{kept}\n{exc}", safe_message=f"{kept}\n{exc.safe_message}")
        raise error from exc
    except BaseException:
        put_back(path, rel, aside)
        raise
    if aside is not None:
        aside.unlink()


def put_back(root: pathlib.Path, rel: str, aside: pathlib.Path | None) -> str:
    """Return a failed restore's outcome line, after moving the file set aside back in place."""
    name = terminal.printable_name(rel)
    if aside is not None:
        try:
            aside.replace(root / rel)
        except OSError as exc:
            held = terminal.printable_name(str(aside.relative_to(root)))
            return (
                f"{name} was not restored, and could not be put back ({reason(exc)}):"
                f" it is at {held}."
            )
    return f"{name} was not restored and is as it was."


def reason(exc: OSError) -> str:
    """Return the system's words for a failed file operation."""
    return exc.strerror or str(exc)


def set_aside(target: pathlib.Path) -> pathlib.Path | None:
    """Move a file, or a symlink, to a fresh name in its own directory; return that name.

    `mkstemp` creates the name exclusively, so it held nothing; git's restore names only its
    literal path, so it never touches the copy.

    Args:
        target: The file a restore replaces.

    Returns:
        The copy's path; None when no file is there or it is a directory, which git keeps.

    Raises:
        OSError: The directory takes no new name, or the file went away; nothing moved.
    """
    if not target.is_symlink() and (target.is_dir() or not target.exists()):
        return None
    fd, name = tempfile.mkstemp(prefix=".agent6-discard-", dir=target.parent)
    os.close(fd)
    try:
        return target.replace(name)
    except OSError:
        pathlib.Path(name).unlink()
        raise


@backend.routed
def commit_index(
    path: pathlib.Path, message: str, *, identity: git_read.CommitIdentity | None = None
) -> str:
    """Commit what the index holds, nothing more.

    Args:
        path: The repository.
        message: The commit message.
        identity: The author and committer overrides; None uses the repo's config.

    Returns:
        The new HEAD sha.

    Raises:
        GitError: Nothing is staged.
    """
    # git refuses an empty commit with a status, which runs git inside nested repositories.
    if git_command.run(path, "diff", "--cached", "--quiet", check=False).ok:
        raise errors.GitError("nothing is staged")
    git_command.run(
        path, "commit", "--allow-empty", "-m", message, env_extra=git_policy.identity_env(identity)
    )
    return git_command.run(path, "rev-parse", "HEAD").stdout.strip()


@backend.routed
def restore_child_trees(path: pathlib.Path, end: str, index: str) -> None:
    """Put a saved working tree and index over the fresh checkout without moving HEAD."""
    git_command.run(path, "read-tree", "--no-sparse-checkout", "-m", "-u", "HEAD", end)
    git_command.run(path, "read-tree", index or "HEAD")


@backend.routed
def tree_with_paths_from(path: pathlib.Path, tree: str, rev: str, paths: Sequence[str]) -> str:
    """Return a tree equal to `tree` with the given paths taken from a commit.

    A path the commit lacks is dropped. Built in a temp index: HEAD and the shared index
    stay untouched.

    Args:
        path: The repository.
        tree: The tree to start from.
        rev: The commit the paths are taken from.
        paths: The repo-relative paths.

    Returns:
        The tree sha.
    """
    with git_command.temp_root(path, prefix="agent6-tree-") as tmp:
        env = {"GIT_INDEX_FILE": str(tmp / "index")}
        git_command.run(path, "read-tree", tree, env_extra=env)
        if paths:
            specs = (f":(top,literal){p}" for p in paths)
            git_command.run(
                path, "restore", "--staged", f"--source={rev}", "--", *specs, env_extra=env
            )
        return git_command.run(path, "write-tree", env_extra=env).stdout.strip()
