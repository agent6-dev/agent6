"""Read the commit relationships used by reversal guidance."""

from __future__ import annotations

import pathlib
import re

from agent6 import errors
from agent6.vcs import backend
from agent6.vcs.git import command as git_command


def parents(root: pathlib.Path, commit: str) -> tuple[str, ...]:
    """Return a recorded commit's parents, refusing names and missing objects.

    Args:
        root: The repository.
        commit: A full recorded object id.

    Returns:
        Parent ids in git's recorded order.

    Raises:
        GitError: The id is invalid or its commit cannot be read.
    """
    if not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", commit):
        raise errors.GitError("invalid recorded commit id")
    return commit_parents(root, commit)


@backend.routed
def commit_parents(root: pathlib.Path, commit: str) -> tuple[str, ...]:
    """Return a commit's parents as git recorded them.

    Args:
        root: The repository.
        commit: A full object id.

    Returns:
        Parent ids in git's recorded order.

    Raises:
        GitError: The commit cannot be read.
    """
    result = git_command.run(root, "show", "-s", "--format=%P", f"{commit}^{{commit}}", "--")
    return tuple(result.stdout.strip().split())


@backend.routed
def merged_commits(root: pathlib.Path, before: str, after: str) -> tuple[str, ...]:
    """Return the commits the merge added, children before parents.

    Args:
        root: The repository.
        before: The validated starting commit; "" for a target that had no commit, which
            lists every commit of `after`.
        after: The validated ending commit.

    Returns:
        Commits to consider from newest to oldest.
    """
    span = f"{before}..{after}" if before else after
    result = git_command.run(root, "rev-list", "--topo-order", span, "--")
    return tuple(result.stdout.split())
