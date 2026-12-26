"""Inspect submodule dirt without recursive Git commands or index writes."""

from __future__ import annotations

import dataclasses
import pathlib

from agent6 import errors, path_safety
from agent6.vcs import backend
from agent6.vcs.git import command as git_command
from agent6.vcs.git import policy as git_policy


@backend.routed
def dirty_paths(
    root: pathlib.Path, selected: tuple[str, ...], workspace: path_safety.Workspace
) -> tuple[str, ...]:
    """Find selected submodules with unreviewed worktree content without writing their indexes.

    Each submodule takes two steps, a listing of its drivers and then its status. A jailed command
    that rewrites the submodule's config between them can make the status run a program: in the
    checkout's jail where a `.git` access record covers it, otherwise on the host.

    Args:
        root: The superproject root.
        selected: The repository-relative paths selected for review.
        workspace: The review's hidden-path policy.

    Returns:
        The selected, non-hidden dirty gitlink paths in the superproject.

    Raises:
        GitError: A submodule is symlinked or its status cannot be read.
    """
    selected_names = set(selected)
    pending = [(root, "")]
    dirty: set[str] = set()
    while pending:
        directory, owner = pending.pop()
        if owner in dirty or workspace.is_denied(directory):
            continue
        if owner:
            if directory.resolve() != directory:
                raise errors.GitError("Review cannot inspect a symlinked submodule.")
            if not (directory / ".git").exists():
                continue
            exclusions = [
                f":(top,exclude,icase,literal){'/'.join(denied.parts[len(directory.parts) :])}"
                for denied in sorted(set(workspace.denied))
                if path_safety.path_within(denied, directory)
            ]
            # Each repository needs its own driver overrides, so the runner keeps git's status
            # out of nested repositories and this loop visits each one. The operator's hook and
            # driver opt-ins name the project's repository: a nested one runs under neither.
            nested = dataclasses.replace(
                git_policy.current_policy(), honor_repo_hooks=False, honor_repo_drivers=False
            )
            with git_policy.use(nested):
                changed = git_command.run(
                    directory,
                    "status",
                    "--porcelain",
                    "--untracked-files=normal",
                    "--",
                    ":/",
                    *exclusions,
                    env_extra={"GIT_OPTIONAL_LOCKS": "0"},
                ).stdout
            if changed:
                dirty.add(owner)
                continue
        for entry in git_command.nul_fields(directory, "ls-files", "--stage", "-z"):
            if not entry.startswith("160000 "):
                continue
            name = entry.partition("\t")[2]
            if (owner or name in selected_names) and (directory / name).is_dir():
                pending.append((directory / name, owner or name))
    return tuple(sorted(dirty))
