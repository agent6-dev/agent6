# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twin of `agent6.vcs.review_submodules`: submodule dirt through the helper."""

from __future__ import annotations

import os
import pathlib

import pydantic

from agent6 import errors, path_safety
from agent6.vcs.gitoxide import helper
from agent6.vcs.gitoxide import read as gitoxide_read

_SUBMODULE = pydantic.TypeAdapter(helper.SubmoduleStatus)


def _changed(
    root: pathlib.Path, directory: pathlib.Path, workspace: path_safety.Workspace
) -> tuple[bool, list[str]]:
    """Return whether a nested repository changes a path that is not hidden, and its gitlinks."""
    rel = directory.relative_to(root)
    status = helper.run(root, "submodule_status", _SUBMODULE, rel=os.fsencode(rel.as_posix()))
    hidden = [d for d in set(workspace.denied) if path_safety.path_within(d, directory)]
    rows = [
        row
        for row in status.rows
        if not any(path_safety.path_within(directory / os.fsdecode(row.path), d) for d in hidden)
    ]
    return bool(rows), [os.fsdecode(link) for link in status.gitlinks]


def dirty_paths(
    root: pathlib.Path, selected: tuple[str, ...], workspace: path_safety.Workspace
) -> tuple[str, ...]:
    """Find selected submodules with unreviewed worktree content without writing their indexes.

    Args:
        root: The superproject root.
        selected: The repository-relative paths selected for review.
        workspace: The review's hidden-path policy.

    Returns:
        The selected, non-hidden dirty gitlink paths in the superproject.

    Raises:
        GitError: A submodule is symlinked.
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
            changed, links = _changed(root, directory, workspace)
            if changed:
                dirty.add(owner)
                continue
        else:
            links = list(gitoxide_read.gitlinks(root))
        for name in links:
            if (owner or name in selected_names) and (directory / name).is_dir():
                pending.append((directory / name, owner or name))
    return tuple(sorted(dirty))
