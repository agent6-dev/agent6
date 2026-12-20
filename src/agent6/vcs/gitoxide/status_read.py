# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twins of `agent6.vcs.git.status_read` read repository status through the helper."""

from __future__ import annotations

import os
import pathlib

from agent6.vcs.git import read as git_read
from agent6.vcs.gitoxide import helper
from agent6.vcs.gitoxide import read as gitoxide_read


def is_shallow(path: pathlib.Path) -> bool:
    """Return whether the repository's history is cut short, as a shallow clone's is."""
    return helper.run(path, "is_shallow", gitoxide_read._FLAG)


def paths_dirty(path: pathlib.Path, rel_paths: tuple[str, ...]) -> bool:
    """Return whether a path-limited commit of these paths would record something."""
    if not rel_paths:
        return False
    named = {p.rstrip("/") for p in rel_paths}
    return any(
        git_read.excluded(code_path, named)
        for _, code_path in gitoxide_read.porcelain_entries(path)
    )


def head_commit(path: pathlib.Path) -> tuple[str, str]:
    """Return HEAD's sha and branch, reading no file of the worktree."""
    head = helper.run(path, "head", gitoxide_read._HEAD)
    referent = os.fsdecode(head.referent) if head.referent is not None else ""
    return head.sha or "", referent.removeprefix("refs/heads/")
