# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A linked worktree that git alone made, and what every start there says of a write grant."""

from __future__ import annotations

import pathlib

from tests import child_env


def full(_requested: str, _env: object) -> str:
    """Resolve full isolation for a start that must refuse before opening a jail."""
    return "full"


def linked_worktree(base: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Make the repository `shop` and its linked worktree `one` with a folder `src`; return both."""
    repo, checkout = base.resolve() / "shop", base.resolve() / "one"
    child_env.init_repo(repo)
    child_env.git(repo, "worktree", "add", "-q", "--detach", str(checkout))
    (checkout / "src").mkdir()
    return repo, checkout


def refused(entry: pathlib.Path, git_dir: pathlib.Path) -> str:
    """Return the refusal of a `sandbox.extra_write_paths` entry at or in the git dir."""
    return (
        f"sandbox.extra_write_paths entry {entry} lies inside the repository git dir {git_dir},"
        " which commands in a linked worktree must not write; remove the entry, or run from the"
        " repository itself."
    )


def covered(repo: pathlib.Path, protect: str = "auto") -> str:
    """Return the refusal at `full` of a grant of the repository, not its git dir alone."""
    return (
        f"sandbox.protect_git = '{protect}' requires a repository that commands cannot write, but"
        f" sandbox.extra_write_paths entry {repo} covers {repo}, the repository of this session's"
        f" checkout. Grant the folders below {repo} that commands write, or set sandbox.protect_git"
        " = 'off' to let commands write .git."
    )
