# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twin of `agent6.vcs.git.grep`: a fixed-string search of one revision through the helper."""

from __future__ import annotations

import os
import pathlib

import pydantic

from agent6.vcs.git import grep as git_grep
from agent6.vcs.git import history as git_history
from agent6.vcs.gitoxide import helper

_SEARCH = pydantic.TypeAdapter(helper.Search)


def search(repo: pathlib.Path, rev: str, pattern: str) -> tuple[list[git_grep.Hit], bool]:
    """Search nonbinary files of a commit or the working tree; the helper applies the limits.

    Returns:
        Complete hits and whether a limit cut the search.
    """
    found = helper.run(
        repo,
        "search",
        _SEARCH,
        rev=None if rev == git_history.WORKTREE else os.fsencode(rev),
        pattern=os.fsencode(pattern),
    )
    hits = [
        git_grep.Hit(
            os.fsdecode(h.path), h.line, h.text.removesuffix(b"\r").decode(errors="replace")
        )
        for h in found.hits
    ]
    return hits, found.truncated
