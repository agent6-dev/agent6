# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twin of `agent6.vcs.git.grep`: a fixed-string search of one revision through the helper."""

from __future__ import annotations

import os
import pathlib

import pydantic

from agent6.vcs import backend
from agent6.vcs.git import grep as git_grep
from agent6.vcs.git import history as git_history
from agent6.vcs.gitoxide import helper

_SEARCH = pydantic.TypeAdapter(helper.Search)


def search(
    repo: pathlib.Path, rev: str, pattern: str, *, regex: bool = False
) -> tuple[list[git_grep.Hit], bool]:
    """Return the hits of a fixed-string search of a commit or the working tree.

    Args:
        repo: The checkout directory.
        rev: A verified commit SHA or WORKTREE.
        pattern: The operator's single line of literal text.
        regex: Refused: the helper matches literal text only.

    Returns:
        The hits and whether a limit cut the search.

    Raises:
        OperatorError: `regex` is set.
    """
    if regex:
        error = backend.lacks_patterns("gitoxide")
        raise error
    found = helper.run(
        repo,
        "search",
        _SEARCH,
        rev=None if rev == git_history.WORKTREE else os.fsencode(rev),
        pattern=os.fsencode(pattern),
    )
    hits: list[git_grep.Hit] = []
    for h in found.hits:
        text = h.text.removesuffix(b"\r").decode(errors="replace")
        cut = git_grep.excerpt(text, max(0, text.find(pattern)))
        hits.append(git_grep.Hit(os.fsdecode(h.path), h.line, cut))
    return hits, found.truncated
