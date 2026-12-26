# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twins of `agent6.vcs.commit_graph`: commit relationships through the helper."""

from __future__ import annotations

import os
import pathlib

import pydantic

from agent6.vcs.gitoxide import helper

_COMMIT = pydantic.TypeAdapter(helper.Commit)
_LOG = pydantic.TypeAdapter(list[helper.Commit])


def commit_parents(root: pathlib.Path, commit: str) -> tuple[str, ...]:
    """Return a commit's parents as git recorded them."""
    return tuple(helper.run(root, "commit_info", _COMMIT, rev=os.fsencode(commit)).parents)


def merged_commits(root: pathlib.Path, before: str, after: str) -> tuple[str, ...]:
    """Return the commits the merge added, children before parents."""
    commits = helper.run(
        root,
        "log",
        _LOG,
        tips=[os.fsencode(after)],
        hidden=[os.fsencode(before)] if before else [],
        topo=True,
    )
    return tuple(c.sha for c in commits)
