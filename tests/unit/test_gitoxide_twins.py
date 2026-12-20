# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The gitoxide twins against the built agent6-gitoxide helper; skipped where it is not built."""

from __future__ import annotations

import os
import pathlib
import subprocess

import pytest

from agent6.vcs.git import index_ops, tree_read
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read
from agent6.vcs.gitoxide import helper

pytestmark = pytest.mark.skipif(
    not helper.HELPER.is_file(), reason="the agent6-gitoxide helper is not built"
)

_RAW = b"caf\xe9.txt"


def _git(root: pathlib.Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True).stdout


def test_a_name_that_is_not_utf8_goes_through_status_diff_and_commit_unchanged(
    tmp_path: pathlib.Path,
) -> None:
    """The name decodes with surrogateescape, so each twin hands the helper its own bytes."""
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("a\n", encoding="utf-8")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-qm", "base")
    pathlib.Path(os.fsdecode(tmp_path / os.fsdecode(_RAW))).write_text("x\n", encoding="utf-8")
    name = os.fsdecode(_RAW)
    with git_policy.use(git_policy.GitPolicy(backend="gitoxide")):
        assert git_read.porcelain_entries(tmp_path) == [("??", name)]
        sha = index_ops.commit_paths(tmp_path, "add", (name,))
        assert tree_read.tree_diff_paths(tmp_path, f"{sha}~1", sha) == [name]
        assert tree_read.range_name_status(tmp_path, f"{sha}~1", sha) == (("A", name),)
        assert git_read.porcelain_entries(tmp_path) == []
    assert _git(tmp_path, "ls-tree", "-z", "--name-only", sha).split(b"\0") == [
        b"a.txt",
        _RAW,
        b"",
    ]
