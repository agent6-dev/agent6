# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The built agent6-gitoxide helper's answers against git's; skipped where it is not built."""

from __future__ import annotations

import itertools
import os
import pathlib
import subprocess

import pydantic
import pytest

from agent6.vcs.gitoxide import helper

pytestmark = pytest.mark.skipif(
    not helper.HELPER.is_file(), reason="the agent6-gitoxide helper is not built"
)

_LOG = pydantic.TypeAdapter(list[helper.Commit])


def _git(root: pathlib.Path, *args: str, env: dict[str, str] | None = None) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        env={**os.environ, **(env or {})},
        check=True,
        capture_output=True,
        text=True,
    ).stdout


@pytest.fixture
def same_second(tmp_path: pathlib.Path) -> pathlib.Path:
    """A merge of a side branch, every commit made in the same second, and an annotated tag."""
    second = {"GIT_AUTHOR_DATE": "1700000000 +0000", "GIT_COMMITTER_DATE": "1700000000 +0000"}

    def git(*args: str) -> str:
        return _git(tmp_path, *args, env=second)

    git("init", "-q", "-b", "main")
    (tmp_path / "a.txt").write_text("a\n", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-qm", "first")
    git("tag", "-a", "v1", "-m", "v1")
    git("switch", "-qc", "side")
    (tmp_path / "s.txt").write_text("s\n", encoding="utf-8")
    git("add", "s.txt")
    git("commit", "-qm", "side")
    git("switch", "-q", "main")
    (tmp_path / "a.txt").write_text("b\n", encoding="utf-8")
    git("commit", "-qam", "second")
    git("merge", "-q", "--no-ff", "-m", "merge side", "side")
    return tmp_path


@pytest.mark.parametrize("topo", [False, True], ids=["date", "topo"])
def test_a_log_hides_a_tip_its_hidden_side_reaches_in_the_same_second(
    same_second: pathlib.Path, topo: bool
) -> None:
    """The walk stopped once no shown commit was queued, so a popped tip stayed shown."""
    revs = ["main", "main~1", "main~2", "side", "v1"]
    order = ["--topo-order"] if topo else []
    for shown, hidden in itertools.permutations(revs, 2):
        rows = helper.run(
            same_second, "log", _LOG, tips=[shown.encode()], hidden=[hidden.encode()], topo=topo
        )
        want = _git(same_second, "rev-list", *order, shown, "--not", hidden).split()
        assert [row.sha for row in rows] == want, (shown, hidden)
