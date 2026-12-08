# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A revision handed to a diff read is never an option to git.

`git diff --output=<file>` writes a file, so a revision string that starts with `-` would
write wherever it names; `--end-of-options` makes git read it as a revision and refuse it.
"""

from __future__ import annotations

import pathlib
import subprocess
from collections.abc import Callable

import pytest

from agent6 import errors
from agent6.vcs.git import read as git_read

_READS: dict[str, Callable[[pathlib.Path, str], str]] = {
    "revision_diff": git_read.revision_diff,
    "diff_range": lambda repo, revision: git_read.diff_range(repo, revision, "HEAD"),
}


@pytest.mark.parametrize("read", sorted(_READS))
def test_an_option_shaped_revision_is_refused_and_writes_nothing(
    tmp_path: pathlib.Path, read: str
) -> None:
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-qb", "main", str(repo)], check=True)
    (repo / "f.txt").write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    identity = ["-c", "user.name=x", "-c", "user.email=x@y.z"]
    subprocess.run(["git", "-C", str(repo), *identity, "commit", "-qm", "a"], check=True)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(errors.GitError):
        _READS[read](repo, f"--output={out / 'diff'}")
    assert list(out.iterdir()) == []
