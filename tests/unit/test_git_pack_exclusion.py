# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`pack_exclusion_error` refuses a tracked or un-ignored workspace pack."""

from __future__ import annotations

import pathlib
import subprocess

from agent6.vcs.git import status_read


def _repo(path: pathlib.Path) -> pathlib.Path:
    subprocess.run(["git", "init", "-qb", "main", str(path)], check=True)
    (path / ".agent6").mkdir()
    (path / ".agent6" / "pack.json").write_text("{}\n", encoding="utf-8")
    return path


def test_an_excluded_untracked_pack_passes(tmp_path: pathlib.Path) -> None:
    repo = _repo(tmp_path)
    (repo / ".git" / "info" / "exclude").write_text(".agent6/\n", encoding="utf-8")
    assert status_read.pack_exclusion_error(repo) is None


def test_a_tracked_pack_is_refused_before_the_ignore_rules_are_read(tmp_path: pathlib.Path) -> None:
    """The index check runs first: a tracked `.agent6/` is refused even where it is ignored."""
    repo = _repo(tmp_path)
    subprocess.run(["git", "add", ".agent6/pack.json"], cwd=repo, check=True)
    (repo / ".git" / "info" / "exclude").write_text(".agent6/\n", encoding="utf-8")
    refusal = status_read.pack_exclusion_error(repo)
    assert refusal is not None
    assert "tracked paths must be removed from git's index" in refusal


def test_a_pack_no_rule_ignores_is_refused(tmp_path: pathlib.Path) -> None:
    refusal = status_read.pack_exclusion_error(_repo(tmp_path))
    assert refusal is not None
    assert "is not ignored" in refusal
