# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The test session's git calls act on their own repositories, never an inherited one."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

_REPO = pathlib.Path(__file__).resolve().parents[2]

_INNER_TEST = """\
import subprocess


def test_a_fixture_repository_takes_its_own_commit(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "seed.txt").write_text("seed", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "seed.txt"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-qm", "seed"], check=True)
"""


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


def _state(git_dir: pathlib.Path) -> tuple[str, str, str]:
    """Return the repository's HEAD, `core.bare` and every ref with its commit."""
    return (
        _git("--git-dir", str(git_dir), "rev-parse", "HEAD"),
        _git("--git-dir", str(git_dir), "config", "--get", "core.bare"),
        _git("--git-dir", str(git_dir), "for-each-ref", "--format=%(refname) %(objectname)"),
    )


@pytest.mark.parametrize("bare", [True, False])
def test_a_session_under_an_exported_git_dir_leaves_that_repository_alone(
    tmp_path: pathlib.Path, bare: bool
) -> None:
    """A session run by `git bisect run` committed fixture seeds into the caller's repository.

    `git bisect run` exports `GIT_DIR`; a fixture's `git init` and `git commit` acted on it.
    """
    source = tmp_path / "source"
    _git("init", "-q", str(source))
    (source / "a.txt").write_text("a", encoding="utf-8")
    _git("-C", str(source), "add", "a.txt")
    _git("-C", str(source), "commit", "-qm", "base")
    if bare:
        git_dir = tmp_path / "caller.git"
        _git("clone", "-q", "--bare", str(source), str(git_dir))
    else:
        _git("clone", "-q", str(source), str(tmp_path / "caller"))
        git_dir = tmp_path / "caller" / ".git"
    before = _state(git_dir)
    inner = tmp_path / "inner"
    inner.mkdir()
    (inner / "test_inner.py").write_text(_INNER_TEST, encoding="utf-8")
    (inner / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    env = {**os.environ, "GIT_DIR": str(git_dir)}
    session = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "tests.conftest",
            "-c",
            str(inner / "pytest.ini"),
            "--rootdir",
            str(inner),
            "--basetemp",
            str(tmp_path / "inner-bt"),
            str(inner / "test_inner.py"),
        ],
        check=False,
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert _state(git_dir) == before
    assert session.returncode == 0, session.stdout + session.stderr
