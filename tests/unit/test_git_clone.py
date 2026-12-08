# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A failed skills or machine clone keeps the URL's credential out of every message."""

from __future__ import annotations

import os
import pathlib
import shutil

import pytest

from agent6 import errors, installs
from agent6.vcs.git import command as git_command
from agent6.vcs.git import fetch as git_fetch

_URL = "https://user:secret@example.invalid/skills.git"


def _clone_shim(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, clone: str) -> None:
    """Put a `git` first on PATH that runs `clone` as given and passes every other call on."""
    real = shutil.which("git")
    assert real is not None
    bindir = tmp_path / "bin"
    bindir.mkdir()
    shim = bindir / "git"
    shim.write_text(
        f'#!/bin/sh\nfor arg; do [ "$arg" = clone ] && {{ {clone}; }}; done\nexec {real} "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")


def test_gits_message_for_a_failed_clone_loses_the_urls_credential(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed clone's stderr can quote the URL as typed; its error redacts it like a fetch's."""
    _clone_shim(tmp_path, monkeypatch, 'echo "fatal: cannot clone $*" >&2; exit 128')
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(errors.OperatorError) as caught:
        installs.git_clone(_URL, work / "clone")
    cause = caught.value.__cause__
    assert isinstance(cause, errors.GitError)
    assert "fatal: cannot clone" in str(cause)
    for text in (str(caught.value), str(cause), cause.safe_message):
        assert "secret" not in text


def test_a_clone_that_gets_no_answer_says_so_without_its_argv(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner's timeout quotes its argv and blames a local lock; a clone's names neither."""
    _clone_shim(tmp_path, monkeypatch, "exec sleep 30")
    monkeypatch.setattr(git_command, "GIT_TIMEOUT_S", 1.0)
    with pytest.raises(errors.GitError) as caught:
        git_fetch.clone_shallow(_URL, tmp_path / "clone")
    assert str(caught.value) == "the clone got no answer within 1s"
    assert caught.value.__cause__ is None


def test_a_clone_without_git_on_path_says_so(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the runner's timeout reads as "no answer"; a missing git keeps its own reason."""
    monkeypatch.setenv("PATH", str(tmp_path))
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(errors.OperatorError, match="git executable not found on PATH"):
        installs.git_clone(_URL, work / "clone")
