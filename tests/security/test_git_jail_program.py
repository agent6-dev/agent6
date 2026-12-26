# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""agent6's git lies in a folder its jail does not show.

Every git call in the recorded checkout fails there. The failure is a refusal that names git and
the folder to grant, and `agent6 check sandbox` runs the same git in the same jail.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import shutil

import pytest

from agent6 import kinds
from agent6.sandbox import tool_paths
from agent6.ui.cli import entry
from tests import jail_cases
from tests.security import test_git_jail_routing as routing
from tests.unit import test_child_start as child_start

# `partial` grants the host's /tmp whole: a folder it does not show lies on this disk.
operator_disk = child_start.operator_disk

pytestmark = jail_cases.needs_partial


def _configure(disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *granted: pathlib.Path) -> None:
    """Point agent6 at a config that runs commands under `partial`, with read grants."""
    config = disk / "config" / "agent6" / "config.toml"
    config.parent.mkdir(parents=True, exist_ok=True)
    grants = ", ".join(f'"{path}"' for path in granted)
    config.write_text(
        f'[sandbox]\nisolation = "partial"\nnetwork = "host"\nextra_read_paths = [{grants}]\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(disk / "config"))


@pytest.fixture
def checkout(operator_disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Enter a checkout whose commands could write its `.git`, so agent6's git runs in its jail."""
    repo = routing._repo(operator_disk / "repo")
    routing._record(repo, "partial")
    _configure(operator_disk, monkeypatch)
    monkeypatch.chdir(repo)
    return repo


def _move_git(disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Put a copy of git in a folder no grant covers, first on PATH, and return it."""
    system = shutil.which("git")
    assert system is not None
    git = disk / "opt" / "git" / "bin" / "git"
    git.parent.mkdir(parents=True)
    shutil.copy2(pathlib.Path(system).resolve(), git)
    monkeypatch.setenv("PATH", str(git.parent), prepend=os.pathsep)
    if shutil.which("git") != str(git):
        pytest.skip("the disk outside /tmp is mounted noexec")
    return git


def test_a_git_its_jail_does_not_show_refuses_with_the_folder_to_grant(
    checkout: pathlib.Path,
    operator_disk: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """It printed `unexpected GitError` and a traceback's path, and named no remedy."""
    git = _move_git(operator_disk, monkeypatch)

    assert entry.cli_main(["prompt", "show"]) == 2
    assert capsys.readouterr().err == (
        f"ERROR: agent6's git cannot run in the jail of {checkout}: jail spawn failed:"
        f" Permission denied (os error 13). The jail does not show {git}: add {git.parent} to"
        " sandbox.extra_read_paths.\n"
    )

    _configure(operator_disk, monkeypatch, git.parent)
    assert entry.cli_main(["prompt", "show"]) == 0


def test_a_linked_git_runs_from_its_link_s_folder_and_its_target_s(tmp_path: pathlib.Path) -> None:
    """Granting the link's folder alone left git's own out of the jail."""
    git = tmp_path / "cellar" / "git"
    git.parent.mkdir()
    git.write_text("", encoding="utf-8")
    link = tmp_path / "bin" / "git"
    link.parent.mkdir()
    link.symlink_to(git)
    bare = kinds.JailPolicy(cwd=tmp_path / "repo", argv=())
    granted = dataclasses.replace(bare, extra_ro_paths=(link.parent,))

    assert tool_paths.unshown_folders(bare, link) == (link.parent, git.parent)
    assert tool_paths.unshown_folders(granted, link) == (git.parent,)
    assert tool_paths.unshown_folders(bare, pathlib.Path("/usr/bin/true")) == ()
    # The jail shows device nodes of /dev, and no folder there a program runs from.
    shm = pathlib.Path("/dev/shm/bin")
    assert tool_paths.unshown_folders(bare, shm / "git") == (shm,)


def test_check_sandbox_runs_git_in_its_jail(
    checkout: pathlib.Path,
    operator_disk: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The check passed where no git call of agent6 could run: it probed `/usr/bin/true` alone."""
    assert entry.cli_main(["check", "sandbox"]) == 0
    assert f"[PASS] jail_git: {shutil.which('git')} --version exited 0\n" in capsys.readouterr().out

    git = _move_git(operator_disk, monkeypatch)
    assert entry.cli_main(["check", "sandbox"]) == 1
    assert (
        f"[FAIL] jail_git: agent6's git cannot run in the jail of {checkout}: {git}: execution"
        f" failed: Permission denied (os error 13). The jail does not show {git}: add {git.parent}"
        " to sandbox.extra_read_paths.\n"
    ) in capsys.readouterr().out

    _configure(operator_disk, monkeypatch, git.parent)
    assert entry.cli_main(["check", "sandbox"]) == 0
