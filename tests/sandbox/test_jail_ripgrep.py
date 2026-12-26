# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A command finds the folder a wheel bundles `rg` in, last on its PATH, and cannot write it."""

from __future__ import annotations

import contextlib
import pathlib
from collections.abc import Callable, Generator

import pytest

from agent6 import kinds
from agent6.app.session import runtime
from agent6.config import model as config_model
from agent6.sandbox import ripgrep
from tests import jail_cases
from tests.security import test_git_jail_rigs as rigs

# `partial` grants the host's /tmp whole, and no tool folder under /dev gets a mount.
elsewhere = rigs.elsewhere


@pytest.fixture
def bundle(elsewhere: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Install a wheel's folder, and an `rg` of the operator's own in `~/.local/bin`."""
    folder = elsewhere / "install" / "_ripgrep"
    home = elsewhere / "home"
    for program, said in (
        (folder / "rg", "bundled"),
        (folder / "only-bundled", "bundled"),
        (home / ".local" / "bin" / "rg", "operator's"),
    ):
        program.parent.mkdir(parents=True, exist_ok=True)
        program.write_text(f'#!/bin/sh\necho "{said}"\n', encoding="utf-8")
        program.chmod(0o755)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", f"{home}/.local/bin:/usr/bin:/bin")
    monkeypatch.setattr(ripgrep, "DIR", folder)
    return folder


@contextlib.contextmanager
def _commands(
    root: pathlib.Path, isolation: kinds.IsolationLevel
) -> Generator[Callable[..., kinds.CommandResult]]:
    """Run commands as the model's run, in a workspace beside the install."""
    (root / ".git").mkdir(parents=True)
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": isolation, "network": "host"}}
    )
    access = runtime.prepare_local_execution(cfg, root, isolation)

    def run(*argv: str) -> kinds.CommandResult:
        result = access.session.run(argv, env=access.policy.env)
        assert isinstance(result, kinds.CommandResult), result
        return result

    try:
        yield run
    finally:
        access.close()


@pytest.mark.parametrize("isolation", jail_cases.LOCAL)
def test_a_command_finds_the_bundled_folder_after_every_other_one(
    bundle: pathlib.Path, elsewhere: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """The operator's own `rg` wins; a program that only the folder holds runs from it."""
    with _commands(elsewhere / "repo", isolation) as run:
        only, both = run("only-bundled"), run("rg")
    assert (only.returncode, only.stdout) == (0, "bundled\n"), only
    assert (both.returncode, both.stdout) == (0, "operator's\n"), both


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
@pytest.mark.parametrize("name", ["rg", "new"])
def test_a_command_cannot_write_the_bundled_folder(
    bundle: pathlib.Path, elsewhere: pathlib.Path, isolation: kinds.IsolationLevel, name: str
) -> None:
    """agent6 starts that `rg` on the host: a command that could rewrite it would leave the jail."""
    before = {path.name: path.read_text(encoding="utf-8") for path in bundle.iterdir()}
    with _commands(elsewhere / "repo", isolation) as run:
        write = run("/bin/sh", "-c", f"cat {bundle / 'rg'} && echo x > {bundle / name}")
    refusal = "Read-only file system" if isolation == "full" else "Permission denied"
    # `partial` also refuses a write to a folder it does not show: the read says it shows this one.
    assert write.stdout == before["rg"], write
    assert write.returncode != 0 and refusal in write.stderr, write
    assert {path.name: path.read_text(encoding="utf-8") for path in bundle.iterdir()} == before
