# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What a jail reads is a list of paths in the config, never where a link leads: real jails.

Every file is made up and lies in a temporary folder that no jail shows by itself. Each command
runs through `agent6 exec --new`, as an operator types it, so nothing starts outside a jail.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
from collections.abc import Iterator

import pytest

from agent6 import kinds
from agent6.sandbox import detect
from agent6.tools import policy
from tests import jail_cases

pytestmark = pytest.mark.parametrize("level", jail_cases.CONFINED)

_CLI = (sys.executable, "-c", "from agent6.ui.cli import entry; raise SystemExit(entry.cli_main())")
_SECRET = "made-up secret\n"
# What `cat` says of a file its jail does not show.
_NOT_READABLE = {"full": "No such file or directory", "partial": "Permission denied"}


@pytest.fixture
def disk(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[pathlib.Path]:
    """Provide a folder no level shows, with a made-up home that the commands' PATH names.

    The folder lies outside /tmp, which `partial` grants and `full` replaces.
    """
    if tmp_path.resolve().is_relative_to(policy.HOST_TMP):
        base = pathlib.Path("/var/tmp")
        if not os.access(base, os.W_OK):
            pytest.skip("needs a writable /var/tmp, or --basetemp outside /tmp")
        made = tempfile.TemporaryDirectory(prefix="agent6-read-set-", dir=base)
    else:
        made = None
    root = pathlib.Path(made.name).resolve() if made else tmp_path.resolve()
    (root / "home").mkdir()
    monkeypatch.setenv("HOME", str(root / "home"))
    for name in ("CONFIG", "STATE", "CACHE", "DATA"):
        monkeypatch.setenv(f"XDG_{name}_HOME", str(root / "xdg" / name.lower()))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    try:
        yield root
    finally:
        if made:
            made.cleanup()


def _config(disk: pathlib.Path, level: kinds.IsolationLevel, **sandbox: object) -> pathlib.Path:
    """Write a config file that sets the level and the given `[sandbox]` keys."""
    if level == "partial" and detect.probed_environment().landlock_abi < 1:
        pytest.skip("partial isolation requires Landlock")
    lines = ["[sandbox]", f'isolation = "{level}"']
    lines += [f"{key} = {json.dumps(value, default=str)}" for key, value in sandbox.items()]
    file = disk / f"config-{len(list(disk.glob('config-*')))}.toml"
    file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return file


def _exec(cwd: pathlib.Path, config: pathlib.Path, *argv: str) -> subprocess.CompletedProcess[str]:
    """Run a command in a fresh jail of the workspace, as `agent6 exec --new` builds it."""
    return subprocess.run(
        [*_CLI, "--config", str(config), "exec", "--new", "--", *argv],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        cwd=cwd,
        check=False,
    )


def _secret(disk: pathlib.Path) -> pathlib.Path:
    """Make a folder of made-up credentials, and return it."""
    folder = disk / "vault" / ".creds"
    folder.mkdir(parents=True)
    (folder / "key").write_text(_SECRET, encoding="utf-8")
    return folder


def test_a_granted_folder_that_a_command_made_a_link_refuses_the_next_start(
    level: kinds.IsolationLevel, disk: pathlib.Path
) -> None:
    """A command in workspace C made a granted folder a link, and B's jail read where it led."""
    c, b, creds = disk / "c", disk / "b", _secret(disk)
    (c / "shared").mkdir(parents=True)
    b.mkdir()
    config = _config(disk, level, extra_read_paths=[c / "shared"])
    swapped = _exec(c, config, "sh", "-c", f"rmdir shared && ln -s {creds} shared")
    assert swapped.returncode == 0, swapped.stderr
    read = _exec(b, config, "cat", str(c / "shared" / "key"))
    assert (read.returncode, read.stdout) == (2, ""), read.stderr
    assert read.stderr == (
        f"REFUSING: sandbox.extra_read_paths entry {c / 'shared'} goes through a link you can"
        f" change: {c / 'shared'} -> {creds}. A changed link would decide what commands reach."
        f" Set the entry to the path it leads to: {creds}.\n"
    )
