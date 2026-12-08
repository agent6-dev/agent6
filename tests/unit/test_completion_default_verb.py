# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Completion sees the verb a command line gets when it names none (`ask` is `ask query`)."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

_AGENT6 = pathlib.Path(sys.executable).with_name("agent6")


def _complete(tmp_path: pathlib.Path, line: str) -> list[str]:
    """Return what the installed `agent6` offers at the end of the line, as a shell asks."""
    out = tmp_path / "completions.txt"
    env = {
        **os.environ,
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "_ARGCOMPLETE": "1",
        "_ARGCOMPLETE_IFS": "\n",
        "_ARGCOMPLETE_STDOUT_FILENAME": str(out),
        "COMP_LINE": line,
        "COMP_POINT": str(len(line)),
    }
    subprocess.run([str(_AGENT6)], cwd=tmp_path, env=env, check=True, timeout=60)
    # A lone completion carries the space the shell types after it.
    return [word.removesuffix(" ") for word in out.read_text(encoding="utf-8").split("\n")]


@pytest.fixture
def workdir(tmp_path: pathlib.Path) -> pathlib.Path:
    if not _AGENT6.exists():
        pytest.skip(f"no agent6 script beside {sys.executable}")
    (tmp_path / "shots").mkdir()
    (tmp_path / "shots" / "a.png").write_bytes(b"")
    return tmp_path


@pytest.mark.parametrize(
    ("line", "offered"),
    [
        ("agent6 ask --image sh", "shots/"),
        ("agent6 ask --file shots/", "shots/a.png"),
        ("agent6 ask --preset ", "review"),
        ("agent6 plan --preset ", "review"),
        ("agent6 ask --im", "--image"),
        ("agent6 --config c.toml ask --image sh", "shots/"),
        ('agent6 "ask" --image sh', "shots/"),
        ("agent6 'plan' --preset ", "review"),
    ],
)
def test_a_flag_after_an_implied_verb_completes(
    workdir: pathlib.Path, line: str, offered: str
) -> None:
    """The completer parsed `ask --image` without `query`, so the flag was unknown there."""
    assert offered in _complete(workdir, line)


@pytest.mark.parametrize(
    ("line", "offered"),
    [
        ("agent6 plan sh", ["show"]),
        ("agent6 ask ", ["-h", "--help", "query"]),
        ("agent6 ask query --image sh", ["shots/"]),
    ],
)
def test_a_verb_and_an_explicit_verb_complete_as_typed(
    workdir: pathlib.Path, line: str, offered: list[str]
) -> None:
    """The implied verb stays out while the cursor is on the verb or the verb is typed."""
    assert _complete(workdir, line) == offered
