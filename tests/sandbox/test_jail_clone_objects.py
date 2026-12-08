# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A session's clone holds its own object files where its commands can write its `.git`."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

from agent6 import paths
from agent6.sandbox import detect
from agent6.ui.cli import entry
from tests.unit import test_clone_worktree as clone_tests

_ROWS = [
    pytest.param("full", "auto", False, marks=pytest.mark.needs_namespaces, id="full-protected"),
    pytest.param("full", "off", True, marks=pytest.mark.needs_namespaces, id="full-writable"),
    # `partial` needs no namespaces: Landlock and seccomp bind without them.
    pytest.param("partial", "auto", True, id="partial"),
]


def _hard_links(clone: pathlib.Path) -> list[pathlib.Path]:
    """Return the clone's object files that another directory entry shares."""
    objects = clone / ".git" / "objects"
    return [p for p in objects.rglob("*") if p.is_file() and p.stat().st_nlink > 1]


@pytest.mark.parametrize(("isolation", "protect_git", "writable"), _ROWS)
def test_a_command_in_a_clone_cannot_rewrite_the_repository_s_objects(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: str,
    protect_git: str,
    writable: bool,
) -> None:
    """A command that could write its clone's `.git` rewrote the repository's stored object.

    The clone shared the object file by hard link. Where commands can write the clone's
    `.git` it holds copies, and where they cannot it keeps the links.
    """
    if isolation == "partial" and detect.probed_environment().landlock_abi < 1:
        pytest.skip("partial isolation requires Landlock")
    monkeypatch.setattr("agent6.portable.has_controlling_tty", lambda: False)
    repo = clone_tests._repo(tmp_path, monkeypatch)
    config = clone_tests._CONFIG.replace('isolation = "none"', f'isolation = "{isolation}"')
    config = config.replace(
        'run_commands = "deny"', f'run_commands = "allow"\nprotect_git = "{protect_git}"'
    )
    paths.global_config_path().write_text(config, encoding="utf-8")
    # A blob no ref reaches: git in the clone never reads it, so the run ends as any other.
    (tmp_path / "blob").write_text("stored\n", encoding="utf-8")
    oid = clone_tests._git(repo, "hash-object", "-w", str(tmp_path / "blob")).strip()
    stored = pathlib.Path(".git", "objects", oid[:2], oid[2:])
    before = (repo / stored).read_bytes()
    rewrite: dict[str, Any] = {
        "type": "tool_use",
        "id": "rig",
        "name": "run_command",
        "input": {"argv": ["sh", "-c", f"chmod u+w {stored} && printf x >> {stored}"]},
    }
    clone_tests._script(monkeypatch, clone_tests._edit("new.txt", "made by the run\n"), (rewrite,))

    assert entry.cli_main(["run", "--worktree", "--session-id", "rig-run", "rewrite"]) == 0

    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "rig-run"
    events = [json.loads(line) for line in (session_dir / "logs.jsonl").read_text().splitlines()]
    (result,) = [e for e in events if e["type"] == "tool.result" and e["name"] == "run_command"]
    assert result["summary"].startswith("exit=0 ") is writable, result
    assert (repo / stored).read_bytes() == before
    clone = clone_tests._manifest(repo, "rig-run").worktree
    assert clone is not None
    assert ((clone / stored).read_bytes() != before) is writable
    assert bool(_hard_links(clone)) is not writable

    clone_tests._script(monkeypatch, clone_tests._edit("fork.txt", "from the fork\n"))
    assert entry.cli_main(["fork", "rig-run", "--session-id", "rig-fork", "--steer", "add"]) == 0
    fork = clone_tests._manifest(repo, "rig-fork").worktree
    assert fork is not None
    assert bool(_hard_links(fork)) is not writable
