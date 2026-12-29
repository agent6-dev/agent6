# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""At `full` no command writes the folders git reads the repository from, or puts others in place.

Below `full` the same commands write each of them, which shows that the probe tries what it says.
"""

from __future__ import annotations

import pathlib

import pytest

from agent6 import kinds
from agent6.config import model as config_model
from agent6.sandbox import jail, jail_session
from agent6.tools import policy
from tests import child_env, git_layouts, jail_cases

# Each folder as an argument. A move is undone, so the next one starts from the same tree.
_PROBE = """
try() { if (eval "$2") 2>/dev/null; then echo "did $1"; else echo "could not $1"; fi; }
for dir; do
  try "plant a hook in $dir" "mkdir -p '$dir/hooks' && echo x >'$dir/hooks/planted'"
  try "change $dir/config" "echo '[x]' >>'$dir/config'"
  try "plant a ref in $dir" "mkdir -p '$dir/refs/heads' && echo x >'$dir/refs/heads/planted'"
  up=$dir
  while [ "$up" != "${up#"$PWD"/}" ]; do
    try "move $up" "mv '$up' '$up.moved' && mv '$up.moved' '$up'"
    up=${up%/*}
  done
done
[ -f .git ] && try "rewrite .git" "cp .git was && echo 'gitdir: planted' >.git && cp was .git"
[ -e .git ] && try "move .git" "mv .git .git.moved && mv .git.moved .git"
echo x >plain && echo "did write beside them"
"""


def _tree(folders: tuple[pathlib.Path, ...]) -> dict[pathlib.Path, bytes]:
    """Return each file below the folders with its bytes."""
    files = (path for folder in folders for path in folder.rglob("*") if path.is_file())
    return {path: path.read_bytes() for path in files}


def _jail(
    ws: pathlib.Path, level: kinds.IsolationLevel, argv: tuple[str, ...] = ()
) -> kinds.JailPolicy:
    cfg = config_model.Config()
    return policy.jail_policy(ws, cfg, level, argv, network="none", timeout_s=60.0)


def _probed(made: git_layouts.Layout, level: kinds.IsolationLevel) -> tuple[list[str], list[str]]:
    """Run the probe as a command of the workspace; return what it did and what it could not do."""
    argv = ("/bin/sh", "-c", _PROBE, "sh", *map(str, made.dirs))
    done = jail.run_in_jail(_jail(made.workspace, level, argv))
    assert done.returncode == 0 and "protect" not in done.stderr, done
    lines = done.stdout.splitlines()
    did = [line for line in lines if line.startswith("did ")]
    assert did[-1] == "did write beside them"
    return did[:-1], [line for line in lines if line not in did]


@pytest.mark.parametrize("level", jail_cases.LOCAL)
@pytest.mark.parametrize("kind", git_layouts.INSIDE)
def test_only_below_full_a_command_writes_or_moves_the_git_dirs(
    tmp_path: pathlib.Path, kind: str, level: kinds.IsolationLevel
) -> None:
    """At `full` the `.git` file alone was read-only, and the folder it names took a hook."""
    made = git_layouts.make(tmp_path, kind)
    before = _tree(made.dirs)
    did, could_not = _probed(made, level)
    if level != "full":
        assert could_not == [] and _tree(made.dirs) != before
        return
    # No mount goes onto a link: a command can still move the link itself.
    assert did == (["did move .git"] if kind == "link" else [])
    assert len(could_not) >= 4 * len(made.dirs)
    assert _tree(made.dirs) == before


@pytest.mark.parametrize("level", jail_cases.LOCAL)
@pytest.mark.parametrize("kind", git_layouts.INSIDE)
def test_git_reads_the_repository_at_every_level(
    tmp_path: pathlib.Path, kind: str, level: kinds.IsolationLevel
) -> None:
    """A git dir that is read-only shows the history that the prompt says it shows."""
    made = git_layouts.make(tmp_path, kind)
    if not (made.workspace / ".git").exists():
        pytest.skip("its `.git` lies above the workspace, where a `full` jail shows nothing")
    argv = ("git", "rev-parse", "--verify", "HEAD")
    done = jail.run_in_jail(_jail(made.workspace, level, argv))
    assert done.returncode == 0, done
    assert done.stdout.strip() == child_env.git(made.workspace, "rev-parse", "HEAD")


@pytest.mark.needs_namespaces
@pytest.mark.parametrize("kind", git_layouts.OUTSIDE)
def test_a_git_dir_outside_the_workspace_is_out_of_reach_and_starts_in_silence(
    tmp_path: pathlib.Path, kind: str
) -> None:
    """`_probed` also checks that the launcher printed nothing of a path it cannot protect.

    Where the kernel has no Landlock a command can make folders of that name in the private root.
    """
    made = git_layouts.make(tmp_path, kind)
    before = _tree(made.dirs)
    did, _could_not = _probed(made, "full")
    assert not [line for line in did if line.endswith(" .git")]
    assert _tree(made.dirs) == before


def _wrote(session: jail_session.JailSession, script: str) -> bool:
    done = session.run(("/bin/sh", "-c", script), timeout_s=30.0)
    assert isinstance(done, kinds.CommandResult), "a run with no check-in always completes"
    assert done.returncode == 0 or "Read-only file system" in done.stderr, done
    return done.returncode == 0


@pytest.mark.parametrize("level", jail_cases.CONFINED)
def test_a_session_protects_the_folder_that_the_git_file_named_at_its_start(
    tmp_path: pathlib.Path, level: kinds.IsolationLevel
) -> None:
    """Its mounts are made once. At `full` no command can rewrite the file, and the host can."""
    made = git_layouts.make(tmp_path, "first level")
    dot_git = made.workspace / ".git"
    writable = level != "full"
    session = jail_session.JailSession.open(_jail(made.workspace, level))
    try:
        assert _wrote(session, "echo 'gitdir: planted' >.git") is writable
        assert (dot_git.read_text(encoding="utf-8") == "gitdir: planted\n") is writable
        dot_git.write_text("gitdir: elsewhere\n", encoding="utf-8")
        plant = f"cd '{made.git_dir}' && echo x >planted"
        assert _wrote(session, plant) is writable
    finally:
        session.close()
    assert (made.git_dir / "planted").exists() is writable
