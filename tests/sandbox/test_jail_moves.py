# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A jailed command moves and links a file between folders it may write, and out of no other.

On Landlock ABI 6 (Linux 6.12) and later, a command at `partial`, and at `full` on the host
network, is under two layers: the scopes its session shares, and the file rules. A move or a
link between folders needs the right `Refer` in both.
"""

from __future__ import annotations

import os
import pathlib
import shutil

import pytest

from agent6 import kinds
from agent6.config import model as config_model
from agent6.sandbox import jail_network, jail_session
from agent6.tools import policy
from tests import jail_cases
from tests.security import test_git_jail_rigs as rigs

# `partial` lets a command write the host's /tmp, so no folder there is read-only.
elsewhere = rigs.elsewhere

pytestmark = pytest.mark.parametrize(
    ("isolation", "network"),
    [
        pytest.param("partial", "auto", marks=jail_cases.needs_partial, id="partial"),
        pytest.param("full", "host", marks=pytest.mark.needs_namespaces, id="full-host"),
        pytest.param("full", "auto", marks=pytest.mark.needs_namespaces, id="full-session"),
    ],
)

# Both folders are read first, so a path the jail does not show cannot pass for a refusal.
_CALL = """
import os, sys
call, source, target = sys.argv[1:]
open(source).close()
os.listdir(os.path.dirname(target))
try:
    getattr(os, call)(source, target)
except OSError as exc:
    sys.exit(f"refused: {exc}")
"""


@pytest.fixture
def disk(elsewhere: pathlib.Path) -> pathlib.Path:
    """Write `ws/a/made` and an empty `ws/b`, and `granted/kept` beside the workspace `ws`."""
    for folder in ("ws/a", "ws/b", "granted"):
        (elsewhere / folder).mkdir(parents=True)
    (elsewhere / "ws/a/made").write_text("made\n", encoding="utf-8")
    (elsewhere / "granted/kept").write_text("kept\n", encoding="utf-8")
    return elsewhere


def _call(
    disk: pathlib.Path,
    isolation: kinds.IsolationLevel,
    network: str,
    call: str,
    source: str,
    target: str,
) -> kinds.CommandResult:
    """Call `os.rename` or `os.link` as a run's command that may read `granted` and write `ws`."""
    python = shutil.which("python3", path="/usr/bin:/bin")
    if python is None:
        pytest.skip("no /usr/bin/python3 for the jailed command")
    sandbox = {"network": network, "extra_read_paths": [str(disk / "granted")]}
    cfg = config_model.Config.model_validate({"sandbox": sandbox})
    built = policy.jail_policy(disk / "ws", cfg, isolation, ())
    net = jail_network.SessionNetwork.open() if built.network == "session" else None
    try:
        session = jail_session.JailSession.open(built, session_net=net)
        try:
            argv = (python, "-c", _CALL, call, str(disk / source), str(disk / target))
            res = session.run(argv, timeout_s=30.0)
        finally:
            session.close()
    finally:
        if net is not None:
            net.close()
    assert isinstance(res, kinds.CommandResult), "a run with no check-in always completes"
    return res


def _refused(res: kinds.CommandResult) -> bool:
    return res.returncode == 1 and res.stderr.startswith("refused: ")


def test_a_file_moves_between_two_folders_of_the_workspace(
    disk: pathlib.Path, isolation: kinds.IsolationLevel, network: str
) -> None:
    """A move to another folder failed with "Invalid cross-device link".

    The scope layer had no rule that lets one through. rustc makes such a move for each library.
    """
    res = _call(disk, isolation, network, "rename", "ws/a/made", "ws/b/moved")
    assert res.returncode == 0, res.stderr
    assert not (disk / "ws/a/made").exists()
    assert (disk / "ws/b/moved").read_text(encoding="utf-8") == "made\n"


def test_a_file_is_hard_linked_between_two_folders_of_the_workspace(
    disk: pathlib.Path, isolation: kinds.IsolationLevel, network: str
) -> None:
    """A hard link in another folder failed as a move to one did."""
    res = _call(disk, isolation, network, "link", "ws/a/made", "ws/b/linked")
    assert res.returncode == 0, res.stderr
    assert (disk / "ws/b/linked").samefile(disk / "ws/a/made")


def test_no_file_moves_out_of_a_read_only_folder(
    disk: pathlib.Path, isolation: kinds.IsolationLevel, network: str
) -> None:
    """A move would take the file out of a folder no command may change."""
    res = _call(disk, isolation, network, "rename", "granted/kept", "ws/b/moved")
    assert _refused(res), res.stderr
    assert (disk / "granted/kept").read_text(encoding="utf-8") == "kept\n"
    assert not (disk / "ws/b/moved").exists()


def test_no_file_is_hard_linked_into_a_read_only_folder(
    disk: pathlib.Path, isolation: kinds.IsolationLevel, network: str
) -> None:
    """A link there would add a name to a folder no command may change."""
    res = _call(disk, isolation, network, "link", "ws/a/made", "granted/linked")
    assert _refused(res), res.stderr
    assert [path.name for path in (disk / "granted").iterdir()] == ["kept"]


def test_no_file_is_hard_linked_out_of_a_read_only_folder(
    disk: pathlib.Path, isolation: kinds.IsolationLevel, network: str
) -> None:
    """A new name in the workspace would make the read-only file writable.

    `partial` relies on the Landlock file rules alone: the folder and the workspace lie on one
    file system, and outside the jail the user may write the file and make this link.
    `full` relies on the folder and the workspace being two mounts, the folder's read-only, with
    the Landlock file rules beside them.
    """
    kept, linked = disk / "granted/kept", disk / "ws/b/linked"
    assert os.access(kept, os.W_OK)
    os.link(kept, linked)
    linked.unlink()
    res = _call(disk, isolation, network, "link", "granted/kept", "ws/b/linked")
    assert _refused(res), res.stderr
    assert not linked.exists() and kept.stat().st_nlink == 1
    assert kept.read_text(encoding="utf-8") == "kept\n"
