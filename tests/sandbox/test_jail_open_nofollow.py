# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The launcher opens each configured path once and follows no link on it.

agent6 hands over resolved paths. A path that became a link since reaches the launcher as these
policies name it: a link with no resolved path beside it.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import resource
import subprocess
from collections.abc import Mapping

import pytest

from agent6 import kinds
from agent6.sandbox import jail, jail_launcher, jail_session
from tests import jail_cases

pytestmark = pytest.mark.parametrize("level", jail_cases.CONFINED)

_NO_LINK = "a symbolic link is on this path, and a jail follows none."
_BECAME = (
    f"{_NO_LINK} The path became a link after agent6 resolved it."
    " Start again to have it checked again."
)


@dataclasses.dataclass(frozen=True, slots=True)
class _Host:
    """A workspace, a folder with one file, and a link to the folder.

    Attributes:
        workspace: The workspace, in a folder of its own.
        folder: The folder.
        link: The link.
    """

    workspace: pathlib.Path
    folder: pathlib.Path
    link: pathlib.Path


@pytest.fixture
def host(tmp_path: pathlib.Path) -> _Host:
    made = _Host(tmp_path / "ws", tmp_path / "folder", tmp_path / "link")
    made.workspace.mkdir()
    made.folder.mkdir()
    (made.folder / "file").write_text("held\n", encoding="utf-8")
    made.link.symlink_to(made.folder, target_is_directory=True)
    return made


def _launch(
    host: _Host,
    level: kinds.IsolationLevel,
    fields: Mapping[str, object],
    *,
    argv: tuple[str, ...] = ("true",),
    soft_limit: int | None = None,
) -> subprocess.CompletedProcess[str]:
    """Start the launcher with fields of the policy set past agent6's own resolve."""
    spec = jail_launcher.policy_spec(
        kinds.JailPolicy(cwd=host.workspace, argv=argv, isolation=level)
    )

    def limit() -> None:
        if soft_limit is not None:
            _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            resource.setrlimit(resource.RLIMIT_NOFILE, (soft_limit, hard))

    return subprocess.run(
        [str(jail_launcher.require_jail_binary())],
        input=json.dumps({**spec, **fields}),
        capture_output=True,
        text=True,
        check=False,
        env=jail_launcher.LAUNCHER_ENV,
        preexec_fn=limit,
    )


@pytest.mark.parametrize("where", ["end", "middle"])
@pytest.mark.parametrize(
    ("field", "kind"),
    [
        ("extra_ro_paths", "read grant"),
        ("extra_rw_paths", "write grant"),
        ("tool_paths", "tool folder"),
        ("extra_protect_paths", "protected path"),
        ("cwd", "workspace"),
    ],
)
def test_a_path_with_a_link_on_it_fails_the_start(
    host: _Host, level: kinds.IsolationLevel, field: str, kind: str, where: str
) -> None:
    """The launcher looked each path up again by name, and its mount or rule went through the link.

    A command of another session that can write a folder on the way chose what this jail held.
    """
    path = host.link if where == "end" else host.link / "file"
    refused = _launch(host, level, {field: str(path) if field == "cwd" else [str(path)]})
    assert refused.stderr == f"agent6-jail: {kind} {path}: {_BECAME}\n"
    assert refused.returncode == 2


@pytest.mark.parametrize("field", ["extra_ro_paths", "extra_rw_paths", "tool_paths"])
def test_a_resolved_path_that_became_a_link_fails_the_start_and_is_named(
    host: _Host, level: kinds.IsolationLevel, field: str
) -> None:
    """The refusal names the path the link is on beside the one the config lists."""
    name = host.workspace.parent / "configured"
    refused = _launch(
        host, level, {field: [str(name)], "grant_sources": [[str(name), str(host.link)]]}
    )
    kind = {"extra_ro_paths": "read grant", "extra_rw_paths": "write grant"}
    said = f"{kind.get(field, 'tool folder')} {name} (bound from {host.link}): {_BECAME}\n"
    assert (refused.returncode, refused.stderr) == (2, f"agent6-jail: {said}")


def test_a_device_named_through_a_link_fails_the_start(
    host: _Host, level: kinds.IsolationLevel
) -> None:
    """A device goes to the launcher as configured, so the remedy is its own path."""
    node = host.workspace.parent / "node"
    node.symlink_to("/dev/null")
    refused = _launch(host, level, {"extra_device_paths": [str(node)]})
    said = f"extra_device path {node}: {_NO_LINK} Name the device the link leads to.\n"
    assert (refused.returncode, refused.stderr) == (2, f"agent6-jail: {said}")


def test_a_session_says_why_it_did_not_start(host: _Host, level: kinds.IsolationLevel) -> None:
    """A run's commands go through a session, whose refusal carries the launcher's words."""
    linked = kinds.JailPolicy(
        cwd=host.workspace, argv=(), isolation=level, extra_ro_paths=(host.link,)
    )
    with pytest.raises(jail_launcher.JailUnavailableError) as refused:
        jail_session.JailSession.open(linked)
    assert f"agent6-jail: read grant {host.link}: {_BECAME}" in str(refused.value)


def test_an_absent_grant_and_an_absent_tool_folder_are_left_out(
    host: _Host, level: kinds.IsolationLevel
) -> None:
    """A config can list a folder that this host does not have."""
    absent = host.workspace.parent / "absent"
    started = jail.run_in_jail(
        kinds.JailPolicy(
            cwd=host.workspace,
            argv=("cat", f"{host.folder}/file"),
            isolation=level,
            extra_ro_paths=(absent / "read", host.folder),
            extra_rw_paths=(absent / "write",),
            tool_paths=(absent / "tool",),
            extra_protect_paths=(host.workspace / "absent",),
            timeout_s=10.0,
        )
    )
    assert (started.returncode, started.stdout) == (0, "held\n"), started


def test_more_grants_than_the_soft_descriptor_limit_start(
    host: _Host, level: kinds.IsolationLevel
) -> None:
    """The handles are open together. A path left out for want of one more was a silent hole.

    The command gets the limit that agent6 was started with.
    """
    folders = [host.folder / f"{i}" for i in range(48)]
    for made in folders:
        made.mkdir()
    started = _launch(
        host,
        level,
        {"extra_ro_paths": [str(made) for made in folders]},
        argv=("sh", "-c", "ulimit -Sn"),
        soft_limit=32,
    )
    assert started.returncode == 0, started
    assert json.loads(started.stdout)["stdout"] == "32\n", started


def _held(session: jail_session.JailSession, level: kinds.IsolationLevel) -> int:
    """Return how many descriptors the serving launcher has open."""
    pid = session._proc.pid
    if level == "full":
        # The process that serves is the first one of the jail's PID namespace.
        children = pathlib.Path(f"/proc/{pid}/task/{pid}/children")
        (pid,) = map(int, children.read_text(encoding="utf-8").split())
    # The launcher hides the links in its /proc entry; the folder's size counts them.
    return pathlib.Path(f"/proc/{pid}/fd").stat().st_size


def test_a_serving_launcher_holds_no_handle_of_a_granted_folder(
    host: _Host, level: kinds.IsolationLevel
) -> None:
    """A handle of a host folder leads a command around the jail's root."""
    plain = kinds.JailPolicy(cwd=host.workspace, argv=(), isolation=level)
    folders = [host.folder / name for name in ("read", "write", "tool")]
    for made in (*folders, host.workspace / "protected"):
        made.mkdir()
    read, write, tool = folders
    granted = dataclasses.replace(
        plain,
        extra_ro_paths=(read,),
        extra_rw_paths=(write,),
        tool_paths=(tool,),
        extra_device_paths=(pathlib.Path("/dev/full"),),
        extra_protect_paths=(host.workspace / "protected",),
    )
    held: list[int] = []
    for policy in (plain, granted):
        session = jail_session.JailSession.open(policy)
        try:
            held.append(_held(session, level))
        finally:
            session.close()
    if not held[0]:
        pytest.skip("this kernel does not count a process's descriptors in /proc/PID/fd")
    assert held[0] == held[1]
