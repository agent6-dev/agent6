# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The child launch file: private, validated, and the only carrier of a child's task."""

from __future__ import annotations

import json
import os
import pathlib
import stat
import sys
from typing import Any

import pytest

from agent6 import child_records, kinds, paths
from agent6.app import worktrees
from agent6.app.parallel import launch as child_launch
from agent6.config import model as config_model
from agent6.config import validation
from agent6.sessions import layout
from agent6.ui import spawn


def _launch(tmp_path: pathlib.Path, **over: Any) -> child_launch.ChildLaunch:
    fields: dict[str, Any] = {
        "worktree": tmp_path / "child-1",
        "record_state": tmp_path / "state",
        "session_id": "fan-l1",
        "task": "--allow-root pwn\n$(rm -rf /)\n/parallel 3 -- x",
        "pins": ("never touch schema files",),
        "max_usd": 2.5,
        "auto_approve": True,
        "away": "deny",
        "standing_dir": tmp_path / "state" / "sessions" / "runs" / "co",
        "config": tmp_path / "launch" / "child-1-config.toml",
        "settings": kinds.ModelSettings(kinds.ModelRoute("p", "base")),
        "driver_role": "worker",
        "parent": "co",
        "group": "fan",
        "number": 1,
        "gate_source": "inferred",
        "operator_task": "pwn",
    }
    fields.update(over)
    return child_launch.ChildLaunch(**fields)


def test_write_and_read_round_trip_a_private_file(tmp_path: pathlib.Path) -> None:
    """The file is written `0600` in a `0700` dir and reads back with every field intact."""
    directory = tmp_path / "launch"
    launch = _launch(tmp_path)
    path = child_launch.write(directory, launch)
    assert path == directory / "child-1.json"
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert child_launch.read_file(path) == launch
    # A rewrite replaces the file in place and keeps its mode.
    child_launch.write(directory, launch.model_copy(update={"task": "again"}))
    assert child_launch.read_file(path).task == "again"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_read_follows_the_environment_and_is_none_outside_a_child(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(child_launch.ENV, raising=False)
    assert child_launch.read() is None
    path = child_launch.write(tmp_path / "launch", _launch(tmp_path))
    monkeypatch.setenv(child_launch.ENV, str(path))
    assert child_launch.read() is not None
    monkeypatch.setenv(child_launch.ENV, str(tmp_path / "launch" / "missing.json"))
    with pytest.raises(validation.ConfigError, match="child launch"):
        child_launch.read()


@pytest.mark.parametrize(
    "break_it",
    ["symlink", "readable", "dir_writable", "dir_symlink", "malformed", "not_json", "directory"],
)
def test_read_refuses_an_exposed_or_malformed_file(tmp_path: pathlib.Path, break_it: str) -> None:
    """A planted link, a readable mode, a shared dir or bad content is refused, naming why."""
    directory = tmp_path / "launch"
    path = child_launch.write(directory, _launch(tmp_path))
    why = "child launch"
    if break_it == "symlink":
        real = tmp_path / "elsewhere.json"
        real.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        path.unlink()
        path.symlink_to(real)
        why = "symlink"
    elif break_it == "readable":
        path.chmod(0o644)
        why = "lets others read it"
    elif break_it == "dir_writable":
        directory.chmod(0o777)
        why = "lets others write it"
    elif break_it == "dir_symlink":
        moved = tmp_path / "moved"
        directory.rename(moved)
        directory.symlink_to(moved)
        why = "symlink"
    elif break_it == "malformed":
        child_launch.write_private(path, '{"number": 0}')
        why = "invalid child launch"
    elif break_it == "not_json":
        child_launch.write_private(path, "not json")
    else:
        path.unlink()
        path.mkdir()
        why = "not a regular file"
    with pytest.raises(validation.ConfigError, match=why):
        child_launch.read_file(path)


def test_a_launch_file_without_the_repository_loads(tmp_path: pathlib.Path) -> None:
    """A parent reads the file that an older agent6 wrote for a child it continues."""
    path = child_launch.write(tmp_path / "launch", _launch(tmp_path))
    fields = json.loads(path.read_text(encoding="utf-8"))
    del fields["repository"]
    path.write_text(json.dumps(fields), encoding="utf-8")
    assert child_launch.read_file(path).repository is None


def test_read_names_the_notes_key_an_older_launch_file_holds(tmp_path: pathlib.Path) -> None:
    """A launch file an older agent6 wrote holds `"notes": []`; the read names that key."""
    path = child_launch.write(tmp_path / "launch", _launch(tmp_path))
    older = json.loads(path.read_text(encoding="utf-8")) | {"notes": []}
    child_launch.write_private(path, json.dumps(older))
    with pytest.raises(validation.ConfigError, match=r"child launch .*: notes: unknown key"):
        child_launch.read_file(path)


@pytest.mark.skipif(os.geteuid() == 0, reason="root owns everything")
def test_read_refuses_a_file_owned_by_another_user(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = child_launch.write(tmp_path / "launch", _launch(tmp_path))
    real_fstat = os.fstat

    def foreign(fd: int) -> os.stat_result:
        st = real_fstat(fd)
        return os.stat_result((*st[:4], st.st_uid + 1, *st[5:]))

    monkeypatch.setattr(os, "fstat", foreign)
    with pytest.raises(validation.ConfigError, match="owned by uid"):
        child_launch.read_file(path)


def test_private_dir_accepts_only_this_users_unshared_dir(tmp_path: pathlib.Path) -> None:
    made = tmp_path / "a" / "b"
    child_launch.private_dir(made)
    assert stat.S_IMODE(made.stat().st_mode) == 0o700
    child_launch.private_dir(made)  # idempotent
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o775)
    with pytest.raises(validation.ConfigError, match="lets others write it"):
        child_launch.private_dir(shared)
    link = tmp_path / "link"
    link.symlink_to(made)
    with pytest.raises(validation.ConfigError, match="symlink"):
        child_launch.private_dir(link)


def test_the_bootstrap_argv_is_fixed_and_safe_path(tmp_path: pathlib.Path) -> None:
    """Nothing model-written reaches the host argv: the interpreter, `-P`, `-E` and the module."""
    argv = child_launch.bootstrap_argv()
    assert argv == [sys.executable, "-P", "-E", "-m", "agent6.ui.cli.child_agent"]
    assert spawn.subcommand_label(argv) == "child agent"


def test_write_child_config_uses_the_private_dir(tmp_path: pathlib.Path) -> None:
    spec = child_records.ChildSpec(
        number=2, session_id="fan-l2", worktree=tmp_path / "child-2", settings=None
    )
    private = tmp_path / "state" / "launch" / "fan"
    written = worktrees.write_child_config(
        config_model.Config(), spec, explicit_leaves=frozenset(), into=private
    )
    assert written == private / "child-2-config.toml"
    assert stat.S_IMODE(written.stat().st_mode) == 0o600
    assert stat.S_IMODE(private.stat().st_mode) == 0o700
    assert child_launch.read_private(written) == written.read_text(encoding="utf-8")


def test_launch_dir_is_under_the_origin_state(tmp_path: pathlib.Path) -> None:
    """The launch files live under the state base every jail hides, never beside the clones."""
    origin_state = paths.state_dir(tmp_path / "repo")
    private = layout.launch_dir(origin_state, "co-p1")
    assert private == origin_state / "launch" / "co-p1"
    assert private.is_relative_to(paths.state_base())


@pytest.mark.parametrize("reports", [True, False])
def test_a_slow_child_is_waited_for_until_its_report_or_exit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, reports: bool
) -> None:
    """A live child without a start report was counted failed after 25 seconds."""
    elapsed = 0.0
    directory = tmp_path / "child"

    def tick(_interval: float) -> None:
        nonlocal elapsed
        elapsed += 30.0
        if reports:
            directory.mkdir()
            (directory / "logs.jsonl").write_text('{"type":"session.start"}\n')

    class Proc:
        pid = 4242

        def poll(self) -> int | None:
            return 7 if elapsed and not reports else None

    def popen(*_args: object, **_kwargs: object) -> Proc:
        return Proc()

    monkeypatch.setattr(spawn.subprocess, "Popen", popen)
    monkeypatch.setattr(spawn.time, "monotonic", lambda: elapsed)
    monkeypatch.setattr(spawn.time, "sleep", tick)
    found, pid, err = spawn.spawn_child(
        child_launch.bootstrap_argv(),
        tmp_path,
        ready=lambda _: directory if directory.exists() else None,
        stop_reason=lambda _: "",
        env={},
    )
    assert pid == 4242
    if reports:
        assert (found, err) == (directory, "")
    else:
        assert found is None and "exited 7" in err


def test_spawn_child_returns_the_pid_with_a_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child that exits before reporting, or never reports, is still known by its pid."""

    class _Exited:
        pid = 4242

        def poll(self) -> int | None:
            return 2

    def fake_popen(argv: list[str], **kw: Any) -> _Exited:
        return _Exited()

    monkeypatch.setattr(spawn.subprocess, "Popen", fake_popen)
    found, pid, err = spawn.spawn_child(
        child_launch.bootstrap_argv(),
        tmp_path,
        ready=lambda _: None,
        stop_reason=lambda _: "",
        env={},
    )
    assert (found, pid) == (None, 4242)
    assert "agent6 child agent exited 2" in err

    def failing_popen(argv: list[str], **kw: Any) -> _Exited:
        raise OSError("no such interpreter")

    monkeypatch.setattr(spawn.subprocess, "Popen", failing_popen)
    found, pid, err = spawn.spawn_child(
        child_launch.bootstrap_argv(),
        tmp_path,
        ready=lambda _: None,
        stop_reason=lambda _: "",
        env={},
    )
    assert (found, pid) == (None, 0)
    assert "failed to start agent6 child agent" in err


def test_siblings_can_create_the_shared_private_launch_dir(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import concurrent.futures
    import threading

    target = tmp_path / "group"
    barrier = threading.Barrier(2)
    exists = pathlib.Path.exists

    def simultaneous(path: pathlib.Path, *, follow_symlinks: bool = True) -> bool:
        found = exists(path, follow_symlinks=follow_symlinks)
        if path == target and not found:
            barrier.wait(timeout=5)
        return found

    monkeypatch.setattr(pathlib.Path, "exists", simultaneous)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(child_launch.private_dir, target) for _ in range(2)]
        for future in futures:
            future.result()
    assert target.stat().st_mode & 0o777 == 0o700
