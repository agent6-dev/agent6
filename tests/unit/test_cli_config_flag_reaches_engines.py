# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The top-level --config reaches every command's config load.

The planner, compare, exec, sessions merge and machine create thread the explicit path into
load_effective.
"""

from __future__ import annotations

import pathlib
from typing import Any

import pytest

from agent6 import paths
from agent6.app import merge_plan
from agent6.app import reporter as app_reporter
from agent6.app.session import setup as session_setup
from agent6.config import layer, validation
from agent6.sandbox import jail_sweep
from agent6.sessions import layout as sessions_layout
from agent6.sessions import process
from agent6.vcs.git import ref_read


def test_merge_planner_passes_the_explicit_config_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    seen: list[tuple[pathlib.Path, ...]] = []

    def fake_load(cwd: pathlib.Path, explicit: tuple[pathlib.Path, ...]) -> Any:
        seen.append(explicit)
        raise validation.ConfigError("stop here")

    monkeypatch.setattr(layer, "load_effective", fake_load)

    # A resolvable path flows through unchanged when the planner reaches the load.
    class _Layout:
        session_dir = tmp_path / "sess"
        logs_path = tmp_path / "sess" / "logs.jsonl"

    layout = _Layout()

    def _dead(d: pathlib.Path) -> bool:
        return False

    monkeypatch.setattr(process, "worker_is_alive", _dead)

    class _Manifest:
        session_id = "sid"
        base_branch = "main"
        base_sha = "0" * 40
        run_branch = "agent6/x"
        merged: None = None
        git_control = "agent6"
        worktree: None = None
        parallel: None = None

    def _exists(cwd: pathlib.Path, b: str) -> bool:
        return True

    monkeypatch.setattr(ref_read, "branch_exists", _exists)
    explicit = tmp_path / "special.toml"
    said: list[str] = []
    # The stand-ins carry only what the planner reads before the load.
    rc = merge_plan.plan_merge(
        tmp_path,
        layout,  # pyrefly: ignore[bad-argument-type]
        _Manifest(),  # pyrefly: ignore[bad-argument-type]
        None,
        None,
        config_paths=(explicit,),
        reporter=app_reporter.Reporter(out=said.append, err=said.append),
    )
    assert rc == 2  # the stubbed ConfigError surfaced as the exit path
    assert seen == [(explicit,)]


def test_acp_run_bridge_passes_the_explicit_config_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """The ACP run bridge loads the explicit config path, so its model.

    Budget and run_commands apply.
    """
    from agent6.ui.acp import rpc
    from agent6.ui.acp import runner as acp_runner
    from agent6.ui.acp import session as acp_session

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    seen: list[tuple[pathlib.Path, ...]] = []

    def fake_load(cwd: pathlib.Path, explicit: tuple[pathlib.Path, ...] = (), **_kw: Any) -> Any:
        seen.append(explicit)
        raise validation.ConfigError("stop here")

    monkeypatch.setattr(session_setup, "load_session_config", fake_load)

    class _Server:
        def __init__(self) -> None:
            self.notes: list[object] = []

        def update(self, _acp_session_id: str, update: object) -> None:
            self.notes.append(update)

    server = _Server()
    cfg_path = tmp_path / "overlay.toml"
    # The ignore covers the `_Server` stand-in; `config_paths` carries the real tuple shape.
    bridge = acp_runner.RunBridge(server=server, config_paths=(cfg_path,))  # pyrefly: ignore[bad-argument-type]
    session = acp_session.Session(acp_id="t", cwd=tmp_path)
    # The runner moves the process to the session's cwd; the monkeypatch moves it back.
    monkeypatch.chdir(tmp_path)
    with pytest.raises(rpc.RpcError, match="stop here"):
        bridge.run(session, "task")
    assert seen == [(cfg_path,)]


def test_hub_spawns_stamp_the_explicit_config_into_argv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A hub stamps every config file into spawned argv in command-line order."""
    from agent6.ui import spawn

    argvs: list[list[str]] = []

    def fake_spawn(
        argv: list[str], cwd: pathlib.Path, **_kw: Any
    ) -> tuple[pathlib.Path | None, str]:
        argvs.append(argv)
        return None, "stubbed"

    cfg = tmp_path / "overlay.toml"
    monkeypatch.setattr(spawn, "spawn_and_locate", fake_spawn)
    spawn.spawn_new_work(tmp_path, "run", "t", config_paths=(cfg, tmp_path / "later.toml"))
    assert len(argvs) == 1
    for argv in argvs:
        flag = argv.index("--config")
        assert argv[flag : flag + 4] == [
            "--config",
            str(cfg),
            "--config",
            str(tmp_path / "later.toml"),
        ]
        assert flag < argv.index("run"), "--config is a top-level flag: before the subcommand"


def test_detached_resume_reapplies_the_overlay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    from agent6.ui import spawn as spawn_mod

    seen: list[list[str]] = []

    class _Proc:
        pid = 4242

        def poll(self) -> int | None:
            return None

    def fake_popen(argv: list[str], **_kw: Any) -> Any:
        seen.append(list(argv))
        return _Proc()

    monkeypatch.setattr(spawn_mod.subprocess, "Popen", fake_popen)

    def _no_sweep(_pid: int) -> None:
        pass

    monkeypatch.setattr(jail_sweep, "keep_out_of_the_sweep", _no_sweep)
    run = sessions_layout.bucket_dir(paths.state_dir(tmp_path), "runs") / "run-1"
    run.mkdir(parents=True)
    (run / "worker.pid").write_text("4242\nturn", encoding="utf-8")  # the fake child owns the run
    cfg = tmp_path / "overlay.toml"
    assert spawn_mod.spawn_detached_resume(tmp_path, "run-1", config_paths=(cfg,)) == ""
    (argv,) = seen
    assert argv[1:3] == ["--config", str(cfg)]
    assert "resume" in argv
