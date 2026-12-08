# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""An explicit --session-id held by another bucket is refused up front.

Ids are one public namespace. Before this refusal, `run --session-id demo`
beside an existing plan `demo` started fine, then every read surface fell
apart: the CLI resolver refused the id as ambiguous, listings showed two
identical rows, and the web silently picked whichever bucket came first.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import time
from unittest import mock

import pytest

from agent6 import paths
from agent6.app import preflight as app_preflight
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model


def _init_repo(path: pathlib.Path) -> None:
    subprocess.run(["git", "init", "-q", "-b", "main", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "t"], check=True)
    (path / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-q", "-m", "init"], check=True)


@pytest.fixture
def repo(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    gdir = tmp_path / "cfg"
    (gdir / "agent6").mkdir(parents=True, exist_ok=True)
    (gdir / "agent6" / "config.toml").write_text(
        '[providers.anthropic]\nbackend = "anthropic"\n'
        '[models.worker]\nmodel = "anthropic/claude-x"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(gdir))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    # No provider key here: the lifecycle's route preflight passes.

    monkeypatch.setattr(session_setup, "check_provider_keys", _no_keys)
    repo = tmp_path / "repo"
    _init_repo(repo)
    monkeypatch.chdir(repo)
    return repo


def _no_keys(_cfg: config_model.Config) -> None:
    return None


def _load_cfg() -> config_model.Config:
    from agent6.config import layer

    return layer.load_effective(pathlib.Path.cwd(), ()).config


def _full(*_args: object, **_kwargs: object) -> str:
    return "full"


def test_run_refuses_an_explicit_id_held_by_another_bucket(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from agent6.app import run

    state = paths.state_dir(repo)
    (state / "sessions" / "plans" / "demo").mkdir(parents=True)

    rc = run.run_task(
        _load_cfg(),
        "do a thing",
        started_at=time.time(),
        frontend=mock.MagicMock(),
        session_id="demo",
        mode="run",
    )

    assert rc == 2
    err = capsys.readouterr().err
    assert "REFUSING: --session-id 'demo' already names a session under plans/" in err
    assert "unique across every bucket" in err
    # Nothing was created under runs/: the refusal fired before any state.
    assert not (state / "sessions" / "runs" / "demo").exists()


def test_run_refuses_an_invalid_id_before_sandbox_and_git_preflight(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A malformed identifier is refused before the unconfined prompt or a host failure."""
    from agent6.app import run as run_mod

    def _must_not_preflight(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("environment preflight ran for an invalid id")

    monkeypatch.setattr(session_runtime, "select_isolation", _must_not_preflight)
    monkeypatch.setattr(app_preflight, "git_preflight", _must_not_preflight)

    rc = run_mod.run_task(
        _load_cfg(),
        "do a thing",
        started_at=time.time(),
        frontend=mock.MagicMock(),
        session_id="bad id",
        mode="run",
    )

    assert rc == 2
    assert "invalid --session-id 'bad id'" in capsys.readouterr().err


def test_an_existing_finished_id_names_a_runnable_resume_command(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A finished run's collision hint includes the --steer that gives it new work."""
    from agent6.app import run as run_mod

    session = paths.state_dir(repo) / "sessions" / "runs" / "done-run"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text(
        json.dumps({"version": 0, "session_id": "done-run", "mode": "run", "user_task": "t"}),
        encoding="utf-8",
    )
    (session / "logs.jsonl").write_text(
        json.dumps({"type": "session.stop", "reason": "finish_session", "verification": "passed"})
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(session_runtime, "select_isolation", _full)

    rc = run_mod.run_task(
        _load_cfg(),
        "do a thing",
        started_at=time.time(),
        frontend=mock.MagicMock(),
        session_id="done-run",
        mode="run",
    )

    assert rc == 2
    err = capsys.readouterr().err
    assert "REFUSING: run 'done-run' already exists." in err
    assert 'agent6 resume done-run --steer "<what to do next>"' in err


def test_a_damaged_existing_id_does_not_name_an_unusable_resume_command(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The refusal for a malformed manifest never points at a resume known to fail on it."""
    from agent6.app import run as run_mod

    session = paths.state_dir(repo) / "sessions" / "runs" / "damaged-run"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text("{not json\n", encoding="utf-8")
    monkeypatch.setattr(session_runtime, "select_isolation", _full)

    rc = run_mod.run_task(
        _load_cfg(),
        "do a thing",
        started_at=time.time(),
        frontend=mock.MagicMock(),
        session_id="damaged-run",
        mode="run",
    )

    assert rc == 2
    err = capsys.readouterr().err
    assert "Choose a different --session-id" in err
    assert "agent6 resume" not in err
