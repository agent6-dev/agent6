# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A run writes worker.pid before it can ask the operator anything.

The pid is what every surface gates on: `sessions list` reads a run without
one as "created", and `agent6 answer` refuses it as "not running". A run
parked on its own dirty-tree start question is neither, it is a live worker
waiting for exactly that answer. Refusals BEFORE the first prompt still write
none, and the teardown clears it on every exit path.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import time
from unittest import mock

import pytest

from agent6 import paths
from agent6.app import execution
from agent6.app import run as run_mod
from agent6.app.session import runtime as session_runtime
from agent6.config import model as config_model
from agent6.sessions import journal, process
from agent6.tools import operator_prompts


def _repo(root: pathlib.Path) -> None:
    root.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=root, check=True)
    (root / "a.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.py"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "seed"], cwd=root, check=True)


def test_run_writes_its_worker_pid_before_it_asks_the_operator(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    _repo(repo)
    monkeypatch.chdir(repo)
    order: list[str] = []

    def _pid(_session_dir: pathlib.Path, _pid: int, _execution: str, *, shared: bool) -> None:
        order.append("pid")

    def _isolation(*_a: object, **_k: object) -> str:
        return "none"

    monkeypatch.setattr(process, "write_worker_pid", _pid)
    monkeypatch.setattr(session_runtime, "select_isolation", _isolation)

    def _execution(*_a: object, **_k: object) -> object:
        order.append("execution")
        raise RuntimeError("stop here")

    monkeypatch.setattr(execution, "run_execution", _execution)
    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": "allow"}})

    def _cancel(_request: operator_prompts.QuestionRequest, /) -> operator_prompts.QuestionAnswer:
        order.append("ask")
        return operator_prompts.QuestionAnswer(("cancel",), "stdin")

    # A front-end whose operator cancels the dirty-tree start question.
    frontend = mock.MagicMock()
    frontend.build_questioner.return_value = _cancel
    # The pid lands BEFORE the question: while a run waits on it, `agent6
    # answer` and the listings must read it as the live worker it is.
    (repo / "a.py").write_text("x = 2\n", encoding="utf-8")
    assert run_mod.run_task(cfg, "t", started_at=time.time(), frontend=frontend, mode="run") == 2
    assert order == ["pid", "ask"]
    # A passing preflight writes the pid, then runs the execution -- in every mode:
    # an ask blocks on questions too, and `agent6 ps` and `steer` gate on the
    # same file. Only run mode took the checkout lock the write sat behind.
    subprocess.run(["git", "checkout", "-q", "--", "a.py"], cwd=repo, check=True)
    for mode in ("run", "plan", "ask"):
        order.clear()
        with pytest.raises(RuntimeError, match="stop here"):
            run_mod.run_task(cfg, "t", started_at=time.time(), frontend=frontend, mode=mode)
        assert order == ["pid", "execution"], mode


def test_a_cancelled_start_question_leaves_no_pid_behind(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancelled start question leaves no pid behind.

    The teardown clears it on every exit path, so a run that asked and was then cancelled does not
    go on reading as live.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    _repo(repo)
    monkeypatch.chdir(repo)

    def _isolation(*_a: object, **_k: object) -> str:
        return "none"

    monkeypatch.setattr(session_runtime, "select_isolation", _isolation)

    def _cancel(_request: operator_prompts.QuestionRequest, /) -> operator_prompts.QuestionAnswer:
        return operator_prompts.QuestionAnswer(("cancel",), "stdin")

    frontend = mock.MagicMock()
    frontend.build_questioner.return_value = _cancel
    (repo / "a.py").write_text("x = 2\n", encoding="utf-8")

    assert (
        run_mod.run_task(
            config_model.Config.model_validate({"sandbox": {"run_commands": "allow"}}),
            "t",
            started_at=time.time(),
            frontend=frontend,
            mode="run",
        )
        == 2
    )

    from agent6.sessions import layout

    runs = layout.bucket_dir(paths.state_dir(repo), "runs")
    pids = list(runs.glob("*/worker.pid"))
    assert [p for p in pids if p.read_text(encoding="utf-8").strip()] == []


def test_a_frontend_teardown_failure_still_clears_the_worker_pid(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A front-end teardown failure still clears the worker pid.

    An in-process front-end outlives the run, so its pid must not remain the session's worker
    identity when closing its console view fails.
    """
    from agent6.app import execution

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    _repo(repo)
    monkeypatch.chdir(repo)

    def _full(*_args: object, **_kwargs: object) -> str:
        return "full"

    def _finished(*_args: object, **_kwargs: object) -> execution.ExecutionEnd:
        return execution.ExecutionEnd(0)

    monkeypatch.setattr(session_runtime, "select_isolation", _full)
    monkeypatch.setattr(execution, "run_execution", _finished)
    frontend = mock.MagicMock()
    frontend.close_console_view.side_effect = OSError("console teardown failed")

    with pytest.raises(OSError, match="console teardown failed"):
        run_mod.run_task(
            config_model.Config.model_validate({"sandbox": {"run_commands": "allow"}}),
            "t",
            started_at=time.time(),
            frontend=frontend,
            session_id="pid-teardown",
            mode="run",
        )

    session = paths.state_dir(repo) / "sessions" / "runs" / "pid-teardown"
    assert not (session / "worker.pid").exists()


def test_a_frontend_teardown_failure_still_pops_the_auto_stash(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stash pop shares the teardown with the pid clear.

    A console teardown that raises must not leave the operator's pre-run changes stashed with
    nothing said.
    """
    from agent6.app import execution

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    _repo(repo)
    monkeypatch.chdir(repo)
    (repo / "a.py").write_text("x = 2\n", encoding="utf-8")

    def _full(*_args: object, **_kwargs: object) -> str:
        return "full"

    def _finished(*_args: object, **_kwargs: object) -> execution.ExecutionEnd:
        return execution.ExecutionEnd(0)

    monkeypatch.setattr(session_runtime, "select_isolation", _full)
    monkeypatch.setattr(execution, "run_execution", _finished)
    frontend = mock.MagicMock()
    frontend.close_console_view.side_effect = OSError("console teardown failed")
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"run_commands": "allow"},
            "git": {"dirty_tree": "stash", "auto_stash_pop": True},
        }
    )

    with pytest.raises(OSError, match="console teardown failed"):
        run_mod.run_task(
            cfg,
            "t",
            started_at=time.time(),
            frontend=frontend,
            session_id="stash-teardown",
            mode="run",
        )

    assert (repo / "a.py").read_text(encoding="utf-8") == "x = 2\n"
    stashes = subprocess.run(
        ["git", "stash", "list"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout
    assert stashes == ""


def test_a_failed_detach_leaves_the_pid_of_the_worker_that_took_the_session(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed detach erased the pid of the worker that had taken the session.

    A detaching run releases its locks before it spawns the background resume. Another resume
    can take the session in between: the spawned one loses the lock, and the detaching run then
    cleared worker.pid without reading whose it was. Every surface read the live session as dead.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    _repo(repo)
    monkeypatch.chdir(repo)

    def _full(*_args: object, **_kwargs: object) -> str:
        return "full"

    def _detached(*_args: object, execution_id: str, **_kwargs: object) -> execution.ExecutionEnd:
        end = journal.SessionStop(execution_id=execution_id, reason="detached", last_turn=1)
        return execution.ExecutionEnd(0, detached=end)

    monkeypatch.setattr(session_runtime, "select_isolation", _full)
    monkeypatch.setattr(execution, "run_execution", _detached)
    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": "allow"}})
    runs = paths.state_dir(repo) / "sessions" / "runs"
    winner = os.getppid()
    at_spawn: list[int | None] = []

    def _nobody_else(_cwd: pathlib.Path, session_id: str, _flags: object) -> str:
        at_spawn.append(process.read_worker_pid(runs / session_id))
        return "agent6 exe not found"

    def _lost_the_session(_cwd: pathlib.Path, session_id: str, _flags: object) -> str:
        process.write_worker_pid(runs / session_id, winner)
        return f"run {session_id!r} is already being driven by another agent6 process"

    for session_id, spawn, left, code in (
        ("detach-alone", _nobody_else, None, 130),
        ("detach-lost", _lost_the_session, winner, 0),
    ):
        frontend = mock.MagicMock()
        frontend.spawn_detached_resume.side_effect = spawn
        rc = run_mod.run_task(
            cfg, "t", started_at=time.time(), frontend=frontend, session_id=session_id, mode="run"
        )
        assert rc == code, session_id
        assert process.read_worker_pid(runs / session_id) == left, session_id
    # The detaching run kept its own pid through the spawn, and cleared it when nobody took over.
    assert at_spawn == [os.getpid()]


def test_a_refused_start_leaves_the_pid_of_the_run_that_took_its_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A start refused over tracked changes erased the pid of the run that took its id.

    The refusal removes the session directory, the writer lock's file with it, so a second run
    under the same id can start while the first is still closing its view. The first one's
    teardown then cleared the pid in the new directory, though it had never written one.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("AGENT6_DETACHED_AWAY", raising=False)
    repo = tmp_path / "repo"
    _repo(repo)
    monkeypatch.chdir(repo)
    (repo / "a.py").write_text("x = 2\n", encoding="utf-8")

    def _full(*_args: object, **_kwargs: object) -> str:
        return "full"

    monkeypatch.setattr(session_runtime, "select_isolation", _full)
    session = paths.state_dir(repo) / "sessions" / "runs" / "pid-refused"
    replacement = os.getppid()

    def _the_id_is_taken_again() -> None:
        assert not session.exists()
        session.mkdir(parents=True)
        process.write_worker_pid(session, replacement)

    # Nobody can answer the dirty-tree question: the start refuses and discards its directory.
    frontend = mock.MagicMock()
    frontend.capabilities.can_ask = False
    frontend.should_spawn_tui.return_value = False
    frontend.close_console_view.side_effect = _the_id_is_taken_again

    rc = run_mod.run_task(
        config_model.Config.model_validate({"sandbox": {"run_commands": "allow"}}),
        "t",
        started_at=time.time(),
        frontend=frontend,
        session_id="pid-refused",
        mode="run",
    )

    assert rc == 2
    assert process.read_worker_pid(session) == replacement
