# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Both lifecycles hand a detached run to the same background resume helper."""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import time
import types
from collections.abc import Callable, Sequence
from typing import Any
from unittest import mock

import pytest

from agent6 import budget_summary, kinds, paths
from agent6.app import execution, execution_finish, frontend, reporter, resume, run, stamps
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.harness import loop as harness_loop
from agent6.harness import loop_snapshot
from agent6.sessions import event_log, ipc_approvals, ipc_steer, journal, lock, manifest, process
from agent6.sessions import layout as sessions_layout
from agent6.tools import operator_prompts
from agent6.tools import policy as tools_policy
from agent6.ui.acp import frontend as acp_frontend
from agent6.ui.cli import entry, session_prompt
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import status as session_status
from tests import child_env, launch_env
from tests.unit import test_parent_stop as parent_stop
from tests.unit import test_stop_reply as stop_reply

# The end a detach at turn 3 leaves out of the journal.
_LEFT_OUT = journal.SessionStop(execution_id="exec-test", reason="detached", last_turn=3)


def _frontend(calls: list[tuple[str, Any]], *, spawn_err: str = "") -> frontend.SessionFrontend:
    def _spawn(_cwd: pathlib.Path, sid: str, flags: Sequence[str]) -> str:
        calls.append(("spawn", (sid, list(flags))))
        return spawn_err

    def _ask_away(_dir: pathlib.Path, scopes: tuple[str, ...]) -> None:
        calls.append(("ask", scopes))

    front = acp_frontend.acp_frontend(
        say=lambda _line: None,
        ask=lambda _p, _o, _s, _c, _u=None: None,
        capabilities=frontend.FrontendCapabilities(),
        agent6_exe=lambda: "agent6",
        spawn_detached_resume=_spawn,
    )
    # The ACP front-end has no away-mode prompt; record when the lifecycle asks.
    return dataclasses.replace(front, prompt_detach_away_mode=_ask_away)


_ASK = config_model.Config.model_validate({"sandbox": {"run_commands": "ask"}})


def test_ask_policy_is_asked_before_the_spawn_and_the_flags_ride_along(
    tmp_path: pathlib.Path,
) -> None:
    calls: list[tuple[str, Any]] = []
    said: list[str] = []
    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="runny-one-AAAAAA")
    layout.ensure()
    execution_finish.detach_to_background(
        _LEFT_OUT,
        frontend=_frontend(calls),
        cfg=_ASK,  # nothing granted
        loaded=_ASK,
        mode="run",
        sandbox_overrides=None,
        isolation="partial",
        layout=layout,
        cwd=tmp_path,
        flags=["--max-usd", "0.25"],
        reporter=reporter.Reporter(out=said.append, err=said.append),
    )
    assert [c[0] for c in calls] == ["ask", "spawn"]
    assert calls[1][1] == ("runny-one-AAAAAA", ["--max-usd", "0.25"])
    assert any("continues in the background" in s for s in said)
    assert any("agent6 attach runny-one-AAAAAA" in s for s in said)


def test_a_torn_command_pair_is_asked_about_before_the_spawn(tmp_path: pathlib.Path) -> None:
    """Both command markers read as the deny; the allow marker alone skipped the question."""
    calls: list[tuple[str, Any]] = []
    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="runny-one-AAAAAA")
    layout.ensure()
    approvals = ipc_approvals.approvals_path(layout.session_dir)
    approvals.mkdir(parents=True, exist_ok=True)
    for name in ("session.allow.command", "session.deny.command"):
        (approvals / name).write_text("1")
    execution_finish.detach_to_background(
        _LEFT_OUT,
        frontend=_frontend(calls),
        cfg=_ASK,
        loaded=_ASK,
        mode="run",
        sandbox_overrides=None,
        isolation="partial",
        layout=layout,
        cwd=tmp_path,
        flags=[],
        reporter=reporter.Reporter(out=lambda _line: None, err=lambda _line: None),
    )
    assert [c[0] for c in calls] == ["ask", "spawn"]


def _detaches_at_full(monkeypatch: pytest.MonkeyPatch, *, set_up: bool) -> None:
    """Put an execution at `full` that detaches at once in place of every execution; no jail starts.

    Args:
        monkeypatch: Holds the stand-ins.
        set_up: Whether the setup command of the session's worktree has succeeded by then.
    """

    def run_execution(
        _cfg: config_model.Config,
        layout: sessions_layout.SessionLayout,
        inputs: execution.ExecutionInputs,
        **_kw: object,
    ) -> execution.ExecutionEnd:
        record = manifest.read_manifest(layout.session_dir)
        stamps.write_manifest(
            layout.manifest_path, record.model_copy(update={"worktree_set_up": set_up})
        )
        snapshot = loop_snapshot.SessionSnapshot(
            system="system",
            messages=[{"role": "user", "content": "look"}],
            tool_calls=0,
            next_turn=1,
            root_task_id=None,
            original_task="look",
            verify_command=(),
        )
        inputs.resume_state_path.write_text(snapshot.model_dump_json(), encoding="utf-8")
        return execution.ExecutionEnd(0, detached=_LEFT_OUT)

    monkeypatch.setattr(execution, "run_execution", run_execution)
    monkeypatch.setattr(session_runtime, "select_isolation", _returning("full"))
    monkeypatch.setattr(tools_policy, "startup_isolation", _returning("full"))


def _start_in_a_worktree(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    calls: list[tuple[str, Any]],
    mode: kinds.LoopMode,
    run_commands: str = "auto",
) -> pathlib.Path:
    """Start a session in a worktree that has a setup command to run; return its config file."""
    config = tmp_path / "full.toml"
    config.write_text(
        '[providers.p]\nbackend = "openai"\nbase_url = "http://127.0.0.1:1"\nauth_style = "none"\n'
        '[models.default]\nmodel = "p/m"\n[git.worktree]\nsetup_command = ["true"]\n'
        f'[sandbox]\nrun_commands = "{run_commands}"\n',
        encoding="utf-8",
    )
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    child_env.git(repo, "switch", "-qc", "feature")
    (repo / "README.md").write_text("changed\n", encoding="utf-8")
    child_env.git(repo, "commit", "-qam", "change")
    child_env.git(repo, "switch", "-q", "main")
    monkeypatch.chdir(repo)
    effective = session_setup.load_session_config(repo, (config,), mode=mode)
    code = run.run_task(
        effective.config,
        # An ask gets a worktree of its own only for a review.
        "/review feature" if mode == "ask" else "look",
        frontend=_frontend(calls),
        started_at=time.time(),
        session_id="runny-one-AAAAAA",
        mode=mode,
        worktree=mode != "ask",
        config_paths=(config,),
        effective=effective,
    )
    assert code == 0
    return config


@pytest.mark.parametrize(
    ("mode", "run_commands", "set_up", "expected"),
    [
        ("ask", "auto", True, ["spawn"]),
        ("plan", "auto", True, ["spawn"]),
        ("plan", "auto", False, ["ask", "spawn"]),
        ("plan", "ask", True, ["ask", "spawn"]),
        ("run", "auto", True, ["spawn"]),
        ("run", "ask", True, ["ask", "spawn"]),
    ],
)
def test_a_detach_asks_only_where_the_background_resume_will(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: kinds.LoopMode,
    run_commands: str,
    set_up: bool,
    expected: list[str],
) -> None:
    """An execution that sets its worktree up asks for each command; the one after it does not."""
    calls: list[tuple[str, Any]] = []
    _detaches_at_full(monkeypatch, set_up=set_up)
    _start_in_a_worktree(tmp_path, monkeypatch, calls, mode, run_commands)
    assert [call for call, _ in calls] == expected


@pytest.mark.parametrize(("set_up", "expected"), [(True, ["spawn"]), (False, ["ask", "spawn"])])
def test_a_resume_that_sets_its_worktree_up_detaches_by_the_same_rule(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, set_up: bool, expected: list[str]
) -> None:
    """The setup was still due when the resume started, so its own config asks as a start's does."""
    calls: list[tuple[str, Any]] = []
    _detaches_at_full(monkeypatch, set_up=False)
    config = _start_in_a_worktree(tmp_path, monkeypatch, calls, "plan")
    calls.clear()
    _detaches_at_full(monkeypatch, set_up=set_up)
    code = resume.resume_task(
        (config,),
        "runny-one-AAAAAA",
        frontend=_frontend(calls),
        force=False,
        started_at=time.time(),
    )
    assert code == 0 and [call for call, _ in calls] == expected


@pytest.mark.parametrize(
    ("saved", "offer"),
    [
        (True, "resume with:  agent6 resume runny-one-AAAAAA"),
        (False, "cannot resume: no resume snapshot; start the task again"),
    ],
)
def test_a_failed_spawn_is_reported_and_never_called_a_continuation(
    tmp_path: pathlib.Path, saved: bool, offer: str
) -> None:
    """The reattach line prints after the spawn, so a failed spawn never claims a background run.

    A detach before the first snapshot offered the resume that had just refused.
    """
    calls: list[tuple[str, Any]] = []
    said: list[str] = []
    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="runny-one-AAAAAA")
    layout.ensure()
    if saved:
        (layout.session_dir / "loop_state.json").write_text("{}", encoding="utf-8")
    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": "allow"}})
    process.write_worker_pid(layout.session_dir, os.getpid(), "exec-test")
    code = execution_finish.detach_to_background(
        _LEFT_OUT,
        frontend=_frontend(calls, spawn_err="agent6 exe not found"),
        cfg=cfg,
        loaded=cfg,
        mode="run",
        sandbox_overrides=None,
        isolation="partial",
        layout=layout,
        cwd=tmp_path,
        flags=[],
        reporter=reporter.Reporter(out=said.append, err=said.append),
    )
    assert [c[0] for c in calls] == ["spawn"]  # allow-policy: nothing to ask
    assert said == [
        "[agent6] agent6 exe not found",
        f"\n{offer}",
    ]
    assert code == 130


def test_a_recorded_away_mode_is_the_runs_away_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The detached run's away mode is read from the session dir, not only the environment.

    A run detached from a terminal carries the operator's choice in `approvals/away.mode`; a later
    resume from cron or a script reads it there, as the approver does.
    """
    monkeypatch.delenv("AGENT6_DETACHED_AWAY", raising=False)
    session_dir = tmp_path / "run"
    session_dir.mkdir()

    assert ipc_approvals.effective_away(session_dir) == ""

    ipc_approvals.set_away_mode(session_dir, "wait")
    assert ipc_approvals.effective_away(session_dir) == "wait"

    # A launcher's env still wins: it is this invocation's own intent.
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "deny")
    assert ipc_approvals.effective_away(session_dir) == "deny"


def test_an_invalid_detached_away_env_is_not_an_away_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A typo must not tell preflight that an unattended run has a policy."""
    session_dir = tmp_path / "run"
    session_dir.mkdir()
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "denny")

    assert ipc_approvals.effective_away(session_dir) == ""
    ipc_approvals.set_away_mode(session_dir, "wait")
    assert ipc_approvals.effective_away(session_dir) == "wait"


def test_a_resume_names_what_the_tree_holds_that_no_commit_does(tmp_path: pathlib.Path) -> None:
    """A fresh run asks about the operator's uncommitted changes rather than sweeping them in.

    Swept in, they land in the run's next auto-commit under the agent's identity and read as the
    run's own work; the crashed execution's own uncommitted tail lands there too, so the prompt
    names them.
    """
    import subprocess

    from agent6.vcs.git import merge_ops, ref_read, tree_read

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "seed"],
        cwd=repo,
        check=True,
    )
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    ref = ref_read.chain_ref_for("resume-run-A1")
    (repo / "a.py").write_text("x = 2\n", encoding="utf-8")  # the run's own execution-1 work
    merge_ops.chain_commit(repo, "turn 1", ref=ref, fallback_parent=base)

    assert tree_read.chain_dirty_paths(repo, ref, base, 5) == []

    (repo / "a.py").write_text("x = 2\n# the operator's note\n", encoding="utf-8")

    assert tree_read.chain_dirty_paths(repo, ref, base, 5) == ["a.py"]


def test_the_worker_pid_survives_the_handoff_and_goes_when_it_fails(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker pid is cleared after the spawn, so a detaching run never reads as dead.

    After a refusal the end is in the journal before the pid goes: a reader that finds no worker
    finds the end.
    """
    calls: list[tuple[str, Any]] = []
    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="runny-one-AAAAAA")
    layout.ensure()
    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": "allow"}})
    event_log.EventSink(layout.logs_path).emit(
        journal.SessionStart(
            session_id=layout.session_id, mode="run", user_task="t", execution_id="exec-test"
        )
    )
    process.write_worker_pid(layout.session_dir, os.getpid(), "exec-test")
    clear = process.clear_worker_pid
    read_without_worker: list[str] = []

    def _clear(session_dir: pathlib.Path) -> None:
        clear(session_dir)
        scan = session_log.scan_session_log(layout.logs_path)
        read_without_worker.append(
            session_status.status_for_session_dir(session_dir, scan.status_facts())[0]
        )

    monkeypatch.setattr(process, "clear_worker_pid", _clear)

    handed_over = execution_finish.detach_to_background(
        _LEFT_OUT,
        frontend=_frontend(calls),
        cfg=cfg,
        loaded=cfg,
        mode="run",
        sandbox_overrides=None,
        isolation="partial",
        layout=layout,
        cwd=tmp_path,
        flags=[],
        reporter=reporter.Reporter(out=lambda _s: None, err=lambda _s: None),
    )
    # the child overwrites it
    assert process.read_worker_pid(layout.session_dir) == os.getpid()
    assert (handed_over, session_log.scan_session_log(layout.logs_path).finished) == (0, False)

    refused = execution_finish.detach_to_background(
        _LEFT_OUT,
        frontend=_frontend(calls, spawn_err="agent6 exe not found"),
        cfg=cfg,
        loaded=cfg,
        mode="run",
        sandbox_overrides=None,
        isolation="partial",
        layout=layout,
        cwd=tmp_path,
        flags=[],
        reporter=reporter.Reporter(out=lambda _s: None, err=lambda _s: None),
    )
    assert process.read_worker_pid(layout.session_dir) is None
    assert (refused, read_without_worker) == (130, ["stopped"])


def _returning(value: object) -> Callable[..., object]:
    def stub(*_a: object, **_k: object) -> object:
        return value

    return stub


@pytest.mark.parametrize("other_worker", ["in_preflight", "running", "ended"])
def test_a_refused_detach_leaves_the_record_to_a_worker_that_took_the_session(
    tmp_path: pathlib.Path, other_worker: str
) -> None:
    """The end of a refused detach would close, or follow, the execution of another worker."""
    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="runny-one-AAAAAA")
    layout.ensure()
    process.write_worker_pid(layout.session_dir, os.getpid(), "exec-test")
    writer: int | None = None
    if other_worker == "in_preflight":
        writer = lock.acquire_single_writer(layout.session_dir)
    elif other_worker == "running":
        process.write_worker_pid(layout.session_dir, os.getppid(), "exec-other")
    else:
        (layout.session_dir / process.WORKER_PID_FILE).unlink()
    said: list[str] = []
    try:
        code = execution_finish.detach_to_background(
            _LEFT_OUT,
            frontend=_frontend([], spawn_err="run is already being driven"),
            cfg=_ASK,
            loaded=_ASK,
            mode="run",
            sandbox_overrides=None,
            isolation="partial",
            layout=layout,
            cwd=tmp_path,
            flags=[],
            reporter=reporter.Reporter(out=said.append, err=said.append),
        )
    finally:
        lock.release_single_writer(writer)
    assert not layout.logs_path.exists()
    assert (code, said) == (0, ["[agent6] run is already being driven"])


def _stub_execution_internals(
    monkeypatch: pytest.MonkeyPatch,
    result: loop_snapshot.SessionResult | Exception,
    built: dict[str, Any] | None = None,
) -> None:
    class _Workflow:
        turns_reached = 3
        execution_id = "exec-test"

        def __init__(self, **kw: Any) -> None:
            if built is not None:
                built.update(kw)
            self._undo_forker: Callable[[], tuple[str, str] | str] | None = kw["bridge"].undo_forker

        def run(
            self, _task: str, *, operator_task: str | None = None
        ) -> loop_snapshot.SessionResult:
            if isinstance(result, Exception):
                raise result
            if result.reason == "undone" and self._undo_forker is not None:
                self._undo_forker()  # what the loop does before an `undone` end
            return result

    def cost_summary(_tracker: object, **_kw: object) -> str:
        return "[agent6] cost $0.01"

    monkeypatch.setattr(budget_summary, "format_summary", cost_summary)
    session = types.SimpleNamespace(
        budget=types.SimpleNamespace(
            estimate_usd=lambda: (0.01, False),
            settle=lambda: False,
        ),
        provider=None,
        summarizer_provider=None,
        reviewers=[],
        close=lambda: None,
    )
    tools = types.SimpleNamespace(
        curator=None,
        dispatcher=types.SimpleNamespace(
            stop=lambda: None, settle_background=lambda: None, close=lambda: None
        ),
        compact_drop_at_chars=1,
        compact_summarize_at_chars=1,
        keep_recent_chars=1,
        cfg=config_model.Config(),
    )
    monkeypatch.setattr(session_runtime, "build_session_providers", _returning(session))
    monkeypatch.setattr(session_setup, "wants_session_network", _returning(False))
    monkeypatch.setattr(session_setup, "start_mcp_manager_if_enabled", _returning(None))
    monkeypatch.setattr(
        session_runtime, "prepare_local_execution", mock.MagicMock(return_value=mock.MagicMock())
    )
    monkeypatch.setattr(session_runtime, "build_session_tools", _returning(tools))
    monkeypatch.setattr(harness_loop, "Harness", _Workflow)
    monkeypatch.setattr(session_runtime, "session_facts_provider", _returning(lambda: None))


def test_a_loop_crash_prints_the_end_that_it_journals(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A loop exception is a crashed session and exit 1, said before the CLI reports the error."""
    _stub_execution_internals(monkeypatch, RuntimeError("provider stream broke"))
    layout = sessions_layout.SessionLayout(
        state_dir=tmp_path / "state", session_id="crash-one-AAAAAA"
    )
    layout.ensure()
    said: list[str] = []
    front = acp_frontend.acp_frontend(
        say=lambda _line: None,
        ask=lambda _p, _o, _s, _c, _u=None: None,
        capabilities=frontend.FrontendCapabilities(),
        agent6_exe=lambda: "agent6",
        spawn_detached_resume=lambda _cwd, _sid, _flags: "",
    )
    cwd = tmp_path / "repo"
    cwd.mkdir()

    with pytest.raises(RuntimeError, match="provider stream broke"):
        execution.run_execution(
            config_model.Config(),
            layout,
            execution.ExecutionInputs(
                explicit_leaves=frozenset(),
                session_id=layout.session_id,
                mode="run",
                role="worker",
                isolation="partial",
                tui_enabled=False,
                interactive=False,
                task="do the thing",
                gate=lambda cfg, _b, _a: cfg,
                chain_branch=None,
                base_sha="",
                untracked_at_start=frozenset(),
                resume_state_path=layout.session_dir / "loop_state.json",
                undo_forker=lambda: "nothing to undo",
                prompts=operator_prompts.OperatorPrompts(session_dir=layout.session_dir),
                ask_transcript_task="",
            ),
            execution_id="test",
            frontend=front,
            reporter=reporter.Reporter(out=said.append, err=said.append),
            events=event_log.EventSink(layout.logs_path),
            transcript_sink=None,  # pyrefly: ignore[bad-argument-type]
            cwd=cwd,
            state_dir=tmp_path / "state",
        )

    ended = json.loads(layout.logs_path.read_text(encoding="utf-8").splitlines()[-1])
    assert ended["reason"] == "crashed"
    assert any("run crashed" in line for line in said)


def test_a_detached_ask_execution_hands_the_run_over_instead_of_answering_with_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/detach` at the pause menu is offered in every mode, the ask branch included.

    Otherwise a detached ask prints the loop's bookkeeping line as the model's answer and never asks
    the caller to spawn the continuation.
    """
    _stub_execution_internals(
        monkeypatch,
        loop_snapshot.SessionResult(
            completed=False,
            reason="detached",
            summary="operator detached at turn 3; resuming in the background",
            turns=3,
            tool_calls=7,
            unrecorded=_LEFT_OUT,
        ),
    )
    layout = sessions_layout.SessionLayout(
        state_dir=tmp_path / "state", session_id="asky-one-AAAAAA"
    )
    layout.ensure()
    saved: list[tuple[str, str]] = []
    said: list[str] = []

    def _save(_layout: sessions_layout.SessionLayout, question: str, answer: str) -> None:
        saved.append((question, answer))

    front = acp_frontend.acp_frontend(
        say=lambda _line: None,
        ask=lambda _p, _o, _s, _c, _u=None: None,
        capabilities=frontend.FrontendCapabilities(),
        agent6_exe=lambda: "agent6",
        spawn_detached_resume=lambda _cwd, _sid, _flags: "",
    )
    cwd = tmp_path / "repo"
    cwd.mkdir()

    end = execution.run_execution(
        config_model.Config(),
        layout,
        execution.ExecutionInputs(
            explicit_leaves=frozenset(),
            session_id=layout.session_id,
            mode="ask",
            role="worker",
            isolation="partial",
            tui_enabled=False,
            interactive=False,
            task="what does this repo do?",
            gate=lambda cfg, _b, _a: cfg,
            chain_branch=None,
            base_sha="",
            untracked_at_start=frozenset(),
            resume_state_path=layout.session_dir / "loop_state.json",
            undo_forker=lambda: "nothing to undo",
            prompts=operator_prompts.OperatorPrompts(session_dir=layout.session_dir),
            ask_transcript_task="what does this repo do?",
        ),
        execution_id="test",
        frontend=dataclasses.replace(front, save_ask_transcript=_save),
        reporter=reporter.Reporter(out=said.append, err=said.append),
        events=event_log.EventSink(layout.logs_path),
        transcript_sink=None,  # pyrefly: ignore[bad-argument-type]
        cwd=cwd,
        state_dir=tmp_path / "state",
    )

    assert (end.rc, end.detached) == (0, _LEFT_OUT)
    assert saved == []
    assert not any("operator detached at turn" in s for s in said)


def test_an_undone_ask_execution_names_the_fork_instead_of_answering_with_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/undo` at the pause menu is offered in every mode, the ask branch included.

    Otherwise an undone ask prints the loop's bookkeeping line as the model's answer and never names
    the fork to continue from.
    """
    _stub_execution_internals(
        monkeypatch,
        loop_snapshot.SessionResult(
            completed=False,
            reason="undone",
            summary="operator undid the last message at turn 3",
            turns=3,
            tool_calls=7,
        ),
    )
    layout = sessions_layout.SessionLayout(
        state_dir=tmp_path / "state", session_id="asky-two-AAAAAA"
    )
    layout.ensure()
    saved: list[tuple[str, str]] = []
    said: list[str] = []

    def _save(_layout: sessions_layout.SessionLayout, question: str, answer: str) -> None:
        saved.append((question, answer))

    front = acp_frontend.acp_frontend(
        say=lambda _line: None,
        ask=lambda _p, _o, _s, _c, _u=None: None,
        capabilities=frontend.FrontendCapabilities(),
        agent6_exe=lambda: "agent6",
        spawn_detached_resume=lambda _cwd, _sid, _flags: "",
    )
    cwd = tmp_path / "repo"
    cwd.mkdir()

    end = execution.run_execution(
        config_model.Config(),
        layout,
        execution.ExecutionInputs(
            explicit_leaves=frozenset(),
            session_id=layout.session_id,
            mode="ask",
            role="worker",
            isolation="partial",
            tui_enabled=False,
            interactive=False,
            task="what does this repo do?",
            gate=lambda cfg, _b, _a: cfg,
            chain_branch=None,
            base_sha="",
            untracked_at_start=frozenset(),
            resume_state_path=layout.session_dir / "loop_state.json",
            undo_forker=lambda: ("fork-two-BBBBBB", "what does this repo do?"),
            prompts=operator_prompts.OperatorPrompts(session_dir=layout.session_dir),
            ask_transcript_task="what does this repo do?",
        ),
        execution_id="test",
        frontend=dataclasses.replace(front, save_ask_transcript=_save),
        reporter=reporter.Reporter(out=said.append, err=said.append),
        events=event_log.EventSink(layout.logs_path),
        transcript_sink=None,  # pyrefly: ignore[bad-argument-type]
        cwd=cwd,
        state_dir=tmp_path / "state",
    )

    assert end.rc == 0
    assert saved == []
    assert any("continue as fork-two-BBBBBB" in s for s in said)
    assert not any("operator undid" in s for s in said)


@pytest.mark.parametrize(
    ("stdout_is_tty", "stderr_is_tty"), [(True, True), (False, True), (True, False)]
)
def test_an_answer_streamed_to_the_terminal_is_not_printed_on_it_again(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    stdout_is_tty: bool,
    stderr_is_tty: bool,
) -> None:
    """A pipe keeps the answer on stdout; on the terminal the stream already showed it.

    The stream writes to stderr, so `2> log` on a terminal leaves stdout the only place the
    answer shows.
    """
    import sys

    _stub_execution_internals(
        monkeypatch,
        loop_snapshot.SessionResult(
            completed=True, reason="answered", summary="CoreTest", turns=1, tool_calls=1
        ),
    )
    monkeypatch.setattr(sys.stdout, "isatty", lambda: stdout_is_tty)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: stderr_is_tty)
    layout = sessions_layout.SessionLayout(state_dir=tmp_path / "state", session_id="asky-AAAAAA")
    layout.ensure()
    out: list[str] = []

    def _save(_layout: sessions_layout.SessionLayout, _question: str, _answer: str) -> None:
        return None

    front = dataclasses.replace(
        acp_frontend.acp_frontend(
            say=lambda _line: None,
            ask=lambda _p, _o, _s, _c, _u=None: None,
            capabilities=frontend.FrontendCapabilities(),
            agent6_exe=lambda: "agent6",
            spawn_detached_resume=lambda _cwd, _sid, _flags: "",
        ),
        save_ask_transcript=_save,
    )
    cwd = tmp_path / "repo"
    cwd.mkdir()
    end = execution.run_execution(
        config_model.Config(),
        layout,
        execution.ExecutionInputs(
            explicit_leaves=frozenset(),
            session_id=layout.session_id,
            mode="ask",
            role="worker",
            isolation="partial",
            tui_enabled=False,
            interactive=False,
            task="name the class",
            gate=lambda c, _b, _a: c,
            chain_branch=None,
            base_sha="",
            untracked_at_start=frozenset(),
            resume_state_path=layout.session_dir / "loop_state.json",
            undo_forker=lambda: "nothing to undo",
            prompts=operator_prompts.OperatorPrompts(session_dir=layout.session_dir),
            ask_transcript_task="name the class",
        ),
        execution_id="test",
        frontend=front,
        reporter=reporter.Reporter(out=out.append, err=lambda _s: None),
        events=event_log.EventSink(layout.logs_path),
        transcript_sink=None,  # pyrefly: ignore[bad-argument-type]
        cwd=cwd,
        state_dir=tmp_path / "state",
    )
    assert end.rc == 0
    assert out.count("CoreTest") == (0 if stdout_is_tty and stderr_is_tty else 1)


def test_a_detach_whose_resume_is_refused_reads_stopped_with_the_reason(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A config broken during the run left the detached session `dead`, and the command exited 0."""
    session = parent_stop.prepare(tmp_path, monkeypatch)
    broken = paths.repo_config_path(pathlib.Path.cwd())
    asked: list[str] = []

    def detach(_body: dict[str, Any]) -> launch_env.Reply:
        broken.parent.mkdir(parents=True, exist_ok=True)
        broken.write_text("[harness]\nno_such_key = 1\n", encoding="utf-8")
        assert ipc_steer.submit_steer(session, "detach")
        return "read_file", {"path": "."}

    def ask(prompt: str) -> str:
        asked.append(prompt)
        return "/exit"

    monkeypatch.setattr(session_prompt, "prompting_is_possible", lambda: True)
    monkeypatch.setattr("builtins.input", ask)
    assert stop_reply.run(session, detach) == 130

    refusal = "Config validation failed: (merged config layers)"
    told = capsys.readouterr()
    assert f"[agent6] {refusal}\n" in told.err
    assert told.out.endswith(f"\nresume with:  agent6 resume {session.name}\n")
    assert asked == []

    events = [json.loads(line) for line in (session / "logs.jsonl").read_text().splitlines()]
    (start,) = [event for event in events if event["type"] == "session.start"]
    summary = f"operator detached at turn 1; the background resume was refused: {refusal}"
    end = events[-1]
    assert (end["type"], end["reason"], end["summary"]) == ("session.stop", "detached", summary)
    assert (end["execution_id"], end["last_turn"]) == (start["execution_id"], 1)
    # As every other end does, it names the tree the next resume compares the checkout with.
    assert end["tree"] == child_env.git(pathlib.Path.cwd(), "rev-parse", "HEAD^{tree}")
    assert process.read_worker_pid(session) is None

    broken.unlink()
    assert entry.cli_main(["sessions", "list"]) == 0
    (row,) = [line for line in capsys.readouterr().out.splitlines() if session.name in line]
    assert "stopped" in row and "dead" not in row
    assert entry.cli_main(["sessions", "show", session.name]) == 0
    shown = capsys.readouterr().out
    assert "stopped" in shown and f"ended:      {summary}\n" in shown

    # Nothing sealed the session: it continues once the config is right.
    assert stop_reply.run(session, lambda _body: launch_env.FINISH, resume=True) == 0
    assert parent_stop._end(session)["reason"] == "finish_session"
