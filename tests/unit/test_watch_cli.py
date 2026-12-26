# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""CLI tests for the unified `agent6 attach <target>` (run + machine, --json)."""

from __future__ import annotations

import json
import os
import pathlib
import threading
import time
import types
from typing import Any

import pytest

from agent6 import paths
from agent6.sessions import journal, journal_operator, process
from agent6.ui.cli import entry
from agent6.viewmodel import tail

# A branch -> terminal machine: no model/jail, reaches a journaled end at once.
TINY = """
machine = "tiny"
version = 1
initial = "route"

[budget]
max_transitions = 10

[vars.code]
n = { type = "int", default = 0 }

[states.route]
kind = "branch"
when = [
  { if = "n == 0", goto = "done" },
  { else = true, goto = "done" },
]

[states.done]
kind = "terminal"
status = "ok"
reason = "routed"
"""


def _make_run(tmp_path: pathlib.Path, session_id: str, events: list[dict[str, object]]) -> None:
    runs = paths.state_dir(tmp_path) / "sessions" / "runs" / session_id
    runs.mkdir(parents=True)
    body = "".join(json.dumps(e) + "\n" for e in events)
    (runs / "logs.jsonl").write_text(body, encoding="utf-8")


def test_watch_run_json_snapshot(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A target that resolves to a run id (here by exact match) yields the folded
    # SessionState as JSON -- the same wire form a web client reads.
    monkeypatch.chdir(tmp_path)
    _make_run(
        tmp_path,
        "willing-glen-001",
        [
            {"type": "session.start", "mode": "run", "user_task": "demo\n" + "words " * 900},
            {"type": "budget.update", "usd_total": 0.25},
            {"type": "tool.call", "name": "grep", "args_preview": {"q": "x"}},
        ],
    )
    assert entry.main(["attach", "willing-glen-001", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["task"] == "demo\n" + "words " * 900
    assert "user_task" not in out and "task_clipped" not in out
    assert out["budget"]["session"]["usd"] == 0.25
    assert out["budget"]["tracker"]["usd"] == 0.25
    for command in (
        ["sessions", "list", "--json"],
        ["sessions", "show", "willing-glen-001", "--json"],
    ):
        assert entry.main(command) == 0
        result = json.loads(capsys.readouterr().out)
        row = result[0] if isinstance(result, list) else result
        assert row["task"] == out["task"]
        spent = row["cost_usd"] if isinstance(result, list) else row["budget"]["session"]["usd"]
        assert spent == 0.25
        assert "user_task" not in row and "task_clipped" not in row
    assert out["tool_calls"][0]["name"] == "grep"


@pytest.mark.parametrize("resumed", [False, True])
def test_headless_approve_exposes_a_blocking_question_without_answering_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    resumed: bool,
) -> None:
    """Only current unanswered waiting questions trigger the driver's public JSON predicate."""
    import threading

    from agent6 import portable
    from agent6.app import frontend
    from agent6.sessions import event_log, ipc, ipc_approvals
    from agent6.tools import operator_prompts, schema
    from agent6.ui.cli import interact

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: False)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "approve")
    session_id = "chain-question"
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / session_id
    session_dir.mkdir(parents=True)
    process.write_worker_pid(session_dir, os.getpid())
    events = event_log.EventSink(session_dir / "logs.jsonl")
    events.emit(
        journal.SessionStart(session_id=session_id, user_task="t", mode="run", execution_id="e1")
    )
    if resumed:
        # Replay a worker that died with its waiting question unanswered.
        events.emit(
            journal_operator.QuestionPrompt(
                id="question-1",
                questions=[{"question": "old?", "options": []}],
                call_id=1,
                wait=True,
            )
        )
        events.emit(
            journal.SessionResume(
                session_id=session_id,
                user_task="t",
                steer="continue",
                mode="run",
                turn=1,
                messages=2,
                execution_id="e2",
            )
        )
    first_question = 2 if resumed else 1
    blocking_id = f"question-{first_question + 1}"
    frontend.apply_spawned_away_default(session_dir, (ipc_approvals.COMMAND_SCOPE,))
    prompts = operator_prompts.OperatorPrompts(
        approver=interact.build_approver(session_dir),
        questioner=interact.build_questioner(session_dir),
        journal=events.emit,
        session_dir=session_dir,
        first_question=first_question,
    )
    assert prompts.approve("command?", scope=ipc_approvals.COMMAND_SCOPE).approved
    question = (schema.UserQuestion(question="which?", options=("a", "b")),)
    queued = prompts.ask(question, wait=False)
    assert queued.status == "pending"
    assert entry.main(["attach", session_id, "--json"]) == 0
    snapshot = json.loads(capsys.readouterr().out)
    assert snapshot["live"]
    assert not any(not q["answered"] and q["blocking"] for q in snapshot["questions"])
    assert not snapshot["operator_blocked"]
    expected = [(True, False, False)] if resumed else []
    assert [(q["wait"], q["answered"], q["blocking"]) for q in snapshot["questions"]] == [
        *expected,
        (False, False, False),
    ]

    entered = threading.Event()
    await_reply = ipc.await_frontend_reply

    def observed(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        return await_reply(*args, **kwargs)

    monkeypatch.setattr(ipc, "await_frontend_reply", observed)
    answers: list[operator_prompts.QuestionAnswer] = []
    worker = threading.Thread(target=lambda: answers.append(prompts.ask(question)), daemon=True)
    worker.start()
    try:
        assert entered.wait(timeout=5), "question did not enter the front-end wait"
        assert worker.is_alive() and not answers
        assert not process.frontend_is_live(session_dir)
        assert entry.main(["attach", session_id, "--json"]) == 0
        snapshot = json.loads(capsys.readouterr().out)
        assert snapshot["live"] and snapshot["operator_blocked"]
        assert [q["id"] for q in snapshot["questions"] if not q["answered"] and q["blocking"]] == [
            blocking_id
        ]
        if resumed:
            old = snapshot["questions"][0]
            assert old["id"] == "question-1" and old["wait"] and not old["answered"]
            assert not old["blocking"]
        assert entry.main(["answer", session_id, "--question", blocking_id, "b"]) == 0
        capsys.readouterr()
        worker.join(timeout=10)
        assert not worker.is_alive()
        assert answers[0].answers == ("b",)
        assert entry.main(["attach", session_id, "--json"]) == 0
        snapshot = json.loads(capsys.readouterr().out)
        assert snapshot["live"] and not snapshot["operator_blocked"]
        assert snapshot["questions"][-1]["id"] == blocking_id
        assert snapshot["questions"][-1]["answered"]
        assert not any(not q["answered"] and q["blocking"] for q in snapshot["questions"])
    finally:
        ipc.request_stop(session_dir, ipc.worker_stop(session_dir).execution, now=True)
        worker.join(timeout=10)
        process.clear_worker_pid(session_dir)
    assert not worker.is_alive()


def test_watch_machine_json_snapshot(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A target that is not a run but names a machine instance routes to the
    # machine fold.
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    assert entry.main(["machine", "run", str(f)]) == 0
    capsys.readouterr()  # drop run output
    assert entry.main(["attach", "tiny", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["machine"] == "tiny"
    assert out["spend"]["cost_usd"] == 0.0
    assert "usd" not in out["spend"]
    assert out["current"] == "done"
    assert out["ended"]["status"] == "ok"


def test_attach_refuses_raw_event_tail_for_a_machine(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--raw and --since reach a machine's follower, which opened its overview and ignored both."""
    monkeypatch.chdir(tmp_path)
    machine_dir = paths.state_dir(tmp_path) / "machines" / "tiny"
    machine_dir.mkdir(parents=True)
    (machine_dir / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    (machine_dir / "journal.jsonl").write_text(
        json.dumps(
            {
                "type": "machine.begin",
                "ts": "2026-01-01T00:00:00+00:00",
                "machine": "tiny",
                "version": 1,
            }
        )
        + "\n"
        + json.dumps(
            {
                "type": "machine.end",
                "ts": "2026-01-01T00:00:01+00:00",
                "status": "ok",
                "reason": "routed",
                "state": "done",
                "transitions": 0,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    assert entry.main(["attach", "tiny", "--raw", "--since", "1"]) == 2
    err = capsys.readouterr().err
    assert err == "ERROR: --raw applies to sessions, not machines.\n"


def test_attach_since_zero_still_needs_raw(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An explicit --since 0 is honored by the conversation and TUI modes."""
    monkeypatch.chdir(tmp_path)
    _make_run(
        tmp_path,
        "done-run",
        [
            {"type": "session.start", "user_task": "t"},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )

    assert entry.main(["attach", "done-run", "--since", "0"]) == 2
    assert capsys.readouterr().err == "ERROR: --since applies to --raw only.\n"


def test_attach_refuses_a_negative_since_count(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A negative --since is refused; it asks for a count of prior events."""
    monkeypatch.chdir(tmp_path)
    _make_run(
        tmp_path,
        "done-run",
        [
            {"type": "session.start", "user_task": "t"},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )

    assert entry.main(["attach", "done-run", "--raw", "--since", "-1"]) == 2
    assert capsys.readouterr().err == "ERROR: --since must be non-negative.\n"


def test_watch_unknown_target_errors(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert entry.main(["attach", "nope"]) == 2
    err = capsys.readouterr().err
    assert "no session or machine matches" in err
    # The search covers every session bucket and the machines: the refusal
    # names the state dir it walked, not one directory of five.
    assert str(paths.state_dir(tmp_path)) in err and "sessions/runs" not in err


def test_watch_ambiguous_prefix_surfaces_disambiguation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # An ambiguous run prefix must report the ambiguity, not fall through to a
    # machine lookup and print "no session or machine matches".
    monkeypatch.chdir(tmp_path)
    _make_run(tmp_path, "willing-glen-001", [{"type": "session.start"}])
    _make_run(tmp_path, "willing-glen-002", [{"type": "session.start"}])
    assert entry.main(["attach", "willing-glen"]) == 2
    err = capsys.readouterr().err
    assert "ambiguous" in err
    assert "no session or machine matches" not in err


def test_attach_to_a_crashed_run_ends_readonly_with_a_truthful_line(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Attach to a crashed worker renders read-only, never prompts, and ends with the crashed line.

    It replayed, re-asked the dead worker's pending approval, then followed forever behind a
    "working" spinner while `sessions show` called the run stopped.
    """
    import threading

    from agent6.ui.cli import plan_watch as pw

    _make_run(
        tmp_path,
        "dead-run",
        [
            {"type": "session.start", "user_task": "t"},
            {"type": "tool.call", "name": "run_command", "args_preview": {}},
            {"type": "approval.prompt", "id": "approval-1", "prompt": "run?"},
        ],
    )
    monkeypatch.chdir(tmp_path)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "dead-run"
    (session_dir / "worker.pid").write_text("999999", encoding="utf-8")

    def _no_prompt(*a: object, **k: object) -> None:
        raise AssertionError("a dead worker's prompt must not be re-asked")

    monkeypatch.setattr(pw._CliFrontEnd, "handle", _no_prompt)
    result: list[int] = []
    t = threading.Thread(
        target=lambda: result.append(entry.main(["attach", "dead-run"])), daemon=True
    )
    t.start()
    t.join(timeout=5)
    assert not t.is_alive(), "attach failed to terminate on a crashed run"
    assert result == [1]
    out = capsys.readouterr()
    assert "dead · worker exited without finishing (crashed or killed)" in out.err
    # The tool call left open when the worker died is not silently dropped: the
    # web snapshot (`conversation_items(..., worker_dead=True)`) settles it as
    # "no result", and the CLI replay must show the same fact, not omit it.
    assert "no result (the execution died)" in out.out


def test_attach_names_a_parked_run_instead_of_a_filesystem_error(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A parked submission (the busy-checkout refusal saved it) has no log yet.

    Every listing calls it "parked · checkout busy"; attach answered "ERROR: no logs.jsonl in
    <path>" and exited 2, so the operator who clicked through from a listing got a path instead of
    the state and the way out.
    """
    monkeypatch.chdir(tmp_path)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "parked-run-77"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "parked-run-77",
                "mode": "run",
                "user_task": "t",
                "parked": {"task": "finish the parser"},
            }
        ),
        encoding="utf-8",
    )

    assert entry.main(["attach", "parked-run-77"]) == 0
    out = capsys.readouterr().out
    assert "parked-run-77: parked" in out
    assert "resume" in out
    assert "logs.jsonl" not in out

    assert entry.main(["attach", "parked-run-77", "--json"]) == 0
    snap = json.loads(capsys.readouterr().out)
    assert snap["status_label"].startswith("parked")
    assert snap["session_id"] == "parked-run-77"


def test_attach_to_a_launching_run_says_starting_not_resume(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run still in preflight, with a live worker and no log, reads "starting", not resumable.

    Telling the operator to `resume` would refuse or fork a second worker.
    """
    monkeypatch.chdir(tmp_path)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "launching-run-88"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        json.dumps(
            {"version": 0, "session_id": "launching-run-88", "mode": "run", "user_task": "t"}
        ),
        encoding="utf-8",
    )
    # a live worker, mid-preflight
    process.write_worker_pid(session_dir, os.getpid())

    assert entry.main(["attach", "launching-run-88"]) == 0
    out = capsys.readouterr().out
    assert "starting" in out
    assert "resume" not in out  # not resumable; it is already running


def test_attach_to_a_run_whose_pid_file_is_gone_does_not_follow_forever(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A worker that cleared worker.pid without a session.stop reads dead to attach as to the list.

    attach's own liveness rule, "no pid is not dead", followed a log nothing would append to.
    """
    import threading

    _make_run(
        tmp_path,
        "vanished-run",
        [
            {"type": "session.start", "user_task": "t"},
            {"type": "tool.call", "name": "run_command", "args_preview": {}},
        ],
    )
    monkeypatch.chdir(tmp_path)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "vanished-run"
    assert not (session_dir / "worker.pid").exists()

    result: list[int] = []
    t = threading.Thread(
        target=lambda: result.append(entry.main(["attach", "vanished-run"])), daemon=True
    )
    t.start()
    t.join(timeout=5)
    assert not t.is_alive(), "attach followed a session with no worker"
    assert result == [1]
    assert "crashed or killed" in capsys.readouterr().err


def _idle_poll(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    idle = threading.Event()

    def sleep(interval: float) -> None:
        idle.set()
        time.sleep(interval)

    monkeypatch.setattr(tail, "time", types.SimpleNamespace(sleep=sleep))
    return idle


def test_attach_returns_nonzero_when_a_live_runs_worker_dies(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A worker that dies during the follow is an attach failure, not a clean end."""
    idle = _idle_poll(monkeypatch)

    _make_run(tmp_path, "dying-run", [{"type": "session.start", "user_task": "t"}])
    monkeypatch.chdir(tmp_path)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "dying-run"
    process.write_worker_pid(session_dir, os.getpid())

    result: list[int] = []
    watcher = threading.Thread(
        target=lambda: result.append(entry.main(["attach", "dying-run"])), daemon=True
    )
    watcher.start()
    try:
        assert idle.wait(5), "attach never reached the live tail"
    finally:
        (session_dir / "worker.pid").unlink()
        watcher.join(timeout=5)

    assert not watcher.is_alive(), "attach followed a dead worker"
    assert result == [1]
    assert "crashed or killed" in capsys.readouterr().err


def test_attach_to_a_finished_run_reports_its_outcome_not_a_crash(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run that ended cleanly is not a crashed one.

    Routing attach through the liveness fold collapsed two different states:
    `session_is_live` is False for a FINISHED run as much as for a dead one, so
    attaching to a run that had just printed "passed" told the operator it
    "never ended (crashed or killed)" -- while `sessions list` and `sessions
    show` both said passed. Three surfaces, two stories.
    """
    import threading

    _make_run(
        tmp_path,
        "done-run",
        [
            {"type": "session.start", "user_task": "t"},
            {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
        ],
    )
    monkeypatch.chdir(tmp_path)

    result: list[int] = []
    t = threading.Thread(
        target=lambda: result.append(entry.main(["attach", "done-run"])), daemon=True
    )
    t.start()
    t.join(timeout=5)
    assert not t.is_alive(), "attach failed to terminate on a finished run"
    assert result == [0]
    err = capsys.readouterr().err
    assert "crashed or killed" not in err, f"a clean finish rendered as a crash: {err!r}"


def test_attach_prints_the_runs_policy_line_like_the_run_did(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The replay of a finished run carries the console's header: model, isolation, policy, gate."""
    _make_run(
        tmp_path,
        "done-run",
        [
            {"type": "session.start", "user_task": "t"},
            {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
        ],
    )
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "done-run"
    (session_dir / "manifest.json").write_text(
        json.dumps(
            {
                "mode": "run",
                "models": {"driver": {"model": "m-1"}},
                "policy": {"run_commands": "ask", "isolation": "full"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    assert entry.main(["attach", "done-run"]) == 0
    assert "  m-1 · isolation full · run_commands ask · " in capsys.readouterr().out


def test_watch_json_checks_the_merged_claim_against_the_repo(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`attach --json` claims merged only while the stamp still describes the branch."""
    import subprocess

    monkeypatch.chdir(tmp_path)
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
    }
    git = ["git", "-C", str(tmp_path)]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "base"], check=True, env=env)
    subprocess.run([*git, "branch", "agent6/stamped-run"], check=True)
    tip = subprocess.run(
        [*git, "rev-parse", "agent6/stamped-run"], check=True, capture_output=True, text=True
    ).stdout.strip()
    _make_run(tmp_path, "stamped-run", [{"type": "session.start", "user_task": "t"}])
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "stamped-run"
    (session_dir / "manifest.json").write_text(
        json.dumps(
            {
                "mode": "run",
                "run_branch": "agent6/stamped-run",
                "base_branch": "main",
                "merged": {"into": "main", "sha": tip, "tip": tip},
            }
        ),
        encoding="utf-8",
    )
    assert entry.main(["attach", "stamped-run", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["merged_into_checkout"] == "main"
    subprocess.run([*git, "checkout", "-q", "agent6/stamped-run"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "more"], check=True, env=env)
    assert entry.main(["attach", "stamped-run", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "merged_into_checkout" not in out
    assert out["branch_line"] == "agent6/stamped-run → merges into main"


def test_attach_replay_reads_finished_from_the_fold_not_the_last_line(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The watch reads finished off the listing fold, not the journal's last line.

    A side answer journaled after session.stop made the replay follow a finished run forever.
    """
    import os
    import threading

    _make_run(
        tmp_path,
        "done-run",
        [
            {"type": "session.start", "user_task": "t"},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
            {"type": "btw.answered", "question": "q", "block": "a"},
        ],
    )
    monkeypatch.chdir(tmp_path)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "done-run"
    # reads as live: the follow path
    process.write_worker_pid(session_dir, os.getpid())
    result: list[int] = []
    t = threading.Thread(
        target=lambda: result.append(entry.main(["attach", "done-run", "--raw", "--since", "5"])),
        daemon=True,
    )
    t.start()
    t.join(timeout=5)
    assert not t.is_alive(), "attach followed a finished run"
    assert result == [0]
    assert "passed" in capsys.readouterr().out


def test_attach_raw_returns_when_the_run_dir_is_deleted_mid_follow(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The raw tail returns on EOF when the session dir is gone, not polling the path forever."""
    import shutil

    idle = _idle_poll(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _make_run(tmp_path, "gone-run", [{"type": "session.start", "user_task": "t"}])
    run_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "gone-run"
    process.write_worker_pid(run_dir, os.getpid())
    rcs: list[int] = []
    t = threading.Thread(target=lambda: rcs.append(entry.main(["attach", "gone-run", "--raw"])))
    t.daemon = True
    t.start()
    try:
        assert idle.wait(5), "attach never reached the raw tail"
    finally:
        shutil.rmtree(run_dir)
        t.join(timeout=5)
    assert not t.is_alive(), "the raw tail is still polling the deleted session dir"
    assert rcs == [1]


def test_attach_to_a_husk_names_the_crash_not_a_missing_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Attach on a husk says why it refuses, naming the crash and the `sessions remove` remedy.

    It reported "no session or machine matches", the wording for an id that does not exist.
    """
    monkeypatch.chdir(tmp_path)
    (paths.state_dir(tmp_path) / "sessions" / "runs" / "husky-one-AAAAAA").mkdir(parents=True)
    assert entry.main(["attach", "husky-one-AAAAAA"]) == 2
    err = capsys.readouterr().err
    assert "crashed before it ever started" in err
    assert "sessions remove husky-one-AAAAAA" in err
    assert "no session or machine matches" not in err


def test_attach_on_a_pipe_names_each_prompt_the_run_waits_on(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without a terminal attach printed nothing while the run waited for an approval.

    A prompt prints where the journal asked it, once; an answered one prints nothing.
    """
    idle = _idle_poll(monkeypatch)
    approval: dict[str, object] = {
        "type": "approval.prompt",
        "id": "approval-1",
        "prompt": "Allow run_command: first",
        "answers": ["yes", "no"],
    }
    answered: dict[str, object] = {"type": "approval.answer", "approved": True, "source": "stdin"}
    _make_run(
        tmp_path,
        "waits",
        [
            {"type": "session.start", "user_task": "t"},
            approval,
            {**answered, "id": "approval-1"},
            {**approval, "id": "approval-2", "prompt": "Allow run_command: second"},
        ],
    )
    monkeypatch.chdir(tmp_path)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "waits"
    process.write_worker_pid(session_dir, os.getpid())

    result: list[int] = []
    watcher = threading.Thread(
        target=lambda: result.append(entry.main(["attach", "waits"])), daemon=True
    )
    watcher.start()
    assert idle.wait(5), "attach never reached the live tail"
    assert not process.frontend_is_live(session_dir), "a pipe claims no prompt"
    question: dict[str, object] = {"type": "question.prompt", "questions": [{"question": "Port?"}]}
    live: list[dict[str, object]] = [
        {**answered, "id": "approval-2"},
        {**question, "id": "question-1"},
        {**question, "id": "question-2", "wait": False},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    with (session_dir / "logs.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(e) + "\n" for e in live))
    watcher.join(timeout=5)

    assert result == [0]
    out = capsys.readouterr().out
    waiting = (
        "waits approval-2 (approval): Allow run_command: second\n"
        "  options: yes (allow), no (deny)\n"
        "  answer with: agent6 answer waits --approval approval-2 OPTION\n"
        "waits question-1 (waiting): 1 question\n"
        "  1. Port?\n"
        "  answer with: agent6 answer waits --question question-1 TEXT\n"
    )
    assert waiting in out
    assert "first" not in out
    assert "waits question-2" not in out, "the console names a queued question itself"


@pytest.mark.parametrize(
    ("argv", "instead"),
    [
        (["tui"], "`agent6 sessions list` lists the sessions"),
        (["tui", "done"], "`agent6 attach done-run` follows the session"),
        (["attach", "--tui", "done"], "`agent6 attach done-run` follows the session"),
        (["attach", "--tui", "tiny"], "`agent6 attach tiny` follows the machine"),
    ],
)
def test_the_tui_refuses_without_a_terminal_and_names_what_works(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    instead: str,
) -> None:
    """It drew into a log file and waited for ever for a key nobody could press."""
    from agent6.ui.tui import app, home, machines

    def opened(*_args: object, **_kwargs: object) -> int:
        return 0

    def left(*_args: object) -> None:
        return

    monkeypatch.setattr(app, "run_tui", opened)
    monkeypatch.setattr(home, "run_home", left)
    monkeypatch.setattr(machines, "run_machine_watch_tui", opened)
    _make_run(tmp_path, "done-run", [{"type": "session.start", "user_task": "t"}])
    machine_dir = paths.state_dir(tmp_path) / "machines" / "tiny"
    machine_dir.mkdir(parents=True)
    (machine_dir / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert entry.main(argv) == 2
    said = f"REFUSING: the TUI needs a terminal; {instead} without one."
    assert said in capsys.readouterr().err.splitlines()
