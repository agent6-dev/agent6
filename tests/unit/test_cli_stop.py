# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 stop`: the one stop verb, beside the other verbs that act on a live run."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Any, Literal
from unittest import mock

import pytest

from agent6 import paths
from agent6.app import role_providers
from agent6.app import stop as stop_mod
from agent6.providers import provider_types
from agent6.sessions import ipc, ipc_steer, process
from agent6.tools import command_tools, results
from agent6.ui.cli import entry
from agent6.ui.cli import parser as cli_parser

_ANSWERING_WORKER = """
import json, sys, time
from pathlib import Path
d = Path(sys.argv[1])
while not (d / "stop.request").exists():
    time.sleep(0.05)
end = {"type": "session.stop", "reason": "steer_abort", "verification": "unverified"}
with (d / "logs.jsonl").open("a") as fh:
    fh.write(json.dumps(end) + "\\n")
"""


def _wait_for_file(path: pathlib.Path, timeout_s: float = 20.0) -> None:
    """Block until the path exists.

    A helper interpreter takes seconds to import agent6 under load.
    """
    deadline = time.monotonic() + timeout_s
    while not path.exists():
        assert time.monotonic() < deadline, f"{path.name} never appeared"
        time.sleep(0.02)


def _run(repo: pathlib.Path, name: str, *, finished: bool = False) -> pathlib.Path:
    d = paths.state_dir(repo) / "sessions" / "runs" / name
    d.mkdir(parents=True)
    events: list[dict[str, object]] = [
        {"type": "session.start", "session_id": name, "mode": "run", "user_task": "t"}
    ]
    if finished:
        events.append(
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"}
        )
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    (d / "manifest.json").write_text(
        json.dumps({"version": 0, "session_id": name, "mode": "run", "user_task": "t"}),
        encoding="utf-8",
    )
    return d


def _worker_repo(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Set up a run with a scripted provider and no nested sandbox."""
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    (tmp_path / "seed.txt").write_text("seed\n", encoding="utf-8")
    subprocess.run(["git", "add", "seed.txt"], check=True)
    subprocess.run(["git", "commit", "-qm", "seed"], check=True)
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        '[sandbox]\nisolation = "none"\nrun_commands = "allow"\n'
        "[harness]\nverify.command = []\n"
        '[models.default]\nmodel = "p/m"\nverify = "never"\n'
        '[providers.p]\nbackend = "openai"\nbase_url = "http://127.0.0.1:1"\n'
        'api_key_env = "STOP_TEST_KEY"\n[review]\nwhen = "never"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("STOP_TEST_KEY", "test-key")
    return cfg


@pytest.mark.parametrize(
    ("urgency", "command", "when", "cut"),
    [
        ("after_turn", False, "after turn 1", ""),
        ("now", False, "during turn 1", "; model reply discarded"),
        ("abort", False, "during turn 1", "; model reply discarded"),
        ("now", True, "during turn 1", "; running command was cut short"),
        ("abort", True, "during turn 1", "; running command was cut short"),
        ("after_turn", True, "after turn 1", ""),
    ],
)
def test_worker_stop_words_match_the_request(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    urgency: Literal["after_turn", "now", "abort"],
    command: bool,
    when: str,
    cut: str,
) -> None:
    """An immediate stop must not claim the step finished, including a command hand-back."""
    monkeypatch.setenv("AGENT6_DEBUG", "1")  # the loop's log is pinned beside the end line
    cfg = _worker_repo(tmp_path, monkeypatch)
    session_id = "words-AAAAAA"
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / session_id

    def stop() -> None:
        if urgency == "abort":
            assert ipc_steer.submit_steer(session_dir, "abort", now=True)
        else:
            assert ipc.request_stop(
                session_dir, ipc.worker_stop(session_dir).execution, now=urgency == "now"
            )

    def call(**_kwargs: Any) -> provider_types.ProviderResponse:
        if not command:
            stop()
        tool = {
            "type": "tool_use",
            "id": "t1",
            "name": "run_command" if command else "read_file",
            "input": {"argv": ["sleep", "40"]} if command else {"path": "seed.txt"},
        }
        return provider_types.ProviderResponse(
            text="",
            tool_uses=(tool,),
            stop_reason="tool_use",
            input_tokens=1,
            output_tokens=1,
            cache_read_tokens=0,
            cache_write_tokens=0,
            raw={"content": [tool]},
        )

    class Worker:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            return call(**kwargs)

    monkeypatch.setattr(role_providers, "build_role_provider", mock.Mock(return_value=Worker()))
    # The launcher cannot run nested here: the result is the one the dispatcher builds for a
    # command an immediate stop ended, or for one a stop after the step let finish.
    cut_now = urgency != "after_turn"

    def run_command(*_args: Any, **_kwargs: Any) -> results.ExecResult:
        stop()
        return results.ExecResult(
            returncode=-15 if cut_now else 0,
            stdout="",
            stderr="",
            duration_s=8.0,
            exec_failed=False,
            stopped_by_operator=cut_now,
        )

    monkeypatch.setattr(command_tools, "run_model_command", run_command)
    assert entry.main(["--config", str(cfg), "run", "--session-id", session_id, "task"]) == 130
    output = capsys.readouterr().out
    assert "tool_error:" not in output
    assert f"operator stopped the run {when}{cut}" in output
    assert "stopped" in output
    if urgency == "after_turn":
        assert "LOOP: operator stop at the turn boundary (turn 1)" in output
        assert "cut short" not in output
    else:
        assert f"LOOP: operator stop during turn 1{cut}" in output
        assert "operator stop at the turn boundary" not in output
        assert "after turn 1" not in output


def test_worker_stop_during_a_model_call_names_the_interruption(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A cut model call must read as a stop during the step, not a completed step."""
    monkeypatch.setenv("AGENT6_DEBUG", "1")  # the loop's log is pinned beside the end line
    cfg = _worker_repo(tmp_path, monkeypatch)
    session_id = "model-AAAAAA"
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / session_id

    class Worker:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            assert ipc_steer.submit_steer(session_dir, "abort", now=True)
            assert kwargs["should_abort"]()
            raise provider_types.ProviderAborted("operator stop")

    monkeypatch.setattr(role_providers, "build_role_provider", mock.Mock(return_value=Worker()))
    assert entry.main(["--config", str(cfg), "run", "--session-id", session_id, "task"]) == 130
    output = capsys.readouterr().out
    assert "operator stopped the run during turn 1; model call was cut short" in output
    assert "LOOP: operator stop during turn 1; model call was cut short" in output
    assert "after turn 1" not in output


def test_stop_is_a_top_level_verb_and_sessions_stop_is_gone() -> None:
    """`stop` is a top-level verb beside attach, steer, answer, exec and forward.

    `sessions stop` is gone.
    """
    parser = cli_parser.build_parser()
    args = parser.parse_args(["stop", "some-run", "--after-turn", "--all"])
    assert (args.command, args.session_id, args.after_turn, args.all) == (
        "stop",
        "some-run",
        True,
        True,
    )
    with pytest.raises(SystemExit):
        parser.parse_args(["sessions", "stop", "some-run"])


def test_after_turn_writes_the_marker_and_names_the_resume(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    d = _run(tmp_path, "step-run-AAAAAA")
    (d / "loop_state.json").write_text("{}", encoding="utf-8")  # a turn ran: a resume can start
    process.write_worker_pid(d, os.getpid())
    assert entry.main(["stop", "step-run", "--after-turn"]) == 0
    out = capsys.readouterr().out
    assert "step-run-AAAAAA stops after its current turn" in out
    assert "resume with:  agent6 resume step-run-AAAAAA" in out
    assert (d / ipc.STOP_REQUEST_FILE).exists() and not (d / ipc_steer.STEER_ANSWER_FILE).exists()


def test_all_stops_every_live_session(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    live = [_run(tmp_path, "live-one-AAAAAA"), _run(tmp_path, "live-two-BBBBBB")]
    _run(tmp_path, "done-run-CCCCCC", finished=True)
    workers = [
        subprocess.Popen([sys.executable, "-c", _ANSWERING_WORKER, str(d)], start_new_session=True)
        for d in live
    ]
    for d, proc in zip(live, workers, strict=True):
        process.write_worker_pid(d, proc.pid)
    try:
        assert entry.main(["stop", "--all"]) == 0
        out = capsys.readouterr().out
        assert "live-one-AAAAAA stopped" in out and "live-two-BBBBBB stopped" in out
        assert "done-run-CCCCCC" not in out
        for proc in workers:
            proc.wait(timeout=5)
    finally:
        for proc in workers:
            proc.kill()


def test_all_with_nothing_live_is_a_successful_noop(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _run(tmp_path, "done-run-AAAAAA", finished=True)
    assert entry.main(["stop", "--all"]) == 0
    captured = capsys.readouterr()
    assert "no live session to stop" in captured.err and not captured.out


def test_a_group_stops_only_its_live_children(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    fan = _run(tmp_path, "fan-run-AAAAAA")
    live = _run(tmp_path, "fan-run-AAAAAA-l1")
    ended = _run(tmp_path, "fan-run-AAAAAA-l2", finished=True)
    (fan / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": fan.name,
                "mode": "run",
                "user_task": "t",
            }
        ),
        encoding="utf-8",
    )
    for child, number in ((live, 1), (ended, 2)):
        (child / "manifest.json").write_text(
            json.dumps(
                {
                    "version": 0,
                    "session_id": child.name,
                    "mode": "run",
                    "user_task": "t",
                    "parallel": {"group": fan.name, "number": number, "parent": fan.name},
                }
            ),
            encoding="utf-8",
        )
    workers = [
        subprocess.Popen([sys.executable, "-c", _ANSWERING_WORKER, str(d)], start_new_session=True)
        for d in (fan, live)
    ]
    for d, proc in zip((fan, live), workers, strict=True):
        process.write_worker_pid(d, proc.pid)
    try:
        assert entry.main(["stop", "fan-run-AAAAAA"]) == 0
        out = capsys.readouterr().out
        assert "fan-run-AAAAAA stopped with its 1 live child" in out
        assert "fan-run-AAAAAA-l2" not in out
        for proc in workers:
            proc.wait(timeout=5.0)
    finally:
        for proc in workers:
            proc.kill()


_DRAINING_PARENT = """
import json, sys, time
from pathlib import Path
from agent6.viewmodel import listing
d, child = Path(sys.argv[1]), Path(sys.argv[2])
(d / "draining").write_text("1")  # the caller waits for this before stopping
while listing.session_is_live(child):
    time.sleep(0.05)
end = {"type": "session.stop", "reason": "steer_abort", "verification": "unverified"}
with (d / "logs.jsonl").open("a") as fh:
    fh.write(json.dumps(end) + "\\n")
"""


def _group(tmp_path: pathlib.Path, fan: str, child: str) -> tuple[pathlib.Path, pathlib.Path]:
    fan_dir, child_dir = _run(tmp_path, fan), _run(tmp_path, child)
    (fan_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": fan,
                "mode": "run",
                "user_task": "t",
            }
        ),
        encoding="utf-8",
    )
    (child_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": child,
                "mode": "run",
                "user_task": "t",
                "parallel": {"group": fan, "number": 1, "parent": fan},
            }
        ),
        encoding="utf-8",
    )
    return fan_dir, child_dir


def test_a_groups_children_end_before_its_parent_drains(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run's children end before the run drains them: it is waited for, not killed."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stop_mod, "CHILDREN_WAIT_S", 3.0)
    fan, child = _group(tmp_path, "drain-run-AAAAAA", "drain-run-AAAAAA-l1")
    # The child is live before the parent starts, or its first poll drains and ends at once.
    worker = subprocess.Popen(
        [sys.executable, "-c", _ANSWERING_WORKER, str(child)], start_new_session=True
    )
    process.write_worker_pid(child, worker.pid)
    parent = subprocess.Popen(
        [sys.executable, "-c", _DRAINING_PARENT, str(fan), str(child)],
        start_new_session=True,
    )
    process.write_worker_pid(fan, parent.pid)
    _wait_for_file(fan / "draining")  # the drain loop is running, so the wait times a drain
    try:
        assert entry.main(["stop", "drain-run-AAAAAA"]) == 0
        out = capsys.readouterr().out
        assert "drain-run-AAAAAA stopped with its 1 live child" in out
        assert parent.wait(timeout=5.0) == 0, "the parent was killed, not drained"
        assert worker.wait(timeout=5.0) == 0
    finally:
        for proc in (parent, worker):
            proc.kill()


def test_a_session_that_is_not_live_gets_a_note_and_exit_0(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A stop that finds nothing running has done what was asked."""
    monkeypatch.chdir(tmp_path)
    _run(tmp_path, "done-run-AAAAAA", finished=True)
    assert entry.main(["stop", "done-run"]) == 0
    err = capsys.readouterr().err
    assert "done-run-AAAAAA is already passed; nothing to stop" in err


@pytest.mark.parametrize("reason", ["budget_exhausted", "max_turns"])
def test_a_session_at_its_ceiling_is_already_stopped(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    reason: str,
) -> None:
    """A stop of a session that its own cap had ended said `is not running (failed)`."""
    monkeypatch.chdir(tmp_path)
    rd = _session_dir(tmp_path, "capped-run-EEE555")
    (rd / "logs.jsonl").write_text(
        '{"type": "session.start", "mode": "run"}\n'
        f'{{"type": "session.stop", "verification": "unverified", "reason": "{reason}"}}\n',
        encoding="utf-8",
    )
    assert entry.main(["stop", "capped-run-EEE555"]) == 0
    assert "capped-run-EEE555 is already stopped; nothing to stop" in capsys.readouterr().err


def test_an_unknown_session_is_an_error(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _run(tmp_path, "some-run-AAAAAA")
    assert entry.main(["stop", "nope"]) == 2
    assert capsys.readouterr().err


def _session_dir(repo: pathlib.Path, session_id: str) -> pathlib.Path:
    from agent6.sessions import layout as sessions_layout

    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id=session_id)
    layout.ensure()
    layout.manifest_path.write_text('{"version": 0}', encoding="utf-8")
    (layout.session_dir / "logs.jsonl").write_text("", encoding="utf-8")
    return layout.session_dir


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes through a read-only dir")
def test_a_marker_that_cannot_be_written_is_an_error(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A stop marker that cannot be written is an error, not an announced stop."""
    monkeypatch.chdir(tmp_path)
    rd = _session_dir(tmp_path, "live-run-RO1111")
    process.write_worker_pid(rd, os.getpid())
    rd.chmod(0o555)
    try:
        assert entry.main(["stop", "live-run-RO1111", "--after-turn"]) == 1
        assert ipc.read_stop_request(rd) is None
    finally:
        rd.chmod(0o700)
    captured = capsys.readouterr()
    assert "could not write the stop request" in captured.err
    assert "stops after" not in captured.out


def test_a_finished_run_with_a_lingering_pid_is_already_over(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A finished run with a lingering pid is already over: the gate owns liveness, not the pid.

    session.stop lands before teardown clears worker.pid.
    """
    monkeypatch.chdir(tmp_path)
    rd = _session_dir(tmp_path, "done-run-CCC333")
    (rd / "logs.jsonl").write_text(
        '{"type": "session.start", "mode": "run"}\n'
        '{"type": "session.stop", "verification": "passed", "reason": "finish_session"}\n',
        encoding="utf-8",
    )
    # teardown not finished yet
    process.write_worker_pid(rd, os.getpid())
    assert entry.main(["stop", "done-run-CCC333"]) == 0
    assert ipc.read_stop_request(rd) is None
    err = capsys.readouterr().err
    assert "already passed" in err and "not running" not in err


def test_a_parked_run_says_it_has_not_started(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    rd = _session_dir(tmp_path, "parked-run-DDD444")
    (rd / "manifest.json").write_text(
        '{"version": 0, "session_id": "parked-run-DDD444", "mode": "run",'
        ' "parked": {"task": "wait for the checkout"}}',
        encoding="utf-8",
    )
    assert entry.main(["stop", "parked-run-DDD444"]) == 0
    assert ipc.read_stop_request(rd) is None
    err = capsys.readouterr().err
    assert "is parked" in err and "has not started" in err


def test_a_dead_run_is_not_running(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    rd = _session_dir(tmp_path, "dead-run-BBB222")
    # no such process
    process.write_worker_pid(rd, 2**31 - 1)
    assert entry.main(["stop", "dead-run-BBB222"]) == 0
    assert ipc.read_stop_request(rd) is None
    assert "not running" in capsys.readouterr().err


def test_a_bare_stop_targets_the_newest_live_session(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`agent6 stop` with no id stops the newest live session, past a newer one that is not live."""
    monkeypatch.chdir(tmp_path)
    live = _run(tmp_path, "live-run-AAAAAA")
    time.sleep(0.05)
    _run(tmp_path, "created-fork-BBBBBB")
    worker = subprocess.Popen(
        [sys.executable, "-c", _ANSWERING_WORKER, str(live)], start_new_session=True
    )
    process.write_worker_pid(live, worker.pid)
    try:
        assert entry.main(["stop"]) == 0
        out = capsys.readouterr().out
        assert "live-run-AAAAAA stopped" in out and "created-fork-BBBBBB" not in out
        worker.wait(timeout=5)
    finally:
        worker.kill()


def test_a_bare_stop_with_nothing_live_is_a_successful_noop(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _run(tmp_path, "done-run-AAAAAA", finished=True)
    assert entry.main(["stop"]) == 0
    captured = capsys.readouterr()
    assert captured.err == "[agent6] no live session to stop.\n"
    assert not captured.out


def test_a_bare_stop_passes_over_a_groups_child(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A child stops with its parent; the newest live child is not what a bare stop means."""
    monkeypatch.chdir(tmp_path)
    fan = _run(tmp_path, "fan-run-AAAAAA")
    time.sleep(0.05)
    child = _run(tmp_path, "fan-run-AAAAAA-l1")
    (child / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": child.name,
                "mode": "run",
                "user_task": "t",
                "parallel": {"group": "fan-run-AAAAAA", "number": 1, "parent": fan.name},
            }
        ),
        encoding="utf-8",
    )
    workers = [
        subprocess.Popen([sys.executable, "-c", _ANSWERING_WORKER, str(d)], start_new_session=True)
        for d in (fan, child)
    ]
    for d, proc in zip((fan, child), workers, strict=True):
        process.write_worker_pid(d, proc.pid)
    try:
        assert entry.main(["stop"]) == 0
        out = capsys.readouterr().out
        assert "fan-run-AAAAAA stopped" in out and "-l1 stopped" not in out
    finally:
        for proc in workers:
            proc.kill()


def test_a_now_stop_arrives_with_its_urgency(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The marker was created empty, then written: a reader between took `now` for a plain stop."""
    seen: list[bool] = []
    rename = pathlib.Path.replace

    def replace(src: pathlib.Path, dst: pathlib.Path) -> pathlib.Path:
        if dst == tmp_path / ipc.STOP_REQUEST_FILE:
            seen.append(ipc.read_stop_request(tmp_path) is not None)
        return rename(src, dst)

    monkeypatch.setattr(pathlib.Path, "replace", replace)
    assert ipc.request_stop(tmp_path, "turn", now=True)
    assert seen == [False]  # the marker arrives whole, by one rename
    assert bool((request := ipc.read_stop_request(tmp_path)) and request.now)
