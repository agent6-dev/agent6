# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Interactive `agent6 attach` prompts unanswered approvals and questions on the terminal.

The answer goes back over the file bridge; historical and answered prompts are not re-asked.
"""

from __future__ import annotations

import json
import os
import pathlib
import pty
import select
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from typing import Any

import pytest

from agent6.sessions import ipc, ipc_approvals, ipc_questions, process
from agent6.ui import keymap
from agent6.ui.cli import interact, plan_watch
from agent6.viewmodel import tail
from tests import launch_env

pytestmark = pytest.mark.filterwarnings(
    "ignore:This process.*is multi-threaded, use of fork:DeprecationWarning"
)


def _view() -> Any:
    class _V:
        def __init__(self) -> None:
            self.notices: list[str] = []

        def pause(self) -> Any:
            import contextlib

            return contextlib.nullcontext()

        def notice(self, msg: str) -> None:
            self.notices.append(msg)

    return _V()


def _write_log(path: pathlib.Path, events: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


def _append_log(path: pathlib.Path, event: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\n")


def _follow(fe: Any, log: pathlib.Path) -> None:
    """Feed the log to the front-end as the follow loop does: each event's offset, then it."""
    for event in tail.tail_events(log, follow=False, on_position=fe.heard):
        fe.react(event)


def _typist(answer: str, asked: list[str]) -> Callable[..., str | None]:
    """Return a terminal approver that types `answer` unless the prompt closed first."""

    def approve(
        prompt: str, _choices: object, *, policy_line: str, until: Callable[[], bool] | None = None
    ) -> str | None:
        if until is not None and until():
            return None
        asked.append(prompt)
        return answer

    return approve


def _attach_under_pty(session_dir: pathlib.Path) -> tuple[int, int]:
    """Fork a child under a fresh pty that asks the session's open prompts on its terminal.

    The child prints its notices once every prompt is handled, then exits 0.
    """
    pid, master = pty.fork()
    if pid == 0:  # pragma: no cover - child process
        code = 1
        try:
            view = _view()
            fe = plan_watch._CliFrontEnd(session_dir, view)
            for event in fe.open_prompts_at_attach(session_dir / "logs.jsonl"):
                fe.handle(event)
            os.write(1, "".join(f"{n}\n" for n in view.notices).encode() + b"DONE\n")
            code = 0
        finally:
            os._exit(code)
    return pid, master


def _read_pty(master: int, until: bytes, seconds: float = 15.0) -> bytes:
    """Return the pty's output up to `until`, or what arrived before the deadline or EOF."""
    buf = b""
    deadline = time.monotonic() + seconds
    while until not in buf and time.monotonic() < deadline:
        if select.select([master], [], [], 0.2)[0]:
            try:
                chunk = os.read(master, 4096)
            except OSError:  # the child exited and the pty closed
                break
            if not chunk:
                break
            buf += chunk
    return buf


def _reap(pid: int) -> int:
    """Return the child's exit code, killing it when it is still at its prompt after 2 s."""
    deadline = time.monotonic() + 2.0
    done, status = os.waitpid(pid, os.WNOHANG)
    while done == 0 and time.monotonic() < deadline:
        time.sleep(0.05)
        done, status = os.waitpid(pid, os.WNOHANG)
    if done == 0:
        os.kill(pid, signal.SIGKILL)
        _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


def test_open_prompt_at_attach_is_answered_and_written(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    # A run already waiting at approval-1 when you attach: the front-end prompts
    # and writes the answer the worker is blocked reading.
    def _yes(_prompt: str, _choices: object, *, policy_line: str, until: object = None) -> str:
        return "yes"

    monkeypatch.setattr(interact, "default_stdin_approver", _yes)
    process.write_worker_pid(tmp_path, os.getpid())
    log = tmp_path / "logs.jsonl"
    _write_log(
        log,
        [
            {"type": "session.start"},
            {"type": "approval.prompt", "id": "approval-1", "prompt": "run `ls`?"},
        ],
    )
    fe = plan_watch._CliFrontEnd(tmp_path, _view())
    opens = fe.open_prompts_at_attach(log)
    assert [(e["type"], e["id"]) for e in opens] == [("approval.prompt", "approval-1")]
    for event in opens:
        fe.handle(event)
    assert (ipc_approvals.approvals_dir(tmp_path) / "approval-1.answer").read_text() == "yes"


def test_already_answered_prompt_is_not_reasked(tmp_path: pathlib.Path, monkeypatch: Any) -> None:
    # approval-1 was emitted AND answered in history: not open at attach, and the
    # replay must not re-prompt it (the approver would fail the test if called).
    def _forbidden(_p: object, _choices: object) -> str:
        raise AssertionError("must not prompt for an already-answered approval")

    monkeypatch.setattr(interact, "default_stdin_approver", _forbidden)
    log = tmp_path / "logs.jsonl"
    _write_log(
        log,
        [
            {"type": "approval.prompt", "id": "approval-1", "prompt": "x"},
            {"type": "approval.answer", "id": "approval-1", "approved": True},
        ],
    )
    fe = plan_watch._CliFrontEnd(tmp_path, _view())
    assert fe.open_prompts_at_attach(log) == []
    # replay through react(): the historical prompt is skipped (answered).
    replay: list[dict[str, Any]] = [
        {"type": "approval.prompt", "id": "approval-1", "prompt": "x"},
        {"type": "approval.answer", "id": "approval-1", "approved": True},
    ]
    for ev in replay:
        fe.react(ev)  # no exception == not re-prompted


def test_react_answers_a_new_live_question(tmp_path: pathlib.Path, monkeypatch: Any) -> None:
    def _beta(_qs: object, until: object = None, **_k: object) -> tuple[str, ...]:
        return ("beta",)

    monkeypatch.setattr(interact, "default_stdin_questioner", _beta)
    process.write_worker_pid(tmp_path, os.getpid())
    log = tmp_path / "logs.jsonl"
    history: list[dict[str, Any]] = [{"type": "session.start"}]
    _write_log(log, history)
    fe = plan_watch._CliFrontEnd(tmp_path, _view())
    fe.open_prompts_at_attach(log)
    for ev in history:  # the follow loop replays the scanned prefix first
        fe.react(ev)
    event: dict[str, Any] = {
        "type": "question.prompt",
        "id": "question-1",
        "questions": [{"question": "which?", "options": ["alpha", "beta"]}],
    }
    fe.react(event)
    assert json.loads(
        (ipc_questions.questions_dir(tmp_path) / "question-1.answer").read_text()
    ) == ["beta"]


def test_a_question_left_early_on_attach_sends_nothing_and_keeps_its_draft(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """A dialog left at end of input sent "" for every question, which the run took as answers."""

    def _left(_qs: object, until: object = None, **draft: Any) -> None:
        ipc_questions.write_question_draft(draft["session_dir"], draft["question_id"], ["half"])

    monkeypatch.setattr(interact, "default_stdin_questioner", _left)
    process.write_worker_pid(tmp_path, os.getpid())
    log = tmp_path / "logs.jsonl"
    history: list[dict[str, Any]] = [{"type": "session.start"}]
    _write_log(log, history)
    view = _view()
    fe = plan_watch._CliFrontEnd(tmp_path, view)
    fe.open_prompts_at_attach(log)
    for ev in history:
        fe.react(ev)
    fe.react({"type": "question.prompt", "id": "question-1", "questions": [{"question": "q?"}]})
    assert not ipc_questions.question_answers_written(tmp_path, "question-1")
    assert ipc_questions.read_question_draft(tmp_path, "question-1", 1) == ("half",)
    assert view.notices == ["[agent6] question-1 left unanswered; draft saved"]


def test_attach_replay_does_not_reask_an_answered_prompt(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """The pre-scan's answered ids survive the follow loop's replay of session.start.

    Cleared there, attaching to any run that had answered a prompt re-asked it and blocked.
    """
    asked: list[str] = []

    def _yes(prompt: str, _choices: object) -> str:
        asked.append(prompt)
        return "yes"

    monkeypatch.setattr(interact, "default_stdin_approver", _yes)
    log = tmp_path / "logs.jsonl"
    history: list[dict[str, Any]] = [
        {"type": "session.start", "user_task": "t"},
        {"type": "approval.prompt", "id": "approval-1", "prompt": "ANSWERED LONG AGO"},
        {"type": "approval.answer", "id": "approval-1", "approved": True},
        {"type": "model.call", "actor": "worker", "model": "m"},
    ]
    _write_log(log, history)

    fe = plan_watch._CliFrontEnd(tmp_path, _view())
    assert fe.open_prompts_at_attach(log) == []  # nothing open
    for ev in history:  # _watch_transcript replays from the start
        fe.react(ev)
    assert asked == []  # the answered prompt is history, not a question


def test_an_attached_terminal_answers_the_resumed_executions_prompts(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """A terminal attached across a resume re-asks nothing answered and asks each new prompt."""
    asked: list[str] = []

    def _yes(prompt: str, _choices: object, *, policy_line: str, until: object = None) -> str:
        asked.append(prompt)
        return "yes"

    def _answer(_qs: Any, until: object = None, **_k: object) -> tuple[str, ...]:
        asked.append("question")
        return ("a",)

    monkeypatch.setattr(interact, "default_stdin_approver", _yes)
    monkeypatch.setattr(interact, "default_stdin_questioner", _answer)
    process.write_worker_pid(tmp_path, os.getpid())
    log = tmp_path / "logs.jsonl"
    leg1: list[dict[str, Any]] = [
        {"type": "session.start"},
        {"type": "approval.prompt", "id": "approval-1", "prompt": "execution 1 ok?"},
        {"type": "approval.answer", "id": "approval-1", "approved": True},
        {"type": "question.prompt", "id": "question-1", "questions": [{"question": "q?"}]},
        {"type": "question.answer", "id": "question-1", "answers": ["x"]},
        {"type": "session.stop", "reason": "steer_abort"},
    ]
    _write_log(log, leg1)
    fe = plan_watch._CliFrontEnd(tmp_path, _view())
    assert fe.open_prompts_at_attach(log) == []  # execution 1 is fully answered
    for ev in leg1:  # the follow loop replays the whole log first
        fe.react(ev)
    assert asked == []  # nothing historical is re-asked

    leg2: tuple[dict[str, object], ...] = (
        {"type": "session.resume", "turn": 2},
        {"type": "approval.prompt", "id": "approval-2", "prompt": "execution 2 ok?"},
        {"type": "question.prompt", "id": "question-2", "questions": [{"question": "q2?"}]},
    )
    for ev in leg2:
        fe.react(ev)
    assert asked == ["execution 2 ok?", "question"]  # both prompted, neither swallowed
    assert (ipc_approvals.approvals_dir(tmp_path) / "approval-2.answer").read_text(
        encoding="utf-8"
    ) == "yes"
    assert (ipc_questions.questions_dir(tmp_path) / "question-2.answer").exists()


def test_an_answer_that_lost_to_another_surface_is_reported(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """A prompt answered elsewhere while this terminal asked keeps the first answer, and says so."""

    def _yes(_prompt: str, _choices: object, *, policy_line: str, until: object = None) -> str:
        return "yes"

    monkeypatch.setattr(interact, "default_stdin_approver", _yes)
    process.write_worker_pid(tmp_path, os.getpid())
    log = tmp_path / "logs.jsonl"
    event: dict[str, Any] = {"type": "approval.prompt", "id": "approval-1", "prompt": "run `ls`?"}
    _write_log(log, [{"type": "session.start"}, event])
    assert ipc_approvals.write_answer(tmp_path, "approval-1", "no")
    view = _view()
    fe = plan_watch._CliFrontEnd(tmp_path, view)
    for opened in fe.open_prompts_at_attach(log):
        fe.handle(opened)
    assert view.notices == [f"[agent6] {ipc.ANSWERED_ELSEWHERE}"]
    assert (ipc_approvals.approvals_dir(tmp_path) / "approval-1.answer").read_text() == "no"


def test_the_foreground_prompt_offers_the_answers_its_row_lists(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """The foreground prompt offers the answers its row lists, and a host's names the host.

    A row that lists no answers offers one call's.
    """
    seen: list[tuple[str, ...]] = []

    def _approver(
        _prompt: str, choices: tuple[keymap.Answer, ...], *, policy_line: str, until: object = None
    ) -> str:
        seen.append(tuple(entry.label for entry in choices))
        return "no"

    monkeypatch.setattr(interact, "default_stdin_approver", _approver)
    process.write_worker_pid(tmp_path, os.getpid())
    log = tmp_path / "logs.jsonl"
    prompts: list[dict[str, Any]] = [
        {
            "type": "approval.prompt",
            "id": "approval-1",
            "prompt": "Allow fetch: example.invalid /data",
            "answers": ["yes", "session", "no", "session-deny", "deny-unlisted"],
            "scope": "host.example.invalid",
        },
        {"type": "approval.prompt", "id": "approval-2", "prompt": "Allow fetch: [::1] /data"},
    ]
    for prompt in prompts:
        _write_log(log, [{"type": "session.start"}, prompt])
        _follow(plan_watch._CliFrontEnd(tmp_path, _view()), log)
        attached = plan_watch._CliFrontEnd(tmp_path, _view())
        for event in attached.open_prompts_at_attach(log):
            attached.handle(event)
    host = ("allow", "allow host", "deny", "deny host", "deny unlisted")
    assert seen == [host, host, ("allow", "deny"), ("allow", "deny")]


_OPEN_APPROVAL: dict[str, Any] = {
    "type": "approval.prompt",
    "id": "approval-1",
    "prompt": "Allow run_command: ls",
    "answers": ["yes", "session", "no", "session-deny"],
    "scope": "command",
}
_OPEN_QUESTION: dict[str, Any] = {
    "type": "question.prompt",
    "id": "question-1",
    "questions": [{"question": "which port?", "options": []}],
}


@pytest.mark.parametrize(
    ("prompt", "shown", "answer", "slot"),
    [
        (
            _OPEN_APPROVAL,
            b"[y/N/a/d]",
            {"type": "approval.answer", "id": "approval-1", "approved": True, "source": "frontend"},
            "approvals/approval-1.answer",
        ),
        (
            _OPEN_QUESTION,
            b"which port?",
            {
                "type": "question.answer",
                "id": "question-1",
                "answers": ["9090"],
                "source": "frontend",
            },
            "questions/question-1.answer",
        ),
    ],
    ids=["approval", "question"],
)
@pytest.mark.needs_dev_tty
def test_a_prompt_answered_elsewhere_ends_the_attach_prompt(
    tmp_path: pathlib.Path,
    prompt: dict[str, Any],
    shown: bytes,
    answer: dict[str, Any],
    slot: str,
) -> None:
    """Attach drops a prompt once the journal holds its answer, with nothing typed.

    The wait read the terminal alone: attach stayed on the prompt after another front-end
    answered it, through the end of the run, and Enter then wrote an answer for it.
    """
    process.write_worker_pid(tmp_path, os.getpid())
    log = tmp_path / "logs.jsonl"
    _write_log(log, [{"type": "session.start"}, prompt])
    pid, master = _attach_under_pty(tmp_path)
    try:
        assert shown in _read_pty(master, shown)
        _append_log(log, answer)
        tail_out = _read_pty(master, b"DONE")
        assert _reap(pid) == 0, f"attach stayed on the answered prompt: {tail_out[-300:]!r}"
    finally:
        os.close(master)
    assert tail_out.count(f"[agent6] {ipc.ANSWERED_ELSEWHERE} (source: frontend)".encode()) == 1
    assert not (tmp_path / slot).exists()


@pytest.mark.needs_dev_tty
def test_an_answer_typed_at_the_attach_prompt_is_written(tmp_path: pathlib.Path) -> None:
    """A line typed at an open attach prompt is the answer the worker reads, with no notice."""
    process.write_worker_pid(tmp_path, os.getpid())
    _write_log(tmp_path / "logs.jsonl", [{"type": "session.start"}, _OPEN_APPROVAL])
    pid, master = _attach_under_pty(tmp_path)
    try:
        assert b"[y/N/a/d]" in _read_pty(master, b"[y/N/a/d]")
        os.write(master, b"y\n")
        tail_out = _read_pty(master, b"DONE")
        assert _reap(pid) == 0, tail_out[-300:]
    finally:
        os.close(master)
    assert b"[agent6]" not in tail_out
    assert (ipc_approvals.approvals_dir(tmp_path) / "approval-1.answer").read_text(
        encoding="utf-8"
    ) == "yes"


@pytest.mark.needs_dev_tty
def test_attach_writes_no_answer_for_a_line_it_asks_again_at(tmp_path: pathlib.Path) -> None:
    """A line the approval did not offer was written as a no, which the worker read."""
    process.write_worker_pid(tmp_path, os.getpid())
    _write_log(tmp_path / "logs.jsonl", [{"type": "session.start"}, _OPEN_APPROVAL])
    answer = ipc_approvals.approvals_dir(tmp_path) / "approval-1.answer"
    pid, master = _attach_under_pty(tmp_path)
    try:
        assert b"[y/N/a/d]" in _read_pty(master, b"[y/N/a/d]")
        os.write(master, b"use cat instead please\n")
        assert b"give one option: [y/N/a/d]" in _read_pty(master, b"[y/N/a/d]")
        assert not answer.exists()
        os.write(master, b"y\n")
        tail_out = _read_pty(master, b"DONE")
        assert _reap(pid) == 0, tail_out[-300:]
    finally:
        os.close(master)
    assert answer.read_text(encoding="utf-8") == "yes"


@pytest.mark.needs_dev_tty
def test_a_worker_that_dies_ends_the_attach_prompt(tmp_path: pathlib.Path) -> None:
    """Attach drops an open prompt once the worker is gone, and writes no answer for it.

    The wait never read the worker pid, so attach stayed on a dead run's prompt.
    """
    worker = subprocess.Popen(["sleep", "60"])
    try:
        process.write_worker_pid(tmp_path, worker.pid)
        _write_log(tmp_path / "logs.jsonl", [{"type": "session.start"}, _OPEN_APPROVAL])
        pid, master = _attach_under_pty(tmp_path)
        try:
            assert b"[y/N/a/d]" in _read_pty(master, b"[y/N/a/d]")
            worker.kill()
            worker.wait()
            tail_out = _read_pty(master, b"DONE")
            assert _reap(pid) == 0, f"attach stayed on a dead run's prompt: {tail_out[-300:]!r}"
        finally:
            os.close(master)
    finally:
        worker.kill()
        worker.wait()
    assert tail_out.count(b"[agent6] the execution ended before this prompt was answered") == 1
    assert not (ipc_approvals.approvals_dir(tmp_path) / "approval-1.answer").exists()


def test_a_line_typed_as_the_prompt_closes_writes_no_answer(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """An answer typed after the journal closed the prompt is not written.

    The worker had consumed the first answer, so the late one landed in the empty slot:
    a `no` on disk for a prompt the journal records as approved.
    """
    log = tmp_path / "logs.jsonl"

    def _late_no(_prompt: str, _choices: object, *, policy_line: str, until: object = None) -> str:
        _append_log(log, {"type": "approval.answer", "id": "approval-1", "approved": True})
        return "no"

    monkeypatch.setattr(interact, "default_stdin_approver", _late_no)
    process.write_worker_pid(tmp_path, os.getpid())
    _write_log(log, [{"type": "session.start"}, _OPEN_APPROVAL])
    view = _view()
    fe = plan_watch._CliFrontEnd(tmp_path, view)
    for event in fe.open_prompts_at_attach(log):
        fe.handle(event)
    assert view.notices == [f"[agent6] {ipc.ANSWERED_ELSEWHERE}"]
    assert not (ipc_approvals.approvals_dir(tmp_path) / "approval-1.answer").exists()


def test_a_prompt_whose_execution_ended_takes_no_answer(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """A prompt left open by an execution that ended is closed, though a worker is live again."""
    log = tmp_path / "logs.jsonl"

    def _late_yes(_prompt: str, _choices: object, *, policy_line: str, until: object = None) -> str:
        _append_log(log, {"type": "session.stop", "reason": "steer_abort"})
        _append_log(log, {"type": "session.resume", "turn": 2})
        _append_log(log, {"type": "approval.prompt", "id": "approval-2", "prompt": "rm -rf x"})
        return "yes"

    monkeypatch.setattr(interact, "default_stdin_approver", _late_yes)
    process.write_worker_pid(tmp_path, os.getpid())
    _write_log(log, [{"type": "session.start"}, _OPEN_APPROVAL])
    view = _view()
    fe = plan_watch._CliFrontEnd(tmp_path, view)
    for event in fe.open_prompts_at_attach(log):
        fe.handle(event)
    assert view.notices == ["[agent6] the execution ended before this prompt was answered"]
    assert not list(ipc_approvals.approvals_dir(tmp_path).glob("*.answer"))


def test_attach_asks_the_live_approval_not_the_one_a_dead_start_left_open(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """Attach asks the newest approval alone when no boundary row stands between two.

    A setup approval comes before its execution's boundary row. Attach asked the dead start's
    first, whose answer reached nothing.
    """
    asked: list[str] = []
    monkeypatch.setattr(interact, "default_stdin_approver", _typist("yes", asked))
    process.write_worker_pid(tmp_path, os.getpid())
    log = tmp_path / "logs.jsonl"
    _write_log(
        log,
        [
            {"type": "approval.prompt", "id": "approval-1", "prompt": "dead?"},
            {"type": "approval.prompt", "id": "approval-2", "prompt": "live?"},
        ],
    )
    view = _view()
    fe = plan_watch._CliFrontEnd(tmp_path, view)
    for event in fe.open_prompts_at_attach(log):
        fe.handle(event)
    assert (asked, view.notices) == (["live?"], [])
    (written,) = ipc_approvals.approvals_dir(tmp_path).glob("*.answer")
    assert (written.name, written.read_text()) == ("approval-2.answer", "yes")


@pytest.mark.needs_dev_tty
def test_attach_follows_on_after_a_prompt_answered_elsewhere(tmp_path: pathlib.Path) -> None:
    """The follow loop drops the answered prompt, prints what follows, and asks the next one.

    Attach printed nothing more until a key was pressed.
    """
    process.write_worker_pid(tmp_path, os.getpid())
    log = tmp_path / "logs.jsonl"
    _write_log(log, [{"type": "session.start", "user_task": "t"}, _OPEN_APPROVAL])
    pid, master = pty.fork()
    if pid == 0:  # pragma: no cover - child process
        code = 1
        try:
            # The pty, in place of the streams pytest captured.
            sys.stdin = open(0, closefd=False)  # noqa: SIM115  # held until the child exits
            sys.stdout = open(1, "w", closefd=False)  # noqa: SIM115  # held until the child exits
            sys.stderr = open(2, "w", closefd=False)  # noqa: SIM115  # held until the child exits
            code = plan_watch._watch_transcript(tmp_path)
            sys.stdout.flush()
        finally:
            os._exit(code)
    try:
        assert b"[y/N/a/d]" in _read_pty(master, b"[y/N/a/d]")
        with log.open("a", encoding="utf-8") as fh:  # one write, so the tail reads one batch
            fh.write(
                "".join(
                    json.dumps(event) + "\n"
                    for event in (
                        {**_OPEN_APPROVAL, "type": "approval.answer", "source": "frontend"},
                        {"type": "session.stop", "reason": "steer_abort"},
                        {"type": "session.resume", "turn": 2},
                        {
                            **_OPEN_APPROVAL,
                            "id": "approval-2",
                            "prompt": "Allow run_command: second",
                        },
                    )
                )
            )
        followed = _read_pty(master, b"[y/N/a/d]")
        assert b"second" in followed, f"the resumed execution's prompt was not asked: {followed!r}"
        assert followed.count(f"[agent6] {ipc.ANSWERED_ELSEWHERE} (source: frontend)".encode()) == 1
        os.write(master, b"y\n")
        slot = ipc_approvals.approvals_dir(tmp_path) / "approval-2.answer"
        deadline = time.monotonic() + 10
        while not slot.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert slot.exists(), "the resumed execution's prompt was dropped as answered"
        assert slot.read_text(encoding="utf-8") == "yes"
        _append_log(
            log, {"type": "session.stop", "reason": "finish_session", "verification": "passed"}
        )
        _read_pty(master, b"\x00", seconds=5.0)  # drain to the child's exit
        assert _reap(pid) == 0
    finally:
        os.close(master)


def test_attach_prompts_for_no_queued_or_carried_question(tmp_path: pathlib.Path) -> None:
    """A queued question, or one from an earlier execution, never takes the attach terminal.

    Nothing waits on them: `agent6 answer` takes their answers, and the console names them.
    """
    log = tmp_path / "logs.jsonl"
    queued: dict[str, object] = {
        "type": "question.prompt",
        "id": "question-2",
        "questions": [{"question": "Which DB?"}],
        "wait": False,
    }
    history: list[dict[str, object]] = [
        {"type": "session.start"},
        {"type": "question.prompt", "id": "question-1", "questions": [{"question": "a?"}]},
        {"type": "session.resume"},
        queued,
    ]
    _write_log(log, history)
    fe = plan_watch._CliFrontEnd(tmp_path, _view())
    assert fe.open_prompts_at_attach(log) == []
    handled: list[str] = []
    fe.handle = lambda event: handled.append(str(event.get("id")))  # pyrefly: ignore[method-assign]
    for ev in history:  # the follow loop replays the scanned prefix first
        fe.react(ev)
    fe.react({**queued, "id": "question-3"})
    fe.react({"type": "question.prompt", "id": "question-4", "questions": [{"question": "b?"}]})
    assert handled == ["question-4"]


@pytest.mark.parametrize("at_attach", [True, False], ids=["open at attach", "asked later"])
def test_attach_asks_a_childs_question_at_the_child_and_not_at_its_parent(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, at_attach: bool
) -> None:
    """A question that goes to the parent's model takes no terminal but the one on the child.

    The parent's journal names it and asks nothing; a child's approval still prompts there.
    """
    parent, child = tmp_path / "parent", tmp_path / "parent-p1-l1"
    asked: dict[str, Any] = {
        "type": "parallel.child_activity",
        "child": child.name,
        "activity": "asked",
        "detail": "question-1",
    }
    waiting: dict[str, Any] = {
        "type": "question.prompt",
        "id": "question-1",
        "questions": [{"question": "Which DB?"}],
    }
    put: list[str] = []

    def questioner(questions: tuple[Any, ...], **_k: object) -> tuple[str, ...]:
        put.extend(q.question for q in questions)
        return ("pg",)

    monkeypatch.setattr(interact, "default_stdin_questioner", questioner)
    monkeypatch.setattr(interact, "default_stdin_approver", _typist("yes", put))
    ends: dict[pathlib.Path, plan_watch._CliFrontEnd] = {}
    for session, row in ((parent, asked), (child, waiting)):
        session.mkdir()
        log = session / "logs.jsonl"
        _write_log(log, [{"type": "session.start"}, *([row] if at_attach else [])])
        process.write_worker_pid(session, os.getpid())
        ends[session] = plan_watch._CliFrontEnd(session, _view())
        for event in ends[session].open_prompts_at_attach(log):
            ends[session].handle(event)
        if not at_attach:
            _append_log(log, row)
        _follow(ends[session], log)
        assert put == ([] if session == parent else ["Which DB?"])
    assert ipc_questions.peek_question_answers(child, "question-1") == ("pg",)

    relayed = f"[attempt 1 {child.name}] Allow run_command: ls"
    ends[parent].react({"type": "approval.prompt", "id": "approval-1", "prompt": relayed})
    assert put[1:] == [relayed]
    assert ipc_approvals.answer_written(parent, "approval-1")


@pytest.mark.parametrize("asker", ["the model", "agent6"])
def test_a_piped_attach_says_that_a_childs_parent_can_answer(
    tmp_path: pathlib.Path, asker: str
) -> None:
    """The printed set left that out: one journal row does not say that the model asked it.

    A question agent6 itself asks, before the child starts, goes to the parent's operator.
    """
    runs = tmp_path / "sessions" / "runs"
    parent, child = runs / "atlas", runs / "atlas-p1-l1"
    for session in (parent, child):
        session.mkdir(parents=True)
        process.write_worker_pid(session, os.getpid())
    launch_env.dispatched(child, parent=parent.name, parent_answers=True)
    started: list[dict[str, Any]] = [{"type": "session.start"}] if asker == "the model" else []
    asked = {"id": "question-1", "questions": [{"question": "Which DB?"}]}
    _write_log(child / "logs.jsonl", [*started, {"type": "question.prompt", **asked}])
    view = _view()
    front_end = plan_watch._CliFrontEnd(child, view, terminal=False)
    for event in front_end.open_prompts_at_attach(child / "logs.jsonl"):
        front_end.handle(event)
    (printed,) = view.notices
    assert printed.splitlines() == [
        f"{child.name} question-1 (waiting): 1 question",
        *(["  its parent can answer"] if started else []),
        "  1. Which DB?",
        f"  answer with: agent6 answer {child.name} --question question-1 TEXT",
    ]


@pytest.mark.parametrize(
    ("source", "by", "said"),
    [
        ("parent", {"answered_by": "parent"}, "answered by parent"),
        ("late", {"answered_by": "parent"}, "answered by parent"),
        ("frontend", {}, f"{ipc.ANSWERED_ELSEWHERE} (source: frontend)"),
        # The parent handed down that its own operator gave none.
        ("parent", {}, f"{ipc.ANSWERED_ELSEWHERE} (source: parent)"),
    ],
    ids=["parent", "parent-late", "operator", "nobody"],
)
def test_attach_names_the_parent_that_answered_its_open_question(
    tmp_path: pathlib.Path, monkeypatch: Any, source: str, by: dict[str, str], said: str
) -> None:
    """It read `already answered from another surface (source: parent)`, a word of the journal."""
    log = tmp_path / "logs.jsonl"
    answer = {"type": "question.answer", "id": "question-1", "answers": ["9090"], "source": source}

    def _asks(*_args: object, until: Callable[[], bool], **_kwargs: object) -> None:
        _append_log(log, {**answer, **by})
        assert until()

    monkeypatch.setattr(interact, "default_stdin_questioner", _asks)
    process.write_worker_pid(tmp_path, os.getpid())
    _write_log(log, [{"type": "session.start"}, _OPEN_QUESTION])
    view = _view()
    fe = plan_watch._CliFrontEnd(tmp_path, view)
    for event in fe.open_prompts_at_attach(log):
        fe.handle(event)
    assert view.notices == [f"[agent6] {said}"]
