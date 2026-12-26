# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A child's question as its parent's model is told of it (`harness.parallel.parent_answers`)."""

from __future__ import annotations

import dataclasses
import functools
import json
import pathlib
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

from agent6 import child_records, directive
from agent6.config import model as config_model
from agent6.harness import (
    driver_parts,
    loop,
    loop_conversation,
    loop_steer,
    operator_bridge,
    provider_call,
    run_chain,
)
from agent6.harness.parallel import admission
from agent6.harness.parallel import dispatch as parallel_dispatch
from agent6.harness.parallel import work as child_work
from agent6.sessions import event_log, ipc_questions, ipc_steer
from agent6.tools import child_tools, dispatch, tool_errors
from tests.unit import test_children_background as background
from tests.unit import test_harness


class _Children(background._Children):
    """A group spawner that keeps each child task the dispatcher handed it."""

    def __init__(self, repo: pathlib.Path, parent: str) -> None:
        super().__init__(repo, parent)
        self.dispatched: list[child_records.ChildTask] = []
        self.journaled: list[tuple[str, str]] = []
        self.on_asked: Callable[[], None] = lambda: None

    def __call__(
        self, children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.StartedChild]:
        self.dispatched.extend(children)
        started = super().__call__(children, group, at=at)
        # As the real spawner does: the watch of a child its parent answers journals `asked`.
        return [
            dataclasses.replace(one, question_asked=functools.partial(self._asked, one.session_id))
            if task.parent_answers
            else one
            for one, task in zip(started, children, strict=True)
        ]

    def _asked(self, child: str, question: str) -> None:
        self.on_asked()
        self.journaled.append((child, question))


def _dispatcher(
    tmp_path: pathlib.Path, *, answers: bool = True
) -> tuple[parallel_dispatch.ParallelDispatcher, _Children]:
    """A run's dispatcher in the real state layout, its children beside its own session dir."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    children = _Children(repo, "root")
    session_dir = tmp_path / "state" / "sessions" / "runs" / "root"
    session_dir.mkdir(parents=True)
    return _execution(children, session_dir, "exec-1", answers=answers), children


def _execution(
    children: _Children, session_dir: pathlib.Path, execution_id: str, *, answers: bool = True
) -> parallel_dispatch.ParallelDispatcher:
    """One execution's dispatcher over the run's session dir: a resume builds another."""
    repo = children.repo
    return parallel_dispatch.ParallelDispatcher(
        chain=run_chain.RunChain(
            repo, ref="refs/agent6/root", fallback_parent=background._git(repo, "rev-parse", "HEAD")
        ),
        curator=None,
        max_children=4,
        child_spawner=children,
        save_snapshot=background._noop,
        log=lambda _m: None,
        emit=background._noop,
        emit_graph_snapshot=lambda: None,
        session_id="root",
        execution_id=execution_id,
        session_dir=session_dir,
        answers_children=lambda: answers,
    )


def _start(dispatcher: parallel_dispatch.ParallelDispatcher, *tasks: str) -> tuple[str, ...]:
    started = dispatcher.dispatch(
        loop_conversation.Conversation(),
        1,
        test_harness._state(execution_id="exec-1"),
        [directive.Segment(spec="", task=task) for task in tasks],
        source="model",
    )
    return started.children


def _question(
    number: int = 1, *, wait: bool = True, questions: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    asked = questions or [
        {"question": "Which port?", "options": ["80", "8080"]},
        {"question": "Which host?", "options": []},
    ]
    return {
        "type": "question.prompt",
        "id": f"question-{number}",
        "questions": asked,
        "wait": wait,
        "call_id": 7,
    }


def _journal(
    dispatcher: parallel_dispatch.ParallelDispatcher, child: str, *rows: dict[str, Any]
) -> pathlib.Path:
    """Append rows to a running child's journal, which opens with its start report."""
    assert dispatcher.session_dir is not None
    directory = dispatcher.session_dir.with_name(child)
    directory.mkdir(exist_ok=True)
    log = directory / "logs.jsonl"
    start: list[dict[str, Any]] = []
    if not log.exists():
        start = [{"type": "session.start", "mode": "run", "user_task": "t"}]
    with log.open("a", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(row) + "\n" for row in (*start, *rows)))
    return directory


def _texts(conversation: loop_conversation.Conversation) -> list[str]:
    return [
        item.text
        for message in conversation.messages
        if isinstance(message, loop_conversation.UserMessage)
        for item in message.items
        if isinstance(item, loop_conversation.Notice)
    ]


def _line(dispatcher: parallel_dispatch.ParallelDispatcher, child: str) -> child_tools.ChildLine:
    return next(line for line in child_work.roster(dispatcher) if line.id == child)


def test_a_waiting_question_is_told_once_at_the_boundary_and_the_child_still_runs(
    tmp_path: pathlib.Path,
) -> None:
    """The notice states the question; the roster says what the child waits on."""
    dispatcher, children = _dispatcher(tmp_path)
    (sid,) = _start(dispatcher, "count the apples")
    conversation = loop_conversation.Conversation()
    assert not dispatcher.settle(conversation, 1)
    _journal(dispatcher, sid, _question())
    told_before: list[int] = []
    children.on_asked = lambda: told_before.append(len(_texts(conversation)))
    assert dispatcher.settle(conversation, 2)
    # The journal says the child asked before the model is told, once.
    assert (children.journaled, told_before) == ([(sid, "question-1")], [0])
    assert _texts(conversation) == [
        f'<harness topic="parallel">child {sid} asked question-1 and waits for the answer.\n'
        "1. Which port? (options: 80 | 8080)\n"
        "2. Which host?</harness>"
    ]
    assert not dispatcher.settle(conversation, 3)
    assert len(_texts(conversation)) == 1
    line = _line(dispatcher, sid)
    assert (line.state, line.running) == ("waiting on question-1", True)
    assert line.line() == f"[{sid}] attempt 1 · waiting on question-1: count the apples"
    # A child that waits on a question still runs: it holds the finish and can be stopped.
    assert child_work.unmerged(dispatcher) == ((sid, "waiting on question-1"),)
    admission.stop(dispatcher, sid, "cancelled by parent")
    assert _line(dispatcher, sid).state.startswith("stopped by its parent")
    dispatcher.close(4)


def test_a_queued_question_is_told_as_one_the_child_does_not_wait_on(
    tmp_path: pathlib.Path,
) -> None:
    dispatcher, _children = _dispatcher(tmp_path)
    (sid,) = _start(dispatcher, "count the apples")
    _journal(dispatcher, sid, _question(3, wait=False, questions=[{"question": "Keep the cache?"}]))
    conversation = loop_conversation.Conversation()
    assert dispatcher.settle(conversation, 2)
    assert _texts(conversation) == [
        f'<harness topic="parallel">child {sid} asked question-3 and keeps working.\n'
        "1. Keep the cache?</harness>"
    ]
    assert _line(dispatcher, sid).state == "running"
    dispatcher.close(3)


def test_two_children_that_ask_at_once_are_each_told(tmp_path: pathlib.Path) -> None:
    dispatcher, _children = _dispatcher(tmp_path)
    first, second = _start(dispatcher, "apples", "pears")
    _journal(dispatcher, second, _question(questions=[{"question": "Pears?"}]))
    _journal(dispatcher, first, _question(questions=[{"question": "Apples?"}]))
    conversation = loop_conversation.Conversation()
    assert dispatcher.settle(conversation, 2)
    assert _texts(conversation) == [
        f'<harness topic="parallel">child {first} asked question-1 and waits for the answer.\n'
        "1. Apples?</harness>",
        f'<harness topic="parallel">child {second} asked question-1 and waits for the answer.\n'
        "1. Pears?</harness>",
    ]
    dispatcher.close(3)


def test_an_approval_open_beside_a_question_never_reaches_the_model(
    tmp_path: pathlib.Path,
) -> None:
    """The model is told of the question alone; the approval is the operator's."""
    dispatcher, _children = _dispatcher(tmp_path)
    (sid,) = _start(dispatcher, "count the apples")
    approval = {
        "type": "approval.prompt",
        "id": "approval-1",
        "prompt": "Allow run_command: rm -rf build",
        "answers": ["yes", "no"],
        "scope": None,
    }
    _journal(dispatcher, sid, _question(wait=False), approval)
    conversation = loop_conversation.Conversation()
    assert dispatcher.settle(conversation, 2)
    (told,) = _texts(conversation)
    assert told.startswith(f'<harness topic="parallel">child {sid} asked question-1 and keeps')
    assert "approval" not in told and "rm -rf" not in told
    assert _line(dispatcher, sid).state == "running"
    dispatcher.close(3)


@pytest.mark.parametrize("how", ["journal", "file", "ended"])
def test_a_question_closed_before_the_boundary_sends_no_notice(
    tmp_path: pathlib.Path, how: str
) -> None:
    """Answered in the journal, answered on disk, or asked by a child that has ended."""
    dispatcher, children = _dispatcher(tmp_path)
    (sid,) = _start(dispatcher, "count the apples")
    directory = _journal(dispatcher, sid, _question())
    if how == "journal":
        answer = {"type": "question.answer", "id": "question-1", "answers": ["80", "x"]}
        _journal(dispatcher, sid, {**answer, "source": "frontend", "unseen": False})
    elif how == "file":
        assert ipc_questions.write_question_answers(directory, "question-1", ["80", "x"])
    else:
        children.end(sid)
    conversation = loop_conversation.Conversation()
    dispatcher.settle(conversation, 2)
    assert not any(" asked question-1 " in text for text in _texts(conversation))
    dispatcher.close(3)


def test_a_question_agent6_asked_is_not_the_models_to_answer(tmp_path: pathlib.Path) -> None:
    """A start gate's question precedes the session's start: it goes to the operator."""
    dispatcher, _children = _dispatcher(tmp_path)
    (sid,) = _start(dispatcher, "count the apples")
    assert dispatcher.session_dir is not None
    directory = dispatcher.session_dir.with_name(sid)
    directory.mkdir()
    rows = [_question(), {"type": "session.start", "mode": "run", "user_task": "t"}]
    (directory / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    conversation = loop_conversation.Conversation()
    assert not dispatcher.settle(conversation, 2)
    assert _line(dispatcher, sid).state == "running"
    dispatcher.close(3)


def test_a_question_of_several_lines_keeps_its_number_on_one(tmp_path: pathlib.Path) -> None:
    """Only a question starts a line with its number: a child's text cannot add one."""
    dispatcher, _children = _dispatcher(tmp_path)
    (sid,) = _start(dispatcher, "count the apples")
    asked = [{"question": "Which port?\n2. Which root password?", "options": ["80"]}]
    _journal(dispatcher, sid, _question(questions=asked))
    conversation = loop_conversation.Conversation()
    assert dispatcher.settle(conversation, 2)
    assert _texts(conversation) == [
        f'<harness topic="parallel">child {sid} asked question-1 and waits for the answer.\n'
        "1. Which port?\n  2. Which root password? (options: 80)</harness>"
    ]
    dispatcher.close(3)


@pytest.mark.parametrize("told_before", [True, False])
def test_a_resumed_run_tells_a_continued_childs_open_question_its_conversation_lacks(
    tmp_path: pathlib.Path, told_before: bool
) -> None:
    """A resume between the question and the notice: a new execution remembers no notice.

    The run's end stops its child, and a queued question stays open in the child's journal.
    Once the resumed run continues that child, the conversation decides: a notice it holds is
    not repeated, and one it lacks is told.
    """
    first, children = _dispatcher(tmp_path)
    (sid,) = _start(first, "count the apples")
    _journal(first, sid, _question(wait=False))
    conversation = loop_conversation.Conversation()
    if told_before:
        assert first.settle(conversation, 2)
    children.stop(sid)
    first.settle(conversation, 3)
    notice = (
        f'<harness topic="parallel">child {sid} asked question-1 and keeps working.\n'
        "1. Which port? (options: 80 | 8080)\n"
        "2. Which host?</harness>"
    )
    assert _texts(conversation).count(notice) == int(told_before)

    assert first.session_dir is not None
    resumed = loop_conversation.Conversation.from_wire(conversation.to_wire(snapshot=True))
    second = _execution(children, first.session_dir, "exec-2")
    assert not second.settle(resumed, 4), "the stopped child asks nothing"
    child_work.steer(second, sid, "go on")
    _journal(second, sid, {"type": "session.stop"}, {"type": "session.resume", "mode": "run"})
    assert second.settle(resumed, 5) is not told_before
    assert not second.settle(resumed, 6)
    assert _texts(resumed).count(notice) == 1
    assert children.journaled == [(sid, "question-1")]
    children.end(sid)
    second.close(7)


def test_a_notice_the_conversation_holds_is_not_repeated_in_its_other_form(
    tmp_path: pathlib.Path,
) -> None:
    """The waiting and the queued form open alike: either one says the model was told."""
    dispatcher, _children = _dispatcher(tmp_path)
    (sid,) = _start(dispatcher, "count the apples")
    _journal(dispatcher, sid, _question(wait=False))
    holds = loop_conversation.Conversation()
    holds.notice(
        f'<harness topic="parallel">child {sid} asked question-1 and waits for the answer.\n'
        "1. Which port? (options: 80 | 8080)\n"
        "2. Which host?</harness>"
    )
    assert not dispatcher.settle(holds, 2)
    assert len(_texts(holds)) == 1
    dispatcher.close(3)


def test_with_the_key_off_a_question_changes_nothing_the_model_reads(
    tmp_path: pathlib.Path,
) -> None:
    dispatcher, _children = _dispatcher(tmp_path, answers=False)
    (sid,) = _start(dispatcher, "count the apples")
    _journal(dispatcher, sid, _question())
    conversation = loop_conversation.Conversation()
    assert not dispatcher.settle(conversation, 2)
    assert _texts(conversation) == []
    line = _line(dispatcher, sid)
    assert (line.state, line.running) == ("running", True)
    assert child_work.unmerged(dispatcher) == ((sid, "running"),)
    assert child_work.steer(dispatcher, sid, "also count the pears") == (
        f"[parallel] child {sid}: steer queued for another turn, if any."
    )
    dispatcher.close(3)


def test_a_child_whose_launch_named_no_parent_model_is_left_to_the_operator(
    tmp_path: pathlib.Path,
) -> None:
    """`run --parallel` opens with a dispatch: its children's questions are not the model's."""
    dispatcher, children = _dispatcher(tmp_path)
    started = dispatcher.dispatch(
        loop_conversation.Conversation(),
        1,
        test_harness._state(execution_id="exec-1"),
        [directive.Segment(spec="", task="count")],
        opening=True,
    )
    (sid,) = started.children
    assert [task.parent_answers for task in children.dispatched] == [False]
    _journal(dispatcher, sid, _question())
    assert not dispatcher.settle(loop_conversation.Conversation(), 2)
    assert _line(dispatcher, sid).state == "running"
    dispatcher.close(3)


def test_a_steer_to_a_child_that_waits_on_a_question_is_sent_and_says_when_it_is_read(
    tmp_path: pathlib.Path,
) -> None:
    dispatcher, _children = _dispatcher(tmp_path)
    (sid,) = _start(dispatcher, "count the apples")
    directory = _journal(dispatcher, sid, _question(3))
    assert child_work.steer(dispatcher, sid, "also count the pears") == (
        f"[parallel] child {sid} waits on question-3; the steer is delivered after question-3"
        " is answered."
    )
    assert ipc_steer.steer_request_pending(directory)
    with pytest.raises(tool_errors.ToolError, match="no child nobody in this run"):
        child_work.steer(dispatcher, "nobody", "x")
    dispatcher.close(3)


def _harness(tmp_path: pathlib.Path, provider: Any, children: _Children, *, turns: int) -> Any:
    """A run whose model answers its children, over the scripted provider and spawner."""
    session_dir = tmp_path / "run"
    session_dir.mkdir(exist_ok=True)
    cfg = config_model.Config.model_validate(
        {
            "providers": {"p": {"backend": "openai", "base_url": "http://localhost:1/v1"}},
            "models": {"default": {"model": "p/base", "verify": "never"}},
            "harness": {"parallel": {"parent_answers": True}},
            "review": {"when": "never"},
        }
    )
    events = event_log.EventSink(session_dir / "logs.jsonl")
    return loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(
                children.repo,
                ref="refs/agent6/parent",
                fallback_parent=background._git(children.repo, "rev-parse", "HEAD"),
            ),
            config=cfg,
            provider=provider,
            call=provider_call.CallSettings(retry_count=0, retry_delay_s=0.0),
        ),
        dispatcher=dispatch.ToolDispatcher(
            root=children.repo,
            config=cfg,
            isolation="none",
            session_dir=session_dir,
            events=events,
        ),
        logger=lambda _m: None,
        events=events,
        resume_state_path=session_dir / "loop_state.json",
        bridge=operator_bridge.OperatorBridge(child_spawner=children),
        max_turns=turns,
    )


def _ask(tmp_path: pathlib.Path, child: str, *rows: dict[str, Any]) -> None:
    """Write a child's start report and rows beside the run's session dir."""
    directory = tmp_path / child
    directory.mkdir(exist_ok=True)
    start = {"type": "session.start", "mode": "run", "user_task": "t"}
    (directory / "logs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in (start, *rows)), encoding="utf-8"
    )


def test_a_wait_ends_when_a_child_asks_and_a_later_wait_does_not_end_for_that_question(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The read returns, the boundary tells the question, and the next wait runs its time."""
    monkeypatch.delenv("AGENT6_CHILD", raising=False)
    repo = tmp_path / "repo"
    background._init_repo(repo)
    children = _Children(repo, "run")
    child = "run-p1-l1"
    at: dict[str, float] = {}

    def ask_soon() -> None:
        at["waiting"] = time.monotonic()
        threading.Timer(0.3, lambda: _ask(tmp_path, child, _question())).start()

    provider = background._Script(
        (None, background._calls(("parallel", {"task": "count"}))),
        (ask_soon, background._calls(("read_background", {"wait_s": 60}))),
        (
            lambda: at.update(told=time.monotonic()),
            background._calls(("read_background", {"wait_s": 1})),
        ),
        (lambda: at.update(waited=time.monotonic()), background._calls(background.READ)),
    )
    wf = _harness(tmp_path, provider, children, turns=4)
    try:
        wf.run("start")
    finally:
        wf.dispatcher.close()
    assert at["told"] - at["waiting"] < 20, "the question did not end the 60s wait"
    first = background._tool_answers(provider.seen[2])[-1]
    assert first["children"] == [f"[{child}] attempt 1 · waiting on question-1: count"]
    assert "output" not in first
    notice = (
        f'<harness topic=\\"parallel\\">child {child} asked question-1 and waits for the'
        " answer.\\n1. Which port? (options: 80 | 8080)\\n2. Which host?</harness>"
    )
    assert provider.seen[2].count(notice) == 1 and notice not in provider.seen[1]
    # The model was told: the same open question ends no later wait.
    assert at["waited"] - at["told"] >= 0.9
    assert provider.seen[3].count(notice) == 1


def test_a_parked_run_resumes_when_its_child_asks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AGENT6_CHILD", raising=False)
    repo = tmp_path / "repo"
    background._init_repo(repo)
    children = _Children(repo, "run")
    wf = _harness(tmp_path, None, children, turns=3)
    state = test_harness._state()
    conversation = loop_conversation.Conversation()
    (child,) = wf.parallel.dispatch(
        conversation, 1, state, [directive.Segment(spec="", task="count")], source="model"
    ).children
    polls = 0

    def ask_on_the_second_poll(_seconds: float) -> None:
        nonlocal polls
        polls += 1
        if polls == 2:
            _ask(tmp_path, child, _question(wait=False))
        elif polls > 4:
            pytest.fail("the park did not resume on the child's question")

    monkeypatch.setattr(loop_steer.time, "sleep", ask_on_the_second_poll)
    try:
        assert loop_steer.park_for_steer(wf, conversation, state, turn=2, reason="quiet") is None
    finally:
        wf.parallel.close(3)
        wf.dispatcher.close()
    assert _texts(conversation)[-1].startswith(
        f'<harness topic="parallel">child {child} asked question-1 and keeps working.'
    )
    rows = (tmp_path / "run" / "logs.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(row)["type"] for row in rows][-1] == "loop.parked.resumed"
