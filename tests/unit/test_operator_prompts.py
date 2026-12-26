# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The one gate every operator prompt goes through (`tools.operator_prompts`).

It mints the ids, journals the prompt and answer pair, names the call a prompt gates, and no front-
end journals a copy.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys
import threading
from collections.abc import Callable
from concurrent import futures
from typing import Any

import pytest

from agent6 import terminal
from agent6.config import model as config_model
from agent6.sessions import event_log, ipc_approvals, ipc_questions, journal
from agent6.tools import dispatch, operator_prompts, schema, tool_errors
from agent6.ui.cli import interact, steer_tty

_SRC = pathlib.Path(__file__).resolve().parents[2] / "src" / "agent6"


def _journal(session_dir: pathlib.Path) -> list[dict[str, Any]]:
    lines = (session_dir / "logs.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _of(session_dir: pathlib.Path, event_type: str) -> list[dict[str, Any]]:
    return [e for e in _journal(session_dir) if e["type"] == event_type]


def _deny(_request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
    return operator_prompts.ApprovalAnswer("no", "stdin")


def _sink(session_dir: pathlib.Path) -> event_log.EventSink:
    session_dir.mkdir(parents=True, exist_ok=True)
    return event_log.EventSink(session_dir / "logs.jsonl")


def _prompts(
    session_dir: pathlib.Path, events: event_log.EventSink, **kw: Any
) -> operator_prompts.OperatorPrompts:
    return operator_prompts.OperatorPrompts(journal=events.emit, session_dir=session_dir, **kw)


def _dispatcher(
    session_dir: pathlib.Path,
    events: event_log.EventSink,
    prompts: operator_prompts.OperatorPrompts,
) -> dispatch.ToolDispatcher:
    """A run's wiring: the gate and the dispatcher journal to the one sink."""
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"run_commands": "ask"},
            "harness": {
                "verify": {"command": ["true"]},
            },
        }
    )
    return dispatch.ToolDispatcher(
        root=session_dir.parent, config=cfg, prompts=prompts, events=events, session_dir=session_dir
    )


def test_an_approval_is_journaled_with_the_call_it_gates(tmp_path: pathlib.Path) -> None:
    """An approval is journaled with the call it gates.

    The dispatcher journals tool.call, then the gate journals the prompt stamped with that call's id
    and the answer with the approver's source.
    """
    session_dir = tmp_path / "run"
    events = _sink(session_dir)
    d = _dispatcher(session_dir, events, _prompts(session_dir, events, approver=_deny))
    with pytest.raises(tool_errors.ToolDeniedError):
        d.dispatch("run_command", {"argv": ["ls"]})
    (call,) = _of(session_dir, "tool.call")
    (prompt,) = _of(session_dir, "approval.prompt")
    (answer,) = _of(session_dir, "approval.answer")
    assert prompt["call_id"] == call["call_id"]
    assert (prompt["prompt"], prompt["answers"]) == (
        "Allow run_command: ls",
        ["yes", "session", "no", "session-deny"],
    )
    assert (answer["id"], answer["approved"], answer["source"]) == (prompt["id"], False, "stdin")


def test_an_answer_written_for_one_execution_reaches_no_approval_of_the_next(
    tmp_path: pathlib.Path,
) -> None:
    """A surface that still shows a dead execution's approval cannot answer the next one's.

    The terminal UI, attach, the command line and a parent write the answer by the prompt's id
    alone, and each execution's first approval was approval-1.
    """
    session_dir = tmp_path / "run"
    events = _sink(session_dir)
    shown: list[str] = []

    def _dies(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        shown.append(request.id)
        raise KeyboardInterrupt

    def _waits(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        assert ipc_approvals.write_answer(session_dir, shown[0], "yes")
        reply = ipc_approvals.read_answer(session_dir, request.id, timeout_s=0.0)
        return operator_prompts.ApprovalAnswer(reply or "no", "frontend")

    with pytest.raises(KeyboardInterrupt):
        _prompts(session_dir, events, approver=_dies).approve("Allow run_command: ls")
    assert not _prompts(session_dir, events, approver=_waits).approve("Allow rm -rf .").approved


def test_a_question_is_journaled_with_the_call_it_gates(tmp_path: pathlib.Path) -> None:
    session_dir = tmp_path / "run"
    events = _sink(session_dir)
    seen: list[operator_prompts.QuestionRequest] = []

    def _pick(request: operator_prompts.QuestionRequest, /) -> operator_prompts.QuestionAnswer:
        seen.append(request)
        return operator_prompts.QuestionAnswer(("b",), "stdin")

    d = _dispatcher(session_dir, events, _prompts(session_dir, events, questioner=_pick))
    out = d.dispatch("ask_user", {"questions": [{"question": "which?", "options": ["a", "b"]}]})
    assert out.to_wire() == {"id": "question-1", "status": "answered", "answers": ["b"]}
    (call,) = _of(session_dir, "tool.call")
    (prompt,) = _of(session_dir, "question.prompt")
    (answer,) = _of(session_dir, "question.answer")
    assert prompt["call_id"] == call["call_id"] == seen[0].call_id
    assert prompt["id"] == "question-1" == seen[0].id
    assert prompt["questions"] == [{"question": "which?", "options": ["a", "b"]}]
    assert (answer["answers"], answer["source"]) == (["b"], "stdin")


def test_concurrent_reviewers_each_name_their_own_call(tmp_path: pathlib.Path) -> None:
    """Concurrent reviewers each name their own call.

    Two reviewers dispatch at once on one dispatcher, both past their stamp before either reads it:
    each prompt names the call its own thread is dispatching (a stamp shared across threads would
    name the other reviewer's).
    """
    session_dir = tmp_path / "run"
    events = _sink(session_dir)
    named: dict[str, int | None] = {}

    def _record(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        named[request.prompt] = request.call_id
        return operator_prompts.ApprovalAnswer("no", "stdin")

    d = _dispatcher(session_dir, events, _prompts(session_dir, events, approver=_record))
    both_stamped = threading.Barrier(2)
    policy = d.command_policy

    def _rendezvous() -> str:
        both_stamped.wait(timeout=10)
        return policy()

    d.command_policy = _rendezvous  # pyrefly: ignore[method-assign]  # read after the stamp, before the gate
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        reviewers = [pool.submit(d.dispatch, "run_command", {"argv": ["ls", arg]}) for arg in "ab"]
        for reviewer in reviewers:
            with pytest.raises(tool_errors.ToolDeniedError):
                reviewer.result(timeout=30)
    stamped = {
        " ".join(e["args_preview"]["argv"]): e["call_id"] for e in _of(session_dir, "tool.call")
    }
    assert named == {f"Allow run_command: {argv}": cid for argv, cid in stamped.items()}
    assert len(set(named.values())) == 2


def test_a_verify_the_harness_runs_gates_no_call(tmp_path: pathlib.Path) -> None:
    """A verify the harness runs gates no call.

    `run_verify` outside a dispatch (the harness's own certification) goes through the same gate and
    carries no call; so does a question asked before the loop.
    """
    session_dir = tmp_path / "run"
    events = _sink(session_dir)
    prompts = _prompts(session_dir, events, approver=_deny)
    d = _dispatcher(session_dir, events, prompts)
    with pytest.raises(tool_errors.ToolDeniedError):
        d.run_verify()
    prompts.ask((schema.UserQuestion(question="stash?", options=("stash", "cancel")),))
    (approval,) = _of(session_dir, "approval.prompt")
    (question,) = _of(session_dir, "question.prompt")
    assert approval["prompt"] == "Allow run_verify_command: true"
    assert approval["call_id"] is None and question["call_id"] is None


def test_a_standing_grant_answers_without_a_prompt(tmp_path: pathlib.Path) -> None:
    """An "Allow all" for a scope answers that scope's later prompts itself.

    No front-end is asked and no prompt is journaled, only the answer. The id is still consumed, so
    the sequence stays in step on every surface.
    """
    session_dir = tmp_path / "run"
    events = _sink(session_dir)
    seen: list[str] = []

    def _record(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        seen.append(request.id)
        return operator_prompts.ApprovalAnswer("no", "stdin")

    prompts = _prompts(session_dir, events, approver=_record)
    ipc_approvals.set_session_allow(session_dir, ipc_approvals.COMMAND_SCOPE)
    assert (
        prompts.approve("Allow run_command: ls", scope=ipc_approvals.COMMAND_SCOPE).approved is True
    )
    assert seen == [] and _of(session_dir, "approval.prompt") == []
    (answer,) = _of(session_dir, "approval.answer")
    assert (answer["approved"], answer["source"]) == (True, "session")
    prompts.approve("Allow fetch: evil.example /x")  # no scope: the grant covers nothing
    (asked,) = seen
    assert asked != answer["id"]


@pytest.mark.parametrize(
    ("answer", "scope", "approved", "standing"),
    [
        ("yes", ipc_approvals.COMMAND_SCOPE, True, False),
        ("session", ipc_approvals.COMMAND_SCOPE, True, True),
        ("no", ipc_approvals.COMMAND_SCOPE, False, False),
        ("session-deny", ipc_approvals.COMMAND_SCOPE, False, True),
        # A prompt with no scope offers no session answer, so one written anyway denies.
        ("session", None, False, False),
    ],
)
def test_the_answer_row_says_whether_the_choice_stands(
    tmp_path: pathlib.Path, answer: str, scope: str | None, approved: bool, standing: bool
) -> None:
    """An "allow all" journaled as a single allow, and a "deny all" as a single deny.

    Every front-end hands the gate its literal answer; the gate records a standing one for the
    scope and says so in the row. A gate with no scope takes none.
    """

    def _answer(_request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        return operator_prompts.ApprovalAnswer(answer, "frontend")

    session_dir = tmp_path / "run"
    prompts = _prompts(session_dir, _sink(session_dir), approver=_answer)
    assert prompts.approve("Allow run_command: ls", scope=scope).approved is approved
    (row,) = _of(session_dir, "approval.answer")
    assert (row["approved"], row["standing"], row["source"]) == (approved, standing, "frontend")
    marked = ipc_approvals.session_allow_set(
        session_dir, "command"
    ) or ipc_approvals.session_deny_set(session_dir, "command")
    assert marked is standing


@pytest.mark.parametrize("granted", [False, True])
def test_the_answer_row_names_the_call_it_gates(tmp_path: pathlib.Path, granted: bool) -> None:
    """A call a standing "allow all" answered left a row naming no tool call."""
    session_dir = tmp_path / "run"
    prompts = _prompts(session_dir, _sink(session_dir), approver=_deny)
    if granted:
        ipc_approvals.set_session_allow(session_dir, ipc_approvals.COMMAND_SCOPE)
    prompts.approve("Allow run_command: ls", scope=ipc_approvals.COMMAND_SCOPE, call_id=7)
    (row,) = _of(session_dir, "approval.answer")
    assert (row["source"], row["call_id"]) == ("session" if granted else "stdin", 7)


def test_a_premature_answer_is_cleared_before_the_prompt_is_journaled(
    tmp_path: pathlib.Path,
) -> None:
    """A premature answer is cleared before the prompt is journaled.

    An execution's next id follows from the last, so an answer written ahead of its prompt must be
    gone before any front-end could read the slot: the gate clears it, then journals the prompt,
    then asks.
    """
    session_dir = tmp_path / "run"
    events = _sink(session_dir)
    observed: list[tuple[int, str]] = []

    def _observe(_request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        written = len(list(session_dir.glob("approvals/*.answer")))
        observed.append((written, _journal(session_dir)[-1]["type"]))
        return operator_prompts.ApprovalAnswer("no", "stdin")

    prompts = _prompts(session_dir, events, approver=_observe)
    first = prompts.approve("Allow run_command: ls", scope=ipc_approvals.COMMAND_SCOPE)
    ahead = f"{first.id.removesuffix('1')}2"
    ipc_approvals.write_answer(session_dir, ahead, "yes")  # the premature POST
    second = prompts.approve("Allow run_command: ls", scope=ipc_approvals.COMMAND_SCOPE)
    assert (second.id, second.approved) == (ahead, False)
    assert observed == [(0, "approval.prompt")] * 2


def test_answers_align_to_the_questions(tmp_path: pathlib.Path) -> None:
    """Answers align to the questions.

    A front-end that answered fewer questions leaves the rest unanswered (the TUI writes no answers
    for a dismissed modal); more answers than questions is a front-end defect and fails loudly.
    """
    session_dir = tmp_path / "run"
    events = _sink(session_dir)
    questions = (schema.UserQuestion(question="a?"), schema.UserQuestion(question="b?"))

    def _short(_request: operator_prompts.QuestionRequest, /) -> operator_prompts.QuestionAnswer:
        return operator_prompts.QuestionAnswer((), "frontend")

    assert _prompts(session_dir, events, questioner=_short).ask(questions).answers == ("", "")
    (answer,) = _of(session_dir, "question.answer")
    assert answer["answers"] == ["", ""]

    def _long(_request: operator_prompts.QuestionRequest, /) -> operator_prompts.QuestionAnswer:
        return operator_prompts.QuestionAnswer(("x", "y", "z"), "frontend")

    with pytest.raises(ValueError, match="2 questions with 3 answers"):
        _prompts(session_dir, events, questioner=_long).ask(questions)


def test_every_prompt_event_has_exactly_one_emitter() -> None:
    """Every prompt event has exactly one emitter.

    The prompt and answer pairs are journaled in one place; a front-end that journals its own copy
    drifts (its own counter, its own idea of the gated call).
    """
    # A record handed to a sink is an emit; a reader's `case` or `return` of one is not.
    emits = re.compile(
        r"(?:_journal|emit)\(\s*(?:\w+ := )?journal_operator\.(Approval|Question)(Prompt|Answer)\("
    )
    sites: dict[str, set[str]] = {}
    for path in _SRC.rglob("*.py"):
        for match in emits.finditer(path.read_text(encoding="utf-8")):
            event = f"{match.group(1).lower()}.{match.group(2).lower()}"
            sites.setdefault(event, set()).add(str(path.relative_to(_SRC)))
    assert sites == {
        "approval.prompt": {"tools/operator_prompts.py"},
        "approval.answer": {"tools/operator_prompts.py"},
        "question.prompt": {"tools/operator_prompts.py"},
        "question.answer": {"tools/operator_prompts.py"},
    }


def test_a_queued_question_returns_pending_and_journals_no_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`wait=false` journals the prompt, calls no questioner and returns the pending status."""
    from agent6 import portable

    session_dir = tmp_path / "s"
    events = _sink(session_dir)

    def _never(_request: operator_prompts.QuestionRequest, /) -> operator_prompts.QuestionAnswer:
        pytest.fail("a queued question reaches no questioner")

    prompts = _prompts(session_dir, events, questioner=_never)
    questions = (schema.UserQuestion(question="which?", options=("a", "b")),)
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: False)
    answer = prompts.ask(questions, call_id=3, wait=False)
    assert answer.status == "pending" and answer.answers == () and answer.id == "question-1"
    assert answer.note == (
        "no front-end or terminal attached; away mode unset; queued: the answers arrive as a"
        " message at a later turn, or on resume"
    )
    (prompt,) = _of(session_dir, "question.prompt")
    assert prompt["wait"] is False and prompt["call_id"] == 3
    assert _of(session_dir, "question.answer") == []
    assert [p.id for p in prompts.pending()] == ["question-1"]


def test_late_answers_are_consumed_once_and_journaled_as_late(tmp_path: pathlib.Path) -> None:
    """An answer file for a queued question is taken once, journaled as `late`, and gone."""
    session_dir = tmp_path / "s"
    events = _sink(session_dir)
    prompts = _prompts(session_dir, events)
    first = (schema.UserQuestion(question="first?", options=("a", "b")),)
    second = (schema.UserQuestion(question="second?"), schema.UserQuestion(question="third?"))
    prompts.ask(first, wait=False)
    prompts.ask(second, wait=False)
    assert prompts.collect_answers() == ()
    assert ipc_questions.write_question_answers(session_dir, "question-2", ["x", "y"])
    (late,) = prompts.collect_answers()
    assert late.id == "question-2" and late.answers == ("x", "y") and late.questions == second
    (row,) = _of(session_dir, "question.answer")
    assert row["id"] == "question-2" and row["source"] == "late" and row["unseen"] is False
    assert row["answers"] == ["x", "y"]
    assert prompts.collect_answers() == ()
    assert [p.id for p in prompts.pending()] == ["question-1"]
    assert not ipc_questions.question_answers_written(session_dir, "question-2")


def test_question_ids_continue_from_the_number_given(tmp_path: pathlib.Path) -> None:
    """A later execution numbers its questions after the journal's, so an id names one prompt."""
    session_dir = tmp_path / "s"
    events = _sink(session_dir)
    seeded = operator_prompts.QuestionRequest(
        id="question-2", questions=(schema.UserQuestion(question="old?"),), call_id=1, wait=False
    )
    prompts = _prompts(session_dir, events, first_question=4, pending=(seeded,))
    prompts.ask((schema.UserQuestion(question="new?"),), wait=False)
    assert [p.id for p in prompts.pending()] == ["question-2", "question-4"]
    assert ipc_questions.write_question_answers(session_dir, "question-2", ["kept"])
    (late,) = prompts.collect_answers()
    assert late.id == "question-2" and late.questions == seeded.questions


def test_an_unanswered_question_carries_the_state_in_its_result(tmp_path: pathlib.Path) -> None:
    """A questioner that could reach nobody says so; a blank a person left is an answer."""
    session_dir = tmp_path / "s"
    events = _sink(session_dir)

    def _nobody(request: operator_prompts.QuestionRequest, /) -> operator_prompts.QuestionAnswer:
        return operator_prompts.QuestionAnswer(
            tuple("" for _ in request.questions),
            "away-deny",
            status="unanswered",
            note="no front-end attached; away mode deny: not queued, no answer",
        )

    def _blank(request: operator_prompts.QuestionRequest, /) -> operator_prompts.QuestionAnswer:
        return operator_prompts.QuestionAnswer(tuple("" for _ in request.questions), "stdin")

    questions = (schema.UserQuestion(question="which?", options=("a", "b")),)
    unanswered = _prompts(session_dir, events, questioner=_nobody).ask(questions)
    assert unanswered.status == "unanswered" and "away mode deny" in unanswered.note
    blank = _prompts(session_dir, events, questioner=_blank).ask(questions)
    assert blank.status == "answered" and blank.note == "" and blank.answers == ("",)
    rows = _of(session_dir, "question.answer")
    assert [r["unseen"] for r in rows] == [True, False]
    assert not hasattr(operator_prompts, "UNANSWERED_NOTE")


def test_a_closed_set_takes_its_draft_with_it(tmp_path: pathlib.Path) -> None:
    """A set that closes unanswered (away mode deny) drops the draft an operator left on it."""
    session_dir = tmp_path / "s"
    events = _sink(session_dir)

    def _away_deny(request: operator_prompts.QuestionRequest, /) -> operator_prompts.QuestionAnswer:
        ipc_questions.write_question_draft(session_dir, request.id, ["half typed"])
        return operator_prompts.QuestionAnswer(
            ("",), "away-deny", status="unanswered", note="away mode deny"
        )

    prompts = _prompts(session_dir, events, questioner=_away_deny)
    assert prompts.ask((schema.UserQuestion(question="which?"),)).status == "unanswered"
    assert ipc_questions.read_question_draft(session_dir, "question-1", 1) is None
    assert not (session_dir / "questions" / "question-1.draft").exists()


def test_the_run_reads_no_draft_as_an_answer(tmp_path: pathlib.Path) -> None:
    """A draft is never an answer: a waiting set still waits, a queued one stays pending.

    The questioner here reads the answer bridge as a run's front-end questioner does.
    """
    session_dir = tmp_path / "s"
    events = _sink(session_dir)
    waited: list[ipc_questions.QuestionReply | None] = []

    def _bridge(request: operator_prompts.QuestionRequest, /) -> operator_prompts.QuestionAnswer:
        ipc_questions.write_question_draft(session_dir, request.id, ["drafted"])
        waited.append(
            ipc_questions.read_question_reply(session_dir, request.id, timeout_s=0.3, poll_s=0.05)
        )
        return operator_prompts.QuestionAnswer(
            ("",), "await-frontend", status="unanswered", note="the wait was stopped"
        )

    prompts = _prompts(session_dir, events, questioner=_bridge)
    question = (schema.UserQuestion(question="which?"),)
    assert prompts.ask(question).answers == ("",)
    assert waited == [None]
    queued = prompts.ask(question, wait=False)
    ipc_questions.write_question_draft(session_dir, queued.id, ["drafted"])
    assert prompts.collect_answers() == ()
    assert [p.id for p in prompts.pending()] == [queued.id]
    assert "drafted" not in (session_dir / "logs.jsonl").read_text(encoding="utf-8")


def test_undelivered_answers_come_first_and_are_not_journaled_again(
    tmp_path: pathlib.Path,
) -> None:
    """An answer journaled by an earlier execution and never read is delivered once, unjournaled."""
    session_dir = tmp_path / "s"
    events = _sink(session_dir)
    seeded = operator_prompts.LateAnswer(
        "question-2", (schema.UserQuestion(question="old?"),), ("kept",)
    )
    prompts = _prompts(session_dir, events, undelivered=(seeded,))
    assert prompts.collect_answers() == (seeded,)
    assert prompts.collect_answers() == ()
    assert not (session_dir / "logs.jsonl").exists()


def test_presence_names_the_claim_the_terminal_and_the_away_mode(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The presence the model reads: the front-end claim, else the terminal, else the away mode."""
    import os

    from agent6 import portable
    from agent6.sessions import process

    session_dir = tmp_path / "s"
    prompts = _prompts(session_dir, _sink(session_dir))
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: False)
    assert prompts.presence() == "no front-end or terminal attached; away mode unset"
    ipc_approvals.set_away_mode(session_dir, "wait")
    assert prompts.presence() == "no front-end or terminal attached; away mode wait"
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: True)
    assert prompts.presence() == "a terminal is attached"
    process.register_frontend(session_dir, os.getpid())
    assert prompts.presence() == "a front-end is attached"
    assert operator_prompts.OperatorPrompts().presence() == ""


def test_a_late_answer_is_journaled_before_its_file_goes(tmp_path: pathlib.Path) -> None:
    """A journal that fails leaves the answer file in place, so nothing is lost."""
    session_dir = tmp_path / "s"
    session_dir.mkdir()
    calls: list[str] = []

    def failing(event: journal.Event, /) -> None:
        calls.append(event.TYPE)
        if event.TYPE == "question.answer":
            raise OSError("disk full")

    prompts = operator_prompts.OperatorPrompts(journal=failing, session_dir=session_dir)
    prompts.ask((schema.UserQuestion(question="a?"),), wait=False)
    assert ipc_questions.write_question_answers(session_dir, "question-1", ["x"])
    with pytest.raises(OSError):
        prompts.collect_answers()
    assert ipc_questions.question_answers_written(session_dir, "question-1")
    assert [p.id for p in prompts.pending()] == ["question-1"]


def test_an_approval_shows_hidden_characters_as_escapes(tmp_path: pathlib.Path) -> None:
    """An argv with a right-to-left override or a zero-width space reached every surface raw.

    A bidi-aware terminal or a browser drew the command reordered, or with a character nobody
    sees. The approver's request and the journal row are the text every surface shows.
    """
    session_dir = tmp_path / "run"
    events = _sink(session_dir)
    asked: list[str] = []

    def deny(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        asked.append(request.prompt)
        return operator_prompts.ApprovalAnswer("no", "stdin")

    d = _dispatcher(session_dir, events, _prompts(session_dir, events, approver=deny))
    with pytest.raises(tool_errors.ToolDeniedError):
        d.dispatch(
            "run_command", {"argv": ["cat", "note\u202etxt.sh", "a\u200bb", "x\x1b[8my", "é 🙂"]}
        )

    journaled = _of(session_dir, "approval.prompt")[0]["prompt"]
    assert asked == [journaled]
    assert journaled == (
        "Allow run_command: cat 'note\\u202etxt.sh' 'a\\u200bb' 'x\\x1b[8my' 'é 🙂'"
    )


@pytest.mark.parametrize(
    "prompt",
    [
        "Allow fetch: example.com /a\u202eb?q=\u2066x\u2069",
        'Allow mcp__notes__add: {"text": "a\u200db\ufeffc\u00a0d"}',
        "[child] Allow run_command: printf 'a\u2028b\rc'\n  second line\tkept",
    ],
)
def test_every_approval_line_is_printable_when_asked(tmp_path: pathlib.Path, prompt: str) -> None:
    """A fetch URL, an MCP payload and a child's relayed approval take the same escapes."""
    session_dir = tmp_path / "run"
    events = _sink(session_dir)
    _prompts(session_dir, events, approver=_deny).approve(prompt)

    shown = _of(session_dir, "approval.prompt")[0]["prompt"]
    assert all(ch.isprintable() or ch in "\n\t" for ch in shown), shown
    assert "second line\tkept" in shown or "\n" not in prompt
    assert terminal.escape_unprintable(shown) == shown, "a relayed prompt is not escaped twice"


def test_conversation_text_keeps_its_format_characters() -> None:
    """The escapes are for text under judgment: prose keeps a joined emoji and a bidi mark."""
    family = "\U0001f468\u200d\U0001f469\u200d\U0001f467 \u200f\u05e9\u05dc\u05d5\u05dd"
    assert terminal.scrub_terminal_controls(family) == family
    assert terminal.scrub_terminal_output(family) == family
    assert terminal.escape_unprintable(family) == (
        "\U0001f468\\u200d\U0001f469\\u200d\U0001f467 \\u200f\u05e9\u05dc\u05d5\u05dd"
    )


def test_a_second_prompt_waits_until_the_first_is_answered(tmp_path: pathlib.Path) -> None:
    """A child's relayed approval and the loop's own never sit open together.

    A child's watch asks from its own thread while the loop takes turns; two prompts open at
    once showed a front-end only the later one.
    """
    session_dir = tmp_path / "run"
    events = _sink(session_dir)
    first_open, release = threading.Event(), threading.Event()
    open_now: list[int] = []
    most_open: list[int] = []

    def approver(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        open_now.append(1)
        most_open.append(len(open_now))
        first_open.set()
        assert release.wait(5.0)
        open_now.pop()
        return operator_prompts.ApprovalAnswer("yes", "stdin")

    prompts = _prompts(session_dir, events, approver=approver)
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        relayed = pool.submit(prompts.approve, "[child 1 run-p1-l1] Allow run_command: make")
        assert first_open.wait(5.0)
        own = pool.submit(prompts.approve, "Allow run_command: pytest")
        # Long enough for an unguarded second prompt to open beside the first.
        assert not release.wait(0.3)
        assert len(_of(session_dir, "approval.prompt")) == 1 and most_open == [1]
        release.set()
        assert relayed.result(5.0) and own.result(5.0)
    assert most_open == [1, 1]
    assert [e["type"] for e in _journal(session_dir) if e["type"].startswith("approval.")] == [
        "approval.prompt",
        "approval.answer",
        "approval.prompt",
        "approval.answer",
    ]


_LONG = "9" * (sys.get_int_max_str_digits() + 1)


def _typed(*lines: str) -> Callable[..., str]:
    """Return a prompt stub that answers each call with the next line."""
    queue = iter(lines)

    def prompt(*_args: object, **_kwargs: object) -> str:
        return next(queue)

    return prompt


@pytest.mark.parametrize("route", ["stdin", "tty", "away"])
def test_terminal_questions_escape_only_for_display(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    route: str,
) -> None:
    """Prompts and review printed invisible characters; a number still picks the raw option."""
    question = schema.UserQuestion(question="A\u202eB?", options=("p\u200bg", r"p\u200bg"))
    replies = iter(["1", "2", ""])

    def pick(prompt: str, **_kwargs: object) -> str:
        print(prompt)
        return next(replies)

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", pick)
    monkeypatch.setattr(steer_tty, "tty_prompt", pick)
    if route == "away":
        ipc_approvals.set_away_mode(tmp_path, "deny")
    questioner = (
        operator_prompts._default_questioner
        if route == "stdin"
        else interact.build_questioner(tmp_path)
    )
    if route == "tty":
        monkeypatch.setattr("agent6.portable.has_controlling_tty", lambda: True)
    answer = _prompts(tmp_path, _sink(tmp_path), questioner=questioner).ask((question, question))
    assert _of(tmp_path, "question.prompt")[0]["questions"][0] == {
        "question": "A\u202eB?",
        "options": ["p\u200bg", r"p\u200bg"],
    }
    assert answer.answers == (("", "") if route == "away" else question.options)
    out, err = capsys.readouterr()
    shown = out + err
    assert r"A\u202eB?" in shown and r"p\u200bg" in shown
    assert "\u202e" not in shown and "\u200b" not in shown and r"\\u" not in shown
    if route == "tty":
        assert r"1) A\u202eB? -> p\u200bg" in shown


# What each pick prompt reads a typed line as: an option's number picks it, other text answers.
_TYPED = pytest.mark.parametrize(
    ("typed", "answer"),
    [("2", "b"), (_LONG, _LONG), ("\u00b2", "\u00b2")],
    ids=["a number", "past the int digit limit", "a digit int does not read"],
)


@_TYPED
def test_the_stdin_questioner_reads_only_a_short_number_as_a_pick(
    monkeypatch: pytest.MonkeyPatch, typed: str, answer: str
) -> None:
    """A line `isdigit` passed and `int` refused raised ValueError out of the questioner."""
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", _typed(typed))
    question = schema.UserQuestion(question="q?", options=("a", "b"))
    request = operator_prompts.QuestionRequest(id="question-1", questions=(question,), call_id=1)
    assert operator_prompts._default_questioner(request).answers == (answer,)


@_TYPED
def test_the_terminal_question_reads_only_a_short_number_as_a_pick(
    monkeypatch: pytest.MonkeyPatch, typed: str, answer: str
) -> None:
    """A line `isdigit` passed and `int` refused raised ValueError out of the terminal dialog."""
    monkeypatch.setattr(steer_tty, "tty_prompt", _typed(typed))
    question = schema.UserQuestion(question="q?", options=("a", "b"))
    assert interact.ask_one_stdin(question) == answer


@pytest.mark.parametrize(
    ("lines", "answers"),
    [
        (["x", "y", "2", "z", ""], ("x", "z")),
        (["x", "y", _LONG, ""], ("x", "y")),
        (["x", "y", "\u00b2", ""], ("x", "y")),
    ],
    ids=["a number", "past the int digit limit", "a digit int does not read"],
)
def test_the_review_reads_only_a_short_number_as_an_answer_to_change(
    monkeypatch: pytest.MonkeyPatch, lines: list[str], answers: tuple[str, ...]
) -> None:
    """A pick `isdigit` passed and `int` refused raised ValueError out of the review."""
    monkeypatch.setattr(steer_tty, "tty_prompt", _typed(*lines))
    questions = (schema.UserQuestion(question="first?"), schema.UserQuestion(question="second?"))
    assert interact.default_stdin_questioner(questions) == answers


def test_enter_at_an_answer_reopened_from_the_review_keeps_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Choosing an answer to change at the review, then Enter, emptied it and saved the draft."""
    asked: list[str] = []
    lines = iter(["x", "y", "2", "", ""])

    def prompt(text: str, **_kwargs: object) -> str:
        asked.append(text)
        return next(lines)

    monkeypatch.setattr(steer_tty, "tty_prompt", prompt)
    questions = (schema.UserQuestion(question="first?"), schema.UserQuestion(question="second?"))
    got = interact.default_stdin_questioner(questions, session_dir=tmp_path, question_id="q1")
    assert got == ("x", "y")
    assert "draft: y (Enter keeps it)" in asked[3]
    assert ipc_questions.read_question_draft(tmp_path, "q1", 2) == ("x", "y")
