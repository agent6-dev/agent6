# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""An answer says who gave it: the file, the journal, its reader, the result, the notice."""

from __future__ import annotations

import dataclasses
import json
import pathlib
from collections.abc import Callable
from typing import Any
from unittest import mock

import pytest

from agent6.app import resume_questions
from agent6.config import model as config_model
from agent6.harness import loop_conversation as history
from agent6.harness import loop_steer, result_fit, tool_effects
from agent6.harness.compaction import rules
from agent6.providers import claude_code_session
from agent6.sessions import event_log, ipc_questions, journal_operator, layout
from agent6.tools import dispatch, operator_prompts, results, schema, sessions
from agent6.ui.cli import interact
from agent6.viewmodel import events, tail
from agent6.viewmodel.session import state, view
from tests.unit import test_harness
from tests.unit import test_restart_retention as restart

_PARENT_FILE = '{"answers": ["pg"], "answered_by": "parent"}'


def _rows(session_dir: pathlib.Path, event_type: str) -> list[dict[str, Any]]:
    """Return the journal's rows of one type, without the envelope."""
    lines = (session_dir / "logs.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    return [
        {k: v for k, v in row.items() if k not in ("ts", "type", "event_id")}
        for row in rows
        if row["type"] == event_type
    ]


def _gate(
    session_dir: pathlib.Path, **kw: Any
) -> tuple[operator_prompts.OperatorPrompts, event_log.EventSink]:
    session_dir.mkdir(parents=True, exist_ok=True)
    sink = event_log.EventSink(session_dir / "logs.jsonl")
    return operator_prompts.OperatorPrompts(journal=sink.emit, session_dir=session_dir, **kw), sink


def _bridge(
    session_dir: pathlib.Path, *writes: Callable[[pathlib.Path, str], bool]
) -> operator_prompts.Questioner:
    """Answer from the file on disk, as the questioner of a run with a front-end does.

    The gate clears a prompt's slot before it asks, so each write lands while its prompt waits.
    """
    landing = list(writes)

    def ask(request: operator_prompts.QuestionRequest, /) -> operator_prompts.QuestionAnswer:
        assert landing.pop(0)(session_dir, request.id)
        reply = ipc_questions.read_question_reply(session_dir, request.id, timeout_s=0.0)
        assert reply is not None
        return interact._bridged(request, reply)

    return ask


def test_the_parents_answer_file_names_the_parent_and_the_operators_stays_a_list(
    tmp_path: pathlib.Path,
) -> None:
    """The run reads who answered from the file's form; the first file written stands."""
    target = tmp_path / "questions" / "question-1.answer"
    ipc_questions.write_question_draft(tmp_path, "question-1", ["half typed"])
    assert ipc_questions.write_parent_answers(tmp_path, "question-1", ["pg"])
    assert target.read_text(encoding="utf-8") == _PARENT_FILE
    assert (tmp_path / "questions" / "question-1.draft").exists()
    assert ipc_questions.peek_question_reply(tmp_path, "question-1") == (
        ipc_questions.QuestionReply(("pg",), answered_by="parent")
    )
    assert ipc_questions.peek_question_answers(tmp_path, "question-1") == ("pg",)
    assert not ipc_questions.write_question_answers(tmp_path, "question-1", ["sqlite"])
    assert target.read_text(encoding="utf-8") == _PARENT_FILE

    assert ipc_questions.write_question_answers(tmp_path, "question-2", ["sqlite"])
    assert not ipc_questions.write_parent_answers(tmp_path, "question-2", ["pg"])
    assert target.with_name("question-2.answer").read_text(encoding="utf-8") == '["sqlite"]'
    assert ipc_questions.peek_question_reply(tmp_path, "question-2") == (
        ipc_questions.QuestionReply(("sqlite",))
    )
    assert ipc_questions.peek_question_reply(tmp_path, "question-3") is None


@pytest.mark.parametrize(
    "data",
    [
        {"answers": ["pg"], "answered_by": "operator"},
        {"answers": "pg", "answered_by": "parent"},
        {"answers": ["pg"]},
        {"answers": ["pg"], "answered_by": "parent", "note": "x"},
        {"answered_by": "parent"},
    ],
)
def test_an_answer_file_of_another_form_reads_as_a_malformed_file(data: dict[str, Any]) -> None:
    """Only the exact parent form names a parent; any other object is one answer, its text."""
    assert ipc_questions.question_reply(_PARENT_FILE).answered_by == "parent"
    assert ipc_questions.question_reply(json.dumps(data)) == (
        ipc_questions.QuestionReply((str(data),))
    )


def test_a_waiting_answer_from_the_parent_is_journaled_and_returned_as_the_parents(
    tmp_path: pathlib.Path,
) -> None:
    """The row and the `ask_user` result say `parent`; the operator's stay as they were."""
    session_dir = tmp_path / "s"
    questioner = _bridge(
        session_dir,
        lambda directory, qid: ipc_questions.write_parent_answers(directory, qid, ["pg"]),
        lambda directory, qid: ipc_questions.write_question_answers(directory, qid, ["pg"]),
    )
    prompts, sink = _gate(session_dir, questioner=questioner)
    tools = dispatch.ToolDispatcher(
        root=tmp_path,
        config=config_model.Config(),
        prompts=prompts,
        events=sink,
        session_dir=session_dir,
        mode="run",
    )
    raw = {"questions": [{"question": "Which DB?", "options": ["pg", "sqlite"]}]}
    try:
        by_parent = tools.dispatch("ask_user", raw)
        by_operator = tools.dispatch("ask_user", raw)
    finally:
        tools.close()
    assert by_parent.to_wire() == {
        "id": "question-1",
        "status": "answered",
        "answers": ["pg"],
        "answered_by": "parent",
    }
    assert by_parent.summary() == "1/1 answered by parent"
    assert by_operator.to_wire() == {"id": "question-2", "status": "answered", "answers": ["pg"]}
    assert by_operator.summary() == "1/1 answered"
    assert _rows(session_dir, "question.answer") == [
        {
            "id": "question-1",
            "answers": ["pg"],
            "source": "parent",
            "unseen": False,
            "answered_by": "parent",
        },
        {"id": "question-2", "answers": ["pg"], "source": "frontend", "unseen": False},
    ]
    summaries = [row["summary"] for row in _rows(session_dir, "tool.result")]
    assert summaries == ["1/1 answered by parent", "1/1 answered"]


def test_a_parent_that_hands_down_no_answer_names_no_answerer(tmp_path: pathlib.Path) -> None:
    """`source: parent` has two cases; only the answered one carries `answered_by`."""
    session_dir = tmp_path / "s"
    questioner = _bridge(
        session_dir,
        lambda directory, qid: ipc_questions.write_question_unanswered(directory, qid, "nobody"),
    )
    prompts, _sink = _gate(session_dir, questioner=questioner)
    answer = prompts.ask((schema.UserQuestion(question="Which DB?"),))
    assert (answer.status, answer.source, answer.answered_by) == ("unanswered", "parent", "")
    assert _rows(session_dir, "question.answer") == [
        {"id": "question-1", "answers": [""], "source": "parent", "unseen": True}
    ]


def test_a_queued_answer_from_the_parent_is_late_and_the_parents(tmp_path: pathlib.Path) -> None:
    """A late answer keeps `source: late` and adds who answered."""
    session_dir = tmp_path / "s"
    prompts, _sink = _gate(session_dir)
    question = (schema.UserQuestion(question="Which DB?"),)
    prompts.ask(question, wait=False)
    assert ipc_questions.write_parent_answers(session_dir, "question-1", ["pg"])
    assert prompts.collect_answers() == (
        operator_prompts.LateAnswer("question-1", question, ("pg",), answered_by="parent"),
    )
    assert _rows(session_dir, "question.answer") == [
        {
            "id": "question-1",
            "answers": ["pg"],
            "source": "late",
            "unseen": False,
            "answered_by": "parent",
        }
    ]
    assert not ipc_questions.question_answers_written(session_dir, "question-1")


def test_a_reader_of_the_session_gets_each_answer_under_who_gave_it(tmp_path: pathlib.Path) -> None:
    """The rows are the gate's own; a session's reviewer and a child's parent read this text."""
    session = layout.SessionLayout(tmp_path, "s")
    session_dir = session.session_dir
    questioner = _bridge(
        session_dir,
        lambda directory, qid: ipc_questions.write_question_answers(directory, qid, ["pg", ""]),
        lambda directory, qid: ipc_questions.write_parent_answers(directory, qid, ["8080"]),
        lambda directory, qid: ipc_questions.write_question_unanswered(directory, qid, "nobody"),
    )
    prompts, _sink = _gate(session_dir, questioner=questioner)
    for texts in (("Which DB?", "Which user?"), ("Which port?",), ("Which host?",)):
        prompts.ask(tuple(schema.UserQuestion(question=text) for text in texts))
    prompts.ask((schema.UserQuestion(question="Which cache?"),), wait=False)
    assert ipc_questions.write_question_answers(session_dir, "question-4", ["redis"])
    assert prompts.collect_answers()
    assert sessions.conversation(session, max_chars=10_000) == (
        'user: answer to "Which DB?": pg\nanswer to "Which user?": (no answer)\n\n'
        'parent: answer to "Which port?": 8080\n\n'
        'user: answer to "Which cache?": redis'
    )


def _notices(conversation: history.Conversation) -> list[history.Notice]:
    return [
        item
        for message in conversation.messages
        if isinstance(message, history.UserMessage)
        for item in message.items
        if isinstance(item, history.Notice) and "ANSWERS" in item.text
    ]


def test_one_turn_with_answers_from_both_puts_each_under_its_own_heading(
    tmp_path: pathlib.Path,
) -> None:
    """The operator's answer is kept as the operator's words; the parent's is not."""
    session_dir = tmp_path / "s"
    prompts, sink = _gate(session_dir)
    wf = test_harness._wf(prompts=prompts, events=sink, state_dir=tmp_path / "state")
    state = test_harness._state()
    conversation = history.Conversation.from_wire([])
    prompts.ask((schema.UserQuestion(question="Which DB?"),), wait=False)
    prompts.ask((schema.UserQuestion(question="Which port?"),), wait=False)
    prompts.ask((schema.UserQuestion(question="Which cache?"),), wait=False)
    assert ipc_questions.write_parent_answers(session_dir, "question-1", ["pg"])
    assert ipc_questions.write_question_answers(session_dir, "question-2", ["8080"])
    assert ipc_questions.write_parent_answers(session_dir, "question-3", ["redis"])

    assert loop_steer.operator_boundary(wf, conversation, 1, state) is None

    assert _notices(conversation) == [
        history.Notice(
            "OPERATOR ANSWERS (to questions asked earlier):\n"
            "question-2\n  Q: Which port?\n  A: 8080",
            "operator",
            ("8080",),
        ),
        history.Notice(
            "PARENT ANSWERS (to questions asked earlier):\n"
            "question-1\n  Q: Which DB?\n  A: pg\n"
            "question-3\n  Q: Which cache?\n  A: redis",
            "parent",
        ),
    ]
    assert state.delivered_questions == ["question-1", "question-2", "question-3"]
    assert _rows(session_dir, "question.delivered") == [
        {"ids": ["question-1", "question-2", "question-3"]}
    ]


def test_a_parents_answer_alone_sends_no_operator_heading(tmp_path: pathlib.Path) -> None:
    """A turn that collects only the parent's answers holds one notice, the parent's."""
    session_dir = tmp_path / "s"
    prompts, sink = _gate(session_dir)
    wf = test_harness._wf(prompts=prompts, events=sink, state_dir=tmp_path / "state")
    state = test_harness._state()
    conversation = history.Conversation.from_wire([])
    prompts.ask((schema.UserQuestion(question="Which DB?"),), wait=False)
    assert ipc_questions.write_parent_answers(session_dir, "question-1", ["pg"])
    assert loop_steer.operator_state(wf, conversation, state)
    assert [notice.text for notice in _notices(conversation)] == [
        "PARENT ANSWERS (to questions asked earlier):\nquestion-1\n  Q: Which DB?\n  A: pg"
    ]


def test_a_parents_answers_reach_claude_code_as_the_parents_word(tmp_path: pathlib.Path) -> None:
    """Claude Code told a child that its parent's answers were not from its user."""
    session_dir = tmp_path / "s"
    prompts, sink = _gate(session_dir)
    wf = test_harness._wf(prompts=prompts, events=sink, state_dir=tmp_path / "state")
    told = test_harness._state(operator_presence_notified=prompts.presence())
    conversation = history.Conversation.from_wire([])
    prompts.ask((schema.UserQuestion(question="Which DB?"),), wait=False)
    assert ipc_questions.write_parent_answers(session_dir, "question-1", ["pg"])
    assert loop_steer.operator_state(wf, conversation, told)
    text = "PARENT ANSWERS (to questions asked earlier):\nquestion-1\n  Q: Which DB?\n  A: pg"
    assert conversation.messages == (history.UserMessage((history.Notice(text, "parent"),)),)

    ended = mock.MagicMock(consumed=(), pending=())
    sent = claude_code_session.continuation(ended, conversation.to_wire(origins=True))
    assert sent is not None and "isSynthetic" not in sent.said.user_line()
    # A resume keeps who gave them, and every other provider reads the same plain text as before.
    again = history.Conversation.from_wire(conversation.to_wire(snapshot=True))
    assert again.messages == conversation.messages
    plain = {"role": "user", "content": [{"type": "text", "text": text}]}
    assert json.dumps(conversation.to_wire()) == json.dumps([plain])


def _journal(session_dir: pathlib.Path, *rows: dict[str, Any]) -> pathlib.Path:
    session_dir.mkdir(parents=True, exist_ok=True)
    log = session_dir / "logs.jsonl"
    start = {"type": "session.start", "session_id": "s", "user_task": "t", "mode": "run"}
    log.write_text("".join(json.dumps(row) + "\n" for row in (start, *rows)), encoding="utf-8")
    return log


def test_a_resume_rebuilds_a_late_answer_with_who_gave_it(tmp_path: pathlib.Path) -> None:
    """An answer journaled and never read is delivered under its own heading."""
    asked: list[dict[str, Any]] = [{"question": "Which DB?", "options": []}]
    log = _journal(
        tmp_path / "s",
        {"type": "question.prompt", "id": "question-1", "questions": asked, "wait": False},
        {"type": "question.prompt", "id": "question-2", "questions": asked, "wait": False},
        {
            "type": "question.answer",
            "id": "question-1",
            "answers": ["pg"],
            "source": "late",
            "unseen": False,
            "answered_by": "parent",
        },
        # A journal written before the field: the operator's answer.
        {
            "type": "question.answer",
            "id": "question-2",
            "answers": ["sqlite"],
            "source": "late",
            "unseen": False,
        },
    )
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    parsed = [events.parse_event(row) for row in rows[-2:]]
    assert all(isinstance(row, journal_operator.QuestionAnswer) for row in parsed)
    assert [getattr(row, "answered_by", "") for row in parsed] == ["parent", None]
    question = (schema.UserQuestion(question="Which DB?"),)
    carried = resume_questions.carried_questions(log)
    assert carried.late_answers == (
        operator_prompts.LateAnswer("question-1", question, ("pg",), answered_by="parent"),
        operator_prompts.LateAnswer("question-2", question, ("sqlite",)),
    )
    prompts = operator_prompts.OperatorPrompts(
        session_dir=tmp_path / "s", undelivered=carried.late_answers
    )
    wf = test_harness._wf(prompts=prompts, state_dir=tmp_path / "state")
    state = test_harness._state()
    conversation = history.Conversation.from_wire([])
    loop_steer.resume_opening(wf, conversation, state)
    assert [notice.text for notice in _notices(conversation)] == [
        "OPERATOR ANSWERS (to questions asked earlier):\nquestion-2\n  Q: Which DB?\n  A: sqlite",
        "PARENT ANSWERS (to questions asked earlier):\nquestion-1\n  Q: Which DB?\n  A: pg",
    ]


def _answered(words: str, answered_by: str, limit: int = 60_000) -> history.Conversation:
    """Return a conversation whose one `ask_user` call was answered."""
    conv = history.Conversation()
    conv.notice("Opening task.", origin="operator")
    reply = restart._questions(("q1", "Which DB?"))
    (call,) = conv.assistant(reply.raw["content"]).tool_uses
    answer = results.AnswersResult("question-1", (words,), answered_by=answered_by)
    cap = dataclasses.replace(result_fit.TOOL_RESULT_CAP, limit=limit)
    item = tool_effects.bounded_result(call, json.dumps(answer.to_wire()), None, None, answer, cap)
    conv.results([item])
    restart._reply(conv, "done")
    return conv


@pytest.mark.parametrize(
    ("answered_by", "label", "quoted"),
    [("parent", "[parent answer] use pg", False), ("", "[operator answer] use pg", True)],
)
def test_a_summary_labels_the_answer_and_a_restart_quotes_only_the_operators(
    answered_by: str, label: str, quoted: bool
) -> None:
    """A parent's answer is kept as its steer is: labelled as its own, reserved as nobody's."""
    conv = _answered("use pg", answered_by)
    prompt = restart._restart(
        conv, keep_operator_messages=-1, keep_recent_turns=0, keep_recent_chars=80_000
    )
    assert [line for line in prompt.splitlines() if "answer] " in line] == [label]
    assert ("Operator message:\nuse pg" in restart._notice(conv)) is quoted


def test_a_parents_answer_cut_by_the_payload_cap_keeps_no_operator_words() -> None:
    """The words a cap omits are carried for a restart only when the operator gave them."""
    long = "A" * 600 + " tail"

    def unshown(answered_by: str) -> list[str | None]:
        conv = _answered(long, answered_by, limit=400)
        return [
            item.unshown_answer
            for message in conv.messages
            if isinstance(message, history.UserMessage)
            for item in message.items
            if isinstance(item, history.ToolResultItem)
        ]

    assert unshown("parent") == [None]
    assert unshown("") == [long]


def test_elision_leaves_a_parents_answer_whole() -> None:
    """A parent's steer is a notice no pass elides; its answer to `ask_user` stays whole too."""
    conv = _answered("use pg " * 100, "parent")
    answer = conv.messages[-2]
    for index in range(4):
        tool = {"type": "tool_use", "id": f"r{index}", "name": "read_file", "input": {"path": "."}}
        (call,) = conv.assistant([tool]).tool_uses
        conv.results([history.ToolResultItem(call.id, f"{index}" * 2000, call)])
    restart._reply(conv, "done")
    stats = rules.compact_old_tool_results(conv, max_total_bytes=1000, keep_recent=0)
    assert stats.elided_calls
    assert conv.messages[2] == answer


def _question_row(session_dir: pathlib.Path) -> dict[str, Any]:
    """Return the first question as `attach --json` and the web read it."""
    folded = state.fold_session(tail.tail_events(session_dir / "logs.jsonl", follow=False))
    return view.session_state_as_dict(folded, session_dir)["questions"][0]


@pytest.mark.parametrize("unseen", [False, True], ids=["skipped", "nobody"])
def test_the_state_says_whether_anybody_answered_before_and_after_the_run_reads_it(
    tmp_path: pathlib.Path, *, unseen: bool
) -> None:
    """A skip and an answer from nobody both read as empty answers."""
    session_dir = tmp_path / "s"
    seen: list[dict[str, Any]] = []

    def answer(directory: pathlib.Path, question_id: str) -> bool:
        seen.append(_question_row(directory))
        if unseen:
            closed = ipc_questions.write_question_unanswered(directory, question_id, "nobody")
        else:
            closed = ipc_questions.write_question_answers(directory, question_id, [""])
        seen.append(_question_row(directory))
        return closed

    prompts, _sink = _gate(session_dir, questioner=_bridge(session_dir, answer))
    prompts.ask((schema.UserQuestion(question="Which DB?"),))
    seen.append(_question_row(session_dir))
    assert [(row["answered"], row["unseen"], row["answered_by"]) for row in seen] == [
        (False, False, None),
        (True, unseen, None),
        (True, unseen, None),
    ]


@pytest.mark.parametrize("by", ["parent", None], ids=["parent", "operator"])
@pytest.mark.parametrize("wait", [True, False], ids=["waiting", "queued"])
def test_the_state_names_the_parent_that_answered_before_and_after_the_run_reads_it(
    tmp_path: pathlib.Path, *, by: str | None, wait: bool
) -> None:
    """`attach --json` gave a parent's saved answer `source: frontend`, and never who answered."""
    session_dir = tmp_path / "s"
    write = ipc_questions.write_parent_answers if by else ipc_questions.write_question_answers
    seen: list[dict[str, Any]] = []

    def answer(directory: pathlib.Path, question_id: str) -> bool:
        seen.append(_question_row(directory))
        written = write(directory, question_id, ["!"])
        seen.append(_question_row(directory))
        return written

    prompts, _sink = _gate(session_dir, questioner=_bridge(session_dir, answer))
    prompts.ask((schema.UserQuestion(question="Which mark?"),), wait=wait)
    if not wait:
        assert answer(session_dir, "question-1")
        assert prompts.collect_answers()
    seen.append(_question_row(session_dir))
    keys = ("answered", "answers", "source", "answered_by")
    saved = "parent" if by else "frontend"
    assert [tuple(row[key] for key in keys) for row in seen] == [
        (False, (), "", None),
        (True, ("!",), saved, by),
        (True, ("!",), saved if wait else "late", by),
    ]
