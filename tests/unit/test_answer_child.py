# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`answer_child`: a run's model answers a question its child asked with `ask_user`."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

from agent6 import directive, kinds
from agent6.config import model as config_model
from agent6.harness import loop_conversation, toolset
from agent6.harness.parallel import admission
from agent6.harness.parallel import dispatch as parallel_dispatch
from agent6.harness.parallel import work as child_work
from agent6.sessions import ipc_questions
from agent6.tools import dispatch, schema, tool_errors
from tests.unit import test_child_questions as asked
from tests.unit import test_children_background as background
from tests.unit import test_harness
from tests.unit import test_steer_child as steering

_DESCRIPTION = (
    "Answer a question a child asked with `ask_user`: one answer per question, in order."
    " The child reads the answer as its parent's. The operator can answer too; the first"
    " answer stands. A `read_background` wait also ends when a child asks a question."
    " Returns {child, question_id, status: answered | answered_elsewhere}."
)


def _config(*, key: bool = True, tool: bool = True) -> config_model.Config:
    return config_model.Config.model_validate(
        {
            "providers": {"p": {"backend": "openai", "base_url": "http://localhost:1/v1"}},
            "models": {"default": {"model": "p/base"}},
            "harness": {"parallel": {"tool": tool, "parent_answers": key}},
        }
    )


def _tools(
    tmp_path: pathlib.Path,
    cfg: config_model.Config,
    *,
    mode: kinds.SessionMode = "run",
    work: Any = None,
) -> dispatch.ToolDispatcher:
    return steering._tools(tmp_path, cfg, mode=mode, work=work)


def _refusal(tools: dispatch.ToolDispatcher, call: dict[str, Any]) -> str:
    with pytest.raises(tool_errors.ToolError) as refused:
        tools.dispatch("answer_child", call)
    return str(refused.value)


_CALL = {"id": "run-p1-l1", "question_id": "question-1", "answers": ["8080"]}


def test_the_tool_is_offered_only_to_a_run_that_answers_its_children(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each refusal is the first that applies: a withheld child tool, then the key."""
    monkeypatch.delenv("AGENT6_CHILD", raising=False)
    off = _tools(tmp_path, _config(key=False), work=steering._Work())
    assert "answer_child" not in steering._names(off)
    assert _refusal(off, _CALL) == "not available (harness.parallel.parent_answers is off)"
    untooled = _tools(tmp_path, _config(tool=False), work=steering._Work())
    assert "answer_child" not in steering._names(untooled)
    assert _refusal(untooled, _CALL) == "not available (harness.parallel.tool is off)"
    headless = _tools(tmp_path, _config(), work=None)
    assert "answer_child" not in steering._names(headless)
    assert _refusal(headless, _CALL) == "not available (no child dispatcher in this front-end)"
    for mode in ("plan", "ask", "machine", "reviewer"):
        other = _tools(tmp_path, _config(), mode=mode, work=steering._Work())
        assert "answer_child" not in steering._names(other, mode)
        assert _refusal(other, _CALL).startswith("not available")
    monkeypatch.setenv("AGENT6_CHILD", "1")
    inside = _tools(tmp_path, _config(), work=steering._Work())
    assert "answer_child" not in steering._names(inside)
    assert _refusal(inside, _CALL) == (
        "not available inside a child (parallel dispatch is depth 1)"
    )
    assert "answer_child" not in schema.mode_tools("reviewer").names


def test_the_tools_text_and_schema_are_the_decided_ones(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AGENT6_CHILD", raising=False)
    on = _tools(tmp_path, _config(), work=steering._Work())
    names = steering._names(on)
    assert names.index("answer_child") == names.index("steer_child") + 1
    (tool,) = [t for t in toolset.tool_definitions(on) if t.name == "answer_child"]
    assert tool.description == _DESCRIPTION
    assert tool.input_schema == {
        "additionalProperties": False,
        "properties": {
            "id": {"minLength": 1, "type": "string"},
            "question_id": {"minLength": 1, "type": "string"},
            "answers": {
                "items": {"maxLength": 20000, "minLength": 1, "type": "string"},
                "maxItems": 8,
                "minItems": 1,
                "type": "array",
            },
        },
        "required": ["id", "question_id", "answers"],
        "type": "object",
    }


@pytest.mark.parametrize(
    ("key", "sentence"),
    [
        (True, "without `parallel`, `steer_child`, `merge_child` and `answer_child`, that may"),
        (False, "without `parallel`, `steer_child` and `merge_child`, that may"),
    ],
)
def test_the_parallel_description_lists_the_tools_a_child_lacks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, key: bool, sentence: str
) -> None:
    """The sentence names `answer_child` only where the tool is offered."""
    monkeypatch.delenv("AGENT6_CHILD", raising=False)
    tools = _tools(tmp_path, _config(key=key), work=steering._Work())
    (parallel,) = [t for t in toolset.tool_definitions(tools) if t.name == "parallel"]
    assert f"a worker with this run's guards and limits and {sentence} edit its clone;" in (
        parallel.description
    )
    assert ("answer_child" in parallel.description) is key


def test_the_key_off_leaves_the_tool_list_as_it_was(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No name and no description changes for a run that does not set the key."""
    monkeypatch.delenv("AGENT6_CHILD", raising=False)

    def listed(cfg: config_model.Config) -> list[tuple[str, str]]:
        tools = _tools(tmp_path, cfg, work=steering._Work())
        return [(t.name, t.description) for t in toolset.tool_definitions(tools)]

    plain = config_model.Config.model_validate(
        {
            "providers": {"p": {"backend": "openai", "base_url": "http://localhost:1/v1"}},
            "models": {"default": {"model": "p/base"}},
        }
    )
    assert listed(plain) == listed(_config(key=False))
    with_key = listed(_config())
    assert [name for name, _ in with_key if name != "answer_child"] == [n for n, _ in listed(plain)]
    assert {name for name, text in with_key if (name, text) not in listed(plain)} == {
        "answer_child",
        "parallel",
    }


@pytest.mark.parametrize(
    ("call", "words"),
    [
        ({**_CALL, "answers": ["8080", "  \n"]}, "answer is blank"),
        ({**_CALL, "answers": []}, "answers"),
        ({**_CALL, "answers": ["a"] * 9}, "answers"),
        ({**_CALL, "answers": ["a" * 20_001]}, "answers"),
        ({**_CALL, "id": ""}, "id"),
        ({**_CALL, "question_id": ""}, "question_id"),
        ({"id": "run-p1-l1", "answers": ["a"]}, "question_id"),
        ({**_CALL, "question": "question-1"}, "question:"),
    ],
)
def test_arguments_that_break_the_schema_are_refused_in_its_words(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, call: dict[str, Any], words: str
) -> None:
    monkeypatch.delenv("AGENT6_CHILD", raising=False)
    refusal = _refusal(_tools(tmp_path, _config(), work=steering._Work()), call)
    assert refusal.startswith("invalid arguments: ") and words in refusal


def _answering(
    tmp_path: pathlib.Path,
) -> tuple[parallel_dispatch.ParallelDispatcher, asked._Children, str, pathlib.Path]:
    """A run whose one child waits on `question-1`, a set of two questions."""
    dispatcher, children = asked._dispatcher(tmp_path)
    (sid,) = asked._start(dispatcher, "count the apples")
    directory = asked._journal(dispatcher, sid, asked._question())
    return dispatcher, children, sid, directory


def _file(directory: pathlib.Path, question_id: str = "question-1") -> str | None:
    path = directory / "questions" / f"{question_id}.answer"
    return path.read_text(encoding="utf-8") if path.exists() else None


def _refused(
    dispatcher: parallel_dispatch.ParallelDispatcher, child: str, question_id: str, *answers: str
) -> str:
    with pytest.raises(tool_errors.ToolError) as refused:
        child_work.answer(dispatcher, child, question_id, answers or ("8080", "here"))
    return str(refused.value)


def test_the_models_answer_is_written_once_in_the_parents_form(tmp_path: pathlib.Path) -> None:
    """The file names the parent; a second call and the operator both find the set closed."""
    dispatcher, _children, sid, directory = _answering(tmp_path)
    assert child_work.answer(dispatcher, sid, "question-1", ("8080", "here")) is True
    assert _file(directory) == '{"answers": ["8080", "here"], "answered_by": "parent"}'
    assert sorted(p.name for p in (directory / "questions").iterdir()) == ["question-1.answer"]
    assert _refused(dispatcher, sid, "question-1") == f"child {sid} has no pending question."
    assert not ipc_questions.write_question_answers(directory, "question-1", ["80", "there"])
    assert _file(directory) == '{"answers": ["8080", "here"], "answered_by": "parent"}'
    dispatcher.close(3)


def test_the_operators_answer_on_disk_first_stands(tmp_path: pathlib.Path) -> None:
    dispatcher, _children, sid, directory = _answering(tmp_path)
    assert ipc_questions.write_question_answers(directory, "question-1", ["80", "there"])
    assert child_work.answer(dispatcher, sid, "question-1", ("8080", "here")) is False
    assert _file(directory) == '["80", "there"]'
    dispatcher.close(3)


def test_the_operator_who_wins_the_link_stands(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both answer at once: the hard link decides, and the model reads that it lost."""
    dispatcher, _children, sid, directory = _answering(tmp_path)
    write = ipc_questions.write_parent_answers

    def raced(session_dir: pathlib.Path, question_id: str, answers: Any) -> bool:
        assert ipc_questions.write_question_answers(session_dir, question_id, ["80", "there"])
        return write(session_dir, question_id, answers)

    monkeypatch.setattr(ipc_questions, "write_parent_answers", raced)
    assert child_work.answer(dispatcher, sid, "question-1", ("8080", "here")) is False
    assert _file(directory) == '["80", "there"]'
    dispatcher.close(3)


def test_an_id_from_another_run_names_no_child(tmp_path: pathlib.Path) -> None:
    dispatcher, _children, _sid, directory = _answering(tmp_path)
    other = directory.with_name("other-p1-l1")
    other.mkdir()
    (other / "logs.jsonl").write_text((directory / "logs.jsonl").read_text())
    assert _refused(dispatcher, "other-p1-l1", "question-1") == (
        "no child other-p1-l1 in this run; read_background with no id lists this run's children."
    )
    assert _file(other) is None
    dispatcher.close(3)


def test_a_child_that_has_ended_is_written_nothing(tmp_path: pathlib.Path) -> None:
    dispatcher, children, sid, directory = _answering(tmp_path)
    children.end(sid)
    assert _refused(dispatcher, sid, "question-1") == (
        f"child {sid} has ended; nothing was written."
    )
    assert _file(directory) is None
    dispatcher.close(3)


@pytest.mark.parametrize(
    "question_id",
    ["approval-ab12cd34-1", "question-9", "../../root/questions/question-1", "question-1/../x"],
)
def test_only_a_pending_question_of_the_child_is_answered(
    tmp_path: pathlib.Path, question_id: str
) -> None:
    """An approval's id, an unknown id and a path all read as no pending question."""
    dispatcher, _children, sid, directory = _answering(tmp_path)
    approval = {
        "type": "approval.prompt",
        "id": "approval-ab12cd34-1",
        "prompt": "Allow run_command: rm -rf build",
        "answers": ["yes", "no"],
        "scope": None,
    }
    asked._journal(dispatcher, sid, asked._question(2, wait=False), approval)
    before = sorted(p.name for p in directory.parent.rglob("*") if p.is_file())
    assert _refused(dispatcher, sid, question_id) == (
        f"child {sid} has no pending question '{question_id}'; pending: question-1, question-2."
    )
    assert sorted(p.name for p in directory.parent.rglob("*") if p.is_file()) == before
    assert not (directory / "approvals").exists()
    dispatcher.close(3)


@pytest.mark.parametrize("why", ["none asked", "answered", "agent6 asked", "queued child"])
def test_a_child_with_nothing_pending_says_so(tmp_path: pathlib.Path, why: str) -> None:
    dispatcher, _children = asked._dispatcher(tmp_path)
    if why == "queued child":
        dispatcher.concurrency = 1
        _busy, sid = asked._start(dispatcher, "apples", "pears")
    else:
        (sid,) = asked._start(dispatcher, "count the apples")
    if why == "none asked":
        asked._journal(dispatcher, sid)
    elif why == "answered":
        answer = {"type": "question.answer", "id": "question-1", "answers": ["80", "x"]}
        asked._journal(
            dispatcher, sid, asked._question(), {**answer, "source": "frontend", "unseen": False}
        )
    elif why == "agent6 asked":
        assert dispatcher.session_dir is not None
        directory = dispatcher.session_dir.with_name(sid)
        directory.mkdir()
        rows = [asked._question(), {"type": "session.start", "mode": "run", "user_task": "t"}]
        (directory / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert _refused(dispatcher, sid, "question-1") == f"child {sid} has no pending question."
    dispatcher.close(3)


@pytest.mark.parametrize(
    ("answers", "text"),
    [
        (("8080",), "question-1 has 2 questions; 1 answer given."),
        (("8080", "here", "now"), "question-1 has 2 questions; 3 answers given."),
    ],
)
def test_the_answers_are_counted_against_the_questions(
    tmp_path: pathlib.Path, answers: tuple[str, ...], text: str
) -> None:
    dispatcher, _children, sid, directory = _answering(tmp_path)
    assert _refused(dispatcher, sid, "question-1", *answers) == text
    one = [{"question": "Keep the cache?"}]
    asked._journal(dispatcher, sid, asked._question(2, wait=False, questions=one))
    assert _refused(dispatcher, sid, "question-2", "yes", "no") == (
        "question-2 has 1 question; 2 answers given."
    )
    assert _file(directory) is None and _file(directory, "question-2") is None
    dispatcher.close(3)


def test_a_stopping_child_and_a_queued_question_are_answered(tmp_path: pathlib.Path) -> None:
    """Any child that has not ended is written to; a queued question's answer waits on disk."""
    dispatcher, _children = asked._dispatcher(tmp_path)
    dispatcher.child_spawner = steering._Running()
    (sid,) = asked._start(dispatcher, "count the apples")
    one = [{"question": "Keep the cache?"}]
    directory = asked._journal(dispatcher, sid, asked._question(4, wait=False, questions=one))
    admission.stop(dispatcher, sid, "cancelled by parent")
    assert asked._line(dispatcher, sid).state == "stopping"
    assert child_work.answer(dispatcher, sid, "question-4", ("yes",)) is True
    assert _file(directory, "question-4") == '{"answers": ["yes"], "answered_by": "parent"}'


def test_the_tool_returns_the_outcome_and_journals_only_its_own_call(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The handler writes no row of its own: `tool.call` and `tool.result` record the call."""
    monkeypatch.delenv("AGENT6_CHILD", raising=False)
    repo = tmp_path / "repo"
    background._init_repo(repo)
    children = asked._Children(repo, "run")
    wf = asked._harness(tmp_path, None, children, turns=3)
    (child,) = wf.parallel.dispatch(
        loop_conversation.Conversation(),
        1,
        test_harness._state(),
        [directive.Segment(spec="", task="count")],
        source="model",
    ).children
    asked._ask(tmp_path, child, asked._question(), asked._question(2, wait=False))
    call = {"id": child, "question_id": "question-1", "answers": ["8080", "here"]}
    try:
        first = wf.dispatcher.dispatch("answer_child", call)
        assert ipc_questions.write_question_answers(tmp_path / child, "question-2", ["a", "b"])
        second = wf.dispatcher.dispatch(
            "answer_child", {**call, "question_id": "question-2", "answers": ["c", "d"]}
        )
    finally:
        wf.parallel.close(3)
        wf.dispatcher.close()
    assert first.to_wire() == {"child": child, "question_id": "question-1", "status": "answered"}
    assert first.summary() == f"child {child} question-1: answered"
    assert second.to_wire() == {
        "child": child,
        "question_id": "question-2",
        "status": "answered_elsewhere",
    }
    assert second.summary() == (f"child {child} question-2: already answered from another surface")
    rows = [
        json.loads(row)
        for row in (tmp_path / "run" / "logs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    answering = [row for row in rows if row.get("name") == "answer_child"]
    assert [row["type"] for row in answering] == ["tool.call", "tool.result"] * 2
    assert [row["summary"] for row in answering if row["type"] == "tool.result"] == [
        first.summary(),
        second.summary(),
    ]
    kinds_after = [row["type"] for row in rows[rows.index(answering[0]) :]]
    assert set(kinds_after) <= {"tool.call", "tool.result"}
