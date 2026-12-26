# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The open question sets of a repository: what is listed, in what order, and at what cost."""

from __future__ import annotations

import json
import os
import pathlib
from typing import Any

import pytest

from agent6 import paths
from agent6.app import stamps
from agent6.sessions import ipc_approvals, ipc_questions, process
from agent6.sessions import manifest as sessions_manifest
from agent6.viewmodel import questions
from agent6.viewmodel.session import state as session_state
from tests import launch_env


def _ask(qid: str, ts: float, *, wait: bool = True, question: str = "Which one?") -> dict[str, Any]:
    """Return a `question.prompt` row with one question."""
    return {
        "type": "question.prompt",
        "id": qid,
        "ts": ts,
        "questions": [{"question": question, "options": ["a", "b"]}],
        "wait": wait,
    }


def _session(
    cwd: pathlib.Path,
    session_id: str,
    rows: list[dict[str, Any]],
    *,
    live: bool = True,
    parent: str = "",
) -> pathlib.Path:
    """Write a run's journal and manifest; `live` records this process as its worker."""
    session_dir = paths.state_dir(cwd) / "sessions" / "runs" / session_id
    session_dir.mkdir(parents=True)
    lineage = sessions_manifest.ParallelLineage(group=f"{parent}-p1", number=1, parent=parent)
    stamps.write_manifest(
        session_dir / sessions_manifest.MANIFEST_NAME,
        sessions_manifest.SessionManifest(
            session_id=session_id,
            mode="run",
            user_task=f"task of {session_id}",
            parallel=lineage if parent else None,
        ),
    )
    start = {"type": "session.start", "mode": "run", "user_task": f"task of {session_id}"}
    _append(session_dir, [start, *rows])
    if live:
        process.write_worker_pid(session_dir, os.getpid())
    return session_dir


def _append(session_dir: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    """Append rows to a journal."""
    with (session_dir / "logs.jsonl").open("a", encoding="utf-8") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in rows)


def _listed(cwd: pathlib.Path, folds: questions.Folds | None = None) -> list[tuple[str, str]]:
    """Return each listed set as (asker, set id), in the list's order."""
    sets = questions.open_sets(cwd, folds or questions.Folds())
    return [(s.asker, s.prompt.id) for s in sets]


def _shown(cwd: pathlib.Path) -> list[tuple[str, str, str, str]]:
    """Return each listed set as (asker, set id, status, note), in the list's order."""
    sets = questions.open_sets(cwd, questions.Folds())
    return [(s.asker, s.prompt.id, s.status(), s.note) for s in sets]


def test_sets_a_run_waits_on_come_first_then_the_rest_oldest_first(tmp_path: pathlib.Path) -> None:
    """A waiting set leads; a queued set and an ended run's set follow by age."""
    _session(tmp_path, "ended", [_ask("question-1", 100.0)], live=False)
    queued = _session(tmp_path, "queuer", [_ask("question-1", 200.0, wait=False)])
    _session(tmp_path, "waiter", [_ask("question-1", 300.0)])
    ipc_questions.write_question_draft(queued, "question-1", ["b"])

    sets = questions.open_sets(tmp_path, questions.Folds())

    assert [(s.asker, s.status(), s.note, s.waits, s.drafted) for s in sets] == [
        ("waiter", "waiting", "", True, False),
        ("ended", "ended", questions.ENDED_NOTE, False, False),
        ("queuer", "queued", "", False, True),
    ]
    first = sets[0]
    assert (first.title, first.live, first.answer_dir.name) == ("task of waiter", True, "waiter")
    assert [(q.question, q.options) for q in first.prompt.questions] == [("Which one?", ("a", "b"))]
    assert first.age(300.0 + 720) == "12min"


def test_an_answered_set_leaves_the_list(tmp_path: pathlib.Path) -> None:
    """A set the journal answered, or one whose answer file waits for the run, is not open."""
    answered = _session(tmp_path, "answered", [_ask("question-1", 1.0)])
    _append(answered, [{"type": "question.answer", "id": "question-1", "answers": ["a"]}])
    on_disk = _session(tmp_path, "on-disk", [_ask("question-1", 2.0, wait=False)])
    assert ipc_questions.write_question_answers(on_disk, "question-1", ["b"])

    assert _listed(tmp_path) == []


def test_a_refresh_folds_only_what_a_journal_gained(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a journal with an unanswered prompt is folded, and a held refresh reads only appends.

    Folding every journal on each refresh made a 200-session repository cost seconds per poll.
    """
    asking = _session(tmp_path, "asking", [_ask("question-1", 1.0)])
    for n in range(3):
        _session(tmp_path, f"quiet-{n}", [], live=False)
    folded: list[str] = []
    real = session_state.apply_event

    def counted(state: Any, event: dict[str, Any]) -> Any:
        folded.append(str(event.get("type")))
        return real(state, event)

    monkeypatch.setattr(session_state, "apply_event", counted)
    folds = questions.Folds()
    assert _listed(tmp_path, folds) == [("asking", "question-1")]
    assert folded == ["session.start", "question.prompt"]
    folded.clear()

    assert _listed(tmp_path, folds) == [("asking", "question-1")]
    assert folded == []

    _append(asking, [{"type": "budget.update", "usd_total": 0.5}])
    assert _listed(tmp_path, folds) == [("asking", "question-1")]
    assert folded == ["budget.update"]
    folded.clear()

    _append(asking, [{"type": "question.answer", "id": "question-1", "answers": ["a"]}])
    assert _listed(tmp_path, folds) == []
    assert folded == []


def test_a_relayed_childs_set_shows_once_at_the_parent(tmp_path: pathlib.Path) -> None:
    """A live parent puts its child's waiting set to its own operator: the list shows the parent's.

    A queued set of the child is not relayed and stays at the child; with the parent gone,
    the child's waiting set is listed at the child, where an answer still reaches it.
    """
    parent = _session(tmp_path, "parent", [_ask("question-1", 2.0, question="[1] Which one?")])
    child = _session(
        tmp_path, "child", [_ask("question-1", 1.0), _ask("question-2", 3.0, wait=False)]
    )
    launch_env.dispatched(child, parent="parent", parent_answers=False)

    assert _shown(tmp_path) == [
        ("parent", "question-1", "waiting", ""),
        ("child", "question-2", "queued", ""),
    ]

    # The parent stops: its relay closes its own copy, and the child is answered where it asks.
    process.clear_worker_pid(parent)
    closed = {"type": "question.answer", "id": "question-1", "answers": [""], "unseen": True}
    _append(parent, [closed, {"type": "session.stop", "reason": "interrupted"}])
    assert _listed(tmp_path) == [("child", "question-1"), ("child", "question-2")]


def test_a_set_the_parents_model_can_answer_shows_once_at_the_child(tmp_path: pathlib.Path) -> None:
    """No parent's set exists for it, so the child's waiting set was on no list.

    With the parent gone its model cannot answer, and with the child gone a resume reads it.
    """
    parent = _session(tmp_path, "parent", [])
    child = _session(
        tmp_path, "child", [_ask("question-1", 1.0), _ask("question-2", 2.0, wait=False)]
    )
    launch_env.dispatched(child, parent="parent", parent_answers=True)

    assert _shown(tmp_path) == [
        ("child", "question-1", "waiting", "its parent can answer"),
        ("child", "question-2", "queued", "its parent can answer"),
    ]

    process.clear_worker_pid(parent)
    assert _shown(tmp_path) == [
        ("child", "question-1", "waiting", ""),
        ("child", "question-2", "queued", ""),
    ]

    process.write_worker_pid(parent, os.getpid())
    process.clear_worker_pid(child)
    assert _shown(tmp_path) == [
        ("child", "question-1", "ended", questions.ENDED_NOTE),
        ("child", "question-2", "ended", questions.ENDED_NOTE),
    ]


def test_the_first_answer_to_a_childs_set_takes_it_off_the_list(tmp_path: pathlib.Path) -> None:
    """The parent's model or the operator, whoever is first; the other's answer is not taken."""
    _session(tmp_path, "parent", [])
    child = _session(
        tmp_path, "child", [_ask("question-1", 1.0), _ask("question-2", 2.0, wait=False)]
    )
    launch_env.dispatched(child, parent="parent", parent_answers=True)

    assert ipc_questions.write_parent_answers(child, "question-1", ["a"])
    assert not ipc_questions.write_question_answers(child, "question-1", ["b"])
    assert _listed(tmp_path) == [("child", "question-2")]

    assert ipc_questions.write_question_answers(child, "question-2", ["b"])
    assert not ipc_questions.write_parent_answers(child, "question-2", ["a"])
    assert _listed(tmp_path) == []


def test_a_question_agent6_asks_for_a_child_shows_at_the_parent(tmp_path: pathlib.Path) -> None:
    """A continued child's start can ask; the parent's operator answers that, never its model."""
    _session(tmp_path, "parent", [_ask("question-1", 3.0, question="[1] Which one?")])
    stop = {"type": "session.stop", "reason": "finish_session"}
    child = _session(tmp_path, "child", [stop, _ask("question-1", 2.0)])
    launch_env.dispatched(child, parent="parent", parent_answers=True)

    assert _shown(tmp_path) == [("parent", "question-1", "waiting", "")]


def test_a_running_machines_newest_agent_state_lists_its_open_set(tmp_path: pathlib.Path) -> None:
    """The set is named by its machine and state; a state the machine left is not listed."""
    machine = paths.state_dir(tmp_path) / "machines" / "builder"
    old, new = machine / "states" / "0001-plan", machine / "states" / "0002-work"
    for state_dir, ts in ((old, 1.0), (new, 2.0)):
        state_dir.mkdir(parents=True)
        start = {"type": "session.start", "mode": "run", "user_task": "t"}
        _append(state_dir, [start, _ask("question-1", ts)])
        process.write_worker_pid(state_dir, os.getpid())
    (machine / "machine.asm.toml").write_text("", encoding="utf-8")
    (machine / "journal.jsonl").write_text("", encoding="utf-8")

    assert _listed(tmp_path) == []  # no worker runs the machine

    process.write_worker_pid(machine, os.getpid())
    sets = questions.open_sets(tmp_path, questions.Folds())
    assert [(s.asker, s.machine, s.state, s.answer_dir, s.waits) for s in sets] == [
        ("machine builder · state work", "builder", "0002-work", new, True)
    ]


def test_no_open_set_lists_nothing(tmp_path: pathlib.Path) -> None:
    """A repository with no session lists no set."""
    assert questions.open_sets(tmp_path, questions.Folds()) == ()


def _approve(aid: str, ts: float, prompt: str = "Allow run_command: pwd") -> dict[str, Any]:
    """Return an `approval.prompt` row."""
    answers = list(ipc_approvals.SCOPE_ANSWERS)
    row = {"type": "approval.prompt", "id": aid, "ts": ts, "prompt": prompt, "answers": answers}
    return {**row, "scope": ipc_approvals.COMMAND_SCOPE}


def _approvals(cwd: pathlib.Path) -> list[tuple[str, str]]:
    """Return each listed approval as (asker, approval id), in the list's order."""
    return [(a.asker, a.prompt.id) for a in questions.open_approvals(cwd)]


def test_the_approvals_live_runs_wait_on_are_listed_oldest_first(tmp_path: pathlib.Path) -> None:
    """An answered approval, one whose answer is on disk and a dead run's are not open."""
    _session(tmp_path, "newer", [_approve("approval-1", 300.0)])
    _session(tmp_path, "older", [_approve("approval-1", 200.0)])
    _session(tmp_path, "dead", [_approve("approval-1", 100.0)], live=False)
    _session(
        tmp_path,
        "answered",
        [
            _approve("approval-1", 100.0),
            {"type": "approval.answer", "id": "approval-1", "approved": True, "source": "frontend"},
        ],
    )
    on_disk = _session(tmp_path, "on-disk", [_approve("approval-1", 100.0)])
    assert ipc_approvals.write_answer(on_disk, "approval-1", "yes")

    assert _approvals(tmp_path) == [("older", "approval-1"), ("newer", "approval-1")]


def test_a_relayed_childs_approval_shows_once_at_the_parent(tmp_path: pathlib.Path) -> None:
    """The parent's copy is the one its operator answers; with the parent gone, the child's is."""
    relayed = _approve("approval-p", 2.0, "[attempt 1 child] Allow run_command: pwd")
    parent = _session(tmp_path, "parent", [relayed])
    _session(tmp_path, "child", [_approve("approval-c", 1.0)], parent="parent")

    assert _approvals(tmp_path) == [("parent", "approval-p")]

    process.clear_worker_pid(parent)
    assert _approvals(tmp_path) == [("child", "approval-c")]


def test_a_running_machines_approval_names_its_machine_and_state(tmp_path: pathlib.Path) -> None:
    """The newest agent state's approval is listed while the machine and the state's worker run."""
    machine = paths.state_dir(tmp_path) / "machines" / "builder"
    old, new = machine / "states" / "0001-plan", machine / "states" / "0002-work"
    for state_dir in (old, new):
        state_dir.mkdir(parents=True)
        start = {"type": "session.start", "mode": "run", "user_task": "t"}
        _append(state_dir, [start, _approve("approval-1", 1.0)])
        process.write_worker_pid(state_dir, os.getpid())
    (machine / "machine.asm.toml").write_text("", encoding="utf-8")
    (machine / "journal.jsonl").write_text("", encoding="utf-8")

    assert _approvals(tmp_path) == []  # no worker runs the machine

    process.write_worker_pid(machine, os.getpid())
    (listed,) = questions.open_approvals(tmp_path)
    assert (listed.asker, listed.session_id, listed.machine) == (
        "machine builder · state work",
        "",
        "builder",
    )
    process.clear_worker_pid(new)
    assert _approvals(tmp_path) == []
