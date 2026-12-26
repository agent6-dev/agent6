# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The steer inbox: steers sent while one waits queue in order and reach the loop one per step.

One slot held every steer; a second one was refused or overwrote the first.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

from agent6.harness import operator_bridge
from agent6.sessions import ipc_steer
from agent6.ui import directive_actions


def _slot(session_dir: pathlib.Path) -> str | None:
    try:
        return (session_dir / ipc_steer.STEER_ANSWER_FILE).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None


def test_steers_behind_the_one_in_flight_queue_in_order_and_promote_one_at_a_time(
    tmp_path: pathlib.Path,
) -> None:
    assert ipc_steer.submit_steer(tmp_path, "one")
    assert ipc_steer.submit_steer(tmp_path, "two")
    assert ipc_steer.submit_steer(tmp_path, "three")
    assert _slot(tmp_path) == "one" and not ipc_steer.steer_interrupt_pending(tmp_path)
    assert [entry.text for entry in ipc_steer.queued_steers(tmp_path)] == ["two", "three"]
    # The slot is occupied: nothing moves until the loop takes the steer.
    assert ipc_steer.promote_queued_steer(tmp_path) is False
    assert ipc_steer.take_steer_answer(tmp_path) == "one"
    ipc_steer.clear_steer_request(tmp_path)
    assert ipc_steer.promote_queued_steer(tmp_path) is True
    assert _slot(tmp_path) == "two" and ipc_steer.steer_request_pending(tmp_path)
    assert [entry.text for entry in ipc_steer.queued_steers(tmp_path)] == ["three"]
    ipc_steer.clear_steer_answer(tmp_path)
    ipc_steer.clear_steer_request(tmp_path)
    assert ipc_steer.promote_queued_steer(tmp_path) is True
    assert _slot(tmp_path) == "three" and ipc_steer.steer_request_pending(tmp_path)
    ipc_steer.clear_steer_answer(tmp_path)
    ipc_steer.clear_steer_request(tmp_path)
    assert ipc_steer.promote_queued_steer(tmp_path) is False
    assert ipc_steer.queued_steers(tmp_path) == ()


def test_a_verb_takes_the_slot_whatever_it_holds(tmp_path: pathlib.Path) -> None:
    """A Stop must not wait behind a queued instruction."""
    assert ipc_steer.submit_steer(tmp_path, "keep going")
    assert ipc_steer.submit_steer(tmp_path, "exit", now=True)
    assert _slot(tmp_path) == "exit" and ipc_steer.steer_interrupt_pending(tmp_path)
    assert ipc_steer.queued_steers(tmp_path) == ()


def test_an_urgent_steer_takes_the_slot_and_the_displaced_one_goes_first(
    tmp_path: pathlib.Path,
) -> None:
    assert ipc_steer.submit_steer(tmp_path, "first")
    assert ipc_steer.submit_steer(tmp_path, "second")
    assert ipc_steer.submit_steer(tmp_path, "urgent", now=True)
    assert _slot(tmp_path) == "urgent" and ipc_steer.steer_interrupt_pending(tmp_path)
    assert [entry.text for entry in ipc_steer.queued_steers(tmp_path)] == ["first", "second"]


def test_a_demoted_steer_goes_back_to_the_head_of_the_inbox(tmp_path: pathlib.Path) -> None:
    """A parked start left its steer in the slot, which the next start clears as stale."""
    assert ipc_steer.submit_steer(tmp_path, "first", now=True)
    assert ipc_steer.submit_steer(tmp_path, "second")
    ipc_steer.demote_steer(tmp_path)
    assert _slot(tmp_path) is None and not ipc_steer.steer_request_pending(tmp_path)
    assert [(entry.text, entry.now) for entry in ipc_steer.queued_steers(tmp_path)] == [
        ("first", True),
        ("second", False),
    ]
    # Nothing in the slot: nothing moves.
    ipc_steer.demote_steer(tmp_path)
    assert [entry.text for entry in ipc_steer.queued_steers(tmp_path)] == ["first", "second"]


def test_a_demotion_leaves_a_verb_in_the_slot(tmp_path: pathlib.Path) -> None:
    """A Stop that ended a start is for that worker: the next start must not read it."""
    assert ipc_steer.submit_steer(tmp_path, "exit", now=True)
    ipc_steer.demote_steer(tmp_path)
    assert _slot(tmp_path) == "exit" and ipc_steer.steer_request_pending(tmp_path)
    assert ipc_steer.queued_steers(tmp_path) == ()


def test_the_bridge_acts_on_the_words_the_inbox_lets_through(tmp_path: pathlib.Path) -> None:
    """The verbs the loop acts on and the verbs that preempt the inbox are one set."""
    assert set(operator_bridge.STEER_VERBS) == set(ipc_steer.STEER_VERBS)


def test_an_unreadable_inbox_entry_is_dropped(tmp_path: pathlib.Path) -> None:
    assert ipc_steer.submit_steer(tmp_path, "one")
    assert ipc_steer.submit_steer(tmp_path, "two")
    (path,) = (tmp_path / ipc_steer.STEERS_DIR_NAME).glob("*.steer")
    path.write_text("not json", encoding="utf-8")
    assert ipc_steer.queued_steers(tmp_path) == ()
    assert not path.exists()


def test_the_composer_says_how_many_steers_are_ahead(tmp_path: pathlib.Path) -> None:
    did, said = directive_actions.submit_composer_line(tmp_path, "first")
    assert did and said == "steer queued, not yet delivered"
    did, said = directive_actions.submit_composer_line(tmp_path, "second")
    assert did and said == "steer queued behind 1 other; not yet delivered"
    did, said = directive_actions.submit_composer_line(tmp_path, "third")
    assert did and said == "steer queued behind 2 others; not yet delivered"
    assert [entry.text for entry in ipc_steer.queued_steers(tmp_path)] == ["second", "third"]


def _row(kind: str, **fields: Any) -> dict[str, Any]:
    return {"type": kind, **fields}


START, STOP, RESUME = _row("session.start"), _row("session.stop"), _row("session.resume")
CALL = _row("tool.call", name="ask_user", call_id=4)
RESULT = _row("tool.result", name="ask_user", call_id=4, ok=True)
WAITS = _row(
    "question.prompt", id="question-1", questions=[{"question": "Which DB?"}], call_id=4, wait=True
)
QUEUED = {**WAITS, "id": "question-2", "wait": False}
# agent6's own question before an execution, or a child's: neither names a tool call of the run.
UNCALLED = {**WAITS, "call_id": None}
ANSWER = _row("question.answer", id="question-1", answers=["pg"], source="frontend")
# The summary the harness writes while it waits on the operator, with its own model call.
IDLE = (_row("model.call", actor="compactor"), _row("model.result", actor="compactor", ok=True))


def _journal(session_dir: pathlib.Path, *rows: dict[str, Any]) -> None:
    (session_dir / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize(
    "rows",
    [
        (START, CALL, WAITS),
        (START, CALL, WAITS, *IDLE),
        (START, CALL, WAITS, _row("tool.call", name="read_file", panel_id="p1")),
        (START, CALL, QUEUED, RESULT, CALL, WAITS),
        (UNCALLED,),
        (START, CALL, RESULT, STOP, UNCALLED),
        (START, UNCALLED),
    ],
    ids=[
        "asked",
        "idle-compaction",
        "beside-a-reviewer",
        "over-a-queued-one",
        "start",
        "resume",
        "childs-of-an-opening",
    ],
)
def test_the_composer_names_the_question_a_steer_waits_behind(
    tmp_path: pathlib.Path, rows: tuple[dict[str, Any], ...]
) -> None:
    """It read `steer queued, not yet delivered`, as if the next turn would take it.

    A verb takes the slot from the steers ahead of it, not the question's place.
    """
    _journal(tmp_path, *rows)
    said = [directive_actions.submit_composer_line(tmp_path, text)[1] for text in ("a", "b", "c")]
    assert said == [
        "steer queued behind a waiting question; not yet delivered",
        "steer queued behind a waiting question and 1 other; not yet delivered",
        "steer queued behind a waiting question and 2 others; not yet delivered",
    ]
    assert directive_actions.submit_composer_line(tmp_path, "/now d")[1] == (
        "steering now, interrupting the call in flight; the steer that waited follows it"
    )
    assert directive_actions.submit_composer_line(tmp_path, "detach")[1] == (
        "steer queued behind a waiting question; not yet delivered"
    )


@pytest.mark.parametrize(
    "rows",
    [
        (START, CALL, QUEUED),
        (START, CALL, WAITS, ANSWER),
        (START, CALL, WAITS, ANSWER, RESULT),
        (START, CALL, WAITS, RESUME),
        (START, CALL, RESULT, UNCALLED, _row("tool.call", name="read_file")),
        (START, UNCALLED, _row("model.call", actor="worker")),
        (START, CALL, _row("approval.prompt", id="approval-1", prompt="Allow it?")),
        (),
    ],
    ids=[
        "queued",
        "answered",
        "returned",
        "earlier",
        "childs",
        "childs-in-a-first-turn",
        "approval",
        "no-journal",
    ],
)
def test_the_composer_names_no_question_a_steer_does_not_wait_behind(
    tmp_path: pathlib.Path, rows: tuple[dict[str, Any], ...]
) -> None:
    """The run reads the steer at its next turn, whatever the question's own state."""
    if rows:
        _journal(tmp_path, *rows)
    said = [directive_actions.submit_composer_line(tmp_path, text)[1] for text in ("a", "b")]
    assert said == [
        "steer queued, not yet delivered",
        "steer queued behind 1 other; not yet delivered",
    ]
