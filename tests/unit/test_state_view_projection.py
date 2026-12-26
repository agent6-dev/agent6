from __future__ import annotations

import dataclasses
import os
import pathlib

from agent6.sessions import process
from agent6.viewmodel.session import records as state_types
from agent6.viewmodel.session import state
from agent6.viewmodel.session import view as state_view


def test_every_state_field_has_an_explicit_wire_classification() -> None:
    """A new state field requires an explicit public or private decision."""
    public = {
        "last_verify",
        "last_event_at",
        "budget",
        "session_id",
        "cursor_task_id",
        "execution_id",
        "tool_count",
        "finish_summary",
        "log_count",
        "approvals",
        "tool_calls",
        "commits",
        "recent_diffs",
        "started",
        "undone_to",
        "review",
        "environment",
        "compact_gists_live",
        "compact_elided",
        "log_tail",
        "undone_text",
        "finished",
        "last_model_call",
        "pins",
        "questions",
        "stop_reason",
        "end_summary",
        "unattended_questions",
        "tasks",
        "mode",
        "steer_requests",
        "verification",
        "verify_scoped",
        "stranded",
    }
    private = {"core", "merged_children", "stopped_commands", "targets", "task_label"}
    assert set(state_view.PUBLIC_STATE_FIELDS) == public
    assert not public & private
    assert {f.name for f in dataclasses.fields(state_types.SessionState)} == public | private
    payload = state_view.session_state_as_dict(state_types.SessionState())
    assert public <= payload.keys()
    assert not private & payload.keys()


def test_a_session_is_live_from_the_registration_of_a_resumes_worker(
    tmp_path: pathlib.Path,
) -> None:
    """Between the answer about the changed tree and the start, the web read an ended session."""
    rows = (
        {"type": "session.start", "mode": "run", "execution_id": "first"},
        {"type": "session.stop", "reason": "max_turns", "execution_id": "first"},
    )
    folded = state.fold_session(iter(rows))

    def live() -> object:
        return state_view.session_state_as_dict(folded, tmp_path)["live"]

    assert live() is False
    process.write_worker_pid(tmp_path, os.getpid(), "next")
    assert live() is True
    # The worker of the execution that ended is still at its teardown: nothing reads a steer.
    process.write_worker_pid(tmp_path, os.getpid(), "first")
    assert live() is False
