from __future__ import annotations

import dataclasses
import json
import os
import pathlib

from agent6.sessions import process
from agent6.viewmodel import listing
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import records as state_types
from agent6.viewmodel.session import state, status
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
    private = {
        "core",
        "merged_children",
        "stopped_commands",
        "summary_calls",
        "targets",
        "task_label",
    }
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


def test_a_resume_that_has_not_started_yet_reads_starting_on_every_surface(
    tmp_path: pathlib.Path,
) -> None:
    """The web's `live` alone knew of it: each status word was still the old end."""
    rows: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "execution_id": "first"},
        {"type": "session.stop", "reason": "steer_abort", "execution_id": "first"},
    ]
    logs = tmp_path / "logs.jsonl"

    def seen(*more: dict[str, object]) -> set[tuple[str, bool]]:
        """Return the word and the liveness that the listing, the log and the fold give."""
        logs.write_text("".join(json.dumps(row) + "\n" for row in [*rows, *more]))
        facts = session_log.scan_session_log(logs).status_facts()
        shown = state_view.session_state_as_dict(state.fold_session(iter([*rows, *more])), tmp_path)
        live = listing.session_is_live(tmp_path)
        return {
            (listing.summarize_session_dir(tmp_path).status, live),
            (status.status_for_session_dir(tmp_path, facts)[0], live),
            (str(shown["status"]), bool(shown["live"])),
        }

    process.write_worker_pid(tmp_path, os.getpid(), "next")
    assert seen() == {("starting", True)}
    # An open question before the start reads `waiting`.
    questions = [{"question": "Keep?"}]
    asked: dict[str, object] = {"type": "question.prompt", "id": "question-1"}
    asked["questions"] = questions
    assert seen(asked) == {("waiting", True)}
    # The worker of the execution that ended, a dead worker, a record that names no execution and
    # a journal that names none keep the old end.
    ended = {("stopped", False)}
    process.write_worker_pid(tmp_path, os.getpid(), "first")
    assert seen() == ended
    process.write_worker_pid(tmp_path, 999_999_999, "next")
    assert seen() == ended
    (tmp_path / "worker.pid").write_text(process.pid_record(os.getpid()))
    assert seen() == ended
    process.write_worker_pid(tmp_path, os.getpid(), "next")
    for row in rows:
        del row["execution_id"]
    assert seen() == ended
