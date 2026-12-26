# SPDX-License-Identifier: Apache-2.0
"""Regression tests for clear_pending_answers.

A leftover `steer.request` from a prior session is dropped at start, and `frontend.pid` is
cleared only when no live front-end owns it.
"""

from __future__ import annotations

import os
import pathlib
import time

from agent6.sessions import ipc, ipc_approvals, ipc_questions, ipc_steer, process


def test_clear_pending_drops_leftover_steer_request(tmp_path: pathlib.Path) -> None:
    session_dir = tmp_path / "run"
    session_dir.mkdir()
    ipc_steer.request_steer(session_dir)
    assert ipc_steer.steer_request_pending(session_dir)

    ipc_steer.clear_pending_answers(session_dir, started_at=time.time() + 60)

    # The phantom steer marker must be gone so resume doesn't stall.
    assert not ipc_steer.steer_request_pending(session_dir)


def test_clear_pending_preserves_live_frontend_claims(tmp_path: pathlib.Path) -> None:
    session_dir = tmp_path / "run"
    session_dir.mkdir()
    # Our own pid is a live process => a live foreign watcher.
    process.register_frontend(session_dir, os.getpid())
    assert process.frontend_is_live(session_dir)

    ipc_steer.clear_pending_answers(session_dir, started_at=time.time() + 60)

    # A live watcher's claim must survive so its modals stay wired up.
    assert process.frontend_is_live(session_dir)


def test_dead_frontend_claims_are_pruned_by_the_liveness_probe(tmp_path: pathlib.Path) -> None:
    session_dir = tmp_path / "run"
    session_dir.mkdir()
    dead_pid = _find_dead_pid()
    process.register_frontend(session_dir, dead_pid)
    # A hard-killed front-end's claim reads not-live and is pruned, so the poll never blocks on it.
    assert not process.frontend_is_live(session_dir)
    assert not (session_dir / "frontends" / str(dead_pid)).exists()


def test_concurrent_frontends_do_not_deregister_each_other(tmp_path: pathlib.Path) -> None:
    """Concurrent front-ends do not deregister each other.

    One claim file per front-end: each removes only its own.
    """
    session_dir = tmp_path / "run"
    session_dir.mkdir()
    attach_pid = os.getpid()
    web_pid = _find_dead_pid()  # stands in for a second front-end's pid slot
    process.register_frontend(session_dir, attach_pid)
    process.register_frontend(session_dir, web_pid)
    # the browser closes
    process.unregister_frontend(session_dir, web_pid)
    # the attach watcher keeps bridging
    assert process.frontend_is_live(session_dir)
    process.unregister_frontend(session_dir, attach_pid)
    assert not process.frontend_is_live(session_dir)
    # Unregistering an absent claim is a no-op.
    process.unregister_frontend(session_dir, attach_pid)


def _find_dead_pid() -> int:
    for candidate in range(2_000_000, 2_000_100):
        try:
            os.kill(candidate, 0)
        except ProcessLookupError:
            return candidate
        except PermissionError:
            continue
    # Fallback: very unlikely to be reached.
    return 2_000_000


def test_clear_pending_keeps_a_file_written_within_the_tick_of_the_executions_start(
    tmp_path: pathlib.Path,
) -> None:
    """The sweep keeps a file written within a scheduler tick of the execution's start.

    File timestamps run up to a tick behind `time.time()`.
    """
    session_dir = tmp_path / "run"
    session_dir.mkdir()
    started_at = 1_700_000_000.0
    ipc_approvals.write_answer(session_dir, "approval-1", "yes")
    old = session_dir / "approvals" / "approval-1.answer"
    assert old.is_file()
    os.utime(old, (started_at - 10, started_at - 10))
    ipc.request_stop(session_dir, "turn")
    one_tick = 0.004  # HZ=250
    written_at = started_at - one_tick
    os.utime(session_dir / "stop.request", (written_at, written_at))
    ipc_questions.write_question_draft(session_dir, "question-1", ["new"])
    draft = session_dir / "questions" / "question-1.draft"
    os.utime(draft, (written_at, written_at))

    ipc_steer.clear_pending_answers(session_dir, started_at=started_at)

    assert not old.exists()
    assert draft.exists()
    assert ipc.read_stop_request(session_dir) is not None
    ipc_steer.clear_pending_answers(session_dir, started_at=time.time() + 60)
    assert not draft.exists()
    assert ipc.read_stop_request(session_dir) is not None


def test_clear_pending_keeps_a_queued_questions_answer(tmp_path: pathlib.Path) -> None:
    """A resume's sweep leaves the answer to a question the journal still holds pending."""
    session_dir = tmp_path / "run"
    session_dir.mkdir()
    assert ipc_questions.write_question_answers(session_dir, "question-1", ["kept"])
    assert ipc_questions.write_question_answers(session_dir, "question-2", ["phantom"])
    assert ipc_approvals.write_answer(session_dir, "approval-1", "yes")

    ipc_steer.clear_pending_answers(
        session_dir, started_at=time.time() + 60, keep_questions=("question-1",)
    )

    assert ipc_questions.question_answers_written(session_dir, "question-1")
    assert not ipc_questions.question_answers_written(session_dir, "question-2")
    assert not ipc_approvals.answer_written(session_dir, "approval-1")


def test_clear_pending_keeps_only_a_pending_questions_draft(tmp_path: pathlib.Path) -> None:
    """A resume's sweep keeps the draft of a set the journal holds pending and drops the rest."""
    session_dir = tmp_path / "run"
    session_dir.mkdir()
    ipc_questions.write_question_draft(session_dir, "question-1", ["kept"])
    ipc_questions.write_question_draft(session_dir, "question-2", ["stale"])

    ipc_steer.clear_pending_answers(
        session_dir, started_at=time.time() + 60, keep_questions=("question-1",)
    )

    assert ipc_questions.read_question_draft(session_dir, "question-1", 1) == ("kept",)
    assert ipc_questions.read_question_draft(session_dir, "question-2", 1) is None
    ipc_steer.clear_pending_answers(session_dir, started_at=time.time() + 60)
    assert ipc_questions.read_question_draft(session_dir, "question-1", 1) is None


def test_failed_setup_keeps_an_unread_instruction(tmp_path: pathlib.Path) -> None:
    assert ipc_steer.submit_steer(tmp_path, "update the docs")

    ipc_steer.clear_pending_answers(tmp_path, started_at=time.time() + 60, keep_steer=True)

    assert ipc_steer.steer_request_pending(tmp_path)
    assert ipc_steer.take_steer_answer(tmp_path) == "update the docs"
