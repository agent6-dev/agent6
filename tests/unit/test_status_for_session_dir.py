# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""One status decision for any run with a dir.

``status_for_session_dir`` is the single place a run's status word is decided from
its dir; listings (``summarize_session_dir``) and every header feed it facts from
either producer -- the tolerant scanner (``LogScan``) or the typed fold
(``SessionState``). The matrix pins the word per dir state for BOTH producers and
for the listing, so no two surfaces can disagree about any non-``session.stop``
state (parked/created/starting/dead/waiting each shipped a real
surface-disagreement bug before this existed).
"""

from __future__ import annotations

import json
import os
import pathlib

import pytest

from agent6 import kinds
from agent6.sessions import ipc, ipc_questions, ipc_steer, process
from agent6.viewmodel import format, listing, transcript
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import state as viewmodel_state
from agent6.viewmodel.session import status as session_status
from agent6.viewmodel.session import view as state_view

LIVE = os.getpid()
DEAD = 999999999


def _mk(
    tmp_path: pathlib.Path,
    name: str,
    events: list[dict[str, object]] | None,
    *,
    parked: str = "",
    pid: int | None = None,
) -> pathlib.Path:
    d = tmp_path / name
    d.mkdir()
    manifest: dict[str, object] = {"mode": "run", "session_id": name, "user_task": "t"}
    if parked:
        manifest["parked"] = {"task": parked, "reason": "checkout busy"}
    (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if events is not None:
        (d / "logs.jsonl").write_text(
            "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
        )
    if pid is not None:
        process.write_worker_pid(d, pid, "turn")
    return d


_START: dict[str, object] = {"type": "session.start", "mode": "run", "user_task": "t"}
_TOOL: dict[str, object] = {"type": "tool.call", "name": "grep", "args_preview": {}}
_APPROVAL: dict[str, object] = {"type": "approval.prompt", "id": "approval-1", "prompt": "ok?"}
_QUESTION: dict[str, object] = {
    "type": "question.prompt",
    "id": "q-1",
    "questions": [{"question": "x?"}],
}


_ANSWER: dict[str, object] = {"type": "approval.answer", "id": "approval-1", "approved": True}
_RESUME: dict[str, object] = {"type": "session.resume", "turn": 2}


def _end(reason: str, verification: kinds.Verification | None = "unverified") -> dict[str, object]:
    return {"type": "session.stop", "reason": reason, "verification": verification}


# (name, events (None = no logs.jsonl), parked task, pid, expected word, expected reason)
MATRIX: list[
    tuple[str, list[dict[str, object]] | None, str, int | None, str, format.StatusReason]
] = [
    ("created", None, "", None, "created", ""),
    ("parked", None, "fix it", None, "parked", "checkout busy"),
    # A parked run being resumed: a live worker in its pre-session.start preflight
    # window reads "starting" even while the manifest still carries the park
    # (resume clears it only once under way).
    ("parked-resuming", None, "fix it", LIVE, "starting", ""),
    ("starting", [], "", LIVE, "starting", ""),
    ("running", [_START, _TOOL], "", LIVE, "running", ""),
    ("waiting-approval", [_START, _APPROVAL], "", LIVE, "waiting", "needs answer"),
    ("waiting-question", [_START, _QUESTION], "", LIVE, "waiting", "needs answer"),
    # The start question about uncommitted changes comes before session.start.
    ("waiting-before-start", [_QUESTION], "", LIVE, "waiting", "needs answer"),
    # ... and a worker that died on it is not "waiting" for anyone.
    ("died-on-start-question", [_QUESTION], "", DEAD, "dead", "died launching"),
    (
        "answered-runs-on",
        [_START, _APPROVAL, _ANSWER],
        "",
        LIVE,
        "running",
        "",
    ),
    # A crash while waiting, then a resume: the new execution re-prompts with fresh
    # ids, so the orphaned prompt must not read "waiting" (or duplicate) forever.
    (
        "resumed-past-orphaned-prompt",
        [_START, _APPROVAL, _RESUME, _TOOL],
        "",
        LIVE,
        "running",
        "",
    ),
    # A prompt is still pending when a LATER event lands: Ctrl-C in the
    # launching terminal emits steer.signalled from the signal handler
    # while the approval waits. "Blocked" is about the unanswered prompt, not
    # about which event happened to be last.
    (
        "waiting-with-a-later-event",
        [_START, _APPROVAL, {"type": "steer.signalled", "source": "sigint"}],
        "",
        LIVE,
        "waiting",
        "needs answer",
    ),
    # A FORK is driven by resume(), so its fresh log never carries a session.start:
    # keying "started" on that alone left every forked run "starting" while alive
    # and "created" (the never-started word) once it died.
    ("forked-live", [_RESUME, _TOOL], "", LIVE, "running", ""),
    ("forked-dead", [_RESUME, _TOOL], "", DEAD, "dead", ""),
    ("forked-waiting", [_RESUME, _APPROVAL], "", LIVE, "waiting", "needs answer"),
    ("dead", [_START, _TOOL], "", DEAD, "dead", ""),
    ("dead-beats-waiting", [_START, _APPROVAL], "", DEAD, "dead", ""),
    # A worker killed during PREFLIGHT (its pid file survives a kill; no
    # session.start ever lands) used to read "created" -- the fork --no-run
    # word -- beside the real dollars its verify-inference call spent.
    (
        "killed-in-preflight",
        [{"type": "budget.update", "usd_total": 0.02}],
        "",
        DEAD,
        "dead",
        "died launching",
    ),
    ("killed-in-preflight-no-log", None, "", DEAD, "dead", "died launching"),
    ("passed", [_START, _end("finish_session", "passed")], "", None, "passed", ""),
    (
        "passed-scoped",
        [_START, {**_end("finish_session", "passed"), "scoped": True}],
        "",
        None,
        "passed",
        "scoped gate",
    ),
    (
        "finished-gate-red",
        [
            _START,
            {"type": "verify.end", "command": ["pytest"], "exit_code": 1},
            _end("finish_session", "failed"),
        ],
        "",
        None,
        "finished",
        "gate red",
    ),
    ("finished-unverified", [_START, _end("finish_session")], "", None, "finished", "unverified"),
    (
        "finished-gateless",
        [_START, {**_end("finish_session"), "verification": "not_applicable"}],
        "",
        None,
        "finished",
        "",
    ),
    ("settled", [_START, _end("settled")], "", None, "finished", "unverified"),
    (
        "failed",
        [_START, _end("provider_error")],
        "",
        None,
        "failed",
        format.StopCode("provider_error"),
    ),
    ("stopped", [_START, _end("steer_abort")], "", None, "stopped", ""),
    ("planned", [_START, _end("finish_planning")], "", None, "planned", ""),
    ("answered", [_START, _end("answered")], "", None, "answered", ""),
]


@pytest.mark.parametrize(
    ("name", "events", "parked", "pid", "word", "reason"),
    MATRIX,
    ids=[row[0] for row in MATRIX],  # LIVE is this process's pid: never in an id
)
def test_both_fact_producers_and_the_listing_agree(
    tmp_path: pathlib.Path,
    name: str,
    events: list[dict[str, object]] | None,
    parked: str,
    pid: int | None,
    word: str,
    reason: format.StatusReason,
) -> None:
    d = _mk(tmp_path, name, events, parked=parked, pid=pid)
    logs = d / "logs.jsonl"
    scan = session_log.scan_session_log(logs) if logs.is_file() else session_log.LogScan()
    fold = viewmodel_state.fold_session([] if events is None else events)
    assert session_status.status_for_session_dir(d, scan.status_facts()) == (word, reason)
    assert session_status.status_for_session_dir(d, state_view.status_facts(fold)) == (word, reason)
    summary = listing.summarize_session_dir(d)
    assert (summary.status, summary.detail) == (word, reason)


@pytest.mark.parametrize("detail", ["max_turns", "run_tests · src/my_file.py · build_id"])
def test_parked_detail_is_not_a_stop_code(tmp_path: pathlib.Path, detail: str) -> None:
    """A parked reason can have the same spelling as a journaled stop code."""
    d = tmp_path / "parked"
    d.mkdir()
    (d / "manifest.json").write_text(
        json.dumps({"mode": "run", "parked": {"task": "work", "reason": detail}})
    )
    row = listing.summary_row(listing.summarize_session_dir(d))
    assert row["status_detail"] == detail
    assert row["status_label"] == f"parked · {detail}"
    assert state_view.session_state_as_dict(viewmodel_state.initial_state(), d)["status_label"] == (
        f"parked · {detail}"
    )


@pytest.mark.parametrize(
    ("reason", "detail"),
    [("silent_finish", "no finish call"), ("metric_plateau", "metric plateau")],
)
@pytest.mark.parametrize(
    ("verification", "verify_exit", "outcome", "gate_detail"),
    [
        ("passed", 0, "passed", ""),
        ("not_applicable", None, None, ""),
        ("failed", 1, "failed", "gate red"),
        ("unverified", 124, "timed_out", "gate timed out"),
        ("unverified", 0, "passed", "unverified"),
    ],
    ids=["green", "no-gate", "red", "timed-out", "stale-green"],
)
@pytest.mark.parametrize("scoped", [False, True])
def test_harness_end_labels_agree_across_the_scan_and_both_folds(
    tmp_path: pathlib.Path,
    reason: str,
    detail: str,
    verification: kinds.Verification | None,
    verify_exit: int | None,
    outcome: str | None,
    gate_detail: str,
    scoped: bool,
) -> None:
    """A silent or plateau end must not become passed in any fold or hide a not-green gate."""
    events: list[dict[str, object]] = [_START]
    if verify_exit is not None:
        events.append(
            {
                "type": "verify.end",
                "command": ["pytest"],
                "exit_code": verify_exit,
                "timeout_s": 300.0,
                "outcome": outcome,
            }
        )
    events.append(
        {"type": "session.stop", "reason": reason, "verification": verification, "scoped": scoped}
    )
    d = _mk(tmp_path, reason, events)
    scan = session_log.scan_session_log(d / "logs.jsonl")
    fold = viewmodel_state.fold_session(events)
    expected = ("finished", gate_detail or detail)
    assert session_status.status_for_session_dir(d, scan.status_facts()) == expected
    assert session_status.status_for_session_dir(d, state_view.status_facts(fold)) == expected
    summary = listing.summarize_session_dir(d)
    assert (summary.status, summary.detail) == expected
    label = f"finished · {gate_detail or detail}"
    assert format.listing_status_label(summary.mode, summary.status, summary.detail) == label
    done = next(it for it in transcript.fold_transcript(events) if it.kind == "done")
    assert done.name == label


@pytest.mark.parametrize(
    ("events", "pid", "now", "word", "reason"),
    [
        ([_START, _TOOL], LIVE, False, "running", "stopping after this turn"),
        ([_START, _TOOL], LIVE, True, "running", ""),
        ([_START, _TOOL], DEAD, False, "dead", ""),
        ([_START, _end("steer_abort")], LIVE, False, "stopped", ""),
        ([], LIVE, False, "starting", "stopping after this turn"),
        ([_START, _QUESTION], LIVE, False, "waiting", "needs answer · stopping after this turn"),
    ],
    ids=["running", "immediate", "dead", "ended", "starting", "waiting"],
)
def test_pending_step_stop_labels_agree_in_the_listing_and_typed_fold(
    tmp_path: pathlib.Path,
    events: list[dict[str, object]],
    pid: int,
    now: bool,
    word: str,
    reason: str,
) -> None:
    """A pending after-turn stop is visible on live runs in both status fact producers."""
    d = _mk(tmp_path, "stop-AAAAAA", events, pid=pid)
    assert ipc.request_stop(d, "turn", now=now)
    fold = viewmodel_state.fold_session(events)
    scan = session_log.scan_session_log(d / "logs.jsonl")
    assert session_status.status_for_session_dir(d, scan.status_facts()) == (word, reason)
    assert session_status.status_for_session_dir(d, state_view.status_facts(fold)) == (word, reason)
    row = listing.summarize_session_dir(d)
    assert (row.status, row.detail) == (word, reason)
    assert state_view.session_state_as_dict(fold, d)["status_label"] == format.status_label(
        word, reason
    )
    assert listing.summary_row(row)["status_label"] == format.status_label(word, reason)


@pytest.mark.parametrize(
    ("record", "why"),
    [
        ("now", "Invalid JSON: expected ident at line 1 column 2"),
        ("{}", "execution: Field required"),
    ],
)
def test_an_unreadable_stop_request_is_a_note_on_its_own_session(
    tmp_path: pathlib.Path, record: str, why: str
) -> None:
    """One unreadable stop.request raised out of the status decision and failed every listing."""
    events = [_START, _TOOL]
    d = _mk(tmp_path, "stop-AAAAAA", events, pid=LIVE)
    (d / ipc.STOP_REQUEST_FILE).write_text(record, encoding="utf-8")
    fold = viewmodel_state.fold_session(events)
    scan = session_log.scan_session_log(d / "logs.jsonl")
    word, reason = session_status.status_for_session_dir(d, scan.status_facts())
    assert (word, reason) == ("running", f"stop.request unreadable: {why}")
    assert session_status.status_for_session_dir(d, state_view.status_facts(fold)) == (word, reason)
    row = listing.summarize_session_dir(d)
    assert (row.status, row.detail) == (word, reason)


def test_a_verify_cut_short_leaves_no_verdict_in_either_producer(tmp_path: pathlib.Path) -> None:
    """A run killed in a re-verify carries no gate verdict: the red before it was an older tree's.

    The hub read the earlier red while the run page read none.
    """
    events: list[dict[str, object]] = [
        _START,
        {"type": "verify.start", "command": ["true"]},
        {"type": "verify.end", "command": ["true"], "exit_code": 1, "duration_s": 1.0},
        {"type": "verify.start", "command": ["true"]},
    ]
    d = _mk(tmp_path, "cut-short", events)
    scan_facts = session_log.scan_session_log(d / "logs.jsonl").status_facts()
    fold_facts = state_view.status_facts(viewmodel_state.fold_session(events))
    assert (scan_facts.gate_red, fold_facts.gate_red) == (False, False)
    assert session_status.status_for_session_dir(
        d, scan_facts
    ) == session_status.status_for_session_dir(d, fold_facts)


def test_a_new_execution_drops_the_pending_step_stop_label(tmp_path: pathlib.Path) -> None:
    """The stop detail follows the marker, not a cached event or a prior listing."""
    events = [_START, _TOOL]
    d = _mk(tmp_path, "clear-AAAAAA", events, pid=LIVE)
    fold = viewmodel_state.fold_session(events)
    assert ipc.request_stop(d, "turn")
    assert state_view.session_state_as_dict(fold, d)["status_label"] == (
        "running · stopping after this turn"
    )
    process.write_worker_pid(d, LIVE)
    assert listing.summarize_session_dir(d).detail == ""
    assert state_view.session_state_as_dict(fold, d)["status_label"] == "running"


@pytest.mark.parametrize(("verification", "word"), [("passed", "passed"), (None, "finished")])
def test_a_finish_whose_edits_got_no_commit_reads_not_committed(
    tmp_path: pathlib.Path, verification: kinds.Verification | None, word: str
) -> None:
    """A run whose commits all failed listed as plain "passed" while it exited 5.

    The end path journals the fact, both readers carry it, and the next execution starts
    without it.
    """
    end: dict[str, object] = {
        "type": "session.stop",
        "reason": "finish_session",
        "verification": verification,
    }
    events: list[dict[str, object]] = [_START, end, {"type": "session.stranded"}]
    d = _mk(tmp_path, "strand-AAAAAA", events)
    scan = session_log.scan_session_log(d / "logs.jsonl")
    fold = viewmodel_state.fold_session(events)
    for facts in (scan.status_facts(), state_view.status_facts(fold)):
        assert session_status.status_for_session_dir(d, facts) == (word, "not committed")
    row = listing.summarize_session_dir(d)
    assert format.status_label(row.status, row.detail) == f"{word} · not committed"

    resumed = [*events, _RESUME, end]
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in resumed), encoding="utf-8")
    scan = session_log.scan_session_log(d / "logs.jsonl")
    fold = viewmodel_state.fold_session(resumed)
    for facts in (scan.status_facts(), state_view.status_facts(fold)):
        assert session_status.status_for_session_dir(d, facts) == (word, "")


def test_resume_clears_orphaned_approvals_and_carries_questions() -> None:
    """An execution boundary invalidates unanswered approvals; a question stays, pausing nothing.

    The resumed execution asks its approvals again, so a held-over one would mislabel the run
    "waiting". A question's answer still reaches the model, so the question stays pending.
    """
    events = [
        _START,
        _APPROVAL,
        _QUESTION,
        {"type": "session.resume", "turn": 2},
        {**_APPROVAL, "id": "approval-2"},
    ]
    assert viewmodel_state.fold_session(events[:-1]).approvals == ()
    state = viewmodel_state.fold_session(events)
    assert [a.id for a in state.approvals] == ["approval-2"]
    (question,) = state.questions
    assert not question.answered and question.blocking is False
    assert (
        state_view.status_facts(state).operator_blocked
        and state_view.status_facts(state).blocked_kind == "approval"
    )


def test_waiting_names_the_prompt_kind_and_age_in_both_producers(tmp_path: pathlib.Path) -> None:
    """The waiting status names what the run waits on and for how long.

    With a prompt ts, both fact producers word it "approval 5m" / "question 5m" (oldest unanswered
    prompt); a ts-less log keeps the generic wording.
    """
    import datetime
    import os

    ts = (datetime.datetime.now(datetime.UTC) - datetime.timedelta(minutes=5)).isoformat()
    prompts: tuple[tuple[str, dict[str, object]], ...] = (
        ("approval", {"type": "approval.prompt", "id": "approval-1", "prompt": "p", "ts": ts}),
        ("question", {"type": "question.prompt", "id": "question-1", "questions": [], "ts": ts}),
    )
    for kind, ev in prompts:
        events: list[dict[str, object]] = [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            ev,
        ]
        d = _mk(tmp_path, f"waiting-{kind}", events, parked="", pid=os.getpid())
        scan = session_log.scan_session_log(d / "logs.jsonl")
        fold = viewmodel_state.fold_session(events)
        expect = ("waiting", f"{kind} 5m")
        assert session_status.status_for_session_dir(d, scan.status_facts()) == expect
        assert session_status.status_for_session_dir(d, state_view.status_facts(fold)) == expect

    no_ts: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "approval.prompt", "id": "approval-1", "prompt": "p"},
    ]
    d = _mk(tmp_path, "waiting-no-ts", no_ts, parked="", pid=os.getpid())
    assert session_status.status_for_session_dir(
        d, session_log.scan_session_log(d / "logs.jsonl").status_facts()
    ) == (
        "waiting",
        "needs answer",
    )


def test_pending_questions_are_counted_in_both_producers(tmp_path: pathlib.Path) -> None:
    """A queued question reads as pending on a running run and on an ended one, never as waiting."""
    import os

    queued: dict[str, object] = {
        "type": "question.prompt",
        "id": "question-1",
        "questions": [{"question": "a?"}],
        "wait": False,
    }
    running: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        queued,
    ]
    d = _mk(tmp_path, "running-pending", running, parked="", pid=os.getpid())
    scan = session_log.scan_session_log(d / "logs.jsonl")
    expect = ("running", "1 question pending")
    assert session_status.status_for_session_dir(d, scan.status_facts()) == expect
    fold = viewmodel_state.fold_session(running)
    assert session_status.status_for_session_dir(d, state_view.status_facts(fold)) == expect
    ended: list[dict[str, object]] = [
        *running,
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    d = _mk(tmp_path, "ended-pending", ended, parked="", pid=os.getpid())
    scan = session_log.scan_session_log(d / "logs.jsonl")
    for facts in (
        scan.status_facts(),
        state_view.status_facts(viewmodel_state.fold_session(ended)),
    ):
        word, reason = session_status.status_for_session_dir(d, facts)
        assert word != "waiting" and str(reason).endswith("1 question pending")
    dead = _mk(tmp_path, "dead-pending", running, parked="", pid=999_999_999)
    facts = session_log.scan_session_log(dead / "logs.jsonl").status_facts()
    assert session_status.status_for_session_dir(dead, facts) == ("dead", "1 question pending")


def test_a_saved_answer_reads_as_saved_not_pending(tmp_path: pathlib.Path) -> None:
    """An answer written to an ended run's question waits for the resume; the label says which."""
    import os

    ended: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {
            "type": "question.prompt",
            "id": "question-1",
            "questions": [{"question": "a?"}],
            "wait": False,
        },
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    d = _mk(tmp_path, "saved-answer", ended, parked="", pid=os.getpid())
    assert ipc_questions.write_question_answers(d, "question-1", ["x"])
    scan = session_log.scan_session_log(d / "logs.jsonl")
    for facts in (
        scan.status_facts(),
        state_view.status_facts(viewmodel_state.fold_session(ended)),
    ):
        word, reason = session_status.status_for_session_dir(d, facts)
        assert word != "waiting" and str(reason).endswith("1 answer saved for the resume")
        assert "pending" not in str(reason)
    assert str(listing.summarize_session_dir(d).detail).endswith("1 answer saved for the resume")


def test_pending_steer_is_visible_until_consumed(tmp_path: pathlib.Path) -> None:
    """A verify can be silent while a steer waits on disk, without a new log event."""
    events: list[dict[str, object]] = [_START, {"type": "verify.start", "command": ["pytest"]}]
    d = _mk(tmp_path, "steer-AAAA11", events, pid=LIVE)
    fold = viewmodel_state.fold_session(events)
    assert ipc_steer.submit_steer(d, "Please finish the tests")
    expected = "steer queued, not yet delivered: Please finish the tests"
    for facts in (
        state_view.status_facts(fold),
        session_log.scan_session_log(d / "logs.jsonl").status_facts(),
    ):
        assert session_status.status_for_session_dir(d, facts) == ("running", expected)
    assert expected in str(state_view.session_state_as_dict(fold, d)["status_label"])
    assert listing.summarize_session_dir(d).detail == expected
    assert ipc_steer.take_steer_answer(d) == "Please finish the tests"
    ipc_steer.clear_steer_request(d)
    events.append({"type": "steer.injected", "text": "Please finish the tests"})
    assert session_status.status_for_session_dir(
        d, state_view.status_facts(viewmodel_state.fold_session(events))
    ) == ("running", "")
