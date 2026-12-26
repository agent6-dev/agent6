# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for the pure machine-journal fold in agent6.viewmodel.machine.state."""

from __future__ import annotations

import json
import os
import pathlib
from typing import Any

import pytest

from agent6 import errors
from agent6.machine import journal as machine_journal
from agent6.machine import semantics
from agent6.sessions import process
from agent6.vcs.git import ref_read
from agent6.viewmodel import tail
from agent6.viewmodel.machine import logs as machine_logs
from agent6.viewmodel.machine import state as machine_state
from agent6.viewmodel.machine import watch as machine_watch

# A branch -> terminal machine: two states, no I/O, valid to load.
TINY = """
machine = "tiny"
version = 1
initial = "route"

[budget]
max_transitions = 10

[vars.code]
n = { type = "int", default = 0 }

[states.route]
kind = "branch"
when = [
  { if = "n == 0", goto = "done" },
  { else = true, goto = "done" },
]

[states.done]
kind = "terminal"
status = "ok"
reason = "routed"
"""


def _spec(tmp_path: pathlib.Path):
    f = tmp_path / "tiny.asm.toml"
    f.write_text(TINY, encoding="utf-8")
    return semantics.load_machine(f)


def test_fold_empty_starts_at_initial(tmp_path: pathlib.Path) -> None:
    # No journal yet: the machine is at its initial state, nothing visited.
    ms = machine_state.fold_machine(_spec(tmp_path), [])
    assert (ms.machine, ms.version, ms.initial, ms.current) == ("tiny", 1, "route", "route")
    assert ms.transitions == ()
    assert ms.ended is None
    assert [s.name for s in ms.states] == ["route", "done"]  # spec order preserved
    route = next(s for s in ms.states if s.name == "route")
    assert route.is_current and not route.is_visited and route.kind == "branch"
    assert all(not s.is_visited for s in ms.states)


def test_fold_tracks_position_transitions_and_end(tmp_path: pathlib.Path) -> None:
    events = [
        machine_journal.StepEvent(
            ts="t",
            seq=0,
            state="route",
            label="else",
            goto="done",
            fact=machine_journal.BranchFact(clause_index=1),
        ),
        machine_journal.MachineEnd(
            ts="t", status="ok", reason="routed", state="done", transitions=1
        ),
    ]
    ms = machine_state.fold_machine(_spec(tmp_path), events)
    by = {s.name: s for s in ms.states}
    # current = goto of the last transition; both endpoints are visited.
    assert ms.current == "done"
    assert by["done"].is_current and not by["route"].is_current
    assert by["route"].is_visited and by["done"].is_visited
    path = [(t.seq, t.state, t.label, t.goto) for t in ms.transitions]
    assert path == [(0, "route", "else", "done")]
    assert ms.ended is not None
    assert (ms.ended.status, ms.ended.reason, ms.ended.state, ms.ended.transitions) == (
        "ok",
        "routed",
        "done",
        1,
    )


def test_machine_status_word_distinguishes_waiting_from_running(tmp_path: pathlib.Path) -> None:
    spec = _spec(tmp_path)
    ended = machine_state.fold_machine(
        spec,
        [
            machine_journal.MachineEnd(
                ts="t", status="failed", reason="boom", state="done", transitions=1
            )
        ],
    )
    # A terminal instance reports its end status regardless of liveness probes.
    assert machine_state.machine_status_word(ended, parked=True, alive=True) == "failed"

    live = machine_state.fold_machine(spec, [])  # not ended
    # Parked (an armed --exit-on-wait wait) reads waiting, even if a stale pid
    # probe were to lie alive; running only when live and not parked; no worker
    # and neither parked nor ended is stopped.
    assert machine_state.machine_status_word(live, parked=True, alive=False) == "waiting"
    assert machine_state.machine_status_word(live, parked=True, alive=True) == "waiting"
    assert machine_state.machine_status_word(live, parked=False, alive=True) == "running"
    assert machine_state.machine_status_word(live, parked=False, alive=False) == "stopped"
    assert machine_state.machine_status_word(live, parked=False, alive=False, died=True) == "dead"

    # A live worker blocked in a foreground `wait` state is "waiting", not
    # "running" (the default `machine run` persists no PendingWait).
    wf = tmp_path / "w.asm.toml"
    wf.write_text(
        'machine = "w"\nversion = 1\ninitial = "poll"\n[budget]\nmax_transitions = 10\n'
        '[states.poll]\nkind = "wait"\ndelay_s = "3600"\n'
        'on = { tick = "done", signal = "done" }\n'
        '[states.done]\nkind = "terminal"\nstatus = "ok"\nreason = "d"\n',
        encoding="utf-8",
    )
    waiting = machine_state.fold_machine(semantics.load_machine(wf), [])
    assert machine_state.machine_status_word(waiting, parked=False, alive=True) == "waiting"


def test_machine_word_for_dir_pairs_the_dir_probes(tmp_path: pathlib.Path) -> None:
    """The dir-level owner feeds the pure word the armed-wait and worker-pid probes."""
    spec = _spec(tmp_path)
    live = machine_state.fold_machine(spec, [])
    d = tmp_path / "inst"
    d.mkdir()
    assert machine_state.machine_word_for_dir(live, d) == "stopped"  # no wait, no worker
    machine_journal.MachineJournal(d).write_pending_wait(
        machine_journal.PendingWait(state="route", wake_epoch=None)
    )
    assert machine_state.machine_word_for_dir(live, d) == "waiting"  # armed wait, no worker
    machine_journal.MachineJournal(d).clear_pending_wait()
    (d / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    assert machine_state.machine_word_for_dir(live, d) == "running"
    ended = machine_state.fold_machine(
        spec,
        [
            machine_journal.MachineEnd(
                ts="t", status="ok", reason="routed", state="done", transitions=1
            )
        ],
    )
    assert machine_state.machine_word_for_dir(ended, d) == "ok"  # the end outranks the probes


@pytest.mark.parametrize(
    "record", ["999999999\nturn", f"{os.getpid()} 1\nturn"], ids=["gone", "reused"]
)
def test_a_worker_pid_that_names_no_process_reads_dead(tmp_path: pathlib.Path, record: str) -> None:
    """A killed worker's machine read `stopped`, the word for one stopped on purpose.

    A pid another program took reads dead too. A parked or ended machine keeps its word, and a
    dead one starts as a stopped one does.
    """
    d = tmp_path / "inst"
    d.mkdir()
    (d / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    journal = machine_journal.MachineJournal(d)
    journal.begin(machine="tiny", version=1)
    stopped = machine_state.summarize_machine_dir(d)
    (d / "worker.pid").write_text(record, encoding="utf-8")

    dead = machine_state.summarize_machine_dir(d)

    assert (stopped.status, dead.status) == ("stopped", "dead")
    assert dead.start_actions == stopped.start_actions == ("Resume", "Restart")
    journal.write_pending_wait(machine_journal.PendingWait(state="route", wake_epoch=None))
    assert machine_state.summarize_machine_dir(d).status == "waiting"
    journal.clear_pending_wait()
    journal.append(
        machine_journal.MachineEnd(
            ts="t", status="ok", reason="routed", state="done", transitions=1
        )
    )
    assert machine_state.summarize_machine_dir(d).status == "ok"


def test_a_worker_that_leaves_while_it_is_probed_reads_stopped(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clean exit between the read of worker.pid and the look at its process is no death."""
    (tmp_path / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    looked: list[process.ProcessIdentity] = []

    def leaves(identity: process.ProcessIdentity) -> bool:
        looked.append(identity)
        (tmp_path / "worker.pid").unlink(missing_ok=True)
        return False

    monkeypatch.setattr(process, "process_is_alive", leaves)
    live = machine_state.fold_machine(_spec(tmp_path), [])
    assert machine_state.machine_word_for_dir(live, tmp_path) == "stopped"
    assert looked


def test_machine_state_as_dict_stamps_the_dir_word(tmp_path: pathlib.Path) -> None:
    # With a dir in hand the wire form carries the dir-aware word; a genuinely
    # dir-less stream keeps the bare fold (no fabricated liveness claim).
    spec = _spec(tmp_path)
    live = machine_state.fold_machine(spec, [])
    d = tmp_path / "inst"
    d.mkdir()
    machine_journal.MachineJournal(d).write_pending_wait(
        machine_journal.PendingWait(state="route", wake_epoch=None)
    )
    assert machine_state.machine_state_as_dict(live, d)["status"] == "waiting"
    assert "status" not in machine_state.machine_state_as_dict(live)


def test_the_wire_form_carries_every_verb_refusal(tmp_path: pathlib.Path) -> None:
    """A front-end paints all four verbs from the same readiness facts."""
    spec = _spec(tmp_path)
    live = machine_state.fold_machine(spec, [])
    d = tmp_path / "inst"
    d.mkdir()
    (d / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")

    refusals = machine_state.machine_state_as_dict(live, d)["refusals"]

    assert refusals == {
        "stop": "",
        "poke": "machine 'inst' has no open wait to poke",
        "steer": "machine 'inst' has no open agent state to steer",
        "answer": "machine 'inst' has no open prompt to answer",
    }
    machine_journal.MachineJournal(d).write_pending_wait(
        machine_journal.PendingWait(state="route", wake_epoch=None)
    )
    parked = machine_state.machine_state_as_dict(live, d)
    assert parked["status"] == "waiting"
    assert parked["refusals"]["poke"] == ""
    assert "no open prompt" in parked["refusals"]["answer"]
    assert "reads no steer" in parked["refusals"]["steer"]


def test_a_live_machine_without_an_open_agent_wait_refuses_by_name(tmp_path: pathlib.Path) -> None:
    """A live worker alone does not make a past or unborn agent state a reader."""
    d = tmp_path / "inst"
    d.mkdir()
    (d / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    machine_journal.MachineJournal(d).begin(machine="tiny", version=1)
    (d / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")

    assert machine_state.machine_verb_refusal(d, "tiny", "steer") == (
        "machine 'tiny' has no open agent state to steer"
    )
    assert machine_state.machine_verb_refusal(d, "tiny", "answer") == (
        "machine 'tiny' has no open prompt to answer"
    )


def test_the_wire_form_reads_the_journal_once(tmp_path: pathlib.Path) -> None:
    """The refusals ride on the fold the caller already has.

    Asking `machine_verb_refusals` for them re-read the journal and re-folded the machine, so every
    SSE frame did the work twice (50 ms -> 9 ms per frame on a 5,000-event journal).
    """
    spec = _spec(tmp_path)
    live = machine_state.fold_machine(spec, [])
    d = tmp_path / "inst"
    d.mkdir()
    (d / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    reads = 0
    real_read = machine_journal.MachineJournal.read

    def counting_read(self: machine_journal.MachineJournal) -> list[object]:
        nonlocal reads
        reads += 1
        return real_read(self)

    machine_journal.MachineJournal.read = counting_read  # pyrefly: ignore[method-assign]
    try:
        d_out = machine_state.machine_state_as_dict(live, d)
    finally:
        machine_journal.MachineJournal.read = real_read  # pyrefly: ignore[method-assign]

    assert d_out["refusals"]["stop"] == ""
    assert reads == 0, f"the wire form re-read the journal {reads} time(s)"


def test_a_corrupt_wait_file_counts_as_parked(tmp_path: pathlib.Path) -> None:
    # Better to render "waiting" than to guess "stopped"/close the stream over
    # an unreadable wait record; the one rule every surface shares.
    spec = _spec(tmp_path)
    live = machine_state.fold_machine(spec, [])
    d = tmp_path / "inst"
    d.mkdir()
    (d / "wait.json").write_text("{ not json", encoding="utf-8")
    assert machine_state.probe_instance(d, live).parked is True
    assert machine_state.machine_word_for_dir(live, d) == "waiting"
    # The verbs name the corruption on the wire as the CLI does: the poke
    # button read enabled while the POST behind it refused.
    refusals = machine_state.machine_state_as_dict(live, d)["refusals"]
    assert all("corrupt pending wait" in text for text in refusals.values()), refusals


def test_newest_state_log_picks_highest_seq(tmp_path: pathlib.Path) -> None:
    states = tmp_path / "states"
    for name in ("0000-greet", "0002-review", "0001-greet"):
        (states / name).mkdir(parents=True)
        (states / name / "logs.jsonl").write_text("{}\n", encoding="utf-8")
    # A dir without a log yet (the agent hasn't written) must be ignored.
    (states / "0009-pending").mkdir()
    assert machine_logs.newest_state_log(tmp_path) == states / "0002-review" / "logs.jsonl"
    assert machine_logs.newest_state_log(tmp_path / "absent") is None


def test_fold_collects_notifications(tmp_path: pathlib.Path) -> None:
    events = [
        machine_journal.MachineNotify(ts="t1", state="route", message="starting", level="info"),
        machine_journal.StepEvent(
            ts="t",
            seq=0,
            state="route",
            label="else",
            goto="done",
            fact=machine_journal.BranchFact(clause_index=1),
        ),
        machine_journal.MachineNotify(ts="t2", state="done", message="all done", level="warn"),
        machine_journal.MachineEnd(
            ts="t", status="ok", reason="routed", state="done", transitions=1
        ),
    ]
    ms = machine_state.fold_machine(_spec(tmp_path), events)
    assert [(n.state, n.message, n.level) for n in ms.notifications] == [
        ("route", "starting", "info"),
        ("done", "all done", "warn"),
    ]


def test_notifications_are_a_capped_sliding_window(tmp_path: pathlib.Path) -> None:
    # notifications is capped to the recent tail: a front-end must dedup by
    # notification_key, NOT by a count index (which would miss every one past
    # the cap once the window slides).
    events = [
        machine_journal.MachineNotify(ts=f"t{i}", state="route", message=f"n{i}", level="info")
        for i in range(machine_state._NOTIFY_KEEP + 5)
    ]
    ms = machine_state.fold_machine(_spec(tmp_path), events)
    assert len(ms.notifications) == machine_state._NOTIFY_KEEP
    assert ms.notifications[-1].message == f"n{machine_state._NOTIFY_KEEP + 4}"  # newest kept
    assert ms.notifications[0].message == "n5"  # oldest dropped


def test_notification_key_is_stable_identity() -> None:
    n = machine_state.NotificationView(ts="t1", state="poll", message="hi", level="warn")
    assert machine_watch.notification_key(n) == ("t1", "poll", "hi")


def test_machine_state_as_dict_is_json_serializable(tmp_path: pathlib.Path) -> None:
    import json

    events = [
        machine_journal.StepEvent(
            ts="t",
            seq=0,
            state="route",
            label="else",
            goto="done",
            fact=machine_journal.BranchFact(clause_index=1),
        ),
        machine_journal.MachineEnd(
            ts="t", status="ok", reason="routed", state="done", transitions=1
        ),
    ]
    d = machine_state.machine_state_as_dict(machine_state.fold_machine(_spec(tmp_path), events))
    assert d["machine"] == "tiny" and d["current"] == "done"
    assert d["states"][0]["name"] == "route"  # tuple -> list, dataclass -> dict
    assert d["ended"]["status"] == "ok"
    json.dumps(d)  # the wire form must serialize


def test_machine_verb_refusal_is_one_reading_per_state_and_verb(tmp_path: pathlib.Path) -> None:
    """The one gate every surface's stop, poke, steer and answer runs.

    An unknown machine is named as unknown; an ended one takes nothing; a stopped one takes only
    a poke with an armed wait; a live one takes stop, poke with an open wait, steer with an
    agent state, and answer with a prompt.
    """
    verbs = ("stop", "poke", "steer", "answer")
    missing = tmp_path / "ghost"
    assert all(
        machine_state.machine_verb_refusal(missing, "ghost", v) == "no machine 'ghost'"
        for v in verbs
    )

    d = tmp_path / "inst"
    d.mkdir()
    (d / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    journal = machine_journal.MachineJournal(d)
    journal.begin(machine="tiny", version=1)
    # Stopped: no worker, no wait. No verb goes through.
    assert "no open wait" in machine_state.machine_verb_refusal(d, "tiny", "poke")
    for verb in ("stop", "steer", "answer"):
        assert "is not running" in machine_state.machine_verb_refusal(d, "tiny", verb), verb
    assert "resumes with `agent6 machine run tiny`" in machine_state.machine_verb_refusal(
        d, "tiny", "stop"
    )
    # Live in an armed wait: stop and poke reach it; answer has no prompt and
    # steer has no agent loop.
    (d / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    journal.write_pending_wait(machine_journal.PendingWait(state="route", wake_epoch=None))
    assert machine_state.machine_verb_refusal(d, "tiny", "stop") == ""
    assert machine_state.machine_verb_refusal(d, "tiny", "poke") == ""
    assert "no open prompt" in machine_state.machine_verb_refusal(d, "tiny", "answer")
    assert "reads no steer" in machine_state.machine_verb_refusal(d, "tiny", "steer")
    journal.clear_pending_wait()
    # An open agent loop takes steer, and its open question takes answer.
    log = d / "states" / "0000-route" / "logs.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text(
        '{"type":"session.start","mode":"run","user_task":"t"}\n'
        '{"type":"question.prompt","id":"q1","questions":[{"question":"Which?"}]}\n',
        encoding="utf-8",
    )
    (log.parent / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    assert machine_state.machine_verb_refusal(d, "tiny", "poke")
    assert all(
        machine_state.machine_verb_refusal(d, "tiny", v) == "" for v in ("stop", "steer", "answer")
    )
    # Ended: nothing does, and the end is named.
    journal.append(
        machine_journal.MachineEnd(
            ts="t", status="ok", reason="routed", state="done", transitions=1
        )
    )
    for verb in verbs:
        msg = machine_state.machine_verb_refusal(d, "tiny", verb)
        assert "already ended in 'done' (ok: routed)" in msg, (verb, msg)


def test_an_open_prompt_in_the_newest_state_blocks_the_machine(tmp_path: pathlib.Path) -> None:
    """The newest log's unanswered approval names the waited-on state; a blocked worker waits."""
    states = tmp_path / "states"
    (states / "0001-attempt").mkdir(parents=True)
    log = states / "0001-attempt" / "logs.jsonl"
    prompt = {"type": "approval.prompt", "id": "a1", "prompt": "Allow run_command: pytest"}
    log.write_text(json.dumps(prompt) + "\n", encoding="utf-8")
    (log.parent / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    assert machine_logs.newest_agent_execution(tmp_path).blocked_in == "0001-attempt"
    answer = {"type": "approval.answer", "id": "a1", "approved": True}
    log.write_text(json.dumps(prompt) + "\n" + json.dumps(answer) + "\n", encoding="utf-8")
    assert machine_logs.newest_agent_execution(tmp_path).blocked_in == ""
    ms = machine_state.fold_machine(_spec(tmp_path), [])
    assert (
        machine_state.machine_status_word(ms, parked=False, alive=True, blocked=True) == "waiting"
    )
    assert machine_state.machine_status_word(ms, parked=False, alive=True) == "running"


def test_a_blocked_summary_names_an_answer_whichever_prompt_waits(tmp_path: pathlib.Path) -> None:
    """A machine held on an `ask_user` question reads as waiting on a question, not an approval.

    The label said its status word twice: "waiting · waiting on an answer in 0001-attempt".
    """
    from agent6.viewmodel import format

    (tmp_path / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    log = tmp_path / "states" / "0001-attempt" / "logs.jsonl"
    log.parent.mkdir(parents=True)
    prompt = {"type": "question.prompt", "id": "q1", "questions": [{"question": "Which?"}]}
    log.write_text(json.dumps(prompt) + "\n", encoding="utf-8")
    for owner in (tmp_path, log.parent):
        (owner / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")

    blocked = machine_state.summarize_machine_dir(tmp_path)
    label = format.status_label(blocked.status, blocked.reason)
    assert label == "waiting · on an answer in 0001-attempt"
    # A stopped machine's prompt has no reader (its execution restarts on resume).
    (tmp_path / "worker.pid").unlink()
    assert machine_state.summarize_machine_dir(tmp_path).reason == ""


def test_a_status_label_quotes_a_reason_and_spaces_only_a_bare_stop_reason(
    tmp_path: pathlib.Path,
) -> None:
    """The label spaced every underscore: a held state read "0000-run tests".

    An end's URL read "merge requests?state=merged"; a run's bare stop reason (`max_turns`)
    still reads as words.
    """
    from agent6.viewmodel import format

    (tmp_path / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    journal = machine_journal.MachineJournal(tmp_path)
    journal.begin(machine="tiny", version=1)
    state = tmp_path / "states" / "0000-run_tests"
    state.mkdir(parents=True)
    prompt = {"type": "question.prompt", "id": "q1", "questions": [{"question": "Which?"}]}
    (state / "logs.jsonl").write_text(json.dumps(prompt) + "\n", encoding="utf-8")
    for owner in (tmp_path, state):
        (owner / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")

    blocked = machine_state.summarize_machine_dir(tmp_path)
    label = format.status_label(blocked.status, blocked.reason)
    assert label == "waiting · on an answer in 0000-run_tests"
    reason = (
        "build_id · the forge refused /api/v4/projects/platform%2Finfra/merge_requests?state=merged"
    )
    journal.append(
        machine_journal.MachineEnd(
            ts="t", status="failed", reason=reason, state="done", transitions=0
        )
    )
    ms = machine_state.fold_machine(_spec(tmp_path), journal.read())
    assert machine_state.machine_state_as_dict(ms, tmp_path)["status_label"] == (
        f"failed · {reason}"
    )
    assert format.status_label("failed", format.StopCode("max_turns")) == "failed · max turns"
    stop = format.StopCode("max_turns", "2 questions unanswered")
    assert format.status_label("failed", stop) == "failed · max turns · 2 questions unanswered"


@pytest.mark.parametrize(
    "stale",
    [
        machine_journal.PendingWait(state="elsewhere"),
        machine_journal.PendingWait(state="route", seq=1),
    ],
)
def test_a_wait_record_of_another_occurrence_is_not_an_open_wait(
    tmp_path: pathlib.Path, stale: machine_journal.PendingWait
) -> None:
    """A wait record a death left behind an earlier visit is not an open wait.

    The engine's own test (state and seq) is the one reading; the machine showed "waiting" and
    took a poke its next wait would consume.
    """
    spec = _spec(tmp_path)
    live = machine_state.fold_machine(spec, [])
    d = tmp_path / "inst"
    d.mkdir()
    (d / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    journal = machine_journal.MachineJournal(d)
    journal.begin(machine="tiny", version=1)
    (d / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")

    journal.write_pending_wait(stale)
    assert "no open wait" in machine_state.machine_verb_refusal(d, "tiny", "poke")
    assert machine_state.machine_state_as_dict(live, d)["status"] == "running"

    journal.write_pending_wait(machine_journal.PendingWait(state="route", seq=0))
    assert machine_state.machine_verb_refusal(d, "tiny", "poke") == ""
    assert machine_state.machine_state_as_dict(live, d)["status"] == "waiting"


def test_verb_refusals_fold_no_state_log_unless_a_live_execution_could_read(
    tmp_path: pathlib.Path,
) -> None:
    """The refusals fold the newest state log only for a live, unended machine."""
    d = tmp_path / "inst"
    d.mkdir()
    (d / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    journal = machine_journal.MachineJournal(d)
    journal.begin(machine="tiny", version=1)
    log = d / "states" / "0000-route" / "logs.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text('{"type":"session.start","mode":"run","user_task":"t"}\n', encoding="utf-8")
    folds = 0
    real_tail = tail.tail_events

    def counting_tail(*args: Any, **kwargs: Any) -> Any:
        nonlocal folds
        folds += 1
        return real_tail(*args, **kwargs)

    tail.tail_events = counting_tail
    try:
        machine_state.machine_verb_refusals(d, "tiny")  # stopped: no worker
        assert folds == 0
        (d / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
        machine_state.machine_verb_refusals(d, "tiny")  # live
        assert folds == 1
        journal.append(
            machine_journal.MachineEnd(
                ts="t", status="ok", reason="routed", state="done", transitions=1
            )
        )
        machine_state.machine_verb_refusals(d, "tiny")  # ended
        assert folds == 1
    finally:
        tail.tail_events = real_tail


def test_an_agent_state_whose_worker_died_takes_no_steer(tmp_path: pathlib.Path) -> None:
    """A started agent state whose worker died reads closed, as a run whose worker died does.

    The engine kills a state at its timeout and moves on; the killed state logs no session.stop,
    so its log read open and a steer reached it while the machine ran its next state. Its open
    question held the machine "waiting" and took an answer nobody reads.
    """
    d = tmp_path / "inst"
    d.mkdir()
    (d / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    machine_journal.MachineJournal(d).begin(machine="tiny", version=1)
    (d / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")  # the supervisor lives
    state = d / "states" / "0000-route"
    state.mkdir(parents=True)
    start = {"type": "session.start", "mode": "run", "user_task": "t"}
    ask = {"type": "question.prompt", "id": "q1", "questions": [{"question": "Which?"}]}
    (state / "logs.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in (start, ask)), encoding="utf-8"
    )
    (state / "worker.pid").write_text("999999999", encoding="utf-8")  # never alive

    refusals = machine_state.machine_verb_refusals(d, "tiny")
    assert refusals["steer"] == "machine 'tiny' has no open agent state to steer"
    assert refusals["answer"] == "machine 'tiny' has no open prompt to answer"
    assert machine_state.summarize_machine_dir(d).status == "running"
    (state / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    assert machine_state.machine_verb_refusal(d, "tiny", "steer") == ""
    assert machine_state.machine_verb_refusal(d, "tiny", "answer") == ""
    assert machine_state.summarize_machine_dir(d).status == "waiting"


def test_a_parked_summary_with_no_worker_says_so(tmp_path: pathlib.Path) -> None:
    """A parked instance nothing drives reads "no worker" in the listing; a live wait does not."""
    (tmp_path / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    machine_journal.MachineJournal(tmp_path).write_pending_wait(
        machine_journal.PendingWait(state="route", wake_epoch=None)
    )

    parked = machine_state.summarize_machine_dir(tmp_path)
    assert (parked.status, parked.reason) == ("waiting", "no worker")

    (tmp_path / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    live = machine_state.summarize_machine_dir(tmp_path)
    assert (live.status, live.reason) == ("waiting", "")


def test_an_unreadable_summary_keeps_its_reason_to_one_line(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A spec with several problems keeps the listing's reason cell to one line."""
    from agent6.machine import schema

    d = tmp_path / "inst"
    d.mkdir()
    (d / "machine.asm.toml").write_text(TINY, encoding="utf-8")

    def broken(_path: pathlib.Path) -> Any:
        raise schema.MachineError(["state 'a' is unreachable", "state 'b' is unreachable"])

    monkeypatch.setattr(semantics, "load_machine", broken)
    summary = machine_state.summarize_machine_dir(d)
    assert summary.status == "unreadable"
    assert summary.reason == "state 'a' is unreachable"


def test_the_wire_form_carries_the_status_level(tmp_path: pathlib.Path) -> None:
    """The machine page's header stamps a level beside its status word, like the hub row."""
    from agent6.viewmodel import format

    spec = _spec(tmp_path)
    d = tmp_path / "inst"
    d.mkdir()
    (d / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    live = machine_state.fold_machine(spec, [])
    running = machine_state.machine_state_as_dict(live, d)
    assert running["status_level"] == format.status_level(running["status"])
    failed = machine_state.fold_machine(
        spec,
        [
            machine_journal.MachineEnd(
                ts="t", status="failed", reason="budget", state="done", transitions=1
            )
        ],
    )
    ended = machine_state.machine_state_as_dict(failed, d)
    assert (ended["status"], ended["status_level"]) == ("failed", format.status_level("failed"))


def test_the_wire_form_carries_the_rows_label_and_when_a_parked_machine_wakes(
    tmp_path: pathlib.Path,
) -> None:
    """The machine page reads the listing row's label and the wait line `machine status` prints.

    It showed a bare "waiting" where the row read "waiting · no worker", and nothing said when a
    parked machine wakes; the wake time showed the record's microseconds.
    """
    from agent6.viewmodel import format

    d = tmp_path / "inst"
    d.mkdir()
    (d / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    journal = machine_journal.MachineJournal(d)
    journal.begin(machine="tiny", version=1)
    journal.write_pending_wait(machine_journal.PendingWait(state="route", wake_epoch=4102444800.5))
    ms = machine_state.fold_machine(_spec(tmp_path), journal.read())

    parked = machine_state.machine_state_as_dict(ms, d)
    row = machine_state.summarize_machine_dir(d)
    assert parked["status_label"] == format.status_label(row.status, row.reason)
    assert parked["status_label"] == "waiting · no worker"
    assert parked["wait_line"] == (
        "parked in 'route' with no worker running (due at 2100-01-01T00:00:00+00:00):"
        " resume with `agent6 machine run inst`"
    )
    (d / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    live = machine_state.machine_state_as_dict(ms, d)
    assert live["status_label"] == "waiting"
    assert live["wait_line"] == "waiting in 'route': wakes at 2100-01-01T00:00:00+00:00"
    journal.clear_pending_wait()
    running = machine_state.machine_state_as_dict(ms, d)
    assert running["status_label"] == "running" and "wait_line" not in running


def test_the_newest_execution_fold_reads_only_what_the_log_gained(tmp_path: pathlib.Path) -> None:
    """The held fold reads appended bytes only, follows a newer state, restarts on a rewrite."""
    from agent6.viewmodel import tail

    d = tmp_path / "inst"
    log = d / "states" / "0000-route" / "logs.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text('{"type":"session.start","mode":"run","user_task":"t"}\n', encoding="utf-8")
    (log.parent / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    fold = machine_logs.NewestExecutionFold()
    assert fold.refresh(d) == log
    assert fold.execution() == machine_logs.AgentExecution(open=True, blocked_in="")

    def no_full_read(*_a: object, **_k: object) -> Any:
        raise AssertionError("the whole log was read again")

    real_tail = tail.tail_events
    tail.tail_events = no_full_read
    try:
        with log.open("a", encoding="utf-8") as fh:
            fh.write('{"type":"question.prompt","id":"q1","questions":[{"question":"?"}]}\n')
        fold.refresh(d)
        assert fold.execution() == machine_logs.AgentExecution(open=True, blocked_in="0000-route")
        # A newer agent state: the fold moves to its log.
        newer = d / "states" / "0001-work" / "logs.jsonl"
        newer.parent.mkdir(parents=True)
        newer.write_text(
            '{"type":"session.start","mode":"run","user_task":"t"}\n', encoding="utf-8"
        )
        (newer.parent / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
        assert fold.refresh(d) == newer
        assert fold.execution() == machine_logs.AgentExecution(open=True, blocked_in="")
        # A rewritten (shorter) log: the fold starts over rather than folding
        # the new bytes onto the old state.
        newer.write_text('{"type":"session.stop","reason":"finish_session"}\n', encoding="utf-8")
        fold.refresh(d)
        assert fold.execution() == machine_logs.AgentExecution(open=False, blocked_in="")
    finally:
        tail.tail_events = real_tail


def test_the_wire_form_names_a_stopped_and_a_dead_machine_as_resumable(
    tmp_path: pathlib.Path,
) -> None:
    """The wire form carries `worker_lost` wherever it is read, not only on the web stream.

    The first paint lacked it and the next frame announced an hours-old stop as news. A dead
    machine's reason is the sentence of a dead session.
    """
    from agent6.viewmodel import format

    spec = _spec(tmp_path)
    live = machine_state.fold_machine(spec, [])
    d = tmp_path / "inst"
    d.mkdir()
    (d / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    stopped = machine_state.machine_state_as_dict(live, d)
    assert stopped["status"] == "stopped"
    assert stopped["worker_lost"] == {"reason": "no worker running", "state": "route"}
    (d / "worker.pid").write_text("999999999\nturn", encoding="utf-8")
    dead = machine_state.machine_state_as_dict(live, d)
    assert (dead["status"], dead["status_label"], dead["status_level"]) == ("dead", "dead", "error")
    reason = "worker exited without finishing (crashed or killed)"
    assert reason == format.dead_run_note("dead", "")[0]
    assert dead["worker_lost"] == {"reason": reason, "state": "route"}
    assert dead["refusals"] == stopped["refusals"]
    (d / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    assert "worker_lost" not in machine_state.machine_state_as_dict(live, d)


COMMITS = TINY.replace(
    "[states.route]",
    """[schemas.r]
ok = "bool"

[vars.agent]
out = { type = "r" }

[states.work]
kind = "agent"
mode = "run"
prompt = "work"
output = "out"
timeout_s = 60
on = { ok = "done", failed = "done", budget_exhausted = "done", timeout = "done" }

[states.route]""",
).replace('{ if = "n == 0", goto = "done" }', '{ if = "n == 0", goto = "work" }')


def _commits(tmp_path: pathlib.Path):
    """Return the spec and the fold of a machine with a run state that has not ended."""
    f = tmp_path / "commits.asm.toml"
    f.write_text(COMMITS, encoding="utf-8")
    spec = semantics.load_machine(f)
    return spec, machine_state.fold_machine(spec, [])


def test_the_work_line_waits_for_the_worker_to_leave_an_unended_machine(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A live worker still moves the branch, so the line shows once it left or the machine ended."""
    spec, ms = _commits(tmp_path)

    def exists(*_: object) -> bool:
        return True

    def merged(*_: object) -> bool:
        return False

    monkeypatch.setattr(ref_read, "branch_exists", exists)
    monkeypatch.setattr(ref_read, "is_ancestor", merged)
    branch = "agent6/machine-tiny"
    line = f"changes are on {branch}; merge with: `git merge {branch}`"
    assert machine_state.work_line(tmp_path, spec, ms, alive=True) == ""
    assert machine_state.work_line(tmp_path, spec, ms, alive=False) == line
    end = machine_journal.MachineEnd(ts="t", status="ok", reason="r", state="done", transitions=1)
    ended = machine_state.fold_machine(spec, [end])
    assert machine_state.work_line(tmp_path, spec, ended, alive=True) == line


@pytest.mark.parametrize("case", ["no run state", "git cannot read"])
def test_no_work_line_without_a_run_state_or_a_readable_repository(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """A machine that commits nothing starts no git; an error of git leaves the line out."""
    asked: list[object] = []

    def refuse(*args: object) -> bool:
        asked.append(args)
        raise errors.GitError("no repository here")

    monkeypatch.setattr(ref_read, "branch_exists", refuse)
    if case == "no run state":
        spec = _spec(tmp_path)
        ms = machine_state.fold_machine(spec, [])
    else:
        spec, ms = _commits(tmp_path)
    assert machine_state.work_line(tmp_path, spec, ms, alive=False) == ""
    assert bool(asked) == (case == "git cannot read")
