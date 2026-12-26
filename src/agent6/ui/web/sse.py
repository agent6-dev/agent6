# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Stream a run or a machine to a browser as server-sent events.

A run stream folds logs.jsonl incrementally, coalesces delta bursts and closes on a
dead worker; a machine stream polls the journal with an idle heartbeat. A handler
binds its two socket writes into `SseChannel`, so the streams need no server to
exercise.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import pathlib
import queue
import threading
import time
from collections.abc import Callable
from typing import Any

from agent6.machine import journal, schema
from agent6.sessions import layout, process
from agent6.ui.web import model
from agent6.viewmodel import listing, wire
from agent6.viewmodel import tail as viewmodel_tail
from agent6.viewmodel.machine import logs as machine_logs
from agent6.viewmodel.session import records as state_types
from agent6.viewmodel.session import state as session_state
from agent6.viewmodel.session import status as session_status
from agent6.viewmodel.session import view as session_view

# Coalesce delta bursts, heartbeat idle streams so a gone client is noticed, poll at human cadence.
DELTA_COALESCE_S = 0.15
HEARTBEAT_S = 15.0
SESSION_POLL_S = 1.0
MACHINE_POLL_S = 0.5
# A restart empties a machine's name for 0.02 s, measured: it checks the next run before that.
_RESTART_GAP_S = 10.0
STREAMING_DELTAS = frozenset({"model.text_delta", "model.thinking_delta"})


@dataclasses.dataclass(frozen=True, slots=True)
class SseChannel:
    """The two writes a stream makes, bound to one client's socket.

    Attributes:
        send: Write one JSON frame; False once the client has gone.
        ping: Write a heartbeat comment; False once the client has gone.
    """

    send: Callable[[Any], bool]
    ping: Callable[[], bool]


def _with_idle_age(payload: dict[str, Any]) -> dict[str, Any]:
    """Fill the session's idle age in from its epoch.

    The age is server-computed so a browser on another machine needs no clock
    agreement: the client anchors its timer to its own now minus the age.

    Attributes:
        last_event_age_s: Seconds since the session's last event at frame emission.

    Args:
        payload: A machine frame with a `session` half.

    Returns:
        The payload with `last_event_age_s` set, or unchanged without an epoch.
    """
    session = payload.get("session") or {}
    ep = session.get("last_event_at")
    if not isinstance(ep, (int, float)):
        return payload
    fresh = {**session, "last_event_age_s": max(0.0, time.time() - ep)}
    return {**payload, "session": fresh}


def _fold_log(src: pathlib.Path) -> tuple[state_types.SessionState, int]:
    """Fold a run's log as it stands.

    Args:
        src: The run's log.

    Returns:
        The folded state, and the byte offset its last event ends at.
    """
    read_to = 0

    def heard(end: int) -> None:
        nonlocal read_to
        read_to = end

    state = session_state.fold_session(
        viewmodel_tail.tail_events(src, follow=False, on_position=heard)
    )
    return state, read_to


def stream_session(  # noqa: PLR0915
    chan: SseChannel,
    session_dir: pathlib.Path,
    *,
    repo: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> None:
    """Stream one run until the worker dies without an end or the client leaves.

    The first frame folds the log as it stands at connect. A tailer thread then feeds a
    queue from where that read ended; the loop coalesces queued events and delta bursts,
    and polls disk-backed state on a separate clock.

    Args:
        chan: The client's socket writes.
        session_dir: The run's directory.
        repo: The repository the run worked in.
        config_paths: The server's `--config` files.
    """
    src = session_dir / layout.LOGS_NAME
    events: queue.Queue[dict[str, Any] | None] = queue.Queue()
    stop = threading.Event()

    def tail(start: int) -> None:
        try:
            # A resumed run logs into this same file, so the stream outlives session.stop.
            for ev in viewmodel_tail.tail_events(
                src, follow=True, stop_when_finished=False, should_stop=stop.is_set, start_at=start
            ):
                events.put(ev)
        finally:
            # The sentinel goes even when the tailer raises, or the loop blocks on heartbeats.
            events.put(None)

    header = wire.manifest_header(session_dir, repo=repo)

    # A frame folded from part of the log reads a finished run as dead: started, no end, no worker.
    state, read_to = _fold_log(src)
    threading.Thread(target=tail, args=(read_to,), daemon=True).start()

    previous: dict[str, Any] | None = None

    def send_frame(*, dead: bool = False) -> bool:
        """Send a session snapshot when its state changes.

        Attributes:
            stream_dead: Whether the worker died without a journaled end.
            last_event_age_s: Seconds since the last event at frame emission.

        Returns:
            Whether the client is still connected.

        Args:
            dead: Whether the worker died without a journaled end.
        """
        nonlocal previous
        # The dir is read per frame: a resumed parked run changes the label and `live`.
        d = session_view.session_state_as_dict(
            state, session_dir, header=header, config_paths=config_paths
        )
        if dead:
            # A transport signal, distinct from `finished`: the client closes instead of retrying.
            d["stream_dead"] = True
        if d == previous:
            return True
        previous = d
        if state.last_event_at is not None:
            # The ticking age must not make an unchanged snapshot look different.
            d = {**d, "last_event_age_s": max(0.0, time.time() - state.last_event_at)}
        return chan.send(d)

    def drain(ev: dict[str, Any] | None) -> tuple[str, bool]:
        """Fold an event and everything queued behind it.

        Args:
            ev: The event taken from the queue; None is the tailer's sentinel.

        Returns:
            The last event's type, and whether the run ended.
        """
        nonlocal state
        last_type = ""
        while ev is not None:
            state = session_state.apply_event(state, ev)
            last_type = str(ev.get("type", ""))
            try:
                ev = events.get_nowait()
            except queue.Empty:
                return last_type, False
        return last_type, True

    try:
        if not send_frame():
            return
        last_delta_emit = 0.0
        next_poll = time.monotonic() + SESSION_POLL_S
        while True:
            last_type = ""
            try:
                ev = events.get(timeout=max(0, next_poll - time.monotonic()))
            except queue.Empty:
                if not chan.ping():
                    return
            else:
                # Send one frame per queued batch. Delta bursts share a frame across polls.
                last_type, ended = drain(ev)
                wait = DELTA_COALESCE_S - (time.monotonic() - last_delta_emit)
                if last_type in STREAMING_DELTAS and wait > 0:
                    time.sleep(wait)
                    with contextlib.suppress(queue.Empty):
                        last_type, ended = drain(events.get_nowait())
                if ended:
                    send_frame()
                    return
            # Child activity need not write a parent event or leave its queue empty.
            if time.monotonic() >= next_poll or last_type == "session.stop":
                word, _ = session_status.status_for_session_dir(
                    session_dir, session_view.status_facts(state)
                )
                header = wire.manifest_header(session_dir, repo=repo, status=word)
                # A stop or resume on disk can still be waiting for the tailer.
                if (
                    word != "parked"
                    and session_status.died_without_end(word)
                    and listing.summarize_session_dir(session_dir).status == word
                ):
                    send_frame(dead=True)
                    return
                next_poll = time.monotonic() + SESSION_POLL_S
            if not send_frame():
                return
            last_delta_emit = time.monotonic()
    finally:
        stop.set()


def _instance(machine_dir: pathlib.Path) -> int:
    """Return the inode of the journal under a machine's name, 0 while no run has one there.

    `machine run --restart` moves the instance dir away and writes another.

    Args:
        machine_dir: The dir the name gives.

    Returns:
        The inode, or 0.
    """
    try:
        return journal.MachineJournal(machine_dir).journal_path.stat().st_ino
    except FileNotFoundError:
        return 0


def stream_machine(
    chan: SseChannel,
    machine_dir: pathlib.Path,
    *,
    repo: pathlib.Path,
    claim: Callable[[], None],
    config_paths: tuple[pathlib.Path, ...] = (),
) -> None:
    """Stream a machine, through an end and a restart, until a read fails or the client leaves.

    Each poll folds the journal and pushes the snapshot when it changed, heartbeats
    when it did not. While a restart leaves the machine's name empty, the stream is silent.

    Attributes:
        machine: The machine snapshot with its cumulative spend.
        session: The newest agent-state session snapshot, empty before an execution.
        type: The error frame kind when the machine cannot be read.
        error: The machine-read failure diagnostic.

    Args:
        chan: The client's socket writes.
        machine_dir: The machine instance's directory.
        repo: The repository the machine ran in.
        claim: Registers the server as the instance's front-end. A restart moves the claim away;
            without one, the next run denies an approval, or waits under the away mode `wait`.
        config_paths: The server's `--config` files.
    """
    instance = _instance(machine_dir)
    payload: dict[str, Any] = {}
    prev = blob = ""
    over = False
    idle = gone = 0.0
    fold = (
        machine_logs.NewestExecutionFold()
    )  # the newest state log, read once per poll for both halves
    while True:
        problem = ""
        if not over or gone:
            try:
                session = model.machine_session_snapshot(
                    machine_dir, fold=fold, config_paths=config_paths
                )
                payload = {
                    "machine": wire.machine_snapshot(
                        machine_dir, repo=repo, execution=fold.execution()
                    ),
                    "session": session,
                }
                blob = json.dumps(payload, sort_keys=True)
                # An ended instance changes no more once its worker is gone.
                over = payload["machine"]["ended"] is not None and not process.worker_is_alive(
                    machine_dir
                )
            except schema.MachineError as exc:
                problem = "; ".join(exc.problems)
            except FileNotFoundError as exc:
                problem = str(exc)
        # After the read: a restart can move the instance away in the middle of it.
        found = _instance(machine_dir)
        if found and (gone or found != instance):
            claim()
            instance, gone, prev, over = found, 0.0, "", False
            fold = machine_logs.NewestExecutionFold()
            continue
        if instance and not found and gone < _RESTART_GAP_S:
            gone += MACHINE_POLL_S
        elif problem:
            chan.send({"type": "error", "error": problem})
            return
        elif blob != prev:
            # The age is added after the comparison: it changes every poll, the epoch does not.
            if not chan.send(_with_idle_age(payload)):
                return
            prev = blob
            idle = 0.0
        else:
            idle += MACHINE_POLL_S
            if idle >= HEARTBEAT_S and not chan.ping():
                return
            if idle >= HEARTBEAT_S:
                idle = 0.0
        time.sleep(MACHINE_POLL_S)
