# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Stop a session, for `agent6 stop`, the TUI and web Stop entries, `/stop` and an ACP cancel.

A request names one execution. Only a blocked, dedicated worker takes a signal.
A parent's stop also targets each live child whose record names an execution.
The parent gets a longer wait to collect their results.
A child without a worker is stopped through its parent, which starts it.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import signal
import time

from agent6.sandbox import jail_sweep
from agent6.sessions import ipc, lineage, process, shells
from agent6.viewmodel import children, listing
from agent6.viewmodel.session import status as session_status

STOP_WAIT_S = 5.0  # a run that reads its requests ends within this
CHILDREN_WAIT_S = 30.0  # a parent gets time to import its ended children's work
KILL_GRACE_S = 3.0  # SIGTERM to SIGKILL
_POLL_S = 0.1


@dataclasses.dataclass(frozen=True, slots=True)
class StopOutcome:
    """Record what a stop did.

    Attributes:
        session_id: The stopped session.
        ok: Whether the stop took.
        how: `after_turn`, `requested`, `stopped`, `killed`, `dead` (no answer and nothing
            left to signal), `children_stopped` (the session itself had ended; its live children
            were stopped), `not_live` (nothing to stop) or `failed` (a request could not be
            written).
        message: The line every surface shows.
        resumable: `agent6 resume` continues it (a group has no loop to resume).
    """

    session_id: str
    ok: bool
    how: str
    message: str
    resumable: bool = False


def missing_execution_refusal(session_id: str, pid: int) -> str:
    """Return the stop refusal for a live worker whose record names no execution.

    Args:
        session_id: The session to stop.
        pid: Its worker's pid.

    Returns:
        The refusal and how the worker ends.
    """
    return (
        f"{session_id}: the record for worker pid {pid} names no execution,"
        " so the worker takes no stop request and ends from its own terminal or by a signal"
        " to that pid"
    )


def stop_session(
    session_dir: pathlib.Path,
    *,
    after_turn: bool = False,
    request_only: bool = False,
    execution: str | None = None,
    by_parent: bool = False,
    wait_s: float | None = None,
    grace_s: float | None = None,
) -> StopOutcome:
    """Stop the session, as the module docstring describes.

    Args:
        session_dir: The session to stop.
        after_turn: Let the current turn finish first.
        execution: The execution an in-process caller already owns, including at startup.
        request_only: Write the requests without waiting for or signalling the worker.
        by_parent: The parent is stopping this child, including during recovery.
        wait_s: How long to wait for the run to end; None takes `STOP_WAIT_S`.
        grace_s: SIGTERM to SIGKILL; None takes `KILL_GRACE_S`.

    Returns:
        What the stop did.
    """
    rid = session_dir.name
    wait_s = STOP_WAIT_S if wait_s is None else wait_s
    grace_s = KILL_GRACE_S if grace_s is None else grace_s
    worker = process.read_live_worker_identity(session_dir)
    if worker is not None and worker.execution is None:
        return StopOutcome(rid, False, "failed", missing_execution_refusal(rid, worker.process[0]))
    try:
        if execution is None and worker is not None and listing.session_is_live(session_dir):
            execution = worker.execution
        workers = _live_children(session_dir)
        if execution is None and not workers:
            return StopOutcome(
                rid, False, "not_live", f"{rid} {_not_live_state(session_dir)}; nothing to stop"
            )
        counted = tuple(child.name for child in workers)
        resumable = execution is not None and not listing.resume_blocker(session_dir)
        if execution is not None:
            request = ipc.request_stop(
                session_dir,
                execution=execution,
                now=not after_turn,
                by="parent" if by_parent else "",
                live_children=counted,
            )
            if request is None:
                return StopOutcome(rid, True, "stopped", f"{rid} stopped", resumable=resumable)
            after_turn = not request.now
            counted = request.live_children or ()
    except ipc.StopError as exc:
        return StopOutcome(
            rid, False, "failed", f"could not write the stop request for {rid}: {exc}"
        )
    child_count = f"{len(counted)} live {'children' if len(counted) > 1 else 'child'}"
    with_children = f" with its {child_count}" if counted else ""
    wait = not (after_turn or request_only or (worker and worker.shared))
    failed = _ask_children(
        workers, after_turn=after_turn, wait_s=wait_s if wait else None, grace_s=grace_s
    )
    if execution is None:
        outcome = StopOutcome(
            rid,
            True,
            "children_stopped",
            f"{rid} {_not_live_state(session_dir)}; its {child_count} stopped",
        )
    elif worker and (
        process.read_live_worker_identity(session_dir) != worker
        or not listing.session_is_live(session_dir)
    ):
        outcome = StopOutcome(
            rid, True, "stopped", f"{rid} stopped{with_children}", resumable=resumable
        )
    elif wait:
        outcome = _ended(
            session_dir,
            worker,
            wait_s=max(wait_s, CHILDREN_WAIT_S) if counted else wait_s,
            grace_s=grace_s,
            resumable=resumable,
            with_children=with_children,
        )
    elif after_turn:
        when = "their current turns" if counted else "its current turn"
        outcome = StopOutcome(
            rid, True, "after_turn", f"{rid} stops{with_children} after {when}", resumable=resumable
        )
    else:
        outcome = StopOutcome(
            rid, True, "requested", f"{rid} stop requested{with_children}", resumable=resumable
        )
    if failed:
        return StopOutcome(
            rid,
            False,
            "failed",
            f"{rid}{with_children}: could not write the stop request for {', '.join(failed)}",
        )
    return outcome


def stop_child(
    session_dir: pathlib.Path, child: str, *, request_only: bool = False
) -> StopOutcome | None:
    """Stop one of a session's own children, running or queued.

    Args:
        session_dir: The parent.
        child: The child's session id.
        request_only: For a running child, write the request without waiting for its worker.

    Returns:
        What the stop did; None when the session has no such child, or it ended before it ran.
    """
    directory = next((d for d in lineage.children_of(session_dir) if d.name == child), None)
    if directory is not None and process.read_live_worker_identity(directory) is not None:
        return stop_session(directory, request_only=request_only)
    rows = (
        row for view in children.dispatches_of(session_dir, only=child) for row in view.children
    )
    status = next((row.status for row in rows if row.session_id == child), "")
    if status in ("queued", "starting"):
        # No worker of its own yet: the parent cancels it, or stops it once started.
        try:
            requested = ipc.request_background_stop(session_dir, child)
        except ipc.StopError as exc:
            return StopOutcome(
                child, False, "failed", f"could not write the stop request for {child}: {exc}"
            )
        if requested:
            queued = f"stop requested for queued child {child}"
            message = queued if status == "queued" else f"{child} stop requested"
            return StopOutcome(child, True, "requested", message)
    return None if directory is None else stop_session(directory, request_only=request_only)


def _ask_children(
    workers: dict[pathlib.Path, process.WorkerIdentity],
    *,
    after_turn: bool,
    wait_s: float | None,
    grace_s: float,
) -> list[str]:
    """Return failures after asking every child before waiting on any of them."""
    failed: list[str] = []
    for child, identity in workers.items():
        if identity.execution is None:
            failed.append(missing_execution_refusal(child.name, identity.process[0]))
            continue
        try:
            ipc.request_stop(child, execution=identity.execution, now=not after_turn, by="parent")
        except ipc.StopError as exc:
            failed.append(f"{child.name}: {exc}")
    if wait_s is not None:
        for child, identity in workers.items():
            if identity.execution is not None and not _ended_within(child, identity, wait_s):
                _kill(child, identity, grace_s)
    return failed


def _ended(
    session_dir: pathlib.Path,
    worker: process.WorkerIdentity | None,
    *,
    wait_s: float,
    grace_s: float,
    resumable: bool,
    with_children: str,
) -> StopOutcome:
    """Return the outcome once the stop is written: ended in time, or what the kill did."""
    rid = session_dir.name
    if _ended_within(session_dir, worker, wait_s):
        return StopOutcome(
            rid, True, "stopped", f"{rid} stopped{with_children}", resumable=resumable
        )
    worker_killed, commands = _kill(session_dir, worker, grace_s)
    continues = ", and resume continues it" if resumable else ""
    if not worker_killed and not commands:
        return StopOutcome(
            rid,
            True,
            "dead",
            f"{rid} did not answer within {wait_s:g}s and nothing of it is left to signal;"
            f" it reads dead{continues}",
            resumable=resumable,
        )
    killed = ["its worker"] if worker_killed else []
    if commands:
        killed.append(f"{commands} background command{'' if commands == 1 else 's'}")
    return StopOutcome(
        rid,
        True,
        "killed",
        f"{rid} did not answer within {wait_s:g}s: {' and '.join(killed)} killed{continues}",
        resumable=resumable,
    )


def _not_live_state(session_dir: pathlib.Path) -> str:
    """Return the phrase for a session that is not running."""
    summary = listing.summarize_session_dir(session_dir)
    if summary.status == "parked":
        return "is parked and has not started"
    if session_status.produced_result(summary.status):
        return f"is already {summary.status}"
    return f"is not running ({summary.status})"


def _live_children(session_dir: pathlib.Path) -> dict[pathlib.Path, process.WorkerIdentity]:
    """Return each live descendant with the identity captured before the liveness test."""
    return {
        child: worker
        for child in lineage.descendants_of(session_dir)
        if (worker := process.read_live_worker_identity(child)) and listing.session_is_live(child)
    }


def _ended_within(
    session_dir: pathlib.Path, worker: process.WorkerIdentity | None, wait_s: float
) -> bool:
    """Return whether the run ended, or its worker changed, within the wait."""
    deadline = time.monotonic() + wait_s
    while listing.session_is_live(session_dir):
        if process.read_live_worker_identity(session_dir) != worker:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(_POLL_S)
    return True


def _kill(
    session_dir: pathlib.Path, worker: process.WorkerIdentity | None, grace_s: float
) -> tuple[bool, int]:
    """SIGTERM the live worker and its host-side background commands, then SIGKILL the rest.

    Never this process: a front-end that is the worker stops through the request alone.

    Args:
        session_dir: The session being stopped.
        worker: The worker's identity, when one was read.
        grace_s: SIGTERM to SIGKILL.

    Returns:
        Whether the worker was signalled, and how many commands were.
    """
    if worker is None or worker.shared:
        return False, 0
    me = os.getpid()
    signalled: list[process.ProcessIdentity] = []
    targets = [worker.process, *shells.shell_host_processes(session_dir / shells.SHELLS_DIR)]
    for identity in targets:
        if identity[0] == me or not process.process_is_alive(identity):
            continue
        if process.read_worker_identity(session_dir) != worker:
            break
        jail_sweep.signal_group(identity[0], signal.SIGTERM)
        signalled.append(identity)
    deadline = time.monotonic() + grace_s
    while (
        any(process.process_is_alive(identity) for identity in signalled)
        and time.monotonic() < deadline
        and process.read_worker_identity(session_dir) == worker
    ):
        time.sleep(_POLL_S)
    for identity in signalled:
        if (
            process.process_is_alive(identity)
            and process.read_worker_identity(session_dir) == worker
        ):
            jail_sweep.signal_group(identity[0], signal.SIGKILL)
    worker_live = worker.process in signalled
    return worker_live, len(signalled) - int(worker_live)
