# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The file bridge between the harness process and a front-end.

The harness emits a prompt event to logs.jsonl and polls `<session_dir>/approvals/<id>.answer`;
a front-end tails the log, shows the prompt, and writes the operator's literal choice
(`yes`, `no`, `session`, `session-deny`, `deny-unlisted`) to that file. With no live claim under
`<session_dir>/frontends/` the harness falls back to stdin. Files rather than a socket: the
log is already the cross-process contract, a front-end may crash without taking the harness
down, and every front-end mirrors the same files. An answer is staged whole, fsync'd and
hard linked into place, so a reader never consumes a torn file and the first answer stands.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import tempfile
import threading
import time
from collections.abc import Callable
from typing import Annotated

import pydantic

from agent6 import child_records, errors, portable, unicode_text
from agent6.sessions import manifest, process

# A page reload re-registers within seconds; without the grace one poll in that gap denies.
# 30s outlasts a reload while a gone front-end still fails over well before the answer timeout.
FRONTEND_DEAD_GRACE_S = 30.0


def contained(directory: pathlib.Path, filename: str, *, untrusted: str, what: str) -> pathlib.Path:
    """Return `<directory>/<filename>`, refusing a name that is not one plain file inside it.

    A prompt id comes from a web request and an approval scope from a tool name the model
    chose; a separator or `..` would walk out of the run, so containment is a check on the
    write primitive rather than a caller's manners.

    Args:
        directory: The bridge dir.
        filename: The file name built from the untrusted string.
        untrusted: The string from outside.
        what: What it names, for the message.

    Returns:
        The contained path.

    Raises:
        ValueError: The string is empty, holds a separator or NUL, or escapes the directory.
    """
    if not untrusted or "/" in untrusted or os.sep in untrusted or "\x00" in untrusted:
        raise ValueError(f"unsafe {what}: {untrusted!r}")
    target = directory / filename
    if not target.resolve().is_relative_to(directory.resolve()):
        raise ValueError(f"unsafe {what}: {untrusted!r}")
    return target


def answer_path(directory: pathlib.Path, answer_id: str) -> pathlib.Path:
    """Return the contained `<id>.answer` path.

    Args:
        directory: The bridge dir.
        answer_id: The prompt or question id.

    Returns:
        The path.

    Raises:
        ValueError: The id is not a plain file name.
    """
    return contained(directory, f"{answer_id}.answer", untrusted=answer_id, what="answer id")


def consume_answer(target: pathlib.Path) -> str | None:
    """Read and delete an answer file, so it is never re-read on a later prompt or resume.

    Args:
        target: The answer file.

    Returns:
        Its text, or None when absent.
    """
    try:
        txt = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    with contextlib.suppress(FileNotFoundError):
        target.unlink()
    return txt


def await_answer(
    target: pathlib.Path,
    live: pathlib.Path,
    *,
    timeout_s: float,
    poll_s: float,
    dead_grace_s: float,
    interrupted: Callable[[], bool] | None = None,
) -> str | None:
    """Poll for an answer file, consume it, and return its text.

    A final consume runs before a timeout or dead verdict, so an answer landing between the
    round's read and the verdict is honoured rather than denied with its file left on disk.

    Args:
        target: The answer file.
        live: The dir whose front-end claims gate the wait.
        timeout_s: The most to wait.
        poll_s: The poll interval.
        dead_grace_s: How long the front-end may stay dead before the wait ends.
        interrupted: Ends the wait without an answer.

    Returns:
        The text; None on a stop, a dead front-end past the grace, or the timeout.
    """
    deadline = time.monotonic() + timeout_s
    dead_since: float | None = None
    while time.monotonic() < deadline:
        if (txt := consume_answer(target)) is not None:
            return txt
        if interrupted is not None and interrupted():
            return None
        if process.frontend_is_live(live):
            dead_since = None
        else:
            now = time.monotonic()
            if dead_since is None:
                dead_since = now
            if now - dead_since >= dead_grace_s:
                break
        time.sleep(poll_s)
    return consume_answer(target)


def await_frontend_reply[T](
    session_dir: pathlib.Path,
    read_once: Callable[[], T | None],
    *,
    interrupted: Callable[[], bool] | None = None,
) -> T | None:
    """Block in the detach `wait` mode until an answer arrives or a stop ends the run.

    `read_once` is called even with no claim registered: a claim-less front-end (the web UI
    over HTTP) writes the same answer files, and the answer's existence is the proof. It
    paces itself through its dead grace; the sleep paces the no-claim loop.

    Args:
        session_dir: The session directory.
        read_once: One bounded read of the answer, None when none arrived.
        interrupted: Ends the wait without an answer.

    Returns:
        The reply; None on interruption.
    """
    while True:
        if interrupted is not None and interrupted():
            return None
        reply = read_once()
        if reply is not None:
            return reply
        if not process.frontend_is_live(session_dir):
            time.sleep(1.0)


ANSWERED_ELSEWHERE = "already answered from another surface"


def publish_answer(target: pathlib.Path, content: str) -> bool:
    """Publish an answer unless one is there already.

    Written whole to a staging file, fsync'd, hard linked into place, the directory fsync'd:
    a reader never sees a partial file, concurrent writers never share a name, and the entry
    survives a crash. The state dir's filesystem must support hard links.

    Args:
        target: The answer file.
        content: The answer.

    Returns:
        False when an answer was there already; the first stands.
    """
    fd, staged_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".staged", dir=target.parent
    )
    staged = pathlib.Path(staged_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(staged, target)
        except FileExistsError:
            return False
        portable.fsync_dir(target.parent)
        return True
    finally:
        staged.unlink(missing_ok=True)


STOP_REQUEST_FILE = "stop.request"
BACKGROUND_STOP_REQUEST_FILE = "background-stop.request"


class StopRequest(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Carry one stop across the worker boundary.

    Attributes:
        execution: The execution this stop addresses.
        now: Interrupt the turn instead of waiting for its end.
        by: What stopped a child, empty for a direct stop.
        live_children: The descendants counted by the stop command, None for a local stop.
    """

    execution: str = pydantic.Field(min_length=1)
    now: bool = False
    by: child_records.StoppedBy = ""
    live_children: tuple[str, ...] | None = None

    @property
    def live_notice(self) -> str:
        """Name the descendants counted by the stop command, even after they end."""
        return f"live at stop: {', '.join(self.live_children)}" if self.live_children else ""


class StopError(OSError):
    """A stop request could not be read or published."""


class DamagedStopError(StopError):
    """The saved stop request is malformed or unreadable; its text is the path and the reason."""

    @property
    def remedy(self) -> str:
        """The error with its fix, as `agent6 resume` and a run that met the record print it."""
        return f"{self}\nRemove the file, then resume."


def read_stop_request(session_dir: pathlib.Path) -> StopRequest | None:
    """Read the saved request, distinguishing absence from a broken record.

    Args:
        session_dir: The session directory.

    Returns:
        The saved request, or None when absent.

    Raises:
        DamagedStopError: The record is malformed or unreadable.
    """
    path = session_dir / STOP_REQUEST_FILE
    try:
        return StopRequest.model_validate_json(path.read_bytes(), strict=True)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise DamagedStopError(f"{path}: {exc}") from exc
    except pydantic.ValidationError as exc:
        raise DamagedStopError(f"{path}: {errors.validation_words(exc)}") from exc


def request_stop(
    session_dir: pathlib.Path,
    execution: str,
    *,
    now: bool = False,
    by: child_records.StoppedBy = "",
    live_children: tuple[str, ...] | None = None,
) -> StopRequest | None:
    """Publish one execution's strongest stop and first count under the same lock.

    Args:
        session_dir: The existing session directory.
        execution: The captured execution, known even before its worker registers.
        now: Interrupt the turn instead of waiting for its end.
        by: For a child, who requested the stop.
        live_children: The live descendants the stop message counts, if known.

    Returns:
        The published request, or None if a different worker took over.

    Raises:
        StopError: Locking, parsing or writing failed.
    """
    path = session_dir / STOP_REQUEST_FILE
    if not session_dir.is_dir():
        raise StopError(str(session_dir))
    try:
        with portable.locked_file(path) as held:
            if not held:
                raise StopError(str(path))
            worker = process.read_worker_identity(session_dir)
            if worker is not None and worker.execution != execution:
                return None
            pending = read_stop_request(session_dir)
            if pending is not None and pending.execution == execution:
                if pending.live_children is not None:
                    live_children = pending.live_children
                if pending.now or not now:
                    now, by = pending.now, pending.by
            request = StopRequest(execution=execution, now=now, by=by, live_children=live_children)
            portable.atomic_write(path, request.model_dump_json())
            return request
    except StopError:
        raise
    except OSError as exc:
        raise StopError(f"{path}: {exc}") from exc


def request_live_stop(
    session_dir: pathlib.Path, *, now: bool, by: child_records.StoppedBy = ""
) -> bool:
    """Request a stop only for the execution a live worker names.

    Args:
        session_dir: The session to stop.
        now: Interrupt the turn instead of waiting for its end.
        by: For a child, who requested the stop.

    Returns:
        Whether the request reached the session directory.

    Raises:
        StopError: Locking, parsing or writing failed.
    """
    worker = process.read_live_worker_identity(session_dir)
    return (
        worker is not None
        and worker.execution is not None
        and request_stop(session_dir, execution=worker.execution, now=now, by=by) is not None
    )


class StopReader:
    """Keep the strongest request seen by one execution across all its polling threads."""

    def __init__(self, session_dir: pathlib.Path | None, execution: str) -> None:
        self.directory = session_dir
        self.execution = execution
        self._lock = threading.Lock()
        self._seen: StopRequest | None = None

    def __call__(self) -> StopRequest | None:
        """Return the strongest matching request seen, or None until one arrives."""
        if self.directory is None:
            return None
        with self._lock:
            if self._seen is None or not self._seen.now:
                request = read_stop_request(self.directory)
                if request is not None and request.execution == self.execution:
                    self._seen = request
            return self._seen

    def interrupted(self) -> bool:
        """Return whether a stop of either urgency ends an operator wait."""
        return self() is not None


def worker_stop(session_dir: pathlib.Path) -> StopReader:
    """Return a reader bound to the worker at the start of a prompt or status read."""
    worker = process.read_live_worker_identity(session_dir)
    if worker is None:
        return StopReader(session_dir, "")
    if worker.execution is None:
        return StopReader(None, "")
    return StopReader(session_dir, worker.execution)


class TerminalWaitStop:
    """End a terminal's wait on a stop, holding a damaged record until the terminal is restored.

    Raised inside the wait, the error would leave the prompt's rows on the screen, and a prompt
    that reads an `OSError` as a terminal that went away would swallow it.
    """

    def __init__(self, session_dir: pathlib.Path) -> None:
        self._stop = worker_stop(session_dir)
        self._damaged: DamagedStopError | None = None

    def __call__(self) -> bool:
        """Return whether a stop of either urgency, or a damaged record of one, ends the wait."""
        try:
            return self._stop.interrupted()
        except DamagedStopError as exc:
            self._damaged = exc
            return True

    def check(self) -> None:
        """Raise the damaged record that ended the wait, once the terminal is the caller's again.

        Raises:
            DamagedStopError: The wait met a damaged record.
        """
        if self._damaged is not None:
            raise self._damaged


_FOREGROUND = "foreground.json"


class ForegroundCommand(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Pair the active wait and its one hand-back request in the same record."""

    execution: str = pydantic.Field(min_length=1)
    call_id: int = pydantic.Field(gt=0)
    requested: bool = False

    @property
    def target(self) -> str:
        """Name this call across executions, even when the call numbers restart."""
        return f"{self.execution}:{self.call_id}"

    def publish(self, directory: pathlib.Path) -> None:
        """Open the wait only once the worker has permission to run the command.

        Args:
            directory: The session directory.

        Raises:
            StopError: The worker could not lock the record.
        """
        path = directory / _FOREGROUND
        with portable.locked_file(path) as held:
            if not held:
                raise StopError(str(path))
            portable.atomic_write(path, self.model_dump_json())

    def pending(self, directory: pathlib.Path) -> bool:
        """Return whether the request addresses this wait."""
        record = _foreground(directory)
        return record is not None and record.requested and record.target == self.target

    def withdraw(self, directory: pathlib.Path) -> bool:
        """Remove this wait and any request racing its answer.

        Args:
            directory: The session directory.

        Returns:
            Whether the operator requested this hand-back before the wait closed.

        Raises:
            StopError: The worker could not lock the record.
        """
        path = directory / _FOREGROUND
        with portable.locked_file(path) as held:
            if not held:
                raise StopError(str(path))
            record = _foreground(directory)
            if record is not None and record.target == self.target:
                path.unlink(missing_ok=True)
                return record.requested
            return False


def _foreground(directory: pathlib.Path) -> ForegroundCommand | None:
    """Return None for an unreadable wait without interrupting a launcher frame."""
    try:
        return ForegroundCommand.model_validate_json(
            (directory / _FOREGROUND).read_bytes(), strict=True
        )
    except (OSError, pydantic.ValidationError):
        return None


def _eligible(directory: pathlib.Path) -> ForegroundCommand | None:
    record = _foreground(directory)
    if record is None or record.requested:
        return None
    worker = process.read_live_worker_identity(directory)
    return record if worker and worker.execution == record.execution else None


def foreground_target(directory: pathlib.Path) -> str | None:
    """Return the call the live worker can hand back, or None."""
    record = _eligible(directory)
    return record.target if record else None


def request_background(directory: pathlib.Path, target: str) -> bool:
    """Request hand-back only while the worker still waits on the displayed call.

    Args:
        directory: The session directory.
        target: The execution and call the operator chose.

    Returns:
        Whether the worker's active wait took the request.

    Raises:
        StopError: The request could not be written.
    """
    path = directory / _FOREGROUND
    if not directory.is_dir():
        return False
    try:
        with portable.locked_file(path) as held:
            record = _eligible(directory)
            if not held or record is None or record.target != target:
                return False
            requested = record.model_copy(update={"requested": True})
            portable.atomic_write(path, requested.model_dump_json())
            return True
    except OSError as exc:
        raise StopError(f"{path}: {exc}") from exc


# A command's `bg<N>`, or a child's `<parent>-<group>-l<N>`.
_BACKGROUND_ID = r"^(bg[0-9]+|[^/]+-l[0-9]+)$"


class _BackgroundStops(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Bind pending commands and queued children to the worker that owns them, across a crash."""

    execution: str = pydantic.Field(min_length=1)
    ids: frozenset[Annotated[str, pydantic.Field(pattern=_BACKGROUND_ID)]]


def read_background_stops(session_dir: pathlib.Path) -> frozenset[str]:
    """Return the ids whose stop the current execution has not taken, empty without a request.

    Args:
        session_dir: The attached session.

    Returns:
        The pending commands' and children's ids; `shells.seq_of` is 0 for a child's.

    Raises:
        StopError: The record is malformed or unreadable.
    """
    path = session_dir / BACKGROUND_STOP_REQUEST_FILE
    try:
        record = _BackgroundStops.model_validate_json(path.read_bytes(), strict=True)
    except FileNotFoundError:
        return frozenset()
    except OSError as exc:
        raise StopError(f"{path}: {exc}") from exc
    except pydantic.ValidationError as exc:
        raise StopError(f"{path}: {errors.validation_words(exc)}") from exc
    worker = process.read_worker_identity(session_dir)
    return record.ids if worker and worker.execution == record.execution else frozenset()


def _update_background_stops(session_dir: pathlib.Path, background_id: str, *, add: bool) -> bool:
    """Return whether the live worker's set was updated under the file lock.

    Args:
        session_dir: The attached session.
        background_id: The command's or the child's id to add or discard.
        add: Add the id rather than discarding it.

    Returns:
        False when no live worker names an execution.

    Raises:
        StopError: Locking, parsing or writing failed.
    """
    path = session_dir / BACKGROUND_STOP_REQUEST_FILE
    if not session_dir.is_dir():
        return False
    try:
        with portable.locked_file(path) as held:
            if not held:
                raise StopError(str(path))
            worker = process.read_live_worker_identity(session_dir)
            if worker is None or not worker.execution:
                return False
            pending = read_background_stops(session_dir)
            ids = pending | {background_id} if add else pending - {background_id}
            if ids:
                record = _BackgroundStops(execution=worker.execution, ids=ids)
                portable.atomic_write(path, record.model_dump_json())
            else:
                path.unlink(missing_ok=True)
            return True
    except StopError:
        raise
    except OSError as exc:
        raise StopError(f"{path}: {exc}") from exc
    except pydantic.ValidationError as exc:
        raise StopError(f"{path}: {errors.validation_words(exc)}") from exc


def request_background_stop(session_dir: pathlib.Path, background_id: str) -> bool:
    """Return whether the request reached a live execution."""
    return _update_background_stops(session_dir, background_id, add=True)


def discard_background_stop(session_dir: pathlib.Path, background_id: str) -> None:
    """Remove one handled id without losing requests that arrived during the stop."""
    _update_background_stops(session_dir, background_id, add=False)


def drop_background_stops(session_dir: pathlib.Path) -> None:
    """Remove every command and child request at execution end.

    Args:
        session_dir: The session whose execution is ending.

    Raises:
        StopError: The record could not be locked or removed.
    """
    path = session_dir / BACKGROUND_STOP_REQUEST_FILE
    if not path.exists():
        return
    with portable.locked_file(path) as held:
        if not held:
            raise StopError(str(path))
        path.unlink(missing_ok=True)


CLEAR_REQUEST_FILE = "clear.request"
COMPACT_REQUEST_FILE = "compact.request"


def context_refusal(session_dir: pathlib.Path, command: str) -> str:
    """Return why the session cannot accept a manual context request, or an empty string."""
    try:
        if manifest.read_manifest(session_dir).parallel is not None:
            return f"/{command} is not available in a child session"
    except manifest.ManifestError as exc:
        return f"cannot {command} context: {exc}"
    return ""


def request_clear(session_dir: pathlib.Path) -> bool:
    """Return whether the context clear marker reached the session."""
    try:
        (session_dir / CLEAR_REQUEST_FILE).touch()
    except OSError:
        return False
    return True


def clear_requested(session_dir: pathlib.Path) -> bool:
    """Return whether a clear is pending without consuming it during a turn."""
    return (session_dir / CLEAR_REQUEST_FILE).is_file() and not context_refusal(
        session_dir, "clear"
    )


def take_clear_request(
    session_dir: pathlib.Path, *, refuse: Callable[[str], None] | None = None
) -> bool:
    """Return whether the worker may clear its history after consuming the marker."""
    try:
        (session_dir / CLEAR_REQUEST_FILE).unlink()
    except FileNotFoundError:
        return False
    if reason := context_refusal(session_dir, "clear"):
        if refuse is not None:
            refuse(reason)
        return False
    return True


def request_compact(session_dir: pathlib.Path, focus: str = "") -> bool:
    """Drop the compaction marker the session honors at its next boundary.

    Published atomically: the run polls every boundary, and a plain write would expose a
    partial focus for it to consume as the real one.

    Args:
        session_dir: The session directory.
        focus: The summary focus from `/compact <focus>`; "" is a plain compact.

    Returns:
        Whether the marker landed; a failed write neither raises into a front-end action nor
        reads as a request nothing will honor.
    """
    try:
        portable.atomic_write(session_dir / COMPACT_REQUEST_FILE, unicode_text.valid_unicode(focus))
    except OSError:
        return False
    return True


def read_compact_request(
    session_dir: pathlib.Path, *, refuse: Callable[[str], None] | None = None
) -> str | None:
    """Return the pending compact request's focus.

    Args:
        session_dir: The session directory.
        refuse: Report a marker the worker cannot honor.

    Returns:
        The focus, "" for a plain compact; None when no request is pending.
    """
    try:
        focus = (session_dir / COMPACT_REQUEST_FILE).read_text(encoding="utf-8")
    except OSError:
        return None
    if reason := context_refusal(session_dir, "compact"):
        clear_compact_request(session_dir)
        if refuse is not None:
            refuse(reason)
        return None
    return focus


def clear_compact_request(session_dir: pathlib.Path) -> None:
    """Drop a compact request.

    Args:
        session_dir: The session directory.
    """
    with contextlib.suppress(FileNotFoundError):
        (session_dir / COMPACT_REQUEST_FILE).unlink()
