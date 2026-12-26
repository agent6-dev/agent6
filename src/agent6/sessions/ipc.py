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
from collections.abc import Callable, Collection
from typing import Annotated

import pydantic

from agent6 import child_records, operator_input, paths, portable, unicode_text
from agent6.sessions import manifest, process

APPROVAL_DIR_NAME = "approvals"
QUESTION_DIR_NAME = "questions"
DRAFT_SUFFIX = ".draft"
STEER_ANSWER_FILE = "steer.answer"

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


# File timestamps trail `time.time()` by up to one kernel tick (4 ms at HZ=250).
TIMESTAMP_SLACK_S = 0.01


def clear_pending_answers(
    session_dir: pathlib.Path,
    *,
    started_at: float,
    keep_questions: Collection[str] = (),
    keep_steer: bool = False,
) -> None:
    """Drop the bridge state an execution inherits, at its start; best-effort.

    The `*.answer` files, the question drafts, the steer answer and marker (a phantom prompt
    no front-end answers), and the compact and clear markers go; only files
    older than the start, less `TIMESTAMP_SLACK_S`: one written since belongs to the execution
    that is starting. The answer and the draft of a question still pending in the journal stay:
    the new execution delivers the answer. `keep_steer` preserves an unread instruction, not a
    control verb.
    Front-end claims need no sweep: `frontend_is_live` prunes dead
    ones, and a live watcher's must survive so its modals stay wired up.

    Args:
        session_dir: The session directory.
        started_at: This execution's start as `time.time()`; ACP passes its turn's start,
            a machine's crash recovery passes now.
        keep_questions: The ids of the questions still pending.
        keep_steer: Preserve an unread steer after setup failed before the loop started.
    """
    answer_dirs = (session_dir / APPROVAL_DIR_NAME, session_dir / QUESTION_DIR_NAME)
    markers = (COMPACT_REQUEST_FILE, CLEAR_REQUEST_FILE)
    if keep_steer:
        try:
            answer = (session_dir / STEER_ANSWER_FILE).read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            answer = ""
        keep_steer = bool(answer) and answer.lower() not in STEER_VERBS
    if not keep_steer:
        markers += (
            STEER_ANSWER_FILE,
            STEER_IMAGES_FILE,
            STEER_MESSAGE_ID_FILE,
            STEER_REQUEST_FILE,
        )
    answers = (
        f
        for d in answer_dirs
        for f in (*d.glob("*.answer"), *d.glob(f"*{DRAFT_SUFFIX}"))
        if not (d.name == QUESTION_DIR_NAME and f.stem in keep_questions)
    )
    for path in (*answers, *(session_dir / name for name in markers)):
        with contextlib.suppress(OSError):
            if path.stat().st_mtime < started_at - TIMESTAMP_SLACK_S:
                path.unlink()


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


# The steer bridge: one slot the loop reads at its boundary ("" continues, a verb acts, anything
# else is an instruction), and behind it an ordered inbox the worker promotes one entry at a time.

STEERS_DIR_NAME = "steers"
# The steer words the loop acts on instead of injecting; a verb preempts a queued instruction.
STEER_VERBS: frozenset[str] = frozenset({"exit", "/undo", "detach"})


class QueuedSteer(pydantic.BaseModel, frozen=True, extra="forbid"):
    """One instruction waiting behind the steer in flight.

    Attributes:
        text: The instruction.
        now: Whether it interrupts the in-flight call once it is the one in the slot.
        findings: The review findings a Fix steer carries, re-checked before delivery.
        images: The images the operator sent with the instruction, stored in the session's
            attachments.
        message_id: The id the front-end that took the instruction gave it, or empty.
    """

    text: str
    now: bool = False
    findings: tuple[str, ...] = ()
    images: tuple[operator_input.ImageRef, ...] = ()
    message_id: str = ""


# The images of the steer in the slot; the worker writes it when it promotes their entry.
STEER_IMAGES_FILE = "steer.images"
# The message id of the steer in the slot, written the same way.
STEER_MESSAGE_ID_FILE = "steer.message_id"
# A parked task and its resume steer can both carry images and message ids.
LAUNCH_INPUT_FILE = "launch.input"
LAUNCH_STEER_FILE = "launch.steer"
_IMAGE_REFS = pydantic.TypeAdapter(tuple[operator_input.ImageRef, ...])


def take_steer_images(session_dir: pathlib.Path) -> tuple[operator_input.ImageRef, ...]:
    """Consume the images of the steer just read from the slot.

    Args:
        session_dir: The session directory.

    Returns:
        The references, in the order the operator gave them; none for a steer without images
        or an unreadable record.
    """
    raw = consume_answer(session_dir / STEER_IMAGES_FILE)
    if raw is None:
        return ()
    try:
        return _IMAGE_REFS.validate_json(raw)
    except pydantic.ValidationError:
        return ()


def write_launch_input(
    session_dir: pathlib.Path, message: operator_input.OperatorInput, *, follow_up: bool = False
) -> None:
    """Record the operator message the next execution starts from, before it is launched.

    The words travel as the task or the `--steer` text. The record carries its images and id.

    Args:
        session_dir: The session directory, reserved by the front-end for a new session.
        message: The message, its images already stored in the session's attachments.
        follow_up: Write the resume steer rather than the task.

    Raises:
        OSError: The record cannot be written.
    """
    paths.mkdir_for_real_user(session_dir)
    name = LAUNCH_STEER_FILE if follow_up else LAUNCH_INPUT_FILE
    portable.atomic_write(session_dir / name, message.model_dump_json())


def take_launch_input(
    session_dir: pathlib.Path, words: str, *, follow_up: bool = False
) -> operator_input.OperatorInput:
    """Consume the launch record and return it when it is this execution's message.

    Args:
        session_dir: The session directory.
        words: The task or the resume steer as the operator gave it.
        follow_up: Take the resume steer rather than the task.

    Returns:
        The recorded message whose text is `words`, with its images and its id; an empty
        message without a record, for an unreadable one, or for one left by a launch that
        never started.
    """
    name = LAUNCH_STEER_FILE if follow_up else LAUNCH_INPUT_FILE
    raw = consume_answer(session_dir / name)
    if raw is None:
        return operator_input.OperatorInput()
    try:
        message = operator_input.OperatorInput.model_validate_json(raw)
    except pydantic.ValidationError:
        return operator_input.OperatorInput()
    return message if message.text == words else operator_input.OperatorInput()


def take_steer_message_id(session_dir: pathlib.Path) -> str:
    """Consume the message id of the steer just read from the slot.

    Args:
        session_dir: The session directory.

    Returns:
        The id its front-end gave the steer; "" for a steer without one.
    """
    return consume_answer(session_dir / STEER_MESSAGE_ID_FILE) or ""


def write_steer_answer(session_dir: pathlib.Path, answer: str) -> None:
    """Write the steer answer, from a front-end.

    Args:
        session_dir: The session directory.
        answer: "" to continue, else the instruction.
    """
    portable.atomic_write(session_dir / STEER_ANSWER_FILE, answer)


def clear_steer_answer(session_dir: pathlib.Path) -> None:
    """Drop a steer answer, and the images and the message id that came with it.

    Args:
        session_dir: The session directory.
    """
    for name in (STEER_ANSWER_FILE, STEER_IMAGES_FILE, STEER_MESSAGE_ID_FILE):
        with contextlib.suppress(FileNotFoundError):
            (session_dir / name).unlink()


def take_steer_answer(session_dir: pathlib.Path) -> str | None:
    """Consume a steer answer already on disk, so the tty prompt asks nothing it was told.

    Args:
        session_dir: The session directory.

    Returns:
        The answer (a `resume --steer` seed, an early front-end answer), or None.
    """
    return consume_answer(session_dir / STEER_ANSWER_FILE)


def steer_answer_written(session_dir: pathlib.Path) -> bool:
    """Return whether a steer answer is on disk; a peek, nothing consumed.

    The pause menu polls it, so a steer from a front-end ends the menu.

    Args:
        session_dir: The session directory.

    Returns:
        True when the answer file exists.
    """
    return (session_dir / STEER_ANSWER_FILE).exists()


# A front-end's steer request; decoupled from signals so a watcher process can make one.
STEER_REQUEST_FILE = "steer.request"


def request_steer(session_dir: pathlib.Path, *, now: bool = False) -> bool:
    """Drop the steer marker the session polls at its next boundary.

    Args:
        session_dir: The session directory.
        now: Write the urgency into the marker, so the loop aborts the in-flight model call.

    Returns:
        Whether the marker landed.
    """
    try:
        portable.atomic_write(session_dir / STEER_REQUEST_FILE, "now" if now else "")
    except OSError:
        return False
    return True


def steer_request_pending(session_dir: pathlib.Path) -> bool:
    """Return whether a steer request is pending.

    Args:
        session_dir: The session directory.

    Returns:
        True when the marker exists.
    """
    return (session_dir / STEER_REQUEST_FILE).exists()


def steer_interrupt_pending(session_dir: pathlib.Path) -> bool:
    """Return whether a pending steer carries the `now` urgency.

    Only this aborts an in-flight model call; a plain steer waits for the boundary, since
    aborting wastes the streamed tokens and the step's partial work.

    Args:
        session_dir: The session directory.

    Returns:
        True when the marker reads `now`.
    """
    try:
        return (session_dir / STEER_REQUEST_FILE).read_text(encoding="utf-8").strip() == "now"
    except OSError:
        return False


def submit_steer(
    session_dir: pathlib.Path,
    text: str,
    *,
    now: bool = False,
    findings: tuple[str, ...] = (),
    images: tuple[operator_input.ImageRef, ...] = (),
    message_id: str = "",
) -> bool:
    """Queue a steer: into the slot when it is free, else behind the one in flight.

    The loop finds the slot's answer the moment it notices the request and never waits on a
    modal; the worker promotes the inbox's oldest entry when the slot clears. A verb
    (`exit`, `/undo`, `detach`) takes the slot whatever it holds; an urgent steer
    takes it too, and the instruction it displaces moves to the head of the inbox. A steer
    with images or a message id always enters the inbox, since only the worker pairs the
    slot with them. Ordinary instructions join any waiting entries at the tail.

    Args:
        session_dir: The session directory.
        text: The instruction.
        now: Abort the in-flight model call to take it.
        findings: The review findings a Fix steer carries.
        images: The images sent with the instruction, stored in the session's attachments.
        message_id: The id the front-end gave the instruction, journaled with it.

    Returns:
        Whether the steer landed, in the slot or the inbox.
    """
    answer = session_dir / STEER_ANSWER_FILE
    text = unicode_text.valid_unicode(text)
    try:
        if text.strip().lower() == "abort":
            return request_live_stop(session_dir, now=True)
        if images or message_id:
            entry = QueuedSteer(
                text=text, now=now, findings=findings, images=images, message_id=message_id
            )
            return queue_steer(session_dir, entry)
        if text.strip().lower() in STEER_VERBS:
            write_steer_answer(session_dir, text)
        elif now and steer_request_pending(session_dir):
            if not _displace_slot(session_dir):
                return False
            write_steer_answer(session_dir, text)
        elif (
            steer_request_pending(session_dir)
            or (not now and any((session_dir / STEERS_DIR_NAME).glob("*.steer")))
            or not publish_answer(answer, text)
        ):
            return queue_steer(session_dir, QueuedSteer(text=text, now=now, findings=findings))
    except OSError:
        return False
    sent = request_steer(session_dir, now=now)
    if not sent:
        clear_steer_answer(session_dir)
    return sent


def queue_steer(session_dir: pathlib.Path, entry: QueuedSteer) -> bool:
    """Append an entry to the steer inbox; the file name carries the clock, so order holds.

    Args:
        session_dir: The session directory.
        entry: The steer.

    Returns:
        Whether the entry landed.
    """
    directory = session_dir / STEERS_DIR_NAME
    try:
        paths.mkdir_for_real_user(directory)
        portable.atomic_write(
            directory / f"{time.time_ns():020d}-{os.getpid()}.steer", entry.model_dump_json()
        )
    except OSError:
        return False
    return True


def _queue_steer_first(session_dir: pathlib.Path, entry: QueuedSteer) -> bool:
    """Put an entry at the head of the inbox: its name sorts before every entry there.

    Args:
        session_dir: The session directory.
        entry: The steer displaced from the slot.

    Returns:
        Whether the entry landed.
    """
    directory = session_dir / STEERS_DIR_NAME
    try:
        paths.mkdir_for_real_user(directory)
        names = sorted(p.name for p in directory.glob("*.steer"))
        first = int(names[0].split("-", 1)[0]) if names else time.time_ns()
        portable.atomic_write(
            directory / f"{max(first - 1, 0):020d}-{os.getpid()}.steer", entry.model_dump_json()
        )
    except (OSError, ValueError):
        return False
    return True


def _displace_slot(session_dir: pathlib.Path) -> bool:
    """Move the slot's answer to the head of the inbox, with its urgency, images and id.

    Args:
        session_dir: The session directory.

    Returns:
        Whether the slot holds no answer: none was there, or it moved.
    """
    displaced = consume_answer(session_dir / STEER_ANSWER_FILE)
    return displaced is None or _queue_steer_first(
        session_dir,
        QueuedSteer(
            text=displaced,
            now=steer_interrupt_pending(session_dir),
            images=take_steer_images(session_dir),
            message_id=take_steer_message_id(session_dir),
        ),
    )


def demote_steer(session_dir: pathlib.Path) -> None:
    """Move the instruction in the slot back to the inbox's head; best-effort.

    The next start's stale-state clear drops the slot and leaves the inbox. A refused
    start keeps unread instructions there in order. A verb stays in the slot because it
    addressed that worker.

    Args:
        session_dir: The session directory.
    """
    try:
        text = (session_dir / STEER_ANSWER_FILE).read_text(encoding="utf-8")
    except (OSError, ValueError):  # no answer in the slot, or an unreadable one
        return
    if text.strip().lower() not in STEER_VERBS and _displace_slot(session_dir):
        clear_steer_request(session_dir)


def queued_steer_files(session_dir: pathlib.Path) -> list[tuple[pathlib.Path, QueuedSteer]]:
    """Return the inbox's entries with their files, oldest first; an unreadable one is dropped.

    Args:
        session_dir: The session directory.

    Returns:
        The entries in delivery order.
    """
    directory = session_dir / STEERS_DIR_NAME
    if not directory.is_dir():
        return []
    out: list[tuple[pathlib.Path, QueuedSteer]] = []
    for path in sorted(directory.glob("*.steer")):
        try:
            out.append((path, QueuedSteer.model_validate_json(path.read_text(encoding="utf-8"))))
        except (OSError, pydantic.ValidationError):
            with contextlib.suppress(OSError):
                path.unlink()
    return out


def queued_steers(session_dir: pathlib.Path) -> tuple[QueuedSteer, ...]:
    """Return the steers waiting behind the one in flight, oldest first.

    Args:
        session_dir: The session directory.

    Returns:
        The inbox's entries.
    """
    return tuple(entry for _, entry in queued_steer_files(session_dir))


def promote_queued_steer(session_dir: pathlib.Path) -> bool:
    """Move the inbox's oldest entry into a free slot; the worker calls this before it polls.

    Args:
        session_dir: The session directory.

    Returns:
        Whether an entry moved into the slot.
    """
    if steer_request_pending(session_dir):
        return False
    for path, entry in queued_steer_files(session_dir):
        with contextlib.suppress(OSError):
            path.unlink()
        try:
            if entry.images:
                portable.atomic_write(
                    session_dir / STEER_IMAGES_FILE, _IMAGE_REFS.dump_json(entry.images)
                )
            if entry.message_id:
                portable.atomic_write(session_dir / STEER_MESSAGE_ID_FILE, entry.message_id)
            write_steer_answer(session_dir, entry.text)
        except OSError:
            return False
        if request_steer(session_dir, now=entry.now):
            return True
        clear_steer_answer(session_dir)
        return False
    return False


def clear_steer_request(session_dir: pathlib.Path) -> None:
    """Drop a steer request.

    Args:
        session_dir: The session directory.
    """
    with contextlib.suppress(FileNotFoundError):
        (session_dir / STEER_REQUEST_FILE).unlink()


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


def read_stop_request(session_dir: pathlib.Path) -> StopRequest | None:
    """Read the saved request, distinguishing absence from a broken record.

    Args:
        session_dir: The session directory.

    Returns:
        The saved request, or None when absent.

    Raises:
        StopError: The record is malformed or unreadable.
    """
    path = session_dir / STOP_REQUEST_FILE
    try:
        return StopRequest.model_validate_json(path.read_bytes(), strict=True)
    except FileNotFoundError:
        return None
    except (OSError, pydantic.ValidationError) as exc:
        raise StopError(f"{path}: {exc}") from exc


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


class _BackgroundStops(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Bind pending commands to the worker that owns them, even across a crash."""

    execution: str = pydantic.Field(min_length=1)
    ids: frozenset[Annotated[str, pydantic.Field(pattern=r"^bg[0-9]+$")]]


def read_background_stops(session_dir: pathlib.Path) -> frozenset[str]:
    """Return the command ids requested for the current execution, empty without a request.

    Args:
        session_dir: The attached session.

    Returns:
        The pending ids.

    Raises:
        StopError: The record is malformed or unreadable.
    """
    path = session_dir / BACKGROUND_STOP_REQUEST_FILE
    try:
        record = _BackgroundStops.model_validate_json(path.read_bytes(), strict=True)
    except FileNotFoundError:
        return frozenset()
    except (OSError, pydantic.ValidationError) as exc:
        raise StopError(f"{path}: {exc}") from exc
    worker = process.read_worker_identity(session_dir)
    return record.ids if worker and worker.execution == record.execution else frozenset()


def _update_background_stops(session_dir: pathlib.Path, shell_id: str, *, add: bool) -> bool:
    """Return whether the live worker's set was updated under the file lock.

    Args:
        session_dir: The attached session.
        shell_id: The id to add or discard.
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
            ids = pending | {shell_id} if add else pending - {shell_id}
            if ids:
                record = _BackgroundStops(execution=worker.execution, ids=ids)
                portable.atomic_write(path, record.model_dump_json())
            else:
                path.unlink(missing_ok=True)
            return True
    except StopError:
        raise
    except (OSError, pydantic.ValidationError) as exc:
        raise StopError(f"{path}: {exc}") from exc


def request_background_stop(session_dir: pathlib.Path, shell_id: str) -> bool:
    """Return whether the request reached a live execution."""
    return _update_background_stops(session_dir, shell_id, add=True)


def discard_background_stop(session_dir: pathlib.Path, shell_id: str) -> None:
    """Remove one handled id without losing requests that arrived during the stop."""
    _update_background_stops(session_dir, shell_id, add=False)


def drop_background_stops(session_dir: pathlib.Path) -> None:
    """Remove all command requests at execution end.

    Args:
        session_dir: The session whose commands are ending.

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


def read_steer_answer(
    session_dir: pathlib.Path,
    *,
    live_dir: pathlib.Path | None = None,
    interrupted: Callable[[], bool] | None = None,
) -> str | None:
    """Wait for the steer answer while a front-end is live, from the harness.

    Args:
        session_dir: The session directory.
        interrupted: Ends the wait without an answer.
        live_dir: The dir the liveness gate probes, as in `ipc_approvals.read_answer`.

    Returns:
        The answer, consumed; None after ten minutes, on a stop, or once the front-end has
        stayed dead past `FRONTEND_DEAD_GRACE_S`.
    """
    return await_answer(
        session_dir / STEER_ANSWER_FILE,
        live_dir or session_dir,
        interrupted=interrupted or worker_stop(session_dir).interrupted,
        timeout_s=600.0,
        poll_s=0.2,
        dead_grace_s=FRONTEND_DEAD_GRACE_S,
    )
