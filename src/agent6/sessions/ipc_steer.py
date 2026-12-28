# SPDX-License-Identifier: Apache-2.0
"""The steer bridge queues operator instructions and clears stale answers at startup."""

from __future__ import annotations

import contextlib
import os
import pathlib
import time
from collections.abc import Callable, Collection

import pydantic

from agent6 import operator_input, paths, portable, unicode_text
from agent6.sessions import ipc, ipc_approvals, ipc_questions

STEER_ANSWER_FILE = "steer.answer"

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
        keep_steer: Preserve an unread instruction on resume.
    """
    answer_dirs = (
        session_dir / ipc_approvals.APPROVAL_DIR_NAME,
        session_dir / ipc_questions.QUESTION_DIR_NAME,
    )
    markers = (ipc.COMPACT_REQUEST_FILE, ipc.CLEAR_REQUEST_FILE)
    if not (keep_steer and slot_instruction(session_dir)):
        markers += (
            STEER_ANSWER_FILE,
            STEER_IMAGES_FILE,
            STEER_MESSAGE_ID_FILE,
            STEER_REQUEST_FILE,
        )
    answers = (
        f
        for d in answer_dirs
        for f in (*d.glob("*.answer"), *d.glob(f"*{ipc_questions.DRAFT_SUFFIX}"))
        if not (d.name == ipc_questions.QUESTION_DIR_NAME and f.stem in keep_questions)
    )
    for path in (*answers, *(session_dir / name for name in markers)):
        with contextlib.suppress(OSError):
            if path.stat().st_mtime < started_at - TIMESTAMP_SLACK_S:
                path.unlink()


# The steer bridge: one slot the loop reads at its boundary ("" continues, a verb acts, anything
# else is an instruction), and behind it an ordered inbox the worker promotes one entry at a time.

STEERS_DIR_NAME = "steers"
# The steer words the loop acts on instead of injecting; a verb preempts a queued instruction.
STEER_VERBS: frozenset[str] = frozenset({"exit", "/undo", "detach"})


class QueuedSteer(pydantic.BaseModel, frozen=True, extra="forbid"):
    """One instruction waiting behind the steer in flight.

    Attributes:
        text: The instruction.
        now: Whether it interrupts the in-flight model call or moves the running command to the
            background once it is the one in the slot.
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
IMAGE_REFS = pydantic.TypeAdapter(tuple[operator_input.ImageRef, ...])


def take_steer_images(session_dir: pathlib.Path) -> tuple[operator_input.ImageRef, ...]:
    """Consume the images of the steer just read from the slot.

    Args:
        session_dir: The session directory.

    Returns:
        The references, in the order the operator gave them; none for a steer without images
        or an unreadable record.
    """
    raw = ipc.consume_answer(session_dir / STEER_IMAGES_FILE)
    if raw is None:
        return ()
    try:
        return IMAGE_REFS.validate_json(raw)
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
    raw = ipc.consume_answer(session_dir / name)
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
    return ipc.consume_answer(session_dir / STEER_MESSAGE_ID_FILE) or ""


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
    return ipc.consume_answer(session_dir / STEER_ANSWER_FILE)


def steer_answer_written(session_dir: pathlib.Path) -> bool:
    """Return whether a steer answer is on disk; a peek, nothing consumed.

    Args:
        session_dir: The session directory.

    Returns:
        True when the answer file exists.
    """
    return (session_dir / STEER_ANSWER_FILE).exists()


def peek_steer_answer(session_dir: pathlib.Path) -> str | None:
    """Read the steer answer on disk and leave it there.

    The pause menu polls it, so a steer from a front-end ends the menu.

    Args:
        session_dir: The session directory.

    Returns:
        The answer, or None when the slot holds none.
    """
    try:
        return (session_dir / STEER_ANSWER_FILE).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None


# A front-end's steer request; decoupled from signals so a watcher process can make one.
STEER_REQUEST_FILE = "steer.request"


def request_steer(session_dir: pathlib.Path, *, now: bool = False) -> bool:
    """Drop the steer marker the session polls at its next boundary.

    Args:
        session_dir: The session directory.
        now: Write the urgency into the marker: it aborts the in-flight model call, or moves
            the running command to the background.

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


def slot_instruction(session_dir: pathlib.Path) -> str:
    """Read the waiting instruction without consuming it.

    Args:
        session_dir: The session directory.

    Returns:
        The stripped text, or "" for a missing request, a blank or unreadable answer or a verb.
    """
    if not steer_request_pending(session_dir):
        return ""
    try:
        text = (session_dir / STEER_ANSWER_FILE).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return ""
    return "" if text.lower() in STEER_VERBS else text


def steer_interrupt_pending(session_dir: pathlib.Path) -> bool:
    """Return whether a pending steer carries the `now` urgency.

    Only this aborts an in-flight model call; a plain steer waits for the boundary, since
    aborting wastes the streamed tokens and the step's partial work. With an instruction in
    the slot, it also moves the running command to the background.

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
        now: Abort the in-flight model call, or move the running command to the background, to
            take it.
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
            return ipc.request_live_stop(session_dir, now=True)
        if images or message_id:
            entry = QueuedSteer(
                text=text, now=now, findings=findings, images=images, message_id=message_id
            )
            return queue_steer(session_dir, entry)
        if text.strip().lower() in STEER_VERBS:
            write_steer_answer(session_dir, text)
        elif now and steer_request_pending(session_dir):
            if not displace_slot(session_dir):
                return False
            write_steer_answer(session_dir, text)
        elif (
            steer_request_pending(session_dir)
            or (not now and any((session_dir / STEERS_DIR_NAME).glob("*.steer")))
            or not ipc.publish_answer(answer, text)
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


def queue_steer_first(session_dir: pathlib.Path, entry: QueuedSteer) -> bool:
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


def displace_slot(session_dir: pathlib.Path) -> bool:
    """Move the slot's answer to the head of the inbox, with its urgency, images and id.

    Args:
        session_dir: The session directory.

    Returns:
        Whether the slot holds no answer: none was there, or it moved.
    """
    displaced = ipc.consume_answer(session_dir / STEER_ANSWER_FILE)
    return displaced is None or queue_steer_first(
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
    if text.strip().lower() not in STEER_VERBS and displace_slot(session_dir):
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


def withdraw_steer(session_dir: pathlib.Path, message_id: str) -> bool:
    """Delete the inbox entry with a message id.

    Args:
        session_dir: The session directory.
        message_id: The id the front-end gave the instruction.

    Returns:
        Whether the inbox held that entry.

    Raises:
        OSError: The entry cannot be deleted.
    """
    for path, entry in queued_steer_files(session_dir):
        if entry.message_id == message_id:
            path.unlink(missing_ok=True)
            return True
    return False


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
                    session_dir / STEER_IMAGES_FILE, IMAGE_REFS.dump_json(entry.images)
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

    Raises:
        DamagedStopError: The session's stop record is malformed or unreadable.
    """
    return ipc.await_answer(
        session_dir / STEER_ANSWER_FILE,
        live_dir or session_dir,
        interrupted=interrupted or ipc.worker_stop(session_dir).interrupted,
        timeout_s=600.0,
        poll_s=0.2,
        dead_grace_s=ipc.FRONTEND_DEAD_GRACE_S,
    )
