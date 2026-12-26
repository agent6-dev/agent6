# SPDX-License-Identifier: Apache-2.0
"""The `ask_user` bridge stores question replies and unsent drafts."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import pathlib
from collections.abc import Callable, Sequence

from agent6 import paths, portable, unicode_text
from agent6.sessions import ipc

QUESTION_DIR_NAME = "questions"
DRAFT_SUFFIX = ".draft"


def clear_question_answers(session_dir: pathlib.Path, question_id: str) -> None:
    """Drop a question's answer and draft, as `ipc_approvals.clear_answer` does for a prompt.

    The harness calls it before a prompt is journaled and once the set is closed.

    Args:
        session_dir: The session directory.
        question_id: The question id.
    """
    directory = questions_dir(session_dir)
    for path in (ipc.answer_path(directory, question_id), draft_path(directory, question_id)):
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


def questions_dir(session_dir: pathlib.Path) -> pathlib.Path:
    """Return the questions dir, created.

    Args:
        session_dir: The session directory.

    Returns:
        The questions dir.
    """
    p = session_dir / QUESTION_DIR_NAME
    paths.mkdir_for_real_user(p)
    return p


def write_question_answers(
    session_dir: pathlib.Path, question_id: str, answers: Sequence[str]
) -> bool:
    """Write the operator's answers to a question prompt, from a front-end.

    This is Send: the set's draft goes whether this answer stands or another surface's does.

    Args:
        session_dir: The session directory.
        question_id: The question id.
        answers: One per question of the prompt, in order; stored as a JSON list.

    Returns:
        False when another surface answered first; that answer stands.

    Raises:
        ValueError: The question id is not a plain file name.
    """
    directory = questions_dir(session_dir)
    answers_json = json.dumps(unicode_text.valid_unicode(list(answers)))
    published = ipc.publish_answer(ipc.answer_path(directory, question_id), answers_json)
    draft_path(directory, question_id).unlink(missing_ok=True)
    return published


def write_parent_answers(
    session_dir: pathlib.Path, question_id: str, answers: Sequence[str]
) -> bool:
    """Write the answers the model of the asker's parent gave to a question prompt.

    The file's form names the parent, so the asker never reads them as the operator's. Only
    the answer file is written: the operator's draft stays until the set closes.

    Args:
        session_dir: The asking session's directory.
        question_id: The question id.
        answers: One per question of the prompt, in order.

    Returns:
        False when another surface answered first; that answer stands.

    Raises:
        ValueError: The question id is not a plain file name.
    """
    reply = {ANSWERS: unicode_text.valid_unicode(list(answers)), ANSWERED_BY: PARENT}
    return ipc.publish_answer(
        ipc.answer_path(questions_dir(session_dir), question_id), json.dumps(reply)
    )


def write_question_unanswered(session_dir: pathlib.Path, question_id: str, note: str) -> bool:
    """Write that nobody will answer a question prompt, from the session that dispatched the asker.

    A parent puts its child's question to its own operator; this is the outcome it hands
    down when that operator gave none. The set's draft goes with it.

    Args:
        session_dir: The asking session's directory.
        question_id: The question id.
        note: The state the parent met, as the asking model reads it.

    Returns:
        False when another surface answered first; that answer stands.

    Raises:
        ValueError: The question id is not a plain file name.
    """
    directory = questions_dir(session_dir)
    published = ipc.publish_answer(
        ipc.answer_path(directory, question_id), json.dumps({UNANSWERED: note})
    )
    draft_path(directory, question_id).unlink(missing_ok=True)
    return published


@dataclasses.dataclass(frozen=True, slots=True)
class QuestionReply:
    """What a question's answer file held.

    Attributes:
        answers: One per question; a bare non-JSON file is one answer.
        unanswered: Why nobody will answer (`write_question_unanswered`); "" when answered.
        answered_by: `parent` for the answers of the parent's model (`write_parent_answers`);
            "" for the operator's.
    """

    answers: tuple[str, ...]
    unanswered: str = ""
    answered_by: str = ""


UNANSWERED = "unanswered"
ANSWERS = "answers"
ANSWERED_BY = "answered_by"
# The one answerer an answer file names: the model of the session that dispatched the asker.
PARENT = "parent"
# What a surface says of a question that the parent's model answered.
ANSWERED_BY_PARENT = "answered by parent"


def question_reply(raw: str) -> QuestionReply:
    """Return an answer file's text as the reply it holds."""
    try:
        data: object = json.loads(raw)
    except ValueError:
        return QuestionReply((raw,))
    if isinstance(data, dict):
        fields: dict[str, object] = data
        if fields.keys() == {UNANSWERED}:
            return QuestionReply((), unanswered=str(fields[UNANSWERED]))
        given = fields.get(ANSWERS)
        if (
            fields.keys() == {ANSWERS, ANSWERED_BY}
            and fields[ANSWERED_BY] == PARENT
            and isinstance(given, list)
        ):
            parents: list[object] = given
            return QuestionReply(tuple(str(answer) for answer in parents), answered_by=PARENT)
    if isinstance(data, list):
        answers: list[object] = data
        return QuestionReply(tuple(str(answer) for answer in answers))
    return QuestionReply((str(data),))


def saved_question_answers(session_dir: pathlib.Path) -> tuple[str, ...]:
    """Return the ids of the questions whose answers wait on disk for the run to read.

    Args:
        session_dir: The session directory.

    Returns:
        The ids, sorted; a file stays until the run consumes it at a turn or at its resume.
    """
    return tuple(sorted(p.stem for p in (session_dir / QUESTION_DIR_NAME).glob("*.answer")))


def peek_question_reply(session_dir: pathlib.Path, question_id: str) -> QuestionReply | None:
    """Return the reply on disk for a question, consuming nothing; None when absent.

    Args:
        session_dir: The session directory.
        question_id: The question id.

    Returns:
        The answers, one per question, and who gave them.
    """
    try:
        raw = ipc.answer_path(session_dir / QUESTION_DIR_NAME, question_id).read_text(
            encoding="utf-8"
        )
    except OSError:
        return None
    return question_reply(raw)


def peek_question_answers(session_dir: pathlib.Path, question_id: str) -> tuple[str, ...] | None:
    """Return the answers on disk for a question, consuming nothing; None when absent.

    Args:
        session_dir: The session directory.
        question_id: The question id.

    Returns:
        The answers, one per question; a bare non-JSON file is one answer.
    """
    reply = peek_question_reply(session_dir, question_id)
    return None if reply is None else reply.answers


def question_answers_written(session_dir: pathlib.Path, question_id: str) -> bool:
    """Return whether an answer to the question is on disk; a peek, nothing consumed.

    Args:
        session_dir: The session directory.
        question_id: The question id.

    Returns:
        True when the answer file exists.
    """
    return ipc.answer_path(session_dir / QUESTION_DIR_NAME, question_id).exists()


# Every surface's mark for a question set with a draft on disk.
DRAFT_SAVED = "draft saved"
# The refusal for a question set that is not pending, and the web's reason on a form it closes.
NO_LONGER_OPEN = "that question is no longer open"


def draft_path(directory: pathlib.Path, question_id: str) -> pathlib.Path:
    """Return the contained `<id>.draft` path.

    Args:
        directory: The questions dir.
        question_id: The question id.

    Returns:
        The path.

    Raises:
        ValueError: The id is not a plain file name.
    """
    return ipc.contained(
        directory, f"{question_id}{DRAFT_SUFFIX}", untrusted=question_id, what="answer id"
    )


def write_question_draft(session_dir: pathlib.Path, question_id: str, draft: Sequence[str]) -> None:
    """Save the operator's unsent answers to a question set, from a front-end.

    A draft is the operator's unsent text and never an answer: nothing the run reads opens
    it, and only Send (`write_question_answers`) turns it into one. The file is replaced
    whole, mode 0600 as the answer file is; the last writer wins. A draft whose every entry
    is empty is removed instead.

    Args:
        session_dir: The session directory.
        question_id: The question id.
        draft: One entry per question of the set, in order; "" for one not drafted.

    Raises:
        ValueError: The question id is not a plain file name.
    """
    target = draft_path(questions_dir(session_dir), question_id)
    if all(entry == "" for entry in draft):
        target.unlink(missing_ok=True)
        return
    draft_json = json.dumps(unicode_text.valid_unicode(list(draft)))
    portable.atomic_write(target, draft_json, mode=0o600)


def read_question_draft(
    session_dir: pathlib.Path, question_id: str, count: int
) -> tuple[str, ...] | None:
    """Return the operator's unsent answers to a question set, for a front-end to show.

    A draft is the operator's unsent text and never an answer: no harness reader calls
    this. A draft beside an answer outlived its Send, so it is removed here.

    Args:
        session_dir: The session directory.
        question_id: The question id.
        count: The number of questions in the set.

    Returns:
        One entry per question; None without a draft, or for a file that is not a JSON list
        of `count` strings.

    Raises:
        ValueError: The question id is not a plain file name.
    """
    directory = session_dir / QUESTION_DIR_NAME
    target = draft_path(directory, question_id)
    if ipc.answer_path(directory, question_id).exists():
        with contextlib.suppress(OSError):
            target.unlink(missing_ok=True)
        return None
    try:
        data: object = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, list):
        return None
    entries: list[object] = data
    if len(entries) != count:
        return None
    draft: list[str] = []
    for entry in entries:
        if not isinstance(entry, str):
            return None
        draft.append(entry)
    return tuple(draft)


def read_question_reply(
    session_dir: pathlib.Path,
    question_id: str,
    *,
    timeout_s: float = math.inf,
    poll_s: float = 0.2,
    live_dir: pathlib.Path | None = None,
    dead_grace_s: float = ipc.FRONTEND_DEAD_GRACE_S,
    interrupted: Callable[[], bool] | None = None,
) -> QuestionReply | None:
    """Wait for a question prompt's outcome, from the harness.

    Args:
        session_dir: The session directory.
        question_id: The question id.
        timeout_s: The most to wait; by default as long as the front-end lives.
        poll_s: The poll interval.
        live_dir: The dir the liveness gate probes, as in `ipc_approvals.read_answer`.
        dead_grace_s: How long the front-end may stay dead before the wait ends.
        interrupted: Ends the wait without an answer.

    Returns:
        The operator's answers, or the note that nobody will answer. None on a stop, a
        dead front-end, or a timeout given.

    Raises:
        ValueError: The question id is not a plain file name.
    """
    target = ipc.answer_path(questions_dir(session_dir), question_id)
    raw = ipc.await_answer(
        target,
        live_dir or session_dir,
        timeout_s=timeout_s,
        poll_s=poll_s,
        dead_grace_s=dead_grace_s,
        interrupted=interrupted,
    )
    return None if raw is None else question_reply(raw)


def read_question_answers(
    session_dir: pathlib.Path,
    question_id: str,
    *,
    timeout_s: float = math.inf,
    poll_s: float = 0.2,
    live_dir: pathlib.Path | None = None,
    interrupted: Callable[[], bool] | None = None,
    dead_grace_s: float = ipc.FRONTEND_DEAD_GRACE_S,
) -> tuple[str, ...] | None:
    """Wait for the operator's answers to a question prompt, from the harness.

    Args:
        session_dir: The session directory.
        question_id: The question id.
        timeout_s: The most to wait; by default as long as the front-end lives.
        poll_s: The poll interval.
        interrupted: Ends the wait without an answer.
        live_dir: The dir the liveness gate probes, as in `ipc_approvals.read_answer`.
        dead_grace_s: How long the front-end may stay dead before the wait ends.

    Returns:
        The answers, one per question; none for a prompt nobody will answer. None on a
        stop, a dead front-end, or a timeout given.

    Raises:
        ValueError: The question id is not a plain file name.
    """
    reply = read_question_reply(
        session_dir,
        question_id,
        timeout_s=timeout_s,
        poll_s=poll_s,
        live_dir=live_dir,
        interrupted=interrupted,
        dead_grace_s=dead_grace_s,
    )
    return None if reply is None else reply.answers
