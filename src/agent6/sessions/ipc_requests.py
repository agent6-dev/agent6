# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Queue operator requests and exchange review actions with the session worker."""

from __future__ import annotations

import contextlib
import dataclasses
import os
import pathlib
import time
from typing import Literal, cast

from agent6 import paths, portable, unicode_text
from agent6.sessions import ipc

# Operator requests, one file each, sorted oldest first; unlike the answer and steer bridges
# a request survives an execution boundary.
QUEUE_DIR_NAME = "queue"


def queue_dir(session_dir: pathlib.Path) -> pathlib.Path:
    """Return the request queue dir, created.

    Args:
        session_dir: The session directory.

    Returns:
        The queue dir.
    """
    p = session_dir / QUEUE_DIR_NAME
    paths.mkdir_for_real_user(p)
    return p


def queue_path(session_dir: pathlib.Path) -> pathlib.Path:
    """Return where the request queue dir is, never creating it.

    Args:
        session_dir: The session directory.

    Returns:
        The queue dir.
    """
    return session_dir / QUEUE_DIR_NAME


RequestKind = Literal["task", "standing", "retire", "metric"]


@dataclasses.dataclass(frozen=True, slots=True)
class OperatorRequest:
    """One thing the operator asked of a live run from a composer or `agent6 steer`.

    Attributes:
        kind: A change to the task graph or the session metric.
        text: The operator's argument to the directive.
    """

    kind: RequestKind
    text: str


def queue_request(session_dir: pathlib.Path, kind: RequestKind, text: str) -> None:
    """Queue one request for the run to apply at its next turn boundary.

    The file name carries the clock, so the drain takes requests in the order asked; two
    standing goals in a row both land, the later replacing the earlier when adopted.

    Args:
        session_dir: The session directory.
        kind: The request kind.
        text: The operator's argument to the directive.
    """
    target = queue_dir(session_dir) / f"{time.time_ns():020d}-{os.getpid()}.{kind}"
    portable.atomic_write(target, unicode_text.valid_unicode(text))


def drain_requests(session_dir: pathlib.Path) -> list[OperatorRequest]:
    """Take every queued request, oldest first, removing each as it is read.

    A file that vanishes under the read was drained by someone else; an unreadable or blank
    one is dropped rather than re-read forever.

    Args:
        session_dir: The session directory.

    Returns:
        The requests.
    """
    directory = queue_path(session_dir)
    if not directory.is_dir():
        return []
    out: list[OperatorRequest] = []
    for path in sorted(p for p in directory.iterdir() if p.suffix[1:] in REQUEST_KINDS):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            text = ""
        with contextlib.suppress(OSError):
            path.unlink()
        if text.strip():
            out.append(OperatorRequest(cast("RequestKind", path.suffix[1:]), text))
    return out


REQUEST_KINDS: frozenset[str] = frozenset({"task", "standing", "retire", "metric"})


REVIEW_ACTIONS_DIR = "review-actions"


def review_path(session_dir: pathlib.Path, request_id: str, suffix: str) -> pathlib.Path:
    """Return the contained path for a review request or reply."""
    return ipc.contained(
        session_dir / REVIEW_ACTIONS_DIR,
        f"{request_id}.{suffix}",
        untrusted=request_id,
        what="review request id",
    )


def queue_review_action(session_dir: pathlib.Path, request_id: str, payload: str) -> None:
    """Publish a whole action envelope for the session worker, keeping the first request.

    Args:
        session_dir: The session directory.
        request_id: The action's retry identity.
        payload: The JSON action envelope.

    Raises:
        ValueError: The request ID escapes the bridge or names a different pending action.
    """
    target = review_path(session_dir, request_id, "request")
    paths.mkdir_for_real_user(target.parent)
    if not ipc.publish_answer(target, payload) and target.read_text(encoding="utf-8") != payload:
        raise ValueError("request_id already has a different action envelope")


def review_requests(session_dir: pathlib.Path) -> list[tuple[str, str]]:
    """Read pending action envelopes without deleting evidence before the worker replies.

    Args:
        session_dir: The session directory.

    Returns:
        Request IDs and their whole JSON envelopes.
    """
    directory = session_dir / REVIEW_ACTIONS_DIR
    result: list[tuple[str, str]] = []
    for path in sorted(directory.glob("*.request")):
        target = review_path(session_dir, path.stem, "request")
        result.append((path.stem, target.read_text(encoding="utf-8")))
    return result


def reply_review_action(session_dir: pathlib.Path, request_id: str, payload: str) -> None:
    """Publish the worker's reply before removing its request."""
    ipc.publish_answer(review_path(session_dir, request_id, "reply"), payload)
    review_path(session_dir, request_id, "request").unlink(missing_ok=True)


def read_review_reply(session_dir: pathlib.Path, request_id: str) -> str | None:
    """Read an action reply without consuming it, so retries retain the same result.

    Args:
        session_dir: The session directory.
        request_id: The action's retry identity.

    Returns:
        The JSON reply, or None while no reply is recorded.
    """
    try:
        return review_path(session_dir, request_id, "reply").read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
