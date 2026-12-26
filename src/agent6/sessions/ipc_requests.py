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


RequestKind = Literal["task", "standing", "retire", "metric", "driver"]


@dataclasses.dataclass(frozen=True, slots=True)
class OperatorRequest:
    """One thing the operator asked of a live run from a composer or `agent6 steer`.

    Attributes:
        kind: A change to the task graph, the session metric or the session's driver.
        text: The operator's argument to the directive.
    """

    kind: RequestKind
    text: str


@dataclasses.dataclass(frozen=True, slots=True)
class DriverPick:
    """The model and the effort picked for a running session, the waiting requests joined.

    Attributes:
        model: The selector as typed, a role or a `provider/model`; "" keeps the session's.
        effort: The effort level, or `inherit` for the effort of the session's role; "" keeps
            the session's, or with a model takes the one that the model's role names.
        typed: The requests the pick joins, oldest first, each `model SELECTOR` or
            `effort LEVEL`.
    """

    model: str = ""
    effort: str = ""
    typed: tuple[str, ...] = ()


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


def request_driver(session_dir: pathlib.Path, *, model: str = "", effort: str = "") -> None:
    """Queue a pick of the session's model, of its effort, or of both.

    The loop takes the waiting picks at the top of a turn, before the model call.

    Args:
        session_dir: The session directory.
        model: A role's name or a `provider/model`; "" queues none.
        effort: An effort level, or `inherit` for the effort of the session's role; "" queues
            none.
    """
    if model:
        queue_request(session_dir, "driver", f"model {model}")
    if effort:
        queue_request(session_dir, "driver", f"effort {effort}")


def drain_requests(session_dir: pathlib.Path) -> list[OperatorRequest]:
    """Take every queued request for the graph or the metric, oldest first.

    Each is removed as it is read. A pick of the driver stays queued for `take_driver_pick`.
    A file that vanishes under the read was drained by someone else; an unreadable or blank
    one is dropped rather than re-read forever.

    Args:
        session_dir: The session directory.

    Returns:
        The requests.
    """
    return _take(session_dir, REQUEST_KINDS - {"driver"})


def take_driver_pick(session_dir: pathlib.Path) -> DriverPick | None:
    """Take every queued pick of the driver and join them, the later value of each field winning.

    Args:
        session_dir: The session directory.

    Returns:
        The one pick, or None when none waits.
    """
    return _joined(_take(session_dir, frozenset({"driver"})))


def waiting_driver_pick(session_dir: pathlib.Path) -> DriverPick | None:
    """Return the pick that `take_driver_pick` would take, and leave it queued."""
    return _joined(_take(session_dir, frozenset({"driver"}), remove=False))


def _joined(requests: list[OperatorRequest]) -> DriverPick | None:
    """Return the one pick of the queued requests, the later value of each field winning."""
    model = effort = ""
    typed: list[str] = []
    for request in requests:
        field, _, value = request.text.strip().partition(" ")
        value = value.strip()
        if not value or field not in ("model", "effort"):
            continue
        typed.append(f"{field} {value}")
        if field == "model":
            model = value
        else:
            effort = value
    return DriverPick(model, effort, tuple(typed)) if typed else None


def _take(
    session_dir: pathlib.Path, kinds: frozenset[str], *, remove: bool = True
) -> list[OperatorRequest]:
    """Return the queued requests of some kinds, oldest first.

    Args:
        session_dir: The session directory.
        kinds: The kinds to read.
        remove: Whether each leaves the queue as it is read.

    Returns:
        The requests that hold a text.
    """
    directory = queue_path(session_dir)
    if not directory.is_dir():
        return []
    out: list[OperatorRequest] = []
    for path in sorted(p for p in directory.iterdir() if p.suffix[1:] in kinds):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            text = ""
        if remove:
            with contextlib.suppress(OSError):
                path.unlink()
        if text.strip():
            out.append(OperatorRequest(cast("RequestKind", path.suffix[1:]), text))
    return out


REQUEST_KINDS: frozenset[str] = frozenset({"driver", "metric", "retire", "standing", "task"})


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
