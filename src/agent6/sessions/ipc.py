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
import dataclasses
import json
import math
import os
import pathlib
import tempfile
import threading
import time
from collections.abc import Callable, Collection, Sequence
from typing import Annotated, Literal, cast

import pydantic

from agent6 import child_records, operator_input, paths, portable, unicode_text
from agent6.sessions import manifest, process

APPROVAL_DIR_NAME = "approvals"
QUESTION_DIR_NAME = "questions"
# Operator requests, one file each, sorted oldest first; unlike the answer and steer bridges
# a request survives an execution boundary.
QUEUE_DIR_NAME = "queue"
STEER_ANSWER_FILE = "steer.answer"

# A page reload re-registers within seconds; without the grace one poll in that gap denies.
# 30s outlasts a reload while a gone front-end still fails over well before the answer timeout.
FRONTEND_DEAD_GRACE_S = 30.0


def approvals_dir(session_dir: pathlib.Path) -> pathlib.Path:
    """Return the approvals dir, created.

    A read asks `approvals_path` instead: creating the dir bumps the session dir's mtime,
    which the listings sort by.

    Args:
        session_dir: The session directory.

    Returns:
        The approvals dir.
    """
    p = session_dir / APPROVAL_DIR_NAME
    paths.mkdir_for_real_user(p)
    return p


def approvals_path(session_dir: pathlib.Path) -> pathlib.Path:
    """Return where the approvals dir is, never creating it.

    Args:
        session_dir: The session directory.

    Returns:
        The approvals dir.
    """
    return session_dir / APPROVAL_DIR_NAME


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
    for path in sorted(p for p in directory.iterdir() if p.suffix[1:] in _REQUEST_KINDS):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            text = ""
        with contextlib.suppress(OSError):
            path.unlink()
        if text.strip():
            out.append(OperatorRequest(cast("RequestKind", path.suffix[1:]), text))
    return out


_REQUEST_KINDS: frozenset[str] = frozenset({"task", "standing", "retire", "metric"})


def _contained(
    directory: pathlib.Path, filename: str, *, untrusted: str, what: str
) -> pathlib.Path:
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


def _answer_path(directory: pathlib.Path, answer_id: str) -> pathlib.Path:
    """Return the contained `<id>.answer` path.

    Args:
        directory: The bridge dir.
        answer_id: The prompt or question id.

    Returns:
        The path.

    Raises:
        ValueError: The id is not a plain file name.
    """
    return _contained(directory, f"{answer_id}.answer", untrusted=answer_id, what="answer id")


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
        for f in (*d.glob("*.answer"), *d.glob(f"*{_DRAFT_SUFFIX}"))
        if not (d.name == QUESTION_DIR_NAME and f.stem in keep_questions)
    )
    for path in (*answers, *(session_dir / name for name in markers)):
        with contextlib.suppress(OSError):
            if path.stat().st_mtime < started_at - TIMESTAMP_SLACK_S:
                path.unlink()


def effective_away(session_dir: pathlib.Path) -> str:
    """Return this run's away answer: the env a launcher set, else the recorded one.

    The one owner, so the preflight and the approver agree; an invalid env value reads as
    unset, never as an unattended run having a policy.

    Args:
        session_dir: The session directory.

    Returns:
        A value of `AWAY_MODES`, or "".
    """
    marker = os.environ.get("AGENT6_DETACHED_AWAY", "")
    return marker if marker in AWAY_MODES else away_mode(session_dir)


def _consume_answer(target: pathlib.Path) -> str | None:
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


def _await_answer(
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
        if (txt := _consume_answer(target)) is not None:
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
    return _consume_answer(target)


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


def write_answer(session_dir: pathlib.Path, prompt_id: str, answer: str) -> bool:
    """Write the operator's literal choice to an approval prompt, from a front-end.

    Args:
        session_dir: The session directory.
        prompt_id: The prompt id.
        answer: `yes`, `no`, `session`, `session-deny` or `deny-unlisted`.

    Returns:
        False when another surface answered first; that answer stands.

    Raises:
        ValueError: The prompt id is not a plain file name.
    """
    return _publish_answer(_answer_path(approvals_dir(session_dir), prompt_id), answer)


ANSWERED_ELSEWHERE = "already answered from another surface"


def _publish_answer(target: pathlib.Path, content: str) -> bool:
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


def answer_written(session_dir: pathlib.Path, prompt_id: str) -> bool:
    """Return whether an answer to the prompt is on disk; a peek, nothing consumed.

    The terminal prompt polls it, so an answer from another route ends the prompt.

    Args:
        session_dir: The session directory.
        prompt_id: The prompt id.

    Returns:
        True when the answer file exists.
    """
    return _answer_path(approvals_path(session_dir), prompt_id).exists()


def clear_answer(session_dir: pathlib.Path, prompt_id: str) -> None:
    """Drop a pre-existing answer to a prompt, right before the prompt is emitted.

    Prompt ids are sequential counters, so a hostile POST could pre-write the next one and
    auto-approve a command the operator never saw; a legitimate answer is only written after
    the front-end renders the prompt, so none is lost.

    Args:
        session_dir: The session directory.
        prompt_id: The prompt id.
    """
    with contextlib.suppress(OSError):
        _answer_path(approvals_dir(session_dir), prompt_id).unlink(missing_ok=True)


def clear_question_answers(session_dir: pathlib.Path, question_id: str) -> None:
    """Drop a question's answer and draft, as `clear_answer` does for a prompt.

    The harness calls it before a prompt is journaled and once the set is closed.

    Args:
        session_dir: The session directory.
        question_id: The question id.
    """
    directory = questions_dir(session_dir)
    for path in (_answer_path(directory, question_id), _draft_path(directory, question_id)):
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


# One marker per scope: a standing answer grants what its prompt said and no more. The command
# tools share one scope; each MCP server has its own (a name is [A-Za-z0-9_-]+, a safe suffix);
# each host has its own (a host name is letters, digits, hyphens and dots), and the scope
# `host` holds the deny for every host off `sandbox.hosts`; a literal address's ask carries it.
# A scope holds one standing answer: the latest replaces the other, and `standing_answer` reads
# them. Markers are not `*.answer`s: they survive a detached run's resumes, and an interactive
# start drops the allow markers with the away mode.
COMMAND_SCOPE = "command"
MCP_SCOPE_PREFIX = "mcp."
EDITOR_MCP_SCOPE_PREFIX = "mcp.editor."
HOST_SCOPE_PREFIX = "host."
UNLISTED_HOSTS_SCOPE = "host"
SESSION_ALLOW_FILE = "session.allow"
SESSION_DENY_FILE = "session.deny"


def is_host_scope(scope: str | None) -> bool:
    """Return whether the scope remembers answers for one host."""
    return scope is not None and scope.startswith(HOST_SCOPE_PREFIX)


# The session dirs of this process whose standing answers another dir holds: a child's, its run's.
_shared_standing: dict[pathlib.Path, pathlib.Path] = {}


def share_standing_answers(session_dir: pathlib.Path, run_dir: pathlib.Path) -> None:
    """Hold a session's standing answers in its run's dir, for the life of this process.

    A child calls it once at its start, before its gate, door and tools are built. Nothing is
    written: the same session started on its own, in another process, holds its own answers.

    Args:
        session_dir: The child's session dir.
        run_dir: The dir that holds its run's standing answers.
    """
    _shared_standing[session_dir.resolve()] = run_dir


def standing_dir(session_dir: pathlib.Path) -> pathlib.Path:
    """Return the session dir whose markers hold this session's standing answers.

    A run and the sessions dispatched under it share one set, in the run's dir. A session
    that shares none, or whose run's dir is gone, holds its own.

    Args:
        session_dir: The session directory.

    Returns:
        The run's dir this process shares the session's answers with, else `session_dir`.
    """
    if not _shared_standing:
        return session_dir
    run_dir = _shared_standing.get(session_dir.resolve())
    if run_dir is None or not run_dir.is_dir():
        return session_dir
    return run_dir


def _marker_path(session_dir: pathlib.Path, stem: str, scope: str) -> pathlib.Path:
    """Return one scope's marker path; the writers create the dir, a probe never does.

    Args:
        session_dir: The session directory.
        stem: `SESSION_ALLOW_FILE` or `SESSION_DENY_FILE`.
        scope: The approval scope.

    Returns:
        The contained path, in the dir that holds the session's standing answers.

    Raises:
        ValueError: The scope is not a plain file suffix.
    """
    return _contained(
        approvals_path(standing_dir(session_dir)),
        f"{stem}.{scope}",
        untrusted=scope,
        what="approval scope",
    )


def set_session_allow(session_dir: pathlib.Path, scope: str) -> None:
    """Record the operator's "allow all of this scope for the session" choice, in place of a deny.

    The deny marker goes after the allow is written: a crash between leaves both, read as the deny.

    Args:
        session_dir: The session directory.
        scope: The approval scope.
    """
    target = _marker_path(session_dir, SESSION_ALLOW_FILE, scope)
    paths.mkdir_for_real_user(target.parent)
    portable.atomic_write(target, "1")
    _marker_path(session_dir, SESSION_DENY_FILE, scope).unlink(missing_ok=True)


def session_allow_set(session_dir: pathlib.Path, scope: str) -> bool:
    """Return whether the scope's allow marker is set.

    Args:
        session_dir: The session directory.
        scope: The approval scope.

    Returns:
        True when the marker exists.
    """
    return _marker_path(session_dir, SESSION_ALLOW_FILE, scope).exists()


def set_session_deny(session_dir: pathlib.Path, scope: str) -> None:
    """Record the operator's "none of this scope for the session" choice, in place of an allow.

    A deny of the commands or an MCP server withdraws its tools rather than refusing each call,
    so the model stops spending turns on a door that will not open. A host deny refuses each
    call to the host: the tool still reaches the listed hosts. The allow marker goes after the
    deny is written.

    Args:
        session_dir: The session directory.
        scope: The approval scope.
    """
    target = _marker_path(session_dir, SESSION_DENY_FILE, scope)
    paths.mkdir_for_real_user(target.parent)
    portable.atomic_write(target, "1")
    _marker_path(session_dir, SESSION_ALLOW_FILE, scope).unlink(missing_ok=True)


def session_deny_set(session_dir: pathlib.Path, scope: str) -> bool:
    """Return whether the scope's deny marker is set.

    Args:
        session_dir: The session directory.
        scope: The approval scope.

    Returns:
        True when the marker exists.
    """
    return _marker_path(session_dir, SESSION_DENY_FILE, scope).exists()


def standing_answer(session_dir: pathlib.Path, scope: str) -> str:
    """Return the answer the session's markers already give for a scope, as the bridge spells it.

    The one reader of which markers cover a scope. A deny is read before an allow, so a pair
    left by a crash between a setter's two steps denies.

    Args:
        session_dir: The session directory.
        scope: The approval scope.

    Returns:
        `deny-unlisted` for a host scope or `host` while every unlisted host is denied, else
        `session-deny` or `session` for the scope's own marker, else "".
    """
    if (scope == UNLISTED_HOSTS_SCOPE or is_host_scope(scope)) and session_deny_set(
        session_dir, UNLISTED_HOSTS_SCOPE
    ):
        return "deny-unlisted"
    if session_deny_set(session_dir, scope):
        return "session-deny"
    if session_allow_set(session_dir, scope):
        return "session"
    return ""


@dataclasses.dataclass(frozen=True, slots=True)
class Verdict:
    """What one literal answer decided.

    Attributes:
        approved: The call it answers runs: `yes` or `session`.
        standing: The answer stands for later calls this session: `session` or
            `session-deny` on a scoped prompt, recorded as the scope's marker, or
            `deny-unlisted` on a host's, recorded as the marker of `UNLISTED_HOSTS_SCOPE`.
    """

    approved: bool
    standing: bool


# The answers a prompt offers, as the bridge spells them: one call's, a scope's, and a host's.
ONE_CALL_ANSWERS = ("yes", "no")
SCOPE_ANSWERS = ("yes", "session", "no", "session-deny")
HOST_ANSWERS = (*SCOPE_ANSWERS, "deny-unlisted")


def record_answer(
    session_dir: pathlib.Path | None, answer: str, scope: str | None, offered: Collection[str]
) -> Verdict:
    """Apply the operator's literal answer and return what it decided.

    The one place an answer's meaning is decided. An answer the prompt did not offer, or one
    unrecognised, is a deny, so a truncated or hand-written answer file cannot approve.

    Args:
        session_dir: The session directory; None holds no standing answer.
        answer: The literal choice.
        scope: The approval scope a session choice persists under; None for a gate with no
            standing answer.
        offered: The answers the prompt offered.

    Returns:
        The verdict.
    """
    if answer not in offered:
        answer = "no"
    if answer == "deny-unlisted" and is_host_scope(scope):
        # A deny for the session of every host off the list, this one included.
        answer, scope = "session-deny", UNLISTED_HOSTS_SCOPE
    elif scope == UNLISTED_HOSTS_SCOPE:
        # A literal address is asked about each time: its own answer stands for nothing.
        scope = None
    standing = False
    if scope and session_dir is not None and answer in {"session", "session-deny"}:
        mark = set_session_allow if answer == "session" else set_session_deny
        mark(session_dir, scope)
        standing = True
    return Verdict(approved=answer in {"yes", "session"}, standing=standing)


def effective_run_commands(configured: str, session_dir: pathlib.Path) -> str:
    """Return the command policy in force right now.

    One answer from the configured knob, the session choice and the away mode, so every
    consumer agrees. Only `ask` moves: a configured `allow` or `deny` is the standing policy.
    `deny` withdraws the tools, the same wiring for `--no-commands`, a session deny and an
    away mode of `deny`.

    Args:
        configured: `[sandbox].run_commands`.
        session_dir: The session directory.

    Returns:
        `deny`, `ask` or `allow`.
    """
    if configured != "ask":
        return configured
    standing = standing_answer(session_dir, COMMAND_SCOPE)
    if standing == "session":
        return "allow"
    if standing or away_mode(session_dir) == "deny":
        return "deny"
    return "ask"


# How a detached run answers approvals and questions; `approve` sets the allow marker instead.
AWAY_MODE_FILE = "away.mode"
# The valid AGENT6_DETACHED_AWAY values; a typo must not read as a known intent, which would
# lift the preflight refusal and leave the run waiting forever at its first approval.
AwayMode = Literal["wait", "deny", "approve"]
AWAY_MODES: tuple[AwayMode, ...] = ("wait", "deny", "approve")


def set_away_mode(session_dir: pathlib.Path, mode: str) -> None:
    """Record the detach "while away" choice.

    Args:
        session_dir: The session directory.
        mode: `deny` or `wait`.

    Raises:
        ValueError: The mode is anything else; approve-all sets the allow marker instead.
    """
    if mode not in ("deny", "wait"):
        raise ValueError(
            f"away.mode is 'deny' or 'wait', got {mode!r} (approve-all reuses session.allow)"
        )
    portable.atomic_write(approvals_dir(session_dir) / AWAY_MODE_FILE, mode)


def away_mode(session_dir: pathlib.Path) -> str:
    """Return the recorded away mode.

    Args:
        session_dir: The session directory.

    Returns:
        `deny`, `wait`, or "" when unset.
    """
    try:
        return (approvals_path(session_dir) / AWAY_MODE_FILE).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def clear_away_mode(session_dir: pathlib.Path) -> None:
    """Drop the away mode when an interactive run or resume starts: the operator is back.

    Args:
        session_dir: The session directory.
    """
    with contextlib.suppress(FileNotFoundError):
        (approvals_path(session_dir) / AWAY_MODE_FILE).unlink()


def clear_editor_mcp_answers(session_dir: pathlib.Path) -> None:
    """Drop all editor MCP allows and denies, even for names absent from a replacement list.

    Args:
        session_dir: The session whose editor servers are being replaced.
    """
    approvals = approvals_path(standing_dir(session_dir))
    prefixes = tuple(
        f"{stem}.{EDITOR_MCP_SCOPE_PREFIX}" for stem in (SESSION_ALLOW_FILE, SESSION_DENY_FILE)
    )
    try:
        for marker in approvals.iterdir():
            if marker.name.startswith(prefixes):
                marker.unlink(missing_ok=True)
    except FileNotFoundError:
        pass  # No approvals directory yet.


def clear_session_grants(session_dir: pathlib.Path) -> None:
    """Drop every per-scope allow marker; they expire with the away mode. `--auto-approve` stays.

    A run and its children share the markers, so the clear drops the allows of both.

    Args:
        session_dir: The session directory.
    """
    approvals = approvals_path(standing_dir(session_dir))
    if approvals.is_dir():
        for marker in approvals.glob(f"{SESSION_ALLOW_FILE}.*"):
            with contextlib.suppress(FileNotFoundError):
                marker.unlink()


def read_answer(
    session_dir: pathlib.Path,
    prompt_id: str,
    *,
    timeout_s: float = math.inf,
    poll_s: float = 0.2,
    live_dir: pathlib.Path | None = None,
    dead_grace_s: float = FRONTEND_DEAD_GRACE_S,
    interrupted: Callable[[], bool] | None = None,
) -> str | None:
    """Wait for the operator's answer to an approval prompt, from the harness.

    Args:
        session_dir: The session directory.
        prompt_id: The prompt id.
        timeout_s: The most to wait; by default as long as the front-end lives.
        poll_s: The poll interval.
        live_dir: The dir the liveness gate probes for claims; a machine agent state reads
            answers from its per-state dir while the front-end registers on the instance dir.
        dead_grace_s: How long the front-end may stay dead before the wait ends.
        interrupted: Ends the wait without an answer.

    Returns:
        The lower-cased choice; None on a stop, a dead front-end, or a timeout given.

    Raises:
        ValueError: The prompt id is not a plain file name.
    """
    target = _answer_path(approvals_dir(session_dir), prompt_id)
    txt = _await_answer(
        target,
        live_dir or session_dir,
        timeout_s=timeout_s,
        poll_s=poll_s,
        dead_grace_s=dead_grace_s,
        interrupted=interrupted,
    )
    return None if txt is None else txt.strip().lower()


# The `ask_user` bridge: the approval shape with a free-string answer.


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
    published = _publish_answer(_answer_path(directory, question_id), answers_json)
    _draft_path(directory, question_id).unlink(missing_ok=True)
    return published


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
    published = _publish_answer(
        _answer_path(directory, question_id), json.dumps({_UNANSWERED: note})
    )
    _draft_path(directory, question_id).unlink(missing_ok=True)
    return published


@dataclasses.dataclass(frozen=True, slots=True)
class QuestionReply:
    """What a question's answer file held.

    Attributes:
        answers: One per question; a bare non-JSON file is one answer.
        unanswered: Why nobody will answer (`write_question_unanswered`); "" when answered.
    """

    answers: tuple[str, ...]
    unanswered: str = ""


_UNANSWERED = "unanswered"


def _question_reply(raw: str) -> QuestionReply:
    """Return an answer file's text as the reply it holds."""
    try:
        data: object = json.loads(raw)
    except ValueError:
        return QuestionReply((raw,))
    if isinstance(data, dict):
        fields: dict[str, object] = data
        if fields.keys() == {_UNANSWERED}:
            return QuestionReply((), unanswered=str(fields[_UNANSWERED]))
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


def peek_question_answers(session_dir: pathlib.Path, question_id: str) -> tuple[str, ...] | None:
    """Return the answers on disk for a question, consuming nothing; None when absent.

    Args:
        session_dir: The session directory.
        question_id: The question id.

    Returns:
        The answers, one per question; a bare non-JSON file is one answer.
    """
    try:
        raw = _answer_path(session_dir / QUESTION_DIR_NAME, question_id).read_text(encoding="utf-8")
    except OSError:
        return None
    return _question_reply(raw).answers


def question_answers_written(session_dir: pathlib.Path, question_id: str) -> bool:
    """Return whether an answer to the question is on disk; a peek, nothing consumed.

    Args:
        session_dir: The session directory.
        question_id: The question id.

    Returns:
        True when the answer file exists.
    """
    return _answer_path(session_dir / QUESTION_DIR_NAME, question_id).exists()


_DRAFT_SUFFIX = ".draft"
# Every surface's mark for a question set with a draft on disk.
DRAFT_SAVED = "draft saved"


def _draft_path(directory: pathlib.Path, question_id: str) -> pathlib.Path:
    """Return the contained `<id>.draft` path.

    Args:
        directory: The questions dir.
        question_id: The question id.

    Returns:
        The path.

    Raises:
        ValueError: The id is not a plain file name.
    """
    return _contained(
        directory, f"{question_id}{_DRAFT_SUFFIX}", untrusted=question_id, what="answer id"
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
    target = _draft_path(questions_dir(session_dir), question_id)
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
    target = _draft_path(directory, question_id)
    if _answer_path(directory, question_id).exists():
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
    dead_grace_s: float = FRONTEND_DEAD_GRACE_S,
    interrupted: Callable[[], bool] | None = None,
) -> QuestionReply | None:
    """Wait for a question prompt's outcome, from the harness.

    Args:
        session_dir: The session directory.
        question_id: The question id.
        timeout_s: The most to wait; by default as long as the front-end lives.
        poll_s: The poll interval.
        live_dir: The dir the liveness gate probes, as in `read_answer`.
        dead_grace_s: How long the front-end may stay dead before the wait ends.
        interrupted: Ends the wait without an answer.

    Returns:
        The operator's answers, or the note that nobody will answer. None on a stop, a
        dead front-end, or a timeout given.

    Raises:
        ValueError: The question id is not a plain file name.
    """
    target = _answer_path(questions_dir(session_dir), question_id)
    raw = _await_answer(
        target,
        live_dir or session_dir,
        timeout_s=timeout_s,
        poll_s=poll_s,
        dead_grace_s=dead_grace_s,
        interrupted=interrupted,
    )
    return None if raw is None else _question_reply(raw)


def read_question_answers(
    session_dir: pathlib.Path,
    question_id: str,
    *,
    timeout_s: float = math.inf,
    poll_s: float = 0.2,
    live_dir: pathlib.Path | None = None,
    interrupted: Callable[[], bool] | None = None,
    dead_grace_s: float = FRONTEND_DEAD_GRACE_S,
) -> tuple[str, ...] | None:
    """Wait for the operator's answers to a question prompt, from the harness.

    Args:
        session_dir: The session directory.
        question_id: The question id.
        timeout_s: The most to wait; by default as long as the front-end lives.
        poll_s: The poll interval.
        interrupted: Ends the wait without an answer.
        live_dir: The dir the liveness gate probes, as in `read_answer`.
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
    raw = _consume_answer(session_dir / STEER_IMAGES_FILE)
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
    raw = _consume_answer(session_dir / name)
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
    return _consume_answer(session_dir / STEER_MESSAGE_ID_FILE) or ""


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
    return _consume_answer(session_dir / STEER_ANSWER_FILE)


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
            or not _publish_answer(answer, text)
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
    displaced = _consume_answer(session_dir / STEER_ANSWER_FILE)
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


REVIEW_ACTIONS_DIR = "review-actions"


def _review_path(session_dir: pathlib.Path, request_id: str, suffix: str) -> pathlib.Path:
    return _contained(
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
    target = _review_path(session_dir, request_id, "request")
    paths.mkdir_for_real_user(target.parent)
    if not _publish_answer(target, payload) and target.read_text(encoding="utf-8") != payload:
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
        target = _review_path(session_dir, path.stem, "request")
        result.append((path.stem, target.read_text(encoding="utf-8")))
    return result


def reply_review_action(session_dir: pathlib.Path, request_id: str, payload: str) -> None:
    """Publish the worker's reply before removing its request."""
    _publish_answer(_review_path(session_dir, request_id, "reply"), payload)
    _review_path(session_dir, request_id, "request").unlink(missing_ok=True)


def read_review_reply(session_dir: pathlib.Path, request_id: str) -> str | None:
    """Read an action reply without consuming it, so retries retain the same result.

    Args:
        session_dir: The session directory.
        request_id: The action's retry identity.

    Returns:
        The JSON reply, or None while no reply is recorded.
    """
    try:
        return _review_path(session_dir, request_id, "reply").read_text(encoding="utf-8")
    except FileNotFoundError:
        return None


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
        live_dir: The dir the liveness gate probes, as in `read_answer`.

    Returns:
        The answer, consumed; None after ten minutes, on a stop, or once the front-end has
        stayed dead past `FRONTEND_DEAD_GRACE_S`.
    """
    return _await_answer(
        session_dir / STEER_ANSWER_FILE,
        live_dir or session_dir,
        interrupted=interrupted or worker_stop(session_dir).interrupted,
        timeout_s=600.0,
        poll_s=0.2,
        dead_grace_s=FRONTEND_DEAD_GRACE_S,
    )
