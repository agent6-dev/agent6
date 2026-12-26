# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Exchange approval answers and apply standing decisions and away mode."""

from __future__ import annotations

import contextlib
import dataclasses
import math
import os
import pathlib
from collections.abc import Callable, Collection
from typing import Literal

from agent6 import paths, portable
from agent6.sessions import ipc

APPROVAL_DIR_NAME = "approvals"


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


def spawned_away() -> str:
    """Return the away answer that the launcher of this process set.

    Returns:
        A value of `AWAY_MODES`, or "" without one. An invalid value reads as unset, never as an
        unattended run having a policy.
    """
    marker = os.environ.get("AGENT6_DETACHED_AWAY", "")
    return marker if marker in AWAY_MODES else ""


def effective_away(session_dir: pathlib.Path) -> str:
    """Return this run's away answer: the env a launcher set, else the recorded one.

    The one owner, so the preflight and the approver agree.

    Args:
        session_dir: The session directory.

    Returns:
        A value of `AWAY_MODES`, or "".
    """
    return spawned_away() or away_mode(session_dir)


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
    return ipc.publish_answer(ipc.answer_path(approvals_dir(session_dir), prompt_id), answer)


def answer_written(session_dir: pathlib.Path, prompt_id: str) -> bool:
    """Return whether an answer to the prompt is on disk; a peek, nothing consumed.

    The terminal prompt polls it, so an answer from another route ends the prompt.

    Args:
        session_dir: The session directory.
        prompt_id: The prompt id.

    Returns:
        True when the answer file exists.
    """
    return ipc.answer_path(approvals_path(session_dir), prompt_id).exists()


def clear_answer(session_dir: pathlib.Path, prompt_id: str) -> None:
    """Drop a pre-existing answer to a prompt, right before the prompt is emitted.

    An execution numbers its approvals in order, so a hostile POST could pre-write the next one
    and auto-approve a command the operator never saw; a legitimate answer is only written after
    the front-end renders the prompt, so none is lost.

    Args:
        session_dir: The session directory.
        prompt_id: The prompt id.
    """
    with contextlib.suppress(OSError):
        ipc.answer_path(approvals_dir(session_dir), prompt_id).unlink(missing_ok=True)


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
shared_standing: dict[pathlib.Path, pathlib.Path] = {}


def share_standing_answers(session_dir: pathlib.Path, run_dir: pathlib.Path) -> None:
    """Hold a session's standing answers in its run's dir, for the life of this process.

    A child calls it once at its start, before its gate, door and tools are built. Nothing is
    written: the same session started on its own, in another process, holds its own answers.

    Args:
        session_dir: The child's session dir.
        run_dir: The dir that holds its run's standing answers.
    """
    shared_standing[session_dir.resolve()] = run_dir


def standing_dir(session_dir: pathlib.Path) -> pathlib.Path:
    """Return the session dir whose markers hold this session's standing answers.

    A run and the sessions dispatched under it share one set, in the run's dir. A session
    that shares none, or whose run's dir is gone, holds its own.

    Args:
        session_dir: The session directory.

    Returns:
        The run's dir this process shares the session's answers with, else `session_dir`.
    """
    if not shared_standing:
        return session_dir
    run_dir = shared_standing.get(session_dir.resolve())
    if run_dir is None or not run_dir.is_dir():
        return session_dir
    return run_dir


def marker_path(session_dir: pathlib.Path, stem: str, scope: str) -> pathlib.Path:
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
    return ipc.contained(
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
    target = marker_path(session_dir, SESSION_ALLOW_FILE, scope)
    paths.mkdir_for_real_user(target.parent)
    portable.atomic_write(target, "1")
    marker_path(session_dir, SESSION_DENY_FILE, scope).unlink(missing_ok=True)


def session_allow_set(session_dir: pathlib.Path, scope: str) -> bool:
    """Return whether the scope's allow marker is set.

    Args:
        session_dir: The session directory.
        scope: The approval scope.

    Returns:
        True when the marker exists.
    """
    return marker_path(session_dir, SESSION_ALLOW_FILE, scope).exists()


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
    target = marker_path(session_dir, SESSION_DENY_FILE, scope)
    paths.mkdir_for_real_user(target.parent)
    portable.atomic_write(target, "1")
    marker_path(session_dir, SESSION_ALLOW_FILE, scope).unlink(missing_ok=True)


def session_deny_set(session_dir: pathlib.Path, scope: str) -> bool:
    """Return whether the scope's deny marker is set.

    Args:
        session_dir: The session directory.
        scope: The approval scope.

    Returns:
        True when the marker exists.
    """
    return marker_path(session_dir, SESSION_DENY_FILE, scope).exists()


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


def effective_run_commands(resolved: str, session_dir: pathlib.Path) -> str:
    """Return the command policy in force right now.

    One answer from the resolved knob, the session choice and the away mode, so every
    consumer agrees. Only `ask` moves: an `allow` or a `deny` is the standing policy.
    `deny` withdraws the tools, the same wiring for `--no-commands`, a session deny and an
    away mode of `deny`.

    Args:
        resolved: `[sandbox].run_commands` as `target_policy.resolve_run_commands` gives it.
        session_dir: The session directory.

    Returns:
        `deny`, `ask` or `allow`.
    """
    if resolved != "ask":
        return resolved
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
    dead_grace_s: float = ipc.FRONTEND_DEAD_GRACE_S,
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
    target = ipc.answer_path(approvals_dir(session_dir), prompt_id)
    txt = ipc.await_answer(
        target,
        live_dir or session_dir,
        timeout_s=timeout_s,
        poll_s=poll_s,
        dead_grace_s=dead_grace_s,
        interrupted=interrupted,
    )
    return None if txt is None else txt.strip().lower()
