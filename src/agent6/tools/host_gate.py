# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Decide whether a tool may reach a host: the operator's list, the session's answers, the ask.

A host on `sandbox.hosts` passes. Any other follows `sandbox.hosts_unlisted`: `deny` refuses
it, `ask` puts it to the operator, whose answer for the host is remembered under the approval
scope `host.<name>`, and whose "deny unlisted" refuses every other host too, for the session.
A literal address carries the scope `host`, which only "deny unlisted" answers. The gate looks
nothing up: the lookup itself carries the name out.

Under `sandbox.network = "listed"` the proxy's door passes the same list and, under `ask`, a
host the session allows; it never asks. `Noted` keeps what it refused until a command's
result, where the ask runs once per unlisted host.
"""

from __future__ import annotations

import dataclasses
import pathlib
import threading
from collections.abc import Mapping

from agent6 import net_safety
from agent6.config import sandbox_config
from agent6.sandbox import proxy
from agent6.sessions import ipc_approvals
from agent6.tools import operator_prompts

# A command that tries many hosts gets this many lines, then a count.
NOTED_LINES = 20

# A command's ask offers no one-call allow: the connection is refused already.
COMMAND_ANSWERS = ("session", "no", "session-deny", "deny-unlisted")

_UNLISTED_DENIED = 'it is not in sandbox.hosts and sandbox.hosts_unlisted is "deny"'


@dataclasses.dataclass(frozen=True, slots=True)
class Verdict:
    """Whether the host may be reached, and why not.

    Attributes:
        allowed: The host may be reached.
        refusal: Why it may not, as the tool's error says it; "" when allowed, and when no
            setting or standing answer refuses it.
        stopped: A stop ended the ask before the operator answered.
    """

    allowed: bool
    refusal: str = ""
    stopped: bool = False


def scope(host: str) -> str:
    """Return the approval scope that remembers answers for the host.

    Args:
        host: The host in the ASCII form the request sends.

    Returns:
        `host.<name>`, lowercased without the trailing dot; `host` for a host that is not a
        name, such as a literal IPv6 address, whose own answers stand for nothing.
    """
    name = host.lower().rstrip(".")
    return (
        f"{ipc_approvals.HOST_SCOPE_PREFIX}{name}"
        if net_safety.is_name(name)
        else ipc_approvals.UNLISTED_HOSTS_SCOPE
    )


# Why the session's standing answer refuses a host, by the answer.
_SESSION_REFUSALS = {
    "deny-unlisted": "the operator denied unlisted hosts for the session",
    "session-deny": "the operator denied this host for the session",
}


@dataclasses.dataclass(frozen=True, slots=True)
class Taken:
    """What the proxy refused since the previous take.

    Attributes:
        seen: Each refused connection, or a dropped connection's line, once, in the order
            first noted.
        more: How many more there were past `NOTED_LINES`.
    """

    seen: tuple[proxy.Refusal | str, ...] = ()
    more: int = 0

    def unlisted_hosts(self) -> tuple[str, ...]:
        """Return each host the list refused, once, in the order first noted."""
        refused = (r.host for r in self.seen if isinstance(r, proxy.Refusal) and r.unlisted)
        return tuple(dict.fromkeys(refused))


class Noted:
    """The connections the proxy refused since the last `take`, from any thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seen: dict[proxy.Refusal | str, None] = {}
        self._more = 0

    def refused(self, refusal: proxy.Refusal) -> None:
        """Note a refused connection."""
        self._note(refusal)

    def failed(self, exc: BaseException) -> None:
        """Note a connection the proxy dropped on an unexpected error."""
        self._note(f"the proxy dropped a connection on an error: {exc!r}")

    def take(self) -> Taken:
        """Return what was noted since the last take, and forget it."""
        with self._lock:
            taken = Taken(seen=tuple(self._seen), more=self._more)
            self._seen.clear()
            self._more = 0
        return taken

    def _note(self, seen: proxy.Refusal | str) -> None:
        with self._lock:
            if seen in self._seen:
                return
            if len(self._seen) < NOTED_LINES:
                self._seen[seen] = None
            else:
                self._more += 1


def lines(taken: Taken, verdicts: Mapping[str, Verdict]) -> tuple[str, ...]:
    """Return a command result's lines for what was taken.

    Args:
        taken: What the proxy refused since the previous result.
        verdicts: The ask's verdict for each of `taken.unlisted_hosts()`.

    Returns:
        One line for each refusal or dropped connection, then the count of the rest.
    """
    out: list[str] = []
    for seen in taken.seen:
        if isinstance(seen, str):
            out.append(seen)
        elif not seen.unlisted:
            out.append(f"refused {seen.host}:{seen.port}: {seen.reason}.")
        else:
            verdict = verdicts[seen.host]
            if verdict.allowed:
                why = "not in sandbox.hosts; allowed now for this session, run the command again"
            else:
                why = verdict.refusal or "not in sandbox.hosts; not approved"
            out.append(f"refused {seen.host}:{seen.port}: {why}.")
    if taken.more:
        out.append(f"and {taken.more} more refused connections")
    return tuple(out)


def _settled(host: str, sandbox: sandbox_config.SandboxConfig) -> Verdict | None:
    """Return the verdict the list or `sandbox.hosts_unlisted = "deny"` gives; None for `ask`."""
    if net_safety.is_listed(host, sandbox.hosts):
        return Verdict(allowed=True)
    if sandbox.hosts_unlisted == "deny":
        return Verdict(allowed=False, refusal=_UNLISTED_DENIED)
    return None


def passes(
    host: str, sandbox: sandbox_config.SandboxConfig, session_dir: pathlib.Path | None
) -> bool:
    """Return whether the proxy's door lets a connection to the host through, without asking.

    Args:
        host: The CONNECT host, a validated name.
        sandbox: The run's `[sandbox]` table.
        session_dir: Where the session's answers live; None passes the list alone.

    Returns:
        True for a listed host, and under `ask` for a host the session allows.
    """
    settled = _settled(host, sandbox)
    if settled is not None:
        return settled.allowed
    # The one reader of the markers: a deny of the host or of every unlisted host wins.
    return (
        session_dir is not None
        and ipc_approvals.standing_answer(session_dir, scope(host)) == "session"
    )


def door(
    sandbox: sandbox_config.SandboxConfig, noted: Noted, session_dir: pathlib.Path | None
) -> proxy.Policy:
    """Return the proxy's policy: `passes` decides, and `noted` keeps each refusal.

    Args:
        sandbox: The run's `[sandbox]` table.
        noted: Where each refusal and failure goes.
        session_dir: Where the session's answers live; None passes the list alone.

    Returns:
        The policy, with the system's resolver and dialer.
    """
    return proxy.Policy(
        allowed=lambda host: passes(host, sandbox, session_dir),
        refused=noted.refused,
        failed=noted.failed,
    )


def check(
    host: str,
    prompt: str,
    *,
    sandbox: sandbox_config.SandboxConfig,
    session_dir: pathlib.Path | None,
    prompts: operator_prompts.OperatorPrompts,
    answers: tuple[str, ...],
    call_id: int | None,
) -> Verdict:
    """Pass a listed host, refuse one the setting or the session's answers deny, ask the rest.

    Args:
        host: The host in the ASCII form the request sends.
        prompt: The approval line.
        sandbox: The run's `[sandbox]` table.
        session_dir: Where the session's answers live; None remembers none.
        prompts: The operator gate.
        answers: The answers the ask offers a named host; a literal address offers one call's.
        call_id: The tool call the ask gates.

    Returns:
        The verdict.
    """
    settled = _settled(host, sandbox)
    if settled is not None:
        return settled
    host_scope = scope(host)
    offered = answers if ipc_approvals.is_host_scope(host_scope) else ipc_approvals.ONE_CALL_ANSWERS
    # `approve` answers from the session's standing answer, read again once the gate is free.
    answer = prompts.approve(prompt, scope=host_scope, answers=offered, call_id=call_id)
    if answer.approved:
        return Verdict(allowed=True)
    standing = (
        ipc_approvals.standing_answer(session_dir, host_scope) if session_dir is not None else ""
    )
    refusal = _SESSION_REFUSALS.get(standing, "")
    return Verdict(allowed=False, refusal=refusal, stopped=answer.stopped)
