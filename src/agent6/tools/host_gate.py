# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Decide whether a tool may reach a host: the operator's list, the session's answers, the ask.

A host on `sandbox.hosts` passes. Any other follows `sandbox.unlisted_hosts`: `deny` refuses
it, `ask` puts it to the operator, whose answer for the host is remembered under the approval
scope `host.<name>`, and whose "deny unlisted" refuses every other host too, for the session.
A literal address carries the scope `host`, which only "deny unlisted" answers. The gate looks
nothing up: the lookup itself carries the name out.

Under `sandbox.network = "listed"` the proxy's door passes the same list and refuses every
other host; `Noted` keeps what it refused for the command's result.
"""

from __future__ import annotations

import dataclasses
import pathlib
import threading

from agent6 import net_safety
from agent6.config import sandbox_config
from agent6.sandbox import proxy
from agent6.sessions import ipc
from agent6.tools import operator_prompts

# A command that tries many hosts gets this many lines, then a count.
NOTED_LINES = 20


@dataclasses.dataclass(frozen=True, slots=True)
class Verdict:
    """Whether the host may be reached, and why not.

    Attributes:
        allowed: The host may be reached.
        refusal: Why it may not, as the tool's error says it; "" when allowed or answered no.
    """

    allowed: bool
    refusal: str = ""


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
        f"{ipc.HOST_SCOPE_PREFIX}{name}" if net_safety.is_name(name) else ipc.UNLISTED_HOSTS_SCOPE
    )


# Why the session's standing answer refuses a host, by the answer.
_SESSION_REFUSALS = {
    "deny-unlisted": "the operator denied unlisted hosts for the session",
    "session-deny": "the operator denied this host for the session",
}


class Noted:
    """The connections the proxy refused since the last `take`, one line each, from any thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._lines: dict[str, None] = {}
        self._more = 0

    def refused(self, refusal: proxy.Refusal) -> None:
        """Note a refused connection."""
        reason = "not in sandbox.hosts" if refusal.unlisted else refusal.reason
        self._note(f"refused {refusal.host}:{refusal.port}: {reason}.")

    def failed(self, exc: BaseException) -> None:
        """Note a connection the proxy dropped on an unexpected error."""
        self._note(f"the proxy dropped a connection on an error: {exc!r}")

    def take(self) -> tuple[str, ...]:
        """Return the lines noted since the last take, each once, and forget them.

        Returns:
            The lines in the order first noted, then how many more there were past
            `NOTED_LINES`.
        """
        with self._lock:
            lines, more = tuple(self._lines), self._more
            self._lines.clear()
            self._more = 0
        return (*lines, f"and {more} more refused connections") if more else lines

    def _note(self, line: str) -> None:
        with self._lock:
            if line in self._lines:
                return
            if len(self._lines) < NOTED_LINES:
                self._lines[line] = None
            else:
                self._more += 1


def door(sandbox: sandbox_config.SandboxConfig, noted: Noted) -> proxy.Policy:
    """Return the proxy's policy: a host on `sandbox.hosts` passes, every other is refused.

    Args:
        sandbox: The run's `[sandbox]` table.
        noted: Where each refusal and failure goes.

    Returns:
        The policy, with the system's resolver and dialer.
    """
    return proxy.Policy(
        allowed=lambda host: net_safety.is_listed(host, sandbox.hosts),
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
    if net_safety.is_listed(host, sandbox.hosts):
        return Verdict(allowed=True)
    if sandbox.unlisted_hosts == "deny":
        return Verdict(
            allowed=False, refusal='it is not in sandbox.hosts and sandbox.unlisted_hosts is "deny"'
        )
    host_scope = scope(host)
    offered = answers if ipc.is_host_scope(host_scope) else ipc.ONE_CALL_ANSWERS
    # `approve` answers from the session's standing answer, read again once the gate is free.
    answer = prompts.approve(prompt, scope=host_scope, answers=offered, call_id=call_id)
    if answer.approved:
        return Verdict(allowed=True)
    standing = ipc.standing_answer(session_dir, host_scope) if session_dir is not None else ""
    return Verdict(allowed=False, refusal=_SESSION_REFUSALS.get(standing, ""))
