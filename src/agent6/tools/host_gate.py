# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Decide whether a tool may reach a host: the operator's list, the session's answers, the ask.

A host on `sandbox.hosts` passes. Any other follows `sandbox.unlisted_hosts`: `deny` refuses
it, `ask` puts it to the operator, whose answer for the host is remembered under the approval
scope `host.<name>`, and whose "deny unlisted" refuses every other host too, for the session.
The gate looks nothing up: the lookup itself carries the name out.
"""

from __future__ import annotations

import dataclasses
import pathlib

from agent6 import net_safety
from agent6.config import sandbox_config
from agent6.sessions import ipc
from agent6.tools import operator_prompts


@dataclasses.dataclass(frozen=True, slots=True)
class Verdict:
    """Whether the host may be reached, and why not.

    Attributes:
        allowed: The host may be reached.
        refusal: Why it may not, as the tool's error says it; "" when allowed or answered no.
    """

    allowed: bool
    refusal: str = ""


def scope(host: str) -> str | None:
    """Return the approval scope that remembers answers for the host.

    Args:
        host: The host in the ASCII form the request sends.

    Returns:
        `host.<name>`, lowercased without the trailing dot; None for a host that is not a
        name, such as a literal IPv6 address, which is asked about every time.
    """
    name = host.lower().rstrip(".")
    return f"{ipc.HOST_SCOPE_PREFIX}{name}" if net_safety.is_name(name) else None


def _session_refusal(session_dir: pathlib.Path | None, host_scope: str | None) -> str:
    """Return why the session's answers refuse an unlisted host.

    Args:
        session_dir: Where the session's answers live; None remembers none.
        host_scope: The host's approval scope; None for a host that has none.

    Returns:
        The refusal, or "" when no answer refuses the host.
    """
    if session_dir is None:
        return ""
    if ipc.session_deny_set(session_dir, ipc.UNLISTED_HOSTS_SCOPE):
        return "the operator denied unlisted hosts for the session"
    if host_scope and ipc.session_deny_set(session_dir, host_scope):
        return "the operator denied this host for the session"
    return ""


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
    """Pass a listed host, refuse one the session's answers deny, and ask about the rest.

    Args:
        host: The host in the ASCII form the request sends.
        prompt: The approval line.
        sandbox: The run's `[sandbox]` table.
        session_dir: Where the session's answers live; None remembers none.
        prompts: The operator gate.
        answers: The answers the ask offers a host with a scope; one without offers one call's.
        call_id: The tool call the ask gates.

    Returns:
        The verdict.
    """
    if net_safety.is_listed(host, sandbox.hosts):
        return Verdict(allowed=True)
    host_scope = scope(host)
    if refusal := _session_refusal(session_dir, host_scope):
        return Verdict(allowed=False, refusal=refusal)
    if sandbox.unlisted_hosts == "deny":
        return Verdict(
            allowed=False, refusal='it is not in sandbox.hosts and sandbox.unlisted_hosts is "deny"'
        )
    offered = answers if host_scope else ipc.ONE_CALL_ANSWERS
    answer = prompts.approve(prompt, scope=host_scope, answers=offered, call_id=call_id)
    if answer.approved or not answer.standing:
        return Verdict(allowed=answer.approved)
    return Verdict(allowed=False, refusal=_session_refusal(session_dir, host_scope))
