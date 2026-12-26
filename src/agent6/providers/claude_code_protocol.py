# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Handle Claude Code control messages, tool continuations and watched line reads."""

from __future__ import annotations

import queue
import subprocess
from collections.abc import Mapping
from typing import Any

from agent6 import json_shape, portable
from agent6.providers import (
    claude_code_session,
    claude_code_stream,
    claude_code_wire,
    provider_types,
    stream_lifecycle,
)


def audit_init(s: claude_code_session.Session, line: Mapping[str, Any]) -> None:
    """Check every `system/init`: the tool set is exactly what agent6 offered.

    Args:
        s: The session; the line's model and session id are stored on it.
        line: The `system/init` line.

    Raises:
        ProviderError: The child exposed another tool set, or resolved an API key
            instead of the login (fatal).
    """
    offered = {td.name for td in s.tools}
    exposed = {str(t) for t in (line.get("tools") or ())}
    if offered and exposed == {f"mcp__{claude_code_wire.MCP_SERVER}__{n}" for n in offered}:
        raise provider_types.ProviderError(
            "The installed Claude Code lists agent6's tools under prefixed names, so it does not"
            " honour `CLAUDE_AGENT_SDK_MCP_NO_PREFIX`. Update Claude Code.",
            fatal=True,
        )
    if exposed != offered:
        extra = ", ".join(sorted(exposed - offered)) or "none"
        missing = ", ".join(sorted(offered - exposed)) or "none"
        raise provider_types.ProviderError(
            f"Claude Code exposed a tool set agent6 did not offer (extra: {extra};"
            f" missing: {missing})",
            fatal=True,
        )
    source = line.get("apiKeySource")
    if source != "none":
        raise provider_types.ProviderError(
            f"Claude Code resolved an API key source ({source}) instead of the subscription"
            " login; agent6 passes no ANTHROPIC_* variable, so the key comes from the Claude"
            " config dir. Remove it there, or sign in with `claude auth login`.",
            fatal=True,
        )
    s.resolved_model = str(line.get("model") or "")
    s.session_id = str(line.get("session_id") or "")


def continue_session(
    s: claude_code_session.Session,
    tail: claude_code_session.Tail,
    watch: claude_code_session.Watch,
) -> None:
    """Send the continuing call: each pending result as its answer, the texts in one user line.

    The line goes just before the turn's last answer, or alone once the last turn has ended.
    After a round the CLI refused whole, its next round already runs. A line written then waits
    inside the CLI, where agent6 cannot see it delivered, so the texts stay held.

    Args:
        s: The live session.
        tail: The results and texts the new history adds.
        watch: The wait loop's checks.

    Raises:
        ProviderError: A result is over the CLI's persist threshold (fatal), or the child
            moved on.
    """
    s.held = s.held.then(tail.said)
    answered = [i for i in s.pending if i not in s.refused]
    for tool_use_id in s.pending:
        if tool_use_id in s.refused:
            # The CLI answered it with its own error and the loop recorded the same.
            del s.refused[tool_use_id]
            continue
        call = await_call(s, tool_use_id, watch)
        content = tail.results[tool_use_id]
        cap = claude_code_wire.TOOL_RESULT_CAP
        size = sum(
            cap.size(str(item.get("text", ""))) for item in content if item.get("type") == "text"
        )
        if size > cap.limit:
            raise provider_types.ProviderError(
                f"a {size}-unit tool result is over Claude Code's {cap.limit}-unit threshold"
                " (UTF-16 units): it would be written under ~/.claude/projects and reach the"
                " model as a 2 KB preview. The loop's result cap for this provider is that"
                " threshold.",
                fatal=True,
            )
        if tool_use_id == answered[-1]:
            # Before the last answer, so that the CLI holds the texts when the round completes.
            send_held(s)
        claude_code_session.write(
            s, claude_code_wire.mcp_answer(call.request_id, call.rpc_id, {"content": content})
        )
    if not s.pending:
        send_held(s)
    s.pending = ()


def send_held(s: claude_code_session.Session) -> None:
    """Write the held texts, if any, as one user line."""
    if s.held.texts:
        claude_code_session.write(s, s.held.user_line())
        s.held = claude_code_session.Said()


def await_call(
    s: claude_code_session.Session,
    tool_use_id: str,
    watch: claude_code_session.Watch,
) -> claude_code_session.ToolCall:
    """Return the `tools/call` for a tool_use id, stashed or the next one the CLI sends.

    Args:
        s: The session.
        tool_use_id: The id of one of the last round's pending calls.
        watch: The wait loop's checks.

    Returns:
        The `tools/call`, taken out of the session's stash.

    Raises:
        ProviderError: The CLI refused the call itself or moved on without it.
    """
    watch.restart()
    while tool_use_id not in s.calls:
        if tool_use_id in s.refused:
            raise provider_types.ProviderError(
                f"claude refused tool call {tool_use_id} itself and moved on"
                f" ({s.refused[tool_use_id]}); agent6's result for it is undeliverable"
            )
        line = next_line(s, watch)
        if line.get("type") in ("stream_event", "assistant", "result"):
            raise provider_types.ProviderError(
                f"claude moved on while tool call {tool_use_id} was unanswered"
                f" ({line.get('type')} arrived)"
            )
        absorb(s, line)
    return s.calls.pop(tool_use_id)


def absorb(s: claude_code_session.Session, line: Mapping[str, Any]) -> None:
    """Handle a line outside a round's stream.

    A tools/call is stashed, a stray can_use_tool denied, any other control
    request refused, a plan reading taken, a refused call noted, and the CLI's
    other echoes and progress lines dropped.

    Args:
        s: The session.
        line: A stdout line of any `type`.
    """
    kind = line.get("type")
    if kind == "control_request":
        control(s, line)
    elif kind == "user":
        claude_code_session.note_refusals(s, line)
    elif kind == "rate_limit_event":
        s.plan = (
            claude_code_wire.plan_usage_from_rate_limit(line.get("rate_limit_info") or {}) or s.plan
        )
    elif kind == "system" and line.get("subtype") == "init":
        audit_init(s, line)
    elif kind == "result":
        check_result(s, line)


def control(s: claude_code_session.Session, line: Mapping[str, Any]) -> None:
    """Handle a control request.

    Args:
        s: The session; a tools/call is stashed on it.
        line: The `control_request` line.

    Raises:
        ProviderError: An MCP request other than a tools/call.
    """
    request = line.get("request") or {}
    rid = str(line.get("request_id", ""))
    subtype = request.get("subtype")
    if subtype == "mcp_message":
        rpc = request.get("message") or {}
        params = rpc.get("params") or {}
        meta = params.get("_meta") or {}
        tool_use_id = str(meta.get("claudecode/toolUseId") or "")
        if rpc.get("method") != "tools/call" or not tool_use_id:
            raise provider_types.ProviderError(
                f"claude sent an unexpected MCP request: {rpc.get('method')!r}"
            )
        s.calls[tool_use_id] = claude_code_session.ToolCall(rid, rpc.get("id"))
    elif subtype == "can_use_tool":
        # The argv's `--allowedTools` pre-approves agent6's tools, so no prompt is for one of them.
        claude_code_session.write(
            s,
            {
                "type": "control_response",
                "response": {
                    "subtype": "success",
                    "request_id": rid,
                    "response": {
                        "behavior": "deny",
                        "message": "agent6 grants no permission at a prompt: its tools are"
                        " pre-approved with --allowedTools",
                    },
                },
            },
        )
    else:
        claude_code_session.write(
            s,
            {
                "type": "control_response",
                "response": {
                    "subtype": "error",
                    "request_id": rid,
                    "error": "unsupported control request",
                },
            },
        )


def check_result(s: claude_code_session.Session, line: Mapping[str, Any]) -> None:
    """Raise a `result` line's error, if it carries one.

    Args:
        s: The session, whose login email is scrubbed from the error.
        line: The `result` line.

    Raises:
        ProviderError: The turn failed; a signed-out login is fatal, and an API
            status carried by the line keeps its retry class.
        RequestTooLongError: The API refused the length of the prompt.
    """
    subtype = str(line.get("subtype") or "")
    if not line.get("is_error") and not subtype.startswith("error"):
        return
    text = claude_code_stream.scrub(s, str(line.get("result") or subtype))
    if "not logged in" in text.lower():
        raise provider_types.ProviderError(
            "Claude Code is not signed in; run `claude auth login` as this user", fatal=True
        )
    status = line.get("api_error_status")
    status = status if isinstance(status, int) else None
    # The CLI calls a result it marks as an error `success` when its own loop ran to the end.
    what = subtype if subtype.startswith("error") else "error"
    where = f" (HTTP {status})" if status else ""
    error = f"claude result {what}{where}: {text[:500]}"
    if text.lower().startswith("prompt is too long"):
        raise provider_types.RequestTooLongError(error, status_code=status)
    if status == 404:
        # The command comes first: a `provider.fatal` row keeps the first 200 characters.
        raise provider_types.ProviderError(
            f"Claude Code did not accept the model. Set one with: {s.set_model}. {text[:500]}",
            status_code=status,
        )
    raise provider_types.ProviderError(error, status_code=status)


def next_line(
    s: claude_code_session.Session,
    watch: claude_code_session.Watch,
) -> dict[str, Any]:
    """Return the next meaningful line, ticking the watch while waiting.

    Args:
        s: The session to read; a pushed-back line comes first.
        watch: The wait loop's checks; a returned line resets its idle clock.

    Returns:
        The line; a plan reading is absorbed and a ping skipped, so neither comes
        back.

    Raises:
        ProviderError: The child exited or wrote an unreadable line.
    """
    while True:
        if s.pushback:
            line = s.pushback.pop()
        else:
            try:
                line = s.lines.get(timeout=stream_lifecycle.STREAM_WATCHDOG_TICK_S)
            except queue.Empty:
                watch.tick()
                continue
        if line is None:
            # stdout closes a moment before the exit status lands.
            try:
                rc: int | None = s.proc.wait(timeout=claude_code_session.KILL_GRACE_S)
            except subprocess.TimeoutExpired:
                rc = None
            # A tail read before the drain's EOF misses the child's last words.
            s.stderr_drain.join(timeout=claude_code_session.KILL_GRACE_S)
            tail = claude_code_stream.scrub(s, portable.stderr_tail(s.stderr_tail)) or "no stderr"
            raise provider_types.ProviderError(f"claude exited {rc}: {tail}")
        kind = line.get("type")
        if kind == "_agent6_error":
            raise provider_types.ProviderError(str(line.get("text")))
        if kind == "rate_limit_event":
            # The CLI repeats a reading while it waits out a window; it is not progress.
            absorb(s, line)
            watch.tick()
            continue
        event = line.get("event")
        if kind == "stream_event" and json_shape.is_mapping(event) and event.get("type") == "ping":
            watch.tick()
            continue
        watch.mark(line)
        return line
