# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The `claude_code` provider: the worker on the operator's Claude Code login.

One long-lived `claude -p` process per worker execution, driven over stream-json.
agent6 is its only tool source: it serves the sdk-type MCP server `agent6` on the
same pipes and answers each `tools/call` with the result the loop dispatched. A
tool round returns while the CLI is blocked on its first `tools/call`; the next
call answers every pending request in order, with later notice text in a user line
before the last answer. When the CLI refused the whole round, that text waits for a
later answer or for the turn's end, where it starts a turn whose first round joins
the reply. A cut reply ends the process after the plan reading instead of
letting the CLI continue the turn. A call that passes no tools is one process per call.

The process continues only when the new history extends what this session
produced; anything else (resume, fork, a compaction restart, a retried or
interrupted call, a tool-list or system change, a live context near the window)
respawns it on the history rendered as one user message.

Spend is plan-metered: every round records $0 with the plan windows from the CLI's
`rate_limit_event`, and a round without a reading fails closed. The child runs
unjailed as the operator with every Claude Code capability off: argv is operator
config and literals, the system prompt travels in a 0600 file inside a private
empty cwd, prompts and tool results travel on stdin, and the environment is
curated. Of the handshake's account block only the email is kept, in memory, to
scrub it from returned text (docs/security.md).
"""

from __future__ import annotations

import dataclasses
import os
import queue
import re
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

from agent6 import budget as agent6_budget
from agent6 import budget_usage, json_input, json_shape, kinds, portable
from agent6.providers import (
    claude_code_protocol,
    claude_code_session,
    claude_code_stream,
    claude_code_wire,
    provider_types,
    request_headers,
    stream_lifecycle,
)
from agent6.sandbox import jail_launcher, jail_sweep

ENDPOINT_COMPACTION = provider_types.EndpointCompaction(keeps_session=True)

# A reading follows message_stop within milliseconds (4 ms measured on CLI 2.1.251), so one
# tick covers it; a process's first round always gets one, inside the grace or not meterable.
_PLAN_READING_DRAIN_S = stream_lifecycle.STREAM_WATCHDOG_TICK_S
_PLAN_READING_GRACE_S = 3.0
# The reserve the compaction thresholds keep below the window; past it the session restarts.
_CONTEXT_RESERVE_TOKENS = 16_384


# `claude --model` runs outside the jail, so an id the run's model names keeps to these characters.
_MODEL_ID = re.compile(r"[A-Za-z][A-Za-z0-9._-]{0,41}")


def model_id_refusal(provider: str, model: str) -> str | None:
    """Return why an id the run's model names cannot run, or None when it can.

    Args:
        provider: The provider's config name.
        model: The model id.

    Returns:
        The refusal, or None.
    """
    if _MODEL_ID.fullmatch(model):
        return None
    return (
        f"invalid model id {f'{provider}/{model}'!r}: a {provider} model id named in the parallel"
        " tool's spec starts with a letter, holds only letters, digits, '.', '-' and '_', and is"
        " at most 42 characters long. A model id of another form runs only through a configured"
        " role: name the role in the spec"
    )


def no_models_text(provider: str, role: str = "") -> str:
    """Return why a Claude Code provider's model list is empty and which id to give instead.

    Args:
        provider: The provider's config name.
        role: The role the command to type sets; "" at a prompt that takes the id itself.

    Returns:
        The sentence.
    """
    if role:
        return (
            f"no known models for {provider}: Claude Code lists none and resolves the id itself."
            f" Set one with: agent6 model {role} {provider}/<model>, an id its --model flag accepts"
        )
    return (
        f"No known models for {provider}: Claude Code lists none."
        " Type an id its --model flag accepts."
    )


def _missing_binary(binary: str) -> str:
    """Return the remedy for a binary not on PATH."""
    return (
        f"Claude Code binary {binary!r} not found on PATH; install Claude Code and sign in"
        " (`claude auth login`), or set [providers.<name>].binary"
    )


def login_status(binary: str, *, timeout_s: float = 20.0) -> str | None:
    """Check the binary's login.

    Only `loggedIn` is read; the body's email and org are never returned or logged.

    Args:
        binary: The Claude Code binary.
        timeout_s: How long the status command may take.

    Returns:
        None when signed in, else the remedy.
    """
    argv = [binary, "auth", "status", "--json"]
    try:
        proc = subprocess.run(  # noqa: PLW1510 - a signed-out login exits 1 with a JSON body
            argv, env=claude_code_wire.child_env(), capture_output=True, timeout=timeout_s
        )
    except FileNotFoundError:
        return _missing_binary(binary)
    except subprocess.TimeoutExpired:
        return f"`{binary} auth status --json` did not answer within {timeout_s:.0f}s"
    except OSError as exc:
        return f"`{binary} auth status --json` failed: {exc}"
    try:
        data: object = json_input.loads(proc.stdout.decode(errors="replace"))
    except ValueError as exc:
        tail = proc.stderr.decode(errors="replace").strip()[-400:]
        what, why = (
            ("unreadable JSON", str(exc))
            if isinstance(exc, json_input.JSONLimitError)
            else ("no JSON", tail or "no output")
        )
        return f"`{binary} auth status --json` returned {what} (exit {proc.returncode}): {why}"
    if json_shape.is_object(data) and data.get("loggedIn") is True:
        return None
    return (
        f"Claude Code is not signed in for uid {os.getuid()} (HOME={os.environ.get('HOME', '')}):"
        " run `claude auth login` as that user. agent6 stores no Claude credentials and this"
        " provider uses no API key."
    )


def _int(value: object) -> int:
    """Return a usage value as an int; 0 when absent or not one."""
    if not isinstance(value, (int, float, str)):
        return 0
    try:
        return int(value)
    except ValueError:
        return 0


def _joined(
    first: provider_types.ProviderResponse, last: provider_types.ProviderResponse
) -> provider_types.ProviderResponse:
    """Return the replies of a call's two rounds as one.

    Args:
        first: The prose reply before the held texts.
        last: The reply to them.

    Returns:
        Every block in order and the token counts added up; the rest is the last round's.
    """
    return dataclasses.replace(
        last,
        text="\n\n".join(filter(None, (first.text, last.text))),
        input_tokens=first.input_tokens + last.input_tokens,
        output_tokens=first.output_tokens + last.output_tokens,
        cache_read_tokens=first.cache_read_tokens + last.cache_read_tokens,
        cache_write_tokens=first.cache_write_tokens + last.cache_write_tokens,
        last_prompt_tokens=last.input_tokens + last.cache_read_tokens + last.cache_write_tokens,
        raw={**last.raw, "content": [*first.raw["content"], *last.raw["content"]]},
    )


@dataclasses.dataclass(frozen=True, slots=True)
class ClaudeCodeProvider:
    """The worker on the operator's Claude Code login.

    Attributes:
        model: The model id.
        binary: The Claude Code binary.
        stream_limits: The silences after which the idle watchdog ends a reply.
        effort: The reasoning effort passed on argv.
        transcript_sink: Where each round is recorded.
        provider_name: The configured provider entry; empty for an unnamed direct client.
        role: The `[models]` entry that names the model.
        budget: The run's tracker; None skips metering.
        context_tokens: The model's window; a live context near it restarts the session.
        container: Whether the run's commands run in a container; the prompt then says so.
    """

    fixed_tools: ClassVar[bool] = True
    model: str
    binary: str = "claude"
    stream_limits: kinds.StreamLimits = dataclasses.field(default_factory=kinds.StreamLimits)
    effort: str | None = None
    transcript_sink: provider_types.TranscriptRecorder | None = None
    budget: agent6_budget.BudgetTracker | None = None
    provider_name: str = ""
    role: str = "default"
    context_tokens: int | None = None
    container: bool = False
    # The live session; a list, since the dataclass is frozen.
    _cell: list[claude_code_session.Session | None] = dataclasses.field(
        default_factory=lambda: [None]
    )

    def call(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[provider_types.ToolDefinition] | None = None,
        max_tokens: int = 4096,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        text_delta_callback: Callable[[str], None] | None = None,
        thinking_delta_callback: Callable[[str], None] | None = None,
        should_abort: Callable[[], bool] | None = None,
        should_interrupt: Callable[[], bool] | None = None,
        compaction: provider_types.CompactionRequest | None = None,
        context: request_headers.RequestContext | None = None,
        on_reply: Callable[[], None] | None = None,
    ) -> provider_types.ProviderResponse:
        """Run one round on the worker's process, or one process for a tool-less call.

        Args:
            system: The system prompt.
            messages: The conversation in Anthropic shape.
            tools: The tools the model may call; none means a one-process side call.
            max_tokens: Ignored; the binary owns sampling.
            temperature: Ignored; the binary owns sampling.
            reasoning_effort: Must match the level passed at spawn.
            text_delta_callback: Receives visible text as it streams.
            thinking_delta_callback: Receives reasoning text as it streams.
            should_abort: Polled each tick; True abandons the turn.
            should_interrupt: Polled each tick; True ends the turn to steer.
            compaction: The history operation on a supporting endpoint.
            context: The application's context for the call; None outside a conversation.
            on_reply: Observe the first nonempty text or thinking delta without its content.

        Returns:
            The round's response.

        Raises:
            ProviderError: The run is over budget, the child failed, or the round
                could not be metered.
        """
        del max_tokens, temperature
        if reasoning_effort is not None and reasoning_effort != self.effort:
            raise provider_types.ProviderError(
                f"Claude Code takes effort at startup ({self.effort or 'model default'});"
                f" cannot set {reasoning_effort!r} per call. Set the role's effort instead.",
                fatal=True,
            )
        if self.budget is not None:
            self.budget.check()
        tool_list = list(tools or ())
        watch = claude_code_session.Watch(should_abort, should_interrupt, self.stream_limits)
        s = self._cell[0] if tool_list else None
        try:
            if tool_list:
                s = self._worker_session(s, system, tool_list, messages, watch)
            else:
                # The worker's session, blocked on its tools/call, is untouched.
                s = self._spawn(system, [], messages, watch)
            s.consumed = claude_code_wire.history_skeleton(messages)
            serving = kinds.Serving(model=s.resolved_model or None)
            rounds = [claude_code_stream.Round(serving=serving, on_reply=on_reply)]
            transcript = self._open_transcript(s, system, messages, context)
            with transcript.capture():
                try:
                    resp = self._read_reply(
                        s, rounds, watch, text_delta_callback, thinking_delta_callback
                    )
                finally:
                    transcript.serving = rounds[-1].serving
                    transcript.request_body["stdin"] = list(s.stdin_log)
                    s.stdin_log.clear()
                transcript.response_status = 200
                transcript.response_body = {
                    **resp.raw,
                    "role": "assistant",
                    "stop_reason": resp.stop_reason,
                }
                transcript.usage = resp.usage
        except BaseException:
            if s is not None:
                self._close(s)  # no half-consumed process survives an exceptional exit
            raise
        if not tool_list:
            s.reap()
        return resp

    def close(self) -> None:
        """Kill the worker's child and remove its private directory."""
        if (s := self._cell[0]) is not None:
            self._close(s)

    def _close(self, s: claude_code_session.Session) -> None:
        """Reap a session and forget it when it is the live one."""
        s.reap()
        if self._cell[0] is s:
            self._cell[0] = None

    # ---- process lifecycle -------------------------------------------------

    def _worker_session(
        self,
        s: claude_code_session.Session | None,
        system: str,
        tools: list[provider_types.ToolDefinition],
        messages: Sequence[Mapping[str, Any]],
        watch: claude_code_session.Watch,
    ) -> claude_code_session.Session:
        """Continue the worker's process when the history extends what it produced, else respawn.

        Args:
            s: The live session, or None.
            system: The system prompt.
            tools: The tools offered.
            messages: The new history.
            watch: The wait loop's checks.

        Returns:
            The session to read the round from.
        """
        if (
            s is not None
            and s.proc.poll() is None
            and not s.restart_next
            and s.system == system
            and s.tools == tools
        ):
            tail = claude_code_session.continuation(s, messages)
            if tail is not None:
                claude_code_protocol.continue_session(s, tail, watch)
                return s
        self.close()
        s = self._cell[0] = self._spawn(system, tools, messages, watch)
        return s

    def _spawn(
        self,
        system: str,
        tools: list[provider_types.ToolDefinition],
        messages: Sequence[Mapping[str, Any]],
        watch: claude_code_session.Watch,
    ) -> claude_code_session.Session:
        """Spawn one child through its handshake and the history's `system/init`.

        Args:
            system: agent6's system prompt; a 0600 file in the private cwd holds it as sent.
            tools: The tools offered.
            messages: The history, rendered as one user message.
            watch: The wait loop's checks.

        Returns:
            The session.

        Raises:
            ProviderError: The binary is missing or cannot start, or the child failed
                on the way; a spawned child is reaped.
        """
        private_dir = claude_code_session.PrivateDir.make()
        prompt_file = private_dir.prompt_file
        # A new file lands 0600.
        portable.atomic_write(
            prompt_file, claude_code_wire.system_text(system, container=self.container)
        )
        try:
            proc = subprocess.Popen(
                claude_code_wire.claude_argv(self.binary, self.model, self.effort, prompt_file),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=private_dir.path,
                env=claude_code_wire.child_env(),
                start_new_session=True,
                preexec_fn=jail_launcher.die_with_parent(os.getpid(), sig=signal.SIGKILL),  # noqa: PLW1509
            )
        except FileNotFoundError as exc:
            private_dir.remove()
            raise provider_types.ProviderError(_missing_binary(self.binary), fatal=True) from exc
        except OSError as exc:
            private_dir.remove()
            raise provider_types.ProviderError(f"cannot start {self.binary!r}: {exc}") from exc
        # Unregistered, the child is exactly what the escapee sweep would kill.
        jail_sweep.keep_out_of_the_sweep(proc.pid)
        assert proc.stderr is not None
        tail: list[bytes] = []
        drain = threading.Thread(
            target=portable.drain_stderr,
            args=(proc.stderr, tail),
            kwargs={"close": True},
            name="agent6-claude-stderr",
            daemon=True,
        )
        s = claude_code_session.Session(
            proc=proc,
            private_dir=private_dir,
            set_model=f"agent6 model {self.role} {self.provider_name}/<model>",
            system=system,
            tools=tools,
            lines=queue.Queue(),
            stderr_drain=drain,
            stderr_tail=tail,
        )
        threading.Thread(
            target=claude_code_session.read_stdout,
            args=(s,),
            name="agent6-claude-stdout",
            daemon=True,
        ).start()
        drain.start()
        try:
            claude_code_session.write(
                s,
                {
                    "type": "control_request",
                    "request_id": "init-1",
                    "request": {"subtype": "initialize", "hooks": None},
                },
                log=False,
            )
            while claude_code_protocol.next_line(s, watch).get("type") != "_agent6_handshake_done":
                pass
            claude_code_session.write(
                s, claude_code_wire.user_line(claude_code_wire.render_history(messages))
            )
            while True:
                line = claude_code_protocol.next_line(s, watch)
                if line.get("type") == "system" and line.get("subtype") == "init":
                    claude_code_protocol.audit_init(s, line)
                    return s
                claude_code_protocol.absorb(s, line)
        except BaseException:
            s.reap()
            raise

    # ---- one call's API rounds ------------------------------------------------

    def _read_reply(
        self,
        s: claude_code_session.Session,
        rounds: list[claude_code_stream.Round],
        watch: claude_code_session.Watch,
        text_cb: Callable[[str], None] | None,
        thinking_cb: Callable[[str], None] | None,
    ) -> provider_types.ProviderResponse:
        """Read the call's round, and after a prose round the one its held texts start.

        Args:
            s: The session.
            rounds: The state of the first round; a second round's is appended.
            watch: The wait loop's checks.
            text_cb: Receives visible text as it streams.
            thinking_cb: Receives reasoning text as it streams.

        Returns:
            The reply. No request for held texts follows a cut or a budget cap.
        """
        first = rounds[0]
        reply = self._read_round(s, first, watch, text_cb, thinking_cb)
        over = self.budget is not None and self.budget.is_exhausted()
        if s.pending or not s.held.texts or over or not s.reap.alive:
            return reply
        claude_code_protocol.send_held(s)
        rounds.append(claude_code_stream.Round(serving=first.serving, on_reply=first.on_reply))
        return _joined(reply, self._read_round(s, rounds[-1], watch, text_cb, thinking_cb))

    def _read_round(
        self,
        s: claude_code_session.Session,
        r: claude_code_stream.Round,
        watch: claude_code_session.Watch,
        text_cb: Callable[[str], None] | None,
        thinking_cb: Callable[[str], None] | None,
    ) -> provider_types.ProviderResponse:
        """Read one round to its end and meter it.

        Args:
            s: The session.
            r: The state of this round.
            watch: The wait loop's checks.
            text_cb: Receives visible text as it streams.
            thinking_cb: Receives reasoning text as it streams.

        Returns:
            The round's response.
        """
        plan_before = s.plan
        watch.restart()
        while not r.ended:
            line = claude_code_protocol.next_line(s, watch)
            kind = line.get("type")
            if kind == "stream_event":
                claude_code_stream.stream_event(
                    s, r, line.get("event") or {}, watch, text_cb, thinking_cb
                )
            elif kind == "assistant":
                r.serving = r.serving.observe(line.get("message"))
                r.blocks.extend(
                    claude_code_stream.block(s, b)
                    for b in claude_code_wire.message_blocks(line.get("message") or {})
                )
            elif kind == "result":
                # A turn that ended without a stream: the signed-out synthetic reply.
                claude_code_protocol.check_result(s, line)
                r.stop_reason = r.stop_reason or str(line.get("stop_reason") or "end_turn")
                r.ended = True
            else:
                claude_code_protocol.absorb(s, line)
        ids = tuple(str(b.get("id", "")) for b in r.blocks if b.get("type") == "tool_use")
        if provider_types.cut_by(r.stop_reason) is not None:
            # The CLI starts another round on its own. Wait only for the plan reading.
            self._drain_after_round(s, (), plan_before)
            self._close(s)
            return self._finish_round(s, r, ids, cut_call=not r.started_calls.issubset(ids))
        if not ids:
            self._read_to_result(s, watch)
        self._drain_after_round(s, ids, plan_before)
        s.pending = ids
        return self._finish_round(s, r, ids)

    def _finish_round(
        self,
        s: claude_code_session.Session,
        r: claude_code_stream.Round,
        ids: tuple[str, ...],
        *,
        cut_call: bool = False,
    ) -> provider_types.ProviderResponse:
        """Meter the round and build its response.

        Args:
            s: The session.
            r: The round as read.
            ids: The round's tool_use ids.
            cut_call: Whether the cut left a call without an assistant line.

        Returns:
            The response, with the CLI's own refusals under `refused`.
        """
        input_tokens = _int(r.usage.get("input_tokens"))
        cache_read = _int(r.usage.get("cache_read_input_tokens"))
        cache_write = _int(r.usage.get("cache_creation_input_tokens"))
        output_tokens = _int(r.usage.get("output_tokens"))
        self._record(s, input_tokens, output_tokens, cache_read, cache_write, r.serving)
        live_context = input_tokens + cache_read + cache_write
        # Near the window the next call replays the compacted mirror; a call's last round decides.
        s.restart_next = bool(
            self.context_tokens and live_context > self.context_tokens - _CONTEXT_RESERVE_TOKENS
        )
        return provider_types.ProviderResponse(
            text="\n\n".join(str(b.get("text", "")) for b in r.blocks if b.get("type") == "text"),
            tool_uses=tuple(
                {"id": b.get("id"), "name": b.get("name"), "input": b.get("input")}
                for b in r.blocks
                if b.get("type") == "tool_use"
            ),
            stop_reason=r.stop_reason,
            cut_call=cut_call,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            serving=r.serving,
            raw={
                **r.serving.wire_fields(),
                "content": r.blocks,
                "id": r.message_id,
                "usage": r.usage,
            },
            refused={i: s.refused[i] for i in ids if i in s.refused},
        )

    def _read_to_result(
        self, s: claude_code_session.Session, watch: claude_code_session.Watch
    ) -> None:
        """Read a prose round's `result` line, so a turn error is raised where it happened.

        Args:
            s: The session.
            watch: The wait loop's checks.

        Raises:
            ProviderError: The turn failed, or another round started first.
        """
        while True:
            line = claude_code_protocol.next_line(s, watch)
            if line.get("type") == "result":
                claude_code_protocol.check_result(s, line)
                return
            if line.get("type") in ("stream_event", "assistant"):
                raise provider_types.ProviderError(
                    "claude started another round before reporting the turn's result"
                )
            claude_code_protocol.absorb(s, line)

    def _drain_after_round(
        self,
        s: claude_code_session.Session,
        ids: tuple[str, ...],
        plan_before: budget_usage.PlanUsage | None,
    ) -> None:
        """Wait one drain window for the round's plan reading and the CLI's verdict on its calls.

        The verdict is the `tools/call` of the first accepted call (the rest wait on
        its answer) or the refusal echoes of every call. A line of the next round is
        pushed back for the next read.

        Args:
            s: The session.
            ids: The round's tool_use ids.
            plan_before: The plan reading before the round, to tell a new one.
        """
        deadline = time.monotonic() + (
            _PLAN_READING_GRACE_S if s.plan is None else _PLAN_READING_DRAIN_S
        )
        while True:
            judged = not ids or any(i in s.calls for i in ids) or all(i in s.refused for i in ids)
            if s.plan is not plan_before and judged:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            try:
                line = s.lines.get(timeout=min(remaining, stream_lifecycle.STREAM_WATCHDOG_TICK_S))
            except queue.Empty:
                continue
            if line is None or line.get("type") in (
                "_agent6_error",
                "stream_event",
                "assistant",
                "result",
            ):
                s.pushback.append(line)
                return
            claude_code_protocol.absorb(s, line)

    def _record(
        self,
        s: claude_code_session.Session,
        inp: int,
        out: int,
        cache_read: int,
        cache_write: int,
        serving: kinds.Serving,
    ) -> None:
        """Record the round's spend against the plan window.

        Args:
            s: The session.
            inp: Input tokens.
            out: Output tokens.
            cache_read: Cache-read tokens.
            cache_write: Cache-write tokens.
            serving: The model reported by the process.

        Raises:
            ProviderError: No plan reading (fatal: a retry would bill another round
                into the same absence), or no input usage after the record.
        """
        if self.budget is None:
            return
        if s.plan is None:
            raise provider_types.ProviderError(
                "claude reported no plan window (rate_limit_event) for this round; agent6 meters"
                " this provider by plan window only",
                fatal=True,
            )
        # The round was generated and the plan window moved, whatever the input side reported.
        self.budget.record(
            route=kinds.ModelRoute(self.provider_name, self.model),
            serving=serving,
            input_tokens=inp,
            output_tokens=out,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            plan_usage=s.plan,
        )
        if inp + cache_read + cache_write <= 0:
            raise provider_types.ProviderError(
                "claude reported no usage input tokens for this round; budgeted runs require"
                " provider usage accounting"
            )

    def _open_transcript(
        self,
        s: claude_code_session.Session,
        system: str,
        messages: list[dict[str, Any]],
        context: request_headers.RequestContext | None,
    ) -> provider_types.TranscriptAttempt:
        """Return the round's transcript, including the session id from the handshake."""
        if self.transcript_sink is None:
            return provider_types.TranscriptAttempt()
        return self.transcript_sink.open(
            url=f"claude-code://{s.session_id}",
            call_context=context.call_context if context is not None else None,
            request_headers={},
            request_body={
                "model": self.model,
                "system": claude_code_wire.system_text(system, container=self.container),
                "messages": messages,
                "stdin": list(s.stdin_log),
            },
        )
