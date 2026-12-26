# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The SSE lifecycle the HTTP providers' streaming paths share.

The event framing, an idle watchdog that heartbeats cannot satisfy, operator stop
and steer ending an in-flight turn, and the teardown classified into
`ProviderAborted`, `ProviderInterrupted` or a retryable `ProviderError`; what an
event means stays per provider.

httpx2's read timeout resets on every byte, and gateways send heartbeat bytes
(`:` comment lines every ~15s, Anthropic `ping` events) while an upstream model
hangs, so a wedged stream never times out on its own. The consume loop marks each
meaningful event on a `StreamClock` and a watchdog thread closes the response once
the gap exceeds the phase's budget: patient before the first output token
(prefill), tight once output flows, and patient again inside a thinking or
tool-call block. Claude Code uses the same clock for its stdout lines.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import socket
import threading
import time
from collections.abc import Callable, Generator, Mapping
from typing import Any

import httpx2

from agent6 import budget as agent6_budget
from agent6 import budget_usage, kinds, media
from agent6.providers import provider_types, request_headers, transport

# The tick also bounds how long a stop or steer waits; a quarter second reads as immediate.
STREAM_WATCHDOG_TICK_S = 0.25
_ERROR_BODY_PREFIX_BYTES = 8192
_ERROR_ENVELOPE_BYTES = 64 * 1024


@contextlib.contextmanager
def http_stream(
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    content: bytes,
    timeout: float,
    on_connect: Callable[[socket.socket], None],
) -> Generator[httpx2.Response]:
    """Open a streaming request; the seam tests stub in place of `httpx2`.

    The connect phase gets its own bound. The watchdog has no socket to shut down
    until the connect returns, so httpx2 must cut a blackholed connect.

    Args:
        method: The HTTP method.
        url: The URL.
        headers: The request headers.
        content: The request body.
        timeout: The read budget in seconds.
        on_connect: Receives the TCP socket before the TLS handshake and the request.

    Yields:
        The open response.
    """

    def trace(event: str, info: dict[str, Any]) -> None:
        if event.endswith(".connect_tcp.complete"):
            on_connect(info["return_value"].get_extra_info("socket"))

    with (
        httpx2.Client(trust_env=transport.trust_env_for(url)) as client,
        client.stream(
            method,
            url,
            headers=headers,
            content=content,
            timeout=transport.granular_timeout(timeout),
            follow_redirects=False,
            extensions={"trace": trace},
        ) as resp,
    ):
        yield resp


def bounded_lines(
    resp: httpx2.Response, *, max_line_bytes: int = 8 * 1024 * 1024
) -> Generator[str]:
    """Iterate the response's lines with a ceiling on each; every consume loop reads through it.

    A line that never ends is bounded by the watchdog, since `iter_lines` reads it
    whole first.

    Args:
        resp: The open response.
        max_line_bytes: The ceiling.

    Yields:
        Each line.

    Raises:
        ProviderError: A line exceeded the ceiling (retryable).
    """
    for line in resp.iter_lines():
        if len(line) * 4 > max_line_bytes and len(line.encode("utf-8")) > max_line_bytes:
            raise provider_types.ProviderError(
                f"stream frame exceeded {max_line_bytes} bytes; refusing to buffer it"
            )
        yield line


def sse_events(
    resp: httpx2.Response, *, max_event_bytes: int = 8 * 1024 * 1024
) -> Generator[tuple[str, str]]:
    """Frame the response's SSE events.

    Several `data:` fields in one event join with newlines, and an event is
    dispatched only at its blank-line boundary, so a stream cut mid-event ends
    with no event. Comments and unused fields are ignored.

    Args:
        resp: The open response.
        max_event_bytes: The ceiling on one event's data.

    Yields:
        Each event's name and its complete data payload.

    Raises:
        ProviderError: An event exceeded the ceiling (retryable).
    """
    event_type = ""
    data: list[str] = []
    size = 0
    for line in bounded_lines(resp):
        if not line:
            if data:
                yield event_type, "\n".join(data)
            event_type = ""
            data = []
            size = 0
            continue
        if line.startswith(":"):
            continue
        field, separator, value = line.partition(":")
        if separator and value.startswith(" "):
            value = value[1:]
        if field == "event":
            event_type = value
        elif field == "data":
            size += len(value)
            if size > max_event_bytes:
                raise provider_types.ProviderError(
                    f"SSE event exceeded {max_event_bytes} bytes; refusing to buffer it"
                )
            data.append(value)


# A clipped echo cannot be matched against the complete payload safely.
_MEDIA_ERROR_OMITTED = "error body omitted: the 8 KiB excerpt may end inside a media payload"


def _error_body(
    resp: httpx2.Response, request: dict[str, Any], headers: dict[str, str]
) -> tuple[str, str]:
    """Return the bounded body for classification and the scrubbed excerpt for recording."""
    limit = (
        _ERROR_ENVELOPE_BYTES if resp.status_code in (400, 413, 422) else _ERROR_BODY_PREFIX_BYTES
    )
    body = bytearray()
    for chunk in resp.iter_bytes():
        remaining = limit - len(body)
        body.extend(chunk[:remaining])
        if len(body) == limit:
            break
    envelope = body.decode("utf-8", errors="replace")
    if len(body) >= _ERROR_BODY_PREFIX_BYTES and media.input_modalities(request):
        return envelope, _MEDIA_ERROR_OMITTED
    text = provider_types.scrub_secret_values(envelope, headers)
    clean = media.omit_payloads({"request": request, "error": text})
    excerpt = str(clean["error"]).encode("utf-8")[:_ERROR_BODY_PREFIX_BYTES]
    return envelope, excerpt.decode("utf-8", errors="ignore")


class StreamClock:
    """The idle bookkeeping the consume loop feeds and the watchdog reads.

    Heartbeats are never marked: they are the bytes that mask a wedged upstream.

    Attributes:
        last_data_at: The monotonic time of the last meaningful wire event.
    """

    __slots__ = ("_block_phase", "_limits", "_seen_output", "last_data_at")

    def __init__(self, limits: kinds.StreamLimits) -> None:
        self._limits = limits
        self.last_data_at = time.monotonic()
        self._seen_output = threading.Event()
        self._block_phase: str | None = None

    def mark_data(self) -> None:
        """Mark a meaningful wire event."""
        self.last_data_at = time.monotonic()

    def mark_output(self) -> None:
        """Mark the first real content (text, reasoning or tool tokens); prefill is over."""
        self._seen_output.set()

    def enter_block(self, phase: str) -> None:
        """Start the longer wait for a thinking or tool-call block."""
        self._block_phase = phase

    def exit_block(self) -> None:
        """Restore the idle budget outside the block."""
        self._block_phase = None

    def idle_budget(self) -> tuple[float, str, str]:
        """Return the active idle timeout and its source.

        Returns:
            The timeout in seconds, the stream phase and the provider config key.
        """
        if (phase := self._block_phase) is not None:
            return self._limits.block_idle_timeout_s, phase, "stream_block_idle_timeout_s"
        if self._seen_output.is_set():
            return self._limits.idle_timeout_s, "mid-stream", "stream_idle_timeout_s"
        return (
            self._limits.first_token_timeout_s,
            "before any data (prefill)",
            "stream_first_token_timeout_s",
        )


def safe_poll(fn: Callable[[], bool] | None) -> bool:
    """Return an operator-state callback's answer; absent or raising, it reads False."""
    if fn is None:
        return False
    try:
        return fn()
    except Exception:
        return False


def record_billed_usage(
    budget: agent6_budget.BudgetTracker | None,
    route: kinds.ModelRoute,
    *,
    serving: kinds.Serving = kinds.UNREPORTED,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    cost_usd: float | None = None,
    plan_usage: budget_usage.PlanUsage | None = None,
    web_searches: int = 0,
    answered: bool = False,
) -> None:
    """Record what a call that did not complete already cost.

    A stream that dies after the provider reported usage has been billed, and every
    retry is billed again; counting only completed calls would hide that spend from
    `max_usd`. A stream cut before the model finished that reported nothing records
    nothing; once the model finished its answer, a call that reported nothing counts as a
    call of unknown cost. A reported plan window or a hosted search counts as a report
    even without token counts.

    Args:
        budget: The run's tracker; None records nothing.
        route: The provider and model billed.
        serving: Facts the endpoint reported before the stream ended.
        input_tokens: Prompt tokens reported.
        output_tokens: Completion tokens reported.
        cache_read_tokens: Cache-read tokens reported.
        cache_write_tokens: Cache-write tokens reported.
        cost_usd: The gateway-reported cost, including zero; None means unreported.
        plan_usage: The plan window the response reported.
        web_searches: The hosted web searches the stream ran before it ended.
        answered: The model finished its answer, so the provider billed the call.
    """
    if budget is None:
        return
    if (
        plan_usage is None
        and cost_usd is None
        and not web_searches
        and not (input_tokens or output_tokens or cache_read_tokens or cache_write_tokens)
    ):
        if answered:
            budget.record_unreported(route)
        return
    budget.record(
        route=route,
        serving=serving,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        cost_usd=cost_usd,
        plan_usage=plan_usage,
        web_searches=web_searches,
    )


@dataclasses.dataclass(slots=True)
class _Watchdog:
    """The thread that cuts one call: what it can cut, and why it did.

    A stop or a steer counts once the connection is open, an idle limit once the response is.

    Attributes:
        call: The call it watches.
        clock: The idle bookkeeping of the call's reply.
        connection: The call's TCP connection; None while it connects.
        resp: The call's response; None until the headers arrive.
        aborted: An operator stop cut the call.
        interrupted: An operator steer cut the call.
        expired: The idle budget that cut the call.
        ended: Set when the call is over.
    """

    call: SseCall
    clock: StreamClock
    connection: socket.socket | None = None
    resp: httpx2.Response | None = None
    aborted: bool = False
    interrupted: bool = False
    expired: tuple[float, str, str] | None = None
    ended: threading.Event = dataclasses.field(default_factory=threading.Event)

    def connected(self, sock: socket.socket) -> None:
        """Keep a second descriptor of the connection, since a TLS handshake empties `sock`."""
        self.connection = sock.dup()

    def watch(self) -> None:
        """Cut the call at the first tick that finds a reason to."""
        while not self.ended.wait(STREAM_WATCHDOG_TICK_S):
            resp = self.resp
            if self.connection is None and resp is None:
                continue  # Still connecting: there is nothing to cut.
            if safe_poll(self.call.should_abort):
                self.aborted = True
            elif safe_poll(self.call.should_interrupt):
                self.interrupted = True
            elif resp is None:
                continue  # The read timeout bounds the wait for the headers.
            else:
                budget = self.clock.idle_budget()
                if time.monotonic() - self.clock.last_data_at <= budget[0]:
                    continue
                self.expired = budget
            # Closing the response alone leaves a read blocked in another thread.
            if self.connection is not None:
                with contextlib.suppress(OSError):
                    self.connection.shutdown(socket.SHUT_RDWR)
            if resp is not None:
                with contextlib.suppress(Exception):
                    resp.close()
            return

    def raise_cut(self, cause: Exception | None = None) -> None:
        """Raise why the call was cut; one that was not cut passes.

        Args:
            cause: The transport error the cut surfaced as.

        Raises:
            ProviderInterrupted: An operator steer cut the call.
            ProviderAborted: An operator stop cut the call.
            ProviderIdleError: An idle limit cut the call.
        """
        if self.interrupted:
            raise provider_types.ProviderInterrupted("steer requested mid-stream") from cause
        if self.aborted:
            raise provider_types.ProviderAborted("run stopped by operator") from cause
        if self.expired is not None:
            phase_s, where, key = self.expired
            self.call.record(
                status=0,
                response=f"SSE idle watchdog: no data event for {phase_s:g}s {where} ({key}).",
            )
            raise provider_types.ProviderIdleError(
                f"{self.call.api_label} SSE stream idle for >{phase_s:g}s {where} ({key})."
            ) from cause

    def close(self) -> None:
        """End the thread and let go of the connection."""
        self.ended.set()
        if self.connection is not None:
            self.connection.close()


@dataclasses.dataclass(slots=True)
class SseCall:
    """One provider SSE request, as the shared lifecycle needs it.

    Attributes:
        api_label: The name that leads API error messages ("OpenAI", "Anthropic").
        backend: The wire format ("openai", "anthropic", "chatgpt", "responses").
        url: The URL dialled.
        headers: The request headers.
        body: The request body.
        timeout_s: The read budget in seconds.
        stream_limits: The silences after which the idle watchdog ends the reply.
        transcript_sink: Where the round-trip is recorded; None records nothing.
        should_abort: Polled each watchdog tick; True ends the turn as aborted.
        should_interrupt: Polled each watchdog tick; True ends the turn as interrupted.
        response_headers: Receives the response headers once the stream opens.
        facts: The HTTP attempt's identity and call context, when supplied.
        transcript: The attempt's response evidence, finalized by `recording`.
    """

    api_label: str
    backend: str
    url: str
    headers: dict[str, str]
    body: dict[str, Any]
    timeout_s: float
    stream_limits: kinds.StreamLimits
    transcript_sink: provider_types.TranscriptRecorder | None
    should_abort: Callable[[], bool] | None
    should_interrupt: Callable[[], bool] | None
    response_headers: Callable[[Mapping[str, str]], None] | None = None
    facts: request_headers.RequestFacts | None = None

    transcript: provider_types.TranscriptAttempt = dataclasses.field(
        default_factory=provider_types.TranscriptAttempt, init=False
    )

    @contextlib.contextmanager
    def recording(self) -> Generator[None]:
        """Open the transcript before send and finalize after parsing and usage accounting.

        Yields:
            Control to the provider's attempt scope.
        """
        if self.transcript_sink is not None:
            context = self.facts.context if self.facts is not None else None
            self.transcript = self.transcript_sink.open(
                url=self.url,
                call_context=context.call_context if context is not None else None,
                request_id=self.facts.request_id if self.facts is not None else "",
                request_headers=self.headers,
                request_body=self.body,
            )
        else:
            self.transcript.request_headers = self.headers
        self.transcript.serving = kinds.Serving(
            requested_tier=provider_types.requested_tier(self.backend, self.body)
        )
        with self.transcript.capture():
            yield

    def record(self, *, status: int, response: dict[str, Any] | str) -> None:
        """Retain the response body for the attempt's final rewrite."""
        if (
            isinstance(response, str)
            and len(response) >= _ERROR_BODY_PREFIX_BYTES
            and media.input_modalities(self.body)
        ):
            response = _MEDIA_ERROR_OMITTED
        self.transcript.response_status = self.transcript.response_status or status
        self.transcript.response_body = response

    def run(self, consume: Callable[[httpx2.Response, StreamClock], None]) -> None:
        """Open the stream, run the consumer under the watchdog and classify the teardown.

        The consumer parses the provider's events and marks the clock; accumulation
        happens in its closure.

        Args:
            consume: Reads the open response to its end.

        Raises:
            ProviderInterrupted: The operator asked to steer mid-call.
            ProviderAborted: The operator stopped the run mid-call.
            ProviderIdleError: The idle watchdog ended the reply.
            ProviderError: An API error status, a transport error or a malformed
                2xx frame (a shape error from the consumer is
                normalised here so it never bypasses the retry wrapper); one the
                consumer raises itself propagates unchanged.
        """
        clock = StreamClock(self.stream_limits)
        watchdog = _Watchdog(self, clock)
        threading.Thread(
            target=watchdog.watch, name=f"agent6-{self.backend}-sse-watchdog", daemon=True
        ).start()
        try:
            with http_stream(
                "POST",
                self.url,
                headers=self.headers,
                content=json.dumps(self.body).encode("utf-8"),
                timeout=self.timeout_s,
                on_connect=watchdog.connected,
            ) as resp:
                watchdog.resp = resp
                self.transcript.response_status = resp.status_code
                self.transcript.response_headers = dict(resp.headers)
                if self.response_headers is not None:
                    self.response_headers(resp.headers)
                if 300 <= resp.status_code < 400:
                    raise provider_types.ProviderError(
                        f"provider redirected (HTTP {resp.status_code}); refusing to follow with"
                        " credentials (the Location is not shown: it may echo them)",
                        status_code=resp.status_code,
                    )
                if not 200 <= resp.status_code < 300:
                    envelope, error_body = _error_body(resp, self.body, self.headers)
                    self.record(status=resp.status_code, response=error_body)
                    excerpt = transport.error_excerpt(
                        resp,
                        error_body,
                        lambda text: provider_types.scrub_secret_values(text, self.headers),
                    )
                    refusal = provider_types.response_error(
                        envelope,
                        f"{self.api_label} API error {resp.status_code}: {excerpt}",
                        status_code=transport.error_status(resp.status_code, envelope),
                        tier_refused=provider_types.refuses_service_tier(
                            envelope, resp.status_code
                        ),
                        retry_after_s=provider_types.parse_retry_after(resp.headers),
                        error_body=error_body,
                    )
                    raise refusal
                try:
                    consume(resp, clock)
                except provider_types.WIRE_SHAPE_ERRORS as exc:
                    raise provider_types.ProviderError(
                        f"{self.api_label} stream frame did not match the wire shape:"
                        f" {exc!r} (malformed 2xx event; retryable)"
                    ) from exc
                # A cross-thread close may end iteration as a clean EOF rather than an HTTPError.
                watchdog.raise_cut()
        except httpx2.HTTPError as exc:
            watchdog.raise_cut(exc)
            self.record(status=0, response=f"HTTPError: {exc}")
            raise provider_types.ProviderError(
                f"HTTP error streaming from {self.url} ({self.backend} format): {exc}"
            ) from exc
        finally:
            watchdog.close()
