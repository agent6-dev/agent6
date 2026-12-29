# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for the shared SSE stream lifecycle (`providers/stream_lifecycle.py`).

The per-provider suites (test_openai_streaming, test_anthropic_streaming,
test_providers_bugfix) exercise event parsing through their providers; these
pin the shared lifecycle itself: the phase-based idle watchdog, operator
stop/steer classification, 4xx surfacing, and transcript records.
"""

from __future__ import annotations

import http.server
import json
import pathlib
import socket
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any, ClassVar, override
from unittest import mock

import httpx2
import pytest

from agent6 import budget as agent6_budget
from agent6 import kinds
from agent6.providers import openai, provider_types, responses, stream_lifecycle


def _serve(resp: object) -> Callable[..., object]:
    """side_effect factory returning ``resp`` for any httpx2.Client.stream call."""

    def factory(*_a: object, **_kw: object) -> object:
        return resp

    return factory


def _call(
    sink: provider_types.TranscriptSink | None = None, **overrides: Any
) -> stream_lifecycle.SseCall:
    kwargs: dict[str, Any] = {
        "api_label": "OpenAI",
        "backend": "openai",
        "url": "https://api.test/v1/chat/completions",
        "headers": {"accept": "text/event-stream"},
        "body": {"model": "m", "stream": True},
        "timeout_s": 5.0,
        "stream_limits": kinds.StreamLimits(),
        "transcript_sink": sink,
        "should_abort": None,
        "should_interrupt": None,
    }
    kwargs.update(overrides)
    return stream_lifecycle.SseCall(**kwargs)


def _drain(resp: httpx2.Response, clock: stream_lifecycle.StreamClock) -> None:
    for _line in resp.iter_lines():
        clock.mark_data()


class _ParkedResponse:
    """A 200 stream that emits `lead_lines` then parks until the watchdog calls `close()`.

    At that point it raises like httpx2 does when the socket is closed mid-read.
    """

    def __init__(self, lead_lines: list[str] | None = None) -> None:
        self.extensions: dict[str, object] = {}
        self.status_code = 200
        self.headers: dict[str, str] = {}
        self._lead = lead_lines or []
        self._closed = threading.Event()

    def __enter__(self) -> _ParkedResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def close(self) -> None:
        self._closed.set()

    def read(self) -> bytes:
        return b""

    def iter_lines(self) -> Iterator[str]:
        yield from self._lead
        if not self._closed.wait(timeout=10.0):
            raise AssertionError("watchdog never closed the response")
        raise httpx2.ReadError("connection closed")


class _CleanlyClosedResponse(_ParkedResponse):
    """A stream whose iterator treats a concurrent close as clean EOF."""

    @override
    def iter_lines(self) -> Iterator[str]:
        yield from self._lead
        if not self._closed.wait(timeout=10.0):
            raise AssertionError("watchdog never closed the response")


class _ErrorResponse:
    def __init__(self, *, status_code: int, body: str, headers: dict[str, str]) -> None:
        self.status_code = status_code
        self._body = body
        self.headers = headers

    def __enter__(self) -> _ErrorResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body.encode("utf-8")

    def iter_bytes(self) -> Iterator[bytes]:
        yield self._body.encode("utf-8")


class _ChunkedErrorResponse(_ErrorResponse):
    def __init__(self) -> None:
        super().__init__(status_code=500, body="", headers={})
        self.chunks_read = 0

    @override
    def read(self) -> bytes:
        raise AssertionError("the streaming error path buffered the whole body")

    @override
    def iter_bytes(self) -> Iterator[bytes]:
        for chunk in (b"a" * 4096, b"b" * 4096, b"c" * 4096):
            self.chunks_read += 1
            yield chunk


def test_idle_kill_before_output_reports_prefill_and_records(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setattr(stream_lifecycle, "STREAM_WATCHDOG_TICK_S", 0.01)
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")

    with (
        mock.patch("httpx2.Client.stream", side_effect=_serve(_ParkedResponse())),
        pytest.raises(
            provider_types.ProviderIdleError, match=r"prefill.*stream_first_token_timeout_s"
        ),
    ):
        call = _call(sink, stream_limits=kinds.StreamLimits(first_token_timeout_s=0.05))
        with call.recording():
            call.run(_drain)

    files = list((tmp_path / "transcripts").glob("*.json"))
    assert len(files) == 1
    doc = json.loads(files[0].read_text(encoding="utf-8"))
    assert doc["response"]["status"] == 200
    assert "idle watchdog" in doc["response"]["body"]
    assert "stream_first_token_timeout_s" in doc["response"]["body"]


def test_idle_kill_after_output_reports_mid_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stream_lifecycle, "STREAM_WATCHDOG_TICK_S", 0.01)
    limits = kinds.StreamLimits(first_token_timeout_s=30.0, idle_timeout_s=0.05)

    def consume(resp: httpx2.Response, clock: stream_lifecycle.StreamClock) -> None:
        for _line in resp.iter_lines():
            clock.mark_data()
            clock.mark_output()

    with (
        mock.patch("httpx2.Client.stream", side_effect=_serve(_ParkedResponse(["data: x"]))),
        pytest.raises(
            provider_types.ProviderIdleError,
            match=r"Anthropic SSE stream idle .* mid-stream.*stream_idle_timeout_s",
        ),
    ):
        _call(api_label="Anthropic", backend="anthropic", stream_limits=limits).run(consume)


def test_idle_budget_prefers_the_thinking_phase_over_mid_stream() -> None:
    # A display:omitted thinking block streams only pings; the patient thinking
    # budget must win over the tight mid-stream budget while it is open, else a
    # long reason false-kills (the sonnet stylebook regression).
    clock = stream_lifecycle.StreamClock(kinds.StreamLimits(1.0, 2.0, 3.0))
    assert clock.idle_budget() == (1.0, "before any data (prefill)", "stream_first_token_timeout_s")
    clock.mark_output()
    assert clock.idle_budget() == (2.0, "mid-stream", "stream_idle_timeout_s")
    clock.enter_block("mid-thinking")
    assert clock.idle_budget() == (3.0, "mid-thinking", "stream_block_idle_timeout_s")
    clock.exit_block()
    assert clock.idle_budget() == (2.0, "mid-stream", "stream_idle_timeout_s")


def test_idle_budget_gives_an_open_tool_call_block_the_block_limit() -> None:
    """Only the open tool call gets the longer wait for its input."""
    clock = stream_lifecycle.StreamClock(kinds.StreamLimits(1.0, 2.0, 3.0))
    clock.mark_output()
    clock.enter_block("mid-tool-call")
    assert clock.idle_budget() == (3.0, "mid-tool-call", "stream_block_idle_timeout_s")
    clock.exit_block()
    assert clock.idle_budget() == (2.0, "mid-stream", "stream_idle_timeout_s")


@pytest.mark.parametrize("backend", ["responses", "openai"])
def test_reasoning_and_tool_frames_switch_the_idle_budget(backend: str) -> None:
    """Reasoning and tool arguments waited only for the prefill or ordinary idle limit."""
    clock = stream_lifecycle.StreamClock(kinds.StreamLimits(120, 45, 200))
    budgets: list[tuple[float, str, str]] = []
    frames: list[dict[str, Any]]
    if backend == "responses":
        provider = responses.ResponsesProvider(api_key="", model="m", base_url="https://api.test")
        frames = [
            {"type": "response.output_item.added", "item": {"type": "reasoning"}},
            {"type": "response.reasoning_summary_text.delta", "delta": "a"},
            {"type": "response.output_item.done", "item": {"type": "reasoning"}},
            {"type": "response.output_item.added", "item": {"type": "function_call"}},
            {"type": "response.function_call_arguments.delta", "delta": "{}"},
            {"type": "response.function_call_arguments.done", "arguments": "{}"},
            {"type": "response.completed", "response": {"status": "completed"}},
        ]
    else:
        provider = openai.OpenAIProvider(api_key="", model="m", base_url="https://api.test")
        frames = [
            {"choices": [{"delta": {"reasoning_content": "a"}}]},
            {"choices": [{"delta": {"reasoning": "b"}}]},
            {"choices": [{"delta": {"content": "c"}}]},
            {
                "choices": [
                    {"delta": {"tool_calls": [{"index": 0, "id": "id", "function": {"name": "f"}}]}}
                ]
            },
            {
                "choices": [
                    {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}}
                ]
            },
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]

    def events(_resp: httpx2.Response) -> Iterator[tuple[str, str]]:
        for frame in frames:
            yield "", json.dumps(frame)
            budgets.append(clock.idle_budget())

    with (
        mock.patch.object(stream_lifecycle, "StreamClock", return_value=clock),
        mock.patch.object(stream_lifecycle, "sse_events", events),
        mock.patch("httpx2.Client.stream", side_effect=_serve(_ParkedResponse())),
    ):
        provider.call(system="s", messages=[], text_delta_callback=print)
    assert budgets == [
        (200, "mid-thinking", "stream_block_idle_timeout_s"),
        (200, "mid-thinking", "stream_block_idle_timeout_s"),
        (45, "mid-stream", "stream_idle_timeout_s"),
        (200, "mid-tool-call", "stream_block_idle_timeout_s"),
        (200, "mid-tool-call", "stream_block_idle_timeout_s"),
        (45, "mid-stream", "stream_idle_timeout_s"),
    ]


@pytest.mark.parametrize("field", ["reasoning", "reasoning_summary_text", "reasoning_text"])
def test_responses_keeps_the_thinking_timeout_until_the_item_ends(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
) -> None:
    """The watchdog cut a reasoning item after 45 seconds between summary parts."""
    monkeypatch.setattr(stream_lifecycle, "STREAM_WATCHDOG_TICK_S", 0.01)
    clock = stream_lifecycle.StreamClock(kinds.StreamLimits())
    summary = field == "reasoning_summary_text"

    def frame(kind: str, **fields: object) -> tuple[str, str]:
        return "data: " + json.dumps({"type": f"response.{kind}", **fields}), ""

    class Reply(_ParkedResponse):
        @override
        def iter_lines(self) -> Iterator[str]:
            item = {"type": "reasoning"}
            yield from frame("output_item.added", output_index=0, item=item)
            parts = ("First", "Second") if summary else ("Raw",)
            for index, text in enumerate(parts):
                part = {"output_index": 0, "summary_index" if summary else "content_index": index}
                if summary:
                    yield from frame("reasoning_summary_part.added", **part)
                yield from frame(f"{field}.delta", delta=text, **part)
                yield from frame(f"{field}.done", text=text, **part)
                if summary:
                    yield from frame("reasoning_summary_part.done", **part)
                if index == 0:
                    clock.last_data_at -= 60
                    if self._closed.wait(0.1):
                        return
                assert clock.idle_budget()[1] == "mid-thinking"
            yield from frame("output_item.done", output_index=0, item=item)
            assert clock.idle_budget()[1] == "mid-stream"
            yield from frame("completed", response={"status": "completed"})

    provider = responses.ResponsesProvider(api_key="", model="m", base_url="https://api.test")
    thinking: list[str] = []
    with (
        mock.patch.object(stream_lifecycle, "StreamClock", return_value=clock),
        mock.patch.object(stream_lifecycle, "http_stream", return_value=Reply()),
    ):
        reply = provider.call(
            system="s",
            messages=[],
            text_delta_callback=print,
            thinking_delta_callback=thinking.append,
        )
    assert thinking == (["First", "\n\n", "Second"] if summary else ["Raw"])
    assert reply.stop_reason == "end_turn"


def test_idle_kill_in_thinking_reports_mid_thinking(monkeypatch: pytest.MonkeyPatch) -> None:
    # With output already seen, a wedged thinking block is bounded by the
    # thinking budget, not the (here deliberately huge) mid-stream one.
    monkeypatch.setattr(stream_lifecycle, "STREAM_WATCHDOG_TICK_S", 0.01)
    limits = kinds.StreamLimits(
        first_token_timeout_s=30.0, idle_timeout_s=30.0, block_idle_timeout_s=0.05
    )

    def consume(resp: httpx2.Response, clock: stream_lifecycle.StreamClock) -> None:
        for _line in resp.iter_lines():
            clock.mark_data()
            clock.mark_output()
            clock.enter_block("mid-thinking")

    with (
        mock.patch("httpx2.Client.stream", side_effect=_serve(_ParkedResponse(["data: x"]))),
        pytest.raises(
            provider_types.ProviderIdleError,
            match=r"Anthropic SSE stream idle .* mid-thinking.*stream_block_idle_timeout_s",
        ),
    ):
        _call(api_label="Anthropic", backend="anthropic", stream_limits=limits).run(consume)


@pytest.mark.parametrize(
    ("poll", "error"),
    [
        ("should_abort", provider_types.ProviderAborted),
        ("should_interrupt", provider_types.ProviderInterrupted),
    ],
)
def test_a_cancel_wakes_a_silent_stream(poll: str, error: type[Exception]) -> None:
    """A blocked socket read must end without waiting for a heartbeat or the read timeout."""
    release = threading.Event()

    class Silent(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            release.wait(4)

    with http.server.HTTPServer(("127.0.0.1", 0), Silent) as server:
        worker = threading.Thread(target=server.handle_request)
        worker.start()
        reading = 0.0

        def drain(resp: httpx2.Response, clock: stream_lifecycle.StreamClock) -> None:
            nonlocal reading
            reading = time.monotonic()
            _drain(resp, clock)

        def cancel() -> bool:
            return reading != 0 and time.monotonic() - reading >= 0.1

        try:
            with pytest.raises(error):
                _call(
                    url=f"http://127.0.0.1:{server.server_port}/",
                    should_abort=cancel if poll == "should_abort" else None,
                    should_interrupt=cancel if poll == "should_interrupt" else None,
                ).run(drain)
            assert time.monotonic() - reading < 1.0
        finally:
            release.set()
            worker.join()


def test_abort_classifies_as_provider_aborted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stream_lifecycle, "STREAM_WATCHDOG_TICK_S", 0.01)
    with (
        mock.patch("httpx2.Client.stream", side_effect=_serve(_ParkedResponse())),
        pytest.raises(provider_types.ProviderAborted),
    ):
        _call(should_abort=lambda: True).run(_drain)


def test_interrupt_classifies_as_provider_interrupted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stream_lifecycle, "STREAM_WATCHDOG_TICK_S", 0.01)
    with (
        mock.patch("httpx2.Client.stream", side_effect=_serve(_ParkedResponse())),
        pytest.raises(provider_types.ProviderInterrupted),
    ):
        _call(should_interrupt=lambda: True).run(_drain)


@pytest.mark.parametrize("scheme", ["http", "https"])
@pytest.mark.parametrize(
    ("poll", "error"),
    [
        ("should_abort", provider_types.ProviderAborted),
        ("should_interrupt", provider_types.ProviderInterrupted),
    ],
)
def test_a_cancel_ends_a_call_whose_response_never_starts(
    scheme: str, poll: str, error: type[Exception]
) -> None:
    """A server that took the request and sent nothing held a stop until the worker was killed.

    Over https the same server leaves the TLS handshake unanswered.
    """
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(4)
        peers: list[socket.socket] = []
        taken = threading.Event()

        def take() -> None:
            peers.append(server.accept()[0])
            peers[0].settimeout(4)
            peers[0].recv(65536)
            taken.set()

        worker = threading.Thread(target=take)
        worker.start()
        asked = 0.0

        def cancel() -> bool:
            nonlocal asked
            if taken.is_set() and not asked:
                asked = time.monotonic()
            return asked != 0

        with pytest.raises(error):
            _call(
                url=f"{scheme}://127.0.0.1:{server.getsockname()[1]}/",
                should_abort=cancel if poll == "should_abort" else None,
                should_interrupt=cancel if poll == "should_interrupt" else None,
            ).run(_drain)
        assert time.monotonic() - asked < 1.0
        worker.join()
        with peers[0] as peer:
            while peer.recv(65536):  # The connection ends too: the provider stops working on it.
                pass


@pytest.mark.parametrize(
    ("poll_name", "error_type"),
    [
        ("should_abort", provider_types.ProviderAborted),
        ("should_interrupt", provider_types.ProviderInterrupted),
    ],
)
def test_operator_stop_classifies_when_close_ends_iteration_cleanly(
    monkeypatch: pytest.MonkeyPatch, poll_name: str, error_type: type[Exception]
) -> None:
    """An operator stop classifies when close ends the iteration cleanly.

    httpx may surface a cross-thread response close as EOF rather than an HTTPError; the operator's
    request still owns the teardown classification.
    """
    monkeypatch.setattr(stream_lifecycle, "STREAM_WATCHDOG_TICK_S", 0.01)
    call = (
        _call(should_abort=lambda: True)
        if poll_name == "should_abort"
        else _call(should_interrupt=lambda: True)
    )
    with (
        mock.patch("httpx2.Client.stream", side_effect=_serve(_CleanlyClosedResponse())),
        pytest.raises(error_type),
    ):
        call.run(_drain)


def test_idle_kill_classifies_when_close_ends_iteration_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stream_lifecycle, "STREAM_WATCHDOG_TICK_S", 0.01)
    with (
        mock.patch("httpx2.Client.stream", side_effect=_serve(_CleanlyClosedResponse())),
        pytest.raises(provider_types.ProviderIdleError, match="prefill"),
    ):
        _call(stream_limits=kinds.StreamLimits(first_token_timeout_s=0.05)).run(_drain)


def test_4xx_threads_status_retry_after_and_label(tmp_path: pathlib.Path) -> None:
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    resp = _ErrorResponse(status_code=429, body='{"error":"rate"}', headers={"retry-after": "7"})

    with (
        mock.patch("httpx2.Client.stream", side_effect=_serve(resp)),
        pytest.raises(provider_types.ProviderError) as ei,
    ):
        call = _call(sink)
        with call.recording():
            call.run(_drain)

    assert str(ei.value).startswith("OpenAI API error 429")
    assert ei.value.status_code == 429
    assert ei.value.retry_after_s == 7.0
    files = list((tmp_path / "transcripts").glob("*.json"))
    assert len(files) == 1


def test_a_bearer_echoed_html_escaped_in_a_page_title_stays_redacted() -> None:
    """A title's decoded entities turned an escaped bearer back into plain text."""
    bearer = "sk-live&secret-0123456789"
    page = "<html><head><title>Denied for sk-live&#38;secret-0123456789</title></head></html>"
    resp = _ErrorResponse(status_code=403, body=page, headers={"content-type": "text/html"})
    with (
        mock.patch("httpx2.Client.stream", side_effect=_serve(resp)),
        pytest.raises(provider_types.ProviderError) as ei,
    ):
        _call(headers={"authorization": f"Bearer {bearer}"}).run(_drain)
    assert bearer not in str(ei.value)
    assert str(ei.value).startswith("OpenAI API error 403: Denied for ")


@pytest.mark.parametrize(
    ("status", "error", "expected"),
    [
        (429, {"code": "insufficient_quota", "message": "no credits"}, 402),
        (429, {"type": "usage_not_included", "message": "not in your plan"}, 402),
        (429, {"type": "usage_limit_reached", "resets_in_seconds": 60}, 429),
        (429, {"code": "rate_limit_exceeded"}, 429),
        (503, {"code": "insufficient_quota"}, 503),
    ],
)
def test_a_429_takes_the_status_its_body_names(
    status: int, error: dict[str, object], expected: int
) -> None:
    """A 429 for a spent balance or a plan without the usage was retried for minutes."""
    resp = _ErrorResponse(
        status_code=status,
        body=json.dumps({"error": error}),
        headers={"content-type": "application/json"},
    )
    with (
        mock.patch("httpx2.Client.stream", side_effect=_serve(resp)),
        pytest.raises(provider_types.ProviderError) as ei,
    ):
        _call().run(_drain)
    assert ei.value.status_code == expected
    assert str(ei.value).startswith(f"OpenAI API error {status}: ")


def test_an_html_error_page_reads_as_its_status_phrase(tmp_path: pathlib.Path) -> None:
    """A gateway's 504 page printed its markup into the run output."""
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    page = (
        '<html>\n  <head>\n    <meta name="viewport" content="width=device-width" />\n'
        "    <style global>body{font-family:Arial,Helvetica,sans-serif}</style>\n"
        '  </head>\n  <body><div class="container"></div></body>\n</html>\n'
    )
    resp = _ErrorResponse(
        status_code=504, body=page, headers={"content-type": "text/html; charset=UTF-8"}
    )

    with (
        mock.patch("httpx2.Client.stream", side_effect=_serve(resp)),
        pytest.raises(provider_types.ProviderError) as ei,
    ):
        call = _call(sink)
        with call.recording():
            call.run(_drain)

    assert str(ei.value) == "OpenAI API error 504: Gateway Timeout (HTML page not shown)"
    assert ei.value.status_code == 504
    [transcript] = (tmp_path / "transcripts").glob("*.json")
    assert json.loads(transcript.read_text(encoding="utf-8"))["response"]["body"] == page


@pytest.mark.parametrize("image", [False, True])
def test_length_refusal_survives_the_diagnostic_cut(tmp_path: pathlib.Path, image: bool) -> None:
    """Clipping before classification lost a length refusal with metadata beyond 8 KiB."""
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    payload = "a" * 9000
    body = json.dumps({"error": {"code": "context_length_exceeded", "metadata": payload}})
    resp = _ErrorResponse(status_code=400, body=body, headers={})
    call = _call(sink)
    if image:
        call.body["input"] = [
            {"type": "input_image", "image_url": f"data:image/png;base64,{payload}"}
        ]
    with (
        mock.patch("httpx2.Client.stream", side_effect=_serve(resp)),
        pytest.raises(provider_types.RequestTooLongError) as error,
        call.recording(),
    ):
        call.run(_drain)
    [transcript] = (tmp_path / "transcripts").glob("*.json")
    recorded = json.loads(transcript.read_text())["response"]["body"]
    if image:
        assert "error body omitted" in recorded and "a" * 20 not in str(error.value)
    else:
        assert recorded == body[:8192]


def test_http_error_body_read_stops_at_the_surfaced_prefix(tmp_path: pathlib.Path) -> None:
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    resp = _ChunkedErrorResponse()

    with (
        mock.patch("httpx2.Client.stream", side_effect=_serve(resp)),
        pytest.raises(provider_types.ProviderError, match="500"),
    ):
        call = _call(sink)
        with call.recording():
            call.run(_drain)

    assert resp.chunks_read == 2
    [transcript] = (tmp_path / "transcripts").glob("*.json")
    doc = json.loads(transcript.read_text(encoding="utf-8"))
    assert len(doc["response"]["body"]) == 8192


def test_consume_provider_error_propagates_unchanged() -> None:
    def consume(resp: httpx2.Response, clock: stream_lifecycle.StreamClock) -> None:
        raise provider_types.ProviderError("mid-stream error frame")

    with (
        mock.patch("httpx2.Client.stream", side_effect=_serve(_ParkedResponse([]))),
        pytest.raises(provider_types.ProviderError, match="mid-stream error frame"),
    ):
        _call().run(consume)


def test_transport_error_names_the_wire_format() -> None:
    with (
        mock.patch("httpx2.Client.stream", side_effect=httpx2.ReadTimeout("boom")),
        pytest.raises(
            provider_types.ProviderError, match=r"HTTP error streaming from .* \(anthropic format\)"
        ),
    ):
        _call(api_label="Anthropic", backend="anthropic").run(_drain)


class _LinesResponse:
    """A 200 stream that emits ``lines`` then ends cleanly."""

    def __init__(self, lines: list[str]) -> None:
        self.status_code = 200
        self.headers: dict[str, str] = {}
        self._lines = lines

    def __enter__(self) -> _LinesResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def close(self) -> None:
        return None

    def read(self) -> bytes:
        return b""

    def iter_lines(self) -> Iterator[str]:
        yield from self._lines


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        ([], "OpenAI stream event was not an object"),
        ({"choices": {"item": 1}}, "OpenAI stream choices was not an array"),
        ({"choices": 1}, "OpenAI stream choices was not an array"),
        (
            {"choices": [{"delta": {"tool_calls": [{"index": {}}]}}]},
            "OpenAI stream tool_call.index was not an integer",
        ),
    ],
)
def test_malformed_openai_frame_names_the_field(frame: object, message: str) -> None:
    """A malformed field reported a Python lookup or conversion error."""
    provider = openai.OpenAIProvider(api_key="", model="m", base_url="https://api.test")
    lines = [f"data: {json.dumps(frame)}", ""]
    with (
        mock.patch("httpx2.Client.stream", side_effect=_serve(_LinesResponse(lines))),
        pytest.raises(provider_types.ProviderError) as exc,
    ):
        provider.call(system="s", messages=[], text_delta_callback=print)
    assert message in str(exc.value)
    assert not exc.value.fatal


def test_a_malformed_frame_normalizes_to_a_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A malformed frame normalizes to a ProviderError.

    A shape error the consume loop does not tolerate (a flaky gateway's null or renamed field) is a
    retryable ProviderError at the one seam both providers stream through, never a raw traceback
    that bypasses the loop's retry wrapper.
    """
    call = _call()
    monkeypatch.setattr(
        stream_lifecycle.httpx2.Client,
        "stream",
        staticmethod(_serve(_LinesResponse(['data: {"choices": "boom"}']))),
    )

    def consume(resp: httpx2.Response, clock: stream_lifecycle.StreamClock) -> None:
        for line in resp.iter_lines():
            clock.mark_data()
            payload = json.loads(line[5:])
            _ = int(payload["choices"][0]["index"])  # the shape error escapes here

    with pytest.raises(provider_types.ProviderError, match="did not match the wire shape"):
        call.run(consume)


def test_an_endless_frame_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """One line with no newline buffers unbounded inside iter_lines.

    The bounded reader refuses past the per-line ceiling as a retryable error (the non-streaming
    path already caps its whole body).
    """
    call = _call()
    huge = "data: " + "x" * 1024
    monkeypatch.setattr(
        stream_lifecycle.httpx2.Client, "stream", staticmethod(_serve(_LinesResponse([huge])))
    )

    def consume(resp: httpx2.Response, clock: stream_lifecycle.StreamClock) -> None:
        for _line in stream_lifecycle.bounded_lines(resp, max_line_bytes=512):
            clock.mark_data()

    with pytest.raises(provider_types.ProviderError, match="stream frame exceeded"):
        call.run(consume)


def test_an_endless_event_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """An endless event is bounded.

    A server that never sends the blank line ending an event would have the reader gather data lines
    until the watchdog; the event ceiling refuses past it as the per-line one does.
    """
    call = _call()
    lines = ["data: " + "x" * 300] * 4
    monkeypatch.setattr(
        stream_lifecycle.httpx2.Client, "stream", staticmethod(_serve(_LinesResponse(lines)))
    )

    def consume(resp: httpx2.Response, clock: stream_lifecycle.StreamClock) -> None:
        for _event in stream_lifecycle.sse_events(resp, max_event_bytes=512):
            clock.mark_data()

    with pytest.raises(provider_types.ProviderError, match="SSE event exceeded"):
        call.run(consume)


def test_a_malformed_2xx_body_normalizes_at_the_transport_seam() -> None:
    """The non-streaming twin.

    A parse that trips on a malformed 2xx body surfaces as a retryable ProviderError from the one
    transport seam.
    """
    from agent6.providers import transport

    def _bad_parse(_data: dict[str, Any]) -> Any:
        raise KeyError("message")

    call = transport.ProviderCall(
        api_label="OpenAI",
        backend="openai",
        url="https://api.test/v1/chat/completions",
        body={"model": "m"},
        timeout_s=5.0,
        api_key="k",
        credential=None,
        transcript_sink=None,
        budget=None,
        route=kinds.ModelRoute("", "m"),
        facts=transport.request_headers.RequestFacts(target="inference", model="m"),
        build_headers=lambda _k, _f: {},
        adapt_400=lambda _s, _t, _b: False,
        adapt_attempts=0,
        require_metered=lambda _d: None,
        parse=_bad_parse,
    )

    class _Resp:
        status_code = 200
        headers: ClassVar[dict[str, str]] = {}
        text = "{}"

        content = b'{"choices": [{}]}'

    with pytest.raises(provider_types.ProviderError, match="did not match the wire shape"):
        call._decode_success({}, _Resp(), transcript=provider_types.TranscriptAttempt())  # pyrefly: ignore[bad-argument-type]


def test_a_raising_abort_poll_leaves_the_watchdog_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    """A should_abort that raises reads False in the watchdog.

    An exception there would end the thread and with it the idle-hang detection, so the prefill kill
    still fires.
    """
    monkeypatch.setattr(stream_lifecycle, "STREAM_WATCHDOG_TICK_S", 0.01)
    limits = kinds.StreamLimits(first_token_timeout_s=0.05)

    def boom() -> bool:
        raise RuntimeError("operator state unreadable")

    with (
        mock.patch("httpx2.Client.stream", side_effect=_serve(_ParkedResponse())),
        pytest.raises(provider_types.ProviderError, match="prefill"),
    ):
        _call(should_abort=boom, should_interrupt=boom, stream_limits=limits).run(_drain)


@pytest.mark.parametrize("cost", [0.0, 0.25])
def test_reported_cost_without_token_counts_is_recorded(cost: float) -> None:
    budget = agent6_budget.BudgetTracker(max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1)

    stream_lifecycle.record_billed_usage(
        budget,
        kinds.ModelRoute("", "openrouter/model"),
        input_tokens=0,
        output_tokens=0,
        cost_usd=cost,
    )

    usage = budget.snapshot().per_model[kinds.ModelRoute("", "openrouter/model")]
    assert usage.calls == 1
    assert usage.reported_cost_usd == cost
