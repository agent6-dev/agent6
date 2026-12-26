# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Provider-neutral vocabulary shared by every provider.

The errors, the response and tool shapes, the transcript sink and the Retry-After
parser live in this leaf so every provider imports down to it, never sideways.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import datetime
import json
import math
import pathlib
import re
import sys
import threading
from collections.abc import Callable, Generator, Mapping
from email import utils
from typing import Any, Literal, Protocol

from agent6 import json_input, json_shape, kinds, media, paths, portable, unicode_text
from agent6.sessions import objects, retention


@dataclasses.dataclass(frozen=True, slots=True)
class EndpointCompaction:
    """Describe the history the endpoint manages for one model."""

    clears_tool_results: bool = False
    writes_summary: bool = False
    keeps_session: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class MaxOutputTokens:
    """The most output tokens that one request to a model may ask for.

    Attributes:
        tokens: The number.
        listed: Whether the number is from the provider's model list.
    """

    tokens: int
    listed: bool


@dataclasses.dataclass(frozen=True, slots=True)
class ToolResultCap:
    """The bound on one tool result's text, in the unit its reader counts.

    Attributes:
        limit: The largest size that passes.
        size: Counts a text in that unit.
    """

    limit: int
    size: Callable[[str], int]

    def room(self, text: str) -> int:
        """Return what the text leaves of the limit, negative for a text over it."""
        return self.limit - self.size(text)


@dataclasses.dataclass(frozen=True, slots=True)
class Summarize:
    """Ask for a replayable summary of the request's messages."""

    instructions: str


@dataclasses.dataclass(frozen=True, slots=True)
class ClearToolResults:
    """Clear tool output older than the newest results, except for the named tools.

    Attributes:
        keep: The newest tool uses left whole, not counting the named tools.
        exclude_tools: Tools whose results are never cleared.
    """

    keep: int
    exclude_tools: tuple[str, ...]


type CompactionRequest = Summarize | ClearToolResults


@dataclasses.dataclass(frozen=True, slots=True)
class ProviderUsage:
    """The usage one provider call reported, even if the call failed.

    Attributes:
        input_tokens: Fresh input tokens billed.
        output_tokens: Completion tokens billed.
        cache_read_tokens: Prompt tokens served from cache; None when unreported.
        cache_write_tokens: Prompt tokens written to cache; None when unreported.
        cost_usd: The reported cost; None means unreported and zero means a free call.
    """

    input_tokens: int
    output_tokens: int
    cache_read_tokens: int | None
    cache_write_tokens: int | None
    cost_usd: float | None = None


def rate_windows(value: object) -> Mapping[object, object]:
    """Return rate windows with names unchecked so one bad key cannot hide the rest."""
    return value if isinstance(value, Mapping) else {}


def has_input_tokens(usage: object, field: str) -> bool:
    """Return whether the prompt total is positive before the parser validates each count."""
    value = usage.get(field) if json_shape.is_mapping(usage) else None
    if not isinstance(value, (int, float, str)):
        return False
    try:
        return int(value) > 0
    except (ValueError, OverflowError):
        return False


def reported_cost(usage: Mapping[str, object]) -> float | None:
    """Return gateway-reported dollars, including a measured zero."""
    cost = usage.get("cost")
    # The bound compares exactly; `float` and `math.isfinite` raise on an int past the range.
    if (
        isinstance(cost, int | float)
        and not isinstance(cost, bool)
        and 0 <= cost <= sys.float_info.max
    ):
        return float(cost)
    return None


def requested_tier(backend: str, body: Mapping[str, Any]) -> str | None:
    """Return the tier the entry's `service_tier` key sent.

    Only `openai` and `responses` entries have the key; elsewhere the body field is the
    operator's `extra_body` value and no tier rule applies to it.

    Args:
        backend: The wire format.
        body: The request body.

    Returns:
        The wire tier, or None.
    """
    return body.get("service_tier") if backend in ("openai", "responses") else None


def _error_detail(error: object) -> object:
    """Return the error object or plain text before formatting the diagnostic."""
    if isinstance(error, str):
        with contextlib.suppress(ValueError):
            error = json_input.loads(error)
    return error.get("error", error) if json_shape.is_object(error) else error


def refuses_service_tier(error: object, status: int | None) -> bool:
    """Recognize a refused parameter or a request error that names the tier field.

    A rate limit can name the model or tier it applies to without rejecting either.

    Args:
        error: An error frame or the scrubbed body of an HTTP error.
        status: The HTTP status or its in-band equivalent.

    Returns:
        Whether the endpoint identified the service tier as the refused setting.
    """
    error = _error_detail(error)
    if json_shape.is_object(error):
        if error.get("param") is not None:
            return error["param"] == "service_tier"
        error = error.get("message")
    return (
        status in (400, 401, 403, 422)
        and isinstance(error, str)
        and "service tier" in error.lower().replace("_", " ")
    )


def refuses_request_length(error: object, status: int | None) -> bool:
    """Recognize a refusal of the whole input, never a bare HTTP status.

    Args:
        error: The HTTP body, error envelope or decoded error object.
        status: The HTTP status or its in-band equivalent.

    Returns:
        Whether the provider identified a request length limit.
    """
    if status not in (None, 400, 413, 422):
        return False
    error = _error_detail(error)
    if not json_shape.is_object(error):
        return False
    message = error.get("message")
    return (
        error.get("code") == "context_length_exceeded"
        or error.get("type") == "request_too_large"
        or (
            error.get("type") == "invalid_request_error"
            and isinstance(message, str)
            and message.startswith("prompt is too long")
        )
    )


def _refused_parameter(error: object) -> str | None:
    """Return the wire parameter, falling back to an explicit refusal phrase."""
    error = _error_detail(error)
    if json_shape.is_object(error):
        param = error.get("param")
        if param is not None:
            return param if isinstance(param, str) else None
        error = error.get("message")
    if not isinstance(error, str):
        return None
    message = error.strip().lower()
    match = re.search(r"\b(?:unsupported|invalid) parameter:?\s+['\"`]?([\w.]+)", message)
    if not match:
        match = re.match(
            r"['\"`]?([\w.]+)['\"`]?(?:$| is (?:unsupported|not supported)\b)", message
        )
    return match[1].rstrip(".") if match else None


class ProviderError(Exception):
    """A provider call failed.

    Attributes:
        status_code: The upstream HTTP status of an API error response; None for a
            network or parse failure. The retry wrapper skips permanent client
            errors (401, 402, 403) by it.
        retry_after_s: The upstream `Retry-After` hint in seconds on a 429 or 503,
            the floor of the retry wrapper's wait; None when absent.
        provider: The configured provider name, "" until the instrumented wrapper
            stamps it, so a credential hint can name the config key.
        fatal: A failure the retry wrapper re-raises at once.
        tier_refused: The endpoint rejected the service tier.
        attempts: The calls the retry wrapper spent before re-raising; 1 when it
            never retried.
        usage: The failed call's reported usage; None when none was observed.
        error_body: The scrubbed, bounded error body the recovery checks read; the
            message carries only an excerpt. Empty when the error has no body.
    """

    def __init__(
        self,
        *args: object,
        status_code: int | None = None,
        retry_after_s: float | None = None,
        provider: str = "",
        fatal: bool = False,
        tier_refused: bool = False,
        attempts: int = 1,
        usage: ProviderUsage | None = None,
        error_body: str = "",
    ) -> None:
        super().__init__(*args)
        self.error_body = error_body
        self.status_code = status_code
        self.retry_after_s = retry_after_s
        self.provider = provider
        self.serving = kinds.UNREPORTED
        self.fatal = fatal
        self.tier_refused = tier_refused
        self.attempts = attempts
        self.usage = usage


class ProviderIdleError(ProviderError):
    """agent6 ended the reply because no counted event arrived within its phase's limit."""


class UnreportedUsageError(ProviderError):
    """A budgeted call's answer came back without a usage reading, so its cost is unknown."""


# What reading a reply of the wrong shape raises; `int(inf)` is the OverflowError.
WIRE_SHAPE_ERRORS = (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError)


def required_mapping(value: object, field: str) -> Mapping[str, object]:
    """Read a required wire object.

    Args:
        value: A decoded value whose fields the adapter reads.
        field: The event or field to name on failure.

    Returns:
        The object's fields.

    Raises:
        ProviderError: The value is not an object.
    """
    if not json_shape.is_mapping(value):
        raise ProviderError(f"{field} was not an object")
    return value


def content_parts(value: object, field: str) -> list[dict[str, object]]:
    """Keep object parts in wire order, treating empty content as absent.

    Args:
        value: A message's content or a reasoning item's summary or content.
        field: The field to name on failure.

    Returns:
        The object parts.

    Raises:
        ProviderError: A nonzero number or true cannot supply parts.
    """
    if json_shape.is_sequence(value):
        return [part for part in value if json_shape.is_object(part)]
    if value and isinstance(value, (int, float)):
        raise ProviderError(f"{field} was not an array")
    return []


class RequestTooLongError(ProviderError):
    """The provider refused the input length. Only a shorter request can recover."""

    def __init__(
        self, message: str, *, status_code: int | None = 400, usage: ProviderUsage | None = None
    ) -> None:
        super().__init__(message, status_code=status_code, fatal=True, usage=usage)


class _ParameterError(ProviderError):
    """A request error that identifies a parameter."""

    paths: frozenset[str] = frozenset()


def response_error(
    error: object,
    message: str,
    *,
    status_code: int | None,
    tier_refused: bool = False,
    retry_after_s: float | None = None,
    error_body: str = "",
) -> ProviderError:
    """Classify the wire error before the caller discards its structured fields.

    Args:
        error: The HTTP body or decoded error, for classification only.
        message: The diagnostic for the caller.
        status_code: The HTTP status or its in-band equivalent.
        tier_refused: Whether the provider refused a service tier.
        retry_after_s: The provider's retry hint in seconds.
        error_body: The scrubbed body for request adaptations.

    Returns:
        A length refusal, a parameter refusal or the ordinary provider error.
    """
    if refuses_request_length(error, status_code):
        return RequestTooLongError(message, status_code=status_code)
    if status_code in (400, 422) and not tier_refused and (param := _refused_parameter(error)):
        exc = _ParameterError(
            message, status_code=status_code, retry_after_s=retry_after_s, error_body=error_body
        )
        # Keep only known paths, never arbitrary text from the unredacted body.
        exc.paths = frozenset(
            path
            for settings in kinds.SETTING_WIRE_PATHS.values()
            for paths in settings.values()
            for path in paths
            if param in (path, path.partition(".")[0])
        )
        return exc
    return ProviderError(
        message,
        status_code=status_code,
        tier_refused=tier_refused,
        retry_after_s=retry_after_s,
        error_body=error_body,
    )


class MediaInputError(ProviderError):
    """A recognized image or document rejection, without upstream payload text.

    Attributes:
        modality: The rejected input modality.
        reason: Unsupported input, malformed content or a size limit.
        call_ids: Affected tool calls; empty means all attachments of this modality.
    """

    def __init__(
        self,
        *,
        modality: Literal["image", "document"],
        reason: Literal["unsupported", "invalid", "too_large"],
        call_ids: tuple[str, ...] = (),
        status_code: int = 400,
    ) -> None:
        super().__init__(
            f"{modality} input rejected: {reason}", status_code=status_code, fatal=True
        )
        self.modality = modality
        self.reason = reason
        self.call_ids = call_ids


class ProviderAborted(ProviderError):  # noqa: N818  # a signal, not an error
    """The operator stopped the run mid-call; the loop ends the run instead of retrying."""


class ProviderInterrupted(ProviderError):  # noqa: N818  # a signal, not an error
    """The operator asked to steer mid-call, so the watchdog closed the stream.

    Unlike `ProviderAborted` this does not end the run: the loop shows the steer
    menu and then redoes the turn, or stops or detaches as the operator chooses.
    """


def parse_retry_after(headers: Mapping[str, str]) -> float | None:
    """Parse an HTTP `Retry-After` header in either RFC 7231 form.

    Args:
        headers: The response headers; both spellings of the name are tried.

    Returns:
        The delay in seconds, never negative; None when the header is absent or
        unparseable.
    """
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if not raw:
        return None
    raw = raw.strip()
    try:
        secs = float(raw)
        # inf and nan parse as floats but are malformed headers.
        return max(0.0, secs) if math.isfinite(secs) else None
    except ValueError:
        pass
    try:
        when = utils.parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=datetime.UTC)
    delta = (when - datetime.datetime.now(tz=datetime.UTC)).total_seconds()
    return max(0.0, delta)


_REDACT_HEADER_NAMES = frozenset(
    {
        "api-key",
        "authorization",
        "chatgpt-account-id",
        "cookie",
        "proxy-authorization",
        "set-cookie",
        "x-api-key",
    }
)
_REDACTED = "<REDACTED>"


def _redact_headers(headers: dict[str, str]) -> dict[str, str]:
    """Return the headers with each secret-bearing value replaced by the marker."""
    return {k: (_REDACTED if k.lower() in _REDACT_HEADER_NAMES else v) for k, v in headers.items()}


def scrub_secret_values(text: str, headers: dict[str, str]) -> str:
    """Replace the credential values the headers carry wherever they appear in text.

    Covers a server that echoes the credential in a body or an error excerpt. The
    raw value, the bare token behind a scheme prefix and each one's JSON-escaped
    form are scrubbed; values under 8 characters are skipped, since replacing them
    would shred the text.

    Args:
        text: The text about to be written.
        headers: The headers carrying the credential values.

    Returns:
        The text with every spelling of each credential replaced by the marker.
    """
    spellings: set[str] = set()
    for name, value in headers.items():
        if name.lower() not in _REDACT_HEADER_NAMES or not value:
            continue
        candidates = {value}
        if name.lower() in {"authorization", "proxy-authorization"}:
            candidates.add(value.split(" ", 1)[-1])
        for candidate in candidates:
            if len(candidate) >= 8:
                spellings.update((candidate, json.dumps(candidate)[1:-1]))
    for spelling in sorted(spellings, key=len, reverse=True):
        text = text.replace(spelling, _REDACTED)
    return text


# `incomplete` does not say whether the provider received or billed the request.
type TranscriptOutcome = Literal["incomplete", "completed", "failed", "interrupted", "aborted"]


@dataclasses.dataclass(slots=True)
class TranscriptAttempt:
    """Keep one attempt's evidence until its atomic final rewrite.

    A missing path disables disk writes. The record holds no raw stream events: a
    credential split across two deltas would escape the whole-string scrub.
    """

    path: pathlib.Path | None = None
    objects_dir: pathlib.Path | None = None
    ts: str = ""
    seq: int = 0
    model_call_id: str | None = None
    request_id: str = ""
    actor: str = "worker"
    url: str = ""
    request_headers: dict[str, str] = dataclasses.field(default_factory=dict)
    request_body: dict[str, Any] = dataclasses.field(default_factory=dict)
    response_status: int = 0
    response_headers: dict[str, str] = dataclasses.field(default_factory=dict)
    response_body: dict[str, Any] | str = ""
    usage: ProviderUsage | None = None
    serving: kinds.Serving = kinds.UNREPORTED
    error: str = ""

    def observe_serving(self, response: object) -> None:
        """Keep only serving facts safe to publish in the journal and token summary."""
        if not json_shape.is_object(response):
            return
        fields = {
            key: scrub_secret_values(value, self.request_headers)
            for key in ("model", "service_tier")
            if isinstance(value := response.get(key), str) and value
        }
        if fields:
            self.serving = self.serving.observe(fields)

    def write(self, outcome: TranscriptOutcome) -> None:
        """Publish the redacted attempt atomically.

        Attributes:
            ts: The UTC start timestamp in `YYYYMMDDTHHMMSSffffffZ` form.
            seq: The run-global sequence, starting at 1 and continuing across resumes.
            model_call_id: The logical call id from `model.call`; null without a call context.
            request_id: The HTTP attempt id from `provider.request`; empty for a local process.
            actor: The calling role, optionally followed by a colon and detail.
            outcome: `incomplete`, `completed`, `failed`, `interrupted` or `aborted`.
            request: The request formed for the provider.
            request.url: The URL dialled.
            request.headers: The request headers, with secret-bearing values redacted.
            request.body: The redacted body.
            response: What the attempt received before it ended.
            response.service_tier: The processing tier that served the call, when reported.
            response.model: The model that served the call, when reported.
            response.status: The HTTP status, or 0 when no response opened.
            response.headers: The response headers, with secret-bearing values redacted.
            response.body: The parsed response body or raw error text.
            usage: The observed token counts and cost; null when the provider reported none.
            error: The exception type and reason; empty when none was raised.

        Args:
            outcome: The attempt's current outcome.
        """
        if self.path is None:
            return
        payload = {
            "ts": self.ts,
            "seq": self.seq,
            "model_call_id": self.model_call_id,
            "request_id": self.request_id,
            "actor": self.actor,
            "outcome": outcome,
            "request": {
                "url": self.url,
                "headers": _redact_headers(self.request_headers),
                "body": self.request_body,
            },
            "response": {
                **self.serving.wire_fields(),
                "status": self.response_status,
                "headers": _redact_headers(self.response_headers),
                "body": self.response_body,
            },
            "usage": dataclasses.asdict(self.usage) if self.usage is not None else None,
            "error": self.error,
        }
        text = scrub_secret_values(json.dumps(payload), self.request_headers)
        clean = json.loads(scrub_secret_values(text, self.response_headers))
        clean = media.omit_payloads(clean)
        assert self.objects_dir is not None
        clean["request"]["body"] = objects.reference_fields(
            clean["request"]["body"], self.objects_dir
        )
        portable.atomic_write(self.path, json.dumps(clean, indent=2, sort_keys=True))

    @contextlib.contextmanager
    def capture(self) -> Generator[TranscriptAttempt]:
        """Finalize the attempt on every unwind, including cancellation.

        Yields:
            The mutable response evidence.
        """
        outcome: TranscriptOutcome = "completed"
        try:
            yield self
        except BaseException as exc:
            if isinstance(exc, ProviderInterrupted):
                outcome = "interrupted"
            elif isinstance(exc, ProviderAborted) or not isinstance(exc, Exception):
                outcome = "aborted"
            else:
                outcome = "failed"
            self.error = f"{type(exc).__name__}: {exc}"
            if not self.response_body:
                self.response_body = self.error
            if isinstance(exc, ProviderError):
                exc.serving = self.serving
                self.response_status = self.response_status or exc.status_code or 0
                if exc.usage is not None:
                    self.usage = exc.usage
            raise
        finally:
            if outcome == "completed" and not 200 <= self.response_status < 300:
                outcome = "failed"
            self.write(outcome)


class TranscriptRecorder(Protocol):
    """The shared transcript sink or an actor's view."""

    def open(
        self,
        *,
        url: str = "",
        call_context: kinds.CallContext | None = None,
        request_id: str = "",
        request_headers: dict[str, str],
        request_body: dict[str, Any],
    ) -> TranscriptAttempt:
        """Write the redacted request before send and return its attempt."""
        ...

    def record(
        self,
        *,
        url: str = "",
        call_context: kinds.CallContext | None = None,
        request_id: str = "",
        request_headers: dict[str, str],
        request_body: dict[str, Any],
        response_status: int,
        response_body: dict[str, Any] | str,
    ) -> pathlib.Path:
        """Record a settled local-process round-trip and return its transcript path."""
        ...


@dataclasses.dataclass(frozen=True, slots=True)
class ActorTranscriptSink:
    """Stamp an actor on records while sharing the run-global sequence."""

    inner: TranscriptSink
    actor: str

    def open(
        self,
        *,
        url: str = "",
        call_context: kinds.CallContext | None = None,
        request_id: str = "",
        request_headers: dict[str, str],
        request_body: dict[str, Any],
    ) -> TranscriptAttempt:
        """Open an attempt through the shared sink with the actor stamped.

        Args:
            url: The URL dialled.
            call_context: The logical call identity; None when the caller supplies none.
            request_id: The HTTP attempt id; empty for a local process.
            request_headers: The request headers; secrets are redacted on write.
            request_body: The request body.

        Returns:
            The open attempt.
        """
        return self.inner.open(
            url=url,
            call_context=call_context,
            request_id=request_id,
            request_headers=request_headers,
            request_body=request_body,
            actor=self.actor,
        )

    def record(
        self,
        *,
        url: str = "",
        call_context: kinds.CallContext | None = None,
        request_id: str = "",
        request_headers: dict[str, str],
        request_body: dict[str, Any],
        response_status: int,
        response_body: dict[str, Any] | str,
    ) -> pathlib.Path:
        """Record a settled local-process round-trip with the actor stamped.

        Args:
            url: The URL dialled.
            call_context: The logical call identity; None when the caller supplies none.
            request_id: The HTTP attempt id; empty for a local process.
            request_headers: The request headers; secrets are redacted on write.
            request_body: The request body.
            response_status: The HTTP status.
            response_body: The response body, parsed or raw.

        Returns:
            The transcript file written.
        """
        return self.inner.record(
            url=url,
            call_context=call_context,
            request_id=request_id,
            request_headers=request_headers,
            request_body=request_body,
            response_status=response_status,
            response_body=response_body,
            actor=self.actor,
        )


class TranscriptSink:
    """Write one JSON file per attempt with a thread-safe, run-global sequence.

    Each request is published before send and atomically rewritten on finalization.
    A sink over existing transcripts continues from the highest sequence.
    """

    __slots__ = ("_dir", "_lock", "_objects_dir", "_seq")

    def __init__(self, transcripts_dir: pathlib.Path, *, objects_dir: pathlib.Path) -> None:
        """Open the transcript directory with an explicit store for referenced values."""
        paths.mkdir_for_real_user(transcripts_dir)
        self._dir = transcripts_dir
        self._objects_dir = objects_dir
        self._lock = threading.Lock()
        self._seq = retention.last_sequence(transcripts_dir)

    def for_actor(self, actor: str) -> ActorTranscriptSink:
        """Return a view of this sink that stamps the actor on everything it records."""
        return ActorTranscriptSink(self, actor)

    def open(
        self,
        *,
        url: str = "",
        call_context: kinds.CallContext | None = None,
        request_id: str = "",
        request_headers: dict[str, str],
        request_body: dict[str, Any],
        actor: str = "worker",
    ) -> TranscriptAttempt:
        """Write the attempt's redacted request before the send.

        Args:
            url: The URL dialled.
            call_context: The logical call identity; None when the caller supplies none.
            request_id: The HTTP attempt id; empty for a local process.
            request_headers: The request headers; secrets are redacted on write.
            request_body: The request body, copied: a retry may adapt the original in place.
            actor: The actor that made the call.

        Returns:
            The open attempt, on disk with outcome incomplete.
        """
        with self._lock:
            self._seq += 1
            seq = self._seq
        ts = datetime.datetime.now(tz=datetime.UTC).strftime("%Y%m%dT%H%M%S%fZ")
        attempt = TranscriptAttempt(
            path=self._dir / f"{ts}-{seq:06d}.json",
            objects_dir=self._objects_dir,
            ts=ts,
            seq=seq,
            model_call_id=call_context.model_call_id if call_context is not None else None,
            request_id=request_id,
            actor=actor,
            url=url,
            request_headers=dict(request_headers),
            request_body=copy.deepcopy(request_body),
        )
        attempt.write("incomplete")
        return attempt

    def record(
        self,
        *,
        url: str = "",
        call_context: kinds.CallContext | None = None,
        request_id: str = "",
        request_headers: dict[str, str],
        request_body: dict[str, Any],
        response_status: int,
        response_body: dict[str, Any] | str,
        actor: str = "worker",
    ) -> pathlib.Path:
        """Record a settled local-process round-trip.

        Args:
            url: The URL dialled.
            call_context: The logical call identity; None when the caller supplies none.
            request_id: The HTTP attempt id; empty for a local process.
            request_headers: The request headers; secrets are redacted on write.
            request_body: The request body.
            response_status: The HTTP status.
            response_body: The response body, parsed or raw.
            actor: The actor that made the call.

        Returns:
            The transcript file written.
        """
        attempt = self.open(
            url=url,
            call_context=call_context,
            request_id=request_id,
            request_headers=request_headers,
            request_body=request_body,
            actor=actor,
        )
        attempt.response_status = response_status
        attempt.response_body = response_body
        attempt.observe_serving(response_body)
        attempt.write("completed" if 200 <= response_status < 300 else "failed")
        assert attempt.path is not None
        return attempt.path


@dataclasses.dataclass(frozen=True, slots=True)
class AuthEvent:
    """A settled authentication operation, without credential or endpoint data.

    Attributes:
        kind: The operation whose outcome is known.
        outcome: Whether it succeeded or was refused.
    """

    kind: Literal["refresh", "exchange", "recovery"]
    outcome: Literal["success", "failure"]


type AuthObserver = Callable[[AuthEvent], None]


class BearerCredential(Protocol):
    """A refreshable bearer source (`CommandToken`, `OAuthCredential`)."""

    def token(self) -> str:
        """Return a fresh-enough bearer."""
        ...

    def invalidate(self, status: int, rejected_bearer: str) -> bool:
        """Return whether the rejected bearer arms credential recovery."""
        ...


type ToolChoice = Literal["auto", "none"]


@dataclasses.dataclass(frozen=True, slots=True)
class ToolDefinition:
    """One tool exposed to the model.

    Attributes:
        name: The tool's name.
        description: The model-facing description.
        input_schema: The JSON schema of the arguments, generated from a pydantic model.
    """

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclasses.dataclass(frozen=True, slots=True)
class WebSearch:
    """One search the provider's hosted tool ran inside a response.

    Attributes:
        id: The provider's id for the search.
        query: The query the model sent; empty when the reply names none.
        status: `completed`, or the provider's word for another outcome; empty when unreported.
        urls: The result URLs on Messages; on Responses, the URLs the reply cites after the
            search.
    """

    id: str
    query: str = ""
    status: str = ""
    urls: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class ProviderResponse:
    """The response to one provider call.

    Attributes:
        text: The visible text.
        tool_uses: The tool calls the model made.
        stop_reason: The provider's stop reason, as spelled on the wire.
        input_tokens: Prompt tokens billed.
        output_tokens: Completion tokens billed.
        cache_read_tokens: Prompt tokens served from the cache.
        cache_write_tokens: Prompt tokens written to the cache.
        last_prompt_tokens: The whole prompt of the call's last model request, fresh and
            cached, when the counts above add up two requests; 0 when they are one's.
        cost_usd: The gateway-reported cost of this call (OpenRouter's `usage.cost`);
            None means unreported, so the price table estimates instead; zero means a free call.
        raw: The response body as received, its text valid Unicode.
        serving: The serving facts the backend reported.
        summary_block: The block to replay verbatim after an endpoint summary.
        thinking_blocks_dropped: The number of thinking blocks the endpoint dropped.
        tool_results_cleared: The number of tool results the endpoint cleared.
        refused: Tool-use ids the provider's own front-end answered with an error
            before agent6 could run them, with its text; the loop records the error
            as the result and runs nothing.
        web_searches: The hosted searches the response holds, in order.
        web_searches_billed: The hosted searches the provider bills for this response.
        cut_call: Whether the cut left a tool call incomplete; `tool_uses` and the content of
            `raw` do not hold that call.
    """

    text: str
    tool_uses: tuple[dict[str, Any], ...]
    stop_reason: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    last_prompt_tokens: int = 0
    cost_usd: float | None = None
    raw: dict[str, Any] = dataclasses.field(default_factory=dict)
    refused: dict[str, str] = dataclasses.field(default_factory=dict)
    summary_block: dict[str, Any] | None = None
    thinking_blocks_dropped: int = 0
    tool_results_cleared: int = 0
    serving: kinds.Serving = kinds.UNREPORTED
    web_searches: tuple[WebSearch, ...] = ()
    web_searches_billed: int = 0
    cut_call: bool = False

    def __post_init__(self) -> None:
        # The reply enters the run here: a lone surrogate the model wrote fails every writer after.
        for name in ("text", "tool_uses", "raw", "refused", "summary_block"):
            object.__setattr__(self, name, unicode_text.valid_unicode(getattr(self, name)))

    @property
    def usage(self) -> ProviderUsage:
        """The response's usage, without its content."""
        raw_usage = self.raw.get("usage") or {}
        details = raw_usage.get("input_tokens_details") or raw_usage.get("prompt_tokens_details")
        read_reported = raw_usage.get("cache_read_input_tokens") is not None or (
            json_shape.is_object(details) and details.get("cached_tokens") is not None
        )
        write_reported = raw_usage.get("cache_creation_input_tokens") is not None
        return ProviderUsage(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cache_read_tokens=self.cache_read_tokens
            if read_reported or self.cache_read_tokens
            else None,
            cache_write_tokens=self.cache_write_tokens
            if write_reported or self.cache_write_tokens
            else None,
            cost_usd=self.cost_usd,
        )


# The stop reasons of a reply that was cut off, lowercased.
_CUT_STOP_REASONS: dict[str, kinds.ReplyCut] = {
    "length": "output_cap",
    "max_output_tokens": "output_cap",
    "max_tokens": "output_cap",
    "model_context_window_exceeded": "context_window",
}


def cut_by(stop_reason: str) -> kinds.ReplyCut | None:
    """Return what cut a reply off.

    Args:
        stop_reason: The provider's stop reason, in any case and with any surrounding white space.

    Returns:
        The output cap or the context window; None for every other stop reason.
    """
    return _CUT_STOP_REASONS.get(stop_reason.strip().lower())


def complete_arguments(text: str | bytes) -> bool:
    """Return whether the last tool call of a cut reply holds all of its arguments.

    Args:
        text: The argument text that arrived. An empty one can belong to a call without arguments
            or to a call that the cut stopped before them, so it does not count as complete.

    Returns:
        True for a text that strict JSON reads as an object.
    """
    try:
        return json_shape.is_object(json_input.loads(text))
    except json.JSONDecodeError:
        return False
