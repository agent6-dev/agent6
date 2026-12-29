# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The request transport the HTTP providers' call paths share.

`ProviderCall` owns the attempt loop: per-attempt auth headers (a refreshable
credential is re-minted once on a 401 or 403), one-shot 400 body adaptation,
transcript recording, errors for malformed 2xx replies, usage metering and
the budget charge. Body construction, headers, adaptation, metering rules and
parsing stay per provider through its hook fields.
"""

from __future__ import annotations

import dataclasses
import html
import http
import json
import re
from collections.abc import Callable
from typing import Any
from urllib import parse

import httpx2

from agent6 import budget as agent6_budget
from agent6 import json_input, json_shape, kinds, media
from agent6.config import surface_config
from agent6.providers import media_errors, provider_types, request_headers

# The handshake bound; only a blackholed connect takes longer, and the watchdog cannot cut one.
CONNECT_TIMEOUT_S = 20.0


def granular_timeout(timeout: float) -> httpx2.Timeout:
    """Return the timeout for read, write and pool, with the connect phase bounded on its own."""
    return httpx2.Timeout(timeout, connect=min(CONNECT_TIMEOUT_S, timeout))


# A full-window reply is a few MiB; the cap stops a hostile endpoint from being buffered whole.
MAX_RESPONSE_BYTES = 64 * 1024 * 1024
# A token, device or exchange answer is a small JSON object; a larger one is refused.
CREDENTIAL_BODY_BYTES = 1024 * 1024


def trust_env_for(url: str) -> bool:
    """Return whether a request to the URL may use the ambient proxy settings.

    A plaintext loopback destination is the one place a credential is not readable on the
    wire; an `HTTP_PROXY` would carry it off the host, so it is never consulted for one.

    Args:
        url: The destination.

    Returns:
        False for a loopback host, True otherwise.
    """
    return not surface_config.is_loopback_host(parse.urlsplit(url).hostname or "")


def http_post(
    url: str, *, headers: dict[str, str], content: bytes, timeout: float
) -> httpx2.Response:
    """Make one model-call POST and read the body under the size cap; the seam tests stub.

    Args:
        url: The URL.
        headers: The request headers.
        content: The request body.
        timeout: The read budget in seconds.

    Returns:
        The response with its body read.

    Raises:
        ProviderError: The body exceeded `MAX_RESPONSE_BYTES` (retryable).
    """
    return http_request("POST", url, headers=headers, content=content, timeout=timeout)


def http_request(
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    timeout: float,
    content: bytes | None = None,
    json: dict[str, Any] | None = None,
    params: dict[str, str] | None = None,
    cap: int | None = None,
) -> httpx2.Response:
    """Make one request that follows no redirect and read its body under a cap.

    A credential request (a token endpoint, an exchange) passes `CREDENTIAL_BODY_BYTES`:
    an issuer that streams an endless body cannot grow the process. The seam tests stub.

    Args:
        method: The HTTP method.
        url: The URL.
        headers: The request headers.
        timeout: The read budget in seconds.
        content: A raw request body.
        json: A JSON request body.
        params: Query parameters.
        cap: The most bytes the body may hold; None takes `MAX_RESPONSE_BYTES`.

    Returns:
        The response with its body read.

    Raises:
        ProviderError: The body exceeded the cap (retryable).
    """
    cap = MAX_RESPONSE_BYTES if cap is None else cap
    with httpx2.stream(
        method,
        url,
        headers=headers,
        content=content,
        json=json,
        params=params,
        timeout=granular_timeout(timeout),
        follow_redirects=False,
        trust_env=trust_env_for(url),
    ) as resp:
        body = bytearray()
        for chunk in resp.iter_bytes():
            body.extend(chunk)
            if len(body) > cap:
                raise provider_types.ProviderError(
                    f"provider response exceeded {cap} bytes; refusing to buffer it"
                )
        # The body is decoded, so the wire's representation headers no longer describe it.
        response_headers = [
            (k, v)
            for k, v in httpx2.Headers(resp.headers).multi_items()
            if k not in ("content-encoding", "content-length")
        ]
        return httpx2.Response(
            resp.status_code,
            headers=response_headers,
            content=bytes(body),
            request=resp.request,
        )


def _has_assistant_output(data: dict[str, object]) -> bool:
    """Return whether a 2xx body carries a real assistant response, in either wire shape.

    A top-level `error` beside real output is incidental, not an envelope; a
    placeholder choice with null content is not output.

    Args:
        data: The parsed body.

    Returns:
        True when a choice carries content or tool_calls, or the Anthropic `content`
        list is non-empty.
    """
    choices = data.get("choices")
    if json_shape.is_array(choices):
        for ch in choices:
            msg = ch.get("message") if json_shape.is_object(ch) else None
            if json_shape.is_object(msg) and (msg.get("content") or msg.get("tool_calls")):
                return True
    content = data.get("content")
    return json_shape.is_array(content) and bool(content)


# The documented statuses behind string error codes, so an in-band error keeps its retry class.
_ERROR_CODE_STATUS: dict[str, int] = {
    # OpenAI-family `code`
    "context_length_exceeded": 400,
    "credit_balance_exhausted": 402,
    "insufficient_quota": 402,
    "invalid_api_key": 401,
    "invalid_prompt": 400,
    "model_not_found": 404,
    "usage_not_included": 402,
    # Open Responses `type`, with the status its error-type table gives
    "invalid_request": 400,
    "model_error": 500,
    "not_found": 404,
    "server_error": 500,
    "too_many_requests": 429,
    # Anthropic `type`
    "invalid_request_error": 400,
    "authentication_error": 401,
    "billing_error": 402,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "api_error": 500,
    "overloaded_error": 529,
}


def envelope_status(err: object) -> int | None:
    """Read the HTTP status an error envelope carries.

    A numeric `code` is read directly; a documented string `code` or `type` maps
    to its status. Threaded into `ProviderError.status_code`, it lets the retry
    wrapper treat a 402 as permanent and a 429 or 5xx as retryable.

    Args:
        err: The envelope's `error` value.

    Returns:
        The status when it is a real 4xx or 5xx, else None (retryable).
    """
    if not json_shape.is_object(err):
        return None
    code = err.get("code")
    if isinstance(code, bool):
        code = None
    if isinstance(code, int):
        return code if 400 <= code <= 599 else None
    if isinstance(code, str) and re.fullmatch(r"[45][0-9]{2}", code):
        return int(code)
    for label in (code, err.get("type")):
        if isinstance(label, str) and label in _ERROR_CODE_STATUS:
            return _ERROR_CODE_STATUS[label]
    return None


def envelope_detail(err: object) -> str:
    """Return an error envelope as `code: message`, tolerating a bare string or an empty object."""
    if json_shape.is_object(err):
        label = err.get("code") or err.get("type") or "error"
        param = f" (param: {err['param']})" if err.get("param") else ""
        return f"{label}: {err.get('message') or err}{param}"
    return str(err)


def error_status(status: int, body: str) -> int:
    """Return an HTTP error's status; on a 429, a body naming another 4xx sets it.

    A spent balance or a plan without the usage (`insufficient_quota`,
    `usage_not_included`) can arrive as a 429, and no wait mends either.

    Args:
        status: The HTTP status.
        body: The error body.

    Returns:
        The status the retry policy reads.
    """
    if status != 429:
        return status
    try:
        data: object = json_input.loads(body)
    except ValueError:
        return status
    named = envelope_status(data.get("error")) if json_shape.is_object(data) else None
    return named if named is not None and 400 <= named < 500 else status


_HTML_TITLE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
# A page's title sits in its head; the search reads no further, whatever the body's size.
_TITLE_SCAN_CHARS = 8192


def error_excerpt(
    resp: httpx2.Response, text: str, redact: Callable[[str], str], *, limit: int = 500
) -> str:
    """Return an error body short enough for a message; an HTML page reads as its title.

    A gateway's or a proxy's HTML page (a CDN's 504) is markup, not a reason; the
    transcript keeps the page. The redaction runs on the shown text before the cut,
    after a title's entities are decoded, so an escaped credential is caught too.

    Args:
        resp: The response, for its `content-type` and status.
        text: Its body.
        redact: Replaces the request's credentials in the shown text.
        limit: The most characters kept.

    Returns:
        The body, cut after `limit` characters and then marked `…`; for an HTML page, its
        title or else the status phrase, marked as a page not shown.
    """
    content_type = (resp.headers.get("content-type") or "").lower()
    sniffed = text[:_TITLE_SCAN_CHARS].lstrip()[:15].lower().startswith(("<!doctype html", "<html"))
    if "html" in content_type or sniffed:
        match = _HTML_TITLE.search(text, 0, _TITLE_SCAN_CHARS)
        try:
            title = " ".join(html.unescape(match.group(1)).split()) if match else ""
        except ValueError:  # a decimal reference past `sys.get_int_max_str_digits()` digits
            title = ""
        try:
            phrase = http.HTTPStatus(resp.status_code).phrase
        except ValueError:
            phrase = ""
        text = f"{title or phrase} (HTML page not shown)".lstrip()
    shown = redact(text)
    return shown if len(shown) <= limit else f"{shown[:limit]}…"


def http_error_text(status: int, excerpt: str) -> str:
    """Return the endpoint's answer without inferring a vendor from the wire format."""
    return f"HTTP {status}: {excerpt}" if excerpt else f"HTTP {status}"


def json_failure(source: str, status: int, exc: ValueError) -> str:
    """Return why an answer's body is no usable JSON, in the words of every provider reply.

    Args:
        source: Who answered: an API's label, or a sign-in step.
        status: The answer's HTTP status.
        exc: What `json_input.loads` raised.

    Returns:
        `unreadable JSON response from <source> (status N): <why>` for JSON past
        `json_input`'s limits; else `non-JSON response from <source> (status N)`.
    """
    if isinstance(exc, json_input.JSONLimitError):
        return f"unreadable JSON response from {source} (status {status}): {exc}"
    return f"non-JSON response from {source} (status {status})"


def _tier_mismatch(route: kinds.ModelRoute, serving: kinds.Serving) -> str:
    """Return the refusal when the reported tier differs from a concrete request."""
    if serving.requested_tier not in (None, "auto") and serving.canonical_tier not in (
        None,
        serving.requested_tier,
    ):
        return (
            f"providers.{route.provider}.service_tier: asked {serving.requested_tier!r},"
            f" served {serving.tier!r}"
        )
    return ""


def _book_response(
    budget: agent6_budget.BudgetTracker | None,
    route: kinds.ModelRoute,
    parsed: provider_types.ProviderResponse,
) -> None:
    """Book the response on the requested route at the tier that served it."""
    if budget is not None:
        budget.record(
            route=route,
            serving=parsed.serving,
            input_tokens=parsed.input_tokens,
            output_tokens=parsed.output_tokens,
            cache_read_tokens=parsed.cache_read_tokens,
            cache_write_tokens=parsed.cache_write_tokens,
            cost_usd=parsed.cost_usd,
            web_searches=parsed.web_searches_billed,
        )


def meter_completion(
    budget: agent6_budget.BudgetTracker | None,
    route: kinds.ModelRoute,
    parsed: provider_types.ProviderResponse,
    api_label: str,
) -> None:
    """Book the response's usage, then refuse a completion the upstream failed.

    OpenRouter reports an upstream failure as a 200 whose choice carries
    `finish_reason: "error"` and no content; returned as a finished turn it would
    read as the model going quiet, raised it retries. The usage is booked first:
    the provider billed those tokens either way. Both the decoded and the streamed
    response shape pass through here, so neither drifts from the other.

    Args:
        budget: The run's tracker; None books nothing.
        route: The provider and model billed.
        parsed: The parsed response.
        api_label: The name that leads the error.

    Raises:
        ProviderError: The upstream failed the completion.
    """
    _book_response(budget, route, parsed)
    if reason := _tier_mismatch(route, parsed.serving):
        raise provider_types.ProviderError(reason, fatal=True, usage=parsed.usage)
    if (
        parsed.stop_reason.strip().lower() == "error"
        and not parsed.text.strip()
        and not parsed.tool_uses
    ):
        raise provider_types.ProviderError(
            f"{api_label} response carries finish_reason='error' with no content:"
            " the upstream failed this completion",
            usage=parsed.usage,
        )


@dataclasses.dataclass(frozen=True, slots=True)
class SettingKeys:
    """The role's sampling keys and the keys each panel entry overrides."""

    temperature: str = ""
    effort: str = ""
    reviewers: tuple[frozenset[str], ...] = ()

    def sent(
        self,
        context: request_headers.RequestContext | None,
        taken: frozenset[str],
        *,
        temperature: float | None = None,
        effort: str | None,
    ) -> dict[str, tuple[str, float | str]]:
        """Pair each setting the typed keys wrote with its source key and requested value.

        Args:
            context: The call's identity, including its panel index when reviewing.
            taken: The settings written by `extra_body` instead.
            temperature: The requested temperature.
            effort: The requested effort, before translation into the backend's fields.

        Returns:
            Only settings that contributed to the request.
        """
        call = context.call_context if context else None
        index = call.reviewer_index if call else None
        sent: dict[str, tuple[str, float | str]] = {}
        for name, key, value in (
            ("temperature", self.temperature, temperature),
            ("effort", self.effort, effort),
        ):
            if not key or value is None or name in taken:
                continue
            if (
                index is not None
                and 0 <= index < len(self.reviewers)
                and name in self.reviewers[index]
            ):
                sent[name] = f"review.reviewers.{index}.{name}", value
            else:
                sent[name] = key, value
        return sent


@dataclasses.dataclass(frozen=True, slots=True)
class ProviderCall:
    """One provider API call: the attempt loop around a built request body.

    Attributes:
        api_label: The format name for response diagnostics.
        backend: The wire format ("openai", "anthropic", "chatgpt", "responses").
        url: The URL dialled.
        body: The request body; an adaptation mutates it in place.
        timeout_s: The read budget in seconds.
        api_key: The static credential, used when `credential` is None.
        credential: A refreshable bearer; retries once on 401 or a recoverable 403.
        auth_observer: Receives the post-401 retry's outcome; None observes nothing.
        transcript_sink: Where each round-trip is recorded; None records nothing.
        budget: The run's tracker; None skips metering.
        route: The provider and model billed.
        facts: The call's request facts; every attempt mints its own request id.
        build_headers: Builds the attempt's headers from its token and facts.
        adapt_400: Receives `(status, error_text, body)`, the text scrubbed of credentials,
            and returns True after rewriting the body (and latching provider state) so the
            next attempt sends the adapted request.
        adapt_attempts: One extra attempt per adaptation possible for this body.
        require_metered: Refuses a 2xx body that lacks usage when a budget is set.
        parse: Parses a 2xx body.
        settings: The typed keys and values that wrote the request's sampling fields.
        stream: Replaces the non-streaming POST when set; receives the attempt's headers
            and facts, and its errors flow through the same adapt and refresh logic.
    """

    api_label: str
    backend: str
    url: str
    body: dict[str, Any]
    timeout_s: float
    api_key: str
    credential: provider_types.BearerCredential | None
    transcript_sink: provider_types.TranscriptRecorder | None
    budget: agent6_budget.BudgetTracker | None
    route: kinds.ModelRoute
    facts: request_headers.RequestFacts
    build_headers: Callable[[str, request_headers.RequestFacts], dict[str, str]]
    adapt_400: Callable[[int | None, str, dict[str, Any]], bool]
    adapt_attempts: int
    require_metered: Callable[[dict[str, Any]], None]
    parse: Callable[[dict[str, Any]], provider_types.ProviderResponse]
    stream: (
        Callable[[dict[str, str], request_headers.RequestFacts], provider_types.ProviderResponse]
        | None
    ) = None
    auth_observer: provider_types.AuthObserver | None = None
    settings: dict[str, tuple[str, float | str]] = dataclasses.field(default_factory=dict)

    def _attempt_headers(self, token: str) -> dict[str, str]:
        """Return the attempt's headers and report its facts to the caller."""
        headers = self.build_headers(token, self.facts)
        if self.facts.context is not None and self.facts.context.observe is not None:
            self.facts.context.observe(self.facts)
        return headers

    def _observe_recovery(self, pending: bool, status: int | None) -> None:
        """Report a pending retry's answer, never an interrupted or unanswered request."""
        if pending and self.auth_observer is not None and status is not None:
            self.auth_observer(
                provider_types.AuthEvent(
                    "recovery", "success" if 200 <= status < 300 else "failure"
                )
            )

    def run(self) -> provider_types.ProviderResponse:
        """Make the call, retrying once for a credential recovery and once per body adaptation.

        Returns:
            The parsed response.

        Raises:
            ProviderError: A transport error, an API error status, a malformed 2xx,
                or a completion the upstream failed.
        """
        cred = self.credential
        max_attempts = (2 if cred is not None else 1) + self.adapt_attempts
        # One credential recovery per call: an adaptation slot never buys a second rotation.
        recovered = False
        recovery_pending = False
        for attempt in range(max_attempts):
            token = cred.token() if cred is not None else self.api_key
            call = dataclasses.replace(self, facts=self.facts.attempt())
            headers = call._attempt_headers(token)

            if self.stream is not None:
                try:
                    result = self.stream(headers, call.facts)
                except provider_types.ProviderError as exc:
                    self._observe_recovery(recovery_pending, exc.status_code)
                    recovery_pending = False
                    exc.args = (self._safe_text(str(exc), headers),)
                    self._refuse_settings(exc, exc.serving)
                    if self._adapt(exc, can_retry=attempt + 1 < max_attempts):
                        continue
                    if (
                        cred is not None
                        and not recovered
                        and attempt + 1 < max_attempts
                        and exc.status_code in (401, 403)
                        and (
                            cred.invalidate(
                                exc.status_code,
                                headers.get("authorization", "").removeprefix("Bearer "),
                            )
                            or exc.status_code == 401
                        )
                    ):
                        recovered = True
                        recovery_pending = exc.status_code == 401
                        continue
                    raise
                self._observe_recovery(recovery_pending, 200)
                return result

            with call._open_transcript(headers).capture() as transcript:
                try:
                    resp = http_post(
                        self.url,
                        headers=headers,
                        content=json.dumps(self.body).encode("utf-8"),
                        timeout=self.timeout_s,
                    )
                except httpx2.HTTPError as exc:
                    transcript.response_body = f"HTTPError: {exc}"
                    raise provider_types.ProviderError(
                        f"HTTP error calling {self.url} ({self.backend} format): "
                        f"{self._safe_text(str(exc), headers)}"
                    ) from exc
                transcript.response_status = resp.status_code
                transcript.response_headers = dict(resp.headers)
                transcript.response_body = self._safe_text(resp.text, headers)[:8192]

                error = self._response_error(resp, transcript.response_body, headers)
                if (
                    cred is not None
                    and not recovered
                    and attempt + 1 < max_attempts
                    and resp.status_code in (401, 403)
                ) and (
                    cred.invalidate(
                        resp.status_code,
                        headers.get("authorization", "").removeprefix("Bearer "),
                    )
                    or resp.status_code == 401
                ):
                    recovered = True
                    recovery_pending = resp.status_code == 401
                    continue
                if 300 <= resp.status_code < 400:
                    self._observe_recovery(recovery_pending, resp.status_code)
                    # Redirects are never followed: the bearer would go wherever `location` says.
                    raise provider_types.ProviderError(
                        f"provider redirected (HTTP {resp.status_code}); refusing to follow with"
                        " credentials (the Location is not shown: it may echo them)",
                        status_code=resp.status_code,
                    )
                if error is not None:
                    self._observe_recovery(recovery_pending, resp.status_code)
                    recovery_pending = False
                    if self._adapt(error, resp, can_retry=attempt + 1 < max_attempts):
                        continue
                    raise error
                return call._decode_success(
                    headers, resp, transcript=transcript, recovery_pending=recovery_pending
                )
        raise provider_types.ProviderError(
            f"{self.api_label} auth retry exhausted"
        )  # pragma: no cover

    def _adapt(
        self,
        error: provider_types.ProviderError,
        resp: httpx2.Response | None = None,
        *,
        can_retry: bool,
    ) -> bool:
        """Leave length refusals to the worker, then check media and request options.

        Args:
            error: The classified refusal.
            resp: The HTTP response, absent for a stream.
            can_retry: Whether the call has an attempt left.

        Returns:
            Whether the next attempt should send an adapted body.
        """
        if isinstance(error, provider_types.RequestTooLongError):
            return False
        # The checks read the error body; the message carries only an excerpt.
        status = resp.status_code if resp is not None else error.status_code
        detail = error.error_body or str(error)
        media_errors.raise_rejection(status, resp.text if resp is not None else detail, self.body)
        return can_retry and self.adapt_400(status, detail, self.body)

    def _open_transcript(self, headers: dict[str, str]) -> provider_types.TranscriptAttempt:
        """Return the transcript evidence for one JSON request."""
        transcript = (
            self.transcript_sink.open(
                url=self.url,
                call_context=self.facts.context.call_context if self.facts.context else None,
                request_id=self.facts.request_id,
                request_headers=headers,
                request_body=self.body,
            )
            if self.transcript_sink is not None
            else provider_types.TranscriptAttempt(request_headers=headers)
        )
        transcript.serving = kinds.Serving(
            requested_tier=provider_types.requested_tier(self.backend, self.body)
        )
        return transcript

    def _response_error(
        self, resp: httpx2.Response, detail: str, headers: dict[str, str]
    ) -> provider_types.ProviderError | None:
        """Return an HTTP error with its status and retry hint, or None for success."""
        if resp.status_code < 400:
            return None
        excerpt = error_excerpt(resp, detail, lambda text: self._safe_text(text, headers))
        exc = provider_types.response_error(
            resp.text,
            http_error_text(resp.status_code, excerpt),
            status_code=error_status(resp.status_code, detail),
            tier_refused=provider_types.refuses_service_tier(detail, resp.status_code),
            retry_after_s=provider_types.parse_retry_after(resp.headers),
            error_body=detail,
        )
        self._refuse_settings(exc)
        return exc

    def _refuse_settings(
        self,
        exc: provider_types.ProviderError,
        serving: kinds.Serving = kinds.UNREPORTED,
    ) -> None:
        """Name a refused setting and end the call with the endpoint's reason.

        Args:
            exc: The upstream error, with secrets removed.
            serving: The facts observed before the error.

        Raises:
            ProviderError: The endpoint refused a typed setting.
        """
        if exc.fatal:
            return
        tier = provider_types.requested_tier(self.backend, self.body)
        if tier is not None and (reason := _tier_mismatch(self.route, serving)):
            exc.args = (f"{reason}: {exc}",)
            exc.fatal = True
            raise exc
        if isinstance(exc, provider_types._ParameterError):
            for name, (key, value) in self.settings.items():
                if not exc.paths.isdisjoint(kinds.SETTING_WIRE_PATHS[self.backend][name]):
                    exc.args = (f"request sent {value!r} for {key}: {exc}",)
                    exc.fatal = True
                    raise exc
        if tier is None:
            return
        if exc.tier_refused or exc.status_code in (400, 422):
            exc.args = (
                f"request sent {tier!r} for providers.{self.route.provider}.service_tier: {exc}",
            )
        if exc.tier_refused:
            exc.fatal = True
            raise exc

    def _safe_text(self, text: str, headers: dict[str, str]) -> str:
        """Scrub image echoes and credentials before an error is logged or clipped.

        Args:
            text: The upstream error text.
            headers: The attempt's credential-bearing headers.

        Returns:
            The safe error text.
        """
        clean = media.omit_payloads(
            {"request": self.body, "error": provider_types.scrub_secret_values(text, headers)}
        )
        return str(clean["error"])

    def _decode_success(
        self,
        headers: dict[str, str],
        resp: httpx2.Response,
        *,
        transcript: provider_types.TranscriptAttempt,
        recovery_pending: bool = False,
    ) -> provider_types.ProviderResponse:
        """Decode, record, check and meter a 2xx response.

        Args:
            headers: The attempt's request headers.
            resp: The response.
            transcript: The attempt's response evidence.
            recovery_pending: Whether this is the one post-401 retry's answer.

        Returns:
            The parsed response.

        Raises:
            ProviderError: A non-JSON or malformed body, an error envelope or a tier mismatch.
        """
        try:
            data: object = json_input.loads(resp.content)
        except (json.JSONDecodeError, ValueError) as exc:
            # A gateway glitch; without a status the error is retryable.
            what = json_failure(self.api_label, resp.status_code, exc)
            excerpt = error_excerpt(resp, resp.text, lambda text: self._safe_text(text, headers))
            raise provider_types.ProviderError(f"{what}: {excerpt}") from exc
        if not json_shape.is_object(data):
            raise provider_types.ProviderError(
                f"{self.api_label} returned a non-object JSON body "
                ""
                f"(status {resp.status_code}): "
                f"{self._safe_text(resp.text, headers)[:500]}"
            )
        transcript.observe_serving(data)
        transcript.response_body = data
        try:
            try:
                err = data.get("error")
                if err and not _has_assistant_output(data):
                    status = envelope_status(err)
                    self._observe_recovery(recovery_pending, status)
                    refusal = provider_types.response_error(
                        err,
                        f"error in 2xx body: {self._safe_text(envelope_detail(err), headers)}",
                        status_code=status,
                        tier_refused=provider_types.refuses_service_tier(err, status),
                        retry_after_s=provider_types.parse_retry_after(resp.headers),
                    )
                    raise refusal
                if self.budget is not None:
                    self.require_metered(data)
                parsed = self.parse(data)
            except provider_types.WIRE_SHAPE_ERRORS as exc:
                raise provider_types.ProviderError(
                    f"{self.api_label} 2xx body did not match the wire shape: {exc!r}"
                ) from exc
        except provider_types.ProviderError as exc:
            # A failed generation can carry a bill. Its output need not be parseable.
            usage = data.get("usage")
            if json_shape.is_object(usage) and usage:
                try:
                    # The Messages parser requires a stop reason; the others ignore the key.
                    billed = self.parse({"usage": usage, "stop_reason": "error"})
                    if self.budget is not None and billed.cost_usd is None:
                        self.require_metered(data)
                except (provider_types.ProviderError, *provider_types.WIRE_SHAPE_ERRORS):
                    pass  # Malformed usage does not replace the upstream error.
                else:
                    _book_response(
                        self.budget,
                        self.route,
                        dataclasses.replace(billed, serving=transcript.serving),
                    )
                    exc.usage = billed.usage
            if (
                self.budget is not None
                and isinstance(exc, provider_types.UnreportedUsageError)
                and exc.usage is None
            ):
                self.budget.record_unreported(self.route)
            self._refuse_settings(exc, transcript.serving)
            raise
        parsed = dataclasses.replace(parsed, serving=transcript.serving)
        transcript.usage = parsed.usage if data.get("usage") else None
        meter_completion(self.budget, self.route, parsed, self.api_label)
        self._observe_recovery(recovery_pending, resp.status_code)
        return parsed
