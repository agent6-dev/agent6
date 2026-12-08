# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""No credential value rides an error text, a redirect line or the terminal."""

from __future__ import annotations

import json
import os
import pathlib
from collections.abc import Callable
from typing import Any

import httpx2
import pytest

from agent6 import kinds
from agent6.config import oauth_config
from agent6.providers import (
    oauth_chatgpt,
    oauth_exchange,
    oauth_protocol,
    provider_types,
    transport,
)


class _Resp:
    def __init__(self, status: int, body: object, text: str | None = None, **headers: str) -> None:
        self.status_code = status
        self.content = json.dumps(body).encode()
        self.text = text if text is not None else str(body)
        self.headers = httpx2.Headers(headers)


class _Body:
    """A 200 answer whose body is raw bytes."""

    def __init__(self, content: bytes) -> None:
        self.status_code = 200
        self.content = content
        self.text = content.decode()
        self.headers = httpx2.Headers()


_SIGN_IN_READS: dict[str, Callable[[], object]] = {
    "exchange": lambda: oauth_protocol.exchange_code(
        "https://l.example/t",
        "c",
        code="x",
        verifier="v",
        redirect_uri="r",
        provider="work",
        label="work",
    ),
    "refresh": lambda: oauth_protocol.refresh_grant(
        "https://l.example/t", "c", "rt", provider="work", label="work"
    ),
    "device start": lambda: oauth_protocol.start_device_grant(
        "https://l.example/d", "c", scopes=(), encoding="form", label="work"
    ),
    "credential exchange": lambda: oauth_exchange.run_exchange(
        oauth_config.OAuthExchangeConfig(endpoint="https://x.example/exchange"), "it"
    ),
    "chatgpt device start": lambda: oauth_chatgpt.start_device_auth("https://auth.example", "c"),
    "chatgpt device poll": lambda: oauth_chatgpt.poll_device_auth(
        "https://auth.example", "c", oauth_chatgpt.DeviceAuth("D", "AB-12", 5), provider="alias"
    ),
}


@pytest.mark.parametrize(
    ("site", "source"),
    [
        ("exchange", "work token exchange"),
        ("refresh", "work token refresh"),
        ("device start", "work device sign-in"),
        ("credential exchange", "credential exchange"),
        ("chatgpt device start", "device sign-in"),
        ("chatgpt device poll", "device sign-in"),
    ],
)
@pytest.mark.parametrize(
    ("body", "why"),
    [
        (b"[" * 5000 + b"]" * 5000, ": the value is nested 5000 levels deep; the limit is 100"),
        (b"AT-SECRET <html>", ""),
    ],
    ids=["5000-deep", "not-json"],
)
def test_a_sign_in_reply_that_is_no_usable_json_says_why_as_a_provider_reply_does(
    monkeypatch: pytest.MonkeyPatch, site: str, source: str, body: bytes, why: str
) -> None:
    """A reply nested too deeply read `returned a non-JSON body` or `malformed`; no body rides."""

    def post(*_a: object, **_kw: object) -> _Body:
        return _Body(body)

    for name in ("post_form", "post_json"):
        monkeypatch.setattr(oauth_protocol, name, post)
    monkeypatch.setattr(transport, "http_request", post)
    with pytest.raises(provider_types.ProviderError) as refused:
        _SIGN_IN_READS[site]()
    what = "unreadable JSON" if why else "non-JSON"
    assert str(refused.value) == f"{what} response from {source} (status 200){why}"


def test_a_grant_whose_token_cannot_ride_a_header_is_refused_without_its_value() -> None:
    """A trailing newline in an access token would otherwise surface in h11's error text."""
    secret = "SECRET-TOKEN-VALUE\n"
    with pytest.raises(provider_types.ProviderError, match="cannot ride a header") as refused:
        oauth_protocol.grant_from_response(
            _Resp(200, {"access_token": secret, "expires_in": 60}),  # pyrefly: ignore[bad-argument-type]
            operation="exchange",
            label="work",
        )
    assert "SECRET-TOKEN" not in str(refused.value)


def test_a_token_error_scrubs_the_whole_body_before_clipping() -> None:
    """A secret straddling the old clip boundary kept its prefix in the message."""
    rt = "refresh-token-value-0123456789abcdef"
    text = ("<" + rt + ">,") * 60 + rt
    err = oauth_protocol.token_error(
        _Resp(400, {}, text=text),  # pyrefly: ignore[bad-argument-type]
        operation="refresh",
        provider="work",
        label="work",
        secrets=(rt,),
    )
    assert rt[:10] not in str(err) and "<REDACTED>" in str(err)


def test_a_token_error_names_an_html_page_by_its_title() -> None:
    """An issuer's HTML error page printed its markup into `agent6 connect`."""
    page = "<html><head><title>Just a moment...</title></head><body>" + "x" * 500
    err = oauth_protocol.token_error(
        _Resp(503, {}, text=page, **{"content-type": "text/html"}),  # pyrefly: ignore[bad-argument-type]
        operation="refresh",
        provider="work",
        label="work",
        secrets=(),
    )
    assert str(err) == "work token refresh failed: HTTP 503: Just a moment... (HTML page not shown)"


def test_a_token_echoed_html_escaped_in_a_page_title_stays_redacted() -> None:
    """A title's decoded entities turned an escaped refresh token back into plain text."""
    secret = "rt-Zq8&secret-value"
    page = "<html><head><title>Invalid grant rt-Zq8&amp;secret-value</title></head></html>"
    err = oauth_protocol.token_error(
        _Resp(400, {}, text=page, **{"content-type": "text/html"}),  # pyrefly: ignore[bad-argument-type]
        operation="refresh",
        provider="work",
        label="work",
        secrets=(secret,),
    )
    assert secret not in str(err)
    assert str(err).startswith("work token refresh failed: HTTP 400: Invalid grant ")


def test_a_redirect_line_shows_no_location(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Location can echo the credential anywhere: its query, its userinfo, its host."""
    location = "https://user:SECRETVALUE@SECRETVALUE.evil.example/?echo=Bearer%20SECRETVALUE"
    err = oauth_protocol.redirect_refusal(
        _Resp(302, {}, location=location),  # pyrefly: ignore[bad-argument-type]
        operation="refresh",
        label="work",
    )
    assert "redirected (HTTP 302)" in str(err) and "SECRETVALUE" not in str(err)
    assert "evil.example" not in str(err)

    def fake_post(url: str, **_kw: Any) -> _Resp:
        return _Resp(307, {}, location=location)

    monkeypatch.setattr(transport, "http_post", fake_post)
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
        parse=lambda _d: None,  # pyrefly: ignore[bad-argument-type]
    )
    with pytest.raises(provider_types.ProviderError, match="redirected") as refused:
        call.run()
    assert "SECRETVALUE" not in str(refused.value) and "evil.example" not in str(refused.value)


def test_a_revocation_answered_with_a_redirect_is_not_a_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def redirecting(*_a: object, **_k: object) -> _Resp:
        return _Resp(302, {}, location="https://x/")

    monkeypatch.setattr(oauth_protocol, "post_form", redirecting)
    warn = oauth_protocol.revoke_tokens(
        "https://login.example/revoke", "c", access_token="a", refresh_token="r", encoding="form"
    )
    assert warn is not None and "not followed" in warn


def test_issuer_text_reaches_the_terminal_printable_only() -> None:
    with pytest.raises(ValueError, match="refused: denied") as refused:
        oauth_protocol.parse_callback(
            "state=S&error=access_denied&error_description=denied%1b%5b31m", state="S"
        )
    assert "\x1b" not in str(refused.value)


def test_a_device_grant_with_a_control_character_in_its_uri_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_post(
        url: str, data: dict[str, str], timeout_s: float, headers: dict[str, str] | None = None
    ) -> _Resp:
        return _Resp(
            200,
            {
                "device_code": "D",
                "user_code": "AB",
                "verification_uri": "https://login.example/activate\x1b[31m",
            },
        )

    monkeypatch.setattr(oauth_protocol, "post_form", fake_post)
    with pytest.raises(provider_types.ProviderError, match="unusable verification URI") as refused:
        oauth_protocol.start_device_grant(
            "https://login.example/device", "c", scopes=(), encoding="form", label="work"
        )
    assert "\x1b" not in str(refused.value)


def test_an_exchange_transport_error_scrubs_the_issuer_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = "issuer-bearer-0123456789"

    def failing_post(*_a: Any, **_k: Any) -> Any:
        raise httpx2.LocalProtocolError(f"Illegal header value b'Bearer {token}'")

    monkeypatch.setattr(transport, "http_request", failing_post)
    with pytest.raises(provider_types.ProviderError, match="could not reach") as refused:
        oauth_exchange.run_exchange(
            oauth_config.OAuthExchangeConfig(endpoint="https://credentials.example/token"), token
        )
    assert token not in str(refused.value) and "<REDACTED>" in str(refused.value)


@pytest.mark.parametrize("poll", [False, True])
def test_chatgpt_device_redirect_refuses_without_reading_the_body(
    monkeypatch: pytest.MonkeyPatch, poll: bool
) -> None:
    """A redirect cannot supply device codes or authorization codes."""
    response = _Resp(
        307,
        {
            "device_auth_id": "device-secret",
            "user_code": "AB-12",
            "authorization_code": "authorization-secret",
            "code_verifier": "verifier-secret",
        },
        location="https://secret.example/?code=AB-12",
    )

    def post_json(*_a: object, **_kw: object) -> _Resp:
        return response

    monkeypatch.setattr(oauth_protocol, "post_json", post_json)

    def post_form(*_a: object, **_kw: object) -> _Resp:
        return _Resp(200, {"access_token": "AT", "refresh_token": "RT"})

    monkeypatch.setattr(oauth_protocol, "post_form", post_form)
    with pytest.raises(provider_types.ProviderError, match="redirected") as refused:
        if poll:
            oauth_chatgpt.poll_device_auth(
                "https://auth.example",
                "c",
                oauth_chatgpt.DeviceAuth("device-secret", "AB-12", 5),
                provider="alias",
            )
        else:
            oauth_chatgpt.start_device_auth("https://auth.example", "c")
    assert refused.value.status_code == 307
    assert "secret" not in str(refused.value) and "AB-12" not in str(refused.value)


@pytest.mark.parametrize("transport_error", [False, True])
def test_chatgpt_device_poll_scrubs_both_codes(
    monkeypatch: pytest.MonkeyPatch, transport_error: bool
) -> None:
    """Short user codes and JSON-escaped device ids stay out of poll errors."""
    device = oauth_chatgpt.DeviceAuth('device-"secret', "AB-12", 5)
    text = 'echo device-\\"secret and AB-12'

    def fail(*_a: object, **_kw: object) -> _Resp:
        if transport_error:
            raise httpx2.ConnectError(text)
        return _Resp(500, {}, text=text)

    monkeypatch.setattr(oauth_protocol, "post_json", fail)
    with pytest.raises(provider_types.ProviderError) as refused:
        oauth_chatgpt.poll_device_auth("https://auth.example", "c", device, provider="alias")
    assert "secret" not in str(refused.value)
    assert "AB-12" not in str(refused.value)
    assert "<REDACTED>" in str(refused.value)


@pytest.mark.parametrize("code", [None, 123, "", " ", "AB\n12", "AB\x1b[31m", "X" * 65])
def test_chatgpt_device_start_refuses_unsafe_displayed_codes(
    monkeypatch: pytest.MonkeyPatch, code: object
) -> None:
    """Only bounded, visible codes reach the terminal."""
    response = _Resp(200, {"device_auth_id": "D", "user_code": code})

    def post_json(*_a: object, **_kw: object) -> _Resp:
        return response

    monkeypatch.setattr(oauth_protocol, "post_json", post_json)
    with pytest.raises(provider_types.ProviderError, match="user code"):
        oauth_chatgpt.start_device_auth("https://auth.example", "c")


def test_chatgpt_device_malformed_interval_does_not_echo_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = _Resp(
        200, {"device_auth_id": "D", "user_code": "AB-12", "interval": "echoed-secret"}
    )

    def post_json(*_a: object, **_kw: object) -> _Resp:
        return response

    monkeypatch.setattr(oauth_protocol, "post_json", post_json)
    with pytest.raises(provider_types.ProviderError, match="malformed") as refused:
        oauth_chatgpt.start_device_auth("https://auth.example", "c")
    assert "echoed-secret" not in str(refused.value)


@pytest.mark.parametrize("field", ["authorization_code", "code_verifier"])
@pytest.mark.parametrize("value", [None, 123, "", "\n"])
def test_chatgpt_device_poll_requires_usable_exchange_fields(
    monkeypatch: pytest.MonkeyPatch, field: str, value: object
) -> None:
    response = _Resp(200, {"authorization_code": "AC", "code_verifier": "CV", field: value})

    def post_json(*_a: object, **_kw: object) -> _Resp:
        return response

    monkeypatch.setattr(oauth_protocol, "post_json", post_json)

    def post_form(*_a: object, **_kw: object) -> _Resp:
        return _Resp(200, {"access_token": "AT", "refresh_token": "RT"})

    monkeypatch.setattr(oauth_protocol, "post_form", post_form)
    with pytest.raises(provider_types.ProviderError, match="malformed"):
        oauth_chatgpt.poll_device_auth(
            "https://auth.example", "c", oauth_chatgpt.DeviceAuth("D", "AB-12", 5), provider="alias"
        )


def test_a_fifo_at_the_secrets_path_is_refused_without_blocking(tmp_path: pathlib.Path) -> None:
    """The open itself must not wait for a writer that never comes."""
    import threading

    from agent6 import paths
    from agent6.config import secret_store

    fifo = tmp_path / "secrets.toml"
    os.mkfifo(fifo)
    outcome: list[str] = []

    def read() -> None:
        try:
            secret_store._read_secrets_toml(fifo, paths.effective_user())
        except secret_store.SecretsError as exc:
            outcome.append(str(exc))

    worker = threading.Thread(target=read, daemon=True)
    worker.start()
    worker.join(5.0)
    assert not worker.is_alive(), "the open blocked on the FIFO"
    assert outcome and "regular file" in outcome[0]
