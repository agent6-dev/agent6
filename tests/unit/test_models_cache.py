# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for the live + cached provider model listing (agent6.models.cache)."""

from __future__ import annotations

import contextlib
import functools
import json
import os
import pathlib
import time
from unittest import mock

import httpx2
import pytest

from agent6 import kinds
from agent6.config import provider_config, secret_store
from agent6.models import cache as models_cache
from agent6.models import listing_store, pricing
from agent6.models import registry as models_registry
from agent6.providers import oauth, oauth_protocol, provider_types, transport
from tests import price_env


def test_chatgpt_listing_refuses_old_format_entry_before_sending_a_bearer(
    cache_home: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A listing with an old-format entry reports a missing sign-in without sending a bearer."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    secret_store.save_secret(
        "work",
        "",
        extra={
            "oauth_access_token": "AT",
            "oauth_refresh_token": "RT",
            "oauth_expires_at": "9999999999",
        },
    )
    with (
        mock.patch.object(transport, "http_request") as request,
        pytest.raises(
            oauth.BoundGrantError,
            match=r"No ChatGPT sign-in stored for provider 'work'.*agent6 connect work",
        ) as refused,
    ):
        models_cache._fetch(
            "work", provider_config.ChatGPTProviderEntry(backend="chatgpt"), None, 1
        )
    assert refused.value.cause == "missing"
    request.assert_not_called()


def test_chatgpt_listing_uses_holder_without_refresh_and_falls_back_to_cache(
    cache_home: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An expired bound bearer goes through the holder without rotating during a listing."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    entry = provider_config.ChatGPTProviderEntry(backend="chatgpt")
    secret_store.save_oauth_grant(
        "work", oauth.stored_grant_for(oauth_protocol.TokenGrant("expired", "RT", 1), entry, now=1)
    )
    path = cache_home / "models" / "work.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"models": ["cached"]}))
    real_token = oauth.OAuthCredential.token
    seen: list[dict[str, object]] = []

    def token(self: oauth.OAuthCredential, **kwargs: object) -> str:
        seen.append(kwargs)
        return real_token(self, **kwargs)  # pyrefly: ignore[bad-argument-type]

    def refused(method: str, url: str, **kwargs: object) -> httpx2.Response:
        assert kwargs["headers"]["authorization"] == "Bearer expired"  # pyrefly: ignore[bad-index]
        return httpx2.Response(401, request=httpx2.Request(method, url))

    monkeypatch.setattr(oauth.OAuthCredential, "token", token)
    monkeypatch.setattr(transport, "http_request", refused)
    assert models_cache.list_models("work", entry, None, ttl_s=0) == ["cached"]
    assert seen == [{"refresh": False}]


@pytest.fixture
def cache_home(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> pathlib.Path:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return tmp_path / "cache" / "agent6"


def _ok_response(ids: list[str]) -> object:
    def _get(
        method: str, url: str, headers: dict[str, str], timeout: float, **_kw: object
    ) -> httpx2.Response:
        return httpx2.Response(
            200, json={"data": [{"id": i} for i in ids]}, request=httpx2.Request("GET", url)
        )

    return _get


def test_fetches_and_caches_openai(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(transport, "http_request", _ok_response(["gpt-x", "gpt-y"]))
    entry = provider_config.OpenAIProviderEntry(
        backend="openai", base_url="https://api.openai.com/v1"
    )
    out = models_cache.list_models("openai", entry, "sk-test")
    assert out == ["gpt-x", "gpt-y"]
    cached = json.loads((cache_home / "models" / "openai.json").read_text())
    assert cached["models"] == ["gpt-x", "gpt-y"]


def test_listing_skips_bad_rows_without_losing_other_facts(cache_home: pathlib.Path) -> None:
    """Bad IDs cannot supply facts, and a bad field does not discard a valid model."""
    entry = provider_config.OpenAIProviderEntry(backend="openai", base_url="https://models.example")
    rates = {"prompt": "1e-6", "completion": 0, "web_search": "0.01"}
    rows = [
        None,
        {"id": ["bad"], "pricing": rates, "architecture": {"input_modalities": ["image"]}},
        {"id": "mixed", "pricing": rates, "architecture": {"input_modalities": ["image", 1]}},
        {"id": "empty", "architecture": {"input_modalities": list[str]()}, "context_length": 0},
        {"id": "overflow", "pricing": {"prompt": "1e400", "completion": 0}},
        {
            "id": "mixed",
            "service_tier": "flex",
            "context_length": 2048,
            "pricing": {
                "prompt": 0.000002,
                "completion": "0.000003",
                "input_cache_read": "1e-6",
                "input_cache_write": 0,
                "web_search": 0.02,
            },
        },
    ]
    response = httpx2.Response(
        200, json={"data": rows}, request=httpx2.Request("GET", f"{entry.base_url}/models")
    )
    with mock.patch.object(transport, "http_request", return_value=response):
        assert models_cache.fetch_models_live("p", entry, None) == ["mixed", "empty", "overflow"]
    assert json.loads((cache_home / "models/p.json").read_text()) == {
        "models": ["mixed", "empty", "overflow"],
        "binding": listing_store.binding(entry),
        "context": {"mixed": 2048},
        "modalities": {"empty": []},
        "pricing": {"mixed": [1, 0], "overflow": [float("inf"), 0]},
        "tier_pricing": {"flex": {"mixed": [2, 3, 1, 0]}},
        "search_pricing": {"mixed": 0.01},
    }
    assert models_cache.cached_input_capabilities("p", entry, "mixed").image == "unknown"
    assert models_cache.cached_input_capabilities("p", entry, "empty").image == "unsupported"
    providers = {"p": entry}
    route = kinds.ModelRoute("p", "mixed")
    assert pricing.lookup_price(route, providers, served_tier="default") == pricing.Quote(
        pricing.Price(1, 0), route, 0.01
    )
    assert pricing.lookup_price(route, providers, served_tier="flex") == pricing.Quote(
        pricing.Price(2, 3, 1, 0), route, 0.01
    )
    assert pricing.lookup_price(route, providers, served_tier="priority") is None
    assert pricing.lookup_price(kinds.ModelRoute("p", "overflow"), providers) is None


def test_mixed_cached_lists_are_not_partial_facts(cache_home: pathlib.Path) -> None:
    """Filtering nonstrings would trust an incomplete catalog or assert image support."""
    entry = provider_config.OpenAIProviderEntry(backend="openai")
    path = cache_home / "models/p.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "binding": listing_store.binding(entry),
                "models": ["m", 1],
                "modalities": {"m": ["image", False]},
            }
        )
    )
    assert listing_store.model_ids(listing_store.read(path)) is None
    assert models_cache.cached_input_capabilities("p", entry, "m").image == "unknown"


@pytest.mark.parametrize(
    "entry",
    [
        provider_config.OpenAIProviderEntry(backend="openai", base_url="https://models.example/v1"),
        provider_config.ChatGPTProviderEntry(
            backend="chatgpt", base_url="https://models.example/v1"
        ),
    ],
)
@pytest.mark.parametrize("cap", [16, 1024])
def test_model_listings_use_the_capped_request(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    entry: provider_config.OpenAIProviderEntry | provider_config.ChatGPTProviderEntry,
    cap: int,
) -> None:
    """Both listing formats use the default cap and propagate its retryable refusal."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    if isinstance(entry, provider_config.ChatGPTProviderEntry):
        secret_store.save_oauth_grant(
            "p",
            oauth.stored_grant_for(
                oauth_protocol.TokenGrant("AT", "RT", 3600), entry, now=time.time()
            ),
        )
    url = "https://models.example/v1/models"
    if isinstance(entry, provider_config.ChatGPTProviderEntry):
        url += "?client_version=1.0.0"
    response = httpx2.Response(
        200,
        json={"data": [{"id": "m1"}], "models": [{"slug": "m1"}]},
        request=httpx2.Request("GET", url),
    )
    monkeypatch.setattr(transport, "MAX_RESPONSE_BYTES", cap)
    with (
        mock.patch.object(httpx2, "get", return_value=response),
        mock.patch.object(httpx2, "stream", return_value=contextlib.nullcontext(response)),
        mock.patch.object(transport, "http_request", wraps=transport.http_request) as request,
    ):
        if cap == 16:
            with pytest.raises(provider_types.ProviderError) as refused:
                models_cache._fetch("p", entry, "AT", 7.0)
            assert str(refused.value) == (
                "provider response exceeded 16 bytes; refusing to buffer it"
            )
            assert refused.value.status_code is None and not refused.value.fatal
        else:
            assert models_cache._fetch("p", entry, "AT", 7.0) == models_cache.Listing(
                ["m1"], {}, {}, {}
            )
    request.assert_called_once()
    assert request.call_args.args == ("GET", url)
    assert request.call_args.kwargs["headers"]["authorization"] == "Bearer AT"
    assert request.call_args.kwargs["timeout"] == 7.0
    assert request.call_args.kwargs.get("cap") is None


def test_a_listing_does_not_substitute_a_static_key_for_a_command_token(
    cache_home: pathlib.Path,
) -> None:
    entry = provider_config.OpenAIProviderEntry(backend="openai", token_command=("test-token",))
    response = httpx2.Response(
        200, json={"data": [{"id": "x"}]}, request=httpx2.Request("GET", entry.base_url)
    )
    with mock.patch.object(transport, "http_request", return_value=response) as request:
        models_cache.list_models("catalog", entry, "test-static-key")
    request.assert_not_called()


def test_fresh_cache_skips_network(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = cache_home / "models" / "anthropic.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = provider_config.AnthropicProviderEntry(backend="anthropic")
    path.write_text(
        json.dumps({"models": ["claude-cached"], "binding": listing_store.binding(entry)})
    )

    def _boom(*a: object, **k: object) -> httpx2.Response:
        raise AssertionError("network must not be hit when cache is fresh")

    monkeypatch.setattr(transport, "http_request", _boom)
    assert models_cache.list_models("anthropic", entry, "sk-test") == ["claude-cached"]


@pytest.mark.parametrize("bound", [False, True])
def test_refresh_prices_when_the_listing_does_not_match_the_entry(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch, bound: bool
) -> None:
    old = provider_config.OpenAIProviderEntry(backend="openai", base_url="http://localhost:1")
    new = provider_config.OpenAIProviderEntry(backend="openai", base_url="http://localhost:2")
    path = cache_home / "models" / "local.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({"models": ["m"], "binding": listing_store.binding(old) if bound else None})
    )

    def listing(method: str, url: str, **_kwargs: object) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "data": [{"id": "m", "pricing": {"prompt": "0.000001", "completion": "0.000002"}}]
            },
            request=httpx2.Request(method, url),
        )

    monkeypatch.setattr(transport, "http_request", listing)
    models_cache.list_models("local", new, None)
    route = kinds.ModelRoute("local", "m")
    assert pricing.lookup_price(route, {"local": new}) == pricing.Quote(pricing.Price(1, 2), route)


def test_stale_cache_used_on_network_error(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = cache_home / "models" / "openrouter.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"models": ["stale-1"]}), encoding="utf-8")
    # Make the cache look old so a refresh is attempted.
    old = time.time() - 10_000
    import os

    os.utime(path, (old, old))

    def _fail(*a: object, **k: object) -> httpx2.Response:
        raise httpx2.ConnectError("no route")

    monkeypatch.setattr(transport, "http_request", _fail)
    entry = provider_config.OpenAIProviderEntry(
        backend="openai", base_url="https://openrouter.ai/api/v1"
    )
    assert models_cache.list_models("openrouter", entry, None) == ["stale-1"]


def test_no_cache_network_error_returns_empty(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail(*a: object, **k: object) -> httpx2.Response:
        raise httpx2.ConnectTimeout("slow")

    monkeypatch.setattr(transport, "http_request", _fail)
    entry = provider_config.OpenAIProviderEntry(backend="openai")
    assert models_cache.list_models("openai", entry, "sk") == []


def test_never_raises_on_bad_payload(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _garbage(*a: object, **k: object) -> httpx2.Response:
        return httpx2.Response(
            200, text="not json", request=httpx2.Request("GET", "http://x/models")
        )

    monkeypatch.setattr(transport, "http_request", _garbage)
    entry = provider_config.OpenAIProviderEntry(backend="openai")
    assert models_cache.list_models("openai", entry, "sk") == []


_DEEP = "[" * 100_000 + "]" * 100_000


@pytest.mark.parametrize("backend", ["chatgpt", "openai"])
def test_a_listing_python_cannot_hold_is_a_failed_listing(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, backend: str
) -> None:
    """A listing body nested 100,000 deep escaped `list_models` as RecursionError."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    entry: provider_config.ProviderEntry = provider_config.OpenAIProviderEntry(backend="openai")
    if backend == "chatgpt":
        entry = provider_config.ChatGPTProviderEntry(backend="chatgpt")
        now = time.time()
        fingerprint = oauth.binding_fingerprint(entry)
        grant = secret_store.StoredGrant(fingerprint, "AT", "RT", now, now + 3600, "", 0, None, "a")
        secret_store.save_oauth_grant(backend, grant)

    def _deep(method: str, url: str, **_kw: object) -> httpx2.Response:
        return httpx2.Response(200, text=_DEEP, request=httpx2.Request(method, url))

    monkeypatch.setattr(transport, "http_request", _deep)
    reasons: list[str] = []
    assert models_cache.list_models(backend, entry, "sk", on_error=reasons.append) == []
    assert reasons == [
        f"{backend} model listing: the value is nested 100000 levels deep; the limit is 100"
    ]


def test_a_listing_error_body_python_cannot_hold_reads_as_its_status(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 4xx listing body nested 100,000 deep escaped `list_models` as RecursionError."""

    def _deep(method: str, url: str, **_kw: object) -> httpx2.Response:
        return httpx2.Response(400, text=_DEEP, request=httpx2.Request(method, url))

    monkeypatch.setattr(transport, "http_request", _deep)
    reasons: list[str] = []
    entry = provider_config.OpenAIProviderEntry(backend="openai")
    assert models_cache.list_models("openai", entry, "sk", on_error=reasons.append) == []
    assert reasons[0].startswith("openai model listing: HTTP 400: [[[")


def test_unsafe_provider_name_has_no_cache_path() -> None:
    # A provider name with path separators / traversal must not form a cache
    # path (no writing the cache outside cache_dir/models).
    cache_path = listing_store.cache_path
    assert cache_path("../../etc/cron") is None
    assert cache_path("a/b") is None
    assert cache_path("..") is None
    assert cache_path("openrouter") is not None


def test_unsafe_provider_name_still_fetches(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An unsafe name skips the cache but still fetches live (never raises).
    monkeypatch.setattr(transport, "http_request", _ok_response(["m1"]))
    entry = provider_config.OpenAIProviderEntry(
        backend="openai", base_url="https://api.openai.com/v1"
    )
    assert models_cache.list_models("../evil", entry, "sk") == ["m1"]
    assert not (cache_home / "models").exists()  # nothing written outside


# --- context-window reads (file format owned here, policy in registry) -----


def _ok_full(models: list[dict[str, object]]) -> object:
    def _get(
        method: str, url: str, headers: dict[str, str], timeout: float, **_kw: object
    ) -> httpx2.Response:
        return httpx2.Response(200, json={"data": models}, request=httpx2.Request("GET", url))

    return _get


@pytest.mark.parametrize("field", ["prompt", "web_search"])
def test_an_overflowing_rate_does_not_drop_the_listing(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    """An integer too large for float raised OverflowError instead of skipping one rate."""
    rates = {"prompt": "0.000001", "completion": "0.000002", "web_search": "0.01"}
    rows: list[dict[str, object]] = [
        {"id": "partial", "pricing": {**rates, field: 10**400}},
        {"id": "complete", "pricing": rates},
    ]
    monkeypatch.setattr(transport, "http_request", _ok_full(rows))
    entry = provider_config.OpenAIProviderEntry(backend="openai")
    assert models_cache.list_models("p", entry, None) == ["partial", "complete"]
    cached = listing_store.read(cache_home / "models/p.json")
    assert cached["pricing"] == (
        {"complete": [1, 2]} if field == "prompt" else {"partial": [1, 2], "complete": [1, 2]}
    )
    assert cached["search_pricing"] == (
        {"complete": 0.01} if field == "web_search" else {"partial": 0.01, "complete": 0.01}
    )


def _listed(
    monkeypatch: pytest.MonkeyPatch, rates: dict[str, object], tier: str | None = None
) -> tuple[dict[str, object], pricing.Quote | None]:
    """Fetch a listing of the model `m`; return the written facts and the model's quote."""
    row: dict[str, object] = {"id": "m", "pricing": rates}
    if tier is not None:
        row["service_tier"] = tier
    monkeypatch.setattr(transport, "http_request", _ok_full([row]))
    entry = provider_config.OpenAIProviderEntry(backend="openai", base_url="https://x/v1")
    assert models_cache.fetch_models_live("p", entry, None) == ["m"]
    quote = pricing.lookup_price(kinds.ModelRoute("p", "m"), {"p": entry}, served_tier=tier)
    return listing_store.read(listing_store.cache_path("p")), quote


def _step_rows(quote: pricing.Quote | None) -> list[list[float | None]]:
    """Return each step as its prompt length and four rates, None for an absent cache rate."""
    assert quote is not None
    return [
        [step.min_prompt_tokens, rates.input, rates.output, rates.cache_read, rates.cache_write]
        for step in quote.rates.steps
        for rates in (step.rates,)
    ]


@pytest.mark.parametrize(
    ("rates", "base", "step"),
    [
        (price_env.HAIKU_PRICING, [0.1, 0.5, 0.01, 0.125], [100_000, 0.5, 2.5, 0.05, 0.625]),
        (price_env.ASTRA_PRICING, [8, 40, 0.4, 10], [272_000, 16, 60, 0.8, 20]),
        (price_env.GROK_PRICING, [2, 6, 0.5, None], [200_000, 4, 12, 1, None]),
    ],
)
@pytest.mark.parametrize("tier", [None, "flex"])
def test_a_listing_keeps_the_price_step_of_a_long_prompt(
    cache_home: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    rates: dict[str, object],
    base: list[float | None],
    step: list[float | None],
    tier: str | None,
) -> None:
    """The parser dropped `overrides`, so the file held only the rates of a short prompt."""
    written, quote = _listed(monkeypatch, rates, tier)
    tiers = listing_store.fields(written.get("tier_pricing"))
    table = written["pricing"] if tier is None else tiers[tier]
    row = listing_store.fields(table)["m"]
    assert isinstance(row, list)
    cells: list[object] = row
    assert cells[:-1] == pytest.approx(base)
    assert cells[-1] == [pytest.approx(step)]
    assert _step_rows(quote) == [pytest.approx(step)]


_BASE = {"prompt": "0.000001", "completion": "0.000002"}
_CACHE = {"input_cache_read": "0.000003", "input_cache_write": "0.000004"}
_STEP: dict[str, object] = {
    "min_prompt_tokens": 100_000,
    "prompt": "0.000005",
    "completion": "0.000006",
}


@pytest.mark.parametrize(
    ("base", "overrides", "steps"),
    [
        pytest.param(
            _BASE,
            [{**_STEP, "min_prompt_tokens": 256_000, "prompt": "0.000007"}, _STEP],
            [[100_000, 5, 6, None, None], [256_000, 7, 6, None, None]],
            id="listed-in-descending-order",
        ),
        pytest.param(
            _BASE,
            [_STEP, {**_STEP, "prompt": "0.000007"}],
            [[100_000, 7, 6, None, None]],
            id="the-last-of-two-with-one-length",
        ),
        pytest.param(
            {**_BASE, **_CACHE},
            [{**_STEP, "input_cache_read": "0.000008"}],
            [[100_000, 5, 6, 8, 4]],
            id="the-base-gives-an-absent-rate",
        ),
        pytest.param(
            {**_BASE, "input_cache_read": "0.000003"},
            [_STEP],
            [[100_000, 5, 6, 3, None]],
            id="the-base-gives-its-only-cache-rate",
        ),
        pytest.param(
            _BASE, [{**_STEP, **_CACHE}], [[100_000, 5, 6, 3, 4]], id="cache-rates-in-the-step-only"
        ),
        pytest.param(
            _BASE,
            [{**_STEP, "min_prompt_tokens": 256_000, "utc_start": "01:00"}, _STEP, None],
            [[100_000, 5, 6, None, None]],
            id="beside-unknown-entries",
        ),
    ],
)
def test_price_steps_are_complete_and_ascending(
    cache_home: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    base: dict[str, object],
    overrides: list[object],
    steps: list[list[float | None]],
) -> None:
    """Each step holds its own rates over the base's, in the order of the prompt lengths."""
    _, quote = _listed(monkeypatch, {**base, "overrides": overrides})
    assert _step_rows(quote) == [pytest.approx(step) for step in steps]


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param(overrides, id=name)
        for name, overrides in {
            "by-the-time-of-day": [
                {"utc_start": "01:00", "utc_end": "09:00", "prompt": "0.000005"},
                {"utc_start": "09:00", "utc_end": "01:00", "prompt": "0.000006"},
            ],
            "by-both": [{**_STEP, "utc_start": "01:00", "utc_end": "09:00"}],
            **{
                f"length-{length!r}": [{**_STEP, "min_prompt_tokens": length}]
                for length in (0, True, "100000", None)
            },
            **{f"rate-{rate}": [{**_STEP, "prompt": rate}] for rate in ("free", "-1", "1e400")},
            "a-bad-cache-rate": [{**_STEP, "input_cache_read": None}],
            "not-an-object": ["100000", None, [100_000, 5, 6]],
            "not-a-list": _STEP,
        }.items()
    ],
)
def test_an_unknown_price_override_leaves_the_base_price(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch, overrides: object
) -> None:
    """An entry with a condition or a rate that agent6 cannot read changes no price."""
    written, quote = _listed(monkeypatch, {**_BASE, "overrides": overrides})
    assert written["pricing"] == {"m": [1, 2]}
    assert quote == pricing.Quote(pricing.Price(1, 2), kinds.ModelRoute("p", "m"))


def test_caches_context_length_and_reads_it_back(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        transport,
        "http_request",
        _ok_full(
            [
                {"id": "vendor/big", "context_length": 200000},
                {"id": "vendor/small", "context_length": 8192},
                {"id": "vendor/nocontext"},  # missing -> absent (unknown beats wrong)
            ]
        ),
    )
    entry = provider_config.OpenAIProviderEntry(backend="openai", base_url="https://x/v1")
    models_cache.list_models("vendorx", entry, "k")
    cached = json.loads((cache_home / "models" / "vendorx.json").read_text())
    assert cached["context"] == {"vendor/big": 200000, "vendor/small": 8192}
    # The narrow reader and the registry both see the write (no network).
    assert models_cache.cached_context_window("vendorx", entry, ("vendor/big",)) == 200000
    assert models_registry.context_window("vendorx", entry, "vendor/big") == 200000
    assert models_registry.context_window("vendorx", entry, "vendor/nocontext") is None


def test_local_listings_keep_the_first_usable_window_and_the_other_facts(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A vLLM or llama.cpp window went unread unless the row also had `context_length`."""
    rows: list[dict[str, object]] = [
        {"id": "vllm", "max_model_len": 32_768},
        {"id": "llama", "meta": {"n_ctx": 8192}},
        {"id": "both", "context_length": False, "meta": {"n_ctx": 4096}, "max_model_len": 1024},
        {"id": "first", "context_length": 2048, "meta": {"n_ctx": 4096}, "max_model_len": 8192},
        {"id": "legacy", "meta": "bad", "max_model_len": 1024},
        {"id": "next", "meta": {"n_ctx": 0}, "max_model_len": 512},
        {"id": "unknown", "max_context_length": 2048, "context_window": 4096},
        {
            "id": "priced",
            "meta": {"n_ctx": True},
            "max_model_len": "8192",
            "pricing": _BASE,
            "architecture": {"input_modalities": ["image"]},
            "max_tokens": 256,
        },
        *[
            {"id": f"bad-{count}", "meta": {"n_ctx": count}, "max_model_len": count}
            for count in (True, "1024", 1.5, 0, -1)
        ],
    ]
    monkeypatch.setattr(transport, "http_request", _ok_full(rows))
    entry = provider_config.OpenAIProviderEntry(backend="openai")
    assert models_cache.list_models("local", entry, None) == [row["id"] for row in rows]
    cached = listing_store.read(cache_home / "models/local.json")
    assert cached["context"] == {
        "vllm": 32_768,
        "llama": 8192,
        "both": 4096,
        "first": 2048,
        "legacy": 1024,
        "next": 512,
    }
    assert cached["pricing"] == {"priced": [1, 2]}
    assert cached["modalities"] == {"priced": ["image"]}
    assert cached["output"] == {"priced": 256}
    assert models_registry.known_window("local", entry, "llama") == models_registry.ContextWindow(
        8192, "listing"
    )


def test_an_anthropic_listing_names_the_window_max_input_tokens(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Models API has no `context_length`, so the bundled table sized each of its models."""
    rows: list[dict[str, object]] = [
        {"id": "claude-a", "max_input_tokens": 1_000_000},
        {"id": "claude-b", "max_input_tokens": 1_000_000, "context_length": 200_000},
        {"id": "claude-c", "context_length": 500_000},
        {"id": "claude-d", "max_input_tokens": None},
        {"id": "claude-e", "max_input_tokens": 0},
        {"id": "claude-f", "max_input_tokens": True},
        {"id": "claude-g", "max_input_tokens": "1000000"},
        {"id": "claude-h", "max_input_tokens": 300_000, "meta": {"n_ctx": 8192}},
    ]
    monkeypatch.setattr(transport, "http_request", _ok_full(rows))
    entries: dict[str, provider_config.ProviderEntry] = {
        "anthropic": provider_config.AnthropicProviderEntry(backend="anthropic"),
        "openai": provider_config.OpenAIProviderEntry(backend="openai"),
    }
    written: dict[str, object] = {}
    for name, entry in entries.items():
        assert models_cache.fetch_models_live(name, entry, "k") == [row["id"] for row in rows]
        written[name] = json.loads((cache_home / "models" / f"{name}.json").read_text())["context"]
    listed = {"claude-b": 200_000, "claude-c": 500_000}
    assert written == {
        "anthropic": {"claude-a": 1_000_000, "claude-h": 300_000, **listed},
        "openai": {"claude-h": 8192, **listed},
    }


def test_the_listing_keeps_each_models_maximum_output(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Models API gives the number, `null` or 0 where it knows none, and the listing lost it."""
    rows: list[dict[str, object]] = [
        {"id": "claude-a", "max_tokens": 128_000},
        {"id": "claude-b", "max_tokens": None},
        {"id": "claude-c", "max_tokens": 0},
        {"id": "claude-d", "max_tokens": True},
        {"id": "claude-e", "max_tokens": "64000"},
        {"id": "claude-f"},
    ]
    monkeypatch.setattr(transport, "http_request", _ok_full(rows))
    entry = provider_config.AnthropicProviderEntry(backend="anthropic")
    models_cache.list_models("anthropic", entry, "k")
    path = cache_home / "models" / "anthropic.json"
    written = json.loads(path.read_text())
    assert written["output"] == {"claude-a": 128_000}
    assert models_cache.cached_output_limit("anthropic", entry, ("claude-a",)) == 128_000
    limit = functools.partial(models_registry.output_limit, "anthropic", entry)
    assert limit("claude-a") == limit("claude-a-20260901") == 128_000
    assert [limit(str(row["id"])) for row in rows[1:]] == [None] * 5
    os.utime(path, (0, 0))  # a listing of any age
    assert limit("claude-a") == 128_000
    moved = entry.model_copy(update={"base_url": "https://moved.example/v1"})
    assert models_registry.output_limit("anthropic", moved, "claude-a") is None
    assert models_registry.output_limit("anthropic", None, "claude-a") is None
    del written["output"]  # a file from before the key
    path.write_text(json.dumps(written))
    assert limit("claude-a") is None


def test_fetch_models_live_bypasses_ttl_and_signals_failure(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The validation seam: a FRESH cache is ignored (the point is live
    # evidence), success rewrites the cache, and failure returns None -- never
    # a stale fallback -- so the caller can tell evidence from leftovers.
    path = cache_home / "models" / "o.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"models": ["stale-1"]}), encoding="utf-8")
    entry = provider_config.OpenAIProviderEntry(backend="openai", base_url="https://x/v1")
    monkeypatch.setattr(transport, "http_request", _ok_response(["fresh-1"]))
    assert models_cache.fetch_models_live("o", entry, None) == ["fresh-1"]
    assert json.loads(path.read_text())["models"] == ["fresh-1"]

    def _fail(*a: object, **k: object) -> httpx2.Response:
        raise httpx2.ConnectError("down")

    monkeypatch.setattr(transport, "http_request", _fail)
    assert models_cache.fetch_models_live("o", entry, None) is None


def test_boolean_context_and_pricing_values_are_rejected(tmp_path: pathlib.Path) -> None:
    """Boolean context and pricing values are rejected.

    Bool subclasses int: a provider entry with `context_length: true` caches a 1-token window
    (collapsing the compaction thresholds every turn), and `pricing: true` coerces to $1/MTok. Both
    read as absent.
    """
    payload = {
        "data": [
            {
                "id": "vendor/x",
                "context_length": True,
                "pricing": {"prompt": True, "completion": "1"},
            },
            {
                "id": "vendor/y",
                "context_length": 200_000,
                "pricing": {"prompt": "3", "completion": "15"},
            },
        ]
    }
    listing = models_cache._parse_listing(payload)
    assert listing.context == {"vendor/y": 200_000}
    assert listing.pricing == {"vendor/y": pricing.Price(3_000_000, 15_000_000)}


def test_pricing_catalog_refresh_prices_a_bare_claude_id(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fallback price list, fetched without a key, supplies the direct model's rate."""
    from agent6.models import pricing as models_pricing

    def _get(
        method: str, url: str, headers: dict[str, str], timeout: float, **_kw: object
    ) -> httpx2.Response:
        assert "openrouter.ai" in url
        assert "Authorization" not in headers, "catalog fetch must be keyless"
        return httpx2.Response(
            200,
            json={
                "data": [
                    {
                        "id": "anthropic/claude-opus-5",
                        "pricing": {"prompt": "0.000005", "completion": "0.000025"},
                    }
                ]
            },
            request=httpx2.Request("GET", url),
        )

    monkeypatch.setattr(transport, "http_request", _get)
    direct = provider_config.AnthropicProviderEntry(backend="anthropic")
    providers = {"direct": direct}
    route = kinds.ModelRoute("direct", "claude-opus-5")
    assert models_pricing.lookup_price(route, providers) is None
    models_cache.list_models(*models_pricing.price_list_source(direct.price_list_fallback), None)
    quote = models_pricing.lookup_price(route, providers)
    assert quote is not None and quote.rates.input > 0 and quote.rates.output > 0


def test_chatgpt_listing_fetches_with_the_sign_in(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """The chatgpt listing fetches with the sign-in.

    It comes from the backend's own /models with the stored bearer, the account header and a ceiling
    client_version; hidden entries stay out of completion; context windows land in the cache.
    """
    from agent6.config import provider_config, secret_store

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    entry = provider_config.ChatGPTProviderEntry(backend="chatgpt")
    secret_store.save_oauth_grant(
        "chatgpt",
        secret_store.StoredGrant(
            oauth.binding_fingerprint(entry),
            "AT",
            "RT",
            time.time(),
            time.time() + 3600,
            "",
            0,
            None,
            "acct-1",
        ),
    )
    seen: dict[str, object] = {}

    def _get(
        method: str, url: str, headers: dict[str, str], timeout: float, **_kw: object
    ) -> httpx2.Response:
        seen["url"] = url
        seen["headers"] = headers
        body = {
            "models": [
                None,
                {"slug": ["malformed"]},
                {"slug": "gpt-5.6-sol", "context_window": 272000, "visibility": "list"},
                {"slug": "codex-auto-review", "context_window": 272000, "visibility": "hide"},
                {"slug": "unknown-window", "context_window": True},
            ]
        }
        return httpx2.Response(200, json=body, request=httpx2.Request("GET", url))

    monkeypatch.setattr(transport, "http_request", _get)
    entry = provider_config.ChatGPTProviderEntry(backend="chatgpt")
    ids = models_cache.list_models("chatgpt", entry, None, ttl_s=0)
    assert ids == ["gpt-5.6-sol", "unknown-window"]
    assert str(seen["url"]).endswith("/models?client_version=1.0.0")
    headers = seen["headers"]
    assert isinstance(headers, dict)
    assert headers["authorization"] == "Bearer AT"
    assert headers["chatgpt-account-id"] == "acct-1"
    assert models_cache.cached_context_window("chatgpt", entry, ("gpt-5.6-sol",)) == 272000
    assert listing_store.read(cache_home / "models/chatgpt.json")["context"] == {
        "gpt-5.6-sol": 272000
    }


def test_chatgpt_listing_without_sign_in_fails_soft(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    from agent6.config import provider_config

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "empty"))

    def _never(method: str, url: str, headers: dict[str, str], timeout: float) -> httpx2.Response:
        pytest.fail("no sign-in: nothing to fetch with")

    monkeypatch.setattr(transport, "http_request", _never)
    entry = provider_config.ChatGPTProviderEntry(backend="chatgpt")
    assert models_cache.list_models("chatgpt", entry, None, ttl_s=0) == []


def test_input_modalities_are_explicit_bound_and_fresh(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the exact endpoint, entry and model can consume a fresh listing's modalities."""
    entry = provider_config.OpenAIProviderEntry(
        backend="openai", base_url="https://models.example/v1"
    )
    payload = {
        "data": [
            {"id": "vision", "architecture": {"input_modalities": ["text", "image", "file"]}},
            {"id": "text", "architecture": {"input_modalities": ["text"]}},
            {"id": "unknown-vision"},
            {"id": "bad", "architecture": {"input_modalities": "image"}},
        ]
    }

    def fake_get(*args: object, **kwargs: object) -> httpx2.Response:
        return httpx2.Response(
            200, json=payload, request=httpx2.Request("GET", "https://models.example/v1/models")
        )

    monkeypatch.setattr(transport, "http_request", fake_get)
    assert models_cache.fetch_models_live("p", entry, None)
    fact = models_cache.cached_input_capabilities("p", entry, "vision")
    assert (fact.image, fact.document) == ("supported", "supported")
    assert fact.route.spec == "p/vision"
    fact = models_cache.cached_input_capabilities("p", entry, "text")
    assert (fact.image, fact.document) == ("unsupported", "unsupported")
    for name in ("unknown-vision", "bad", "VISION", "provider/vision"):
        assert models_cache.cached_input_capabilities("p", entry, name).image == "unknown"
    assert models_cache.cached_input_capabilities("other", entry, "vision").image == "unknown"
    for changed in (
        entry.model_copy(update={"base_url": "https://elsewhere/v1"}),
        entry.model_copy(update={"extra_body": {"route": "other"}}),
    ):
        assert models_cache.cached_input_capabilities("p", changed, "vision").image == "unknown"
    monkeypatch.setattr(time, "time", lambda: (cache_home / "models/p.json").stat().st_mtime + 601)
    assert models_cache.cached_input_capabilities("p", entry, "vision").image == "unknown"


def test_legacy_listing_has_unknown_modalities(cache_home: pathlib.Path) -> None:
    """A stale or unbound capability cache cannot turn an unknown route into unsupported."""
    path = cache_home / "models/p.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"models": ["m"], "modalities": {"m": ["text"]}}))
    entry = provider_config.OpenAIProviderEntry(
        backend="openai", base_url="https://models.example/v1"
    )
    fact = models_cache.cached_input_capabilities("p", entry, "m")
    assert (fact.image, fact.document) == ("unknown", "unknown")


def test_review_reviewers_resolve_their_own_modality_facts(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reviewers receive their exact route's capability, not the worker's state."""
    from agent6.app import role_providers
    from agent6.config import model as config_model

    cfg = config_model.Config.model_validate(
        {
            "providers": {"p": {"backend": "openai", "base_url": "https://models.example/v1"}},
            "models": {"default": {"model": "p/text"}},
            "review": {"reviewers": [{"focus": "ui", "model": "p/vision"}]},
        }
    )
    payload = {
        "data": [
            {"id": "vision", "architecture": {"input_modalities": ["image", "file"]}},
            {"id": "text", "architecture": {"input_modalities": ["text"]}},
        ]
    }

    def fake_get(*args: object, **kwargs: object) -> httpx2.Response:
        return httpx2.Response(
            200, json=payload, request=httpx2.Request("GET", "https://models.example/v1/models")
        )

    monkeypatch.setattr(transport, "http_request", fake_get)
    models_cache.fetch_models_live("p", cfg.providers["p"], None)
    worker = role_providers.input_capabilities(cfg, cfg.models.resolve("worker"))
    reviewers = role_providers.resolve_reviewers(cfg)
    child_cfg = cfg.with_model_settings("worker", reviewers[0].settings)
    capability = role_providers.input_capabilities(child_cfg, child_cfg.models.resolve("worker"))
    assert worker.image == "unsupported"
    assert capability.image == "supported"
    assert capability.route.spec == "p/vision"


def test_model_listing_transport_failure_does_not_print_wire_text() -> None:
    """A protocol exception may include a malformed status line carrying the bearer."""
    key = "stand-in-listing-bearer"
    entry = provider_config.OpenAIProviderEntry(backend="openai", base_url="http://localhost:1/v1")
    notices: list[str] = []
    with mock.patch.object(
        transport,
        "http_request",
        side_effect=httpx2.RemoteProtocolError(f"illegal status line: {key}"),
    ):
        assert models_cache.fetch_models_live("work", entry, key, on_error=notices.append) is None
    assert len(notices) == 1 and key not in notices[0] and "RemoteProtocolError" in notices[0]


def test_a_listing_refused_with_an_html_page_names_the_status_not_the_markup() -> None:
    """A proxy's error page printed its markup into `agent6 model`."""
    entry = provider_config.OpenAIProviderEntry(backend="openai", base_url="http://localhost:1/v1")
    request = httpx2.Request("GET", "http://localhost:1/v1/models")
    page = httpx2.Response(
        502,
        headers={"content-type": "text/html"},
        content=b"<html><body><h1>502 Bad Gateway</h1><hr><center>nginx</center></body></html>",
        request=request,
    )
    notices: list[str] = []
    with mock.patch.object(
        transport,
        "http_request",
        side_effect=httpx2.HTTPStatusError("bad gateway", request=request, response=page),
    ):
        assert models_cache.fetch_models_live("work", entry, None, on_error=notices.append) is None
    assert notices == ["work model listing: HTTP 502: Bad Gateway (HTML page not shown)"]
