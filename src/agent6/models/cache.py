# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Cached provider model listings for completion and the interactive prompts.

Each provider's list endpoint is queried on demand and cached under
`$XDG_CACHE_HOME/agent6/models/<provider>.json` for a short TTL. The fetch runs in the
operator's own process, never in a jail. `list_models` never raises: on a miss plus a
network failure it falls back to the stale cache, then to an empty list.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import pathlib
import time
from collections.abc import Callable, Iterator, Mapping
from typing import Literal
from urllib import parse

import httpx2

from agent6 import json_input, kinds, media
from agent6.config import provider_config
from agent6.models import listing_store
from agent6.models import pricing as models_pricing
from agent6.providers import oauth, ollama, provider_types, request_headers, transport, wire

__all__ = ["cached_context_window", "cached_output_limit", "list_models"]

_ANTHROPIC_VERSION = "2023-06-01"
_CACHE_TTL_S = 600
_FETCH_TIMEOUT_S = 1.5  # tab completion waits on this
_TOKEN_RATES = frozenset({"completion", "input_cache_read", "input_cache_write", "prompt"})


@dataclasses.dataclass(frozen=True, slots=True)
class Listing:
    """One model listing with its optional price, context, output and input modality facts."""

    models: list[str]
    pricing: dict[str, models_pricing.Price]
    context: dict[str, int]
    modalities: dict[str, list[str]]
    tier_pricing: dict[str, dict[str, models_pricing.Price]] = dataclasses.field(
        default_factory=dict
    )
    # USD per hosted web search, by model id.
    search_pricing: dict[str, float] = dataclasses.field(default_factory=dict)
    # The most output tokens of one request, by model id.
    output: dict[str, int] = dataclasses.field(default_factory=dict)


def _write_cache(
    path: pathlib.Path | None, listing: Listing, entry: provider_config.ProviderEntry
) -> None:
    """Write listing facts together, bound to the complete configured provider entry."""
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        body: dict[str, object] = {
            "models": listing.models,
            "binding": listing_store.binding(entry),
        }
        if listing.pricing:
            body["pricing"] = {m: p.as_list() for m, p in listing.pricing.items()}
        if listing.tier_pricing:
            body["tier_pricing"] = {
                tier: {model: price.as_list() for model, price in rates.items()}
                for tier, rates in listing.tier_pricing.items()
            }
        if listing.search_pricing:
            body["search_pricing"] = listing.search_pricing
        if listing.context:
            body["context"] = listing.context
        if listing.output:
            body["output"] = listing.output
        if listing.modalities:
            body["modalities"] = listing.modalities
        path.write_text(json.dumps(body), encoding="utf-8")
    except OSError:
        pass  # The cache is throwaway; a write failure must not break completion.


def cached_input_capabilities(
    provider_name: str, entry: provider_config.ProviderEntry, model: str
) -> media.InputCapabilities:
    """Read fresh, bound input facts for this exact model without touching the network.

    Args:
        provider_name: The configured provider entry name.
        entry: The current entry, including the endpoint.
        model: The exact model ID, never normalized.

    Returns:
        Explicit supported or unsupported facts, unknown on any absent or unbound data.
    """
    unknown = media.InputCapabilities(kinds.ModelRoute(provider_name, model))
    path = listing_store.cache_path(provider_name)
    if path is None:
        return unknown
    try:
        age = time.time() - path.stat().st_mtime
    except OSError:
        return unknown
    if not 0 <= age < _CACHE_TTL_S:
        return unknown
    body = listing_store.read(path)
    if body.get("binding") != listing_store.binding(entry):
        return unknown
    modalities = listing_store.fields(body.get("modalities"))
    values = listing_store.strings(modalities.get(model))
    if values is None:
        return unknown
    return media.InputCapabilities(
        unknown.route,
        image="supported" if "image" in values else "unsupported",
        document="supported" if "file" in values or "document" in values else "unsupported",
    )


def _response_fields(response: httpx2.Response) -> dict[str, object]:
    body: object = json_input.loads(response.content)
    return listing_store.fields(body)


def _listing_rows(data: object, id_field: str) -> Iterator[tuple[str, dict[str, object]]]:
    """Yield each string model ID and its listing fields in wire order."""
    if not isinstance(data, list):
        return
    rows: list[object] = data
    for row in rows:
        item = listing_store.fields(row)
        model = item.get(id_field)
        if isinstance(model, str):
            yield model, item


def _live_rate(raw: object) -> float | None:
    """Return a provider rate, accepting numbers and numeric strings but not booleans."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        return None
    try:
        return float(raw)
    except (OverflowError, ValueError):
        return None


def _per_mtok(raw: object) -> float | None:
    """Return a nonnegative per-token rate in USD per 1M tokens."""
    rate = _live_rate(raw)
    return rate * 1_000_000 if rate is not None and rate >= 0 else None


def _flat_price(rates: dict[str, object]) -> models_pricing.Price | None:
    """Return the token price without steps, keeping cache rates only when both parse."""
    in_mtok = _per_mtok(rates.get("prompt"))
    out_mtok = _per_mtok(rates.get("completion"))
    if in_mtok is None or out_mtok is None:
        return None
    read = _per_mtok(rates.get("input_cache_read"))
    write = _per_mtok(rates.get("input_cache_write"))
    if read is None or write is None:
        return models_pricing.Price(in_mtok, out_mtok)
    return models_pricing.Price(in_mtok, out_mtok, read, write)


def _price_step(entry: object, base: dict[str, object]) -> models_pricing.PriceStep | None:
    """Return the price step of one `overrides` entry.

    Args:
        entry: The entry as listed.
        base: The row's own `pricing`, which gives each rate that the entry lacks.

    Returns:
        The step, or None for an entry with an unreadable rate or without a prompt length, and
        for one with a field that can be a condition agent6 does not evaluate (`utc_start`).
    """
    fields = listing_store.fields(entry)
    least = listing_store.token_count(fields.get("min_prompt_tokens"))
    if least is None or not fields.keys() <= {"min_prompt_tokens", *_TOKEN_RATES, *base}:
        return None
    for name in _TOKEN_RATES & fields.keys():
        rate = _per_mtok(fields[name])
        if rate is None or not math.isfinite(rate):
            return None
    rates = _flat_price({**base, **fields})
    return models_pricing.PriceStep(least, rates) if rates is not None else None


def _token_price(rates: dict[str, object]) -> models_pricing.Price | None:
    """Return the token price with its steps by prompt length, the last listed of each length."""
    price = _flat_price(rates)
    overrides = rates.get("overrides")
    if price is None or not isinstance(overrides, list):
        return price
    entries: list[object] = overrides
    steps = {
        step.min_prompt_tokens: step
        for entry in entries
        if (step := _price_step(entry, rates)) is not None
    }
    return dataclasses.replace(price, steps=tuple(steps[least] for least in sorted(steps)))


def _parse_listing(payload: Mapping[str, object], *, models_api: bool = False) -> Listing:
    """Return the model IDs and independently usable facts from a `{"data": [...]}` body.

    Args:
        payload: The decoded JSON of a `/models` response.
        models_api: Whether the rows are the Models API's, which names a window `max_input_tokens`.

    Returns:
        The ids and the facts of each row that has them.
    """
    models: dict[str, None] = {}
    prices: dict[str, models_pricing.Price] = {}
    context: dict[str, int] = {}
    output: dict[str, int] = {}
    modalities: dict[str, list[str]] = {}
    tiers: dict[str, dict[str, models_pricing.Price]] = {"default": {}, "flex": {}, "priority": {}}
    search: dict[str, float] = {}
    for model, item in _listing_rows(payload.get("data"), "id"):
        # Modalities and search fees are keyed by the exact string, even an empty one.
        architecture = listing_store.fields(item.get("architecture"))
        inputs = listing_store.strings(architecture.get("input_modalities"))
        if inputs is not None:
            modalities[model] = inputs

        rates = listing_store.fields(item.get("pricing"))
        fee = _live_rate(rates.get("web_search"))
        if fee is not None and fee > 0 and math.isfinite(fee):
            search.setdefault(model, fee)
        if not model:
            continue
        models[model] = None
        window = listing_store.token_count(item.get("context_length"))
        if window is None and models_api:
            window = listing_store.token_count(item.get("max_input_tokens"))
        if window is None:
            meta = listing_store.fields(item.get("meta"))
            window = listing_store.token_count(meta.get("n_ctx"))
        if window is None:
            window = listing_store.token_count(item.get("max_model_len"))
        if window is not None:
            context[model] = window
        limit = listing_store.token_count(item.get("max_tokens"))
        if limit is not None:
            output[model] = limit
        price = _token_price(rates)
        if price is None:
            continue
        tier = item.get("service_tier")
        if tier is None:
            prices[model] = price
        elif isinstance(tier, str) and tier in tiers:
            tiers[tier][model] = price
    return Listing(
        list(models),
        prices,
        context,
        modalities,
        {name: table for name, table in tiers.items() if table},
        search,
        output,
    )


def _models_endpoint(
    entry: provider_config.AnthropicProviderEntry
    | provider_config.OpenAIProviderEntry
    | provider_config.ResponsesProviderEntry,
    api_key: str | None,
) -> tuple[str, dict[str, str]]:
    """Return the (url, headers) of the entry's `/models` listing, auth included.

    The cache fetch and the `connect` key probe share it, so both authenticate as the
    call path does.

    Args:
        entry: The provider entry.
        api_key: The key, or None to send no auth header.

    Returns:
        The URL `<base_url>/models`, and the headers: the entry's extra headers, the key's
        auth header, and `anthropic-version` for a direct Anthropic entry.
    """
    url = entry.base_url.rstrip("/") + "/models"
    headers = request_headers.HeaderSet.from_config(entry.extra_headers).render(
        request_headers.plain_facts("models")
    )
    # Vertex and Azure have no uniform /models endpoint; the caller swallows that failure.
    if isinstance(entry, provider_config.AnthropicProviderEntry) and entry.deployment == "direct":
        headers["anthropic-version"] = _ANTHROPIC_VERSION
    authed = wire.auth_header(entry.auth_style, api_key or "")
    if authed is not None:
        headers[authed[0]] = authed[1]
    return url, headers


# The backend hides models whose minimal_client_version is above this; the pin names the wire
# feature set agent6 implements and is raised deliberately, never claimed past.
_CHATGPT_CLIENT_VERSION = "1.0.0"


def _chatgpt_models_endpoint(
    provider_name: str, entry: provider_config.ChatGPTProviderEntry
) -> tuple[str, dict[str, str]]:
    """Return the (url, headers) of the subscription backend's listing.

    An expired access token fails the fetch and the caller falls back to the cache; runs
    refresh tokens, listings do not.

    Args:
        provider_name: The provider's config name, under which its sign-in is stored.
        entry: The provider entry.

    Returns:
        The URL `<base_url>/models` with the pinned `client_version`, and the headers: the
        entry's extra headers, the stored access token and account id, and `originator`.

    Raises:
        ProviderError: The sign-in is absent, rebound or contradicts its account claim.
    """
    url = f"{entry.base_url.rstrip('/')}/models?client_version={_CHATGPT_CLIENT_VERSION}"
    return url, chatgpt_headers(provider_name, entry, "models")


def chatgpt_headers(
    provider_name: str, entry: provider_config.ChatGPTProviderEntry, target: str
) -> dict[str, str]:
    """Return a free request's headers for the subscription backend, the stored token as is.

    Args:
        provider_name: The provider's config name, under which its sign-in is stored.
        entry: The provider entry.
        target: The request's name for its facts (`models`, `usage`).

    Returns:
        The entry's extra headers, the stored access token and account id, and `originator`.

    Raises:
        ProviderError: The sign-in is absent, rebound or contradicts its account claim.
    """
    credential = oauth.OAuthCredential(provider_name, entry)
    token = credential.token(refresh=False)
    account = credential.account_id()
    headers = request_headers.HeaderSet.from_config(entry.extra_headers).render(
        request_headers.plain_facts(target)
    )
    headers["authorization"] = f"Bearer {token}"
    if account:
        headers["chatgpt-account-id"] = account
    headers["originator"] = "agent6"
    return headers


def _chatgpt_listing(payload: Mapping[str, object]) -> tuple[list[str], dict[str, int]]:
    """Return the (ids, context windows) of a ChatGPT `{"models": [...]}` body.

    Hidden entries are left out; a typed hidden slug still works, the backend validates.

    Args:
        payload: The decoded JSON of the backend's `/models` response.

    Returns:
        The model slugs in body order, and the context window in tokens of each slug whose
        `context_window` is a positive integer.
    """
    ids: list[str] = []
    context: dict[str, int] = {}
    for slug, item in _listing_rows(payload.get("models"), "slug"):
        if not slug or item.get("visibility") == "hide":
            continue
        ids.append(slug)
        ctx = listing_store.token_count(item.get("context_window"))
        if ctx is not None:
            context[slug] = ctx
    return ids, context


def _fetch(
    provider_name: str,
    entry: provider_config.ProviderEntry,
    api_key: str | None,
    timeout_s: float,
    *,
    refresh: bool = True,
) -> Listing:
    """Fetch the entry's listing.

    Args:
        provider_name: The provider's config name.
        entry: The provider entry.
        api_key: The key, or None for a keyless attempt.
        timeout_s: The request timeout.
        refresh: False skips bearer renewal and the request for loaded models.

    Returns:
        The model ids and their listing facts.

    Raises:
        ProviderError: A credential is unavailable to a listing request.
    """
    if isinstance(entry, provider_config.ClaudeCodeProviderEntry):
        return Listing([], {}, {}, {})  # No endpoint: the binary resolves names itself.
    if isinstance(entry, provider_config.ChatGPTProviderEntry):
        url, headers = _chatgpt_models_endpoint(provider_name, entry)
        resp = transport.http_request("GET", url, headers=headers, timeout=timeout_s)
        resp.raise_for_status()
        ids, context = _chatgpt_listing(_response_fields(resp))
        return Listing(ids, {}, context, {})  # A subscription prices nothing.
    if entry.oauth is not None:
        api_key = oauth.OAuthCredential(provider_name, entry).token(refresh=refresh)
    elif entry.token_command:
        raise provider_types.ProviderError("model listings do not run token_command")
    url, headers = _models_endpoint(entry, api_key)
    resp = transport.http_request("GET", url, headers=headers, timeout=timeout_s)
    resp.raise_for_status()
    listing = _parse_listing(_response_fields(resp), models_api=entry.backend == "anthropic")
    if refresh and listing.models and ollama.is_direct(provider_name, entry):
        listing.context.update(
            ollama.loaded_windows(entry.base_url, headers, timeout_s, listing.models)
        )
    return listing


@dataclasses.dataclass(frozen=True, slots=True)
class KeyProbeResult:
    """The outcome of a `connect` key probe.

    Attributes:
        ok: The key is usable, or the probe cannot tell.
        status: What the probe found.
        detail: One line for the operator.
    """

    ok: bool
    status: Literal["ok", "auth_failed", "unreachable", "unsupported"]
    detail: str


def probe_provider_key(
    entry: provider_config.ProviderEntry, api_key: str, *, timeout_s: float = 10.0
) -> KeyProbeResult:
    """Check whether a key authenticates against the entry's `/models`, by a read-only GET.

    A 401 or 403 is a reliable bad key; a 2xx proves validity only where `/models` is auth
    gated, so OpenRouter's public listing is probed at `/key` instead, and another provider
    with a public `/models` would report a false `ok`.

    Args:
        entry: The provider entry.
        api_key: The key to check.
        timeout_s: The request timeout.

    Returns:
        The probe's outcome; `unsupported` when the deployment or auth style cannot check a key.
    """
    if (
        isinstance(
            entry, (provider_config.ChatGPTProviderEntry, provider_config.ClaudeCodeProviderEntry)
        )
        or entry.oauth is not None
        or entry.deployment != "direct"
        or entry.auth_style == "none"
    ):
        if isinstance(entry, provider_config.ChatGPTProviderEntry):
            detail = "ChatGPT signs in via OAuth, not a key"
        elif isinstance(entry, provider_config.ClaudeCodeProviderEntry):
            detail = "Claude Code signs in with its own login, not a key"
        elif entry.oauth is not None:
            detail = "a configured issuer signs in via `agent6 connect`, not a key"
        elif entry.auth_style == "none":
            detail = "auth_style 'none' sends no key"
        else:
            detail = "no /models listing for this deployment"
        return KeyProbeResult(ok=True, status="unsupported", detail=detail)
    try:
        url, headers = _models_endpoint(entry, api_key)
    except provider_types.ProviderError as exc:
        # A credential auth_header refuses (a control char, non-ASCII) is an unusable key.
        return KeyProbeResult(ok=False, status="auth_failed", detail=str(exc)[:200])
    # OpenRouter's /models is public; probe its auth-gated /key, matched on the parsed host.
    host = (parse.urlsplit(entry.base_url).hostname or "").lower()
    if host == "openrouter.ai" or host.endswith(".openrouter.ai"):
        url = entry.base_url.rstrip("/") + "/key"
    try:
        resp = transport.http_request("GET", url, headers=headers, timeout=timeout_s)
    except (httpx2.HTTPError, OSError, provider_types.ProviderError) as exc:
        return KeyProbeResult(ok=False, status="unreachable", detail=str(exc)[:200])
    if resp.status_code in (401, 403):
        return KeyProbeResult(ok=False, status="auth_failed", detail=f"HTTP {resp.status_code}")
    if resp.status_code >= 400:
        return KeyProbeResult(ok=False, status="unreachable", detail=f"HTTP {resp.status_code}")
    try:
        rows = _listing_rows(_response_fields(resp).get("data"), "id")
        n = len({model for model, _ in rows if model})
        detail = f"provider returned {n} models" if n else "provider accepted the key"
    except ValueError:
        detail = "provider accepted the key"
    return KeyProbeResult(ok=True, status="ok", detail=detail)


def list_models(
    provider_name: str,
    entry: provider_config.ProviderEntry,
    api_key: str | None,
    *,
    ttl_s: int = _CACHE_TTL_S,
    timeout_s: float = _FETCH_TIMEOUT_S,
    on_error: Callable[[str], None] | None = None,
) -> list[str]:
    """Return the model ids the entry offers; never raises.

    Args:
        provider_name: The provider's config name.
        entry: The provider entry.
        api_key: The key, or None for a keyless attempt.
        ttl_s: How old a cache may be before a live fetch.
        timeout_s: The fetch timeout.
        on_error: Receives the reason a live listing failed.

    Returns:
        A fresh, bound listing, else the live listing, else cached model ids or [].
    """
    path = listing_store.cache_path(provider_name)
    data = listing_store.read(path)
    cached = listing_store.model_ids(data)
    age = float("inf")
    if path is not None:
        with contextlib.suppress(OSError):
            age = time.time() - path.stat().st_mtime
    if (
        cached is not None
        and 0 <= age < ttl_s
        and data.get("binding") == listing_store.binding(entry)
    ):
        return cached
    return (
        fetch_models_live(provider_name, entry, api_key, timeout_s=timeout_s, on_error=on_error)
        or cached
        or []
    )


def fetch_models_live(
    provider_name: str,
    entry: provider_config.ProviderEntry,
    api_key: str | None,
    *,
    timeout_s: float = _FETCH_TIMEOUT_S,
    on_error: Callable[[str], None] | None = None,
) -> list[str] | None:
    """Fetch the entry's live listing now, TTL ignored; never raises.

    `models.validate` refuses a model only on a listing this returned.

    Args:
        provider_name: The provider's config name.
        entry: The provider entry.
        api_key: The key, or None for a keyless attempt.
        timeout_s: The fetch timeout.
        on_error: Receives the reason a live listing failed.

    Returns:
        The ids, with the cache rewritten, or None on any failure or an empty listing.
    """
    try:
        listing = _fetch(provider_name, entry, api_key, timeout_s)
    except httpx2.HTTPStatusError as exc:
        if on_error is not None:
            resp = exc.response
            detail = resp.text
            with contextlib.suppress(ValueError):
                payload = _response_fields(resp)
                error = listing_store.fields(payload.get("error", payload))
                message = error.get("message")
                if isinstance(message, str):
                    detail = message
            sent = dict(exc.request.headers)
            excerpt = transport.error_excerpt(
                resp, detail, lambda text: provider_types.scrub_secret_values(text, sent)
            )
            on_error(f"{provider_name} model listing: HTTP {resp.status_code}: {excerpt}")
        return None
    except (httpx2.HTTPError, ValueError, OSError, provider_types.ProviderError) as exc:
        if on_error is not None:
            reason = (
                str(exc)
                if isinstance(exc, provider_types.ProviderError | json.JSONDecodeError)
                else type(exc).__name__
            )
            on_error(f"{provider_name} model listing: {reason}")
        return None
    if not listing.models:
        return None
    _write_cache(listing_store.cache_path(provider_name), listing, entry)
    return listing.models


def cached_models(provider_name: str) -> list[str]:
    """Return the provider's cached model ids without touching the network, or []."""
    return (
        listing_store.model_ids(listing_store.read(listing_store.cache_path(provider_name))) or []
    )


def cached_context_window(
    provider_name: str, entry: provider_config.ProviderEntry | None, keys: tuple[str, ...]
) -> int | None:
    """Return the bound listing's context window of the first key that has one.

    Args:
        provider_name: The provider's config name.
        entry: The provider's current entry; None when the config holds none.
        keys: The raw and normalized model ids, as `models.registry` passes them.

    Returns:
        The window in tokens, or None on any miss and for a listing bound to other settings.
    """
    return _cached_tokens("context", provider_name, entry, keys)


def cached_output_limit(
    provider_name: str, entry: provider_config.ProviderEntry | None, keys: tuple[str, ...]
) -> int | None:
    """Return the bound listing's maximum output of the first key that has one.

    Args:
        provider_name: The provider's config name.
        entry: The provider's current entry; None when the config holds none.
        keys: The raw and normalized model ids, as `models.registry` passes them.

    Returns:
        The limit in tokens, or None on any miss and for a listing bound to other settings.
    """
    return _cached_tokens("output", provider_name, entry, keys)


def _cached_tokens(
    fact: Literal["context", "output"],
    provider_name: str,
    entry: provider_config.ProviderEntry | None,
    keys: tuple[str, ...],
) -> int | None:
    """Return one token fact of the first key that has it in the bound listing, of any age."""
    data = listing_store.read(listing_store.cache_path(provider_name))
    if entry is None or data.get("binding") != listing_store.binding(entry):
        return None
    counts = listing_store.fields(data.get(fact))
    for key in keys:
        count = listing_store.token_count(counts.get(key))
        if count is not None:
            return count
    return None
