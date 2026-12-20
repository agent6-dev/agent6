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
from collections.abc import Callable
from typing import Any, Literal
from urllib import parse

import httpx2

from agent6 import json_input, kinds, media
from agent6.config import provider_config
from agent6.models import listing_store
from agent6.models import pricing as models_pricing
from agent6.providers import oauth, provider_types, request_headers, transport, wire

__all__ = ["cached_context_window", "list_models"]

_ANTHROPIC_VERSION = "2023-06-01"
_CACHE_TTL_S = 600
_FETCH_TIMEOUT_S = 1.5  # tab completion waits on this


@dataclasses.dataclass(frozen=True, slots=True)
class Listing:
    """One model listing with its optional price, context and input modality facts."""

    models: list[str]
    pricing: dict[str, models_pricing.Price]
    context: dict[str, int]
    modalities: dict[str, list[str]]
    tier_pricing: dict[str, dict[str, models_pricing.Price]] = dataclasses.field(
        default_factory=dict
    )
    # USD per hosted web search, by model id.
    search_pricing: dict[str, float] = dataclasses.field(default_factory=dict)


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
        if listing.modalities:
            body["modalities"] = listing.modalities
        path.write_text(json.dumps(body), encoding="utf-8")
    except OSError:
        pass  # The cache is throwaway; a write failure must not break completion.


def _parse_modalities(payload: object) -> dict[str, list[str]]:
    data = payload.get("data") if isinstance(payload, dict) else None
    out: dict[str, list[str]] = {}
    if not isinstance(data, list):
        return out
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            continue
        architecture = item.get("architecture")
        modalities = (
            architecture.get("input_modalities") if isinstance(architecture, dict) else None
        )
        if isinstance(modalities, list) and all(isinstance(m, str) for m in modalities):
            out[item["id"]] = modalities
    return out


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
    modalities = body.get("modalities")
    values = modalities.get(model) if isinstance(modalities, dict) else None
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        return unknown
    return media.InputCapabilities(
        unknown.route,
        image="supported" if "image" in values else "unsupported",
        document="supported" if "file" in values or "document" in values else "unsupported",
    )


def _parse_models(payload: object) -> list[str]:
    """Return the model ids of an OpenAI- or Anthropic-style `{"data": [...]}` body."""
    data = payload.get("data") if isinstance(payload, dict) else None
    out: list[str] = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                mid = item.get("id")
                if isinstance(mid, str) and mid:
                    out.append(mid)
    return list(dict.fromkeys(out))


def _per_mtok(pricing: dict[str, Any], key: str) -> float | None:
    """Return one OpenRouter per-token rate as USD per 1M tokens.

    Args:
        pricing: The listing's pricing block.
        key: The rate's key.

    Returns:
        The rate, or None when absent, boolean (float(True) is $1) or unparseable.
    """
    raw = pricing.get(key)
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw) * 1_000_000
    except (OverflowError, TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _parse_pricing(payload: object, *, tier: str | None = None) -> dict[str, models_pricing.Price]:
    """Return per-model prices from an OpenRouter-style `{"data": [...]}` body.

    A model without a usable prompt and completion pair is absent (unknown beats wrong); the
    cache rates ride along only when both parse.

    Args:
        payload: The decoded JSON of a `/models` response.
        tier: The wire tier on the price row; None reads unqualified rates.

    Returns:
        The prices in USD per 1M tokens, keyed by model id.
    """
    data = payload.get("data") if isinstance(payload, dict) else None
    out: dict[str, models_pricing.Price] = {}
    if not isinstance(data, list):
        return out
    for item in data:
        if not isinstance(item, dict) or item.get("service_tier") != tier:
            continue
        mid = item.get("id")
        pricing = item.get("pricing")
        if not (isinstance(mid, str) and mid and isinstance(pricing, dict)):
            continue
        in_mtok, out_mtok = _per_mtok(pricing, "prompt"), _per_mtok(pricing, "completion")
        if in_mtok is None or out_mtok is None:
            continue
        read, write = (
            _per_mtok(pricing, "input_cache_read"),
            _per_mtok(pricing, "input_cache_write"),
        )
        if read is None or write is None:
            out[mid] = models_pricing.Price(in_mtok, out_mtok)
        else:
            out[mid] = models_pricing.Price(in_mtok, out_mtok, read, write)
    return out


def _parse_search_pricing(payload: object) -> dict[str, float]:
    """Return per-model web search rates from an OpenRouter-style `{"data": [...]}` body.

    A model without a positive `pricing.web_search` is absent: a listed zero reads as no
    rate, since unknown beats wrong.

    Args:
        payload: The decoded JSON of a `/models` response.

    Returns:
        The rates in USD per search, keyed by model id.
    """
    data = payload.get("data") if isinstance(payload, dict) else None
    out: dict[str, float] = {}
    for item in data if isinstance(data, list) else ():
        pricing = item.get("pricing") if isinstance(item, dict) else None
        raw = pricing.get("web_search") if isinstance(pricing, dict) else None
        if raw is None or isinstance(raw, bool) or not isinstance(item.get("id"), str):
            continue
        try:
            rate = float(raw)
        except (OverflowError, TypeError, ValueError):
            continue
        if rate > 0 and math.isfinite(rate):
            out.setdefault(item["id"], rate)
    return out


def _parse_context(payload: object) -> dict[str, int]:
    """Return per-model context windows in tokens from a `{"data": [...]}` body.

    A model without a positive integer `context_length` is absent (unknown beats wrong).

    Args:
        payload: The decoded JSON of a `/models` response.

    Returns:
        The windows, keyed by model id.
    """
    data = payload.get("data") if isinstance(payload, dict) else None
    out: dict[str, int] = {}
    if not isinstance(data, list):
        return out
    for item in data:
        if not isinstance(item, dict):
            continue
        mid = item.get("id")
        ctx = item.get("context_length")
        # bool subclasses int: JSON `true` would cache a 1-token window and collapse compaction.
        if (
            isinstance(mid, str)
            and mid
            and isinstance(ctx, int)
            and not isinstance(ctx, bool)
            and ctx > 0
        ):
            out[mid] = ctx
    return out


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


def _chatgpt_listing(payload: object) -> tuple[list[str], dict[str, int]]:
    """Return the (ids, context windows) of a ChatGPT `{"models": [...]}` body.

    Hidden entries are left out; a typed hidden slug still works, the backend validates.

    Args:
        payload: The decoded JSON of the backend's `/models` response.

    Returns:
        The model slugs in body order, and the context window in tokens of each slug whose
        `context_window` is a positive integer.
    """
    models = payload.get("models") if isinstance(payload, dict) else None
    ids: list[str] = []
    context: dict[str, int] = {}
    if not isinstance(models, list):
        return ids, context
    for item in models:
        if not isinstance(item, dict):
            continue
        slug = item.get("slug")
        if not isinstance(slug, str) or not slug or item.get("visibility") == "hide":
            continue
        ids.append(slug)
        ctx = item.get("context_window")
        if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0:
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
        refresh: False reads a configured issuer's bound bearer without renewing it.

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
        ids, context = _chatgpt_listing(json_input.loads(resp.content))
        return Listing(ids, {}, context, {})  # A subscription prices nothing.
    if entry.oauth is not None:
        api_key = oauth.OAuthCredential(provider_name, entry).token(refresh=refresh)
    elif entry.token_command:
        raise provider_types.ProviderError("model listings do not run token_command")
    url, headers = _models_endpoint(entry, api_key)
    resp = transport.http_request("GET", url, headers=headers, timeout=timeout_s)
    resp.raise_for_status()
    payload = json_input.loads(resp.content)
    return Listing(
        _parse_models(payload),
        _parse_pricing(payload),
        _parse_context(payload),
        _parse_modalities(payload),
        {
            tier: rates
            for tier in ("default", "flex", "priority")
            if (rates := _parse_pricing(payload, tier=tier))
        },
        _parse_search_pricing(payload),
    )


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
        n = len(_parse_models(json_input.loads(resp.content)))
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
                payload = json_input.loads(resp.content)
                error = payload.get("error", payload) if isinstance(payload, dict) else None
                if isinstance(error, dict) and isinstance(error.get("message"), str):
                    detail = error["message"]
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


def cached_context_window(provider_name: str, keys: tuple[str, ...]) -> int | None:
    """Return the cached context window of the first key that has one.

    Args:
        provider_name: The provider's config name.
        keys: The raw and normalized model ids, as `models.registry` passes them.

    Returns:
        The window in tokens, or None on any miss.
    """
    ctx = listing_store.read(listing_store.cache_path(provider_name)).get("context")
    if not isinstance(ctx, dict):
        return None
    for key in keys:
        val = ctx.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    return None
