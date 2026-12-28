# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Resolve token rates from the one configured listing that prices a route."""

from __future__ import annotations

import dataclasses
import functools
import math
import re
from collections.abc import Mapping
from urllib import parse

from agent6 import kinds
from agent6.config import provider_config
from agent6.models import listing_store

_CLAUDE_DATE_SUFFIX_RE = re.compile(r"-20\d{6}$")
_CLAUDE_TRAILING_VERSION_RE = re.compile(r"-(\d+)-(\d+)$")


def _openrouter_alias(model: str) -> str | None:
    """Return the OpenRouter listing id for a bare `claude-*` model id.

    Drops a `-YYYYMMDD` suffix, then dots a trailing `-N-M` version. An id the rules do
    not cover (`claude-3-5-sonnet`) yields a candidate that misses the price map.

    Args:
        model: The model id.

    Returns:
        The candidate id, or None for a namespaced or non-Claude id.
    """
    if "/" in model or not model.startswith("claude-"):
        return None
    base = _CLAUDE_DATE_SUFFIX_RE.sub("", model)
    base = _CLAUDE_TRAILING_VERSION_RE.sub(r"-\1.\2", base)
    return f"anthropic/{base}"


@dataclasses.dataclass(frozen=True, slots=True)
class Price:
    """A model's listed rates in USD per 1M tokens.

    Attributes:
        input: The fresh input rate.
        output: The output rate.
        cache_read: The cache read rate, or None when the listing carries none (the cost
            arithmetic then applies Anthropic's multipliers to the input rate).
        cache_write: The cache write rate, or None likewise.
        steps: The rates of longer prompts, in ascending order of `min_prompt_tokens`.
    """

    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None
    steps: tuple[PriceStep, ...] = dataclasses.field(default=(), kw_only=True)

    def at(self, prompt_tokens: int) -> Price:
        """Return the rates of the last step that a prompt of this length reaches, else self."""
        rates = self
        for step in self.steps:
            if step.min_prompt_tokens <= prompt_tokens:
                rates = step.rates
        return rates

    def estimate(self, fresh: int, output: int, read: int, write: int) -> float:
        """Return the quoted cost of one call, using cache ratios only for absent cache rates."""
        read_rate = self.cache_read if self.cache_read is not None else self.input * 0.1
        write_rate = self.cache_write if self.cache_write is not None else self.input * 1.25
        return (
            fresh * self.input + output * self.output + read * read_rate + write * write_rate
        ) / 1e6

    def _numbers(self) -> list[float | None]:
        if self.cache_read is None and self.cache_write is None:
            return [self.input, self.output]
        return [self.input, self.output, self.cache_read, self.cache_write]

    def as_list(self) -> list[float | list[list[float | None]] | None]:
        """Return the cache file's row.

        Returns:
            `[input, output]`, plus both cache rates when either is known, an absent one as None,
            plus the list of steps when there are any, each `[min_prompt_tokens, input, output]`
            with its cache rates likewise.
        """
        row: list[float | list[list[float | None]] | None] = list(self._numbers())
        if self.steps:
            row.append([[step.min_prompt_tokens, *step.rates._numbers()] for step in self.steps])
        return row


@dataclasses.dataclass(frozen=True, slots=True)
class PriceStep:
    """The rates of a call whose prompt reaches a length.

    Attributes:
        min_prompt_tokens: The shortest prompt the rates apply to, cache tokens included.
        rates: The complete rates, without steps.
    """

    min_prompt_tokens: int
    rates: Price


@dataclasses.dataclass(frozen=True, slots=True)
class Quote:
    """Token rates and the provider/model listing that published them.

    Attributes:
        rates: The token rates.
        source: The listing route.
        web_search_usd: The listed fee of one hosted web search in USD; None when unlisted.
    """

    rates: Price
    source: kinds.ModelRoute
    web_search_usd: float | None = None


def _reference_id(
    model: str, entry: provider_config.PricedProviderEntry, models: set[str]
) -> str | None:
    """Return the reference listing's id for a model it does not list by the route's id.

    A direct endpoint names its vendor; a gateway takes the one listed id that ends in the
    model. An `anthropic` entry with neither takes the catalog spelling of a Claude id.

    Args:
        model: The route's bare model id.
        entry: The provider entry that receives the call.
        models: Every id the reference lists, including those without rates.

    Returns:
        The candidate id, or None when no id or more than one id matches.
    """
    vendor = entry.direct_vendor
    literal = (
        [f"{vendor}/{model}"] if vendor else [k for k in models if k.partition("/")[2] == model]
    )
    listed = [candidate for candidate in literal if candidate in models]
    if listed:
        return listed[0] if len(listed) == 1 else None
    return _openrouter_alias(model) if entry.backend == "anthropic" else None


@dataclasses.dataclass(frozen=True, slots=True)
class FallbackModel:
    """A model as the list at a provider's `price_list_fallback` holds it.

    Attributes:
        name: The name the list is cached under.
        entry: The entry whose listing it is, which its cache file is bound to.
        model: The id the list gives the model.
    """

    name: str
    entry: provider_config.OpenAIProviderEntry
    model: str


def fallback_model(entry: provider_config.ProviderEntry | None, model: str) -> FallbackModel | None:
    """Find a route's model in the provider's fallback price list, without touching the network.

    Args:
        entry: The provider entry that receives the call.
        model: The route's model id.

    Returns:
        The list and its id for the model: the model id itself, else the one `_reference_id`
        finds. None when the entry names no list, the list is not cached under that address,
        or it holds no such id.
    """
    if not isinstance(entry, provider_config.PricedProviderEntry) or not entry.price_list_fallback:
        return None
    name, listing = price_list_source(entry.price_list_fallback)
    data = listing_store.read(listing_store.cache_path(name))
    if data.get("binding") != listing_store.binding(listing):
        return None
    models = set(listing_store.model_ids(data) or ())
    listed = model if model in models or "/" in model else _reference_id(model, entry, models)
    return FallbackModel(name, listing, listed) if listed in models else None


def lookup_price(
    route: kinds.ModelRoute,
    providers: Mapping[str, provider_config.ProviderEntry],
    *,
    served_tier: str | None = None,
) -> Quote | None:
    """Read a bound price without touching the network.

    The `default` tier reads the listing's unqualified rates when the listing has no row for
    that tier; `flex` and `priority` read only their own rows.

    Args:
        route: The provider and model that receive the call.
        providers: The current provider entries.
        served_tier: The observed wire tier, or None to use the request tier.

    Returns:
        The quote from the provider's own listing, else from its fallback price list by a
        vendor-prefixed id, or None when unpriced.
    """
    entry = providers.get(route.provider)
    if not isinstance(entry, provider_config.PricedProviderEntry):
        return None
    quote = _listed_price(route, entry, entry, served_tier)
    if quote is None and (found := fallback_model(entry, route.model)) is not None:
        listed = kinds.ModelRoute(found.name, found.model)
        quote = _listed_price(listed, found.entry, entry, served_tier)
    return quote


@functools.lru_cache(maxsize=16)
def price_list_source(url: str) -> tuple[str, provider_config.OpenAIProviderEntry]:
    """Return the cache name and the keyless listing entry of a fallback price list.

    The name is the address's host: it holds a dot, so no provider name equals it.

    Args:
        url: The `price_list_fallback` address, ending in `/models`.

    Returns:
        The name the listing is cached under, and the entry whose `/models` is the address.
    """
    host = parse.urlsplit(url).hostname or ""
    return host, provider_config.OpenAIProviderEntry(
        backend="openai", base_url=url.removesuffix("/models")
    )


def price_list_read(url: str) -> bool:
    """Return whether a listing of the fallback price list is cached.

    Args:
        url: The `price_list_fallback` address.

    Returns:
        False when no fetch of the list has succeeded.
    """
    name, _ = price_list_source(url)
    return bool(listing_store.read(listing_store.cache_path(name)))


def _cached_rate(value: object) -> float | None:
    """Return the rate if nonnegative and representable as a finite float, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:
        return None


def _cached_flat_price(values: list[object]) -> Price | None:
    """Return a price only for a complete pair, alone or with two cache rates that can be null."""
    if len(values) not in (2, 4):
        return None
    rates: list[float | None] = []
    for value in values:
        rate = _cached_rate(value)
        if rate is None and value is not None:
            return None
        rates.append(rate)
    in_mtok, out_mtok, *cache = rates
    if in_mtok is None or out_mtok is None:
        return None
    return Price(in_mtok, out_mtok, *cache)


def _cached_price(row: object) -> Price | None:
    """Return the price of a row that `Price.as_list` wrote, or None for a malformed row."""
    if not isinstance(row, list):
        return None
    values: list[object] = row
    if not values or not isinstance(values[-1], list):
        return _cached_flat_price(values)
    base = _cached_flat_price(values[:-1])
    listed: list[object] = values[-1]
    if base is None or not listed:
        return None
    steps: list[PriceStep] = []
    for item in listed:
        if not isinstance(item, list) or not item:
            return None
        cells: list[object] = item
        least = listing_store.token_count(cells[0])
        rates = _cached_flat_price(cells[1:])
        if least is None or rates is None:
            return None
        steps.append(PriceStep(least, rates))
    return dataclasses.replace(base, steps=tuple(steps))


def _listed_price(
    source: kinds.ModelRoute,
    listing: provider_config.ProviderEntry,
    entry: provider_config.PricedProviderEntry,
    served_tier: str | None,
) -> Quote | None:
    """Read the price one cached listing gives one of its ids.

    Args:
        source: The name the listing is cached under, and the id.
        listing: The entry the cached listing must be bound to.
        entry: The provider entry that receives the call.
        served_tier: The observed wire tier, or None to use the request tier.

    Returns:
        The quote, or None when the listing is unbound or gives the id no rate.
    """
    data = listing_store.read(listing_store.cache_path(source.provider))
    if data.get("binding") != listing_store.binding(listing):
        return None
    tier = served_tier
    if tier is None and isinstance(
        entry, (provider_config.OpenAIProviderEntry, provider_config.ResponsesProviderEntry)
    ):
        tier = entry.service_tier
    if source.model not in (listing_store.model_ids(data) or ()):
        return None
    tiers = listing_store.fields(data.get("tier_pricing"))
    listed = listing_store.fields(tiers.get(tier)) if tier is not None else {}
    row = listed.get(source.model)
    if row is None and tier in (None, "default"):
        row = listing_store.fields(data.get("pricing")).get(source.model)
    price = _cached_price(row)
    if price is None:
        return None
    search = listing_store.fields(data.get("search_pricing"))
    fee = _cached_rate(search.get(source.model))
    return Quote(
        price,
        source,
        web_search_usd=float(fee) if fee is not None and fee > 0 else None,
    )
