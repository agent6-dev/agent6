"""Bound model listings for budget and provider tests."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from agent6.config import provider_config
from agent6.models import listing_store, pricing

ENTRY = provider_config.OpenAIProviderEntry(backend="openai", base_url="http://localhost:1")
PROVIDERS = {"testprovider": ENTRY}
# A fallback price list address; quotes from it cite its host.
PRICE_LIST = "https://prices.example/v1/models"
PRICE_LIST_NAME = "prices.example"
# A cache file's price row: the rates, then the list of its steps where the model has any.
type Row = Sequence[float | Sequence[Sequence[float | None]] | None]
# The `pricing` that OpenRouter publishes for two models with a step by prompt length.
HAIKU_PRICING: dict[str, object] = {
    "prompt": "0.0000001",
    "completion": "0.0000005",
    "web_search": "0.01",
    "input_cache_read": "0.00000001",
    "input_cache_write": "0.000000125",
    "input_cache_write_1h": "0.0000002",
    "overrides": [
        {
            "min_prompt_tokens": 100000,
            "prompt": "0.0000005",
            "completion": "0.0000025",
            "input_cache_read": "0.00000005",
            "input_cache_write": "0.000000625",
            "input_cache_write_1h": "0.000001",
        }
    ],
}
ASTRA_PRICING: dict[str, object] = {
    "prompt": "0.000008",
    "completion": "0.00004",
    "web_search": "0.01",
    "input_cache_read": "0.0000004",
    "input_cache_write": "0.00001",
    "overrides": [
        {
            "min_prompt_tokens": 272000,
            "prompt": "0.000016",
            "completion": "0.00006",
            "input_cache_read": "0.0000008",
            "input_cache_write": "0.00002",
        }
    ],
}
# The `pricing` that OpenRouter publishes for two models without a cache write rate.
GPT_4_1_PRICING: dict[str, object] = {
    "prompt": "0.000002",
    "completion": "0.000008",
    "web_search": "0.01",
    "input_cache_read": "0.0000005",
}
GROK_PRICING: dict[str, object] = {
    "prompt": "0.000002",
    "completion": "0.000006",
    "web_search": "0.005",
    "input_cache_read": "0.0000005",
    "overrides": [
        {
            "min_prompt_tokens": 200000,
            "prompt": "0.000004",
            "completion": "0.000012",
            "input_cache_read": "0.000001",
        }
    ],
}


def write(
    rates: Mapping[str, Row],
    *,
    name: str = "testprovider",
    entry: provider_config.ProviderEntry = ENTRY,
    tier: str | None = None,
    windows: Mapping[str, int] | None = None,
) -> None:
    """Write one price table, with any context windows, under the test's XDG cache home."""
    path = listing_store.cache_path(name)
    assert path is not None
    path.parent.mkdir(parents=True, exist_ok=True)
    table = {"tier_pricing": {tier: rates}} if tier is not None else {"pricing": rates}
    listed = {"binding": listing_store.binding(entry), "models": list(rates), **table}
    path.write_text(json.dumps({**listed, "context": windows or {}}), encoding="utf-8")


def write_list(
    rates: Mapping[str, Row],
    *,
    url: str = PRICE_LIST,
    tier: str | None = None,
    windows: Mapping[str, int] | None = None,
) -> None:
    """Write one fallback price list's table under the test's XDG cache home."""
    name, entry = pricing.price_list_source(url)
    write(rates, name=name, entry=entry, tier=tier, windows=windows)
