"""A provider that only a `--config` file holds, with its live listing's context window cached."""

from __future__ import annotations

import pathlib

from agent6.config import layer
from agent6.models import cache, listing_store

# The one call's whole prompt is 41% of the 100,000 tokens the listing gives its model.
PERCENT = 41
EVENTS: list[dict[str, object]] = [
    {"type": "session.start", "mode": "run", "user_task": "t"},
    {"type": "model.call", "actor": "worker", "provider": "gateway", "model": "vendor/m"},
    {
        "type": "model.result",
        "actor": "worker",
        "ok": True,
        "input_tokens": 1_000,
        "cache_read_tokens": 40_000,
    },
    {"type": "budget.update", "usd_total": 0.0},
]


def write(directory: pathlib.Path) -> pathlib.Path:
    """Write the config file into a directory and cache the provider's listing; return the file."""
    path = directory / "gateway.toml"
    path.write_text(
        '[providers.gateway]\nbackend = "openai"\nbase_url = "https://gateway.example/v1"\n'
        '[models.default]\nmodel = "gateway/vendor/m"\n',
        encoding="utf-8",
    )
    entry = layer.load_effective(directory, (path,)).config.providers["gateway"]
    listing = cache.Listing(["vendor/m"], {}, {"vendor/m": 100_000}, {})
    cache._write_cache(listing_store.cache_path("gateway"), listing, entry)
    return path
