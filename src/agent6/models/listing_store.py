# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The cache path, provider binding and readers for model listing facts."""

from __future__ import annotations

import hashlib
import json
import pathlib

from agent6 import paths
from agent6.config import provider_config


def cache_path(provider_name: str) -> pathlib.Path | None:
    """Return the provider's cache file, or None when the name is not one path component.

    Provider names are config table keys; a `/` or `..` would write outside the cache dir.

    Args:
        provider_name: The provider's config name.

    Returns:
        `<cache dir>/models/<provider_name>.json`, or None.
    """
    if provider_name in ("", ".", "..") or provider_name != pathlib.Path(provider_name).name:
        return None
    return paths.cache_dir() / "models" / f"{provider_name}.json"


def binding(entry: provider_config.ProviderEntry) -> str:
    """Return the fingerprint of the complete provider entry."""
    return hashlib.sha256(
        json.dumps(entry.model_dump(mode="json"), sort_keys=True).encode()
    ).hexdigest()


def fields(value: object) -> dict[str, object]:
    """Return the fields of a decoded JSON object, or no fields for any other value."""
    return value if isinstance(value, dict) else {}


def strings(value: object) -> list[str] | None:
    """Return a complete string list, including an empty one, or None for a malformed list."""
    if not isinstance(value, list):
        return None
    items: list[object] = value
    result: list[str] = []
    for item in items:
        if not isinstance(item, str):
            return None
        result.append(item)
    return result


def token_count(value: object) -> int | None:
    """Return a positive integer, or None for any other value."""
    # JSON true would cache a limit of 1 token.
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def read(path: pathlib.Path | None) -> dict[str, object]:
    """Read the cached listing facts.

    Args:
        path: The provider's cache path.

    Returns:
        The listing object, empty for a missing or unreadable file.
    """
    if path is None:
        return {}
    try:
        body: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return fields(body)


def model_ids(data: dict[str, object]) -> list[str] | None:
    """Return all model ids, including models without rates, or None for an unusable list."""
    return strings(data.get("models"))
