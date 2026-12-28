"""Read the context windows of models Ollama has loaded."""

from __future__ import annotations

from urllib import parse

import httpx2

from agent6 import json_input
from agent6.config import provider_config
from agent6.models import listing_store
from agent6.providers import provider_types, transport


def is_direct(name: str, entry: provider_config.ProviderEntry | None) -> bool:
    """Return whether the configured `ollama` provider uses direct Chat Completions."""
    return (
        name == "ollama"
        and isinstance(entry, provider_config.OpenAIProviderEntry)
        and entry.deployment == "direct"
    )


def model_keys(model: str) -> tuple[str, ...]:
    """Return the exact id and its other spelling if the tag is `latest` or absent."""
    # A colon before the last slash can introduce a registry port.
    _, colon, tag = model.rpartition("/")[2].partition(":")
    if not colon:
        return model, f"{model}:latest"
    if tag == "latest":
        return model, model.removesuffix(":latest")
    return (model,)


def loaded_windows(
    base_url: str, headers: dict[str, str], timeout_s: float, models: list[str]
) -> dict[str, int]:
    """Return the windows Ollama reports for loaded models in the listing.

    Args:
        base_url: The configured Chat Completions base URL.
        headers: The listing request's headers, including its credentials.
        timeout_s: The listing request's timeout in seconds.
        models: The ids the provider advertised.

    Returns:
        The token count by advertised id, empty if the request fails.
    """
    base = parse.urlsplit(base_url)
    prefix = base.path.rstrip("/").removesuffix("/v1")
    url = base._replace(path=f"{prefix}/api/ps").geturl()
    try:
        response = transport.http_request("GET", url, headers=headers, timeout=timeout_s)
        response.raise_for_status()
        payload = listing_store.fields(json_input.loads(response.content))
    except (httpx2.HTTPError, httpx2.InvalidURL, OSError, ValueError, provider_types.ProviderError):
        return {}
    loaded = payload.get("models")
    if not isinstance(loaded, list):
        return {}
    rows: list[object] = loaded
    windows: dict[str, int] = {}
    for row in rows:
        item = listing_store.fields(row)
        name = item.get("name")
        count = listing_store.token_count(item.get("context_length"))
        if isinstance(name, str) and name and count is not None:
            for key in model_keys(name):
                windows[key] = count
    return {model: windows[model] for model in models if model in windows}
