"""Ollama's loaded windows belong to the provider's model listing."""

from __future__ import annotations

import functools
import os
from unittest import mock

import httpx2
import pytest

from agent6 import budget
from agent6.app import role_providers
from agent6.config import model as config_model
from agent6.config import provider_config, provider_templates
from agent6.models import cache, listing_store, registry
from agent6.providers import provider_types, transport
from agent6.ui.cli import connect_status
from tests import provider_endpoint, window_env


def test_only_a_live_nonempty_ollama_listing_checks_loaded_models() -> None:
    """A live listing asks `/api/ps` once, a cache hit or model call never does."""
    rows: list[dict[str, object]] = [
        {"id": "m", "context_length": 32_768, "max_tokens": 1024},
        {"id": "other"},
    ]
    loaded = [{"name": "m:latest", "context_length": 8192}]
    with window_env.serve(rows, {"models": loaded}) as (url, calls):
        base = f"{url}/tenant/v1/"
        entry = provider_config.OpenAIProviderEntry(
            backend="openai", base_url=base, extra_headers={"x-tenant": "tenant"}
        )
        refresh = ["GET /v1/tenant/v1/models", "GET /v1/tenant/api/ps"]
        assert cache.list_models("ollama", entry, "key") == ["m", "other"]
        assert [request for request, _ in calls] == refresh
        for _, headers in calls:
            assert headers["authorization"] == "Bearer key"
            assert headers["x-tenant"] == "tenant"
        assert registry.output_limit("ollama", entry, "m") == 1024
        assert cache.list_models("ollama", entry, "key") == ["m", "other"]
        cfg = config_model.Config.model_validate(
            {"providers": {"ollama": entry}, "models": {"default": {"model": "ollama/m"}}}
        )
        tracker = budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)
        worker = role_providers.build_role_provider(
            cfg, "worker", transcript_sink=None, budget=tracker
        )
        for _ in range(2):
            assert registry.context_window("ollama", entry, "m") == 8192
            answer = worker.call(system="s", messages=[{"role": "user", "content": "task"}])
            assert answer.input_tokens == 41_000
        assert [request for request, _ in calls] == refresh + [
            "POST /v1/tenant/v1/chat/completions"
        ] * 2

        calls.clear()
        loaded.clear()
        assert cache.fetch_models_live("ollama", entry, "key") == ["m", "other"]
        assert registry.context_window("ollama", entry, "m") == 32_768
        assert [request for request, _ in calls] == refresh

        calls.clear()
        assert cache.list_models("local", entry, "key") == ["m", "other"]
        keyless = entry.model_copy(update={"auth_style": "none"})
        assert connect_status._live_status("ollama", keyless, {}, "ok") == "verified"
        for other in (
            provider_config.AnthropicProviderEntry(backend="anthropic", base_url=base),
            provider_config.OpenAIProviderEntry(
                backend="openai", deployment="vertex", base_url=base
            ),
        ):
            assert cache.fetch_models_live("ollama", other, None) == ["m", "other"]
        rows.clear()
        assert cache.fetch_models_live("ollama", entry, "key") is None
        assert [request for request, _ in calls] == [refresh[0]] * 5


def test_ollama_matches_the_whole_name_and_only_defaults_the_last_tag() -> None:
    """A tag or a registry port must not select another model's loaded window."""
    ids = ["m", "m:big", "m:small", "r:80/a/m:latest", "r:81/a/m", "unloaded"]
    loaded = [
        {"name": "m:latest", "context_length": 8192},
        {"name": "m:big", "context_length": 65_536},
        {"name": "r:80/a/m", "context_length": 16_384},
        {"name": "r:81/a/m:latest", "context_length": 4096},
        {"name": "extra", "context_length": 2048},
        {"name": "unloaded:other", "context_length": 1024},
        {"name": "m:small", "context_length": True},
        {"name": ["m"], "context_length": 12},
        None,
    ]
    with window_env.serve([{"id": m} for m in ids], {"models": loaded}) as (url, calls):
        entry = provider_config.OpenAIProviderEntry(backend="openai", base_url=f"{url}/prefix")
        assert cache.list_models("ollama", entry, None) == ids
        path = listing_store.cache_path("ollama")
        assert path is not None
        os.utime(path, (0, 0))
        window = functools.partial(registry.context_window, "ollama", entry)
        assert window("m") == window("m:latest") == 8192
        assert window("m:big") == 65_536
        assert window("r:80/a/m") == window("r:80/a/m:latest") == 16_384
        assert window("r:81/a/m") == 4096
        for model in ("m:small", "m:other", "m-20260202", "r:80/a/m:big", "extra", "unloaded"):
            assert window(model) is None, model
        assert [request for request, _ in calls] == [
            "GET /v1/prefix/models",
            "GET /v1/prefix/api/ps",
        ]


@pytest.mark.parametrize(
    ("status", "reply"),
    [
        (500, {"models": [{"name": "m", "context_length": 1024}]}),
        (302, {"models": [{"name": "m", "context_length": 1024}]}),
        (200, "not JSON"),
        (200, {"models": {"name": "m", "context_length": 1024}}),
        (200, {"models": [{"name": "other", "context_length": 1024}]}),
        (200, {"models": [{"name": "m", "context_length": n} for n in (True, 0, -1, "8", 1.5)]}),
    ],
)
def test_an_unusable_loaded_list_keeps_the_ordinary_windows(status: int, reply: object) -> None:
    """A failed request to `/api/ps` leaves the listing intact without a retry or redirect."""
    rows: list[dict[str, object]] = [
        {"id": "m", "max_model_len": 4096},
        {"id": "qwen/qwen3-coder"},
        {"id": "unlisted-window"},
    ]
    with (
        provider_endpoint.serve({}) as (target, redirected),
        window_env.serve(rows, reply, status=status, location=target) as (url, calls),
    ):
        entry = provider_config.OpenAIProviderEntry(backend="openai", base_url=url)
        errors: list[str] = []
        assert cache.fetch_models_live("ollama", entry, "key", on_error=errors.append) == [
            "m",
            "qwen/qwen3-coder",
            "unlisted-window",
        ]
        window = functools.partial(registry.known_window, "ollama", entry)
        assert window("m") == registry.ContextWindow(4096, "listing")
        assert window("qwen/qwen3-coder") == registry.ContextWindow(262_144, "bundled")
        assert window("unlisted-window") is None
        assert not errors and not redirected
        assert [request for request, _ in calls] == ["GET /v1/models", "GET /api/ps"]


@pytest.mark.parametrize(
    "failure", [httpx2.ReadTimeout("slow"), provider_types.ProviderError("cap")]
)
def test_ollama_uses_the_listings_timeout_and_keeps_the_list_on_failure(failure: Exception) -> None:
    """A timeout or a body over the cap on `/api/ps` loses no model and triggers no retry."""
    entry = provider_config.OpenAIProviderEntry.model_validate(
        provider_templates.PROVIDER_TEMPLATES["ollama"]
    )
    url = "http://localhost:11434/v1/models"
    listing = httpx2.Response(
        200,
        json={"data": [{"id": "m", "context_length": 4096}]},
        request=httpx2.Request("GET", url),
    )
    with mock.patch.object(transport, "http_request", side_effect=[listing, failure]) as request:
        assert cache.list_models("ollama", entry, None, timeout_s=2.75) == ["m"]
        assert registry.context_window("ollama", entry, "m") == 4096
    assert request.call_args_list == [
        mock.call("GET", url, headers={}, timeout=2.75),
        mock.call("GET", "http://localhost:11434/api/ps", headers={}, timeout=2.75),
    ]
