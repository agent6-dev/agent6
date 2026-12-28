# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for the model-capability registry (agent6.models.registry)."""

from __future__ import annotations

import functools
import pathlib
from collections.abc import Callable
from unittest import mock

import httpx2
import pytest

from agent6 import kinds
from agent6.app import role_providers
from agent6.config import harness_config, layer, provider_config
from agent6.config import model as config_model
from agent6.models import cache as models_cache
from agent6.models import listing_store, pricing
from agent6.models import registry as models_registry
from agent6.providers import transport
from tests import price_env, window_env
from tests.unit import test_measured_limits as measured

_GATEWAY = provider_config.OpenAIProviderEntry(
    backend="openai", base_url="https://gateway.example/v1"
)
_CLAUDE_CODE = provider_config.ClaudeCodeProviderEntry(backend="claude_code")
_PUBLIC_LIST = provider_config.DEFAULT_PRICE_LIST


@pytest.fixture
def cache_home(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> pathlib.Path:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return tmp_path / "cache"


def _cache_listing(windows: dict[str, int]) -> None:
    """Cache the gateway's live listing, bound to its entry as a fetch binds it."""
    listing = models_cache.Listing(list(windows), {}, windows, {})
    models_cache._write_cache(listing_store.cache_path("gateway"), listing, _GATEWAY)


def _publish(windows: dict[str, int], *, url: str = _PUBLIC_LIST) -> None:
    """Cache a public price list that gives these windows."""
    price_env.write_list({model: [8.0, 40.0] for model in windows}, url=url, windows=windows)


def _openai(backend: str) -> config_model.Config:
    """Return a config whose one role runs a GPT model on OpenAI's own API."""
    return config_model.Config.model_validate(
        {
            "providers": {"o": {"backend": backend, "base_url": "https://api.openai.com/v1"}},
            "models": {"default": {"model": "o/gpt-6.3-astra"}},
        }
    )


def test_context_window_bundled_and_normalized(cache_home: pathlib.Path) -> None:
    # Bundled table: exact + a dated/tagged id normalised to the canonical key.
    window = models_registry.context_window
    assert window("gateway", _GATEWAY, "claude-sonnet-4-6") == 200_000
    # The 5-family's 1M default: a missing row silently fell back to the fixed
    # 256k thresholds, over-compacting flagship models (caught live on a
    # sonnet-5 dogfood run).
    assert window("gateway", _GATEWAY, "claude-sonnet-5") == 1_000_000
    assert window("gateway", _GATEWAY, "claude-fable-5") == 1_000_000
    assert window("gateway", _GATEWAY, "claude-haiku-4-5-20251001") == 200_000
    assert window("gateway", _GATEWAY, "qwen/qwen3-coder:free") == 262_144
    assert window("gateway", _GATEWAY, "vendor/totally-unknown") is None


def test_a_live_window_wins_over_the_bundled_one(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The table's 1,048,576 beat the listing's 262,144, so compaction came far too late."""
    monkeypatch.setitem(models_registry.BUNDLED_CONTEXT_WINDOWS, "vendor/m", 1_048_576)
    window = models_registry.context_window
    assert window("gateway", _GATEWAY, "vendor/m") == 1_048_576  # nothing is cached yet
    _cache_listing({"vendor/m": 262_144, "vendor/m:exacto": 131_072})
    assert window("gateway", _GATEWAY, "vendor/m") == 262_144
    assert window("gateway", _GATEWAY, "vendor/m-20260101:free") == 262_144
    assert window("gateway", _GATEWAY, "vendor/m:exacto") == 131_072


def test_the_window_anthropic_lists_wins_over_the_bundled_one(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Opus 4.8 was sized for 200,000 tokens where the Models API says 1,000,000."""
    entry = provider_config.AnthropicProviderEntry(backend="anthropic")
    rows = [
        {"id": "claude-opus-4-8", "max_input_tokens": 1_000_000},
        {"id": "claude-sonnet-4-5", "max_input_tokens": None},
    ]
    answer = httpx2.Response(
        200, json={"data": rows}, request=httpx2.Request("GET", f"{entry.base_url}/models")
    )
    window = functools.partial(models_registry.context_window, "anthropic", entry)
    assert window("claude-opus-4-8") == 200_000  # nothing is cached yet
    with mock.patch.object(transport, "http_request", return_value=answer):
        assert models_cache.fetch_models_live("anthropic", entry, "k")
    assert window("claude-opus-4-8") == 1_000_000
    # Listed without a window, and not listed: the table's.
    assert window("claude-sonnet-4-5") == window("claude-haiku-4-5") == 200_000
    assert window("claude-unknown") is None


@pytest.mark.parametrize("provider", list(window_env.WINDOWS))
@pytest.mark.parametrize("configured", [False, True])
def test_a_local_window_reaches_the_driver_helper_and_compaction_record(
    cache_home: pathlib.Path, tmp_path: pathlib.Path, provider: str, configured: bool
) -> None:
    """The driver and the summary decision must use the window shown for the same route."""
    with window_env.listed(tmp_path, provider) as path:
        if configured:
            with path.open("a", encoding="utf-8") as config:
                config.write("[compaction]\ndrop_at_chars = 120000\nsummarize_at_chars = 240000\n")
        cfg = layer.load_effective(tmp_path, (path,)).config
        known = models_registry.known_window(provider, cfg.providers[provider], "vendor/m")
        assert known == models_registry.ContextWindow(100_000, "listing")
        conv = measured._talk(400_000)
        wf = measured._harness(tmp_path, cfg, measured._Worker(conv, None))
        assert wf.parts.context_window == wf.parts.compaction.helper_context_tokens == 100_000
        _, rows = measured._drive(wf, conv)
        assert rows[0]["type"] == "compact.summarize.call"
        sizing = rows[0]["sizing"]
        assert (sizing["window_tokens"], sizing["window_source"]) == (100_000, "listing")
        assert (sizing["limits_source"], sizing["drop_at_chars"], sizing["summarize_at_chars"]) == (
            ("configured", 120_000, 240_000) if configured else ("window", 180_000, 334_464)
        )


@pytest.mark.parametrize(
    "entry",
    [_GATEWAY.model_copy(update={"base_url": "https://moved.example/v1"}), None],
    ids=["moved", "removed"],
)
def test_a_listing_not_bound_to_the_providers_settings_gives_no_window(
    cache_home: pathlib.Path, entry: provider_config.ProviderEntry | None
) -> None:
    """After a changed `base_url`, the old endpoint's window sized the new one's compaction."""
    _cache_listing({"vendor/m": 262_144, "z-ai/glm-4.6": 32_768})
    assert models_registry.context_window("gateway", entry, "vendor/m") is None
    assert models_registry.context_window("gateway", entry, "z-ai/glm-4.6") == 202_752


@pytest.mark.parametrize("backend", ["openai", "responses"])
def test_the_list_that_prices_a_model_gives_its_unknown_window(
    cache_home: pathlib.Path, backend: str
) -> None:
    """On OpenAI's API no window was known: no context line, and the helper wrote no summary."""
    cfg = _openai(backend)
    window = functools.partial(models_registry.context_window, "o", cfg.providers["o"])
    assert window("gpt-6.3-astra") is None  # nothing is cached yet
    _publish({"openai/gpt-6.3-astra": 1_050_000, "other/gpt-6.3-astra": 8_192})
    assert window("gpt-6.3-astra") == 1_050_000
    assert role_providers.helper_context_window(cfg) == 1_050_000
    quote = pricing.lookup_price(kinds.ModelRoute("o", "gpt-6.3-astra"), cfg.providers)
    assert quote is not None and quote.source.model == "openai/gpt-6.3-astra"
    assert window("gpt-6.3-astra-2026-04-23") is None  # and no price either


@pytest.mark.parametrize("backend", ["openai", "responses"])
def test_the_price_lists_window_sizes_no_compaction_limit(
    cache_home: pathlib.Path, backend: str
) -> None:
    """That window counts output too, and no run has measured limits of its size."""
    cfg = _openai(backend)
    _publish({"openai/gpt-6.3-astra": 1_050_000})
    logs: list[str] = []
    assert role_providers.resolve_compaction_thresholds(
        cfg, cfg.models.resolve("worker"), log=logs.append
    ) == role_providers.CompactionThresholds(
        256_000,
        768_000,
        80_000,
        "default",
        models_registry.ContextWindow(1_050_000, "price_list"),
    )
    assert logs == [
        "compaction thresholds: agent6 drops at 256,000 chars, summarizes at 768,000"
        " [fixed default (context window 1,050,000 tok from the price list)]"
    ]


def test_the_price_list_is_the_last_source_of_a_window(cache_home: pathlib.Path) -> None:
    window = models_registry.context_window
    direct = provider_config.OpenAIProviderEntry(backend="openai")
    _publish({"openai/gpt-x": 400_000}, url="https://openrouter.ai/other/models")
    # The same host, another address.
    assert window("openai", direct, "gpt-x") is pricing.fallback_model(direct, "gpt-x") is None
    _publish(
        {"openai/gpt-x": 400_000, "anthropic/claude-sonnet-4.5": 1_000_000, "vendor/m": 500_000}
    )
    assert window("openai", direct, "gpt-x") == 400_000
    off = provider_config.OpenAIProviderEntry(backend="openai", price_list_fallback="")
    assert window("openai", off, "gpt-x") is None
    keyed = _GATEWAY.model_copy(update={"price_list_fallback": _PUBLIC_LIST})
    assert window("gateway", _GATEWAY, "m") is window("gateway", _GATEWAY, "vendor/m") is None
    assert window("gateway", keyed, "m") == window("gateway", keyed, "vendor/m") == 500_000
    # The entry's own listing and the table come first, also where the public list differs.
    price_env.write({"m": [1, 2]}, name="gateway", entry=keyed, windows={"m": 32_768})
    assert window("gateway", keyed, "m") == 32_768
    anthropic = provider_config.AnthropicProviderEntry(backend="anthropic")
    assert window("anthropic", anthropic, "claude-sonnet-4-5") == 200_000
    # Claude Code has no such list.
    assert window("claude", _CLAUDE_CODE, "claude-sonnet-4-5") == 200_000
    assert window("claude", _CLAUDE_CODE, "gpt-x") is None


@pytest.mark.parametrize("live", [False, True])
def test_the_compaction_line_names_a_family_only_for_a_bundled_window(
    cache_home: pathlib.Path, live: bool
) -> None:
    """The line named `claude-opus-5` beside a window that the live listing gave."""
    cfg = config_model.Config.model_validate(
        {
            "providers": {"gateway": _GATEWAY.model_dump()},
            "models": {"default": {"model": "gateway/claude-opus-5-6"}},
        }
    )
    if live:
        _cache_listing({"claude-opus-5-6": 500_000})
    logs: list[str] = []
    role_providers.resolve_compaction_thresholds(cfg, cfg.models.resolve("worker"), log=logs.append)
    window = "500,000" if live else "1,000,000"
    family = "" if live else "; family fallback from claude-opus-5"
    (line,) = logs
    assert line.endswith(
        f"[adaptive: claude-opus-5-6, context window {window} tok,"
        f" 4 chars per token until agent6 measures the ratio for a request{family}]"
    )


@pytest.mark.parametrize(
    ("model", "suffix"),
    [
        ("claude-fable-5-1", ""),
        ("claude-haiku-5-5", ""),
        ("claude-opus-5-5", "-20260101"),
        ("claude-opus-5-6", ""),
        ("claude-sonnet-5-5", ":tag"),
        ("claude-fable-5-1", "-20260101:tag"),
    ],
)
def test_claude_minor_versions_size_compaction_from_family(
    cache_home: pathlib.Path, model: str, suffix: str
) -> None:
    """Claude minor ids inherit the family's window instead of fixed compaction defaults."""
    cfg = config_model.Config.model_validate(
        {
            "providers": {"claude": {"backend": "claude_code"}},
            "models": {"worker": {"model": "claude/" + model + suffix}},
        }
    )
    logs: list[str] = []
    assert models_registry.context_window("claude", _CLAUDE_CODE, model + suffix) == 1_000_000
    limits = role_providers.resolve_compaction_thresholds(
        cfg, cfg.models.resolve("worker"), log=logs.append
    )
    assert (limits.drop_at_chars, limits.summarize_at_chars) == (1_800_000, 3_934_464)
    assert any(f"family fallback from {model.rsplit('-', 1)[0]}" in line for line in logs)


@pytest.mark.parametrize("suffix", ["", "-20260101:tag"])
def test_specific_claude_window_wins_over_family(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    """Specific minor windows beat family windows even with date and tag suffixes."""
    monkeypatch.setitem(models_registry.BUNDLED_CONTEXT_WINDOWS, "claude-fable-5-1", 200_000)
    model = "claude-fable-5-1" + suffix
    assert models_registry.context_window("claude", _CLAUDE_CODE, model) == 200_000


@pytest.mark.parametrize(
    "model",
    [
        "claude-fable-6-1",
        "claude-unknown-5-1",
        "claude-fable-5-1-preview",
        "other-5-1",
    ],
)
def test_family_fallback_does_not_guess_unknown_windows(
    cache_home: pathlib.Path, model: str
) -> None:
    """Family fallback requires a known table key and a numeric minor suffix."""
    assert models_registry.context_window("claude", _CLAUDE_CODE, model) is None


def test_compaction_thresholds_explicit_override_wins() -> None:
    assert models_registry.compaction_thresholds(
        262_144, drop_override=111, summarize_override=222
    ) == (111, 222)


def test_compaction_thresholds_adaptive_from_window() -> None:
    drop, summarize = models_registry.compaction_thresholds(
        262_144, drop_override=None, summarize_override=None
    )
    assert drop == int(262_144 * 4 * 0.45)
    # Tier-2 is a near-edge valve: the window minus a 16k-token reserve
    # (pi's reserveTokens shape), not a mid-window fraction.
    assert summarize == (262_144 - 16_384) * 4
    assert drop < summarize  # tier-2 escalates above tier-1


@pytest.mark.parametrize(
    ("ctx", "limits"),
    [
        (1_000_000, (1_197_000, 2_616_418)),
        (200_000, (239_400, 488_418)),
        (20_000, (23_940, 23_941)),  # the summary stays above the drop
    ],
)
def test_compaction_thresholds_at_a_measured_ratio(ctx: int, limits: tuple[int, int]) -> None:
    """Both shares of the window stand in its tokens, whatever a token holds."""
    assert (
        models_registry.compaction_thresholds(
            ctx, drop_override=None, summarize_override=None, chars_per_token=2.66
        )
        == limits
    )


def test_the_config_describes_the_automatic_limits_as_they_are_sized() -> None:
    """It said about four characters per token, which no Claude model has."""
    fields = harness_config.CompactionConfig.model_fields
    limits = [fields[name] for name in ("drop_at_chars", "summarize_at_chars")]
    fixed = models_registry.compaction_thresholds(None, drop_override=None, summarize_override=None)
    sizes = ("45% of the model's context window", "Model's window minus 16,384 tokens")
    for field, size, chars in zip(limits, sizes, fixed, strict=True):
        assert field.json_schema_extra == {"choice_meanings": {"auto": size}}
        description = str(field.description)
        assert "about" not in description
        assert description.endswith(
            f"; `auto` uses {models_registry.CHARS_PER_TOKEN} characters per token until the"
            " provider counts a request, then the ratio from the last measured request;"
            f" `auto` uses {chars:,} characters if neither the provider's model list nor"
            " agent6's table gives the context window"
        )


def _window(
    tokens: int,
) -> Callable[[str, provider_config.ProviderEntry | None, str], models_registry.ContextWindow]:
    """A stand-in for the live model listing's context window."""

    def window(
        _provider: str, _entry: provider_config.ProviderEntry | None, _model: str
    ) -> models_registry.ContextWindow:
        return models_registry.ContextWindow(tokens, "listing")

    return window


def test_a_small_window_clamps_the_verbatim_tail_and_says_so(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The config validator refuses an explicit pair whose verbatim tail alone re-triggers tier 2.

    A small window sizes exactly that pair from the 80,000-char default, and under it the restart
    kept NO verbatim turns at all, the freshest tool results, paraphrased away, every restart.
    """
    monkeypatch.setattr(models_registry, "known_window", _window(32_768))
    logs: list[str] = []

    limits = role_providers.resolve_compaction_thresholds(
        config_model.Config(), harness_config.RoleModel(provider="p", model="m"), log=logs.append
    )

    assert limits.drop_at_chars < limits.summarize_at_chars
    # The tail must leave room for the restart to shrink.
    assert limits.keep_recent_chars == limits.summarize_at_chars // 2
    assert any("keep_recent_chars 80,000 ->" in line for line in logs), logs

    # A window the default already fits inside keeps the operator's number.
    monkeypatch.setattr(models_registry, "known_window", _window(262_144))
    assert (
        role_providers.resolve_compaction_thresholds(
            config_model.Config(), harness_config.RoleModel(provider="p", model="m")
        ).keep_recent_chars
        == 80_000
    )


def test_compaction_thresholds_fixed_fallback_when_unknown() -> None:
    # An unknown window -> historical 256k/768k (behaviour preserved).
    assert models_registry.compaction_thresholds(
        None, drop_override=None, summarize_override=None
    ) == (256_000, 768_000)


def test_decompose_is_not_a_model_default(cache_home: pathlib.Path) -> None:
    cfg = config_model.Config.model_validate(
        {
            "providers": {"o": {"backend": "openai", "base_url": "https://x/v1"}},
            "models": {"worker": {"model": "o/mistralai/mistral-small-3.2-24b-instruct"}},
        }
    )
    assert "models.default.decompose" not in models_registry.resolved_adaptive_values(cfg)
