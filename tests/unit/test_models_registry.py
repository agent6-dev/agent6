# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for the model-capability registry (agent6.models.registry)."""

from __future__ import annotations

import pathlib
from collections.abc import Callable

import pytest

from agent6.app import role_providers
from agent6.config import model as config_model
from agent6.models import registry as models_registry


@pytest.fixture
def cache_home(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> pathlib.Path:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return tmp_path / "cache"


def test_context_window_bundled_and_normalized(cache_home: pathlib.Path) -> None:
    # Bundled table: exact + a dated/tagged id normalised to the canonical key.
    assert models_registry.context_window("anthropic", "claude-sonnet-4-6") == 200_000
    # The 5-family's 1M default: a missing row silently fell back to the fixed
    # 256k thresholds, over-compacting flagship models (caught live on a
    # sonnet-5 dogfood run).
    assert models_registry.context_window("anthropic", "claude-sonnet-5") == 1_000_000
    assert models_registry.context_window("anthropic", "claude-fable-5") == 1_000_000
    assert models_registry.context_window("anthropic", "claude-haiku-4-5-20251001") == 200_000
    assert models_registry.context_window("openrouter", "qwen/qwen3-coder:free") == 1_048_576
    assert models_registry.context_window("openrouter", "vendor/totally-unknown") is None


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
    assert models_registry.context_window("claude", model + suffix) == 1_000_000
    drop, summarize, _ = role_providers.resolve_compaction_thresholds(
        cfg, cfg.models.resolve("worker"), log=logs.append
    )
    assert (drop, summarize) == (1_800_000, 3_934_464)
    assert any(f"family fallback from {model.rsplit('-', 1)[0]}" in line for line in logs)


@pytest.mark.parametrize("suffix", ["", "-20260101:tag"])
def test_specific_claude_window_wins_over_family(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    """Specific minor windows beat family windows even with date and tag suffixes."""
    monkeypatch.setitem(models_registry.BUNDLED_CONTEXT_WINDOWS, "claude-fable-5-1", 200_000)
    assert models_registry.context_window("claude", "claude-fable-5-1" + suffix) == 200_000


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
    assert models_registry.context_window("claude", model) is None


def test_compaction_thresholds_explicit_override_wins(cache_home: pathlib.Path) -> None:
    assert models_registry.compaction_thresholds(
        "openrouter", "moonshotai/kimi-k2.6", drop_override=111, summarize_override=222
    ) == (111, 222)


def test_compaction_thresholds_adaptive_from_window(cache_home: pathlib.Path) -> None:
    drop, summarize = models_registry.compaction_thresholds(
        "openrouter", "moonshotai/kimi-k2.6", drop_override=None, summarize_override=None
    )
    assert drop == int(262_144 * 4 * 0.45)
    # Tier-2 is a near-edge valve: the window minus a 16k-token reserve
    # (pi's reserveTokens shape), not a mid-window fraction.
    assert summarize == (262_144 - 16_384) * 4
    assert drop < summarize  # tier-2 escalates above tier-1


def _window(tokens: int) -> Callable[[str, str], int]:
    """A stand-in for the live model listing's context window."""

    def window(_provider: str, _model: str) -> int:
        return tokens

    return window


def test_a_small_window_clamps_the_verbatim_tail_and_says_so(
    cache_home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The config validator refuses an explicit pair whose verbatim tail alone re-triggers tier 2.

    A small window sizes exactly that pair from the 80,000-char default, and under it the restart
    kept NO verbatim turns at all, the freshest tool results, paraphrased away, every restart.
    """
    from agent6.config import harness_config
    from agent6.config import model as config_model

    monkeypatch.setattr(models_registry, "context_window", _window(32_768))
    logs: list[str] = []

    drop, summarize, keep = role_providers.resolve_compaction_thresholds(
        config_model.Config(), harness_config.RoleModel(provider="p", model="m"), log=logs.append
    )

    assert drop < summarize
    assert keep == summarize // 2, "the tail must leave room for the restart to shrink"
    assert any("keep_recent_chars 80,000 ->" in line for line in logs), logs

    # A window the default already fits inside keeps the operator's number.
    monkeypatch.setattr(models_registry, "context_window", _window(262_144))
    assert (
        role_providers.resolve_compaction_thresholds(
            config_model.Config(), harness_config.RoleModel(provider="p", model="m")
        )[2]
        == 80_000
    )


def test_compaction_thresholds_fixed_fallback_when_unknown(cache_home: pathlib.Path) -> None:
    # No bundled entry, empty cache -> historical 256k/768k (behaviour preserved).
    assert models_registry.compaction_thresholds(
        "openrouter", "vendor/totally-unknown", drop_override=None, summarize_override=None
    ) == (256_000, 768_000)


def test_with_decompose_pins_value() -> None:
    for value in ("on", "off"):
        models = config_model.Config().with_decompose("worker", value).models
        assert models.effective("worker").decompose == value
        assert models.effective("planner").decompose == "off"


def test_decompose_is_not_a_model_default(cache_home: pathlib.Path) -> None:
    cfg = config_model.Config.model_validate(
        {
            "providers": {"o": {"backend": "openai", "base_url": "https://x/v1"}},
            "models": {"worker": {"model": "o/mistralai/mistral-small-3.2-24b-instruct"}},
        }
    )
    assert "models.default.decompose" not in models_registry.resolved_adaptive_values(cfg)
