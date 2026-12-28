# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Model facts for the run path.

Context windows (they size adaptive compaction, except one from the public list), output limits and
the effort each role sends.
A window comes from the provider's cached listing, else from the bundled table, else from the
public list that prices the model; an output limit comes from the provider's listing alone.
Lookups never raise and never touch the network.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Literal, get_args

from agent6 import kinds
from agent6.config import harness_config, io, provider_config
from agent6.config import model as config_model
from agent6.models import cache, pricing
from agent6.providers import ollama, openai, wire

__all__ = [
    "BUNDLED_CONTEXT_WINDOWS",
    "CHARS_PER_TOKEN",
    "ContextWindow",
    "compaction_thresholds",
    "context_window",
    "family_fallback",
    "known_window",
    "model_effort",
    "output_limit",
    "replacement",
    "resolved_adaptive_values",
]

# Context windows in tokens, canonical ids only (`normalize_model_id` strips a date or `:tag`).
# Claude minor ids fall back to their family-major key; specific entries win.
# The provider's cached listing wins over the table.
# An entry rests on a published window: Anthropic's model pages, or OpenRouter's listing.
BUNDLED_CONTEXT_WINDOWS: dict[str, int] = {
    # The 4.x window is 200k with a 1M beta opt-in: pin [compaction] when enabling that beta.
    "claude-fable-5": 1_000_000,
    "claude-haiku-5": 1_000_000,
    "claude-opus-5": 1_000_000,
    "claude-sonnet-5": 1_000_000,
    "claude-opus-4-8": 200_000,
    "claude-sonnet-4-6": 200_000,
    "claude-sonnet-4-5": 200_000,
    "claude-haiku-4-5": 200_000,
    "claude-3-5-sonnet": 200_000,
    "claude-3-5-haiku": 200_000,
    # The open-weights models the bench runs, by OpenRouter's `context_length`.
    "moonshotai/kimi-k2.6": 262_144,
    "qwen/qwen3-coder": 262_144,
    "qwen/qwen3-coder-30b-a3b-instruct": 262_144,
    "z-ai/glm-4.6": 202_752,
    "z-ai/glm-5.2": 1_048_576,
    "deepseek/deepseek-v3.2-exp": 163_840,
}

# Adaptive sizing: tier 1 elides old tool results past 45% of the window, tier 2 summarizes
# within a reserve of the window that leaves room for the next turn's output and the summary call.
# The loop counts characters, at this many per token until the provider has counted a request.
CHARS_PER_TOKEN = 4
_DROP_FRACTION = 0.45
_RESERVE_TOKENS = 16_384
# Unknown-window fallback mirrors harness.compaction.window's drop and summarize thresholds.
_FALLBACK_DROP_CHARS = 256_000
_FALLBACK_SUMMARIZE_CHARS = 768_000


def normalize_model_id(model_id: str) -> str:
    """Return the id without a trailing `-YYYYMMDD` date or `:tag`, the bundled key's form."""
    base = model_id.split(":", 1)[0]
    return re.sub(r"-\d{8}$", "", base)


def _bundled_key(model_id: str) -> str | None:
    """Return the matched exact, normalized, or Claude family-major table key.

    Args:
        model_id: The model id.

    Returns:
        The first of those keys the table holds (`claude-fable-5-1` falls back to
        `claude-fable-5`), or None when it holds none.
    """
    if model_id in BUNDLED_CONTEXT_WINDOWS:
        return model_id
    base = normalize_model_id(model_id)
    if base in BUNDLED_CONTEXT_WINDOWS:
        return base
    if (match := re.fullmatch(r"(claude-[a-z]+-\d+)-\d+", base)) and match[
        1
    ] in BUNDLED_CONTEXT_WINDOWS:
        return match[1]
    return None


def _live_window(
    provider_name: str, entry: provider_config.ProviderEntry | None, model_id: str
) -> int | None:
    """Return the window the provider's cached listing gives the model, or None."""
    keys = (
        ollama.model_keys(model_id)
        if ollama.is_direct(provider_name, entry)
        else (model_id, normalize_model_id(model_id))
    )
    return cache.cached_context_window(provider_name, entry, keys)


@dataclasses.dataclass(frozen=True, slots=True)
class ContextWindow:
    """A model's context window and where it came from.

    Attributes:
        tokens: The window.
        source: The provider's own model list, the bundled table, or the list at the entry's
            `price_list_fallback`, whose number counts the output too.
    """

    tokens: int
    source: kinds.WindowSource


def known_window(
    provider_name: str, entry: provider_config.ProviderEntry | None, model_id: str
) -> ContextWindow | None:
    """Return the context window of a configured model with its source.

    The provider's cached listing first, then the bundled table, then the public list that
    prices the model; reads only, never a fetch.

    Args:
        provider_name: The provider's config name.
        entry: The provider's current entry; None when the config holds none.
        model_id: The model id.

    Returns:
        The window, or None when no source knows it.
    """
    if (live := _live_window(provider_name, entry, model_id)) is not None:
        return ContextWindow(live, "listing")
    if (key := _bundled_key(model_id)) is not None:
        return ContextWindow(BUNDLED_CONTEXT_WINDOWS[key], "bundled")
    if (found := pricing.fallback_model(entry, model_id)) is None:
        return None
    listed = cache.cached_context_window(found.name, found.entry, (found.model,))
    return ContextWindow(listed, "price_list") if listed is not None else None


def context_window(
    provider_name: str, entry: provider_config.ProviderEntry | None, model_id: str
) -> int | None:
    """Return the tokens of `known_window`, or None when no source knows the model's window."""
    window = known_window(provider_name, entry, model_id)
    return window.tokens if window is not None else None


def output_limit(
    provider_name: str, entry: provider_config.ProviderEntry | None, model_id: str
) -> int | None:
    """Return the most output tokens the provider's cached listing gives the model, or None."""
    keys = (model_id, normalize_model_id(model_id))
    return cache.cached_output_limit(provider_name, entry, keys)


def family_fallback(
    provider_name: str, entry: provider_config.ProviderEntry | None, model_id: str
) -> str | None:
    """Return the Claude family whose bundled window stands in for the model's own.

    Args:
        provider_name: The provider's config name.
        entry: The provider's current entry; None when the config holds none.
        model_id: The model id.

    Returns:
        The family's table key; None when the listing or the model's own row gives the
        window, or nothing does.
    """
    key = _bundled_key(model_id)
    if key in (model_id, normalize_model_id(model_id)):
        return None
    return key if _live_window(provider_name, entry, model_id) is None else None


def compaction_thresholds(
    ctx: int | None,
    *,
    drop_override: int | None,
    summarize_override: int | None,
    chars_per_token: float = CHARS_PER_TOKEN,
) -> tuple[int, int]:
    """Return the effective (drop_at_chars, summarize_at_chars) thresholds.

    Explicit config wins (the validator requires both or neither); otherwise the model's
    window sizes them, and an unknown window takes the fixed defaults.

    Args:
        ctx: The model's context window in tokens, or None when unknown.
        drop_override: The configured `compaction.drop_at_chars`, or None.
        summarize_override: The configured `compaction.summarize_at_chars`, or None.
        chars_per_token: The characters that fill one token of the window.

    Returns:
        The two thresholds in chars.
    """
    if drop_override is not None and summarize_override is not None:
        return drop_override, summarize_override
    if ctx is None or ctx <= 0:
        return _FALLBACK_DROP_CHARS, _FALLBACK_SUMMARIZE_CHARS
    drop = int(ctx * chars_per_token * _DROP_FRACTION)
    summarize = max(drop + 1, int((ctx - _RESERVE_TOKENS) * chars_per_token))
    return drop, summarize


@dataclasses.dataclass(frozen=True, slots=True)
class Replacement:
    """A provider's `extra_body` leaf that replaces a role setting for the role's calls.

    Attributes:
        key: The replacing key, `providers.<name>.extra_body.<path>`.
        leaf: The config leaf that holds it, `providers.<name>.extra_body.<first part>`.
        value: The key's value when it has the setting's type (a number, an effort word);
            None when it stays masked, as every other `extra_body` value does.
    """

    key: str
    leaf: str
    value: float | str | None


def replacement(
    cfg: config_model.Config,
    rm: harness_config.RoleModel | None,
    setting: Literal["effort", "temperature"],
) -> Replacement | None:
    """Return the `extra_body` leaf of the role's provider that replaces one of its settings.

    Args:
        cfg: The effective config.
        rm: The resolved route and sampling settings.
        setting: The role setting.

    Returns:
        The leaf, or None when the provider leaves the setting to the role.
    """
    entry = cfg.providers.get(rm.provider) if rm is not None else None
    if rm is None or entry is None or isinstance(entry, provider_config.ClaudeCodeProviderEntry):
        return None
    found = wire.taking_leaf(entry.backend, entry.extra_body, setting)
    if found is None:
        return None
    path, value = found
    prefix = ("providers", rm.provider, "extra_body")
    key, leaf = io.render_key((*prefix, *path)), io.render_key((*prefix, path[0]))
    if setting == "temperature":
        typed = isinstance(value, (int, float)) and not isinstance(value, bool)
    else:
        typed = ".".join(path) in kinds.EFFORT_WORD_PATHS and value in get_args(kinds.EffortLevel)
    return Replacement(key, leaf, value if typed and isinstance(value, (int, float, str)) else None)


def model_effort(cfg: config_model.Config, rm: harness_config.RoleModel | None) -> str | None:
    """Return the reasoning effort a resolved role or reviewer carries.

    The provider's `extra_body` effort when it names one, else the configured
    `[models.<role>].effort` level, else `low` for an OpenAI-compatible reasoning model.

    Args:
        cfg: The effective config.
        rm: The resolved route and sampling settings.

    Returns:
        The effort, or None when agent6 sends none and the provider's default decides.
    """
    if rm is None:
        return None
    entry = cfg.providers.get(rm.provider)
    if entry is None:
        return None
    if (replaced := replacement(cfg, rm, "effort")) is not None:
        return replaced.value if isinstance(replaced.value, str) else None
    match entry.backend:
        case "anthropic" | "chatgpt" | "responses" | "claude_code":
            return rm.level
        case _:
            return openai.sent_reasoning_effort(
                rm.model,
                rm.level,
                direct_openai=entry.direct_vendor == "openai",
            )


def resolved_adaptive_values(cfg: config_model.Config) -> dict[str, object]:
    """Return the config leaves whose effective value resolves at runtime.

    `config show` and the config pages print these beside the written value.

    Args:
        cfg: The effective config.

    Returns:
        Each role's resolved effort by leaf; empty when nothing resolves.
    """
    out: dict[str, object] = {}
    for role in cfg.models.roles:
        role_model = cfg.models.resolve(role)
        if role_model is None or role_model.level is not None:
            continue
        if (effort := model_effort(cfg, role_model)) is not None:
            out[f"models.{role}.effort"] = effort
    return out
