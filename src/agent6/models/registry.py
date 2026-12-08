# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Model facts for the run path.

Context windows (they size adaptive compaction), decompose-first families and the effort
each role sends. Entries change only with bench evidence; the live cache covers windows the
table omits. Lookups never raise and never touch the network.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Literal, get_args

from agent6 import kinds
from agent6.config import harness_config, io, provider_config
from agent6.config import model as config_model
from agent6.models import cache
from agent6.providers import openai, wire

__all__ = [
    "BUNDLED_CONTEXT_WINDOWS",
    "DECOMPOSE_WIN_MODEL_FAMILIES",
    "bundled_context_key",
    "compaction_thresholds",
    "context_window",
    "decompose_default",
    "model_effort",
    "replacement",
    "resolved_adaptive_values",
]

# Context windows in tokens, canonical ids only (`normalize_model_id` strips a date or `:tag`).
# Claude minor ids fall back to their family-major key; specific entries win.
# The table wins over the live cache; Anthropic's listing reports no window.
BUNDLED_CONTEXT_WINDOWS: dict[str, int] = {
    # The 4.x window is 200k with a 1M beta opt-in: pin [compaction] when enabling that beta.
    "claude-fable-5": 1_000_000,
    "claude-opus-5": 1_000_000,
    "claude-sonnet-5": 1_000_000,
    "claude-opus-4-8": 200_000,
    "claude-sonnet-4-6": 200_000,
    "claude-sonnet-4-5": 200_000,
    "claude-haiku-4-5": 200_000,
    "claude-3-5-sonnet": 200_000,
    "claude-3-5-haiku": 200_000,
    # The open-weights models the bench runs, cross-checked against the live listing.
    "moonshotai/kimi-k2.6": 262_144,
    "moonshotai/kimi-k2": 131_072,
    "qwen/qwen3-coder": 1_048_576,
    "qwen/qwen3-coder-30b-a3b-instruct": 160_000,
    "z-ai/glm-4.6": 202_752,
    "z-ai/glm-5.2": 1_048_576,
    "deepseek/deepseek-v3.2-exp": 163_840,
}

# Adaptive sizing: tokens ~= chars/4 (the loop's `context_chars` approximation); tier 1 elides
# old tool results past 45% of the window, tier 2 summarizes within a reserve of the window
# that leaves room for the next turn's output and the summary call.
_CHARS_PER_TOKEN = 4
_DROP_FRACTION = 0.45
_RESERVE_TOKENS = 16_384
# Unknown-window fallback mirrors harness.compaction.window's drop and summarize thresholds.
_FALLBACK_DROP_CHARS = 256_000
_FALLBACK_SUMMARIZE_CHARS = 768_000


def normalize_model_id(model_id: str) -> str:
    """Return the id without a trailing `-YYYYMMDD` date or `:tag`, the bundled key's form."""
    base = model_id.split(":", 1)[0]
    return re.sub(r"-\d{8}$", "", base)


def bundled_context_key(model_id: str) -> str | None:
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


def context_window(provider_name: str, model_id: str) -> int | None:
    """Return the context window in tokens for a configured model.

    The bundled table first, then the live model cache; reads only, never a fetch.

    Args:
        provider_name: The provider's config name.
        model_id: The model id.

    Returns:
        The window, or None when neither source knows it.
    """
    if key := bundled_context_key(model_id):
        return BUNDLED_CONTEXT_WINDOWS[key]
    return cache.cached_context_window(provider_name, (model_id, normalize_model_id(model_id)))


def compaction_thresholds(
    provider_name: str,
    model_id: str,
    *,
    drop_override: int | None,
    summarize_override: int | None,
) -> tuple[int, int]:
    """Return the effective (drop_at_chars, summarize_at_chars) thresholds.

    Explicit config wins (the validator requires both or neither); otherwise the model's
    window sizes them, and an unknown window takes the fixed defaults.

    Args:
        provider_name: The provider's config name.
        model_id: The model id.
        drop_override: The configured `compaction.drop_at_chars`, or None.
        summarize_override: The configured `compaction.summarize_at_chars`, or None.

    Returns:
        The two thresholds in chars.
    """
    if drop_override is not None and summarize_override is not None:
        return drop_override, summarize_override
    ctx = context_window(provider_name, model_id)
    if ctx is None or ctx <= 0:
        return _FALLBACK_DROP_CHARS, _FALLBACK_SUMMARIZE_CHARS
    drop = int(ctx * _CHARS_PER_TOKEN * _DROP_FRACTION)
    summarize = max(drop + 1, (ctx - _RESERVE_TOKENS) * _CHARS_PER_TOKEN)
    return drop, summarize


# Families with a measured decompose-first win (bench/coreagent/FINDINGS.md: mistral-small-3.2-24b
# textkit +0.53, rpn +0.13, ledger +0.18); the other benched models paid a 2-4x turn tax.
DECOMPOSE_WIN_MODEL_FAMILIES: tuple[str, ...] = ("mistral-small-3.2",)


def decompose_default(model_id: str) -> bool:
    """Return whether `harness.prompt.decompose = "auto"` resolves to on for a model.

    Family matching ignores the org prefix and any date or `:tag` suffix.

    Args:
        model_id: The model id.

    Returns:
        True when the model's family has a measured decompose-first win.
    """
    family = normalize_model_id(model_id).rsplit("/", 1)[-1].lower()
    return family.startswith(DECOMPOSE_WIN_MODEL_FAMILIES)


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
    `[models.<role>].effort` level, else for `auto` each wire's default: `low` for an
    OpenAI-compatible reasoning model, `off` (no thinking) for Anthropic.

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
        case "anthropic":
            return rm.level or "off"
        case "chatgpt" | "responses" | "claude_code":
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
        The auto decompose decision and each role's unset effort,
        by leaf; empty when nothing resolves.
    """
    out: dict[str, object] = {}
    for role in kinds.MODEL_ROLES:
        role_model = cfg.models.resolve(role)
        if role_model is None or role_model.level is not None:
            continue
        if (effort := model_effort(cfg, role_model)) is not None:
            out[f"models.{role}.effort"] = effort
    rm = cfg.models.resolve("worker")
    if rm is None:
        return out
    if cfg.harness.prompt.decompose == "auto":
        out["harness.prompt.decompose"] = "on" if decompose_default(rm.model) else "off"
    return out
