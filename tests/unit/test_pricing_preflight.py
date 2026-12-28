# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The preflight checks credentials and resolves each route's budget ledger."""

from __future__ import annotations

import pathlib

import pydantic
import pytest

from agent6 import kinds
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.config import provider_config, secret_store
from agent6.models import cache
from agent6.providers import claude_code as providers_claude_code
from agent6.ui.cli import entry
from tests import launch_env
from tests.unit import test_ask_followup


def _cfg(model: str, provider_block: dict[str, object]) -> config_model.Config:
    return config_model.Config.model_validate(
        {
            "providers": provider_block,
            "models": {"worker": {"model": next(iter(provider_block)) + "/" + model}},
        }
    )


@pytest.mark.parametrize("listed", [True, False])
def test_the_start_fetches_the_fallback_price_list_without_a_key(
    monkeypatch: pytest.MonkeyPatch, listed: bool
) -> None:
    """The public price list is fetched with no credential, and not at all when the key is empty."""
    called: list[tuple[str, str, str | None]] = []

    def models(name: str, entry: object, api_key: str | None) -> list[str]:
        called.append((name, getattr(entry, "base_url", ""), api_key))
        return []

    monkeypatch.setattr(secret_store, "load_secrets", dict)

    def key(*_args: object, **_kwargs: object) -> str:
        return "sk-test"

    monkeypatch.setattr(secret_store, "resolve_api_key", key)
    monkeypatch.setattr(cache, "list_models", models)
    entry: dict[str, object] = {"backend": "anthropic"}
    if not listed:
        entry["price_list_fallback"] = ""
    cfg = _cfg("claude-opus-5", {"anthropic": entry})
    assert session_setup.check_provider_keys(cfg) is None
    own = ("anthropic", "https://api.anthropic.com/v1", "sk-test")
    public = ("openrouter.ai", "https://openrouter.ai/api/v1", None)
    assert called == ([own, public] if listed else [own])


def test_a_reviewer_provider_is_key_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    """A reviewer pinning a provider and model gets key preflight too.

    Without it the run starts, mutates state, and dies only when the reviewer is constructed.
    """

    def _no_key(*_a: object, **_k: object) -> str:
        return ""

    monkeypatch.setattr(secret_store, "load_secrets", dict)
    monkeypatch.setattr(secret_store, "resolve_api_key", _no_key)
    cfg = config_model.Config.model_validate(
        {
            "providers": {
                "main": {"backend": "anthropic", "auth_style": "none"},
                "judgep": {"backend": "anthropic", "api_key_env": "JUDGE_KEY"},
            },
            "models": {
                "worker": {"model": "main/m"},
                "reviewer": {"model": "main/m"},
            },
            "review": {"reviewers": [{"focus": "security", "model": "judgep/judge-1"}]},
        }
    )
    err = session_setup.check_provider_keys(cfg)
    assert err is not None and "judgep" in err


def test_a_keyless_provider_can_price_its_own_route_on_first_use(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A keyless endpoint with a rate refuses the zero USD cap even on a cold cache."""
    from agent6.app import preflight
    from tests import price_env

    cfg = config_model.Config.model_validate(
        {
            "providers": {"local": {"backend": "openai", "base_url": "http://localhost:1"}},
            "models": {"worker": {"model": "local/m"}},
            "budget": {"max_usd": 0},
        }
    )
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(secret_store, "load_secrets", dict)

    def no_key(*_args: object, **_kwargs: object) -> None:
        return None

    def listing(name: str, entry: provider_config.ProviderEntry, key: str | None) -> list[str]:
        assert key is None
        price_env.write({"m": [1.0, 2.0]}, name=name, entry=entry)
        return ["m"]

    monkeypatch.setattr(secret_store, "resolve_api_key", no_key)
    monkeypatch.setattr(cache, "list_models", listing)
    assert session_setup.check_provider_keys(cfg) is None
    err = preflight.budget_preflight(cfg)
    assert err is not None and "'local/m' (worker) is priced" in err


def test_a_reviewer_naming_an_absent_provider_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(secret_store, "load_secrets", dict)
    with pytest.raises(pydantic.ValidationError, match="ghost"):
        config_model.Config.model_validate(
            {
                "providers": {"main": {"backend": "anthropic", "auth_style": "none"}},
                "models": {"worker": {"model": "main/m"}},
                "review": {"reviewers": [{"focus": "security", "model": "ghost/judge-1"}]},
            }
        )


def test_machine_state_pins_ride_the_same_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Machine state pins ride the same preflight.

    The machine call site passes per-state provider pins as extras; an absent pinned provider
    refuses before any state runs.
    """
    monkeypatch.setattr(secret_store, "load_secrets", dict)
    cfg = config_model.Config.model_validate(
        {
            "providers": {"main": {"backend": "anthropic", "auth_style": "none"}},
            "models": {"worker": {"model": "main/m"}},
        }
    )
    err = session_setup.check_provider_keys(cfg, extra_providers=["pinned-ghost"])
    assert err is not None and "pinned-ghost" in err
    assert session_setup.check_provider_keys(cfg) is None


def test_budget_preflight_prices_a_reviewer_pinned_model() -> None:
    """A reviewer's pinned model joins the reachable set.

    With unmetered calls refused, an unpriced reviewer model refuses up front instead of mid-review.
    """
    from agent6.app import preflight

    cfg = config_model.Config.model_validate(
        {
            "providers": {"main": {"backend": "anthropic", "auth_style": "none"}},
            "models": {"worker": {"model": "main/claude-opus-5"}},
            "review": {"reviewers": [{"focus": "security", "model": "main/very-unpriced-model"}]},
            "budget": {"max_tokens_fallback": 0},
        }
    )
    err = preflight.budget_preflight(cfg)
    assert err is not None and "very-unpriced-model" in err


def test_chatgpt_provider_without_sign_in_is_refused_statically(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """A chatgpt provider without a sign-in is refused statically.

    A routed chatgpt provider with no stored OAuth sign-in fails the preflight (naming `agent6
    connect chatgpt`), not mid-setup after state exists; with tokens stored it passes without any
    key lookup.
    """
    from agent6.config import provider_config
    from agent6.providers import oauth, oauth_protocol

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    cfg = _cfg("gpt-5-codex", {"chatgpt": {"backend": "chatgpt"}})
    err = session_setup.check_provider_keys(cfg)
    assert err is not None and "agent6 connect chatgpt" in err

    secret_store.save_oauth_grant(
        "chatgpt",
        oauth.stored_grant_for(
            oauth_protocol.TokenGrant("AT", "RT", 3600),
            provider_config.ChatGPTProviderEntry(backend="chatgpt"),
            now=0,
        ),
    )
    listed: list[str] = []

    def fake_list(name: str, *_a: object, **_k: object) -> list[str]:
        listed.append(name)
        return []

    monkeypatch.setattr(cache, "list_models", fake_list)
    assert session_setup.check_provider_keys(cfg) is None
    assert listed == ["chatgpt"]  # the signed-in path refreshes the listing


def test_budget_notices_name_every_configured_role(capsys: pytest.CaptureFixture[str]) -> None:
    """A plan-mode notice identifies worker and planner routes instead of implying the driver."""
    from agent6.app import preflight

    cfg = config_model.Config.model_validate(
        {
            "providers": {"chatgpt": {"backend": "chatgpt"}, "local": {"backend": "openai"}},
            "models": {
                "worker": {"model": "chatgpt/plan-model"},
                "planner": {"model": "chatgpt/plan-model"},
                "reviewer": {"model": "local/unpriced-model"},
            },
        }
    )
    assert preflight.budget_preflight(cfg) is None
    notices = capsys.readouterr().err
    assert "'plan-model' (planner, worker) draws on a subscription plan" in notices
    assert "'local/unpriced-model' (reviewer) has no price data" in notices


@pytest.mark.parametrize(
    ("flags", "named"),
    [
        ([], "'stub/m' (default) has"),
        (["--model", "stub/m"], "'stub/m' (default) has"),
        (["--model", "stub/own"], "'stub/m' (default), 'stub/own' (worker) have"),
    ],
)
def test_a_start_and_its_resume_name_the_same_roles(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    named: str,
) -> None:
    """A resume sets the recorded route on `worker`, and named it beside the start's `default`."""
    with launch_env.scripted_provider() as (url, _calls):
        test_ask_followup._prepare(tmp_path, monkeypatch, url)
        test_ask_followup._commit_the_notes(tmp_path / "work")
        for command in (
            ["run", *flags, "--session-id", "priced-AAAAAA", "look around"],
            ["resume", "priced-AAAAAA", "--steer", "look again"],
        ):
            assert entry.cli_main(command) == 0
            err = capsys.readouterr().err
            (note,) = [line for line in err.splitlines() if "no price data" in line]
            assert note.startswith(f"[agent6] {named} no price data."), command


def test_plan_metered_routes_skip_the_fallback_note(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A model routed through a ChatGPT plan is percent-metered.

    The unpriced-fallback note must not claim the token ledger bounds it, and max_plan_points = 0
    refuses it up front like the sibling zeros.
    """
    from agent6.app import preflight

    cfg = _cfg("gpt-5.6-sol", {"chatgpt": {"backend": "chatgpt"}})
    announced: set[kinds.ModelRoute] = set()
    assert preflight.budget_preflight(cfg, announced_plans=announced) is None
    out = capsys.readouterr().err
    assert "fallback tokens" not in out
    assert "draws on a subscription plan" in out
    assert "Observed credit declines count toward max_usd" in out

    # The cap still applies to a route whose note the operator has seen.
    refused = cfg.with_budget_overrides(max_plan_points=0)
    err = preflight.budget_preflight(refused, announced_plans=announced)
    assert err is not None and "the plan cap is 0" in err
    # The flag or the key may have set it: the remedy names both.
    assert "Raise --max-plan-points or [budget].max_plan_points" in err


def test_a_plan_cap_under_three_points_is_flagged_at_run_start(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A plan cap under three points is flagged at run start.

    The plan meter reports whole percents, so a cap of 1 or 2 points can end the run on its first
    tick; the run-start note says so, and only then.
    """
    from agent6.app import preflight

    def _with_cap(cap: float) -> str:
        cfg = config_model.Config.model_validate(
            {
                "providers": {"chatgpt": {"backend": "chatgpt"}},
                "models": {"worker": {"model": "chatgpt/gpt-5.6-sol"}},
                "budget": {"max_plan_points": cap},
            }
        )
        assert preflight.budget_preflight(cfg) is None
        return capsys.readouterr().err

    one = _with_cap(1)
    assert "max_plan_points 1 point per run" in one
    assert "whole percents" in one
    assert "whole percents" in _with_cap(2.5)
    assert "whole percents" not in _with_cap(3)
    assert "whole percents" not in _with_cap(-1)


def _signed_in(binary: str, *, timeout_s: float = 20.0) -> str | None:
    return None


def test_claude_code_routes_are_plan_metered(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A model routed through a claude_code provider is percent-metered like a chatgpt one.

    The plan note, the max_plan_points = 0 refusal, and no OpenRouter catalog refresh for its bare
    claude-* id (an authoritative $0 needs no price).
    """
    from agent6.app import preflight

    cfg = _cfg("claude-haiku-4-5", {"claude": {"backend": "claude_code"}})
    assert preflight.budget_preflight(cfg) is None
    out = capsys.readouterr().err
    assert "fallback tokens" not in out
    assert "'claude-haiku-4-5' (worker) draws on a subscription plan" in out

    refused = config_model.Config.model_validate(
        {
            "providers": {"claude": {"backend": "claude_code"}},
            "models": {"worker": {"model": "claude/claude-haiku-4-5"}},
            "budget": {"max_plan_points": 0},
        }
    )
    err = preflight.budget_preflight(refused)
    assert err is not None and "the plan cap is 0" in err and "claude-haiku-4-5" in err

    called: list[bool] = []

    def listed(*_args: object) -> list[str]:
        called.append(True)
        return []

    monkeypatch.setattr(cache, "list_models", listed)
    monkeypatch.setattr(secret_store, "load_secrets", dict)
    # The sign-in probe is the next test's subject; here the binary need not exist.
    monkeypatch.setattr(providers_claude_code, "login_status", _signed_in)
    assert session_setup.check_provider_keys(cfg) is None
    assert called == []


def test_claude_code_route_needs_a_signed_in_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    """A routed claude_code provider is preflighted with `login_status`.

    A signed-out binary refuses statically, naming the provider block, before any state exists; a
    signed-in one passes with no key lookup.
    """

    def signed_out(binary: str) -> str | None:
        return f"{binary} says: run `claude auth login`"

    def signed_in(binary: str) -> str | None:
        return None

    monkeypatch.setattr(secret_store, "load_secrets", dict)
    monkeypatch.setattr(providers_claude_code, "login_status", signed_out)
    cfg = _cfg("claude-haiku-4-5", {"claude": {"backend": "claude_code", "binary": "/opt/cc"}})
    err = session_setup.check_provider_keys(cfg)
    assert err is not None and "[providers.claude]" in err and "/opt/cc says" in err
    monkeypatch.setattr(providers_claude_code, "login_status", signed_in)
    assert session_setup.check_provider_keys(cfg) is None


def test_machine_pins_carry_their_provider_into_the_notes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A per-state (provider, model) pin routes the note correctly.

    A chatgpt-pinned model is plan-metered, never 'bounded by fallback tokens' (the pin's provider
    was dropped and the note lied).
    """
    from agent6.app import preflight

    cfg = _cfg(
        "anthropic-model",
        {"anthropic": {"backend": "anthropic"}, "chatgpt": {"backend": "chatgpt"}},
    )
    assert preflight.budget_preflight(cfg, routes=[("chatgpt", "gpt-5.6-sol")]) is None
    err = capsys.readouterr().err
    assert "'gpt-5.6-sol' draws on a subscription plan" in err
    assert "gpt-5.6-sol' ha" not in err.replace("draws on", "")  # not in the fallback note


def test_budget_preflight_prices_a_route_from_its_own_card(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """The preflight priced with no provider while the budget priced with the route's.

    A model only another provider's card listed passed the preflight and then ran unmetered.
    """
    import json

    from agent6.app import preflight

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    cards = tmp_path / "agent6" / "models"
    cards.mkdir(parents=True)
    for name, pricing in (
        ("gateway", {"other/model": [0.1, 0.2]}),
        ("openrouter", {"x/model": [0.3, 0.6]}),
    ):
        (cards / f"{name}.json").write_text(
            json.dumps({"models": list(pricing), "pricing": pricing}), encoding="utf-8"
        )
    cfg = config_model.Config.model_validate(
        {
            "providers": {
                "gateway": {
                    "backend": "openai",
                    "auth_style": "none",
                    "base_url": "https://gw.example/v1",
                }
            },
            "models": {"worker": {"model": "gateway/x/model"}},
            "budget": {"max_tokens_fallback": 0},
        }
    )
    err = preflight.budget_preflight(cfg)
    assert err is not None and "x/model" in err


def test_an_unrelated_listing_cannot_refuse_a_local_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A local model stays on fallback tokens even if a paid gateway lists its exact id."""
    from agent6 import kinds
    from agent6.app import preflight

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    cfg = config_model.Config.model_validate(
        {
            "providers": {
                "local": {"backend": "openai", "base_url": "http://localhost:1"},
                "gateway": {"backend": "openai", "base_url": "https://gateway.example/v1"},
            },
            "models": {"worker": {"model": "local/x/model"}},
            "budget": {"max_usd": 0, "max_tokens_fallback": 10},
        }
    )
    from tests import price_env

    price_env.write({"x/model": [1.0, 2.0]}, name="gateway", entry=cfg.providers["gateway"])
    assert preflight.budget_preflight(cfg) is None
    tracker = session_setup.budget_tracker(cfg)
    tracker.record(
        route=kinds.ModelRoute("local", "x/model"),
        input_tokens=6,
        output_tokens=3,
        cache_read_tokens=0,
        cache_write_tokens=0,
    )
    assert tracker.estimate_usd() == (0.0, True)
    assert tracker.available().tokens == 1
    tracker.check()


@pytest.mark.parametrize("fetched", [True, False])
def test_an_unpriced_model_warns_once_even_with_zero_usd(
    fetched: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    from agent6.app import preflight
    from tests import price_env

    if fetched:
        price_env.write_list({"other/model": [1.0, 2.0]}, url=provider_config.DEFAULT_PRICE_LIST)
    cfg = config_model.Config.model_validate(
        {
            "providers": {"paid": {"backend": "openai"}},
            "models": {"worker": {"model": "paid/m"}, "planner": {"model": "paid/m"}},
            "budget": {"max_usd": 0},
        }
    )
    assert preflight.budget_preflight(cfg) is None
    text = capsys.readouterr().err
    assert text.count("no price data") == 1
    assert f"providers.paid.price_list_fallback = {provider_config.DEFAULT_PRICE_LIST!r}" in text
    assert ("no matching price" if fetched else "the list could not be read") in text
    assert "fallback tokens" in text
    assert "Reported costs count toward max_usd" in text
