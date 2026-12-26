# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Local credential state and free live checks for `agent6 connect --status`."""

from __future__ import annotations

import os
import pathlib
import time
from typing import Any
from urllib import parse

import httpx2

from agent6 import json_input, json_shape
from agent6.app.session import setup as session_setup
from agent6.config import layer, provider_config, secret_store, validation
from agent6.models import cache
from agent6.providers import chatgpt, claude_code, oauth, provider_types, token_command, transport
from agent6.ui.cli import common, connect_mcp
from agent6.viewmodel import format

_LIVE_TIMEOUT_S = 7.0


def credential_status(
    name: str, entry: provider_config.ProviderEntry, secrets: dict[str, Any]
) -> tuple[str, str]:
    """Return the credential source and local state without using the credential."""
    if isinstance(entry, provider_config.ClaudeCodeProviderEntry) or entry.auth_style == "none":
        return "none", "ok"
    if isinstance(entry, provider_config.ChatGPTProviderEntry) or entry.oauth is not None:
        source = (
            "ChatGPT sign-in"
            if isinstance(entry, provider_config.ChatGPTProviderEntry)
            else parse.urlsplit(oauth.profile_for(entry).issuer).netloc
        )
        try:
            grant = oauth.load_bound_grant(name, entry, secrets=secrets)
        except oauth.BoundGrantError as exc:
            return source, exc.cause
        remaining = None if grant.expires_at is None else grant.expires_at - time.time()
        expired = remaining is not None and remaining <= 0
        state = "expired" if expired and not grant.refresh_token else "ok"
        if grant.account_id:
            state += f" {grant.account_id}"
        if expired and grant.refresh_token:
            state += " refreshes on use"
        elif remaining is not None and not expired:
            state += f" expires in {format.duration_words(remaining)}"
        return source, state
    if entry.token_command:
        return "token command", "ok"
    key = secret_store.resolve_api_key(name, entry.api_key_env, secrets=secrets)
    source = entry.api_key_env or "secrets.toml"
    if key and not (entry.api_key_env and os.environ.get(entry.api_key_env, "").strip()):
        source = "secrets.toml"
    if session_setup.key_refusal(name, entry, key) is not None:
        return source, "key unset"
    return source if key else "none", "ok"


def _live_status(
    name: str, entry: provider_config.ProviderEntry, secrets: dict[str, Any], state: str
) -> str:
    """Return a free check's result; a sign-in's bearer is renewed as a run renews it."""  # noqa: DOC501  # the 401 re-raise is caught below
    if state.split(" ", 1)[0] != "ok":
        return f"skipped: {state}"
    try:
        if isinstance(entry, provider_config.ClaudeCodeProviderEntry):
            refusal = claude_code.login_status(entry.binary, timeout_s=_LIVE_TIMEOUT_S)
            live = f"refused: {' '.join(refusal.split())[:200]}" if refusal else "verified"
        elif entry.deployment != "direct":
            live = "skipped: no /models listing for this deployment"
        elif isinstance(entry, provider_config.ChatGPTProviderEntry) or entry.oauth:
            # The run's own renewal under the lock beside secrets.toml: a stale bearer
            # refreshes first, and a 401 rotates it once more.
            credential = oauth.OAuthCredential(name, entry)
            bearer = credential.token()
            try:
                cache._fetch(name, entry, None, _LIVE_TIMEOUT_S, refresh=False)
            except httpx2.HTTPStatusError as exc:
                if not credential.invalidate(exc.response.status_code, bearer):
                    raise
                credential.token()
                cache._fetch(name, entry, None, _LIVE_TIMEOUT_S, refresh=False)
            live = "verified"
        elif entry.auth_style == "none":
            cache._fetch(name, entry, None, _LIVE_TIMEOUT_S, refresh=False)
            live = "verified"
        else:
            key = (
                token_command.CommandToken(
                    entry.token_command, run_timeout_s=_LIVE_TIMEOUT_S
                ).token()
                if entry.token_command
                else secret_store.resolve_api_key(name, entry.api_key_env, secrets=secrets)
            )
            result = cache.probe_provider_key(entry, key or "", timeout_s=_LIVE_TIMEOUT_S)
            label = {
                "ok": "verified",
                "auth_failed": "refused",
                "unreachable": "unreachable",
                "unsupported": "skipped",
            }[result.status]
            if result.detail.startswith("HTTP "):
                label = "refused"
            detail = " ".join(result.detail.split())[:200] or "request failed"
            live = label if result.status == "ok" else f"{label}: {detail}"
    except httpx2.HTTPStatusError as exc:
        live = f"refused: HTTP {exc.response.status_code}"
    except (httpx2.HTTPError, OSError, ValueError) as exc:
        live = f"unreachable: {' '.join(str(exc).split())[:200] or type(exc).__name__}"
    except (provider_types.ProviderError, secret_store.SecretsError) as exc:
        # A sign-in's renewal carries a network failure as the error's cause.
        reached = not isinstance(exc.__cause__, httpx2.HTTPError | OSError)
        live = f"{'refused' if reached else 'unreachable'}: {' '.join(str(exc).split())[:200]}"
    return live


def _plan_status(name: str, entry: provider_config.ProviderEntry, live: str) -> str:
    """Return the subscription account's plan reading from a free `/usage` read.

    Args:
        name: The provider's config name.
        entry: The provider entry.
        live: The live check's result; the read follows a verified one.

    Returns:
        The percent and reset as `plan_readout` words them; `unread: <why>` when the
        backend did not answer; "" for a backend with no free reading or a sign-in the
        live check did not verify (the live column says why).
    """
    if not isinstance(entry, provider_config.ChatGPTProviderEntry) or live != "verified":
        return ""
    try:
        resp = transport.http_request(
            "GET",
            f"{entry.base_url.rstrip('/')}/usage",
            headers=cache.chatgpt_headers(name, entry, "usage"),
            timeout=_LIVE_TIMEOUT_S,
        )
        if resp.status_code != 200:
            return f"unread: HTTP {resp.status_code}"
        body = json_input.loads(resp.content)
    except (httpx2.HTTPError, OSError, ValueError, provider_types.ProviderError) as exc:
        return f"unread: {' '.join(str(exc).split())[:200] or type(exc).__name__}"
    plan = chatgpt.plan_usage_from_usage_body(body) if json_shape.is_object(body) else None
    if plan is None:
        return "unread: no window in the answer"
    return format.plan_readout(plan.used_percent, plan.resets_at, now=time.time())


def show(provider: str, config_paths: tuple[pathlib.Path, ...]) -> int:
    """Print configured providers, local state and live checks.

    With no provider named, a row `mcp.<name>` follows for each `url` MCP server with a
    stored sign-in, by name.

    Args:
        provider: A single configured name; empty lists all entries by name.
        config_paths: Explicit config overlays.

    Returns:
        2 when the named provider is not configured; else 0, including when a credential or
        the config cannot be read.
    """
    try:
        cfg = layer.load_effective(pathlib.Path.cwd(), config_paths).config
        if provider and provider not in cfg.providers:
            common.error(f"provider {provider!r} is not configured.")
            return 2
        secrets = secret_store.load_secrets()
    except (validation.ConfigError, secret_store.SecretsError) as exc:
        common.error(str(exc))
    else:
        rows = [("name", "backend", "authentication", "state", "live", "plan")]
        for name, entry in sorted(cfg.providers.items(), key=lambda item: item[0]):
            if not provider or name == provider:
                source, state = credential_status(name, entry, secrets)
                live = _live_status(name, entry, secrets, state)
                plan = _plan_status(name, entry, live)
                rows.append((name, entry.backend, source, state, live, plan))
        rows.extend([] if provider else connect_mcp.status_rows(cfg))
        if len(rows) == 1:
            print("no providers configured. Set one up with `agent6 connect <provider>`.")
            return 0
        widths = [max(len(row[i]) for row in rows) for i in range(5)]
        for name, backend, source, state, live, plan in rows:
            print(
                f"{name:<{widths[0]}}  {backend:<{widths[1]}}  {source:<{widths[2]}}"
                f"  {state:<{widths[3]}}  {live:<{widths[4]}}  {plan}".rstrip()
            )
    return 0
