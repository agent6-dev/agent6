# SPDX-License-Identifier: Apache-2.0
"""Remove one provider's saved credentials without changing its settings."""

from __future__ import annotations

import dataclasses
from typing import Literal

from agent6.config import provider_config, secret_store
from agent6.providers import oauth, oauth_protocol, provider_types, request_headers


@dataclasses.dataclass(frozen=True, slots=True)
class Result:
    """Keep the issuer's answer even when the local rewrite fails.

    Attributes:
        state: The local outcome. An external login belongs to another program.
        revoked_at: The endpoint that accepted revocation, empty otherwise.
        warning: Why revocation failed or was skipped, for the terminal only.
        error: The reason for refusing sign-out or failing to remove the credentials.
    """

    state: Literal["removed", "absent", "external", "failed"]
    revoked_at: str = ""
    warning: str = ""
    error: str = ""


def provider(
    name: str, entry: provider_config.ProviderEntry | None, *, fallback_backend: str = ""
) -> Result:
    """Try issuer revocation first, then remove the local entry even if revocation failed.

    Args:
        name: The provider key in the secrets file.
        entry: Its effective settings, or None for local removal without a config.
        fallback_backend: The CLI's block or template backend when the entry cannot load.

    Returns:
        The local outcome and any revocation details.
    """
    backend = entry.backend if entry is not None else fallback_backend
    if backend == "claude_code":
        return Result(
            "external",
            error="agent6 stores no Claude Code credentials; `claude auth logout` signs out.",
        )
    revoked_at, warning = _revoke(name, entry)
    try:
        removed = secret_store.delete_provider_secrets(name)
    except secret_store.SecretsError as exc:
        return Result("failed", revoked_at, warning, str(exc))
    return Result("removed" if removed else "absent", revoked_at, warning)


def _revoke(name: str, entry: provider_config.ProviderEntry | None) -> tuple[str, str]:
    """Return the accepting endpoint and a warning, each empty when absent."""
    if (
        entry is None
        or isinstance(entry, provider_config.ClaudeCodeProviderEntry)
        or (not isinstance(entry, provider_config.ChatGPTProviderEntry) and entry.oauth is None)
    ):
        return "", ""
    # A missing bound grant can also mean a stored entry in an older format.
    secrets = secret_store.load_secrets()
    providers = secrets.get("providers")
    if not isinstance(providers, dict) or name not in providers:
        return "", ""
    try:
        grant = oauth.load_bound_grant(name, entry, secrets=secrets)
    except provider_types.ProviderError as exc:
        return "", f"{exc} Not revoked."
    profile = oauth.profile_for(entry)
    where = profile.revocation_endpoint
    if where is None:
        return "", ""
    err = oauth_protocol.revoke_tokens(
        where,
        profile.client_id,
        access_token=grant.access_token,
        refresh_token=grant.refresh_token,
        encoding=profile.revocation_encoding,
        headers=request_headers.HeaderSet.from_config(entry.extra_headers).renderer("oauth"),
    )
    if err is not None:
        return "", f"revocation failed ({err}); removing the local grant anyway."
    return where, ""
