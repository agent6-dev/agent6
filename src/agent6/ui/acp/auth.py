# SPDX-License-Identifier: Apache-2.0
"""Check local readiness or sign out the default model's provider."""

from __future__ import annotations

import dataclasses
import pathlib
import time
from typing import Literal

from agent6.app.session import setup as session_setup
from agent6.config import layer, provider_config, secret_store, validation
from agent6.config import model as config_model
from agent6.providers import logout, oauth
from agent6.ui.acp import rpc

_REMOVAL_ERROR = "Cannot remove the saved credentials from secrets.toml."


@dataclasses.dataclass(frozen=True, slots=True)
class Status:
    """Report local readiness without disclosing credentials.

    Attributes:
        state: The ACP authentication state.
        refusal: Why setup cannot proceed, empty when ready.
    """

    state: Literal["authenticated", "unauthenticated", "not_required", "unknown"]
    refusal: str = ""

    def require_ready(self) -> None:
        """Refuse a request that needs the default model's credentials.

        Raises:
            RpcError: The default is not ready.
        """
        if self.refusal:
            raise rpc.RpcError(rpc.AUTH_REQUIRED, self.refusal)


def status(cwd: pathlib.Path, config_paths: tuple[pathlib.Path, ...]) -> Status:
    """Return the directory's readiness from a fresh read of config and credentials."""
    try:
        cfg = layer.load_effective(cwd, config_paths).config
    except validation.ConfigError:
        return Status("unknown", _config_error(config_paths))
    return for_config(cfg)


def _config_error(config_paths: tuple[pathlib.Path, ...]) -> str:
    return f"Cannot read the config. Run `{validation.check_command(config_paths)}`."


def _default(cfg: config_model.Config) -> tuple[str, provider_config.ProviderEntry] | Status:
    """Return the default provider or a refusal, without requiring a credential."""
    route = cfg.models.resolve("default")
    if route is None:
        return Status("unauthenticated", "No default model. Run `agent6 model default`.")
    name = route.provider
    entry = cfg.providers.get(name)
    if entry is None:
        return Status("unauthenticated", f"No provider {name!r}. Run `agent6 connect`.")
    return name, entry


def sign_out(cwd: pathlib.Path, config_paths: tuple[pathlib.Path, ...]) -> None:
    """Sign out the launch default without sending store or issuer diagnostics to the editor.

    Args:
        cwd: The launch directory, not a session's working directory.
        config_paths: Config overlays from the launch command.

    Raises:
        RpcError: The provider cannot be resolved or its credentials cannot be removed.
    """
    try:
        target = _default(layer.load_effective(cwd, config_paths).config)
    except validation.ConfigError as exc:
        raise rpc.RpcError(rpc.INTERNAL_ERROR, _config_error(config_paths)) from exc
    if isinstance(target, Status):
        raise rpc.RpcError(rpc.INTERNAL_ERROR, target.refusal)
    try:
        result = logout.provider(*target)
    except (secret_store.SecretsError, OSError) as exc:
        raise rpc.RpcError(rpc.INTERNAL_ERROR, _REMOVAL_ERROR) from exc
    except Exception as exc:  # The RPC fallback quotes exceptions, which can contain secrets.
        raise rpc.RpcError(rpc.INTERNAL_ERROR, "Provider sign-out failed.") from exc
    if result.state == "external":
        raise rpc.RpcError(rpc.INTERNAL_ERROR, result.error)
    if result.state == "failed":
        raise rpc.RpcError(rpc.INTERNAL_ERROR, _REMOVAL_ERROR)


def for_config(cfg: config_model.Config) -> Status:
    """Return the default model's readiness for the config the request loaded."""
    target = _default(cfg)
    if isinstance(target, Status):
        return target
    name, entry = target
    try:
        ready = _credential(name, entry)
    except secret_store.SecretsError:
        return Status("unknown", "Cannot read secrets.toml. Run `agent6 connect --status`.")
    if not ready:
        return Status(
            "unauthenticated", f"No usable credential for {name!r}. Run `agent6 connect`."
        )
    return Status(ready)


def _credential(  # noqa: PLR0911  # one return per readiness outcome
    name: str, entry: provider_config.ProviderEntry
) -> Literal["authenticated", "not_required"] | None:
    if isinstance(entry, provider_config.ClaudeCodeProviderEntry):
        return "authenticated"
    if entry.auth_style == "none":
        return "not_required"
    if isinstance(entry, provider_config.ChatGPTProviderEntry) or entry.oauth is not None:
        try:
            grant = oauth.load_bound_grant(name, entry)
        except oauth.BoundGrantError:
            return None
        needs_account = (
            isinstance(entry, provider_config.ChatGPTProviderEntry) and not grant.account_id
        )
        expired = grant.expires_at is not None and grant.expires_at <= time.time()
        if needs_account or (expired and not grant.refresh_token):
            return None
    elif not entry.token_command:
        key = secret_store.resolve_api_key(name, entry.api_key_env)
        if session_setup.key_refusal(name, entry, key) is not None:
            return None
        if not key:
            return "not_required"  # an endpoint that takes no key, which a run starts
    return "authenticated"
