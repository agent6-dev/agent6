# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Store a `url` MCP server's sign-in in `secrets.toml`, under `[mcp.servers.<name>]`.

The sign-in shares the provider credentials' file, lock and guards (`secret_store`): 0600 and
owner-only, out of `config show`, out of transcripts and hidden from a `full` jail. An entry
carries no version: one that does not parse names its field, and a new sign-in replaces it.
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
from collections.abc import Mapping
from typing import Any, Literal

from agent6 import json_shape, paths
from agent6.config import io, secret_store, validation


@dataclasses.dataclass(frozen=True, slots=True)
class SignIn:
    """One `url` MCP server's sign-in, stored field for field.

    Attributes:
        binding: The fingerprint of the server settings the sign-in was made under.
        issuer: The sign-in service's issuer, from its validated metadata.
        token_endpoint: Where a refresh goes: the one sign-in address a run dials.
        revocation_endpoint: Where a sign-out revokes the grant; "" when the service names none.
        iss_supported: The service's metadata promised `iss` in every callback.
        resource: The `resource` value sent on every token request: the server's own.
        client_id: The registration in use.
        client_secret: The registration's secret; "" for a public client.
        client_auth: How the client proves itself at the token endpoint.
        access_token: The bearer the server takes.
        refresh_token: The refresh token; "" when the service gave none.
        issued_at: When the grant was issued, as Unix time.
        expires_at: When the access token expires; None when the service named no expiry.
        scope: The scopes granted, space-separated; "" when the service named none.
        scope_wanted: The scopes the server has asked for since, the granted ones included;
            "" when it asked for none.
    """

    binding: str
    issuer: str
    token_endpoint: str
    revocation_endpoint: str
    iss_supported: bool
    resource: str
    client_id: str
    client_secret: str = dataclasses.field(repr=False)
    client_auth: Literal["none", "basic", "form"]
    access_token: str = dataclasses.field(repr=False)
    refresh_token: str = dataclasses.field(repr=False)
    issued_at: float
    expires_at: float | None
    scope: str
    scope_wanted: str

    def __post_init__(self) -> None:
        """Refuse a sign-in no request could be made from.

        Raises:
            ValueError: A required field is empty, the client authentication is unknown or
                does not match the secret, or a time is not a finite number; the message names
                the field, never a value.
        """
        for name in (
            "binding",
            "issuer",
            "token_endpoint",
            "resource",
            "client_id",
            "access_token",
        ):
            if not getattr(self, name):
                raise ValueError(f"`{name}` is empty")
        if self.client_auth not in ("none", "basic", "form"):
            raise ValueError("`client_auth` is not none, basic or form")
        if (self.client_auth == "none") == bool(self.client_secret):
            raise ValueError(f"`client_secret` does not match `client_auth = {self.client_auth}`")
        if not math.isfinite(self.issued_at):
            raise ValueError("`issued_at` is not a finite number")
        if self.expires_at is not None and not math.isfinite(self.expires_at):
            raise ValueError("`expires_at` is not a finite number")


_FIELDS = tuple(field.name for field in dataclasses.fields(SignIn))


def _private_tables(entry: object) -> dict[str, object]:
    """Return the fields that survive a sign-in or sign-out, even when malformed."""
    if not json_shape.is_object(entry):
        return {}
    return {k: entry[k] for k in secret_store.MCP_TABLES if k in entry}


def save(name: str, sign_in: SignIn, *, user: paths.RealUser | None = None) -> pathlib.Path:
    """Replace a server's sign-in fields under the secrets lock.

    Args:
        name: The server's name under `mcp.servers`.
        sign_in: The sign-in to store.
        user: The operator; None resolves the effective one.

    Returns:
        The secrets file's path.
    """
    user = user or paths.effective_user()
    entry: dict[str, object] = {}
    for field in _FIELDS:
        value = getattr(sign_in, field)
        if isinstance(value, float):
            entry[field] = repr(value)
        elif value is not None:
            entry[field] = value
    with secret_store.writing_secrets(user) as data:
        mcp = data.get("mcp")
        mcp = mcp if json_shape.is_object(mcp) else {}
        servers = mcp.get("servers")
        servers = servers if json_shape.is_object(servers) else {}
        entry.update(_private_tables(servers.get(name)))
        servers[name] = entry
        data["mcp"] = {**mcp, "servers": servers}
    return paths.secrets_path(user)


def load(
    name: str,
    *,
    secrets: Mapping[str, object] | None = None,
    user: paths.RealUser | None = None,
) -> SignIn | None:
    """Return a server's stored sign-in, or None when there is none.

    Args:
        name: The server's name under `mcp.servers`.
        secrets: The loaded secrets; None loads the operator's.
        user: The operator; None resolves the effective one.

    Returns:
        The sign-in; None when the file holds no sign-in for the server.

    Raises:
        SecretsError: The file refuses to be read, or the entry does not parse; the message
            names the table and the field.
    """
    data = secrets if secrets is not None else secret_store.load_secrets(user)
    mcp = data.get("mcp")
    servers = mcp.get("servers") if validation.is_input_dict(mcp) else None
    entry = servers.get(name) if validation.is_input_dict(servers) else None
    if entry is None or (entry and entry == _private_tables(entry)):
        return None
    try:
        return _parse(entry)
    except ValueError as exc:
        where = f"[mcp.servers.{io.toml_key(name)}] in {paths.secrets_path(user)}"
        raise secret_store.SecretsError(f"{where} does not parse: {exc}") from exc


def _read_field(field: str, value: object) -> str | bool | float:
    if field == "iss_supported":
        if not isinstance(value, bool):
            raise ValueError(f"`{field}` has the wrong type")
        return value
    if not isinstance(value, str):
        raise ValueError(f"`{field}` has the wrong type")
    if field not in ("issued_at", "expires_at"):
        return value
    try:
        return float(value)
    except ValueError:
        raise ValueError(f"`{field}` is not a number") from None


def _parse(entry: object) -> SignIn:
    """Return the sign-in a stored entry holds; every field but `expires_at` is required.

    Args:
        entry: The parsed `[mcp.servers.<name>]` table.

    Returns:
        The sign-in.

    Raises:
        ValueError: The entry is not a table, lacks a field, has an unknown one, or holds a
            value of the wrong type or out of range; the message names the field, never a value.
    """
    if not json_shape.is_object(entry):
        raise ValueError("it is not a table")
    unknown = sorted(entry.keys() - _FIELDS - set(secret_store.MCP_TABLES))
    if unknown:
        raise ValueError(f"`{unknown[0]}` is not a sign-in field")
    values: dict[str, Any] = {"expires_at": None}
    for field in _FIELDS:
        if field not in entry:
            if field == "expires_at":
                continue
            raise ValueError(f"`{field}` is missing")
        values[field] = _read_field(field, entry[field])
    return SignIn(**values)


def delete(name: str, *, remove_server: bool = False, user: paths.RealUser | None = None) -> bool:
    """Remove a server's sign-in under the secrets lock.

    Args:
        name: The server's name under `mcp.servers`.
        remove_server: Delete the entire record, including the environment and headers.
        user: The operator; None resolves the effective one.

    Returns:
        True when it existed.

    Raises:
        SecretsError: The lock beside the file could not be taken, or the file refuses to be read.
    """
    user = user or paths.effective_user()
    if not paths.secrets_path(user).exists():
        return False  # before the lock, whose parent walk would create the config dir
    with secret_store.writing_secrets(user) as data:
        mcp = data.get("mcp")
        servers = mcp.get("servers") if json_shape.is_object(mcp) else None
        if not json_shape.is_object(servers) or name not in servers:
            return False
        entry = servers[name]
        if not remove_server and (tables := _private_tables(entry)):
            if entry == tables:
                return False
            servers[name] = tables
        else:
            del servers[name]
    return True
