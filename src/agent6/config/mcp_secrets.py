"""Store a configured MCP server's environment or HTTP headers in `secrets.toml`."""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Callable, Mapping
from typing import Literal

from agent6 import child_env, json_shape, paths
from agent6.config import io, sandbox_config, secret_store
from agent6.config import model as config_model
from agent6.mcp import headers


@dataclasses.dataclass(frozen=True, slots=True, repr=False)
class Fields:
    """A configured server takes one private table, according to its transport."""

    env: tuple[tuple[str, str], ...] = ()
    headers: tuple[tuple[str, str], ...] = ()


def _environment(cfg: config_model.Config, name: str, raw: object) -> dict[str, str]:
    """Validate the table against this config without quoting any value.

    Args:
        cfg: The effective config.
        name: The server's name.
        raw: The environment table.

    Returns:
        The literal values by variable name.

    Raises:
        SecretsError: The server cannot receive this environment.
    """
    where = f"[mcp.servers.{name}.env] in secrets.toml"
    srv = cfg.mcp.servers.get(name)
    if srv and srv.url:
        raise secret_store.SecretsError(f"{where}: an HTTP server has no environment")
    if not json_shape.is_object(raw):
        raise secret_store.SecretsError(f"{where} must be a table")
    provider_keys = cfg.provider_key_env_names()
    env: dict[str, str] = {}
    for key, value in raw.items():
        if not key or "=" in key or "\0" in key:
            raise secret_store.SecretsError(
                f"{where}: variable names must be nonempty and contain neither '=' nor NUL"
            )
        field = f"{where}: {key!r}"
        if srv and key in srv.pass_env:
            raise secret_store.SecretsError(f"{field} is also in mcp.servers.{name}.pass_env")
        if key in child_env.DESKTOP:
            raise secret_store.SecretsError(f"{field} names a desktop address the jail excludes")
        if key == child_env.WEB_SECRET_ENV or key in provider_keys:
            raise secret_store.SecretsError(f"{field} is reserved for an agent6 credential")
        if not isinstance(value, str) or not value or "\0" in value:
            raise secret_store.SecretsError(f"{field} must be a non-empty string without NUL")
        env[key] = value
    return env


def _headers(cfg: config_model.Config, name: str, raw: object) -> dict[str, str]:
    """Validate a configured server's private HTTP fields without quoting values.

    Args:
        cfg: The effective config.
        name: The server's name.
        raw: The headers table.

    Returns:
        The literal values by header name.

    Raises:
        SecretsError: The server cannot receive these fields.
    """
    where = f"[mcp.servers.{name}.headers] in secrets.toml"
    srv = cfg.mcp.servers.get(name)
    if srv is None:
        raise secret_store.SecretsError(
            f"{where}: no MCP server named {name!r}; set mcp.servers.{name}.url first"
        )
    if not srv.url:
        raise secret_store.SecretsError(f"{where}: only a url server takes HTTP headers")
    if not json_shape.is_object(raw):
        raise secret_store.SecretsError(f"{where} must be a table")
    fields: dict[str, str] = {}
    seen: set[str] = set()
    for key, value in raw.items():
        field = io.render_key(("mcp", "servers", name, "headers", key))
        if not headers.valid_name(key):
            raise secret_store.SecretsError(f"{field}: expected a nonempty HTTP field-name token")
        if key.lower() == "authorization":
            raise secret_store.SecretsError(
                f"{field}: use mcp.servers.{name}.token_env or agent6 connect mcp.{name}"
                " for Authorization"
            )
        if headers.transport_owns(key):
            raise secret_store.SecretsError(f"{field}: the MCP client owns this header")
        if key.lower() in seen:
            raise secret_store.SecretsError(f"{field}: duplicate header name ignoring case")
        if not isinstance(value, str) or not value:
            raise secret_store.SecretsError(f"{field}: expected a nonempty string")
        if not headers.valid_value(value):
            raise secret_store.SecretsError(
                f"{field}: expected printable ASCII without leading or trailing spaces"
            )
        seen.add(key.lower())
        fields[key] = value
    return fields


def load(
    cfg: config_model.Config, name: str, *, secrets: Mapping[str, object] | None = None
) -> Fields:
    """Return only a configured server's stored environment or headers.

    Args:
        cfg: The effective config.
        name: The server's name.
        secrets: The loaded secrets; None reads the file.

    Returns:
        The validated entries, empty when absent.

    Raises:
        SecretsError: The file is unreadable or this server cannot take its entries.
    """
    if name not in cfg.mcp.servers:
        return Fields()
    data = secrets if secrets is not None else secret_store.load_secrets()
    mcp = data.get("mcp")
    servers = mcp.get("servers") if json_shape.is_object(mcp) else None
    entry = servers.get(name) if json_shape.is_object(servers) else None
    if not json_shape.is_object(entry):
        return Fields()
    return Fields(
        env=tuple(_environment(cfg, name, entry["env"]).items()) if "env" in entry else (),
        headers=tuple(_headers(cfg, name, entry["headers"]).items()) if "headers" in entry else (),
    )


def _drop_header(table: dict[str, object], key: str) -> None:
    """Remove every spelling, including duplicates from a hand edit."""
    for previous in tuple(table):
        if previous.lower() == key.lower():
            del table[previous]


def write(
    cfg: config_model.Config,
    name: str,
    section: Literal["env", "headers"],
    key: str,
    value: str | None,
) -> pathlib.Path:
    """Set one literal value or unset it, keeping sibling entries under the same lock.

    Args:
        cfg: The effective config.
        name: The server's name.
        section: The private table under this server.
        key: The environment variable or HTTP header name.
        value: The value to store; None removes it even if it conflicts with config.

    Returns:
        The secrets file's path.

    Raises:
        SecretsError: The entry is invalid or the file cannot be updated.
    """
    if problem := sandbox_config.mcp_server_name_refusal(name):
        raise secret_store.SecretsError(problem)
    if value is not None and section == "env":
        _environment(cfg, name, {key: value})
    user = paths.effective_user()
    path = paths.secrets_path(user)
    if value is None and not path.exists():
        return path
    with secret_store.writing_secrets(user) as data:
        table: dict[str, object] = data
        for part in ("mcp", "servers", name, section):
            if value is None and part not in table:
                return path
            nested = table.setdefault(part, {})
            if not json_shape.is_object(nested):
                raise secret_store.SecretsError(
                    f"[mcp.servers.{io.toml_key(name)}.{section}] in secrets.toml must be a table"
                )
            table = nested
        if section == "headers":
            _drop_header(table, key)
        if value is not None:
            table[key] = value
            if section == "headers":
                _headers(cfg, name, table)
        else:
            table.pop(key, None)
            if not table:
                servers = data["mcp"]["servers"]
                del servers[name][section]
                if not servers[name]:
                    del servers[name]
    return path


def delete_headers(name: str) -> Callable[[], None] | None:
    """Remove the old server's headers before `mcp add` can change the destination.

    Args:
        name: The server being added.

    Returns:
        A call that puts the removed headers back, for an add that leaves the old destination;
        None if the server had no headers table.

    Raises:
        SecretsError: The file or lock refused access.
    """
    user = paths.effective_user()
    if not paths.secrets_path(user).exists():
        return None
    with secret_store.writing_secrets(user) as data:
        mcp = data.get("mcp")
        servers = mcp.get("servers") if json_shape.is_object(mcp) else None
        if not json_shape.is_object(servers):
            return None
        entry = servers.get(name)
        if not json_shape.is_object(entry) or "headers" not in entry:
            return None
        removed = entry.pop("headers")
        if not entry:
            del servers[name]

    def restore() -> None:
        with secret_store.writing_secrets(user) as data:
            servers = data.setdefault("mcp", {}).setdefault("servers", {})
            servers.setdefault(name, {})["headers"] = removed

    return restore
