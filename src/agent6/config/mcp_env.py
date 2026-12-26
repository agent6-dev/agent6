"""Store a stdio MCP server's credentials under `[mcp.servers.<name>.env]` in `secrets.toml`."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping

from agent6 import child_env, json_shape, paths
from agent6.config import io, sandbox_config, secret_store
from agent6.config import model as config_model


def _parse(cfg: config_model.Config, name: str, raw: object) -> dict[str, str]:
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


def load(
    cfg: config_model.Config, name: str, *, secrets: Mapping[str, object] | None = None
) -> dict[str, str]:
    """Return only a configured server's stored environment.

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
        return {}
    data = secrets if secrets is not None else secret_store.load_secrets()
    mcp = data.get("mcp")
    servers = mcp.get("servers") if json_shape.is_object(mcp) else None
    entry = servers.get(name) if json_shape.is_object(servers) else None
    if not json_shape.is_object(entry) or "env" not in entry:
        return {}
    return _parse(cfg, name, entry["env"])


def write(cfg: config_model.Config, name: str, variable: str, value: str | None) -> pathlib.Path:
    """Set one literal value or unset it, keeping sibling entries under the same lock.

    Args:
        cfg: The effective config.
        name: The server's name.
        variable: The environment variable.
        value: The value to store; None removes it even if it conflicts with config.

    Returns:
        The secrets file's path.

    Raises:
        SecretsError: The entry is invalid or the file cannot be updated.
    """
    if problem := sandbox_config.mcp_server_name_refusal(name):
        raise secret_store.SecretsError(problem)
    if value is not None:
        _parse(cfg, name, {variable: value})
    user = paths.effective_user()
    path = paths.secrets_path(user)
    if value is None and not path.exists():
        return path
    with secret_store.writing_secrets(user) as data:
        table: dict[str, object] = data
        for part in ("mcp", "servers", name, "env"):
            if value is None and part not in table:
                return path
            nested = table.setdefault(part, {})
            if not json_shape.is_object(nested):
                raise secret_store.SecretsError(
                    f"[mcp.servers.{io.toml_key(name)}.env] in secrets.toml must be a table"
                )
            table = nested
        if value is None:
            table.pop(variable, None)
            if not table:
                servers = data["mcp"]["servers"]
                del servers[name]["env"]
                if not servers[name]:
                    del servers[name]
        else:
            table[variable] = value
    return path
