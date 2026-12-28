# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Edit telemetry headers and private MCP fields without displaying values."""

from __future__ import annotations

import pathlib

import pydantic

from agent6 import json_shape
from agent6.config import io, layer, mcp_secrets, secret_store, surface_config, validation
from agent6.ui.cli import common


def write_value(key: str, value: str | None, config_paths: tuple[pathlib.Path, ...]) -> int:
    """Set or unset one entry in the private secrets file.

    Args:
        key: A telemetry header, MCP environment variable or MCP header.
        value: The literal value; None removes it.
        config_paths: The explicit config layers in command-line order.

    Returns:
        Zero on success, 2 for a refused key, value or secrets file.
    """
    try:
        parts: list[str] = io.split_key(key)
    except validation.ConfigError:
        parts = []
    try:
        match parts:
            case ["telemetry", "headers", header] if _valid_header(header):
                target = secret_store.write_telemetry_header(header, value)
            case ["mcp", "servers", name, ("env" | "headers") as section, field]:
                cfg = layer.load_effective(pathlib.Path.cwd(), config_paths).config
                target = mcp_secrets.write(cfg, name, section, field, value)
            case _:
                common.error(
                    "--secret accepts only telemetry.headers.<name> with a valid telemetry header"
                    " name, mcp.servers.<name>.env.<VARIABLE> or"
                    " mcp.servers.<name>.headers.<HEADER>"
                )
                return 2
    except (secret_store.SecretsError, validation.ConfigError) as exc:
        common.error(str(exc))
        return 2
    verb = "Set" if value is not None else "Unset"
    print(f"{verb} {io.render_key(parts)} in {target}")
    return 0


def _valid_header(name: str) -> bool:
    try:
        surface_config.TelemetryConfig(headers=(name,))
    except pydantic.ValidationError:
        return False
    return True


def keys(config_paths: tuple[pathlib.Path, ...]) -> list[str]:
    """Return configured and saved secret keys, never their values.

    Args:
        config_paths: The explicit config layers already typed on the command line.

    Returns:
        The sorted dotted keys, with non-bare names quoted.
    """
    data = secret_store.load_secrets()
    accepted: list[str] = []
    try:
        cfg = layer.load_effective(pathlib.Path.cwd(), config_paths).config
    except validation.ConfigError:
        names: set[str] = set()
    else:
        names = set(cfg.telemetry.headers)
        for server in cfg.mcp.servers:
            try:
                fields = mcp_secrets.load(cfg, server, secrets=data)
            except secret_store.SecretsError:
                continue
            for section, entries in (("env", fields.env), ("headers", fields.headers)):
                accepted.extend(
                    io.render_key(("mcp", "servers", server, section, key)) for key, _ in entries
                )
    telemetry = data.get("telemetry")
    headers = telemetry.get("headers") if json_shape.is_object(telemetry) else None
    if json_shape.is_object(headers):
        names.update(headers)
    for name in names:
        if _valid_header(name):
            accepted.append(io.render_key(("telemetry", "headers", name)))
    return sorted(accepted)
