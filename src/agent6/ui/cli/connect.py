# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 connect`: add a provider and its key or sign-in."""

from __future__ import annotations

import pathlib

from agent6 import paths
from agent6.config import provider_config, provider_templates, secret_store, validation
from agent6.ui.cli import (
    common,
    connect_credential,
    connect_entry,
    connect_mcp,
    connect_status,
    model,
)


def _resolve_provider_name(provider: str) -> str | None:
    """Validate the provider name and print an error when it is not a bare TOML key.

    The name is checked before any config or credential write.

    Args:
        provider: The name; blank prompts for one.

    Returns:
        The name, or None after the error.
    """
    name = provider.strip()
    if not name:
        print(
            "Templates: "
            + ", ".join(sorted(provider_templates.PROVIDER_TEMPLATES))
            + " (or any custom name)."
        )
        try:
            name = input("Provider name [anthropic]: ").strip() or "anthropic"
        except EOFError:
            common.error("no input.")
            return None
    if refusal := provider_config.provider_name_refusal(name):
        common.error(refusal)
        return None
    return name


def _cmd_connect(  # noqa: PLR0911
    *,
    provider: str,
    to_repo: bool,
    verify: bool | None = None,
    logout: bool = False,
    flow: str | None = None,
    status: bool = False,
    config_paths: tuple[pathlib.Path, ...] = (),
    launch_paths: tuple[pathlib.Path, ...] = (),
) -> int:
    """Interactively add a provider and its key or sign-in.

    Nothing a remote supplies is executed. The command prompts locally (the key hidden or
    masked), writes a minimal `[providers.<name>]` block, stores the key or grant in the
    0600 secrets file, and uses it once with a read-only GET when `verify` is on and the
    provider supports the check.

    Args:
        provider: The provider name or template; `mcp.<name>` signs in to a `url` MCP server.
        to_repo: Write the block to the repo config instead of the global one.
        verify: Use the key or configured-issuer grant once after storing it; None defaults to on.
        logout: Remove the credentials instead.
        flow: How ChatGPT or a configured issuer signs in; None defaults to auto.
        status: List local credential state and free live checks instead.
        config_paths: Explicit config overlays for status, MCP and the model picker.
        launch_paths: The editor's launch layers, for the provider prompts and every write.

    Returns:
        The exit code; 2 on a refused name, format or config edit.
    """
    mcp = provider.startswith("mcp.")
    if status:
        conflicts = [
            flag
            for flag, set_ in (
                ("--logout", logout),
                ("--verify" if verify else "--no-verify", verify is not None),
                ("--flow", flow is not None),
                ("--repo", to_repo),
            )
            if set_
        ]
        if conflicts:
            common.error(f"--status cannot combine with {', '.join(conflicts)}.")
        show = connect_mcp.status if mcp else connect_status.show
        return 2 if conflicts else show(provider, config_paths)
    if mcp:
        return connect_mcp.connect(
            provider,
            to_repo=to_repo,
            verify=verify is not False,
            logout=logout,
            flow=flow or "auto",
            config_paths=config_paths,
        )
    name = _resolve_provider_name(provider)
    if name is None:
        return 2
    template = provider_templates.PROVIDER_TEMPLATES.get(name, {})
    template_format = str(template.get("backend", ""))
    target = paths.repo_config_path(pathlib.Path.cwd()) if to_repo else paths.global_config_path()
    try:
        current = connect_entry.read_current(name, target, to_repo, launch_paths)
    except validation.ConfigError as exc:
        if not logout:
            common.error(str(exc))
            return 2
        current = connect_entry.Current(
            connect_entry.Leaves("", ""), connect_entry.Leaves("", ""), {}
        )
    if logout:
        return connect_credential.cmd_logout(name, current.effective.backend or template_format)
    print("agent6 connect: set up a model provider.")
    backend = connect_entry.prompt_backend(name, template_format, current.effective.backend)
    if backend is None:
        return 2
    connect_entry.shadow_notice(current, "backend", to_repo, backend)
    try:
        # The model step reads the --config files, so a kept key goes where they send it.
        before = connect_entry.read_current(name, target, to_repo, config_paths)
        rc = connect_entry.write_shown_values(
            name, backend, current, template, target, to_repo, launch_paths
        )
        if rc == 0:
            after = connect_entry.read_current(name, target, to_repo, config_paths)
            rc = connect_credential.credential_step(
                name,
                backend,
                flow or "auto",
                verify is not False,
                sent_to=connect_credential.moved_to(name, before, after, to_repo),
                to_repo=to_repo,
                config_paths=launch_paths,
            )
    except (validation.ConfigError, secret_store.SecretsError) as exc:
        common.error(str(exc))
        return 2
    if rc == 0:
        model.offer_default_model(config_paths, name, to_repo=to_repo, launch_paths=launch_paths)
    return rc
