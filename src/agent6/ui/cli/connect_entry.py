# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The `[providers.<name>]` block as `agent6 connect` reads, prompts for and writes it."""

from __future__ import annotations

import dataclasses
import pathlib
import shlex
import sys
from urllib import parse

from agent6 import json_shape, paths
from agent6.config import (
    io,
    layer,
    layer_data,
    provider_config,
    sandbox_config,
    validation,
    write,
)
from agent6.ui.cli import common


def current_entry(
    name: str, config_paths: tuple[pathlib.Path, ...]
) -> provider_config.ProviderEntry | None:
    """Return the effective `[providers.<name>]`; None when absent or the config does not load."""
    try:
        return layer.load_effective(pathlib.Path.cwd(), config_paths).config.providers.get(name)
    except validation.ConfigError:
        return None


@dataclasses.dataclass(frozen=True, slots=True)
class Leaves:
    """The connection settings in one file or the merged config.

    Attributes:
        backend: The backend; "" when absent.
        base_url: The base URL; "" when absent.
        explicit: The keys supplied by the operator rather than backend defaults.
    """

    backend: str
    base_url: str
    explicit: frozenset[str] = frozenset()


@dataclasses.dataclass(frozen=True, slots=True)
class Current:
    """What a run here reads for a provider, beside what the target file holds.

    Attributes:
        effective: The merged config's leaves, the values the prompts offer.
        target: The target file's own leaves, which Enter leaves alone when they match.
        shadowed: The layer above the target that sets each leaf, by leaf name.
    """

    effective: Leaves
    target: Leaves
    shadowed: dict[str, layer_data.Layer]


def _target_leaves(name: str, target: pathlib.Path) -> Leaves:
    """Return the target file's own `[providers.<name>]` leaves.

    Args:
        name: The provider name.
        target: The config file connect will edit; absent reads as empty.

    Returns:
        The leaves; "" for each the file does not hold.

    Raises:
        ConfigError: The target file cannot be read as TOML.
    """
    providers = io.read_toml_file(target).get("providers")
    block = providers.get(name) if json_shape.is_object(providers) else None
    if not json_shape.is_object(block):
        return Leaves("", "")
    return Leaves(str(block.get("backend", "")), str(block.get("base_url", "")), frozenset(block))


def read_current(
    name: str, target: pathlib.Path, to_repo: bool, config_paths: tuple[pathlib.Path, ...]
) -> Current:
    """Read the provider's effective leaves and the target file's own.

    Args:
        name: The provider name.
        target: The config file connect will edit.
        to_repo: The target is the repo config.
        config_paths: The `--config` files in command-line order.

    Returns:
        The current state; when the config does not load, the target's own leaves stand in
        for the effective ones.

    Raises:
        ConfigError: The target file cannot be read as TOML.
    """
    held = _target_leaves(name, target)
    try:
        eff = layer.load_effective(pathlib.Path.cwd(), config_paths)
    except validation.ConfigError:
        return Current(held, held, {})
    entry = eff.config.providers.get(name)
    explicit = {
        key
        for key in ("api_key_env", "auth_style", "base_url", "token_command")
        if eff.origin(f"providers.{name}.{key}") is not None
    }
    if getattr(entry, "oauth", None) is not None:
        explicit.add("oauth")
    effective = Leaves(
        entry.backend if entry is not None else "",
        getattr(entry, "base_url", ""),
        frozenset(explicit),
    )
    target_layer = "repo" if to_repo else "global"
    shadowed = {
        leaf: lyr
        for leaf in ("backend", "base_url")
        if (lyr := layer.shadowing_layer(eff, f"providers.{name}.{leaf}", target_layer)) is not None
    }
    return Current(effective, held, shadowed)


def shadow_notice(current: Current, leaf: str, to_repo: bool, written: str) -> None:
    """Say when a layer above the target keeps a run on a value other than the one written.

    Args:
        current: The provider's current state.
        leaf: `backend` or `base_url`.
        to_repo: The target is the repo config.
        written: The value the target holds after this command.
    """
    above = current.shadowed.get(leaf)
    value = getattr(current.effective, leaf)
    if above is None or value == written:
        return
    target = "repo" if to_repo else "global"
    reader = "a run with that flag" if above.name == "flag" else "a run here"
    print(
        f"  note: {above.described} sets {leaf} = {value}, above the {target} config this"
        f" command writes; {reader} keeps reading it."
    )


def _prompt_base_url(offered: str) -> tuple[str, bool]:
    """Prompt for a provider base URL and validate it.

    Validated before any secret or config write, so a scheme-less value (an API key pasted
    into the wrong prompt) is rejected up front rather than surfaced later as an opaque HTTP
    error.

    Args:
        offered: The URL Enter keeps: the one a run reads, else the template's or the default.

    Returns:
        The URL to use and whether the operator typed one.

    Raises:
        ValueError: The URL is invalid.
    """
    answer = common.safe_input(f"Base URL [{offered}]: ")
    url = answer or offered
    sandbox_config.validate_base_url(url)
    return url, bool(answer)


def _write_provider_block(
    name: str,
    fields: dict[str, io.ConfigLeafValue],
    *,
    to_repo: bool,
    config_paths: tuple[pathlib.Path, ...],
) -> str | None:
    """Write the block's leaves, before any credential is stored.

    Leaf surgery keeps hand-added sibling keys and revalidates the file.

    Args:
        name: The provider name.
        fields: The leaves to set.
        to_repo: Write the per-repo config instead of the global one.
        config_paths: The `--config` files, which the config must load with.

    Returns:
        The refusal, or None once written: a file the write would make invalid, or an entry
        that is not a plain table.
    """
    try:
        err = write.set_config_leaves(
            pathlib.Path.cwd(),
            f"providers.{name}",
            fields,
            to_repo=to_repo,
            explicit_paths=config_paths,
        )
    except validation.ConfigError as exc:
        return str(exc)
    return None if err is None else f"that would make the config invalid:\n{err}"


def prompt_backend(name: str, template_format: str, current_format: str) -> str | None:
    """Return the backend for the provider: the block's, the template's, or the answer.

    An existing block's format wins over a template's; the prompt appears when the two differ
    or there is no template, and Enter keeps the block's.

    Args:
        name: The provider name, for the prompt.
        template_format: The template's format; "" for a custom name.
        current_format: The existing block's format; "" for a new block.

    Returns:
        The format, or None (after printing why) on no input or an unknown value.
    """
    default = current_format or template_format or "anthropic"
    backend = default if default == template_format else ""
    if not backend:
        try:
            backend = (
                input(
                    f"Backend for {name!r} (anthropic/openai/chatgpt/responses/claude_code)"
                    f" [{default}]: "
                ).strip()
                or default
            )
        except EOFError:
            common.error("no input.")
            return None
    if backend not in ("anthropic", "openai", "chatgpt", "responses", "claude_code"):
        common.error(
            f"unknown backend {backend!r}"
            " (expected anthropic, openai, chatgpt, responses or claude_code)."
        )
        return None
    return backend


def credential_hosts(name: str, current: Current, to_repo: bool, here: str, default: str) -> str:
    """Name the hosts the provider's token or key goes to under the config this command writes.

    Args:
        name: The provider name.
        current: The provider's current state.
        to_repo: The target is the repo config.
        here: The base URL a run here reads after the write.
        default: The base URL when no layer sets one.

    Returns:
        The host a run here reads; when a layer above the target sets base_url to another
        host, also the target file's host: its base_url, the global file's under a repo
        target, else the default.
    """
    host = parse.urlsplit(here).hostname
    above = current.shadowed.get("base_url")
    if above is None:
        return f"{host}"
    own = current.target.base_url
    if not own and to_repo:
        own = _target_leaves(name, paths.global_config_path()).base_url
    other = parse.urlsplit(own or default).hostname
    if other == host:
        return f"{host}"
    target = "repo" if to_repo else "global"
    return (
        f"{host} here, where {above.described} sets base_url above the {target} config this"
        f" command writes, and to {other} where {above.described} does not set base_url"
    )


def write_shown_values(
    name: str,
    backend: str,
    current: Current,
    template: dict[str, str | list[str]],
    target: pathlib.Path,
    to_repo: bool,
    config_paths: tuple[pathlib.Path, ...],
) -> int:
    """Prompt for the base URL when the format takes one, then write what the prompts showed.

    Enter on a backend default keeps it implicit for a custom provider.

    Args:
        name: The provider name.
        backend: The format the prompt settled.
        current: The provider's current state.
        template: The connection settings for the name, empty for a custom name.
        target: The config file connect edits.
        to_repo: Write the per-repo config instead of the global one.
        config_paths: The `--config` files, which the config must load with.

    Returns:
        0 once written or already held; 2 after an invalid URL or a refused edit.
    """
    fields: dict[str, io.ConfigLeafValue] = {
        "backend": backend if backend != current.target.backend else None
    }
    held = current.effective.base_url if current.effective.backend == backend else ""
    default = provider_config._default_base_url(backend, "direct") or ""
    fallback = str(template.get("base_url", "")) or default
    template_has_placeholder = "{" in fallback
    if template_has_placeholder and "base_url" not in current.effective.explicit:
        held = ""
    url = held or fallback
    if (
        "{" in url
        or backend in ("openai", "responses")
        or (not template and backend != "claude_code")
    ):
        try:
            url, typed = _prompt_base_url(url)
        except ValueError as exc:
            common.error(f"{exc}")
            return 2
        shadow_notice(current, "base_url", to_repo, url)
        # A written URL disables Anthropic's default server compaction.
        if url != current.target.base_url and (
            template or typed or url != default or current.target.base_url
        ):
            fields["base_url"] = url
    elif (
        template_has_placeholder and not current.target.base_url and "base_url" in current.shadowed
    ):
        # Without the higher layer the key would go to the backend's default host.
        fields["base_url"] = url
    matches_backend = template.get("backend") == backend
    explicit = current.effective.explicit | current.target.explicit
    if matches_backend and "api_key_env" not in explicit:
        fields["api_key_env"] = template.get("api_key_env")
    command = template.get("token_command")
    if (
        json_shape.is_array(command)
        and matches_backend
        and not {"token_command", "oauth"}.intersection(explicit)
    ):
        destination = (
            current.effective.base_url if "base_url" in current.effective.explicit else url
        )
        hosts = credential_hosts(name, current, to_repo, destination, fallback)
        print(
            f"[providers.{name}] runs this command on this machine, outside the sandbox,"
            f" and sends the token it prints to {hosts}:\n  {shlex.join(command)}"
        )
        if (common.safe_input("Write it? [y/N]: ") or "").lower() not in ("y", "yes"):
            print(
                f"[providers.{name}] not written: its token_command was declined.", file=sys.stderr
            )
            return 2
        fields["token_command"] = command
        if "auth_style" not in explicit:
            fields["auth_style"] = template.get("auth_style")
    if all(value is None for value in fields.values()):
        print(f"[providers.{name}] in {target} already holds these values.")
        return 0
    refusal = _write_provider_block(name, fields, to_repo=to_repo, config_paths=config_paths)
    if refusal is not None:
        common.refuse(refusal)
        return 2
    print(f"Wrote [providers.{name}] to {target}.")
    return 0
