# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 model`: show or set role models, with an interactive prefill.

A piped invocation naming no model lists the provider's catalog instead, one id per line.
"""

from __future__ import annotations

import pathlib
import sys

from agent6 import kinds, paths
from agent6.app import reporter
from agent6.app.session import setup as session_setup
from agent6.config import io, layer, layer_data, provider_config, secret_store, validation, write
from agent6.models import choices
from agent6.providers import claude_code
from agent6.ui.cli import common


def _connected_providers(config_paths: tuple[pathlib.Path, ...]) -> list[str]:
    """Return the provider names the effective config declares; empty on any error."""
    try:
        eff = layer.load_effective(pathlib.Path.cwd(), config_paths)
    except validation.ConfigError:
        return []
    return sorted(eff.config.providers)


def _models_for(config_paths: tuple[pathlib.Path, ...], provider: str) -> list[str]:
    """Return the known model ids for a provider; empty when the config does not load."""
    try:
        eff = layer.load_effective(pathlib.Path.cwd(), config_paths)
    except validation.ConfigError:
        return []
    _warn_unusable_provider(config_paths, provider)
    return choices.provider_model_choices(eff.config, provider, on_error=common.warn)


def _no_models_text(config_paths: tuple[pathlib.Path, ...], provider: str, role: str = "") -> str:
    """Return what an empty model list tells the operator.

    Args:
        config_paths: The `--config` files in command-line order, if any.
        provider: The provider without known models.
        role: The role the command to type sets; "" at the model prompt.

    Returns:
        Claude Code's own sentence for a provider that runs it, else the general one.
    """
    cfg = layer.load_effective(pathlib.Path.cwd(), config_paths).config
    if isinstance(cfg.providers.get(provider), provider_config.ClaudeCodeProviderEntry):
        return claude_code.no_models_text(provider, role)
    if role:
        return (
            f"no known models for {provider}: none listed or configured for a role."
            f" Set one with: agent6 model {role} {provider}/<model>"
        )
    return f"No known models for {provider}."


def _prompt_for_provider(config_paths: tuple[pathlib.Path, ...]) -> str:
    """Return the provider picked interactively.

    Args:
        config_paths: The command-line config files.

    Returns:
        The chosen provider, or the first connected one when left blank.

    Raises:
        ConfigError: No provider is configured.
        NoInputError: The input ended.
    """
    providers = _connected_providers(config_paths)
    if providers:
        print("Connected providers: " + ", ".join(providers))
        return common.read_line(f"Provider [{providers[0]}]: ") or providers[0]
    raise validation.ConfigError("no configured providers; run `agent6 connect` first.")


def _prompt_for_model(config_paths: tuple[pathlib.Path, ...], provider: str) -> str | None:
    """Return the model picked interactively from the provider's list.

    Args:
        config_paths: The `--config` files in command-line order, if any.
        provider: The provider whose models are listed.

    Returns:
        The model, "" for an empty line, or None after a refusal it printed (a number
        past the list).

    Raises:
        NoInputError: The input ended.
    """
    options = _models_for(config_paths, provider)
    if options:
        print(f"Models for {provider}:")
        for i, model in enumerate(options, 1):
            print(f"  {i:>2}. {model}")
        choice = common.read_line("Model (name or number): ")
        if choice.isascii() and choice.isdigit():
            # A number past 5 digits is past any list; `int` refuses one past 4,300.
            if len(choice) <= 5 and 1 <= int(choice) <= len(options):
                return options[int(choice) - 1]
            common.error(f"no model {choice}: the list has {len(options)}.")
            return None
        return choice
    print(_no_models_text(config_paths, provider))
    return common.read_line("Model: ")


def _show_assignments(config_paths: tuple[pathlib.Path, ...]) -> int:
    """Print every role's assignment with its config origin.

    Args:
        config_paths: The `--config` files in command-line order, if any.

    Returns:
        The exit code, 0.
    """
    eff = layer.load_effective(pathlib.Path.cwd(), config_paths)
    print("Role assignments (unset fields inherit models.default):\n")
    roles = eff.config.models.roles
    width = max(map(len, roles)) + 1
    for r in roles:
        rm = eff.config.models.resolve(r)
        leaf = f"models.{r}.model"
        held = layer_data.source_key(eff.config, leaf)
        if rm is None:
            print(f"  {r:<{width}} (unset)")
        else:
            effort = rm.effort or "-"
            origin = layer_data.source_text(leaf, held, eff.sources.get(held, "default"))
            print(f"  {r:<{width}} {rm.provider}/{rm.model}  effort={effort}  [{origin}]")
    for provider in sorted({rm.provider for rm in eff.config.models.configured().values()}):
        _warn_unusable_provider(config_paths, provider)
    if eff.config.models.resolve("default") is None:
        print(
            "\nSet one with: agent6 model default provider/model"
            " [--effort low|medium|high|xhigh|max]  (prompted if omitted on a terminal)"
        )
    return 0


def _print_catalog(config_paths: tuple[pathlib.Path, ...], role: str, provider: str) -> int:
    """Print the provider's model ids, one per line.

    The listing for a piped invocation naming no model: the one non-interactive way to
    discover model ids, for a `--parallel` spec among others.

    Args:
        config_paths: The `--config` files in command-line order, if any.
        role: The role the refusal of an empty catalog names.
        provider: The provider whose catalog to print.

    Returns:
        The exit code; 2 when the provider has no known models.
    """
    options = _models_for(config_paths, provider)
    if not options:
        common.error(_no_models_text(config_paths, provider, role))
        return 2
    for m in options:
        print(m)
    return 0


def _warn_unusable_provider(config_paths: tuple[pathlib.Path, ...], provider: str) -> None:
    """Warn why a displayed or assigned provider cannot run without hiding its models.

    One command warns once: `connect` lists the models and then assigns one.

    Args:
        config_paths: The `--config` files in command-line order, if any.
        provider: The provider.
    """
    warn = reporter.STDIO_REPORTER.warn_once
    try:
        eff = layer.load_effective(pathlib.Path.cwd(), config_paths)
    except validation.ConfigError:
        return
    entry = eff.config.providers.get(provider)
    if entry is None:
        warn(f"provider {provider!r} is not configured; run `agent6 connect` first.")
        return
    if isinstance(entry, provider_config.ClaudeCodeProviderEntry):
        if (err := claude_code.login_status(entry.binary)) is not None:
            warn(f"provider {provider!r}: {err}")
        return
    if entry.backend == "chatgpt" or entry.oauth is not None:
        if (err := session_setup.sign_in_refusal(provider, entry)) is not None:
            warn(err)
        return
    if entry.auth_style == "none" or entry.token_command:
        return
    try:
        key = secret_store.resolve_api_key(provider, entry.api_key_env)
    except secret_store.SecretsError as exc:
        warn(str(exc))
        return
    if (err := session_setup.key_refusal(provider, entry, key)) is not None:
        warn(err)


def _read_route(
    config_paths: tuple[pathlib.Path, ...], route: str, *, interactive: bool
) -> tuple[str, str]:
    """Return `(provider, model)` from a `PROVIDER/MODEL` value.

    A provider name alone opens its model picker. A blank value prompts on a terminal.

    Args:
        config_paths: The `--config` files in command-line order, if any.
        route: The value as typed.
        interactive: Both channels are a terminal.

    Returns:
        The provider and the model; the model is "" when left to pick.

    Raises:
        ConfigError: The value names nothing.
    """
    raw_route = route
    route = route.strip()
    if not route:
        if raw_route:
            raise validation.ConfigError(f"{raw_route!r}: no model id.")
        provider = _prompt_for_provider(config_paths) if interactive else ""
        if not provider:
            raise validation.ConfigError("no provider given: name it as provider/model.")
        if provider not in _connected_providers(config_paths):
            raise validation.ConfigError(
                f"unknown provider {provider!r}; run `agent6 connect` first."
            )
        return provider, ""
    cfg = layer.load_effective(pathlib.Path.cwd(), config_paths).config
    if "/" not in route and route in cfg.providers:
        return route, ""
    parsed = cfg.model_route(route)
    return parsed.provider, parsed.model


def offer_default_model(
    config_paths: tuple[pathlib.Path, ...], provider: str, *, to_repo: bool = False
) -> None:
    """Offer the model picker for `models.default` right after a provider connects.

    A configured default is named instead; off a terminal, or when the pick is skipped or
    refused, the `agent6 model default` command is printed and the credentials stay.

    Args:
        config_paths: The `--config` files in command-line order, if any; the config must load
            with them once the route is written.
        provider: The provider that just connected.
        to_repo: Write the route to the repo config instead of the global one.

    Raises:
        NoInputError: The input ended at the pick; the command is printed first.
    """
    hint = f"Next: `agent6 model default {provider}/<model>` to set the required default."
    try:
        configured = layer.load_effective(
            pathlib.Path.cwd(), config_paths
        ).config.models.configured()
    except validation.ConfigError:
        print(hint)
        return
    if (route := configured.get("default")) is not None:
        print(f"Default model: {route.provider}/{route.model}.")
        return
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print(hint)
        return
    print(f"No default model yet; pick one for {provider} (Enter skips).")
    try:
        picked = _prompt_for_model(config_paths, provider)
    except common.NoInputError:
        print(hint)
        raise
    if not picked:
        print(hint)
        return
    _cmd_model(
        config_paths,
        role="default",
        route=f"{provider}/{picked}",
        effort="",
        to_repo=to_repo,
        explicit_paths=config_paths,
    )


def _assign(
    config_paths: tuple[pathlib.Path, ...],
    role: str,
    route: kinds.ModelRoute,
    *,
    effort: str,
    to_repo: bool,
    explicit_paths: tuple[pathlib.Path, ...],
) -> int:
    """Write a role's route and effort, and say whether that set the role or added it.

    Args:
        config_paths: The `--config` files in command-line order, if any.
        role: The role, or `all` for the built-in ones.
        route: The provider and model.
        effort: The reasoning effort; "" keeps the role's own.
        to_repo: Write to the repo config instead of the global one.
        explicit_paths: The `--config` files the edited config must load with too.

    Returns:
        The exit code; 2 when the config would not load with the write.
    """
    target = paths.repo_config_path(pathlib.Path.cwd()) if to_repo else paths.global_config_path()
    fields: dict[str, io.ConfigLeafValue] = {"model": route.spec}
    if effort:
        fields["effort"] = effort
    held = layer.load_effective(pathlib.Path.cwd(), config_paths).config.models.roles
    # The shared edit path validates before it writes, so a bad route never reaches config.toml.
    for r in kinds.BUILTIN_ROLES if role == "all" else (role,):
        err = write.set_config_leaves(
            pathlib.Path.cwd(),
            f"models.{r}",
            fields,
            to_repo=to_repo,
            explicit_paths=explicit_paths,
        )
        if err is not None:
            common.refuse(f"{route.spec} would make the config invalid:\n{err}")
            return 2
    if role == "all":
        what = "Set [models.*] (the five built-in roles)"
    elif role in held:
        what = f"Set [models.{role}]"
    else:
        what = f"Added role {role}: [models.{role}]"
    print(f"{what} = {route.spec}{f' (effort={effort})' if effort else ''} in {target}.")
    _warn_unusable_provider(config_paths, route.provider)
    return 0


def _cmd_model(
    config_paths: tuple[pathlib.Path, ...],
    *,
    role: str | None,
    route: str,
    effort: str,
    to_repo: bool,
    explicit_paths: tuple[pathlib.Path, ...] = (),
) -> int:
    """Show or set the model and reasoning effort for a role.

    Args:
        config_paths: The `--config` files in command-line order, if any.
        role: A role, which a new name adds, or `all` for the built-in ones; None shows the
            assignments.
        route: The `PROVIDER/MODEL` value; "" prompts or lists.
        effort: The reasoning effort to set.
        to_repo: Write to the repo config instead of the global one.
        explicit_paths: The `--config` files the edited config must load with too.

    Returns:
        The exit code; 2 on a refused value.
    """
    if role is None:
        return _show_assignments(config_paths)
    if role != "all" and (refusal := provider_config.role_name_refusal(role)):
        common.error(refusal)
        return 2
    # Interactive means both channels are a tty: a piped stdout gets the listing, not a prompt.
    interactive = sys.stdin.isatty() and sys.stdout.isatty()
    try:
        provider, model = _read_route(config_paths, route, interactive=interactive)
    except validation.ConfigError as exc:
        common.error(str(exc))
        return 2
    if not model and not interactive:
        if effort:
            # The flag only means something for a set; a silent drop would read as applied.
            print("note: --effort ignored (no model named; this is a listing).", file=sys.stderr)
        return _print_catalog(config_paths, role, provider)
    if not model:
        picked = _prompt_for_model(config_paths, provider)
        if not picked:
            if picked == "":
                common.error("no model given.")
            return 2
        model = picked
    return _assign(
        config_paths,
        role,
        kinds.ModelRoute(provider, model),
        effort=effort,
        to_repo=to_repo,
        explicit_paths=explicit_paths,
    )
