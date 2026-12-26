# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 connect`: add a provider and its key or sign-in."""

from __future__ import annotations

import dataclasses
import pathlib
import shlex
import sys
import time
from urllib import parse

from agent6 import json_shape, paths
from agent6.app.session import setup as session_setup
from agent6.config import (
    io,
    layer,
    layer_data,
    provider_config,
    provider_templates,
    sandbox_config,
    secret_store,
    validation,
    write,
)
from agent6.models import cache
from agent6.providers import (
    claude_code,
    logout,
    oauth,
    oauth_chatgpt,
    provider_types,
    request_headers,
)
from agent6.ui.cli import common, connect_mcp, connect_oauth, connect_status, model


def _prompt_api_key(name: str, *, in_use: str = "", sent_to: str = "") -> str:
    """Prompt for an API key without leaking it.

    On a terminal each keystroke shows as `*`; off one, a summary prints the key's length.
    The key itself is never logged.

    Args:
        name: The provider name, for the prompt.
        in_use: Where the key a run sends comes from, which a blank keeps; "" for none.
        sent_to: The hosts a kept key goes to when this command changed the endpoint; else "".

    Returns:
        The key as entered.
    """
    blank = f"blank keeps the key from {in_use}" if in_use else "blank for none"
    if in_use and sent_to:
        blank += f" and sends it to {sent_to}"
    prompt = f"API key for {name} (input masked, {blank}): "
    try:
        api_key = common.read_secret(prompt).strip()
    except EOFError:
        return ""
    if api_key and not sys.stdin.isatty():
        print(f"Captured key: {len(api_key)} chars.")
    return api_key


def _current_entry(
    name: str, config_paths: tuple[pathlib.Path, ...] = ()
) -> provider_config.ProviderEntry | None:
    """Return the effective `[providers.<name>]`; None when absent or the config does not load."""
    try:
        return layer.load_effective(pathlib.Path.cwd(), config_paths).config.providers.get(name)
    except validation.ConfigError:
        return None


@dataclasses.dataclass(frozen=True, slots=True)
class _Leaves:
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
class _Current:
    """What a run here reads for a provider, beside what the target file holds.

    Attributes:
        effective: The merged config's leaves, the values the prompts offer.
        target: The target file's own leaves, which Enter leaves alone when they match.
        shadowed: The layer above the target that sets each leaf, by leaf name.
    """

    effective: _Leaves
    target: _Leaves
    shadowed: dict[str, layer_data.Layer]


def _target_leaves(name: str, target: pathlib.Path) -> _Leaves:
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
        return _Leaves("", "")
    return _Leaves(str(block.get("backend", "")), str(block.get("base_url", "")), frozenset(block))


def _current(
    name: str, target: pathlib.Path, to_repo: bool, config_paths: tuple[pathlib.Path, ...]
) -> _Current:
    """Read the provider's effective leaves and the target file's own.

    Args:
        name: The provider name.
        target: The config file connect will edit.
        to_repo: The target is the repo config.
        config_paths: Provider overlays from the launch command.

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
        return _Current(held, held, {})
    entry = eff.config.providers.get(name)
    explicit = {
        key
        for key in ("api_key_env", "auth_style", "base_url", "token_command")
        if eff.origin(f"providers.{name}.{key}") is not None
    }
    if getattr(entry, "oauth", None) is not None:
        explicit.add("oauth")
    effective = _Leaves(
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
    return _Current(effective, held, shadowed)


def _shadow_notice(current: _Current, leaf: str, to_repo: bool, written: str) -> None:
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
    print(
        f"  note: {above.described} sets {leaf} = {value}, above the {target} config this"
        " command writes; a run here keeps reading it."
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
        config_paths: The editor's launch layers, which the config must load with.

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


def _verify_key(entry: provider_config.ProviderEntry | None, api_key: str) -> None:
    """Probe the provider's /models endpoint to confirm the key authenticates.

    A read-only GET, within connect's no-remote-execution rule. Prints the outcome and never
    raises: the key is already saved, so a probe failure must not fail connect.

    Args:
        entry: The provider as the config holds it after the write, so the probe dials the
            host a run dials; None when the config does not load.
        api_key: The key to test.
    """
    if entry is None:
        print(
            "  (key check skipped: the config does not load; `agent6 check config` says why)",
            file=sys.stderr,
        )
        return
    print("Checking the key against the provider...")
    result = cache.probe_provider_key(entry, api_key)
    if result.status == "ok":
        print(f"  Key validated: {result.detail}.")
    elif result.status == "auth_failed":
        print(
            f"  WARNING: the provider REJECTED this key ({result.detail}). It was saved anyway;\n"
            "  re-run `agent6 connect` with the correct key (or pass --no-verify for a local"
            " endpoint).",
            file=sys.stderr,
        )
    elif result.status == "unsupported":
        print(f"  (key check skipped: {result.detail})")
    else:  # unreachable
        print(
            f"  NOTE: could not reach the provider to validate the key ({result.detail}); saved"
            " anyway.",
            file=sys.stderr,
        )


def _verify_sign_in(
    name: str,
    entry: provider_config.AnthropicProviderEntry
    | provider_config.OpenAIProviderEntry
    | provider_config.ResponsesProviderEntry,
) -> None:
    """Use the stored grant once: the configured exchange, then a read-only model listing.

    Prints the outcome and never raises: the grant is already saved.

    Args:
        name: The provider name.
        entry: The provider as the config holds it.
    """
    print("Checking the sign-in against the provider...")
    try:
        oauth.OAuthCredential(name, entry).token()
    except provider_types.ProviderError as exc:
        common.warn(f"the sign-in is saved but not usable yet: {exc}")
        return
    listed = cache.fetch_models_live(name, entry, None, timeout_s=10.0)
    if listed:
        print(f"  Sign-in validated: {len(listed)} models listed.")
    else:
        print("  (could not list models with the sign-in; saved anyway)")


def _sign_in(
    name: str,
    entry: provider_config.AnthropicProviderEntry
    | provider_config.ChatGPTProviderEntry
    | provider_config.OpenAIProviderEntry
    | provider_config.ResponsesProviderEntry,
    flow: str,
    verify: bool,
) -> int:
    """Sign in through the provider's profile and store the bound grant.

    Nothing the issuer returns is executed; the inputs read back are the state-checked
    authorization code, the device poll's answer and the token JSON.

    Args:
        name: The provider name.
        entry: The provider as the config holds it.
        flow: The `--flow` value.
        verify: Use a configured-issuer grant once after storing it.

    Returns:
        The exit code.
    """
    profile = oauth.profile_for(entry)
    headers = request_headers.HeaderSet.from_config(entry.extra_headers)
    try:
        grant = connect_oauth.sign_in_grant(name, profile, headers, flow)
        if grant is None:
            return 2
        stored = oauth.stored_grant_for(grant, entry, now=time.time())
        saved = secret_store.save_oauth_grant(name, stored)
    except (provider_types.ProviderError, secret_store.SecretsError) as exc:
        common.error(f"{exc}")
        return 2
    plan = (
        oauth_chatgpt.plan_type_of(grant)
        if isinstance(entry, provider_config.ChatGPTProviderEntry)
        else ""
    )
    print(
        f"Signed in{f' ({plan} plan)' if plan else ''}; the grant is saved to {saved} (0600),"
        f" bound to [providers.{name}]."
    )
    if isinstance(entry, provider_config.ChatGPTProviderEntry):
        if not stored.account_id:
            common.warn(
                "the sign-in carried no ChatGPT account id; runs will refuse until a"
                " sign-in with a ChatGPT plan succeeds."
            )
        print(
            "\nNote: whether these conversations train OpenAI's models follows the ChatGPT\n"
            "account's own data controls (Settings > Data controls > 'Improve the model for\n"
            "everyone'); agent6 cannot change that setting, and it never sends feedback or\n"
            "ratings, which would opt those turns in regardless of it."
        )
    elif verify:
        _verify_sign_in(name, entry)
    return 0


def _claude_code_check(name: str) -> None:
    """Name a signed-out `claude` install now rather than at the first run.

    No secret to store: the binary carries the operator's own login. `connect` checks
    `claude` on PATH; the run preflight and `agent6 model` check `[providers.<name>].binary`.

    Args:
        name: The provider name, for the warning.
    """
    err = claude_code.login_status("claude")
    if err is None:
        print("Claude Code (`claude` on PATH): signed in.")
        return
    common.warn(f"{err}\n  [providers.{name}] is written but not usable yet.")


def _prompt_backend(name: str, template_format: str, current_format: str) -> str | None:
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


def _log_out(
    name: str, entry: provider_config.ProviderEntry | None, fallback_backend: str = ""
) -> logout.Result:
    """Remove the stored credentials, reporting issuer revocation and local removal separately.

    Args:
        name: The provider name.
        entry: The provider as the config holds it; None when the config does not load.
        fallback_backend: The block or template backend when there is no entry.

    Returns:
        The outcome, printed unless nothing was stored.
    """
    result = logout.provider(name, entry, fallback_backend=fallback_backend)
    if result.state == "external":
        print(result.error, file=sys.stderr)
        return result
    if result.revoked_at:
        print(f"Revoked the sign-in for {name!r} at {result.revoked_at}.")
    if result.warning:
        common.warn(result.warning)
    if result.state == "failed":
        common.error(result.error)
    elif result.state == "removed":
        scope = "" if result.revoked_at else " (locally only)"
        print(f"Removed stored credentials for {name!r} from secrets.toml{scope}.")
    return result


def _cmd_logout(name: str, fallback_backend: str) -> int:
    """Run `--logout`, naming the provider when it had nothing stored.

    Args:
        name: The provider name.
        fallback_backend: The block or template backend if the config does not load.

    Returns:
        2 for an external login or a refused rewrite, otherwise 0.
    """
    state = _log_out(name, _current_entry(name), fallback_backend).state
    if state == "absent":
        print(f"No stored credentials for {name!r}.")
    return 0 if state in ("removed", "absent") else 2


def _credential_hosts(name: str, current: _Current, to_repo: bool, here: str, default: str) -> str:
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


def _moved_to(name: str, before: _Current, after: _Current, to_repo: bool) -> str:
    """Name the hosts a kept key goes to when this command changed the endpoint.

    Args:
        name: The provider name.
        before: The provider's state before the write.
        after: The provider's state after it.
        to_repo: The target is the repo config.

    Returns:
        The hosts; "" when the endpoint did not change.
    """
    url = after.target.base_url or after.effective.base_url
    if url == (before.target.base_url or before.effective.base_url):
        return ""
    return _credential_hosts(name, after, to_repo, after.effective.base_url, url)


def _write_shown_values(
    name: str,
    backend: str,
    current: _Current,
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
        config_paths: The editor's launch layers, which the config must load with.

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
        _shadow_notice(current, "base_url", to_repo, url)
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
        hosts = _credential_hosts(name, current, to_repo, destination, fallback)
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


def _credential_step(
    name: str,
    backend: str,
    flow: str,
    verify: bool,
    *,
    sent_to: str,
    to_repo: bool,
    config_paths: tuple[pathlib.Path, ...],
) -> int:
    """Store what the provider signs requests with: a sign-in, a key, or nothing.

    Args:
        name: The provider name.
        backend: The format the prompt settled.
        flow: The `--flow` value for ChatGPT or a configured issuer.
        verify: Use the key or configured-issuer grant once after storing it.
        sent_to: The hosts a kept key goes to when this command changed the endpoint; else "".
        to_repo: Save a new issuer in the repo config instead of the global one.
        config_paths: Provider overlays from the launch command.

    Returns:
        The exit code.

    Raises:
        ConfigError: The credential choice is invalid or the sign-in settings do not load.
        SecretsError: The secrets file refuses to be read or written.
    """
    entry = _current_entry(name, config_paths)
    if backend == "claude_code":
        _claude_code_check(name)
        return 0
    if entry is None or isinstance(entry, provider_config.ClaudeCodeProviderEntry):
        if backend == "chatgpt":
            raise validation.ConfigError(
                "the provider config does not load; run `agent6 check config`."
            )
        _store_key(name, entry, verify, sent_to)
        return 0
    if entry.token_command:
        print(f"[providers.{name}] gets its token from its token_command; no key is stored.")
        return 0
    if not isinstance(entry, provider_config.ChatGPTProviderEntry) and entry.oauth is None:
        choice = "key"
        if name not in provider_templates.PROVIDER_TEMPLATES:
            if secret_store.resolve_api_key(name, None):
                print(f"A key for {name!r} is saved in secrets.toml; `none` removes it.")
            choice = connect_oauth.prompt_credential(
                name, to_repo=to_repo, config_paths=config_paths
            )
        if choice == "none":
            return _answer_none(name, entry)
        if choice == "key":
            _store_key(name, entry, verify, sent_to)
            return 0
        entry = _current_entry(name, config_paths)
        if (
            entry is None
            or isinstance(entry, provider_config.ClaudeCodeProviderEntry)
            or entry.oauth is None
        ):
            raise validation.ConfigError(
                "the provider config does not load; run `agent6 check config`."
            )
    return _sign_in(name, entry, flow, verify)


def _answer_none(
    name: str,
    entry: provider_config.AnthropicProviderEntry
    | provider_config.OpenAIProviderEntry
    | provider_config.ResponsesProviderEntry,
) -> int:
    """Log out of the provider, then name the key a run still sends or needs.

    Args:
        name: The provider name.
        entry: The provider as the config holds it, without a sign-in or a token command.

    Returns:
        The exit code; 2 when the stored credentials could not be removed.
    """
    outcome = _log_out(name, entry).state
    if outcome == "failed":
        return 2
    # With nothing stored, only the variable can supply a key.
    source, state = connect_status.credential_status(name, entry, {})
    if entry.api_key_env and state == "ok":
        common.warn(
            f"the variable {source} still supplies a key for {name!r}"
            f" (api_key_env in [providers.{name}])."
        )
    elif outcome == "absent" or session_setup.key_refusal(name, entry, None) is not None:
        _report_blank_key(name, entry, "")
    return 0


def _store_key(
    name: str,
    entry: provider_config.AnthropicProviderEntry
    | provider_config.ClaudeCodeProviderEntry
    | provider_config.OpenAIProviderEntry
    | provider_config.ResponsesProviderEntry
    | None,
    verify: bool,
    sent_to: str,
) -> None:
    secrets = secret_store.load_secrets()
    if entry is not None:
        source, state = connect_status.credential_status(name, entry, secrets)
        in_use = source if state == "ok" and source != "none" else ""
    else:  # the config does not load; a saved key still goes out once it does
        saved_key = secret_store.resolve_api_key(name, None, secrets=secrets)
        in_use = "secrets.toml" if saved_key else ""
    api_key = _prompt_api_key(name, in_use=in_use, sent_to=sent_to)
    if api_key:
        saved = secret_store.save_secret(name, api_key)
        print(f"Saved key to {saved} (0600).")
        if verify:
            _verify_key(entry, api_key)
    else:
        _report_blank_key(name, entry, in_use)


def _report_blank_key(
    name: str,
    entry: provider_config.AnthropicProviderEntry
    | provider_config.ClaudeCodeProviderEntry
    | provider_config.OpenAIProviderEntry
    | provider_config.ResponsesProviderEntry
    | None,
    in_use: str,
) -> None:
    """Print which key a run here sends when none was entered, or why it refuses to start.

    Args:
        name: The provider name.
        entry: The provider as the config holds it; None when the config does not load.
        in_use: Where the key a run sends comes from; "" for none.
    """
    if in_use:
        print(f"No key entered; the key from {in_use} stays in use.")
    elif entry is None:
        print("No key entered. The config does not load; `agent6 check config` says why.")
    elif isinstance(entry, provider_config.ClaudeCodeProviderEntry):
        print("No key entered; a run here uses Claude Code's own login.")
    elif (refusal := session_setup.key_refusal(name, entry, None)) is not None:
        common.warn(refusal)
    else:
        print("No key entered; assuming an unauthenticated/local endpoint.")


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
        current = _current(name, target, to_repo, launch_paths)
    except validation.ConfigError as exc:
        if not logout:
            common.error(str(exc))
            return 2
        current = _Current(_Leaves("", ""), _Leaves("", ""), {})
    if logout:
        return _cmd_logout(name, current.effective.backend or template_format)
    print("agent6 connect: set up a model provider.")
    backend = _prompt_backend(name, template_format, current.effective.backend)
    if backend is None:
        return 2
    _shadow_notice(current, "backend", to_repo, backend)
    try:
        # The model step reads the --config files, so a kept key goes where they send it.
        before = _current(name, target, to_repo, config_paths)
        rc = _write_shown_values(name, backend, current, template, target, to_repo, launch_paths)
        if rc == 0:
            after = _current(name, target, to_repo, config_paths)
            rc = _credential_step(
                name,
                backend,
                flow or "auto",
                verify is not False,
                sent_to=_moved_to(name, before, after, to_repo),
                to_repo=to_repo,
                config_paths=launch_paths,
            )
    except (validation.ConfigError, secret_store.SecretsError) as exc:
        common.error(str(exc))
        return 2
    if rc == 0:
        model.offer_default_model(config_paths, name, to_repo=to_repo, launch_paths=launch_paths)
    return rc
