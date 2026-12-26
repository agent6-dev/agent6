# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What a provider signs its requests with: the key, sign-in and log-out steps of connect."""

from __future__ import annotations

import pathlib
import sys
import time

from agent6.app import reporter
from agent6.app.session import setup as session_setup
from agent6.config import provider_config, provider_templates, secret_store, validation
from agent6.models import cache
from agent6.providers import (
    claude_code,
    logout,
    oauth,
    oauth_chatgpt,
    provider_types,
    request_headers,
)
from agent6.ui.cli import common, connect_entry, connect_oauth, connect_status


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

    Raises:
        NoInputError: The input ended.
    """
    blank = f"blank keeps the key from {in_use}" if in_use else "blank for none"
    if in_use and sent_to:
        blank += f" and sends it to {sent_to}"
    prompt = f"API key for {name} (input masked, {blank}): "
    try:
        api_key = common.read_secret(prompt).strip()
    except EOFError as exc:
        raise common.NoInputError from exc
    if api_key and not sys.stdin.isatty():
        print(f"Captured key: {len(api_key)} chars.")
    return api_key


def _verify_key(
    entry: provider_config.ProviderEntry | None,
    api_key: str,
    config_paths: tuple[pathlib.Path, ...],
) -> None:
    """Probe the provider's /models endpoint to confirm the key authenticates.

    A read-only GET, within connect's no-remote-execution rule. Prints the outcome and never
    raises: the key is already saved, so a probe failure must not fail connect.

    Args:
        entry: The provider as the config holds it after the write, so the probe dials the
            host a run dials; None when the config does not load.
        api_key: The key to test.
        config_paths: The `--config` files the entry was read with.
    """
    if entry is None:
        print(
            "  (key check skipped: the config does not load;"
            f" `{validation.check_command(config_paths)}` says why)",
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


def cmd_logout(name: str, fallback_backend: str, config_paths: tuple[pathlib.Path, ...]) -> int:
    """Run `--logout`, naming the provider when it had nothing stored.

    Args:
        name: The provider name.
        fallback_backend: The block or template backend if the config does not load.
        config_paths: The `--config` files in command-line order.

    Returns:
        2 for an external login or a refused rewrite, otherwise 0.
    """
    entry = connect_entry.current_entry(name, config_paths)
    state = _log_out(name, entry, fallback_backend).state
    if state == "absent":
        print(f"No stored credentials for {name!r}.")
    return 0 if state in ("removed", "absent") else 2


def moved_to(
    name: str, before: connect_entry.Current, after: connect_entry.Current, to_repo: bool
) -> str:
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
    return connect_entry.credential_hosts(name, after, to_repo, after.effective.base_url, url)


def credential_step(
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
        config_paths: The `--config` files in command-line order.

    Returns:
        The exit code.

    Raises:
        ConfigError: The new issuer is invalid or the sign-in settings do not load.
        NoInputError: The input ended at a prompt; no key or sign-in setting was stored.
        SecretsError: The secrets file refuses to be read or written.
    """
    entry = connect_entry.current_entry(name, config_paths)
    unloaded = f"the provider config does not load; run `{validation.check_command(config_paths)}`."
    if backend == "claude_code":
        _claude_code_check(name)
        return 0
    if entry is None or isinstance(entry, provider_config.ClaudeCodeProviderEntry):
        if backend == "chatgpt":
            raise validation.ConfigError(unloaded)
        _store_key(name, entry, verify, sent_to, config_paths)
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
            return _answer_none(name, entry, config_paths)
        if choice == "key":
            _store_key(name, entry, verify, sent_to, config_paths)
            return 0
        entry = connect_entry.current_entry(name, config_paths)
        if (
            entry is None
            or isinstance(entry, provider_config.ClaudeCodeProviderEntry)
            or entry.oauth is None
        ):
            raise validation.ConfigError(unloaded)
    return _sign_in(name, entry, flow, verify)


def _answer_none(
    name: str,
    entry: provider_config.AnthropicProviderEntry
    | provider_config.OpenAIProviderEntry
    | provider_config.ResponsesProviderEntry,
    config_paths: tuple[pathlib.Path, ...],
) -> int:
    """Log out of the provider, then name the key a run still sends or needs.

    Args:
        name: The provider name.
        entry: The provider as the config holds it, without a sign-in or a token command.
        config_paths: The `--config` files the entry was read with.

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
        _report_blank_key(name, entry, "", config_paths)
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
    config_paths: tuple[pathlib.Path, ...],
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
            _verify_key(entry, api_key, config_paths)
    else:
        _report_blank_key(name, entry, in_use, config_paths)


def _report_blank_key(
    name: str,
    entry: provider_config.AnthropicProviderEntry
    | provider_config.ClaudeCodeProviderEntry
    | provider_config.OpenAIProviderEntry
    | provider_config.ResponsesProviderEntry
    | None,
    in_use: str,
    config_paths: tuple[pathlib.Path, ...],
) -> None:
    """Print which key a run here sends when none was entered, or why it refuses to start.

    Args:
        name: The provider name.
        entry: The provider as the config holds it; None when the config does not load.
        in_use: Where the key a run sends comes from; "" for none.
        config_paths: The `--config` files the entry was read with.
    """
    if in_use:
        print(f"No key entered; the key from {in_use} stays in use.")
    elif entry is None:
        why = validation.check_command(config_paths)
        print(f"No key entered. The config does not load; `{why}` says why.")
    elif isinstance(entry, provider_config.ClaudeCodeProviderEntry):
        print("No key entered; a run here uses Claude Code's own login.")
    elif (refusal := session_setup.key_refusal(name, entry, None)) is not None:
        reporter.STDIO_REPORTER.warn_once(refusal)
    else:
        print("No key entered; assuming an unauthenticated/local endpoint.")
