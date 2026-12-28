# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 connect mcp.<name>`: sign in to a `url` MCP server, show the sign-in, sign out."""

from __future__ import annotations

import dataclasses
import pathlib
import time

from agent6.app.session import setup as session_setup
from agent6.config import (
    io,
    layer,
    mcp_secrets,
    mcp_sign_in,
    sandbox_config,
    secret_store,
    validation,
)
from agent6.config import model as config_model
from agent6.mcp import credential, redaction
from agent6.providers import oauth_guard, oauth_protocol
from agent6.tools import mcp_catalog, mcp_client
from agent6.ui.cli import common, mcp_sign_in_flow
from agent6.viewmodel import format


@dataclasses.dataclass(frozen=True, slots=True)
class HeldSignIn:
    """A sign-in's token as it is: a `credential.Credential` that never refreshes or writes.

    Attributes:
        name: The server's name under `mcp.servers`.
        sign_in: The sign-in, stored or still in memory.
        configured: The config holds the server, so `agent6 connect` can sign in to it.
    """

    name: str
    sign_in: mcp_sign_in.SignIn
    configured: bool

    def bearer(self) -> credential.Bearer:
        """Return the held token."""
        return credential.Bearer(self.sign_in.access_token)

    def rejected(self, token: str) -> credential.Bearer:
        """Return the refusal's text: a held token is never renewed.

        Args:
            token: The token the refused request carried.

        Returns:
            The problem, naming the command that signs in only for a configured server.
        """
        del token
        if self.configured:
            return credential.Bearer(problem=credential.needs_sign_in(self.name))
        return credential.Bearer(problem=f"server {self.name!r} returned HTTP 401")

    def wants_scope(self, scopes: str) -> str:
        """Record nothing: a held sign-in writes nothing.

        Args:
            scopes: The scopes the server named.

        Returns:
            The command that signs in to a configured server; "" for one that is not.
        """
        del scopes
        return credential.sign_in_command(self.name) if self.configured else ""

    def secrets(self) -> tuple[str, ...]:
        """Return the held access token, refresh token and client secret that are not empty."""
        held = self.sign_in
        return tuple(v for v in (held.access_token, held.refresh_token, held.client_secret) if v)


def sign_in_state(sign_in: mcp_sign_in.SignIn | None, *, now: float) -> str:
    """Return a stored sign-in's state in the words every surface shows.

    Args:
        sign_in: The stored sign-in; None when none is stored.
        now: The time, as Unix time.

    Returns:
        `signed in (expires in 2h 10min, refreshes)` and its kin, in the provider rows'
        `format.duration_words`; `sign-in expired`; "" when none is stored.
    """
    if sign_in is None:
        return ""
    refreshes = ", refreshes" if sign_in.refresh_token else ""
    if sign_in.expires_at is None:
        return f"signed in (no expiry{refreshes})"
    remaining = sign_in.expires_at - now
    if remaining > 0:
        return f"signed in (expires in {format.duration_words(remaining)}{refreshes})"
    if not refreshes:
        return "sign-in expired"
    return f"signed in (expired {format.duration_words(-remaining)} ago{refreshes})"


def stored_state(cfg: config_model.Config, name: str) -> str:
    """Return the server's sign-in state.

    Args:
        cfg: The effective config.
        name: The server's name under `mcp.servers`.

    Returns:
        The state, empty if none, or the reason it cannot be read.
    """
    srv = cfg.mcp.servers[name]
    if not srv.url or srv.token_env:
        return ""
    try:
        stored = mcp_sign_in_flow.stored_sign_in(name, srv)
    except mcp_sign_in_flow.RefusedError as exc:
        return f"sign-in unreadable: {mcp_sign_in_flow.shown(str(exc))}"
    return sign_in_state(stored, now=time.time())


def credential_summary(cfg: config_model.Config, name: str, *, failed: bool = False) -> str:
    """Return the stored field names and sign-in state for `mcp list` and `check mcp`.

    Args:
        cfg: The effective config.
        name: The server's name under `mcp.servers`.
        failed: A failed probe shows the header names beside its own diagnostic.

    Returns:
        The summary, empty when there is nothing to show.
    """
    state = "" if failed else stored_state(cfg, name)
    try:
        fields = mcp_secrets.load(cfg, name)
    except secret_store.SecretsError as exc:
        if failed:
            return ""
        what = "credentials" if cfg.mcp.servers[name].url else "environment"
        problem = mcp_sign_in_flow.shown(str(exc))
        if problem in state:
            return state
        return f"{state + ', ' if state else ''}{what} unreadable: {problem}"
    if fields.env and not failed:
        return "env from secrets.toml: " + " ".join(io.toml_key(k) for k, _ in sorted(fields.env))
    if fields.headers:
        names = " ".join(k for k, _ in sorted(fields.headers))
        return f"{state + ', ' if state else ''}headers from secrets.toml: {names}"
    return state


def status_rows(cfg: config_model.Config) -> list[tuple[str, str, str, str, str, str]]:
    """Return the `connect --status` row of each `url` server with a stored sign-in.

    The live column is the check `check mcp` makes: the tools listed as a run lists them,
    so a stale token refreshes.

    Args:
        cfg: The resolved config.

    Returns:
        Rows of name, backend, authentication, state, live and plan, sorted by name.
    """
    rows: list[tuple[str, str, str, str, str, str]] = []
    for name, srv in sorted(cfg.mcp.servers.items(), key=lambda item: item[0]):
        if srv.url and not srv.token_env and (state := stored_state(cfg, name)):
            listed, said = tool_listing(cfg, name, srv)
            live = "verified" if listed else f"failed: {said}"
            rows.append((f"mcp.{name}", "mcp", "sign-in", state, live, ""))
    return rows


def connect(
    argument: str,
    *,
    to_repo: bool,
    verify: bool,
    logout: bool,
    flow: str,
    config_paths: tuple[pathlib.Path, ...],
) -> int:
    """Sign in to a `url` MCP server, or sign out of it.

    Args:
        argument: `mcp.<name>`, the server's name under `mcp.servers` after the dot.
        to_repo: `--repo`, which a sign-in refuses: it writes no config.
        verify: List the server's tools after the sign-in.
        logout: Sign out instead.
        flow: `auto`, `browser`, `paste` or `device`, which a sign-in refuses.
        config_paths: The `--config` files in command-line order.

    Returns:
        0 when signed in, signed out or no sign-in is asked for; 1 when the sign-in failed or
        was declined, or the server answered with an error; 2 on a refusal before anything is
        dialled.
    """
    name = argument.removeprefix("mcp.")
    refusal = _flag_refusal(to_repo=to_repo, flow=flow)
    if refusal:
        common.error(refusal)
        return 2
    if logout:
        return _logout(name)
    found = _server(name, config_paths)
    if isinstance(found, str):
        common.error(found)
        return 2
    cfg, srv = found
    spec = session_setup.mcp_server_spec(cfg, pathlib.Path.cwd(), "none", name, srv, readonly=True)
    try:
        result = mcp_sign_in_flow.sign_in_interactively(spec, srv, flow)
        if isinstance(result, int):
            said = f"answered HTTP {result} without asking for a sign-in."
            print(f"MCP server {name} at {redaction.display_url(srv.url)} {said}")
            print("Nothing is stored.")
            return 0 if 200 <= result < 300 else 1
        mcp_sign_in_flow.save(name, result)
    except mcp_sign_in_flow.RefusedError as exc:
        common.error(str(exc))
        return 1
    print(signed_in_line(name, result))
    return _list_tools(cfg, name, srv) if verify else 0


def _flag_refusal(*, to_repo: bool, flow: str) -> str:
    """Return why the flags cannot run an MCP sign-in, or ""."""
    if to_repo:
        return "--repo: an MCP sign-in writes no config, only the global secrets file"
    if flow == "device":
        return "--flow device: an MCP sign-in has no device flow; use --flow browser or paste"
    return ""


def _server(
    name: str, config_paths: tuple[pathlib.Path, ...]
) -> tuple[config_model.Config, sandbox_config.MCPServerEntry] | str:
    """Return the config and the server a sign-in is for, or why it cannot have one.

    Args:
        name: The server's name under `mcp.servers`.
        config_paths: The `--config` files in command-line order.

    Returns:
        The config and the server's entry; else the refusal, naming the way forward.
    """
    try:
        cfg = layer.load_effective(pathlib.Path.cwd(), config_paths).config
        srv = cfg.mcp.servers.get(name)
        if srv and srv.url:
            mcp_secrets.load(cfg, name)
    except (validation.ConfigError, secret_store.SecretsError) as exc:
        return str(exc)
    if srv is None:
        urls = sorted(n for n, s in cfg.mcp.servers.items() if s.url)
        listed = (
            f"servers with a url: {', '.join(urls)}"
            if urls
            else f"add one with: agent6 mcp add {name} --url <url>"
        )
        return f"no MCP server named {name!r}; {listed}"
    if not srv.url:
        return (
            f"MCP server {name!r} runs as a command and takes credentials from its environment"
            f" (mcp.servers.{name}.env in secrets.toml or mcp.servers.{name}.pass_env),"
            " not a sign-in"
        )
    if srv.token_env:
        return (
            f"MCP server {name!r} sends the token in ${srv.token_env}"
            f" (mcp.servers.{name}.token_env); remove that key first to sign in instead"
        )
    if sandbox_config.is_cleartext_url(srv.url) and not sandbox_config.is_loopback_url(srv.url):
        return f"MCP server {name!r} has a plain http url off this machine; a sign-in needs https"
    return cfg, srv


def signed_in_line(name: str, sign_in: mcp_sign_in.SignIn) -> str:
    """Return the line that reports a sign-in and how long it lasts, in the state rows' words."""
    if sign_in.expires_at is None:
        return "Signed in. The token states no expiry."
    life = format.duration_words(sign_in.expires_at - sign_in.issued_at)
    if sign_in.refresh_token:
        return f"Signed in. The token lasts {life}; agent6 refreshes it."
    return f"Signed in. The token lasts {life}; then run agent6 connect mcp.{name} again."


def holding(
    spec: mcp_client.MCPServerSpec, sign_in: mcp_sign_in.SignIn, *, configured: bool
) -> mcp_client.MCPServerSpec:
    """Return a `url` server's spec that sends `sign_in` as it is, never refreshed or stored.

    Args:
        spec: The server's spec, as `mcp_server_spec` built it.
        sign_in: The sign-in to send.
        configured: The config holds the server.

    Returns:
        The spec; a spawned server's unchanged.
    """
    if spec.http is None:
        return spec
    held = HeldSignIn(spec.name, sign_in, configured)
    return dataclasses.replace(spec, http=dataclasses.replace(spec.http, credential=held))


def tool_listing(
    cfg: config_model.Config,
    name: str,
    srv: sandbox_config.MCPServerEntry,
    held: mcp_sign_in.SignIn | None = None,
) -> tuple[bool, str]:
    """List the server's tools through the client a run uses.

    Args:
        cfg: The resolved config.
        name: The server's name.
        srv: The server's entry.
        held: A sign-in to send as it is, never refreshed; None uses the stored one as a run
            does.

    Returns:
        Whether the server listed its tools, and their count or why it did not, printable.
    """
    spec = session_setup.mcp_server_spec(cfg, pathlib.Path.cwd(), "none", name, srv, readonly=True)
    if held is not None:
        spec = holding(spec, held, configured=True)
    manager = mcp_client.MCPManager.start([spec])
    try:
        if manager.failures:
            return False, mcp_sign_in_flow.shown(manager.failures[0].error)
        return True, mcp_catalog.tool_count(len(manager.descriptors()))
    finally:
        manager.close()


def _list_tools(
    cfg: config_model.Config,
    name: str,
    srv: sandbox_config.MCPServerEntry,
    held: mcp_sign_in.SignIn | None = None,
) -> int:
    """Print the server's tool count, or what failed.

    Args:
        cfg: The resolved config.
        name: The server's name.
        srv: The server's entry.
        held: A sign-in to send as it is; None uses the stored one as a run does.

    Returns:
        0 when the server listed its tools; 1 after saying what failed.
    """
    listed, said = tool_listing(cfg, name, srv, held)
    if not listed:
        common.error(f"listing the tools failed: {said}")
        return 1
    print(f"{name}: {said}.")
    return 0


def status(argument: str, config_paths: tuple[pathlib.Path, ...]) -> int:
    """Print a server's stored sign-in and, with an unexpired token, list its tools.

    Never refreshes and never writes.

    Args:
        argument: `mcp.<name>`, the server's name under `mcp.servers` after the dot.
        config_paths: The `--config` files in command-line order.

    Returns:
        0, or 2 on a refusal.
    """
    name = argument.removeprefix("mcp.")
    found = _server(name, config_paths)
    if isinstance(found, str):
        common.error(found)
        return 2
    cfg, srv = found
    try:
        stored = mcp_sign_in_flow.stored_sign_in(name, srv)
    except mcp_sign_in_flow.RefusedError as exc:
        common.error(str(exc))
        return 2
    now = time.time()
    print(f"mcp.{name}: {sign_in_state(stored, now=now) or 'no sign-in stored'}")
    if stored is not None and (stored.expires_at is None or stored.expires_at > now):
        _list_tools(cfg, name, srv, held=stored)
    return 0


def _logout(name: str) -> int:
    """Sign out of a server and say what happened.

    Args:
        name: The server's name under `mcp.servers`.

    Returns:
        0, also when the service could not be told; 1 when the record could not be read or
        deleted.
    """
    try:
        said = sign_out(name)
    except mcp_sign_in_flow.RefusedError as exc:
        common.error(str(exc))
        return 1
    print(said or f"MCP server {name!r} has no stored sign-in.")
    return 0


def sign_out(name: str, *, remove_server: bool = False) -> str:
    """Revoke a server's sign-in at its service when it can be told, then delete it.

    Args:
        name: The server's name under `mcp.servers`.
        remove_server: Also delete any stored environment and headers.

    Returns:
        The line that says so, naming why the service was not told; "" when none is stored.

    Raises:
        mcp_sign_in_flow.RefusedError: The secrets file could not be read or written.
    """
    try:
        stored = mcp_sign_in.load(name)
    except (secret_store.SecretsError, OSError) as exc:
        raise mcp_sign_in_flow.RefusedError(str(exc)) from exc
    if stored is None and not remove_server:
        return ""
    problem = revoke(stored) if stored is not None else ""
    try:
        mcp_sign_in.delete(name, remove_server=remove_server)
    except (secret_store.SecretsError, OSError) as exc:
        what = "server credentials" if remove_server else "sign-in"
        raise mcp_sign_in_flow.RefusedError(f"the {what} could not be deleted: {exc}") from exc
    if stored is None:
        return ""
    told = f"; the sign-in service was not told: {problem}" if problem else ""
    return f"Signed out of MCP server {name!r}{told}."


def revoke(sign_in: mcp_sign_in.SignIn) -> str:
    """Revoke the refresh token, then the access token, at the sign-in's revocation endpoint.

    Args:
        sign_in: The stored sign-in.

    Returns:
        "" when the service took both; else why it was not told (it names no revocation
        endpoint, or what it answered), printable and bounded.
    """
    if not sign_in.revocation_endpoint:
        return "it names no revocation endpoint"
    guard = oauth_guard.Guard.for_server(sign_in.resource)
    auth = oauth_protocol.ClientAuth(sign_in.client_auth, sign_in.client_secret)
    problems: list[str] = []
    for refresh, access in ((sign_in.refresh_token, ""), ("", sign_in.access_token)):
        if not (refresh or access):
            continue
        problem = oauth_protocol.revoke_tokens(
            sign_in.revocation_endpoint,
            sign_in.client_id,
            access_token=access,
            refresh_token=refresh,
            encoding="form",
            client_auth=auth,
            post=guard.post_form,
        )
        if problem:
            problems.append(problem)
    return mcp_sign_in_flow.shown("; ".join(problems))
