# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 mcp add`: add an MCP server after proving it works.

The order is the point: handshake, list the tools, show them, and only then write
config. A server named in config that does not answer is a run that starts, logs
"failed to start", and quietly has fewer tools than the operator thinks.

Nothing the server returns is ever executed. Its tool names and descriptions are printed
as text and stored nowhere.
"""

from __future__ import annotations

import pathlib
import shlex
import shutil
import sys
from collections.abc import Callable

import pydantic

from agent6 import errors, kinds, paths, terminal
from agent6.app import confine
from agent6.app.session import setup as session_setup
from agent6.config import (
    io,
    layer_data,
    mcp_secrets,
    mcp_sign_in,
    sandbox_config,
    secret_store,
    write,
)
from agent6.config import layer as config_layer
from agent6.config import model as config_model
from agent6.mcp import redaction
from agent6.sandbox import detect, jail_launcher
from agent6.tools import mcp_catalog, mcp_client
from agent6.ui.cli import common, connect_mcp, mcp_sign_in_flow

# Long enough for a cold `npx` to fetch and boot a server; the per-run default stays 10s.
_PROBE_TIMEOUT_S = 60.0


def _probe(
    spec: mcp_client.MCPServerSpec,
) -> tuple[tuple[mcp_catalog.MCPToolDescriptor, ...], tuple[mcp_catalog.MCPToolSkip, ...], str]:
    """Start the server as a run does, take its tool list, stop it.

    Args:
        spec: The server to start.

    Returns:
        The tools, the tools a run would not offer, and the failure text; the failure is empty
        unless both tuples are.
    """
    manager = mcp_client.MCPManager.start([spec])
    try:
        failure = manager.failures[0].error if manager.failures else ""
        return manager.descriptors(), manager.skipped().get(spec.name, ()), failure
    finally:
        manager.close()


def _refuse_bad_flags(
    *,
    name: str,
    command: list[str],
    url: str,
    token_env: str,
    pass_env: list[str],
    cfg: config_model.Config,
) -> str:
    """Return why this invocation cannot be acted on, or "".

    Each transport owns one env flag, so the wrong pairing is named rather than silently
    ignored.

    Args:
        name: The server name.
        command: The stdio command.
        url: The HTTP URL.
        token_env: The `--token-env` flag.
        pass_env: The `--pass-env` names.
        cfg: The effective config.

    Returns:
        The refusal, or "".
    """
    if bool(command) == bool(url):
        return (
            "give exactly one of a command to spawn or --url to connect to.\n"
            "  spawn:   agent6 mcp add files -- npx -y"
            " @modelcontextprotocol/server-filesystem .\n"
            "  connect: agent6 mcp add browser --url http://127.0.0.1:8931/mcp"
        )
    if token_env and not url:
        return "--token-env is for --url servers; a spawned one uses --pass-env"
    if pass_env and url:
        return "--pass-env is for spawned servers; a --url one uses --token-env"
    name_refusal = sandbox_config.mcp_server_name_refusal(name)
    if name_refusal:
        # Before the write: the name becomes a TOML table header.
        return name_refusal
    keys = {str(getattr(e, "api_key_env", "")) for e in cfg.providers.values()} - {""}
    leaked = sorted(keys.intersection(pass_env))
    if leaked:
        # A provider key stays out of every child agent6 spawns; `--pass-env` would hand one over.
        return (
            f"{', '.join(leaked)} holds a provider API key; agent6 does not pass one"
            " to an MCP server.\n"
            "  If the server needs its own credential, give it a different variable."
        )
    return ""


def _cleartext_token_go_ahead(url: str, token_env: str) -> bool:
    """Return whether to proceed past the plaintext non-loopback confirmation.

    Explicit but discouraged, so the cost is named and never refused (an internal-network or
    VPN endpoint is a real case): interactive asks, default no; headless warns and proceeds.

    Args:
        url: The server URL.
        token_env: The variable holding the token.

    Returns:
        False only when the operator does not answer yes at the prompt.
    """
    if not (
        token_env
        and sandbox_config.is_cleartext_url(url)
        and not sandbox_config.is_loopback_url(url)
    ):
        return True
    common.warn(
        f"{redaction.display_url(url)} is plaintext http to a non-loopback host: the token"
        f" from ${token_env} will be readable on the network path."
    )
    if not sys.stdin.isatty():
        return True
    return common.prompt_choice("Add anyway? [y/N]: ") == "yes"


def _describe(spec: mcp_client.MCPServerSpec) -> str:
    """Return the server's transport and target as one phrase."""
    if spec.http is not None:
        return f"connecting to {redaction.display_url(spec.http.url)}"
    return f"spawning {shlex.join(spec.command)}"


def _report_no_answer(
    name: str, command: list[str], isolation: kinds.IsolationLevel, failure: str
) -> None:
    """Print the failure and the one hint that applies.

    A binary missing on the host needs no sandbox grant; one present here but not in the
    jail does.

    Args:
        name: The server name.
        command: The stdio command.
        isolation: The isolation the probe ran under.
        failure: The probe's failure text.
    """
    common.error(f"{name} did not answer: {failure}")
    if command and shutil.which(command[0]) is None:
        head = command[0]
        what = (
            "not executable"
            if pathlib.Path(head).exists()
            else "no such file"
            if "/" in head
            else "not on PATH"
        )
        print(f"       {head}: {what} on this host.", file=sys.stderr)
    elif command and isolation != "none":
        print(
            f"       (probed under sandbox.isolation = '{isolation}': a server outside the"
            f" workspace needs [mcp.servers.{name}.sandbox] extra_read_paths, or"
            " unconfined = true)",
            file=sys.stderr,
        )
    print("       nothing was written to config.", file=sys.stderr)


def cmd_mcp_add(
    name: str,
    *,
    command: list[str],
    url: str,
    token_env: str,
    pass_env: list[str],
    to_repo: bool,
    config_paths: tuple[pathlib.Path, ...] = (),
    oauth_client_id: str = "",
) -> int:
    """Prove the server answers, signing in when it asks, then write it into config.

    Args:
        name: The server name, a TOML table header.
        command: The stdio command, or empty for HTTP.
        url: The HTTP URL, or "" for stdio.
        token_env: The variable holding the bearer token.
        pass_env: The variables the server receives by name.
        to_repo: Write to the repo config instead of the global one.
        config_paths: The `--config` files in command-line order, if any.
        oauth_client_id: A client registered by hand at the server's sign-in service.

    Returns:
        The exit code; 1 when the server gave no proof or the sign-in stopped; 2 on a refusal.
    """
    effective = config_layer.load_effective(pathlib.Path.cwd(), config_paths)
    cfg = effective.config
    refusal = _refuse_bad_flags(
        name=name, command=command, url=url, token_env=token_env, pass_env=pass_env, cfg=cfg
    )
    if refusal:
        common.error(f"{refusal}")
        return 2
    if not _cleartext_token_go_ahead(url, token_env):
        print("nothing was written to config.", file=sys.stderr)
        return 1

    try:
        entry = sandbox_config.MCPServerEntry.model_validate(
            {
                "command": command,
                "url": url,
                "token_env": token_env,
                "pass_env": pass_env,
                "oauth_client_id": oauth_client_id,
                "startup_timeout_s": _PROBE_TIMEOUT_S,
            }
        )
    except pydantic.ValidationError as exc:
        # The entry's own rules (the URL shape above all) reach the operator as one line each.
        detail = "; ".join(
            f"{'.'.join(str(part) for part in issue['loc']) or 'entry'}:"
            f" {errors.issue_words(issue)}"
            for issue in exc.errors()
        )
        common.error(f"{name}: {detail}")
        return 2
    env = detect.probed_environment()
    isolation = detect.resolve_isolation(cfg.sandbox.isolation, env)
    sign_in = None
    if command and (
        refusal := confine.startup_refusal(cfg, isolation, pathlib.Path.cwd(), mcp_network=False)
        or confine.container_mcp_refusal(cfg, name, entry)
    ):
        # A run would refuse this config, so no probe runs under a policy the run never builds.
        common.warn(f"{name} not probed: a run would refuse: {refusal}")
    elif command and isolation == "none":
        # No jail, no read-only workspace to probe under: the entry is written unproved, said so.
        common.warn(
            f"{name} not probed: no jail ({session_setup.no_jail_cause(cfg, env)}); a run starts "
            "it unconfined."
        )
    else:
        rc, sign_in = _prove(cfg, name, entry, isolation)
        if rc is not None:
            return rc

    # Values, not TOML text: a pre-quoted argv would validate as a tuple of characters.
    fields: dict[str, io.ConfigLeafValue] = {"enabled": True}
    named: dict[str, io.ConfigLeafValue] = {
        "command": command,
        "url": url,
        "token_env": token_env,
        "pass_env": pass_env,
        "oauth_client_id": oauth_client_id,
    }
    fields.update({key: value for key, value in named.items() if value})
    if code := _write_entry(name, fields, to_repo=to_repo):
        return code
    print(f"\n{_written_line(effective, name, to_repo)}")
    if not cfg.mcp.enabled:
        # The master switch is a security default: named, never flipped on the operator's behalf.
        print(f"enable MCP for sessions with:  {_enable_command(to_repo)}")
    return _store_sign_in(name, sign_in)


def _write_entry(name: str, fields: dict[str, io.ConfigLeafValue], *, to_repo: bool) -> int:
    """Write the entry once it validates, the old server's private headers deleted just before.

    Args:
        name: The server name.
        fields: The entry's leaves.
        to_repo: Write to the repo config instead of the global one.

    Returns:
        0 when written; 1 when the headers could not be deleted; 2 when the config refuses the
        entry. Neither refusal writes config, and the second keeps the headers.

    Raises:
        OSError: The config write failed. Where it left the config file as it was, the headers
            are back, or an error line says that they are not.
    """
    target = paths.repo_config_path(pathlib.Path.cwd()) if to_repo else paths.global_config_path()
    before = b""
    restore: Callable[[], None] | None = None

    def config_bytes() -> bytes:
        return target.read_bytes() if target.is_file() else b""

    def drop_headers() -> None:
        nonlocal before, restore
        before = config_bytes()
        try:
            restore = mcp_secrets.delete_headers(name)
        except OSError as exc:
            raise secret_store.SecretsError(str(exc)) from exc
        if restore is not None:
            print(f"removed mcp.servers.{name}.headers from secrets.toml")

    try:
        error = write.set_config_leaves(
            pathlib.Path.cwd(),
            f"mcp.servers.{name}",
            fields,
            to_repo=to_repo,
            before_write=drop_headers,
        )
    except secret_store.SecretsError as exc:
        common.error(f"could not clear private headers for {name}: {exc}")
        return 1
    except OSError:
        # A write can fail after its rename, and headers put back then go to the new destination.
        if restore is not None and config_bytes() == before:
            try:
                restore()
            except (secret_store.SecretsError, OSError) as exc:
                common.error(f"could not restore private headers for {name}: {exc}")
            else:
                print(f"restored mcp.servers.{name}.headers in secrets.toml")
        raise
    if error is not None:
        common.error(error)
        return 2
    return 0


def _store_sign_in(name: str, sign_in: mcp_sign_in.SignIn | None) -> int:
    """Store the sign-in `add` made, once the entry is written.

    Args:
        name: The server name.
        sign_in: The sign-in; None when the server asked for none.

    Returns:
        0; 1 when the sign-in could not be stored, which leaves the entry asking for one.
    """
    if sign_in is None:
        return 0
    try:
        mcp_sign_in_flow.save(name, sign_in)
    except mcp_sign_in_flow.RefusedError as exc:
        common.error(f"{exc}; sign in with: agent6 connect mcp.{name}")
        return 1
    print(connect_mcp.signed_in_line(name, sign_in))
    return 0


def _prove(
    cfg: config_model.Config,
    name: str,
    entry: sandbox_config.MCPServerEntry,
    isolation: kinds.IsolationLevel,
) -> tuple[int | None, mcp_sign_in.SignIn | None]:
    """Start the server as a run would, signing in first when it asks, and print its tools.

    The probe runs under the run's sandbox with the workspace bound read-only; a probe
    never writes the repository. A sign-in stays in memory: the caller stores it.

    Args:
        cfg: The effective config.
        name: The server name.
        entry: The config entry.
        isolation: The isolation to probe under.

    Returns:
        The exit code when the server gave no proof or the sign-in stopped, else None; and
        the sign-in, None when the server asked for none.
    """
    try:
        spec = session_setup.mcp_server_spec(
            cfg, pathlib.Path.cwd(), isolation, name, entry, readonly=True, adding=True
        )
    except jail_launcher.JailUnavailableError as exc:
        common.error(f"{exc}")
        return 2, None
    sign_in = None
    if spec.http is not None and spec.http.credential is not None:
        try:
            result = mcp_sign_in_flow.sign_in_interactively(spec, entry, "auto")
        except mcp_sign_in_flow.RefusedError as exc:
            common.error(f"{exc}")
            print("       nothing was written to config.", file=sys.stderr)
            return 1, None
        if isinstance(result, int):
            spec = mcp_sign_in_flow.without_sign_in(spec)
        else:
            sign_in = result
            spec = connect_mcp.holding(spec, sign_in, configured=False)
    print(f"[agent6] {_describe(spec)} ...", file=sys.stderr)
    tools, skipped, failure = _probe(spec)
    if failure:
        _report_no_answer(name, list(entry.command), isolation, failure)
        return 1, None
    if not tools:
        for line in mcp_catalog.skip_notices(skipped):
            print(f"  {line}", file=sys.stderr)
        common.error(f"{name} started but exposed no usable tools; nothing was written.")
        return 1, None
    print(f"\n{name}: {mcp_catalog.tool_count(len(tools))}")
    for tool in tools:
        # Server-chosen text: no forged extra line, no escape sequence, no invisible character.
        line = " ".join(terminal.scrub_terminal_controls(tool.description).split())
        summary = "".join(c for c in line if c.isprintable())[:80]
        print(f"  {tool.qualified_name}{'  ' + summary if summary else ''}")
    for line in mcp_catalog.skip_notices(skipped):
        print(f"  {line}")
    return None, sign_in


def _repo_flag(to_repo: bool) -> str:
    """Return the `--repo ` a command line needs to target the repo config, or ""."""
    return "--repo " if to_repo else ""


def _layers_holding(effective: layer_data.EffectiveConfig, name: str) -> set[str]:
    """Return the config layers whose own file declares `[mcp.servers.<name>]`."""
    return {
        layer.name
        for layer in effective.layers
        if name in layer.data.get("mcp", {}).get("servers", {})
    }


def _written_line(effective: layer_data.EffectiveConfig, name: str, to_repo: bool) -> str:
    """Return where the entry went, and what that means beside the other layer's entry.

    The repo layer wins over the global one.

    Args:
        effective: The config as loaded before the write.
        name: The server name.
        to_repo: The entry went to the repo config instead of the global one.

    Returns:
        One line: the config written, and whether the entry replaced one there, shadows
        the global entry, or loses to the repo entry.
    """
    holders = _layers_holding(effective, name)
    target, other = ("repo", "global") if to_repo else ("global", "repo")
    if target in holders:
        note = f", replacing {name}"
    elif other in holders and to_repo:
        note = f"; it shadows the global config's entry for {name}"
    elif other in holders:
        note = f"; the repo config's entry for {name} keeps winning"
    else:
        note = ""
    return f"written to the {target} config{note}."


def _enable_command(to_repo: bool) -> str:
    """Return the command that flips `[mcp].enabled` on the layer the entry went to."""
    return f"agent6 config set {_repo_flag(to_repo)}mcp.enabled true"


def cmd_mcp_remove(
    name: str, *, to_repo: bool = False, config_paths: tuple[pathlib.Path, ...] = ()
) -> int:
    """Sign out of a server, then drop `[mcp.servers.<name>]` from the global or repo config.

    The inverse of `add`, and the only way to drop a server: the entry is a table, so
    `config unset` cannot name it, and unsetting its `command` or `url` is refused because
    an entry needs exactly one of them. The sign-out goes before the entry, so no token
    outlives its server, and after every refusal, which leaves the saved keys as they were.

    Args:
        name: The server name.
        to_repo: Edit the repo config instead of the global one.
        config_paths: The `--config` files in command-line order, if any.

    Returns:
        The exit code; 1 when the stored sign-in could not be read or deleted; 2 when the
        layer does not hold the entry.
    """
    effective = config_layer.load_effective(pathlib.Path.cwd(), config_paths)
    holders = _layers_holding(effective, name)
    target, other = ("repo", "global") if to_repo else ("global", "repo")
    if target not in holders:
        elsewhere = (
            f"the {other} config declares it: agent6 mcp remove {_repo_flag(not to_repo)}{name}"
            if other in holders
            else "agent6 mcp list shows the configured servers"
        )
        common.error(f"no {name!r} in the {target} config ({elsewhere}).")
        return 2

    def sign_out() -> None:
        if said := connect_mcp.sign_out(name, remove_server=True):
            print(said)

    try:
        res = write.unset_config_table(
            pathlib.Path.cwd(), f"mcp.servers.{name}", to_repo=to_repo, before_write=sign_out
        )
    except mcp_sign_in_flow.RefusedError as exc:
        common.error(f"{exc}; {name} stays in the {target} config.")
        return 1
    if res.error is not None:
        common.error(f"removing {name} would leave an invalid config:\n{res.error}")
        return 2
    if not res.removed:
        # A dotted key or inline table the line surgery cannot delete: still live, and said so.
        path = paths.repo_config_path(pathlib.Path.cwd()) if to_repo else paths.global_config_path()
        common.error(
            f"{name} is not written as a [mcp.servers.{name}] table in {path};"
            " it lives in a dotted key or an inline table, which this verb does not"
            " rewrite. Edit that file by hand."
        )
        return 2
    print(f"removed {name} from the {target} config")
    if other in holders:
        print(f"note: the {other} config's entry for {name} applies now")
    return 0


def cmd_mcp_list(config_paths: tuple[pathlib.Path, ...] = ()) -> int:
    """Print the configured servers and how each is reached.

    Reads config and stored credentials only: it never starts or dials anything, so it says
    nothing about whether a server currently works (`agent6 check mcp` does that).

    Args:
        config_paths: The `--config` files in command-line order, if any.

    Returns:
        The exit code, 0.
    """
    effective = config_layer.load_effective(pathlib.Path.cwd(), config_paths)
    cfg = effective.config
    if not cfg.mcp.servers:
        print("no MCP servers configured. Add one with `agent6 mcp add <name> ...`.")
        return 0
    if not cfg.mcp.enabled:
        # The switch goes where the servers are: a repo-only setup never enables every repository.
        layers = {
            layer
            for leaf, layer in effective.sources.items()
            if leaf.startswith("mcp.servers.") and layer != "default"
        }
        print(f"MCP is disabled ({_enable_command(layers == {'repo'})})\n")
    for name, srv in sorted(cfg.mcp.servers.items()):
        how = (
            f"connect {redaction.display_url(srv.url)}"
            if srv.url
            else f"spawn   {shlex.join(srv.command)}"
        )
        off = "" if srv.enabled else "  [disabled]"
        print(f"  {name:<16} {how}{off}")
        if srv.token_env:
            print(f"  {'':<16} token from ${srv.token_env}")
        if state := connect_mcp.credential_summary(cfg, name):
            print(f"  {'':<16} {state}")
        if srv.pass_env:
            print(f"  {'':<16} env {' '.join(srv.pass_env)}")
    return 0
