# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The `[sandbox]` and `[mcp]` models.

They bound what a jailed child, and a spawned MCP server on top of one, may reach.
"""

from __future__ import annotations

import pathlib
import re
from typing import Literal
from urllib import parse

import pydantic

from agent6 import net_safety, paths
from agent6.config import surface_config, validation
from agent6.mcp import protocol

# RFC 6749 sets no length; 255 holds a real client id and refuses a paste of something else.
_CLIENT_ID_MAX = 255


class SandboxConfig(pydantic.BaseModel):
    """The `[sandbox]` table."""

    model_config = validation.MODEL_CONFIG

    # `none` is operator-only and LLM-unreachable, so writing it is the consent; the resolution
    # lives in detect.resolve_isolation.
    isolation: Literal["auto", "full", "partial", "none", "container"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "auto": "Strongest supported isolation, warning below full",
                "full": "User and mount namespaces, seccomp and supported Landlock",
                "partial": "Landlock and seccomp without namespaces",
                "none": "Run commands without confinement",
                "container": "Run commands inside the selected container",
            }
        },
        default="auto",
        description=(
            "Jailed-command confinement; explicit full or partial isolation refuses "
            "unsupported hosts; `--disable-sandbox` or `AGENT6_DISABLE_SANDBOX=1` disables "
            "confinement; `container` runs every command inside the `[container]` selection, "
            "where the runtime is the boundary and agent6 adds no confinement; filling "
            "`[container]` alone changes nothing."
        ),
    )
    # A jailed child never out-reaches the process that launches it.
    # No per-command `none`: isolating commands from each other costs the dev server for no
    # security, and the model can chain them into one script anyway.
    network: Literal["auto", "session", "listed", "host"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "auto": "Session under full isolation, otherwise host with warning",
                "session": "Run-private network without outside access",
                "listed": "Run-private network plus https to sandbox.hosts",
                "host": "Use the machine network",
            }
        },
        default="auto",
        description=(
            "Jailed-command network; session and listed networking refuse unenforceable "
            "isolation; under listed, agent6's proxy is a command's one way out: https on port "
            "443 to `sandbox.hosts` and to hosts the session allows, every other host refused; "
            "commands share one launcher and can reach each other, with no per-command "
            "network isolation; machine-state overrides in its `config` table cannot widen "
            "this setting."
        ),
    )
    run_commands: Literal["allow", "deny", "ask"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "allow": "Allow command tools and verification",
                "deny": "Withhold command tools and verification",
                "ask": "Ask permission before each call",
            }
        },
        default="ask",
        description=(
            "Permission for `run_command`, `run_verify_command` and `run_metric_command`; "
            "`deny` also prevents `stop_background` from stopping commands; "
            "`ask` requires someone to answer and permits session-wide answers; "
            "`allow` becomes `ask` in `ask` and `plan` modes; `--auto-approve` never "
            "overrides a configured `deny`; `--no-commands` withholds commands."
        ),
    )
    # Hosts, never URL prefixes: a prefix invites `evil.com/docs.python.org`.
    # A GET can encode data in its path, so an unlisted host is asked about.
    hosts: validation.StrTuple = pydantic.Field(
        default=(),
        description=(
            "hosts readable by `fetch` without approval, and reachable by jailed commands "
            'under `sandbox.network = "listed"`; other hosts: `sandbox.hosts_unlisted`; '
            '`sandbox.hosts = ["*"]`: any host; leading dot: subdomains allowed '
            "(`.readthedocs.io`); entries: host names of letters, digits, hyphens and dots, "
            "case and a trailing dot ignored, "
            "international names in their `xn--` form; a URL, a port or a path refused at load; "
            "fixed fetch limits: https only, 1 MiB, redirects returned "
            "without following; tool hidden when jailed commands have host networking "
            '(`sandbox.network = "host"` or `sandbox.isolation` other than `"full"`); tool '
            'withheld from read-only machine agent states (`mode = "read_only"`)'
        ),
    )

    @pydantic.field_validator("hosts")
    @classmethod
    def _check_hosts(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        """Refuse an entry that is not a host, since a URL or a port would match nothing.

        Args:
            v: The configured entries.

        Returns:
            The entries unchanged.

        Raises:
            ValueError: An entry is not `*`, a host name, or a dot and a host name.
        """
        for entry in v:
            if net_safety.is_entry(entry):
                continue
            dot = "." if entry.startswith(".") else ""
            ascii_form = dot + (net_safety.ascii_host(entry.removeprefix(".")) or "")
            if not entry.isascii() and net_safety.is_entry(ascii_form):
                # A fetch matches the ASCII host it sends.
                raise ValueError(f"{entry!r} is not a host: write its ASCII form {ascii_form!r}")
            raise ValueError(
                f"{entry!r} is not a host: an entry is '*', a host name such as 'pypi.org',"
                " or a dot and a host name such as '.pypi.org' for the domain and its"
                " subdomains"
            )
        return v

    # An answer for a host is remembered under the approval scope `host.<name>`.
    hosts_unlisted: Literal["ask", "deny"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "ask": "Ask the operator, who may answer for the session",
                "deny": "Refuse without asking",
            }
        },
        default="ask",
        description=(
            'what `fetch`, and a jailed command under `sandbox.network = "listed"`, do with a '
            "host outside `sandbox.hosts`; `ask` requires someone to answer and refuses without "
            "an operator; a command's connection is refused and asked about when the command "
            "returns, so an allow lets its rerun through; an answer for the host lasts the "
            "session, an allow only until the next start at a terminal; "
            "`AGENT6_DETACHED_AWAY=approve` allows no host; `deny` with an empty "
            "`sandbox.hosts` withholds `fetch`; machine-state overrides in its `config` table "
            "cannot widen this setting."
        ),
    )

    # A read-only bind-remount; the harness's own commits run outside the jail and are unaffected.
    protect_git: Literal["auto", "on", "off"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "auto": "Protect under full isolation unless git is model-owned",
                "on": "Require read-only git directory bind-remount",
                "off": "Leave git directory writable",
            }
        },
        default="auto",
        description=(
            "Protect `.git/` against jailed commands planting filters for host-side "
            "commits; explicit protection requires full isolation and refuses model-owned "
            "git; automatic protection warns below full isolation; in-process git writes "
            "are refused unless protection is off; a linked worktree's recorded repository "
            "git directory is always granted read-only; write grants inside it refuse "
            "startup."
        ),
    )
    # The cache dir is paths.jail_cache_home, keyed on the repository.
    home: Literal["auto", "tmp", "cache", "host"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "auto": "Each level's own: tmp, cache or host",
                "tmp": "Private temporary home removed with the run",
                "cache": "Persistent private home for this repository",
                "host": "The operator's own HOME, no isolation only",
            }
        },
        default="auto",
        description=(
            "HOME for jailed commands; temporary home uses `/tmp/agent6-home` in private "
            "tmpfs and requires full isolation; cached home uses "
            "`$XDG_CACHE_HOME/agent6/homes/<repo-id>`, created `0700`, refused if loosened, "
            "bound read-write at its real path, under no isolation a directory by convention "
            "only; host home is the operator's own and refuses under a jail; persistent HOME "
            "retains build caches but permits poisoned caches or git aliases to affect later "
            "jailed runs in this repo, never other repos or operator tools."
        ),
    )
    # RLIMIT_DATA rather than RLIMIT_AS so V8, the JVM and ASAN, which reserve address space
    # without committing it, keep working. A guardrail, never a security control; set before
    # exec at every isolation level.
    memory_limit_mib: validation.NoLimitOrPositive = pydantic.Field(
        default=-1,
        description=(
            "per-process `RLIMIT_DATA` data-segment cap in MiB (1024 * 1024 bytes) for jailed "
            "processes and their children; `sandbox.memory_limit_mib = -1`: no cap; explicit cap "
            "to bound a task; cap exceeded: ordinary command error"
        ),
    )
    # On top of /usr /bin /lib /lib64 /etc /dev and the workspace; no effect under `none`.
    extra_read_paths: validation.StrTuple = pydantic.Field(
        default=(),
        description=(
            "absolute paths outside the repo readable and executable at their real locations "
            "(toolchains, conda/Go/Rust/Node interpreters, shared data dirs); mounted for "
            "jailed commands, readable by in-process tools; wider sandbox, only paths needed by "
            "the build"
        ),
    )

    @pydantic.field_validator("extra_read_paths")
    @classmethod
    def _check_extra_read_paths(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        """Refuse a relative path or one with a `..` segment.

        Args:
            v: The configured paths.

        Returns:
            The paths unchanged.

        Raises:
            ValueError: A path is relative or traverses with `..`.
        """
        for p in v:
            if not p.startswith("/"):
                raise ValueError(f"sandbox.extra_read_paths must be absolute: {p!r}")
            # A `..` segment would let a bind mount traverse outside its apparent target.
            if ".." in pathlib.Path(p).parts:
                raise ValueError(f"sandbox.extra_read_paths must not contain '..': {p!r}")
        return v

    # No effect under `none`.
    extra_write_paths: validation.StrTuple = pydantic.Field(
        default=(),
        description=(
            "absolute paths outside the repo readable and writable at their real locations "
            "(build caches, output dirs, sibling checkouts edited by the task); read access "
            "included with write access; wider sandbox, only paths written by the task"
        ),
    )

    @pydantic.field_validator("extra_write_paths")
    @classmethod
    def _check_extra_write_paths(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        """Refuse a relative path or one with a `..` segment.

        Args:
            v: The configured paths.

        Returns:
            The paths unchanged.

        Raises:
            ValueError: A path is relative or traverses with `..`.
        """
        for p in v:
            if not p.startswith("/"):
                raise ValueError(f"sandbox.extra_write_paths must be absolute: {p!r}")
            if ".." in pathlib.Path(p).parts:
                raise ValueError(f"sandbox.extra_write_paths must not contain '..': {p!r}")
        return v

    extra_device_paths: validation.StrTuple = pydantic.Field(
        default=(),
        description=(
            "device nodes under `/dev` exposed read-write (GPU compute: `/dev/nvidiactl`, "
            "`/dev/nvidia0`, `/dev/nvidia-uvm`); default device access only to `/dev/null`, "
            "`/dev/zero`, `/dev/urandom`, `/dev/random` and `/dev/full`; existing character or "
            "block devices required at run start, otherwise startup refused; wider sandbox, "
            "direct hardware access"
        ),
    )

    @pydantic.field_validator("extra_device_paths")
    @classmethod
    def _check_extra_device_paths(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        """Refuse a path outside /dev or one with a `..` segment.

        Args:
            v: The configured paths.

        Returns:
            The paths unchanged.

        Raises:
            ValueError: A path is not under /dev or traverses with `..`.
        """
        for p in v:
            if not p.startswith("/dev/") or ".." in pathlib.Path(p).parts:
                raise ValueError(f"sandbox.extra_device_paths must live under /dev: {p!r}")
        return v

    # Adds to the always-hidden private dirs; the masking rules are in docs/security.md.
    hide_paths: validation.StrTuple = pydantic.Field(
        default=(),
        description=(
            "absolute paths never readable or writable by the run, even under a broader grant; "
            "an entry inside the repository stays out of every tree agent6 commits or compares, "
            "and is hidden at the same path in a run's own worktree; "
            "agent6 config dir and state base always hidden, `secrets.toml` and run history "
            "excluded even from `sandbox.extra_read_paths` granting `$HOME`; data dir and cache "
            "readable for installed skills; in-process refusal at every isolation level; "
            "jailed-command masking: empty dirs and files, mount namespace required; under "
            '`sandbox.isolation = "partial"`: run refused for an unmaskable entry, loud warning '
            "instead for a grant exposing always-hidden dirs; a grant inside an entry: run "
            "refused at every jailed level"
        ),
    )

    @pydantic.field_validator("hide_paths")
    @classmethod
    def _check_hide_paths(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        """Refuse a relative path or one with a `..` segment.

        Args:
            v: The configured paths.

        Returns:
            The paths unchanged.

        Raises:
            ValueError: A path is relative or traverses with `..`.
        """
        for p in v:
            if not p.startswith("/"):
                raise ValueError(f"sandbox.hide_paths must be absolute: {p!r}")
            if ".." in pathlib.Path(p).parts:
                raise ValueError(f"sandbox.hide_paths must not contain '..': {p!r}")
        return v

    @pydantic.model_validator(mode="after")
    def _extra_paths_never_target_private_dirs(self) -> SandboxConfig:
        """Refuse an extra grant at or inside an agent6-private dir.

        A grant containing one (`$HOME`) is allowed, since `full` `sandbox.isolation` masks
        the private dirs out of it and a `partial` run warns.

        Returns:
            The model unchanged.

        Raises:
            pydantic.ValidationError: An extra read or write path resolves inside a private
                dir, refused at its list.
        """
        refusals: list[validation.Refusal] = []
        for key, group in (
            ("extra_read_paths", self.extra_read_paths),
            ("extra_write_paths", self.extra_write_paths),
        ):
            # Resolved on both sides: the launcher binds a symlink's target, as jail_home_refusal.
            inside = (
                (p, d)
                for p in group
                for d in paths.private_dirs()
                if pathlib.Path(p).resolve().is_relative_to(d.resolve())
            )
            if found := next(inside, None):
                p, d = found
                why = (
                    f"sandbox extra path {p!r} is inside the agent6-private dir"
                    f" {str(d)!r} (secrets/state); it never enters the jail."
                    " Grant a different directory."
                )
                refusals.append(((key,), group, why))
        validation.refuse_at_keys(type(self).__name__, refusals)
        return self


def _grant_refusal(key: str, group: tuple[str, ...]) -> str:
    """Return why an MCP server's path grant is refused, or "".

    Args:
        key: The list's key, as the refusal names it.
        group: The paths.

    Returns:
        The first refusal: a user that does not exist, a relative path, or a path inside an
        agent6-private dir.
    """
    for raw in group:
        try:
            validation.refuse_unknown_user(key, raw)
        except ValueError as exc:
            return str(exc)
        if not pathlib.Path(raw).expanduser().is_absolute():
            return (
                f"sandbox paths must be absolute (or start with ~): {raw!r}."
                " A relative one would be resolved against whatever"
                " directory agent6 happened to start in."
            )
    for raw in group:
        # Resolved on both sides: a symlink named here still mounts its target.
        resolved = pathlib.Path(raw).expanduser().resolve()
        for private in paths.private_dirs():
            if resolved.is_relative_to(private.resolve()):
                return (
                    f"sandbox path {raw!r} is inside the agent6-private dir"
                    f" {str(private)!r} (secrets/state); it never enters a"
                    " jail. Grant a different directory."
                )
    return ""


class MCPSandbox(pydantic.BaseModel):
    """The extra grants one spawned MCP server gets beyond a jailed command's sandbox.

    A server is fed model input, so the same launcher confines it the same way; an absent
    block means exactly that sandbox.
    """

    model_config = validation.MODEL_CONFIG

    extra_read_paths: validation.StrTuple = pydantic.Field(
        default=(),
        description=(
            "read and execute paths for this server beyond the run's sandbox (absolute or `~`); "
            "workspace, system dirs, tool dirs and writable `HOME` included without extra "
            "grants; only the server's own data needed here"
        ),
    )
    extra_write_paths: validation.StrTuple = pydantic.Field(
        default=(),
        description="Paths this server may write beyond the run's sandbox (absolute or `~`).",
    )
    # Per server because servers differ: a browser server exists to reach something.
    network: Literal["auto", "none", "session", "host"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "auto": "Private network where supported, otherwise host with warning",
                "none": "Require private disconnected network",
                "session": "Join run network without outside access",
                "host": "Use the machine network",
            }
        },
        default="auto",
        description=(
            "Server network; automatic mode warns when private networking is unsupported; "
            "explicit disconnected networking refuses rather than falling back; session "
            "networking permits access to the run's background dev servers."
        ),
    )
    unconfined: bool = pydantic.Field(
        default=False,
        description=(
            "no sandbox for a server needing arbitrary host access; refused alongside any other "
            "field in this block, no partial application"
        ),
    )

    @pydantic.model_validator(mode="after")
    def _escape_hatch_is_exclusive(self) -> MCPSandbox:
        """Refuse a relative or private-dir path, and any grant beside `unconfined`.

        Returns:
            The model unchanged.

        Raises:
            pydantic.ValidationError: A path is relative, names a user that does not exist or
                resolves inside an agent6-private dir, refused at its list; or `unconfined` is
                set with paths or a network, refused at `unconfined`, at each path list, and at
                `network` when it is `host`.
        """
        groups = (
            ("extra_read_paths", self.extra_read_paths),
            ("extra_write_paths", self.extra_write_paths),
        )
        if not self.unconfined:
            refusals = [
                ((key,), group, why) for key, group in groups if (why := _grant_refusal(key, group))
            ]
            validation.refuse_at_keys(type(self).__name__, refusals)
            return self
        stated = [key for key, group in groups if group]
        if self.network != "auto":
            stated.append("network")
        if stated:
            # A `none` or `session` network stays: `auto` may fall back to the host network.
            dropped = [key for key in stated if key != "network" or self.network == "host"]
            validation.refuse_at(
                self,
                f"unconfined = true means no sandbox at all, so {', '.join(stated)}"
                " cannot also apply. Drop unconfined, or drop the rest.",
                "unconfined",
                *dropped,
            )
        return self


class MCPServerEntry(pydantic.BaseModel):
    """One MCP (Model Context Protocol) server, spawned at run start or connected to.

    A spawned server speaks JSON-RPC 2.0 over stdio as a jailed child with the curated
    environment a `[notify]` hook gets, never the agent6 process's own environ; its argv is
    operator-controlled and never carries LLM output. The model sees each of its tools as
    `mcp__<name>__<tool>` and the server validates the arguments itself: agent6 forwards
    them verbatim. A crash, hang or malformed reply is a tool failure, not an agent crash.
    """

    model_config = validation.MODEL_CONFIG

    command: validation.Argv = pydantic.Field(
        default=(),
        description=(
            "argv of a spawned stdio MCP server; jailed like a command, plus `sandbox` grants; "
            "exactly one of `command` or `url` required"
        ),
    )
    url: str = pydantic.Field(
        default="",
        description=(
            "operator-run http(s) MCP endpoint; connection only, environment and confinement "
            "outside agent6's control; exactly one of `command` or `url` required"
        ),
    )
    # Named, never inlined: a secret in a config file is a secret in a backup.
    token_env: str = pydantic.Field(
        default="",
        description=(
            "bearer-token environment variable for a `url` server, named rather than inlined, "
            "never logged; token readable on the wire over plaintext `http://` to a "
            "non-loopback host; approval in `mcp add`, warning on every run starting it"
        ),
    )
    oauth_client_id: str = pydantic.Field(
        default="",
        description=(
            "client id registered by hand at a `url` server's sign-in service; "
            '`oauth_client_id = ""`: agent6 registers its own client'
        ),
    )
    enabled: bool = pydantic.Field(
        default=True,
        description=(
            "`false` withholds this server's tools from the model without deleting the entry."
        ),
    )
    pass_env: validation.PassEnv = pydantic.Field(
        default=(),
        description=(
            "Environment variables a spawned server needs, by name; everything else is agent6's "
            "curated base environment; provider `api_key_env` names and "
            "`AGENT6_WEB_SECRET` are refused."
        ),
    )
    sandbox: MCPSandbox | None = pydantic.Field(
        default=None,
        description=(
            "extra grants for a spawned server beyond a jailed command's sandbox; unset: "
            "exactly that sandbox; `url` server: operator's process, confinement at its launch "
            "site"
        ),
    )
    # A server's tools do things agent6 cannot classify, so the default is a command's: ask.
    approve: Literal["ask", "allow"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "ask": "Prompt before each server tool call",
                "allow": "Call server tools without prompting",
            }
        },
        default="ask",
        description=(
            "Approval policy for this server's tools; prompts show the model's arguments; "
            'session answer "allow all": this server only for the run, not command tools '
            "or sibling servers; "
            '"deny all": tools withdrawn from the next turn; `--auto-approve`: `approve = '
            '"allow"` for the run; no deny mode, tools withheld with `enabled = false`'
        ),
    )
    protocol_version: protocol.VersionSetting = pydantic.Field(
        default="auto",
        description="MCP revision: probe in auto, or require this revision without probing.",
        json_schema_extra={
            "choice_meanings": {
                "auto": "Probe for the newest shared revision",
                **{
                    v: (
                        "Use stateless requests"
                        if protocol.stateless(v)
                        else "Require this handshake revision"
                    )
                    for v in protocol.PROTOCOL_VERSIONS
                },
            }
        },
    )
    startup_timeout_s: float = pydantic.Field(
        gt=0.0,
        default=10.0,
        description=(
            "Seconds to wait for discovery, the handshake or a page of tools; a stdio server gets "
            f"at most {protocol.DISCOVER_WAIT_S:g} seconds to answer discovery."
        ),
    )
    call_timeout_s: float = pydantic.Field(
        gt=0.0,
        default=60.0,
        description=(
            "Seconds one `tools/call` may take before it fails; a spawned server is restarted "
            "after a timeout; a call starts at most one replacement; if the server exited or "
            "its replacement timed out, the next call restarts it."
        ),
    )
    http_trust_env: bool = pydantic.Field(
        default=False,
        description=(
            "ambient `HTTP(S)_PROXY`, `.netrc` and `SSL_CERT_FILE` for a `url` server and the "
            "sign-in metadata under its origin; "
            "`http_trust_env = false`: no proxy routing of a local server's bearer token; "
            "opt-in for a server reachable only through the environment's proxy; "
            "a sign-in dials the sign-in service directly, so a network that reaches it only "
            "through a proxy cannot sign in"
        ),
    )

    @pydantic.model_validator(mode="after")
    def _one_transport(self) -> MCPServerEntry:
        """Refuse an entry with both or neither transport, or a field of the other transport.

        Returns:
            The model unchanged.

        Raises:
            ValueError: `command` and `url` both set or both empty, or `oauth_client_id` with
                `token_env`.
            pydantic.ValidationError: A `url` that fails `validate_base_url`, or a `url`-only
                field on a spawned server and the reverse, refused at the field.
        """
        if bool(self.command) == bool(self.url):
            # At the entry: refused at both keys, `config fix` would drop both and leave neither.
            raise ValueError("set exactly one of `command` (spawn) or `url` (connect)")
        spawned = not self.url
        rules: list[tuple[str, object, str]] = [
            (
                "token_env",
                self.token_env and spawned,
                "token_env is for `url` servers; a spawned one uses pass_env",
            ),
            (
                "sandbox",
                self.sandbox is not None and not spawned,
                "a [sandbox] block confines a server agent6 spawns; a `url` one"
                " is your own process, so confine it where you start it",
            ),
            # Nothing is spawned, so there is no environment to pass.
            (
                "pass_env",
                self.pass_env and not spawned,
                "pass_env is for spawned servers; a `url` one uses token_env",
            ),
            (
                "http_trust_env",
                self.http_trust_env and spawned,
                "http_trust_env is for `url` servers; a spawned one has no http client",
            ),
            (
                "oauth_client_id",
                self.oauth_client_id and spawned,
                "oauth_client_id is for `url` servers; a spawned one takes credentials from its"
                " environment",
            ),
        ]
        if not spawned:
            try:
                validate_base_url(self.url, "url")
            except ValueError as exc:
                rules.insert(0, ("url", True, str(exc)))
        refused: dict[str, str] = {}
        for key, broken, reason in rules:
            if broken:
                refused.setdefault(key, reason)
        validation.refuse_at_keys(
            type(self).__name__, [((key,), getattr(self, key), r) for key, r in refused.items()]
        )
        if self.oauth_client_id and self.token_env:
            # At the entry: a dropped `oauth_client_id` would leave the fixed token to send.
            raise ValueError(
                "oauth_client_id is for a sign-in; a server with token_env sends a fixed token"
                " and never signs in"
            )
        return self

    @pydantic.field_validator("oauth_client_id")
    @classmethod
    def _check_client_id(cls, v: str) -> str:
        """Refuse a client id with a character outside printable ASCII, or a long one.

        Args:
            v: The configured client id.

        Returns:
            The client id unchanged.

        Raises:
            ValueError: A character is not printable ASCII, or the id is past `_CLIENT_ID_MAX`.
        """
        if len(v) > _CLIENT_ID_MAX or not all(" " <= ch <= "~" for ch in v):
            raise ValueError(
                f"oauth_client_id must be printable ASCII of at most {_CLIENT_ID_MAX} characters"
            )
        return v

    @property
    def effective_network(self) -> Literal["auto", "none", "session", "host"]:
        """The network this server joins; an absent `[sandbox]` table reads as `auto`."""
        return self.sandbox.network if self.sandbox else "auto"

    @property
    def jailed(self) -> bool:
        """Whether agent6 spawns this server in its jail: never a `url` or `unconfined` one."""
        return not self.url and not (self.sandbox is not None and self.sandbox.unconfined)


def validate_base_url(url: str, field: str = "base_url") -> None:
    """Refuse a provider or MCP server URL that is not http(s) with a host and a valid port.

    The usual paste error is an API key or a bare host in the field, which would otherwise
    fail much later as an opaque HTTP error.

    Args:
        url: The configured URL.
        field: The field name for the message.

    Raises:
        ValueError: No http(s) scheme, no host, userinfo, a fragment, or an out-of-range port.
    """
    try:
        parts = parse.urlsplit(url)
        port = parts.port  # raises ValueError on an out-of-range port
    except ValueError as exc:
        raise ValueError(f"invalid {field} {url!r}: {exc}") from exc
    if parts.scheme not in ("http", "https"):
        raise ValueError(f"{field} {url!r} must start with http:// or https://")
    if not parts.hostname:
        raise ValueError(f"{field} {url!r} has no host")
    if parts.username is not None or parts.password is not None:
        raise ValueError(f"{field} {url!r} carries userinfo; credentials never ride a URL")
    if parts.fragment:
        raise ValueError(f"{field} {url!r} carries a fragment, which no request can send")
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"{field} {url!r} has an invalid port")


def is_cleartext_url(url: str) -> bool:
    """Return whether the URL dials plain http.

    The parsed scheme is compared, never a prefix: `HTTP://` would evade a prefix match while
    the client still dialled cleartext.

    Args:
        url: The URL.

    Returns:
        True when the scheme is http.
    """
    return parse.urlsplit(url).scheme == "http"


def is_loopback_url(url: str) -> bool:
    """Return whether the URL's host is this machine.

    The parsed hostname is checked, never a prefix: `127.evil.com` resolves wherever its owner
    points it. Loopback is the one case where plain http with a credential is not readable on
    the wire.

    Args:
        url: The URL.

    Returns:
        True when the host is loopback.
    """
    return surface_config.is_loopback_host(parse.urlsplit(url).hostname or "")


def mcp_server_name_refusal(name: str) -> str:
    """Return why the name cannot be an MCP server key, or "".

    Routing splits `mcp__<name>__<tool>` on the first `__` after the prefix, so the key is
    identifier-shaped, `__`-free and does not end in `_` (`a_` makes `mcp__a___t`, which splits
    as `a`). A leading `_` is fine: the prefix is cut first. `agent6 mcp add` refuses on this
    before it writes: the name becomes a TOML table header, and one carrying `]` and a newline
    could open a table of its own choosing.

    Args:
        name: The proposed key.

    Returns:
        The refusal, or "" when the name is valid.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        # An ASCII fullmatch: no Unicode look-alikes, no trailing newline.
        return f"[mcp.servers.<name>] keys must be [A-Za-z0-9_-]+: {name!r}"
    if "__" in name or name.endswith("_"):
        return (
            "[mcp] server name must not contain '__' or end in '_' (the model's tool name"
            f" mcp__<server>__<tool> splits at the first '__'): {name!r}"
        )
    return ""


class MCPConfig(pydantic.BaseModel):
    """The `[mcp]` table.

    `servers` is keyed by name like `[providers.<name>]`: duplicates are unrepresentable, a
    repo overlay can flip one server without restating the rest, and `config set` reaches
    the leaves.
    """

    model_config = validation.MODEL_CONFIG

    enabled: bool = pydantic.Field(
        default=False,
        description=(
            "Master switch for MCP servers: `false` means no `mcp__*` tools reach the model, "
            "whatever `[mcp.servers]` lists."
        ),
    )
    servers: dict[str, MCPServerEntry] = pydantic.Field(
        default_factory=dict,
        description=(
            "MCP servers by name (`[mcp.servers.<name>]`); their tools reach the model as "
            "`mcp__<name>__<tool>` in run mode when `enabled` is on."
        ),
    )

    @pydantic.field_validator("servers")
    @classmethod
    def _valid_server_names(cls, v: dict[str, MCPServerEntry]) -> dict[str, MCPServerEntry]:
        """Refuse a server key `mcp_server_name_refusal` rejects.

        Args:
            v: The servers by name.

        Returns:
            The map unchanged.

        Raises:
            pydantic.ValidationError: Each key that is not identifier-shaped or contains `__`,
                at its own key.
        """
        refusals = (
            ((name,), srv, why) for name, srv in v.items() if (why := mcp_server_name_refusal(name))
        )
        validation.refuse_at_keys(cls.__name__, refusals)
        return v

    @property
    def enabled_servers(self) -> dict[str, MCPServerEntry]:
        """The servers a run starts: every `enabled` entry while the table's `enabled` is on."""
        if not self.enabled:
            return {}
        return {name: srv for name, srv in self.servers.items() if srv.enabled}
