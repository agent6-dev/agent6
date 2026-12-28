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
from agent6.mcp import names, protocol

# RFC 6749 sets no length; 255 holds a real client id and refuses a paste of something else.
_CLIENT_ID_MAX = 255
# Where uv, pipx and cargo put programs, and what their links in `~/.local/bin` lead to.
DEFAULT_TOOL_PATHS = (
    "/opt/pipx",
    "/usr/local",  # Some systems link this out of /usr.
    "~/.cargo/bin",
    "~/.local/bin",
    "~/.local/share/pipx",
    "~/.local/share/uv/python",
    "~/.local/share/uv/tools",
)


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
            "How jailed commands are confined; an explicit `full` or `partial` refuses a host that "
            "cannot provide it"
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
            "The network jailed commands join; `session` and `listed` need `full` isolation and "
            "refuse otherwise"
        ),
    )
    # `auto` is resolved in tools.target_policy.resolve_run_commands.
    run_commands: Literal["auto", "allow", "deny", "ask"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "auto": "Allow under full isolation without the host network, else ask",
                "allow": "Allow command tools and verification",
                "deny": "Withhold command tools and verification",
                "ask": "Ask permission before each call",
            }
        },
        default="auto",
        description=(
            "Permission for `run_command`, `run_verify_command` and `run_metric_command`; in `ask` "
            "and `plan` modes `allow` and `auto` act as `ask`, unless `sandbox.protect_workspace` "
            "keeps the workspace read-only there"
        ),
    )
    # Hosts, never URL prefixes: a prefix invites `evil.com/docs.python.org`.
    # A GET can encode data in its path, so an unlisted host is asked about.
    hosts: validation.StrTuple = pydantic.Field(
        default=(),
        description=(
            "Hosts `fetch` may read without asking and jailed commands may reach over https "
            'with `sandbox.network = "listed"`; `pypi.org`: one host; `.pypi.org`: also '
            "its subdomains; `*`: any public host"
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
            ValueError: An entry is not `*`, a host name, or a dot and a host name. The message
                quotes `validation.shown_url`.
        """
        for entry in v:
            if net_safety.is_entry(entry):
                continue
            shown = validation.shown_url(entry)
            if shown is not None and net_safety.is_entry(shown):
                # The entry is valid without the part before its `@`: that part is at fault.
                raise ValueError(
                    f"an entry holds a user or a password: write the host alone, {shown!r}"
                )
            quoted = "an entry (not shown)" if shown is None else repr(shown)
            dot = "." if entry.startswith(".") else ""
            ascii_form = dot + (net_safety.ascii_host(entry.removeprefix(".")) or "")
            if not entry.isascii() and net_safety.is_entry(ascii_form):
                # A fetch matches the ASCII host it sends.
                raise ValueError(f"{quoted} is not a host: write its ASCII form {ascii_form!r}")
            raise ValueError(
                f"{quoted} is not a host: an entry is '*', a host name such as 'pypi.org',"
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
            "Access to hosts outside `sandbox.hosts` for `fetch` and jailed commands "
            'with `sandbox.network = "listed"`; `ask` needs an answer even in away mode '
            "`approve`; `deny` with an empty list hides `fetch`"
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
            "Keep `.git` read-only to jailed commands, so none can plant a filter that agent6's "
            "own commit then runs on the host; `on` needs `full` isolation and refuses "
            '`git.control = "model"`'
        ),
    )
    # A read-only bind-remount of the whole workspace; answered in
    # tools.target_policy.workspace_protected.
    protect_workspace: Literal["auto", "on", "off"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "auto": "Protect under full isolation",
                "on": "Require a read-only workspace in ask and plan modes",
                "off": "Leave the workspace writable; commands ask there",
            }
        },
        default="auto",
        description=(
            "Keep the workspace read-only to jailed commands in `ask` and `plan` modes, where "
            "`sandbox.run_commands` then applies as in `run` mode; a command that writes a cache "
            "or a build folder into the workspace fails; `auto` leaves it writable for an "
            "execution that has a worktree setup command to run; `on` needs `full` isolation"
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
            "HOME for jailed commands; `tmp` needs `full` isolation and `host` refuses under a "
            "jail; a `cache` home persists, so a file one run leaves there reaches later jailed "
            "runs in this repository"
        ),
    )
    # RLIMIT_DATA rather than RLIMIT_AS so V8, the JVM and ASAN, which reserve address space
    # without committing it, keep working. A guardrail, never a security control; set before
    # exec at every Linux isolation level.
    memory_limit_mib: validation.NoLimitOrPositive = pydantic.Field(
        default=-1,
        description=(
            "Per-process data-segment cap (`RLIMIT_DATA`) in MiB for Linux commands and their "
            "children, including in a container; going over it is an ordinary command error; "
            "local macOS commands require `-1` (no cap)"
        ),
    )
    pass_env: validation.PassEnv = pydantic.Field(
        default=(),
        description=(
            "Environment variables sandboxed commands receive, by name, under `partial` and `full` "
            "`sandbox.isolation`; under `none` commands inherit agent6's environment; provider "
            "`api_key_env` names and `AGENT6_WEB_SECRET` are refused"
        ),
    )
    # For commands alone: the file tools read none of these. No effect under `none`.
    tool_paths: validation.StrTuple = pydantic.Field(
        default=DEFAULT_TOOL_PATHS,
        description=(
            "Folders whose programs jailed commands may read and run, read-only; the default is "
            "`/usr/local` and where uv, pipx and cargo put programs; an entry that does not exist "
            "is skipped; a link that leads out of these folders does not work in the jail; each "
            "must be absolute or start with `~`, with no `..` segment, or config load refuses"
        ),
    )

    @pydantic.field_validator("tool_paths")
    @classmethod
    def _check_tool_paths(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        """Refuse a relative path, one with a `..` segment, or a `~user` that does not exist.

        Args:
            v: The configured paths.

        Returns:
            The paths unchanged.

        Raises:
            ValueError: A path neither is absolute nor starts with `~`, traverses with `..`, or
                names a user that does not exist.
        """
        for p in v:
            if not p.startswith(("/", "~")):
                raise ValueError(f"sandbox.tool_paths must be absolute or start with '~': {p!r}")
            if ".." in pathlib.Path(p).parts:
                raise ValueError(f"sandbox.tool_paths must not contain '..': {p!r}")
            validation.refuse_unknown_user(p)
        return v

    # On top of /usr /bin /lib /lib64 /etc /dev and the workspace; no effect under `none`.
    extra_read_paths: validation.StrTuple = pydantic.Field(
        default=(),
        description=(
            "Paths outside the repository that jailed commands and the file tools may read and "
            "run, at their real locations, such as toolchains and shared data; grant only what the "
            "build needs; each must be an absolute path with no `..` segment, or config load "
            "refuses"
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
            "Paths outside the repository that jailed commands and the file tools may read and "
            "write, at their real locations, such as build caches and sibling checkouts; grant "
            "only what the task writes; each must be an absolute path with no `..` segment, or "
            "config load refuses"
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
            "Device nodes under `/dev` that jailed commands may read and write directly, such as "
            "`/dev/nvidiactl`, `/dev/nvidia0` and `/dev/nvidia-uvm` for GPU compute; each must "
            "be a path under `/dev`, or config load refuses; each must exist as a character or "
            "block device, or the run refuses; `full` refuses `/dev/ptmx` and any path in "
            "`/dev/pts` or `/dev/shm`, where the jail has its own"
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
            "Paths the file tools refuse at every `sandbox.isolation`; for commands, `full` masks "
            "them and refuses a start where a command could move one, or change a link in its "
            "name, `partial` and `container` refuse a start that would expose one, and `none` "
            "leaves them unrestricted; an entry inside the repository also stays out of every "
            "tree agent6 commits or compares; each must be an absolute path with no `..` segment, "
            "or config load refuses"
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
            pydantic.ValidationError: A tool path or an extra read or write path resolves inside
                a private dir, refused at its list.
        """
        refusals: list[validation.Refusal] = []
        for key, group in (
            ("tool_paths", self.tool_paths),
            ("extra_read_paths", self.extra_read_paths),
            ("extra_write_paths", self.extra_write_paths),
        ):
            # Resolved on both sides: the launcher binds a symlink's target, as jail_home_refusal.
            inside = (
                (p, d)
                for p in group
                for d in paths.private_dirs()
                if pathlib.Path(p).expanduser().resolve().is_relative_to(d.resolve())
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
            validation.refuse_unknown_user(raw)
        except ValueError as exc:
            return f"{key}: {exc}"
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
            "Paths this server may read and run beyond the run's sandbox (absolute or `~`); the "
            "workspace, system and tool directories and a writable HOME need no grant"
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
        description=("The network this server joins"),
    )
    unconfined: bool = pydantic.Field(
        default=False,
        description=(
            'Run on the host without a jail; requires empty path lists and `network = "auto"`; '
            "`ask` and `plan` refuse an unconfined server under `full`"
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
    operator-controlled and never carries LLM output. The model sees each offered tool as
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
            "The environment variable holding a `url` server's bearer token, never logged; over "
            "plain `http://` off this machine the token is readable, so `mcp add` asks and each "
            "run warns"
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
    tools: Literal["all"] | validation.StrTuple = pydantic.Field(
        json_schema_extra={"choice_meanings": {"all": "Offer every usable tool"}},
        default="all",
        description='Server tool names to offer, "all" for every usable tool or [] for none',
    )
    pass_env: validation.PassEnv = pydantic.Field(
        default=(),
        description=(
            "Variables passed from your environment to a spawned server by name; excludes "
            "provider `api_key_env` names, `AGENT6_WEB_SECRET` and names set for this server "
            "in `secrets.toml`."
        ),
    )
    sandbox: MCPSandbox | None = pydantic.Field(
        default=None,
        description=(
            "Extra grants for a spawned server; `ask` and `plan` keep its workspace read-only "
            "under `full`; a `url` server runs under its own policy"
        ),
    )
    # A server's tools do things agent6 cannot classify, so the default is a command's: ask.
    approve: Literal["ask", "allow"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "ask": "Prompt before each server tool call",
                "allow": "Skip prompts in run only",
            }
        },
        default="ask",
        description=(
            "Approval for this server's tool calls; `--auto-approve` skips prompts for this "
            "invocation; `enabled = false` withholds the tools"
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
            "Seconds before a `tools/call` fails; each call can restart a spawned server "
            "once, after a timeout or if it finds the server has exited"
        ),
    )
    http_trust_env: bool = pydantic.Field(
        default=False,
        description=(
            "Let a `url` server's connection and the sign-in metadata on its origin use the "
            "environment's `HTTP(S)_PROXY`, `.netrc` and `SSL_CERT_FILE`; `false` keeps a local "
            "server's token off any proxy"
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

    @pydantic.field_validator("tools", mode="wrap")
    @classmethod
    def _check_tools(
        cls, v: object, validate: pydantic.ValidatorFunctionWrapHandler
    ) -> Literal["all"] | tuple[str, ...]:
        """Return the selection in name order or refuse it at the `tools` key.

        Args:
            v: The server's tool selection.
            validate: The field's type check.

        Returns:
            `"all"` or the distinct names to match against `tools/list`.

        Raises:
            ValueError: The selection has the wrong shape or a blank name or glob pattern.
        """
        try:
            tools: Literal["all"] | tuple[str, ...] = validate(v)
        except pydantic.ValidationError:
            raise ValueError('use "all" or an array of server tool names') from None
        if tools == "all":
            return tools
        for name in tools:
            if not name.strip() or any(ch in name for ch in "*?["):
                raise ValueError("use nonblank server tool names without '*', '?' or '['")
        return tuple(sorted(set(tools)))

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
        ValueError: No http(s) scheme, missing host, braces in the host, userinfo, a fragment,
            or an out-of-range port. The message holds no user and no password.
    """
    shown = validation.shown_url(url)
    if shown is None:
        raise ValueError(f"invalid {field}: not a URL with a valid port")
    parts = parse.urlsplit(url)
    port = parts.port
    if parts.scheme not in ("http", "https"):
        raise ValueError(f"{field} {shown!r} must start with http:// or https://")
    if not parts.hostname:
        raise ValueError(f"{field} {shown!r} has no host")
    if placeholder := re.search(r"\{[^{}]*\}|[{}]", parts.hostname):
        raise ValueError(f"{field} {shown!r} has {placeholder[0]!r} in its host")
    if parts.username is not None or parts.password is not None:
        raise ValueError(
            f"{field} {shown!r} carries userinfo (not shown); credentials never ride a URL"
        )
    if parts.fragment:
        raise ValueError(f"{field} {shown!r} carries a fragment, which no request can send")
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"{field} {shown!r} has an invalid port")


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

    `agent6 mcp add` checks before it writes: a key carrying `]` and a newline could open
    a TOML table of its own choosing.

    Args:
        name: The proposed key.

    Returns:
        The refusal, or "" when the name is valid.
    """
    problem = names.server_name_problem(name)
    return f"{problem}: {name!r}" if problem else ""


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
    acp_stdio_servers: bool = pydantic.Field(
        default=False,
        description=(
            "Allow the ACP client's stdio programs to start before tool approval; "
            "requires `mcp.enabled = true`"
        ),
    )
    acp_http_servers: bool = pydantic.Field(
        default=False,
        description=(
            "Allow the ACP client to choose HTTP MCP endpoints and headers; "
            "requires `mcp.enabled = true`; "
            "discovery contacts the endpoints outside the jail before tool approval; "
            "anyone on the network path can read plain HTTP requests"
        ),
    )
    tool_search_threshold: int = pydantic.Field(
        default=10,
        ge=0,
        description=(
            "Above this many offered MCP tools across all servers, load definitions on search; "
            "0 turns search off; Claude Code always gets the full list"
        ),
    )
    servers: dict[str, MCPServerEntry] = pydantic.Field(
        default_factory=dict,
        description=(
            "Configured servers (`[mcp.servers.<name>]`); enabled tools appear as "
            "`mcp__<name>__<tool>` in `run`, `ask` and `plan`"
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
