# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Minimal MCP (Model Context Protocol) client over stdio or HTTP.

agent6 spawns each configured stdio server as a long-lived subprocess and speaks JSON-RPC 2.0
over its pipes. It probes with `server/discover` and uses per-request metadata or an older
`initialize` handshake. It advertises no client capabilities. Only handshake servers can send
requests: `ping` gets `{}` and other requests get -32601. Notifications are dropped.

Threat model: a server is a jailed child by default (its own `[mcp.servers.<name>.sandbox]`
policy; `unconfined = true` opts out) under a curated env that never carries the provider API
keys; `pass_env` adds named vars and `secrets.toml` supplies this server's keys. The execution
roster supplies the argv. The LLM influences only the arguments of `tools/call`, which
the server validates and agent6 forwards verbatim. A crashing, hanging, malformed or oversized
server never takes the agent down: every call has a timeout and surfaces an `MCPError`, which
the dispatcher turns into a failed tool result.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import queue
import subprocess
import threading
from collections.abc import Callable, Iterable
from typing import Any, Literal

from agent6 import child_env, kinds, portable
from agent6.mcp import names, protocol, redaction
from agent6.sandbox import jail, jail_launcher, jail_network
from agent6.sessions import ipc_approvals
from agent6.tools import mcp_calls, mcp_catalog, mcp_handshake, mcp_http, mcp_rpc, mcp_wire


@dataclasses.dataclass(frozen=True, slots=True)
class MCPStartFailure:
    """A server that did not start.

    Recorded rather than only logged: under an editor, stderr is a pane nobody watches.
    """

    name: str
    error: str


def _spawn_server(
    command: tuple[str, ...],
    policy: kinds.JailPolicy | None,
    pass_env: tuple[str, ...],
    session_net: jail_network.SessionNetwork | None = None,
    *,
    env: tuple[tuple[str, str], ...] = (),
) -> jail.JailedProcess:
    """Start one stdio server through the jail, or at the `none` level when opted out.

    Both paths are `spawn_in_jail`, the launcher and policy a jailed command gets; a second
    confinement stack would drift. Stderr is a pipe the caller drains, capped: everything that
    goes wrong before the handshake says so there and nowhere else, and an undrained pipe blocks
    the writer at 64 KB.

    Args:
        command: The server's argv from config.
        policy: The sandbox policy, or None for a `url` or `unconfined` server.
        pass_env: The env vars an unconfined server keeps by name.
        session_net: The run's session network, for a policy that joins it.
        env: The literal values to add when there is no policy.

    Returns:
        The running process.

    Raises:
        JailUnavailableError: The jail cannot confine the server.
        OSError: The command could not be started.
    """
    if policy is not None:
        return jail.spawn_in_jail(
            policy,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            session_net=session_net,
        )
    # The opt-out is the same spawner's `none` level: its own session, tied to the agent by
    # PDEATHSIG, registered so a sibling's sweep spares it. A curated env keeps provider keys out.
    child = child_env.curated_env(passthrough=pass_env, extra=dict(env), desktop=True)
    unconfined = kinds.JailPolicy(
        cwd=pathlib.Path.cwd(),
        argv=command,
        isolation="none",
        env=tuple(sorted(child.items())),
    )
    return jail.spawn_in_jail(
        unconfined, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )


type MCPOrigin = Literal["config", "editor"]


@dataclasses.dataclass(frozen=True, slots=True, repr=False)
class MCPServerSpec:
    """The startup and approval policy for one MCP server.

    Attributes:
        name: The server's tool namespace.
        origin: Who supplied the server.
        approve: The call policy after execution overrides.
        tools: The server tool names to offer, or `"all"` for every usable tool.
        command: The argv to spawn.
        startup_timeout_s: The handshake's timeout.
        call_timeout_s: Each tool call's timeout.
        pass_env: The env vars the server needs by name; naming each keeps a provider key out.
        env: Literal entries from the editor or this server's `secrets.toml` table.
        refusal: Why the server cannot start, empty when its settings are usable.
        http: The transport for a server the operator runs, in place of `command`.
        policy: The sandbox policy, built by the caller from the same `jail_policy` a command
            uses; None for a `url` server or `[mcp.servers.<n>.sandbox].unconfined`.
    """

    name: str
    command: tuple[str, ...]
    startup_timeout_s: float
    call_timeout_s: float
    pass_env: tuple[str, ...] = ()
    http: mcp_http.HttpTransport | None = None
    policy: kinds.JailPolicy | None = None
    protocol_version: str = "auto"
    origin: MCPOrigin = "config"
    approve: Literal["ask", "allow"] = "ask"
    env: tuple[tuple[str, str], ...] = ()
    refusal: str = ""
    tools: Literal["all"] | tuple[str, ...] = "all"

    def __post_init__(self) -> None:
        if problem := names.server_name_problem(self.name):
            raise mcp_rpc.MCPError(problem)
        if self.origin == "editor" and self.approve != "ask":
            raise mcp_rpc.MCPError("Editor MCP servers require approval")

    @property
    def scope(self) -> str:
        """The standing answer belongs to this origin and this name."""
        prefix = (
            ipc_approvals.EDITOR_MCP_SCOPE_PREFIX
            if self.origin == "editor"
            else ipc_approvals.MCP_SCOPE_PREFIX
        )
        return prefix + self.name


@dataclasses.dataclass(repr=False)
class _MCPServer:
    """One running MCP server: its process, an id counter and a reader thread.

    Attributes:
        name: The server's name in config.
        command: The argv to spawn.
        selected_tools: The names to match in each listing, or None for all tools.
        startup_timeout_s: The handshake's timeout.
        call_timeout_s: Each tool call's timeout.
        pass_env: The env vars the server keeps by name.
        policy: The sandbox policy; None for a `url` server or an explicit `unconfined = true`.
        session_net: The run's session network, for a policy that joins it.
        http: The transport for a server the operator runs; agent6 then owns none of its
            environment, lifetime or confinement.
    """

    name: str
    command: tuple[str, ...]
    startup_timeout_s: float
    call_timeout_s: float
    pass_env: tuple[str, ...] = ()
    policy: kinds.JailPolicy | None = None
    session_net: jail_network.SessionNetwork | None = None
    http: mcp_http.HttpTransport | None = None
    version_setting: str = "auto"
    origin: MCPOrigin = "config"
    selected_tools: frozenset[str] | None = None
    protocol_version: str = ""
    logger: Callable[[str], None] | None = None
    probe_notice: str = ""
    private: redaction.Redactor = redaction.EMPTY
    env: tuple[tuple[str, str], ...] = ()
    stdio_credentials: redaction.Redactor = redaction.EMPTY
    # Set once `notifications/initialized` is sent; a handshake revision takes requests only then.
    handshake_finished: bool = False
    proc: jail.JailedProcess | None = None
    # The tail of stderr, drained by a thread and read only to explain a failure.
    errors: list[bytes] = dataclasses.field(default_factory=list)
    # Pids the sweep of each close could not kill, handed to the manager with the last close's.
    _survivors: set[int] = dataclasses.field(default_factory=set)
    next_id: int = 1
    id_lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    # One slot per in-flight request, registered before the write and filled only while
    # registered, so a late or unsolicited reply is dropped and the map stays bounded.
    pending: dict[int, dict[str, object] | None] = dataclasses.field(default_factory=dict)
    pending_cv: threading.Condition = dataclasses.field(default_factory=threading.Condition)
    # A request snapshots the counter at registration: only a later drop explains its timeout.
    last_dropped_line: tuple[int, str] = (0, "")
    reader: threading.Thread | None = None
    # Every message for a stdio server's stdin, in order, for its one writer; None ends it.
    outbox: mcp_wire.Outbox | None = None
    stderr_reader: threading.Thread | None = None
    reader_stop: threading.Event = dataclasses.field(default_factory=threading.Event)
    _tools: tuple[mcp_catalog.MCPToolDescriptor, ...] = ()
    _skipped: tuple[mcp_catalog.MCPToolSkip, ...] = ()
    # Bumped under `_restart_lock` by the caller that replaces the process: a request in flight
    # under another caller ends as MCPRestarted the moment it changes.
    generation: int = 0
    _restart_lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    _needs_start: bool = False  # a failed or deferred restart, not an explicit close
    # Releases the keeper thread a restart spawned the process from; set by `close`.
    _keeper_release: threading.Event | None = None

    @property
    def credentials(self) -> redaction.Redactor:
        """Filter known credentials even on success, but keep ordinary inputs like paths."""
        return self.http.credentials if self.http is not None else self.stdio_credentials

    @property
    def redactor(self) -> redaction.Redactor:
        """Cover credentials and other inputs in diagnostics."""
        if self.http is not None:
            return self.http.redactor
        return self.private

    def start(self) -> None:
        """Spawn the process, or connect over HTTP, and run the handshake.

        Raises:
            MCPError: The server is already started, could not be spawned, or failed the
                handshake; the process is terminated.
        """
        if self.proc is not None:
            raise mcp_rpc.MCPError(f"server {self.name!r} already started")
        try:
            if self.http is None:
                self._spawn()
            if self.version_setting == "auto":
                mcp_handshake.negotiate(self)
            elif protocol.stateless(self.version_setting):
                self.protocol_version = self.version_setting
            else:
                mcp_handshake.initialize(self, self.version_setting)
            mcp_calls.refresh_tools(self)
        except mcp_rpc.MCPError:
            self.close()
            raise

    def _spawn(self) -> None:
        """Open the stdio pipes and start their readers and writer.

        Raises:
            MCPError: The process could not start.
        """
        self.reader_stop.clear()
        self.errors = []
        if self.pass_env:
            env = dict(self.policy.env) if self.policy is not None else os.environ
            self.private = self.private.including(env.get(key, "") for key in self.pass_env)
        try:
            self.proc = _spawn_server(
                self.command, self.policy, self.pass_env, session_net=self.session_net, env=self.env
            )
        except (OSError, jail_launcher.JailUnavailableError) as exc:
            # OSError quotes the filename, so filter it before a newline becomes two characters.
            if isinstance(exc, OSError) and isinstance(exc.filename, str) and exc.strerror:
                detail = str(
                    OSError(
                        exc.errno, self.private.text(exc.strerror), self.private.text(exc.filename)
                    )
                )
            else:
                detail = self.private.text(str(exc))
            raise mcp_rpc.MCPError(
                f"could not spawn MCP server {self.name!r}: {type(exc).__name__}: {detail}"
            ) from None
        if self.proc.stderr is not None:
            self.stderr_reader = threading.Thread(
                target=portable.drain_stderr,
                args=(self.proc.stderr, self.errors),
                # The preceding byte tells whether the first retained line starts here.
                kwargs={"limit": portable.STDERR_KEEP_BYTES + 1},
                name=f"mcp-stderr[{self.name}]",
                daemon=True,
            )
            self.stderr_reader.start()
        if self.proc.stdin is not None:
            self.outbox = queue.SimpleQueue()
            threading.Thread(
                target=mcp_wire.write_outbox,
                args=(self.proc.stdin, self.outbox),
                name=f"mcp-writer[{self.name}]",
                daemon=True,
            ).start()
        # The reader starts before the first request so the initialize response cannot race it.
        self.reader = threading.Thread(
            target=mcp_wire.read_loop,
            args=(self,),
            name=f"mcp-reader[{self.name}]",
            daemon=True,
        )
        self.reader.start()

    @property
    def tools(self) -> tuple[mcp_catalog.MCPToolDescriptor, ...]:
        """The tools registered at the handshake."""
        return self._tools

    @property
    def skipped(self) -> tuple[mcp_catalog.MCPToolSkip, ...]:
        """The selected tools the last listing could not offer, with why."""
        return self._skipped

    def call_tool(
        self,
        qualified_name: str,
        arguments: dict[str, Any],
        *,
        images: mcp_rpc.Images | None = None,
    ) -> dict[str, Any]:
        """Call one advertised tool, starting a replacement if the server exited.

        Args:
            qualified_name: The name the model called; one outside the registered set is
                refused before any request leaves agent6.
            arguments: The LLM's arguments, forwarded verbatim.
            images: The call's image collector, absent for text-only callers.

        Returns:
            The tools/call result, bounded.

        Raises:
            MCPError: The tool is not advertised, the server is not running, a restart gave the
                name to another tool, the call timed out, the tool reported an error, or the
                server was restarted under the call twice.
        """
        tool_name = ""  # the server tool the name stood for when the call began

        def same_tool() -> str:
            for tool in self._tools:
                if tool.qualified_name != qualified_name:
                    continue
                if tool_name and tool.tool_name != tool_name:
                    raise mcp_rpc.MCPError(
                        f"tool {mcp_wire.quoted(self, qualified_name)} stood for"
                        f" {mcp_wire.quoted(self, tool_name)} and stands for"
                        f" {mcp_wire.quoted(self, tool.tool_name)} since server {self.name!r}"
                        " restarted; the call was not sent"
                    )
                return tool.tool_name
            raise mcp_rpc.MCPError(
                f"server {self.name!r} did not advertise {mcp_wire.quoted(self, qualified_name)}"
            )

        # Once more when another caller's timeout replaced the server under this call.
        started = False
        for _ in range(2):
            with self._restart_lock:
                tool_name = same_tool()
                if self._needs_start or (
                    self.proc is not None and self.proc.popen.poll() is not None
                ):
                    if started:
                        raise mcp_rpc.MCPError(f"server {self.name!r} is not running")
                    status = self._restart(self.generation)
                    if self._needs_start:
                        raise mcp_rpc.MCPError(f"server {self.name!r}: {status}")
                    started = True
                    tool_name = same_tool()
                if self.proc is None and self.http is None:
                    raise mcp_rpc.MCPError(f"server {self.name!r} is not running")
                generation = self.generation
            try:
                return mcp_calls.call(self, tool_name, arguments, images=images)
            except mcp_rpc.MCPTimeoutError as exc:
                with self._restart_lock:
                    status = self._restart(generation, defer=started)
                raise mcp_rpc.MCPError(f"{exc}; {status}") from exc
            except mcp_rpc.MCPRestarted:
                continue
        raise mcp_rpc.MCPError(
            f"server {self.name!r} was restarted under tools/call twice; giving up"
        )

    def _restart(self, generation: int, *, defer: bool = False) -> str:
        """Replace the process once per generation, under the caller's restart lock.

        A stdio server still busy with the call it never answered cannot take the next one.

        Args:
            generation: The generation the timed-out call ran under; a later one means another
                call already restarted the server.
            defer: This call already started one replacement; leave the next start to the next call.

        Returns:
            What happened, for the call's error.
        """
        if self.generation != generation:
            return "the server was already restarted by another call"
        self.generation += 1
        self.close()
        if defer:
            self._needs_start = True
            return "restart deferred until the next call"
        # PDEATHSIG ties a child to the thread that forked it, and this caller may be a
        # pool worker about to end: the spawn runs on a keeper thread that outlives it.
        release = threading.Event()
        spawned = threading.Event()
        failure: list[mcp_rpc.MCPError] = []

        def keep() -> None:
            try:
                self.start()
            except mcp_rpc.MCPError as exc:
                failure.append(exc)
            spawned.set()
            release.wait()

        self._keeper_release = release
        threading.Thread(target=keep, name=f"mcp-keeper[{self.name}]", daemon=True).start()
        spawned.wait()
        if failure:
            self._needs_start = True
            return f"restarting it failed ({failure[0]})"
        return "the server was restarted"

    def close(self) -> frozenset[int]:
        """Shut the server down; idempotent, never raises.

        An HTTP server is the operator's and is not stopped; each request already closed its
        connection.

        Returns:
            The pids the escapee sweep of this and every earlier close could not kill.
        """
        self._needs_start = False
        if self._keeper_release is not None:
            self._keeper_release.set()
            self._keeper_release = None
        return self._close_process()

    def _close_process(self) -> frozenset[int]:
        """Return the survivors after closing the pipes and reaping the old process."""
        self.reader_stop.set()
        if self.outbox is not None:
            self.outbox.put(None)
            self.outbox = None
        proc = self.proc
        self.proc = None
        if proc is None:
            return frozenset(self._survivors)
        try:
            # The handle takes the process group down and sweeps the setsid escapees.
            self._survivors |= proc.close()
            return frozenset(self._survivors)
        finally:
            # A thread blocked on a request must not hang on a server this teardown killed.
            with self.pending_cv:
                self.pending_cv.notify_all()


@dataclasses.dataclass
class MCPManager:
    """The MCP servers of one run, closed by the lifecycle that built it.

    Attributes:
        failures: The servers that failed during startup, in roster order.
        networks: The network each started server got, by name: the resolved word,
            `unconfined`, or `remote (not jailed)` for a `url` server.
    """

    _servers: dict[str, _MCPServer] = dataclasses.field(default_factory=dict)
    _roster: dict[str, MCPServerSpec] = dataclasses.field(default_factory=dict)
    # A failed start's survivors, handed back by the next close.
    _survivors: set[int] = dataclasses.field(default_factory=set)
    failures: tuple[MCPStartFailure, ...] = ()
    networks: dict[str, str] = dataclasses.field(default_factory=dict)

    @classmethod
    def start(
        cls,
        configs: Iterable[MCPServerSpec],
        *,
        logger: Callable[[str], None] | None = None,
        session_net: jail_network.SessionNetwork | None = None,
    ) -> MCPManager:
        """Start every configured server, recording the ones that fail.

        Args:
            configs: One spec per server, so a caller can build one without the config
                validator.
            logger: Takes one line per server started or failed.
            session_net: The run's session network, for a policy that joins it.

        Returns:
            The manager.

        Raises:
            MCPError: Two servers share a name.
        """
        mgr = cls()
        failures: list[MCPStartFailure] = []
        for spec in configs:
            name = spec.name
            if name in mgr._servers:
                raise mcp_rpc.MCPError(f"duplicate MCP server name {name!r}")
            private = redaction.EMPTY.including(value for _, value in spec.env)
            srv = _MCPServer(
                name=name,
                command=spec.command,
                startup_timeout_s=spec.startup_timeout_s,
                call_timeout_s=spec.call_timeout_s,
                pass_env=spec.pass_env,
                http=spec.http,
                policy=spec.policy,
                session_net=session_net,
                logger=logger,
                version_setting=spec.protocol_version,
                origin=spec.origin,
                selected_tools=None if spec.tools == "all" else frozenset(spec.tools),
                env=spec.env,
                stdio_credentials=private if spec.origin == "config" else redaction.EMPTY,
                private=private.including(redaction.arguments(spec.command[1:]))
                if spec.origin == "editor"
                else private,
            )
            try:
                if spec.refusal:
                    raise mcp_rpc.MCPError(spec.refusal)
                srv.start()
            except mcp_rpc.MCPError as exc:
                # Recorded and skipped; the caller turns the record into a journal event.
                failures.append(MCPStartFailure(name=name, error=str(exc)))
                if logger is not None:
                    logger(f"[mcp] failed to start {name!r}: {exc}")
                mgr._survivors |= srv.close()
                continue
            mgr._servers[name] = srv
            mgr._roster[name] = spec
            mgr.networks[name] = (
                "remote (not jailed)"
                if srv.http is not None
                else "unconfined"
                if srv.policy is None
                else srv.policy.network
            )
            if logger is not None:
                logger(
                    f"[mcp] started {name!r} ({mcp_catalog.tool_count(len(srv.tools))},"
                    f" protocol {srv.protocol_version}, network: {mgr.networks[name]},"
                    f" source: {spec.origin})"
                )
                for line in mcp_catalog.skip_notices(srv.skipped):
                    logger(f"[mcp] {line}")
        mgr.failures = tuple(failures)
        return mgr

    def server_spec(self, name: str) -> MCPServerSpec | None:
        """Return the spec the running server started with, never one for a failed start."""
        return self._roster.get(name)

    def protocol_version(self, name: str) -> str:
        """Return the revision in use by a started server."""
        return self._servers[name].protocol_version

    def probe_notice(self, name: str) -> str:
        """Return the notice for a stdio probe that waited out its timeout."""
        return self._servers[name].probe_notice

    def descriptors(self) -> tuple[mcp_catalog.MCPToolDescriptor, ...]:
        """Return every started server's tools."""
        out: list[mcp_catalog.MCPToolDescriptor] = []
        for srv in self._servers.values():
            out.extend(srv.tools)
        return tuple(out)

    def skipped(self) -> dict[str, tuple[mcp_catalog.MCPToolSkip, ...]]:
        """Return the selected tools each server could not offer, with why."""
        return {name: srv.skipped for name, srv in self._servers.items() if srv.skipped}

    def call(
        self,
        qualified_name: str,
        arguments: dict[str, Any],
        *,
        images: mcp_rpc.Images | None = None,
    ) -> dict[str, Any]:
        """Route a qualified tool name to its server and call the tool.

        Args:
            qualified_name: The `mcp__<server>__<tool>` name.
            arguments: The LLM's arguments.
            images: The call's image collector, absent for text-only callers.

        Returns:
            The tools/call result, bounded.

        Raises:
            MCPError: The name is malformed, the server is unknown, or the call failed.
        """
        server_name = mcp_catalog.server_of(qualified_name)
        srv = self._servers.get(server_name)
        if srv is None:
            raise mcp_rpc.MCPError(f"unknown MCP server: {server_name!r}")
        return srv.call_tool(qualified_name, arguments, images=images)

    def close(self) -> frozenset[int]:
        """Close every server.

        Returns:
            The pids the sweeps could not kill, a failed start's included, reported once.
        """
        for srv in self._servers.values():
            self._survivors |= srv.close()
        self._servers.clear()
        self._roster.clear()
        out = frozenset(self._survivors)
        self._survivors.clear()
        return out
