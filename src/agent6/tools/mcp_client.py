# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Minimal MCP (Model Context Protocol) client over stdio or HTTP.

agent6 spawns each configured stdio server as a long-lived subprocess and speaks JSON-RPC 2.0
over its pipes. It probes with `server/discover` and uses per-request metadata or an older
`initialize` handshake. It advertises no client capabilities. Only handshake servers can send
requests: `ping` gets `{}` and other requests get -32601. Notifications are dropped.

Threat model: a server is a jailed child by default (its own `[mcp.servers.<name>.sandbox]`
policy; `unconfined = true` opts out) under a curated env that never carries the provider API
keys; `pass_env` adds named vars, and config refuses one naming a provider key. The execution
roster supplies the argv. The LLM influences only the arguments of `tools/call`, which
the server validates and agent6 forwards verbatim. A crashing, hanging, malformed or oversized
server never takes the agent down: every call has a timeout and surfaces an `MCPError`, which
the dispatcher turns into a failed tool result.
"""

from __future__ import annotations

import dataclasses
import math
import os
import pathlib
import queue
import subprocess
import threading
import time
from collections.abc import Callable, Iterable
from typing import Any, Literal

from agent6 import child_env, json_shape, kinds, portable
from agent6.mcp import names, protocol, redaction
from agent6.sandbox import jail
from agent6.sessions import ipc
from agent6.tools import mcp_catalog, mcp_http, mcp_rpc, mcp_wire

_MAX_STATE_RETRIES = 4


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
    session_net: jail.SessionNetwork | None = None,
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
    unconfined = kinds.JailPolicy(
        cwd=pathlib.Path.cwd(),
        argv=command,
        isolation="none",
        env=tuple(sorted(child_env.curated_env(passthrough=pass_env, desktop=True).items())),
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
        command: The argv to spawn.
        startup_timeout_s: The handshake's timeout.
        call_timeout_s: Each tool call's timeout.
        pass_env: The env vars the server needs by name; naming each keeps a provider key out.
        env_values: The editor's literal environment values to strip from output.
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
    env_values: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if problem := names.server_name_problem(self.name):
            raise mcp_rpc.MCPError(problem)
        if self.origin == "editor" and self.approve != "ask":
            raise mcp_rpc.MCPError("Editor MCP servers require approval")

    @property
    def scope(self) -> str:
        """The standing answer belongs to this origin and this name."""
        prefix = ipc.EDITOR_MCP_SCOPE_PREFIX if self.origin == "editor" else ipc.MCP_SCOPE_PREFIX
        return prefix + self.name


@dataclasses.dataclass(repr=False)
class _MCPServer:
    """One running MCP server: its process, an id counter and a reader thread.

    Attributes:
        name: The server's name in config.
        command: The argv to spawn.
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
    session_net: jail.SessionNetwork | None = None
    http: mcp_http.HttpTransport | None = None
    version_setting: str = "auto"
    protocol_version: str = ""
    logger: Callable[[str], None] | None = None
    probe_notice: str = ""
    private: redaction.Redactor = redaction.EMPTY
    # Set once `notifications/initialized` is sent; a handshake revision takes requests only then.
    _handshake_finished: bool = False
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
    def redactor(self) -> redaction.Redactor:
        """Use the values passed to this process or the credentials of this connection."""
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
                self._negotiate()
            elif protocol.stateless(self.version_setting):
                self.protocol_version = self.version_setting
            else:
                self._initialize(self.version_setting)
            self._refresh_tools()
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
                self.command, self.policy, self.pass_env, session_net=self.session_net
            )
        except (OSError, jail.JailUnavailableError) as exc:
            # The OS can already have quoted a private argument in the exception text.
            detail = type(exc).__name__ if self.private.values else str(exc)
            raise mcp_rpc.MCPError(f"could not spawn MCP server {self.name!r}: {detail}") from None
        if self.proc.stderr is not None:
            self.stderr_reader = threading.Thread(
                target=portable.drain_stderr,
                args=(self.proc.stderr, self.errors),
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

    def _refresh_tools(self, deadline: float = math.inf) -> None:
        """Replace the roster and its header marks from one complete listing."""
        self._tools, self._skipped = mcp_catalog.offered_tools(
            self.name,
            self._list_tools(deadline),
            self.redactor,
            mirror_headers=self.http is not None and protocol.stateless(self.protocol_version),
        )

    def _list_tools(self, deadline: float) -> list[object]:
        """Return every page of `tools/list`, followed through `nextCursor`.

        Args:
            deadline: The `time.monotonic()` reading the listing must end by; each page also
                gets at most `startup_timeout_s`.

        Returns:
            Every page's tool entries in order, unvalidated.

        Raises:
            MCPError: A page has no tools array or an invalid cursor, or the listing exceeds the
                page or entry cap.
        """
        tools_raw: list[object] = []
        cursor = ""
        seen_cursors: set[str] = set()
        while True:
            params: dict[str, object] = {"cursor": cursor} if cursor else {}
            left = mcp_wire.left(self, deadline, "tools/list", self.call_timeout_s)
            listed = self._request(
                "tools/list", params, timeout_s=min(left, self.startup_timeout_s)
            )
            if not json_shape.is_object(listed) or not json_shape.is_array(
                page := listed.get("tools")
            ):
                raise mcp_rpc.MCPError(f"server {self.name!r} tools/list returned no tools array")
            tools_raw.extend(page)
            if len(tools_raw) > mcp_catalog.MAX_LISTED_TOOLS:
                raise mcp_rpc.MCPError(
                    f"server {self.name!r} tools/list listed more than"
                    f" {mcp_catalog.MAX_LISTED_TOOLS:,} tools"
                )
            next_cursor = listed.get("nextCursor")
            if next_cursor is None:
                return tools_raw
            if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen_cursors:
                raise mcp_rpc.MCPError(
                    f"server {self.name!r} tools/list returned an invalid nextCursor"
                )
            if len(seen_cursors) + 1 >= mcp_catalog.MAX_TOOL_PAGES:
                raise mcp_rpc.MCPError(
                    f"server {self.name!r} tools/list paged past {mcp_catalog.MAX_TOOL_PAGES} pages"
                )
            seen_cursors.add(next_cursor)
            cursor = next_cursor

    def _select_version(self, supported: object) -> str:
        """Return the newest shared revision.

        Args:
            supported: The revisions the server listed, unvalidated.

        Returns:
            The first revision of `protocol.PROTOCOL_VERSIONS` the server lists.

        Raises:
            LegacyPeerError: The server did not list revisions.
            MCPError: No revision is shared.
        """
        if not mcp_rpc.is_version_list(supported):
            raise mcp_rpc.LegacyPeerError(f"server {self.name!r} did not list supported revisions")
        for version in protocol.PROTOCOL_VERSIONS:
            if version in supported:
                return version
        listed = mcp_rpc.bounded_inline_text(self.redactor.text(", ".join(supported))) or "(none)"
        raise mcp_rpc.MCPError(
            f"server {self.name!r} speaks {listed};"
            f" agent6 speaks {', '.join(protocol.PROTOCOL_VERSIONS)}"
        )

    def _discover(self, version: str, within_s: float = math.inf) -> str:
        """Return the newest shared revision from one discovery request.

        Args:
            version: The revision the request carries.
            within_s: The time the caller has left.

        Returns:
            The newest revision the server and agent6 share.

        Raises:
            LegacyPeerError: The answer is not a discovery result.
        """
        self.protocol_version = version
        timeout_s = min(self.startup_timeout_s, within_s)
        if self.http is None:
            # Silence is how an older stdio server answers; the official Python SDK waits 10 s.
            timeout_s = min(timeout_s, protocol.DISCOVER_WAIT_S)
        result = mcp_wire.exchange(self, "server/discover", {}, timeout_s=timeout_s)
        if not json_shape.is_object(result) or not json_shape.is_object(result.get("capabilities")):
            raise mcp_rpc.LegacyPeerError(f"server {self.name!r} returned no discovery result")
        return self._select_version(result.get("supportedVersions"))

    def _negotiate(self) -> None:
        """Probe before falling back to a handshake on a legacy answer.

        Raises:
            MCPError: Restarting a peer that exited during the probe failed.
        """
        legacy = protocol.HANDSHAKE_VERSIONS[0]
        timed_out = False
        try:
            selected = self._probe()
        except mcp_rpc.MCPTimeoutError as exc:
            timed_out = True
            reason = (
                f"{exc}; trying initialize. Pin mcp.servers.{self.name}.protocol_version"
                " to skip the server/discover wait"
            )
            self.probe_notice = reason
            if self.logger is not None:
                self.logger(f"[mcp] {reason}")
        except mcp_rpc.EndOfStreamError as exc:
            reason = str(exc)
            self._close_process()
            try:
                self._spawn()
            except mcp_rpc.MCPError as failed:
                raise mcp_rpc.MCPError(
                    f"{reason}; restarting for initialize failed: {failed}"
                ) from failed
        except mcp_rpc.LegacyPeerError as exc:
            reason = str(exc)
        else:
            if protocol.stateless(selected):
                self.protocol_version = selected
                return
            reason = f"server/discover listed handshake revision {selected}"
            legacy = selected
        self._fallback(legacy, reason, rediscover=timed_out)

    def _probe(self) -> str:
        """Return the shared revision, retrying one recognized version error.

        Returns:
            The newest shared revision, which may be a handshake revision.

        Raises:
            LegacyPeerError: The reply did not identify a stateless server.
            ResponseError: The server refused authorization or a stateless request.
        """
        version = protocol.PROTOCOL_VERSIONS[0]
        retried = False
        while True:
            try:
                return self._discover(version)
            except mcp_rpc.ResponseError as exc:
                if exc.status == 401 or exc.code in (
                    protocol.HEADER_MISMATCH,
                    protocol.MISSING_CAPABILITY,
                ):
                    raise
                if exc.code != protocol.UNSUPPORTED_VERSION:
                    raise mcp_rpc.LegacyPeerError(str(exc)) from exc
                version = self._select_version(exc.data.get("supported"))
                if not protocol.stateless(version):
                    return version
                if retried:
                    raise
                retried = True

    def _fallback(self, legacy: str, reason: str, *, rediscover: bool) -> None:
        """Try a handshake, preserving the probe's answer if both fail.

        Args:
            legacy: The handshake revision to request.
            reason: Why the probe settled no revision, kept in the error.
            rediscover: The probe timed out, so a server that refuses `initialize` may be a slow
                stateless one: it gets `server/discover` once more, whatever the error code.

        Raises:
            MCPError: Neither request established a protocol revision.
        """
        try:
            self._initialize(legacy)
        except mcp_rpc.MCPError as exc:
            failure = f"{reason}; initialize failed: {exc}"
            if (
                isinstance(exc, mcp_rpc.ResponseError)
                and (rediscover or exc.code == protocol.UNSUPPORTED_VERSION)
                and exc.status != 401
            ):
                try:
                    version = (
                        protocol.PROTOCOL_VERSIONS[0]
                        if rediscover
                        else self._select_version(exc.data.get("supported"))
                    )
                    if protocol.stateless(version):
                        self.protocol_version = self._discover(version)
                        if protocol.stateless(self.protocol_version):
                            return
                except mcp_rpc.MCPError as retry:
                    raise mcp_rpc.MCPError(f"{failure}; server/discover failed: {retry}") from retry
            raise mcp_rpc.MCPError(failure) from exc

    @property
    def tools(self) -> tuple[mcp_catalog.MCPToolDescriptor, ...]:
        """The tools registered at the handshake."""
        return self._tools

    @property
    def skipped(self) -> tuple[mcp_catalog.MCPToolSkip, ...]:
        """The listed tools the handshake did not register, with why."""
        return self._skipped

    def call_tool(self, qualified_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Call one advertised tool, starting a replacement if the server exited.

        Args:
            qualified_name: The name the model called; one outside the registered set is
                refused before any request leaves agent6.
            arguments: The LLM's arguments, forwarded verbatim.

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
                        f"tool {qualified_name!r} stood for {tool_name!r} and stands for"
                        f" {tool.tool_name!r} since server {self.name!r} restarted;"
                        " the call was not sent"
                    )
                return tool.tool_name
            raise mcp_rpc.MCPError(f"server {self.name!r} did not advertise {qualified_name!r}")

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
                return self._call(tool_name, arguments)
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

    def _call(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Send one tools/call.

        Args:
            tool_name: The name the server advertised.
            arguments: The LLM's arguments, forwarded verbatim.

        Returns:
            The result, bounded.

        Raises:
            ResponseError: The server refused the call.
            MCPError: The result is not a dict, or the tool reported an error.
        """
        result = self._call_result(tool_name, arguments)
        if not json_shape.is_object(result):
            raise mcp_rpc.MCPError(f"server {self.name!r} tools/call returned non-dict result")
        if result.get("isError") is True:
            # The spec reports a tool failure as a successful result with isError=true.
            text = " ".join(mcp_rpc.content_texts(result.get("content")))
            detail = mcp_rpc.bounded_inline_text(self.redactor.text(text).strip()) or "(no detail)"
            raise mcp_rpc.MCPError(
                f"server {self.name!r} tool {tool_name!r} reported error: {detail}"
            )
        return mcp_rpc.bounded_result(self.redactor.clean(result))

    def _call_result(self, tool_name: str, arguments: dict[str, object]) -> object:
        """Return the final result, sharing one deadline across all continuation requests.

        Args:
            tool_name: The name the server advertised.
            arguments: The LLM's arguments, forwarded verbatim.

        Returns:
            The first result that is not an `input_required` continuation, unvalidated.

        Raises:
            ResponseError: The server refused the call.
            MCPError: The tool disappeared or the server kept returning more state.
        """
        params: dict[str, object] = {"name": tool_name, "arguments": arguments}
        deadline = time.monotonic() + self.call_timeout_s
        retries = 0
        refreshed = False
        while True:
            try:
                left = mcp_wire.left(self, deadline, "tools/call", self.call_timeout_s)
                result = self._request("tools/call", params, timeout_s=left)
            except mcp_rpc.ResponseError as exc:
                if (
                    refreshed
                    or exc.code != protocol.HEADER_MISMATCH
                    or exc.status == 401
                    or self.http is None
                    or not protocol.stateless(self.protocol_version)
                ):
                    raise
                self._refresh_tools(deadline)
                if not any(d.tool_name == tool_name for d in self._tools):
                    raise mcp_rpc.MCPError(
                        f"server {self.name!r} no longer offers {tool_name!r}"
                    ) from exc
                refreshed = True
                continue
            if not isinstance(result, mcp_rpc.CallState):
                return result
            if retries == _MAX_STATE_RETRIES:
                raise mcp_rpc.MCPError(
                    f"server {self.name!r} still returned input_required after {retries} retries"
                )
            params["requestState"] = result.value
            retries += 1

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

    def _initialize(self, requested: str, within_s: float = math.inf) -> None:
        """Run `initialize` and `notifications/initialized`, agreeing on a protocol version.

        Args:
            requested: The handshake revision to request.
            within_s: The time the caller has left; both messages share the smaller of it and
                `startup_timeout_s`.

        Raises:
            MCPError: A request failed or ran out of time, or the server answered a version
                agent6 does not speak.
        """  # noqa: DOC501  # `pin_refused` builds the MCPError named above
        timeout_s = min(self.startup_timeout_s, within_s)
        deadline = time.monotonic() + timeout_s
        self.protocol_version = ""
        self._handshake_finished = False
        if self.http is not None:
            self.http.session_id = ""
        init = mcp_wire.exchange(
            self,
            "initialize",
            {
                "protocolVersion": requested,
                "capabilities": {},
                "clientInfo": protocol.client_info(),
            },
            timeout_s=timeout_s,
        )
        if not json_shape.is_object(init):
            raise mcp_rpc.MCPError(f"server {self.name!r} returned non-dict initialize result")
        version = init.get("protocolVersion")
        if self.version_setting not in ("auto", version):
            raise mcp_wire.pin_refused(self, [version])
        if version not in protocol.HANDSHAKE_VERSIONS:
            answered = (
                f"protocol version {mcp_wire.quoted(self, version)}"
                if isinstance(version, str)
                else "a protocol version that is not a string"
            )
            raise mcp_rpc.MCPError(
                f"server {self.name!r} answered {answered};"
                f" agent6 speaks {', '.join(protocol.HANDSHAKE_VERSIONS)}"
            )
        self.protocol_version = version
        mcp_wire.send_one_way(
            self,
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            timeout_s=mcp_wire.left(self, deadline, "initialize", timeout_s),
        )
        self._handshake_finished = True

    def _request(
        self,
        method: str,
        params: dict[str, object],
        *,
        timeout_s: float,
    ) -> object:
        """Send one request and wait for its response.

        Args:
            method: The JSON-RPC method.
            params: The parameters.
            timeout_s: How long to wait.

        Returns:
            The response's `result`.

        Raises:
            ResponseError: The peer refused the request.
            MCPTimeoutError: No response arrived in time.
            MCPRestarted: Another caller replaced the server while this request was in flight.
            MCPError: The server died, sent no or someone else's response, or returned an error.
        """  # noqa: DOC501  # `http_error` builds the MCPError named above
        deadline = time.monotonic() + timeout_s
        legacy = (
            self.version_setting
            if self.version_setting != "auto"
            else protocol.HANDSHAKE_VERSIONS[0]
        )
        if (
            self.http is not None
            and not protocol.stateless(self.protocol_version)
            and not self._handshake_finished
        ):
            self._initialize(legacy, mcp_wire.left(self, deadline, method, timeout_s))
        try:
            return mcp_wire.exchange(
                self, method, params, timeout_s=mcp_wire.left(self, deadline, method, timeout_s)
            )
        except mcp_http.MCPSessionExpiredError:
            self._initialize(legacy, mcp_wire.left(self, deadline, method, timeout_s))
        except mcp_rpc.ResponseError as exc:
            if exc.code != protocol.UNSUPPORTED_VERSION or exc.status == 401:
                raise
            selected = self._select_version(exc.data.get("supported"))
            if protocol.stateless(selected):
                selected = self._discover(
                    selected, mcp_wire.left(self, deadline, method, timeout_s)
                )
            if protocol.stateless(selected):
                self.protocol_version = selected
            else:
                self._initialize(selected, mcp_wire.left(self, deadline, method, timeout_s))
        try:
            return mcp_wire.exchange(
                self, method, params, timeout_s=mcp_wire.left(self, deadline, method, timeout_s)
            )
        except mcp_http.MCPSessionExpiredError as exc:
            raise mcp_wire.http_error(self, exc) from exc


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
        session_net: jail.SessionNetwork | None = None,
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
                private=redaction.EMPTY.including(
                    (*spec.env_values, *redaction.arguments(spec.command))
                )
                if spec.origin == "editor"
                else redaction.EMPTY,
            )
            try:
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
        """Return each started server's listed tools that it did not register, with why."""
        return {name: srv.skipped for name, srv in self._servers.items() if srv.skipped}

    def call(self, qualified_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Route a qualified tool name to its server and call the tool.

        Args:
            qualified_name: The `mcp__<server>__<tool>` name.
            arguments: The LLM's arguments.

        Returns:
            The tools/call result, bounded.

        Raises:
            MCPError: The name is malformed, the server is unknown, or the call failed.
        """
        server_name = mcp_catalog.server_of(qualified_name)
        srv = self._servers.get(server_name)
        if srv is None:
            raise mcp_rpc.MCPError(f"unknown MCP server: {server_name!r}")
        return srv.call_tool(qualified_name, arguments)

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
