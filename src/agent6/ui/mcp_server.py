# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Serve agent6 as an MCP server over stdio.

Exposes the workspace's verify command, jail, patch tool and task graph to an
external MCP client, as line-delimited JSON-RPC 2.0. The trust posture is the
agent's own tools': every command routes through the jail by way of a
`ToolDispatcher` built on the loaded config, and a `[sandbox].run_commands`
that resolves to "ask" is a hard deny, since nobody answers at the MCP boundary.

The tools: `run_verify_command`, `run_in_sandbox`, `apply_patch_and_verify`,
`get_task_graph`, `list_sessions`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import pathlib
import sys
import traceback
from collections.abc import Callable
from typing import IO, Any, Literal, Required, TypedDict

import pydantic

from agent6 import __version__, json_input, kinds, pack, paths
from agent6.app import confine
from agent6.app import reporter as app_reporter
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import layer
from agent6.config import model as config_model
from agent6.graph import storage
from agent6.mcp import protocol
from agent6.sandbox import detect, jail_launcher
from agent6.sessions import child_dispatch, id, lock, manifest
from agent6.sessions import layout as sessions_layout
from agent6.tools import dispatch, mcp_rpc, operator_prompts, target_policy, tool_errors
from agent6.viewmodel import listing, transcript_text

_SERVER_INFO = {"name": "agent6", "version": __version__}
_CAPABILITIES: dict[str, dict[str, Any]] = {"tools": {}}
_INVALID_REQUEST = {"code": mcp_rpc.INVALID_REQUEST, "message": "invalid request"}
_PARSE_ERROR = {"code": mcp_rpc.PARSE_ERROR, "message": "parse error"}
# The client gets no path, type or text of a failure; the operator reads stderr.
_INTERNAL_ERROR = {"code": mcp_rpc.INTERNAL_ERROR, "message": "internal error"}
_MAX_LINE_BYTES = 1 << 22  # 4 MiB per JSON-RPC line
# `resolve_isolation` answers `none` for `container`: a run wraps each command, this server cannot.
_CONTAINER_REFUSAL = (
    "sandbox.isolation = 'container' is for runs: `agent6 mcp serve` runs its commands on this"
    " host. Set sandbox.isolation to a local level to serve, or serve from inside the container,"
    " such as `docker exec -i <container> agent6 mcp serve`."
)


def clip_tail(wire: dict[str, Any], limit: int = 20_000) -> dict[str, Any]:
    """Return the last `limit` characters per stream. The server has no session folder."""
    for part in ("stdout", "stderr"):
        text = wire.get(part)
        if isinstance(text, str) and len(text) > limit:
            wire[part] = f"... {len(text) - limit} earlier chars clipped ...\n" + text[-limit:]
            wire[f"{part}_truncated"] = True
    return wire


def _response(
    req_id: Any, *, result: Any = None, error: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Return one JSON-RPC response: the error when there is one, else the result."""
    if error is not None:
        return {"jsonrpc": "2.0", "id": req_id, "error": error}
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _tool_error(text: str) -> dict[str, Any]:
    """Return a tools/call result that reports a failure to the calling model."""
    return {"content": [{"type": "text", "text": text}], "isError": True}


class _RpcError(Exception):
    """A JSON-RPC level failure: a bad method or bad params, unlike a tool's isError result."""

    def __init__(self, code: int, message: str, *, data: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.error: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            self.error["data"] = data


class _InputSchema(TypedDict, total=False):
    """The subset of JSON Schema the server publishes and checks."""

    type: Required[Literal["object", "array", "string"]]
    properties: dict[str, _InputSchema]
    additionalProperties: bool
    required: list[str]
    items: _InputSchema
    minItems: int
    minLength: int


@dataclasses.dataclass(frozen=True, slots=True)
class _ToolSpec:
    """One published tool.

    Attributes:
        name: The tool's name.
        description: What the client is told.
        input_schema: The published JSON schema.
        handler: Runs the call.
    """

    name: str
    description: str
    input_schema: _InputSchema
    handler: Callable[[dict[str, Any]], dict[str, Any]]


# The command-spawning tools, withdrawn together when commands are off.
_COMMAND_TOOLS = frozenset({"run_verify_command", "run_in_sandbox", "apply_patch_and_verify"})

# Withdrawn without a verify command: `apply_patch_and_verify` must refuse before applying.
_GATE_TOOLS = frozenset({"run_verify_command", "apply_patch_and_verify"})


def _schema_violation(value: pydantic.JsonValue, schema: _InputSchema, where: str) -> str | None:
    """Return the first way the value fails the schema, or None.

    A client that ignores the published schema is held to it here, or a wrong-typed
    field reaches the jail. Covers the subset the tool table uses.

    Args:
        value: The value.
        schema: The JSON schema.
        where: The value's path, for the message.

    Returns:
        The violation, or None.
    """
    typ = schema.get("type")
    if typ == "object":
        return _object_violation(value, schema, where)
    if typ == "array":
        return _array_violation(value, schema, where)
    if typ == "string":
        return _string_violation(value, schema, where)
    return None


def _object_violation(value: pydantic.JsonValue, schema: _InputSchema, where: str) -> str | None:
    """Return the first way the value fails an object schema, or None."""
    if not isinstance(value, dict):
        return f"{where} must be an object"
    props = schema.get("properties", {})
    if schema.get("additionalProperties") is False:
        unknown = sorted(k for k in value if k not in props)
        if unknown:
            return f"{where} has unknown field(s): {', '.join(unknown)}"
    for req in schema.get("required", ()):
        if req not in value:
            return f"{where} is missing required field {req!r}"
    for key, sub in props.items():
        if key in value and (nested := _schema_violation(value[key], sub, f"{where}.{key}")):
            return nested
    return None


def _array_violation(value: pydantic.JsonValue, schema: _InputSchema, where: str) -> str | None:
    """Return the first way the value fails an array schema, or None."""
    if not isinstance(value, list):
        return f"{where} must be an array"
    minimum = schema.get("minItems", 0)
    if len(value) < minimum:
        noun = "item" if minimum == 1 else "items"
        return f"{where} must have at least {minimum} {noun}"
    item_schema = schema.get("items")
    if item_schema is not None:
        for i, item in enumerate(value):
            if nested := _schema_violation(item, item_schema, f"{where}[{i}]"):
                return nested
    return None


def _string_violation(value: pydantic.JsonValue, schema: _InputSchema, where: str) -> str | None:
    """Return the first way the value fails a string schema, or None."""
    if not isinstance(value, str):
        return f"{where} must be a string"
    minimum = schema.get("minLength", 0)
    if len(value) < minimum:
        noun = "character" if minimum == 1 else "characters"
        return f"{where} must be at least {minimum} {noun}"
    return None


def _no_one_to_ask(
    config: config_model.Config, isolation: kinds.IsolationLevel
) -> config_model.Config:
    """Return the config with commands off when it would prompt for them.

    Nobody answers at the MCP boundary, so `"ask"` cannot be answered: the same
    rule as a detached run with an away mode of "deny".

    Args:
        config: The server's effective config.
        isolation: The resolved isolation level.

    Returns:
        The config, its `[sandbox].run_commands` replaced by "deny" where it resolves to "ask".
    """
    if target_policy.resolve_run_commands(config, isolation) != "ask":
        return config
    return config.with_sandbox_overrides(no_commands=True)


def _no_operator(_request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
    """Return a deny: nobody answers at the MCP boundary, and stdin carries the protocol."""
    return operator_prompts.ApprovalAnswer("no", "headless")


def _listable_sessions(agent6_dir: pathlib.Path) -> list[pathlib.Path]:
    """Return every session dir, newest first: the sessions the CLI and the web hub list."""
    return listing.session_dirs(agent6_dir, sessions_layout.SESSION_BUCKETS)


def _most_recent_session_id(agent6_dir: pathlib.Path) -> str | None:
    """Return the newest session's id, or None when there is none."""
    candidates = _listable_sessions(agent6_dir)
    return candidates[0].name if candidates else None


class MCPServer:
    """One serving session: a `ToolDispatcher` behind line-delimited JSON-RPC over stdio."""

    def __init__(
        self,
        *,
        root: pathlib.Path,
        config: config_model.Config,
        isolation: kinds.IsolationLevel,
        stdin: IO[bytes],
        stdout: IO[bytes],
    ) -> None:
        self._root = root.resolve()
        self._config = config
        self._agent6_dir = paths.state_dir(self._root)
        self._stdin = stdin
        self._stdout = stdout
        self._expects_meta = False
        # The same prepared command session a run has: one jail for the whole serving session.
        access = session_runtime.prepare_local_execution(config, self._root, isolation, name="mcp")
        try:
            self._dispatcher = dispatch.ToolDispatcher(
                root=self._root,
                config=_no_one_to_ask(config, isolation),
                isolation=isolation,
                # A host a command reached is asked about: nobody answers, so it stays refused.
                prompts=operator_prompts.OperatorPrompts(approver=_no_operator),
                command_access=access,
            )
        except BaseException:
            access.close()
            raise
        # A run journals the note as `jail.degraded`; serving has no journal, so stderr carries it.
        if access.session.startup_stderr:
            app_reporter.STDIO_REPORTER.note(
                transcript_text.jail_degraded_body({"detail": access.session.startup_stderr})
            )
        # Absent from tools/list either way; `_call_tool` names the reason to a client anyway.
        self._run_commands = target_policy.resolve_run_commands(config, isolation)
        self._commands_withdrawn = self._run_commands in ("ask", "deny")
        self._gate_missing = not config.harness.verify.argv
        specs = self._build_tools(isolation)
        if self._commands_withdrawn:
            specs = [t for t in specs if t.name not in _COMMAND_TOOLS]
        if self._gate_missing:
            specs = [t for t in specs if t.name not in _GATE_TOOLS]
        self._tools: dict[str, _ToolSpec] = {t.name: t for t in specs}

    def serve(self) -> None:
        """Answer JSON-RPC requests from stdin on stdout until EOF; notifications are ignored."""
        try:
            while True:
                # An unbounded readline buffers the whole line before any size check.
                line = self._stdin.readline(_MAX_LINE_BYTES + 1)
                if not line:
                    return
                if len(line) > _MAX_LINE_BYTES:
                    # Drain the rest of the line in bounded chunks; its id is not looked for.
                    while line and not line.endswith(b"\n"):
                        line = self._stdin.readline(_MAX_LINE_BYTES + 1)
                    error = {
                        "code": mcp_rpc.INVALID_REQUEST,
                        "message": f"request line exceeds {_MAX_LINE_BYTES >> 20} MiB",
                    }
                    self._write(_response(None, error=error))
                    continue
                try:
                    msg: pydantic.JsonValue = json_input.loads(line)
                except json.JSONDecodeError:
                    # JSON-RPC answers an unparseable request with a parse error under a null id.
                    self._write(_response(None, error=_PARSE_ERROR))
                    continue
                if isinstance(msg, list) and msg:
                    self._write_batch(msg)
                elif (answer := self._answer(msg)) is not None:
                    self._write(answer)
        finally:
            self._dispatcher.close()

    def _build_tools(self, isolation: kinds.IsolationLevel) -> list[_ToolSpec]:
        """Return the published tools, before the withdrawals.

        Args:
            isolation: The resolved isolation level, which the command tools name.

        Returns:
            The tools.
        """
        under = f"under `sandbox.isolation`, which this server resolved to '{isolation}'."
        return [
            _ToolSpec(
                name="run_verify_command",
                description=(
                    f"Run the workspace's configured verify command {under}"
                    " The result includes {command, returncode, stdout, stderr,"
                    " duration_s, exec_failed}."
                ),
                input_schema={
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
                handler=self._h_run_verify_command,
            ),
            _ToolSpec(
                name="run_in_sandbox",
                description=f"Run an arbitrary argv in the workspace {under}",
                input_schema={
                    "type": "object",
                    "properties": {
                        "argv": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                        },
                    },
                    "required": ["argv"],
                    "additionalProperties": False,
                },
                handler=self._h_run_in_sandbox,
            ),
            _ToolSpec(
                name="apply_patch_and_verify",
                description=(
                    "Apply a unified-diff patch to a single file under the workspace"
                    " root, then run the verify command as `run_verify_command` does."
                    " Returns {apply: {...}, verify: {...}}. The caller is responsible"
                    " for reverting on verify failure; agent6 does not auto-revert."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "minLength": 1},
                        "patch": {"type": "string", "minLength": 1},
                    },
                    "required": ["path", "patch"],
                    "additionalProperties": False,
                },
                handler=self._h_apply_patch_and_verify,
            ),
            _ToolSpec(
                name="get_task_graph",
                description=(
                    "Load the task graph for a given run id (default: most recent)."
                    " Returns {session_id, nodes: {id: {title, status, parent_id, ...}}}."
                ),
                input_schema={
                    "type": "object",
                    "properties": {"session_id": {"type": "string"}},
                    "additionalProperties": False,
                },
                handler=self._h_get_task_graph,
            ),
            _ToolSpec(
                name="list_sessions",
                description=(
                    "List sessions in this repo's state directory. The most recently active"
                    " groups come first. Each parent lists its children by number under"
                    " children. Each row includes the shared hub fields (status,"
                    " status_label, status_level, status_detail, mode, task, usage). The"
                    " server includes the manifest when it can read it, except for queued"
                    " children. Its lineage fields include forked_from_session_id,"
                    " run_branch, worktree and base_sha."
                ),
                input_schema={
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
                handler=self._h_list_sessions,
            ),
        ]

    def _answer(self, msg: pydantic.JsonValue) -> dict[str, Any] | None:
        """Return the response to one message: None for a notification or a response.

        Anything else, an empty batch included, is an invalid request, answered under its id
        when that is an integer or a string.

        Args:
            msg: One parsed message.

        Returns:
            The response, or None.
        """
        if not isinstance(msg, dict):
            return _response(None, error=_INVALID_REQUEST)
        method = msg.get("method")
        req_id = msg.get("id")
        raw_params = msg.get("params")
        params = raw_params if isinstance(raw_params, dict) else {}
        is_response = method is None and ("result" in msg or "error" in msg)
        if is_response or (isinstance(method, str) and req_id is None):
            return None  # this server sends no requests, and a notification gets no answer
        # MCP's id types; another id is not echoed, and a nested one can fail to serialize.
        valid_id = isinstance(req_id, int | str) and not isinstance(req_id, bool)
        if not (valid_id and isinstance(method, str)):
            return _response(req_id if valid_id else None, error=_INVALID_REQUEST)
        try:
            return _response(req_id, result=self._route(method, params))
        except _RpcError as exc:
            return _response(req_id, error=exc.error)
        except Exception:
            # Broad: any escaping failure ends the process and breaks the pipe for every client.
            traceback.print_exc(file=sys.stderr)
            return _response(req_id, error=_INTERNAL_ERROR)

    def _route(self, method: str, params: dict[str, pydantic.JsonValue]) -> dict[str, Any]:
        """Return the result for one method.

        Args:
            method: The JSON-RPC method.
            params: The request's parameters, including its protocol metadata.

        Returns:
            The method's result in the requested revision.

        Raises:
            _RpcError: Invalid parameters or an unsupported revision or method.
        """
        raw_meta = params.get("_meta")
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        # Legacy clients can send unrelated metadata, such as a progressToken.
        modern_fields = (protocol.VERSION, protocol.CLIENT_CAPABILITIES, protocol.CLIENT_INFO)
        fields: dict[str, Any] = {}
        if (
            self._expects_meta
            or method == "server/discover"
            or not meta.keys().isdisjoint(modern_fields)
        ):
            if not isinstance(version := meta.get(protocol.VERSION), str):
                raise _RpcError(
                    mcp_rpc.INVALID_PARAMS, f"_meta requires a string {protocol.VERSION}"
                )
            if not isinstance(meta.get(protocol.CLIENT_CAPABILITIES), dict):
                raise _RpcError(
                    mcp_rpc.INVALID_PARAMS,
                    f"_meta requires an object {protocol.CLIENT_CAPABILITIES}",
                )
            if version not in protocol.PROTOCOL_VERSIONS:
                raise _RpcError(
                    protocol.UNSUPPORTED_VERSION,
                    "unsupported protocol version",
                    data={"requested": version, "supported": protocol.PROTOCOL_VERSIONS},
                )
            if not protocol.stateless(version):
                raise _RpcError(mcp_rpc.INVALID_PARAMS, f"protocol {version} requires initialize")
            # Remember only the era, never a version or capability from a previous request.
            self._expects_meta = True
            fields = {
                "resultType": "complete",
                "_meta": {"io.modelcontextprotocol/serverInfo": _SERVER_INFO},
            }
            if method in ("tools/list", "server/discover"):
                fields.update(ttlMs=0, cacheScope="private")
            if method == "server/discover":
                return {
                    **fields,
                    "supportedVersions": protocol.PROTOCOL_VERSIONS,
                    "capabilities": _CAPABILITIES,
                }
        elif method == "initialize":
            # The client's version when it is one agent6 speaks, else the newest one it speaks.
            requested = params.get("protocolVersion")
            return {
                "protocolVersion": (
                    requested
                    if requested in protocol.HANDSHAKE_VERSIONS
                    else protocol.HANDSHAKE_VERSIONS[0]
                ),
                "capabilities": _CAPABILITIES,
                "serverInfo": _SERVER_INFO,
            }
        elif method == "ping":
            return {}
        if method == "tools/list":
            return {
                **fields,
                "tools": [
                    {
                        "name": t.name,
                        "description": t.description,
                        "inputSchema": t.input_schema,
                    }
                    for t in self._tools.values()
                ],
            }
        if method == "tools/call":
            return {**fields, **self._call_tool(params)}
        raise _RpcError(mcp_rpc.METHOD_NOT_FOUND, f"unknown method: {method!r}")

    def _call_tool(self, params: dict[str, pydantic.JsonValue]) -> dict[str, Any]:
        """Run one tool call.

        Args:
            params: The tool's `name` and its `arguments`.

        Returns:
            The tool's result, or an isError result for a tool-level failure or for arguments
            that fail the tool's schema: the spec reports input errors there, where the calling
            model can correct them.

        Raises:
            _RpcError: The tool is unknown or withdrawn, or the arguments are not an object.
            ToolInternalError: The dispatcher failed inside agent6.
        """
        name = params.get("name")
        if not isinstance(name, str) or name not in self._tools:
            if isinstance(name, str) and name in _COMMAND_TOOLS and self._commands_withdrawn:
                mode = self._config.sandbox.run_commands
                detail = (
                    "no operator answers the MCP boundary"
                    if self._run_commands == "ask"
                    else "the operator disabled commands"
                )
                raise _RpcError(
                    mcp_rpc.INVALID_PARAMS,
                    f"{name} is withdrawn: [sandbox].run_commands = {mode!r} ({detail})",
                )
            if isinstance(name, str) and name in _GATE_TOOLS and self._gate_missing:
                raise _RpcError(
                    mcp_rpc.INVALID_PARAMS,
                    f"{name} is withdrawn: this workspace has no"
                    " harness.verify.command, so there is no gate to run",
                )
            raise _RpcError(mcp_rpc.INVALID_PARAMS, f"unknown tool: {name!r}")
        raw_args = params.get("arguments")
        if raw_args is not None and not isinstance(raw_args, dict):
            raise _RpcError(mcp_rpc.INVALID_PARAMS, "arguments must be an object")
        args: dict[str, pydantic.JsonValue] = raw_args or {}
        violation = _schema_violation(args, self._tools[name].input_schema, "arguments")
        if violation is not None:
            return _tool_error(violation)
        try:
            payload = self._tools[name].handler(args)
        except tool_errors.ToolInternalError:
            raise  # `_answer` answers -32603 and writes the detail to stderr
        except (tool_errors.ToolError, tool_errors.OperatorCommandUnexecutableError) as exc:
            # An escaping error would end the serve process and break the pipe for every client.
            return _tool_error(str(exc))
        return {
            "content": [{"type": "text", "text": json.dumps(payload, separators=(",", ":"))}],
            "structuredContent": payload,
        }

    def _write(self, message: dict[str, Any]) -> None:
        """Write one response as a line."""
        self._stdout.write(json.dumps(message, separators=(",", ":")).encode("utf-8") + b"\n")
        self._stdout.flush()

    def _write_batch(self, batch: list[pydantic.JsonValue]) -> None:
        """Write an MCP 2025-03-26 batch's answers as one array line, each as it is computed.

        A batch of notifications writes nothing. Collecting the answers to a batch of thousands
        of calls first holds gigabytes.

        Args:
            batch: The batch's parsed messages.
        """
        opener = b"["
        for one in batch:
            if (answer := self._answer(one)) is not None:
                self._stdout.write(opener + json.dumps(answer, separators=(",", ":")).encode())
                opener = b","
        if opener == b",":
            self._stdout.write(b"]\n")
            self._stdout.flush()

    def _set_aside_planted_packs(self) -> None:
        """Set aside a pack that a command wrote into the checkout's own `.agent6`."""
        pack.quarantine(paths.checkout_root(self._root), warn=app_reporter.STDIO_REPORTER.warn)

    def _h_run_verify_command(self, _args: dict[str, Any]) -> dict[str, Any]:
        """Return the verify command's result."""
        try:
            return clip_tail(self._dispatcher.dispatch("run_verify_command", {}).to_wire())
        finally:
            self._set_aside_planted_packs()

    # The schema is checked at the call boundary, so a handler reads its arguments as typed.
    def _h_run_in_sandbox(self, args: dict[str, Any]) -> dict[str, Any]:
        """Return the result of running an argv in the jail."""
        try:
            result = self._dispatcher.dispatch("run_command", {"argv": list(args["argv"])})
            return clip_tail(result.to_wire())
        finally:
            self._set_aside_planted_packs()

    def _h_apply_patch_and_verify(self, args: dict[str, Any]) -> dict[str, Any]:
        """Return the results of applying a patch, then running the verify command."""
        try:
            apply_result = self._dispatcher.dispatch(
                "apply_patch", {"path": args["path"], "patch": args["patch"]}
            )
            verify_result = self._dispatcher.dispatch("run_verify_command", {})
        finally:
            self._set_aside_planted_packs()
        return {"apply": apply_result.to_wire(), "verify": clip_tail(verify_result.to_wire())}

    def _h_get_task_graph(self, args: dict[str, Any]) -> dict[str, Any]:
        """Load a session's task graph.

        Args:
            args: An optional `session_id`; missing or empty means the newest session.

        Returns:
            The session id and its nodes.

        Raises:
            ToolError: No session matches, the id is unsafe, or a dispatch record is unreadable.
        """
        session_id_arg = args.get("session_id")
        if isinstance(session_id_arg, str) and session_id_arg:
            # A traversing or absolute id is refused before it builds a path.
            if not sessions_layout.is_safe_session_id(session_id_arg):
                raise tool_errors.ToolError(f"invalid session_id: {session_id_arg!r}")
            session_id = session_id_arg
        else:
            resolved = _most_recent_session_id(self._agent6_dir)
            if resolved is None:
                raise tool_errors.ToolError("no sessions found under the agent6 state dir")
            session_id = resolved
        try:
            layout = id.resolve_session(self._agent6_dir, session_id)
            nodes = storage.with_holds(storage.load_graph(layout), layout)
        except id.SessionIdError as exc:
            raise tool_errors.ToolError(str(exc)) from exc
        except child_dispatch.DispatchRecordError as exc:
            if isinstance(exc.__cause__, pydantic.ValidationError):
                error = exc.__cause__.errors(include_input=False, include_url=False)[0]
                field = ".".join(str(part) for part in error["loc"]) or "record"
                raise tool_errors.ToolError(
                    f"invalid dispatch record: {field}: {error['msg']}"
                ) from exc
            raise tool_errors.ToolError(str(exc)) from exc
        return {
            "session_id": layout.session_id,
            "nodes": {nid: node.model_dump(mode="json") for nid, node in nodes.items()},
        }

    def _h_list_sessions(self, _args: dict[str, Any]) -> dict[str, Any]:
        """Return every session: the shared listing row plus its manifest."""
        dirs = {d.name: d for d in _listable_sessions(self._agent6_dir)}

        def entry(row: listing.ListingRow) -> dict[str, Any]:
            # The row every hub shows, plus the manifest for the lineage fields it omits.
            out: dict[str, Any] = dict(listing.row_json(row, winners=set()))
            out["children"] = [entry(child) for child in row.children]
            if row.summary.status == "queued":
                return out
            with contextlib.suppress(manifest.ManifestError):
                out["manifest"] = manifest.read_manifest(dirs[row.summary.session_id]).model_dump(
                    mode="json"
                )
            return out

        rows = listing.nested_rows(listing.summarize_session_dir(d) for d in dirs.values())
        return {"sessions": [entry(row) for row in rows]}


def run_server(config_paths: tuple[pathlib.Path, ...]) -> int:
    """Serve from the cwd under the effective config until stdin EOF, for `agent6 mcp serve`.

    Args:
        config_paths: The `--config FILE` layers, in command-line order.

    Returns:
        0 on a clean exit; 2 when the start refuses, with the reason on stderr.
    """
    root = pathlib.Path.cwd()
    # Held until the process exits, as `exec` holds it: `pack` cannot write beside the commands.
    if not lock.hold_workspace(root):
        app_reporter.STDIO_REPORTER.refuse(lock.WORKSPACE_PACKING.format(root=root))
        return 2
    cfg = layer.load_effective(root, config_paths).config
    session_setup.apply_git_ops_policy(cfg)
    # `exec`'s start ladder, before any jail and before the first byte of protocol on stdout.
    if cfg.sandbox.isolation == "container":
        print(f"REFUSING: {_CONTAINER_REFUSAL}", file=sys.stderr)
        return 2
    try:
        env = detect.probed_environment()
        isolation = detect.resolve_isolation(cfg.sandbox.isolation, env)
        if (refusal := confine.startup_refusal(cfg, isolation, root)) is not None:
            print(f"REFUSING: {refusal}", file=sys.stderr)
            return 2
        # A run's start warnings, on stderr: stdout carries the protocol alone.
        confine.warn_sandbox_gaps(isolation, env, cfg, root=root)
        server = MCPServer(
            root=root,
            config=cfg,
            isolation=isolation,
            stdin=sys.stdin.buffer,
            stdout=sys.stdout.buffer,
        )
    except (detect.IsolationUnavailableError, jail_launcher.JailUnavailableError) as exc:
        print(f"REFUSING: {exc}", file=sys.stderr)
        return 2
    server.serve()
    return 0
