# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Speak JSON-RPC 2.0 over stdio, with the `initialize` handshake.

Framing is line-delimited JSON with a bounded read, as `ui/mcp_server.py` frames:
an unbounded `readline` buffers a whole line before any size check.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import pathlib
import sys
import threading
import time
import traceback
from collections.abc import Callable
from typing import Any, BinaryIO

from agent6 import __version__, directive, json_input, json_shape
from agent6.app import frontend
from agent6.app.session import mcp_roster
from agent6.ui import directive_actions, operator_images
from agent6.ui.acp import auth, mcp_servers, model, prompt, review, rpc, updates, wire
from agent6.ui.acp import session as acp_session

# The protocol versions served, lowest first; `initialize` selects one for the connection.
VERSIONS: tuple[int, ...] = (1, 2)
# 4 MiB, the MCP server's cap, and a prompt's images; past it the payload is dropped, not buffered.
MAX_LINE_BYTES = (1 << 22) + operator_images.ENCODED_TOTAL_MAX
# How long EOF waits for an execution to reach a boundary: a verify's length, not a wedged run's.
EOF_GRACE_S = 30.0

# A handler's result when a worker thread replies later, so the read loop stays free for a cancel.
DEFERRED = object()
# A v1 request can carry a null id. None in a handler means a notification (no id).
_NULL_ID = object()


@dataclasses.dataclass
class _Pending:
    """One outstanding request to the client.

    Attributes:
        arrived: Set once the answer landed or the wait was abandoned.
        answer: The client's response frame.
    """

    arrived: threading.Event = dataclasses.field(default_factory=threading.Event)
    answer: dict[str, Any] | None = None


def capabilities_from(_client: dict[str, Any]) -> frontend.FrontendCapabilities:
    """Return the client's capabilities in the seam every front-end declares.

    Every ACP client must serve `session/request_permission`, so it can be asked.

    Returns:
        `can_ask` true, whatever the client declared.
    """
    return frontend.FrontendCapabilities(can_ask=True)


@dataclasses.dataclass
class ACPServer:
    """One ACP connection, owning the framing.

    Attributes:
        stdin: The client's requests.
        stdout: The replies and notifications.
        client_capabilities: What the client declared at `initialize`.
        sessions: How a prompt becomes a run; None in a transport-only test.
        protocol_version: The version `initialize` selected; 1 until then, as a v1 editor
            that skips the handshake is still served.
        unanswered: The prompts not answered yet, by session and message id, so a retry
            with the same idempotency key joins the first.
    """

    stdin: BinaryIO
    stdout: BinaryIO
    client_capabilities: frontend.FrontendCapabilities | None = None
    sessions: acp_session.Sessions | None = None
    protocol_version: int = 1
    unanswered: dict[tuple[str, str], prompt.Answer] = dataclasses.field(default_factory=dict)
    _handlers: dict[str, Any] = dataclasses.field(default_factory=dict)
    # One writer at a time: a reply and a worker's update interleaved is a line no editor parses.
    _write_lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    _client_ids: set[object] = dataclasses.field(default_factory=set)
    _pending: dict[object, _Pending] = dataclasses.field(default_factory=dict)
    _pending_lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    _next_id: int = 0
    _asks: int = 0  # under `_pending_lock`; numbers the calls v1 makes up for a bare prompt
    # The command list each v1 session got last.
    _commands: dict[str, tuple[model.Command, ...]] = dataclasses.field(default_factory=dict)
    _used: bool = False  # a request other than `initialize` arrived
    _plan_updates: bool = False
    _terminal_auth: bool = False
    _mcp_declared: tuple[str, ...] = ()
    _launch_dir: pathlib.Path = dataclasses.field(default_factory=pathlib.Path.cwd)
    _gone: bool = False  # the client's end of the pipe is closed

    def __post_init__(self) -> None:
        self._handlers = {
            "initialize": self._initialize,
            "auth/status": self._auth_status,
            "$/cancel_request": self._cancel_request,
            "session/new": self._session_new,
            "session/options": self._session_options,
            "session/list": self._session_list,
            "session/set_title": self._session_set_title,
            "session/load": self._session_load,
            "session/resume": self._session_resume,
            "session/close": self._session_close,
            "session/prompt": self._session_prompt,
            "session/cancel": self._session_cancel,
            "session/set_config_option": self._session_set_config_option,
        }

    def serve(self) -> None:
        """Read messages until EOF; requests are answered, notifications acted on."""
        while True:
            line = self.stdin.readline(MAX_LINE_BYTES + 1)
            if not line:
                # EOF: a live execution stops at a boundary rather than mid-git holding the locks.
                self.abandon_pending()
                if self.sessions is not None:
                    self.sessions.wait_for_executions(timeout_s=EOF_GRACE_S)
                return
            if len(line) > MAX_LINE_BYTES:
                # The payload is drained in bounded chunks and dropped; its id went with it.
                while line and not line.endswith(b"\n"):
                    line = self.stdin.readline(MAX_LINE_BYTES + 1)
                self.reply(
                    None,
                    error=rpc.RpcError(
                        rpc.INVALID_REQUEST,
                        f"a request line over {MAX_LINE_BYTES} bytes was dropped",
                    ),
                )
                continue
            if not line.strip():
                continue
            self._handle(line)

    def _handle(self, line: bytes) -> None:
        """Dispatch one message to its handler and send the reply it owes."""
        parsed = self._envelope(line)
        if parsed is None:
            return
        req_id, method, params = parsed
        if req_id is not None:
            with self._pending_lock:
                self._client_ids.add(req_id)
        self._used = self._used or (req_id is not None and method != "initialize")
        handler = self._handlers.get(method)
        if method == ("authenticate" if self.protocol_version == 1 else "auth/login"):
            handler = self._login
        if method == "session/load" and self.protocol_version >= 2:
            handler = None  # v2 has no load: `session/resume` replays
        if handler is None:
            if req_id is not None:  # an unknown notification is ignorable
                self.reply(
                    req_id, error=rpc.RpcError(rpc.METHOD_NOT_FOUND, f"unknown method: {method!r}")
                )
            return
        try:
            result = handler(params, req_id)
        except rpc.RpcError as exc:
            if req_id is not None:
                self.reply(req_id, error=exc, method=method)
            return
        except Exception as exc:  # a handler bug never kills the connection
            print(f"[agent6] {method}: {traceback.format_exc()}", file=sys.stderr)
            if req_id is not None:
                self.reply(
                    req_id, error=rpc.RpcError(rpc.INTERNAL_ERROR, f"{type(exc).__name__}: {exc}")
                )
            return
        if result is DEFERRED or req_id is None:
            return
        self.reply(req_id, result=result)
        if self.protocol_version == 1 and method in (
            "session/new",
            "session/load",
            "session/resume",
        ):
            # The editor learns a new session's id from the reply.
            self._complete_setup(result if method == "session/new" else params)

    def _complete_setup(self, opened: dict[str, Any]) -> None:
        """Send a v1 editor what its setup reply has no field for: skipped servers, commands."""
        sessions = self._sessions()
        session = sessions.get(opened)
        skips = [
            f"mcpServers[{index}]: {entry.reason}"
            for index, entry in enumerate(session.mcp_servers)
            if isinstance(entry, mcp_roster.Skipped)
        ]
        if skips:
            text = "Skipped editor MCP servers: " + "; ".join(skips) + "."
            self.update(session.acp_id, updates.notice(text))
        self._commands.pop(session.acp_id, None)  # each setup sends its list
        self.update(session.acp_id, model.AvailableCommandsUpdate(sessions.commands(session)))

    def _envelope(  # noqa: PLR0911
        self, line: bytes
    ) -> tuple[object, str, dict[str, Any]] | None:
        """Parse one line into its id, method and params.

        Invalid JSON has no id to echo, so its parse error carries a null id; the
        connection stays open.

        Args:
            line: One line the client sent.

        Returns:
            The id, method and params, or None when there is nothing to act on.
        """
        try:
            message = json_input.loads(line)
        except json.JSONDecodeError as exc:
            self.reply(None, error=rpc.RpcError(rpc.PARSE_ERROR, f"invalid JSON: {exc}"))
            return None
        if not json_shape.is_object(message):
            self.reply(
                None,
                error=rpc.RpcError(rpc.INVALID_REQUEST, "the JSON-RPC message must be an object"),
            )
            return None
        req_id = message.get("id")
        if "method" not in message and "id" in message and self._deliver(req_id, message):
            return None
        if req_id is None and "id" in message:
            req_id = _NULL_ID
        valid_id = req_id is _NULL_ID or (
            isinstance(req_id, str | int) and not isinstance(req_id, bool)
        )
        with self._pending_lock:
            duplicate = valid_id and req_id in self._client_ids
        if duplicate:
            self.reply(
                None, error=rpc.RpcError(rpc.INVALID_REQUEST, f"id {message['id']!r} is in use")
            )
            return None
        if message.get("jsonrpc") != "2.0":
            self.reply(
                req_id if valid_id and not self._ours(req_id) else None,
                error=rpc.RpcError(rpc.INVALID_REQUEST, "jsonrpc must be '2.0'"),
            )
            return None
        if req_id is _NULL_ID and self.protocol_version >= 2:
            self.reply(None, error=rpc.RpcError(rpc.INVALID_REQUEST, "id must not be null"))
            return None
        if req_id is not None and not valid_id:
            self.reply(
                None,
                error=rpc.RpcError(rpc.INVALID_REQUEST, "id must be a string, number, or null"),
            )
            return None
        method = message.get("method")
        raw = message.get("params")
        if not isinstance(method, str):
            if req_id is not None:
                # An error frame naming an id this server minted would answer its own request.
                self.reply(
                    None if self._ours(req_id) else req_id,
                    error=rpc.RpcError(rpc.INVALID_REQUEST, "no method"),
                )
            return None
        if raw is not None and not json_shape.is_object(raw):
            if req_id is not None:
                self.reply(
                    req_id,
                    error=rpc.RpcError(
                        rpc.INVALID_PARAMS, f"params for {method!r} must be an object"
                    ),
                )
            return None
        return req_id, method, raw or {}

    def abandon_pending(self) -> None:
        """Answer every outstanding request with nothing, because nobody will.

        Only the read loop delivers a client's answer; without this a worker would
        wait the full permission timeout, past the EOF grace, and be killed mid-run.
        """
        with self._pending_lock:
            waiting = list(self._pending.values())
            self._pending.clear()
        for slot in waiting:
            slot.arrived.set()

    @staticmethod
    def _ours(req_id: object) -> bool:
        """Return whether the id is one `request` minted."""
        return isinstance(req_id, str) and req_id.startswith("agent6-")

    def _deliver(self, req_id: object, message: dict[str, Any]) -> bool:
        """Hand a client response to the slot waiting for it.

        Args:
            req_id: The id the frame answers.
            message: The client's frame.

        Returns:
            Whether the frame is a response; late and unsolicited responses get no reply.
            A frame with neither result nor error leaves the approval pending.
        """
        if "result" not in message and "error" not in message:
            return False
        if not self._ours(req_id):
            return True
        with self._pending_lock:
            slot = self._pending.pop(req_id, None)
        if slot is None:
            return True
        slot.answer = message
        slot.arrived.set()
        return True

    def request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout_s: float,
        until: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Ask the client something and wait for its answer.

        Called from a worker thread, never the read loop, which delivers the answer.

        Args:
            method: The request's method.
            params: Its params.
            timeout_s: How long after sending to wait for the answer.
            until: Polled every 0.2 s and checked when a reply arrives; True discards the
                answer because the prompt was cancelled or answered by another route.

        Returns:
            The client's result object, or empty.

        Raises:
            TimeoutError: No answer came within `timeout_s` of sending.
        """
        if until is not None and until():
            return {}
        with self._pending_lock:
            self._next_id += 1
            req_id = f"agent6-{self._next_id}"
            slot = _Pending()
            self._pending[req_id] = slot
        self.notify_raw({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        deadline = time.monotonic() + timeout_s
        while not slot.arrived.wait(timeout=min(0.2, max(0.0, deadline - time.monotonic()))):
            timed_out = time.monotonic() >= deadline
            if timed_out or (until is not None and until()):
                with self._pending_lock:
                    self._pending.pop(req_id, None)
                if self.protocol_version >= 2:
                    # The wait is over: a v2 editor dismisses the prompt it still shows.
                    cancel = {"jsonrpc": "2.0", "method": "$/cancel_request"}
                    self.notify_raw({**cancel, "params": {"requestId": req_id}})
                if timed_out:
                    raise TimeoutError(f"{method}: no answer within {timeout_s:g}s")
                return {}
        if until is not None and until():
            return {}
        answer = slot.answer or {}
        result = answer.get("result")
        return result if json_shape.is_object(result) else {}

    def request_permission(
        self,
        acp_session_id: str,
        request: model.PermissionRequest,
        *,
        timeout_s: float,
        until: Callable[[], bool],
    ) -> int | None:
        """Put one approval or question to the editor as the connection's version asks it.

        v1 names a tool call in every request, so a prompt that gates none announces a
        call of its own and closes it with the answer.

        Args:
            acp_session_id: The conversation the request addresses.
            request: The prompt, the call it gates and its answers.
            timeout_s: How long after sending to wait for the answer.
            until: Polled while the answer is pending; True ends the wait.

        Returns:
            The place of the chosen option, or None for no usable answer.

        Raises:
            TimeoutError: No answer came within `timeout_s` of sending.
        """
        call_id = request.tool_call_id
        if not call_id and self.protocol_version == 1:
            with self._pending_lock:
                self._asks += 1
                call_id = f"ask-{acp_session_id}-{self._asks}"
        chosen: int | None = None
        try:
            answer = self.request(
                "session/request_permission",
                wire.permission_request(self.protocol_version, acp_session_id, request, call_id),
                timeout_s=timeout_s,
                until=until,
            )
            chosen = wire.selected_option(answer, len(request.options))
        finally:
            if call_id != request.tool_call_id:
                closed = "failed" if chosen is None else "completed"
                self.update(acp_session_id, model.ToolCallUpdate(call_id, closed))
        return chosen

    def _launch_paths(self) -> tuple[pathlib.Path, ...]:
        return self.sessions.config_paths if self.sessions is not None else ()

    def _auth_status(self, _params: dict[str, Any], _req_id: object) -> dict[str, Any]:
        return {"state": auth.status(self._launch_dir, self._launch_paths()).state}

    def _login(self, params: dict[str, Any], _req_id: object) -> dict[str, Any]:
        # Only the separate terminal signs in. A request can confirm the result.
        if not self._terminal_auth or params.get("methodId") != "connect":
            raise rpc.RpcError(rpc.INVALID_PARAMS, "methodId must name an offered auth method")
        auth.status(self._launch_dir, self._launch_paths()).require_ready()
        return {}

    def _logout(self, _params: dict[str, Any], req_id: object) -> dict[str, Any]:
        if req_id is not None:
            auth.sign_out(self._launch_dir, self._launch_paths())
        return {}

    def _session_new(self, params: dict[str, Any], _req_id: object) -> dict[str, Any]:
        """Return the reply to `session/new`: the new session's id, options and commands."""
        opened = self._sessions().new(
            params, version=self.protocol_version, declared=self._mcp_declared
        )
        return wire.result(self.protocol_version, opened)

    def _session_options(self, params: dict[str, Any], _req_id: object) -> dict[str, Any]:
        """Return the setup snapshot without opening a session."""
        return wire.result(self.protocol_version, self._sessions().preview(params))

    def _session_list(self, params: dict[str, Any], _req_id: object) -> dict[str, Any]:
        """Return the reply to `session/list`: the recorded runs, newest first."""
        return self._sessions().list(params)

    def _session_set_title(self, params: dict[str, Any], _req_id: object) -> dict[str, Any]:
        """Return the stored display title."""
        return self._sessions().set_title(params)

    def _session_load(self, params: dict[str, Any], _req_id: object) -> dict[str, Any]:
        """Return the reply to v1's `session/load`: a resume that replays from the start."""
        replaying = {**params, "replayFrom": {"type": "start"}}
        opened = self._sessions().resume(replaying, notify=self.update, declared=self._mcp_declared)
        return wire.result(1, opened)

    def _session_resume(self, params: dict[str, Any], _req_id: object) -> dict[str, Any]:
        """Return the reply to `session/resume`: the run's conversation, replayed when asked."""
        if self.protocol_version == 1:
            # v1's resume has no replay cursor: `session/load` is its replay.
            params = {key: value for key, value in params.items() if key != "replayFrom"}
        opened = self._sessions().resume(
            params,
            notify=self.update,
            version=self.protocol_version,
            declared=self._mcp_declared,
        )
        return wire.result(self.protocol_version, opened)

    def _session_set_config_option(self, params: dict[str, Any], _req_id: object) -> dict[str, Any]:
        """Return the reply to `session/set_config_option`: the complete config options."""
        if self.protocol_version == 1:
            params = {**params, "type": "id"}  # v1 has selects alone, and no tag for them
        chosen = self._sessions().set_config_option(params)
        return wire.result(self.protocol_version, chosen)

    def _session_close(self, params: dict[str, Any], req_id: object) -> object:
        """Serve `session/close`: end a conversation, cancelling a prompt in flight.

        Args:
            params: The `sessionId`.
            req_id: The id the reply answers, absent for a notification.

        Returns:
            The empty result, not sent for a notification. A v2 request to close an open
            session returns `DEFERRED`: its reply follows the cancelled work's last update.

        Raises:
            RpcError: Under v1, no such session.
        """
        sessions = self._sessions()
        closed: dict[str, Any] = {}
        if self.protocol_version == 1 or req_id is None:
            sessions.close(params, settled=lambda: None)
            return closed
        try:
            sessions.close(params, settled=lambda: self.reply(req_id, result=closed))
        except rpc.RpcError as exc:
            if exc.code != rpc.RESOURCE_NOT_FOUND:
                raise
            return closed
        return DEFERRED

    def _session_prompt(self, params: dict[str, Any], req_id: object) -> object:
        """Serve `session/prompt`; the turn answers as the connection's version orders it.

        Args:
            params: The `sessionId` and the `prompt` content blocks.
            req_id: The id the turn's answer carries.

        Returns:
            `DEFERRED`; or at once the id of the message a retried prompt already added.

        Raises:
            RpcError: The prompt came as a notification, which nothing could answer, or its
                blocks, its images or its idempotency key are malformed.
        """
        if req_id is None:
            raise rpc.RpcError(
                rpc.INVALID_REQUEST, "session/prompt is a request, not a notification"
            )
        sessions = self._sessions()
        session = sessions.get(params)
        images = prompt.image_blocks(params)
        strict = self.protocol_version >= 2
        text = prompt.words(params, allow_empty=bool(images), strict=strict)
        if images:
            # Checked before the worker starts, so a refused image answers this request.
            if text.startswith("/"):
                raise rpc.RpcError(
                    rpc.INVALID_PARAMS, "a slash command takes no image; send it with a prompt"
                )
            try:
                operator_images.decode(images)
            except operator_images.ImageRefusedError as exc:
                raise rpc.RpcError(rpc.INVALID_PARAMS, str(exc)) from exc

        # v1 has no idempotency key.
        key = params.get("idempotencyKey") if self.protocol_version >= 2 else None
        message_id = prompt.message_id(session.acp_id, key)
        waiting = self.unanswered.get((session.acp_id, message_id))
        if waiting is not None and waiting.join(req_id):
            return DEFERRED  # a retry of a prompt not answered yet shares its answer
        # Only a keyed prompt can repeat a message, so only it reads the run's record.
        if key is not None and prompt.holds(session, sessions.state_dir_for, message_id):
            return {"messageId": message_id}
        answer = prompt.Answer(
            version=self.protocol_version,
            session=session,
            message_id=message_id,
            request_ids=[req_id],
            reply=self.reply,
            answered=lambda: self.unanswered.pop((session.acp_id, message_id), None),
        )
        self.unanswered[session.acp_id, message_id] = answer
        turn = prompt.Turn(
            finish=answer.ended,
            inserted=answer.inserted,
            notify=functools.partial(self.update, session.acp_id),
            message_id=answer.message_id,
        )
        try:
            if review.handle_command(sessions, session, text, turn=turn):
                return DEFERRED
            # v2 takes a prompt during a run; v1 refuses it as busy.
            if (self.protocol_version >= 2 or not session.is_running()) and prompt.pick(
                session,
                sessions.state_dir_for(session.cwd),
                text,
                turn=turn,
                config_paths=sessions.config_paths,
                choose=functools.partial(sessions.choose, session),
            ):
                self.tell_options(session, sessions.build_options(session))
                return DEFERRED
            if self.protocol_version == 1 or not sessions.steer(
                session, text, turn=turn, images=images
            ):
                if directive.parse_background(text) is not None and not session.is_running():
                    raise rpc.RpcError(rpc.INVALID_PARAMS, directive_actions.NO_FOREGROUND)
                sessions.start_execution(session, text, turn=turn, images=images)
        except rpc.RpcError as exc:
            answer.ended(exc)  # refused before its message was added: its retries hear it too
        except Exception:
            # The handler's own fault answers this request; nothing will answer a retry that joined.
            self.unanswered.pop((session.acp_id, message_id), None)
            raise
        return DEFERRED

    def tell_options(
        self, session: acp_session.Session, current: list[dict[str, Any]], *, taken: bool = False
    ) -> None:
        """Tell the editor a session's config options when it holds others.

        Args:
            session: The session.
            current: Its complete config options now.
            taken: The loop took a request: the editor hears that also where no value changed.
        """
        if taken or current != session.config_options:
            session.config_options = current
            self.update(session.acp_id, model.ConfigOptionUpdate(current))

    def _cancel_request(self, params: dict[str, Any], req_id: object) -> dict[str, Any]:
        """Cancel only an unanswered prompt request from this editor.

        Args:
            params: The requestId to cancel.
            req_id: Absent on a notification.

        Returns:
            An empty result, never sent.

        Raises:
            RpcError: The editor sent a request instead of a notification.
        """
        if req_id is not None:
            raise rpc.RpcError(rpc.INVALID_REQUEST, "$/cancel_request is a notification")
        target = params.get("requestId")
        if target is None and "requestId" in params and self.protocol_version == 1:
            target = _NULL_ID
        elif not isinstance(target, str | int) or isinstance(target, bool):
            return {}
        # The worker removes answers while the reader dispatches notifications.
        for answer in self.unanswered.copy().values():
            if answer.cancel_request(target):
                self._sessions().cancel(answer.session)
                break
        return {}

    def _session_cancel(self, params: dict[str, Any], _req_id: object) -> dict[str, Any]:
        """Serve `session/cancel`, a notification.

        Under v2 it also ends every prompt sent before it that still waits.

        Args:
            params: The `sessionId` of the session to cancel.

        Returns:
            An empty result, never sent. A v1 editor is told of an unknown session; under
            v2 a cancel for one is ignored.
        """
        sessions = self._sessions()
        try:
            sessions.cancel(sessions.get(params), drop_waiting=self.protocol_version >= 2)
        except rpc.RpcError as exc:
            if self.protocol_version == 1:
                self.update(str(params.get("sessionId")), updates.notice(f"cancel: {exc.message}"))
        return {}

    def _sessions(self) -> acp_session.Sessions:
        """Return the session runner.

        Returns:
            The connection's session table.

        Raises:
            RpcError: None is wired.
        """
        if self.sessions is None:
            raise rpc.RpcError(rpc.INTERNAL_ERROR, "this connection has no session runner wired")
        return self.sessions

    def _initialize(self, params: dict[str, Any], req_id: object) -> dict[str, Any]:
        """Serve `initialize`: select the connection's version and exchange capabilities.

        Args:
            params: The client's `protocolVersion` and its capabilities.
            req_id: The handshake's request id.

        Returns:
            The highest version served that is at most the one requested, and the agent's
            capabilities in that version's shape.

        Raises:
            RpcError: The protocol version is not an integer from 0 to 65535, no version
                served is that low, or the client negotiates v2 too late or under a null id.
        """
        requested = params.get("protocolVersion")
        if (
            not isinstance(requested, int)
            or isinstance(requested, bool)
            or not 0 <= requested <= 65_535
        ):
            raise rpc.RpcError(
                rpc.INVALID_PARAMS, "protocolVersion must be an integer from 0 to 65535"
            )
        if req_id is _NULL_ID and requested >= 2:
            raise rpc.RpcError(rpc.INVALID_REQUEST, "id must not be null")
        if self._used and (self.protocol_version >= 2 or requested >= 2):
            raise rpc.RpcError(
                rpc.INVALID_REQUEST, "initialize must come before other requests to use v2"
            )
        served = [version for version in VERSIONS if version <= requested]
        if not served:
            raise rpc.RpcError(
                rpc.UNSUPPORTED_PROTOCOL_VERSION,
                "Unsupported protocol version",
                {"requested": requested, "supported": list(VERSIONS)},
            )
        self.protocol_version = served[-1]
        raw = params.get("clientCapabilities" if self.protocol_version == 1 else "capabilities")
        client = raw if json_shape.is_object(raw) else {}
        self._plan_updates = json_shape.is_object(client.get("plan"))
        self._terminal_auth = wire.terminal_auth(self.protocol_version, client)
        self.client_capabilities = capabilities_from(client)
        # Only a handshake with a reply can offer sign-out. A repeat replaces the offer.
        self._handlers.pop("logout", None)
        self._handlers.pop("auth/logout", None)
        if req_id is not None:
            if self.protocol_version == 1:
                self._handlers["logout"] = self._logout
            elif self._terminal_auth:
                self._handlers["auth/logout"] = self._logout
        self._mcp_declared = (
            mcp_servers.offer(self._launch_dir, self._launch_paths(), self.protocol_version)
            if req_id is not None
            else ()
        )
        return wire.initialize_result(
            self.protocol_version,
            __version__,
            terminal=self._terminal_auth,
            mcp=self._mcp_declared,
        )

    def reply(
        self,
        req_id: object,
        *,
        result: dict[str, Any] | None = None,
        error: rpc.RpcError | None = None,
        method: str = "",
    ) -> None:
        """Send a reply carrying the result, or the error as the connection's version reads it."""
        body: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id}
        if error is not None:
            body["error"] = wire.error(self.protocol_version, error, method=method)
        else:
            body["result"] = result if result is not None else {}
        self.notify_raw(body)

    def update(self, acp_session_id: str, update: model.Update) -> None:
        """Send one session update as the connection's version reads it, when it has a form.

        A v1 session gets no command list equal to the last one it got.

        Args:
            acp_session_id: The conversation the update belongs to.
            update: The update.
        """
        if self.protocol_version == 1 and isinstance(update, model.AvailableCommandsUpdate):
            # A v1 editor cannot send a prompt until the run ends.
            update = model.AvailableCommandsUpdate(
                tuple(c for c in update.commands if c.name != "background")
            )
            if self._commands.get(acp_session_id) == update.commands:
                return
            self._commands[acp_session_id] = update.commands
        body = wire.render(self.protocol_version, update, plan_updates=self._plan_updates)
        if body is not None:
            self.notify_raw(wire.notification(acp_session_id, body))

    def notify_raw(self, body: dict[str, Any]) -> None:
        """Write one message, encoded lossily: a lone surrogate must not desync the stream."""
        req_id = body.get("id")
        if req_id is _NULL_ID:
            body = {**body, "id": None}
        line = json.dumps(body, ensure_ascii=False, default=str) + "\n"
        gone = False
        with self._write_lock:
            if "method" not in body:
                # The reply owns the writer, so a reused id cannot overtake it.
                with self._pending_lock:
                    self._client_ids.discard(req_id)
            if self._gone:
                gone = True
            else:
                try:
                    self.stdout.write(line.encode("utf-8", "replace"))
                    self.stdout.flush()
                except BrokenPipeError:
                    # The editor closed; the run keeps going to its next boundary.
                    self._gone = True
                    gone = True
        if gone:
            self.abandon_pending()
