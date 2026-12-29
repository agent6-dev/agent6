# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Drive `agent6 acp` over stdio as an editor of each protocol version would.

A scripted client talks to the installed console script, and a local scripted endpoint
stands in for the provider. Every frame is checked against that version's schema.
"""

from __future__ import annotations

import base64
import collections
import contextlib
import http.server
import json
import os
import pathlib
import select
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any, override

import pytest

from agent6 import directive, paths
from agent6.sessions import layout
from agent6.ui import spawn
from tests import mcp_peer
from tests.acp import schema_check
from tests.unit import test_mcp_client, test_operator_images

Frame = dict[str, Any]
_WAIT_S = 60.0


def _chunk(name: str, arguments: dict[str, Any]) -> Frame:
    """Return one streamed model reply that calls a tool."""
    call: Frame = {"index": 0, "id": f"call-{name}", "type": "function"}
    call["function"] = {"name": name, "arguments": json.dumps(arguments)}
    choice = {"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}
    usage = {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}
    return {"choices": [choice], "usage": usage}


FINISH = _chunk("finish_session", {"summary": "The recorded model summary."})
LIST = _chunk("read_file", {"path": "."})


class _Provider(http.server.ThreadingHTTPServer):
    """Answer each model call with the script's next step.

    Attributes:
        script: The replies, in order: a chunk, or an HTTP status to fail with.
        scripted: Which requests consume the script. Other callers finish immediately.
        hold: While it is clear, a call waits here after its first words.
        asked: Set each time a call has streamed its first words.
        requests: The body of every call, in order.
    """

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Call)
        self.script: collections.deque[Frame | int] = collections.deque()
        self.scripted: Callable[[str], bool] = lambda _: True
        self.hold = threading.Event()
        self.hold.set()
        self.asked = threading.Event()
        self.requests: list[str] = []


class _Call(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        provider = self.server
        assert isinstance(provider, _Provider)
        request = self.rfile.read(int(self.headers["Content-Length"])).decode()
        provider.requests.append(request)
        step = (
            provider.script.popleft() if provider.script and provider.scripted(request) else FINISH
        )
        if isinstance(step, int):
            body = json.dumps({"error": {"message": "the scripted provider refused"}}).encode()
            self.send_response(step)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        # The body ends when the connection closes, so a held call is a stream in flight.
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        with contextlib.suppress(OSError):  # a cancelled call's reader is gone
            self._say({"choices": [{"index": 0, "delta": {"content": "Thinking. "}}]})
            provider.asked.set()
            while not provider.hold.wait(0.2):
                # A live stream keeps sending: the agent notices a cancel at the next byte.
                self.wfile.write(b": waiting\n\n")
                self.wfile.flush()
            self._say(step)
            self.wfile.write(b"data: [DONE]\n\n")

    def _say(self, chunk: Frame) -> None:
        self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
        self.wfile.flush()

    @override
    def log_message(self, *args: object, **kwargs: object) -> None:
        pass


class _Editor:
    """One connection to `agent6 acp`, speaking one protocol version."""

    def __init__(self, exe: pathlib.Path, config: pathlib.Path, repo: pathlib.Path, version: int):
        self.version = version
        self.stderr = repo.parent / f"stderr-{version}"
        root = ["--allow-root"] if os.geteuid() == 0 else []
        self._log = self.stderr.open("ab")
        self._proc = subprocess.Popen(
            [str(exe), *root, "--config", str(config), "acp"],
            cwd=repo,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            bufsize=0,
        )
        self._next = 0
        self.frames: list[Frame] = []

    def send(self, method: str, params: Frame) -> int:
        """Send one request and return its id."""
        self._next += 1
        self._write({"id": self._next, "method": method, "params": params})
        return self._next

    def notify(self, method: str, params: Frame) -> None:
        self._write({"method": method, "params": params})

    def _write(self, *messages: Frame) -> None:
        assert self._proc.stdin is not None
        lines = [json.dumps({"jsonrpc": "2.0", **message}) + "\n" for message in messages]
        self._proc.stdin.write("".join(lines).encode())

    def until(self, done: Callable[[Frame], bool]) -> list[Frame]:
        """Read frames until one satisfies `done`; return those read, each schema-checked."""
        assert self._proc.stdout is not None
        got: list[Frame] = []
        while True:
            ready = select.select([self._proc.stdout], [], [], _WAIT_S)[0]
            assert ready, f"no frame arrived; got {got}\n{self.stderr.read_text()}"
            line = self._proc.stdout.readline()
            assert line, f"the agent closed its output; got {got}\n{self.stderr.read_text()}"
            frame = json.loads(line)
            self._check(frame)
            got.append(frame)
            self.frames.append(frame)
            if done(frame):
                return got

    def reply_to(self, req_id: int) -> Frame:
        """Read until the reply to a request and return it."""
        return self.until(lambda frame: frame.get("id") == req_id)[-1]

    def _check(self, frame: Frame) -> None:
        if frame.get("method") != "session/update":
            return
        found = (
            schema_check.errors("SessionNotification", frame["params"])
            if self.version == 1
            else schema_check.v2_errors("UpdateSessionNotification", frame["params"])
        )
        assert not found, f"{found}\n{json.dumps(frame)}"

    def close(self) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.close()
        try:
            self._proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        self._log.close()


def _console_script() -> pathlib.Path:
    exe = pathlib.Path(sys.executable).with_name("agent6")
    if not exe.is_file():
        pytest.skip("agent6 console script is not installed beside the test interpreter")
    return exe


def test_registry_gets_terminal_auth_with_an_empty_home(tmp_path: pathlib.Path) -> None:
    """The registry checks the v1 offer before any model or provider is configured."""
    home = tmp_path / "home"
    home.mkdir()
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": 1,
            "clientInfo": {"name": "ACP Registry Validator", "version": "1.0.0"},
            "clientCapabilities": {
                "terminal": True,
                "fs": {"readTextFile": True, "writeTextFile": True},
                "_meta": {"terminal_output": True, "terminal-auth": True},
            },
        },
    }
    root = ["--allow-root"] if os.geteuid() == 0 else []
    proc = subprocess.run(
        [str(_console_script()), *root, "acp"],
        cwd=tmp_path,
        env={
            "HOME": str(home),
            "PATH": os.environ["PATH"],
            "TERM": "dumb",
            "TMPDIR": str(tmp_path),
        },
        input=json.dumps(request) + "\n",
        check=False,
        text=True,
        capture_output=True,
        timeout=_WAIT_S,
    )
    assert proc.returncode == 0, proc.stderr
    response = json.loads(proc.stdout)
    result = response["result"]
    assert response == {"jsonrpc": "2.0", "id": 1, "result": result}
    assert not schema_check.errors("InitializeResponse", result)
    assert result["protocolVersion"] == 1
    assert result["authMethods"] == [
        {"type": "terminal", "id": "connect", "name": "Connect a provider", "args": ["connect"]}
    ]
    state = home / ".local" / "state" / "agent6"
    for path in tmp_path.rglob("*"):
        assert path.is_relative_to(state) or (path.is_dir() and path in state.parents), path


@pytest.fixture
def scripted(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest
) -> Iterator[tuple[_Provider, Callable[[int], _Editor]]]:
    """Yield the scripted provider and a factory of editors on one repository."""
    exe = _console_script()
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    identity = ["-c", "user.name=t", "-c", "user.email=t@t"]
    seed = ["commit", "-q", "--allow-empty", "-m", "seed"]
    subprocess.run(["git", "-C", str(repo), *identity, *seed], check=True)
    provider = _Provider()
    serving = threading.Thread(target=provider.serve_forever, daemon=True)
    serving.start()
    config = tmp_path / "config.toml"
    commands = getattr(request, "param", "deny")
    config.write_text(
        '[providers.recorded]\nbackend = "openai"\nauth_style = "none"\n'
        f'base_url = "http://127.0.0.1:{provider.server_port}/v1"\n'
        '[models.default]\nmodel = "recorded/recorded"\n'
        f'[sandbox]\nisolation = "none"\nrun_commands = "{commands}"\n',
        encoding="utf-8",
    )
    editors: list[_Editor] = []

    def connect(version: int) -> _Editor:
        editors.append(_Editor(exe, config, repo, version))
        return editors[-1]

    try:
        yield provider, connect
    finally:
        provider.hold.set()
        for editor in editors:
            editor.close()
        provider.shutdown()
        provider.server_close()
        serving.join(timeout=5)


def _text(text: str) -> list[Frame]:
    return [{"type": "text", "text": text}]


def _updates(frames: list[Frame], kind: str) -> list[Frame]:
    """Return the bodies of the `session/update` frames of one kind."""
    bodies = [f["params"]["update"] for f in frames if f.get("method") == "session/update"]
    return [body for body in bodies if body["sessionUpdate"] == kind]


def steered_id(frames: list[Frame], req_id: int) -> str:
    """Return the message id a prompt's reply carried."""
    return str(next(f for f in frames if f.get("id") == req_id)["result"]["messageId"])


def _idle(frame: Frame) -> bool:
    update = frame.get("params", {}).get("update", {})
    return update.get("sessionUpdate") == "state_update" and update.get("state") == "idle"


def _open(editor: _Editor, repo: pathlib.Path) -> str:
    """Initialize the connection and return a new session's id."""
    info = {"name": "scripted", "version": "0"}
    shaped = (
        {"clientCapabilities": {}} if editor.version == 1 else {"info": info, "capabilities": {}}
    )
    hello = editor.reply_to(
        editor.send("initialize", {"protocolVersion": editor.version, **shaped})
    )
    assert hello["result"]["protocolVersion"] == editor.version
    created = editor.reply_to(editor.send("session/new", {"cwd": str(repo)}))["result"]
    if editor.version == 2:
        assert not schema_check.v2_errors("NewSessionResponse", created)
    return str(created["sessionId"])


def test_a_connection_serving_v1_requests_cannot_switch_to_v2(
    scripted: tuple[_Provider, Callable[[int], _Editor]],
) -> None:
    """A late handshake cannot change the wire format of a connection already serving v1."""
    _provider, connect = scripted
    editor = connect(1)
    assert editor.reply_to(editor.send("session/list", {}))["result"] == {"sessions": []}
    late = editor.reply_to(editor.send("initialize", {"protocolVersion": 2}))
    assert late.get("error", {}).get("code") == -32600, late
    missing = editor.reply_to(editor.send("session/close", {"sessionId": "absent"}))
    assert missing["error"]["code"] == -32602, "the connection still speaks v1"


def test_a_stray_response_gets_no_reply(
    scripted: tuple[_Provider, Callable[[int], _Editor]],
) -> None:
    """Replying to a response invented a request and echoed its id as an error."""
    _provider, connect = scripted
    editor = connect(2)
    editor.reply_to(editor.send("initialize", {"protocolVersion": 2}))
    editor._write({"id": 50, "result": {}})
    editor._write({"id": "stray", "error": {"code": -32600, "message": "invalid request"}})
    listed = editor.send("session/list", {})
    frames = editor.until(lambda frame: frame.get("id") == listed)
    assert [frame["id"] for frame in frames] == [listed]


def test_a_prompt_of_only_an_image_reaches_the_provider(
    scripted: tuple[_Provider, Callable[[int], _Editor]], tmp_path: pathlib.Path
) -> None:
    """Slash-command dispatch tried to read a word from an image-only prompt."""
    provider, connect = scripted
    editor = connect(1)
    session = _open(editor, tmp_path / "repo")
    data = base64.b64encode(test_operator_images.png()).decode("ascii")
    image = {"type": "image", "mimeType": "image/png", "data": data}
    response = editor.reply_to(
        editor.send("session/prompt", {"sessionId": session, "prompt": [image]})
    )
    assert response.get("result") == {"stopReason": "end_turn"}, response
    assert f"data:image/png;base64,{data}" in provider.requests[0]


def test_an_empty_cursor_does_not_restart_the_listing(
    scripted: tuple[_Provider, Callable[[int], _Editor]],
) -> None:
    """Even the empty string is a cursor, and the single-page listing takes none."""
    _provider, connect = scripted
    editor = connect(2)
    editor.reply_to(editor.send("initialize", {"protocolVersion": 2}))
    listed = editor.reply_to(editor.send("session/list", {"cursor": None}))
    assert listed["result"] == {"sessions": []}
    paged = editor.reply_to(editor.send("session/list", {"cursor": ""}))
    assert paged.get("error", {}).get("code") == -32602, paged


def test_list_orders_runs_across_open_repositories_by_activity(
    scripted: tuple[_Provider, Callable[[int], _Editor]], tmp_path: pathlib.Path
) -> None:
    """Sorting each repository separately put the older repo's runs first."""
    _provider, connect = scripted
    editor = connect(1)
    repo, other = tmp_path / "repo", tmp_path / "z-repo"
    subprocess.run(["git", "clone", "-q", str(repo), str(other)], check=True)
    older = _open(editor, repo)
    newer = editor.reply_to(editor.send("session/new", {"cwd": str(other)}))["result"]["sessionId"]
    for session in (older, newer):
        prompt = editor.send("session/prompt", {"sessionId": session, "prompt": _text("Finish.")})
        assert editor.reply_to(prompt)["result"]["stopReason"] == "end_turn"
    listed = editor.reply_to(editor.send("session/list", {}))["result"]["sessions"]
    assert [row["sessionId"] for row in listed] == [newer, older]


def test_a_close_notification_closes_without_a_reply(
    scripted: tuple[_Provider, Callable[[int], _Editor]], tmp_path: pathlib.Path
) -> None:
    """The v2 close callback sent a reply even when the editor sent no id."""
    _provider, connect = scripted
    editor = connect(2)
    session = _open(editor, tmp_path / "repo")
    editor.notify("session/close", {"sessionId": session})
    prompt = editor.send("session/prompt", {"sessionId": session, "prompt": _text("Hello.")})
    frames = editor.until(lambda f: f.get("id") == prompt)
    assert [f["id"] for f in frames] == [prompt]
    assert frames[0]["error"]["code"] == -32002


@pytest.mark.parametrize("version", [1, 2])
def test_an_explicit_null_id_is_not_a_notification(
    scripted: tuple[_Provider, Callable[[int], _Editor]], version: int
) -> None:
    """The first handshake swallowed a null id before it knew which version to serve."""
    _provider, connect = scripted
    editor = connect(version)
    editor._write({"id": None, "method": "initialize", "params": {"protocolVersion": version}})
    fence = editor.send("session/list", {})
    frames = editor.until(lambda f: f.get("id") == fence)
    assert [f["id"] for f in frames] == [None, fence]
    if version == 1:
        assert frames[0]["result"]["protocolVersion"] == 1
    else:
        assert frames[0]["error"]["code"] == -32600
        closed = editor.reply_to(editor.send("session/close", {"sessionId": "absent"}))
        assert closed["error"]["code"] == -32602, "a refused handshake must not select v2"


def test_only_the_outstanding_request_can_answer_its_id(
    scripted: tuple[_Provider, Callable[[int], _Editor]], tmp_path: pathlib.Path
) -> None:
    """A duplicate id answered a waiting prompt with the result of another method."""
    provider, connect = scripted
    editor = connect(1)
    session = _open(editor, tmp_path / "repo")
    provider.hold.clear()
    active = editor.send("session/prompt", {"sessionId": session, "prompt": _text("Wait.")})
    assert provider.asked.wait(_WAIT_S)
    duplicate = {"id": active, "method": "session/list"}
    editor._write(duplicate)
    editor._write({**duplicate, "params": []})
    fence = editor.send("session/list", {})
    replies = editor.until(lambda frame: frame.get("id") == fence)
    assert [(r["id"], r.get("error", {}).get("code")) for r in replies[:-1] if "id" in r] == [
        (None, -32600),
        (None, -32600),
    ]
    editor.notify("session/cancel", {"sessionId": session})
    assert editor.reply_to(active)["result"] == {"stopReason": "cancelled"}
    editor._write(duplicate)
    assert "sessions" in editor.reply_to(active)["result"], "an answered id is free again"


@pytest.mark.parametrize("scripted", ["ask"], indirect=True)
def test_a_stopped_command_reads_cancelled_live_and_on_replay(
    scripted: tuple[_Provider, Callable[[int], _Editor]], tmp_path: pathlib.Path
) -> None:
    """A command killed by the operator returned a tool result and was shown as completed."""
    provider, connect = scripted
    repo = tmp_path / "repo"
    editor = connect(2)
    session = _open(editor, repo)
    provider.script.append(
        _chunk("run_command", {"argv": ["sh", "-c", "touch started; exec sleep 60"]})
    )
    editor.send("session/prompt", {"sessionId": session, "prompt": _text("Wait.")})
    ask = editor.until(lambda f: f.get("method") == "session/request_permission")[-1]
    options = ask["params"]["options"]
    once = next(o["optionId"] for o in options if o["kind"] == "allow_once")
    editor._write(
        {"id": ask["id"], "result": {"outcome": {"outcome": "selected", "optionId": once}}}
    )
    deadline = time.monotonic() + _WAIT_S
    while not (repo / "started").exists():
        assert time.monotonic() < deadline, editor.stderr.read_text()
        time.sleep(0.02)
    editor.notify("session/cancel", {"sessionId": session})
    live = editor.until(_idle)
    assert _updates(live, "state_update")[-1]["stopReason"] == "cancelled"
    cursor = {"sessionId": session, "cwd": str(repo), "replayFrom": {"type": "start"}}
    resume = editor.send("session/resume", cursor)
    replayed = editor.until(lambda f: f.get("id") == resume)
    call_id = ask["params"]["subject"]["toolCall"]["toolCallId"]
    for frames in (live, replayed):
        call = [u for u in _updates(frames, "tool_call_update") if u["toolCallId"] == call_id]
        assert call[-1]["status"] == "cancelled", call[-1]


@pytest.mark.parametrize("scripted", ["ask"], indirect=True)
@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("tool", ["run_command", "run_verify_command", "mcp__fake__echo"])
def test_a_cancel_at_an_open_permission_is_no_denial_live_or_on_replay(
    scripted: tuple[_Provider, Callable[[int], _Editor]],
    tmp_path: pathlib.Path,
    version: int,
    tool: str,
) -> None:
    """The call read `denied`, then `failed`, though nobody had answered its approval.

    The model read `not approved` of an MCP call when the next prompt resumed the run.
    """
    provider, connect = scripted
    repo = tmp_path / "repo"
    with (tmp_path / "config.toml").open("a", encoding="utf-8") as config:
        config.write('[harness.verify]\ncommand = ["true"]\n[models.worker]\nverify = "never"\n')
        server = json.dumps(test_mcp_client._fake_server_argv())
        config.write(f"[mcp]\nenabled = true\n[mcp.servers.fake]\ncommand = {server}\n")
    editor = connect(version)
    session = _open(editor, repo)
    provider.script.append(_chunk(tool, {"argv": ["true"]} if tool == "run_command" else {}))
    prompt = editor.send("session/prompt", {"sessionId": session, "prompt": _text("Run it.")})
    live = editor.until(lambda f: f.get("method") == "session/request_permission")
    editor.notify("session/cancel", {"sessionId": session})
    live += editor.until(_idle if version == 2 else lambda f: f.get("id") == prompt)
    cursor = {"sessionId": session, "cwd": str(repo), "replayFrom": {"type": "start"}}
    reopen = editor.send("session/load" if version == 1 else "session/resume", cursor)
    replayed = editor.until(lambda f: f.get("id") == reopen)
    waiting, ended = ("pending", "failed") if version == 1 else ("paused", "cancelled")
    for frames in (live, replayed):
        calls = _updates(frames, "tool_call") + _updates(frames, "tool_call_update")
        statuses = [call["status"] for call in calls]
        assert statuses[0] == "in_progress" and statuses[-2:] == [waiting, ended], calls
        assert "denied" not in json.dumps(calls)
    prompt = editor.send("session/prompt", {"sessionId": session, "prompt": _text("Go on.")})
    editor.until(_idle if version == 2 else lambda f: f.get("id") == prompt)
    messages = json.loads(provider.requests[1])["messages"]
    (read,) = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
    said = "not run: the run was asked to stop while awaiting approval"
    assert read == {"error": f"{tool} {said}"}


_ACP_MCP_OPT_IN = "acp_stdio_servers = true\nacp_http_servers = true\n"


def _answer_mcp(editor: _Editor, session: str, tool: str, kind: str, text: str) -> None:
    """Answer the advertised option on the announced call, never a synthetic prompt."""
    frames = editor.until(
        lambda f: (
            f.get("method") == "session/request_permission"
            or _idle(f)
            or (editor.version == 1 and "id" in f)
        )
    )
    ask = frames[-1]
    assert ask.get("method") == "session/request_permission", editor.stderr.read_text()
    params = ask["params"]
    errors = schema_check.errors if editor.version == 1 else schema_check.v2_errors
    assert not errors("RequestPermissionRequest", params)
    assert params["sessionId"] == session
    gate = params if editor.version == 1 else params["subject"]
    call_id = gate["toolCall"]["toolCallId"]
    announcement = "tool_call" if editor.version == 1 else "tool_call_update"
    assert any(call["toolCallId"] == call_id for call in _updates(frames, announcement))
    title = gate["toolCall"]["title"] if editor.version == 1 else params["title"]
    assert tool in title and text in title
    option = next(o for o in params["options"] if o["kind"] == kind)
    outcome = {"outcome": "selected", "optionId": option["optionId"]}
    editor._write({"id": ask["id"], "result": {"outcome": outcome}})


@pytest.fixture
def remote() -> Iterator[mcp_peer.Peer]:
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        yield peer


@pytest.mark.parametrize("version", [1, 2])
def test_client_mcp_live(
    scripted: tuple[_Provider, Callable[[int], _Editor]],
    tmp_path: pathlib.Path,
    version: int,
    remote: mcp_peer.Peer,
) -> None:
    """Each prompt discovers both servers before approval and keeps their credentials private."""
    provider, connect = scripted
    repo = tmp_path / "repo"
    with (tmp_path / "config.toml").open("a") as config:
        config.write("[mcp]\nenabled = true\n" + _ACP_MCP_OPT_IN)
    editor = connect(version)
    hello = editor.reply_to(editor.send("initialize", {"protocolVersion": version}))["result"]
    if version == 1:
        assert not schema_check.errors("InitializeResponse", hello)
        assert hello["agentCapabilities"]["mcpCapabilities"] == {"http": True}
    else:
        assert not schema_check.v2_errors("InitializeResponse", hello)
        assert hello["capabilities"]["session"]["mcp"] == {"http": {}, "stdio": {}}
    pids = tmp_path / "echo-pids"
    exe, flag, script = test_mcp_client._fake_server_argv(block_on="refused")
    startup = (
        "import os, sys\n"
        "assert os.environ['EDITOR_KEY'] == 'private-env' and sys.argv[1] == 'private-arg'\n"
        f"with open({str(pids)!r}, 'a') as p: print(os.getpid(), file=p)\n"
    )
    server: Frame = {
        "name": "editor",
        "command": exe,
        "args": [flag, startup + script, "private-arg"],
        "env": [{"name": "EDITOR_KEY", "value": "private-env"}],
    }
    if version == 2:
        server["type"] = "stdio"
    assert remote.spec.http
    url = remote.spec.http.url
    http: Frame = {
        "name": "remote",
        "type": "http",
        "url": url + "?key=private%2Dquery",
        "headers": [
            {"name": "Authorization", "value": "Bearer private-token"},
            {"name": "X-Editor", "value": "private-header"},
            {"name": "Mcp-Session-Id", "value": "private-spoof"},
        ],
    }

    def answer(request: Frame) -> mcp_peer.Reply:
        args = request["params"]["arguments"]
        echo = "private-token private-header private-query"
        if args["a"] == 0:
            return 401, f"denied {echo}".encode()
        return 200, {"result": {"content": _text(f"{args['a'] + args['b']} {echo}")}}

    remote.answers["tools/call"] = answer
    created = editor.reply_to(
        editor.send("session/new", {"cwd": str(repo), "mcpServers": [server, http]})
    )
    session = created["result"]["sessionId"]
    assert not pids.exists() and not remote.seen
    tool = "mcp__editor__echo"
    add = "mcp__remote__add_numbers"
    for index, (kind, text) in enumerate((("reject_once", "refused"), ("allow_once", "approved"))):
        args = {"a": index, "b": 41}
        provider.script.extend([_chunk(tool, {"text": text}), _chunk(add, args), FINISH])
        prompt = editor.send("session/prompt", {"sessionId": session, "prompt": _text("Echo.")})
        _answer_mcp(editor, session, tool, kind, text)
        offered = json.loads(provider.requests[3 * index])["tools"]
        assert {tool, add} <= {entry["function"]["name"] for entry in offered}
        assert remote.methods[3 * index :] == ["server/discover", "tools/list"]
        _answer_mcp(editor, session, add, "allow_once", "41")
        if version == 1:
            assert editor.reply_to(prompt)["result"] == {"stopReason": "end_turn"}
        else:
            assert editor.until(_idle)[-1]["params"]["update"]["stopReason"] == "end_turn"
        assert remote.methods[3 * index :] == ["server/discover", "tools/list", "tools/call"]
        assert remote.seen[-1][0]["params"]["arguments"] == args
        messages = json.loads(provider.requests[3 * index + 2])["messages"]
        result, total = [m["content"] for m in messages if m["role"] == "tool"][-2:]
        if index == 0:
            assert "not approved" in result
            assert "HTTP 401" in total and "denied" in total
            assert total.count("<REDACTED>") == 3 and "private-query" not in total
        else:
            assert json.loads(result) == {"content": _text("approved")}
            assert json.loads(total) == {"content": _text("42 <REDACTED> <REDACTED> private-query")}
        started = pids.read_text().splitlines()
        assert len(started) == index + 1
        with pytest.raises(ProcessLookupError):
            os.kill(int(started[-1]), 0)
    for request, headers in remote.seen:
        assert headers["authorization"] == "Bearer private-token"
        assert headers["x-editor"] == "private-header"
        assert headers["mcp-method"] == request["method"] and "mcp-session-id" not in headers
    assert remote.paths == ["/mcp?key=private%2Dquery"] * 6
    saved = layout.session_layout(paths.state_dir(repo), session)
    assert saved is not None
    rows = [json.loads(line) for line in saved.logs_path.read_text().splitlines()]
    answers = [(row["source"], row["approved"]) for row in rows if row["type"] == "approval.answer"]
    assert answers == [("acp", False), ("acp", True), ("acp", True), ("acp", True)]
    root = ["--allow-root"] if os.geteuid() == 0 else []
    shown = subprocess.run(
        [
            str(_console_script()),
            *root,
            "--config",
            str(tmp_path / "config.toml"),
            "config",
            "show",
            "--json",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
        timeout=_WAIT_S,
    )
    assert json.loads(shown.stdout)["mcp.acp_http_servers"]["value"] is True
    public = json.dumps(editor.frames) + editor.stderr.read_text() + "".join(provider.requests)
    public += shown.stdout + shown.stderr
    assert any(saved.checkpoints_dir.glob("*.json"))
    records = [p.read_bytes() for p in saved.session_dir.rglob("*") if p.is_file()]
    for secret in (
        "private-env",
        "private-arg",
        str(pids),
        url,
        "private-token",
        "private-header",
        "private-spoof",
        "private%2Dquery",
    ):
        assert secret not in public
        assert not any(secret.encode() in record for record in records)


def test_editor_tools_do_not_reach_children_or_cli_resumes(
    scripted: tuple[_Provider, Callable[[int], _Editor]], tmp_path: pathlib.Path
) -> None:
    """A child and both forms of CLI resume see the same config, not the editor list."""
    provider, connect = scripted
    repo = tmp_path / "repo"
    config_path = tmp_path / "config.toml"
    with config_path.open("a") as config:
        config.write("[mcp]\nenabled = true\n" + _ACP_MCP_OPT_IN)
    editor = connect(1)
    editor.reply_to(editor.send("initialize", {"protocolVersion": 1}))
    exe, *args = test_mcp_client._fake_server_argv()
    server: Frame = {"name": "editor", "command": exe, "args": args, "env": []}
    params = {"cwd": str(repo), "mcpServers": [server]}
    session = editor.reply_to(editor.send("session/new", params))["result"]["sessionId"]

    def tools(body: str) -> set[str]:
        return {tool["function"]["name"] for tool in json.loads(body)["tools"]}

    provider.scripted = lambda body: "parallel" in tools(body)
    provider.script.append(_chunk("parallel", {"task": "Report on the child clone."}))
    provider.script.append(_chunk("read_background", {"wait_s": 30}))
    prompt = editor.send("session/prompt", {"sessionId": session, "prompt": _text("Delegate.")})
    assert editor.reply_to(prompt)["result"] == {"stopReason": "end_turn"}
    editor.reply_to(editor.send("session/close", {"sessionId": session}))

    assert "mcp__editor__echo" in tools(provider.requests[0])
    children = [body for body in provider.requests if "parallel" not in tools(body)]
    assert children, editor.stderr.read_text()
    assert all("mcp__editor__echo" not in tools(body) for body in children)
    root = ["--allow-root"] if os.geteuid() == 0 else []
    for detached in (False, True):
        before = len(provider.requests)
        # The scripted provider speaks only streaming responses, even to a CLI without a tty.
        stream = spawn.DETACHED_RUN_ENV if detached else {"AGENT6_STREAM_TO_LOG": "1"}
        result = subprocess.run(
            [
                str(_console_script()),
                *root,
                "--config",
                str(config_path),
                "resume",
                session,
                "--steer=Continue.",
            ],
            cwd=repo,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=_WAIT_S,
            env={**os.environ, **stream},
            start_new_session=detached,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert len(provider.requests) > before
        assert all("mcp__editor__echo" not in tools(body) for body in provider.requests[before:])


@pytest.mark.parametrize("switches", ["", _ACP_MCP_OPT_IN], ids=["default", "opt-in"])
def test_v1_skipped_editor_mcp_servers_get_one_live_notice(
    scripted: tuple[_Provider, Callable[[int], _Editor]], tmp_path: pathlib.Path, switches: str
) -> None:
    """The setup notice belongs to the editor, not the recorded run or its replay."""
    provider, connect = scripted
    repo = tmp_path / "repo"
    with (tmp_path / "config.toml").open("a") as config:
        config.write("[mcp]\nenabled = true\n" + switches)
    command = tmp_path / "editor-command"
    command.write_text('#!/bin/sh\ntouch "$1"\n')
    command.chmod(0o700)
    marker = tmp_path / "started"
    line = "[agent6] Skipped editor MCP servers: "
    if not switches:
        line += "mcpServers[0]: mcp.acp_stdio_servers was false at session setup; "
        line += "mcpServers[1]: initialize did not advertise HTTP.\n"
    else:
        line += "mcpServers[1]: unsupported MCP transport.\n"
    editor = connect(1)
    hello = editor.reply_to(editor.send("initialize", {"protocolVersion": 1}))
    caps = hello["result"]["agentCapabilities"]
    if switches:
        assert caps["mcpCapabilities"] == {"http": True}
    else:
        assert "mcpCapabilities" not in caps
    with socket.create_server(("127.0.0.1", 0)) as listener:
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/editor-url"
        servers = [
            {
                "name": "editor-local",
                "command": str(command),
                "args": [str(marker)],
                "env": [{"name": "TOKEN", "value": "editor-env-value"}],
            },
            {
                "type": "sse" if switches else "http",
                "name": "editor-remote",
                "url": url,
                "headers": [{"name": "Authorization", "value": "editor-header-value"}],
            },
        ]
        params: Frame = {"cwd": str(repo), "mcpServers": servers}
        created = editor.reply_to(editor.send("session/new", params))
        assert "result" in created, created
        assert not marker.exists()
        session = created["result"]["sessionId"]
        prompt = editor.send("session/prompt", {"sessionId": session, "prompt": _text("Finish.")})
        assert editor.reply_to(prompt)["result"] == {"stopReason": "end_turn"}
        params["sessionId"] = session
        load = editor.send("session/load", params)
        replay = editor.until(lambda f: f.get("id") == load)
        assert _updates(replay, "user_message_chunk")[0]["content"]["text"] == "Finish."
        assert "result" in replay[-1]
        fence = editor.send("session/list", {})
        editor.reply_to(fence)
        assert not select.select([listener], [], [], 0)[0]
    assert marker.exists() == bool(switches)
    notices = [f for f in editor.frames if "Skipped editor MCP servers" in str(f)]
    assert notices == [
        editor.frames[editor.frames.index(reply) + 1] for reply in (created, replay[-1])
    ]
    for notice in notices:
        assert notice["method"] == "session/update"
        assert notice["params"]["sessionId"] == session
        update = notice["params"]["update"]
        assert update["sessionUpdate"] == "agent_message_chunk"
        assert update["content"] == {"type": "text", "text": line}
    saved = layout.session_layout(paths.state_dir(repo), session)
    assert saved is not None and provider.requests
    record = saved.logs_path.read_text() + "".join(provider.requests)
    assert "Skipped editor MCP servers" not in record
    missing = [
        row["server"]
        for row in map(json.loads, saved.logs_path.read_text().splitlines())
        if row["type"] == "mcp.server_unavailable"
    ]
    if switches:
        assert missing == ["mcpServers[1]", "editor-local"]
    else:
        assert missing == ["mcpServers[0]", "mcpServers[1]"]
        assert "editor-local" not in record + json.dumps(editor.frames) + editor.stderr.read_text()
    for value in (
        str(command),
        url,
        "editor-env-value",
        "editor-header-value",
        "editor-remote",
    ):
        assert value not in record + json.dumps(editor.frames) + editor.stderr.read_text()


@pytest.mark.parametrize("switches", ["", _ACP_MCP_OPT_IN], ids=["default", "opt-in"])
def test_v2_refuses_editor_mcp_transports_before_replay(
    scripted: tuple[_Provider, Callable[[int], _Editor]], tmp_path: pathlib.Path, switches: str
) -> None:
    """v2 rejects an unsupported transport even after a valid server, without replay."""
    _provider, connect = scripted
    if switches:
        with (tmp_path / "config.toml").open("a") as config:
            config.write("[mcp]\nenabled = true\n" + switches)
    editor = connect(2)
    repo = tmp_path / "repo"
    session = _open(editor, repo)
    declared = editor.frames[0]["result"]["capabilities"]["session"]
    if switches:
        assert declared["mcp"] == {"http": {}, "stdio": {}}
    else:
        assert "mcp" not in declared
    editor.send("session/prompt", {"sessionId": session, "prompt": _text("Finish.")})
    editor.until(_idle)
    editor.reply_to(editor.send("session/close", {"sessionId": session}))
    with mcp_peer.endpoint(mcp_peer.LEGACY) as peer:
        assert peer.spec.http
        remote = {"name": "editor", "type": "http", "url": peer.spec.http.url + "?key=private"}
        prefix = [remote] if switches else []
        invalid: list[tuple[Frame, str]] = [
            ({"type": "sse"}, "type"),
            ({"type": "_custom"}, "type"),
        ]
        if switches:
            invalid.extend(
                [
                    ({**remote, "name": "other", "url": "http://private@localhost"}, "url"),
                    (
                        {
                            **remote,
                            "name": "other",
                            "headers": [{"name": "X", "value": "private\r"}],
                        },
                        "headers[0].value",
                    ),
                ]
            )
        else:
            invalid.extend([({"type": "stdio", "command": "/bin/false"}, "type"), (remote, "type")])
        for method in ("session/new", "session/resume"):
            params: Frame = {"cwd": str(repo)}
            if method == "session/resume":
                params.update(sessionId=session, replayFrom={"type": "start"})
            for server, field in invalid:
                params["mcpServers"] = [*prefix, {"name": "other", **server}]
                before = len(editor.frames)
                refusal = editor.reply_to(editor.send(method, params))
                editor.reply_to(editor.send("session/list", {}))
                assert len(editor.frames) == before + 2, "no replay or notice on refusal"
                assert refusal["error"]["code"] == -32602
                assert f"mcpServers[{len(prefix)}].{field}" in refusal["error"]["message"]
                assert "private" not in str(refusal)
        assert not peer.seen


def test_a_v1_editor_drives_a_run_to_each_of_its_ends(
    scripted: tuple[_Provider, Callable[[int], _Editor]], tmp_path: pathlib.Path
) -> None:
    """v1: the prompt's reply is the turn, a failure is its error, `session/load` replays."""
    provider, connect = scripted
    repo = tmp_path / "repo"
    editor = connect(1)
    session = _open(editor, repo)
    rename = editor.send("session/set_title", {"sessionId": session, "title": "Display"})
    assert editor.reply_to(rename)["result"] == {"title": "Display"}
    prompt = {"sessionId": session, "prompt": _text("Finish.")}

    first = editor.send("session/prompt", prompt)
    ended = editor.until(lambda f: f.get("id") == first)
    assert ended[-1]["result"] == {"stopReason": "end_turn"}
    assert [u["title"] for u in _updates(ended, "session_info_update")] == ["Display"]
    assert not _updates(ended, "user_message_chunk"), "v1 never echoes the editor's own prompt"

    provider.hold.clear()
    provider.asked.clear()
    held = editor.send("session/prompt", {"sessionId": session, "prompt": _text("Wait here.")})
    assert provider.asked.wait(_WAIT_S)
    busy = editor.reply_to(editor.send("session/prompt", prompt))
    assert busy["error"]["code"] == -32602, "a v1 session refuses a prompt during a run"
    move = editor.send("session/prompt", {"sessionId": session, "prompt": _text("/background")})
    assert editor.reply_to(move)["error"] == busy["error"]
    editor.notify("session/cancel", {"sessionId": session})
    assert editor.reply_to(held)["result"] == {"stopReason": "cancelled"}
    provider.hold.set()

    provider.script.append(400)
    failed = editor.reply_to(editor.send("session/prompt", prompt))
    assert failed["error"]["code"] == -32603, failed
    assert "refusal" not in json.dumps(failed)

    again = connect(1)
    again.reply_to(again.send("initialize", {"protocolVersion": 1, "clientCapabilities": {}}))
    load = again.send("session/load", {"sessionId": session, "cwd": str(repo), "mcpServers": []})
    replayed = again.until(lambda f: f.get("id") == load)
    assert "configOptions" in replayed[-1]["result"]
    assert _updates(replayed, "session_info_update")[-1]["title"] == "Display"
    said = [u["content"]["text"] for u in _updates(replayed, "user_message_chunk")]
    assert said[:2] == ["Finish.", "Wait here."]
    for frames in (replayed, editor.frames):
        words = "".join(u["content"]["text"] for u in _updates(frames, "agent_message_chunk"))
        assert words.count("The recorded model summary.") == 1, words
        assert words.count("model call was cut short") == 1, words
        assert words.count("(HTTP 400)") == 1, words


def test_a_v2_editor_drives_a_run_to_each_of_its_ends(
    scripted: tuple[_Provider, Callable[[int], _Editor]], tmp_path: pathlib.Path
) -> None:
    """v2: the reply names the added message, the state carries each end, a run takes a steer."""
    provider, connect = scripted
    repo = tmp_path / "repo"
    editor = connect(2)
    session = _open(editor, repo)
    prompt = {"sessionId": session, "prompt": _text("Finish.")}
    keyed = prompt | {"idempotencyKey": "key-of-the-first-prompt"}

    first = editor.send("session/prompt", keyed)
    turn = editor.until(_idle)
    (reply,) = [f for f in turn if f.get("id") == first]
    assert not schema_check.v2_errors("PromptResponse", reply["result"])
    states = [(u["state"], u.get("stopReason")) for u in _updates(turn, "state_update")]
    assert states == [("running", None), ("idle", "end_turn")]
    (echo,) = _updates(turn, "user_message")
    assert echo["messageId"] == reply["result"]["messageId"]
    assert echo["content"] == _text("Finish.")
    assert _updates(turn, "agent_message"), "the run's ending never reached the editor"

    provider.script.extend([LIST, FINISH])
    provider.hold.clear()
    provider.asked.clear()
    long = editor.send("session/prompt", {"sessionId": session, "prompt": _text("Look around.")})
    editor.reply_to(long)
    assert provider.asked.wait(_WAIT_S)
    hi = {"sessionId": session, "prompt": _text("Also say hi."), "idempotencyKey": "key-of-hi"}
    steer = editor.send("session/prompt", hi)
    steered = editor.until(lambda f: f.get("id") == steer)
    retry = editor.send("session/prompt", hi)
    steered += editor.until(lambda f: f.get("id") == retry)
    assert steered_id(steered, retry) == steered_id(steered, steer)
    provider.hold.set()
    steered += editor.until(_idle)
    assert [u["state"] for u in _updates(steered, "state_update")] == ["idle"]
    echoes = [u for u in _updates(steered, "user_message") if u["content"] == _text("Also say hi.")]
    assert [u["messageId"] for u in echoes] == [steered_id(steered, steer)]
    assert "Also say hi." in provider.requests[-1], "the run never took the steer"
    assert "Also say hi." not in provider.requests[-2]

    provider.hold.clear()
    provider.asked.clear()
    held = editor.send("session/prompt", {"sessionId": session, "prompt": _text("Wait here.")})
    started = editor.until(lambda f: f.get("id") == held)
    assert "messageId" in started[-1]["result"]
    assert provider.asked.wait(_WAIT_S)
    editor.notify("session/cancel", {"sessionId": session})
    cancelled = editor.until(_idle)
    assert _updates(cancelled, "state_update")[-1]["stopReason"] == "cancelled"
    provider.hold.set()

    provider.script.append(400)
    failing = editor.send("session/prompt", prompt)
    broken = editor.until(_idle)
    assert "messageId" in next(f for f in broken if f.get("id") == failing)["result"]
    ending = _updates(broken, "state_update")[-1]
    assert ending["stopReason"] == "error"
    assert ending["error"]["code"] == -32603, ending

    again = connect(2)
    info = {"name": "scripted", "version": "0"}
    again.reply_to(again.send("initialize", {"protocolVersion": 2, "info": info}))
    cursor = {"sessionId": session, "cwd": str(repo), "replayFrom": {"type": "start"}}
    resume = again.send("session/resume", cursor)
    replayed = again.until(lambda f: f.get("id") == resume)
    assert not schema_check.v2_errors("ResumeSessionResponse", replayed[-1]["result"])
    kinds = [f["params"]["update"]["sessionUpdate"] for f in replayed[:-1]]
    assert kinds[-3:] == ["replay_complete", "session_info_update", "state_update"]
    said = [(u["content"][0]["text"], u["messageId"]) for u in _updates(replayed, "user_message")]
    assert [text for text, _id in said[:4]] == [
        "Finish.",
        "Look around.",
        "Also say hi.",
        "Wait here.",
    ]
    assert said[0][1] == reply["result"]["messageId"], "a replayed message kept its id"
    assert said[2][1] == steered_id(steered, steer)

    asked = len(provider.requests)
    retried = again.send("session/prompt", keyed)
    listed = again.send("session/list", {"cwd": str(repo)})
    after = again.until(lambda f: f.get("id") == listed)
    assert [f.get("id") for f in after] == [retried, listed], "the retry started work"
    assert after[0]["result"] == {"messageId": reply["result"]["messageId"]}
    assert len(provider.requests) == asked


@pytest.mark.parametrize("version", [1, 2])
def test_an_editor_is_offered_the_commands_its_next_prompt_can_use(
    scripted: tuple[_Provider, Callable[[int], _Editor]], tmp_path: pathlib.Path, version: int
) -> None:
    """`/pin`, `/receipt` and others were offered before a first prompt, which refuses them."""
    _provider, connect = scripted
    repo = tmp_path / "repo"
    first, later = (
        [command.name.removeprefix("/") for command in directive.commands_for(surface)]
        for surface in ("acp start", "acp")
    )
    assert first == ["parallel", "review", "model", "effort"] and {"pin", "receipt"} <= set(later)

    if version == 1:
        later.remove("background")

    def opened(editor: _Editor) -> list[str]:
        """Return what a setup offers: v2's reply holds it, and v1's is followed by it."""
        if version == 2:
            return [c["name"] for c in editor.frames[-1]["result"]["availableCommands"]]
        (update,) = _updates(editor.until(lambda f: "id" not in f), "available_commands_update")
        return [c["name"] for c in update["availableCommands"]]

    editor = connect(version)
    session = _open(editor, repo)
    assert opened(editor) == first
    prompt = editor.send("session/prompt", {"sessionId": session, "prompt": _text("Finish.")})
    turn = editor.until(_idle if version == 2 else lambda f: f.get("id") == prompt)
    (update,) = _updates(turn, "available_commands_update")
    assert [c["name"] for c in update["availableCommands"]] == later

    reopened = connect(version)
    reopened.reply_to(reopened.send("initialize", {"protocolVersion": version}))
    params = {"sessionId": session, "cwd": str(repo)}
    reopened.reply_to(reopened.send("session/resume", params))
    assert opened(reopened) == later


@pytest.mark.parametrize("version", [1, 2])
def test_a_lone_command_of_another_front_end_is_refused_at_every_prompt(
    scripted: tuple[_Provider, Callable[[int], _Editor]], tmp_path: pathlib.Path, version: int
) -> None:
    """A lone `/undo` reached the model as task text once a run was recorded."""
    provider, connect = scripted
    editor = connect(version)
    session = _open(editor, tmp_path / "repo")

    words = ("/undo", "/UNDO", "/abort", "/exit", "/detach")

    def prompt(text: str) -> int:
        return editor.send("session/prompt", {"sessionId": session, "prompt": _text(text)})

    def ended(prompt_id: int) -> None:
        editor.until(_idle if version == 2 else lambda f: f.get("id") == prompt_id)

    def refusals() -> dict[str, tuple[int, str]]:
        """Return the error each lone word answers with: its code and its message."""
        errors = {word: editor.reply_to(prompt(word)).get("error", {}) for word in words}
        return {word: (error.get("code"), error.get("message")) for word, error in errors.items()}

    def expected(surface: directive.Surface, *, live: bool = False) -> dict[str, tuple[int, str]]:
        offered = ", ".join(
            command.name
            for command in directive.commands_for(surface)
            if live or command.name != "/background"
        )
        why = "is neither a command nor an enabled skill here, so it was not sent"
        send = f"use {offered}, or add words to send it as text"
        return {word: (-32602, f"{word} {why}; {send}") for word in words}

    assert refusals() == expected("acp start")
    assert not provider.requests
    provider.hold.clear()
    first = prompt("/undo the last rename")
    assert provider.asked.wait(_WAIT_S)
    during = refusals()
    if version == 2:
        assert during == expected("acp", live=True)
    else:
        assert {code for code, _why in during.values()} == {-32602}, "v1 takes no prompt in a run"
    provider.hold.set()
    ended(first)
    assert refusals() == expected("acp")
    assert len(provider.requests) == 1, "a refused word called the model"
    ended(prompt("/undo the rename before it"))
    assert len(provider.requests) == 2
    for request, text in zip(provider.requests, ("last rename", "rename before it"), strict=True):
        assert f"/undo the {text}" in request, "words after it make it text"


def _gate_at_start(config_path: pathlib.Path) -> None:
    """Configure a gate that runs before the first model call, so before any checkpoint."""
    with config_path.open("a", encoding="utf-8") as config:
        config.write('[harness.verify]\ncommand = ["true"]\nat_start = true\n')
        config.write('[models.worker]\nverify = "finish"\n')


def _gated_turn(editor: _Editor, session: str, text: str, *, cancel: bool = False) -> None:
    """Run one prompt, cancelled at the approval its start gate asks for or allowed there."""
    prompt = editor.send("session/prompt", {"sessionId": session, "prompt": _text(text)})
    _end_gated(editor, session, prompt, cancel=cancel)


def _end_gated(editor: _Editor, session: str, prompt: int, *, cancel: bool = False) -> None:
    """Read up to the end of a prompt's turn, answering the approval its start gate asks for."""
    while True:
        frame = editor.until(
            lambda f: (
                f.get("method") == "session/request_permission"
                or (_idle(f) if editor.version == 2 else f.get("id") == prompt)
            )
        )[-1]
        if frame.get("method") != "session/request_permission":
            return
        if cancel:
            editor.notify("session/cancel", {"sessionId": session})
            continue
        options = frame["params"]["options"]
        allow = next(o["optionId"] for o in options if o["kind"] == "allow_always")
        outcome = {"outcome": "selected", "optionId": allow}
        editor._write({"id": frame["id"], "result": {"outcome": outcome}})


@pytest.mark.parametrize("scripted", ["ask"], indirect=True)
@pytest.mark.parametrize("version", [1, 2])
def test_a_v1_editor_gets_no_command_list_it_already_holds(
    scripted: tuple[_Provider, Callable[[int], _Editor]], tmp_path: pathlib.Path, version: int
) -> None:
    """A prompt that replaced a run without a resume point sent v1 the same list again."""
    _provider, connect = scripted
    repo = tmp_path / "repo"
    _gate_at_start(tmp_path / "config.toml")
    editor = connect(version)
    session = _open(editor, repo)
    created = editor.reply_to(editor.send("session/new", {"cwd": str(repo)}))
    other = created["result"]["sessionId"]
    _gated_turn(editor, session, "First.", cancel=True)
    _gated_turn(editor, session, "Second.")
    _gated_turn(editor, other, "Elsewhere.")
    replaying = {"sessionId": session, "cwd": str(repo), "replayFrom": {"type": "start"}}
    method = "session/load" if version == 1 else "session/resume"
    assert "result" in editor.reply_to(editor.send(method, replaying))
    editor.reply_to(editor.send("session/list", {}))  # a v1 setup sends its list after its reply

    def sent(session_id: str) -> list[list[str]]:
        own = [f for f in editor.frames if f.get("params", {}).get("sessionId") == session_id]
        lists = _updates(own, "available_commands_update")
        return [[command["name"] for command in update["availableCommands"]] for update in lists]

    first, later = (
        [command.name.removeprefix("/") for command in directive.commands_for(surface)]
        for surface in ("acp start", "acp")
    )
    starts = [f for f in editor.frames if "this prompt starts a new run" in json.dumps(f)]
    assert len(starts) == 1, "the second prompt replaced the first one's run"
    if version == 1:
        later.remove("background")
        assert sent(session) == [first, later, later], "its setup, its first run, its load"
        assert sent(other) == [first, later], "each session holds its own list"
    else:
        assert sent(session) == [later, later], "v2 gets the list as each run starts"
        assert sent(other) == [later]


def _rows(repo: pathlib.Path, run: str, kind: str) -> list[Frame]:
    """Return the rows of one type in a run's journal."""
    saved = layout.session_layout(paths.state_dir(repo), run)
    assert saved is not None
    journal = map(json.loads, saved.logs_path.read_text().splitlines())
    return [row for row in journal if row["type"] == kind]


@pytest.mark.parametrize("scripted", ["ask"], indirect=True)
@pytest.mark.parametrize("version", [1, 2])
def test_the_first_id_reaches_the_run_that_replaced_it_after_a_restart(
    scripted: tuple[_Provider, Callable[[int], _Editor]], tmp_path: pathlib.Path, version: int
) -> None:
    """A prompt cancelled before its first turn cost the editor its thread at the next restart."""
    _provider, connect = scripted
    repo = tmp_path / "repo"
    _gate_at_start(tmp_path / "config.toml")
    editor = connect(version)
    held = _open(editor, repo)
    _gated_turn(editor, held, "First.", cancel=True)
    _gated_turn(editor, held, "Second.", cancel=True)
    _gated_turn(editor, held, "Third.")
    (replaced,) = _rows(repo, held, "session.replaced")
    (again,) = _rows(repo, replaced["new_session_id"], "session.replaced")
    last = again["new_session_id"]
    assert replaced.keys() == {"ts", "type", "event_id", "new_session_id"}
    editor.close()

    restarted = connect(version)
    restarted.reply_to(restarted.send("initialize", {"protocolVersion": version}))
    params = {"sessionId": held, "cwd": str(repo), "replayFrom": {"type": "start"}}
    for method in ("session/resume", "session/load")[: 3 - version]:  # v2 has no load
        reply = restarted.reply_to(restarted.send(method, params))
        assert "result" in reply, reply
    said = _updates(restarted.frames, "user_message" if version == 2 else "user_message_chunk")
    assert [str(update["content"]).count("Third.") for update in said] == [1]
    assert {f["params"]["sessionId"] for f in restarted.frames if "params" in f} == {held}

    _gated_turn(restarted, held, "Fourth.")
    assert [row["steer"] for row in _rows(repo, last, "session.resume")] == ["Fourth."]
    assert not _rows(repo, last, "session.replaced"), "a run with a resume point goes on"


@pytest.mark.parametrize("scripted", ["ask"], indirect=True)
def test_a_prompt_sent_after_a_cancel_runs_when_the_cancelled_run_has_ended(
    scripted: tuple[_Provider, Callable[[int], _Editor]], tmp_path: pathlib.Path
) -> None:
    """It got its `messageId`, then nothing ran, and after a restart the thread was gone."""
    provider, connect = scripted
    repo = tmp_path / "repo"
    _gate_at_start(tmp_path / "config.toml")
    editor = connect(2)
    held = _open(editor, repo)

    def prompt(text: str) -> int:
        return editor.send("session/prompt", {"sessionId": held, "prompt": _text(text)})

    def at_the_gate(_frame: Frame) -> bool:
        """The run asked at its gate and the journal's tail reported the first message."""
        asked = any(f.get("method") == "session/request_permission" for f in editor.frames)
        return asked and bool(_updates(editor.frames, "user_message"))

    first = prompt("First.")
    editor.until(at_the_gate)  # the two come from two threads, in either order
    second = prompt("Second.")
    editor.until(lambda f: f.get("id") == second)
    editor.notify("session/cancel", {"sessionId": held})
    third = prompt("Third.")
    editor.until(_idle)
    _end_gated(editor, held, third)
    ends = [u for u in _updates(editor.frames, "state_update") if u["state"] == "idle"]
    assert [end["stopReason"] for end in ends] == ["cancelled", "end_turn"]
    shown = [(u["content"], u["messageId"]) for u in _updates(editor.frames, "user_message")]
    sent = (("First.", first), ("Second.", second), ("Third.", third))
    assert shown == [(_text(text), steered_id(editor.frames, req)) for text, req in sent]
    assert len(provider.requests) == 1 and "Third." in provider.requests[0]
    assert "Second." not in provider.requests[0], "the cancel ended it with the first one"
    (replaced,) = _rows(repo, held, "session.replaced")
    (started,) = _rows(repo, replaced["new_session_id"], "session.start")
    assert (started["user_task"], started["message_id"]) == ("Third.", shown[2][1])
    editor.close()

    restarted = connect(2)
    restarted.reply_to(restarted.send("initialize", {"protocolVersion": 2}))
    params = {"sessionId": held, "cwd": str(repo), "replayFrom": {"type": "start"}}
    assert "result" in restarted.reply_to(restarted.send("session/resume", params))
    replayed = _updates(restarted.frames, "user_message")
    assert [(u["content"], u["messageId"]) for u in replayed] == shown[2:]


@pytest.mark.parametrize("scripted", ["ask"], indirect=True)
def test_a_v1_session_refuses_a_prompt_until_its_cancelled_run_has_ended(
    scripted: tuple[_Provider, Callable[[int], _Editor]], tmp_path: pathlib.Path
) -> None:
    """No v1 prompt can wait: each one sent during a run is refused, a cancelled run's too."""
    _provider, connect = scripted
    _gate_at_start(tmp_path / "config.toml")
    editor = connect(1)
    session = _open(editor, tmp_path / "repo")
    first = editor.send("session/prompt", {"sessionId": session, "prompt": _text("First.")})
    editor.until(lambda f: f.get("method") == "session/request_permission")
    late = {"sessionId": session, "prompt": _text("Second.")}
    before = editor.reply_to(editor.send("session/prompt", late))
    # In one write, so that the prompt is read before the cancelled run can end.
    editor._write(
        {"method": "session/cancel", "params": {"sessionId": session}},
        {"id": "after", "method": "session/prompt", "params": late},
    )
    frames = editor.until(lambda f: f.get("id") == first)
    after = next(f for f in frames if f.get("id") == "after")
    refused = {"code": -32602, "message": "that session already has a prompt in flight"}
    assert before["error"] == after["error"] == refused
    assert frames[-1]["result"] == {"stopReason": "cancelled"}


@pytest.mark.parametrize("version", [1, 2])
def test_a_replay_says_where_the_work_is_now(
    scripted: tuple[_Provider, Callable[[int], _Editor]], tmp_path: pathlib.Path, version: int
) -> None:
    """A reopened thread lost the live end's branch and merge command, and never knew of a merge."""
    provider, connect = scripted
    repo = tmp_path / "repo"
    editor = connect(version)
    session = _open(editor, repo)
    created = {"path": "new.txt", "new_string": "x\n", "kind": "create"}
    provider.script.extend([_chunk("apply_edit", created), FINISH])
    prompt = editor.send("session/prompt", {"sessionId": session, "prompt": _text("Edit.")})
    live = editor.until(_idle if version == 2 else lambda f: f.get("id") == prompt)

    def said(frames: list[Frame]) -> list[str]:
        bodies = _updates(frames, "agent_message") + _updates(frames, "agent_message_chunk")
        texts = [body["content"] for body in bodies]
        return [t[0]["text"] if isinstance(t, list) else t["text"] for t in texts]

    def replayed() -> list[str]:
        method = "session/load" if version == 1 else "session/resume"
        cursor = {"sessionId": session, "cwd": str(repo), "replayFrom": {"type": "start"}}
        request = editor.send(method, cursor)
        return said(editor.until(lambda f: f.get("id") == request))

    branch = f"agent6/{session}"
    assert f"[agent6] changes are on {branch}\n" in said(live)
    where = f"changes are on {branch}; merge with: agent6 sessions merge {session}"
    assert replayed()[-1] == f"[agent6] {where}\n"

    root = ["--allow-root"] if os.geteuid() == 0 else []
    config = str(tmp_path / "config.toml")
    merge = [str(_console_script()), *root, "--config", config, "sessions", "merge", session]
    subprocess.run(merge, cwd=repo, check=True, capture_output=True, timeout=_WAIT_S)
    after = replayed()
    assert after[-1] == "[agent6] changes merged into main\n"
    assert "sessions merge" not in "".join(after)


@pytest.mark.parametrize("scripted", ["ask"], indirect=True)
@pytest.mark.parametrize("version", [1, 2])
def test_a_replay_says_what_each_execution_said_of_its_final_tree(
    scripted: tuple[_Provider, Callable[[int], _Editor]], tmp_path: pathlib.Path, version: int
) -> None:
    """A reopened thread lost whether the gate passed on the tree each prompt ended with."""
    provider, connect = scripted
    repo = tmp_path / "repo"
    with (tmp_path / "config.toml").open("a", encoding="utf-8") as config:
        config.write('[harness.verify]\ncommand = ["test", "!", "-e", "bad.txt"]\n')
        config.write('[models.worker]\nverify = "finish"\n')
    editor = connect(version)
    session = _open(editor, repo)

    def said(frames: list[Frame]) -> list[tuple[str, str]]:
        """Return agent6's own lines, each with its message id."""
        bodies = [f["params"]["update"] for f in frames if f.get("method") == "session/update"]
        lines: list[tuple[str, str]] = []
        for body in bodies:
            if body["sessionUpdate"] in ("agent_message", "agent_message_chunk"):
                content = body["content"]
                text = content[0]["text"] if isinstance(content, list) else content["text"]
                lines.append((body["messageId"], text))
        return [(message_id, text) for message_id, text in lines if text.startswith("[agent6] ")]

    def verdicts(lines: list[tuple[str, str]]) -> list[tuple[str, str]]:
        return [line for line in lines if line[1].startswith("[agent6] Final tree ")]

    live: list[tuple[str, str]] = []
    counts: list[int] = []
    for path in ("good.txt", "", "bad.txt"):
        if path:
            edit = {"path": path, "new_string": "x\n", "kind": "create"}
            provider.script.append(_chunk("apply_edit", edit))
        before = len(editor.frames)
        _gated_turn(editor, session, "Go on.")
        turn = said(editor.frames[before:])
        counts.append(len(verdicts(turn)))
        live += turn
    assert counts == [1, 0, 1], "one for each execution that ran the gate"
    assert [text.splitlines()[0] for _id, text in verdicts(live)] == [
        "[agent6] Final tree passed",
        "[agent6] Final tree not certified",
    ]

    method = "session/load" if version == 1 else "session/resume"
    cursor = {"sessionId": session, "cwd": str(repo), "replayFrom": {"type": "start"}}
    request = editor.send(method, cursor)
    frames = editor.until(lambda f: f.get("id") == request)
    replayed = said(frames)
    assert verdicts(replayed) == verdicts(live)
    # In its place: the lines both carry come in one order.
    both = set(live) & set(replayed)
    assert [line for line in replayed if line in both] == [line for line in live if line in both]
    assert not _updates(frames, "available_commands_update"), "the setup sends the list"
    assert len(_updates(frames, "session_info_update")) == 1, "the setup sends the title"


def test_a_waiting_steer_precedes_the_next_prompt_on_its_first_model_call(
    scripted: tuple[_Provider, Callable[[int], _Editor]], tmp_path: pathlib.Path
) -> None:
    """A run that ends on the call a steer arrived in leaves the steer queued for a later one."""
    provider, connect = scripted
    editor = connect(2)
    session = _open(editor, tmp_path / "repo")

    def prompt(text: str) -> Frame:
        return {"sessionId": session, "prompt": _text(text)}

    provider.hold.clear()
    provider.asked.clear()
    editor.reply_to(editor.send("session/prompt", prompt("Wrap up.")))
    assert provider.asked.wait(_WAIT_S)
    late = editor.send("session/prompt", prompt("One more thing."))
    first = editor.until(lambda f: f.get("id") == late)
    provider.hold.set()
    first += editor.until(_idle)
    assert len(provider.requests) == 1, "the run ended on the call the steer arrived in"

    provider.script.append(FINISH)
    editor.send("session/prompt", prompt("And then stop."))
    second = editor.until(_idle)
    assert len(provider.requests) == 2
    first_call = provider.requests[1]
    assert first_call.index("One more thing.") < first_call.index("And then stop.")
    said = [u["content"][0]["text"] for u in _updates(second, "user_message")]
    assert said == ["And then stop."], "the steer was reported when it was sent, not again"
    assert steered_id(first, late)
