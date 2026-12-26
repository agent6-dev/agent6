# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Prompts: new, prompt, cancel.

A prompt runs on a worker, so the read loop is free to receive the cancel
that ACP requires to work DURING a prompt.
"""

from __future__ import annotations

import base64
import dataclasses
import io
import json
import os
import pathlib
import signal
import threading
import time
from typing import Any

import pytest

from agent6 import kinds, paths
from agent6.app import stop
from agent6.app.session import mcp_roster
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.sandbox import jail, jail_launcher, jail_sweep
from agent6.sessions import event_log, ipc, ipc_steer, process
from agent6.ui.acp import prompt, rpc, runner
from agent6.ui.acp import server as acp_server
from agent6.ui.acp import session as acp_session
from tests.acp import test_runner
from tests.unit import test_operator_images


def _ends(_session: acp_session.Session, _text: str) -> str:
    return "end_turn"


def _sessions(run: Any) -> acp_session.Sessions:
    return acp_session.Sessions(run=run, state_dir_for=lambda cwd: cwd / ".state")


def _drive(payload: bytes, sessions: acp_session.Sessions) -> list[dict[str, Any]]:
    out = io.BytesIO()
    acp_server.ACPServer(stdin=io.BytesIO(payload), stdout=out, sessions=sessions).serve()
    return [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]


def _msg(req_id: int, method: str, **params: Any) -> bytes:
    return json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}).encode()


def test_a_new_session_needs_an_absolute_cwd() -> None:
    """A relative cwd is refused; the spec makes every path absolute."""
    sessions = _sessions(_ends)
    (reply,) = _drive(_msg(1, "session/new", cwd="relative/path") + b"\n", sessions)
    assert "absolute" in reply["error"]["message"]


def test_editor_mcp_servers_belong_to_one_conversation(tmp_path: pathlib.Path) -> None:
    session = acp_session.Session(acp_id="first", cwd=tmp_path)
    assert session.mcp_servers == ()
    server = kinds.AcpMcpServer(name="notes", transport="stdio", command="/bin/notes")
    session.mcp_servers = (server,)
    assert acp_session.Session(acp_id="second", cwd=tmp_path).mcp_servers == ()
    with pytest.raises(dataclasses.FrozenInstanceError):
        session.mcp_servers[0].command = "/bin/other"  # pyrefly: ignore[read-only]


def test_editor_mcp_credentials_stay_out_of_repr() -> None:
    local = kinds.AcpMcpServer(
        name="local",
        transport="stdio",
        command="/private-command",
        args=("private-argument",),
        env=(("TOKEN", "private-env"),),
    )
    remote = kinds.AcpMcpServer(
        name="remote",
        transport="http",
        url="https://example.invalid/private-path",
        headers=(("Authorization", "private-header"),),
    )
    session = acp_session.Session(
        acp_id="one", cwd=pathlib.Path("/repo"), mcp_servers=(local, remote)
    )
    assert "private-" not in repr((local, remote, session))


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize(
    ("enabled", "stdio", "http", "offered"),
    [
        (False, True, True, {}),
        (True, False, False, {}),
        (True, False, True, {"http": {}}),
        (True, True, False, {"stdio": {}}),
        (True, True, True, {"http": {}, "stdio": {}}),
    ],
)
def test_mcp_declaration_gates_each_editor_transport(
    tmp_path: pathlib.Path,
    version: int,
    enabled: bool,
    stdio: bool,
    http: bool,
    offered: dict[str, object],
) -> None:
    """The launch reply and session admission agree, including for a mixed list."""
    cwd = test_runner._repo(tmp_path / "repo")
    with paths.repo_config_path(cwd).open("a") as config:
        config.write(
            f"[mcp]\nenabled = {enabled}\nacp_stdio_servers = {stdio}\n"
            f"acp_http_servers = {http}\n".lower()
        )
    servers: list[dict[str, Any]] = [
        {"name": "local", "type": "stdio", "command": "/bin/true", "args": [], "env": []},
        {"name": "remote", "type": "http", "url": "https://example.invalid", "headers": []},
    ]
    sessions = _sessions(_ends)
    output = io.BytesIO()
    connection = acp_server.ACPServer(
        stdin=io.BytesIO(), stdout=output, sessions=sessions, _launch_dir=cwd
    )
    connection._handle(_msg(1, "initialize", protocolVersion=version))
    hello = json.loads(output.getvalue())["result"]
    if version == 1:
        caps = hello["agentCapabilities"]
        if "http" in offered:
            assert caps["mcpCapabilities"] == {"http": True}
        else:
            assert "mcpCapabilities" not in caps
    else:
        session = hello["capabilities"]["session"]
        if offered:
            assert session["mcp"] == offered
        else:
            assert "mcp" not in session
    for index, entries in enumerate(([servers[0]], [servers[1]], servers), 2):
        before = len(output.getvalue())
        connection._handle(_msg(index, "session/new", cwd=str(cwd), mcpServers=entries))
        reply = json.loads(output.getvalue()[before:].splitlines()[0])
        expected = [entry["type"] in offered for entry in entries]
        if version == 2 and not all(expected):
            assert reply["error"]["code"] == -32602
            assert f"mcpServers[{expected.index(False)}].type" in reply["error"]["message"]
        else:
            stored = sessions.get(reply["result"]).mcp_servers
            assert [isinstance(s, kinds.AcpMcpServer) for s in stored] == expected


@pytest.mark.parametrize(("version", "transport"), [(2, "stdio"), (1, "http"), (2, "http")])
def test_negotiates_mcp_with_the_launch_layers(
    tmp_path: pathlib.Path, version: int, transport: str
) -> None:
    """A session cannot gain a transport that initialize never offered."""
    launch = test_runner._repo(tmp_path / "launch")
    cwd = test_runner._repo(tmp_path / "repo")
    with paths.repo_config_path(cwd).open("a") as config:
        config.write("[mcp]\nenabled = true\nacp_stdio_servers = true\n")
    overlay = tmp_path / "layer.toml"
    overlay.write_text("[mcp]\nacp_stdio_servers = true\nacp_http_servers = true\n")
    sessions = _sessions(_ends)
    sessions.config_paths = (overlay,)
    request = _msg(
        2,
        "session/new",
        cwd=str(cwd),
        mcpServers=[
            {"name": "local", "type": "stdio", "command": "/bin/true"}
            if transport == "stdio"
            else {"name": "remote", "type": "http", "url": "https://example.invalid", "headers": []}
        ],
    )

    def connect() -> acp_server.ACPServer:
        return acp_server.ACPServer(
            stdin=io.BytesIO(), stdout=io.BytesIO(), sessions=sessions, _launch_dir=launch
        )

    def send(server: acp_server.ACPServer, msg: bytes) -> list[dict[str, Any]]:
        assert isinstance(server.stdout, io.BytesIO)
        sent = len(server.stdout.getvalue())
        server._handle(msg)
        return [json.loads(line) for line in server.stdout.getvalue()[sent:].splitlines()]

    def refused(server: acp_server.ACPServer) -> None:
        reply, *after = send(server, request)
        if version == 2:
            assert reply["error"]["code"] == -32602 and not after
        else:
            assert "mcpServers[0]" in after[0]["params"]["update"]["content"]["text"]

    hello = _msg(1, "initialize", protocolVersion=version)
    off = connect()
    response = send(off, hello)[0]["result"]
    if version == 2:
        assert "mcp" not in response["capabilities"]["session"]
    else:
        assert "mcpCapabilities" not in response["agentCapabilities"]
    with paths.repo_config_path(launch).open("a") as config:
        config.write("[mcp]\nenabled = true\n")
    refused(off)
    silent = connect()
    notification = json.loads(hello)
    del notification["id"]
    silent._handle(json.dumps(notification).encode())
    refused(silent)
    on = connect()
    send(on, hello)
    overlay.write_text(f"[mcp]\nacp_{transport}_servers = false\n")
    refused(on)
    overlay.write_text(f"[mcp]\nacp_{transport}_servers = true\n")
    paths.repo_config_path(launch).write_text(test_runner._KEYLESS)
    assert "result" in send(on, request)[0]


def test_v2_local_name_refusals_do_not_block_a_valid_server(tmp_path: pathlib.Path) -> None:
    cwd = test_runner._repo(tmp_path / "repo")
    with paths.repo_config_path(cwd).open("a") as config:
        config.write(
            "[mcp]\nenabled = true\nacp_stdio_servers = true\n"
            '[mcp.servers.reserved]\ncommand = ["other"]\nenabled = false\n'
        )
    sessions = _sessions(_ends)
    local = {"type": "stdio", "command": "/bin/true"}
    servers = [local | {"name": name} for name in ("bad__name", "reserved", "ok")]
    result = sessions.new({"cwd": str(cwd), "mcpServers": servers}, version=2, declared=("stdio",))
    first, second, third = sessions.get(result).mcp_servers
    assert isinstance(first, mcp_roster.Skipped) and isinstance(second, mcp_roster.Skipped)
    assert third == kinds.AcpMcpServer(name="ok", transport="stdio", command="/bin/true")


def test_v1_warns_only_when_opening_with_editor_mcp_servers(tmp_path: pathlib.Path) -> None:
    """Ignoring the editor's servers must not skip sign-in or warn on a refused start."""
    cwd = test_runner._repo(tmp_path / "repo", configured=False)
    sessions = acp_session.Sessions(run=_ends, state_dir_for=paths.state_dir)
    start = _msg(1, "session/new", cwd=str(cwd), mcpServers=[{"name": "x", "command": "srv"}])
    (refused,) = _drive(start, sessions)
    assert refused["error"]["code"] == -32000
    assert not sessions._by_id
    config = paths.repo_config_path(cwd)
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(test_runner._KEYLESS)
    reply, notice, _commands = _drive(start, sessions)
    assert notice["params"]["sessionId"] == reply["result"]["sessionId"]
    assert "MCP servers" in notice["params"]["update"]["content"]["text"]
    assert "mcpServers[0]" in notice["params"]["update"]["content"]["text"]
    assert isinstance(sessions.get(reply["result"]).mcp_servers[0], mcp_roster.Skipped)
    without_servers: tuple[dict[str, Any], ...] = ({}, {"mcpServers": []})
    for params in without_servers:
        reply, commands = _drive(_msg(2, "session/new", cwd=str(cwd), **params), sessions)
        assert "sessionId" in reply["result"]
        assert commands["params"]["update"]["sessionUpdate"] == "available_commands_update"


def test_v1_keeps_only_usable_editor_commands(tmp_path: pathlib.Path) -> None:
    """A later duplicate, even on another transport, cannot leave its first entry live."""
    cwd = test_runner._repo(tmp_path / "repo")
    with paths.repo_config_path(cwd).open("a") as config:
        config.write(
            "[mcp]\nenabled = true\nacp_stdio_servers = true\nacp_http_servers = true\n"
            '[mcp.servers.reserved]\ncommand = ["other"]\nenabled = false\n'
        )
    sessions = _sessions(_ends)
    local: dict[str, Any] = {"name": "ok", "command": "/bin/true", "args": [], "env": []}
    servers: list[dict[str, Any]] = [
        local | {"name": "twice"},
        local | {"name": "relative", "command": "srv"},
        local | {"name": "twice"},
        local | {"name": "reserved"},
        local | {"name": "bad__name"},
        local | {"name": "remote"},
        {"type": "http", "name": "remote", "url": "https://private.invalid", "headers": []},
        {"type": "sse", "name": "events", "url": "https://private.invalid", "headers": []},
        {"name": "short", "command": "relative"},
        {"type": "http", "name": "unused", "url": "https://private.invalid"},
        local,
    ]
    start = _msg(1, "session/new", cwd=str(cwd), mcpServers=servers)
    reply, notice, _commands = _drive(start, sessions)
    entries = sessions.get(reply["result"]).mcp_servers
    assert len(entries) == len(servers)
    assert all(isinstance(entry, mcp_roster.Skipped) for entry in entries[:-1])
    assert entries[-1] == kinds.AcpMcpServer(name="ok", transport="stdio", command="/bin/true")
    assert "private" not in str(notice)
    text = notice["params"]["update"]["content"]["text"]
    for index in range(len(entries) - 1):
        assert f"mcpServers[{index}]" in text
    assert f"mcpServers[{len(entries) - 1}]" not in text


@pytest.mark.parametrize("servers", [[], [{"name": "x", "command": "srv"}]])
def test_a_new_session_refuses_unsupported_additional_directories(
    tmp_path: pathlib.Path, servers: list[dict[str, str]]
) -> None:
    """An additional workspace root the sandbox cannot reach is refused, not silently ignored."""
    import subprocess

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    extra = tmp_path.parent / "other-root"
    sessions = _sessions(_ends)
    (reply,) = _drive(
        _msg(
            1,
            "session/new",
            cwd=str(tmp_path),
            mcpServers=servers,
            additionalDirectories=[str(extra)],
        )
        + b"\n",
        sessions,
    )
    assert reply["error"]["code"] == -32602
    assert "additionalDirectories" in reply["error"]["message"]


def test_a_new_session_names_non_list_optional_fields(tmp_path: pathlib.Path) -> None:
    import subprocess

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    sessions = _sessions(_ends)
    for field in ("mcpServers", "additionalDirectories"):
        (reply,) = _drive(
            _msg(1, "session/new", cwd=str(tmp_path), **{field: "not-a-list"}) + b"\n",
            sessions,
        )
        assert field in reply["error"]["message"]
        assert "list" in reply["error"]["message"]


def test_editor_servers_use_the_run_policy_and_skip_containers(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Editor fields cannot opt out of the jail or run on the host for a container run."""
    cwd = test_runner._repo(tmp_path / "repo")
    with paths.repo_config_path(cwd).open("a") as config:
        config.write("[mcp]\nenabled = true\nacp_stdio_servers = true\n")
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO())
    bridge = runner.RunBridge(server)
    sessions = bridge.sessions()
    entry: dict[str, Any] = {
        "name": "local",
        "command": "/bin/true",
        "args": [],
        "env": [],
        "sandbox": {"unconfined": True},
        "approve": "allow",
    }
    opened = sessions.new({"cwd": str(cwd), "mcpServers": [entry]})
    surface = bridge._frontend(sessions.get(opened), runner.Announced())
    attempts: list[kinds.JailPolicy] = []

    def refuse(policy: kinds.JailPolicy, **_kwargs: object) -> None:
        attempts.append(policy)
        raise jail_launcher.JailUnavailableError("test refusal")

    monkeypatch.setattr(jail, "spawn_in_jail", refuse)
    for isolation in ("full", "container"):
        cfg = config_model.Config.model_validate(
            {
                "mcp": {"enabled": True, "acp_stdio_servers": True},
                "sandbox": {"isolation": isolation},
            }
        )
        logs = tmp_path / isolation
        manager = session_setup.start_mcp_manager_if_enabled(
            cfg,
            cwd,
            "full" if isolation == "full" else "none",
            editor_servers=surface.mcp_servers,
            events=event_log.EventSink(logs),
        )
        if manager is not None:
            manager.close()
        assert len(attempts) == 1
        assert attempts[0].argv == ("/bin/true",) and attempts[0].cwd == cwd
        assert attempts[0].isolation == "full" and attempts[0].network == "none"
        event = json.loads(logs.read_text())
        assert event["type"] == "mcp.server_unavailable"
        if isolation == "container":
            assert "container" in event["error"] and event["server"] == "mcpServers[0]"


def test_a_resource_link_rides_as_its_uri() -> None:
    """A `resource_link` block is a prompt, its uri riding verbatim as text.

    The workspace boundary still decides what the path reaches.
    """
    blocks = [
        {"type": "text", "text": "fix this"},
        {"type": "resource_link", "uri": "file:///w/x.py", "name": "x.py"},
    ]
    assert prompt.words({"prompt": blocks}) == "fix this\n\nAttached: file:///w/x.py"
    only_link = [{"type": "resource_link", "uri": "file:///w/x.py"}]
    assert prompt.words({"prompt": only_link}) == "Attached: file:///w/x.py"


def test_a_malformed_prompt_block_names_its_bad_field() -> None:
    malformed = (
        (["not-an-object"], "content block 1"),
        ([{"type": "text", "text": 42}], "text"),
        ([{"type": "resource_link", "uri": 42}], "uri"),
    )
    for blocks, cause in malformed:
        with pytest.raises(Exception, match=cause):
            prompt.words({"prompt": blocks})


def test_a_prompt_runs_and_answers_with_its_stop_reason() -> None:
    ran: list[str] = []

    def _run(_session: acp_session.Session, text: str) -> str:
        ran.append(text)
        return "end_turn"

    sessions = _sessions(_run)
    session = acp_session.Session(acp_id="s1", cwd=pathlib.Path("/repo"))
    sessions._by_id["s1"] = session
    payload = _msg(2, "session/prompt", sessionId="s1", prompt=[{"type": "text", "text": "fix it"}])
    # The reply is written by the execution's thread, so reading before its join raced it.
    out = io.BytesIO()
    acp_server.ACPServer(stdin=io.BytesIO(payload + b"\n"), stdout=out, sessions=sessions).serve()
    if session.thread is not None:
        session.thread.join(timeout=5)
    replies = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    assert ran == ["fix it"]
    assert [r["result"]["stopReason"] for r in replies if r.get("id") == 2] == ["end_turn"]


def test_the_read_loop_stays_free_while_an_execution_runs() -> None:
    """THE property.

    Answering a prompt inline would block reading for the whole run, so the cancel an editor sends
    would arrive only after the thing it meant to stop had already finished.
    """
    started = threading.Event()
    release = threading.Event()
    cancelled_during: list[bool] = []

    def _run(session: acp_session.Session, _text: str) -> str:
        started.set()
        release.wait(timeout=5)
        cancelled_during.append(session.cancelled)
        return "end_turn"

    sessions = _sessions(_run)
    session = acp_session.Session(acp_id="s1", cwd=pathlib.Path("/repo"))
    sessions._by_id["s1"] = session

    out = io.BytesIO()
    reader, writer = _pipe()
    server = acp_server.ACPServer(stdin=reader, stdout=out, sessions=sessions)
    loop = threading.Thread(target=server.serve, daemon=True)
    loop.start()
    try:
        writer.write(
            _msg(2, "session/prompt", sessionId="s1", prompt=[{"type": "text", "text": "go"}])
            + b"\n"
        )
        writer.flush()
        assert started.wait(timeout=5), "the execution never started"
        # The execution is still running. If the loop were blocked, this never lands.
        writer.write(_msg(3, "session/cancel", sessionId="s1") + b"\n")
        writer.flush()
        for _ in range(100):
            if session.cancelled:
                break
            time.sleep(0.02)
        assert session.cancelled, "the cancel could not reach a running execution"
    finally:
        release.set()
        writer.close()
        loop.join(timeout=5)
    assert cancelled_during == [True]


def test_an_execution_cancelled_while_it_runs_reports_itself_as_cancelled() -> None:
    """The operator's own act, not a failure."""
    started = threading.Event()
    release = threading.Event()

    def _slow(_session: acp_session.Session, _text: str) -> str:
        started.set()
        release.wait(timeout=5)
        return "end_turn"

    sessions = _sessions(_slow)
    session = acp_session.Session(acp_id="s1", cwd=pathlib.Path("/repo"))
    seen: list[acp_session.TurnEnd] = []
    sessions.start_execution(session, "go", turn=prompt.Turn(seen.append))
    assert started.wait(timeout=5)
    sessions.cancel(session)
    release.set()
    if session.thread is not None:
        session.thread.join(timeout=5)
    assert seen == ["cancelled"]


def test_request_cancel_targets_one_unanswered_prompt_and_has_no_reply() -> None:
    release = threading.Event()

    def slow(_session: acp_session.Session, _text: str) -> str:
        release.wait(timeout=5)
        return "end_turn"

    sessions = _sessions(slow)
    current = acp_session.Session(acp_id="s", cwd=pathlib.Path("/repo"))
    sessions._by_id["s"] = current
    out = io.BytesIO()
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=out, sessions=sessions)

    def cancel(target: object) -> None:
        frame = {"jsonrpc": "2.0", "method": "$/cancel_request", "params": {"requestId": target}}
        server._handle(json.dumps(frame).encode())

    def send(req: int) -> None:
        server._handle(
            _msg(req, "session/prompt", sessionId="s", prompt=[{"type": "text", "text": "go"}])
        )

    send(1)
    try:
        for other in (True, 1.0, "1", 2, {"id": 1}, None):
            cancel(other)
            assert not current.cancelled
        cancel(1)
        assert current.cancelled
    finally:
        release.set()
        assert current.thread is not None
        current.thread.join(timeout=5)
    release.clear()
    send(2)
    try:
        cancel(1)
        assert not current.cancelled
    finally:
        release.set()
        current.thread.join(timeout=5)
    frames = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [(f["id"], f["result"]) for f in frames] == [
        (1, {"stopReason": "cancelled"}),
        (2, {"stopReason": "end_turn"}),
    ]


def test_a_stale_cancel_does_not_kill_the_next_execution() -> None:
    """The flag belongs to the execution it cancelled.

    Carrying it forward would make the following prompt end before it began.
    """
    sessions = _sessions(_ends)
    session = acp_session.Session(acp_id="s1", cwd=pathlib.Path("/repo"), cancelled=True)
    seen: list[acp_session.TurnEnd] = []
    sessions.start_execution(session, "go", turn=prompt.Turn(seen.append))
    if session.thread is not None:
        session.thread.join(timeout=5)
    assert seen == ["end_turn"]


def test_a_cancel_while_the_run_starts_reaches_its_first_boundary(tmp_path: pathlib.Path) -> None:
    """A cancel before the worker is recorded names the prompt."""
    sessions = _sessions(_ends)
    session = acp_session.Session(
        acp_id="s1", cwd=tmp_path, session_id="run-1", execution_live=True, execution_id="turn"
    )

    session_dir = session.layout(tmp_path / ".state").session_dir
    session_dir.mkdir(parents=True)
    sessions.cancel(session)
    assert bool((request := ipc.read_stop_request(session_dir)) and request.now)
    assert not ipc_steer.steer_answer_written(session_dir)
    assert not ipc_steer.steer_interrupt_pending(session_dir)


def test_a_cancel_aborts_the_model_call_without_waiting_or_signalling(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A live ACP cancel writes the stop without waiting for or signalling its server."""
    sessions = _sessions(_ends)
    session = acp_session.Session(
        acp_id="s1", cwd=tmp_path, session_id="run-1", execution_live=True, execution_id="turn"
    )
    session_dir = session.layout(tmp_path / ".state").session_dir
    session_dir.mkdir(parents=True)
    (session_dir / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "session_id": "run-1", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )
    process.write_worker_pid(session_dir, os.getpid(), "turn")

    def _wait(*_a: object, **_kw: object) -> bool:
        pytest.fail("an ACP cancel must not wait for the worker")

    def _signal(_pid: int, _sig: signal.Signals) -> None:
        pytest.fail("an ACP cancel must not signal a process")

    monkeypatch.setattr(stop, "_ended_within", _wait)
    monkeypatch.setattr(jail_sweep, "signal_group", _signal)

    sessions.cancel(session)

    assert session.cancelled
    assert bool((request := ipc.read_stop_request(session_dir)) and request.now)
    assert not ipc_steer.steer_answer_written(session_dir)
    assert not ipc_steer.steer_interrupt_pending(session_dir)


def test_a_cancel_while_idle_does_not_poison_the_next_execution(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An idle cancel leaves no stop marker for the next resume to inherit."""
    stopped: list[pathlib.Path] = []

    def _stop(
        path: pathlib.Path, *, after_turn: bool = False, request_only: bool = False
    ) -> stop.StopOutcome:
        stopped.append(path)
        return stop.StopOutcome(path.name, True, "requested", "")

    monkeypatch.setattr("agent6.app.stop.stop_session", _stop)
    sessions = _sessions(_ends)
    session = acp_session.Session(acp_id="s1", cwd=tmp_path, session_id="run-1")

    sessions.cancel(session)

    assert stopped == []
    assert session.cancelled is False


def test_a_run_that_dies_still_ends_the_execution() -> None:
    """An editor waiting forever on a prompt is worse than an error."""

    def _boom(_session: acp_session.Session, _text: str) -> str:
        raise RuntimeError("the provider fell over")

    sessions = _sessions(_boom)
    session = acp_session.Session(acp_id="s1", cwd=pathlib.Path("/repo"))
    seen: list[acp_session.TurnEnd] = []
    sessions.start_execution(session, "go", turn=prompt.Turn(seen.append))
    if session.thread is not None:
        session.thread.join(timeout=5)
    (end,) = seen
    assert isinstance(end, rpc.RpcError)
    assert (end.code, end.message) == (rpc.INTERNAL_ERROR, "RuntimeError: the provider fell over")


def test_a_second_prompt_on_a_busy_session_is_refused() -> None:
    """Two runs in one workspace is what the repo lock exists to prevent."""
    release = threading.Event()

    def _slow(_session: acp_session.Session, _text: str) -> str:
        release.wait(timeout=5)
        return "end_turn"

    sessions = _sessions(_slow)
    session = acp_session.Session(acp_id="s1", cwd=pathlib.Path("/repo"))
    try:
        sessions.start_execution(session, "one", turn=prompt.Turn(lambda _r: None))
        with pytest.raises(Exception, match="already has a prompt"):
            sessions.start_execution(session, "two", turn=prompt.Turn(lambda _r: None))
    finally:
        release.set()
        if session.thread is not None:
            session.thread.join(timeout=5)


@pytest.mark.parametrize(
    ("blocks", "expected"),
    [
        ([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}], "a\n\nb"),
        ([{"type": "image", "data": "x"}, {"type": "text", "text": "a"}], "a"),
    ],
)
def test_only_text_blocks_become_the_task(blocks: list[Any], expected: str) -> None:
    """A placeholder for an image is something the model would try to read."""
    assert prompt.words({"prompt": blocks}) == expected


@pytest.mark.parametrize("blocks", [[], [{"type": "image", "data": "x"}], "not a list"])
def test_a_prompt_with_no_text_is_refused(blocks: Any) -> None:
    with pytest.raises(Exception, match="prompt"):
        prompt.words({"prompt": blocks})


def _pipe() -> tuple[Any, Any]:
    import os

    read_fd, write_fd = os.pipe()
    return os.fdopen(read_fd, "rb", buffering=0), os.fdopen(write_fd, "wb", buffering=0)


def test_the_next_prompt_is_not_refused_by_the_reply_it_just_read() -> None:
    """A prompt written the instant the editor reads the previous answer is accepted.

    `thread.is_alive()` is still true while `finish` runs, and `finish` is the reply.
    """
    sessions = _sessions(_ends)
    session = acp_session.Session(acp_id="s1", cwd=pathlib.Path("/repo"))
    seen: list[bool] = []

    def _finish(_end: acp_session.TurnEnd) -> None:
        seen.append(session.is_running())

    sessions.start_execution(session, "one", turn=prompt.Turn(_finish))
    if session.thread is not None:
        session.thread.join(timeout=5)
    assert seen == [False], "the execution was still 'in flight' as it answered"


class _Held:
    """A session whose executions each wait for the test to let them go.

    Attributes:
        given: What each execution started from: its text, its message id, its images, and
            whether it was cancelled, needs a resume point or takes a steer yet.
        ended: The end each message id was answered with, in order.
        read: Queue entries the live execution reads before it ends, by message id.
    """

    def __init__(self, cwd: pathlib.Path) -> None:
        self.sessions = _sessions(self._run)
        self.session = acp_session.Session(acp_id="s1", cwd=cwd)
        self.given: list[tuple[object, ...]] = []
        self.ended: list[tuple[str, acp_session.TurnEnd]] = []
        self.read: list[str] = []
        self._started, self._go = threading.Semaphore(0), threading.Semaphore(0)

    def _run(self, session: acp_session.Session, text: str) -> str:
        assert session.turn is not None
        flags = (session.cancelled, session.require_resume, session.steerable)
        self.given.append((text, session.turn.message_id, session.images, *flags))
        session.session_id, session.steerable = "run-1", True
        self._started.release()
        assert self._go.acquire(timeout=5)
        for message_id in self.read:
            assert ipc_steer.withdraw_steer(self.directory, message_id)
        return "end_turn"

    @property
    def directory(self) -> pathlib.Path:
        return self.session.layout(self.session.cwd / ".state").session_dir

    def turn(self, message_id: str) -> prompt.Turn:
        return prompt.Turn(
            lambda end: self.ended.append((message_id, end)),
            inserted=lambda: self.session.messages.add(message_id),
            message_id=message_id,
        )

    def start(self, text: str, message_id: str, **kw: Any) -> None:
        self.sessions.start_execution(self.session, text, turn=self.turn(message_id), **kw)
        assert self._started.acquire(timeout=5)

    def steer(self, text: str, message_id: str, **kw: Any) -> bool:
        return self.sessions.steer(self.session, text, turn=self.turn(message_id), **kw)

    def queued(self) -> list[str]:
        return [entry.text for entry in ipc_steer.queued_steers(self.directory)]

    def finish(self, executions: int = 1) -> None:
        """Let that many executions go, and wait for the worker's end."""
        self._go.release(executions)
        assert self.session.thread is not None
        self.session.thread.join(timeout=5)
        assert not self.session.is_running()


def test_a_prompt_that_goes_on_takes_nothing_from_the_one_before_it(tmp_path: pathlib.Path) -> None:
    """It ran under the ended prompt's id and images, or needed the resume point Fix needs."""
    first, second = (
        ("image/png", base64.b64encode(test_operator_images.png(shade)).decode("ascii"))
        for shade in (1, 2)
    )
    held = _Held(tmp_path)
    held.start("fix it", "id-1", require_resume=True, images=(first,))
    held.sessions.cancel(held.session, drop_waiting=True)
    assert held.steer("then this", "id-2", images=(second,))
    held.finish(2)
    assert held.given == [
        ("fix it", "id-1", (first,), False, True, False),
        ("then this", "id-2", (second,), False, False, False),
    ]
    assert held.ended == [("id-1", "cancelled"), ("id-2", "end_turn")]
    assert not held.steer("later", "id-3"), "no execution is live to take it"


def test_a_prompt_between_two_executions_is_told_to_come_again(tmp_path: pathlib.Path) -> None:
    """The next run is not chosen yet, so its queue has no place."""
    held = _Held(tmp_path)
    checked, go = threading.Event(), threading.Event()

    def _check(_session: acp_session.Session, text: str) -> None:
        if text == "then this":
            checked.set()
            assert go.wait(timeout=5)

    held.sessions.check = _check
    held.start("the long one", "id-1")
    held.sessions.cancel(held.session, drop_waiting=True)
    assert held.steer("then this", "id-2")
    held._go.release()
    assert checked.wait(timeout=5)
    with pytest.raises(rpc.RpcError, match="still starting; send the prompt again"):
        held.steer("too early", "id-3")
    go.set()
    held.finish()
    assert [given[0] for given in held.given] == ["the long one", "then this"]
    assert not held.queued()


def test_a_cancel_before_a_run_is_chosen_leaves_the_other_sessions_alone(
    tmp_path: pathlib.Path,
) -> None:
    """Without a run id the folder is the one that holds every session, one named `steers` too."""
    held = _Held(tmp_path)
    record = held.session.layout(tmp_path / ".state").session_dir / "steers" / "launch.steer"
    record.parent.mkdir(parents=True)
    record.write_text("{}")
    checked, go = threading.Event(), threading.Event()

    def _refuse(_session: acp_session.Session, _text: str) -> None:
        checked.set()
        assert go.wait(timeout=5)
        raise rpc.RpcError(rpc.INVALID_PARAMS, "no execution takes it")

    held.sessions.check = _refuse
    held.sessions.start_execution(held.session, "the first one", turn=held.turn("id-1"))
    assert checked.wait(timeout=5)
    held.sessions.cancel(held.session, drop_waiting=True)
    go.set()
    held.finish()
    assert held.ended == [("id-1", "cancelled")] and record.exists()


def test_a_prompt_that_its_run_has_read_does_not_go_on(tmp_path: pathlib.Path) -> None:
    """A later prompt, withdrawn by its request, would run a delivered one a second time."""
    held = _Held(tmp_path)
    held.start("the long one", "id-1")
    assert held.steer("also this", "id-2")
    held.read.append("id-2")
    held.finish()
    held.read.clear()
    held.start("the next one", "id-3")
    held.sessions.cancel(held.session)
    held.finish()
    assert [given[0] for given in held.given] == ["the long one", "the next one"]


def test_a_message_that_a_cancel_ended_can_be_sent_again(tmp_path: pathlib.Path) -> None:
    """A retry has the id of the prompt it repeats, which a later end took off the queue."""
    held = _Held(tmp_path)
    held.start("the long one", "id-1")
    held.sessions.cancel(held.session, drop_waiting=True)
    held.finish()
    held.start("the next one", "id-2")
    assert held.steer("then this", "id-3") and held.steer("the long one", "id-1")
    held.sessions.cancel(held.session)
    held._go.release()
    assert held._started.acquire(timeout=5)
    assert held.given[-1][0] == "then this" and held.queued() == ["the long one"]
    held.finish()


def test_a_v1_cancel_leaves_the_steer_of_another_surface_alone(tmp_path: pathlib.Path) -> None:
    """No v1 prompt waits in a queue, so the end of its run has nothing to settle there."""
    held = _Held(tmp_path)
    held.start("the long one", "id-1")
    held.directory.mkdir(parents=True)
    assert ipc_steer.submit_steer(held.directory, "from the web")
    held.sessions.cancel(held.session)
    held.finish()
    assert ipc_steer.take_steer_answer(held.directory) == "from the web"


def test_eof_lets_a_live_execution_reach_a_boundary() -> None:
    """Closing the editor is the ordinary way EOF arrives.

    A daemon worker torn down mid-git holds the repo and worker locks and the session-dir pid.
    """
    started = threading.Event()
    finished = threading.Event()

    def _slow(_session: acp_session.Session, _text: str) -> str:
        started.set()
        time.sleep(0.2)
        finished.set()
        return "end_turn"

    sessions = _sessions(_slow)
    session = acp_session.Session(acp_id="s1", cwd=pathlib.Path("/repo"))
    sessions._by_id["s1"] = session

    out = io.BytesIO()
    reader, writer = _pipe()
    server = acp_server.ACPServer(stdin=reader, stdout=out, sessions=sessions)
    loop = threading.Thread(target=server.serve, daemon=True)
    loop.start()
    writer.write(
        _msg(2, "session/prompt", sessionId="s1", prompt=[{"type": "text", "text": "go"}]) + b"\n"
    )
    writer.flush()
    assert started.wait(timeout=5)
    writer.close()  # the editor goes away mid-execution
    loop.join(timeout=10)
    assert finished.is_set(), "the execution was cut off instead of reaching a boundary"


def test_a_prompt_sent_as_a_notification_is_refused() -> None:
    """A prompt's reply carries its stopReason under the request's id, never a null id."""
    sessions = _sessions(_ends)
    sessions._by_id["s1"] = acp_session.Session(acp_id="s1", cwd=pathlib.Path("/repo"))
    payload = json.dumps(
        {
            "jsonrpc": "2.0",
            "method": "session/prompt",
            "params": {"sessionId": "s1", "prompt": [{"type": "text", "text": "go"}]},
        }
    ).encode()
    assert _drive(payload + b"\n", sessions) == []


def test_a_cancel_for_an_unknown_session_says_so() -> None:
    """A cancel is a notification: an error reply is dropped with zero bytes written."""
    sessions = _sessions(_ends)
    replies = _drive(_msg(0, "session/cancel", sessionId="typo") + b"\n", sessions)
    assert replies, "the editor was told nothing at all"
    assert "cancel" in replies[0]["params"]["update"]["content"]["text"]


def test_eof_grace_is_one_deadline_across_sessions() -> None:
    """One shared deadline caps the whole shutdown.

    Joining each live thread with the full timeout made N sessions wait N times the bound.
    """
    sessions = _sessions(_ends)
    release = threading.Event()

    def _hold(_session: acp_session.Session, _text: str) -> str:
        release.wait(timeout=10)
        return "end_turn"

    held = acp_session.Sessions(run=_hold, state_dir_for=lambda cwd: cwd / ".state")
    for i in range(3):
        s = acp_session.Session(acp_id=f"s{i}", cwd=pathlib.Path("/repo"))
        held._by_id[s.acp_id] = s
        held.start_execution(s, "go", turn=prompt.Turn(lambda _r: None))
    start = time.monotonic()
    try:
        held.wait_for_executions(timeout_s=0.5)
        elapsed = time.monotonic() - start
        assert elapsed < 1.2, f"three sessions waited {elapsed:.2f}s; the bound is 0.5s total"
    finally:
        release.set()
        for s in held._by_id.values():
            if s.thread is not None:
                s.thread.join(timeout=5)
    del sessions
