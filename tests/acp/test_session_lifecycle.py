# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""ACP `session/list`, `session/resume` and `session/close`: an editor reopens its threads."""

from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import subprocess
import threading
import time
from typing import Any

import pytest

from agent6 import directive, errors, kinds, paths
from agent6.app import preflight
from agent6.models import registry
from agent6.sessions import ipc_approvals, objects, process
from agent6.ui.acp import model as acp_model
from agent6.ui.acp import rpc, runner
from agent6.ui.acp import server as acp_server
from agent6.ui.acp import session as acp_session
from agent6.ui.acp import updates as acp_updates
from agent6.ui.cli import entry
from agent6.vcs.git import ref_read
from tests import review_helpers
from tests.acp import test_plan, test_runner
from tests.unit import test_clone_worktree as clones
from tests.unit import test_commits_only_in_worktree as uncopied


@pytest.fixture(autouse=True)
def _state_home(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


def _sessions(run: Any) -> acp_session.Sessions:
    return acp_session.Sessions(run=run, state_dir_for=paths.state_dir)


def _drive(payload: bytes, sessions: acp_session.Sessions) -> list[dict[str, Any]]:
    out = io.BytesIO()
    acp_server.ACPServer(stdin=io.BytesIO(payload), stdout=out, sessions=sessions).serve()
    return [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]


def _msg(req_id: int, method: str, **params: Any) -> bytes:
    return json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}).encode()


def _record(
    cwd: pathlib.Path,
    session_id: str,
    task: str,
    *,
    bucket: str = "runs",
    mtime: float,
    checkpoint: bool = True,
    extra: dict[str, Any] | None = None,
) -> pathlib.Path:
    """Record one ended session the way a run leaves it: a manifest, a journal, a snapshot."""
    d = paths.state_dir(cwd) / "sessions" / bucket / session_id
    d.mkdir(parents=True)
    mode = bucket[:-1]
    manifest: dict[str, Any] = {
        "version": 0,
        "session_id": session_id,
        "mode": mode,
        "user_task": task,
        **(extra or {}),
    }
    (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    rows = [
        {"type": "session.start", "mode": mode, "user_task": task},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    (d / "logs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    if checkpoint:
        (d / "loop_state.json").write_text("{}", encoding="utf-8")
    for path in (d, d / "logs.jsonl"):
        os.utime(path, (mtime, mtime))
    return d


def _repo(tmp_path: pathlib.Path) -> pathlib.Path:
    return test_runner._repo(tmp_path / "repo")


def test_the_handshake_advertises_the_session_lifecycle() -> None:
    (reply,) = _drive(
        _msg(1, "initialize", protocolVersion=1, clientCapabilities={}) + b"\n", _sessions(None)
    )
    capabilities = reply["result"]["agentCapabilities"]
    assert capabilities["sessionCapabilities"] == {
        "list": {},
        "resume": {},
        "close": {},
        "options": {},
        "title": {},
    }
    assert capabilities["loadSession"] is True


@pytest.mark.parametrize("version", [1, 2])
def test_set_title_renames_a_listed_run_without_opening_or_rewriting_it(
    tmp_path: pathlib.Path, version: int
) -> None:
    cwd = _repo(tmp_path)
    saved = _record(cwd, "run-AAAAAA", "Original task", mtime=1_700_000_000)
    records = {p: p.read_bytes() for p in saved.iterdir()}
    init = _msg(1, "initialize", protocolVersion=version)
    listing = _msg(2, "session/list", cwd=str(cwd))

    def rename(req: int, title: str, sid: str = saved.name) -> bytes:
        return _msg(req, "session/set_title", sessionId=sid, title=title)

    sessions = _sessions(None)
    frames = [init, listing, rename(3, "  My title "), rename(4, " \t"), rename(5, "x", "gone")]
    _, listed, renamed, blank, gone = _drive(b"\n".join(frames), sessions)
    assert renamed["result"] == {"title": "My title"}
    assert blank["error"]["code"] == -32602
    assert gone["error"]["code"] == -32002
    assert sessions.list({}) == {"sessions": []}
    reopen = _msg(3, "session/resume", sessionId=saved.name, cwd=str(cwd))
    _, after, info, *opened, changed = _drive(
        b"\n".join([init, listing, reopen, rename(4, "Second")]), _sessions(None)
    )
    original = listed["result"]["sessions"][0]
    assert after["result"]["sessions"] == [original | {"title": "My title"}]
    assert info["params"]["update"]["title"] == "My title"
    assert any("result" in frame for frame in opened)
    assert changed["result"] == {"title": "Second"}
    assert _sessions(None).list({"cwd": str(cwd)})["sessions"][0]["title"] == "Second"
    assert records == {p: p.read_bytes() for p in records}


def test_list_names_the_repositorys_resumable_runs_newest_first(tmp_path: pathlib.Path) -> None:
    """The listing is the runs an editor can reopen: agent6's ids, the tasks, the last activity."""
    cwd = _repo(tmp_path)
    _record(cwd, "older-run-AAAAAA", "first task", mtime=1_700_000_000.0)
    _record(cwd, "newer-run-BBBBBB", "second task\nwith a second line", mtime=1_700_000_600.0)
    _record(cwd, "a-plan-CCCCCC", "a plan", bucket="plans", mtime=1_700_000_900.0)
    _record(cwd, "no-snap-EEEEEE", "died early", mtime=1_700_000_980.0, checkpoint=False)
    sessions = _sessions(None)
    (reply,) = _drive(_msg(1, "session/list", cwd=str(cwd)) + b"\n", sessions)
    rows = reply["result"]["sessions"]
    assert [r["sessionId"] for r in rows] == ["newer-run-BBBBBB", "older-run-AAAAAA"]
    assert rows[0]["cwd"] == str(cwd) and rows[0]["updatedAt"] == "2023-11-14T22:23:20+00:00"
    assert rows[0]["title"].startswith("second task") and "\n" not in rows[0]["title"]
    assert "nextCursor" not in reply["result"]
    (empty,) = _drive(_msg(2, "session/list") + b"\n", sessions)
    assert empty["result"] == {"sessions": []}
    opened, _commands, listed = _drive(
        _msg(3, "session/new", cwd=str(cwd)) + b"\n" + _msg(4, "session/list") + b"\n", sessions
    )
    assert "sessionId" in opened["result"]
    assert [r["sessionId"] for r in listed["result"]["sessions"]] == [
        "newer-run-BBBBBB",
        "older-run-AAAAAA",
    ]
    relative, elsewhere, paged = _drive(
        _msg(5, "session/list", cwd="relative")
        + b"\n"
        + _msg(6, "session/list", cwd=str(tmp_path / "not-a-repo"))
        + b"\n"
        + _msg(7, "session/list", cwd=str(cwd), cursor="x")
        + b"\n",
        sessions,
    )
    assert "absolute" in relative["error"]["message"]
    assert elsewhere["error"]["code"] == -32602 and "cursor" in paged["error"]["message"]


@pytest.mark.parametrize(
    ("version", "method"), [(1, "session/load"), (1, "session/resume"), (2, "session/resume")]
)
def test_reopen_checks_the_request_default_before_registration_or_replay(
    tmp_path: pathlib.Path, version: int, method: str
) -> None:
    """An editor can preview but cannot open or replay a run without a default."""
    cwd = test_runner._repo(tmp_path / "repo", configured=False)
    saved = _record(cwd, "run-AAAAAA", "the task", mtime=time.time())
    params: dict[str, Any] = {"cwd": str(cwd), "sessionId": saved.name}
    with contextlib.closing(test_runner._Wire()) as wire:
        wire.send(id=1, method="initialize", params={"protocolVersion": version})
        wire.recv()
        wire.send(id=2, method="session/options", params=params)
        assert "result" in wire.recv()
        if version == 2:
            params["replayFrom"] = {"type": "start"}
        wire.send(id=3, method=method, params=params)
        refused = wire.recv()
        assert refused["id"] == 3 and refused["error"]["code"] == -32000
        assert wire.server.sessions is not None and not wire.server.sessions._by_id
        paths.repo_config_path(cwd).write_text(test_runner._KEYLESS)
        wire.send(id=4, method=method, params=params)
        updates: list[str] = []
        while (frame := wire.recv()).get("id") != 4:
            updates.append(frame["params"]["update"]["sessionUpdate"])
        assert "result" in frame
        assert wire.server.sessions.get(params).session_id == saved.name
        assert "session_info_update" in updates
        if method == "session/load":
            assert "user_message_chunk" in updates
        if version == 2:
            assert "replay_complete" in updates


@pytest.mark.parametrize("method", ["session/new", "session/load", "session/resume"])
def test_v1_setup_omits_the_command_only_a_live_v2_prompt_can_send(
    tmp_path: pathlib.Path, method: str
) -> None:
    """A v1 editor had no slash command to offer before its first prompt started a run."""
    cwd = _repo(tmp_path)
    saved = _record(cwd, "run-AAAAAA", "the task", mtime=time.time())
    params: dict[str, Any] = {"cwd": str(cwd), "mcpServers": []}
    if method != "session/new":
        params["sessionId"] = saved.name

    def opened(version: int, request: str) -> list[dict[str, Any]]:
        init = _msg(1, "initialize", protocolVersion=version)
        return _drive(init + b"\n" + _msg(2, request, **params), _sessions(None))

    def offered(commands: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
        return [(c["name"], c["description"], c.get("input", {}).get("hint", "")) for c in commands]

    *_, reply, update = opened(1, method)
    assert reply["id"] == 2, "the editor learns a new session's id from the reply"
    assert update["params"]["sessionId"] == reply["result"].get("sessionId", saved.name)
    body = update["params"]["update"]
    assert body["sessionUpdate"] == "available_commands_update"
    newer = opened(2, "session/new" if method == "session/new" else "session/resume")[-1]
    later = offered(newer["result"]["availableCommands"])
    assert offered(body["availableCommands"]) == [row for row in later if row[0] != "background"]
    rows = directive.commands_for("acp start" if method == "session/new" else "acp")
    assert [f"/{name}" for name, *_ in later] == [r.name for r in rows]


def test_resume_opens_a_recorded_run_under_its_own_id(tmp_path: pathlib.Path) -> None:
    """A resumed thread's next prompt reaches the runner with the run id set, nothing new minted."""
    cwd = _repo(tmp_path)
    _record(cwd, "quiet-run-AAAAAA", "the task", mtime=1_700_000_000)
    _record(cwd, "quiet-run-BBBBBB", "another", mtime=time.time())
    _record(cwd, "a-plan-CCCCCC", "a plan", bucket="plans", mtime=time.time())
    seen: list[tuple[str, str, str]] = []

    def run(session: acp_session.Session, text: str) -> str:
        seen.append((session.acp_id, session.session_id, text))
        return "end_turn"

    sessions = _sessions(run)

    def resume(req_id: int, session_id: str) -> bytes:
        return _msg(req_id, "session/resume", cwd=str(cwd), sessionId=session_id, mcpServers=[])

    unknown, prefix, plan, info, resumed, commands, repeated, again, same, prompted = _drive(
        resume(1, "gone-run-ZZZZZZ")
        + b"\n"
        + resume(2, "quiet-run")
        + b"\n"
        + resume(3, "a-plan-CCCCCC")
        + b"\n"
        + resume(5, "quiet-run-AAAAAA")
        + b"\n"
        + resume(6, "quiet-run-AAAAAA")
        + b"\n"
        + _msg(
            7,
            "session/prompt",
            sessionId="quiet-run-AAAAAA",
            prompt=[{"type": "text", "text": "carry on"}],
        )
        + b"\n",
        sessions,
    )
    assert "no recorded run 'gone-run-ZZZZZZ'" in unknown["error"]["message"]
    assert "no recorded run 'quiet-run'" in prefix["error"]["message"]
    assert "is a plan; an editor resumes runs" in plan["error"]["message"]
    assert (info, commands) == (repeated, same)
    assert info["params"]["update"] == {
        "sessionUpdate": "session_info_update",
        "title": "the task",
        "updatedAt": "2023-11-14T22:13:20+00:00",
    }
    # A session table with no option builder offers none.
    assert resumed["result"] == {"configOptions": []} == again["result"]
    assert prompted["result"] == {"stopReason": "end_turn"}
    assert seen == [("quiet-run-AAAAAA", "quiet-run-AAAAAA", "carry on")]
    (cwd / "sub").mkdir()
    (elsewhere,) = _drive(
        _msg(8, "session/resume", cwd=str(cwd / "sub"), sessionId="quiet-run-AAAAAA", mcpServers=[])
        + b"\n",
        sessions,
    )
    assert f"quiet-run-AAAAAA is open for {cwd}; close it" in elsewhere["error"]["message"]
    alias = tmp_path / "alias"
    alias.symlink_to(cwd)
    alias_info, reopened, _commands = _drive(
        _msg(10, "session/resume", cwd=str(alias), sessionId="quiet-run-AAAAAA", mcpServers=[])
        + b"\n",
        sessions,
    )
    assert alias_info == info
    assert reopened["result"] == {"configOptions": []}
    second_info, opened, notice, _commands = _drive(
        _msg(
            9,
            "session/resume",
            cwd=str(cwd),
            sessionId="quiet-run-BBBBBB",
            mcpServers=[{"name": "x", "command": "srv"}],
        )
        + b"\n",
        sessions,
    )
    assert second_info["params"]["sessionId"] == "quiet-run-BBBBBB"
    assert opened["result"] == {"configOptions": []}
    assert notice["params"]["sessionId"] == "quiet-run-BBBBBB"
    assert "MCP servers" in notice["params"]["update"]["content"]["text"]


def _replaced(saved: pathlib.Path, by: str) -> None:
    """Journal that a later prompt started another run in this one's place."""
    row = {"type": "session.replaced", "new_session_id": by}
    with (saved / "logs.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(row) + "\n")


@pytest.mark.parametrize(
    ("version", "method"), [(1, "session/load"), (1, "session/resume"), (2, "session/resume")]
)
def test_a_replaced_runs_id_opens_the_last_run_in_its_place(
    tmp_path: pathlib.Path, version: int, method: str
) -> None:
    """Every request that takes a recorded id follows it, and the editor keeps the id it holds."""
    cwd = _repo(tmp_path)
    first = _record(cwd, "run-AAAAAA", "first", mtime=1, checkpoint=False)
    second = _record(cwd, "run-BBBBBB", "second", mtime=2, checkpoint=False)
    last = _record(cwd, "run-CCCCCC", "third", mtime=3)
    _replaced(first, second.name)
    _replaced(second, last.name)
    prompted: list[tuple[str, str]] = []

    def run(session: acp_session.Session, _text: str) -> str:
        prompted.append((session.acp_id, session.session_id))
        return "end_turn"

    sessions = _sessions(run)
    sessions.build_options = lambda session: [{"configId": session.session_id}]
    params: dict[str, Any] = {"cwd": str(cwd), "sessionId": first.name}
    init = _msg(1, "initialize", protocolVersion=version)
    for request in ("session/options", method, method):  # the second open finds the first
        frames = _drive(init + b"\n" + _msg(2, request, **params), sessions)[1:]
        (reply,) = [frame for frame in frames if "id" in frame]
        assert last.name in str(reply["result"]["configOptions"]), reply
        updates = [frame["params"] for frame in frames if "params" in frame]
        assert {update["sessionId"] for update in updates} <= {first.name}
        titles = [u["update"]["title"] for u in updates if "title" in u["update"]]
        assert titles == ([] if request == "session/options" else ["third"])
    text = [{"type": "text", "text": "more"}]
    _drive(_msg(3, "session/prompt", sessionId=first.name, prompt=text), sessions)
    assert prompted == [(first.name, last.name)]


@pytest.mark.parametrize("version", [1, 2])
def test_a_replacement_that_was_pruned_is_refused_as_a_missing_run(
    tmp_path: pathlib.Path, version: int
) -> None:
    """The reason names the run that is gone; the id beside it is the one the editor sent."""
    cwd = _repo(tmp_path)
    first = _record(cwd, "run-AAAAAA", "first", mtime=1, checkpoint=False)
    _replaced(first, "run-BBBBBB")
    init = _msg(1, "initialize", protocolVersion=version)
    reopen = _msg(2, "session/resume", cwd=str(cwd), sessionId=first.name)
    _hello, refused = _drive(init + b"\n" + reopen, _sessions(None))
    missing = {"message": f"no recorded run 'run-BBBBBB' in {cwd}"}
    if version == 1:
        assert refused["error"] == {"code": -32602, **missing}
    else:
        assert refused["error"] == {"code": -32002, **missing, "data": {"sessionId": first.name}}


@pytest.mark.parametrize(
    ("version", "method"), [(1, "session/load"), (1, "session/resume"), (2, "session/resume")]
)
def test_reopen_replaces_editor_servers_and_answers_only_on_success(
    tmp_path: pathlib.Path, version: int, method: str
) -> None:
    """Even an identical list can point at new programs. Refusal must not reset a deny."""
    cwd = _repo(tmp_path)
    config = tmp_path / "layer.toml"
    config.write_text("[mcp]\nenabled = true\nacp_stdio_servers = true\nacp_http_servers = true\n")
    saved = _record(cwd, "run-AAAAAA", "the task", mtime=time.time())
    params: dict[str, Any] = {"cwd": str(cwd), "sessionId": saved.name}
    tag = {"type": "stdio"} if version == 2 else {}
    local = {**tag, "name": "notes", "command": "/bin/true", "args": [], "env": []}
    remote = {"type": "http", "name": "search", "url": "https://example.invalid", "headers": []}
    supplied = {"mcpServers": [local, remote]}
    sessions = _sessions(None)
    sessions.config_paths = (config,)
    init = _msg(1, "initialize", protocolVersion=version)

    def send(request: str, **extra: Any) -> list[dict[str, Any]]:
        return _drive(init + b"\n" + _msg(2, request, **params, **extra), sessions)[1:]

    def opens(**extra: Any) -> bool:
        return any("result" in frame for frame in send(method, **extra))

    assert opens(**supplied)
    original = sessions.get(params).mcp_servers
    assert original == (
        kinds.AcpMcpServer(name="notes", transport="stdio", command="/bin/true"),
        kinds.AcpMcpServer(name="search", transport="http", url="https://example.invalid"),
    )
    ipc_approvals.set_session_allow(saved, "mcp.notes")
    ipc_approvals.set_session_allow(saved, "mcp.editor.notes")
    ipc_approvals.set_session_deny(saved, "mcp.editor.gone")
    assert "result" in send("session/options")[0]
    invalid: list[dict[str, Any]] = [
        {"configOptions": [{}]},
        {"additionalDirectories": [str(cwd)]},
        {"mcpServers": [local, local | {"name": "other", "env": [42]}]},
        {"mcpServers": [local, remote | {"url": "https://secret@example.invalid"}]},
    ]
    if version == 2:
        invalid.extend(
            {"mcpServers": [local, other], "replayFrom": {"type": "start"}}
            for other in (local, local | {"name": "other", "command": "relative"}, {"type": "sse"})
        )
    for bad in invalid:
        (reply,) = send(method, **bad)
        assert reply["error"]["code"] == -32602
    assert sessions.get(params).mcp_servers is original
    assert ipc_approvals.standing_answer(saved, "mcp.editor.notes") == "session"
    assert ipc_approvals.standing_answer(saved, "mcp.editor.gone") == "session-deny"
    replacements: list[dict[str, Any]] = [supplied, {}, supplied, {"mcpServers": []}]
    for replacement in replacements:
        ipc_approvals.set_session_allow(saved, "mcp.editor.notes")
        ipc_approvals.set_session_deny(saved, "mcp.editor.gone")
        assert opens(**replacement)
        assert sessions.get(params).mcp_servers == (original if replacement is supplied else ())
        assert ipc_approvals.standing_answer(saved, "mcp.editor.notes") == ""
        assert ipc_approvals.standing_answer(saved, "mcp.editor.gone") == ""
        assert ipc_approvals.standing_answer(saved, "mcp.notes") == "session"


def test_an_editor_grant_stays_with_the_conversation_whose_execution_ran_last(
    tmp_path: pathlib.Path,
) -> None:
    """Two editors hold one run open with different `notes` servers: no allow all crosses."""
    cwd = _repo(tmp_path)
    config = tmp_path / "layer.toml"
    config.write_text("[mcp]\nenabled = true\nacp_stdio_servers = true\n")
    saved = _record(cwd, "run-AAAAAA", "the task", mtime=time.time())
    params: dict[str, Any] = {"cwd": str(cwd), "sessionId": saved.name}

    def connect(command: str) -> tuple[runner.RunBridge, acp_session.Session]:
        server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO())
        bridge = runner.RunBridge(server, config_paths=(config,))
        sessions = bridge.sessions()
        notes: dict[str, Any] = {"name": "notes", "command": command, "args": [], "env": []}
        sessions.resume({**params, "mcpServers": [notes]}, notify=lambda *_: None)
        return bridge, sessions.get(params)

    first, second = connect("/bin/true"), connect("/bin/false")

    def execute(conversation: tuple[runner.RunBridge, acp_session.Session], eid: str) -> None:
        bridge, session = conversation
        session.execution_id = eid
        bridge._frontend(session, runner.Announced()).worker_registered()
        with (saved / "logs.jsonl").open("a", encoding="utf-8") as logs:
            logs.write(json.dumps({"type": "session.resume", "execution_id": eid}) + "\n")

    execute(first, "e1")
    ipc_approvals.set_session_allow(saved, "mcp.editor.notes")
    execute(first, "e2")
    assert ipc_approvals.standing_answer(saved, "mcp.editor.notes") == "session"
    execute(second, "e3")
    assert ipc_approvals.standing_answer(saved, "mcp.editor.notes") == ""
    ipc_approvals.set_session_allow(saved, "mcp.editor.notes")
    execute(first, "e4")
    assert ipc_approvals.standing_answer(saved, "mcp.editor.notes") == ""


def test_resume_refuses_a_run_whose_worker_is_alive(tmp_path: pathlib.Path) -> None:
    cwd = _repo(tmp_path)
    d = _record(cwd, "busy-run-AAAAAA", "the task", mtime=time.time())
    process.write_worker_pid(d, os.getpid())
    try:
        (reply,) = _drive(
            _msg(1, "session/resume", cwd=str(cwd), sessionId="busy-run-AAAAAA") + b"\n",
            _sessions(None),
        )
    finally:
        process.clear_worker_pid(d)
    assert "is running; `agent6 attach busy-run-AAAAAA`" in reply["error"]["message"]


def test_options_previews_a_run_that_is_running(tmp_path: pathlib.Path) -> None:
    """A preview opens nothing, so a live worker or a prompt in flight does not refuse it."""
    cwd = _repo(tmp_path)
    d = _record(cwd, "busy-run-AAAAAA", "the task", mtime=time.time())
    params: dict[str, Any] = {"cwd": str(cwd), "sessionId": "busy-run-AAAAAA"}
    sessions = _sessions(None)
    sessions.resume(params, notify=lambda *_: None)
    sessions.get(params).execution_live = True
    process.write_worker_pid(d, os.getpid())
    try:
        (reply,) = _drive(_msg(1, "session/options", **params) + b"\n", _sessions(None))
        assert "configOptions" in reply["result"], reply
        assert "configOptions" in sessions.preview(params)
    finally:
        process.clear_worker_pid(d)


@pytest.mark.parametrize(("error", "detail"), [("", "1 line"), ("bad object", "bad object")])
def test_load_replays_the_recorded_conversation_before_answering(
    tmp_path: pathlib.Path, error: str, detail: str
) -> None:
    """Loading keeps full prompts, tool outcomes and findings in journal order."""
    cwd = _repo(tmp_path)
    reviewed = review_helpers.reviewed_session(cwd)
    panel = json.loads(reviewed.logs_path.read_text())
    panel.pop("ts")
    panel["findings"] = panel["findings"][:1]
    panel["injected_finding_ids"] = ["f1"]
    task = "Inspect the parser\n\n" + "Keep every detail. " * 20
    d = _record(cwd, "quiet-run-AAAAAA", task, mtime=time.time())
    patch = (
        "diff --git a/parser.py b/parser.py\n--- a/parser.py\n+++ b/parser.py\n@@ -1,2 +1,3 @@\n"
        " def parse(text):\n+    guard(text)\n     return text[0]\n"
    )
    rows = [
        {"type": "session.start", "mode": "run", "user_task": task},
        {"type": "model.thinking_delta", "text": "Check the empty input."},
        {"type": "model.text_delta", "text": "I will "},
        {"type": "model.text_delta", "text": "inspect it."},
        {"type": "model.result", "actor": "worker", "text": "I will inspect it."},
        {
            "type": "tool.call",
            "call_id": 1,
            "name": "read_file",
            "args_preview": {"path": "parser.py"},
        },
        {
            "type": "tool.result",
            "call_id": 1,
            "name": "read_file",
            "ok": True,
            "summary": "2 lines",
            "head_tail": "def parse(text):\n    return text[0]",
            "lines_total": 2,
            "paths": ["parser.py"],
        },
        panel,
        {
            "type": "diff.updated",
            "sha": "abc1234",
            "patch": "" if error else patch,
            "error": error,
        },
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    journal = "".join(json.dumps(row) + "\n" for row in rows)
    (d / "logs.jsonl").write_text(journal, encoding="utf-8")
    sessions = _sessions(None)
    *frames, _commands = _drive(
        _msg(1, "session/load", cwd=str(cwd), sessionId=d.name, mcpServers=[]) + b"\n",
        sessions,
    )
    assert frames[-1] == {"jsonrpc": "2.0", "id": 1, "result": {"configOptions": []}}
    assert all(frame["method"] == "session/update" for frame in frames[:-1])
    assert all(frame["params"]["sessionId"] == d.name for frame in frames[:-1])
    updates = [frame["params"]["update"] for frame in frames[:-1]]
    listed = sessions.list({})["sessions"]
    row = next(r for r in listed if r["sessionId"] == d.name)
    assert updates.pop() == {
        "sessionUpdate": "session_info_update",
        "title": row["title"],
        "updatedAt": row["updatedAt"],
    }
    assert [update["sessionUpdate"] for update in updates] == [
        "user_message_chunk",
        "agent_thought_chunk",
        "agent_message_chunk",
        "tool_call",
        "tool_call_update",
        "agent_message_chunk",
        "agent_message_chunk",
        "agent_message_chunk",
        "agent_message_chunk",
    ]
    assert updates[0]["content"]["text"] == task.strip()
    assert updates[1]["content"]["text"] == "Check the empty input."
    assert updates[2]["content"]["text"] == "I will inspect it."
    assert updates[3]["toolCallId"] == updates[4]["toolCallId"] == f"{d.name}:1:1"
    assert updates[3]["title"] == "read_file parser.py"
    assert updates[4]["status"] == "completed"
    assert updates[4]["content"] == [
        {
            "type": "content",
            "content": {
                "type": "text",
                "text": "2 lines\ndef parse(text):\n    return text[0]",
            },
        }
    ]
    assert updates[4]["locations"] == [{"path": str(cwd / "parser.py")}]
    assert updates[5]["content"]["text"].startswith("[agent6] Panel panel: complete\n")
    assert updates[6]["content"]["text"] == (
        "[agent6] Finding f1 · block · parser.py:3-4\nDefect f1\nReproduce with an empty input.\n"
    )
    assert updates[7]["content"]["text"] == f"[agent6] committed abc1234 · {detail}\n"
    assert (
        updates[8]["content"]["text"]
        == "[agent6] Session passed - 0pt + $0 · 1 tool call · 1 commit\n"
    )
    assert (d / "logs.jsonl").read_text(encoding="utf-8") == journal


def _replayed(
    cwd: pathlib.Path, session_id: str, version: int, sessions: acp_session.Sessions | None = None
) -> list[dict[str, Any]]:
    """Return the updates a replay from the start sends before its reply."""
    method = "session/load" if version == 1 else "session/resume"
    params = {"cwd": str(cwd), "sessionId": session_id, "replayFrom": {"type": "start"}}
    request = _msg(1, "initialize", protocolVersion=version) + b"\n" + _msg(2, method, **params)
    frames = _drive(request, sessions or _sessions(None))
    end = next(index for index, frame in enumerate(frames) if frame.get("id") == 2)
    assert "result" in frames[end], frames[end]
    return [frame["params"]["update"] for frame in frames[1:end]]


def _said(updates: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Return each agent message's text and id, from either version's frames."""
    out: list[tuple[str, str]] = []
    for update in updates:
        if update["sessionUpdate"] in ("agent_message", "agent_message_chunk"):
            content = update["content"]
            block = content[0] if isinstance(content, list) else content
            out.append((block["text"], update["messageId"]))
    return out


@pytest.mark.parametrize("version", [1, 2])
def test_the_replay_of_a_run_whose_worker_died_ends_by_saying_so(
    tmp_path: pathlib.Path, version: int
) -> None:
    """A killed run's replay stopped at its prompt, as if it waited for the next one."""
    cwd = _repo(tmp_path)
    saved = _record(cwd, "run-AAAAAA", "the task", mtime=time.time())
    rows = [
        {"type": "session.start", "event_id": "e1", "mode": "run", "user_task": "the task"},
        {"type": "model.result", "event_id": "e2", "actor": "worker", "text": "Looking."},
    ]
    (saved / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    replayed = _replayed(cwd, saved.name, version)
    note = "[agent6] worker exited without finishing (crashed or killed)\n"
    assert [text for text, _id in _said(replayed)] == ["Looking.", note]
    kinds_sent = [update["sessionUpdate"] for update in replayed]
    if version == 2:
        assert kinds_sent[-4:] == [
            "agent_message",
            "replay_complete",
            "session_info_update",
            "state_update",
        ]
    # An editor that keeps messages by id shows the note once, however often it reloads.
    assert _said(_replayed(cwd, saved.name, version))[-1] == _said(replayed)[-1]


@pytest.mark.parametrize("version", [1, 2])
def test_a_followed_up_run_keeps_the_title_it_had_live(
    tmp_path: pathlib.Path, version: int
) -> None:
    """The follow-up joined the title as a second line, in the listing and on reopening."""
    cwd = _repo(tmp_path)
    saved = _record(cwd, "run-AAAAAA", "# Edit it.\n\nIn detail.", mtime=time.time())
    logs = saved / "logs.jsonl"
    start = json.loads(logs.read_text(encoding="utf-8").splitlines()[0])
    follow_up = {"type": "session.resume", "user_task": start["user_task"], "steer": "Again."}
    with logs.open("a", encoding="utf-8") as log:
        log.write(json.dumps(follow_up) + "\n" + json.dumps({"type": "session.stop"}) + "\n")
    live = [
        u.title
        for u in acp_updates.RunInfo(lambda _p, _m: None).feed(start)
        if isinstance(u, acp_model.SessionInfoUpdate)
    ]
    assert live == ["Edit it."]
    assert [r["title"] for r in _sessions(None).list({"cwd": str(cwd)})["sessions"]] == live
    reopened = _replayed(cwd, saved.name, version)
    assert [u["title"] for u in reopened if u["sessionUpdate"] == "session_info_update"] == live


@pytest.mark.parametrize("version", [1, 2])
def test_a_replay_ends_with_the_usage_of_every_execution(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, version: int
) -> None:
    """A reopened thread showed no context use or spend until its next prompt's first call."""

    def window(_provider: str, _entry: object, _model: str) -> int:
        return 1000

    monkeypatch.setattr(registry, "context_window", window)
    cwd = _repo(tmp_path)
    saved = _record(cwd, "run-AAAAAA", "the task", mtime=time.time())

    def call(tokens: int, spent: float) -> list[dict[str, Any]]:
        return [
            # A route of its own: the window is memoised for the process.
            {"type": "model.call", "actor": "worker", "provider": "replayed", "model": "m"},
            {"type": "model.result", "actor": "worker", "text": "Hm.", "input_tokens": tokens},
            {"type": "budget.update", "usd_total": spent, "usd_partial": False},
        ]

    end = {"type": "session.stop", "reason": "finish_session"}
    rows = [
        {"type": "session.start", "mode": "run", "user_task": "the task"},
        *call(10, 0.25),
        *call(20, 0.5),
        end,
        {"type": "session.resume", "steer": "more"},
        *call(30, 0.25),
        end,
    ]
    (saved / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    replayed = _replayed(cwd, saved.name, version)
    usage = [update for update in replayed if update["sessionUpdate"] == "usage_update"]
    assert [(u["used"], u["size"], u["cost"]["amount"]) for u in usage] == [(30, 1000, 0.75)]
    kinds_sent = [update["sessionUpdate"] for update in replayed]
    assert not set(kinds_sent[kinds_sent.index("usage_update") + 1 :]) - {
        "replay_complete",
        "session_info_update",
        "state_update",
    }


@pytest.mark.parametrize("version", [1, 2])
def test_a_loaded_fork_starts_with_its_sources_turns(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, version: int
) -> None:
    """An editor saw none of the turns that the fork's model holds.

    The source's edit keeps its diff; the title, the plan and the usage are the fork's own.
    """

    def window(_provider: str, _entry: object, _model: str) -> int:
        return 1000

    monkeypatch.setattr(registry, "context_window", window)
    cwd = _repo(tmp_path)
    source = _record(cwd, "run-AAAAAA", "the task", mtime=1)
    written = objects.put("x = 1\n", source / "objects")
    edit = {"call_id": 1, "name": "apply_edit"}
    changes = [{"path": "a.py", "before": None, "after": written}]

    def call(tokens: int, spent: float) -> list[dict[str, Any]]:
        said = f"{tokens} tokens."
        return [
            {"type": "model.call", "actor": "worker", "provider": "forked", "model": "m"},
            {"type": "model.result", "actor": "worker", "text": said, "input_tokens": tokens},
            {"type": "budget.update", "usd_total": spent, "usd_partial": False},
        ]

    held = [
        {"type": "session.start", "execution_id": "e1", "mode": "run", "user_task": "the task"},
        test_plan._graph({"0001": test_plan._node("the source's")}, cursor="0001"),
        *call(10, 0.25),
        {"type": "tool.call", **edit, "args_preview": {"path": "a.py"}},
        {"type": "tool.result", **edit, "ok": True, "summary": "created", "changes": changes},
    ]
    later = {"type": "steer.injected", "text": "taken back"}
    lines = [json.dumps(row) + "\n" for row in (*held, later)]
    (source / "logs.jsonl").write_text("".join(lines), encoding="utf-8")
    lineage = {
        "forked_from_session_id": source.name,
        "forked_from_journal_size": sum(map(len, lines[: len(held)])),
    }
    fork = _record(cwd, "run-BBBBBB", "the fork's task", mtime=time.time(), extra=lineage)
    own = [
        {"type": "session.resume", "execution_id": "e2", "steer": "more"},
        {"type": "steer.injected", "event_id": "s1", "text": "more"},
        *call(30, 0.5),
    ]
    (fork / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in own))

    replayed = _replayed(cwd, fork.name, version)

    wire = [json.dumps(update) for update in replayed]
    order = ("the task", "10 tokens.", "apply_edit", "x = 1", "more", "30 tokens.")
    at = [next(i for i, sent in enumerate(wire) if text in sent) for text in order]
    assert at == sorted(at) and at[0] == 0
    assert not any("taken back" in sent or "the source's" in sent for sent in wire)
    calls = {u["toolCallId"] for u in replayed if "toolCallId" in u}
    assert calls == {f"{fork.name}:e1:1"}
    usage = [u for u in replayed if u["sessionUpdate"] == "usage_update"]
    assert [(u["used"], u["size"], u["cost"]["amount"]) for u in usage] == [(30, 1000, 0.5)]
    titles = [u["title"] for u in replayed if u["sessionUpdate"] == "session_info_update"]
    assert titles == ["more"]


def _worked(cwd: pathlib.Path, manifest: dict[str, Any]) -> pathlib.Path:
    """Record a run with one commit past its base; the manifest names both as {tip} and {base}."""
    git = ["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t"]

    def commit(message: str) -> str:
        subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", message], check=True)
        head = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True)
        return head.stdout.decode().strip()

    shas = {"base": commit("base"), "tip": commit("work")}
    subprocess.run([*git, "update-ref", "refs/agent6/run-A/head", shas["tip"]], check=True)
    if manifest.get("git_control") != "model":
        subprocess.run([*git, "branch", "agent6/run-A"], check=True)
    recorded = {"run_branch": "agent6/run-A", "base_branch": "main", "base_sha": shas["base"]}
    extra = json.loads(json.dumps(recorded | manifest).replace("{tip}", shas["tip"]))
    extra = json.loads(json.dumps(extra).replace("{base}", shas["base"]))
    return _record(cwd, "run-A", "the task", mtime=time.time(), extra=extra)


def _placed(cwd: pathlib.Path, session_id: str) -> list[str]:
    """Return the lines of a replay that say where the run's work is."""
    said = [text for text, _id in _said(_replayed(cwd, session_id, 2))]
    words = ("changes", "merge", "only in the worktree")
    return [text for text in said if any(word in text for word in words)]


@pytest.mark.parametrize(
    ("manifest", "reason", "where"),
    [
        ({}, "", "changes are on agent6/run-A; merge with: {merge}"),
        ({"base_branch": ""}, "", "changes are on agent6/run-A; merge with: {merge} --into BRANCH"),
        ({"base_sha": "{tip}"}, "", ""),
        ({"git_control": "model"}, "", "changes are on refs/agent6/run-A/head"),
        ({"git_control": "model", "base_sha": "{tip}"}, "", ""),
        ({}, "undone", ""),
        ({"merged": {"into": "main", "tip": "{tip}"}}, "", "changes merged into main"),
        (
            {"merged": {"into": "main", "tip": "{base}"}},
            "",
            "changes are on agent6/run-A; merge with: {merge}",
        ),
    ],
    ids=[
        "unmerged",
        "detached",
        "no-commit",
        "model-git",
        "model-git-no-commit",
        "undone",
        "merged",
        "past-its-merge",
    ],
)
def test_where_a_reopened_runs_work_is(
    tmp_path: pathlib.Path, manifest: dict[str, Any], reason: str, where: str
) -> None:
    """A merge command is named only for a run `sessions merge` takes."""
    cwd = _repo(tmp_path)
    saved = _worked(cwd, manifest)
    if reason:
        with (saved / "logs.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"type": "session.stop", "reason": reason}) + "\n")
    line = where.format(merge="agent6 sessions merge run-A")
    assert _placed(cwd, saved.name) == ([f"[agent6] {line}\n"] if line else [])


@pytest.mark.parametrize(
    ("evidence", "block_on", "offered"),
    [
        ("open", "any", False),
        ("open", "none", True),
        ("resolved", "any", True),
        ("unreadable", "none", False),
    ],
)
def test_a_reopened_run_offers_no_merge_that_the_review_refuses(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    evidence: str,
    block_on: str,
    offered: bool,
) -> None:
    """The editor was given a merge command that answers with a refusal."""
    cwd = _repo(tmp_path)
    with paths.repo_config_path(cwd).open("a", encoding="utf-8") as config:
        config.write(f'\n[review]\nblock_on = "{block_on}"\n')
    saved = _worked(cwd, {})
    resolved = {
        "type": "review.finding.resolved",
        "finding_id": "f0",
        "request_id": "request",
        "source": "cli",
        "version": 3,
        "resolution": {"disposition": "fixed", "reason": "Corrected"},
    }
    rows = [json.dumps(row) for row in review_helpers.panel_rows(block=1)]
    after: dict[str, list[str]] = {
        "open": [],
        "resolved": [json.dumps(resolved)],
        "unreadable": ['{"type": "re'],
    }
    with (saved / "logs.jsonl").open("a", encoding="utf-8") as log:
        log.write("".join(f"{row}\n" for row in (*rows, *after[evidence])))
    offer = "; merge with: agent6 sessions merge run-A" if offered else ""
    assert _placed(cwd, saved.name) == [f"[agent6] changes are on agent6/run-A{offer}\n"]
    monkeypatch.chdir(cwd)
    assert (entry.cli_main(["sessions", "merge", saved.name]) == 0) is offered


def test_a_reopened_run_names_the_commits_that_are_only_in_its_worktree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The editor offered to merge the copied commit alone, which the merge refuses."""
    cwd = uncopied._repo(tmp_path, monkeypatch, "git")
    worktree = clones._run(cwd, monkeypatch, "cl-PART01")
    uncopied._locked(cwd, "cl-PART01")
    clones._script(monkeypatch, clones._edit("two.txt", "2\n"))
    assert entry.cli_main(["resume", "cl-PART01", "--steer", "one more"]) == 0
    (line,) = _placed(cwd, "cl-PART01")
    lost = f"1 commit is only in the worktree {worktree}, not in this repository: "
    assert line.startswith(f"[agent6] changes are on agent6/cl-PART01; {lost}")
    assert "merge with:" not in line
    assert entry.cli_main(["sessions", "merge", "cl-PART01"]) == 2


@pytest.mark.parametrize(
    ("control", "before", "where"),
    [
        ("agent6", "", ""),
        ("model", "", ""),
        ("agent6", "merged", "changes merged into main; "),
        ("model", "copied", "changes are on refs/agent6/cl-LOST01/head; "),
    ],
    ids=["none-copied", "model-git-none-copied", "past-its-merge", "model-git-one-copied"],
)
def test_a_reopened_run_names_its_worktree_wherever_sessions_show_does(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    control: str,
    before: str,
    where: str,
) -> None:
    """The editor named the commits only beside an unmerged one that the repository has."""
    settings = (f'control = "{control}"', 'dirty_tree = "include"')
    cwd = uncopied._repo(tmp_path, monkeypatch, "git", *settings)
    clones._git(cwd, "checkout", "-q", "--", "a.py")

    def execution(name: str, *command: str) -> None:
        """Run one execution that commits one file."""
        if control == "model":
            clones._works(monkeypatch, cwd, "cl-LOST01", clones._commits(name))
        else:
            clones._script(monkeypatch, clones._edit(name, "x\n"))
        assert entry.cli_main(list(command)) == 0

    start = ("run", "--worktree", "--session-id", "cl-LOST01", "add one.txt")
    if before:
        execution("one.txt", *start)
        start = ("resume", "cl-LOST01", "--steer", "add two.txt")
    if before == "merged":
        assert entry.cli_main(["sessions", "merge", "cl-LOST01"]) == 0
    uncopied._locked(cwd, "cl-LOST01")
    execution("two.txt", *start)

    (line,) = _placed(cwd, "cl-LOST01")
    worktree = clones._manifest(cwd, "cl-LOST01").worktree
    lost = f"1 commit is only in the worktree {worktree}, not in this repository"
    assert line.startswith(f"[agent6] {where}{lost}") and "merge with:" not in line
    capsys.readouterr()
    assert entry.cli_main(["sessions", "show", "cl-LOST01"]) == 0
    assert line.removeprefix(f"[agent6] {where}") in capsys.readouterr().out

    # `/undo` took the work back: its continuation holds it.
    logs = paths.state_dir(cwd) / "sessions/runs/cl-LOST01/logs.jsonl"
    with logs.open("a", encoding="utf-8") as log:
        log.write(json.dumps({"type": "session.stop", "reason": "undone"}) + "\n")
    assert not [text for text in _placed(cwd, "cl-LOST01") if "only in the worktree" in text]


def test_a_replay_says_when_git_cannot_place_the_work(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The conversation still opens; the unknown is named rather than left out."""
    cwd = _repo(tmp_path)
    saved = _record(cwd, "run-AAAAAA", "the task", mtime=time.time())

    def unreadable(_path: pathlib.Path) -> dict[str, str]:
        raise errors.GitError("the refs cannot be read")

    monkeypatch.setattr(ref_read, "run_ref_tips", unreadable)
    line = "[agent6] could not check where the changes are: the refs cannot be read\n"
    assert _said(_replayed(cwd, saved.name, 1))[-1][0] == line


def test_load_rejects_an_unknown_run_with_the_resume_error(tmp_path: pathlib.Path) -> None:
    """An unknown load id is invalid params, not an unsupported method or a new session."""
    cwd = _repo(tmp_path)
    (reply,) = _drive(
        _msg(1, "session/load", cwd=str(cwd), sessionId="gone-run-ZZZZZZ", mcpServers=[]) + b"\n",
        _sessions(None),
    )
    assert reply["error"] == {
        "code": -32602,
        "message": f"no recorded run 'gone-run-ZZZZZZ' in {cwd}",
    }


def test_loaded_executions_keep_distinct_tools_and_resume_the_same_run(
    tmp_path: pathlib.Path,
) -> None:
    """Replayed call ids cannot collide across executions or with the next prompt's calls."""
    cwd = _repo(tmp_path)
    d = _record(cwd, "quiet-run-AAAAAA", "first", mtime=time.time())
    call = {
        "type": "tool.call",
        "name": "run_command",
        "call_id": 1,
        "args_preview": {"argv": ["pwd"]},
    }
    rows = [
        {"type": "session.start", "mode": "run", "user_task": "first"},
        call,
        {"type": "session.resume"},
        {"type": "steer.injected", "text": "carry on"},
        call,
    ]
    (d / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    seen: list[tuple[str, str, str]] = []

    def run(session: acp_session.Session, text: str) -> str:
        seen.append((session.acp_id, session.session_id, text))
        return "end_turn"

    sessions = _sessions(run)
    *frames, _commands = _drive(
        _msg(1, "session/load", cwd=str(cwd), sessionId=d.name, mcpServers=[]) + b"\n",
        sessions,
    )
    assert frames[-1] == {"jsonrpc": "2.0", "id": 1, "result": {"configOptions": []}}
    updates = [frame["params"]["update"] for frame in frames[:-1]]
    assert [
        update["content"]["text"]
        for update in updates
        if "content" in update and update["sessionUpdate"] == "user_message_chunk"
    ] == ["first", "carry on"]
    tools = [update for update in updates if "toolCallId" in update]
    assert [(tool["toolCallId"], tool["status"]) for tool in tools] == [
        (f"{d.name}:1:1", "in_progress"),
        (f"{d.name}:1:1", "failed"),
        (f"{d.name}:2:1", "in_progress"),
        (f"{d.name}:2:1", "failed"),
    ]
    assert "no result (the execution died)" in tools[-1]["content"][0]["content"]["text"]
    (reply,) = _drive(
        _msg(2, "session/prompt", sessionId=d.name, prompt=[{"type": "text", "text": "more"}])
        + b"\n",
        sessions,
    )
    assert reply["result"] == {"stopReason": "end_turn"}
    assert seen == [(d.name, d.name, "more")]


def test_close_drops_an_idle_conversation_and_cancels_a_running_one(
    tmp_path: pathlib.Path,
) -> None:
    """After close the id is gone; a prompt in flight answers `cancelled` and the id goes then."""
    cwd = _repo(tmp_path)
    sessions = _sessions(None)
    opened = sessions.new({"cwd": str(cwd)})
    acp_id = opened["sessionId"]
    closed, gone, unknown = _drive(
        _msg(2, "session/close", sessionId=acp_id)
        + b"\n"
        + _msg(3, "session/prompt", sessionId=acp_id, prompt=[{"type": "text", "text": "x"}])
        + b"\n"
        + _msg(4, "session/close", sessionId="never-was")
        + b"\n",
        sessions,
    )
    assert closed["result"] == {} and "no session" in gone["error"]["message"]
    assert "no session 'never-was'" in unknown["error"]["message"]

    released = threading.Event()

    def run(session: acp_session.Session, _text: str) -> str:
        released.wait(timeout=5)
        return "end_turn"

    busy = _sessions(run)
    acp_id = busy.new({"cwd": str(cwd)})["sessionId"]
    out = io.BytesIO()
    connection = acp_server.ACPServer(stdin=io.BytesIO(), stdout=out, sessions=busy)
    connection._handle(
        _msg(5, "session/prompt", sessionId=acp_id, prompt=[{"type": "text", "text": "go"}])
    )
    session = busy.get({"sessionId": acp_id})
    assert session.is_running()
    connection._handle(_msg(6, "session/close", sessionId=acp_id))
    connection._handle(
        _msg(7, "session/prompt", sessionId=acp_id, prompt=[{"type": "text", "text": "more"}])
    )
    assert session.cancelled and session.closed
    released.set()
    assert session.thread is not None
    session.thread.join(timeout=5)
    lines = [line for line in out.getvalue().splitlines() if line.strip()]
    replies = {r["id"]: r for r in map(json.loads, lines) if "id" in r}
    assert replies[6]["result"] == {}
    assert replies[5]["result"] == {"stopReason": "cancelled"}
    assert "no session" in replies[7]["error"]["message"]
    with pytest.raises(acp_server.rpc.RpcError, match="no session"):
        busy.get({"sessionId": acp_id})


@pytest.mark.parametrize("method", ["session/load", "session/resume"])
def test_reopened_thread_seeds_execution_without_replaying_on_resume(
    tmp_path: pathlib.Path, method: str
) -> None:
    """Resume keeps tool ids distinct without sending the history the editor already holds."""
    cwd = _repo(tmp_path)
    saved = _record(cwd, "run-AAAAAA", "task", mtime=1)
    with (saved / "logs.jsonl").open("a") as log:
        log.write('{"type": "session.resume"}\n')
    sessions = _sessions(None)
    request = _msg(1, method, cwd=str(cwd), sessionId=saved.name)
    *frames, _commands = _drive(request + b"\n", sessions)
    assert frames[-1]["result"] == {"configOptions": []}
    if method == "session/resume":
        assert len(frames) == 2
        assert frames[0]["params"]["update"]["sessionUpdate"] == "session_info_update"


@pytest.mark.parametrize(
    "bucket, article", [("asks", "an ask"), ("machines", "a machine"), ("plans", "a plan")]
)
def test_resume_refusal_uses_the_modes_article(
    tmp_path: pathlib.Path, bucket: str, article: str
) -> None:
    """An ask is refused with its article, as a plan is."""
    cwd = _repo(tmp_path)
    saved = _record(cwd, "session-AAAAAA", "task", bucket=bucket, mtime=1)
    (reply,) = _drive(
        _msg(1, "session/resume", cwd=str(cwd), sessionId=saved.name) + b"\n", _sessions(None)
    )
    assert reply["error"]["message"] == f"{saved.name} is {article}; an editor resumes runs"


def test_list_and_resume_start_no_git_past_the_workspace_check(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both requests read every run ref for the unmerged marks, which no ACP row carries."""
    cwd = _repo(tmp_path)
    saved = _record(cwd, "run-AAAAAA", "task", mtime=1_700_000_000.0)
    child = {"parallel": {"parent": saved.name, "group": "g", "number": 1}}
    _record(cwd, "run-BBBBBB", "child task", mtime=1_700_000_600.0, extra=child)
    started: list[object] = []
    check, start = preflight.git_repo_refusal, subprocess.Popen.__init__

    def checked(root: pathlib.Path, **kwargs: Any) -> str | None:
        refusal = check(root, **kwargs)
        assert started, "the workspace check itself runs git"
        started.clear()
        return refusal

    def recorded(self: subprocess.Popen[Any], args: Any, *rest: Any, **kw: Any) -> None:
        started.append(args)
        start(self, args, *rest, **kw)

    monkeypatch.setattr(preflight, "git_repo_refusal", checked)
    monkeypatch.setattr(subprocess.Popen, "__init__", recorded)
    sessions, sent = _sessions(None), list[Any]()
    # The parent's row carries its child's later activity, and the child is not reopened.
    row = {"sessionId": saved.name, "cwd": str(cwd), "title": "task"}
    rows = {"sessions": [row | {"updatedAt": "2023-11-14T22:23:20+00:00"}]}
    assert sessions.list({"cwd": str(cwd)}) == rows and started == []
    request = {"sessionId": saved.name, "cwd": str(cwd)}
    sessions.resume(request, notify=lambda _sid, update: sent.append(update))
    assert sent[0] == acp_model.SessionInfoUpdate("task", "2023-11-14T22:23:20+00:00")
    assert started == []
    assert sessions.list({}) == rows and started == []


@pytest.mark.parametrize("version", [1, 2])
def test_a_folder_outside_a_repository_lists_nothing_and_starts_no_git(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, version: int
) -> None:
    """An editor listing a plain folder was refused, after git had been started in it."""
    cwd = _repo(tmp_path)
    saved = _record(cwd, "run-AAAAAA", "task", mtime=1)
    (cwd / "sub").mkdir()
    plain = tmp_path / "plain"
    plain.mkdir()
    _record(plain, "run-BBBBBB", "from when it was a repository", mtime=1)
    started: list[object] = []
    start = subprocess.Popen.__init__

    def recorded(self: subprocess.Popen[Any], args: Any, *rest: Any, **kw: Any) -> None:
        started.append(args)
        start(self, args, *rest, **kw)

    monkeypatch.setattr(subprocess.Popen, "__init__", recorded)
    init = _msg(1, "initialize", protocolVersion=version)
    asked = [str(plain), "plain", str(plain / "gone"), str(cwd / "sub")]
    lists = [_msg(index, "session/list", cwd=path) for index, path in enumerate(asked, 2)]
    _, empty, relative, gone, inside = _drive(b"\n".join([init, *lists]), _sessions(None))
    assert empty["result"] == {"sessions": []}
    assert relative["error"] == {"code": -32602, "message": "cwd must be an absolute path"}
    assert gone["error"] == {"code": -32602, "message": f"{plain / 'gone'} is not a directory."}
    assert [row["sessionId"] for row in inside["result"]["sessions"]] == [saved.name]
    assert started == []


def test_list_without_cwd_refuses_an_open_repository_whose_config_does_not_load(
    tmp_path: pathlib.Path,
) -> None:
    """The listing needs no config; one that does not load is still said, not passed over."""
    cwd = _repo(tmp_path)
    sessions = _sessions(None)
    sessions.new({"cwd": str(cwd)})
    config = paths.repo_config_path(cwd)
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text("[nope]\nx = 1\n", encoding="utf-8")
    with pytest.raises(rpc.RpcError, match="nope") as refused:
        sessions.list({})
    assert refused.value.code == rpc.INTERNAL_ERROR


def test_list_without_cwd_only_includes_open_repositories(tmp_path: pathlib.Path) -> None:
    """Closing the last conversation removes its repository from the implicit listing."""
    cwd = _repo(tmp_path)
    saved = _record(cwd, "run-AAAAAA", "task", mtime=1)
    sessions = _sessions(None)
    opened = sessions.new({"cwd": str(cwd)})
    assert [r["sessionId"] for r in sessions.list({})["sessions"]] == [saved.name]
    sessions.close(opened, settled=lambda: None)
    assert sessions.list({}) == {"sessions": []}
    assert "has a session open in" in (acp_session.Sessions.list.__doc__ or "")
