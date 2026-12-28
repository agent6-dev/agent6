# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Integration tests for the `agent6 web` server.

Starts the stdlib server on an ephemeral loopback port and drives it with
`http.client`, asserting the JSON endpoints emit the same wire form as
`agent6 attach --json` and that SSE streams a folded snapshot. No browser.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import os
import pathlib
import socket
import subprocess
import sys
import threading
import time
import tomllib
import types
from collections.abc import Callable, Iterator
from typing import Any, cast, get_args
from urllib import parse

import pytest

from agent6 import kinds, paths, portable
from agent6.app import fork, resume_questions
from agent6.app.machine import agent as machine_agent
from agent6.app.machine import crash_spend
from agent6.app.session import prepare
from agent6.config import io, write
from agent6.machine import journal as machine_journal
from agent6.sessions import (
    event_log,
    ipc,
    ipc_approvals,
    ipc_questions,
    journal,
    process,
    shells,
)
from agent6.sessions import layout as sessions_layout
from agent6.tools import operator_prompts, schema
from agent6.ui import spawn
from agent6.ui.cli import entry as cli_entry
from agent6.ui.cli import run as cli_run
from agent6.ui.web import model, server_bodies
from agent6.ui.web import server as web_server
from agent6.viewmodel import tail as viewmodel_tail
from agent6.viewmodel import wire
from agent6.viewmodel.session import state as session_state
from tests import child_env, child_patch_env, stop_env, window_env
from tests.unit import test_cli_sessions_list
from tests.unit import test_merge_titles as titles_env
from tests.web import session_logs, signin

TINY = """
machine = "tiny"
version = 1
initial = "route"

[budget]
max_transitions = 10

[vars.code]
n = { type = "int", default = 0 }

[states.route]
kind = "branch"
when = [
  { if = "n == 0", goto = "done" },
  { else = true, goto = "done" },
]

[states.done]
kind = "terminal"
status = "ok"
reason = "routed"
"""

_STOP_WORKER = """
import json, sys, time
from pathlib import Path
d = Path(sys.argv[1])
while not (d / "stop.request").exists():
    time.sleep(0.02)
with (d / "logs.jsonl").open("a") as fh:
    fh.write(json.dumps({"type": "session.stop", "reason": "steer_abort"}) + "\\n")
"""


def _make_run(cwd: pathlib.Path, session_id: str, events: list[dict[str, object]]) -> None:
    runs = paths.state_dir(cwd) / "sessions" / "runs" / session_id
    runs.mkdir(parents=True)
    body = "".join(json.dumps(e) + "\n" for e in events)
    (runs / "logs.jsonl").write_text(body, encoding="utf-8")


@pytest.fixture
def server(tmp_path: pathlib.Path) -> Iterator[tuple[web_server.WebServer, int]]:
    """A WebServer bound to an ephemeral loopback port, serving from tmp_path."""
    srv = web_server.WebServer(("127.0.0.1", 0), tmp_path, "", secret=signin.SECRET)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    try:
        yield srv, port
    finally:
        srv.shutdown()
        srv.server_close()


def _get(port: int, path: str) -> tuple[int, bytes, str]:
    conn = signin.SignedIn(port, timeout=10)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, resp.read(), resp.getheader("Content-Type", "")
    finally:
        conn.close()


def _post(port: int, path: str, body: dict[str, object]) -> tuple[int, dict[str, object]]:
    conn = signin.SignedIn(port, timeout=10)
    try:
        payload = json.dumps(body).encode()
        conn.request("POST", path, payload, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def _post_raw(
    port: int, path: str, body: bytes, headers: dict[str, str]
) -> tuple[int, dict[str, object]]:
    """POST with caller-controlled headers."""
    conn = signin.SignedIn(port, timeout=10)
    try:
        conn.request("POST", path, body, headers)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def test_page_served(server: tuple[web_server.WebServer, int]) -> None:
    _srv, port = server
    status, body, ctype = _get(port, "/")
    assert status == 200
    assert "text/html" in ctype
    assert b"<title>agent6</title>" in body


@pytest.mark.parametrize("host", ["::1", "[::1]"])
def test_ipv6_loopback_bind_uses_ipv6_socket(tmp_path: pathlib.Path, host: str) -> None:
    srv = web_server._create_web_server(host, 0, tmp_path, "", secret=signin.SECRET)
    try:
        assert srv.address_family == socket.AF_INET6
    finally:
        srv.server_close()


def test_explicit_config_reaches_the_server(tmp_path: pathlib.Path) -> None:
    """`agent6 --config F web` threads F to the server object every route reads.

    A dropped path ran the whole browser surface on the default layers.
    """
    cfg = tmp_path / "f.toml"
    srv = web_server._create_web_server("127.0.0.1", 0, tmp_path, "", (cfg,), secret=signin.SECRET)
    try:
        assert srv.config_paths == (cfg,)
    finally:
        srv.server_close()


def test_run_snapshot_matches_watch_json(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _srv, port = server
    _make_run(
        tmp_path,
        "willing-glen-001",
        [
            {"type": "session.start", "user_task": "demo"},
            {"type": "tool.call", "name": "grep", "args_preview": {"q": "x"}},
            {"type": "tool.result", "name": "grep", "ok": True, "summary": "1 hit"},
        ],
    )
    # The web GET must equal `agent6 attach <id> --json` byte-for-byte in content.
    status, body, ctype = _get(port, "/api/session/willing-glen-001")
    assert status == 200
    assert "application/json" in ctype
    from_web = json.loads(body)

    monkeypatch.chdir(tmp_path)
    assert cli_entry.main(["attach", "willing-glen-001", "--json"]) == 0
    from_cli = json.loads(capsys.readouterr().out)
    assert from_web == from_cli
    assert from_web["tool_calls"][0]["name"] == "grep"
    # Both surfaces stamp the id from the dir, even for a session.start that predates the field.
    assert from_web["session_id"] == "willing-glen-001"


@pytest.mark.parametrize("provider", list(window_env.WINDOWS))
def test_context_use_is_read_under_the_servers_config_files(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
) -> None:
    """A run's and a machine state's context use, for a provider only the `--config` file holds."""
    srv, port = server
    monkeypatch.chdir(tmp_path)
    events = window_env.events(provider)
    _make_run(tmp_path, "windowed-run", events)
    _inst, state = _make_machine_with_state(tmp_path, "windowed", "0001-work")
    rows = "".join(json.dumps(event) + "\n" for event in events)
    (state / "logs.jsonl").write_text(rows, encoding="utf-8")

    def streamed(path: str) -> dict[str, Any]:
        conn = signin.SignedIn(port, timeout=5)
        try:
            conn.request("GET", path)
            return _read_until(conn.getresponse(), lambda _frame: True)
        finally:
            conn.close()

    with window_env.listed(tmp_path, provider) as config:
        srv.config_paths = (config,)
        shown = [
            json.loads(_get(port, "/api/session/windowed-run")[1]),
            json.loads(_get(port, "/api/machine/windowed/session")[1]),
            streamed("/api/session/windowed-run/events"),
            streamed("/api/machine/windowed/events")["session"],
        ]
    assert [snap["context_used_percent"] for snap in shown] == [window_env.PERCENT] * 4


def test_hub_lists_runs(server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path) -> None:
    _srv, port = server
    _make_run(tmp_path, "run-a", [{"type": "session.start", "mode": "run", "user_task": "task a"}])
    _make_run(
        tmp_path,
        "run-b",
        [
            {"type": "session.start", "mode": "run", "user_task": "task b"},
            {"type": "session.stop", "verification": "passed"},
        ],
    )
    status, body, _ = _get(port, "/api/hub")
    assert status == 200
    hub = json.loads(body)
    ids = {r["session_id"] for r in hub["sessions"]}
    assert ids == {"run-a", "run-b"}
    by_id = {r["session_id"]: r for r in hub["sessions"]}
    assert by_id["run-b"]["status"] == "passed"
    assert by_id["run-b"]["task"] == "task b"


def test_hub_lists_newest_first_and_each_row_carries_its_open_findings(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """`/api/hub` orders by last activity; a row's open findings and their note ride along."""
    from tests import review_helpers

    _srv, port = server
    blocked: list[dict[str, object]] = [
        review_helpers.START,
        *review_helpers.panel_rows(block=1, warn=2),
        review_helpers.END,
    ]
    newest: list[dict[str, object]] = [
        {
            "type": "session.start",
            "ts": "2026-10-25T12:00:00+00:00",
            "mode": "run",
            "user_task": "n",
        }
    ]
    _make_run(tmp_path, "run-block", blocked)
    _make_run(tmp_path, "run-newest", newest)
    status, body, _ = _get(port, "/api/hub")
    assert status == 200
    rows = json.loads(body)["sessions"]
    assert [r["session_id"] for r in rows] == ["run-newest", "run-block"]
    by_id = {r["session_id"]: r for r in rows}
    assert by_id["run-block"]["open_findings"] == {"block": 1, "warn": 2, "nit": 0}
    assert by_id["run-block"]["merge_note"] == "open findings: 1 block, 2 warn"
    assert by_id["run-newest"]["open_findings"] == {"block": 0, "warn": 0, "nit": 0}
    assert by_id["run-newest"]["merge_note"] == "" and "overlaps" not in by_id["run-newest"]
    assert not {"review_queue", "queue_group", "child_groups"} & set(by_id["run-block"])


def test_the_hub_says_why_its_rows_carry_no_unmerged_mark(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The hub dropped the unmerged marks in silence when agent6's git could not run.

    Each answer carries the command line's warning, beside a pack's on the read that found one.
    """
    from tests.web import session_logs

    _srv, port = server
    session_logs.write_run(tmp_path, "active", [], live=True)
    test_cli_sessions_list._close_git_jail(tmp_path, tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    assert cli_entry.main(["sessions", "list"]) == 0
    printed = capsys.readouterr().err
    (tmp_path / ".agent6").mkdir()
    (tmp_path / ".agent6" / "pack.json").write_text("{}", encoding="utf-8")

    def warnings() -> list[str]:
        conn = signin.SignedIn(port)
        try:
            conn.request("GET", "/api/hub")
            resp = conn.getresponse()
            assert [r["session_id"] for r in json.loads(resp.read())["sessions"]] == ["active"]
            return [parse.unquote(w) for w in resp.headers.get_all("X-Agent6-Warning") or []]
        finally:
            conn.close()

    pack, marks = warnings()
    assert "pack.json" in pack
    assert marks.startswith("The list leaves out the unmerged marks: agent6's git cannot run")
    assert printed == f"[agent6] WARNING: {marks}\n"
    assert warnings() == [marks]


def test_machine_snapshot_matches_watch_json(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _srv, port = server
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tiny.asm.toml").write_text(TINY, encoding="utf-8")
    assert cli_entry.main(["machine", "run", str(tmp_path / "tiny.asm.toml")]) == 0
    capsys.readouterr()

    status, body, _ = _get(port, "/api/machine/tiny")
    assert status == 200
    from_web = json.loads(body)

    assert cli_entry.main(["attach", "tiny", "--json"]) == 0
    from_cli = json.loads(capsys.readouterr().out)
    assert from_web == from_cli
    assert from_web["machine"] == "tiny"
    assert from_web["ended"]["status"] == "ok"


def test_unknown_run_is_404(server: tuple[web_server.WebServer, int]) -> None:
    _srv, port = server
    status, body, _ = _get(port, "/api/session/nope")
    assert status == 404
    assert "no session" in json.loads(body)["error"]


def test_server_metadata_resolves_the_target_kind(tmp_path: pathlib.Path) -> None:
    # `agent6 web <target>` asks /api/server_metadata what the target names on load.
    runs = paths.state_dir(tmp_path) / "sessions" / "runs" / "run-t"
    runs.mkdir(parents=True)
    (runs / "logs.jsonl").write_text('{"type": "session.start"}\n', encoding="utf-8")
    srv = web_server.WebServer(("127.0.0.1", 0), tmp_path, "run-t", secret=signin.SECRET)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    try:
        status, body, _ = _get(port, "/api/server_metadata")
        assert status == 200
        meta = json.loads(body)
        assert meta["target"] == "run-t"
        assert meta["target_kind"] == "session"
    finally:
        srv.shutdown()
        srv.server_close()


def test_resume_spawns_a_detached_resume_with_the_follow_up(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    _srv, port = server
    _make_run(tmp_path, "run-r", [{"type": "session.start"}, {"type": "session.stop"}])
    calls: list[tuple[pathlib.Path, str, str, str, str, tuple[str, ...]]] = []

    def fake_resume(
        cwd: pathlib.Path,
        session_id: str,
        *,
        steer: str = "",
        preset: str = "",
        model: str = "",
        effort: str = "",
        options: object = None,
        config_paths: object = (),
        flags: tuple[str, ...] = (),
        images: object = (),
    ) -> str:
        calls.append((cwd, session_id, steer, preset, model, flags))
        return ""

    monkeypatch.setattr(spawn, "spawn_detached_resume", fake_resume)
    status, data = _post(
        port,
        "/api/session/run-r/resume",
        {"text": "also fix the docs", "preset": "no_review", "model": "o/b"},
    )
    assert status == 200 and data["ok"] is True
    assert calls == [(tmp_path, "run-r", "also fix the docs", "no_review", "o/b", ())]
    # The conflict offer resumes with the branch to merge in and no words.
    status, data = _post(port, "/api/session/run-r/resume", {"merge": "main"})
    assert status == 200 and data["ok"] is True
    assert calls[-1] == (tmp_path, "run-r", "", "", "", ("--merge=main",))


def test_new_work_from_a_plan_needs_no_task_and_leaves_the_plan_unchanged(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`seed_from` spawns `run --from <plan>`; an empty task is the plan's."""
    _srv, port = server
    plan = paths.state_dir(tmp_path) / "sessions" / "plans" / "plan-http-AAAAAA"
    plan.mkdir(parents=True)
    (plan / "manifest.json").write_text(
        json.dumps({"version": 0, "session_id": plan.name, "mode": "plan"}), encoding="utf-8"
    )
    (plan / "logs.jsonl").write_text("", encoding="utf-8")
    (plan / "plan.md").write_text("# Plan: via HTTP\n\n1. Run it.\n", encoding="utf-8")
    before = {path.name: path.read_bytes() for path in plan.iterdir()}
    child = paths.state_dir(tmp_path) / "sessions" / "runs" / "run-http-BBBBBB"

    def fake_spawn(
        argv: list[str], _cwd: pathlib.Path, **_kwargs: object
    ) -> tuple[pathlib.Path, str]:
        assert argv[-5:] == ["run", "--from", plan.name, "--max-usd", "3.0"]
        child.mkdir(parents=True, exist_ok=True)
        return child, ""

    monkeypatch.setattr(spawn, "spawn_and_locate", fake_spawn)

    status, data = _post(
        port,
        "/api/session/new",
        {"mode": "run", "task": "", "seed_from": plan.name, "max_usd": 3.0},
    )
    assert status == 200
    assert data == {"ok": True, "session_id": child.name}
    assert {name: (plan / name).read_bytes() for name in before} == before
    status, data = _post(port, "/api/session/new", {"mode": "plan", "task": "x", "worktree": True})
    assert status == 422 and "run options" in str(data["error"])


def test_resume_refused_while_the_worker_is_alive(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    import os

    _srv, port = server
    _make_run(tmp_path, "run-l", [{"type": "session.start"}])
    runs = paths.state_dir(tmp_path) / "sessions" / "runs" / "run-l"
    (runs / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    status, data = _post(port, "/api/session/run-l/resume", {"text": ""})
    assert status == 422
    assert "still live" in str(data["error"])


def test_stop_after_turn_and_compact_drop_markers_on_a_live_run(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    import os

    _srv, port = server
    _make_run(tmp_path, "run-m", [{"type": "session.start"}])
    runs = paths.state_dir(tmp_path) / "sessions" / "runs" / "run-m"
    (runs / "manifest.json").write_text("{}")
    (runs / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    status, data = _post(port, "/api/session/run-m/stop", {"after_turn": True})
    assert status == 200 and data["ok"] is True
    assert "after its current turn" in str(data["message"])
    assert data["how"] == "after_turn"
    assert (runs / "stop.request").exists() and not (runs / "steer.answer").exists()
    status, data = _post(port, "/api/session/run-m/compact", {})
    assert status == 200 and data["ok"] is True
    assert (runs / "compact.request").exists()


def test_stop_now_lands_only_the_request_and_reports_the_run_stopped(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """The Stop now button posted a steer text; it is the one stop `agent6 stop` is.

    A run that answers (session.stop after the abort) reads "stopped".
    """
    _srv, port = server
    _make_run(tmp_path, "run-n", [{"type": "session.start"}])
    runs = paths.state_dir(tmp_path) / "sessions" / "runs" / "run-n"
    worker = subprocess.Popen(
        [sys.executable, "-c", _STOP_WORKER, str(runs)], start_new_session=True
    )
    process.write_worker_pid(runs, worker.pid)
    try:
        status, data = _post(port, "/api/session/run-n/stop", {})
        assert status == 200 and data["ok"] is True
        assert (data["message"], data["how"]) == ("run-n stopped", "stopped")
        assert not (runs / "steer.answer").exists()
        assert (runs / "stop.request").exists()
        worker.wait(timeout=3.0)
    finally:
        worker.kill()
        worker.wait()


def test_stop_refused_on_a_dead_run(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    _srv, port = server
    _make_run(tmp_path, "run-d", [{"type": "session.start"}, {"type": "session.stop"}])
    status, data = _post(port, "/api/session/run-d/stop", {})
    assert status == 422
    assert "nothing to stop" in str(data["error"])
    assert data["how"] == "not_live"


def test_stop_rejects_a_non_boolean_after_turn(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    _srv, port = server
    _make_run(tmp_path, "run-bad-stop", [{"type": "session.start"}])
    runs = paths.state_dir(tmp_path) / "sessions" / "runs" / "run-bad-stop"
    status, data = _post(port, "/api/session/run-bad-stop/stop", {"after_turn": "false"})
    assert status == 400
    assert "after_turn" in str(data["error"])
    assert not (runs / "stop.request").exists()


def test_a_child_stop_takes_only_a_child_of_its_session(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """The id comes from the request: it reaches no other session and no other session's child."""
    _srv, port = server
    run = stop_env.family(tmp_path)
    other = run.parent / "other"
    stop_env.queue(other, "other-p1-l1")
    for child in ("other-p1-l1", "other", "root", stop_env.GRANDCHILD, "../root-p1-l1", ""):
        status, data = _post(port, "/api/session/root/stop_child", {"child": child})
        assert (status, data["error"]) == (422, stop_env.refusal(child))
    status, data = _post(port, "/api/session/root/stop_child", {})
    assert status == 400 and "child" in str(data["error"])
    for session in (run, other):
        assert not ipc.read_background_stops(session) and ipc.read_stop_request(session) is None
    assert ipc.read_stop_request(run.parent / stop_env.GRANDCHILD) is None


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes through a read-only dir")
def test_stop_that_cannot_write_the_marker_is_refused(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """A stop-marker write that fails is a refusal, as compact's is."""
    _srv, port = server
    _make_run(tmp_path, "run-ro", [{"type": "session.start"}])
    runs = paths.state_dir(tmp_path) / "sessions" / "runs" / "run-ro"
    (runs / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    runs.chmod(0o555)
    try:
        status, data = _post(port, "/api/session/run-ro/stop", {"after_turn": True})
    finally:
        runs.chmod(0o700)
    assert status == 422 and "could not write the stop request" in str(data["error"])
    assert data["how"] == "failed"


def test_session_payload_names_the_ref_holding_the_commits(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """The Merge button gates on `commits_ref`: the branch while it exists, else the chain ref.

    Gated on `run_branch`, a `branch_per_run = false` run read "no branch to merge".
    """
    import subprocess

    from agent6.vcs.git import ref_read

    _srv, port = server
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=tmp_path, check=True)
    (tmp_path / "seed.txt").write_text("seed\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "seed"],
        cwd=tmp_path,
        check=True,
    )
    _make_run(tmp_path, "run-chain", [{"type": "session.start", "mode": "run"}])
    runs = paths.state_dir(tmp_path) / "sessions" / "runs" / "run-chain"
    (runs / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "run-chain",
                "mode": "run",
                "run_branch": None,
                "base_branch": "main",
            }
        ),
        encoding="utf-8",
    )
    status, body, _ = _get(port, "/api/session/run-chain")
    assert status == 200 and "commits_ref" not in json.loads(body)  # nothing committed yet
    chain = ref_read.chain_ref_for("run-chain")
    subprocess.run(["git", "update-ref", chain, "HEAD"], cwd=tmp_path, check=True)
    status, body, _ = _get(port, "/api/session/run-chain")
    assert status == 200 and json.loads(body)["commits_ref"] == chain


def test_run_conversation_endpoint(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    _srv, port = server
    _make_run(
        tmp_path,
        "run-c",
        [
            {"type": "session.start", "mode": "run", "user_task": "task c"},
            {"type": "tool.call", "name": "read_file", "args_preview": {"path": "a.py"}},
            {"type": "tool.result", "name": "read_file", "ok": True, "summary": "12 bytes"},
            {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
        ],
    )
    status, body, _ = _get(port, "/api/session/run-c/conversation")
    assert status == 200
    payload = json.loads(body)
    assert set(payload) == {"items", "operator_inputs"}
    kinds = [it["kind"] for it in payload["items"]]
    assert kinds == ["task", "tool", "done"]
    assert payload["items"][0]["lines"] == [[["● task c", "task"]]]
    tool = payload["items"][1]
    flat = "".join(text for line in tool["lines"] for text, _style in line)
    assert "read_file" in flat and "12 bytes" in flat


def test_recent_conversation_includes_the_unfinished_reply_without_replaying_the_log(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """The inline child view needs the tail before a model result closes the turn."""
    from tests.web import session_logs

    child = session_logs.write_run(
        tmp_path,
        "live-child",
        [{"type": "model.result", "text": f"Checking row {i}"} for i in range(15)]
        + [
            {"type": "model.call", "actor": "worker", "model": "reader"},
            {"type": "model.text_delta", "text": "Still checking"},
        ],
        live=True,
    )
    status, body, _ = _get(server[1], f"/api/session/{child.name}/conversation?recent=1")
    assert status == 200
    recent = json.loads(body)
    assert recent["live"]
    assert "Checking row 0" not in recent["text"]
    assert recent["text"].endswith("Checking row 14\nStill checking")


def test_config_endpoint(server: tuple[web_server.WebServer, int]) -> None:
    _srv, port = server
    status, body, _ = _get(port, "/api/config")
    assert status == 200
    cfg = json.loads(body)
    # A per-leaf view keyed by dotted key, each carrying provenance.
    assert any(k.startswith("sandbox.") for k in cfg)
    sample = next(iter(cfg.values()))
    assert {"value", "effective", "default", "source", "modified"} <= set(sample)


def test_the_config_page_names_config_fix_for_a_config_that_does_not_load(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The config page's read and its save answered 500 with the bare validation error."""
    _srv, port = server
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    config = paths.global_config_path()
    config.parent.mkdir(parents=True)
    config.write_text("[git]\nrun_repo_drivers = 3\n", encoding="utf-8")
    hint = (
        "Config is invalid, so it can't be {}. Run `agent6 config fix` in a terminal"
        " to drop invalid entries, then try again.\nConfig validation failed:"
    )
    status, body, _ = _get(port, "/api/config")
    assert status == 422
    error = json.loads(body)["error"]
    assert error.startswith(hint.format("opened"))
    assert "git.run_repo_drivers: Input should be a valid boolean" in error
    status, data = _post(port, "/api/config", {"key": "git.run_repo_drivers", "value": "true"})
    assert (status, data["ok"]) == (422, False)
    assert str(data["error"]).startswith(hint.format("saved"))


def test_config_endpoint_sets_typed_values_and_unsets_to_the_next_layer(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _srv, port = server
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))

    status, data = _post(
        port,
        "/api/config",
        {"key": "git.commit.name", "value": json.dumps("true")},
    )
    assert status == 200 and data["ok"] is True
    status, data = _post(
        port,
        "/api/config",
        {"key": "sandbox.run_commands", "value": "deny"},
    )
    assert status == 200 and data["ok"] is True
    status, body, _ = _get(port, "/api/config")
    config = json.loads(body)
    assert config["git.commit.name"]["value"] == "true"
    assert config["sandbox.run_commands"]["value"] == "deny"
    assert config["git.commit.name"]["source"] == "global"

    status, data = _post(
        port,
        "/api/config",
        {"key": "git.commit.name", "unset": True},
    )
    assert status == 200 and data["ok"] is True
    status, body, _ = _get(port, "/api/config")
    assert json.loads(body)["git.commit.name"]["source"] == "default"


@pytest.mark.parametrize("entry_form", [False, True])
def test_quoted_skill_config_route_round_trip(
    server: tuple[web_server.WebServer, int], *, entry_form: bool
) -> None:
    """Web writes preserve a dotted skill name in the key and the entry metadata."""
    _srv, port = server
    key = 'skills.state."org.some.skill"'
    route = "/api/config/entry" if entry_form else "/api/config"
    request: dict[str, object] = (
        {"table": "skills.state", "name": "org.some.skill", "fields": {"state": "always"}}
        if entry_form
        else {"key": key, "value": "always"}
    )
    status, data = _post(port, route, request)
    assert status == 200 and data["ok"] is True, data
    status, body, _ = _get(port, "/api/config")
    assert status == 200
    setting = json.loads(body)[key]
    assert setting["value"] == "always"
    assert setting["entry"] == {
        "table": "skills.state",
        "name": "org.some.skill",
        "source": "global",
    }
    route = "/api/config/entry/remove" if entry_form else "/api/config"
    request = (
        {"table": "skills.state", "name": "org.some.skill", "repo": False, "preset": ""}
        if entry_form
        else {"key": key, "unset": True}
    )
    status, data = _post(port, route, request)
    assert status == 200 and data["ok"] is True, data
    _, body, _ = _get(port, "/api/config")
    assert key not in json.loads(body)
    assert not io.read_toml_file(paths.global_config_path()).get("skills", {}).get("state", {})


@pytest.mark.parametrize("answer", ["yes", "deny-unlisted"])
def test_approve_writes_answer_file(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path, answer: str
) -> None:
    _srv, port = server
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "appr-run"
    session_dir.mkdir(parents=True)
    (session_dir / "logs.jsonl").write_text(
        '{"type":"approval.prompt","id":"p1","prompt":"Allow it?"}\n', encoding="utf-8"
    )
    # a prompt is answerable only while live
    process.write_worker_pid(session_dir, os.getpid())
    # The watching browser's own claim; without one the answer would reach nobody.
    process.register_frontend(session_dir, os.getpid())
    status, body = _post(port, "/api/session/appr-run/approve", {"id": "p1", "answer": answer})
    assert status == 200
    assert body["ok"] is True
    assert (session_dir / "approvals" / "p1.answer").read_text(encoding="utf-8") == answer


def _run_asking_one_question(tmp_path: pathlib.Path, session_id: str) -> pathlib.Path:
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / session_id
    session_dir.mkdir(parents=True)
    events = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "question.prompt", "id": "q1", "questions": [{"question": "Which one?"}]},
    ]
    (session_dir / "logs.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
    )
    # a prompt is answerable only while live
    process.write_worker_pid(session_dir, os.getpid())
    # The watching browser's own claim; without one the answer would reach nobody.
    process.register_frontend(session_dir, os.getpid())
    return session_dir


def test_answer_writes_question_file(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    _srv, port = server
    session_dir = _run_asking_one_question(tmp_path, "q-run")
    status, body = _post(port, "/api/session/q-run/answer", {"id": "q1", "answers": ["option B"]})
    assert status == 200 and body["ok"] is True
    assert (session_dir / "questions" / "q1.answer").read_text(encoding="utf-8") == json.dumps(
        ["option B"]
    )


def test_answer_refuses_a_list_that_does_not_match_the_prompt(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """An answer list is checked against the prompt before its file is written.

    The asking side raises on a mismatch after consuming the file, losing the operator's answers.
    """
    _srv, port = server
    session_dir = _run_asking_one_question(tmp_path, "q-run2")
    status, body = _post(
        port, "/api/session/q-run2/answer", {"id": "q1", "answers": ["a", "b", "c"]}
    )
    assert status == 422 and body["ok"] is False
    assert "1 question" in str(body["error"])
    assert not (session_dir / "questions" / "q1.answer").exists()


def test_a_draft_round_trips_and_send_removes_it(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """The draft route saves and reads a set's draft; the answer route's Send removes it."""
    _srv, port = server
    session_dir = _run_asking_one_question(tmp_path, "draft-run")
    draft_file = session_dir / "questions" / "q1.draft"
    status, body = _post(port, "/api/session/draft-run/draft", {"id": "q1", "draft": ["half"]})
    assert (status, body) == (200, {"ok": True, "message": "draft saved"})
    assert json.loads(draft_file.read_text(encoding="utf-8")) == ["half"]
    status, raw, _ = _get(port, "/api/session/draft-run/draft?id=q1")
    assert (status, json.loads(raw)) == (200, {"draft": ["half"]})
    assert not (session_dir / "questions" / "q1.answer").exists()
    status, body = _post(port, "/api/session/draft-run/answer", {"id": "q1", "answers": ["full"]})
    assert status == 200 and body["ok"] is True
    assert not draft_file.exists()
    _status, raw, _ = _get(port, "/api/session/draft-run/draft?id=q1")
    assert json.loads(raw) == {"draft": None}
    status, body = _post(port, "/api/session/draft-run/draft", {"id": "q1", "draft": ["late"]})
    assert (status, body["error"]) == (422, "already answered from another surface")
    assert not draft_file.exists()


def test_a_draft_with_a_lone_surrogate_saves_as_its_answer_would(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """The draft's length check refused a lone surrogate the answer route takes as U+FFFD."""
    _srv, port = server
    _run_asking_one_question(tmp_path, "draft-run3")
    status, body = _post(port, "/api/session/draft-run3/draft", {"id": "q1", "draft": ["a \ud800"]})
    assert (status, body) == (200, {"ok": True, "message": "draft saved"})
    _status, raw, _ = _get(port, "/api/session/draft-run3/draft?id=q1")
    assert json.loads(raw) == {"draft": ["a \ufffd"]}


def test_a_draft_is_refused_where_an_answer_is(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """A draft takes the answer route's checks: its sign-in, a known set, one entry per question."""
    import http.client

    _srv, port = server
    session_dir = _run_asking_one_question(tmp_path, "draft-run2")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request(
            "POST",
            "/api/session/draft-run2/draft",
            json.dumps({"id": "q1", "draft": ["x"]}),
            {"Content-Type": "application/json"},
        )
        assert conn.getresponse().status == 401
    finally:
        conn.close()
    route = "/api/session/draft-run2/draft"
    status, body = _post(port, route, {"id": "q1", "draft": ["a", "b"]})
    assert (status, body["error"]) == (422, "that prompt has 1 question")
    status, body = _post(port, route, {"id": "q9", "draft": ["a"]})
    assert (status, body["error"]) == (422, "that question is no longer open")
    assert _post(port, route, {"id": "q1", "draft": "x"})[0] == 400
    assert not (session_dir / "questions").exists()


def test_a_draft_takes_what_a_send_takes(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """A draft entry past a question's 2,000 characters saves, as the same answer would send.

    The draft route capped an entry at 2,000 characters, so a long answer typed in the form was
    refused as a draft yet sent.
    """
    _srv, port = server
    session_dir = _run_asking_one_question(tmp_path, "draft-run3")
    long = "x" * 5_000
    status, body = _post(port, "/api/session/draft-run3/draft", {"id": "q1", "draft": [long]})
    assert (status, body["ok"]) == (200, True), body
    draft = json.loads((session_dir / "questions" / "q1.draft").read_text(encoding="utf-8"))
    assert draft == [long]


def test_steer_writes_answer_and_request(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    _srv, port = server
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "steer-run"
    session_dir.mkdir(parents=True)
    (session_dir / "logs.jsonl").write_text("", encoding="utf-8")
    (session_dir / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    status, body = _post(port, "/api/session/steer-run/steer", {"text": "focus on tests"})
    assert status == 200 and body["ok"] is True
    assert (session_dir / "steer.answer").read_text(encoding="utf-8") == "focus on tests"
    assert (session_dir / "steer.request").exists()


def test_steer_refused_on_a_dead_run(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """Steering a crashed run is refused, as stop and compact are.

    It folds as unfinished, so the composer offers steer for a marker nothing will read.
    """
    _srv, port = server
    _make_run(tmp_path, "run-sd", [{"type": "session.start"}, {"type": "session.stop"}])
    status, data = _post(port, "/api/session/run-sd/steer", {"text": "abort"})
    assert status == 422
    assert "not live" in str(data["error"])
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "run-sd"
    assert not (session_dir / "steer.answer").exists()
    assert not (session_dir / "steer.request").exists()


def test_approve_id_traversal_is_contained(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    # A malicious answer id must not escape the run's approvals/ dir.
    _srv, port = server
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "trav-run"
    session_dir.mkdir(parents=True)
    (session_dir / "logs.jsonl").write_text(
        '{"type":"approval.prompt","id":"p1","prompt":"Allow it?"}\n', encoding="utf-8"
    )
    # a prompt is answerable only while live
    process.write_worker_pid(session_dir, os.getpid())
    # The watching browser's own claim; without one the answer would reach nobody.
    process.register_frontend(session_dir, os.getpid())
    escape = tmp_path / "pwned.answer"
    status, _ = _post(
        port, "/api/session/trav-run/approve", {"id": "../../../../pwned", "answer": "yes"}
    )
    assert status != 200
    assert not escape.exists()
    # a normal id still works
    ok_status, ok_body = _post(port, "/api/session/trav-run/approve", {"id": "p1", "answer": "yes"})
    assert ok_status == 200 and ok_body["ok"] is True


def _make_machine_with_state(
    cwd: pathlib.Path, name: str, seq_state: str, *, running: bool = False
) -> tuple[pathlib.Path, pathlib.Path]:
    """A machine instance dir + one per-state agent-log dir.

    Returns (instance, state). ``running`` records this test process as the machine's worker, so
    steer (which refuses a machine no state is executing under) is offered.
    """
    inst = paths.state_dir(cwd) / "machines" / name
    inst.mkdir(parents=True)
    (inst / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    (inst / "journal.jsonl").write_text("", encoding="utf-8")
    state = inst / "states" / seq_state
    state.mkdir(parents=True)
    (state / "logs.jsonl").write_text(
        '{"type":"session.start","mode":"run","user_task":"t"}\n'
        '{"type":"approval.prompt","id":"approval-1","prompt":"Allow it?"}\n'
        '{"type":"question.prompt","id":"question-1",'
        '"questions":[{"question":"Continue?"}]}\n',
        encoding="utf-8",
    )
    if running:
        process.write_worker_pid(inst, os.getpid())
        process.write_worker_pid(state, os.getpid())
    return inst, state


def test_machine_poke_writes_signal(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    _srv, port = server
    inst, _ = _make_machine_with_state(tmp_path, "pokable", "0000-review")
    machine_journal.MachineJournal(inst).write_pending_wait(
        machine_journal.PendingWait(state="route", wake_epoch=None)
    )
    status, body = _post(port, "/api/machine/pokable/poke", {"message": "reload"})
    assert status == 200 and body["ok"] is True
    assert json.loads((inst / "signal").read_text(encoding="utf-8")) == "reload"


def test_machine_poke_json_data_payload(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    _srv, port = server
    inst, _ = _make_machine_with_state(tmp_path, "datapoke", "0000-review")
    machine_journal.MachineJournal(inst).write_pending_wait(
        machine_journal.PendingWait(state="route", wake_epoch=None)
    )
    status, body = _post(port, "/api/machine/datapoke/poke", {"data": {"cmd": "go", "n": 2}})
    assert status == 200 and body["ok"] is True
    assert json.loads((inst / "signal").read_text(encoding="utf-8")) == {"cmd": "go", "n": 2}


def test_machine_approve_and_steer_target_per_state_dir(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    _srv, port = server
    _inst, state = _make_machine_with_state(tmp_path, "acter", "0001-work", running=True)
    _post(port, "/api/machine/acter/approve", {"id": "approval-1", "answer": "no"})
    assert (state / "approvals" / "approval-1.answer").read_text(encoding="utf-8") == "no"
    _post(port, "/api/machine/acter/steer", {"text": "focus"})
    assert (state / "steer.answer").read_text(encoding="utf-8") == "focus"
    assert (state / "steer.request").exists()


def test_machine_answer_id_traversal_is_contained(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    _srv, port = server
    # running=True so the liveness gate passes and only the id-component check can refuse.
    _inst, _state = _make_machine_with_state(tmp_path, "travm", "0000-review", running=True)
    escape = tmp_path / "pwned.answer"
    status, _ = _post(port, "/api/machine/travm/answer", {"id": "../../pwned", "answers": ["x"]})
    assert status != 200
    assert not escape.exists()


def test_pwa_assets_served(server: tuple[web_server.WebServer, int]) -> None:
    _srv, port = server
    st, body, ctype = _get(port, "/manifest.webmanifest")
    assert st == 200 and "manifest" in ctype
    assert json.loads(body)["name"] == "agent6"
    assert _get(port, "/service_worker.js")[0] == 200
    assert _get(port, "/icon.svg")[0] == 200


def test_favicon_matches_the_docs_asset(server: tuple[web_server.WebServer, int]) -> None:
    # The favicon is docs/assets/favicon.svg verbatim; the padded /icon.svg tile is for the PWA.
    _srv, port = server
    st, body, ctype = _get(port, "/favicon.svg")
    assert st == 200 and "svg" in ctype
    docs_svg = pathlib.Path(__file__).parents[2] / "docs" / "assets" / "favicon.svg"
    assert body == docs_svg.read_bytes()


def test_run_id_traversal_is_404(server: tuple[web_server.WebServer, int]) -> None:
    _srv, port = server
    status, _body, _ = _get(port, "/api/session/..")
    assert status == 404


def test_extra_api_path_segments_are_404(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    _srv, port = server
    _make_run(tmp_path, "seg-run", [{"type": "session.start", "user_task": "x"}])
    machine = paths.state_dir(tmp_path) / "machines" / "tiny"
    machine.mkdir(parents=True)
    (machine / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    draft = paths.state_dir(tmp_path) / "sessions" / "machines" / "drafty"
    draft.mkdir(parents=True)
    (draft / "logs.jsonl").write_text('{"type": "session.start"}\n', encoding="utf-8")

    assert _get(port, "/api/session/seg-run/events/extra")[0] == 404
    assert _get(port, "/api/machine/tiny/events/extra")[0] == 404
    assert _get(port, "/api/draft/drafty/events/extra")[0] == 404


def test_draft_snapshot_folds_the_draft_log(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    # A machine-create draft is watched through the run endpoints.
    _srv, port = server
    draft = paths.state_dir(tmp_path) / "sessions" / "machines" / "brave-otter"
    draft.mkdir(parents=True)
    (draft / "logs.jsonl").write_text(
        '{"type": "session.start", "user_task": "author a fixer machine"}\n', encoding="utf-8"
    )
    status, body, _ = _get(port, "/api/draft/brave-otter")
    assert status == 200
    assert json.loads(body)["task"] == "author a fixer machine"
    # traversal rejected
    assert _get(port, "/api/draft/..")[0] == 404


def test_web_refuses_non_loopback_host_without_optin(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # `--host 0.0.0.0` must be refused before binding unless opted in.
    monkeypatch.chdir(tmp_path)
    assert cli_entry.main(["web", "--host", "0.0.0.0"]) == 2
    assert "binding non-loopback host '0.0.0.0' requires opt-in" in capsys.readouterr().err


def test_new_work_empty_task_rejected(server: tuple[web_server.WebServer, int]) -> None:
    _srv, port = server
    status, body = _post(port, "/api/session/new", {"mode": "run", "task": "   "})
    assert status == 422
    assert body["ok"] is False


def test_machine_run_rejects_unknown_file(server: tuple[web_server.WebServer, int]) -> None:
    _srv, port = server
    status, body = _post(port, "/api/machine/run", {"file": "/etc/passwd"})
    assert status == 422
    assert "unknown machine file" in str(body["error"])


def test_bad_post_body_is_400_with_the_field_named(
    server: tuple[web_server.WebServer, int],
) -> None:
    """A validation failure toasts one human line per failed field, not pydantic's error list."""
    _srv, port = server
    status, body = _post(port, "/api/session/new", {"mode": "run"})
    assert (status, body["error"]) == (400, "task: Field required")
    # extra="forbid": an unknown field fails validation loudly.
    status, body = _post(port, "/api/session/new", {"mode": "run", "task": "x", "bogus": 1})
    assert (status, body["error"]) == (400, "bogus: unknown key")


def test_a_post_on_an_unknown_session_or_machine_is_404_like_its_get(
    server: tuple[web_server.WebServer, int],
) -> None:
    """A verb on an unknown session answers 404, as the GET of the same id does."""
    _srv, port = server
    status, body = _post(port, "/api/session/nope/steer", {"text": "x"})
    assert (status, body["error"]) == (404, "no session 'nope'")
    status, body = _post(port, "/api/session/nope/stop", {})
    assert (status, body["error"]) == (404, "no session 'nope'")
    status, body = _post(port, "/api/machine/nope/stop", {})
    assert (status, body["error"]) == (404, "no machine 'nope'")


def test_two_posts_on_one_connection_stay_framed(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """Every verb drains its body, or the unread `{}` is parsed as the next request line.

    A second POST on the same keep-alive connection answered 501 and closed.
    """
    _srv, port = server
    _make_machine_with_state(tmp_path, "stoppable", "0000-review", running=True)
    conn = signin.SignedIn(port, timeout=10)
    try:
        for _ in range(2):
            conn.request(
                "POST",
                "/api/machine/stoppable/stop",
                json.dumps({}).encode(),
                {"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            body = json.loads(resp.read())
            assert (resp.status, body["ok"]) == (200, True), body
    finally:
        conn.close()


def _read_until(
    resp: Any, cond: Callable[[dict[str, object]], bool], *, deadline_s: float = 10.0
) -> dict[str, object]:
    """Read SSE data frames until *cond*(snapshot) is true; return that snapshot.

    The stream does not close on a finished run (a resume keeps painting into it), so tests read to
    a condition, never to EOF.
    """
    buf = b""
    deadline = time.monotonic() + deadline_s
    while time.monotonic() < deadline:
        chunk = resp.read1(4096)
        if not chunk:
            break
        buf += chunk
        *complete, buf = buf.split(b"\n\n")
        for f in complete:
            if not f.startswith(b"data:"):
                continue
            snap = json.loads(f[len(b"data:") :].strip())
            if cond(snap):
                return snap
    raise AssertionError("no SSE frame matched before the deadline")


def test_sse_run_streams_snapshot(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    _srv, port = server
    _make_run(
        tmp_path,
        "stream-run",
        [
            {"type": "session.start", "user_task": "streamed"},
            {"type": "session.stop", "verification": "passed"},
        ],
    )
    conn = signin.SignedIn(port, timeout=10)
    try:
        conn.request("GET", "/api/session/stream-run/events")
        resp = conn.getresponse()
        assert resp.status == 200
        assert "text/event-stream" in resp.getheader("Content-Type", "")
        snap = _read_until(resp, lambda s: s.get("finished") is True)
        assert snap["task"] == "streamed"
    finally:
        conn.close()


def test_sse_run_emits_the_last_delta_of_a_burst(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A delta inside the coalescing window is deferred, not skipped.

    Skipped, the last delta of a burst reached the page only with the next event.
    """
    from agent6.ui.web import sse

    monkeypatch.setattr(sse, "DELTA_COALESCE_S", 2.0)
    _srv, port = server
    _make_run(
        tmp_path,
        "delta-run",
        [
            {"type": "session.start", "user_task": "stream"},
            {"type": "model.call", "actor": "worker", "model": "model"},
        ],
    )
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "delta-run"
    process.write_worker_pid(session_dir, os.getpid())
    conn = signin.SignedIn(port, timeout=5)
    try:
        conn.request("GET", "/api/session/delta-run/events")
        resp = conn.getresponse()
        _read_until(resp, lambda s: s.get("log_count") == 2)
        with (session_dir / "logs.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"type": "model.text_delta", "text": "done"}) + "\n")
        snap = _read_until(
            resp,
            lambda s: (
                cast(dict[str, object], s.get("last_model_call", {})).get("streamed_text") == "done"
            ),
            deadline_s=4.0,
        )
        assert snap["log_count"] == 2  # streaming deltas stay out of the audit log
    finally:
        conn.close()


def test_an_action_on_a_session_that_is_not_live_names_resume(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """The refusal said "not live" and left the operator to guess the way on."""
    _srv, port = server
    _make_run(
        tmp_path,
        "done-run",
        [{"type": "session.start"}, {"type": "session.stop", "reason": "finish_session"}],
    )
    status, data = _post(port, "/api/session/done-run/steer", {"text": "more"})
    assert status == 422
    assert "not live" in str(data["error"]) and "resume" in str(data["error"])


def test_sse_run_stream_survives_a_finish_and_follows_the_resumed_execution(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """The stream stays open across a finish and paints an execution resumed elsewhere.

    Closing on `finished` froze the page on "stopped" while the hub said "running".
    """
    _srv, port = server
    _make_run(
        tmp_path,
        "resume-run",
        [
            {"type": "session.start", "user_task": "execution one"},
            {"type": "session.stop", "verification": "passed"},
        ],
    )
    logs = paths.state_dir(tmp_path) / "sessions" / "runs" / "resume-run" / "logs.jsonl"
    conn = signin.SignedIn(port, timeout=10)
    try:
        conn.request("GET", "/api/session/resume-run/events")
        resp = conn.getresponse()
        _read_until(resp, lambda s: s.get("finished") is True)
        # A resume (from the CLI, say) appends to the same log.
        with logs.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"type": "session.resume", "ts": time.time()}) + "\n")
            fh.write(
                json.dumps(
                    {"type": "model.call", "actor": "worker", "model": "m", "ts": time.time()}
                )
                + "\n"
            )
        snap = _read_until(resp, lambda s: s.get("finished") is False)
        assert snap["task"] == "execution one"
        # The frame carries a server-computed idle age, so the browser needs no clock agreement.
        age = snap["last_event_age_s"]
        assert isinstance(age, (int, float)) and 0 <= age < 60
    finally:
        conn.close()


def test_sse_run_frame_carries_the_compare_outcome(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """The SSE frame carries the manifest's compare block, since the run view paints from it.

    Branch facts and compare share one manifest_header helper, so the two endpoints cannot drift.
    """
    _srv, port = server
    _make_run(
        tmp_path,
        "cmp-run",
        [
            {"type": "session.start", "user_task": "x"},
            {"type": "session.stop", "verification": "passed"},
        ],
    )
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "cmp-run"
    (session_dir / "manifest.json").write_text(
        json.dumps({"placement": {"rank": 1, "of": 2, "winner": True, "group": "fan"}}),
        encoding="utf-8",
    )
    owner = session_dir.parent / "fan"
    owner.mkdir()
    (owner / "manifest.json").write_text(
        json.dumps(
            {
                "comparison": {
                    "group": "fan",
                    "ranked_by": "judge",
                    "rationale": "covers the edge case",
                }
            }
        ),
        encoding="utf-8",
    )
    conn = signin.SignedIn(port, timeout=10)
    try:
        conn.request("GET", "/api/session/cmp-run/events")
        resp = conn.getresponse()
        snap = _read_until(resp, lambda s: s.get("finished") is True)
        compare = cast("dict[str, Any]", snap["placement"])
        assert compare["winner"] is True and compare["rank"] == 1
        group_record = cast("dict[str, Any]", snap["comparison"])
        assert group_record["rationale"] == "covers the edge case"
    finally:
        conn.close()


# --- a corrupt journal degrades, never 500s / kills the stream ---------------


def _corrupt_journal(inst: pathlib.Path) -> None:
    (inst / "journal.jsonl").write_text('{"type": "commit", "bogus": true}\n', encoding="utf-8")


def test_corrupt_journal_hub_shows_unreadable(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    # One corrupt journal line does not 500 the landing page; the entry lists as unreadable.
    _srv, port = server
    inst, _ = _make_machine_with_state(tmp_path, "sick", "0000-review")
    _corrupt_journal(inst)
    _make_run(tmp_path, "healthy-run", [{"type": "session.start", "user_task": "x"}])
    status, body, _ = _get(port, "/api/hub")
    assert status == 200
    hub = json.loads(body)
    (entry,) = [m for m in hub["machines"] if m["name"] == "sick"]
    assert entry["status"] == "unreadable"


def test_hub_parked_instance_reads_waiting(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    # A parked --exit-on-wait instance reads "waiting" on the hub, never busy.
    _srv, port = server
    inst, _ = _make_machine_with_state(tmp_path, "parked", "0000-poll")
    machine_journal.MachineJournal(inst).write_pending_wait(
        machine_journal.PendingWait(state="route", wake_epoch=None)
    )
    status, body, _ = _get(port, "/api/hub")
    assert status == 200
    (entry,) = [m for m in json.loads(body)["machines"] if m["name"] == "parked"]
    assert entry["status"] == "waiting"


def test_corrupt_journal_machine_snapshot_is_422(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    _srv, port = server
    inst, _ = _make_machine_with_state(tmp_path, "sick2", "0000-review")
    _corrupt_journal(inst)
    status, body, _ = _get(port, "/api/machine/sick2")
    assert status == 422
    assert "corrupt journal" in json.loads(body)["error"]


def test_corrupt_journal_machine_sse_sends_error_frame(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    # The stream emits an in-band error frame and closes, never a second HTTP status line.
    _srv, port = server
    inst, _ = _make_machine_with_state(tmp_path, "sick3", "0000-review")
    _corrupt_journal(inst)
    conn = signin.SignedIn(port, timeout=10)
    try:
        conn.request("GET", "/api/machine/sick3/events")
        resp = conn.getresponse()
        assert resp.status == 200
        seen = resp.read()  # stream closes after the error frame
        frames = [f for f in seen.split(b"\n\n") if f.startswith(b"data:")]
        assert len(frames) == 1
        assert "corrupt journal" in json.loads(frames[0][len(b"data:") :].strip())["error"]
        assert b"HTTP/1" not in seen  # no second status line inside the stream
    finally:
        conn.close()


# --- SSE catch-up folds history into one frame --------------------------------


def test_sse_run_catchup_folds_history_into_few_frames(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    # The backlog folds into one snapshot, not one frame per event (13 MB on a 502-event run).
    _srv, port = server
    events: list[dict[str, object]] = [{"type": "session.start", "user_task": "big"}]
    for i in range(150):
        events.append({"type": "tool.call", "name": f"t{i}", "args_preview": {}})
        events.append({"type": "tool.result", "name": f"t{i}", "ok": True, "summary": "ok"})
    events.append({"type": "session.stop", "verification": "passed"})
    _make_run(tmp_path, "big-run", events)
    conn = signin.SignedIn(port, timeout=10)
    try:
        conn.request("GET", "/api/session/big-run/events")
        resp = conn.getresponse()
        assert resp.status == 200
        seen_frames = 0

        def _caught_up(s: dict[str, object]) -> bool:
            nonlocal seen_frames
            seen_frames += 1
            return s.get("finished") is True and s.get("log_count") == len(events)

        _read_until(resp, _caught_up)
        assert seen_frames <= 5  # was ~1 per historical event
    finally:
        conn.close()


def test_the_first_stream_frame_folds_the_whole_log(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first frame folds the log as it stands at connect, however slowly the tailer reads.

    A tailer that fell behind on a loaded machine sent a frame folded from the log's first
    line: the page painted a finished run as dead until the next frame.
    """
    from agent6.ui.web import sse

    tail_events = viewmodel_tail.tail_events

    def slow(*args: Any, **kwargs: Any) -> Iterator[dict[str, Any]]:
        for i, event in enumerate(tail_events(*args, **kwargs)):
            yield event
            if i == 0:
                time.sleep(0.3)  # a reader preempted after its first event

    monkeypatch.setattr(viewmodel_tail, "tail_events", slow)
    events: list[dict[str, object]] = [{"type": "session.start", "user_task": "t"}]
    for i in range(20):
        events.append({"type": "tool.call", "name": f"t{i}", "args_preview": {}})
        events.append({"type": "tool.result", "name": f"t{i}", "ok": True, "summary": "ok"})
    events.append({"type": "session.stop", "verification": "passed"})
    _make_run(tmp_path, "slow-tail", events)
    frames: list[dict[str, Any]] = []

    def send(payload: Any) -> bool:
        frames.append(cast(dict[str, Any], payload))
        return False  # one frame, then the client leaves

    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "slow-tail"
    sse.stream_session(sse.SseChannel(send=send, ping=lambda: False), session_dir, repo=tmp_path)

    assert (frames[0]["log_count"], frames[0]["finished"]) == (len(events), True)


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_sse_run_closes_even_if_tailer_dies(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The tail thread always enqueues its None sentinel, so a raise there closes the stream.

    tail_events = viewmodel_tail.tail_events

    def _boom(*args: Any, **kwargs: Any) -> Iterator[dict[str, Any]]:
        if kwargs.get("follow"):  # the thread's tail, after the first frame's read
            raise RuntimeError("tailer died")
        return tail_events(*args, **kwargs)

    monkeypatch.setattr(viewmodel_tail, "tail_events", _boom)
    _srv, port = server
    _make_run(tmp_path, "dead-tail", [{"type": "session.start", "user_task": "x"}])
    conn = signin.SignedIn(port, timeout=5)
    try:
        conn.request("GET", "/api/session/dead-tail/events")
        resp = conn.getresponse()
        assert resp.status == 200
        seen = resp.read()  # must reach EOF, not time out
        frames = [f for f in seen.split(b"\n\n") if f.startswith(b"data:")]
        assert len(frames) == 1  # the first frame; the dead tail adds nothing to fold
    finally:
        conn.close()


def test_sse_run_dead_worker_frame_is_terminal(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run whose worker died without a session.stop closes its stream with a terminal frame.

    The frame carries `stream_dead=True` and `status_label="dead"`; `finished` stays False, so
    the client closes on either signal and never reconnects forever over a dead run.
    """
    from agent6.ui.web import sse

    monkeypatch.setattr(sse, "SESSION_POLL_S", 0.2)
    _make_run(
        tmp_path,
        "dead-worker",
        [{"type": "session.start", "user_task": "x"}, {"type": "model.call", "actor": "worker"}],
    )
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "dead-worker"
    (session_dir / "worker.pid").write_text("999999999", encoding="utf-8")
    _srv, port = server
    conn = signin.SignedIn(port, timeout=5)
    try:
        conn.request("GET", "/api/session/dead-worker/events")
        resp = conn.getresponse()
        assert resp.status == 200
        seen = resp.read()  # must reach EOF (the close sticks), not hang
    finally:
        conn.close()
    frames = [f for f in seen.split(b"\n\n") if f.startswith(b"data:")]
    last = json.loads(frames[-1][len(b"data:") :])
    assert last["stream_dead"] is True
    assert last["finished"] is False  # the fold truth is not overwritten
    assert last["status"] == "dead" and last["status_level"] == "error"
    assert last["status_label"] == "dead"


def test_sse_run_pidless_dead_frame_is_terminal(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A crashed run that never recorded worker.pid closes its stream on the same frame.

    A started run with no worker and no end reads dead even without a pid file.
    """
    from agent6.ui.web import sse

    monkeypatch.setattr(sse, "SESSION_POLL_S", 0.2)
    _make_run(
        tmp_path,
        "pidless-dead",
        [{"type": "session.start", "user_task": "x"}, {"type": "model.call", "actor": "worker"}],
    )
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "pidless-dead"
    assert not (session_dir / "worker.pid").exists()
    old = 1_000_000_000.0
    os.utime(session_dir / "logs.jsonl", (old, old))
    _srv, port = server
    conn = signin.SignedIn(port, timeout=1)
    seen = b""
    eof = False
    try:
        conn.request("GET", "/api/session/pidless-dead/events")
        resp = conn.getresponse()
        assert resp.status == 200
        # Bounded read: the buggy stream keeps heartbeating, so a plain read() would hang on pings.
        import time

        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            try:
                chunk = resp.read1(65536)
            except TimeoutError:
                continue
            if chunk == b"":
                eof = True  # the close stuck
                break
            seen += chunk
    finally:
        conn.close()
    assert eof, "stream never closed for a pid-less dead run"
    frames = [f for f in seen.split(b"\n\n") if f.startswith(b"data:")]
    last = json.loads(frames[-1][len(b"data:") :])
    assert last["stream_dead"] is True
    assert last["finished"] is False  # the fold truth is not overwritten
    assert last["status_label"] == "dead"


def test_sse_run_created_frame_is_terminal(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `created` run that reached its end without a session.stop closes its stream.

    The close asks died_without_end, and the terminal frame keeps the truthful label.
    """
    from agent6.ui.web import sse

    monkeypatch.setattr(sse, "SESSION_POLL_S", 0.2)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "created-run"
    session_dir.mkdir(parents=True)
    (session_dir / "logs.jsonl").write_text("", encoding="utf-8")  # no events, no pid
    _srv, port = server
    conn = signin.SignedIn(port, timeout=1)
    seen = b""
    eof = False
    try:
        conn.request("GET", "/api/session/created-run/events")
        resp = conn.getresponse()
        assert resp.status == 200
        import time

        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            try:
                chunk = resp.read1(65536)
            except TimeoutError:
                continue
            if chunk == b"":
                eof = True
                break
            seen += chunk
    finally:
        conn.close()
    assert eof, "stream never closed for a created run"
    frames = [f for f in seen.split(b"\n\n") if f.startswith(b"data:")]
    last = json.loads(frames[-1][len(b"data:") :])
    assert last["stream_dead"] is True
    assert last["finished"] is False  # created, never started: not "finished"
    assert last["status_label"] == "created"
    assert last["live"] is False


def test_sse_run_parked_keeps_streaming(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parked run's stream stays open: a resumed submission logs into this same stream."""
    from agent6.ui.web import sse

    monkeypatch.setattr(sse, "SESSION_POLL_S", 0.2)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "parked-run"
    session_dir.mkdir(parents=True)
    (session_dir / "logs.jsonl").write_text("", encoding="utf-8")
    (session_dir / "manifest.json").write_text(
        json.dumps({"mode": "run", "user_task": "queued", "parked": {"task": "queued"}}),
        encoding="utf-8",
    )
    _srv, port = server
    conn = signin.SignedIn(port, timeout=1)
    eof = False
    try:
        conn.request("GET", "/api/session/parked-run/events")
        resp = conn.getresponse()
        assert resp.status == 200
        import time

        deadline = time.monotonic() + 1.5  # several heartbeats
        while time.monotonic() < deadline:
            try:
                chunk = resp.read1(65536)
            except TimeoutError:
                continue
            if chunk == b"":
                eof = True
                break
    finally:
        conn.close()
    assert not eof, "the parked run's stream must stay open for a future resume"


def test_sse_machine_frame_carries_the_idle_age(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The machine frame carries a server-computed age, and the client ticks from that.

    Anchored to the frame's arrival, a state wedged for forty minutes read as seconds of work.
    """
    from agent6.ui.web import sse

    monkeypatch.setattr(sse, "MACHINE_POLL_S", 0.05)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tiny.asm.toml").write_text(TINY, encoding="utf-8")
    assert cli_entry.main(["machine", "run", str(tmp_path / "tiny.asm.toml")]) == 0
    capsys.readouterr()
    inst = paths.state_dir(tmp_path) / "machines" / "tiny"
    log = next(inst.glob("states/*/logs.jsonl"), None)
    if log is None:  # a pure wait/branch machine runs no agent state
        log = inst / "states" / "0001-work" / "logs.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
    # An event 15 minutes old: the age must report the event's, not the frame's.
    log.write_text(
        json.dumps({"type": "model.call", "actor": "worker", "model": "m", "ts": time.time() - 900})
        + "\n",
        encoding="utf-8",
    )
    _srv, port = server
    conn = signin.SignedIn(port, timeout=5)
    try:
        conn.request("GET", "/api/machine/tiny/events")
        payload = _read_until(conn.getresponse(), lambda _frame: True)
    finally:
        conn.close()
    age = cast("dict[str, Any]", payload["session"])["last_event_age_s"]
    assert isinstance(age, (int, float)) and age >= 880, f"age reads as fresh: {age}"


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        ("dead", "worker exited without finishing (crashed or killed)"),
        ("stopped", "no worker running"),
    ],
)
def test_sse_machine_stream_spans_a_lost_worker_and_its_resume(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: str,
    reason: str,
) -> None:
    """A machine with no worker and no armed wait sends `worker_lost` and its stream stays open.

    The machine is resumable, and the same connection then follows `machine run`; closing made
    the tab reconnect every few seconds, each retry a fresh fold and a flap of the front-end
    claim. `ended` stays reserved for a durable MachineEnd.
    """
    from agent6.ui.web import sse

    monkeypatch.setattr(sse, "MACHINE_POLL_S", 0.05)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tiny.asm.toml").write_text(TINY, encoding="utf-8")
    assert cli_entry.main(["machine", "run", str(tmp_path / "tiny.asm.toml")]) == 0
    capsys.readouterr()
    inst = paths.state_dir(tmp_path) / "machines" / "tiny"
    # Dropping the MachineEnd line makes the machine read as mid-state with no worker.
    journal = inst / "journal.jsonl"
    lines = journal.read_text(encoding="utf-8").splitlines()
    assert "end" in lines[-1]
    journal.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    assert not (inst / "worker.pid").exists()
    if status == "dead":
        (inst / "worker.pid").write_text("999999999", encoding="utf-8")
    _srv, port = server
    conn = signin.SignedIn(port, timeout=5)
    try:
        conn.request("GET", "/api/machine/tiny/events")
        resp = conn.getresponse()
        assert resp.status == 200
        lost = _read_until(
            resp,
            lambda f: cast("dict[str, Any]", f.get("machine", {})).get("worker_lost") is not None,
        )
        machine = cast("dict[str, Any]", lost["machine"])
        assert machine["ended"] is None  # no journaled end was invented
        assert machine["status"] == status
        assert machine["worker_lost"]["reason"] == reason
        # `machine run` resumes it
        process.write_worker_pid(inst, os.getpid())
        resumed = _read_until(
            resp, lambda f: cast("dict[str, Any]", f.get("machine", {})).get("status") != status
        )
        assert cast("dict[str, Any]", resumed["machine"]).get("worker_lost") is None
    finally:
        conn.close()


def test_sse_machine_stream_rides_out_a_real_restart(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`machine run --restart` empties the machine's name for a moment: the stream sent an error.

    It goes on with the next run, and claims that run's prompts itself: a page that has to ask
    again first can come after the run's first approval, which is denied by then.
    """
    from agent6.ui.web import sse

    monkeypatch.setattr(sse, "MACHINE_POLL_S", 0.002)  # a read falls in every step of the restart
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tiny.asm.toml").write_text(TINY, encoding="utf-8")
    run = ["machine", "run", str(tmp_path / "tiny.asm.toml")]
    assert cli_entry.main(run) == 0
    inst = paths.state_dir(tmp_path) / "machines" / "tiny"
    # Without its end the machine reads stopped, and the stream reads it on every poll.
    journal = inst / "journal.jsonl"
    *kept, _end = journal.read_text(encoding="utf-8").splitlines(keepends=True)
    journal.write_text("".join(kept), encoding="utf-8")
    _srv, port = server
    conn = signin.SignedIn(port, timeout=10)
    try:
        conn.request("GET", "/api/machine/tiny/events")
        resp = conn.getresponse()
        first = cast("dict[str, Any]", _read_until(resp, lambda _frame: True)["machine"])
        assert first["status"] == "stopped"
        assert cli_entry.main([*run, "--restart"]) == 0

        def ended(frame: dict[str, Any]) -> bool:
            return "machine" not in frame or frame["machine"]["ended"] is not None

        frame = _read_until(resp, ended)
        assert "machine" in frame, frame
        assert process.frontend_is_live(inst)
    finally:
        conn.close()


@pytest.mark.parametrize("found", ["no journal", "no file"])
def test_a_machine_moved_away_in_the_middle_of_a_read_never_reads_stopped(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, found: str
) -> None:
    """A read that held the machine file and then no journal was a stop that never was.

    One that lost a file of the instance ended the stream with that file's name.
    """
    from agent6.ui.web import sse

    monkeypatch.setattr(sse, "MACHINE_POLL_S", 0.01)
    monkeypatch.setattr(sse, "_RESTART_GAP_S", 0.05)
    inst, _ = _make_machine_with_state(tmp_path, "moved", "0000-review")
    machine_journal.MachineJournal(inst).begin(machine="moved", version=1)
    process.write_worker_pid(inst, os.getpid())
    read, reads = machine_journal.MachineJournal.read, 0

    def read_as_it_moves(self: machine_journal.MachineJournal) -> list[Any]:
        nonlocal reads
        reads += self.root == inst  # another test's stream can still read its own machine
        if self.root == inst and reads == 2:
            inst.rename(tmp_path / "archived")
            if found == "no file":
                (inst / "states").stat()
        return read(self)

    monkeypatch.setattr(machine_journal.MachineJournal, "read", read_as_it_moves)
    sent: list[dict[str, Any]] = []
    chan = sse.SseChannel(send=lambda frame: sent.append(frame) or True, ping=lambda: True)
    sse.stream_machine(chan, inst, repo=tmp_path, claim=lambda: None)
    first, last = sent
    assert first["machine"]["status"] == "running"
    assert last["type"] == "error" and "machine file not found" in last["error"]


# --- POST hardening -----------------------------------------------------------


def test_oversize_post_body_is_413(server: tuple[web_server.WebServer, int]) -> None:
    # Headers only: the refusal is on Content-Length alone, and streaming 1 MiB races the close.
    _srv, port = server
    conn = signin.SignedIn(port, timeout=10)
    try:
        conn.putrequest("POST", "/api/parallel_preview")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str((1 << 20) + 100))
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 413
        assert "body larger" in json.loads(resp.read())["error"]
    finally:
        conn.close()


def test_prune_body_is_drained_so_keepalive_is_not_poisoned(
    server: tuple[web_server.WebServer, int],
) -> None:
    # Pipeline prune and a GET on one socket: an undrained `{}` body would prepend to the GET line.
    _srv, port = server
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    try:
        body = b"{}"
        cookie = b"Authorization: " + signin.bearer(port).encode() + b"\r\n"
        prune = (
            b"POST /api/sessions/prune HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n" + cookie + b"Content-Type: application/json\r\n"
            b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
        )
        follow = (
            b"GET /api/hub HTTP/1.1\r\nHost: 127.0.0.1\r\n" + cookie + b"Connection: close\r\n\r\n"
        )
        sock.sendall(prune + follow)
        chunks = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
        raw = b"".join(chunks)
    finally:
        sock.close()
    # Both answered cleanly, so the prune body was drained; undrained, the GET would be a 400.
    assert raw.count(b"HTTP/1.1 ") == 2, raw
    assert b" 400 " not in raw, raw
    assert b'"sessions":' in raw, raw  # the GET /api/hub payload came back intact


def test_negative_content_length_is_rejected(server: tuple[web_server.WebServer, int]) -> None:
    # A negative Content-Length never reaches rfile.read(n), which would read to EOF and park.
    _srv, port = server
    status, body = _post_raw(
        port,
        "/api/session/new",
        b"",
        {"Content-Type": "application/json", "Content-Length": "-1"},
    )
    assert status == 400
    assert "Content-Length" in str(body["error"])


def test_conflicting_content_lengths_are_rejected(server: tuple[web_server.WebServer, int]) -> None:
    """Two Content-Length values are refused before one makes body bytes parse as a request."""
    _srv, port = server
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    try:
        sock.sendall(
            b"POST /api/sessions/prune HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: 2\r\n"
            b"Content-Length: 20\r\n\r\n"
            b"{}GET /api/server_metadata"
        )
        raw = sock.recv(4096)
    finally:
        sock.close()
    assert b"HTTP/1.1 400 " in raw, raw
    assert b"Connection: close" in raw, raw


def test_a_non_canonical_content_length_is_rejected(
    server: tuple[web_server.WebServer, int],
) -> None:
    """Content-Length is ASCII digits only; `int()` accepts what a front proxy does not."""
    _srv, port = server
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    try:
        sock.sendall(
            b"POST /api/sessions/prune HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\nContent-Length: 1_0\r\n\r\n"
            b'{"a": 12345}GET /api/server_metadata'
        )
        raw = sock.recv(4096)
    finally:
        sock.close()
    assert b"HTTP/1.1 400 " in raw, raw
    assert b"Connection: close" in raw, raw


def test_a_get_with_a_body_is_refused(server: tuple[web_server.WebServer, int]) -> None:
    """A GET body is never read; on a keep-alive connection it would parse as the next request."""
    _srv, port = server
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    try:
        sock.sendall(
            b"GET /api/server_metadata HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 30\r\n\r\n"
            b"GET /api/sessions HTTP/1.1\r\n\r\n"
        )
        raw = sock.recv(4096)
    finally:
        sock.close()
    assert b"HTTP/1.1 400 " in raw, raw
    assert b"Connection: close" in raw, raw
    assert raw.count(b"HTTP/1.1 ") == 1, raw


def test_chunked_post_body_is_refused(server: tuple[web_server.WebServer, int]) -> None:
    # Only Content-Length bodies are read; a chunked body would sit unread like an error body.
    _srv, port = server
    status, body = _post_raw(
        port,
        "/api/sessions/prune",
        b"",
        {"Transfer-Encoding": "chunked", "Content-Type": "application/json"},
    )
    assert status == 411
    assert "chunked" in str(body["error"])


@pytest.mark.parametrize(
    "sent",
    [
        b"",
        b"GET / HTTP/1.1\r\nHost: x\r\n",
        b"POST /api/login HTTP/1.1\r\nHost: x\r\nContent-Length: 40\r\n\r\n{",
    ],
    ids=["no request", "unfinished headers", "unfinished body"],
)
def test_a_stalled_request_is_dropped(
    server: tuple[web_server.WebServer, int], monkeypatch: pytest.MonkeyPatch, sent: bytes
) -> None:
    """A connection that stops sending before its request is complete is closed, unanswered.

    Regression: the handler set no socket timeout, so such a connection held a server thread
    for as long as the client kept it open.
    """
    _srv, port = server
    assert web_server._Handler.timeout, "the handler sets no socket timeout"
    monkeypatch.setattr(web_server._Handler, "timeout", 0.3)
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(sent)
        assert sock.recv(4096) == b""


def test_a_quiet_event_stream_outlives_the_socket_timeout(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An event stream with nothing to send stays open past the handler's socket timeout.

    The timeout bounds one blocked read or write, and a stream waiting for its next event
    is in neither.
    """
    _srv, port = server
    monkeypatch.setattr(web_server._Handler, "timeout", 0.3)
    _make_run(
        tmp_path,
        "quiet-run",
        [
            {"type": "session.start", "user_task": "quiet"},
            {"type": "session.stop", "verification": "passed"},
        ],
    )
    logs = paths.state_dir(tmp_path) / "sessions" / "runs" / "quiet-run" / "logs.jsonl"
    conn = signin.SignedIn(port, timeout=10)
    try:
        conn.request("GET", "/api/session/quiet-run/events")
        resp = conn.getresponse()
        _read_until(resp, lambda s: s.get("finished") is True)
        time.sleep(1.0)  # several timeouts, with no frame and no heartbeat due
        with logs.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"type": "session.resume", "ts": time.time()}) + "\n")
            fh.write(
                json.dumps(
                    {"type": "model.call", "actor": "worker", "model": "m", "ts": time.time()}
                )
                + "\n"
            )
        _read_until(resp, lambda s: s.get("finished") is False)
    finally:
        conn.close()


def test_unknown_post_verb_does_not_poison_keepalive(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    # A 404 closes the connection, or the undrained body would parse as the next request line.
    _srv, port = server
    _make_run(tmp_path, "ka-run", [{"type": "session.start", "user_task": "x"}])
    conn = signin.SignedIn(port, timeout=10)
    try:
        payload = json.dumps({"text": "hello"}).encode()
        conn.request(
            "POST", "/api/session/ka-run/bogusverb", payload, {"Content-Type": "application/json"}
        )
        resp = conn.getresponse()
        assert resp.status == 404
        resp.read()
        # Same client object again: must yield a clean 200, not body-garbage 400.
        conn.request("GET", "/api/hub")
        resp2 = conn.getresponse()
        assert resp2.status == 200
        assert json.loads(resp2.read())["sessions"]
    finally:
        conn.close()


# --- machine answers route to the rendered state, not the newest -------------


def test_machine_answer_for_a_state_the_machine_left_is_refused(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """The client names the state it rendered the prompt from.

    Once the machine has advanced, that execution reads no answer: the POST was allowed on the
    newest execution's open prompt and the answer landed in the old dir, unread, while the page read
    it as answered. Routing to the newest instead would answer a different prompt.
    """
    _srv, port = server
    inst, old_state = _make_machine_with_state(tmp_path, "adv", "0001-work", running=True)
    new_state = inst / "states" / "0002-review"
    new_state.mkdir(parents=True)
    (new_state / "logs.jsonl").write_text(
        '{"type":"approval.prompt","id":"approval-1","prompt":"Allow it?"}\n', encoding="utf-8"
    )
    process.write_worker_pid(new_state, os.getpid())
    status, body = _post(
        port,
        "/api/machine/adv/approve",
        {"id": "approval-1", "answer": "yes", "state_dir": "0001-work"},
    )
    assert status != 200 and body["ok"] is False
    assert "0001-work" in str(body["error"]) and "0002-review" in str(body["error"])
    assert not (old_state / "approvals").exists()
    assert not (new_state / "approvals").exists()


# --- an answer reaches only the execution whose approval it was shown for ----


class _KilledError(Exception):
    """The worker died while its approval waited."""


def _killed(*_args: object, **_kwargs: object) -> operator_prompts.ApprovalAnswer:
    raise _KilledError


def _refuses_the_last_executions_answer(
    port: int,
    route: str,
    answer_dir: pathlib.Path,
    prompts: operator_prompts.OperatorPrompts,
    shown: dict[str, object],
) -> None:
    """Wait at a new approval, post the answer shown for the dead one, then answer the new one."""
    with concurrent.futures.ThreadPoolExecutor() as pool:
        waiting = pool.submit(
            prompts.approve, "Allow run_command: rm -rf build", scope=ipc_approvals.COMMAND_SCOPE
        )
        deadline = time.monotonic() + 10
        current = session_state.open_approval(answer_dir)
        while (current is None or "rm" not in current.payload) and time.monotonic() < deadline:
            time.sleep(0.01)
            current = session_state.open_approval(answer_dir)
        assert current is not None and current.payload == "rm -rf build"
        try:
            status, body = _post(port, route, shown)
            assert (status, body.get("error")) == (422, "that approval is no longer open")
            assert not list(answer_dir.glob("approvals/*.answer")) and not waiting.done()
            assert _post(port, route, {**shown, "id": current.id})[0] == 200
        finally:
            ipc_approvals.write_answer(answer_dir, current.id, "no")
        assert waiting.result(timeout=10).approved


def test_a_page_left_open_through_a_resume_cannot_answer_the_new_execution(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The answer to a dead execution's approval is refused while the next execution waits.

    Each execution's first approval was approval-1, so "allow" under `ls` on the stale page
    approved the command the new execution waited on.
    """
    _srv, port = server
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: False)
    session = session_logs.write_run(tmp_path, "again-AAA111", [], live=True)
    layout = sessions_layout.session_layout(paths.state_dir(tmp_path), session.name)
    assert layout is not None
    frontend = cli_run.session_frontend()
    first = prepare.operator_channels(
        layout, dataclasses.replace(frontend, build_approver=lambda _dir: _killed)
    )
    with pytest.raises(_KilledError):
        first.prompts.approve("Allow run_command: ls", scope=ipc_approvals.COMMAND_SCOPE)
    page = json.loads(_get(port, f"/api/session/{session.name}")[1])
    assert [row["payload"] for row in page["approvals"]] == ["ls"]

    carried = resume_questions.carried_questions(layout.logs_path)
    second = prepare.operator_channels(layout, frontend, carried=carried)
    second.events.emit(
        journal.SessionResume(
            session_id=session.name,
            user_task="t",
            steer="",
            mode="run",
            turn=1,
            messages=2,
            execution_id="second",
        )
    )
    _refuses_the_last_executions_answer(
        port,
        f"/api/session/{session.name}/approve",
        session,
        second.prompts,
        {"id": page["open_approval"], "answer": "yes"},
    )


@pytest.mark.parametrize("again", ["crash", "restart"])
def test_a_page_left_open_on_a_machine_cannot_answer_the_state_run_again(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    again: str,
) -> None:
    """An agent state run again refuses the answer shown for its approval the time before.

    A crash retires the state's dir and `machine run --restart` the machine's, and the state run
    again gets a dir of the same name, so the state the page names does not tell the two apart.
    """

    def execution() -> tuple[pathlib.Path, pathlib.Path, operator_prompts.OperatorPrompts]:
        inst, state = machines / "again", machines / "again" / "states" / "0001-work"
        if not inst.exists():
            _make_machine_with_state(tmp_path, "again", state.name, running=True)
            (state / "logs.jsonl").unlink()
        process.register_frontend(inst, os.getpid())
        events = event_log.EventSink(state / "logs.jsonl")
        events.emit(journal.SessionStart(user_task="t", mode="run", execution_id="any"))
        process.write_worker_pid(state, os.getpid())
        return inst, state, machine_agent._build_machine_bridges(inst, state, events).prompts

    _srv, port = server
    machines = paths.state_dir(tmp_path) / "machines"
    inst, state, prompts = execution()
    with monkeypatch.context() as patched, pytest.raises(_KilledError):
        patched.setattr(ipc_approvals, "read_answer", _killed)
        prompts.approve("Allow run_command: ls", scope=ipc_approvals.COMMAND_SCOPE)
    page = model.machine_session_snapshot(inst)
    assert [row["payload"] for row in page["approvals"]] == ["ls"]
    if again == "restart":
        machine_journal.archive_instance(inst, None)
    else:
        crash_spend.book_crashed_attempt(machine_journal.MachineJournal(inst), inst)
    assert not state.exists()

    _inst, state, prompts = execution()
    _refuses_the_last_executions_answer(
        port,
        "/api/machine/again/approve",
        state,
        prompts,
        {"id": page["open_approval"], "answer": "yes", "state_dir": state.name},
    )


@pytest.mark.parametrize("again", ["crash", "restart"])
def test_a_machine_state_run_again_numbers_its_questions_after_the_ones_it_asked(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path, again: str
) -> None:
    """An agent state run again takes no question id its dir's name has used.

    Each start asked `question-1`, so the answer a page left open sent landed on the question of
    the start after it.
    """

    def execution() -> tuple[pathlib.Path, pathlib.Path, operator_prompts.OperatorPrompts]:
        inst, state = machines / "asked", machines / "asked" / "states" / "0001-work"
        if not inst.exists():
            _make_machine_with_state(tmp_path, "asked", state.name, running=True)
            (state / "logs.jsonl").unlink()
        events = event_log.EventSink(state / "logs.jsonl")
        events.emit(journal.SessionStart(user_task="t", mode="run", execution_id="any"))
        process.write_worker_pid(state, os.getpid())
        return inst, state, machine_agent._build_machine_bridges(inst, state, events).prompts

    _srv, port = server
    machines = paths.state_dir(tmp_path) / "machines"
    question = (schema.UserQuestion(question="Continue?"),)
    inst, state, prompts = execution()
    assert prompts.ask(question, wait=False).id == "question-1"
    assert prompts.ask(question, wait=False).id == "question-2"
    if again == "restart":
        machine_journal.archive_instance(inst, None)
    else:
        crash_spend.book_crashed_attempt(machine_journal.MachineJournal(inst), inst)
    assert not state.exists()

    _inst, state, prompts = execution()
    assert prompts.ask(question, wait=False).id == "question-3"
    route, shown = "/api/machine/asked/answer", {"answers": ["yes"], "state_dir": state.name}
    status, body = _post(port, route, {**shown, "id": "question-2"})
    assert (status, body.get("error")) == (422, ipc_questions.NO_LONGER_OPEN)
    assert not list(state.glob("questions/*.answer"))
    assert _post(port, route, {**shown, "id": "question-3"})[0] == 200


def test_machine_answer_defaults_to_newest_state_without_hint(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    _srv, port = server
    inst, _old = _make_machine_with_state(tmp_path, "adv2", "0001-work", running=True)
    new_state = inst / "states" / "0002-review"
    new_state.mkdir(parents=True)
    (new_state / "logs.jsonl").write_text(
        '{"type":"session.start","mode":"run","user_task":"t"}\n'
        '{"type":"question.prompt","id":"question-1","questions":[{"question":"Continue?"}]}\n',
        encoding="utf-8",
    )
    process.write_worker_pid(new_state, os.getpid())
    status, body = _post(port, "/api/machine/adv2/answer", {"id": "question-1", "answers": ["hi"]})
    assert status == 200 and body["ok"] is True
    assert (new_state / "questions" / "question-1.answer").read_text(
        encoding="utf-8"
    ) == json.dumps(["hi"])


def test_a_machine_question_keeps_its_draft_in_its_agent_state(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """A machine's draft route saves and reads beside the state's answer, under its checks."""
    _srv, port = server
    _inst, state = _make_machine_with_state(tmp_path, "drafty", "0001-work", running=True)
    route = "/api/machine/drafty/draft"
    status, body = _post(
        port, route, {"id": "question-1", "draft": ["half"], "state_dir": "0001-work"}
    )
    assert (status, body) == (200, {"ok": True, "message": "draft saved"})
    assert json.loads((state / "questions" / "question-1.draft").read_text()) == ["half"]
    status, raw, _ = _get(port, f"{route}?id=question-1&state_dir=0001-work")
    assert (status, json.loads(raw)) == (200, {"draft": ["half"]})
    assert json.loads(_get(port, f"{route}?id=question-1")[1]) == {"draft": ["half"]}
    status, body = _post(port, route, {"id": "question-1", "draft": ["a", "b"]})
    assert (status, body["error"]) == (422, "that prompt has 1 question")
    assert _post(port, route, {"id": "q1", "draft": ["x"], "state_dir": "../../x"})[0] == 422
    status, body = _post(
        port, "/api/machine/drafty/answer", {"id": "question-1", "answers": ["go"]}
    )
    assert status == 200 and body["ok"] is True
    assert not (state / "questions" / "question-1.draft").exists()


def test_a_draft_is_read_from_the_state_dir_the_page_names(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """Read without its state dir, the draft would be the newest state's, whose ids start anew."""
    _srv, port = server
    inst, state = _make_machine_with_state(tmp_path, "moved", "0001-work", running=True)
    route = "/api/machine/moved/draft"
    assert _post(port, route, {"id": "question-1", "draft": ["half"]})[0] == 200
    newest = inst / "states" / "0002-review"
    newest.mkdir()
    (newest / "logs.jsonl").write_bytes((state / "logs.jsonl").read_bytes())
    shown = json.loads(_get(port, f"{route}?id=question-1&state_dir=0001-work")[1])
    assert shown == {"draft": ["half"]}
    assert json.loads(_get(port, f"{route}?id=question-1")[1]) == {"draft": None}


def test_machine_answer_state_hint_traversal_is_contained(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    _srv, port = server
    # running=True so the refusal rests on the state-hint component check.
    _make_machine_with_state(tmp_path, "adv3", "0001-work", running=True)
    escape = tmp_path / "pwned.answer"
    status, _ = _post(
        port,
        "/api/machine/adv3/approve",
        {"id": "approval-1", "answer": "yes", "state_dir": "../../../../pwned"},
    )
    assert status != 200
    assert not escape.exists()


def test_config_completion_endpoint(server: tuple[web_server.WebServer, int]) -> None:
    # Best-effort completions: an env with no providers offers nothing, and the endpoint answers.
    _srv, port = server
    st, body, _ = _get(port, "/api/config/completion/models.worker.provider")
    assert st == 200
    assert json.loads(body) == {"values": []}


def test_config_payload_names_the_model_picker_role_for_every_role(
    server: tuple[web_server.WebServer, int],
) -> None:
    """The page opens the picker from the payload's `model_role`, not from a list of three roles."""
    _srv, port = server
    st, body, _ = _get(port, "/api/config")
    assert st == 200
    payload = json.loads(body)
    assert {payload[f"models.{role}.model"]["model_role"] for role in kinds.BUILTIN_ROLES} == set(
        kinds.BUILTIN_ROLES
    )
    assert payload["sandbox.isolation"]["model_role"] == ""


def test_the_config_form_reads_and_writes_an_added_role(
    server: tuple[web_server.WebServer, int],
) -> None:
    """The form's leaf writer and Unset treat `[models.small]` as they treat `[models.worker]`."""
    _srv, port = server
    cfg = paths.global_config_path()
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        '[providers.p]\nbackend = "openai"\nbase_url = "http://localhost:1/v1"\n'
        '[models.default]\nmodel = "p/base"\neffort = "high"\n[models.small]\nmodel = "p/tiny"\n'
    )
    held = json.loads(_get(port, "/api/config")[1])
    assert held["models.small.effort"]["source_label"] == "models.default.effort (global)"
    assert held["models.small.model"]["model_role"] == "small"
    for key, value in (("effort", '"low"'), ("model", '"p/other"')):
        status, _ = _post(port, "/api/config", {"key": f"models.small.{key}", "value": value})
        assert status == 200
    assert io.read_toml_file(cfg)["models"]["small"] == {"model": "p/other", "effort": "low"}
    status, data = _post(port, "/api/config", {"key": "models.all.model", "value": '"p/m"'})
    assert status == 422 and data["error"] == (
        "role name 'all' is reserved: `agent6 model all` writes the built-in roles"
        " (use another name)."
    )
    for key in ("effort", "model"):
        status, _ = _post(port, "/api/config", {"key": f"models.small.{key}", "unset": True})
        assert status == 200
    assert "small" not in io.read_toml_file(cfg)["models"]


def test_config_page_edits_the_selected_preset(server: tuple[web_server.WebServer, int]) -> None:
    """A write lands under the selected preset; Add preset selects one; Remove preset resets it."""
    _srv, port = server
    cfg = paths.global_config_path()
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text('[presets.fast.sandbox]\nrun_commands = "deny"\n')
    plain = json.loads(_get(port, "/api/config")[1])
    assert plain["sandbox.run_commands"]["value"] == "auto"
    assert {"none", "fast", "review"} <= set(plain["agent6.preset"]["choices"])
    status, _ = _post(port, "/api/config", {"key": "agent6.preset", "value": '"fast"'})
    assert status == 200
    under = json.loads(_get(port, "/api/config")[1])
    assert (under["sandbox.run_commands"]["value"], under["sandbox.run_commands"]["source"]) == (
        "deny",
        "preset",
    )
    status, _ = _post(port, "/api/config", {"key": "sandbox.network", "value": '"host"'})
    assert status == 200
    assert io.read_toml_file(cfg)["presets"]["fast"]["sandbox"]["network"] == "host"
    assert "sandbox" not in io.read_toml_file(cfg)
    entry = {"backend": "openai", "base_url": "https://acme.example/v1", "api_key_env": "ACME"}
    status, _ = _post(
        port, "/api/config/entry", {"table": "providers", "name": "acme", "fields": entry}
    )
    assert status == 200
    assert io.read_toml_file(cfg)["presets"]["fast"]["providers"]["acme"]["backend"] == "openai"
    assert json.loads(_get(port, "/api/config")[1])["providers.acme.backend"]["source"] == "preset"
    remove: dict[str, object] = {"table": "providers", "name": "acme", "repo": False}
    status, _ = _post(port, "/api/config/entry/remove", remove)
    assert status == 400
    status, refusal = _post(port, "/api/config/entry/remove", {**remove, "preset": ""})
    assert status == 422 and "Nothing was removed" in str(refusal["error"])
    assert "acme" in io.read_toml_file(cfg)["presets"]["fast"]["providers"]
    status, _ = _post(port, "/api/config/entry/remove", {**remove, "preset": "fast"})
    assert status == 200
    assert "providers" not in io.read_toml_file(cfg)["presets"]["fast"]
    status, _ = _post(port, "/api/config", {"key": "sandbox.network", "unset": True})
    assert status == 200
    assert "network" not in io.read_toml_file(cfg)["presets"]["fast"]["sandbox"]
    status, answer = _post(port, "/api/config/preset", {"name": "slow"})
    assert status == 200 and "selected" in str(answer["message"])
    assert io.read_toml_file(cfg)["agent6"] == {"preset": "slow"}
    status, _ = _post(port, "/api/config/preset/remove", {"name": "slow"})
    assert status == 200
    saved = io.read_toml_file(cfg)
    assert "slow" not in saved.get("presets", {}) and "agent6" not in saved
    status, answer = _post(port, "/api/config/preset", {"name": "none"})
    assert status != 200 and "reserved" in str(answer.get("error", answer))


def test_config_completion_endpoint_accepts_the_selected_provider(
    server: tuple[web_server.WebServer, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unsaved provider choice reaches the live listing through the HTTP query."""
    from agent6.models import cache

    cfg = paths.global_config_path()
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text('[providers.b]\nbackend = "openai"\nbase_url = "http://localhost:2"\n')

    def listing(
        provider: str, *_: object, on_error: Callable[[str], None] | None = None
    ) -> list[str]:
        assert on_error is None
        return [provider + "-live"]

    monkeypatch.setattr(cache, "list_models", listing)
    _, port = server
    status, body, _ = _get(port, "/api/config/completion/models.worker.model?provider=b")
    assert status == 200
    assert json.loads(body) == {"values": ["b/b-live"]}


def test_clear_button_and_composer_share_the_live_marker(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    _, port = server
    session = paths.state_dir(tmp_path) / "sessions" / "runs" / "clear-run"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text("{}")
    (session / "logs.jsonl").write_text("")
    (session / "worker.pid").write_text(f"{os.getpid()}\nturn")
    requests: dict[str, dict[str, object]] = {"clear": {}, "steer": {"text": "/clear"}}
    for verb, payload in requests.items():
        status, body = _post(port, f"/api/session/clear-run/{verb}", payload)
        assert status == 200 and body["ok"] is True
        assert "clear requested" in str(body["message"])
        (session / "clear.request").unlink()
    assert not (session / "steer.request").exists()


def test_steer_compact_directive_routes_to_compact_request(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """A composer `/compact <focus>` on a live run is a compact request carrying the focus."""
    _srv, port = server
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "compact-run"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text("{}")
    (session_dir / "logs.jsonl").write_text("", encoding="utf-8")
    (session_dir / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    status, body = _post(
        port, "/api/session/compact-run/steer", {"text": "/compact keep the auth decisions"}
    )
    assert status == 200 and body["ok"] is True
    assert "compaction requested" in str(body["message"])
    assert (session_dir / "compact.request").read_text(
        encoding="utf-8"
    ) == "keep the auth decisions"
    assert not (session_dir / "steer.answer").exists()
    assert not (session_dir / "steer.request").exists()


def test_a_failed_frontend_claim_does_not_consume_the_first_viewer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed claim-file write leaves the viewer count untouched.

    The next connection then retries registration instead of silently skipping it.
    """
    session_dir = tmp_path / "run"
    session_dir.mkdir()
    attempts = 0

    def register(_session_dir: pathlib.Path, _pid: int) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("disk was briefly read-only")

    monkeypatch.setattr(process, "register_frontend", register)
    srv = web_server.WebServer(("127.0.0.1", 0), tmp_path, "", secret=signin.SECRET)
    try:
        with pytest.raises(OSError, match="read-only"):
            srv.claim_session(session_dir)
        srv.claim_session(session_dir)
        assert attempts == 2
    finally:
        srv.release_session(session_dir)
        srv.server_close()


def test_client_disconnects_are_quiet(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A client vanishing at the request-line read is routine and logs no traceback.

    A browser sends RST on navigate-away or reload; real handler errors keep their report.
    """
    srv = web_server.WebServer(("127.0.0.1", 0), tmp_path, "", secret=signin.SECRET)
    try:
        for quiet_exc in (ConnectionResetError(104, "reset by peer"), BrokenPipeError()):
            try:
                raise quiet_exc
            except OSError:
                srv.handle_error(None, ("127.0.0.1", 12345))
        assert capsys.readouterr().err == ""
        try:
            raise ValueError("a real handler bug")
        except ValueError:
            srv.handle_error(None, ("127.0.0.1", 12345))
        assert "ValueError" in capsys.readouterr().err
    finally:
        srv.server_close()


def test_steer_btw_opens_a_side_ask(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/btw <question>` from the web composer opens the side ask; a bare `/btw` is refused."""
    from agent6.ui import btw

    _srv, port = server
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "btw-run"
    session_dir.mkdir(parents=True)
    (session_dir / "logs.jsonl").write_text("", encoding="utf-8")
    (session_dir / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    asks = paths.state_dir(tmp_path) / "sessions" / "asks"

    def launch(cwd: pathlib.Path, argv: list[str], env: dict[str, str]) -> str:
        d = asks / "quiet-fox-DDDDDD"
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps({"version": 0, "mode": "ask"}))
        lines = [
            {"type": "session.start", "user_task": "q"},
            {"type": "model.result", "text": "no"},
            {"type": "session.stop", "reason": "answered", "verification": "passed"},
        ]
        (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in lines))
        return ""

    monkeypatch.setattr(btw, "direct_launch", launch)
    status, body = _post(port, "/api/session/btw-run/steer", {"text": "/btw"})
    assert status == 422 and "/btw needs a question" in str(body)
    status, body = _post(port, "/api/session/btw-run/steer", {"text": "/btw is it safe?"})
    assert status == 200 and body["ok"] is True and "opened" in str(body["message"])
    assert not (session_dir / "steer.request").exists()


def _git_chain(repo: pathlib.Path) -> tuple[str, str, str]:
    """A repo with a base commit and two run commits; returns (base, c1, c2)."""
    import subprocess

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "-q", "-b", "main")
    (repo / "a.txt").write_text("one\n")
    git("add", "-A")
    git("commit", "-q", "-m", "base")
    base = git("rev-parse", "HEAD")
    (repo / "a.txt").write_text("one\ntwo\n")
    git("commit", "-q", "-am", "commit one")
    c1 = git("rev-parse", "HEAD")
    (repo / "b.txt").write_text("three\n")
    git("add", "-A")
    git("commit", "-q", "-m", "commit two")
    c2 = git("rev-parse", "HEAD")
    return base, c1, c2


@pytest.mark.parametrize("merged", [False, True])
def test_session_api_hub_and_attach_give_one_label(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    merged: bool,
) -> None:
    """The run snapshot and attach keep the listing's unmerged mark, including after merge."""
    from agent6.sessions import manifest
    from agent6.vcs.git import ref_read
    from agent6.viewmodel import listing, wire

    monkeypatch.chdir(tmp_path)
    base, _c1, tip = _git_chain(tmp_path)
    sid = "parity-run"
    subprocess.run(["git", "update-ref", ref_read.chain_ref_for(sid), tip], check=True)
    _make_run(
        tmp_path,
        sid,
        [
            {"type": "session.start", "mode": "run", "user_task": "work"},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    d = paths.state_dir(tmp_path) / "sessions" / "runs" / sid
    (d / "manifest.json").write_text(
        manifest.SessionManifest(
            session_id=sid,
            mode="run",
            base_sha=base,
            merged=manifest.MergeStamp(into="main", sha=tip, tip=tip) if merged else None,
        ).model_dump_json(),
        encoding="utf-8",
    )
    expected = "passed" if merged else "passed · unmerged"
    row = listing.summary_row(
        listing.summarize_session_dir(d, branch_tips=ref_read.run_ref_tips(tmp_path))
    )
    assert row["status_label"] == expected
    assert wire.session_snapshot(d, repo=tmp_path)["status_label"] == expected
    _srv, port = server
    assert json.loads(_get(port, f"/api/session/{sid}")[1])["status_label"] == expected
    assert json.loads(_get(port, "/api/hub")[1])["sessions"][0]["status_label"] == expected
    assert cli_entry.main(["sessions", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["status_label"] == expected
    assert cli_entry.main(["attach", sid, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status_label"] == expected


def test_plan_session_label_folds_the_mode_like_the_hub(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """A live plan snapshot carries the same mode prefix as its hub row."""
    _srv, port = server
    _make_run(tmp_path, "live-plan", [{"type": "session.start", "mode": "plan"}])
    d = paths.state_dir(tmp_path) / "sessions" / "runs" / "live-plan"
    process.write_worker_pid(d, os.getpid())
    try:
        snap = json.loads(_get(port, "/api/session/live-plan")[1])
        row = json.loads(_get(port, "/api/hub")[1])["sessions"][0]
        assert snap["status_label"] == row["status_label"] == "plan · running"
    finally:
        process.clear_worker_pid(d)


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("cumulative", [False, True])
def test_bare_diff_returns_the_latest_commit(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    draft: bool,
    cumulative: bool,
) -> None:
    """Bare run and draft diff routes select their last journaled commit, including cumulative."""
    from agent6.app import worktrees
    from agent6.config import layer

    _srv, port = server
    base, c1, c2 = _git_chain(tmp_path)
    sid = "latest-run"
    if draft:
        cfg = layer.load_effective(tmp_path, ()).config
        workspace = worktrees.child_worktree_root(cfg, tmp_path, sid)
        workspace.mkdir(parents=True)
        base, c1, c2 = _git_chain(workspace)
    bucket = "machines" if draft else "runs"
    d = paths.state_dir(tmp_path) / "sessions" / bucket / sid
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(
        json.dumps({"mode": "run", "base_sha": base}), encoding="utf-8"
    )
    (d / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "user_task": "work"})
        + "\n"
        + json.dumps({"type": "checkpoint.committed", "sha": c1, "turn": 1})
        + "\n"
        + json.dumps({"type": "checkpoint.committed", "sha": c2, "turn": 2})
        + "\n",
        encoding="utf-8",
    )
    route = f"/api/{'draft' if draft else 'session'}/{sid}/diff"
    suffix = f"cumulative={int(cumulative)}"
    explicit = _get(port, f"{route}?sha={c2}&{suffix}")
    assert explicit[0] == 200
    assert _get(port, f"{route}?{suffix}")[:2] == explicit[:2]
    if not cumulative:
        assert _get(port, route)[:2] == explicit[:2]
    (d / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "user_task": "work"}) + "\n", encoding="utf-8"
    )
    status, raw, _ = _get(port, route)
    assert status == 422
    assert json.loads(raw)["error"] == "no commit yet"


def test_commit_diff_serves_one_commit_or_the_cumulative_chain(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """The diff card reads `/diff?sha=`: one commit's patch, or `base..sha` with `cumulative=1`.

    A run the model controls has no chain and is refused, as is a sha not among its commits.
    """
    _srv, port = server
    base, c1, c2 = _git_chain(tmp_path)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "commits-run"
    session_dir.mkdir(parents=True)
    (session_dir / "logs.jsonl").write_text("", encoding="utf-8")
    (session_dir / "manifest.json").write_text(
        json.dumps({"version": 0, "mode": "run", "base_sha": base, "git_control": "agent6"}),
        encoding="utf-8",
    )
    status, raw, _ = _get(port, f"/api/session/commits-run/diff?sha={c2}")
    payload = json.loads(raw)
    assert set(payload) == {"cumulative", "new_spans", "old_spans", "patch"}
    patch = str(payload["patch"])
    assert status == 200 and "three" in patch and "two" not in patch
    status, raw, _ = _get(port, f"/api/session/commits-run/diff?sha={c2}&cumulative=1")
    patch = str(json.loads(raw)["patch"])
    assert status == 200 and "two" in patch and "three" in patch
    status, _raw, _ = _get(port, "/api/session/commits-run/diff?sha=deadbeef")
    assert status == 422
    (session_dir / "logs.jsonl").write_text(
        '{"type":"diff.updated","sha":"deadbeef","patch":"","error":"bad object"}\n'
    )
    status, raw, _ = _get(port, "/api/session/commits-run/diff?sha=deadbeef")
    assert status == 422 and json.loads(raw)["error"] == "bad object"
    (session_dir / "manifest.json").write_text(
        json.dumps({"version": 0, "mode": "run", "base_sha": base, "git_control": "model"}),
        encoding="utf-8",
    )
    status, raw, _ = _get(port, f"/api/session/commits-run/diff?sha={c1}")
    assert status == 422 and "owns git" in str(json.loads(raw)["error"])


def test_the_chain_of_a_session_that_started_with_no_commit_is_its_whole_change(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty `base_sha` read as an unknown base, and the cumulative box showed one commit."""
    from agent6.vcs.git import command

    _srv, port = server
    first, _c1, last = _git_chain(tmp_path)  # the root commit is the session's own here
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "no-base"
    session_dir.mkdir(parents=True)
    row = {"type": "diff.updated", "sha": first, "patch": "", "error": "bad object"}
    (session_dir / "logs.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (session_dir / "manifest.json").write_text(
        json.dumps({"version": 0, "mode": "run", "base_sha": "", "git_control": "agent6"}),
        encoding="utf-8",
    )
    route = "/api/session/no-base/diff?sha="
    status, raw, _ = _get(port, f"{route}{last}&cumulative=1")
    chain = json.loads(raw)
    assert status == 200 and chain["cumulative"] is True
    assert all(f"+{line}\n" in chain["patch"] for line in ("one", "two", "three"))
    status, raw, _ = _get(port, route + last)
    one = json.loads(raw)
    assert status == 200 and one["cumulative"] is False
    assert "+three\n" in one["patch"] and "+one\n" not in one["patch"]
    # A git that cannot run leaves the recorded reason of a pick in place.
    monkeypatch.setattr(command, "GIT_TIMEOUT_S", 0)
    status, raw, _ = _get(port, route + first)
    assert status == 422 and json.loads(raw)["error"] == "bad object"
    status, raw, _ = _get(port, f"{route}{first}&cumulative=1")
    assert status == 422 and "timed out" in json.loads(raw)["error"]


def test_a_chain_diff_git_cannot_read_says_why(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """A base git could not read gave "no diff for", as if the commit changed nothing."""
    _srv, port = server
    _base, _c1, c2 = _git_chain(tmp_path)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "lost-base"
    session_dir.mkdir(parents=True)
    (session_dir / "logs.jsonl").write_text("", encoding="utf-8")
    (session_dir / "manifest.json").write_text(
        json.dumps({"version": 0, "mode": "run", "base_sha": "0" * 40, "git_control": "agent6"}),
        encoding="utf-8",
    )
    status, raw, _ = _get(port, f"/api/session/lost-base/diff?sha={c2}&cumulative=1")
    assert status == 422
    assert str(json.loads(raw)["error"]).startswith(f"git could not read the diff of {c2[:12]}: ")


def test_child_diff_reads_the_record_until_import(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The parent can serve an older picked patch before it has any child Git objects."""
    _, port = server
    child = child_patch_env.recorded_child(tmp_path, monkeypatch)
    route = f"/api/session/{child.directory.name}/diff?sha="
    status, raw, _ = _get(port, route + child.sha)
    assert status == 200, raw
    preview = json.loads(raw)
    assert preview["patch"] == "+preview 1\n" and preview["note"] == "Recorded patch truncated"
    assert preview["old_spans"] == preview["new_spans"] == {}
    for turn, note in ((2, "Recorded patch possibly truncated"), (3, ""), (4, "")):
        status, raw, _ = _get(port, route + f"{turn:040x}")
        assert status == 200 and json.loads(raw)["note"] == note
    status, raw, _ = _get(port, route + f"{5:040x}")
    assert status == 422 and json.loads(raw)["error"] == f"bad object {5:040x}"
    for missing in (f"{32:040x}", child.base):
        status, raw, _ = _get(port, route + missing)
        assert status == 422 and json.loads(raw)["error"] == f"No patch recorded for {missing}"
    with (child.directory / "logs.jsonl").open("a") as log:
        log.write('{"type":"session.stop","reason":"answered"}\n')
    cumulative = route + child.sha + "&cumulative=1"
    status, raw, _ = _get(port, cumulative)
    assert status == 422 and json.loads(raw)["error"] == (
        "Cumulative diff available after the parent imports this child's commits"
    )
    branch = f"agent6/{child.directory.name}"
    child_env.git(tmp_path, "fetch", str(child.clone), f"{branch}:{branch}")
    for path in (route + child.sha, cumulative):
        status, raw, _ = _get(port, path)
        assert status == 200 and "+committed text" in json.loads(raw)["patch"]


def test_session_snapshot_as_of_a_commit(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """`?commit=<sha>` folds the log up to that commit and stamps `as_of`.

    A sha the run never made is refused.
    """
    _srv, port = server
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "asof-run"
    session_dir.mkdir(parents=True)
    events = [
        {"type": "session.start", "session_id": "asof-run", "mode": "run", "user_task": "t"},
        {"type": "checkpoint.committed", "turn": 1, "sha": "a" * 40, "subject": "one"},
        {"type": "checkpoint.committed", "turn": 2, "sha": "b" * 40, "subject": "two"},
    ]
    (session_dir / "logs.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
    )
    status, raw, _ = _get(port, f"/api/session/asof-run?commit={'a' * 40}")
    snap = json.loads(raw)
    assert status == 200 and snap["as_of"] == {"turn": 1, "sha": "a" * 40}
    assert [st["turn"] for st in snap["commits"]] == [1]
    status, raw, _ = _get(port, "/api/session/asof-run")
    snap = json.loads(raw)
    assert status == 200 and snap["as_of"] is None and len(snap["commits"]) == 2
    status, _raw, _ = _get(port, f"/api/session/asof-run?commit={'c' * 40}")
    assert status == 422


@pytest.mark.parametrize("kind, bucket", [("session", "runs"), ("draft", "machines")])
@pytest.mark.parametrize("query", ["step=", "step=aaaaaaa", "commit=aaaaaaa&step=aaaaaaa"])
def test_snapshot_refuses_the_old_step_query(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    kind: str,
    bucket: str,
    query: str,
) -> None:
    """An obsolete query cannot silently select a commit or return the live snapshot."""
    _, port = server
    directory = paths.state_dir(tmp_path) / "sessions" / bucket / "history"
    directory.mkdir(parents=True)
    (directory / "logs.jsonl").write_text(
        json.dumps({"type": "checkpoint.committed", "turn": 1, "sha": "a" * 40}) + "\n"
    )
    status, raw, _ = _get(port, f"/api/{kind}/history?{query}")
    assert status == 422
    error = json.loads(raw)["error"]
    assert error == "1 unknown query parameter: 'step'; expected 'commit'"


def test_a_malformed_body_is_the_clients_error(server: tuple[web_server.WebServer, int]) -> None:
    """A body that is not JSON, or not an object, is a 400 with the reason, never a 500."""
    _srv, port = server
    headers = {"Content-Type": "application/json"}
    status, body = _post_raw(port, "/api/session/new", b"not json", headers)
    assert status == 400 and "bad request" in str(body.get("error"))
    status, body = _post_raw(port, "/api/session/new", b"[1, 2]", headers)
    assert status == 400 and "JSON object" in str(body.get("error"))


def test_a_body_nested_deeply_is_the_clients_error(
    server: tuple[web_server.WebServer, int],
) -> None:
    """A body nested 100,000 deep answered 500 with Python's stack overflow, not a 400."""
    _srv, port = server
    deep = b"[" * 100_000 + b"]" * 100_000
    status, body = _post_raw(port, "/api/session/new", deep, {"Content-Type": "application/json"})
    assert (status, body) == (
        400,
        {"error": "bad request: the value is nested 100000 levels deep; the limit is 100"},
    )


def test_prune_route_passes_the_squash_opt_in_through(
    server: tuple[web_server.WebServer, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The prune button's checkbox reaches the CLI flag."""
    from agent6.ui.web import actions as web_actions

    seen: list[bool] = []

    def _fake_prune(cwd: pathlib.Path, **kw: object) -> tuple[bool, str]:
        seen.append(bool(kw.get("delete_squashed")))
        return True, "pruned"

    monkeypatch.setattr(web_actions, "prune_sessions", _fake_prune)
    _srv, port = server

    assert _post(port, "/api/sessions/prune", {})[0] == 200
    assert _post(port, "/api/sessions/prune", {"delete_squashed": True})[0] == 200

    assert seen == [False, True]


def test_the_first_stream_frame_carries_the_shell_roster(tmp_path: pathlib.Path) -> None:
    """The run stream's frames stamp `shells`, so the Background shells card survives them."""
    from agent6.ui.web import sse

    d = tmp_path / "sessions" / "runs" / "shellrun-AAAAAA"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(
        json.dumps(
            {"version": 0, "session_id": "shellrun-AAAAAA", "mode": "run", "user_task": "t"}
        ),
        encoding="utf-8",
    )
    (d / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )
    bg = d / shells.SHELLS_DIR / "bg1"
    bg.mkdir(parents=True)
    (bg / "meta.json").write_text(
        json.dumps({"id": "bg1", "command": "python -m http.server"}), encoding="utf-8"
    )
    frames: list[dict[str, Any]] = []

    def send(payload: Any) -> bool:
        frames.append(cast(dict[str, Any], payload))
        return False  # one frame, then the client leaves

    sse.stream_session(sse.SseChannel(send=send, ping=lambda: False), d, repo=tmp_path)

    assert frames and frames[0].get("shells") == [
        "[bg1] still running (or the run that owns it ended): python -m http.server"
    ]


@pytest.mark.parametrize("finished", [False, True])
@pytest.mark.parametrize("changed", [False, True])
def test_idle_session_frames_only_follow_changed_state(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *, finished: bool, changed: bool
) -> None:
    """Two idle heartbeats send nothing unchanged, or one frame per shell result change."""
    from agent6.ui.web import sse

    monkeypatch.setattr(sse, "SESSION_POLL_S", 0.02)
    sid = "idle-shells"
    _make_run(
        tmp_path,
        sid,
        [{"type": "session.stop" if finished else "session.start", "ts": time.time()}],
    )
    d = paths.state_dir(tmp_path) / "sessions" / "runs" / sid
    (d / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    shell = d / shells.SHELLS_DIR / "bg1"
    shell.mkdir(parents=True)
    (shell / "meta.json").write_text('{"command": "sleep 60"}', encoding="utf-8")
    heartbeat = 0
    frames: list[tuple[int, dict[str, Any]]] = []

    def send(payload: Any) -> bool:
        frames.append((heartbeat, payload))
        return True

    def ping() -> bool:
        nonlocal heartbeat
        heartbeat += 1
        if heartbeat > 2:
            return False
        if changed:
            (shell / "result.json").write_text(
                json.dumps({"returncode": heartbeat}), encoding="utf-8"
            )
        return True

    sse.stream_session(sse.SseChannel(send=send, ping=ping), d, repo=tmp_path)

    assert "last_event_age_s" in frames[0][1]
    assert [beat for beat, _ in frames] == ([0, 1, 2] if changed else [0])
    if changed:
        assert frames[-1][1]["shells"] == ["[bg1] exited 2: sleep 60"]


@pytest.mark.parametrize("busy", [False, True], ids=["quiet", "busy"])
def test_the_stream_discovers_the_first_child_without_waiting_for_parent_log_silence(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path, *, busy: bool
) -> None:
    """A quiet parent waited a heartbeat for its first child. A busy parent never refreshed."""
    from tests.web import session_logs

    parent = session_logs.write_run(tmp_path, "solo", [], live=True)
    (parent / "manifest.json").write_text('{"version":0,"session_id":"solo","mode":"run"}')
    done = threading.Event()

    def write_parent_log() -> None:
        while not done.wait(0.08):
            with (parent / "logs.jsonl").open("a") as log:
                log.write('{"type":"model.text_delta","text":"x"}\n')

    conn = signin.SignedIn(server[1], timeout=4)
    try:
        conn.request("GET", "/api/session/solo/events")
        response = conn.getresponse()
        assert "children" not in _read_until(response, lambda _: True)
        if busy:
            threading.Thread(target=write_parent_log, daemon=True).start()
        child = session_logs.write_run(tmp_path, "solo-p1-l1", [], live=True)
        manifest = {
            "version": 0,
            "session_id": child.name,
            "mode": "run",
            "models": {"driver": {"provider": "p", "model": "m"}},
            "parallel": {"parent": parent.name, "group": "solo-p1", "number": 1},
        }
        (child / "manifest.json").write_text(json.dumps(manifest))
        frame = _read_until(response, lambda s: bool(s.get("children")), deadline_s=4)
        (row,) = cast(list[dict[str, object]], frame["children"])
        assert (row["session_id"], row["route"], row["status"]) == (child.name, "p/m", "running")
        assert cast(dict[str, bool], frame["session_actions"])["fork"]
    finally:
        done.set()
        conn.close()


def test_shell_cleanup_after_end_reaches_the_open_stream(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Shell cleanup after session.stop reaches the page without another log event."""
    from agent6.ui.web import sse

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sse, "SESSION_POLL_S", 0.05)
    sid = "shell-cleanup"
    _make_run(
        tmp_path,
        sid,
        [
            {"type": "session.start", "mode": "run", "user_task": "work"},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    d = paths.state_dir(tmp_path) / "sessions" / "runs" / sid
    shell = d / shells.SHELLS_DIR / "bg1"
    shell.mkdir(parents=True)
    (shell / "meta.json").write_text(json.dumps({"command": "sleep 60"}), encoding="utf-8")
    log_before = (d / "logs.jsonl").read_bytes()
    _, port = server
    conn = signin.SignedIn(port, timeout=5)
    try:
        conn.request("GET", f"/api/session/{sid}/events")
        resp = conn.getresponse()
        assert resp.status == 200
        first = _read_until(resp, lambda s: bool(s.get("finished")))
        assert "still running" in str(first["shells"])
        (shell / "result.json").write_text('{"stopped": true}', encoding="utf-8")
        assert cli_entry.main(["attach", sid, "--json"]) == 0
        expected = json.loads(capsys.readouterr().out)["shells"]
        assert expected == ["[bg1] stopped: sleep 60"]
        fresh = _read_until(resp, lambda s: s.get("shells") == expected, deadline_s=2)
        assert fresh["finished"] is True
        assert (d / "logs.jsonl").read_bytes() == log_before
    finally:
        conn.close()


def test_a_merge_after_session_end_reaches_an_open_stream(tmp_path: pathlib.Path) -> None:
    """The finished heartbeat pushes a refreshed header after a finished session merges.

    Read once per connection, the branch line and Merge button kept the pre-merge answer.
    """
    import threading

    from agent6.sessions import layout as sessions_layout
    from agent6.ui.web import sse

    monkeypatch_heartbeat = 0.05
    d = paths.state_dir(tmp_path) / "sessions" / "runs" / "mergerun-AAAAAA"
    d.mkdir(parents=True)
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="mergerun-AAAAAA"
    )
    manifest = {
        "version": 0,
        "session_id": "mergerun-AAAAAA",
        "mode": "run",
        "user_task": "t",
        "base_branch": "master",
        "run_branch": "agent6/mergerun-AAAAAA",
    }
    layout.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (d / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"})
        + "\n"
        + json.dumps({"type": "session.stop", "reason": "finish_session", "verification": "passed"})
        + "\n",
        encoding="utf-8",
    )

    frames: list[dict[str, Any]] = []
    merged = threading.Event()

    def send(payload: Any) -> bool:
        d_payload = cast(dict[str, Any], payload)
        frames.append(d_payload)
        if not merged.is_set():
            # The session merges while the page is open (a surface's merge stamps it).
            layout.manifest_path.write_text(
                json.dumps({**manifest, "merged": {"into": "master", "sha": "abc123", "tip": "t"}}),
                encoding="utf-8",
            )
            merged.set()
        if any(f.get("merged_into_checkout") == "master" for f in frames):
            return False  # the refreshed header arrived
        return len(frames) < 20  # bounded: without the fix, no such frame ever comes

    pings = {"n": 0}

    def ping() -> bool:
        pings["n"] += 1
        return pings["n"] < 40  # bounded: without the fix no frame ever closes the stream

    orig = sse.SESSION_POLL_S
    sse.SESSION_POLL_S = monkeypatch_heartbeat
    try:
        sse.stream_session(sse.SseChannel(send=send, ping=ping), d, repo=tmp_path)
    finally:
        sse.SESSION_POLL_S = orig

    assert any(f.get("merged_into_checkout") == "master" for f in frames), (
        "a merge after session.stop must reach the open stream"
    )


def test_the_commit_picker_fetches_through_the_base_it_was_rendered_with() -> None:
    """A machine-create draft's fetches go through `/api/draft/<name>`."""
    from agent6.ui.web import page

    start = page.CLIENT_JS.index("function paintRun(")
    body = page.CLIENT_JS[start : page.CLIENT_JS.index("function renderDiff(", start)]
    assert "'/api/session/'" not in body
    assert body.count("cards._base") >= 2


def test_the_draft_route_serves_what_the_commit_picker_asks_for(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    _, port = server
    draft = paths.state_dir(tmp_path) / "sessions" / "machines" / "draft-AAAAAAAA"
    draft.mkdir(parents=True)
    sha = "1" * 40
    draft.joinpath("logs.jsonl").write_text(
        "".join(
            json.dumps(e) + "\n"
            for e in (
                {"type": "session.start", "mode": "machine", "user_task": "draft one"},
                {"type": "checkpoint.committed", "turn": 1, "sha": sha, "subject": "draft it"},
            )
        ),
        encoding="utf-8",
    )

    status, body, _ = _get(port, f"/api/draft/draft-AAAAAAAA?commit={sha}")
    assert status == 200 and json.loads(body).get("as_of") is not None
    status, body, _ = _get(port, f"/api/draft/draft-AAAAAAAA/diff?sha={sha}&cumulative=0")
    assert status == 422  # no workspace on disk: the reason, not a missing route
    assert "workspace" in json.loads(body)["error"]


def test_the_web_names_a_crashed_run_where_it_paints_no_conversation(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """The web names a crashed run and a never-started one as the CLI and the TUI do."""
    from agent6.ui.web import page

    _, port = server
    _make_run(tmp_path, "dead-run1", [{"type": "session.start", "mode": "run", "user_task": "t"}])
    d = paths.state_dir(tmp_path) / "sessions" / "runs" / "dead-run1"
    (d / "worker.pid").write_text("999999999", encoding="utf-8")

    status, body, _ = _get(port, "/api/session/dead-run1")

    assert status == 200
    assert json.loads(body)["dead_state"].startswith("worker exited without finishing")
    assert "s.dead_state" in page.CLIENT_JS


@pytest.mark.parametrize(
    "length",
    [b"abc", b"9" * 20, b"9" * (sys.get_int_max_str_digits() + 1)],
    ids=["not a number", "past 19 digits", "past the int digit limit"],
)
def test_a_content_length_that_is_not_a_number_closes_the_connection(
    server: tuple[web_server.WebServer, int], length: bytes, capfd: pytest.CaptureFixture[str]
) -> None:
    """A Content-Length past `int`'s digit limit dropped the connection with a traceback."""
    _srv, port = server
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    try:
        body = b'{"mode":"run","task":"t"}'
        bad = (
            b"POST /api/session/new HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\nContent-Length: " + length + b"\r\n\r\n" + body
        )
        follow = (
            b"GET /api/server_metadata HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
        )
        sock.sendall(bad + follow)
        chunks = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
        raw = b"".join(chunks)
    finally:
        sock.close()
    assert raw.count(b"HTTP/1.1 ") == 1 and b" 400 " in raw, raw
    assert b"bad Content-Length" in raw and b"501" not in raw, raw
    assert "Traceback" not in capfd.readouterr().err


def test_a_stream_header_error_does_not_start_an_orphaned_tailer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The manifest read finishes before the log tailer starts.

    A header error would otherwise leave that daemon following the file forever.
    """
    from agent6.ui.web import sse

    started: list[bool] = []

    class FakeThread:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def start(self) -> None:
            started.append(True)

    def boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("bad manifest")

    # The module's own binding: patching `threading.Thread` would replace every other thread too.
    monkeypatch.setattr(
        sse, "threading", types.SimpleNamespace(Thread=FakeThread, Event=threading.Event)
    )
    monkeypatch.setattr(wire, "manifest_header", boom)
    channel = sse.SseChannel(send=lambda _frame: True, ping=lambda: True)

    with pytest.raises(RuntimeError, match="bad manifest"):
        sse.stream_session(channel, tmp_path, repo=tmp_path)

    assert not started


@pytest.mark.parametrize("streams", [False, True], ids=["before", "after"])
def test_an_error_is_a_status_before_a_streams_first_frame_and_a_frame_after_it(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    streams: bool,
) -> None:
    """The event body never holds a second status line, and each error keeps its reason."""
    from agent6.ui.web import sse

    read = wire.manifest_header
    reads: list[pathlib.Path] = []

    def boom(session_dir: pathlib.Path, **known: Any) -> dict[str, Any]:
        reads.append(session_dir)
        if len(reads) > streams:
            raise RuntimeError("header exploded")
        return read(session_dir, **known)

    monkeypatch.setattr(sse, "SESSION_POLL_S", 0.05)
    monkeypatch.setattr(wire, "manifest_header", boom)
    _srv, port = server
    _make_run(tmp_path, "sse-err", [{"type": "session.start", "user_task": "t"}])
    status, body, kind = _get(port, "/api/session/sse-err/events")
    assert (status, kind.partition(";")[0]) == (
        (200, "text/event-stream") if streams else (500, "application/json")
    )
    assert b"HTTP/1.1" not in body, body
    assert b'"error": "header exploded"' in body, body


def test_the_machine_stream_error_frame_is_typed_like_the_run_streams(
    tmp_path: pathlib.Path,
) -> None:
    """The machine stream's error frame has the run stream's shape."""
    from agent6.ui.web import sse

    sent: list[Any] = []
    chan = sse.SseChannel(send=lambda frame: sent.append(frame) or True, ping=lambda: True)
    sse.stream_machine(chan, tmp_path / "no-such-machine", repo=tmp_path, claim=lambda: None)
    assert len(sent) == 1
    assert sent[0]["type"] == "error" and sent[0]["error"]


def test_fork_creates_an_unstarted_run_from_the_latest_checkpoint(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI has `fork` and the TUI Session > Fork; the web run view had only /undo.

    The verb forks through the same lifecycle call and answers with the new session's id, which the
    page opens so its composer can start it.
    """
    _srv, port = server
    _make_run(tmp_path, "run-f", [{"type": "session.start"}])
    calls: list[tuple[str, pathlib.Path]] = []

    def _fake_fork(
        config_paths: object, source: str, *, cwd: pathlib.Path, **_k: object
    ) -> tuple[str, int]:
        calls.append((source, cwd))
        return "run-f-child", 0

    monkeypatch.setattr(fork, "create_fork", _fake_fork)
    status, data = _post(port, "/api/session/run-f/fork", {})
    assert status == 200 and data["ok"] is True
    assert data["new_session_id"] == "run-f-child"
    assert calls == [("run-f", tmp_path)]
    status, data = _post(port, "/api/session/run-nope/fork", {})
    assert status == 404


@pytest.mark.parametrize("source", ["repo", "preset", "flag"])
@pytest.mark.parametrize(
    ("route", "body", "key"),
    [
        ("", {"key": "sandbox.run_commands", "value": "ask"}, "sandbox.run_commands"),
        ("", {"key": "sandbox.run_commands", "unset": True}, "sandbox.run_commands"),
        (
            "/entry",
            {"table": "providers", "name": "local", "fields": {"base_url": "https://new.test/v1"}},
            "providers.local.base_url",
        ),
        ("/entry/remove", {"table": "providers", "name": "local"}, "providers.local.base_url"),
        ("", {"key": "skills.state.alpha", "value": "disabled"}, "skills.state.alpha"),
        ("", {"key": "skills.state.alpha", "unset": True}, "skills.state.alpha"),
        (
            "/entry",
            {"table": "skills.state", "name": "alpha", "fields": {"state": "disabled"}},
            "skills.state.alpha",
        ),
        ("/entry/remove", {"table": "skills.state", "name": "alpha"}, "skills.state.alpha"),
        ("/reviewer", {"focus": "new"}, "review.reviewers"),
        ("/reviewer/remove", {"index": 0}, "review.reviewers"),
    ],
)
def test_config_writes_report_shadowing_layers(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    source: str,
    route: str,
    body: dict[str, object],
    key: str,
) -> None:
    """Every editor route names the layer masking the leaf it wrote or removed.

    A selected preset masks nothing: the write lands in its table and the plain tables stay.
    """
    srv, port = server
    target = paths.global_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    initial = (
        '[sandbox]\nrun_commands = "allow"\n'
        '[providers.local]\nbackend = "openai"\nbase_url = "https://old.test/v1"\n'
        '[review]\nreviewers = [{ focus = "old" }]\n'
        '[skills.state]\nalpha = "always"\n'
    )
    target.write_text(initial)
    overlay = (
        '[sandbox]\nrun_commands = "deny"\n'
        '[providers.local]\nbackend = "openai"\nbase_url = "https://mask.test/v1"\n'
        '[review]\nreviewers = [{ focus = "mask" }]\n'
        '[skills.state]\nalpha = "enabled"\n'
    )
    if source == "preset":
        target.write_text(
            '[agent6]\npreset = "mask"\n'
            + initial
            + overlay.replace("[", "[presets.mask.", 1).replace("\n[", "\n[presets.mask.")
        )
        # Array values are not table headers.
        described = "the preset"
    else:
        higher = paths.repo_config_path(tmp_path) if source == "repo" else tmp_path / "flag.toml"
        higher.parent.mkdir(parents=True, exist_ok=True)
        higher.write_text(overlay)
        if source == "flag":
            srv.config_paths = (higher,)
        described = "the repo config" if source == "repo" else f"--config {higher}"
    if route == "/entry/remove":
        body = {**body, "preset": "mask" if source == "preset" else "", "repo": False}
    elif route == "/reviewer/remove":
        # The API caller confirms the global roster even when a higher layer masks it.
        body = {
            **body,
            "repo": False,
            "preset": "mask" if source == "preset" else "",
            "expected": {
                "source": f"flag ({srv.config_paths[0]})" if source == "flag" else source,
                "roster": [{"focus": "mask" if source == "preset" else "old"}],
            },
        }
    status, data = _post(port, "/api/config" + route, body)
    assert status == 200, data
    if source == "preset":
        saved = io.read_toml_file(target)
        assert "overrides" not in str(data["message"])
        assert saved["presets"]["mask"] != tomllib.loads(overlay)
        assert {k: v for k, v in saved.items() if k not in ("agent6", "presets")} == tomllib.loads(
            initial
        )
        return
    tail = " while that flag is used." if source == "flag" else "; a run here reads its value."
    assert f"note: {described} overrides {key}{tail}" in str(data["message"])


def test_the_config_entry_tables_serve_the_form_schema(
    server: tuple[web_server.WebServer, int],
) -> None:
    """Every entry form gets its fields, choices, descriptions and provider prefill."""
    _srv, port = server
    status, body, _ = _get(port, "/api/config/entry_tables")
    assert status == 200
    tables = {table["path"]: table for table in json.loads(body)["tables"]}
    assert set(tables) == {"providers", "mcp.servers", "skills.state"}
    for path, label, names, choices, described_field, description in (
        (
            "providers",
            "provider",
            ["backend", "deployment", "base_url", "auth_style", "api_key_env", "token_command"],
            {
                "backend": ["anthropic", "openai", "chatgpt", "responses", "claude_code"],
                "deployment": ["direct", "vertex", "azure"],
                "auth_style": ["x_api_key", "bearer", "api_key_header", "none"],
            },
            "base_url",
            "endpoint",
        ),
        (
            "mcp.servers",
            "MCP server",
            ["command", "url", "token_env", "oauth_client_id", "enabled", "approve"],
            {"enabled": ["true", "false"], "approve": ["ask", "allow"]},
            "command",
            "argv",
        ),
        (
            "skills.state",
            "skill",
            ["state"],
            {"state": ["enabled", "disabled", "always"]},
            "state",
            "per-skill state",
        ),
    ):
        table = tables[path]
        assert table["label"] == label
        assert table["leaf"] == (path == "skills.state")
        assert [field["name"] for field in table["fields"]] == names
        fields = {field["name"]: field for field in table["fields"]}
        assert {
            name: field["choices"] for name, field in fields.items() if field["choices"]
        } == choices
        assert description in fields[described_field]["description"]
    assert "defaults" not in tables["providers"]
    assert tables["providers"]["templates"]["openrouter"] == {
        "backend": "openai",
        "base_url": "https://openrouter.ai/api/v1",
    }
    assert tables["providers"]["templates"]["bedrock-claude"] == {
        "backend": "anthropic",
        "base_url": "https://bedrock-runtime.{region}.amazonaws.com/anthropic/v1",
        "api_key_env": "AWS_BEARER_TOKEN_BEDROCK",
    }


@pytest.mark.parametrize("repo", [False, True])
@pytest.mark.parametrize(
    ("table", "fields", "expected"),
    [
        (
            "providers",
            {"backend": "openai", "base_url": " https://example.com/v1 "},
            {"backend": "openai", "base_url": "https://example.com/v1"},
        ),
        (
            "mcp.servers",
            {"command": 'server "two words"', "enabled": "false", "approve": "ask", "url": " "},
            {"command": ["server", "two words"], "enabled": False, "approve": "ask"},
        ),
        ("skills.state", {"state": "always"}, "always"),
    ],
)
def test_the_config_page_adds_and_removes_whole_entries(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    table: str,
    fields: dict[str, str],
    expected: object,
    *,
    repo: bool,
) -> None:
    """Removal drops every leaf and subtable in the chosen layer, leaving siblings intact."""
    _srv, port = server
    target = paths.repo_config_path(tmp_path) if repo else paths.global_config_path()
    for name in ("example", "sibling"):
        status, data = _post(
            port,
            "/api/config/entry",
            {"table": table, "name": name, "fields": fields, "repo": repo},
        )
        assert status == 200 and data["ok"] is True, data
    doc = io.read_toml_file(target)
    for part in table.split("."):
        doc = doc[part]
    assert doc == {"example": expected, "sibling": expected}
    if table == "mcp.servers":
        assert (
            write.set_config_value(
                tmp_path, "mcp.servers.example.sandbox.network", "none", to_repo=repo
            )
            is None
        )
    removal: dict[str, object] = {"table": table, "name": "example", "repo": repo, "preset": ""}
    status, data = _post(port, "/api/config/entry/remove", removal)
    assert status == 200 and data["ok"] is True, data
    doc = io.read_toml_file(target)
    for part in table.split("."):
        doc = doc[part]
    assert doc == {"sibling": expected}
    status, body, _ = _get(port, "/api/config")
    assert status == 200
    assert not any(key.startswith(f"{table}.example") for key in json.loads(body))
    status, data = _post(port, "/api/config/entry/remove", removal)
    assert status == 200 and "not set" in str(data["message"]), data


@pytest.mark.parametrize("route", ["/api/config/entry", "/api/config/entry/remove"])
@pytest.mark.parametrize(
    ("table", "name", "error"),
    [("unknown", "example", "unknown entry table"), ("providers", " ", "name is required")],
)
def test_the_entry_routes_refuse_unknown_tables_and_empty_names(
    server: tuple[web_server.WebServer, int], route: str, table: str, name: str, error: str
) -> None:
    """A bad table or name cannot write or remove config."""
    _srv, port = server
    body: dict[str, object] = {"table": table, "name": name}
    if route == "/api/config/entry":
        body["fields"] = {"backend": "openai"}
    else:
        body.update(preset="", repo=False)
    status, data = _post(port, route, body)
    assert status == 422 and error in str(data["error"]), data
    assert not paths.global_config_path().exists()


@pytest.mark.parametrize("route", ["/api/config/entry", "/api/config/entry/remove"])
@pytest.mark.parametrize("name", ["bad.name", "bad name", "\u0430dmin"])
def test_provider_entry_routes_use_the_schema_name_refusal(
    server: tuple[web_server.WebServer, int], route: str, name: str
) -> None:
    """Invalid provider names cannot write or remove entries through either HTTP route."""
    _srv, port = server
    body: dict[str, object] = {"table": "providers", "name": name}
    if route == "/api/config/entry":
        body["fields"] = {"backend": "openai"}
    else:
        body.update(preset="", repo=False)
    status, data = _post(port, route, body)
    expected = (
        f"provider name {name!r} is not a valid TOML bare key"
        " (use only ASCII letters, digits, '-', '_')."
    )
    assert status == 422 and data["error"] == expected, data
    assert not paths.global_config_path().exists()


def test_the_entry_route_refuses_unknown_fields(server: tuple[web_server.WebServer, int]) -> None:
    """A misspelled scalar entry field is refused rather than silently omitted."""
    _srv, port = server
    status, data = _post(
        port,
        "/api/config/entry",
        {"table": "skills.state", "name": "example", "fields": {"stat": "always"}},
    )
    assert status == 422 and "stat" in str(data["error"]), data
    assert not paths.global_config_path().exists()


def test_reviewer_body_has_one_route_field() -> None:
    """The add-reviewer payload carries a qualified model without a provider field."""
    body = server_bodies.ReviewerBody.model_validate({"focus": "tests", "model": "p/vendor/id"})
    assert body.model_dump() == {
        "focus": "tests",
        "model": "p/vendor/id",
        "effort": "",
        "repo": False,
    }


def test_config_reviewer_append_and_positional_removal(
    server: tuple[web_server.WebServer, int],
) -> None:
    """Reviewer POSTs preserve order and write [] rather than exposing the global roster."""
    from agent6.config import io

    srv, port = server
    status, body, _ = _get(port, "/api/config/reviewer_choices")
    assert status == 200
    assert json.loads(body)["effort"] == ["auto", "off", "low", "medium", "high", "xhigh", "max"]
    status, data = _post(port, "/api/config/reviewer", {"focus": "tests", "effort": "off"})
    assert status == 200 and data["ok"] is True, data
    status, data = _post(
        port,
        "/api/config/reviewer",
        {"focus": "tests", "model": "p/vendor/id", "repo": True},
    )
    assert status == 200 and data["ok"] is True, data
    removal: dict[str, object] = {
        "index": 0,
        "repo": True,
        "preset": "",
        "expected": {
            "source": "repo",
            "roster": [
                {"focus": "tests", "effort": "off"},
                {"focus": "tests", "model": "p/vendor/id"},
            ],
        },
    }
    status, data = _post(port, "/api/config/reviewer/remove", removal)
    assert status == 200 and data["ok"] is True, data
    status, data = _post(port, "/api/config/reviewer/remove", removal)
    assert status == 422 and "Nothing was removed" in str(data["error"]), data
    status, body, _ = _get(port, "/api/config")
    assert status == 200
    setting = json.loads(body)["review.reviewers"]
    assert setting["value"] == [{"focus": "tests", "model": "p/vendor/id"}]
    assert setting["source"] == "repo"
    removal["expected"] = {"source": "repo", "roster": setting["value"]}
    status, data = _post(port, "/api/config/reviewer/remove", removal)
    assert status == 200 and data["ok"] is True, data
    assert io.read_toml_file(paths.repo_config_path(srv.cwd))["review"]["reviewers"] == []
    assert io.read_toml_file(paths.global_config_path())["review"]["reviewers"] == [
        {"focus": "tests", "effort": "off"}
    ]


@pytest.mark.parametrize(
    ("route", "body", "status"),
    [
        ("reviewer", {"focus": " "}, 422),
        ("reviewer", {"focus": "tests", "provider": "p"}, 400),
        ("reviewer", {"focus": "tests", "temperature": "0.5"}, 400),
        ("reviewer", {"focus": "tests", "unknown": "value"}, 400),
        ("reviewer/remove", {"index": -1}, 400),
        ("reviewer/remove", {"index": True}, 400),
        ("reviewer/remove", {"index": 0.5}, 400),
        ("reviewer/remove", {"index": 0}, 400),
        (
            "reviewer/remove",
            {
                "index": 0,
                "repo": False,
                "preset": "",
                "expected": {"roster": [], "source": "default"},
            },
            422,
        ),
    ],
)
def test_config_reviewer_refuses_bad_input(
    server: tuple[web_server.WebServer, int], route: str, body: dict[str, object], status: int
) -> None:
    """Invalid roster edits return a refusal rather than success or a server error."""
    _srv, port = server
    got, data = _post(port, "/api/config/" + route, body)
    assert got == status and data["error"], data


def test_re_adding_a_provider_keeps_its_other_keys(
    server: tuple[web_server.WebServer, int],
) -> None:
    """The add-provider form over an existing name updates the block, keeping keys it omits."""
    _srv, port = server
    status, data = _post(
        port,
        "/api/config/entry",
        {
            "table": "providers",
            "name": "openrouter",
            "fields": {"backend": "openai", "base_url": "https://openrouter.ai/api/v1"},
        },
    )
    assert status == 200 and data["ok"] is True, data
    status, data = _post(
        port,
        "/api/config/entry",
        {
            "table": "providers",
            "name": "openrouter",
            "fields": {"backend": "openai", "api_key_env": "OPENROUTER_KEY", "base_url": " "},
        },
    )
    assert status == 200 and data["ok"] is True, data
    status, body, _ = _get(port, "/api/config")
    cfg = json.loads(body)
    assert cfg["providers.openrouter.base_url"]["value"] == "https://openrouter.ai/api/v1"
    assert cfg["providers.openrouter.api_key_env"]["value"] == "OPENROUTER_KEY"


def test_the_provider_form_writes_a_chosen_direct_over_an_existing_deployment(
    server: tuple[web_server.WebServer, int],
) -> None:
    """A chosen `direct` replaces `deployment = "azure"`; the form dropped it as a blank."""
    _srv, port = server
    cfg = paths.global_config_path()
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        '[providers.az]\nbackend = "openai"\ndeployment = "azure"\n'
        'base_url = "https://res.openai.azure.com"\n'
        'extra_query = { "api-version" = "2024-10-21" }\n',
        encoding="utf-8",
    )
    status, data = _post(
        port,
        "/api/config/entry",
        {
            "table": "providers",
            "name": "az",
            "fields": {
                "backend": "openai",
                "deployment": "direct",
                "base_url": "https://api.openai.com/v1",
            },
        },
    )
    assert status == 200 and data["ok"] is True, data
    status, body, _ = _get(port, "/api/config")
    assert json.loads(body)["providers.az.deployment"]["value"] == "direct"


def test_the_provider_form_keeps_an_existing_deployment_when_left_blank(
    server: tuple[web_server.WebServer, int],
) -> None:
    """A re-add posting a blank deployment keeps `deployment = "azure"`."""
    _srv, port = server
    cfg = paths.global_config_path()
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        '[providers.az]\nbackend = "openai"\ndeployment = "azure"\n'
        'base_url = "https://res.openai.azure.com"\n'
        'extra_query = { "api-version" = "2024-10-21" }\n',
        encoding="utf-8",
    )
    status, data = _post(
        port,
        "/api/config/entry",
        {"table": "providers", "name": "az", "fields": {"backend": "openai", "deployment": ""}},
    )
    assert status == 200 and data["ok"] is True, data
    status, body, _ = _get(port, "/api/config")
    assert json.loads(body)["providers.az.deployment"]["value"] == "azure"


def test_the_provider_form_takes_claude_code_with_a_blank_deployment(
    server: tuple[web_server.WebServer, int],
) -> None:
    """A `claude_code` provider adds with the deployment select left on its blank option."""
    _srv, port = server
    status, data = _post(
        port,
        "/api/config/entry",
        {
            "table": "providers",
            "name": "cc",
            "fields": {"backend": "claude_code", "deployment": ""},
        },
    )
    assert status == 200 and data["ok"] is True, data
    status, body, _ = _get(port, "/api/config")
    assert json.loads(body)["providers.cc.backend"]["value"] == "claude_code"


def test_the_provider_form_refuses_a_deployment_for_claude_code(
    server: tuple[web_server.WebServer, int],
) -> None:
    """A deployment posted for `claude_code` is refused: the entry has no such field."""
    _srv, port = server
    status, data = _post(
        port,
        "/api/config/entry",
        {
            "table": "providers",
            "name": "cc",
            "fields": {"backend": "claude_code", "deployment": "direct"},
        },
    )
    assert status == 422 and data["ok"] is False and "deployment" in str(data["error"]), data


def test_the_merge_preview_route_answers_for_a_session_and_404s_without_one(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """`GET /api/session/<id>/merge` feeds the Merge confirm; the POST to that path merges."""
    _srv, port = server
    _make_run(tmp_path, "run-m", [{"type": "session.start", "mode": "run", "user_task": "m"}])
    manifest = paths.state_dir(tmp_path) / "sessions" / "runs" / "run-m" / "manifest.json"
    manifest.write_text(json.dumps({"session_id": "run-m", "mode": "run"}), encoding="utf-8")
    status, body, _ = _get(port, "/api/session/run-m/merge")
    refusal = "this session has no branch to merge (this session recorded no commits)."
    assert (status, json.loads(body)) == (
        200,
        {"same_paths": "", "titles": [], "refusal": refusal},
    )
    status, body, _ = _get(port, "/api/session/run-none/merge")
    assert (status, json.loads(body)) == (404, {"error": "no session 'run-none'"})


def test_the_merge_route_takes_one_title_for_each_commit_of_its_preview(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """Another number of titles, or a line break in one, merges nothing."""
    _srv, port = server
    titles_env._run(tmp_path)
    path = f"/api/session/{titles_env.SID}/merge"
    status, body, _ = _get(port, path)
    titles = ["Add the parser", "Wire it into the CLI", "The test suite fails"]
    preview = json.loads(body)
    assert (status, preview["titles"], preview["refusal"]) == (200, titles, None)
    assert "resume_merge" not in preview

    status, data = _post(port, path, {"titles": ["a", "b"]})
    refusal = "2 titles for a merge that writes 3 commits; nothing merged"
    assert (status, data) == (422, {"ok": False, "error": refusal})
    status, data = _post(port, path, {"titles": ["", "a\nb", ""]})
    assert status == 400 and "titles" in str(data["error"]), data
    assert titles_env._messages(tmp_path) == []

    status, data = _post(port, path, {"titles": ["", "Call the parser", ""]})
    assert (status, data["ok"]) == (200, True), data
    written = [message.partition("\n")[0] for message in titles_env._messages(tmp_path)]
    assert written == [titles[0], "Call the parser", titles[2]]


def test_model_rows_name_the_modes_default_the_added_roles_and_every_route(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/api/model_routes?mode=&preset=` feeds the new-work composer's model box.

    The one the mode runs under the preset, the roles the operator added, then every route the
    config can run; an unknown mode is refused. The hub names the config's preset. A resume row
    reads its rows from its session.
    """
    _srv, port = server
    xdg = tmp_path / "xdg-config"
    (xdg / "agent6").mkdir(parents=True)
    (xdg / "agent6" / "config.toml").write_text(
        '[providers.o]\nbackend = "openai"\nbase_url = "https://x/v1"\n'
        '[models.worker]\nmodel = "o/m"\n'
        '[models.planner]\nmodel = "o/p"\n'
        '[models.small]\nmodel = "o/s"\neffort = "low"\n'
        '[presets.fast.models.worker]\nmodel = "o/f"\n'
        "[presets.fast.budget]\nmax_usd = 3\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    status, body, _ = _get(port, "/api/model_routes?mode=run&preset=")
    assert status == 200
    assert json.loads(body) == {
        "model_rows": [
            {"value": "", "label": "o/m (config default)"},
            {"value": "small", "label": "small (o/s)"},
            {"value": "o/m", "label": "o/m"},
            {"value": "o/p", "label": "o/p"},
            {"value": "o/s", "label": "o/s"},
        ],
        "effort_rows": [
            {"value": "", "label": "auto (config default)"},
            *({"value": e, "label": e} for e in get_args(kinds.EffortSetting)),
        ],
        "cap_label": "10 (default)",
    }
    status, body, _ = _get(port, "/api/model_routes?mode=run&preset=&model=small")
    first = {"value": "", "label": "low (config default)"}
    assert json.loads(body)["effort_rows"][0] == first
    status, body, _ = _get(port, "/api/model_routes?mode=plan&preset=fast")
    assert json.loads(body)["model_rows"][0] == {"value": "", "label": "o/p (config default)"}
    status, body, _ = _get(port, "/api/model_routes?mode=run&preset=fast")
    assert json.loads(body)["model_rows"][0] == {"value": "", "label": "o/f (config default)"}
    assert json.loads(body)["cap_label"] == "3 (preset)"
    status, body, _ = _get(port, "/api/model_routes?mode=machine")
    assert (status, json.loads(body)["error"]) == (422, "unknown mode 'machine'")
    status, body, _ = _get(port, "/api/hub")
    assert json.loads(body)["preset_default_label"] == "none (config default)"
    _make_run(tmp_path, "run-r", [{"type": "session.start", "mode": "run", "user_task": "r"}])
    manifest = paths.state_dir(tmp_path) / "sessions" / "runs" / "run-r" / "manifest.json"
    manifest.write_text(json.dumps({"session_id": "run-r", "mode": "run"}), encoding="utf-8")
    status, body, _ = _get(port, "/api/session/run-r/resume_defaults?preset=fast")
    resumed = json.loads(body)
    assert (status, resumed["preset_label"]) == (200, "none (as recorded)")
    assert resumed["model_rows"][:3] == [
        {"value": "", "label": "o/f (config default)"},
        {"value": "small", "label": "small (o/s)"},
        {"value": "o/f", "label": "o/f"},
    ]
    pinned = {
        "harness": {"preset": "fast", "preset_source": "flag"},
        "models": {"driver": {"provider": "o", "model": "recorded"}},
    }
    manifest.write_text(json.dumps({"session_id": "run-r", "mode": "run", **pinned}))
    status, body, _ = _get(port, "/api/session/run-r/resume_defaults")
    resumed = json.loads(body)
    assert resumed.keys() == {"preset_label", "model_rows", "effort_rows"}
    status, body, _ = _get(port, "/api/session/run-r/resume_defaults?preset=&model=small")
    assert json.loads(body)["effort_rows"][0] == first
    assert resumed["preset_label"] == "fast (as recorded)"
    assert resumed["model_rows"][0] == {"value": "", "label": "o/recorded (as recorded)"}


def test_new_work_carries_the_picked_model(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The composer's model pick reaches the one spawn every hub makes."""
    _srv, port = server
    seen: list[tuple[str, str, str, str]] = []

    def _spawn(
        cwd: pathlib.Path,
        mode: str,
        task: str,
        *,
        preset: str = "",
        model: str = "",
        effort: str = "",
        options: object = None,
        config_paths: object = (),
        images: object = (),
    ) -> tuple[pathlib.Path | None, str]:
        seen.append((mode, task, preset, model))
        return tmp_path / "sid", ""

    monkeypatch.setattr(spawn, "spawn_new_work", _spawn)
    status, body = _post(
        port, "/api/session/new", {"mode": "plan", "task": "t", "preset": "fast", "model": "o/f"}
    )
    assert (status, body["session_id"]) == (200, "sid")
    assert seen == [("plan", "t", "fast", "o/f")]


def test_a_pin_as_the_first_message_is_refused_and_starts_nothing(
    server: tuple[web_server.WebServer, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/pin TEXT` became the task of the run it started, and nothing was pinned."""
    _srv, port = server
    started: list[object] = []

    def locate(*args: object, **_kwargs: object) -> tuple[pathlib.Path | None, str]:
        started.append(args)
        return None, "not started"

    monkeypatch.setattr(spawn, "spawn_and_locate", locate)
    body: dict[str, object] = {"mode": "run", "task": "/pin keep it short"}
    status, reply = _post(port, "/api/session/new", body)
    assert (status, reply["error"]) == (422, "/pin is a composer command, not an instruction")
    assert started == []


def test_review_answers_with_the_cli_review_of_a_finished_run(
    server: tuple[web_server.WebServer, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The web review verb runs `sessions review` and answers with its markdown or refusal."""
    _srv, port = server
    _make_run(
        tmp_path,
        "run-r",
        [
            {"type": "session.start"},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        ],
    )
    calls: list[tuple[list[str], pathlib.Path]] = []

    def _fake_output(
        argv: list[str], cwd: pathlib.Path, *, timeout_s: float = 120.0
    ) -> tuple[bool, str]:
        calls.append((argv[-3:], cwd))
        return True, "## Outcome\nfinished green"

    monkeypatch.setattr(spawn, "run_cli_output", _fake_output)
    status, data = _post(port, "/api/session/run-r/review", {})
    assert status == 200 and data["ok"] is True
    assert data["review"] == "## Outcome\nfinished green"
    assert calls == [(["review", "--", "run-r"], tmp_path)]

    def _refused(
        _argv: list[str], _cwd: pathlib.Path, *, timeout_s: float = 120.0
    ) -> tuple[bool, str]:
        return False, "run-r is live; its record is not complete."

    monkeypatch.setattr(spawn, "run_cli_output", _refused)
    status, data = _post(port, "/api/session/run-r/review", {})
    assert status == 422 and data["error"] == "run-r is live; its record is not complete."
    status, _data = _post(port, "/api/session/run-nope/review", {})
    assert status == 404


def test_failed_pick_prefers_recorded_reason(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new timeout explains only a pick with no recorded failure, or a cumulative read."""
    from agent6.ui.web import model
    from agent6.vcs.git import command

    base, _, sha = _git_chain(tmp_path)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"version": 0, "mode": "run", "base_sha": base})
    )
    row = {"type": "diff.updated", "sha": sha, "patch": "", "error": "bad object"}
    (tmp_path / "logs.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(command, "GIT_TIMEOUT_S", 0)
    assert model.commit_diff_payload(tmp_path, tmp_path, sha, cumulative=False) == (
        None,
        "bad object",
    )
    assert "timed out" in model.commit_diff_payload(tmp_path, tmp_path, sha, cumulative=True)[1]


def test_directive_completions(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """Only a session has running ids. A `/parallel` item completes to a role or a route."""
    from tests.web import session_logs

    _, port = server
    root = session_logs.write_run(tmp_path, "sample", [], live=True)
    command = root / shells.SHELLS_DIR / "bg1"
    command.mkdir(parents=True)
    worker = process.read_live_worker_identity(root)
    assert worker is not None
    # /stop offers a command only to the execution that started it.
    (command / shells.META_NAME).write_text(json.dumps({"execution": worker.execution}))
    home = paths.global_config_dir()
    home.mkdir(exist_ok=True, parents=True)
    (home / "config.toml").write_text(
        '[providers.o]\nbackend="openai"\nbase_url="http://localhost"\n[models.worker]\nmodel="o/alpha"\n'
        '[models.small]\neffort="low"\n'
    )

    def values(path: str) -> list[str]:
        status, body, _ = _get(port, path)
        assert status == 200
        return json.loads(body)["values"]

    assert (
        values("/api/directive/completion/models")
        == values("/api/config/completion/parallel.models")
        == ["default", "helper", "planner", "reviewer", "small", "worker", "o/alpha"]
    )
    assert values("/api/directive/completion/running") == []
    assert values("/api/directive/completion/running?session=sample") == ["bg1"]


def test_a_parallel_item_completes_under_the_preset_its_child_would_run_under(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    """The route read the config without a preset, so a role that only one holds had no completion.

    The pick wins, then the `--preset` the session replays; an unknown name gives no choices.
    """
    from tests.web import session_logs

    _, port = server
    run = session_logs.write_run(tmp_path, "sample", [])
    recorded = {"preset": "team", "preset_source": "flag"}
    (run / "manifest.json").write_text(json.dumps({"mode": "run", "harness": recorded}))
    config = paths.global_config_path()
    config.parent.mkdir(exist_ok=True, parents=True)
    config.write_text('[presets.team.models.tester]\neffort="low"\n')

    def values(query: str) -> list[str]:
        status, body, _ = _get(port, f"/api/directive/completion/models{query}")
        assert status == 200
        return json.loads(body)["values"]

    built_in = ["default", "helper", "planner", "reviewer", "worker"]
    assert values("") == values("?preset=") == values("?session=sample&preset=none") == built_in
    with_team = sorted([*built_in, "tester"])
    assert values("?preset=team") == values("?session=sample") == with_team
    assert values("?preset=gone") == values("?session=sample&preset=gone") == []


@pytest.mark.parametrize("worktree", [False, True])
def test_the_merge_preview_gives_the_answer_that_the_merge_gives(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path, worktree: bool
) -> None:
    """The preview knew of the conflict and dropped it, so the page offered the merge."""
    _srv, port = server
    titles_env._run(tmp_path)
    (titles_env._worktree_conflict if worktree else titles_env._conflict)(tmp_path)
    path = f"/api/session/{titles_env.SID}/merge"
    status, body, _ = _get(port, path)
    preview = json.loads(body)
    refused, answer = _post(port, path, {})
    assert (status, refused, preview["titles"]) == (200, 422, [])
    assert preview["refusal"] == answer["error"] and preview["refusal"].startswith("CONFLICT: ")
    assert (
        preview.get("resume_merge") == answer.get("resume_merge") == ("main" if worktree else None)
    )


def test_background_steer_targets_the_displayed_command(
    server: tuple[web_server.WebServer, int], tmp_path: pathlib.Path
) -> None:
    import os

    from agent6.sessions import ipc, ipc_steer, process

    _, port = server
    _make_run(tmp_path, "move", [{"type": "session.start"}])
    session = paths.state_dir(tmp_path) / "sessions" / "runs" / "move"
    process.write_worker_pid(session, os.getpid(), "e1")
    current = ipc.ForegroundCommand(execution="e1", call_id=2)
    current.publish(session)
    endpoint = "/api/session/move/steer"
    for target in ("e1:1", "e0:2", current.target, current.target):
        eligible = target == current.target and not current.pending(session)
        _, body = _post(port, endpoint, {"text": "/background", "foreground_target": target})
        assert body["ok"] is eligible
        assert body["message" if eligible else "error"] == (
            "Background requested for the running command."
            if eligible
            else "No foreground command can move to the background."
        )
    assert current.pending(session) and not ipc_steer.steer_request_pending(session)
