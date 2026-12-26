# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Spawn `python -m agent6 mcp serve` and round-trip line-delimited JSON-RPC over its stdio.

The only test that exercises the real argv-to-server pipeline: arg parsing, config
loading and the stdio reader loop.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

from agent6 import paths
from agent6.sessions import manifest
from tests.jail_env import require_userns_jail

_VALID_TOML = """
[agent6]
config_version = 1
[providers.anthropic]
backend = "anthropic"
api_key_env = "ANTHROPIC_API_KEY"
prompt_caching = true
[models.worker]
model = "anthropic/x"
[models.reviewer]
model = "anthropic/x"
[sandbox]
isolation = "auto"
run_commands = "allow"
protect_git = "auto"
[git]
dirty_tree = "ask"
branch_per_run = true
[harness]
verify.command = ["true"]
[budget]
max_tokens_fallback = 2000000
"""


def _send_recv(
    proc: subprocess.Popen[bytes], messages: list[dict[str, object]]
) -> list[dict[str, object]]:
    assert proc.stdin is not None and proc.stdout is not None
    payload = b"".join(json.dumps(m).encode("utf-8") + b"\n" for m in messages)
    out, _err = proc.communicate(input=payload, timeout=20)
    responses: list[dict[str, object]] = []
    for raw in out.splitlines():
        if not raw.strip():
            continue
        responses.append(json.loads(raw))
    return responses


def test_mcp_serve_roundtrip(tmp_path: pathlib.Path) -> None:
    cfg_path = tmp_path / "agent6.toml"
    cfg_path.write_text(_VALID_TOML, encoding="utf-8")
    # Seed a session dir so list_sessions has something to enumerate.
    (paths.state_dir(tmp_path) / "sessions" / "runs" / "demo").mkdir(parents=True)
    (paths.state_dir(tmp_path) / "sessions" / "runs" / "demo" / "manifest.json").write_text(
        json.dumps({"user_task": "demo-task"}), encoding="utf-8"
    )

    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from agent6.ui.cli import entry; raise SystemExit(entry.main())",
            "mcp",
            "serve",
            "--config",
            str(cfg_path),
        ],
        cwd=tmp_path,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        responses = _send_recv(
            proc,
            [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "test", "version": "0"},
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "method": "notifications/initialized",
                    "params": {},
                },
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "list_sessions", "arguments": {}},
                },
            ],
        )
    finally:
        if proc.poll() is None:
            proc.kill()

    assert proc.returncode == 0
    # 3 requests, 1 notification (no response) -> 3 responses.
    assert len(responses) == 3
    by_id = {r["id"]: r for r in responses}
    init = by_id[1]["result"]
    assert isinstance(init, dict)
    assert init["serverInfo"]["name"] == "agent6"
    tools_resp = by_id[2]["result"]
    assert isinstance(tools_resp, dict)
    tools = tools_resp["tools"]
    assert {t["name"] for t in tools} == {
        "run_verify_command",
        "run_in_sandbox",
        "apply_patch_and_verify",
        "get_task_graph",
        "list_sessions",
    }
    list_sessions_resp = by_id[3]["result"]
    assert isinstance(list_sessions_resp, dict)
    runs = list_sessions_resp["structuredContent"]["sessions"]
    assert len(runs) == 1
    assert runs[0]["session_id"] == "demo"
    # The manifest ships as the typed SessionManifest dump (defaults filled in).
    assert runs[0]["manifest"]["user_task"] == "demo-task"
    assert runs[0]["manifest"]["version"] == manifest.MANIFEST_VERSION


def test_mcp_run_verify_resolves_through_real_dispatcher(tmp_path: pathlib.Path) -> None:
    """End-to-end `run_verify_command` through the real server + jailed dispatcher.

    Regression: the handler dispatched the dispatcher tool name `run_verify_command`,
    but the registered name is `run_verify_command`, so every call came back
    `{"isError": true, "text": "Unknown tool: run_verify_command"}`. The unit tests
    monkeypatched `dispatch` and so encoded the wrong name; only an end-to-end
    call against the real dispatcher catches it. verify_command is `["true"]`,
    which exits 0 inside the jail.
    """
    require_userns_jail()
    cfg_path = tmp_path / "agent6.toml"
    cfg_path.write_text(_VALID_TOML, encoding="utf-8")

    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from agent6.ui.cli import entry; raise SystemExit(entry.main())",
            "mcp",
            "serve",
            "--config",
            str(cfg_path),
        ],
        cwd=tmp_path,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        responses = _send_recv(
            proc,
            [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "run_verify_command", "arguments": {}},
                }
            ],
        )
    finally:
        if proc.poll() is None:
            proc.kill()

    assert len(responses) == 1
    result = responses[0]["result"]
    assert isinstance(result, dict)
    # The bug surfaced as isError + "Unknown tool: run_verify_command"; assert neither.
    assert not result.get("isError"), result
    assert result["structuredContent"]["returncode"] == 0


def test_mcp_serve_prints_the_start_warnings_on_stderr_only(tmp_path: pathlib.Path) -> None:
    """`mcp serve` held a home-directory grant for its commands with none of a run's warnings."""
    home = tmp_path / "home"
    home.mkdir()
    cfg_path = tmp_path / "agent6.toml"
    cfg_path.write_text(f'[sandbox]\nextra_read_paths = ["{home}"]\n', encoding="utf-8")
    messages: list[dict[str, object]] = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        },
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            "from agent6.ui.cli import entry; raise SystemExit(entry.main())",
            "mcp",
            "serve",
            "--config",
            str(cfg_path),
        ],
        cwd=tmp_path,
        env={**os.environ, "HOME": str(home)},
        input=b"".join(json.dumps(m).encode("utf-8") + b"\n" for m in messages),
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    err = done.stderr.decode("utf-8")
    assert f"[agent6] WARNING: sandbox.extra_read_paths grants {str(home)!r}, your home" in err
    replies = [json.loads(line) for line in done.stdout.splitlines()]
    assert [(r["jsonrpc"], r["id"]) for r in replies] == [("2.0", 1), ("2.0", 2)]


def _serve_once(
    cwd: pathlib.Path, toml: str, call: dict[str, object]
) -> subprocess.CompletedProcess[bytes]:
    """Run `agent6 mcp serve` under the config with one request on stdin."""
    cfg_path = cwd.parent / "serve.toml"
    cfg_path.write_text(toml, encoding="utf-8")
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "from agent6.ui.cli import entry; raise SystemExit(entry.main())",
            "mcp",
            "serve",
            "--config",
            str(cfg_path),
        ],
        cwd=cwd,
        input=json.dumps(call).encode("utf-8") + b"\n",
        capture_output=True,
        timeout=60,
        check=False,
    )


def _touch_call(marker: pathlib.Path) -> dict[str, object]:
    """Return a `run_in_sandbox` request that creates the marker file."""
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "run_in_sandbox", "arguments": {"argv": ["touch", str(marker)]}},
    }


def test_mcp_serve_refuses_container_isolation_before_any_command(tmp_path: pathlib.Path) -> None:
    """Under `container`, `mcp serve` ran `run_in_sandbox` on this host with no jail."""
    ws = tmp_path / "ws"
    ws.mkdir()
    marker = tmp_path / "ran"
    done = _serve_once(
        ws, '[sandbox]\nisolation = "container"\nrun_commands = "allow"\n', _touch_call(marker)
    )
    assert done.returncode == 2
    assert done.stdout == b""
    assert done.stderr.decode("utf-8") == (
        "REFUSING: sandbox.isolation = 'container' is for runs: `agent6 mcp serve` runs its"
        " commands on this host. Set sandbox.isolation to a local level to serve, or serve from"
        " inside the container, such as `docker exec -i <container> agent6 mcp serve`.\n"
    )
    assert not marker.exists()


def test_mcp_serve_refuses_a_config_a_run_refuses(tmp_path: pathlib.Path) -> None:
    """`mcp serve` started under a config every run and `exec` refuse at start."""
    ws = tmp_path / "container"
    ws.mkdir()
    marker = tmp_path / "ran"
    toml = f'[sandbox]\nrun_commands = "allow"\nhide_paths = ["{ws}"]\n'
    done = _serve_once(ws, toml, _touch_call(marker))
    assert done.returncode == 2
    assert done.stdout == b""
    err = done.stderr.decode("utf-8")
    prefix = f"REFUSING: the workspace {str(ws)!r} is under {str(ws)!r}"
    assert err.startswith(prefix), err
    assert "container" not in err.removeprefix(prefix)
    assert not marker.exists()
