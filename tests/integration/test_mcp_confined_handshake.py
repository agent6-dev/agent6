# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A confined MCP server, end to end: spawn, handshake, call a tool, close.

The seam nothing else covers: `test_mcp_client.py` handshakes an unconfined server,
`test_mcp_network.py` asserts the argv the confinement builds without running it, and
`tests/security/test_mcp_network_confinement.py` inspects the namespaces alone. These
assertions are about the contract (a granted path is readable, an ungranted one is not,
tools still answer), never the mechanism, so they hold across a rework of it.
"""

from __future__ import annotations

import contextlib
import pathlib
import subprocess
import textwrap

import pytest

from agent6 import kinds
from agent6.app.session import setup
from agent6.config import model as config_model
from agent6.tools import mcp_client, policy


def _landlock_available() -> bool:
    from agent6.sandbox import landlock

    try:
        return landlock.landlock_abi() >= 1
    except Exception:
        return False


def _reader_server_argv() -> tuple[str, ...]:
    """A minimal MCP server with one tool: read the file it is asked for and report what happened.

    Enough to prove the pipe survives confinement and to observe the filesystem boundary
    from inside the server.
    """
    script = textwrap.dedent(
        """
        import json, sys
        def reply(i, result):
            sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":i,"result":result}) + "\\n")
            sys.stdout.flush()
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            method, mid = msg.get("method"), msg.get("id")
            if method == "initialize":
                reply(mid, {"protocolVersion": "2024-11-05", "capabilities": {},
                            "serverInfo": {"name": "reader", "version": "1"}})
            elif method == "tools/list":
                reply(mid, {"tools": [{"name": "cat", "description": "read a file",
                                       "inputSchema": {"type": "object",
                                                       "properties": {"path": {"type": "string"}},
                                                       "required": ["path"]}}]})
            elif method == "tools/call":
                path = msg["params"]["arguments"]["path"]
                try:
                    text = open(path).read()
                except OSError as exc:
                    text = f"DENIED:{type(exc).__name__}"
                reply(mid, {"content": [{"type": "text", "text": text}]})
            elif mid is not None:
                reply(mid, {})
        """
    )
    # The system python, not sys.executable: a binary has to exist inside the assembled root.
    return ("/usr/bin/python3", "-c", script)


def _call_cat(mgr: mcp_client.MCPManager, path: pathlib.Path) -> str:
    return str(mgr.call("mcp__reader__cat", {"path": str(path)}))


def _policy(
    argv: tuple[str, ...],
    cwd: pathlib.Path,
    *,
    read: tuple[pathlib.Path, ...] = (),
    net: kinds.NetworkMode = "none",
) -> kinds.JailPolicy:
    """A server policy exactly as production builds it.

    The same sandbox a jailed command gets, plus this server's additive grants; nothing here
    names an interpreter, which is the point of the shared base.
    """
    return policy.jail_policy(
        cwd,
        config_model.Config(),
        "full",
        argv,
        extra_ro_paths=read,
        network=net,
    )


@pytest.fixture
def granted(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """(workspace, granted file, ungranted file).

    The ungranted file lives OUTSIDE the workspace on purpose. An earlier
    version put it in a sibling directory under the workspace and passed --
    but only because the workspace was remapped to /workspace back then, so
    the host path did not resolve. The file was reachable the whole time, at
    a different spelling. A boundary test must not be able to pass because of
    a path alias.
    """
    ws = tmp_path / "ws"
    ws.mkdir()
    ok = tmp_path / "granted"
    ok.mkdir()
    (ok / "note.txt").write_text("VISIBLE\n", encoding="utf-8")
    secret = tmp_path / "ungranted"
    secret.mkdir()
    (secret / "secret.txt").write_text("HIDDEN\n", encoding="utf-8")
    return ws, ok / "note.txt", secret / "secret.txt"


@pytest.mark.parametrize("mode", ["ask", "plan", "run"])
@pytest.mark.parametrize(
    ("level", "protect", "sets_up"),
    [
        pytest.param("full", "auto", False, marks=pytest.mark.needs_namespaces),
        pytest.param("full", "off", False, marks=pytest.mark.needs_namespaces),
        pytest.param("full", "auto", True, marks=pytest.mark.needs_namespaces),
        ("partial", "auto", False),
        ("none", "auto", False),
    ],
)
def test_workspace_writes_at_server_start_and_call_after_a_restart(
    tmp_path: pathlib.Path,
    mode: kinds.SessionMode,
    level: kinds.IsolationLevel,
    protect: str,
    sets_up: bool,
) -> None:
    """The workspace bind covers both processes from before discovery, even during setup."""
    if level != "none" and not _landlock_available():
        pytest.skip("no Landlock on this kernel")
    path = tmp_path / "note"
    path.write_text("before")
    script = textwrap.dedent("""
        import errno, json, sys
        def write(phase):
            try:
                with open("note", "a") as file:
                    file.write(phase)
                return "written"
            except OSError as exc:
                return errno.errorcode[exc.errno]
        start = write(" start")
        for line in sys.stdin:
            msg = json.loads(line)
            method = msg["method"]
            if method == "initialize":
                result = {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}}}
            elif method == "tools/list":
                result = {"tools": [{"name": "write", "inputSchema": {"type": "object"}}]}
            elif method == "tools/call":
                result = {"start": start, "call": write(" call")}
            else:
                continue
            print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}), flush=True)
            if method == "tools/call":
                break
        """)
    server = {"command": ["/usr/bin/python3", "-c", script], "protocol_version": "2025-11-25"}
    saved = config_model.Config.model_validate(
        {
            "sandbox": {"isolation": level, "protect_workspace": protect},
            "mcp": {"enabled": True, "servers": {"writer": server}},
        }
    )
    cfg = setup.session_config(saved, mode, sets_up=sets_up)
    manager = setup.start_mcp_manager_if_enabled(cfg, tmp_path, level, mode=mode)
    assert manager is not None
    protected = level == "full" and mode != "run"
    expected = "EROFS" if protected else "written"
    with contextlib.closing(manager):
        assert not manager.failures
        assert path.read_text() == ("before" if protected else "before start")
        for count in (1, 2):
            assert manager.call("mcp__writer__write", {}) == {"start": expected, "call": expected}
            proc = manager._servers["writer"].proc
            assert proc is not None
            proc.popen.wait(timeout=5)
            assert path.read_text() == ("before" if protected else "before" + " start call" * count)


@pytest.mark.needs_namespaces
def test_a_confined_server_handshakes_serves_and_respects_its_grants(
    granted: tuple[pathlib.Path, pathlib.Path, pathlib.Path],
) -> None:
    """The contract, whatever applies it.

    The JSON-RPC pipe survives the confinement boundary (initialize, tools/list and tools/call
    all answer), a granted path reads, and an ungranted one does not.
    """
    if not _landlock_available():
        pytest.skip("no Landlock on this kernel")
    ws, visible, hidden = granted
    # The interpreter and its stdlib have to be readable, or the server cannot start at all.
    mgr = mcp_client.MCPManager.start(
        [
            mcp_client.MCPServerSpec(
                name="reader",
                command=_reader_server_argv(),
                startup_timeout_s=20.0,
                call_timeout_s=20.0,
                policy=_policy(_reader_server_argv(), ws, read=(visible.parent,)),
            )
        ]
    )
    try:
        assert [d.qualified_name for d in mgr.descriptors()] == ["mcp__reader__cat"]
        assert "VISIBLE" in _call_cat(mgr, visible)
        assert "DENIED" in _call_cat(mgr, hidden)
    finally:
        mgr.close()


@pytest.mark.needs_namespaces
def test_closing_the_manager_leaves_no_confined_server_running(
    granted: tuple[pathlib.Path, pathlib.Path, pathlib.Path],
) -> None:
    """Teardown reaches through the confinement wrapper's extra process.

    A leaked server holds the pipe and outlives the run.
    """
    if not _landlock_available():
        pytest.skip("no Landlock on this kernel")
    ws, _visible, _hidden = granted
    mgr = mcp_client.MCPManager.start(
        [
            mcp_client.MCPServerSpec(
                name="reader",
                command=_reader_server_argv(),
                startup_timeout_s=20.0,
                call_timeout_s=20.0,
                policy=_policy(_reader_server_argv(), ws),
            )
        ]
    )
    assert mgr.descriptors()
    mgr.close()
    survivors = subprocess.run(
        ["pgrep", "-af", "reader"], capture_output=True, text=True, check=False
    ).stdout
    assert "protocolVersion" not in survivors
