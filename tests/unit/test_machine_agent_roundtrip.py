# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Subprocess round-trip for the four-seam machine-agent IPC.

The real subprocess runs on a request that refuses (no API key or network needed) and exits 0 with a
`result.json` that validates back; a preflight refusal is salvaged into a written `error` result.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest

from agent6.app.machine import agent
from agent6.machine import contracts


def _round_trip(
    tmp_path: pathlib.Path, req: agent.MachineAgentRequest
) -> tuple[int, contracts.AgentExecResult | None]:
    req_file = tmp_path / "request.json"
    out_file = tmp_path / "result.json"
    req_file.write_text(req.model_dump_json(), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "agent6.ui.cli.machine_agent", str(req_file), str(out_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    result = (
        contracts.AgentExecResult.model_validate_json(out_file.read_text(encoding="utf-8"))
        if out_file.is_file()
        else None
    )
    return proc.returncode, result


def test_network_refusal_writes_a_valid_error_result(tmp_path: pathlib.Path) -> None:
    # network='session' on 'partial' is unenforceable: refused before any provider call.
    cwd = tmp_path / "repo"
    cwd.mkdir()
    req = agent.MachineAgentRequest(
        cwd=cwd,
        root=cwd,
        overlay={"sandbox": {"network": "session"}},
        isolation="partial",
        transcript_dir=cwd / "transcripts",
        request=contracts.AgentRequest(prompt="hi", timeout_s=30.0, mode="read_only"),
    )
    rc, result = _round_trip(tmp_path, req)
    assert rc == 0
    assert result is not None, "the subprocess must WRITE result.json, not crash"
    assert result.reason == "error"
    assert result.payload is None


def test_config_error_is_salvaged_not_a_traceback(tmp_path: pathlib.Path) -> None:
    # A bad [config] overlay lands as an `error` result, not a pydantic traceback with no result.
    cwd = tmp_path / "repo"
    cwd.mkdir()
    req = agent.MachineAgentRequest(
        cwd=cwd,
        root=cwd,
        overlay={"budget": {"max_tokens_fallback": -5}},
        isolation="none",
        transcript_dir=cwd / "transcripts",
        request=contracts.AgentRequest(prompt="hi", timeout_s=30.0, mode="read_only"),
    )
    rc, result = _round_trip(tmp_path, req)
    assert rc == 0
    assert result is not None and result.reason == "error"


def test_machine_agent_child_dies_with_its_parent(tmp_path: pathlib.Path) -> None:
    """PDEATHSIG ties the spawned tree to the supervisor: kill the parent and the child goes too."""
    import contextlib
    import os
    import signal
    import textwrap
    import time

    if sys.platform != "linux":
        pytest.skip("PDEATHSIG is Linux-only")
    parent_src = textwrap.dedent(
        """
        import os, subprocess, sys, time
        from agent6.sandbox import jail_launcher

        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            start_new_session=True,
            preexec_fn=jail_launcher.die_with_parent(os.getpid()),
        )
        print(child.pid, flush=True)
        time.sleep(60)
        """
    )
    parent = subprocess.Popen(
        [sys.executable, "-P", "-c", parent_src], stdout=subprocess.PIPE, text=True
    )
    assert parent.stdout is not None
    child_pid = int(parent.stdout.readline())
    try:
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                state = (
                    pathlib.Path(f"/proc/{child_pid}/status")
                    .read_text(encoding="utf-8")
                    .splitlines()
                )
                if any(ln.startswith("State:") and "Z" in ln.split()[1] for ln in state):
                    return  # dead (zombie awaiting an unrelated reaper)
            except OSError:
                return  # gone entirely
            time.sleep(0.05)
        pytest.fail("the child survived its parent's death")
    finally:
        with contextlib.suppress(OSError):
            os.kill(child_pid, signal.SIGKILL)
