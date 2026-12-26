# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Run one machine `agent` state as a subprocess.

Invoked as `python -m agent6.ui.cli.machine_agent <request.json> <result.json>`: validates
the `MachineAgentRequest`, runs `agent6.app.machine.agent.run_one` with the live-view console
attached, and writes the `AgentExecResult`. The engine enforces the timeout by killing this
process, which gives true mid-call cancellation.
"""

from __future__ import annotations

import os
import pathlib
import sys

from agent6 import host_path
from agent6.app.machine import agent
from agent6.sessions import event_log
from agent6.ui.cli import common, live, terminal_guard


def main() -> int:
    """Run the request in argv[1] and write the result to argv[2].

    Returns:
        The exit code; 1 when the per-state journal could not be written.
    """
    req = agent.MachineAgentRequest.model_validate_json(pathlib.Path(sys.argv[1]).read_bytes())
    host_path.drop_workspace(req.root)
    view = live.console_view("run", session_id="")
    try:
        out = agent.run_one(req, attach_console=lambda events: events.subscribe(view))
    except event_log.EventWriteError as exc:
        # Off the CLI dispatch backstop, a raw traceback would leave the engine a bare "error".
        common.error(f"{exc}")
        return 1
    pathlib.Path(sys.argv[2]).write_text(out.model_dump_json(), encoding="utf-8")
    try:
        view.close()
    except OSError:
        # The flush at exit would fail too: exit 120, which the engine reads as a failed state.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return 0


if __name__ == "__main__":
    with terminal_guard.guarded_terminal():
        raise SystemExit(main())
