# SPDX-License-Identifier: Apache-2.0
"""Linux ties each child to the watch thread that started it."""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

import pytest

from agent6.sessions import process

_CHILD = """
import os, time
from pathlib import Path
from agent6.app import execution_finish
from agent6.sessions import event_log
from agent6.ui import steer
events = event_log.EventSink(Path('logs.jsonl'))
restore = steer.stop_on_sigterm()
try:
    Path('pid').write_text(str(os.getpid()))
    Path('ready').touch()
    time.sleep(60)
except KeyboardInterrupt as exc:
    execution_finish.journal_escape(events, exc, execution_id='child', last_turn=1)
finally:
    restore()
"""
_PARENT = """
import os, sys, threading, time
from pathlib import Path
from agent6.ui import spawn
def watch(directory):
    spawn.spawn_child(
        [sys.executable, '-c', sys.argv[1]], directory,
        ready=lambda _: directory if (directory / 'ready').exists() else None,
        stop_reason=lambda _: '', env={**os.environ, 'AGENT6_CHILD': '1'},
    )
    time.sleep(60)
for name in sys.argv[2:]:
    threading.Thread(target=watch, args=(Path(name),)).start()
"""


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux PR_SET_PDEATHSIG")
def test_every_child_records_the_death_of_its_threaded_parent(tmp_path: pathlib.Path) -> None:
    """A dying watch could signal a child while the parent PID still matched."""
    missing: list[str] = []
    for run in range(20):
        children = [tmp_path / f"{run}-{n}" for n in range(2)]
        for directory in children:
            directory.mkdir()
        parent = subprocess.Popen([sys.executable, "-c", _PARENT, _CHILD, *children])
        try:
            deadline = time.monotonic() + 20
            while not all((d / "ready").exists() for d in children):
                assert parent.poll() is None and time.monotonic() < deadline
                time.sleep(0.02)
        finally:
            parent.kill()
            assert parent.wait(timeout=5) == -signal.SIGKILL
        deadline = time.monotonic() + 10
        for directory in children:
            pid = int((directory / "pid").read_text())
            while process.pid_alive(pid) and time.monotonic() < deadline:
                time.sleep(0.02)
            if process.pid_alive(pid):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
            log = directory / "logs.jsonl"
            if not log.exists() or not any(
                json.loads(line).get("stopped_by") == "parent_exit"
                for line in log.read_text().splitlines()
            ):
                missing.append(directory.name)
    assert not missing, f"{len(missing)} children lost the cause: {missing}"
