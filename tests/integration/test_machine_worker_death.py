# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A real machine through a kill, a resume and a stop, as the CLI, the TUI and the web read it."""

from __future__ import annotations

import asyncio
import json
import pathlib
import re
import subprocess
import sys
import threading
import time
from typing import Any

import pytest
from textual import app as textual_app
from textual import widgets

from agent6 import paths
from agent6.machine import semantics
from agent6.sessions import process
from agent6.ui.cli import entry
from agent6.ui.tui import machines
from tests.tui import waits
from tests.web import signin, test_web_browser

port = test_web_browser.port

# `hold` runs until the file `go` exists.
GATE = """
machine = "gate"
version = 1
initial = "hold"

[budget]
max_transitions = 10

[states.hold]
kind = "tool"
command = ["sh", "-c", "until [ -e go ]; do sleep 0.05; done"]
timeout_s = 60
on = { ok = "next", nonzero = "next", timeout = "next" }

[states.next]
kind = "tool"
command = ["true"]
timeout_s = 60
on = { ok = "done", nonzero = "done", timeout = "done" }

[states.done]
kind = "terminal"
status = "ok"
reason = "held"
"""


def _start(repo: pathlib.Path, instance: pathlib.Path) -> subprocess.Popen[bytes]:
    """Run `agent6 machine run gate`, its output in `run.out`, until it is the machine's worker."""
    agent6 = pathlib.Path(sys.executable).with_name("agent6")
    argv = [str(agent6), "--config", str(repo / "config.toml"), "machine", "run", "gate"]
    with (repo / "run.out").open("wb") as out:
        worker = subprocess.Popen(argv, cwd=repo, stdout=out, stderr=out)
    deadline = time.monotonic() + 60
    while process.read_worker_pid(instance) != worker.pid:
        assert worker.poll() is None and time.monotonic() < deadline, (repo / "run.out").read_text()
        time.sleep(0.05)
    return worker


async def _tui(repo: pathlib.Path, instance: pathlib.Path) -> tuple[str, str]:
    """Return the status in the Machines page's row and in the watch's header."""
    host = textual_app.App[None]()
    async with host.run_test(size=(140, 40)) as pilot:
        host.push_screen(machines.MachinesScreen(paths.state_dir(repo), repo))
        page = await waits.mounted(pilot, machines.MachinesScreen)
        row = page.query_one("#machines", widgets.DataTable).get_row_at(0)
        spec = semantics.load_machine(repo / "gate.asm.toml")
        host.push_screen(machines.MachineWatchScreen(instance, spec, repo))
        watch = await waits.mounted(pilot, machines.MachineWatchScreen)
        head = str(watch.query_one("#mw-head", widgets.Static).render())
    return str(row[1]), re.split(r" {3}", head)[1]


def _web(port: int, path: str) -> dict[str, Any]:
    """Return the JSON the web server answers for the path."""
    conn = signin.SignedIn(port)
    try:
        conn.request("GET", path)
        return json.loads(conn.getresponse().read())
    finally:
        conn.close()


def _shown(
    repo: pathlib.Path, instance: pathlib.Path, port: int, capsys: pytest.CaptureFixture[str]
) -> dict[str, str]:
    """Return the status each surface shows for the one machine, by surface."""
    capsys.readouterr()
    assert entry.main(["machine", "status", "gate"]) == 0
    status = re.findall(r"^  status: (.*)$", capsys.readouterr().out, re.MULTILINE)
    assert entry.main(["machine", "list"]) == 0
    _heading, listed = capsys.readouterr().out.splitlines()
    page, watch = asyncio.run(_tui(repo, instance))
    return {
        "machine status": ", ".join(status),
        "machine list": re.split(r" {2,}", listed)[1],
        "TUI machines page": page,
        "TUI machine watch": watch,
        "web list": _web(port, "/api/hub")["machines"][0]["status_label"],
        "web page": _web(port, "/api/machine/gate")["status_label"],
    }


def test_a_killed_machine_reads_dead_until_it_resumes_and_a_stopped_one_stopped(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    port: int,
) -> None:
    """Every surface called a killed worker's machine `stopped`, as one stopped on purpose."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "gate.asm.toml").write_text(GATE, encoding="utf-8")
    (tmp_path / "config.toml").write_text('[sandbox]\nisolation = "none"\n', encoding="utf-8")
    instance = paths.state_dir(tmp_path) / "machines" / "gate"
    try:
        worker = _start(tmp_path, instance)
        killer = threading.Timer(1.0, worker.kill)  # SIGKILL, while `attach` follows
        killer.start()
        assert entry.main(["attach", "gate"]) == 1
        assert capsys.readouterr().err.endswith(
            "\nDEAD in 'hold': worker exited without finishing (crashed or killed);"
            " resume with `agent6 machine run gate`\n"
        )
        killer.join()
        worker.wait()
        shown = _shown(tmp_path, instance, port, capsys)
        assert shown == dict.fromkeys(shown, "dead")

        worker = _start(tmp_path, instance)
        assert entry.main(["machine", "stop", "gate"]) == 0
    finally:
        (tmp_path / "go").touch()  # a killed worker's tool ends too
    assert worker.wait(timeout=60) == 0
    said = (tmp_path / "run.out").read_text(encoding="utf-8")
    # The stop can land before the resumed worker's first boundary check: either state will do.
    assert "STOPPED: gate parked in " in said
    shown = _shown(tmp_path, instance, port, capsys)
    assert shown == dict.fromkeys(shown, "stopped")
