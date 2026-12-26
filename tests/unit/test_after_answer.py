# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Follow-ups after a real run answers, against a scripted provider."""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import pty
import select
import subprocess
import sys
import time

import pytest

from agent6 import paths
from agent6.app.session import setup as session_setup
from agent6.config import layer
from agent6.sessions import layout
from agent6.ui import spawn
from agent6.ui.tui import app as tui_app
from agent6.ui.tui import composer
from agent6.ui.web import actions
from agent6.viewmodel.session import state
from tests import child_env, launch_env
from tests.unit import test_tty_prompt

_SESSION = "after-answer-AAAAAA"
_START = ("run", "--session-id", _SESSION, "Read the index")
_TASK = "Check the index links"
_NEXT = b"next (/exit to finish):"
_APPROVAL = b"[y/N/a/d]"


def _prepare(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, url: str, *, ask: bool = False
) -> layout.SessionLayout:
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("AGENT6_ALLOW_ROOT", "1")
    cfg = tmp_path / "config" / "agent6" / "config.toml"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg.parent.parent))
    cfg.parent.mkdir(parents=True, exist_ok=True)
    policy = "ask" if ask else "allow"
    gate = "command = []" if ask else 'command = ["true"]'
    verify = "" if ask else 'verify = "finish"\n'
    cfg.write_text(
        f'[providers.test]\nbackend = "openai"\nbase_url = "{url}"\nauth_style = "none"\n'
        '[models.default]\nmodel = "test/smoke"\n'
        f"[models.worker]\ndecompose = false\n{verify}"
        f'[sandbox]\nisolation = "none"\nprotect_git = "off"\nrun_commands = "{policy}"\n'
        '[git]\ncontrol = "model"\n[review]\nwhen = "never"\n'
        f"[harness.verify]\n{gate}\n"
    )
    session_setup.apply_git_ops_policy(layer.load_effective(repo, ()).config)
    return layout.SessionLayout(paths.state_dir(repo), _SESSION)


def _terminal(args: tuple[str, ...], *answers: tuple[bytes, str]) -> bytes:
    """Drive each prompt separately so a repeated prompt cannot eat the next answer."""
    exe = spawn.agent6_exe()
    pid, master = pty.fork()
    if pid == 0:  # pragma: no cover
        if not pathlib.Path("/dev/tty").exists():
            # A jail can expose the PTY slave without the /dev/tty alias.
            script = (
                "import os; from agent6 import portable; "
                "from agent6.ui.cli import entry, steer_tty; "
                "steer_tty.TTY_PATH = os.ttyname(0); "
                "portable.has_controlling_tty = lambda: os.tcgetpgrp(0) == os.getpgrp(); "
                "raise SystemExit(entry.cli_main())"
            )
            os.execv(sys.executable, [sys.executable, "-c", script, *args])
        os.execv(exe, [exe, *args])
    deadline = time.monotonic() + 60
    captured = b""
    try:
        for prompt, answer in answers:
            output = b""
            while prompt not in output and _APPROVAL not in output and time.monotonic() < deadline:
                if select.select([master], [], [], 0.5)[0]:
                    try:
                        output += os.read(master, 4096)
                    except OSError:
                        break
            assert prompt in output, output.decode(errors="replace")
            captured += output
            os.write(master, (answer + "\n").encode())
    finally:
        code = test_tty_prompt._reap(pid, deadline if sys.exception() is None else 0)
        os.close(master)
    assert code == 0
    return captured


def _resume(argv: list[str], cwd: pathlib.Path, **_kwargs: object) -> str:
    """Wait for the detached command to finish so the whole journal is ready to read."""
    result = subprocess.run(
        argv,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return result.stderr if result.returncode else ""


async def _submit(run: layout.SessionLayout) -> None:
    app = tui_app.Agent6TUI(run.session_dir)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        bar = app._conv.query_one("#conv-input", composer.SteerInput)
        assert bar.mode == "resume"
        bar.focus()
        bar.load_text(f"/task {_TASK}")
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        assert not bar.text


@pytest.mark.filterwarnings(
    "ignore:This process.*is multi-threaded, use of fork:DeprecationWarning"
)
@pytest.mark.parametrize(
    "surface", [pytest.param("cli", marks=pytest.mark.needs_pty), "tui", "web"]
)
def test_task_after_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, surface: str
) -> None:
    """An ended run refused /task instead of focusing the new task on the first call."""
    passed = ("update_task", {"id": "0002", "status": "passed"})
    with launch_env.scripted_provider([launch_env.FINISH, passed, launch_env.FINISH]) as (
        url,
        calls,
    ):
        run = _prepare(tmp_path, monkeypatch, url)
        if surface == "cli":
            confirm = (b"Continue? [y/N]", "y")
            _terminal(_START, confirm, (_NEXT, f"/task {_TASK}"), confirm, (_NEXT, "/exit"))
        else:
            assert not _resume([spawn.agent6_exe(), *_START], pathlib.Path.cwd())
            monkeypatch.setattr(spawn, "spawn_and_confirm", _resume)
            if surface == "tui":
                asyncio.run(_submit(run))
            else:
                ok, message = actions.resume_run(pathlib.Path.cwd(), _SESSION, f"/task {_TASK}")
                assert ok, message
        events = [json.loads(line) for line in run.logs_path.read_text().splitlines()]
        first = next(i for i, row in enumerate(events) if row["type"] == "session.stop")
        assert events[first]["verification"] == "passed"
        assert state.fold_session(events[:first]).tasks[0].status == "passed"
        assert [t.title for t in state.fold_session(events).tasks] == [_START[-1], _TASK]
        messages = str(calls[1]["messages"])
        assert f'<harness topic="focus">Current task (0002):</harness> {_TASK}' in messages
        assert f"/task {_TASK}" not in messages
        assert not any(row["type"] == "steer.injected" for row in events)


@pytest.mark.needs_pty
@pytest.mark.filterwarnings(
    "ignore:This process.*is multi-threaded, use of fork:DeprecationWarning"
)
def test_allow_all_lasts_one_command(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next prompt lost the command grant; a new CLI invocation must still clear it."""
    command = ("run_command", {"argv": ["true"]})
    with launch_env.scripted_provider([command, launch_env.FINISH] * 3) as (url, calls):
        run = _prepare(tmp_path, monkeypatch, url, ask=True)
        first = _terminal(_START, (_APPROVAL, "a"), (_NEXT, "Check again"), (_NEXT, "/exit"))
        assert len(calls) == 4
        explicit = _terminal(
            ("resume", _SESSION, "--steer=Check again"), (_APPROVAL, "y"), (_NEXT, "/exit")
        )
        assert first.count(b"models.default.model=") == 1, first  # one start line
        assert b"resume session id:" not in first
        assert b"resume session id:" in explicit
        assert explicit.count(b"models.default.model=") == 1
        events = [json.loads(line) for line in run.logs_path.read_text().splitlines()]
        assert [
            row["ok"]
            for row in events
            if row["type"] == "tool.result" and row["name"] == "run_command"
        ] == [True] * 3
