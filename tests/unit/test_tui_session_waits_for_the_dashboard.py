# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`run --tui` proceeds only once the dashboard holds the terminal.

An approval asked before the dashboard registered as a front-end fell to the terminal
prompt, which read the same tty as the dashboard: the gate's baseline run asks at once, so
every keystroke raced between the two readers and the row answered nothing.
"""

from __future__ import annotations

import json
import os
import pathlib
import signal
import subprocess
import threading
import time
import types
from collections.abc import Callable
from typing import Any, override

import pytest

from agent6 import paths
from agent6.sessions import process
from agent6.ui import spawn
from agent6.ui.cli import live, session_prompt
from tests import changed_tree, view_env
from tests.unit import test_driver_change as drivers
from tests.unit import test_session_role as roles
from tests.unit.test_driver_change import Endpoint, endpoint  # noqa: F401  # fixture
from tests.unit.test_session_role import repo  # noqa: F401  # fixture


class _Dashboard:
    """A spawned dashboard that registers as a front-end a little after it starts."""

    def __init__(self, session_dir: pathlib.Path) -> None:
        self.returncode: int | None = None
        self._session_dir = session_dir
        threading.Timer(0.3, self._register).start()

    def _register(self) -> None:
        process.register_frontend(self._session_dir, os.getpid())

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.returncode = 0
        return 0

    def send_signal(self, _sig: int) -> None:
        pass

    def terminate(self) -> None:
        pass

    def kill(self) -> None:
        pass


def test_the_run_starts_once_the_dashboard_is_a_live_front_end(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_dir = tmp_path / "run"
    session_dir.mkdir()

    def _popen(*_a: object, **_k: object) -> _Dashboard:
        return _Dashboard(session_dir)

    monkeypatch.setattr(live.subprocess, "Popen", _popen)
    started = time.monotonic()
    with view_env.tui_session(session_dir, enabled=True, config_paths=()):
        assert process.frontend_is_live(session_dir), "the block ran before the dashboard was up"
    assert time.monotonic() - started < 4.0, "the wait ends at the registration, not a deadline"


def test_a_dashboard_that_never_registers_does_not_hold_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dashboard that exits at once degrades to a run without it, as a spawn failure does."""
    session_dir = tmp_path / "run"
    session_dir.mkdir()

    class _Gone(_Dashboard):
        def __init__(self, session_dir: pathlib.Path) -> None:
            super().__init__(session_dir)
            self.returncode = 1

        @override
        def _register(self) -> None:
            pass

    def _popen(*_a: object, **_k: object) -> _Gone:
        return _Gone(session_dir)

    monkeypatch.setattr(live.subprocess, "Popen", _popen)
    started = time.monotonic()
    with view_env.tui_session(session_dir, enabled=True, config_paths=()):
        pass
    assert time.monotonic() - started < 2.0


def test_a_dashboard_slower_than_five_seconds_is_still_waited_for(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dashboard registering after 5 s was left behind.

    The run started without it, and its first approval prompt read the terminal the
    dashboard owned.
    """
    session_dir = tmp_path / "run"
    session_dir.mkdir()

    class _Clock:
        """Ten seconds pass per reading, so any deadline is behind the first check."""

        def __init__(self) -> None:
            self.now = 0.0

        def monotonic(self) -> float:
            self.now += 10.0
            return self.now

        def sleep(self, seconds: float) -> None:
            time.sleep(seconds)

    def _popen(*_a: object, **_k: object) -> _Dashboard:
        return _Dashboard(session_dir)

    monkeypatch.setattr(live.subprocess, "Popen", _popen)
    monkeypatch.setattr(live, "time", _Clock())
    with view_env.tui_session(session_dir, enabled=True, config_paths=()):
        assert process.frontend_is_live(session_dir), "the block ran before the dashboard was up"


_SUMMARY = "Token + cost summary:"


class _StandIn:
    """The view's process: the operator does something in it, then leaves."""

    def __init__(self, argv: list[str], operator: Callable[[pathlib.Path], None]) -> None:
        self.session_dir = pathlib.Path(argv[argv.index("--watch") + 1])
        self.returncode: int | None = None
        self.signals: list[int] = []
        self._operator = operator
        process.register_frontend(self.session_dir, os.getpid())

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None and timeout is None:
            self._operator(self.session_dir)
        self.returncode = 0
        return 0

    def send_signal(self, sig: int) -> None:
        self.signals.append(sig)


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> Callable[..., list[_StandIn]]:
    """Return a function that says what the operator does in the view of the next command."""

    def under(operator: Callable[[pathlib.Path], None]) -> list[_StandIn]:
        views: list[_StandIn] = []

        def spawn_view(argv: list[str], **_kwargs: object) -> _StandIn:
            assert "agent6.ui.tui" in argv
            views.append(_StandIn(argv, operator))
            return views[-1]

        names = types.SimpleNamespace(Popen=spawn_view, TimeoutExpired=subprocess.TimeoutExpired)
        monkeypatch.setattr(live, "subprocess", names)
        monkeypatch.setattr(live, "tui_has_terminal", lambda: True)
        monkeypatch.setattr(session_prompt, "prompting_is_possible", lambda: False)
        return views

    return under


def _rows(session_dir: pathlib.Path, kind: str) -> list[dict[str, Any]]:
    text = (session_dir / "logs.jsonl").read_text(encoding="utf-8")
    return [row for row in map(json.loads, text.splitlines()) if row["type"] == kind]


def _follow_up(session_dir: pathlib.Path, *flags: str) -> str:
    """Type a follow-up in the view, as it resumes the session, and wait for its end."""
    said = spawn.spawn_detached_resume(
        pathlib.Path.cwd(), session_dir.name, steer="Go on", flags=flags
    )
    changed_tree.wait_until_over(session_dir)
    return said


@pytest.mark.parametrize("command", ["run", "resume", "fork"])
def test_a_follow_up_typed_in_the_view_starts(
    endpoint: Endpoint,  # noqa: F811
    opened: Callable[..., list[_StandIn]],
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    """Each one was refused: the command waited for its view with the session's locks held."""
    if command != "run":
        assert drivers.run() == 0
    said: list[str] = []
    shown: list[str] = []

    def operator(session_dir: pathlib.Path) -> None:
        shown.append(capsys.readouterr().out)
        endpoint.script.append(lambda _request: ("read_file", {"path": "."}))
        said.append(_follow_up(session_dir, "--max-usd", "1.5"))

    (views, before) = (opened(operator), len(endpoint.calls))
    capsys.readouterr()
    argv = ["--tui", "--steer", "First"] if command != "run" else ["--tui"]
    code = (
        drivers.run("s-AAAAAA", *argv)
        if command == "run"
        else roles.cli(command, "s-AAAAAA", *argv)
    )
    assert (code, said) == (0, [""])
    session_dir = views[0].session_dir
    assert len(endpoint.calls) == before + 3, "the command's call and the two of the follow-up"
    (cap,) = [
        item
        for item in _rows(session_dir, "execution.settings")[-1]["settings"]
        if item["key"] == "budget.max_usd"
    ]
    assert (float(cap["value"]), cap["source"]) == (1.5, "flag")
    # The ending lines print once, after the view, with the figures of the command's execution.
    ending = capsys.readouterr().out
    assert _SUMMARY not in shown[0] and ending.count(_SUMMARY) == 1
    assert "calls=1 " in ending and "calls=2 " not in ending


def test_the_work_of_the_end_is_done_before_the_wait(
    endpoint: Endpoint,  # noqa: F811
    opened: Callable[..., list[_StandIn]],
) -> None:
    """The merge into the base and the stash of the operator's edit waited for the view."""
    endpoint.write('[git]\ndirty_tree = "stash"\nauto_merge = true\nauto_stash_pop = true\n')
    config = paths.global_config_path()
    config.write_text(config.read_text().replace('run_commands = "deny"', 'run_commands = "allow"'))
    listed = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True)
    tracked = pathlib.Path(listed.stdout.splitlines()[0])
    tracked.write_text("mine\n", encoding="utf-8")
    edit = {"path": "made.txt", "edits": [{"new_string": "made\n", "kind": "create"}]}
    endpoint.script.append(lambda _request: ("apply_edit", edit))
    seen: list[tuple[str, str, bool]] = []

    def operator(session_dir: pathlib.Path) -> None:
        head = subprocess.run(
            ["git", "ls-tree", "--name-only", "HEAD"], capture_output=True, text=True, check=True
        )
        held = process.read_live_worker_identity(session_dir) is not None
        seen.append((tracked.read_text(encoding="utf-8"), head.stdout, held))

    opened(operator)
    assert drivers.run("s-AAAAAA", "--tui") == 0
    ((mine, tree, held),) = seen
    assert (mine, held) == ("mine\n", False) and "made.txt" in tree.splitlines()


def test_the_exit_status_is_that_of_the_commands_own_execution(
    endpoint: Endpoint,  # noqa: F811
    opened: Callable[..., list[_StandIn]],
) -> None:
    """A follow-up that fails leaves the command's status as it was."""
    reasons: list[str] = []

    def operator(session_dir: pathlib.Path) -> None:
        past_max_turns = 4
        endpoint.script.extend([lambda _request: ("read_file", {"path": "."})] * past_max_turns)
        assert _follow_up(session_dir) == ""
        reasons.extend(row["reason"] for row in _rows(session_dir, "session.stop"))

    opened(operator)
    assert drivers.run("s-AAAAAA", "--tui") == 0
    assert reasons == ["finish_session", "max_turns"]


@pytest.mark.parametrize("sent", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("twice", [False, True])
def test_a_signal_during_the_wait_takes_the_view_down(
    endpoint: Endpoint,  # noqa: F811
    opened: Callable[..., list[_StandIn]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sent: signal.Signals,
    twice: bool,
) -> None:
    """The ending lines print and the status stays; SIGTERM left the view on the terminal."""

    def interrupt(*_args: object) -> None:
        os.kill(os.getpid(), sent)
        time.sleep(5)
        pytest.fail("the signal did not end the wait")

    if twice:
        monkeypatch.setattr(_StandIn, "send_signal", interrupt)
    before = signal.getsignal(signal.SIGTERM)
    # A test worker ignores SIGINT; a command that a shell starts does not.
    ignored = signal.signal(signal.SIGINT, signal.default_int_handler)
    views = opened(interrupt)
    try:
        assert drivers.run("s-AAAAAA", "--tui") == 0
    finally:
        signal.signal(signal.SIGINT, ignored)
    captured = capsys.readouterr()
    assert captured.out.count(_SUMMARY) == 1
    assert captured.err.endswith("\n[agent6] run had ended; its result stands\n") == twice
    assert views[0].signals == ([] if twice else [signal.SIGINT])
    assert signal.getsignal(signal.SIGTERM) is before
    assert endpoint.calls
