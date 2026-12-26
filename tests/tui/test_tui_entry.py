# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""How the TUI starts and ends: `agent6 tui`, `attach --tui` and `python -m agent6.ui.tui`."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import pathlib
import tempfile
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from textual import app as textual_app

from agent6 import paths
from agent6.app.session import setup as session_setup
from agent6.machine import journal as machine_journal
from agent6.sessions import layout
from agent6.ui import spawn
from agent6.ui.cli import entry, live
from agent6.ui.cli import run as cli_run
from agent6.ui.tui import __main__ as tui_entry
from agent6.ui.tui import app as tui_app
from agent6.ui.tui import conversation, home, machines
from agent6.vcs.git import policy as git_policy
from tests.tui import test_machines, waits
from tests.unit import test_cli_sessions_list

_HEADER_VALUE = "DUMMY-NOT-A-REAL-SECRET"
# The transport owns this header, so the config does not load.
_BAD_CONFIG = f'''
[providers.local]
backend = "openai"
auth_style = "none"
base_url = "http://127.0.0.1:9/v1"
extra_headers = {{ "X-Api-Key" = "{_HEADER_VALUE}" }}
'''


async def _look(pilot: Any) -> None:
    """Wait until the view is up."""
    await pilot.pause()


def _open(
    how: str,
    repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    act: Callable[[Any], Awaitable[None]] = _look,
) -> int:
    """Return the exit code of a TUI started one of its ways, over the session `r1` or a machine.

    Each view runs without a terminal and leaves after the act.
    """

    async def leave(pilot: Any) -> None:
        await act(pilot)
        pilot.app.exit()

    monkeypatch.chdir(repo)
    monkeypatch.setattr(live, "tui_has_terminal", lambda: True)
    monkeypatch.setattr(
        textual_app.App,
        "run",
        functools.partialmethod(textual_app.App.run, headless=True, auto_pilot=leave),
    )
    runs = paths.state_dir(repo) / "sessions" / "runs"
    test_cli_sessions_list._run(runs, "r1")
    machine = layout.machines_root(paths.state_dir(repo)) / "tiny"
    journal = machine_journal.MachineJournal(machine)
    journal.ensure_dirs()
    journal.begin(machine="tiny", version=1)
    (machine / "machine.asm.toml").write_text(test_machines.TINY, encoding="utf-8")
    if how == "module":
        return tui_entry.main(["--watch", str(runs / "r1")])
    return entry.run_guarded(lambda: entry.main(how.split()))


_WAYS = ("tui", "tui r1", "attach --tui r1", "module")
_MACHINE = "attach --tui tiny"


@pytest.mark.parametrize("how", [*_WAYS, _MACHINE])
def test_a_config_that_does_not_load_refuses_before_a_view_opens(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    how: str,
) -> None:
    """The view crashed on it: 300 lines of traceback, the header values among them, and exit 0."""
    config = paths.repo_config_path(tmp_path)
    config.parent.mkdir(parents=True)
    config.write_text(_BAD_CONFIG, encoding="utf-8")

    assert _open(how, tmp_path, monkeypatch) == 2

    said = capsys.readouterr()
    first, *rest = said.err.splitlines()
    prefix = "agent6 tui: " if how == "module" else "ERROR: "
    assert first == f"{prefix}Config validation failed: (merged config layers)"
    assert len(rest) == 3 and str(config) in rest[1]
    assert _HEADER_VALUE not in said.out + said.err


@pytest.mark.parametrize("how", [*_WAYS, _MACHINE])
def test_a_view_the_operator_leaves_exits_0(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    assert _open(how, tmp_path, monkeypatch) == 0


def _break(*_args: object, **_kwargs: object) -> None:
    """Fail with a config value among the frame's locals."""
    held = _HEADER_VALUE
    raise RuntimeError(f"the view broke over {len(held)} characters")


async def _crash(pilot: Any) -> None:
    """Wait for a view that fails at its start.

    A pause would paint the screen. One that failed to mount has no message loop, so nothing
    awaits the watcher that its first paint starts.
    """
    async with asyncio.timeout(waits.TIMEOUT_S):
        while pilot.app.return_code != 1:
            await asyncio.sleep(0.01)


async def _review(pilot: Any) -> None:
    """Start the review, whose call runs on a worker thread, and wait for the crash it makes."""
    await pilot.pause()
    pilot.app.action_review_run()
    await waits.wait_for(pilot, lambda: pilot.app.return_code == 1, "the worker's crash")


@pytest.mark.parametrize(
    ("how", "owner", "broken", "act"),
    [
        ("tui", home.HomeScreen, "_refresh_table", _crash),
        ("tui r1", conversation.ConversationScreen, "_reload", _crash),
        ("attach --tui r1", spawn, "run_cli_output", _review),
        (_MACHINE, machines.MachineWatchScreen, "_poll", _crash),
    ],
)
def test_a_crash_in_a_view_exits_1_and_saves_its_traceback(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    how: str,
    owner: object,
    broken: str,
    act: Callable[[Any], Awaitable[None]],
) -> None:
    """Textual returns None from a crashed app, which read as a quit: exit 0.

    Its own traceback printed the locals of every frame, a header value among them.
    """
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(owner, broken, _break)

    assert _open(how, tmp_path, monkeypatch, act) == 1

    said = capsys.readouterr()
    first, second, *_ = said.err.splitlines()
    assert first == "ERROR: unexpected RuntimeError: the view broke over 23 characters"
    (saved,) = tmp_path.glob("agent6-crash-*.log")
    assert second == f"  full traceback: {saved}"
    traceback = saved.read_text(encoding="utf-8")
    assert "in _break" in traceback
    assert _HEADER_VALUE not in said.out + said.err + traceback


def test_a_crash_in_the_dashboard_of_a_run_fails_its_process(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`agent6 run --tui` was told that a crashed dashboard had been closed."""
    monkeypatch.setattr(conversation.ConversationScreen, "_reload", _break)
    with pytest.raises(RuntimeError, match="the view broke"):
        _open("module", tmp_path, monkeypatch, _crash)


def test_a_watch_path_that_names_an_unknown_user_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--watch '~user/...'` for an unknown user crashed with a RuntimeError traceback."""
    assert tui_entry.main(["--watch", "~agent6-no-such-user/x"]) == 2
    assert capsys.readouterr().err == "agent6 tui: no user named in '~agent6-no-such-user/x'\n"


def test_a_runs_dashboard_holds_the_git_policy_of_the_runs_config(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`agent6 --config FILE run --tui` started its dashboard with no layers.

    The dashboard's git then ran under another `[git]` policy than the run's.
    """
    cfg = tmp_path / "run.toml"
    cfg.write_text(
        '[sandbox]\nisolation = "none"\n[git]\nrun_repo_drivers = true\n', encoding="utf-8"
    )
    session_dir = tmp_path / "sess"
    session_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    session_setup.defer_git_ops_policy(tmp_path, (cfg,))  # as `agent6` does for every command
    run_policy = dataclasses.replace(git_policy.current_policy(), jail=None)
    spawned: list[list[str]] = []

    class _Closed:
        returncode = 0

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

    def spawn(argv: list[str], **kwargs: object) -> _Closed:
        spawned.append(argv)
        return _Closed()

    monkeypatch.setattr(live.subprocess, "Popen", spawn)
    with cli_run.session_frontend((cfg,)).tui_session(session_dir, True):
        pass
    (argv,) = spawned
    seen: list[git_policy.GitPolicy] = []

    def dashboard(*_args: object, **_kwargs: object) -> None:
        seen.append(dataclasses.replace(git_policy.current_policy(), jail=None))

    monkeypatch.setattr(tui_app, "run_tui", dashboard)
    assert tui_entry.main(argv[argv.index("agent6.ui.tui") + 1 :]) == 0
    assert run_policy == git_policy.GitPolicy(honor_repo_drivers=True)
    assert seen == [run_policy]


def test_missing_tui_prints_the_recovery_sentence(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The installation advice stands on its own below the import error."""
    import sys

    from agent6.ui.cli import plan_watch

    monkeypatch.setitem(sys.modules, "agent6.ui.tui", None)
    assert plan_watch._cmd_tui() == 3
    assert capsys.readouterr().err.splitlines()[-1] == (
        "The TUI needs 'textual' (part of the base install)."
    )
