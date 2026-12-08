# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The `python -m agent6.ui.tui --watch <session-dir>` entry point."""

from __future__ import annotations

import dataclasses
import pathlib

import pytest

from agent6.app.session import setup as session_setup
from agent6.ui.cli import live
from agent6.ui.cli import run as cli_run
from agent6.ui.tui import __main__ as tui_entry
from agent6.ui.tui import app as tui_app
from agent6.vcs.git import policy as git_policy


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
