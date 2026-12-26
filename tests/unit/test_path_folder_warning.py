# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A PATH folder the commands cannot read is named once per `agent6` command or ACP session."""

from __future__ import annotations

import io
import os
import pathlib
from collections.abc import Callable
from typing import Any

import pytest

from agent6 import kinds, paths
from agent6.app.session import runtime as session_runtime
from agent6.sandbox import detect
from agent6.tools import policy
from agent6.ui.acp import runner
from agent6.ui.acp import server as acp_server
from agent6.ui.acp import session as acp_session
from agent6.ui.cli import entry, session_prompt
from tests import child_env, launch_env

_FULL = detect.Environment(
    in_container=False,
    container_signals=(),
    kernel=detect.KernelInfo(raw="6.14.0", major=6, minor=14),
    userns_supported=True,
    landlock_abi=6,
    seccomp_arch_supported=True,
    sandbox_available=True,
)


def _repo(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> tuple[pathlib.Path, pathlib.Path]:
    """Enter a repository whose PATH names two folders `full` does not mount; one exists.

    A run there gets the checks and the warnings of `full`; its commands start no jail.

    Returns:
        The folder that exists and the one that does not.
    """
    repo, home = tmp_path / "repo", tmp_path / "home"
    child_env.init_repo(repo)
    monkeypatch.chdir(repo)
    folder, missing = home / "tools", home / "later"
    folder.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", f"{folder}:{missing}:{os.environ['PATH']}")
    monkeypatch.setenv("AGENT6_ALLOW_ROOT", "1")
    config = paths.global_config_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        f'[providers.stub]\nbackend = "openai"\nbase_url = "{url}"\nauth_style = "none"\n'
        '[models.default]\nmodel = "stub/m"\n[review]\nwhen = "never"\n'
        '[sandbox]\nhome = "cache"\nrun_commands = "deny"\n[harness.verify]\ncommand = []\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(policy, "HOST_TMP", tmp_path / "host-tmp")
    select = session_runtime.select_isolation

    def checked_as_full(*args: Any, **kwargs: Any) -> kinds.IsolationLevel:
        with monkeypatch.context() as probe:
            probe.setattr(detect, "probed_environment", lambda: _FULL)
            assert select(*args, **kwargs) == "full"
        return "none"

    monkeypatch.setattr(session_runtime, "select_isolation", checked_as_full)
    return folder, missing


def _typed(monkeypatch: pytest.MonkeyPatch, *lines: str | Callable[[], str]) -> None:
    """Answer each prompt between executions with the next line."""
    typed = iter(lines)

    def read(_prompt: str = "") -> str:
        line = next(typed)
        return line if isinstance(line, str) else line()

    monkeypatch.setattr(session_prompt, "prompting_is_possible", lambda: True)
    monkeypatch.setattr("builtins.input", read)


def _named(shown: str, *folders: pathlib.Path) -> list[int]:
    """Return how often each folder's warning is in the text."""
    return [
        shown.count(
            f"[agent6] WARNING: Commands cannot run programs from {folder} on PATH;"
            " add the folder of their installation to sandbox.tool_paths."
        )
        for folder in folders
    ]


# A sandbox warning every execution prints.
_EACH_TIME = "[agent6] WARNING: sandbox.home = 'cache': HOME ("


@pytest.mark.parametrize(
    ("command", "reply"),
    [(("run",), launch_env.FINISH), (("ask", "-i"), "Answered.")],
    ids=["next", "ask"],
)
def test_a_terminal_command_names_a_path_folder_once(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: tuple[str, ...],
    reply: tuple[str, dict[str, Any]] | str,
) -> None:
    """Each follow-up at `next` and `ask>` repeated the line.

    A folder made before a follow-up is named there, and a new command names both.
    """
    with launch_env.scripted_provider([reply]) as (url, calls):
        folder, later = _repo(tmp_path, monkeypatch, url)

        def make_the_folder() -> str:
            later.mkdir()
            return "second follow-up"

        _typed(monkeypatch, "first follow-up", make_the_folder, "/exit")
        assert entry.cli_main([*command, "--session-id", "once", "Read the README"]) == 0
        shown = capsys.readouterr().err
        assert len(calls) == 3, shown
        assert _named(shown, folder, later) == [1, 1], shown
        assert shown.count(_EACH_TIME) == 3, shown

        _typed(monkeypatch, "/exit")
        assert entry.cli_main(["resume", "once", "--steer", "again"]) == 0
        assert _named(capsys.readouterr().err, folder, later) == [1, 1]


def test_an_acp_session_names_a_path_folder_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each prompt of a conversation repeated the line; another conversation gets its own."""
    with launch_env.scripted_provider([launch_env.FINISH]) as (url, _calls):
        folder, _ = _repo(tmp_path, monkeypatch, url)
        sent = io.BytesIO()
        bridge = runner.RunBridge(server=acp_server.ACPServer(stdin=io.BytesIO(), stdout=sent))
        for name in ("first-AAAAAA", "second-BBBBBB"):
            session = acp_session.Session(acp_id=name, cwd=pathlib.Path.cwd())
            for prompt in ("Read the README", "Again", "Once more"):
                assert bridge.run(session, prompt) == "end_turn"
            shown = capsys.readouterr().err
            assert _named(shown, folder) == [1], shown
            assert shown.count(_EACH_TIME) == 3, shown
    assert sent.getvalue().count(f"Commands cannot run programs from {folder}".encode()) == 2
