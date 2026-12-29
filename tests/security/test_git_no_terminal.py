# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""agent6's git has no terminal to ask on, and a question it could not ask fails with why.

ssh asks for a passphrase or a host key on `/dev/tty` by itself. A git agent6 starts runs in
a session of its own, so the fetch fails at once instead of waiting on a question nobody sees.
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
from collections.abc import Callable
from typing import Any

import pytest

from agent6 import errors, paths
from agent6.config import model as config_model
from agent6.tools import git_jail
from agent6.vcs.git import command as git_command
from agent6.vcs.git import fetch as git_fetch
from agent6.vcs.git import policy as git_policy
from tests import jail_cases

_NOTE = "agent6's git has no terminal to ask on."


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def _repo(root: pathlib.Path) -> pathlib.Path:
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    (root / "app.py").write_text("print('app')\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "add app.py")
    return root.resolve()


def _fetch(work: pathlib.Path) -> None:
    git_fetch.fetch_remote(work, "origin", shown_url="ssh://agent6.invalid/x.git")


def _clone(work: pathlib.Path) -> None:
    git_fetch.clone_shallow("ssh://agent6.invalid/x.git", work.parent / "clone")


@pytest.mark.parametrize("network", [_fetch, _clone], ids=["fetch", "clone"])
@jail_cases.needs_procfs
def test_ssh_under_agent6s_git_has_no_terminal_and_the_failure_says_why(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    network: Callable[[pathlib.Path], None],
) -> None:
    """ssh, started by agent6's git, asked for a passphrase or a host key on the terminal.

    git shared agent6's session, so a fetch from the web page waited on a question nobody
    saw. git starts in a session of its own, and the failure names the missing terminal.
    """
    work = _repo(tmp_path / "work")
    _git(work, "remote", "add", "origin", "ssh://agent6.invalid/x.git")
    ssh = tmp_path / "ssh.sh"
    ssh.write_text(
        "#!/bin/sh\n"
        "echo \"SID=$(cut -d' ' -f6 /proc/self/stat)\" >&2\n"
        "echo 'Host key verification failed.' >&2\n"
        "exit 255\n",
        encoding="utf-8",
    )
    ssh.chmod(0o755)
    monkeypatch.setenv("GIT_SSH_COMMAND", str(ssh))

    with pytest.raises(errors.GitError) as caught:
        network(work)

    said = str(caught.value)
    session = re.search(r"SID=(\d+)", said)
    assert session is not None, said
    assert int(session[1]) != os.getsid(0), "ssh ran in agent6's session"
    assert _NOTE in said


def test_a_failure_with_no_question_in_it_gains_no_note(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only git's words that name a question it could not ask gain the line."""
    work = _repo(tmp_path / "work")
    _git(work, "remote", "add", "origin", "ssh://agent6.invalid/x.git")
    ssh = tmp_path / "ssh.sh"
    ssh.write_text("#!/bin/sh\necho 'Connection refused' >&2\nexit 255\n", encoding="utf-8")
    ssh.chmod(0o755)
    monkeypatch.setenv("GIT_SSH_COMMAND", str(ssh))

    with pytest.raises(errors.GitError, match="Connection refused") as caught:
        _fetch(work)

    assert _NOTE not in str(caught.value)


class _CtrlC:
    """A started git whose first wait Ctrl-C interrupts."""

    def __init__(self, proc: git_policy.Process) -> None:
        self.proc = proc
        self._interrupted = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self.proc, name)

    def communicate(
        self, input: bytes | None = None, timeout: float | None = None
    ) -> tuple[bytes, bytes]:
        if not self._interrupted:
            self._interrupted = True
            raise KeyboardInterrupt
        return self.proc.communicate(input, timeout)


@pytest.mark.parametrize("isolation", [None, jail_cases.PARTIAL], ids=["host", "partial"])
def test_ctrl_c_during_a_git_command_ends_git(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: str | None
) -> None:
    """Ctrl-C reaches agent6 alone, and git outlived the interrupted call."""
    checkout = _repo(tmp_path / "repo")
    if isolation is not None:
        record = paths.git_exposure_record(checkout)
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(f"{isolation}\n", encoding="utf-8")
        config = config_model.Config.model_validate(
            {"sandbox": {"isolation": isolation, "protect_git": "off"}}
        )
        git_policy.set_policy(git_policy.GitPolicy(jail=git_jail.opener(config)))
    started: list[_CtrlC] = []
    start = git_policy.start

    def interrupted(*args: Any, **kwargs: Any) -> _CtrlC:
        started.append(_CtrlC(start(*args, **kwargs)))
        return started[-1]

    monkeypatch.setattr(git_policy, "start", interrupted)

    # `cat-file --batch` waits on its stdin, which the interrupted call never closed.
    with pytest.raises(KeyboardInterrupt):
        git_command.run(checkout, "cat-file", "--batch", stdin_text="")

    assert [proc.poll() is not None for proc in started] == [True], "git still runs"
