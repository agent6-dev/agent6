# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""agent6 starts none of its own programs from a PATH entry inside a run's workspace.

A jailed command writes the workspace. With a workspace folder on PATH ahead of the real git,
a file named `git` that the model wrote there was the program agent6 ran next, on the host.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
from typing import Any

import pytest

from agent6 import errors, host_path
from agent6.app import confine, preflight
from agent6.config import model as config_model
from agent6.sandbox import detect
from agent6.ui import btw, spawn
from agent6.ui.cli import common, plan_watch
from agent6.vcs.git import policy as git_policy
from tests import view_env

_AGENT6 = pathlib.Path(sys.executable).with_name("agent6")


def _repo(root: pathlib.Path) -> pathlib.Path:
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    return root.resolve()


def _plant(folder: pathlib.Path, name: str, marker: pathlib.Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    script = folder / name
    script.write_text(f'#!/bin/sh\necho ran >> "{marker}"\nexit 1\n', encoding="utf-8")
    script.chmod(0o755)


@pytest.mark.parametrize("start", [None, "", "bin::/bin:/bin"])
def test_first_drop_remembers_the_operator_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, start: str | None
) -> None:
    repo = _repo(tmp_path / "repo")
    monkeypatch.chdir(repo)
    if start is None:
        monkeypatch.delenv("PATH")
    else:
        monkeypatch.setenv("PATH", start)
    assert host_path.operator_path() == start
    host_path.drop_workspace(repo)
    assert host_path.operator_path() == start
    monkeypatch.setenv("PATH", "/another/bin")
    host_path.drop_workspace(repo)
    assert host_path.operator_path() == start


def test_a_child_consumes_the_carrier_even_without_a_host_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PATH")
    monkeypatch.setenv("AGENT6_OPERATOR_PATH", "/parent/bin")
    host_path.drop_workspace(tmp_path)
    assert "AGENT6_OPERATOR_PATH" not in os.environ
    assert host_path.operator_path() == "/parent/bin"
    assert "PATH" not in os.environ


def test_the_carrier_never_reaches_host_git_or_the_editor(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path / "repo")
    monkeypatch.chdir(repo)
    monkeypatch.setenv("AGENT6_OPERATOR_PATH", "/parent/bin")
    host_path.drop_workspace(repo)
    git = git_policy.fixed_query(
        [git_policy.git(), "-c", "alias.probe=!echo ${AGENT6_OPERATOR_PATH-unset}", "probe"],
        cwd=repo,
        timeout=10,
    )
    plan = common._plans_dir(repo) / "test-plan" / "plan.md"
    plan.parent.mkdir(parents=True)
    plan.touch()
    monkeypatch.setenv("EDITOR", "sh -c 'echo ${AGENT6_OPERATOR_PATH-unset} > \"$1\"' editor")
    assert plan_watch._cmd_plan_edit(plan.parent.name) == 0
    assert (git.stdout.strip(), plan.read_text().strip()) == ("unset", "unset")
    assert host_path.operator_path() == "/parent/bin"


@pytest.mark.parametrize("launch", ["detached", "cli", "btw", "dashboard"])
def test_only_an_agent6_child_gets_the_start_path_alongside_the_filtered_one(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, launch: str
) -> None:
    repo = _repo(tmp_path / "repo")
    start = f"{repo}/.venv/bin:/usr/bin"
    monkeypatch.setenv("PATH", start)
    host_path.drop_workspace(repo)
    seen = tmp_path / "seen"
    script = tmp_path / "agent6"
    script.write_text(f'#!/bin/sh\nprintf "%s\\n" "$AGENT6_OPERATOR_PATH" "$PATH" > "{seen}"\n')
    script.chmod(0o755)
    if launch == "detached":
        assert not spawn.spawn_and_confirm([str(script)], repo, started=lambda _pid: False)
    elif launch == "cli":
        assert spawn.run_cli_output([str(script)], repo)[0]
    elif launch == "btw":
        monkeypatch.setattr(spawn, "agent6_exe", lambda: str(script))
        popen = subprocess.Popen
        children: list[subprocess.Popen[Any]] = []

        def track(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
            child = popen(*args, **kwargs)
            children.append(child)
            return child

        monkeypatch.setattr(subprocess, "Popen", track)
        assert not btw.direct_launch(repo, [], {})
        assert children[0].wait(timeout=10) == 0
    else:
        monkeypatch.setattr(sys, "executable", str(script))
        with view_env.tui_session(repo, enabled=True, config_paths=()):
            pass
    assert seen.read_text().splitlines() == [start, "/usr/bin"]


@pytest.mark.parametrize(
    "command", [("sessions", "list"), ("check", "sandbox"), ("config", "show")]
)
def test_a_git_planted_on_a_workspace_path_entry_never_runs(
    tmp_path: pathlib.Path, command: tuple[str, ...]
) -> None:
    """`agent6 sessions list` ran a `git` script from `<repo>/bin`, first on PATH."""
    repo, marker = _repo(tmp_path / "repo"), tmp_path / "ran"
    _plant(repo / "bin", "git", marker)
    env = {**os.environ, "PATH": f"{repo / 'bin'}{os.pathsep}{os.environ['PATH']}"}
    done = subprocess.run(
        [str(_AGENT6), *command],
        cwd=repo,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert not marker.exists(), done.stdout + done.stderr
    assert done.returncode == 0, done.stdout + done.stderr
    if command == ("check", "sandbox"):
        assert f"where commands can write: {repo / 'bin'}." in " ".join(done.stdout.split())


def test_every_spelling_of_a_workspace_entry_is_dropped(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty or relative entry names the working directory, and a link can lead inside.

    `out` is a link in the workspace that points outside it: a command can point it anywhere,
    so an entry through it is the workspace's, whatever spelling reaches it.
    """
    repo, outside = _repo(tmp_path / "repo"), tmp_path / "tools"
    (repo / "bin").mkdir()
    (repo / "sub").mkdir()
    outside.mkdir()
    (tmp_path / "alias").symlink_to(repo)
    (repo / "out").symlink_to(outside)
    dropped = [
        str(repo / "bin"),
        "",
        "bin",
        ".",
        str(tmp_path / "alias" / "bin"),
        str(tmp_path / "alias" / "out"),
        str(repo / "sub" / ".." / ".." / "tools"),
    ]
    monkeypatch.setenv("PATH", os.pathsep.join([*dropped, str(outside), "/usr/bin"]))
    monkeypatch.chdir(repo / "sub")

    host_path.drop_workspace(pathlib.Path.cwd())

    assert os.environ["PATH"] == os.pathsep.join([str(outside), "/usr/bin"])
    assert host_path.skipped_entries() == [
        str(repo / "bin"),
        str(repo / "sub"),
        str(repo / "sub" / "bin"),
        str(tmp_path / "alias" / "bin"),
        str(tmp_path / "alias" / "out"),
        str(repo / "sub" / ".." / ".." / "tools"),
    ]


def test_a_name_started_after_the_drop_is_not_the_workspaces(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The drop is in the environment: a lookup, a start by name, git and a child all see it."""
    repo, marker = _repo(tmp_path / "repo"), tmp_path / "ran"
    _plant(repo / "bin", "agent6-probe", marker)
    monkeypatch.setenv("PATH", os.pathsep.join([str(repo / "bin"), "/usr/bin", "/bin"]))
    monkeypatch.chdir(repo)
    assert shutil.which("agent6-probe") == str(repo / "bin" / "agent6-probe")

    host_path.drop_workspace(repo)

    assert shutil.which("agent6-probe") is None
    with pytest.raises(FileNotFoundError):
        subprocess.run(["agent6-probe"], check=False)
    assert git_policy.git_environment()["PATH"] == os.pathsep.join(["/usr/bin", "/bin"])
    seen = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import os; print(os.environ['PATH'], os.environ['{host_path.SKIPPED_ENV}'])",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert seen == [os.pathsep.join(["/usr/bin", "/bin"]), str(repo / "bin")]
    assert not marker.exists()


def test_outside_a_checkout_only_a_relative_entry_changes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory that is no checkout is no workspace: from `/` every entry would be under it."""
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("PATH", os.pathsep.join([str(tmp_path / "bin"), "tools", "/usr/bin"]))
    monkeypatch.chdir(tmp_path)

    host_path.drop_workspace(pathlib.Path.cwd())

    kept = [str(tmp_path / "bin"), str(tmp_path / "tools"), "/usr/bin"]
    assert os.environ["PATH"] == os.pathsep.join(kept)
    assert host_path.skipped_warning() is None


def test_with_every_entry_dropped_path_is_unset(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty PATH makes a start by name search the directory it runs in."""
    repo = _repo(tmp_path / "repo")
    monkeypatch.setenv("PATH", os.pathsep.join([str(repo / "bin"), ""]))
    monkeypatch.chdir(repo)

    host_path.drop_workspace(repo)

    assert "PATH" not in os.environ
    assert host_path.skipped_entries() == [str(repo / "bin"), str(repo)]


def test_the_workspace_wall_drops_the_entries_of_a_workspace_elsewhere(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An editor's session names its own directory: the process started in another one."""
    repo = _repo(tmp_path / "repo")
    (repo / "bin").mkdir()
    monkeypatch.setenv("PATH", os.pathsep.join([str(repo / "bin"), os.environ["PATH"]]))
    monkeypatch.chdir(tmp_path)

    assert preflight.git_repo_refusal(repo) is None

    assert str(repo / "bin") not in os.environ["PATH"].split(os.pathsep)
    assert host_path.skipped_entries() == [str(repo / "bin")]


def test_a_run_names_the_dropped_entries_at_its_start(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A drop nobody is told about hides that the operator's own shell still searches there."""
    repo = _repo(tmp_path / "repo")
    monkeypatch.setenv("PATH", os.pathsep.join([str(repo / "bin"), "/usr/bin"]))
    monkeypatch.chdir(repo)
    cfg = config_model.Config.model_validate({"sandbox": {"isolation": "none"}})

    confine.warn_sandbox_gaps("none", detect.probed_environment(), cfg, root=repo)
    assert "PATH" not in capsys.readouterr().err

    host_path.drop_workspace(repo)
    confine.warn_sandbox_gaps("none", detect.probed_environment(), cfg, root=repo)
    assert f"where commands can write: {repo / 'bin'}." in " ".join(capsys.readouterr().err.split())


def test_a_missing_git_says_which_entries_were_dropped(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the only git inside the workspace, "not found on PATH" alone reads as a lie."""
    repo = _repo(tmp_path / "repo")
    monkeypatch.setenv("PATH", str(repo / "bin"))
    monkeypatch.chdir(repo)
    host_path.drop_workspace(repo)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))

    with pytest.raises(errors.GitError) as caught:
        git_policy.git()
    assert "not found on PATH. agent6 looks for" in str(caught.value)
    assert str(repo / "bin") in str(caught.value)
