# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A session interrupted under `git.control = "model"` continues with its edits still staged.

The stop an interrupt leaves records the staged tree beside the working tree, so the next
execution tells the session's staged edits from ones staged since.
"""

from __future__ import annotations

import json
import os
import pathlib
import signal
import subprocess
import sys
import time
from typing import Any

import pytest

from agent6 import paths
from agent6.app import role_providers
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import layer
from agent6.config import model as config_model
from agent6.sessions import manifest as sessions_manifest
from agent6.tools import dispatch
from agent6.ui.cli import entry
from agent6.vcs.git import ref_read
from tests import launch_env
from tests.unit import test_children_background as background
from tests.unit import test_children_cli as cli
from tests.unit import test_resume_dirty_tree as dirty

_STAGE = "echo staged > a.py && git add a.py && echo working > a.py"


def _stage() -> Any:
    argv = ["sh", "-c", _STAGE]
    call = {"type": "tool_use", "name": "run_command", "id": "stage", "input": {"argv": argv}}
    return ("", (call,))


def _interrupted(*_args: object, **_kwargs: object) -> Any:
    raise KeyboardInterrupt


def _interrupt_the_second_call(
    monkeypatch: pytest.MonkeyPatch, session_id: str, *options: str
) -> None:
    """Run one turn that stages an edit, then take Ctrl-C inside the next model call."""

    def interrupt(call_index: int) -> None:
        if call_index == 1:
            raise KeyboardInterrupt

    provider = dirty._Scripted([_stage(), dirty._finish()], before_call=interrupt)
    monkeypatch.setattr(role_providers, "build_role_provider", dirty._use(provider))
    assert entry.cli_main(["run", *options, "--session-id", session_id, "task"]) == 130


@pytest.mark.parametrize("at", ["model call", "providers", "servers"])
def test_an_interrupted_run_continues_with_its_edit_still_staged(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, at: str
) -> None:
    """The stop held no staged tree, so the resume refused the run's own staged edit.

    An interrupt while the next execution starts, before its providers or its servers are up,
    writes a stop too, and must not lose what the last one recorded.
    """
    repo = dirty._setup(tmp_path, monkeypatch, 'control = "model"\n', run_commands="allow")
    sid = "tree-INT001"
    _interrupt_the_second_call(monkeypatch, sid)
    if at != "model call":
        starting = {
            "providers": (session_runtime, "build_session_providers"),
            "servers": (session_setup, "start_mcp_manager_if_enabled"),
        }[at]
        with monkeypatch.context() as patch:
            patch.setattr(*starting, _interrupted)
            assert entry.cli_main(["resume", sid]) == 130

    rc, provider = dirty._resume_recording(monkeypatch, sid, [dirty._finish()])

    assert (rc, provider.calls) == (0, 1)
    assert dirty._git(repo, "show", ":a.py") == "staged\n"
    assert (repo / "a.py").read_text() == "working\n"


def test_an_edit_staged_since_the_interrupt_is_an_outside_edit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The recorded staged tree covers only what the run staged: `b.py` follows `dirty_tree`."""
    repo = dirty._setup(tmp_path, monkeypatch, 'control = "model"\n', run_commands="allow")
    sid = "tree-INT002"
    _interrupt_the_second_call(monkeypatch, sid)
    (repo / "b.py").write_text("operator\n")
    dirty._git(repo, "add", "b.py")
    (repo / "b.py").write_text("y = 1\n")  # only the index differs from what the run left
    capsys.readouterr()

    rc, provider = dirty._resume_recording(monkeypatch, sid, [dirty._finish()])

    assert (rc, provider.calls) == (2, 0)
    err = capsys.readouterr().err
    assert "1 file changed outside this run since it last ended:\n- b.py\n" in err
    assert '[git].dirty_tree = "stash"' in err


@pytest.mark.usefixtures("linked_worktrees")
@pytest.mark.parametrize("control", ["agent6", "model"])
def test_an_interrupted_setup_command_leaves_the_runs_edits_and_none_of_its_own(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, control: str
) -> None:
    """The stop records the run's trees without the files the setup command had written.

    Those files are the worktree's environment: taken as the run's, its next commit holds them.
    """
    repo = dirty._setup(tmp_path, monkeypatch, f'control = "{control}"\n', run_commands="allow")
    sid = "tree-INT003"
    _interrupt_the_second_call(monkeypatch, sid, "--worktree")
    checkout = sessions_manifest.read_manifest(dirty._session_dir(repo, sid)).worktree
    assert checkout is not None

    def stopped_part_way(*_args: object, **_kwargs: object) -> Any:
        (checkout / "environment").write_text("half built\n")
        raise KeyboardInterrupt

    config = tmp_path / "cfg" / "agent6" / "config.toml"
    config.write_text(config.read_text() + '[git.worktree]\nsetup_command = ["true"]\n')
    with monkeypatch.context() as patch:
        patch.setattr(dispatch.ToolDispatcher, "run_setup", stopped_part_way)
        assert entry.cli_main(["resume", sid]) == 130

    script = [dirty._edit("more.py", "z = 1\n"), dirty._finish()]
    rc, provider = dirty._resume_recording(monkeypatch, sid, script)

    assert (rc, provider.calls) == (0, 2)
    assert (checkout / "a.py").read_text() == "working\n"
    if control == "model":
        assert dirty._git(checkout, "show", ":a.py") == "staged\n"
    else:
        names = dirty._git(repo, "ls-tree", "--name-only", ref_read.chain_ref_for(sid))
        assert names.split() == ["a.py", "b.py", "more.py"]


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux PR_SET_PDEATHSIG")
def test_a_child_continues_with_its_edit_still_staged_after_its_parent_is_killed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`steer_child` failed on every try: the child refused its own staged edit."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    monkeypatch.chdir(repo)
    runs = paths.state_dir(repo) / "sessions" / "runs"
    parent_calls: list[dict[str, Any]] = []
    child_calls: list[dict[str, Any]] = []
    killed = False

    def child_stop() -> dict[str, Any]:
        """Wait for the child to record its end, and return the event."""
        (log,) = runs.glob("*-p1-l1/logs.jsonl")
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            for row in map(json.loads, log.read_text().splitlines()):
                if row["type"] == "session.stop":
                    return row
            time.sleep(0.05)
        pytest.fail("the child recorded no end after its parent died")

    def kill_the_parent() -> None:
        """Kill the parent and hold the child's model call until the child has recorded its end."""
        nonlocal killed
        killed = True
        (pid,) = [p for p in runs.glob("*/worker.pid") if not cli._CHILD_ID.search(p.parent.name)]
        os.kill(int(pid.read_text().split()[0]), signal.SIGKILL)
        child_stop()

    def reply(body: dict[str, Any]) -> launch_env.Reply:  # noqa: PLR0911  # one reply per scripted turn
        turn = cli._turn(body)
        if "PARENT:" not in cli._first_task(body):
            child_calls.append(body)
            if turn == 0:
                stage = "echo staged > draft && git add draft && echo working > draft"
                return "run_command", {"argv": ["sh", "-c", stage]}
            if not killed:
                kill_the_parent()
                return launch_env.FINISH
            if "git show :draft" not in json.dumps(body["messages"]):
                return "run_command", {"argv": ["sh", "-c", "git show :draft; cat draft"]}
            return launch_env.FINISH
        parent_calls.append(body)
        ids = cli._started(body)
        if not ids:
            return "parallel", {"task": "CHILD: stage an edit"}
        if not killed:
            return "read_background", {"id": ids[0], "wait_s": 120}
        text = json.dumps(body["messages"])
        if "CONTINUE the edit" not in text:
            return "steer_child", {"id": ids[0], "text": "CONTINUE the edit"}
        if f"child {ids[0]} finished" in text or "could not continue" in text:
            return [("update_task", {"id": "0002", "status": "passed"}), launch_env.FINISH]
        return "read_background", {"id": ids[0], "wait_s": 120}

    with launch_env.scripted_provider(reply_for=reply) as (url, _):
        cfg = config_model.Config.model_validate(
            {
                "providers": {"p": {"backend": "openai", "base_url": url}},
                "models": {"default": {"model": "p/m"}},
                "git": {"control": "model", "worktree": {"base_dir": str(tmp_path / "clones")}},
                "sandbox": {"isolation": "none", "run_commands": "allow"},
                "harness": {
                    "parallel": {"tool": True, "judges": []},
                    "verify": {"command": []},
                },
                "review": {"when": "never"},
            }
        )
        config = tmp_path / "config.toml"
        config.write_text(layer.materialize(cfg, explicit_leaves=frozenset()))
        args = [str(pathlib.Path(sys.executable).with_name("agent6")), "--config", str(config)]
        task = ["run", "--auto-approve", "PARENT: delegate"]
        first = subprocess.run([*args, *task], check=False, timeout=120)
        assert first.returncode == -signal.SIGKILL
        (parent,) = [d for d in runs.iterdir() if not cli._CHILD_ID.search(d.name)]
        stop = child_stop()
        assert (stop["reason"], stop["stopped_by"]) == ("interrupted", "parent_exit")
        before = len(child_calls)
        steer = ["resume", parent.name, "--steer", "continue the child"]
        subprocess.run([*args, *steer], check=True, timeout=120)

    told = "\n".join(cli._text(m) for m in parent_calls[-1]["messages"] if m["role"] == "user")
    assert len(child_calls) - before == 2, told
    read = cli._text(next(m for m in reversed(child_calls[-1]["messages"]) if m["role"] == "tool"))
    assert json.loads(read)["stdout"] == "staged\nworking\n"
