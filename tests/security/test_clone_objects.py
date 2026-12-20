# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A clone copies its repository's object files where jailed commands can write its `.git`."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import subprocess
from typing import Any

import pytest

from agent6 import child_records, evidence, kinds, paths
from agent6.app import confine, reporter
from agent6.app.machine import agent, state_configs
from agent6.app.machine import run as machine_run
from agent6.app.parallel import children
from agent6.config import model as config_model
from agent6.harness.parallel import repo as child_repo
from agent6.sandbox import jail as sandbox_jail
from agent6.tools import target_policy
from agent6.ui.cli import entry
from agent6.ui.cli import parallel as parallel_cmd
from agent6.vcs.git import ops as git_ops
from tests import child_env
from tests.unit import test_clone_worktree as clone_tests
from tests.unit import test_machine_agent_clone as machine_tests


def _config(protect_git: str, control: str, isolation: str = "auto") -> config_model.Config:
    return config_model.Config.model_validate(
        {
            "sandbox": {"isolation": isolation, "protect_git": protect_git},
            "git": {"control": control},
        }
    )


# The table in docs/security.md, a row per setting it folds.
@pytest.mark.parametrize(
    ("isolation", "protect_git", "control", "copies"),
    [
        ("full", "auto", "agent6", False),
        ("full", "on", "agent6", False),
        ("full", "auto", "model", True),
        ("full", "off", "agent6", True),
        ("full", "off", "model", True),
        ("partial", "auto", "agent6", True),
        ("partial", "auto", "model", True),
        ("partial", "off", "agent6", True),
        ("partial", "off", "model", True),
        ("none", "auto", "agent6", False),
        ("none", "auto", "model", True),
        ("none", "off", "agent6", True),
        ("none", "off", "model", True),
    ],
)
def test_a_clone_copies_objects_where_the_model_can_write_its_git(
    isolation: kinds.IsolationLevel, protect_git: str, control: str, copies: bool
) -> None:
    """A clone whose `.git` the model could write shared the repository's object files."""
    config = _config(protect_git, control)
    assert child_repo.copies_objects(config, isolation) is copies
    if not copies:
        # A shared file is safe from the edit tools, and from a command a jail confines.
        assert config.protects_git
        writable = evidence.git_writable(target_policy.effective_controls(config, isolation))
        assert isolation == "none" or not writable


@pytest.mark.parametrize(
    ("protect_git", "control"), [("auto", "agent6"), ("auto", "model"), ("off", "agent6")]
)
def test_a_container_s_clone_copies_its_objects(
    tmp_path: pathlib.Path, protect_git: str, control: str
) -> None:
    """A clone of a linked worktree shared object files the container did not mount.

    A container's commands write the clone's `.git`. The repository's object files sit outside
    the mounted checkout when that checkout is a linked worktree, and a hard link reached them.
    """
    config = _config(protect_git, control, "container")
    assert child_repo.copies_objects(config)
    main = _repo(tmp_path / "main")
    linked = tmp_path / "linked"
    subprocess.run(
        ["git", "-C", str(main), "worktree", "add", "-q", "-b", "side", str(linked)],
        check=True,
        capture_output=True,
    )
    clone = linked / ".agent6" / "worktrees" / "child"
    clone.parent.mkdir(parents=True)
    git_ops.clone_repo(linked, clone, copy_objects=child_repo.copies_objects(config))
    assert not _hard_links(clone) and not _hard_links(main)


def test_the_settings_the_table_leaves_out_refuse() -> None:
    """`protect_git = "on"` runs under `full` beside `git.control = "agent6"` and nowhere else."""
    with pytest.raises(ValueError, match=r"needs the model to write \.git"):
        _config("on", "model")
    on = _config("on", "agent6")
    assert confine.check_protect_git_support(on, "full") is None
    assert confine.check_protect_git_support(on, "partial") is not None
    assert confine.check_protect_git_support(on, "none") is not None
    assert confine.check_protect_git_support(_config("on", "agent6", "container"), "none")


def _repo(path: pathlib.Path) -> pathlib.Path:
    path.mkdir()
    for argv in (
        ("init", "-q", "-b", "main"),
        ("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "c"),
    ):
        subprocess.run(["git", "-C", str(path), *argv], check=True, capture_output=True)
    return path


def _hard_links(clone: pathlib.Path) -> list[pathlib.Path]:
    """Return the clone's object files that another directory entry shares."""
    objects = clone / ".git" / "objects"
    return [p for p in objects.rglob("*") if p.is_file() and p.stat().st_nlink > 1]


def test_clone_repo_copies_the_object_files_unless_told_to_share_them(
    tmp_path: pathlib.Path,
) -> None:
    """A write to a clone's object file reached the repository through a hard link."""
    origin = _repo(tmp_path / "origin")
    git_ops.clone_repo(origin, tmp_path / "copied")
    assert not _hard_links(tmp_path / "copied") and not _hard_links(origin)
    git_ops.clone_repo(origin, tmp_path / "shared", copy_objects=False)
    assert _hard_links(tmp_path / "shared")


def test_an_edit_tool_cannot_rewrite_the_repository_s_file_through_a_clone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit tool allowed into its clone's `.git` rewrote the repository's shared file.

    The edit tools are confined to the clone at every level, with or without a jail.
    """
    monkeypatch.setattr("agent6.portable.has_controlling_tty", lambda: False)
    repo = clone_tests._repo(tmp_path, monkeypatch)
    config = clone_tests._CONFIG.replace(
        'isolation = "none"', 'isolation = "none"\nprotect_git = "off"'
    )
    paths.global_config_path().write_text(config, encoding="utf-8")
    # The packs list is the object-store file git leaves writable; an object file is 0444.
    clone_tests._git(repo, "update-server-info")
    packs = pathlib.Path(".git", "objects", "info", "packs")
    before = (repo / packs).read_bytes()
    clone_tests._script(monkeypatch, clone_tests._edit(str(packs), "rewritten\n"))

    assert entry.cli_main(["run", "--worktree", "--session-id", "cl-TOOL01", "rewrite"]) == 0

    clone = clone_tests._manifest(repo, "cl-TOOL01").worktree
    assert clone is not None
    assert (clone / packs).read_text(encoding="utf-8") == "rewritten\n"
    assert (repo / packs).read_bytes() == before


# Each path that makes a clone, under two levels no host refuses. `none` keeps the links where
# the edit tools refuse `.git`, and `partial` leaves `.git` writable to jailed commands, so a
# path that drops the decision fails one.
_LEVELS = [("none", True), ("partial", False)]


def test_a_run_s_and_a_fork_s_clone_keep_the_hard_links_under_none(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing confines a command there: it writes the repository itself, so no copy is made."""
    monkeypatch.setattr("agent6.portable.has_controlling_tty", lambda: False)
    repo = clone_tests._repo(tmp_path, monkeypatch)
    assert _hard_links(clone_tests._run(repo, monkeypatch, "cl-LINK01"))
    clone_tests._script(monkeypatch, clone_tests._edit("fork.txt", "from the fork\n"))
    assert entry.cli_main(["fork", "cl-LINK01", "--session-id", "cl-LINK02", "--steer", "add"]) == 0
    fork = clone_tests._manifest(repo, "cl-LINK02").worktree
    assert fork is not None and _hard_links(fork)


@pytest.mark.parametrize(("isolation", "shared"), _LEVELS)
def test_a_child_s_clone_follows_its_config(
    tmp_path: pathlib.Path, isolation: str, shared: bool
) -> None:
    """A child's clone shared the repository's object files under every config."""
    origin = _repo(tmp_path / "origin")
    spec = child_records.ChildSpec(
        number=1, session_id="fan-l1", worktree=tmp_path / "work" / "child-1", settings=None
    )

    def spawn(argv: list[str], cwd: pathlib.Path, **_kw: object) -> tuple[pathlib.Path, int, str]:
        return cwd, 1, ""

    cfg = config_model.Config.model_validate({"sandbox": {"isolation": isolation}})
    children.bridge_spawner(
        spec,
        "task",
        cfg=cfg,
        explicit_leaves=frozenset(),
        origin=origin,
        record_state=paths.state_dir(origin),
        max_usd=None,
        group_id="fan",
        parent="co",
        runtime=dataclasses.replace(parallel_cmd.child_runtime(), spawn=spawn),
        workspace=child_env.workspace(
            cfg, origin, spec, "fan", record_state=paths.state_dir(origin)
        ),
    )
    assert bool(_hard_links(spec.worktree)) is shared


@pytest.mark.parametrize(("isolation", "shared"), _LEVELS)
def test_a_machine_agent_state_s_clone_follows_its_config(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: kinds.IsolationLevel,
    shared: bool,
) -> None:
    """An agent state's clone shared the repository's object files under every config."""
    origin = machine_tests._origin(tmp_path)
    seen: list[bool] = []

    def popen(argv: list[str], **kw: Any) -> Any:
        if "agent6.ui.cli.machine_agent" not in argv:
            return machine_tests._REAL_POPEN(argv, **kw)
        request = json.loads(pathlib.Path(argv[-2]).read_text(encoding="utf-8"))
        seen.append(bool(_hard_links(pathlib.Path(request["root"]))))
        return machine_tests._FakeChild(argv, **kw)

    monkeypatch.setattr(agent.subprocess, "Popen", popen)
    runner = agent.build_machine_agent_runner(
        {"s0": agent.StateOverlay({}, isolation)},
        origin,
        tmp_path / "m1" / "agent_transcripts",
        (),
        None,
        machine_id="m1",
        clone_root=tmp_path / "clones",
    )
    # A read-only state commits nothing, so no jail has to serve its clone to an import.
    assert runner(machine_tests._req(0, "read_only"), None).reason == "finish_session"
    assert seen == [shared]


@pytest.mark.parametrize(("isolation", "shared"), _LEVELS)
def test_a_machine_tool_state_s_clone_follows_its_config(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: kinds.IsolationLevel,
    shared: bool,
) -> None:
    """A tool state's clone shared the repository's object files under every config."""
    origin = machine_tests._origin(tmp_path)
    seen: list[bool] = []

    def fake_jail(policy: kinds.JailPolicy) -> kinds.CommandResult:
        seen.append(bool(_hard_links(policy.cwd)))
        return kinds.CommandResult(
            argv=policy.argv, returncode=0, stdout="", stderr="", duration_s=0.0
        )

    monkeypatch.setattr(sandbox_jail, "run_in_jail", fake_jail)
    runner = machine_run.machine_tool_runner(
        origin,
        "m1",
        tmp_path / "clones",
        {"check": state_configs.StateConfig(config_model.Config(), isolation)},
        reporter.STDIO_REPORTER,
        tool_policy=lambda _state, argv, _timeout, _env: kinds.JailPolicy(cwd=origin, argv=argv),
    )
    assert runner("check", kinds.JailPolicy(cwd=origin, argv=("x",)), None).returncode == 0
    assert seen == [shared]
