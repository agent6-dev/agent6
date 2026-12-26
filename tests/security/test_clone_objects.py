# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A clone copies its repository's object files where a sandbox's commands can write its `.git`."""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import re
import subprocess
from typing import Any, Literal

import pytest

from agent6 import child_records, evidence, kinds, paths
from agent6.app import confine, reporter
from agent6.app.machine import agent, state_configs
from agent6.app.machine import run as machine_run
from agent6.app.parallel import child_runtime
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.harness.parallel import repo as child_repo
from agent6.sandbox import jail as sandbox_jail
from agent6.sandbox import jail_launcher
from agent6.tools import target_policy
from agent6.ui.cli import entry
from agent6.ui.cli import parallel as parallel_cmd
from agent6.vcs.git import worktree_ops
from tests import child_env, jail_cases, jail_env
from tests.unit import test_clone_worktree as clone_tests
from tests.unit import test_machine_agent_clone as machine_tests


def _config(protect_git: str, control: str, isolation: str = "auto") -> config_model.Config:
    return config_model.Config.model_validate(
        {
            "sandbox": {"isolation": isolation, "protect_git": protect_git},
            "git": {"control": control},
        }
    )


# Whether a clone copies its repository's object files, by isolation, protect_git and git.control.
_TABLE: list[tuple[kinds.IsolationLevel, str, str, bool]] = [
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
    ("none", "auto", "model", False),
    ("none", "off", "agent6", False),
    ("none", "off", "model", False),
]
# The same under `container`.
_CONTAINER: list[tuple[Literal["container"], str, str, bool]] = [
    ("container", "auto", "agent6", True),
    ("container", "auto", "model", True),
    ("container", "off", "agent6", True),
    ("container", "off", "model", True),
]


@pytest.mark.parametrize(("isolation", "protect_git", "control", "copies"), _TABLE)
def test_a_clone_copies_objects_where_the_model_can_write_its_git(
    isolation: kinds.IsolationLevel, protect_git: str, control: str, copies: bool
) -> None:
    """A clone shared object files a jailed command could write, or copied them under `none`."""
    config = _config(protect_git, control)
    assert child_repo.copies_objects(config, isolation) is copies
    if not copies:
        # A jail keeps its commands off a shared file; with no jail nothing does.
        writable = evidence.git_writable(target_policy.effective_controls(config, isolation))
        assert isolation == "none" or not writable


@pytest.mark.parametrize(("isolation", "protect_git", "control", "copies"), [*_TABLE, *_CONTAINER])
def test_the_start_copy_and_the_clone_table_agree(
    tmp_path: pathlib.Path,
    isolation: kinds.IsolationLevel | Literal["container"],
    protect_git: str,
    control: str,
    copies: bool,
) -> None:
    """A start left object files shared where a clone under its config holds copies.

    A `container` start copies in this host's jail, at the level `auto` resolves to.
    """
    if isolation == "full" and copies:
        jail_env.require_userns_jail()
    config = _config(protect_git, control, isolation)
    if isolation == "container":
        level, controls = None, target_policy.container_controls(config)
    else:
        level, controls = isolation, target_policy.effective_controls(config, isolation)
    _other, checkout = _shared_clone(tmp_path)
    session_setup.apply_git_ops_policy(config)
    lines: list[str] = []

    session_runtime.record_git_exposure(checkout, controls, reporter=_capture(lines))

    assert child_repo.copies_objects(config, level) is copies
    assert (not _hard_links(checkout)) is copies
    assert bool(lines) is copies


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
    worktree_ops.clone_repo(linked, clone, copy_objects=child_repo.copies_objects(config))
    assert not _hard_links(clone) and not _hard_links(main)


def test_the_settings_the_table_leaves_out_refuse(tmp_path: pathlib.Path) -> None:
    """`protect_git = "on"` runs under `full` beside `git.control = "agent6"` and nowhere else."""
    with pytest.raises(ValueError, match=r"needs the model to write \.git"):
        _config("on", "model")
    on = _config("on", "agent6")
    assert confine.check_protect_git_support(on, "full", tmp_path) is None
    assert confine.check_protect_git_support(on, "partial", tmp_path) is not None
    assert confine.check_protect_git_support(on, "none", tmp_path) is not None
    assert confine.check_protect_git_support(_config("on", "agent6", "container"), "none", tmp_path)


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


def _shared_clone(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Return a repository with a pack and loose objects, and a `git clone` of it.

    The clone shares every object file with the repository by hard link.
    """
    other = _repo(tmp_path / "other")
    for name in ("packed", "loose"):
        (other / name).write_text(f"{name}\n", encoding="utf-8")
        for argv in (("add", name), ("commit", "-q", "-m", name)):
            subprocess.run(["git", "-C", str(other), *argv], check=True, capture_output=True)
        if name == "packed":
            subprocess.run(["git", "-C", str(other), "repack", "-q", "-d"], check=True)
    checkout = tmp_path / "work"
    subprocess.run(["git", "clone", "-q", str(other), str(checkout)], check=True)
    assert _hard_links(checkout)
    return other, checkout


def _object_bytes(repo: pathlib.Path) -> dict[pathlib.Path, bytes]:
    """Return each object file of a repository with its content."""
    objects = repo / ".git" / "objects"
    return {p.relative_to(objects): p.read_bytes() for p in objects.rglob("*") if p.is_file()}


def _capture(lines: list[str]) -> reporter.Reporter:
    return reporter.Reporter(out=lines.append, err=lines.append)


def _start(
    checkout: pathlib.Path, isolation: kinds.IsolationLevel, protect_git: str, backend: str = "git"
) -> list[str]:
    """Prepare a run's local start in a checkout and return the lines it printed."""
    config = config_model.Config.model_validate(
        {
            "sandbox": {"isolation": isolation, "protect_git": protect_git},
            "git": {"backend": backend},
        }
    )
    session_setup.apply_git_ops_policy(config)
    lines: list[str] = []
    session_runtime.prepare_local_execution(
        config, checkout, isolation, reporter=_capture(lines)
    ).close()
    return lines


def _copied(checkout: pathlib.Path, files: list[pathlib.Path]) -> str:
    """Return the line a start prints when it copies these files."""
    size = sum(file.stat().st_size for file in files)
    noun = "object file" if len(files) == 1 else "object files"
    return (
        f"[agent6] {checkout.resolve()}: copied {len(files)} {noun} that had another hard"
        f" link ({size:,} bytes); the model's commands can now write this checkout's .git"
    )


def test_clone_repo_copies_the_object_files_unless_told_to_share_them(
    tmp_path: pathlib.Path,
) -> None:
    """A write to a clone's object file reached the repository through a hard link."""
    origin = _repo(tmp_path / "origin")
    worktree_ops.clone_repo(origin, tmp_path / "copied")
    assert not _hard_links(tmp_path / "copied") and not _hard_links(origin)
    worktree_ops.clone_repo(origin, tmp_path / "shared", copy_objects=False)
    assert _hard_links(tmp_path / "shared")


# Each path that makes a clone, under two levels no host refuses. `none` keeps the links, as
# nothing confines its commands, and `partial` copies, as its jailed commands can write `.git`:
# a path that drops the decision fails one.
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

    cfg = config_model.Config.model_validate(
        {"models": {"default": {"model": "p/m"}}, "sandbox": {"isolation": isolation}}
    )
    child_runtime.bridge_spawner(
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
    # `cli_main` sets the git policy, and the start copy runs in the clone's git jail.
    session_setup.apply_git_ops_policy(config_model.Config())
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


@pytest.mark.parametrize("backend", ["git", "gitoxide"])
@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_start_copies_each_object_file_its_checkout_shares(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, backend: str
) -> None:
    """A start that let the model's commands write `.git` kept a `git clone`'s hard links.

    A command's write to such a file changed the other repository's stored object. Under
    `git.backend = "gitoxide"` the start failed: the copy's jail would not open.
    """
    other, checkout = _shared_clone(tmp_path)
    shared = _hard_links(checkout)
    line = _copied(checkout, shared)
    before = _object_bytes(other)

    assert _start(checkout, isolation, "off", backend) == [line]

    assert not _hard_links(checkout)
    assert _object_bytes(other) == before
    shared[0].chmod(0o644)
    shared[0].write_bytes(b"written in the checkout")
    assert _object_bytes(other) == before
    # The next start finds nothing to copy and prints nothing.
    assert _start(checkout, isolation, "off", backend) == []


@pytest.mark.parametrize(
    ("isolation", "protect_git"),
    [("none", "off"), pytest.param("full", "auto", marks=pytest.mark.needs_namespaces)],
)
def test_a_start_keeps_the_links_under_none_or_a_protected_git(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, protect_git: str
) -> None:
    """A start copied object files under `none`, or where its commands cannot write `.git`."""
    _other, checkout = _shared_clone(tmp_path)
    shared = _hard_links(checkout)

    assert _start(checkout, isolation, protect_git) == []

    assert _hard_links(checkout) == shared


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_start_copies_a_link_made_after_an_earlier_start(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """A file linked into the objects folder after a start stayed shared at the next start."""
    checkout = _repo(tmp_path / "work")
    assert _start(checkout, isolation, "off") == []
    outside = tmp_path / "outside"
    outside.write_bytes(b"x" * 100)
    planted = checkout / ".git" / "objects" / "pack" / "planted"
    os.link(outside, planted)  # what `ln` does

    assert _start(checkout, isolation, "off") == [_copied(checkout, [planted])]

    assert not _hard_links(checkout)
    planted.write_bytes(b"written in the checkout")
    assert outside.read_bytes() == b"x" * 100


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_start_copy_keeps_a_file_at_its_temporary_name(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """A start's copy deleted the file at `tmp_agent6_<name>` beside a shared object file."""
    _other, checkout = _shared_clone(tmp_path)
    shared = _hard_links(checkout)
    beside = shared[0].with_name(f"tmp_agent6_{shared[0].name}")
    beside.write_bytes(b"not the copy's")

    assert _start(checkout, isolation, "off") == [_copied(checkout, shared)]

    assert not _hard_links(checkout)
    assert beside.read_bytes() == b"not the copy's"
    objects = checkout / ".git" / "objects"
    assert [p.name for p in objects.rglob("tmp_agent6_*")] == [beside.name]


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
@pytest.mark.parametrize("linked", ["objects", "fan-out"])
def test_a_start_refuses_a_symbolic_link_among_the_object_files(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, linked: str
) -> None:
    """A start copied no file behind a linked folder and let commands write it, still shared.

    git reads the objects folder, or one of its folders, through a symbolic link to a folder
    in the checkout. The copy did not follow it, printed nothing and let the start go on.
    """
    _other, checkout = _shared_clone(tmp_path)
    objects = checkout.resolve() / ".git" / "objects"
    loose = next(p for p in _hard_links(checkout) if len(p.parent.name) == 2)
    link = objects if linked == "objects" else objects / loose.parent.name
    link.rename(link.with_name(f"{link.name}-real"))
    link.symlink_to(f"{link.name}-real")
    assert loose.stat().st_nlink > 1, "no shared file behind the link: the test pins nothing"

    with pytest.raises(
        jail_launcher.JailUnavailableError,
        match=f"{re.escape(str(link))} is a symbolic link, which the copy does not follow",
    ):
        _start(checkout, isolation, "off")


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_failed_copy_fails_the_start_and_keeps_the_record(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """A start whose copy failed let the model's commands write `.git` over shared files."""
    _other, checkout = _shared_clone(tmp_path)
    shared = _hard_links(checkout)
    line = _copied(checkout, shared)
    folders = {file.parent for file in shared}
    refusal = (
        f"{re.escape(str(checkout.resolve()))}: cannot copy the object files that have"
        " another hard link: .*Permission denied"
    )
    for folder in folders:
        folder.chmod(0o555)
    try:
        with pytest.raises(jail_launcher.JailUnavailableError, match=refusal):
            _start(checkout, isolation, "off")
    finally:
        for folder in folders:
            folder.chmod(0o755)

    assert paths.git_exposure(checkout) == paths.GitExposure(isolation, None)
    assert set(_hard_links(checkout)) == set(shared)
    # The next start copies again.
    assert _start(checkout, isolation, "off") == [line]
