# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""agent6 records and shows that a model's commands could write a checkout's `.git`."""

from __future__ import annotations

import pathlib
import subprocess
from typing import Any
from unittest import mock

import pytest

from agent6 import evidence, kinds, paths
from agent6.app import execution
from agent6.app import reporter as app_reporter
from agent6.app.machine import run as machine_run
from agent6.app.machine import state_configs
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import harness_config
from agent6.config import model as config_model
from agent6.harness import run_chain
from agent6.sandbox import container, detect, jail_launcher, jail_session
from agent6.sessions import event_log
from agent6.sessions import layout as sessions_layout
from agent6.tools import policy as tools_policy
from agent6.tools import target_policy
from agent6.ui.cli import check_sandbox
from tests.unit import test_environment_lease as lease

_QUIET = app_reporter.Reporter(out=lambda _line: None, err=lambda _line: None)


def _controls(raw: dict[str, object], isolation: str) -> tuple[kinds.EffectiveControl, ...]:
    cfg = config_model.Config.model_validate(raw)
    if isolation == "container":
        return target_policy.container_controls(cfg)
    levels: dict[str, kinds.IsolationLevel] = {"full": "full", "partial": "partial", "none": "none"}
    return target_policy.effective_controls(cfg, levels[isolation])


def _target(controls: tuple[kinds.EffectiveControl, ...]) -> kinds.ExecutionTargetStamp:
    return kinds.ExecutionTargetStamp(
        transport="local",
        host_root=pathlib.Path("/w"),
        command_root=pathlib.Path("/w"),
        user=None,
        home=None,
        environment=kinds.ExecutionEnvironmentPolicy(inherit=False, variable_names=()),
        controls=controls,
    )


@pytest.mark.parametrize(
    ("raw", "isolation", "writable"),
    [
        ({}, "full", False),
        ({"sandbox": {"protect_git": "on"}}, "full", False),
        ({"git": {"control": "model"}}, "full", True),
        ({"sandbox": {"protect_git": "off"}}, "full", True),
        ({}, "partial", True),
        ({}, "none", True),
        ({"sandbox": {"isolation": "container"}}, "container", True),
    ],
)
def test_a_session_says_when_commands_could_write_git(
    raw: dict[str, object], isolation: str, writable: bool
) -> None:
    """No surface said that a run's commands could write `.git`, only which mount was absent."""
    lines = evidence.target_lines("t", _target(_controls(raw, isolation)))
    assert (evidence.GIT_WRITABLE in lines) is writable


def test_the_checkout_keeps_the_record_under_a_later_config(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A config that protects `.git` again erased every trace that commands once wrote it."""
    checkout = tmp_path / "repo"
    (checkout / ".git").mkdir(parents=True)
    monkeypatch.chdir(checkout)
    protected = _controls({}, "full")
    session_runtime.record_git_exposure(checkout, protected, reporter=_QUIET)
    assert not paths.git_exposure_record(checkout).exists()
    check_sandbox._git_exposure(protected)
    assert evidence.GIT_WRITABLE not in capsys.readouterr().out

    model = _controls({"git": {"control": "model"}}, "full")
    session_runtime.record_git_exposure(checkout, model, reporter=_QUIET)
    first = paths.git_exposure_record(checkout).read_text(encoding="utf-8")
    session_runtime.record_git_exposure(checkout, protected, reporter=_QUIET)
    assert paths.git_exposure_record(checkout).read_text(encoding="utf-8") == first
    check_sandbox._git_exposure(protected)
    assert evidence.GIT_WRITABLE in capsys.readouterr().out


def test_a_local_execution_records_the_access_before_its_session_opens(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record's pins called `record_git_exposure` themselves.

    The call in `prepare_local_execution` could go and every test stayed green: a run's
    commands then wrote `.git` with no record that they could.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    checkout = tmp_path / "repo"
    (checkout / ".git").mkdir(parents=True)
    record = paths.git_exposure_record(checkout)
    recorded: list[bool] = []
    open_session = jail_session.JailSession.open

    def _open(policy: kinds.JailPolicy, **kwargs: Any) -> jail_session.JailSession:
        recorded.append(record.exists())
        return open_session(policy, **kwargs)

    monkeypatch.setattr(jail_session.JailSession, "open", _open)

    session_runtime.prepare_local_execution(config_model.Config(), checkout, "none").close()

    assert recorded == [True]


def _recorded_when_a_clones_container_is_prepared(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, bool]:
    """Prepare a child clone's container execution; return which checkouts had a record by then."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    workspace = tmp_path / "workspace"
    clone = workspace / ".agent6/worktrees/repo-1/run-p1/child-1"
    clone.mkdir(parents=True)
    fake = lease.Fake(tmp_path, workspace)
    fake.running("a" * 64)
    for name in ("exposures", "check_hidden_paths"):
        monkeypatch.setattr(container, name, mock.Mock(return_value=()))
    recorded: dict[str, bool] = {}

    def _prepare(_found: container.ContainerDiscovery, **_kwargs: object) -> mock.Mock:
        recorded["clone"] = paths.git_exposure_record(clone).exists()
        recorded["workspace"] = paths.git_exposure_record(workspace).exists()
        return mock.Mock()

    monkeypatch.setattr(container, "prepare", _prepare)
    session_runtime.prepare_container_execution(
        config_model.Config(),
        workspace,
        fake.options(),
        state_dir=paths.state_dir(workspace),
        session_id="child",
        execution_id="e1",
        checkout=clone,
        controls=_controls({"sandbox": {"isolation": "container"}}, "container"),
        reporter=_QUIET,
    )
    return recorded


def test_a_container_execution_records_the_access_before_it_is_prepared(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The call in `prepare_container_execution` could go and every test stayed green."""
    assert _recorded_when_a_clones_container_is_prepared(tmp_path, monkeypatch)["clone"]


def test_a_container_run_of_a_clone_records_the_checkout_the_container_mounts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child's container run recorded its clone alone.

    The container mounts the repository the clone lies in, so the child's commands could write
    that repository's `.git` too, and `agent6 check sandbox` there said nothing.
    """
    assert _recorded_when_a_clones_container_is_prepared(tmp_path, monkeypatch)["workspace"]


def _record(checkout: pathlib.Path) -> str:
    return paths.git_exposure_record(checkout).read_text(encoding="utf-8")


def test_each_start_records_the_level_its_commands_run_under(tmp_path: pathlib.Path) -> None:
    """The record held the time of the first start only.

    A reader could not tell the level the commands last ran under, so agent6's git had no
    floor to keep to. A start that protects `.git` leaves the level its commands could last
    write it under.
    """
    checkout = tmp_path / "repo"
    (checkout / ".git").mkdir(parents=True)

    session_runtime.record_git_exposure(checkout, _controls({}, "partial"), reporter=_QUIET)
    assert _record(checkout) == "partial\n"
    session_runtime.record_git_exposure(checkout, _controls({}, "none"), reporter=_QUIET)
    assert _record(checkout) == "none\n"
    model = _controls({"git": {"control": "model"}}, "full")
    session_runtime.record_git_exposure(checkout, model, reporter=_QUIET)
    assert _record(checkout) == "full\n"
    session_runtime.record_git_exposure(checkout, _controls({}, "full"), reporter=_QUIET)
    assert _record(checkout) == "full\n"
    container_run = _controls({"sandbox": {"isolation": "container"}}, "container")
    session_runtime.record_git_exposure(checkout, container_run, reporter=_QUIET)
    assert _record(checkout) == "container\n"


_UNCONFINED = {"sandbox": {"isolation": "none"}}


@pytest.mark.parametrize(
    ("recorded", "refusal", "enough"),
    [
        (
            "partial\n",
            r"ran under sandbox\.isolation = 'partial' and this command resolves 'none'",
            "'partial' or 'full'",
        ),
        (
            "full\n",
            r"ran under sandbox\.isolation = 'full' and this command resolves 'none'",
            "'full'",
        ),
        ("2026-11-30T10:00:00+00:00\n", r"its record does not name, counted as 'full',", "'full'"),
    ],
)
def test_a_weaker_level_than_the_record_names_is_refused(
    tmp_path: pathlib.Path, recorded: str, refusal: str, enough: str
) -> None:
    """A reader of a recorded checkout took its level from its own config alone.

    Under a weaker one it read what the checkout's commands wrote with more reach than they
    had. A record an older agent6 wrote names no level, and counts as the strongest. The
    refusal says where the record is, that it stays, and each level that is strong enough.
    """
    checkout = tmp_path / "repo"
    (checkout / ".git").mkdir(parents=True)
    record = paths.git_exposure_record(checkout)
    record.parent.mkdir(parents=True)
    record.write_text(recorded, encoding="utf-8")

    with pytest.raises(jail_launcher.JailUnavailableError, match=refusal) as refused:
        tools_policy.workspace_jail(
            checkout, config_model.Config.model_validate(_UNCONFINED), ran_under=""
        )
    assert str(refused.value).endswith(
        f". agent6's record of that level ({record}) does not expire: while it stands, the"
        f" checkout needs {enough}."
    )


@pytest.mark.parametrize(
    ("recorded", "ran_under", "names_it"),
    [
        ("partial\n", "partial", True),
        ("2026-11-30T10:00:00+00:00\n", "full", True),
        ("full\n", "partial", True),
        ("partial\n", "full", False),
        (None, "full", False),
    ],
    ids=["tie", "tie, no level named", "record stronger", "record weaker", "no record"],
)
def test_the_refusal_names_the_record_only_where_it_gives_the_level(
    tmp_path: pathlib.Path, recorded: str | None, ran_under: str, names_it: bool
) -> None:
    """The refusal spoke of agent6's record and said nowhere which file that is.

    A child's session record gives a level too, and then the checkout's file may be missing or
    hold a weaker one.
    """
    checkout = tmp_path / "repo"
    (checkout / ".git").mkdir(parents=True)
    record = paths.git_exposure_record(checkout)
    if recorded is not None:
        record.parent.mkdir(parents=True)
        record.write_text(recorded, encoding="utf-8")

    with pytest.raises(jail_launcher.JailUnavailableError) as refused:
        tools_policy.workspace_jail(
            checkout, config_model.Config.model_validate(_UNCONFINED), ran_under=ran_under
        )
    named = f" ({record})" if names_it else ""
    assert f". agent6's record of that level{named} does not expire: " in str(refused.value)


@pytest.mark.parametrize("recorded", ["none\n", "container\n", None])
def test_a_record_of_no_jail_sets_no_floor(tmp_path: pathlib.Path, recorded: str | None) -> None:
    """A checkout whose commands ran unconfined, in a container or never reads as today."""
    checkout = tmp_path / "repo"
    (checkout / ".git").mkdir(parents=True)
    if recorded is not None:
        record = paths.git_exposure_record(checkout)
        record.parent.mkdir(parents=True)
        record.write_text(recorded, encoding="utf-8")

    config = config_model.Config.model_validate(_UNCONFINED)
    assert tools_policy.workspace_jail(checkout, config, ran_under="").isolation == "none"


def test_a_container_checkout_is_read_in_the_hosts_jail(tmp_path: pathlib.Path) -> None:
    """Under `container`, agent6's side of a checkout ran on the host with no jail at all.

    The container bounds the model's commands; agent6's own reads of what they wrote run on
    the host, where only the host's jail bounds them.
    """
    checkout = tmp_path / "repo"
    (checkout / ".git").mkdir(parents=True)
    config = config_model.Config.model_validate({"sandbox": {"isolation": "container"}})
    auto = detect.resolve_isolation("auto", detect.probed_environment())

    assert tools_policy.workspace_jail(checkout, config, ran_under="").isolation == auto


def test_a_container_run_copies_out_of_its_clone_in_the_hosts_jail(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A container run copied its clone's commits out with `git upload-pack` unjailed.

    The container's commands write the clone's `.git`, which names what upload-pack reads.
    """
    clone = tmp_path / "clone"
    (clone / ".git").mkdir(parents=True)
    session = sessions_layout.SessionLayout(tmp_path / "state", "container-clone")
    session.ensure()
    providers = mock.Mock(rm_role=harness_config.RoleModel(provider="test", model="test"))
    monkeypatch.setattr(
        session_runtime, "build_session_providers", mock.Mock(return_value=providers)
    )
    monkeypatch.setattr(session_runtime, "prepare_container_execution", mock.Mock())
    senders: list[kinds.JailPolicy] = []
    target = run_chain.MirrorTarget

    def _target(repository: pathlib.Path, sender: kinds.JailPolicy) -> run_chain.MirrorTarget:
        senders.append(sender)
        return target(repository, sender)

    monkeypatch.setattr(run_chain, "MirrorTarget", _target)
    frontend = mock.MagicMock()
    frontend.stream_modes.return_value = (False, False)
    # The setup has built the copy's target by here: stop before the loop.
    frontend.make_steer_state.side_effect = RuntimeError("setup checked")
    env = detect.probed_environment()
    inputs = execution.ExecutionInputs(
        explicit_leaves=frozenset(),
        session_id=session.session_id,
        mode="run",
        role="worker",
        isolation=detect.resolve_isolation("container", env),
        tui_enabled=False,
        interactive=False,
        task="do the thing",
        gate=lambda current, _budget, _available: current,
        mirror_into=tmp_path / "repository",
        chain_branch=None,
        base_sha="",
        untracked_at_start=frozenset(),
        resume_state_path=session.session_dir / "loop_state.json",
        undo_forker=lambda: None,
        prompts=mock.MagicMock(),
        ask_transcript_task="",
    )

    with pytest.raises(RuntimeError, match="setup checked"):
        execution.run_execution(
            config_model.Config.model_validate({"sandbox": {"isolation": "container"}}),
            session,
            inputs,
            execution_id="test",
            frontend=frontend,
            reporter=app_reporter.Reporter(out=lambda _line: None, err=lambda _line: None),
            events=event_log.EventSink(session.logs_path),
            transcript_sink=mock.MagicMock(),
            cwd=clone,
            state_dir=tmp_path / "state",
        )

    assert [sender.isolation for sender in senders] == [detect.resolve_isolation("auto", env)]


def test_a_machines_in_place_tool_records_a_linked_worktrees_git_dir(
    tmp_path: pathlib.Path,
) -> None:
    """A machine's in-place tool wrote a linked worktree's record with no git dir.

    agent6's git then refused in that worktree, and the next start took the dir from a `.git`
    file the machine's tools could have rewritten.
    """
    repo, worktree = tmp_path / "main", (tmp_path / "wt").resolve()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "init"], check=True)
    subprocess.run([*git, "worktree", "add", "-q", "-b", "side", str(worktree)], check=True)
    # `cli_main` sets the git policy, and the start copy runs in the worktree's git jail.
    session_setup.apply_git_ops_policy(config_model.Config())
    build = machine_run.machine_tool_policy_factory(
        {"": state_configs.StateConfig(config_model.Config(), "partial")},
        worktree,
        protect_paths=(),
        data_dir=None,
        shared_writes=(),
    )

    build("", ("true",), 5.0, ())
    held = paths.GitExposure("partial", (repo / ".git").resolve())
    assert paths.git_exposure(worktree) == held
    # A tool rewrote the pointer: the next call keeps the dir the record holds.
    (worktree / ".git").write_text(f"gitdir: {tmp_path / 'planted'}\n", encoding="utf-8")
    build("", ("true",), 5.0, ())
    assert paths.git_exposure(worktree) == held


def test_a_start_refuses_a_git_file_that_is_no_linked_worktrees(tmp_path: pathlib.Path) -> None:
    """A start in a submodule's checkout wrote a record, and agent6's git refused there after.

    Its `.git` file names a git dir no record holds, so the git jail has nothing to open on:
    the start refuses before commands get the access, and writes no record.
    """
    checkout, module = tmp_path / "super" / "sub", tmp_path / "super" / ".git" / "modules" / "sub"
    checkout.mkdir(parents=True)
    module.mkdir(parents=True)
    (checkout / ".git").write_text("gitdir: ../.git/modules/sub\n", encoding="utf-8")

    writable = _controls({}, "partial")
    assert "names no linked worktree" in (
        session_runtime.git_file_refusal(checkout, writable, None) or ""
    )
    assert session_runtime.git_file_refusal(checkout, _controls({}, "full"), None) is None
    with pytest.raises(jail_launcher.JailUnavailableError, match="names no linked worktree"):
        session_runtime.record_git_exposure(checkout, writable, reporter=_QUIET)
    assert not paths.git_exposure_record(checkout).exists()
    # At `none` no git runs in a jail: the record is the level alone.
    session_runtime.record_git_exposure(checkout, _controls({}, "none"), reporter=_QUIET)
    assert paths.git_exposure(checkout) == paths.GitExposure("none", None)
