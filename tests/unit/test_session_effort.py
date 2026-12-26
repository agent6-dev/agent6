# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`--effort` sets a session's reasoning effort, which the session keeps as it keeps its model."""

from __future__ import annotations

import dataclasses
import json
import pathlib
from collections.abc import Callable, Sequence
from typing import Any, get_args

import pytest

from agent6 import kinds, paths
from agent6.app import execution
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.config import validation
from agent6.sessions import journal, manifest
from agent6.ui import spawn
from agent6.ui.cli import parser as cli_parser
from agent6.ui.cli import session_prompt
from agent6.viewmodel import policy
from tests.unit import test_parked_start as parked
from tests.unit import test_session_role as sessions

repo = sessions.repo
configure = sessions.configure
calls = sessions.calls
executed = sessions.executed

_SMALL = '[models.small]\nmodel = "chatgpt/gpt-6.1-terra"\neffort = "{}"\n'
_DEEP = '[models.deep]\nmodel = "anthropic/claude-opus-5-6"\neffort = "high"\n'


def line(session_id: str = "s-AAAAAA") -> str:
    """Return the line that names a session's own model."""
    return policy.model_lines(sessions.record(session_id))[0]


def test_every_session_command_takes_each_effort() -> None:
    parser = cli_parser.build_parser()
    efforts = get_args(kinds.EffortSetting)
    for argv in (["run", "t"], ["plan", "run", "t"], ["ask", "query", "t"], ["resume"], ["fork"]):
        assert parser.parse_args(argv).effort is None
        for effort in efforts:
            assert parser.parse_args([*argv, "--effort", effort]).effort == effort
        with pytest.raises(SystemExit):
            parser.parse_args([*argv, "--effort", "tiny"])


@pytest.mark.parametrize(
    ("argv", "ran_at", "says"),
    [
        ([], "claude-base", "worker anthropic/claude-base effort high from flag"),
        (
            ["--model", "small"],
            "gpt-6.1-terra",
            "small chatgpt/gpt-6.1-terra effort high from flag",
        ),
        (
            ["--model", "chatgpt/other"],
            "other",
            "worker chatgpt/other effort high from flag",
        ),
    ],
    ids=["config", "role", "model"],
)
def test_the_flag_is_kept_until_another_effort_or_model(
    configure: Callable[..., None],
    calls: list[dict[str, Any]],
    argv: list[str],
    ran_at: str,
    says: str,
) -> None:
    """No command took an effort for one session, and each start read the config's."""
    configure(_SMALL.format("low"), _DEEP)
    assert sessions.start(*argv, "--effort", "high") == 0
    assert (sessions.ran(calls), line()) == ([(ran_at, "high")], says)
    assert sessions.resume() == 0
    assert (sessions.ran(calls), line()) == ([(ran_at, "high")], says)
    assert sessions.fork("--steer", "Go on") == 0
    assert (sessions.ran(calls), line("f-AAAAAA")) == ([(ran_at, "high")], says)

    assert sessions.resume("--effort", "low") == 0
    assert sessions.resume() == 0
    assert sessions.ran(calls) == [(ran_at, "low")] * 2
    assert sessions.resume("--model", "deep") == 0
    assert sessions.resume("--model", "chatgpt/other") == 0
    assert sessions.ran(calls) == [("claude-opus-5-6", "high"), ("other", None)]


@pytest.mark.usefixtures("repo")
def test_the_flag_changes_the_effort_of_a_role_alone(
    configure: Callable[..., None], executed: list[config_model.Config]
) -> None:
    keys = 'temperature = 0.5\nverify = "turn"\ntask_finish_retries = 1\n'
    configure(_SMALL.format("low") + keys)
    assert sessions.start("--model", "small", "--effort", "off") == 0
    (cfg,) = executed
    small = cfg.role_settings("small")
    assert cfg.role_settings("worker") == dataclasses.replace(small, effort="off")
    assert small.effort == "low"


@pytest.mark.parametrize("role", ["", "small"])
def test_an_edit_of_the_config_does_not_change_a_sessions_effort(
    configure: Callable[..., None], calls: list[dict[str, Any]], role: str
) -> None:
    """A resume took the effort that the config named by then, on the recorded model."""
    worker = '[models.worker]\neffort = "{}"\n'
    configure(_SMALL.format("low"), worker.format("low"))
    assert sessions.start(*(["--model", role] if role else [])) == 0
    before = line()
    assert before.endswith(" effort low from global")
    configure(_SMALL.format("max"), worker.format("max"))
    assert sessions.resume() == 0
    assert sessions.resume("--preset", "no_review") == 0
    assert [effort for _model, effort in sessions.ran(calls)] == ["low"] * 3
    assert line() == before


def test_a_session_that_ran_at_auto_stays_at_auto(
    configure: Callable[..., None], calls: list[dict[str, Any]]
) -> None:
    """The record holds null: the session sent no effort."""
    configure()
    assert sessions.start() == 0
    saved = sessions.record().models.driver
    assert saved is not None and (saved.effort, saved.effort_source) == (None, "provider default")
    before = line()
    configure('[models.worker]\neffort = "high"\n')
    assert sessions.resume() == 0
    assert sessions.ran(calls) == [("claude-base", None)] * 2
    assert line() == before


def test_a_record_without_an_effort_takes_the_roles(
    configure: Callable[..., None], calls: list[dict[str, Any]]
) -> None:
    """A manifest from before efforts were recorded holds no source for one."""
    configure(_SMALL.format("low"))
    assert sessions.start("--model", "small") == 0
    path = sessions.directory() / manifest.MANIFEST_NAME
    saved = json.loads(path.read_text())
    saved["models"]["driver"].update(effort=None, effort_source="")
    path.write_text(json.dumps(saved))
    configure(_SMALL.format("max"))
    calls.clear()
    assert sessions.resume() == 0
    assert sessions.ran(calls) == [("gpt-6.1-terra", "max")]


@pytest.mark.parametrize("continues", [["--steer", "Go on"], ["--no-run"]], ids=["runs", "no-run"])
def test_a_forks_own_effort_is_recorded_in_the_fork_alone(
    configure: Callable[..., None], calls: list[dict[str, Any]], continues: list[str]
) -> None:
    configure(_SMALL.format("low"))
    assert sessions.start("--model", "small") == 0
    calls.clear()
    assert sessions.fork("--effort", "max", *continues) == 0
    assert line("f-AAAAAA") == "small chatgpt/gpt-6.1-terra effort max from flag"
    assert line() == "small chatgpt/gpt-6.1-terra effort low from global"
    if "--no-run" in continues:
        assert sessions.resume(session_id="f-AAAAAA") == 0
    assert sessions.ran(calls) == [("gpt-6.1-terra", "max")]


@pytest.mark.parametrize(
    ("first", "again", "effort"),
    [(["--effort", "high"], [], "high"), ([], [], "low"), ([], ["--effort", "max"], "max")],
    ids=["start", "config", "resume"],
)
def test_a_parked_start_runs_the_effort_of_its_record_or_of_its_resume(
    configure: Callable[..., None],
    calls: list[dict[str, Any]],
    repo: pathlib.Path,
    first: list[str],
    again: list[str],
    effort: str,
) -> None:
    worker = '[models.worker]\neffort = "{}"\n'
    configure(worker.format("low"))
    parked.park(repo, *first, "Inspect it")
    configure(worker.format("medium"))
    assert sessions.cli("resume", "parked-AAAAAA", *again) == 0
    assert sessions.ran(calls) == [("claude-base", effort)]


def test_a_follow_up_and_a_background_worker_keep_the_effort(
    configure: Callable[..., None],
    calls: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The record has it: neither gets the flag."""
    configure()
    assert sessions.start("--effort", "high") == 0
    calls.clear()
    answers = iter(["Go on", "/exit"])
    code = session_prompt.end_of_session_prompt(
        rc=0, session_id="s-AAAAAA", session_dir=sessions.directory(), ask=lambda _: next(answers)
    )
    assert (code, sessions.ran(calls)) == (0, [("claude-base", "high")])

    left_out = journal.SessionStop(execution_id="e", reason="detached", last_turn=1)
    handed: list[list[str]] = []

    def detached(*_a: object, **_k: object) -> execution.ExecutionEnd:
        return execution.ExecutionEnd(0, detached=left_out)

    def hand_over(_cwd: object, _sid: str, *, flags: Sequence[str], **_k: object) -> str:
        handed.append(list(flags))
        return ""

    with monkeypatch.context() as patched:
        patched.setattr(execution, "run_execution", detached)
        patched.setattr(spawn, "spawn_detached_resume", hand_over)
        assert sessions.resume("--effort", "max") == 0
    assert handed == [[]]
    assert sessions.resume() == 0
    assert sessions.ran(calls) == [("claude-base", "max")]


@pytest.mark.parametrize("command", ["run", "resume", "fork"])
def test_an_effort_that_the_provider_does_not_take_refuses_as_the_key_does(
    configure: Callable[..., None], capsys: pytest.CaptureFixture[str], command: str
) -> None:
    """The refusal is the config's own, and it comes before the start, the resume and the fork."""
    thinks = '[providers.claude]\nbackend = "anthropic"\nauth_style = "none"\n'
    configure(
        '[models.small]\nmodel = "claude/opus"\neffort = "off"\ntemperature = 0.5\n', extra=thinks
    )
    argv: dict[str, tuple[str, ...]] = {
        "run": ("run", "--session-id", "n-AAAAAA", "--model", "small", "Inspect it"),
        "resume": ("resume", "s-AAAAAA", "--steer", "Go on"),
        "fork": ("fork", "s-AAAAAA", "--session-id", "n-AAAAAA", "--no-run"),
    }
    if command != "run":
        assert sessions.start() == 0
        path = sessions.directory() / manifest.MANIFEST_NAME
        saved = json.loads(path.read_text())
        saved["models"]["driver_role"] = "small"
        saved["models"]["driver"].update(provider="claude", model="opus")
        path.write_text(json.dumps(saved))
    capsys.readouterr()
    assert sessions.cli(*argv[command], "--effort", "high") == 2
    assert (
        capsys.readouterr()
        .err.splitlines()[-1]
        .endswith(
            'models.small.temperature = 0.5 reaches small on backend "anthropic", where'
            ' effort = "high" enables thinking. Remove temperature.'
        )
    )
    assert not sessions.directory("n-AAAAAA").exists()


@pytest.mark.usefixtures("configure")
def test_a_settings_row_names_what_set_the_effort(repo: pathlib.Path) -> None:
    recorded = kinds.SessionDriver(
        "worker", kinds.ModelRoute("anthropic", "m"), effort="low", effort_source="global"
    )
    loaded = session_setup.load_session_config(repo, (), mode="run", model=recorded)
    assert loaded.applied_sources["models.worker.effort"] == "execution"
    assert loaded.effort_source == "global"
    flagged = session_setup.load_session_config(repo, (), mode="run", model=recorded, effort="max")
    assert flagged.applied_sources["models.worker.effort"] == "flag"
    assert (flagged.effort_source, flagged.config.role_settings("worker").effort) == ("flag", "max")
    plain = session_setup.load_session_config(repo, (), mode="run")
    assert "models.worker.effort" not in plain.applied_sources and plain.effort_source == ""
    assert not paths.repo_config_path(repo).exists()
    with pytest.raises(validation.ConfigError):
        session_setup.load_session_config(repo, (), mode="run", model="high:small", effort="low")


def test_an_undo_in_a_fork_keeps_the_effort_of_the_fork(
    configure: Callable[..., None], calls: list[dict[str, Any]]
) -> None:
    """The new session ran at the effort of the session that holds the checkpoint."""
    undone = sessions.undo_in_a_fork("--effort", "high")
    driver = sessions.record(undone).models.driver
    assert driver is not None
    assert (driver.effort, driver.effort_source) == ("high", "flag")
    calls.clear()
    assert sessions.resume(session_id=undone) == 0
    assert sessions.ran(calls) == [("gpt-6.1-terra", "high")]
