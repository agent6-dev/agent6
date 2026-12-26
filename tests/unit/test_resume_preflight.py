# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 resume` preflight ordering.

The snapshot-version refusal must land BEFORE the egress broker is spawned (like `fork`, which
refuses instantly), so a v1-snapshot resume never spawns a broker + netns or prints the egress
preamble.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import time
from typing import Any

import pytest

from agent6 import __version__, kinds, operator_input, paths
from agent6.app import confine, execution, preflight, resume_record, role_providers, run
from agent6.app import reporter as app_reporter
from agent6.app import resume as resume_mod
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import layer, layer_data
from agent6.harness import loop_snapshot
from agent6.sandbox import detect
from agent6.sessions import event_log, ipc_requests, ipc_steer, journal, process
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.ui.cli import resume as cli_resume
from agent6.ui.cli import run as cli_run
from agent6.vcs.git import read as git_read
from tests.unit import test_operator_images


def _git_repo(path: pathlib.Path) -> None:
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=path, check=True)
    (path / "seed.txt").write_text("seed\n")
    subprocess.run(["git", "add", "seed.txt"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=path, check=True)


def test_parked_resume_applies_a_config_selected_preset_at_its_own_rank(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The parked branch is the SECOND preset replay site.

    It handed the raw stamped name to load_effective, which took it for a flag that outranks both
    configs, so a parked submission under a config-selected preset started under a config its
    original submission never had.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "parked-AAAA11"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "parked-AAAA11",
                "mode": "run",
                "user_task": "queued work",
                "parked": {"task": "queued work"},
                "harness": {"preset": "t", "preset_source": "global"},
            }
        ),
        encoding="utf-8",
    )
    seen: list[object] = []

    def _capture_load_effective(*_a: object, preset: object = "", **_k: object) -> object:
        from agent6.config import validation

        seen.append(preset)
        raise validation.ConfigError("stop before run_task")  # short-circuit the branch

    monkeypatch.setattr(layer, "load_effective", _capture_load_effective)
    rc = cli_resume._cmd_resume((), "parked-AAAA11", force=False)
    assert rc == 2
    assert seen == [kinds.RankedPreset("t", "global")]


def test_resume_refuses_a_malformed_steer_directive_before_any_execution(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A malformed steer directive is refused before any execution.

    Every front-end's continue lands on `resume --steer`; an execution spent on a directive the loop
    declines ends as a silent finish and flips a passed run to failed.
    """
    monkeypatch.chdir(tmp_path)
    assert cli_resume._cmd_resume((), "any-run-AAAAAA", force=False, steer="/pin") == 2
    assert "pin needs an instruction" in capsys.readouterr().err


def _park_manifest(session_dir: pathlib.Path, *, preset: str, source: kinds.PresetSource) -> None:
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": session_dir.name,
                "mode": "run",
                "user_task": "queued work",
                "parked": {"task": "queued work"},
                "harness": {"preset": preset, "preset_source": source},
            }
        ),
        encoding="utf-8",
    )


def _stub_start_of_run(
    resume: object, monkeypatch: pytest.MonkeyPatch, tmp: pathlib.Path
) -> dict[str, Any]:
    """Let a parked resume reach `run_task`; capture the kwargs it hands over."""
    _stub_load_effective(monkeypatch, _PLANNER_AND_WORKER, tmp)
    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)  # no key in a unit test
    captured: dict[str, Any] = {}

    def _capture_run_task(*_a: object, **k: object) -> int:
        captured.update(k)
        return 0

    monkeypatch.setattr(run, "run_task", _capture_run_task)
    return captured


def test_parked_resume_carries_the_original_flag_selected_profile_stamp(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A parked execution never ran, but its manifest recorded a flag-selected preset.

    Restarting it must stamp the same name and source, so a later resume or fork keeps the flag's
    precedence; deriving the stamp from the (empty) resume `preset` dropped the source and
    silently downgraded a flag-selected preset's blocking veto on the next execution.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    _park_manifest(
        paths.state_dir(repo) / "sessions" / "runs" / "parked-BBBB22",
        preset="strict",
        source="flag",
    )
    captured = _stub_start_of_run(resume_mod, monkeypatch, tmp_path)

    assert cli_resume._cmd_resume((), "parked-BBBB22", force=False) == 0
    assert captured["effective"].preset == kinds.RankedPreset("strict", "flag")


def test_parked_resume_with_its_own_preset_flag_stamps_that_preset(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fresh flag choice for this execution never pins the manifest's old stamp."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    _park_manifest(
        paths.state_dir(repo) / "sessions" / "runs" / "parked-CCCC33",
        preset="strict",
        source="flag",
    )
    captured = _stub_start_of_run(resume_mod, monkeypatch, tmp_path)

    assert cli_resume._cmd_resume((), "parked-CCCC33", force=False, preset="none") == 0
    assert captured["effective"].preset == kinds.RankedPreset("none", "flag")


def test_parked_resume_of_a_config_selected_preset_keeps_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A parked resume of a config-selected preset took the one that the config named by then.

    Its blocking veto must survive as a flag-selected one's does.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    _park_manifest(
        paths.state_dir(repo) / "sessions" / "runs" / "parked-DDDD44",
        preset="hardened",
        source="global",
    )
    captured = _stub_start_of_run(resume_mod, monkeypatch, tmp_path)

    assert cli_resume._cmd_resume((), "parked-DDDD44", force=False) == 0
    assert captured["effective"].preset == kinds.RankedPreset("hardened", "global")


class _Stop(Exception):  # noqa: N818  # a signal, not an error  # a signal, not an error
    """Sentinel: the resume path reached the seam past the assertion point."""


def _plan_session_dir(repo: pathlib.Path, session_id: str) -> None:
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / session_id
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        json.dumps({"version": 0, "session_id": session_id, "mode": "plan", "user_task": "t"}),
        encoding="utf-8",
    )
    (session_dir / "loop_state.json").write_text(
        json.dumps(
            {
                "version": loop_snapshot.SNAPSHOT_VERSION,
                "observed": None,
                "messages": [],
                "tool_calls": 0,
                "next_turn": 1,
                "root_task_id": None,
                "original_task": "t",
                "verify_command": [],
            }
        ),
        encoding="utf-8",
    )


_PROVIDER_TOML = """
[agent6]
config_version = 1

[providers.anthropic]
backend = "anthropic"
api_key_env = "ANTHROPIC_API_KEY"

[models.default]
model = "anthropic/planner-model"

[models.reviewer]
model = "anthropic/planner-model"
"""

_PLANNER_CONFIG = (
    _PROVIDER_TOML
    + """
[models.planner]
model = "anthropic/planner-model"
"""
)

_PLANNER_AND_WORKER = (
    _PLANNER_CONFIG
    + """
[models.worker]
model = "anthropic/worker-model"
"""
)


def _stub_load_effective(
    monkeypatch: pytest.MonkeyPatch, toml_body: str, tmp: pathlib.Path
) -> None:
    from agent6.config import layer, layer_presets
    from agent6.config import model as config_model

    cfg_path = tmp / "cfg.toml"
    cfg_path.write_text(toml_body, encoding="utf-8")
    cfg = config_model.load_config(cfg_path)

    # The real type: preflight reads `explicit_leaves` off it to tell a DEFAULT
    # this host cannot honour (degrade) from a value the operator wrote down
    # (refuse), and a stand-in cannot answer for that.
    def _load(
        *_a: object, preset: str | kinds.RankedPreset = "", **_k: object
    ) -> layer_data.EffectiveConfig:
        applied = layer_presets.select_preset([], preset)
        return layer_data.EffectiveConfig(config=cfg, sources={}, layers=(), preset=applied)

    monkeypatch.setattr(layer, "load_effective", _load)


def test_plan_resume_requires_the_planner_role(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan resumes under the planner role with the required default configured."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    _plan_session_dir(repo, "plan-AAAA11")
    _stub_load_effective(monkeypatch, _PLANNER_CONFIG, tmp_path)

    def _stop(*_a: object, **_k: object) -> object:
        raise _Stop()

    monkeypatch.setattr(detect, "probed_environment", _stop)
    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)  # no key in a unit test
    with pytest.raises(_Stop):
        cli_resume._cmd_resume((), "plan-AAAA11", force=False)


def test_resume_preset_flag_is_recorded_for_later_executions(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`resume --preset X` stamps X as the run's flag-selected preset for later executions.

    A later plain resume replays X and every listing names it; without the flag the stamp is
    untouched.
    """
    from agent6.sessions import manifest as sessions_manifest

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "deny")
    _plan_session_dir(repo, "plan-PRESET1")
    _stub_load_effective(monkeypatch, _PLANNER_CONFIG, tmp_path)
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "plan-PRESET1"

    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)  # no key in a unit test
    monkeypatch.setattr(session_runtime, "select_isolation", _unconfined)
    monkeypatch.setattr(git_read, "verify_git_identity", _nothing)
    monkeypatch.setattr(execution, "run_execution", _finished_execution)
    assert cli_resume._cmd_resume((), "plan-PRESET1", force=False, preset="no_review") == 0
    picked = kinds.RankedPreset("no_review", "flag")
    assert sessions_manifest.read_manifest(session_dir).harness.ranked_preset == picked
    assert cli_resume._cmd_resume((), "plan-PRESET1", force=False) == 0
    assert sessions_manifest.read_manifest(session_dir).harness.ranked_preset == picked


def test_resume_writes_its_worker_pid_only_after_the_preflight_passed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resume writes its worker pid only after the preflight passed.

    A hub's detached resume reads worker.pid as the child owning the run and `sessions show` reads
    it as a live worker; a pid written before the preflight makes every refusal past that point (the
    checkout lock, a missing snapshot, the git guards, config, isolation) read "resuming" from the
    hub and "alive" from the listing.
    """
    from agent6.app import execution

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    _plan_session_dir(repo, "plan-PIDORDER")
    _stub_load_effective(monkeypatch, _PLANNER_CONFIG, tmp_path)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "deny")  # run_commands="ask" with no tty refuses
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "plan-PIDORDER"
    order: list[str] = []
    real_write = process.write_worker_pid

    def _write(session_dir: pathlib.Path, pid: int, execution: str, *, shared: bool) -> None:
        order.append("pid")
        real_write(session_dir, pid, execution, shared=shared)

    monkeypatch.setattr(process, "write_worker_pid", _write)

    def _refuse(*_a: object, **_k: object) -> str:
        order.append("isolation")
        raise preflight.SessionRefusedError(2)

    monkeypatch.setattr(session_runtime, "select_isolation", _refuse)
    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)  # no key in a unit test
    assert cli_resume._cmd_resume((), "plan-PIDORDER", force=False) == 2
    assert order == ["isolation"]
    assert not (session_dir / "worker.pid").exists()

    def _select(*_a: object, **_k: object) -> str:
        order.append("isolation")
        return "none"

    def _none(*_a: object, **_k: object) -> None:
        return None

    def _execution(*_a: object, **_k: object) -> execution.ExecutionEnd:
        order.append("execution")
        assert (session_dir / "worker.pid").is_file()  # owned before the execution runs
        return execution.ExecutionEnd(rc=0)

    order.clear()
    monkeypatch.setattr(session_runtime, "select_isolation", _select)
    monkeypatch.setattr(session_setup, "check_provider_keys", _none)  # no key in a unit test
    monkeypatch.setattr(execution, "run_execution", _execution)
    assert cli_resume._cmd_resume((), "plan-PIDORDER", force=False) == 0
    assert order == ["isolation", "pid", "execution"]


def test_retrying_a_refused_resume_queues_its_image_steer_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused merge left the resume prompt queued beside the retry's copy."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "deny")
    sid = "plan-RETRY"
    _plan_session_dir(repo, sid)
    _stub_load_effective(monkeypatch, _PLANNER_CONFIG, tmp_path)
    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)
    monkeypatch.setattr(session_runtime, "select_isolation", _unconfined)
    monkeypatch.setattr(execution, "run_execution", _finished_execution)
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / sid
    image = test_operator_images.stored(session_dir)
    message = operator_input.OperatorInput(parts=("match this", image), message_id="m2")

    def resume(*, merge_from: str) -> int:
        ipc_steer.write_launch_input(session_dir, message, follow_up=True)
        return cli_resume._cmd_resume(
            (), sid, force=False, merge_from=merge_from, steer=message.text
        )

    assert resume(merge_from="feature") == 2  # A plan cannot merge a branch.
    refused_queue = ipc_steer.queued_steers(session_dir)
    assert resume(merge_from="") == 0
    assert ipc_steer.queued_steers(session_dir) == (
        ipc_steer.QueuedSteer(text=message.text, images=(image,), message_id="m2"),
    )
    assert refused_queue == ()
    assert not ipc_steer.steer_request_pending(session_dir)


def test_a_late_resume_refusal_does_not_record_unrun_preset_or_model_picks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A late resume refusal records no unrun preset or model pick.

    A pick becomes the run's recorded default only when its execution starts; a refusal leaves the
    last running execution's choices intact.
    """
    from agent6.sessions import manifest as sessions_manifest

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    _plan_session_dir(repo, "plan-PICKREFUSE")
    _stub_load_effective(monkeypatch, _PLANNER_CONFIG, tmp_path)
    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)

    def _refuse(*_a: object, **_k: object) -> str:
        raise preflight.SessionRefusedError(2)

    monkeypatch.setattr(session_runtime, "select_isolation", _refuse)

    assert (
        cli_resume._cmd_resume(
            (),
            "plan-PICKREFUSE",
            force=False,
            preset="no_review",
            model="anthropic/claude-y",
        )
        == 2
    )
    manifest = sessions_manifest.read_manifest(
        paths.state_dir(repo) / "sessions" / "runs" / "plan-PICKREFUSE"
    )
    assert manifest.harness.preset == "none"
    assert manifest.models.driver is None


def test_a_resume_after_a_death_mid_turn_asks_nothing_and_keeps_the_record_for_the_loop(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A resume over an in-flight turn record asks no question and leaves the record to the loop.

    The resume asked whether to replay the turn. The loop hands the model the turn with its
    cut-off calls unrun, so a startup failure before the loop must leave the record in place.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    _plan_session_dir(repo, "plan-CRASHMARK")
    _stub_load_effective(monkeypatch, _PLANNER_CONFIG, tmp_path)
    marker = (
        paths.state_dir(repo)
        / "sessions"
        / "runs"
        / "plan-CRASHMARK"
        / loop_snapshot.TURN_IN_FLIGHT_NAME
    )
    flight = loop_snapshot.TurnInFlight(
        turn=1,
        assistant=({"type": "tool_use", "id": "c1", "name": "run_command", "input": {}},),
    )
    loop_snapshot.write_turn_marker(marker, flight)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "deny")
    monkeypatch.setattr(session_runtime, "select_isolation", _unconfined)
    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)
    monkeypatch.setattr(git_read, "verify_git_identity", _nothing)

    def _fail_startup(*_a: object, **_k: object) -> object:
        raise _Stop()

    monkeypatch.setattr(execution, "run_execution", _fail_startup)

    with pytest.raises(_Stop):
        cli_resume._cmd_resume((), "plan-CRASHMARK", force=False)

    assert "mid-turn" not in capsys.readouterr().err
    assert loop_snapshot.read_turn_marker(marker) == flight


def test_a_resume_over_an_in_flight_record_that_does_not_parse_leaves_it_to_the_loop(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A record another agent6 version wrote stops nothing before the loop, which drops it.

    The start read it to tell a death mid-turn; a record that does not parse is no death.
    """
    from unittest import mock

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.delenv("AGENT6_DETACHED_AWAY", raising=False)
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "note-GARBAGE"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "note-GARBAGE",
                "mode": "run",
                "user_task": "t",
                "base_sha": base,
                "base_branch": "main",
                "run_branch": "agent6/note-GARBAGE",
            }
        ),
        encoding="utf-8",
    )
    (session_dir / "loop_state.json").write_text(
        json.dumps(
            {
                "version": loop_snapshot.SNAPSHOT_VERSION,
                "observed": None,
                "messages": [],
                "tool_calls": 0,
                "next_turn": 1,
                "root_task_id": None,
                "original_task": "t",
                "verify_command": [],
            }
        ),
        encoding="utf-8",
    )
    marker = session_dir / loop_snapshot.TURN_IN_FLIGHT_NAME
    marker.write_text('{"turn": "one"}', encoding="utf-8")
    _stub_load_effective(monkeypatch, _PLANNER_AND_WORKER, tmp_path)
    monkeypatch.setattr(session_runtime, "select_isolation", _unconfined)
    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)
    monkeypatch.setattr(execution, "run_execution", _finished_execution)
    assert (
        resume_mod.resume_task(
            (), "note-GARBAGE", started_at=time.time(), frontend=mock.MagicMock(), force=False
        )
        == 0
    )
    assert "mid-turn" not in capsys.readouterr().err
    assert marker.read_text(encoding="utf-8") == '{"turn": "one"}'


def _unconfined(*_a: object, **_k: object) -> str:
    return "none"


def _nothing(*_a: object, **_k: object) -> None:
    return None


def _finished_execution(*_a: object, **_k: object) -> object:
    from agent6.app import execution

    return execution.ExecutionEnd(0)


def _session_record(
    repo: pathlib.Path, session_id: str, mode: str, **fields: object
) -> pathlib.Path:
    """Write a session of the mode in its own bucket, at HEAD, with the snapshot a resume reads."""
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    session_dir = (
        sessions_layout.bucket_dir(paths.state_dir(repo), kinds.session_bucket(mode)) / session_id
    )
    session_dir.mkdir(parents=True)
    manifest: dict[str, object] = {
        "version": 0,
        "session_id": session_id,
        "mode": mode,
        "user_task": "t",
    }
    if mode == "run":
        manifest |= {"base_sha": base, "base_branch": "main", "run_branch": f"agent6/{session_id}"}
    (session_dir / "manifest.json").write_text(json.dumps(manifest | fields), encoding="utf-8")
    (session_dir / "loop_state.json").write_text(
        json.dumps(
            {
                "version": loop_snapshot.SNAPSHOT_VERSION,
                "observed": None,
                "messages": [],
                "tool_calls": 0,
                "next_turn": 1,
                "root_task_id": None,
                "original_task": "t",
                "verify_command": [],
            }
        ),
        encoding="utf-8",
    )
    return session_dir


def test_a_task_steer_on_resume_queues_a_task_for_a_finished_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`resume --steer "/task TEXT"` queues TEXT as one task request and writes no steer.

    No test drove `/task` through a resume: its text sent to the model as a steer, or
    dropped, passed.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "deny")
    session_dir = _session_record(repo, "run-TASK11", "run")
    _stub_load_effective(monkeypatch, _PLANNER_AND_WORKER, tmp_path)
    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)
    monkeypatch.setattr(session_runtime, "select_isolation", _unconfined)
    monkeypatch.setattr(git_read, "verify_git_identity", _nothing)
    monkeypatch.setattr(execution, "run_execution", _finished_execution)
    steer = "/task add a --json flag"
    assert cli_resume._cmd_resume((), "run-TASK11", force=False, steer=steer) == 0
    assert ipc_requests.drain_requests(session_dir) == [
        ipc_requests.OperatorRequest("task", "add a --json flag")
    ]
    assert not ipc_steer.steer_request_pending(session_dir)
    assert ipc_steer.queued_steers(session_dir) == ()


@pytest.mark.parametrize(
    ("mode", "fields"), [("ask", {}), ("run", {"parked": {"task": "t"}})], ids=["ask", "parked"]
)
def test_a_task_steer_on_resume_is_refused_where_no_task_graph_takes_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
    fields: dict[str, object],
) -> None:
    """An ask session or a parked run refuses `/task` on resume and queues nothing.

    No test drove the refusal: an accepted `/task` there would have passed.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    session_dir = _session_record(repo, "s-TASK22", mode, **fields)
    steer = "/task add a --json flag"
    assert cli_resume._cmd_resume((), "s-TASK22", force=False, steer=steer) == 2
    assert "/task is a composer command, not an instruction" in capsys.readouterr().err
    assert ipc_requests.drain_requests(session_dir) == []


def test_a_frontend_teardown_failure_still_clears_the_worker_pid_on_resume(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A front-end teardown failure still clears the worker pid on resume.

    An in-process front-end outlives the resume, so its pid must not stay the session's worker
    identity when closing its console view fails.
    """
    from unittest import mock

    from agent6.app import execution

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    _plan_session_dir(repo, "plan-TEARDOWN")
    _stub_load_effective(monkeypatch, _PLANNER_CONFIG, tmp_path)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "deny")
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "plan-TEARDOWN"

    def _execution(*_a: object, **_k: object) -> execution.ExecutionEnd:
        return execution.ExecutionEnd(rc=0)

    monkeypatch.setattr(session_runtime, "select_isolation", _unconfined)
    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)
    monkeypatch.setattr(execution, "run_execution", _execution)
    frontend = mock.MagicMock()
    frontend.close_console_view.side_effect = OSError("console teardown failed")

    with pytest.raises(OSError, match="console teardown failed"):
        resume_mod.resume_task(
            (), "plan-TEARDOWN", started_at=time.time(), frontend=frontend, force=False
        )

    assert not (session_dir / "worker.pid").exists()


def test_a_misspelled_away_mode_refuses_a_resume(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A misspelled away mode refuses a resume as it refuses a run.

    The typo refusal reads the raw launcher value; the valid-or-recorded away answer hides the typo.
    """
    from agent6.app import execution

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    _plan_session_dir(repo, "plan-TYPO")
    _stub_load_effective(monkeypatch, _PLANNER_CONFIG, tmp_path)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "denny")
    monkeypatch.setattr(session_runtime, "select_isolation", _unconfined)
    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)

    def _execution(*_a: object, **_k: object) -> execution.ExecutionEnd:
        raise AssertionError("the resume started")

    monkeypatch.setattr(execution, "run_execution", _execution)

    assert cli_resume._cmd_resume((), "plan-TYPO", force=False) == 2
    assert "'denny' is not an away-mode" in capsys.readouterr().err


def test_a_parked_resumes_detach_leaves_the_pid_with_the_spawned_child(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A parked resume's detach leaves the pid with the spawned child.

    A parked submission resumed by `agent6 resume` runs through run_task, whose teardown keeps
    worker.pid through a detach; a second clear in resume_task's teardown makes every listing read
    the live child as dead until its loop writes the pid again.
    """
    import subprocess
    from unittest import mock

    from agent6.app import execution

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.delenv("AGENT6_DETACHED_AWAY", raising=False)
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "parked-DETACH"
    _park_manifest(session_dir, preset="none", source="default")
    _stub_load_effective(monkeypatch, _PLANNER_AND_WORKER, tmp_path)
    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)  # no key in a unit test
    child = subprocess.Popen(["sleep", "60"])
    try:

        def _execution(
            *_a: object, events: event_log.EventSink, **_k: object
        ) -> execution.ExecutionEnd:
            events.emit(
                journal.SessionStart(
                    session_id="parked-DETACH",
                    mode="run",
                    user_task="t",
                    execution_id="execution",
                )
            )
            return execution.ExecutionEnd(
                0,
                detached=journal.SessionStop(
                    execution_id="execution", reason="detached", last_turn=1
                ),
            )

        monkeypatch.setattr(execution, "run_execution", _execution)
        monkeypatch.setattr(session_runtime, "select_isolation", _unconfined)
        frontend = mock.MagicMock()

        def _spawn(_cwd: pathlib.Path, _sid: str, _flags: object) -> str:
            # the child claimed the run
            process.write_worker_pid(session_dir, child.pid)
            return ""

        frontend.spawn_detached_resume.side_effect = _spawn
        assert (
            resume_mod.resume_task(
                (), "parked-DETACH", started_at=time.time(), frontend=frontend, force=False
            )
            == 0
        )
        assert process.read_worker_pid(session_dir) == child.pid
    finally:
        child.kill()
        child.wait()


def test_a_parked_resume_hands_run_task_the_explicit_leaves(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A parked resume hands run_task the explicit leaves.

    run_task's refusal ladder tells an explicit setting the host cannot honor (refuse) from an
    automatic one (degrade) by the explicit leaves.
    """
    from unittest import mock

    from agent6.config import layer
    from agent6.config import model as config_model

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "parked-LEAVES"
    _park_manifest(session_dir, preset="none", source="default")
    cfg_path = tmp_path / "cfg.toml"
    cfg_path.write_text(_PLANNER_AND_WORKER + "[harness]\nmax_turns = 7\n", encoding="utf-8")
    cfg = config_model.load_config(cfg_path)

    def _load(*_a: object, **_k: object) -> layer_data.EffectiveConfig:
        return layer_data.EffectiveConfig(
            config=cfg, sources={"harness.max_turns": "global"}, layers=()
        )

    monkeypatch.setattr(layer, "load_effective", _load)
    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)  # no key in a unit test
    seen: dict[str, object] = {}

    def _run_task(*_a: object, **kw: object) -> int:
        seen.update(kw)
        return 0

    monkeypatch.setattr(run, "run_task", _run_task)

    assert (
        resume_mod.resume_task(
            (), "parked-LEAVES", started_at=time.time(), frontend=mock.MagicMock(), force=False
        )
        == 0
    )
    assert seen["explicit_leaves"] == frozenset({"harness.max_turns"})


@pytest.mark.parametrize(
    ("changed", "shown"),
    [("seed.txt", "seed.txt"), ("x\n[agent6] forged.txt", '"x\\n[agent6] forged.txt"')],
)
def test_the_resume_note_leaves_the_untracked_at_start_files_out(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    changed: str,
    shown: str,
) -> None:
    """The resume note leaves out the files that were untracked when the run started.

    Every chain commit leaves them out, so "the tree holds changes no commit has; this execution's
    next commit takes them" must not name them. A name holding a newline printed raw there, a
    line of its own that reads as agent6's.
    """
    from unittest import mock

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    if changed != "seed.txt":
        (repo / changed).write_text("seed\n", encoding="utf-8")
        subprocess.run(["git", "add", "--", changed], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "named"], cwd=repo, check=True)
    monkeypatch.chdir(repo)
    monkeypatch.delenv("AGENT6_DETACHED_AWAY", raising=False)
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "note-UNTRACKED"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "note-UNTRACKED",
                "mode": "run",
                "user_task": "t",
                "base_sha": base,
                "base_branch": "main",
                "run_branch": "agent6/note-UNTRACKED",
            }
        ),
        encoding="utf-8",
    )
    (session_dir / "loop_state.json").write_text(
        json.dumps(
            {
                "version": loop_snapshot.SNAPSHOT_VERSION,
                "observed": None,
                "messages": [],
                "tool_calls": 0,
                "next_turn": 1,
                "root_task_id": None,
                "original_task": "t",
                "verify_command": [],
            }
        ),
        encoding="utf-8",
    )
    sessions_layout.write_untracked_at_start(session_dir, {"notes.md"})
    (repo / "notes.md").write_text("the operator's, since before the run\n", encoding="utf-8")
    (repo / changed).write_text("edited between executions\n", encoding="utf-8")
    # No end recorded a tree, so the tracked edit follows the policy: included, it is noted.
    _stub_load_effective(
        monkeypatch, _PLANNER_AND_WORKER + '[git]\ndirty_tree = "include"\n', tmp_path
    )
    monkeypatch.setattr(session_runtime, "select_isolation", _unconfined)
    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)
    monkeypatch.setattr(execution, "run_execution", _finished_execution)
    assert (
        resume_mod.resume_task(
            (), "note-UNTRACKED", started_at=time.time(), frontend=mock.MagicMock(), force=False
        )
        == 0
    )
    notes = [line for line in capsys.readouterr().err.splitlines() if "no commit has" in line]
    assert notes == [
        f"[agent6] the tree holds changes no commit has ({shown});"
        " this execution's next commit takes them"
    ]


def test_the_resume_note_names_the_files_it_hands_to_the_operator(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The resume note names the files it hands to the operator.

    A file that appeared between executions and no tool of the run wrote joins the operator's set
    and leaves every later commit of the run; an operator whose command-written file vanished from
    the run's commits needs the note to say what was reassigned.
    """
    from unittest import mock

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.delenv("AGENT6_DETACHED_AWAY", raising=False)
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "note-ARRIVED"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "note-ARRIVED",
                "mode": "run",
                "user_task": "t",
                "base_sha": base,
                "base_branch": "main",
                "run_branch": "agent6/note-ARRIVED",
            }
        ),
        encoding="utf-8",
    )
    (session_dir / "loop_state.json").write_text(
        json.dumps(
            {
                "version": loop_snapshot.SNAPSHOT_VERSION,
                "observed": None,
                "messages": [],
                "tool_calls": 0,
                "next_turn": 1,
                "root_task_id": None,
                "original_task": "t",
                "verify_command": [],
            }
        ),
        encoding="utf-8",
    )
    sessions_layout.write_untracked_at_start(session_dir, {"notes.md"})
    (repo / "notes.md").write_text("the operator's, since before the run\n", encoding="utf-8")
    (repo / "build.log").write_text("written by a command between executions\n", encoding="utf-8")
    _stub_load_effective(monkeypatch, _PLANNER_AND_WORKER, tmp_path)
    monkeypatch.setattr(session_runtime, "select_isolation", _unconfined)
    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)
    monkeypatch.setattr(execution, "run_execution", _finished_execution)
    assert (
        resume_mod.resume_task(
            (), "note-ARRIVED", started_at=time.time(), frontend=mock.MagicMock(), force=False
        )
        == 0
    )
    err = capsys.readouterr().err
    assert "[agent6] left out of this run's commits as yours: build.log" in err
    assert "no commit has" not in err  # build.log is not dirt the next commit takes


def test_plan_resume_builds_the_planner_provider(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The resumed execution's DRIVING provider is the planner route.

    With both roles configured, the old path silently switched a plan run to the worker model on its
    second execution (and stamped the transcript actor "worker").
    """
    import dataclasses

    from agent6.ui.cli import run

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    _plan_session_dir(repo, "plan-BBBB22")
    _stub_load_effective(monkeypatch, _PLANNER_AND_WORKER, tmp_path)
    # The default run_commands="ask" with no tty now REFUSES rather than
    # hanging; this test is about which provider drives the execution.
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "deny")

    def _yes(*_a: object) -> bool:
        return True

    real_frontend = run.session_frontend

    def _frontend(*_a: object) -> object:
        return dataclasses.replace(real_frontend(), confirm_unconfined_autorun=_yes)

    def _none(*_a: object, **_k: object) -> None:
        return None

    def _full(*_a: object, **_k: object) -> str:
        return "full"

    monkeypatch.setattr(cli_run, "session_frontend", _frontend)
    monkeypatch.setattr(detect, "probed_environment", object)
    monkeypatch.setattr(detect, "resolve_isolation", _full)
    monkeypatch.setattr(confine, "warn_sandbox_gaps", _none)
    monkeypatch.setattr(confine, "check_network_support", _none)
    monkeypatch.setattr(session_setup, "check_provider_keys", _none)
    monkeypatch.setattr(preflight, "budget_preflight", _none)
    monkeypatch.setattr(git_read, "verify_git_identity", _none)

    captured: list[str] = []

    def _capture_role(_cfg: object, role: str, **_k: object) -> object:
        captured.append(role)
        raise _Stop()

    monkeypatch.setattr(role_providers, "build_role_provider", _capture_role)
    with pytest.raises(_Stop):
        cli_resume._cmd_resume((), "plan-BBBB22", force=False)
    assert captured == ["planner"]


def _session_dir(state: pathlib.Path, bucket: str, sid: str, mode: str) -> pathlib.Path:
    d = state / "sessions" / bucket / sid
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(
        json.dumps({"version": 0, "session_id": sid, "mode": mode, "user_task": "t"}),
        encoding="utf-8",
    )
    return d


def test_an_id_matching_two_buckets_is_refused_by_name(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An id matching two buckets is refused by name.

    A fallback that re-resolves inside runs/ only silently resumes the run over the ask.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _session_dir(state, "runs", "quiet-fox-AAAAAA", "run")
    _session_dir(state, "asks", "quiet-fox-BBBBBB", "ask")

    rc = cli_resume._cmd_resume((), "quiet-fox-", force=False)

    assert rc == 2
    err = capsys.readouterr().err
    assert "ambiguous" in err
    assert "quiet-fox-AAAAAA" in err and "quiet-fox-BBBBBB" in err


def test_a_session_resume_cannot_continue_is_left_untouched(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session resume cannot continue is left untouched.

    Resume reaches every bucket; locking and clearing the target's state before discovering it
    cannot continue kills a live machine draft's worker.pid.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    draft = _session_dir(state, "machines", "brave-elk-CCCCCC", "machine")
    (draft / "worker.pid").write_text("4242\n", encoding="utf-8")
    (draft / "answer_1.json").write_text("{}", encoding="utf-8")

    rc = cli_resume._cmd_resume((), "brave-elk-CCCCCC", force=False)

    assert rc == 2
    assert (draft / "worker.pid").read_text(encoding="utf-8") == "4242\n"
    assert (draft / "answer_1.json").is_file()


def test_a_resumed_ask_needs_no_repo_and_answers_where_a_fresh_one_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A resumed ask needs no repo and answers where a fresh one does.

    A fresh ask is read-only and may run outside a git repo; a resume refusing with talk of
    branches, or an execution that ran but printed no answer and left transcript.md holding the
    first execution's, contradicts it.
    """
    from agent6.ui.cli import ask

    outside = tmp_path / "notarepo"
    outside.mkdir()
    monkeypatch.chdir(outside)
    state = paths.state_dir(outside)
    ask_dir = _session_dir(state, "asks", "quiet-fox-AAAAAA", "ask")

    # No snapshot: the refusal that follows proves the git preflight was skipped
    # (it ran BEFORE the snapshot check and would have refused first).
    rc = cli_resume._cmd_resume((), "quiet-fox-AAAAAA", force=False)
    assert rc == 2
    assert "no resume snapshot" in capsys.readouterr().err

    layout = sessions_layout.SessionLayout(
        state_dir=state, session_id="quiet-fox-AAAAAA", subdir="asks"
    )
    ask.save_ask_transcript(layout, question="q", answer="first")
    ask.save_ask_transcript(layout, question="q", answer="second")
    text = (ask_dir / "transcript.md").read_text(encoding="utf-8")
    assert "first" in text and "second" in text, "a later execution overwrote the answer"


def test_resuming_a_finished_run_without_a_steer_is_refused(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run the agent ENDED has nothing to continue.

    Resuming one spent a provider call, got prose with no tool use, recorded a
    `silent_finish`, and left a run that PASSED reading as failed for a tree
    nobody touched. Refused before anything is spent or cleared; new work is
    what `--steer` is for, and every other ending stays freely resumable.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "done-BBBB22"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        json.dumps({"version": 0, "session_id": "done-BBBB22", "mode": "run", "user_task": "t"}),
        encoding="utf-8",
    )
    (session_dir / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "task": "t"})
        + "\n"
        + json.dumps({"type": "session.stop", "reason": "finish_session", "verification": "passed"})
        + "\n",
        encoding="utf-8",
    )
    # A stale answer file proves the refusal lands before the stale-state
    # clear: a refused resume must not touch the run's shared state.
    approvals = session_dir / "approvals"
    approvals.mkdir()
    (approvals / "a1.answer").write_text("yes", encoding="utf-8")

    rc = cli_resume._cmd_resume((), "done-BBBB22", force=False)

    assert rc == 2
    err = capsys.readouterr().err
    assert "already finished" in err
    assert "--steer" in err
    assert (approvals / "a1.answer").exists()


def test_a_finished_run_still_resumes_with_a_steer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The refusal is narrow.

    `--steer` is new work, so it goes straight through, pinned by the run getting all the way to
    the snapshot check.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "done-CCCC33"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        json.dumps({"version": 0, "session_id": "done-CCCC33", "mode": "run", "user_task": "t"}),
        encoding="utf-8",
    )
    (session_dir / "logs.jsonl").write_text(
        json.dumps({"type": "session.stop", "reason": "finish_session", "verification": "passed"})
        + "\n",
        encoding="utf-8",
    )
    rc = cli_resume._cmd_resume((), "done-CCCC33", force=False, steer="do more")

    assert rc == 2  # this fixture has no snapshot; the point is WHICH refusal
    err = capsys.readouterr().err
    assert "already finished" not in err
    assert "no resume snapshot" in err


@pytest.mark.parametrize("ended", [True, False])
def test_a_steer_that_resumes_a_run_is_its_continuation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *, ended: bool
) -> None:
    """A steer that resumes a run is recorded as its continuation; the task stays as it began.

    The listing row, the squash message and the wire read the task and the latest steer as two
    facts, finished run or not; an unsteered resume clears the continuation. Stamped past every
    refusal: a resume with no snapshot records nothing.
    """
    from unittest import mock

    from agent6.sessions import manifest as sessions_manifest

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.delenv("AGENT6_DETACHED_AWAY", raising=False)
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    sid = "steer-STAMP01"
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / sid
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": sid,
                "mode": "run",
                "user_task": "t",
                "base_sha": base,
                "base_branch": "main",
                "run_branch": f"agent6/{sid}",
            }
        ),
        encoding="utf-8",
    )
    events: list[dict[str, object]] = [{"type": "session.start", "mode": "run", "user_task": "t"}]
    if ended:
        events.append(
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"}
        )
    (session_dir / "logs.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
    )
    _stub_load_effective(monkeypatch, _PLANNER_AND_WORKER, tmp_path)
    monkeypatch.setattr(session_runtime, "select_isolation", _unconfined)
    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)
    monkeypatch.setattr(execution, "run_execution", _finished_execution)

    # No snapshot: refused, and the task stays.
    rc = resume_mod.resume_task(
        (), sid, started_at=time.time(), frontend=mock.MagicMock(), force=False, steer="do more"
    )
    assert rc == 2
    refused = sessions_manifest.read_manifest(session_dir)
    assert (refused.user_task, refused.continued_task) == ("t", "")

    (session_dir / "loop_state.json").write_text(
        json.dumps(
            {
                "version": loop_snapshot.SNAPSHOT_VERSION,
                "observed": None,
                "messages": [],
                "tool_calls": 0,
                "next_turn": 1,
                "root_task_id": None,
                "original_task": "t",
                "verify_command": [],
            }
        ),
        encoding="utf-8",
    )
    rc = resume_mod.resume_task(
        (), sid, started_at=time.time(), frontend=mock.MagicMock(), force=False, steer="do more"
    )
    assert rc == 0
    resumed = sessions_manifest.read_manifest(session_dir)
    assert (resumed.user_task, resumed.continued_task) == ("t", "do more")
    if not ended:  # a finished run resumes only with new work
        rc = resume_mod.resume_task(
            (), sid, started_at=time.time(), frontend=mock.MagicMock(), force=False, steer=""
        )
        assert rc == 0
        assert sessions_manifest.read_manifest(session_dir).continued_task == ""
    # A steer whose front-end stored images enters the inbox with them.
    ref = test_operator_images.stored(session_dir)
    message = operator_input.OperatorInput(parts=("and match this", ref))
    ipc_steer.write_launch_input(session_dir, message, follow_up=True)
    rc = resume_mod.resume_task(
        (), sid, started_at=time.time(), frontend=mock.MagicMock(), force=False, steer=message.text
    )
    assert rc == 0
    assert ipc_steer.queued_steers(session_dir)[-1] == ipc_steer.QueuedSteer(
        text=message.text, images=(ref,)
    )


def test_a_declined_unconfined_confirm_is_the_operators_refusal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A declined unconfined-autorun confirm is the operator's refusal, exit 2.

    Exit 1 is the exit table's code for a broken run; every other declined startup confirm and
    refusal exits 2.
    """
    from agent6.app import reporter as app_reporter
    from agent6.config import model as config_model

    def _none(*_a: object, **_k: object) -> None:
        return None

    def _unconfined(*_a: object, **_k: object) -> str:
        return "none"

    monkeypatch.setattr(detect, "probed_environment", object)
    monkeypatch.setattr(detect, "resolve_isolation", _unconfined)
    monkeypatch.setattr(confine, "warn_sandbox_gaps", _none)
    err: list[str] = []
    with pytest.raises(preflight.SessionRefusedError) as refusal:
        session_runtime.select_isolation(
            config_model.Config.model_validate({"sandbox": {"isolation": "none"}}),
            cwd=tmp_path,
            confirm_unconfined=lambda _level, _cfg: False,
            reporter=app_reporter.Reporter(out=lambda _m: None, err=err.append),
        )
    assert refusal.value.rc == 2 and "[agent6] aborted." in err


def test_a_parked_resume_with_no_provider_key_refuses_and_stays_parked(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A parked resume with no provider key refuses and stays parked.

    run_task owns the key preflight for every run it starts: the one check refuses, names `agent6
    connect`, and the run stays parked.
    """
    from unittest import mock

    from agent6.sessions import manifest as sessions_manifest

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.delenv("AGENT6_DETACHED_AWAY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "parked-NOKEY"
    _park_manifest(session_dir, preset="none", source="default")
    _stub_load_effective(monkeypatch, _PLANNER_AND_WORKER, tmp_path)
    monkeypatch.setattr(session_runtime, "select_isolation", _unconfined)

    rc = resume_mod.resume_task(
        (), "parked-NOKEY", frontend=mock.MagicMock(), force=False, started_at=time.time()
    )

    assert rc == 2
    err = capsys.readouterr().err
    assert "agent6 connect" in err
    assert "starting it now" not in err  # it did not
    parked = sessions_manifest.read_manifest(session_dir).parked
    assert parked is not None and parked.task == "queued work"


def test_a_parked_resume_says_it_is_starting_once_it_starts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A parked resume says it is starting once it starts.

    "starting it now" announced before the hand-over reads a refused start (no key) as started; the
    lifecycle that starts the execution says so, after its refusals.
    """
    from unittest import mock

    from agent6.app import execution

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.delenv("AGENT6_DETACHED_AWAY", raising=False)
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "parked-STARTS"
    _park_manifest(session_dir, preset="none", source="default")
    _stub_load_effective(monkeypatch, _PLANNER_AND_WORKER, tmp_path)
    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)
    monkeypatch.setattr(session_runtime, "select_isolation", _unconfined)

    def _execution(*_a: object, **_k: object) -> execution.ExecutionEnd:
        return execution.ExecutionEnd(0)

    monkeypatch.setattr(execution, "run_execution", _execution)
    rc = resume_mod.resume_task(
        (), "parked-STARTS", started_at=time.time(), frontend=mock.MagicMock(), force=False
    )

    assert rc == 0
    err = capsys.readouterr().err
    assert err.count("was parked at submission; starting it now.") == 1


def test_resume_model_flag_is_recorded_and_replayed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`resume --model X` runs the execution on X and stamps it for later resumes.

    A later plain resume routes to X again; a refused route stamps nothing.
    """
    from agent6.config import model as config_model
    from agent6.sessions import manifest as sessions_manifest

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "deny")
    _plan_session_dir(repo, "plan-MODEL1")
    _stub_load_effective(monkeypatch, _PLANNER_CONFIG, tmp_path)
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "plan-MODEL1"
    routes: list[tuple[str, str]] = []

    def _route(
        cfg: config_model.Config, role: kinds.BuiltinRole, *, reporter: object, model_flag: str = ""
    ) -> bool:
        planner = cfg.models.resolve(role)
        assert planner is not None
        routes.append((model_flag, planner.model))
        return model_flag != "anthropic/claude-refused"

    monkeypatch.setattr(preflight, "route_preflight", _route)
    monkeypatch.setattr(session_runtime, "select_isolation", _unconfined)
    monkeypatch.setattr(git_read, "verify_git_identity", _nothing)
    monkeypatch.setattr(execution, "run_execution", _finished_execution)
    assert (
        cli_resume._cmd_resume((), "plan-MODEL1", force=False, model="anthropic/claude-refused")
        == 2
    )
    assert sessions_manifest.read_manifest(session_dir).models.driver is None
    assert cli_resume._cmd_resume((), "plan-MODEL1", force=False, model="anthropic/claude-y") == 0
    stamped = sessions_manifest.read_manifest(session_dir).models
    assert stamped.driver is not None
    assert (stamped.driver.provider, stamped.driver.model) == ("anthropic", "claude-y")
    assert cli_resume._cmd_resume((), "plan-MODEL1", force=False) == 0
    # The replayed execution carries the recorded pair, spelled provider/model.
    assert routes == [
        ("anthropic/claude-refused", "claude-refused"),
        ("anthropic/claude-y", "claude-y"),
        ("anthropic/claude-y", "claude-y"),
    ]


@pytest.mark.parametrize("parked", [False, True])
@pytest.mark.parametrize("model", ["", "anthropic/claude-y"])
def test_resume_keeps_the_recorded_route_or_reports_its_replacement(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    parked: bool,
    model: str,
) -> None:
    """A config-selected model survives resume unless the operator picks another model."""
    from agent6.app import stamps
    from agent6.config import model as config_model

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "deny")
    session_id = "plan-ROUTE1"
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / session_id
    if parked:
        _park_manifest(session_dir, preset="none", source="default")
    else:
        _plan_session_dir(repo, session_id)
    _stub_load_effective(monkeypatch, _PLANNER_AND_WORKER, tmp_path)
    cfg = config_model.load_config(tmp_path / "cfg.toml")
    mode = "run" if parked else "plan"
    role = "worker" if parked else "planner"
    recorded = cfg.with_model_route(role, cfg.model_route("anthropic/claude-recorded"))
    stamps.stamp_execution(session_dir, recorded, mode, "none")
    seen: list[str] = []

    def capture(cfg: config_model.Config, *_args: object, **_kwargs: object) -> int:
        driver = cfg.models.resolve(role)
        assert driver is not None
        seen.append(driver.model)
        return 0

    monkeypatch.setattr(run, "run_task", capture)

    def ready(*_args: object, **_kwargs: object) -> bool:
        return True

    monkeypatch.setattr(preflight, "route_preflight", ready)
    monkeypatch.setattr(session_runtime, "select_isolation", _unconfined)
    monkeypatch.setattr(git_read, "verify_git_identity", _nothing)

    def execute(
        cfg: config_model.Config, *args: object, **kwargs: object
    ) -> execution.ExecutionEnd:
        capture(cfg)
        return execution.ExecutionEnd(0)

    monkeypatch.setattr(execution, "run_execution", execute)
    assert cli_resume._cmd_resume((), session_id, force=False, model=model) == 0
    assert seen == ["claude-y" if model else "claude-recorded"]
    output = capsys.readouterr()
    note = "resuming with anthropic/claude-y; recorded: anthropic/claude-recorded"
    assert (note in output.out + output.err) == bool(model)


def test_a_parked_resume_hands_run_task_the_config_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The parked branch starts the run under the surface's `--config`, as an /undo fork needs."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    _park_manifest(
        paths.state_dir(repo) / "sessions" / "runs" / "parked-AAAA11",
        preset="none",
        source="default",
    )
    seen: list[object] = []

    def _capture_run_task(*_a: object, **kw: object) -> int:
        seen.append(kw.get("config_paths"))
        return 0

    monkeypatch.setattr(run, "run_task", _capture_run_task)
    config_path = tmp_path / "custom.toml"
    config_path.write_text(
        '[providers.local]\nbackend = "openai"\nbase_url = "https://example.test/v1"\n'
        '[models.default]\nmodel = "local/m"\n',
        encoding="utf-8",
    )

    assert cli_resume._cmd_resume((config_path,), "parked-AAAA11", force=False) == 0

    assert seen == [(config_path,)]


def test_a_snapshot_written_before_the_turn_rename_refuses_by_version(
    tmp_path: pathlib.Path,
) -> None:
    """A version-4 snapshot (`next_iteration`) refuses with the version message, not a traceback.

    The turn rename changed the persisted shape under the same version, so an older in-flight
    run failed validation instead of being told to start a new run.
    """
    snap = tmp_path / "loop_state.json"
    snap.write_text(
        json.dumps(
            {
                "version": 4,
                "system": "s",
                "messages": [],
                "tool_calls": 0,
                "next_iteration": 1,
                "root_task_id": None,
                "original_task": "t",
                "verify_command": [],
            }
        ),
        encoding="utf-8",
    )
    assert loop_snapshot.SNAPSHOT_VERSION != 4
    with pytest.raises(ValueError, match="version 4, not"):
        loop_snapshot.load_session_snapshot(snap)


def test_the_resume_reads_the_journals_questions(tmp_path: pathlib.Path) -> None:
    """The questions a resume carries: the open ones, the late answers, the next id number."""
    import json

    from agent6.app import resume_questions

    rows = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {
            "type": "question.prompt",
            "id": "question-1",
            "questions": [{"question": "a?"}],
            "wait": False,
        },
        {
            "type": "question.prompt",
            "id": "question-2",
            "questions": [{"question": "b?", "options": ["x", "y"]}],
            "wait": False,
        },
        {"type": "question.prompt", "id": "question-3", "questions": [{"question": "c?"}]},
        {"type": "question.answer", "id": "question-3", "answers": ["now"], "source": "frontend"},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        {"type": "question.answer", "id": "question-1", "answers": ["late one"], "source": "late"},
    ]
    log = tmp_path / "logs.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    carried = resume_questions.carried_questions(log)
    assert carried.next_number == 4
    assert [(q.id, q.wait) for q in carried.pending] == [("question-2", False)]
    assert carried.pending[0].questions[0].options == ("x", "y")
    assert [(a.id, a.answers) for a in carried.late_answers] == [("question-1", ("late one",))]


def _old_session(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    sid: str,
    writer: str,
    **snapshot: object,
) -> pathlib.Path:
    """Write a session that an agent6 version left, enter its repository, return its folder."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.delenv("AGENT6_DETACHED_AWAY", raising=False)
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / sid
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": sid,
                "mode": "run",
                "user_task": "t",
                "base_sha": base,
                "base_branch": "main",
                "run_branch": f"agent6/{sid}",
                **({"agent6_version": writer} if writer else {}),
            }
        ),
        encoding="utf-8",
    )
    (session_dir / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )
    (session_dir / "loop_state.json").write_text(
        json.dumps(
            {
                "version": loop_snapshot.SNAPSHOT_VERSION,
                "observed": None,
                "messages": [],
                "tool_calls": 0,
                "next_turn": 1,
                "root_task_id": None,
                "original_task": "t",
                "verify_command": [],
                **snapshot,
            }
        ),
        encoding="utf-8",
    )
    return session_dir


@pytest.mark.parametrize("writer", ["", __version__, "0.0.46"])
def test_an_unreadable_dispatch_record_refuses_the_resume_before_a_model_call(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    writer: str,
) -> None:
    """An unreadable dispatch record refuses the resume before a model call.

    Recovery noted the record and went on; the next turn boundary raised on the same record
    after one paid call. A record of another shape names the agent6 that wrote it, unless that is
    this one: the file is damaged then.
    """
    from unittest import mock

    from agent6.sessions import child_dispatch

    sid = "old-RECORD1"
    session_dir = _old_session(tmp_path, monkeypatch, sid, writer)
    base = str(json.loads((session_dir / "manifest.json").read_text())["base_sha"])
    record = child_dispatch.record_path(session_dir, f"{sid}-p1")
    record.parent.mkdir()
    # One failing field: pydantic orders several by its own version.
    stale = {"identity": f"{sid}-p1", "source": "model", "owner": "x1", "turn": 1, "base": base}
    record.write_text(
        json.dumps({"version": 1, **stale, "children": [], "join_policy": "merge"}),
        encoding="utf-8",
    )
    _stub_load_effective(monkeypatch, _PLANNER_AND_WORKER, tmp_path)
    monkeypatch.setattr(session_runtime, "select_isolation", _unconfined)
    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)
    ran = mock.MagicMock(side_effect=_finished_execution)
    monkeypatch.setattr(execution, "run_execution", ran)

    rc = resume_mod.resume_task(
        (), sid, started_at=time.time(), frontend=mock.MagicMock(), force=False, steer="more"
    )

    assert rc == 1
    err = capsys.readouterr().err
    if writer == "0.0.46":
        assert err.strip() == (
            f"ERROR: {sid} cannot be resumed: its dispatch record was written by agent6 0.0.46"
            " in a shape this agent6 does not read (join_policy). Start a new run."
        )
    else:
        assert f"{sid} cannot be resumed: a dispatch record is unreadable. Start a new run." in err
        assert str(record) in err
    ran.assert_not_called()


@pytest.mark.parametrize("writer", ["0.0.42", __version__, ""])
def test_a_snapshot_of_another_agent6_refuses_the_resume_with_its_version(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    writer: str,
) -> None:
    """Sessions of 0.0.42 keep two fields that are gone, and the refusal named no version."""
    from unittest import mock

    sid = "old-SNAPSH1"
    gone = {"memory_flip_nudged": False, "memory_written": 1}
    session_dir = _old_session(tmp_path, monkeypatch, sid, writer, **gone)
    _stub_load_effective(monkeypatch, _PLANNER_AND_WORKER, tmp_path)
    ran = mock.MagicMock(side_effect=_finished_execution)
    monkeypatch.setattr(execution, "run_execution", ran)

    rc = resume_mod.resume_task(
        (), sid, started_at=time.time(), frontend=mock.MagicMock(), force=False, steer="more"
    )

    assert rc == 1
    err = capsys.readouterr().err
    if writer == "0.0.42":
        assert err == (
            f"ERROR: {sid} cannot be resumed: its run-state snapshot was written by agent6 0.0.42"
            " in a shape this agent6 does not read (memory_flip_nudged, memory_written)."
            " Start a new run.\n"
        )
    else:
        snapshot = session_dir / "loop_state.json"
        assert err.startswith(f"ERROR: malformed run-state snapshot at {snapshot}: ")
        assert "memory_flip_nudged: " in err and "memory_written: " in err
    ran.assert_not_called()


@pytest.mark.parametrize(
    ("dot_git", "said"),
    [
        ("", "REFUSING: cannot resume wt-GONE11: worktree "),
        ("gitdir: /nowhere\n", "REFUSING: cannot resume wt-GONE11: its manifest names a worktree"),
    ],
    ids=("gone", "no-git-dir"),
)
def test_a_resume_whose_worktree_cannot_serve_prints_a_refusal(
    tmp_path: pathlib.Path, dot_git: str, said: str
) -> None:
    """A resume refused for its worktree printed `ERROR:`; undo's twin refusals are refusals."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    worktree = tmp_path / "wt"
    if dot_git:
        worktree.mkdir()
        (worktree / ".git").write_text(dot_git, encoding="utf-8")
    layout = sessions_layout.SessionLayout(state_dir=tmp_path / "state", session_id="wt-GONE11")
    layout.ensure()
    layout.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "wt-GONE11",
                "mode": "run",
                "user_task": "t",
                "worktree": str(worktree),
            }
        ),
        encoding="utf-8",
    )
    lines: list[str] = []
    out = app_reporter.Reporter(out=lines.append, err=lines.append)

    with pytest.raises(preflight.SessionRefusedError):
        resume_record.require_worktree(
            repo, "wt-GONE11", sessions_manifest.read_manifest(layout.session_dir), reporter=out
        )

    assert lines[-1].startswith(said), lines
