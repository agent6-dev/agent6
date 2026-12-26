# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""An ask is a session like any other: findable, resumable, still an ask."""

from __future__ import annotations

import json
import pathlib

import pytest

from agent6 import paths
from agent6.config import model as config_model
from agent6.harness import loop_snapshot, operator_bridge
from agent6.providers import openai
from agent6.sessions import ipc_steer, layout, manifest
from tests import launch_env
from tests.unit import test_harness


def _session(state: pathlib.Path, bucket: str, sid: str, mode: str) -> pathlib.Path:
    d = state / "sessions" / bucket / sid
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(
        json.dumps({"version": 0, "mode": mode, "session_id": sid}), encoding="utf-8"
    )
    return d


def test_an_ask_id_resolves_to_its_own_bucket(tmp_path: pathlib.Path) -> None:
    """Resume looked only under runs/, so an ask could not be continued at all."""
    _session(tmp_path, "asks", "quiet-fox-AAAAAA", "ask")
    _session(tmp_path, "runs", "brave-elk-BBBBBB", "run")
    ask = layout.session_layout(tmp_path, "quiet-fox-AAAAAA")
    run = layout.session_layout(tmp_path, "brave-elk-BBBBBB")
    assert ask is not None and ask.subdir == "asks"
    assert run is not None and run.subdir == "runs"
    assert ask.session_dir.is_dir()


def test_a_unique_prefix_resolves_across_buckets(tmp_path: pathlib.Path) -> None:
    _session(tmp_path, "asks", "quiet-fox-AAAAAA", "ask")
    found = layout.session_layout(tmp_path, "quiet-fox")
    assert found is not None and found.session_id == "quiet-fox-AAAAAA"


def test_an_ambiguous_prefix_resolves_to_nothing_rather_than_guessing(
    tmp_path: pathlib.Path,
) -> None:
    _session(tmp_path, "asks", "quiet-fox-AAAAAA", "ask")
    _session(tmp_path, "runs", "quiet-fox-BBBBBB", "run")
    assert layout.session_layout(tmp_path, "quiet-fox") is None


def test_an_unknown_id_resolves_to_nothing(tmp_path: pathlib.Path) -> None:
    assert layout.session_layout(tmp_path, "nope") is None
    assert layout.session_layout(tmp_path, "") is None


def test_ask_is_a_mode_resume_and_fork_may_act_on(tmp_path: pathlib.Path) -> None:
    """The ask mode passes the privilege gate as less privileged than plan.

    Resume and fork act on it.
    """
    d = _session(tmp_path, "asks", "quiet-fox-AAAAAA", "ask")
    assert manifest.read_manifest(d).session_mode() == "ask"


def test_an_unknown_mode_is_still_refused(tmp_path: pathlib.Path) -> None:
    """A damaged manifest must not fall open to the privileged write mode."""
    d = _session(tmp_path, "asks", "odd-AAAAAA", "wat")
    with pytest.raises(manifest.ManifestError, match="unknown session mode"):
        manifest.read_manifest(d).session_mode()


def test_resumed_ask_sends_the_answer_before_the_follow_up(tmp_path: pathlib.Path) -> None:
    """A direct answer bypassed the post-turn snapshot."""
    directory = _session(tmp_path, "asks", "quiet-fox-AAAAAA", "ask")
    snapshot = directory / "snapshot.json"
    with launch_env.scripted_provider(("Forty-two.", "42")) as (url, calls):
        provider = openai.OpenAIProvider(api_key="", model="m", base_url=url)
        worker = test_harness._wf(
            tmp_path, mode="ask", provider=provider, resume_state_path=snapshot
        )
        assert worker.run("Six times seven?").reason == "answered"
        resumed = test_harness._wf(
            tmp_path, mode="ask", provider=provider, resume_state_path=snapshot
        )
        assert ipc_steer.submit_steer(directory, "Use digits.")
        resumed.bridge = operator_bridge.OperatorBridge(
            steer_requested=lambda: ipc_steer.steer_request_pending(directory),
            steer_clear=lambda: ipc_steer.clear_steer_request(directory),
            steer_prompt=lambda: ipc_steer.take_steer_answer(directory),
        )
        assert resumed.resume(steer="Use digits.").reason == "answered"
    messages = [
        m
        for m in calls[1]["messages"]
        if m["role"] != "system" and '<harness topic="budget">' not in str(m)
    ]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"], messages
    assert "Six times seven?" in str(messages[0])
    assert "Forty-two." in str(messages[1]) and "Use digits." in str(messages[2])
    checkpoints = directory / "checkpoints"
    assert "Forty-two." not in str(
        loop_snapshot.load_session_snapshot(checkpoints / "0001.json").messages
    )
    assert "Forty-two." in str(
        loop_snapshot.load_session_snapshot(checkpoints / "0002.json").messages
    )
    assert json.loads(snapshot.read_text())["next_turn"] == 3


def test_a_resumed_ask_is_still_clamped() -> None:
    """A resumed ask is still clamped: the clamp lives with the mode, not one lifecycle.

    Under `off` no level holds the workspace read-only, so the clamp applies on every host.
    """
    from agent6.app.session import setup as session_setup

    cfg = config_model.Config.model_validate(
        {"sandbox": {"run_commands": "allow", "protect_workspace": "off"}}
    )
    assert session_setup.session_config(cfg, "ask").sandbox.run_commands == "ask"
    assert session_setup.session_config(cfg, "run").sandbox.run_commands == "allow"


def test_a_run_can_be_seeded_from_an_ask(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run can be seeded from an ask; the ask is untouched, since seeding starts a new session."""
    import json

    from agent6.config import model as config_model
    from agent6.ui.cli import run as cli_run

    monkeypatch.chdir(tmp_path)
    ask = paths.state_dir(tmp_path) / "sessions" / "asks" / "quiet-fox-AAAAAA"
    ask.mkdir(parents=True)
    (ask / "manifest.json").write_text(
        json.dumps({"version": 0, "mode": "ask", "user_task": "how do I convert h264"}),
        encoding="utf-8",
    )
    (ask / "logs.jsonl").write_text(
        json.dumps({"type": "session.stop", "reason": "answered", "last_turn": 1}) + "\n",
        encoding="utf-8",
    )
    composed = cli_run._compose_task(
        "do it", config_model.Config(), skills=(), seed_from="quiet-fox-AAAAAA"
    )
    assert composed.source_session_id == "quiet-fox-AAAAAA"
    assert "how do I convert h264" in composed.text  # the ask's context came across
    assert composed.text.endswith("do it")  # the operator's new task is what it ends on
    assert (ask / "manifest.json").exists()  # the source is untouched


def test_seeding_from_an_unknown_session_fails_loudly(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent6 import errors
    from agent6.config import model as config_model
    from agent6.ui.cli import run as cli_run

    monkeypatch.chdir(tmp_path)
    with pytest.raises(errors.OperatorError, match="could not seed"):
        cli_run._compose_task("do it", config_model.Config(), skills=(), seed_from="nope")
