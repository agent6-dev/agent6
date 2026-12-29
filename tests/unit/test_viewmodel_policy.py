# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""One fold supplies the run's policy facts to every surface."""

from __future__ import annotations

import json
import os
import pathlib
import sys

import pytest

from agent6 import evidence, kinds
from agent6.app import execution_harness, stamps
from agent6.config import model as config_model
from agent6.sessions import ipc_approvals, manifest, process
from agent6.tools import target_policy
from agent6.viewmodel import policy
from agent6.viewmodel.session import log as session_log
from tests import launch_env


def _manifest(session_dir: pathlib.Path, **over: object) -> None:
    data: dict[str, object] = {
        "version": 0,
        "mode": "run",
        "session_id": "r",
        "models": {"driver": {"provider": "anthropic", "model": "claude-x"}},
        "policy": {"run_commands": "ask", "isolation": "full", "network": "session"},
        "harness": {"gate": {"command": ["uv", "run", "pytest"], "source": "configured"}},
    }
    data.update(over)
    (session_dir / "manifest.json").write_text(json.dumps(data), encoding="utf-8")


def test_the_line_carries_what_an_operator_needs(tmp_path: pathlib.Path) -> None:
    """Model, sandbox, command setting and the gate, without an interrupt or a config read."""
    _manifest(tmp_path)
    line = policy.session_policy(tmp_path).line()
    assert line == (
        "claude-x · isolation full · network session · run_commands ask"
        " · gate uv run pytest (configured)"
    )


def test_the_gate_says_whose_it_is(tmp_path: pathlib.Path) -> None:
    """An inferred gate came from a file the model can edit; a configured one did not.

    A surface that hides the difference hides the only thing that makes "passed" mean something.
    """
    _manifest(tmp_path, harness={"gate": {"command": ["make", "test"], "source": "inferred"}})
    assert policy.session_policy(tmp_path).gate() == "gate make test (inferred)"


def test_a_gateless_run_says_so(tmp_path: pathlib.Path) -> None:
    _manifest(tmp_path, harness={"gate": {}})
    assert policy.session_policy(tmp_path).gate() == "no verify gate"


def test_a_run_whose_gate_is_not_resolved_yet_claims_none(tmp_path: pathlib.Path) -> None:
    """A run parked before its execution may still infer a gate; "no verify gate" is a claim."""
    _manifest(tmp_path, harness={"gate": {"availability": "pending"}})
    assert policy.session_policy(tmp_path).gate() == "verify gate not settled yet"


def test_a_withheld_gate_is_named_not_denied(tmp_path: pathlib.Path) -> None:
    """A run that may not run commands still has a gate.

    "no verify gate" is what a repository with none gets; a withheld one names its command.
    """
    _manifest(
        tmp_path,
        harness={
            "gate": {
                "command": ["python3", "-m", "pytest", "-q"],
                "source": "configured",
                "availability": "withheld",
            }
        },
    )
    assert policy.session_policy(tmp_path).gate() == "gate withheld: python3 -m pytest -q"


def test_an_unreadable_dir_reports_nothing_rather_than_guessing(tmp_path: pathlib.Path) -> None:
    assert policy.session_policy(tmp_path).line() == ""


def test_an_asks_line_names_no_gate(tmp_path: pathlib.Path) -> None:
    """An ask's policy line carries no gate; a configured gate still rides its manifest."""
    _manifest(tmp_path, mode="ask")
    assert (
        policy.session_policy(tmp_path).line()
        == "claude-x · isolation full · network session · run_commands ask"
    )


def test_a_configured_word_is_not_a_network(tmp_path: pathlib.Path) -> None:
    """A manifest an older agent6 wrote holds `auto`; the header names no network it would guess."""
    _manifest(tmp_path, policy={"run_commands": "ask", "isolation": "full", "network": "auto"})
    assert policy.session_policy(tmp_path).short() == "isolation full · run_commands ask"
    _manifest(tmp_path, policy={"run_commands": "ask", "isolation": "full"})
    assert policy.session_policy(tmp_path).short() == "isolation full · run_commands ask"


@pytest.mark.parametrize(
    ("launched", "answer", "away", "holds"),
    [
        ("ask", "", "", "ask"),
        ("ask", "session", "", "allow (this session)"),
        ("ask", "session-deny", "", "deny (this session)"),
        ("ask", "", "deny", "deny (this session)"),
        ("ask", "", "wait", "ask"),
        ("allow", "session-deny", "", "allow"),  # an answer moves `ask` alone
        ("deny", "session", "", "deny"),
    ],
)
def test_the_border_names_the_commands_mode_that_holds_now(
    tmp_path: pathlib.Path, launched: str, answer: str, away: str, holds: str
) -> None:
    """It named the mode of the launch after an answer for the session had replaced it."""
    _manifest(tmp_path, policy={"run_commands": launched, "isolation": "full", "network": "host"})
    scope = ipc_approvals.COMMAND_SCOPE
    ipc_approvals.record_answer(tmp_path, answer, scope, ipc_approvals.SCOPE_ANSWERS)
    if away:
        ipc_approvals.set_away_mode(tmp_path, away)
    assert policy.border_line(tmp_path) == f"isolation full · network host · run_commands {holds}"


def test_an_unreadable_dirs_border_names_no_policy(tmp_path: pathlib.Path) -> None:
    assert policy.border_line(tmp_path) == ""


def test_a_childs_border_follows_the_answers_its_live_run_holds(tmp_path: pathlib.Path) -> None:
    """A child's answer for the session is recorded in its run's dir while the run runs.

    A child resumed on its own holds its own answers.
    """
    runs = tmp_path / "sessions" / "runs"
    parent, child = runs / "atlas", runs / "atlas-p1-l1"
    parent.mkdir(parents=True)
    child.mkdir()
    process.write_worker_pid(parent, os.getpid())
    launch_env.dispatched(child, parent=parent.name, parent_answers=False)
    launched = manifest.PolicyStamp(run_commands="ask", isolation="full", network="session")
    saved = manifest.read_manifest(child).model_copy(update={"policy": launched})
    stamps.write_manifest(child / manifest.MANIFEST_NAME, saved)
    ipc_approvals.set_session_allow(parent, ipc_approvals.COMMAND_SCOPE)
    settings = "isolation full · network session · run_commands"
    assert policy.border_line(child) == f"{settings} allow (this session)"
    process.clear_worker_pid(parent)
    assert policy.border_line(child) == f"{settings} ask"


def _target_event(
    target_id: str,
    execution_id: str,
    home: str = "/home/op",
    *,
    transport: str = "local",
    controls: tuple[kinds.EffectiveControl, ...] = (),
) -> dict[str, object]:
    stamp = evidence.ExecutionTargetEvidence(
        target_id=target_id,
        execution_id=execution_id,
        target=kinds.ExecutionTargetStamp(
            transport=transport,
            host_root=pathlib.Path("/work"),
            command_root=pathlib.Path("/work"),
            user="1000",
            home=home,
            environment=kinds.ExecutionEnvironmentPolicy(inherit=False, variable_names=()),
            controls=controls,
        ),
    )
    return {
        "type": "execution.target",
        "ts": 1.0,
        **evidence.TARGET.dump_python(stamp, mode="json"),
    }


def _journal(session_dir: pathlib.Path, *rows: dict[str, object]) -> None:
    with (session_dir / "logs.jsonl").open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _controls(level: str) -> tuple[kinds.EffectiveControl, ...]:
    cfg = config_model.Config.model_validate({"sandbox": {"isolation": level}})
    if level == "container":
        return target_policy.container_controls(cfg)
    levels: dict[str, kinds.IsolationLevel] = {"full": "full", "partial": "partial", "none": "none"}
    return target_policy.effective_controls(cfg, levels[level])


@pytest.mark.parametrize("level", ["full", "partial", "none", "container"])
@pytest.mark.parametrize(("host", "viewer"), [("darwin", "linux"), ("linux", "darwin")])
def test_the_header_holds_three_sandbox_facts_and_no_detail_of_the_target(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, level: str, host: str, viewer: str
) -> None:
    """The line under a task held the target's id, roots, user, HOME, launcher and controls.

    The facts it keeps come from the recorded controls and lease, not from the viewer's host.
    """
    monkeypatch.setattr(sys, "platform", host)
    transport = "container" if level == "container" else "local"
    _manifest(tmp_path, policy={"run_commands": "allow", "isolation": level})
    start: dict[str, object] = {"type": "session.start", "execution_id": "e1"}
    lease: dict[str, object] = {
        "type": "environment.acquired",
        "execution_id": "e1",
        "lifecycle_ref": "k",
        "role": "owner",
        "reason": "started by this run; owned",
        "started": True,
        "start_s": 42.4,
    }
    target = _target_event("t1", "e1", transport=transport, controls=_controls(level))
    _journal(tmp_path, *([lease] if level == "container" else []), target, start)
    facts: list[str] = []
    if host == "darwin" and level in ("none", "container"):
        facts.append("agent6's own git runs on the macOS host, outside any jail.")
    if level != "full":
        facts.append(evidence.GIT_WRITABLE)
    if level == "container":
        facts.append("Container: owner (started by this run; owned); started by this run in 42s")

    monkeypatch.setattr(sys, "platform", viewer)
    lines: list[str] = []
    execution_harness.start_header(
        start, session_dir=tmp_path, settings=(), mode="run", log=lines.append
    )
    gate = "gate uv run pytest (configured)"
    assert lines == [" · ".join((*facts, gate))]
    assert policy.session_policy(tmp_path).line() == " · ".join(
        ("claude-x", f"isolation {level}", "run_commands allow", *facts, gate)
    )


def test_the_sandbox_facts_come_from_the_journal_tail_not_a_replay(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The current target is read backward from the tail; a replay of the journal costs seconds."""
    _manifest(tmp_path)
    filler: dict[str, object] = {"type": "model.text_delta", "ts": 1.0, "text": "x" * 64}
    _journal(tmp_path, *([filler] * 2000))
    target = _target_event("t1", "e1", controls=_controls("partial"))
    _journal(tmp_path, target, {"type": "session.start", "execution_id": "e1"})

    def no_replay(logs: pathlib.Path) -> session_log.LogScan:
        raise AssertionError("the policy line replayed the whole journal")

    monkeypatch.setattr(session_log, "scan_session_log", no_replay)
    assert policy.session_policy(tmp_path).sandbox_facts == (evidence.GIT_WRITABLE,)
    _journal(tmp_path, {"type": "session.stop", "execution_id": "e1", "reason": "finished"})
    assert policy.session_policy(tmp_path).sandbox_facts == (evidence.GIT_WRITABLE,)
    _journal(tmp_path, {"type": "session.resume", "execution_id": "e2"})
    assert policy.session_policy(tmp_path).sandbox_facts == ()


@pytest.mark.parametrize("damage", ["conflicting", "unbound", "malformed"])
def test_the_tail_read_agrees_with_the_full_fold(tmp_path: pathlib.Path, damage: str) -> None:
    """A damaged later record of the same target clears its facts in both readers."""
    _manifest(tmp_path)
    controls = _controls("partial")
    good = _target_event("t1", "e1", controls=controls)
    _journal(tmp_path, good, {"type": "session.start", "execution_id": "e1"})
    assert policy.session_policy(tmp_path).sandbox_facts == (evidence.GIT_WRITABLE,)
    home = "/elsewhere" if damage == "conflicting" else "/home/op"
    later = _target_event("t1", "e1", home=home, controls=controls)
    if damage == "unbound":
        later.pop("execution_id")
    if damage == "malformed":
        later["target"] = None
    _journal(tmp_path, later)
    logs = tmp_path / "logs.jsonl"
    assert session_log.current_target(logs) is None
    assert session_log.scan_session_log(logs).current_target is None
    assert policy.session_policy(tmp_path).sandbox_facts == ()
