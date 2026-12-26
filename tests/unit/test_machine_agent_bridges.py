# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The machine `agent` state's interactivity bridges.

The instance holds standing answers and front-end claims. Individual replies stay in the state.
"""

from __future__ import annotations

import os
import pathlib
import threading
import time
import types

import pytest

from agent6.app import role_providers
from agent6.app.machine import agent
from agent6.harness import loop
from agent6.machine import contracts
from agent6.sessions import event_log, ipc_approvals, ipc_questions, ipc_steer, process
from agent6.tools import dispatch, schema
from agent6.viewmodel.session import state as session_state


def _dirs(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, event_log.EventSink]:
    instance = tmp_path / "inst"
    state = instance / "states" / "0000-review"
    state.mkdir(parents=True)
    return instance, state, event_log.EventSink(state / "logs.jsonl")


def _allow(state: pathlib.Path) -> None:
    """Allow the approval the state's journal holds open, as a front-end does."""
    prompt = session_state.open_approval(state)
    assert prompt is not None
    ipc_approvals.write_answer(state, prompt.id, "yes")


@pytest.mark.parametrize(
    ("reply", "policy"), [("session", "allow"), ("session-deny", "deny"), ("yes", "ask")]
)
def test_only_standing_answers_follow_the_scope_to_the_next_state(
    tmp_path: pathlib.Path, reply: str, policy: str
) -> None:
    """A state records a session choice on its instance, not beside the individual reply."""
    instance, state, events = _dirs(tmp_path)
    process.register_frontend(instance, os.getpid())

    def answer(row: dict[str, str]) -> None:
        if row["type"] == "approval.prompt":
            ipc_approvals.write_answer(state, row["id"], reply)

    events.subscribe(answer)
    first = agent._build_machine_bridges(instance, state, events)
    decision = first.prompts.approve("Allow run_command: ls", scope=ipc_approvals.COMMAND_SCOPE)
    assert decision.source == "frontend" and decision.approved is (reply != "session-deny")
    process.unregister_frontend(instance, os.getpid())

    later = state.with_name("0001-fix")
    log = event_log.EventSink(later / "logs.jsonl")
    second = agent._build_machine_bridges(instance, later, log)
    answer_row = second.prompts.approve("Allow run_command: pwd", scope=ipc_approvals.COMMAND_SCOPE)
    assert answer_row.source == ("headless" if policy == "ask" else "session")
    assert answer_row.approved is (policy == "allow")
    assert ("approval.prompt" in log.path.read_text()) is (policy == "ask")
    assert ipc_approvals.effective_run_commands("ask", instance) == policy
    assert ipc_approvals.effective_run_commands("ask", later) == policy
    assert ipc_approvals.effective_run_commands("deny", later) == "deny"
    assert not list(ipc_approvals.approvals_path(state).glob("session.*"))
    assert not second.prompts.approve("Allow fetch: example.org", scope="host.example.org").approved

    other = agent._build_machine_bridges(*_dirs(tmp_path / "other"))
    assert (
        other.prompts.approve("Allow run_command: pwd", scope=ipc_approvals.COMMAND_SCOPE).source
        == "headless"
    )


def test_stale_answers_cleared_before_state_reexecution(tmp_path: pathlib.Path) -> None:
    # A re-executed `<seq>-<state>` dir drops the aborted attempt's stale answer files.
    instance, state, events = _dirs(tmp_path)
    process.register_frontend(instance, os.getpid())
    ipc_approvals.set_session_allow(
        state, ipc_approvals.COMMAND_SCOPE
    )  # a stale state-local marker
    ipc_approvals.write_answer(state, "approval-1", "yes")  # stale: from the aborted attempt
    ipc_questions.write_question_answers(state, "question-1", ["stale"])
    for stale in (
        state / "approvals" / "approval-1.answer",
        state / "questions" / "question-1.answer",
    ):
        os.utime(stale, (time.time() - 60, time.time() - 60))  # the attempt died a minute ago
    agent._build_machine_bridges(instance, state, events)
    assert ipc_approvals.standing_answer(state, ipc_approvals.COMMAND_SCOPE) == ""
    assert not (state / "approvals" / "approval-1.answer").exists()
    assert not (state / "questions" / "question-1.answer").exists()
    # The instance-dir front-end registration is untouched (it lives one level up).
    assert (instance / "frontends" / str(os.getpid())).exists()


def test_headless_defaults_when_no_frontend(tmp_path: pathlib.Path) -> None:
    instance, state, events = _dirs(tmp_path)
    b = agent._build_machine_bridges(instance, state, events)
    # No front-end claim on the instance dir: deny approvals, empty answers, no steer.
    assert b.prompts.approve("run rm -rf?").approved is False
    assert b.prompts.ask((schema.UserQuestion(question="pick", options=("a", "b")),)).answers == (
        "",
    )
    assert b.steer_requested() is False
    assert b.steer_prompt() is None


def test_approval_answer_read_from_per_state_dir(tmp_path: pathlib.Path) -> None:
    instance, state, events = _dirs(tmp_path)
    # a live front-end owns the instance
    process.register_frontend(instance, os.getpid())
    b = agent._build_machine_bridges(instance, state, events)  # clears pre-existing answers
    # A writer thread answers after approve() emits the prompt, into the per-state dir.
    threading.Thread(target=lambda: (time.sleep(0.2), _allow(state)), daemon=True).start()
    assert b.prompts.approve("allow?").approved is True


def test_question_answer_read_from_per_state_dir(tmp_path: pathlib.Path) -> None:
    instance, state, events = _dirs(tmp_path)
    process.register_frontend(instance, os.getpid())
    b = agent._build_machine_bridges(instance, state, events)
    threading.Thread(
        target=lambda: (
            time.sleep(0.2),
            ipc_questions.write_question_answers(state, "question-1", ["chosen"]),
        ),
        daemon=True,
    ).start()
    question = schema.UserQuestion(question="which?", options=("chosen", "other"))
    assert b.prompts.ask((question,)).answers == ("chosen",)


def test_machine_approval_ignores_a_premature_answer(tmp_path: pathlib.Path) -> None:
    # An answer pre-written before the prompt is cleared, not consumed; the headless deny applies.
    instance, state, events = _dirs(tmp_path)
    process.register_frontend(instance, os.getpid())
    b = agent._build_machine_bridges(instance, state, events)
    # No writer thread, so the approver falls through to the deny; a short timeout keeps it quick.

    orig = ipc_approvals.read_answer

    def _fast_read(rd: pathlib.Path, pid: str, **kw: object) -> bool | None:
        return orig(rd, pid, timeout_s=0.3, poll_s=0.05, live_dir=kw.get("live_dir"))  # pyrefly: ignore[bad-argument-type, bad-return]

    ipc_approvals.read_answer = _fast_read  # pyrefly: ignore[bad-assignment]
    try:
        ahead = f"{b.prompts.approve('run ls?').id.removesuffix('1')}2"
        ipc_approvals.write_answer(state, ahead, "yes")  # premature: no prompt yet
        answer = b.prompts.approve("run rm -rf?")
        assert (answer.id, answer.approved) == (ahead, False)
    finally:
        ipc_approvals.read_answer = orig


def test_steer_request_and_answer_bridge(tmp_path: pathlib.Path) -> None:
    instance, state, events = _dirs(tmp_path)
    process.register_frontend(instance, os.getpid())
    b = agent._build_machine_bridges(instance, state, events)
    # A front-end drops a steer.request in the per-state dir.

    ipc_steer.request_steer(state)
    assert b.steer_requested() is True
    ipc_steer.write_steer_answer(state, "focus on tests")
    assert b.steer_prompt() == "focus on tests"
    b.steer_clear()
    assert b.steer_requested() is False


def test_machine_agent_wires_the_summarizer_actor(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The machine worker and helper share a recorder, not an actor label."""
    from typing import Any

    from agent6.app.machine import agent
    from agent6.harness import loop_snapshot

    gdir = tmp_path / "g"
    (gdir / "agent6").mkdir(parents=True, exist_ok=True)
    (gdir / "agent6" / "config.toml").write_text(
        '[providers.anthropic]\nbackend = "anthropic"\n'
        '[models.default]\nmodel = "anthropic/claude-x"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(gdir))

    wf_kwargs: dict[str, Any] = {}
    sinks: dict[str, Any] = {}
    summarizer = object()

    class _FakeWf:
        turns_reached = 1

        def __init__(self, **kw: Any) -> None:
            wf_kwargs.update(kw)

        def run(
            self, _prompt: str, *, operator_task: str | None = None
        ) -> loop_snapshot.SessionResult:
            return loop_snapshot.SessionResult(
                reason="finish_session", completed=True, summary="done", turns=1, tool_calls=0
            )

    def _fake_role(*_a: Any, **k: Any) -> object:
        sinks["worker"] = k.get("transcript_sink")
        return object()

    def _fake_summarizer(_cfg: Any, actor: str, **k: Any) -> object:
        sinks[actor] = k.get("transcript_sink")
        return summarizer

    monkeypatch.setattr(loop, "Harness", _FakeWf)
    monkeypatch.setattr(role_providers, "build_role_provider", _fake_role)
    monkeypatch.setattr(role_providers, "side_actor_provider", _fake_summarizer)

    def _fake_dispatcher(**_k: Any) -> object:
        return types.SimpleNamespace(close=lambda: None)  # the state closes its dispatcher

    monkeypatch.setattr(dispatch, "ToolDispatcher", _fake_dispatcher)

    req = agent.MachineAgentRequest(
        cwd=tmp_path,
        root=tmp_path,
        overlay={"models": {"default": {"model": "anthropic/claude-x"}}},
        isolation="none",
        transcript_dir=tmp_path / "t",
        request=contracts.AgentRequest(prompt="go", timeout_s=5.0),
    )
    out = agent.run_one(req)
    assert out.reason == "finish_session"
    assert wf_kwargs["build_parts"].keywords["helper"] is summarizer
    assert sinks["worker"] is sinks["helper:summarizer"]  # one sink, one seq counter


def test_away_wait_parks_a_prompt_for_the_frontend(tmp_path: pathlib.Path) -> None:
    """A hub-spawned machine parks approvals and questions for the front-end, whenever it claims.

    The headless answer is never invented; an answer arriving after the prompt fired is honoured.
    """
    instance, state, events = _dirs(tmp_path)
    ipc_approvals.set_away_mode(instance, "wait")
    b = agent._build_machine_bridges(instance, state, events)

    def _answer_late() -> None:
        time.sleep(0.4)
        process.register_frontend(instance, os.getpid())
        _allow(state)

    t = threading.Thread(target=_answer_late)
    t.start()
    assert b.prompts.approve("run ls?", scope="command").approved is True
    t.join()

    def _answer_question_late() -> None:
        time.sleep(0.4)
        ipc_questions.write_question_answers(state, "question-1", ("blue",))

    t2 = threading.Thread(target=_answer_question_late)
    t2.start()
    q = schema.UserQuestion(question="colour?", options=("blue", "red"))
    assert b.prompts.ask((q,)).answers == ("blue",)
    t2.join()


def test_away_wait_prompt_stops_with_the_run(tmp_path: pathlib.Path) -> None:
    """A parked prompt does not outlive the operator's Stop: the approval resolves to deny."""
    instance, state, events = _dirs(tmp_path)
    ipc_approvals.set_away_mode(instance, "wait")
    process.write_worker_pid(state, os.getpid(), "machine", shared=True)
    b = agent._build_machine_bridges(instance, state, events)

    def _stop_late() -> None:
        time.sleep(0.4)
        assert ipc_steer.submit_steer(state, "abort")

    t = threading.Thread(target=_stop_late)
    t.start()
    assert b.prompts.approve("run ls?", scope="command").approved is False
    t.join()


def test_the_machine_loop_journals_under_a_driving_actor(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The machine's replies belong to its conversation."""
    from unittest import mock

    from agent6 import budget, kinds
    from agent6.app.machine import agent
    from agent6.config import model as config_model
    from agent6.machine import contracts

    def stub_provider(*_args: object, **_kwargs: object) -> mock.MagicMock:
        return mock.MagicMock()

    monkeypatch.setattr(role_providers, "build_role_provider", stub_provider)
    monkeypatch.setattr(role_providers, "side_actor_provider", stub_provider)
    req = agent.MachineAgentRequest(
        cwd=tmp_path,
        root=tmp_path,
        overlay={},
        isolation="none",
        transcript_dir=tmp_path / "transcripts",
        request=contracts.AgentRequest(prompt="hi", timeout_s=30.0, mode="read_only"),
    )
    provider, _summarizer, _events = agent._build_agent_providers(
        config_model.Config(),
        req,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        attach_console=lambda _sink: None,
    )
    assert not kinds.is_side_actor(provider.actor)
