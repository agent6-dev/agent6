# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The settled advisor: one nudge per idle streak, and no end of its own.

A plain run that reached a good state and made no progress is told once that
finish_session ends it.
"""

from __future__ import annotations

import dataclasses
import functools
import pathlib
from typing import Any
from unittest import mock

import pytest

from agent6 import directive
from agent6.config import model as config_model
from agent6.harness import (
    advice,
    driver_parts,
    finish_gates,
    guards,
    loop,
    loop_advice,
    loop_conversation,
    loop_state,
    operator_bridge,
    run_chain,
    tool_effects,
)
from agent6.sessions import journal_context
from agent6.tools import background, command_tools, results, schema
from tests.unit import turn_context as contexts

# The notice is off by default: every pin here runs a role that sets its key.
_AFTER = 3
_CONFIG = config_model.Config.model_validate(
    {"models": {"default": {"settled_notice_after_turns": _AFTER}}}
)


def turn_context(**overrides: Any) -> advice.TurnContext:
    return contexts.turn_context(settled_notice_after_turns=_AFTER, **overrides)


def _turn(turn: int, **kw: bool) -> loop_state.TurnState:
    turn_state = loop_state.TurnState(
        number=turn, resp=mock.MagicMock(), assistant=loop_conversation.AssistantMessage((), ())
    )
    for name, value in kw.items():
        setattr(turn_state, name, value)
    return turn_state


def _green_state() -> loop_state.LoopState:
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    state.verify.note_pass()
    return state


def test_idle_turns_draw_one_nudge_and_no_end() -> None:
    """The nudge's text, its turn and its event; however long the streak, nothing ends the run."""
    state = _green_state()
    ctx = turn_context(tree_sha=lambda: "tree")
    answers = [guards.verify_settled(_turn(i), state, ctx) for i in range(1, 102)]
    assert all(a is None or isinstance(a, advice.Nudge) for a in answers)
    nudge_answers = [a for a in answers if isinstance(a, advice.Nudge)]
    # Turn 1 measures the tree, so the nudge lands at idle 3 on turn 4.
    assert len(nudge_answers) == 1 and answers[3] is nudge_answers[0]
    assert nudge_answers[0].text == (
        '<harness topic="settled">The last 3 turns changed nothing;'
        " finish_session ends the run.</harness>"
    )
    assert nudge_answers[0].event == journal_context.NudgeVerifySettled(turn=4, idle=3)
    assert state.settled.idle == 100


def test_a_red_gate_draws_no_settled_nudge() -> None:
    """The nudge says `finish_session ends the run`; over a red gate that finish is refused.

    A gated run under `models.worker.verify = "finish"` arms on an unjudged edit, so an idle model
    was invited to a finish the gate then bounced.
    """
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    state.settled.gateless_ever_edited = True
    state.verify.note_fail("boom")
    ctx = turn_context(tree_sha=lambda: "tree", gate_present=lambda: True)
    answers = [guards.verify_settled(_turn(i), state, ctx) for i in range(1, 14)]
    assert answers == [None] * 13
    # Green again: the nudge is back on the next idle streak.
    state.verify.note_pass()
    state.settled.restart()
    answers = [guards.verify_settled(_turn(i, edited=i == 1), state, ctx) for i in range(1, 6)]
    assert len([a for a in answers if isinstance(a, advice.Nudge)]) == 1


def test_a_nudge_withheld_over_a_red_gate_is_not_spent() -> None:
    """A gate that goes green again within the idle streak still gets its one nudge.

    A withheld nudge stays unsent, so a gate green again before the stop still draws it.
    """
    state = _green_state()
    state.verify.note_fail("boom")
    ctx = turn_context(tree_sha=lambda: "tree", gate_present=lambda: True)
    red = [guards.verify_settled(_turn(i), state, ctx) for i in range(1, 6)]
    assert not [a for a in red if isinstance(a, advice.Nudge)]
    state.verify.note_pass()  # a green verify on the same tree, as a flaky test gives
    green = [
        guards.verify_settled(_turn(i, verify_just_passed=i == 6), state, ctx) for i in range(6, 9)
    ]
    assert len([a for a in green if isinstance(a, advice.Nudge)]) == 1


def test_a_gate_red_at_start_still_draws_the_settled_nudge() -> None:
    """A red start gate keeps the nudge: a finish over that red stands.

    Withholding it would leave a run beside an unrelated failing test idling with no word.
    """
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    state.verify.note_baseline(ok=False)
    # Under `models.worker.verify = "finish"` the model's unjudged edit arms the guard.
    state.verify.note_edit()
    state.settled.gateless_ever_edited = True
    ctx = turn_context(tree_sha=lambda: "tree", gate_present=lambda: True)
    answers = [guards.verify_settled(_turn(i), state, ctx) for i in range(1, 6)]
    assert len([a for a in answers if isinstance(a, advice.Nudge)]) == 1


@pytest.mark.parametrize(
    ("returncode", "handle", "operator_stop"),
    [(0, "", False), (1, "", False), (-15, "", True), (None, "bg1", False)],
)
def test_a_turn_that_ran_a_command_restarts_the_settled_streak(
    tmp_path: pathlib.Path, returncode: int | None, handle: str, operator_stop: bool
) -> None:
    """A finished, failed, stopped or background command restarts the streak and the nudge."""
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(tmp_path),
            config=_CONFIG,
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=lambda _line: None,
    )
    state = _green_state()
    state.settled = guards.SettledGuard(tree="tree", idle=2, nudged=True)
    ctx = dataclasses.replace(
        loop_advice.turn_context(wf, state, turn=1, execution_start=1), tree_sha=lambda: "tree"
    )
    outcome = results.ExecResult(
        returncode=returncode,
        stdout="",
        stderr="",
        duration_s=0.0,
        exec_failed=False,
        background_id=handle,
        stopped_by_operator=operator_stop,
    )
    turn = _turn(3)
    tool_effects.note(wf, state, turn, "run_command", outcome, {})
    assert guards.verify_settled(turn, state, ctx) is None
    assert (state.settled.idle, state.settled.nudged) == (0, False)


@pytest.mark.parametrize("selected_state", [None, "running", "exited", "stopped"])
@pytest.mark.parametrize("wait_s", [0, 1])
def test_a_background_read_counts_only_the_selected_jobs_returned_state(
    tmp_path: pathlib.Path, selected_state: str | None, wait_s: int
) -> None:
    """A roster or ended-job read cannot borrow a live sibling's neutrality."""
    shells = mock.MagicMock(spec=background.BackgroundShells)
    selected = background.ShellView(
        "bg1",
        "sleep 1",
        selected_state or "running",
        None if selected_state in (None, "running") else 0,
        "",
        1.5,
        selected_state in (None, "running"),
    )
    sibling = background.ShellView("bg2", "sleep 60", "running", None, "", 1.0, True)
    shells.read.return_value = (selected, "output")
    shells.roster.return_value = [selected, sibling]
    outcome = command_tools.read_background_command(
        schema.ReadBackgroundInput(id="bg1" if selected_state else "", wait_s=wait_s),
        shells=shells,
        wait_s=wait_s,
        interrupted=lambda: False,
    )
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(tmp_path),
            config=_CONFIG,
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=lambda _line: None,
    )
    state = _green_state()
    state.settled = guards.SettledGuard(tree="tree", idle=1)
    turn = _turn(3)
    tool_effects.note(wf, state, turn, "read_background", outcome, {})
    guards.verify_settled(turn, state, turn_context(tree_sha=lambda: "tree"))
    assert state.settled.idle == (1 if selected_state == "running" else 2)
    if selected_state:
        assert outcome.to_wire()["still_running"] is (selected_state == "running")
    else:
        assert outcome.to_wire() == {"shells": [selected.line(), sibling.line()]}
    assert outcome.summary() == (selected.line() if selected_state else "2 background")


@pytest.mark.parametrize("wait_first", [False, True])
@pytest.mark.parametrize("edited", [False, True])
def test_waits_accumulate_within_a_turn_but_progress_restarts_the_streak(
    tmp_path: pathlib.Path, wait_first: bool, edited: bool
) -> None:
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(tmp_path),
            config=_CONFIG,
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=lambda _line: None,
    )
    state = _green_state()
    state.settled = guards.SettledGuard(tree="tree", idle=2)
    turn = _turn(4)
    live = results.BackgroundReadResult(
        job=background.ShellView("bg1", "sleep 60", "running", None, "", 1.0, True), output=""
    )
    ended = results.BackgroundReadResult(
        job=background.ShellView("bg2", "sleep 1", "exited", 0, "", 1.0, False), output=""
    )
    for outcome in [live, ended] if wait_first else [ended, live]:
        tool_effects.note(wf, state, turn, "read_background", outcome, {})
    if edited:
        tool_effects.note(
            wf,
            state,
            turn,
            "apply_edit",
            results.EditResult(applied=("create",), path="new.txt"),
            {"path": "new.txt"},
        )
    guards.verify_settled(turn, state, turn_context(tree_sha=lambda: "tree"))
    assert state.settled.idle == (0 if edited else 2)


def test_progress_restarts_the_streak_and_a_verify_run_is_neutral() -> None:
    state = _green_state()
    ctx = turn_context(tree_sha=lambda: "tree")
    for i in range(1, ctx.settled_notice_after_turns):
        assert guards.verify_settled(_turn(i), state, ctx) is None
    assert state.settled.idle == 1
    assert guards.verify_settled(_turn(3, verify_just_passed=True), state, ctx) is None
    assert state.settled.idle == 1
    assert guards.verify_settled(_turn(4, edited=True), state, ctx) is None
    assert state.settled.idle == 0
    moved = turn_context(tree_sha=lambda: "another tree")
    state.settled.idle = 2
    assert guards.verify_settled(_turn(5), state, moved) is None and state.settled.idle == 0


def test_a_memory_store_write_restarts_the_idle_streak() -> None:
    """Writing to the store counts as progress even though the workspace stays clean."""
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(pathlib.Path("/tmp")),
            config=_CONFIG,
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=lambda _line: None,
        state_dir=pathlib.Path("/tmp/state"),
    )
    state = _green_state()
    state.settled = guards.SettledGuard(tree="tree", idle=2)
    turn = _turn(5)
    tool_effects.note(
        wf,
        state,
        turn,
        "apply_edit",
        results.EditResult(applied=("create",), path="fact.md"),
        {"path": "/tmp/state/memory/fact.md", "edits": []},
    )
    assert turn.edited is False
    assert guards.verify_settled(turn, state, turn_context(tree_sha=lambda: "tree")) is None
    assert state.settled.idle == 0


def test_a_task_list_change_restarts_the_idle_streak() -> None:
    """A turn that changes the task list is progress, as an edit is."""
    state = _green_state()
    state.settled = guards.SettledGuard(tree="tree", idle=2)
    ctx = turn_context(tree_sha=lambda: "tree")
    assert guards.verify_settled(_turn(5, dag_mutated=True), state, ctx) is None
    assert state.settled.idle == 0


def test_a_finish_call_a_metric_run_or_an_unseeded_run_disarms_it() -> None:
    ready = guards.SettledGuard(tree="tree", idle=2)
    state = _green_state()
    state.settled = ready
    ctx = turn_context(tree_sha=lambda: "tree")
    finishing = _turn(9)
    finishing.finish = finish_gates.FinishCall("finish_session", "done")
    assert guards.verify_settled(finishing, state, ctx) is None
    metric = turn_context(
        metric=directive.parse_metric_spec("maximize -- score"), tree_sha=lambda: "tree"
    )
    assert guards.verify_settled(_turn(9), state, metric) is None
    unseeded = loop_state.LoopState(original_task="t", tool_calls=0)
    assert guards.verify_settled(_turn(9), unseeded, ctx) is None
    gateless = loop_state.LoopState(original_task="t", tool_calls=0)
    gateless.settled = guards.SettledGuard(tree="tree", idle=2, gateless_ever_edited=True)
    assert isinstance(guards.verify_settled(_turn(9), gateless, ctx), advice.Nudge)


def _steered(tmp_path: pathlib.Path, text: str | None) -> loop_state.LoopState:
    """Return a nudged state eleven idle turns in, after the operator's steer landed."""
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(tmp_path),
            config=_CONFIG,
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=lambda _line: None,
        mode="run",
        bridge=operator_bridge.OperatorBridge(
            steer_requested=lambda: text is not None, steer_prompt=lambda: text
        ),
    )
    state = _green_state()
    state.settled = guards.SettledGuard(tree="tree", idle=11, nudged=True)
    wf.steering.handle(loop_conversation.Conversation(), 4, state)
    return state


def test_an_operator_steer_restarts_the_idle_streak_and_its_nudge(tmp_path: pathlib.Path) -> None:
    """A steer left the idle streak running, so no nudge followed the work the steer asked for."""
    state = _steered(tmp_path, "run the six test files one at a time")
    assert state.settled.idle == 0 and state.settled.nudged is False
    ctx = turn_context(tree_sha=lambda: "tree")
    assert guards.verify_settled(_turn(5), state, ctx) is None
    # No steer, or an empty one, leaves the streak as it was.
    for text in (None, "  "):
        untouched = _steered(tmp_path, text)
        assert untouched.settled.idle == 11
        assert untouched.settled.nudged is True


def test_a_commit_the_model_makes_under_its_own_git_control_is_progress() -> None:
    """Under `git.control = "model"` a commit moves HEAD, not the tree; the idle streak restarts."""
    state = _green_state()
    heads = iter(["h1"] * 5 + ["h2"] * 20)
    ctx = turn_context(tree_sha=lambda: "tree", head_sha=lambda: next(heads))
    answers = [guards.verify_settled(_turn(i), state, ctx) for i in range(1, 15)]
    # The HEAD move at turn 6 restarts the streak, so a second nudge comes three turns on.
    assert [i for i, a in enumerate(answers, 1) if isinstance(a, advice.Nudge)] == [4, 9]
    assert state.settled.idle == 8


def test_only_command_free_turns_in_a_row_reach_the_settled_nudge(
    tmp_path: pathlib.Path,
) -> None:
    """Idle turns before a command do not add to the idle turns after it."""
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(tmp_path),
            config=_CONFIG,
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=lambda _line: None,
    )
    state = _green_state()
    state.settled = guards.SettledGuard(tree="tree")
    ctx = dataclasses.replace(
        loop_advice.turn_context(wf, state, turn=1, execution_start=1), tree_sha=lambda: "tree"
    )
    ran = results.ExecResult(returncode=0, stdout="", stderr="", duration_s=0.0, exec_failed=False)
    decisions: list[advice.Nudge | None] = []
    for number in range(1, 7):
        turn = _turn(number)
        if number == 3:
            tool_effects.note(wf, state, turn, "run_command", ran, {})
        decisions.append(guards.verify_settled(turn, state, ctx))
    assert state.settled.idle == 3
    assert decisions[:-1] == [None] * 5 and isinstance(decisions[-1], advice.Nudge)


def test_a_turn_waiting_on_a_live_background_command_holds_the_streak() -> None:
    """Reading a command of its own still running is waiting, not idling: no nudge."""
    state = _green_state()
    ctx = turn_context(tree_sha=lambda: "tree")
    answers = [
        guards.verify_settled(_turn(i, waited_on_background=True), state, ctx) for i in range(1, 20)
    ]
    assert answers == [None] * 19
    assert state.settled.idle == 0
