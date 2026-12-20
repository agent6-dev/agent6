# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The tool-error ladder: matching error signatures draw a nudge, an escalation, a stop.

A denial streak is named a refusal; a metric run and the other modes keep their own machinery.
"""

from __future__ import annotations

from unittest import mock

from agent6 import directive
from agent6.harness import advice, guards, loop_conversation, loop_state, nudges
from agent6.sessions import journal_context
from tests.unit.turn_context import turn_context


def _turn(turn: int = 3) -> loop_state.TurnState:
    return loop_state.TurnState(
        number=turn, resp=mock.MagicMock(), assistant=loop_conversation.AssistantMessage((), ())
    )


def _climb(
    state: loop_state.LoopState, failures: int, *, denial: bool = False
) -> list[advice.Nudge | advice.Stop]:
    """The ladder's answers to errors with different numbers and the same signature."""
    answers: list[advice.Nudge | advice.Stop] = []
    for index in range(failures):
        error = f"bad path: file{index}"
        signature = nudges.tool_error_signature("read_file", error)
        state.spiral.note_error(signature, denial=denial, content=error)
        answer = guards.tool_error_ladder(_turn(), state, turn_context())
        if answer is not None:
            answers.append(answer)
    return answers


def test_the_ladder_nudges_escalates_then_stops() -> None:
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    nudge, escalation, stop = _climb(state, nudges.TOOL_ERROR_STOP_AFTER)
    assert isinstance(nudge, advice.Nudge) and nudge.text == nudges.TOOL_ERROR_NUDGE
    assert nudge.event == journal_context.NudgeToolError(
        turn=3, streak=nudges.TOOL_ERROR_NUDGE_AFTER, level=1
    )
    assert isinstance(escalation, advice.Nudge) and escalation.text == nudges.TOOL_ERROR_ESCALATION
    assert isinstance(escalation.event, journal_context.NudgeToolError)
    assert escalation.event.streak == nudges.TOOL_ERROR_ESCALATE_AFTER == 5
    assert nudges.TOOL_ERROR_STOP_AFTER == 8
    assert escalation.text == (
        '<harness topic="tool">Five consecutive tool calls failed with the same error signature;'
        " the run ends after eight consecutive failures with that signature.</harness>"
    )
    assert escalation.event.level == 2
    assert isinstance(stop, advice.Stop) and stop.end().reason == "tool_error_stuck"
    assert stop.soft == "" and stop.declared == ""
    assert stop.end().summary == (
        f"stopped after two harness notices: {nudges.TOOL_ERROR_STOP_AFTER} consecutive tool"
        " errors had the same signature."
    )
    assert stop.log == f"LOOP: tool_error stop at turn 3 (streak {nudges.TOOL_ERROR_STOP_AFTER})"


def test_a_denial_streak_is_named_a_refusal() -> None:
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    nudge = _climb(state, nudges.TOOL_ERROR_NUDGE_AFTER, denial=True)[0]
    assert isinstance(nudge, advice.Nudge) and nudge.text == nudges.TOOL_DENIED_NUDGE


def test_a_metric_run_and_the_other_modes_leave_the_ladder_alone() -> None:
    for ctx in (
        turn_context(metric=directive.parse_metric_spec("maximize -- score")),
        turn_context(mode="plan"),
        turn_context(mode="ask"),
    ):
        state = loop_state.LoopState(original_task="t", tool_calls=0)
        for _ in range(nudges.TOOL_ERROR_STOP_AFTER):
            state.spiral.note_error("read_file:bad path", denial=False, content="{}")
            assert guards.tool_error_ladder(_turn(), state, ctx) is None
