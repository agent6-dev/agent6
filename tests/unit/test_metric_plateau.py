# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The metric plateau advisor.

A tie draws the notice while runway remains, counts against the patience in the final budget slice,
then stops; a ceiling stops at once. Its end grounds on the tree.
"""

from __future__ import annotations

from unittest import mock

import pytest

from agent6 import directive
from agent6.harness import (
    advice,
    loop_advice,
    loop_conversation,
    loop_state,
    loop_tools,
    metric_rules,
)
from agent6.sessions import journal_context, journal_gates
from agent6.tools import results as tools_results
from tests.unit import test_harness
from tests.unit.turn_context import turn_context


def _noop(*_args: object, **_kwargs: object) -> None:
    """Accept any call and do nothing."""


def _tie(turn: int) -> loop_state.TurnState:
    turn_state = loop_state.TurnState(
        number=turn, resp=mock.MagicMock(), assistant=loop_conversation.AssistantMessage((), ())
    )
    turn_state.metric_plateau_finish = "score plateaued at 10"
    return turn_state


def _metric_notices(
    scores: list[float], result: tools_results.MetricResult, remaining: float | None
) -> list[str]:
    """Return the notices on the wire after one automatic reading."""
    metric = directive.parse_metric_spec("maximize -- score")
    dispatcher = mock.MagicMock(last_verification=None, verify_withheld=False)
    dispatcher.dispatch.return_value = result
    wf = test_harness._wf(mode="run", dispatcher=dispatcher, metric=metric)
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    state.metric.history = [
        metric_rules.MetricSample(label=f"auto turn {i}", score=score, returncode=0)
        for i, score in enumerate(scores, 1)
    ]
    turn = test_harness._turn(number=len(scores) + 1)
    ctx = turn_context(turn=turn.number, metric=metric, budget_remaining=lambda: remaining)
    assert loop_tools.sample_metric(wf, state, turn, sha="") is None
    assert loop_advice.turn_advisors(wf, state, turn, ctx) is None
    conversation = loop_conversation.Conversation()
    conversation.results(turn.tool_results)
    return [block["text"] for block in conversation.to_wire()[-1]["content"]]


def test_unparsed_metric_keeps_the_best_and_both_output_tails() -> None:
    """An unparsed reading reports the last 500 characters of each stream."""
    out, err = "x" * 500, "y" * 500
    result = tools_results.MetricResult(
        returncode=1,
        stdout="omit" + out,
        stderr="omit" + err,
        duration_s=0.1,
        exec_failed=False,
        score=None,
    )
    assert _metric_notices([10], result, None) == [
        '<harness topic="metric">goal: maximize (higher is better)\n'
        "latest: auto turn 2: score=unparsed, exit=1\n"
        "best: auto turn 1: score=10, exit=0\n"
        "verdict: latest metric score was not parsed\n"
        "trajectory (last 5):\n"
        "- auto turn 1: score=10, exit=0\n"
        "- auto turn 2: score=unparsed, exit=1\n"
        f"stdout tail: {out}\nstderr tail: {err}</harness>"
    ]


@pytest.mark.parametrize(
    ("remaining", "budget"),
    [
        (None, "the remaining budget is unknown"),
        (0.8, "80% of the budget remains"),
        (0.2, "20% of the budget remains"),
    ],
)
def test_plateau_reports_the_last_parsed_tie_and_budget(
    remaining: float | None, budget: str
) -> None:
    """A later unparsed reading leaves the tie with the previous best intact."""
    scores = [8.0, 10.0, 7.0, 9.0]
    tied = test_harness._metric_result(10.0)
    unparsed = tools_results.MetricResult(
        returncode=0, stdout="no score", stderr="", duration_s=0.1, exec_failed=False, score=None
    )
    _, on_tie = _metric_notices(scores, tied, remaining)
    _, after_tie = _metric_notices([*scores, 10.0], unparsed, remaining)
    expected = (
        '<harness topic="plateau">The last parsed score tied the previous best; '
        f"{budget}.</harness>"
    )
    assert on_tie == after_tie == expected


def test_a_tie_with_runway_is_a_notice_that_costs_no_patience() -> None:
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    ctx = turn_context(
        metric=directive.parse_metric_spec("maximize -- score"), budget_remaining=lambda: 0.8
    )
    for i in range(1, 6):
        answer = metric_rules.metric_plateau(_tie(i), state, ctx)
        assert isinstance(answer, advice.Nudge) and "80% of the budget remains" in answer.text
        assert answer.event == journal_context.NudgeMetricPlateau(
            turn=i, nudges_used=0, budget_remaining=0.8
        )
    assert state.metric.plateau_nudges_used == 0


def test_final_slice_ties_spend_the_patience_then_stop() -> None:
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    ctx = turn_context(
        metric=directive.parse_metric_spec("maximize -- score"),
        open_subtasks=lambda: [advice.OpenTask("t1", "measure", False)],
    )
    answers = [
        metric_rules.metric_plateau(_tie(i), state, ctx)
        for i in range(1, metric_rules.METRIC_PLATEAU_PATIENCE + 2)
    ]
    notices, stop = answers[:-1], answers[-1]
    assert all(isinstance(a, advice.Nudge) and "unknown" in a.text for a in notices)
    assert [
        a.event.nudges_used
        for a in notices
        if isinstance(a, advice.Nudge) and isinstance(a.event, journal_context.NudgeMetricPlateau)
    ] == [1, 2, 3]
    assert isinstance(stop, advice.Stop) and stop.event is None
    assert stop.soft == "metric_plateau" and stop.declared == "metric_plateau"
    assert stop.log == f"LOOP: metric_plateau at turn {metric_rules.METRIC_PLATEAU_PATIENCE + 1}"
    end = stop.end()
    assert end.reason == "metric_plateau" and end.verdict == "grounded" and end.completed
    assert end.summary == "score plateaued at 10" and end.list_open_tasks


@pytest.mark.parametrize("spec", ["minimize target 28 -- score", "maximize target 27 -- score"])
def test_a_plateau_at_or_past_the_target_stops_without_waiting(spec: str) -> None:
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    state.metric = metric_rules.MetricGuard(
        history=[metric_rules.MetricSample(label="best", score=27, returncode=0)]
    )
    stop = metric_rules.metric_plateau(
        _tie(4),
        state,
        turn_context(metric=directive.parse_metric_spec(spec), budget_remaining=lambda: 0.9),
    )
    assert isinstance(stop, advice.Stop)
    assert stop.event == journal_gates.MetricCeilingReached(turn=4)
    assert stop.end().reason == "metric_plateau"


def test_a_turn_without_a_tie_is_quiet() -> None:
    turn = loop_state.TurnState(
        number=1, resp=mock.MagicMock(), assistant=loop_conversation.AssistantMessage((), ())
    )
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    assert (
        metric_rules.metric_plateau(
            turn, state, turn_context(metric=directive.parse_metric_spec("maximize -- score"))
        )
        is None
    )


def test_the_auto_metric_does_not_claim_a_commit_or_a_verify_pass() -> None:
    from unittest import mock

    from agent6.harness import metric_sampler
    from agent6.tools import tool_errors

    lines: list[str] = []
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.dispatch.side_effect = tool_errors.ToolError("no score")
    dispatcher.metric = directive.parse_metric_spec("minimize -- true")
    sampler = metric_sampler.MetricSampler(
        enabled=True,
        dispatcher=dispatcher,
        log=lines.append,
        emit=_noop,
    )
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    sampler.auto_feedback(state, turn=3, sha="")
    assert lines == ["LOOP: auto metric at turn 3"]
    told = [
        metric_sampler.__doc__ or "",
        metric_sampler.MetricSampler.auto_feedback.__doc__ or "",
    ]
    for text in told:
        assert "committed edit" not in text, text
        assert "green verify" not in text and "verify-pass" not in text, text
