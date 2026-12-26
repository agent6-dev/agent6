# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The quiet-turn nudges.

An early prose stall on an untouched tree, a prose turn that ends on a question, and an empty turn,
each bounded.
"""

from __future__ import annotations

from typing import Any

import pytest

from agent6.harness import loop_state, nudges, quiet_turns
from agent6.providers import provider_types
from agent6.sessions import journal_context
from agent6.tools import schema
from tests.unit.turn_context import turn_context


def _state() -> loop_state.LoopState:
    return loop_state.LoopState(original_task="t", tool_calls=0)


def _empty(output_tokens: int = 0, *, starved: bool = False) -> provider_types.ProviderResponse:
    return provider_types.ProviderResponse(
        text="",
        tool_uses=(),
        stop_reason="length" if starved else "end_turn",
        input_tokens=1,
        output_tokens=output_tokens,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": [{"type": "thinking", "thinking": "x" * 40}]} if starved else {},
    )


def test_an_early_prose_stall_is_steered_back_a_bounded_number_of_times() -> None:
    state = _state()
    early = turn_context(turn=2)
    answers = [
        quiet_turns.silent_no_work(state, early) for _ in range(nudges.SILENT_NO_WORK_PATIENCE + 1)
    ]
    assert [a is not None for a in answers] == [True, True, False]
    first = answers[0]
    assert first is not None and first.text == nudges.SILENT_NO_WORK_NUDGE
    assert quiet_turns.SILENT_NO_WORK_UNTIL == 3 and "first three turns" in first.text
    assert nudges.SILENT_NO_WORK_PATIENCE == 2 and "twice at most" in first.text
    assert first.event == journal_context.NudgeSilentNoWork(turn=2, nudges_used=1)
    assert first.log == "  silent finish rejected: no work yet (nudge #1) at turn 2"
    late = turn_context(turn=quiet_turns.SILENT_NO_WORK_UNTIL + 1)
    assert quiet_turns.silent_no_work(_state(), late) is None
    edited = _state()
    edited.ever_edited = True
    assert quiet_turns.silent_no_work(edited, early) is None
    assert quiet_turns.silent_no_work(_state(), turn_context(turn=2, mode="ask")) is None


def test_a_green_baseline_does_not_count_as_a_pass_on_a_changed_tree() -> None:
    state = _state()
    state.verify.note_baseline(ok=True)
    early = turn_context(turn=2)
    nudge = quiet_turns.silent_no_work(state, early)
    assert nudge is not None
    assert (
        "of a run with no workspace change by the edit tools and no verify pass on a changed tree,"
        " such a turn is returned, twice at most;" in nudge.text
    )
    state.verify.note_pass()
    assert quiet_turns.silent_no_work(state, early) is None


def test_a_question_in_prose_draws_one_nudge_per_run() -> None:
    state = _state()
    nudge = quiet_turns.question_in_prose(state, turn_context(turn=5), "Should I keep squash?")
    assert nudge is not None and nudge.text == nudges.QUESTION_NUDGE
    assert nudge.event == journal_context.NudgeQuestion(turn=5)
    assert quiet_turns.question_in_prose(state, turn_context(), "And this one?") is None
    assert quiet_turns.question_in_prose(_state(), turn_context(), "Done.") is None
    assert quiet_turns.question_in_prose(_state(), turn_context(mode="plan"), "Which?") is None


def test_a_prose_question_can_end_the_run_without_an_answer() -> None:
    nudge = quiet_turns.question_in_prose(_state(), turn_context(), "Which theme?")
    assert nudge is not None
    assert nudge.text == (
        '<harness topic="turn">Another question in prose can end the run without an answer.'
        "</harness>"
    )
    assert schema.AskUserInput.TOOL_DESCRIPTION.startswith("Ask the operator. `questions`")


def test_an_empty_turn_is_nudged_up_to_the_cap_with_the_starved_wording() -> None:
    state = _state()
    ctx = turn_context(turn=3, went_quiet_max_nudges=2)
    first = quiet_turns.went_quiet(state, ctx, _empty(), setting="providers.mine.max_tokens")
    assert first is not None and first.text == nudges.WENT_QUIET_NUDGE
    assert first.event == journal_context.NudgeWentQuiet(
        turn=3, nudges_used=1, nudges_max=2, output_tokens=0
    )
    setting = "providers.mine.extra_body.max_tokens"
    second = quiet_turns.went_quiet(state, ctx, _empty(900, starved=True), setting=setting)
    assert second is not None and "900 tokens" in second.text
    assert second.event == journal_context.NudgeWentQuiet(
        turn=3,
        nudges_used=2,
        nudges_max=2,
        output_tokens=900,
        starved=True,
        cut="output_cap",
        setting=setting,
    )
    assert quiet_turns.went_quiet(state, ctx, _empty()) is None


_SIGNED = {"type": "thinking", "thinking": "", "signature": "sig"}
_REDACTED = {"type": "redacted_thinking", "data": "opaque"}


@pytest.mark.parametrize(
    ("content", "stop_reason", "output_tokens", "starved"),
    [
        ([_SIGNED], "max_tokens", 900, True),
        ([_REDACTED], "max_tokens", 900, True),
        ([_SIGNED, _REDACTED], "length", 900, True),
        ([_SIGNED], "end_turn", 900, False),
        ([_SIGNED], "max_tokens", 0, False),
        ([], "max_tokens", 900, False),
        (None, "max_tokens", 900, False),
        ([_SIGNED, {"type": "text", "text": ""}], "max_tokens", 900, False),
        (["thinking"], "max_tokens", 900, False),
    ],
    ids=[
        "signed",
        "redacted",
        "both",
        "ended by the model",
        "no tokens",
        "no block",
        "no content",
        "beside empty text",
        "no object",
    ],
)
def test_a_reply_of_empty_thinking_at_the_cap_gets_the_starved_notice(
    content: list[Any] | None, stop_reason: str, output_tokens: int, starved: bool
) -> None:
    """A model that omits the text of its thinking read as one that gave up."""
    reply = provider_types.ProviderResponse(
        text="",
        tool_uses=(),
        stop_reason=stop_reason,
        input_tokens=1,
        output_tokens=output_tokens,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={} if content is None else {"content": content},
    )
    nudge = quiet_turns.went_quiet(_state(), turn_context(), reply)
    assert nudge is not None
    starved_notice = nudges.reasoning_starved_nudge(output_tokens)
    assert nudge.text == (starved_notice if starved else nudges.WENT_QUIET_NUDGE)


def test_the_config_knob_sets_the_cap() -> None:
    """`[harness].went_quiet_max_nudges` is the one knob.

    0 ends the run on the first empty turn (no nudge), and the default caps the streak at 4.
    """
    assert quiet_turns.went_quiet(_state(), turn_context(went_quiet_max_nudges=0), _empty()) is None
    default = quiet_turns.went_quiet(_state(), turn_context(), _empty())
    assert default is not None and isinstance(default.event, journal_context.NudgeWentQuiet)
    assert default.event.nudges_max == 4
