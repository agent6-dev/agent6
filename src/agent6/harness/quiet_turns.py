# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Drive a turn with no complete tool call: a nudge, a silent finish or the end of a streak.

`QuietGuard` holds the counters; each rule answers one kind of quiet turn with the `Nudge`
the loop puts in the conversation, or None when the turn stands; the `handle_*` functions
run the turn through the rules, the end gates and the steer continuation.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from agent6 import kinds, task_text
from agent6.harness import (
    advice,
    finish_gates,
    loop_advice,
    loop_conversation,
    loop_finish,
    loop_resume,
    loop_snapshot,
    loop_state,
    loop_steer,
    nudges,
    provider_call,
)
from agent6.providers import provider_types
from agent6.sessions import journal_context, journal_model

if TYPE_CHECKING:
    from agent6.harness import loop

# An early prose turn on an untouched tree is a stall for this many turns, then a finish.
SILENT_NO_WORK_UNTIL = 3


@dataclasses.dataclass(slots=True)
class QuietGuard:
    """Count the nudges the quiet turns of one execution drew.

    A streak of empty turns and cut replies ends at a tool call or a complete reply with text.

    Attributes:
        went_quiet_nudges_used: Nudges the empty turns of the streak drew.
        cut_nudges_used: Nudges the cut replies of the streak drew.
        cut_texts: The texts of the cut replies directly before the next reply, in order.
        silent_no_work_nudges_used: Nudges early prose turns on an untouched tree drew.
        question_nudged: Whether the once-per-run nudge for a prose turn ending on a question fired.
    """

    went_quiet_nudges_used: int = 0
    cut_nudges_used: int = 0
    cut_texts: list[str] = dataclasses.field(default_factory=list)
    silent_no_work_nudges_used: int = 0
    question_nudged: bool = False

    def end_streak(self) -> None:
        """Refill the nudges at a tool call or a complete reply with text."""
        self.went_quiet_nudges_used = self.cut_nudges_used = 0
        self.cut_texts.clear()


def silent_no_work(state: loop_state.LoopState, ctx: advice.TurnContext) -> advice.Nudge | None:
    """Steer an early prose turn on an untouched tree back to the tools.

    A prose turn within the first `SILENT_NO_WORK_UNTIL` turns of a run that edited nothing
    is a stall, nudged up to `SILENT_NO_WORK_PATIENCE` times; a later prose turn is a finish.

    Args:
        state: The execution's state.
        ctx: The turn's context.

    Returns:
        The nudge, or None when the turn stands as a finish.
    """
    quiet = state.quiet
    if not (
        ctx.mode == "run"
        and ctx.turn <= SILENT_NO_WORK_UNTIL
        and not state.ever_edited
        and not state.verify.ever_passed
        and quiet.silent_no_work_nudges_used < nudges.SILENT_NO_WORK_PATIENCE
    ):
        return None
    quiet.silent_no_work_nudges_used += 1
    return advice.Nudge(
        nudges.SILENT_NO_WORK_NUDGE,
        event=journal_context.NudgeSilentNoWork(
            turn=ctx.turn, nudges_used=quiet.silent_no_work_nudges_used
        ),
        log=(
            f"  silent finish rejected: no work yet (nudge"
            f" #{quiet.silent_no_work_nudges_used}) at turn {ctx.turn}"
        ),
    )


def question_in_prose(
    state: loop_state.LoopState, ctx: advice.TurnContext, text: str
) -> advice.Nudge | None:
    """Return at most one notice per run for a prose turn ending in a question.

    Args:
        state: The execution's state.
        ctx: The turn's context.
        text: The turn's prose.

    Returns:
        The notice, or None.
    """
    if ctx.mode != "run" or state.quiet.question_nudged or not nudges.ends_with_question(text):
        return None
    state.quiet.question_nudged = True
    return advice.Nudge(
        nudges.QUESTION_NUDGE,
        event=journal_context.NudgeQuestion(turn=ctx.turn),
        log=f"  silent_finish nudged: ended on a question at turn {ctx.turn}",
    )


def went_quiet(
    state: loop_state.LoopState,
    ctx: advice.TurnContext,
    resp: provider_types.ProviderResponse,
    *,
    cut: kinds.ReplyCut | None = None,
    setting: str = "",
) -> advice.Nudge | None:
    """Nudge an empty turn or a cut reply, up to the cap per streak.

    An empty turn that spent its whole output budget on reasoning gets the starved wording.

    Args:
        state: The execution's state.
        ctx: The turn's context, which carries the cap.
        resp: The response, which holds no complete tool call.
        cut: What cut the response off; None for an empty turn, a starved one included.
        setting: The config key that sets the route's output cap; "" without one.

    Returns:
        The nudge, or None once the cap is spent and the run ends.
    """
    cap = ctx.went_quiet_max_nudges
    quiet = state.quiet
    used = quiet.went_quiet_nudges_used + quiet.cut_nudges_used
    if used >= cap:
        return None
    starved = cut is None and provider_call.reasoning_starvation(resp) is not None
    if cut is not None:
        quiet.cut_nudges_used += 1
        text = nudges.reply_cut_nudge(
            cut, text_kept=bool((resp.text or "").strip()), cut_call=resp.cut_call
        )
    else:
        quiet.went_quiet_nudges_used += 1
        text = (
            nudges.reasoning_starved_nudge(resp.output_tokens)
            if starved
            else nudges.WENT_QUIET_NUDGE
        )
    ended_by = "output_cap" if starved else cut
    return advice.Nudge(
        text,
        event=journal_context.NudgeWentQuiet(
            turn=ctx.turn,
            nudges_used=used + 1,
            nudges_max=cap,
            output_tokens=resp.output_tokens,
            starved=starved,
            cut=ended_by,
            setting=setting if ended_by == "output_cap" else "",
        ),
    )


def handle_no_tool_use(
    wf: loop.Harness,
    resp: provider_types.ProviderResponse,
    assistant: loop_conversation.AssistantMessage,
    conversation: loop_conversation.Conversation,
    state: loop_state.LoopState,
    ctx: advice.TurnContext,
) -> loop_snapshot.SessionResult | None:
    """Handle a turn with no complete tool call: a complete reply with text is a silent finish.

    A silent finish passes the gates a finish_session would; an empty turn and a reply that
    was cut off are nudged up to a cap and never read as success.

    Args:
        wf: The harness driving the execution.
        resp: The model's response.
        assistant: The turn as it entered the conversation.
        conversation: The conversation so far.
        state: The execution's state.
        ctx: This turn's context.

    Returns:
        The end, or None to go on after a nudge.
    """
    text = resp.text.strip() if resp.text else ""
    cut = provider_types.cut_by(resp.stop_reason)
    if not text or cut is not None:
        if cut is None:
            state.quiet.cut_texts.clear()
        elif text:
            state.quiet.cut_texts.append(text)
        return handle_went_quiet(wf, resp, conversation, state, ctx)
    # The cut replies directly before this one hold the first parts of its text.
    whole = "\n\n".join((*state.quiet.cut_texts, text))
    state.quiet.end_streak()
    turn = loop_state.TurnState(number=ctx.turn, resp=resp, assistant=assistant)
    return handle_silent_finish(wf, whole, conversation, state, turn, ctx)


def handle_silent_finish(
    wf: loop.Harness,
    text: str,
    conversation: loop_conversation.Conversation,
    state: loop_state.LoopState,
    turn: loop_state.TurnState,
    ctx: advice.TurnContext,
) -> loop_snapshot.SessionResult | None:
    """Run a prose turn through the end gates as an implicit finish.

    Args:
        wf: The harness driving the execution.
        text: The turn's prose, after that of the cut replies directly before it.
        conversation: The conversation the gates' notices enter.
        state: The execution's state.
        turn: This turn's state.
        ctx: This turn's context.

    Returns:
        The silent-finish end, or None when a gate sent the worker back to work.
    """
    if (stall := silent_no_work(state, ctx)) is not None:
        loop_advice.tell(wf, conversation, stall)
        return None
    aborted = loop_advice.end_gates(
        wf, state, turn, ctx, ending="silent_finish", gates=finish_gates.SILENT_END_GATES
    )
    # A prose turn has no tool results, so the gates' notices go to the conversation.
    for item in turn.tool_results:
        if isinstance(item, loop_conversation.Notice):
            conversation.notice(item.text, outputs=item.outputs)
    if aborted is not None or turn.end_returned:
        return aborted
    if (asked := question_in_prose(state, ctx, text)) is not None:
        loop_advice.tell(wf, conversation, asked)
        return None
    summary = text if wf.mode == "ask" else task_text.clip_title(text, 1000)
    if loop_finish.handover(wf, state, turn, conversation, summary):
        return None
    # A standing goal re-enters, else an interactive run parks for a steer; ask mode ends.
    cont = loop_steer.quiet_continuation(
        wf, conversation, state, turn=turn.number, reason="silent_finish"
    )
    if cont is not None:
        return None if isinstance(cont, loop_state.NextTurn) else cont
    # In ask mode the prose is the answer, so the end reads "answered".
    reason: loop_snapshot.SessionEndReason = "answered" if wf.mode == "ask" else "silent_finish"
    if wf.mode == "ask":
        loop_resume.save_resume_snapshot(
            wf, state, conversation.to_wire(snapshot=True), next_turn=turn.number + 1
        )
        wf.log(f"  ask answered at turn {turn.number}")
    else:
        wf.log(f"LOOP: silent_finish at turn {turn.number} - agent emitted text but no tool_use")
    # Run and plan ground on the verify state as finish_session does; ask keeps the answer.
    return loop_finish.finish(
        wf,
        state,
        loop_snapshot.End(
            reason,
            summary,
            list_open_tasks=True,
            completed=True,
            verdict="grounded" if reason == "silent_finish" else "passed",
        ),
        turn=turn.number,
    )


def handle_went_quiet(
    wf: loop.Harness,
    resp: provider_types.ProviderResponse,
    conversation: loop_conversation.Conversation,
    state: loop_state.LoopState,
    ctx: advice.TurnContext,
) -> loop_snapshot.SessionResult | None:
    """Nudge an empty turn or a cut reply up to the per-streak cap, then end the execution.

    An empty assistant message leaves the conversation first: providers reject an
    assistant message with no content. The text of a cut reply stays as it was written.

    Args:
        wf: The harness driving the execution.
        resp: The model's response.
        conversation: The conversation so far.
        state: The execution's state.
        ctx: This turn's context.

    Returns:
        The end, or None to go on after a nudge.
    """
    turn = ctx.turn
    setting = wf.parts.call.output_cap_setting
    reasoning_chars = provider_call.reasoning_starvation(resp)
    cut = provider_types.cut_by(resp.stop_reason) if reasoning_chars is None else None
    if reasoning_chars is not None:
        wf.log(
            f"LOOP: reasoning_starvation at turn {turn}: the reply ended on the output cap after"
            f" {resp.output_tokens} output tokens, with no text and no tool call."
            + (f" {setting} sets the cap." if setting else "")
        )
        wf.emit(
            journal_model.ModelReasoningStarvation(
                turn=turn,
                reasoning_chars=reasoning_chars,
                output_tokens=resp.output_tokens,
                stop_reason=resp.stop_reason,
            )
        )
    # A subscription plan is metered in points, so it says "spent", not "billed".
    plan_metered = wf.budget is not None and wf.budget.snapshot().plan_latest is not None
    spent_word = "spent" if plan_metered else "billed"
    billed = (
        f" ({resp.output_tokens} output tokens {spent_word} on it: reasoning that never"
        " surfaced, or a tool call the provider dropped)"
        if resp.output_tokens > 0 and reasoning_chars is None
        else ""
    )
    if cut is None:
        end = loop_snapshot.End("went_quiet", "(agent emitted no text and no tool_use)")
        wf.log(f"LOOP: went_quiet at turn {turn} - agent emitted no text and no tool_use{billed}")
    else:
        words = kinds.REPLY_CUT_WORDS[cut]
        end = loop_snapshot.End(
            "reply_cut", f"(the model's reply {words} with no complete tool call)"
        )
        wf.log(
            f"LOOP: reply_cut at turn {turn}: the reply {words} after {resp.output_tokens}"
            " output tokens, with no complete tool call"
        )
    # Every path below calls again or snapshots, and a provider rejects the empty turn.
    conversation.pop_quiet_assistant()
    if (nudge := went_quiet(state, ctx, resp, cut=cut, setting=setting)) is not None:
        loop_advice.tell(wf, conversation, nudge)
        return None
    cont = loop_steer.quiet_continuation(wf, conversation, state, turn=turn, reason=end.reason)
    if cont is not None:
        return None if isinstance(cont, loop_state.NextTurn) else cont
    return loop_finish.finish(wf, state, end, turn=turn)
