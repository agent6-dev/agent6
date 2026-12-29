"""Drive the turns of a fresh or resumed execution."""

from __future__ import annotations

import dataclasses
import itertools
from typing import TYPE_CHECKING, Any

from agent6 import budget, kinds
from agent6.harness import (
    advice,
    agents_md,
    guards,
    loop_advice,
    loop_conversation,
    loop_finish,
    loop_opening,
    loop_prepare,
    loop_resume,
    loop_snapshot,
    loop_state,
    loop_steer,
    loop_tools,
    nudges,
    provider_call,
    quiet_turns,
)
from agent6.harness.compaction import strategy
from agent6.harness.compaction import window as compaction_window
from agent6.harness.prompt import blocks as prompt_blocks
from agent6.harness.review import gate as review_gate
from agent6.harness.review import history as review_history
from agent6.providers import provider_calls, provider_types
from agent6.sessions import journal_context, journal_model
from agent6.tools import tool_errors, waits

if TYPE_CHECKING:
    from agent6.harness import loop


# Consecutive quiet turns after which a metric run drops the worker's output cap.
STARVATION_BACKOFF_AFTER_QUIETS = 2


def drive_loop(  # noqa: PLR0911, PLR0912
    harness: loop.Harness,
    *,
    system: str | prompt_blocks.PromptInputs,
    conversation: loop_conversation.Conversation,
    tool_calls: int,
    start_turn: int,
    root_task_id: str | None,
    original_task: str,
    operator_task: str = "",
    resume_from: loop_snapshot.SessionSnapshot | None = None,
) -> loop_snapshot.SessionResult:
    """Drive the turns of one execution until a phase ends it.

    The tool phases share one `TurnState` per turn.
    A phase returning a `SessionResult` ends the execution.

    Args:
        harness: The execution's harness.
        system: A contract's system prompt, sent as it is, or what a worker's is rendered from
            before every request.
        conversation: The conversation so far.
        tool_calls: Tool calls already made in earlier executions.
        start_turn: The first turn of this execution.
        root_task_id: The root task the graph's nodes attach under.
        original_task: The task verbatim; the review panel grounds on it.
        operator_task: The operator's words before composition; "" when the same.
        resume_from: The snapshot a resumed execution restores; None for a fresh run.

    Returns:
        How the execution ended.
    """
    state = loop_state.LoopState(
        original_task=original_task,
        execution_id=harness.execution_id,
        review_panels=review_history.load_panels(harness.events.path) if harness.events else (),
        operator_task=operator_task,
        tool_calls=tool_calls,
        root_task_id=root_task_id,
        observed=None if isinstance(system, str) else system.observed,
        agents_md=agents_md.Given(
            dict.fromkeys(
                () if isinstance(system, str) else system.repo.agents_md_files,
                agents_md.NO_CARRIER,
            )
        ),
    )
    loop_resume.seed_carryover(harness, state, conversation, resume_from)
    if resume_from is None:
        aborted = start_fresh(harness, state, conversation, start_turn=start_turn)
        if aborted is not None:
            return aborted
    # The allowance is this execution's: a resumed one re-arms it (-1 is unbounded).
    for turn in (
        range(start_turn, start_turn + harness.max_turns)
        if harness.max_turns >= 0
        else itertools.count(start_turn)
    ):
        harness.turns_reached = turn
        if turn == start_turn and harness.contract is None:
            opened = loop_steer.execution_opening(
                harness, conversation, turn, state, resuming=resume_from is not None
            )
            if opened is not None:
                return opened
        loop_steer.take_turn_requests(harness, state, conversation)
        tools = turn_rules(harness, state, system)
        ctx = loop_advice.turn_context(harness, state, turn=turn, execution_start=start_turn)
        got = turn_provider_call(
            harness,
            conversation,
            tools,
            state,
            turn=turn,
            ctx=ctx,
        )
        if isinstance(got, loop_snapshot.SessionResult):
            return got
        if isinstance(got, loop_state.NextTurn):
            continue
        # The response's blocks enter the history verbatim, so tool_use ids round-trip.
        assistant = conversation.assistant(got.raw.get("content") or [])
        if (ended := contract_turn(harness, state, got, assistant, turn=turn)) is not None:
            return ended
        if not state.skip_remaining_compaction and isinstance(
            harness.parts.compactor, strategy.IdleStrategy
        ):
            state.idle_deadline = harness.parts.compactor.idle(
                loop_prepare.compaction_context(harness, conversation, state, tools),
                harness.calls.request_started,
            )
        if not assistant.tool_uses:
            with waits.bind(state.idle_deadline):
                result = quiet_turns.handle_no_tool_use(
                    harness, got, assistant, conversation, state, ctx
                )
            if result is not None:
                return result
            # A prose-only turn also reaches the snapshot and the operator boundary.
            loop_resume.save_resume_snapshot(
                harness, state, conversation.to_wire(snapshot=True), next_turn=turn + 1
            )
            outcome = loop_steer.operator_boundary(harness, conversation, turn, state)
            if outcome is not None:
                return outcome
            continue
        turn_state = loop_state.TurnState(number=turn, resp=got, assistant=assistant)
        # The marker outlives a death mid-dispatch, so a resume never runs these calls again.
        loop_resume.mark_turn(harness, state, turn_state)
        try:
            with waits.bind(state.idle_deadline):
                result = loop_tools.turn_dispatch_tools(harness, state, turn_state, ctx)
        except tool_errors.DispatchStoppedError:
            _publish_task_changes(harness, turn_state)
            loop_snapshot.complete_interrupted_turn(
                conversation, assistant.tool_uses, turn_state.tool_results
            )
            loop_resume.save_resume_snapshot(
                harness, state, conversation.to_wire(snapshot=True), next_turn=turn + 1
            )
            return loop_steer.finish_stop(harness, turn, state)
        if result is not None:
            return result
        _publish_task_changes(harness, turn_state)
        if (result := loop_tools.turn_after_tools(harness, state, turn_state, ctx)) is not None:
            return result
        _take_results(harness, state, turn_state, conversation)
        result = loop_finish.turn_stop_checks(harness, state, turn_state, conversation)
        if result is not None:
            return result
        outcome = loop_steer.operator_boundary(harness, conversation, turn, state)
        if outcome is not None:
            return outcome

    harness.log(f"LOOP: max_turns={harness.max_turns} reached")
    return loop_finish.finish(
        harness,
        state,
        loop_snapshot.End(
            "max_turns",
            f"max_turns={harness.max_turns} reached without finish_session",
        ),
        turn=harness.turns_reached,
    )


def _take_results(
    harness: loop.Harness,
    state: loop_state.LoopState,
    turn: loop_state.TurnState,
    conversation: loop_conversation.Conversation,
) -> None:
    """Put the turn's results in the conversation and save it.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        turn: The turn whose tools ran; one whose reply was cut off after them gets a notice.
        conversation: The conversation ending in the turn's reply.
    """
    if (cut := provider_types.cut_by(turn.resp.stop_reason)) is not None:
        # The complete calls ran, so no text waits for the next reply.
        notice = nudges.reply_cut_nudge(cut, text_kept=False, cut_call=turn.resp.cut_call)
        turn.tool_results.append(loop_conversation.Notice(notice))
    conversation.results(turn.tool_results)
    # Snapshot, then clear the marker: a stale marker is cleared, never missed.
    loop_resume.save_resume_snapshot(
        harness, state, conversation.to_wire(snapshot=True), next_turn=turn.number + 1
    )
    if harness.resume_state_path is not None:
        loop_snapshot.clear_turn_marker(
            harness.resume_state_path.parent / loop_snapshot.TURN_IN_FLIGHT_NAME
        )


def _publish_task_changes(harness: loop.Harness, turn: loop_state.TurnState) -> None:
    """Publish one graph snapshot for all mutations completed before dispatch ended."""
    if turn.dag_mutated:
        loop_opening.emit_graph_snapshot(harness)


def turn_rules(
    harness: loop.Harness, state: loop_state.LoopState, system: str | prompt_blocks.PromptInputs
) -> list[provider_types.ToolDefinition]:
    """Build the system prompt and the tool list of the turn's request from the rules in force.

    A pick of the driver, a denial, the gate and the metric can each change them between two
    requests. The command policy is read once here, because another process can change it at any
    time: the command tools and the texts on commands come and go in one request.

    Args:
        harness: The execution's harness.
        state: The execution's state, whose `system` every reader of the turn takes.
        system: A contract's system prompt, sent as it is, or what a worker's is rendered from.

    Returns:
        The tools offered this turn.
    """
    state.command_policy = harness.dispatcher.command_policy()
    state.system = (
        system
        if isinstance(system, str)
        else loop_opening.render_prompt(
            harness, system, policy=state.command_policy, metric_denied=state.metric.denied
        )
    )
    return loop_prepare.turn_tools(harness, state)


def start_fresh(
    harness: loop.Harness,
    state: loop_state.LoopState,
    conversation: loop_conversation.Conversation,
    *,
    start_turn: int,
) -> loop_snapshot.SessionResult | None:
    """Open a fresh execution: the worker's baseline, the stagnation window, the review target.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        conversation: The conversation the baseline's notices enter.
        start_turn: The first turn.

    Returns:
        The end when the operator's verify command cannot execute, else None.
    """
    # A run that opens with a ranked dispatch leaves the baseline to its children.
    if harness.contract is None and not harness.opening:
        try:
            for notice in harness.parts.gate.start_baseline(state):
                conversation.notice(notice.text, outputs=notice.outputs)
        except tool_errors.OperatorCommandUnexecutableError as exc:
            return loop_finish.unexecutable_abort(harness, exc, turn=start_turn, state=state)
    # The start gate is the harness's time: the stagnation window opens at the first turn.
    state.stagnation = guards.StagnationGuard(wait_at_start=harness.dispatcher.operator_wait_s)
    if harness.review_target is not None:
        review = review_gate.PreparedReview(state.original_task, harness.review_target)
        if notice := harness.review_gate.target_notice(state, review):
            conversation.notice(notice)
    return None


def _send_worker_request(
    harness: loop.Harness,
    conversation: loop_conversation.Conversation,
    tools: list[provider_types.ToolDefinition],
    state: loop_state.LoopState,
    turn: int,
) -> provider_types.ProviderResponse:
    """Send the prepared request and allow one shorter replacement on the same turn.

    Args:
        harness: The execution's harness.
        conversation: The canonical history, including any recovered media refusals.
        tools: This turn's tool list.
        state: This execution's loop state, which holds this turn's system prompt.
        turn: The turn to resume if the new call is interrupted.

    Returns:
        The worker's response.

    Raises:
        RequestTooLongError: No shorter request was possible or the provider refused it too.
    """

    def _logical_call(messages: list[dict[str, Any]]) -> provider_types.ProviderResponse:
        # One identity per logical call: its attempts share it, a media-free retry is a
        # new call, and the turn's tool rows name the call that returned.
        binding = harness.contract.review_binding if harness.contract is not None else None
        state.call_context = kinds.CallContext(
            execution_id=harness.execution_id,
            panel_id=binding.panel_id if binding else None,
            reviewer_index=binding.reviewer_index if binding else None,
        )
        return harness.parts.caller.call(
            state.system,
            messages,
            tools,
            worker_max_tokens(harness, state),
            initiator=conversation.initiator,
            call_context=state.call_context,
            compaction=(
                harness.parts.compactor.clearing(
                    loop_prepare.compaction_context(harness, conversation, state, tools)
                )
                if not state.skip_remaining_compaction
                and isinstance(harness.parts.compactor, strategy.ClearingStrategy)
                else None
            ),
            web_search=harness.parts.web_search,
        )

    compacted = False
    while True:
        try:
            return provider_call.call_with_media_recovery(
                _logical_call,
                conversation,
                provider_call.MediaRecovery(
                    harness.parts.media_input,
                    harness.media_rejections.setdefault(harness.parts.media_input.route, set()),
                    append_only=harness.parts.compaction.endpoint.writes_summary,
                ),
                # The one provider that keeps a session, Claude Code, marks the texts no user wrote.
                origins=harness.parts.compaction.endpoint.keeps_session,
                emit=harness.emit,
                changed=lambda: loop_resume.save_resume_snapshot(
                    harness,
                    state,
                    conversation.to_wire(snapshot=True),
                    next_turn=turn,
                ),
            )
        except provider_types.RequestTooLongError as exc:
            if harness.contract is not None or not isinstance(
                harness.parts.compactor, strategy.TooLongStrategy
            ):
                raise
            context = loop_prepare.compaction_context(harness, conversation, state, tools)
            harness.emit(
                journal_context.CompactTooLong(
                    error=str(exc), compacted=compacted, sizing=context.sizing()
                )
            )
            if compacted:
                raise
            before = compaction_window.context_chars(conversation)
            compacted = harness.parts.compactor.too_long(context)
            if compacted:
                state.skip_remaining_compaction = True
                loop_prepare.maybe_surface_current_task(harness, conversation, state, replay=True)
                conversation.roll_cache_marks()
                loop_resume.save_resume_snapshot(
                    harness, state, conversation.to_wire(snapshot=True), next_turn=turn
                )
            context.check_stop()
            context.check_budget()
            if not compacted or compaction_window.context_chars(conversation) >= before:
                raise


def _measure_prompt(
    harness: loop.Harness,
    conversation: loop_conversation.Conversation,
    tools: list[provider_types.ToolDefinition],
    state: loop_state.LoopState,
    response: provider_types.ProviderResponse,
) -> compaction_window.MeasuredPrompt | None:
    """Return the provider's count of the request it just answered.

    Args:
        harness: The execution's harness.
        conversation: The history that was sent, before the reply enters it.
        tools: The tools that were offered.
        state: The execution's state, with the call's identity and the count before this one.
        response: The reply.

    Returns:
        The count, or None when the provider reports none.
    """
    tokens = journal_model.context_tokens(
        last_prompt_tokens=response.last_prompt_tokens,
        input_tokens=response.input_tokens,
        cache_read_tokens=response.cache_read_tokens,
        cache_write_tokens=response.cache_write_tokens,
    )
    if tokens <= 0:
        return None
    if response.last_prompt_tokens > 0:
        # The last of two requests held the reply to the first, which the history does not.
        before = compaction_window.measured_prompt(conversation, state.last_prompt)
        ratio = before.ratio if before is not None else None
    else:
        cleared = strategy.cleared_results(harness.parts.compactor)
        assert state.call_context is not None
        ratio = compaction_window.MeasuredRatio(
            chars=compaction_window.request_prefix_chars(state.system, tools)
            + compaction_window.context_chars(conversation)
            - compaction_window.tool_result_chars(conversation, cleared),
            tokens=tokens,
            model_call_id=state.call_context.model_call_id,
        )
    return compaction_window.MeasuredPrompt(tokens, conversation.messages, ratio)


def turn_provider_call(  # noqa: PLR0911
    harness: loop.Harness,
    conversation: loop_conversation.Conversation,
    tools: list[provider_types.ToolDefinition],
    state: loop_state.LoopState,
    *,
    turn: int,
    ctx: advice.TurnContext,
) -> loop_snapshot.SessionResult | loop_state.NextTurn | provider_types.ProviderResponse:
    """Make the turn's model call and classify a terminal error.

    Args:
        harness: The execution's harness.
        conversation: The canonical history, updated on a steer or a media refusal.
        tools: The tools offered this turn.
        state: The execution's state, which holds the turn's system prompt.
        turn: The current turn.
        ctx: The turn advice context.

    Returns:
        The response, the end of the execution, or `NEXT_TURN` when a mid-stream
        steer discarded the turn.
    """
    try:
        deadline, state.idle_deadline = state.idle_deadline, None
        if deadline is not None and deadline.result():
            state.focus.surfaced_task_id = None
        binding = harness.contract.review_binding if harness.contract is not None else None
        state.call_context = kinds.CallContext(
            execution_id=harness.execution_id,
            panel_id=binding.panel_id if binding else None,
            reviewer_index=binding.reviewer_index if binding else None,
        )
        prepared = loop_prepare.turn_pre_call(
            harness, conversation=conversation, state=state, ctx=ctx, tools=tools
        )
        if isinstance(prepared, loop_snapshot.SessionResult):
            return prepared
        if harness.budget is not None:
            # A child's settled spend stops the parent before its next call, not after it.
            harness.budget.check()
        response = _send_worker_request(harness, conversation, tools, state, turn)
        # A reply can beat the stream watchdog's first poll, even with a stop on disk.
        if harness.bridge.stop_now():
            return loop_steer.finish_stop(harness, turn, state, call="discarded")
        state.last_prompt = _measure_prompt(harness, conversation, tools, state, response)
        # A signed summary covers the request that produced this reply, not a future request.
        if (
            harness.parts.compaction.endpoint.writes_summary
            and not state.skip_remaining_compaction
            and not harness.bridge.clear_requested()
        ):
            assert harness.parts.compactor is not None
            summary_context = dataclasses.replace(
                loop_prepare.compaction_context(harness, conversation, state, tools),
                awaiting_reply=True,
            )
            state.skip_remaining_compaction = harness.parts.compactor.compact(summary_context)
            if state.skip_remaining_compaction:
                state.focus.surfaced_task_id = None
        return response
    except budget.BudgetExceededError as exc:
        harness.log(f"LOOP: budget exhausted at turn {turn}")
        return loop_finish.finish(
            harness,
            state,
            loop_snapshot.End("budget_exhausted", f"{exc} (at turn {turn})"),
            turn=turn,
        )
    except provider_types.ProviderAborted:
        return loop_steer.finish_stop(harness, turn, state, call="interrupted")
    except provider_types.ProviderInterrupted:
        # The watchdog ended the turn for a steer; the partial turn is discarded.
        harness.log(f"LOOP: steer requested mid-turn at turn {turn}")
        outcome = loop_steer.steer_outcome(
            harness, harness.steering.handle(conversation, turn, state), turn, state
        )
        if outcome is not None:
            return outcome
        return loop_state.NEXT_TURN  # "continue" or an injected instruction -> re-do the turn
    except provider_types.ProviderError as exc:
        if harness.contract is not None:
            harness.contract_diagnostics.append(f"provider: {exc}")
        hint = provider_call.provider_error_hint(exc.status_code, exc.provider)
        attempts = f" after {exc.attempts} attempts" if exc.attempts > 1 else ""
        # The upstream body lands in this one log line; the summary below stays short.
        harness.log(f"LOOP: provider error{attempts} at turn {turn}: {exc}{hint}")
        status = f" (HTTP {exc.status_code})" if exc.status_code else ""
        # A fatal error or a transport failure has no other reason to name.
        detail = f": {exc}" if exc.fatal or exc.status_code is None else ""
        summary = f"provider error{attempts} at turn {turn}{status}{detail}"
        period = "." if hint and not summary.endswith((".", "!", "?")) else ""
        return loop_finish.finish(
            harness,
            state,
            loop_snapshot.End("provider_error", summary + period + hint),
            turn=turn,
        )


def contract_turn(
    harness: loop.Harness,
    state: loop_state.LoopState,
    resp: provider_types.ProviderResponse,
    assistant: loop_conversation.AssistantMessage,
    *,
    turn: int,
) -> loop_snapshot.SessionResult | None:
    """End a bounded conversation on a response with no tool call, or at its turn limit.

    The response's text is the deliverable either way. A complete response with no tool call is
    an answer, on the last allowed turn too; one that was cut off is none, and its session ends
    at once. The tool calls of a response at the limit are not executed, and the completion
    record names them.

    Args:
        harness: The execution's harness.
        state: The execution's state.
        resp: The model's response.
        assistant: The turn as it entered the conversation.
        turn: The current turn.

    Returns:
        The end, or None when the turn's tool calls run or no contract drives the loop.
    """
    if harness.contract is None:
        return None
    harness.contract_response = resp
    text = (resp.text or "").strip()
    if not assistant.tool_uses and provider_types.cut_by(resp.stop_reason) is not None:
        harness.log(f"LOOP: reply_cut at turn {turn}")
        return loop_finish.finish(
            harness, state, loop_snapshot.End("reply_cut", text, checkpoint=False), turn=turn
        )
    if not assistant.tool_uses:
        harness.log(f"LOOP: answered at turn {turn}")
        return loop_finish.finish(
            harness,
            state,
            loop_snapshot.End("answered", text, completed=True, verdict="passed", checkpoint=False),
            turn=turn,
        )
    if turn >= harness.contract.max_turns:
        names = ", ".join(tu.name for tu in assistant.tool_uses)
        harness.contract_diagnostics.append(
            f"not executed, the turn limit {harness.contract.max_turns} was reached: {names}"
        )
        harness.log(f"LOOP: max_turns={harness.contract.max_turns} reached")
        return loop_finish.finish(
            harness, state, loop_snapshot.End("max_turns", text, checkpoint=False), turn=turn
        )
    return None


def worker_max_tokens(harness: loop.Harness, state: loop_state.LoopState) -> int:
    """Return the output cap for the worker's call.

    A maximum from the provider's model list is the cap of every turn. Without a listed one, a
    metric run lifts a smaller cap to `metric_task_max_tokens` so one turn can rewrite a hot
    function whole; two consecutive quiet turns drop it back, since a model that spends the whole
    budget on reasoning otherwise repeats the binge every nudge.

    Args:
        harness: The execution's harness.
        state: The execution's state; counts the quiet turns.

    Returns:
        The cap in tokens.
    """
    limit = provider_calls.max_output_tokens(harness.parts.caller.provider)
    if limit is not None and limit.listed:
        return limit.tokens
    base = harness.parts.call.per_call_max_tokens if limit is None else limit.tokens
    if (
        harness.metrics.active
        and state.quiet.went_quiet_nudges_used < STARVATION_BACKOFF_AFTER_QUIETS
    ):
        return max(base, harness.parts.call.metric_task_max_tokens)
    return base
