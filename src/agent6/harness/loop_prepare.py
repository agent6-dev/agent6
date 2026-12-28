"""Prepare the conversation and checkpoint it before the model call."""

from __future__ import annotations

import datetime
import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from agent6 import terminal
from agent6.graph import models
from agent6.harness import (
    advice,
    guards,
    loop_advice,
    loop_conversation,
    loop_finish,
    loop_opening,
    loop_resume,
    loop_snapshot,
    loop_state,
    loop_steer,
    nudges,
    toolset,
)
from agent6.harness.compaction import calls as compaction_calls
from agent6.harness.compaction import strategy
from agent6.harness.compaction import window as compaction_window
from agent6.harness.tasks import focus as dag_focus
from agent6.prompts import compaction as compaction_prompts
from agent6.prompts import notices
from agent6.prompts import review as review_prompts
from agent6.providers import provider_calls, provider_types
from agent6.sessions import budget_events, journal_context, journal_operator, journal_tools
from agent6.tools import schema

if TYPE_CHECKING:
    from agent6.harness import loop


def clear_context(
    harness: loop.Harness,
    state: loop_state.LoopState,
    context: strategy.Context,
    starting_task: str = "",
) -> bool:
    """Return whether the clear replaced history, giving operator commands priority."""
    if harness.bridge.take_clear():
        starting_task = ""
    elif not starting_task or context.compact_requested() is not None:
        return False
    if not isinstance(harness.parts.compactor, strategy.ClearContextStrategy):
        harness.emit(journal_context.CompactRefused(reason="this strategy does not support /clear"))
        return False
    entry = harness.parts.config.providers.get(harness.parts.media_input.route.provider)
    strict = False
    if entry is not None and entry.backend == "anthropic":
        match entry.extra_body:
            case {"thinking": {"block_binding": {"prefix_mismatch_behavior": "error"}}}:
                strict = True
            case _:
                pass
    current = state.focus.surfaced_task_id
    request = (
        dag_focus.clear_request(harness.curator.nodes(), current)
        if harness.curator and current
        else None
    )
    if not harness.parts.compactor.clear_context(
        context, strict=strict, starting_task=starting_task, request=request
    ):
        return False
    if starting_task:
        state.skip_remaining_compaction = True
    state.cold_start = None
    loop_steer.after_clear(harness, context.conversation, state)
    return True


def _put_launch_notices(
    harness: loop.Harness, conversation: loop_conversation.Conversation, ctx: advice.TurnContext
) -> None:
    """Put a child's launch notices: its siblings, then the commit its parent holds.

    Args:
        harness: The execution's harness.
        conversation: The conversation the notices enter.
        ctx: This turn's context.
    """
    if ctx.turn != ctx.execution_start:
        return
    for launched in (harness.sibling_notice, harness.saved_notice):
        if launched:
            conversation.notice(launched)


def turn_tools(
    harness: loop.Harness, state: loop_state.LoopState
) -> list[provider_types.ToolDefinition]:
    """Build the worker's tools from the current driver, the conversation's loads and the policy.

    Args:
        harness: The execution's harness.
        state: The conversation state, whose policy the turn's system prompt states too.

    Returns:
        The tools offered to the worker.
    """
    return toolset.tool_definitions(
        harness.dispatcher,
        mode=harness.mode,
        policy=state.command_policy,
        driver_config=harness.parts.config,
        mcp=state.mcp,
        fixed_tools=provider_calls.fixed_tools(harness.parts.provider),
    )


def turn_pre_call(
    harness: loop.Harness,
    *,
    conversation: loop_conversation.Conversation,
    state: loop_state.LoopState,
    ctx: advice.TurnContext,
    tools: list[provider_types.ToolDefinition],
) -> list[dict[str, Any]] | loop_snapshot.SessionResult:
    """Prepare the context for this turn's model call.

    Prepare notices and cache marks before compaction, then save the exact call history.

    Args:
        harness: The execution's harness.
        conversation: The conversation to prepare.
        state: The execution's state.
        ctx: This turn's context.
        tools: The tools the worker receives this turn, replaced in place after a clear.

    Returns:
        The wire the model call sends, or the parked end when plan.md cannot be read.
    """
    # The turn the `parallel` tool dispatches for, set before its calls run.
    harness.tool_turn = (conversation, state, ctx.turn)
    emit_budget(harness, ctx.turn)
    plan_on_disk = False
    starting_task = ""
    if harness.contract is None:
        plan_on_disk = maybe_inject_plan(harness, conversation, state, turn=ctx.turn)
        if isinstance(plan_on_disk, loop_snapshot.SessionResult):
            return plan_on_disk
        starting_task = turn_before_call(harness, conversation, state, ctx)
    endpoint = harness.parts.compaction.endpoint.writes_summary
    for call_id, reason in conversation.limit_attachments(append_only=endpoint):
        harness.emit(journal_tools.MediaRefused(provider_tool_call_id=call_id, reason=reason))
    if not endpoint:
        conversation.unsign(compaction_prompts.unsigned_summary_notice)
    conversation.roll_cache_marks()
    assert harness.parts.compactor is not None
    context = compaction_context(harness, conversation, state, tools)
    state.skip_remaining_compaction = False
    cleared = clear_context(harness, state, context, starting_task)
    cold = state.cold_start is not None
    local_cold = cold and not endpoint
    before = compaction_window.context_chars(conversation) if cold else 0
    action = loop_resume.apply_cold_start(harness, state, context) if cold else None
    restarted = cleared or action in ("summarize", "truncate")
    if action is not None and not restarted:
        # A step that keeps the conversation is counted before the ordinary checks.
        loop_resume.report_cold_start(
            harness, state, action, before - compaction_window.context_chars(conversation)
        )
    # An endpoint summary covers a request already sent, so it follows the reply instead.
    if not endpoint and not cleared and action in (None, "resend", "drop"):
        restarted = harness.parts.compactor.compact(context)
    # A request can arrive while a summary writer is running.
    cleared = cleared or (context.clear_requested() and clear_context(harness, state, context))
    if cleared:
        tools[:] = turn_tools(harness, state)
        context = compaction_context(harness, conversation, state, tools)
    restarted = restarted or cleared
    if restarted and harness.contract is None:
        maybe_surface_current_task(harness, conversation, state, replay=True, cleared=cleared)
    if local_cold and harness.contract is None:
        # The operator can edit plan.md while the helper is running, including on a resend.
        plan = maybe_inject_plan(
            harness, conversation, state, turn=ctx.turn, restarted=restarted, required=plan_on_disk
        )
        if isinstance(plan, loop_snapshot.SessionResult):
            return plan
    if action is not None and state.cold_start is not None:
        # A cold restart is counted with the notices the worker receives.
        loop_resume.report_cold_start(
            harness, state, action, before - compaction_window.context_chars(conversation)
        )
    _put_launch_notices(harness, conversation, ctx)
    meter = compaction_window.context_meter(
        conversation,
        window=harness.parts.context_window,
        prefix_chars=context.prefix_chars,
        last=state.last_prompt,
    )
    show_run_state(harness, conversation, state, ctx, meter)
    # On a warm continuation a second roll would drop the previous call's cache mark.
    if local_cold or restarted or harness.contract is not None:
        conversation.roll_cache_marks()
    # The one numbered-checkpoint writer: the state this turn's model call consumes.
    loop_resume.save_resume_snapshot(
        harness,
        state,
        conversation.to_wire(snapshot=True),
        next_turn=ctx.turn,
        write_checkpoint=True,
    )
    return conversation.to_wire()


def maybe_inject_plan(
    harness: loop.Harness,
    conversation: loop_conversation.Conversation,
    state: loop_state.LoopState,
    *,
    turn: int,
    restarted: bool = False,
    required: bool = False,
) -> bool | loop_snapshot.SessionResult:
    """Show the planner the plan.md on disk when it changed.

    The file is the plan and `agent6 plan edit` writes the operator's answers to it between
    executions; an unreadable file parks the execution rather than run on stale direction.

    Args:
        harness: The execution's harness.
        conversation: The conversation the plan enters.
        state: The execution to park if the file is unreadable.
        turn: The current turn.
        restarted: Replace the retained plan notice instead of appending another.
        required: The file was readable before compaction.

    Returns:
        Whether the plan was read from disk, or the parked end on failure.
    """
    if harness.mode != "plan" or harness.plan_output_path is None:
        return False
    try:
        text = harness.plan_output_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        if isinstance(exc, FileNotFoundError) and not required:
            return False
        session_id = harness.session_id or "ID"
        remedy = f"plan.md unreadable: {exc}; fix it and `agent6 resume {session_id}`"
        harness.log(f"LOOP: {remedy}")
        harness.emit(
            journal_context.PlanReadFailed(path=str(harness.plan_output_path), error=str(exc))
        )
        return loop_finish.finish(
            harness,
            state,
            loop_snapshot.End("plan_unreadable", remedy, checkpoint=False),
            turn=turn,
        )
    notice = f"{nudges.PLAN_ON_DISK_HEADER}\n\n{text}"
    if conversation.show_plan(notice, restarted=restarted):
        harness.log(f"  plan re-read from disk: {len(text)} chars")
        harness.emit(
            journal_context.PlanReread(
                path=str(harness.plan_output_path),
                bytes=len(text.encode("utf-8")),
            )
        )
    return True


def show_run_state(
    harness: loop.Harness,
    conversation: loop_conversation.Conversation,
    state: loop_state.LoopState,
    ctx: advice.TurnContext,
    meter: nudges.ContextMeter | None = None,
) -> None:
    """Apply command stops, then show the worker its budget line, and its queue when it changed.

    The history holds the last queue shown, so a queue a restart replaced shows again.
    A reviewer reads its reply count on every request instead of both.

    Args:
        harness: The execution's harness.
        conversation: The conversation the line enters.
        state: The execution's state, which holds when its first turn began.
        ctx: This turn's context.
        meter: The worker's context reading, when available.
    """
    stopped: set[str] = set()
    for command in harness.dispatcher.stop_requested_commands():
        if command.state == "stop failed":
            detail = terminal.line_preview(command.detail)
            message = f"Stop failed for background command {command.id}: {detail}"
            harness.steering.tell_operator(message)
        else:
            stopped.add(command.id)
            message = f"The operator stopped background command {command.id}."
        conversation.notice(notices.render(notices.Topic.TOOL, message))
    # The queue's count can itself observe an end.
    commands = (
        harness.dispatcher.running_commands()
        if harness.mode == "run" and harness.contract is None
        else 0
    )
    for end in harness.dispatcher.take_command_ends():
        if end.background_id in stopped:
            continue
        outcome = end.state if end.state != "exited" else f"exited with code {end.exit_code}"
        message = f"Background command {end.background_id} {outcome}."
        conversation.notice(notices.render(notices.Topic.TOOL, message))
    if harness.contract is not None:
        conversation.notice(
            review_prompts.reply_notice(
                ctx.turn,
                harness.contract.max_turns,
                panel=harness.contract.review_binding is not None,
            ),
            origin="reply_count",
        )
        return
    conversation.notice(
        nudges.budget_line(
            harness.budget.snapshot() if harness.budget is not None else None,
            today=datetime.date.today(),
            turn=ctx.turn - ctx.execution_start + 1,
            max_turns=harness.max_turns,
            elapsed_s=state.stagnation.elapsed_s(),
            context=meter,
        )
    )
    if harness.mode == "run":
        running = harness.children.running() if harness.children is not None else 0
        waiting = harness.children.queued() if harness.children is not None else 0
        nodes = harness.curator.nodes().values() if harness.curator is not None else ()
        awaiting = sum(node.awaiting_mark for node in nodes)
        queued = sum(
            node.status == "pending"
            and not node.held_by
            and not node.awaiting_mark
            and models.queued_by_operator(node)
            for node in nodes
        )
        previous = conversation.latest_notice(notices.Topic.QUEUE)
        queue = notices.render(
            notices.Topic.QUEUE,
            f"running children={running}; queued children={waiting};"
            f" running background commands={commands};"
            f" operator-queued tasks={queued}; awaiting mark={awaiting}",
        )
        if (running or waiting or commands or queued or awaiting or previous) and queue != previous:
            conversation.notice(queue)


def turn_before_call(
    harness: loop.Harness,
    conversation: loop_conversation.Conversation,
    state: loop_state.LoopState,
    ctx: advice.TurnContext,
) -> str:
    """Add the focus banner, then the before-call advice.

    The advice comes last so a finish directive follows the focus banner.

    Args:
        harness: The execution's harness.
        conversation: The conversation the notices enter.
        state: The execution's state.
        ctx: This turn's context.

    Returns:
        The task id requesting a clear, or an empty string.
    """
    starting_task = maybe_surface_current_task(
        harness, conversation, state, first=ctx.turn == ctx.execution_start
    )
    for advisor in guards.BEFORE_CALL:
        loop_advice.tell(harness, conversation, advisor(state, ctx))
    return starting_task


def maybe_surface_current_task(
    harness: loop.Harness,
    conversation: loop_conversation.Conversation,
    state: loop_state.LoopState,
    *,
    first: bool = False,
    replay: bool = False,
    cleared: bool = False,
) -> str:
    """Keep the worker on one task: advance the cursor and post the focus banner.

    The current task is the cursor while it points at an open subtask, else the first
    open subtask whose dependencies passed; the banner posts when the focus changes.
    Run mode only; a curator write that fails logs and continues.

    Args:
        harness: The execution's harness.
        conversation: The conversation the banner enters.
        state: The execution's state; remembers the surfaced task.
        first: The first call of a run or resume.
        replay: Restore a missing banner after a restart within the same turn.
        cleared: A clear keeps a newly posted banner as unread input.

    Returns:
        The task id requesting a clear, or an empty string.
    """
    if harness.mode != "run" or harness.curator is None:
        return ""
    cursor = harness.curator.cursor()
    nodes = harness.curator.nodes()
    current_id = dag_focus.current_task_id(nodes, cursor)
    clear = (
        not replay
        and state.root_task_id
        and dag_focus.clear_at_start(
            harness.parts.config.compaction.clear_at_task_start,
            nodes,
            state.root_task_id,
            current_id,
            state.started_tasks,
            first=first,
        )
    )
    if current_id is None:
        state.focus.clear()
        return ""  # nothing decomposed yet, or the frontier is empty
    if cursor != current_id:
        loop_opening.move_cursor(harness, current_id)
    node = nodes[current_id]
    if not replay:
        interval = harness.parts.driver.task_stuck_notice_after_turns
        loop_advice.tell(
            harness, conversation, guards.stuck_on_task(state, current_id, node, nodes, interval)
        )
        if current_id == state.focus.surfaced_task_id:
            return ""
    banner = dag_focus.current_task_banner(
        current_id, node, decompose=harness.parts.driver.decompose
    )
    if cleared and current_id == state.focus.surfaced_task_id:
        if conversation.latest_notice(notices.Topic.FOCUS) != banner:
            conversation.notice(banner)
        return ""
    if node.status == "pending":
        loop_opening.mark_in_progress(harness, current_id)
    conversation.notice(banner)
    state.focus.surfaced_task_id = current_id
    harness.log(f"LOOP: surfaced current task {current_id}")
    harness.emit(journal_operator.TaskSurfaced(task_id=current_id))
    # The cursor and status writes above bypass dispatch, which emits graph.update.
    loop_opening.emit_graph_snapshot(harness)
    return current_id if clear else ""


def compaction_context(
    harness: loop.Harness,
    conversation: loop_conversation.Conversation,
    state: loop_state.LoopState,
    tools: list[provider_types.ToolDefinition],
) -> strategy.Context:
    """Bind the strategy's services to this turn.

    Args:
        harness: The execution's harness.
        conversation: The history prepared for the worker.
        state: The run's task, pins and call identity.
        tools: This turn's tool list.

    Returns:
        The context for one strategy call, with the limits that the last request's count gives.
    """
    measured = compaction_window.measured_prompt(conversation, state.last_prompt)
    calls = compaction_calls.Calls(
        harness.parts.provider,
        harness.parts.caller,
        harness.parts.compaction,
        conversation,
        state.system,
        tools,
        harness.parts.call.temperature,
        state.execution_id,
        state.call_context,
        harness.budget.check if harness.budget is not None else lambda: None,
        harness.bridge.stop_now,
        harness.bridge.should_interrupt,
    )

    def notice(
        operator_messages: Sequence[str] = (),
        *,
        task: str = "",
        kept: Sequence[loop_conversation.Message] = (),
        summary: str = "",
        truncated: bool = False,
        endpoint: bool = False,
    ) -> str:
        stated = [
            item.text
            for message in kept
            if isinstance(message, loop_conversation.UserMessage)
            for item in message.items
            if isinstance(item, loop_conversation.Notice)
        ]

        def unstated(fact: str) -> str:
            # A resume states these before its first request; a kept copy is enough.
            return "" if any(fact in text for text in stated) else fact

        return compaction_prompts.context_restart_notice(
            harness.mode,
            task=task,
            summary=summary,
            endpoint_task=state.original_task if endpoint else None,
            truncated=truncated,
            operator_messages=operator_messages,
            session_id=harness.session_id
            if any(t.name == schema.ReadSessionInput.TOOL_NAME for t in tools)
            else "",
            pins=state.pins,
            dag_available=harness.dispatcher.dag_available,
            verification=unstated(loop_opening.verify_fact(harness, state)),
            metric=unstated(harness.metrics.notice() if harness.metrics.revision else ""),
        )

    return strategy.Context(
        execution_id=state.execution_id,
        store=harness.output_store,
        conversation=conversation,
        settings=harness.parts.compaction.in_force(
            measured.ratio if measured is not None else None
        ),
        prefix_chars=compaction_window.request_prefix_chars(state.system, tools),
        task=loop_conversation.Notice(
            state.original_task, harness.task_source, (state.original_task,)
        ),
        pins=state.pins,
        restart_notice=notice,
        endpoint_notice=lambda: notice(endpoint=True),
        call_worker=calls.call_worker,
        call_endpoint=calls.call_endpoint,
        call_helper=calls.call_helper,
        check_stop=calls.check_stop,
        check_budget=calls.check_budget,
        compact_requested=harness.bridge.compact_requested,
        compact_clear=harness.bridge.compact_clear,
        clear_requested=harness.bridge.clear_requested,
        curator=harness.curator
        if harness.curator is not None and harness.parts.driver.task_checkoff
        else None,
        root_task_id=state.root_task_id,
        log=harness.log,
        emit=harness.emit,
        emit_graph_snapshot=functools.partial(loop_opening.emit_graph_snapshot, harness),
        measured=measured,
        cleared=strategy.cleared_results(harness.parts.compactor),
    )


def emit_budget(harness: loop.Harness, turn: int) -> None:
    """Emit the per-turn usage heartbeat that tells a long model call from a stall.

    Args:
        harness: The execution's harness.
        turn: The turn about to call.
    """
    if harness.budget is not None:
        harness.emit(budget_events.budget_turn(harness.budget, turn))
