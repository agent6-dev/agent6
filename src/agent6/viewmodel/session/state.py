# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Fold a session's events into a `SessionState`.

The fold does no I/O: `apply_event` returns a new frozen state, so an unchanged
identity means nothing changed.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Callable, Iterable
from typing import Any, get_args

from agent6 import json_shape, terminal
from agent6.graph import models, order
from agent6.sessions import (
    journal,
    journal_context,
    journal_gates,
    journal_model,
    journal_operator,
    journal_tools,
    layout,
    process,
)
from agent6.viewmodel import events, format, log_line, review
from agent6.viewmodel.session import core as session_core
from agent6.viewmodel.session import records as state_types
from agent6.viewmodel.session import status


def initial_state() -> state_types.SessionState:
    """Return the state before any event."""
    return state_types.SessionState()


_MAX_TOOL_HISTORY = 50
_MAX_DIFF_HISTORY = 30
# The inline log widget caps to this so it stays a gapless window.
MAX_LOG_TAIL = 400
# Only the tail of an in-flight stream travels; the transcript keeps the full turn.
_STREAM_TAIL = 6000

# Live-view only: a reasoning model would flood the log with contentless delta lines.
STREAM_DELTA_EVENTS = frozenset({"model.thinking_delta", "model.text_delta"})
# Loop-side mirrors of events the log already shows.
LOG_NOISE_EVENTS = frozenset({"budget.turn"})


def _answered_only(
    prompts: tuple[state_types.ApprovalPrompt, ...],
) -> tuple[state_types.ApprovalPrompt, ...]:
    """Drop the unanswered approvals, which died with the execution that asked them.

    The next execution asks again under new ids.

    Args:
        prompts: The approvals folded so far.

    Returns:
        The answered ones.
    """
    return tuple(p for p in prompts if p.answered)


def _carried(
    prompts: tuple[state_types.QuestionPrompt, ...],
) -> tuple[state_types.QuestionPrompt, ...]:
    """Carry every question past an execution boundary.

    Args:
        prompts: The questions folded so far.

    Returns:
        The same questions, none pausing the new execution.
    """
    return tuple(dataclasses.replace(q, blocking=False) for q in prompts)


def apply_event(  # noqa: C901, PLR0911, PLR0912, PLR0915  # one branch per event type
    state: state_types.SessionState, event: dict[str, Any]
) -> state_types.SessionState:
    """Fold one event into the session state.

    The event is parsed once into a typed family; the log line and the session id
    peek read the raw dict, since they render every event. An unknown or telemetry
    type changes no state.

    Args:
        state: The state so far.
        event: The raw event dict.

    Returns:
        The new state, or `state` itself when nothing changed.
    """
    etype = event.get("type", "")
    targets = state.targets.observe(event)
    if targets is not state.targets:
        state = dataclasses.replace(state, targets=targets)
    review_view = review.apply_event(state.review, event)
    if review_view is not state.review:
        state = dataclasses.replace(state, review=review_view)
    if not state.session_id and event.get("session_id"):
        state = dataclasses.replace(state, session_id=str(event["session_id"]))
    # The event's own ts, so replayed history measures idle time from when the run last spoke.
    if (ep := events.event_epoch(event.get("ts"))) is not None:
        state = dataclasses.replace(state, last_event_at=ep)
    if etype not in STREAM_DELTA_EVENTS and etype not in LOG_NOISE_EVENTS:
        # cursor_task_id is the focus task: graph.update lands before a turn's calls.
        entry = state_types.LogLine(log_line.format_log_line(event), state.cursor_task_id)
        new_log = _push_bounded(state.log_tail, entry, MAX_LOG_TAIL)
        state = dataclasses.replace(state, log_tail=new_log, log_count=state.log_count + 1)

    if calls := events.summary_calls(event):
        state = dataclasses.replace(state, summary_calls=state.summary_calls | calls)

    if merged := events.merged_children(event):
        taken = tuple(dict.fromkeys((*state.merged_children, *merged)))
        state = dataclasses.replace(state, merged_children=taken)

    last = state.last_model_call
    if last is not None and (at := events.retry_at(event, last.retry_at)) != last.retry_at:
        state = dataclasses.replace(state, last_model_call=dataclasses.replace(last, retry_at=at))

    record = events.parse_event(event)
    # The lifecycle and the usage fold once, under both folds; the view mirrors them.
    core = session_core.apply(state.core, record, event)
    if core is not state.core:
        state = _mirror(state, core)
    match record:
        case journal.SessionStart() | journal.SessionResume():
            # An execution begins: the view's own per-execution records start over.
            return dataclasses.replace(
                state,
                last_model_call=None,
                last_verify=None,
                approvals=_answered_only(state.approvals),
                questions=_carried(state.questions),
                tool_count=0,
            )

        case journal_operator.GraphUpdate(nodes=nodes, cursor=cursor):
            return dataclasses.replace(
                state,
                tasks=task_tree_views(
                    {nid: node.model_dump() for nid, node in nodes.items()}, cursor
                ),
                cursor_task_id=cursor,
            )

        case journal_tools.CheckpointCommitted(turn=turn, sha=sha, subject=subject):
            if not sha:
                return state
            commit = state_types.RunCommit(turn=turn, sha=sha, subject=subject)
            return dataclasses.replace(state, commits=(*state.commits, commit))

        case journal_tools.CommandEnded(background_id=shell_id, state="stopped"):
            stopped = state.stopped_commands | {shell_id}
            return dataclasses.replace(state, stopped_commands=stopped)

        case journal_tools.DiffUpdated(patch=patch, sha=sha, error=error, truncated=cut):
            entry = state_types.DiffView(
                patch=patch, task_id=state.cursor_task_id, sha=sha, error=error, truncated=cut
            )
            return dataclasses.replace(
                state,
                recent_diffs=_push_bounded(state.recent_diffs, entry, _MAX_DIFF_HISTORY),
            )

        case journal_model.ModelCall(actor=actor, model=model, provider=provider):
            prior = state.last_model_call
            return dataclasses.replace(
                state,
                last_model_call=state_types.ModelCallView(
                    actor=actor,
                    model=model,
                    in_flight=True,
                    provider=provider,
                    # The last known context size stays until this call's result lands.
                    context_tokens=prior.context_tokens if prior is not None else 0,
                    streamed_text="",
                    streamed_thinking="",
                ),
            )

        case (
            journal_model.ModelTextDelta(model_call_id=cid)
            | journal_model.ModelThinkingDelta(model_call_id=cid)
        ) if cid in state.summary_calls:
            return state

        case journal_model.ModelTextDelta(text=piece):
            # Scrub the concatenation: an escape sequence can arrive split across deltas.
            last = state.last_model_call
            if last is None or not last.in_flight or not piece:
                return state
            joined = terminal.scrub_terminal_controls(last.streamed_text + piece)
            return dataclasses.replace(
                state,
                last_model_call=dataclasses.replace(last, streamed_text=joined[-_STREAM_TAIL:]),
            )

        case journal_model.ModelThinkingDelta(text=piece):
            last = state.last_model_call
            if last is None or not last.in_flight or not piece:
                return state
            joined = terminal.scrub_terminal_controls(last.streamed_thinking + piece)
            return dataclasses.replace(
                state,
                last_model_call=dataclasses.replace(last, streamed_thinking=joined[-_STREAM_TAIL:]),
            )

        case journal_model.ModelResult(
            last_prompt_tokens=prompt, input_tokens=tin, cache_read_tokens=cr, cache_write_tokens=cc
        ):
            last = state.last_model_call
            if last is None:
                return state
            ctx = journal_model.context_tokens(
                last_prompt_tokens=prompt,
                input_tokens=tin,
                cache_read_tokens=cr,
                cache_write_tokens=cc,
            )
            return dataclasses.replace(
                state,
                last_model_call=dataclasses.replace(
                    last,
                    in_flight=False,
                    context_tokens=ctx if ctx > 0 else last.context_tokens,
                    # The transcript has the words now; a view paints both.
                    streamed_text="",
                    streamed_thinking="",
                ),
            )

        case events.RawEvent(type="provider.retry") if state.last_model_call is not None:
            # The transcript has the failed attempt's words now; the next one starts its reply over.
            call = dataclasses.replace(
                state.last_model_call, streamed_text="", streamed_thinking=""
            )
            return dataclasses.replace(state, last_model_call=call)

        case journal_tools.ToolCall(name=name, args_preview=raw_args, call_id=cid):
            tc = state_types.ToolCallView(
                name=name,
                args_preview=log_line.render_args(raw_args),
                args_detail=log_line.render_args_detail(raw_args),
                path=log_line.whole_path(raw_args),
                command_line=log_line.whole_command_line(raw_args),
                ok=None,
                task_id=state.cursor_task_id,
                call_id=cid,
                execution_id=record.execution_id or state.execution_id or None,
            )
            return dataclasses.replace(
                state,
                tool_calls=_push_bounded(state.tool_calls, tc, _MAX_TOOL_HISTORY),
                tool_count=state.tool_count + (0 if name in events.FINISH_TOOLS else 1),
            )

        case journal_tools.ToolResult(name=name, ok=ok, summary=summary, call_id=cid):
            execution_id = record.execution_id or state.execution_id or None
            for index, call in reversed(list(enumerate(state.tool_calls))):
                if call.execution_id != execution_id or call.call_id != cid:
                    continue
                if cid is None and (call.name != name or index != len(state.tool_calls) - 1):
                    break
                updated = dataclasses.replace(
                    call,
                    ok=ok,
                    result_summary=summary,
                    exit_code=record.exit_code,
                    duration_s=record.duration_s,
                )
                return dataclasses.replace(
                    state,
                    tool_calls=(*state.tool_calls[:index], updated, *state.tool_calls[index + 1 :]),
                )
            return state

        case journal_gates.VerifyStart(command=cmd):
            return dataclasses.replace(
                state, last_verify=state_types.VerifyView(command=tuple(cmd))
            )

        case journal_gates.VerifyEnd(
            command=cmd,
            exit_code=code,
            duration_s=dur,
            stdout_tail=out,
            stderr_tail=err,
            timeout_s=limit,
            outcome=outcome,
            reason=reason,
        ):
            return dataclasses.replace(
                state,
                last_verify=state_types.VerifyView(
                    command=tuple(cmd),
                    exit_code=code,
                    duration_s=dur,
                    stdout_tail=out,
                    stderr_tail=err,
                    timeout_s=limit,
                    outcome=outcome,
                    reason=reason,
                ),
            )

        case journal_operator.ApprovalPrompt() as asked:
            ap = state_types.ApprovalPrompt(
                id=asked.id,
                prompt=asked.prompt,
                answers=asked.answers,
                scope=asked.scope,
                asked_at=events.event_epoch(event.get("ts")),
                sandbox=asked.sandbox,
            )
            # One approval is asked at a time: an open one died with its execution.
            return dataclasses.replace(state, approvals=(*_answered_only(state.approvals), ap))

        case journal_operator.ApprovalAnswer(id=wanted_id, approved=approved):
            # A journal from before ids named an execution reuses one: match only an open prompt.
            new = tuple(
                dataclasses.replace(a, answered=True, approved=approved)
                if a.id == wanted_id and not a.answered
                else a
                for a in state.approvals
            )
            return dataclasses.replace(state, approvals=new)

        case journal_operator.QuestionPrompt(id=qid, questions=qs, wait=wait):
            questions = tuple(
                state_types.Question(question=q.question, options=q.options)
                for q in events.question_rows(qs)
            )
            qp = state_types.QuestionPrompt(
                id=qid,
                questions=questions,
                from_harness=not state.started or state.finished,
                asked_at=events.event_epoch(event.get("ts")),
                wait=wait,
                blocking=wait,
            )
            # A journal from before ids ran across executions reuses one: the latest is the one.
            kept = tuple(q for q in state.questions if q.id != qid)
            return dataclasses.replace(state, questions=(*kept, qp))

        case journal_operator.QuestionAnswer() as given:
            new_q = tuple(
                dataclasses.replace(
                    q,
                    answered=True,
                    answers=given.answers,
                    source=given.source,
                    unseen=given.unseen,
                    answered_by=given.answered_by,
                )
                if q.id == given.id
                else q
                for q in state.questions
            )
            return dataclasses.replace(state, questions=new_q)

        case journal_context.CompactRestored(elided=elided, gists=gists):
            return dataclasses.replace(state, compact_elided=elided, compact_gists_live=gists)

        case journal_context.CompactDropped(count=n):
            return dataclasses.replace(state, compact_elided=state.compact_elided + n)

        case journal_context.CompactGistDone(gisted=gisted, demoted=demoted):
            live = max(0, state.compact_gists_live + gisted - demoted)
            return dataclasses.replace(state, compact_gists_live=live)

        case journal_context.CompactCleared() | journal_context.CompactSummarizeDone():
            return dataclasses.replace(state, compact_elided=0, compact_gists_live=0)

        case journal_operator.SteerSignalled():
            return dataclasses.replace(state, steer_requests=state.steer_requests + 1)

        case journal.SessionStop():
            # The worker is on no task after the end: each draws its own status.
            return dataclasses.replace(
                state,
                tasks=tuple(dataclasses.replace(t, is_cursor=False, glyph="") for t in state.tasks),
            )

        case journal.SessionUndone(undone_text=text):
            return dataclasses.replace(state, undone_text=text)

        case _:
            return state


def _mirror(
    state: state_types.SessionState, core: state_types.SessionCore
) -> state_types.SessionState:
    """Return the state with the core's lifecycle and usage mirrored into its wire fields."""
    life = core.lifecycle
    return dataclasses.replace(
        state,
        core=core,
        mode=life.mode,
        execution_id=life.execution_id,
        task_label=life.task_label,
        started=life.started,
        finished=life.finished,
        verification=life.verification,
        verify_scoped=life.verify_scoped,
        stop_reason=life.stop_reason,
        stranded=life.stranded,
        end_summary=status.display_end(life.stop_reason, life.end_summary, life.provider_error),
        finish_summary=life.finish_summary,
        unattended_questions=life.unattended_questions,
        undone_to=life.undone_to,
        pins=life.pins,
        environment=life.environment,
        budget=core.budget,
    )


_TASK_STATUSES: tuple[state_types.NodeStatus, ...] = get_args(state_types.NodeStatus)


def task_tree_views(
    nodes: dict[str, Any], cursor: str | None
) -> tuple[state_types.TaskNodeView, ...]:
    """Flatten the task node map into DFS pre-order with depths, for an indented tree.

    Args:
        nodes: The `graph.update` node map.
        cursor: The id of the task in progress.

    Returns:
        The views: roots first in `id_order`, each followed by its children in
        recorded order; a node whose parent is missing follows the roots; cycles and
        duplicates are visited once.
    """
    out: list[state_types.TaskNodeView] = []
    seen: set[str] = set()

    def visit(nid: str, depth: int) -> None:
        """Append the node and its subtree, skipping a malformed or already-seen node."""
        node = nodes.get(nid)
        if not json_shape.is_object(node) or nid in seen:
            return
        seen.add(nid)
        created_by, standing = str(node.get("created_by", "")), bool(node.get("standing", False))
        parent_id = node.get("parent_id")
        held = node.get("held_by")
        holders = format.string_tuple(held) if json_shape.is_sequence(held) else ()
        queued = node.get("queued")
        if json_shape.is_sequence(queued):
            holders = [f"{sid} (queued)" if sid in queued else sid for sid in holders]
        note = models.owner_note(
            created_by=created_by,
            parent_id=parent_id if isinstance(parent_id, str) else None,
            standing=standing,
        )
        rationale = node.get("rationale")
        notes = node.get("notes")
        note = "; ".join(
            filter(
                None,
                (
                    note,
                    f"held by {', '.join(holders)}" if holders else "",
                    "awaiting parent mark" if node.get("awaiting_mark") else "",
                    terminal.scrub_terminal_controls(notes) if isinstance(notes, str) else "",
                ),
            )
        )
        status_word = node.get("status")
        out.append(
            state_types.TaskNodeView(
                id=nid,
                title=str(node.get("title", "")),
                rationale=(
                    terminal.scrub_terminal_controls(rationale)
                    if isinstance(rationale, str)
                    else ""
                ),
                status=next((s for s in _TASK_STATUSES if s == status_word), "pending"),
                depth=depth,
                is_cursor=(nid == cursor and not holders),
                created_by=created_by,
                standing=standing,
                note=note,
                short_id=format.short_task_id(nid),
            )
        )
        children = node.get("children", ())
        if not json_shape.is_sequence(children):
            return
        for child in children:
            visit(str(child), depth + 1)

    # Sorted like `tree_order`, so the roots read in the same order on every surface.
    roots = [
        nid
        for nid in sorted(nodes, key=order.id_order)
        if not json_shape.is_object(n := nodes[nid]) or n.get("parent_id") is None
    ]
    for nid in roots:
        visit(nid, 0)
    for nid in sorted(nodes, key=order.id_order):
        visit(nid, 0)
    return tuple(out)


def _push_bounded[T](existing: tuple[T, ...], item: T, cap: int) -> tuple[T, ...]:
    """Return the tuple with the item appended, the oldest dropped past the cap."""
    new = (*existing, item)
    if len(new) > cap:
        return new[-cap:]
    return new


def fold_session(events: Iterable[dict[str, Any]]) -> state_types.SessionState:
    """Fold a session's whole event stream into one state.

    Args:
        events: The raw events, in order.

    Returns:
        The state after the last event.
    """
    state = initial_state()
    for event in events:
        state = apply_event(state, event)
    return state


def open_approval_of(
    state: state_types.SessionState, *, taken: Callable[[str], bool] = lambda _aid: False
) -> state_types.ApprovalPrompt | None:
    """Return the approval a surface answers now.

    The one rule behind the server's answer route, the run views' docked row and the
    web's box, so no surface offers an approval the run will refuse.

    Args:
        state: The folded state.
        taken: Whether the surface already took the approval with that id.

    Returns:
        The unanswered approval, or None when there is none or the surface took it.
    """
    return next((ap for ap in state.approvals if not ap.answered and not taken(ap.id)), None)


def open_approval(session_dir: pathlib.Path) -> state_types.ApprovalPrompt | None:
    """Return the run's open approval from its journal, or None when none is open."""
    from agent6.viewmodel import tail  # noqa: PLC0415  # cycle at import time

    return open_approval_of(
        fold_session(tail.tail_events(session_dir / layout.LOGS_NAME, follow=False))
    )


def pending_questions(session_dir: pathlib.Path) -> tuple[state_types.QuestionPrompt, ...]:
    """Return the run's unanswered `ask_user` prompts, oldest first, from its journal.

    Every surface that writes an answer file checks against them, so an answer list of
    the wrong length is refused rather than thrown away by the asking side. A question
    agent6 itself asked outside an execution (the start gate) is among them while the
    worker that asked it lives; once it is gone, nothing delivers that answer.

    Args:
        session_dir: The session's state dir.

    Returns:
        The pending prompts; empty when none is open.
    """
    from agent6.viewmodel import tail  # noqa: PLC0415  # cycle at import time

    state = fold_session(tail.tail_events(session_dir / layout.LOGS_NAME, follow=False))
    return open_questions(state, process.worker_is_alive(session_dir))


def open_questions(
    state: state_types.SessionState, alive: bool
) -> tuple[state_types.QuestionPrompt, ...]:
    """Return a fold's unanswered `ask_user` prompts, oldest first, as `pending_questions` does.

    Args:
        state: The session's fold.
        alive: Whether its worker lives; agent6's own question dies with it.

    Returns:
        The pending prompts; empty when none is open.
    """
    return tuple(q for q in state.questions if not q.answered and (alive or not q.from_harness))


def fold_until_commit(
    events: Iterable[dict[str, Any]], sha: str
) -> state_types.SessionState | None:
    """Fold the state as of one of the run's commits.

    Args:
        events: The raw events, in order.
        sha: The commit's full sha or a prefix of at least 7 hex digits; the first
            commit it matches wins.

    Returns:
        The state after that commit's `checkpoint.committed`, or None when no commit has it.
    """
    if len(sha) < 7:
        return None
    state = initial_state()
    for event in events:
        state = apply_event(state, event)
        if state.commits and state.commits[-1].sha.startswith(sha):
            return state
    return None
