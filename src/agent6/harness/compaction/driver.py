# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The context compaction driver.

Both strategies share the size, manual and idle restart rules and DAG check-off.
Tiered elides old results and restarts from prose. Endpoint adopts a signed block.
"""

from __future__ import annotations

import dataclasses
import functools
import time
import uuid
from collections.abc import Callable
from typing import ClassVar

import pydantic

from agent6 import budget, errors, grammar, json_shape
from agent6.graph import curator as graph_curator
from agent6.graph import models
from agent6.harness import advice
from agent6.harness import loop_conversation as history
from agent6.harness.compaction import elision as compaction_elision
from agent6.harness.compaction import retention, strategy, writers
from agent6.harness.compaction import rules as compaction_rules
from agent6.harness.compaction import window as compaction_window
from agent6.prompts import compaction
from agent6.providers import provider_types
from agent6.sessions import journal_context
from agent6.tools import waits


def _take_focus(context: strategy.Context) -> str | None:
    """Consume the pending manual summary request.

    Args:
        context: The prepared turn.

    Returns:
        The operator's focus, empty for an unfocused request, or None for no request.
    """
    focus = context.compact_requested()
    if focus is not None:
        context.compact_clear()
        detail = f" (focus: {focus[:80]})" if focus else ""
        context.log(f"LOOP: operator requested a manual compaction{detail}")
        context.emit(journal_context.CompactRequested(focus=focus))
    return focus


@dataclasses.dataclass(slots=True)
class _Scheduled:
    """Drop old results in steps and restart from one accepted summary.

    Attributes:
        tier2_floor_chars: Minimum size for the next automatic restart in this execution.
        cold_notice_execution: The execution that received the cold-cache notice.
    """

    endpoint: ClassVar[bool] = False
    tier2_floor_chars: int = 0
    cold_notice_execution: str | None = None

    def idle(self, context: strategy.Context, request_started: float) -> waits.Deadline | None:
        """Offer one summary during a wait above the idle and restart floors.

        Args:
            context: The conversation with the worker's reply.
            request_started: The monotonic start of the last worker attempt.

        Returns:
            The turn's deadline, or None when it has no idle compaction due.
        """
        idle = context.settings.idle
        if idle is None or idle.seconds == -1:
            return None
        total = context.prefix_chars + compaction_window.context_chars(context.conversation)
        if total <= idle.min_chars or total < self.tier2_floor_chars:
            return None
        # Gate notices can follow a prose reply while the run parks for the operator.
        sent_count = len(context.conversation.complete(keep_reply=True)) if self.endpoint else None
        return waits.Deadline(
            request_started + idle.seconds,
            lambda: (
                not context.clear_requested()
                and self.summarize_and_restart(
                    context,
                    reason="idle",
                    idle_gap_s=time.monotonic() - request_started,
                    sent_count=sent_count,
                )
            ),
        )

    def clear_context(
        self, context: strategy.Context, *, strict: bool, starting_task: str, request: str | None
    ) -> bool:
        """Return whether a no-summary restart replaced any history."""
        if not starting_task and _take_focus(context) is not None:
            context.emit(journal_context.CompactRefused(reason="/clear superseded /compact"))
        messages = context.conversation.messages
        opening = None
        if request is None:
            # A route change can leave a local summary where the opening task normally sits.
            if (
                messages
                and isinstance(first := messages[0], history.UserMessage)
                and len(first.items) == 1
                and isinstance(item := first.items[0], history.Notice)
                and item.origin in ("harness", "operator", "parent")
                and (self.endpoint or item.images)
            ):
                opening = first
                messages = messages[1:]
            elif self.endpoint:
                opening = history.UserMessage((context.task,))
        # Reserve the opening as a task, never as a quote of a finished job.
        replay = retention.select(
            messages,
            dataclasses.replace(context.settings, keep_recent_turns=0),
            context.task.text,
            context.pins,
        )
        if not replay.replaced:
            if not starting_task:
                context.emit(journal_context.CompactRefused(reason="/clear: no history to drop"))
            return False
        # Only the unread tool turn survives. Its signature binds it to the discarded prefix.
        for index, message in enumerate(replay.tail):
            if not isinstance(message, history.AssistantMessage) or not any(
                json_shape.is_object(block)
                and (
                    block.get("type") == "redacted_thinking"
                    or (block.get("type") == "thinking" and block.get("signature"))
                )
                for block in message.raw_content
            ):
                continue
            if strict:
                context.emit(
                    journal_context.CompactRefused(
                        reason=(
                            "/clear cannot keep signed thinking with "
                            'prefix_mismatch_behavior = "error". '
                            'Set it to "drop_block" to clear.'
                        )
                    )
                )
                return False
            reply, removed = message.without_thinking()
            replay = dataclasses.replace(
                replay, tail=(*replay.tail[:index], reply, *replay.tail[index + 1 :])
            )
            context.log("WARNING: /clear dropped thinking signed for the earlier history")
            context.emit(journal_context.CompactThinkingDropped(messages=1, chars=removed))
        # The task survives even when the operator quote allowance is zero.
        task = request if request is not None else "" if opening else context.task.text
        self._truncate(context, replay, task, opening)
        cleared = journal_context.CompactCleared(
            reason="task" if starting_task else "operator",
            task_id=starting_task,
            dropped_messages=len(replay.replaced),
            dropped_chars=sum(map(compaction_window.message_chars, replay.replaced)),
            kept_messages=len(replay.tail),
        )
        context.emit(cleared)
        # The journal counts replayed messages, not the pins and operator inputs within them.
        kept = []
        if context.pins:
            kept.append(grammar.plural(len(context.pins), "pin"))
        messages_kept = len(replay.quotes) + sum(
            len(retention.operator_words(item))
            for message in replay.tail
            if isinstance(message, history.UserMessage)
            for item in retention.inputs(message)
        )
        if messages_kept:
            kept.append(f"{messages_kept} of your messages")
        context.log(grammar.clear_line(cleared.dropped_messages, reason=cleared.reason, kept=kept))
        return True

    def _truncate(
        self,
        context: strategy.Context,
        replay: retention.Replay,
        task: str,
        opening: history.UserMessage | None = None,
    ) -> None:
        context.conversation.restart(
            context.restart_notice(replay.quotes, task=task, kept=replay.tail, truncated=True),
            keep=replay.tail,
            quotes=replay.quotes,
            endpoint_opening=opening,
        )
        self._set_restart_floor(context)

    def _scheduled(
        self, context: strategy.Context, *, drop: Callable[[strategy.Context], None] | None = None
    ) -> bool:
        """Check for a restart before allowing tier 1 to rewrite the request prefix.

        Args:
            context: The prepared turn.
            drop: The local drop step, if it still needs to run.

        Returns:
            True if a summary replaced the history.
        """
        conversation = context.conversation
        forced = _take_focus(context)
        total = compaction_window.context_chars(conversation) + context.prefix_chars
        # Below four messages a restart loses more than it saves; a forced compaction skips
        # the growth floor.
        over = total > context.settings.summarize_at_chars and total >= self.tier2_floor_chars
        if (forced is not None or over) and len(conversation) > 3:
            return self.summarize_and_restart(
                context, reason="requested" if forced is not None else "size", focus=forced
            )
        if forced is not None:
            # The request was consumed above, so the refusal is said, not silent.
            context.log("LOOP: manual compaction skipped: too little history to summarize")
            context.emit(journal_context.CompactRefused(reason="too little history to summarize"))

        if drop is not None and not context.clear_requested():
            drop(context)
        return False

    def too_long(self, context: strategy.Context) -> bool:
        """Use a bounded helper request even when the worker normally writes summaries.

        Args:
            context: The turn whose worker request was refused.

        Returns:
            Whether the restart made the conversation shorter.

        Raises:
            ProviderAborted: The operator stopped the run.
            ProviderInterrupted: A steer is pending.
        """
        try:
            return self.summarize_and_restart(context, reason="too_long")
        except (provider_types.ProviderAborted, provider_types.ProviderInterrupted):
            raise
        except provider_types.ProviderError as exc:
            # The original refusal ends the turn. The helper's error belongs to its call.
            context.emit(journal_context.CompactSummarizeFailed(error=str(exc), writer="helper"))
            return False

    def summarize_and_restart(
        self,
        context: strategy.Context,
        *,
        focus: str | None = None,
        idle_gap_s: float | None = None,
        sent_count: int | None = None,
        reason: journal_context.SummaryReason = "size",
    ) -> bool:
        """Replace history only after either writer returns an accepted summary.

        Args:
            context: The prepared turn.
            focus: The operator's focus for the summary.
            idle_gap_s: Seconds since the last worker request began for an idle summary.
            sent_count: The endpoint request length at the start of the wait.
            reason: The trigger, which also selects the writer for forced local restarts.

        Returns:
            True if the history was replaced.
        """
        conversation = context.conversation
        messages = conversation.messages
        endpoint = self.endpoint and reason != "too_long"
        if endpoint:
            sent = len(messages) if sent_count is None else sent_count
            replay = retention.Replay(messages[1:sent], (), messages[sent:])
            writer: writers.Writer = "endpoint"
        else:
            replay = retention.select(messages, context.settings, context.task.text, context.pins)
            if reason == "too_long" and not replay.replaced:
                return False
            writer = (
                "helper" if reason in ("cold_start", "too_long") else context.settings.summarizer
            )
        open_tasks = (
            advice.open_subtasks(
                {
                    nid: node
                    for nid, node in context.curator.nodes().items()
                    if not node.awaiting_mark and not node.held_by
                }
            )
            if context.curator is not None
            else []
        )
        written = write_summary(
            context,
            replay=replay,
            writer=writer,
            open_tasks=open_tasks,
            focus=focus or "",
            reason=reason,
        )
        if written is None or context.clear_requested():
            return False
        raw = written.raw
        summary = compaction_window.strip_checkoff(raw)
        keep = replay.tail
        if written.block is not None:
            conversation.adopt(
                written.block,
                keep,
                context.endpoint_notice(),
                awaiting_reply=context.awaiting_reply,
            )
        else:
            opening = None
            if endpoint:
                first = messages[0]
                opening = (
                    first
                    if isinstance(first, history.UserMessage)
                    and retention.sole_origin(first) != "restart"
                    else history.UserMessage((context.task,))
                )
            notice = context.restart_notice(
                replay.quotes, task=replay.task, kept=keep, summary=summary
            )
            if reason == "too_long" and len(notice) + sum(
                map(compaction_window.message_chars, keep)
            ) >= compaction_window.context_chars(conversation):
                context.emit(
                    journal_context.CompactSummarizeFailed(
                        error="summary did not shorten the request", writer="helper"
                    )
                )
                return False
            conversation.restart(notice, keep=keep, quotes=replay.quotes, endpoint_opening=opening)
        # Only an accepted restart can check off tasks.
        if open_tasks:
            apply_checkoff(context, raw, valid_ids={tid for tid, _ in open_tasks})
        self._set_restart_floor(context)
        context.emit(
            journal_context.CompactSummarizeDone(
                reason=reason,
                gap_s=idle_gap_s,
                writer=written.writer,
                fallback_reason=written.fallback_reason,
                summary_chars=len(summary),
                summary=summary,
                kept_messages=len(keep),
            )
        )
        if idle_gap_s is not None and written.writer != "helper":
            self._report_cold_cache(context, written.usage, idle_gap_s)
        return True

    def _set_restart_floor(self, context: strategy.Context) -> None:
        """Require growth after a restart, measured with the same prefix as its trigger."""
        self.tier2_floor_chars = int(
            (
                compaction_window.context_chars(context.conversation)
                + context.conversation.pending_notice_chars
                + context.prefix_chars
            )
            * 1.25
        )

    def _report_cold_cache(
        self, context: strategy.Context, usage: provider_types.ProviderUsage, gap_s: float
    ) -> None:
        """Report the first measured cold idle summary in this execution.

        Args:
            context: The turn that compacted.
            usage: The accepted worker summary's measured input.
            gap_s: Seconds since the last worker request began.
        """
        idle = context.settings.idle
        cached = usage.cache_read_tokens
        uncached = usage.input_tokens + (usage.cache_write_tokens or 0)
        if (
            idle is None
            or cached is None
            or cached >= uncached
            or self.cold_notice_execution == context.execution_id
        ):
            return
        self.cold_notice_execution = context.execution_id
        setting = f"providers.{idle.provider}.idle_compact_s"
        # One cold call does not prove the cause: a provider can miss its cache inside the lifetime.
        message = (
            f"Idle summary {gap_s:.1f}s after the last request began:"
            f" {uncached:,} uncached, {cached:,} cached input tokens."
            f" {setting} = {idle.seconds:g} may be longer than the cache lasts."
        )
        context.log(message)
        context.emit(
            journal_context.CompactIdleCacheCold(
                setting=setting,
                idle_compact_s=idle.seconds,
                gap_s=gap_s,
                uncached_tokens=uncached,
                cached_tokens=cached,
                message=message,
            )
        )


@dataclasses.dataclass(slots=True)
class Endpoint(_Scheduled):
    """Keep local tool results and adopt the endpoint's signed summary.

    Attributes:
        cleared: The tool-use ids of the results the endpoint clears on each request.
    """

    endpoint = True
    cleared: tuple[str, ...] = ()

    def compact(self, context: strategy.Context) -> bool:
        """Check for a summary without rewriting tool results locally.

        Args:
            context: The completed worker request.

        Returns:
            True if a summary replaced the history.
        """
        return self._scheduled(context)

    def clearing(self, context: strategy.Context) -> provider_types.ClearToolResults | None:
        """Return the worker request's clearing edit, moving its point past the drop threshold.

        Args:
            context: The prepared turn.

        Returns:
            The edit, or None when the endpoint clears nothing.
        """
        if not context.settings.endpoint.clears_tool_results:
            return None
        before = self.cleared
        self.cleared, edit = compaction_rules.clearing(
            context.conversation, context.settings.drop_at_chars, before
        )
        extends = self.cleared[: len(before)] == before
        added = self.cleared[len(before) :] if extends else self.cleared
        if added:
            context.log(
                f"LOOP: compaction asks the endpoint to clear {len(added)} more old"
                f" tool_result blocks ({len(self.cleared)} cleared on each request)"
            )
            context.emit(
                journal_context.CompactDropped(
                    count=len(added), calls=list(added), sizing=context.sizing()
                )
            )
        return edit


class Tiered(_Scheduled):
    """Drop local tool results before the next worker call."""

    def compact(self, context: strategy.Context) -> bool:
        """Run the ordinary size and manual checks, then the drop step.

        Args:
            context: The prepared worker request.

        Returns:
            True when the worker needs fresh focus notices after a restart.
        """
        return self._scheduled(context, drop=self.drop)

    def cold_start(self, context: strategy.Context) -> journal_context.ColdStartAction:
        """Apply `compaction.cold_start` to the first request of a cold resume.

        Args:
            context: The prepared worker request.

        Returns:
            What happened to the history; `summarize` and `truncate` restarted it, and
            `resend` also names a restart that had no turn to replace.

        Raises:
            BudgetExceededError: The budget refused the summary.
            ProviderError: The provider refused the summary.
            ProviderAborted: The operator stopped the run.
            ProviderInterrupted: A steer is pending.
        """
        conversation = context.conversation
        mode = context.settings.cold_start
        if mode == "resend":
            return mode
        if mode == "drop":
            self.drop(context, cold=True)
            return mode
        replay = retention.select(
            conversation.messages, context.settings, context.task.text, context.pins
        )
        if all(retention.sole_origin(m) == "restart" for m in replay.replaced):
            # The caps keep every turn, so the history is sent as it is, an earlier restart's too.
            return "resend"
        if mode == "truncate":
            self._truncate(context, replay, replay.task)
        elif not self.summarize_and_restart(
            context, reason="cold_start", focus=_take_focus(context)
        ):
            return "summary_failed"
        elided, gists = compaction_rules.count_elisions(conversation)
        context.emit(journal_context.CompactRestored(elided=elided, gists=gists))
        return mode

    def drop(self, context: strategy.Context, *, cold: bool = False) -> None:
        """Apply the first tier in place without a restart."""
        conversation = context.conversation
        sizing = context.sizing()
        stats = compaction_rules.compact_old_tool_results(
            conversation,
            store=context.store,
            max_total_bytes=None if cold else context.settings.drop_at_chars,
            keep_recent=2,
            protect_paths=compaction_rules.recently_edited_paths(conversation),
            gister=functools.partial(distill_gists, context)
            if context.settings.elision_gists
            else None,
        )
        n_deduped = len(stats.deduped_calls)
        n_elided = len(stats.elided_calls)
        n_gisted = len(stats.gist_paths)
        n_demoted = len(stats.demoted_paths)
        rewrote = n_deduped or n_elided or n_demoted
        if context.settings.keep_thinking_turns > 0 and (cold or rewrote):
            # Warm, strip only alongside a result rewrite, so thinking adds no cache break.
            n_messages, n_chars = compaction_window.strip_old_thinking(
                conversation, keep_messages=context.settings.keep_thinking_turns
            )
            if n_messages:
                context.log(
                    f"LOOP: compaction dropped thinking from {n_messages} old messages"
                    f" ({n_chars} chars)"
                )
                context.emit(
                    journal_context.CompactThinkingDropped(messages=n_messages, chars=n_chars)
                )
        if n_deduped:
            context.log(f"LOOP: compaction deduplicated {n_deduped} identical tool results")
            context.emit(
                journal_context.CompactDeduped(
                    count=n_deduped, calls=list(stats.deduped_calls), sizing=sizing
                )
            )
        if n_elided:
            detail = f", {n_gisted} kept as distilled gists" if n_gisted else ""
            context.log(f"LOOP: compaction elided {n_elided} old tool_result blocks{detail}")
            context.emit(
                journal_context.CompactDropped(
                    count=n_elided, calls=list(stats.elided_calls), sizing=sizing
                )
            )
        if n_demoted:
            context.log(f"LOOP: compaction demoted {n_demoted} gists to bare placeholders")
        if n_gisted or n_demoted:
            context.emit(
                journal_context.CompactGistDone(
                    gisted=n_gisted,
                    demoted=n_demoted,
                    paths=list(stats.gist_paths),
                    demoted_paths=list(stats.demoted_paths),
                )
            )


def distill_gists(
    context: strategy.Context, requests: tuple[compaction_elision.GistRequest, ...]
) -> dict[str, str]:
    """Distill about-to-be-elided file reads into one-line gists.

    The summarizer makes the call. A provider error returns {} and every
    victim gets the bare placeholder, so gisting never breaks a drop.

    Args:
        context: The prepared turn.
        requests: The reads about to be elided.

    Returns:
        Path to gist for every path the model answered.
    """
    files = "\n\n".join(f"=== FILE {r.path} ===\n{r.content}" for r in requests)
    context.emit(journal_context.CompactGistCall(files=len(requests)))
    try:
        resp = context.call_helper(compaction.GIST_DISTILL_SYSTEM_PROMPT, files, uuid.uuid4().hex)
    except (provider_types.ProviderError, budget.BudgetExceededError) as exc:
        context.log(f"  gist distillation failed: {exc}; eliding without gists")
        context.emit(journal_context.CompactGistFailed(error=str(exc)[:200]))
        return {}
    text = resp.text or ""
    if provider_types.cut_by(resp.stop_reason) is not None:
        # The last line can hold half a gist.
        text = text.rpartition("\n")[0]
    return compaction_elision.parse_gist_lines(text, paths=[r.path for r in requests])


def write_summary(
    context: strategy.Context,
    *,
    replay: retention.Replay,
    writer: writers.Writer,
    open_tasks: list[tuple[str, str]],
    focus: str,
    reason: journal_context.SummaryReason,
) -> writers.Summary | None:
    """Try the selected writer and at most one helper fallback.

    Args:
        context: The prepared turn.
        replay: History to replace and to retain.
        writer: The first summary writer to try.
        open_tasks: The tasks eligible for check-off.
        focus: The operator's summary focus.
        reason: What triggered the summary.

    Returns:
        Accepted prose and provenance, or None when both writers fail.

    Raises:
        ProviderError: Authentication or another fatal provider failure.
        ProviderAborted: The operator stopped the run.
        ProviderInterrupted: A steer is pending.
    """
    messages = context.conversation.complete().messages
    local = writer != "endpoint"
    sent_count = len(context.conversation) - len(replay.tail)
    fallback_reason = ""
    if writer == "worker" and context.settings.endpoint.keeps_session:
        writer = "helper"
        fallback_reason = "endpoint owns its live session"
    resp: provider_types.ProviderResponse | None = None
    while not context.clear_requested():
        context.check_budget()
        context.check_stop()
        call_id = uuid.uuid4().hex
        context.emit(
            journal_context.CompactSummarizeCall(
                reason=reason,
                messages=sent_count if writer == "endpoint" else len(messages),
                writer=writer,
                fallback_reason=fallback_reason,
                model_call_id=call_id,
                sizing=context.sizing(),
            )
        )
        request = writers.instruction(
            writer=writer,
            task=context.task.text,
            open_tasks=open_tasks,
            focus=focus,
            pins=context.pins,
            messages=messages,
        )
        try:
            if writer == "helper":
                request = writers.helper_input(
                    replay.replaced,
                    request,
                    context_tokens=context.settings.helper_context_tokens,
                    include_answers=local,
                    max_tokens=context.settings.summary_max_tokens,
                )
            if context.clear_requested():
                return None
            if writer == "endpoint":
                resp = context.call_endpoint(request, call_id, sent_count)
            elif writer == "worker":
                resp = context.call_worker(request, call_id)
            else:
                resp = context.call_helper(
                    compaction.CONTEXT_SUMMARY_SYSTEM_PROMPT, request, call_id
                )
            failure = (
                writers.endpoint_rejection(resp)
                if writer == "endpoint"
                else writers.rejection(resp)
            )
        except (provider_types.ProviderAborted, provider_types.ProviderInterrupted):
            raise
        except provider_types.ProviderError as exc:
            if (exc.fatal and not isinstance(exc, provider_types.MediaInputError)) or (
                exc.status_code in (401, 402, 403, 429)
            ):
                raise
            failure = str(exc)
        if not failure:
            context.check_stop()
            assert resp is not None
            return writers.Summary(
                resp.text.strip(),
                writer,
                fallback_reason,
                resp.usage,
                resp.summary_block if writer == "endpoint" else None,
            )
        context.log(f"LOOP: {writer} summary failed: {failure}")
        context.emit(journal_context.CompactSummarizeFailed(error=failure, writer=writer))
        if writer == "helper":
            return None
        writer = "helper"
        fallback_reason = failure
    return None


def apply_checkoff(context: strategy.Context, summary_text: str, *, valid_ids: set[str]) -> None:
    """Apply the summarizer's checkoff block to the curator, best-effort.

    Completed tasks are marked passed, discovered ones queued under the run's
    root; a curator refusal skips that item.

    Args:
        summary_text: The summarizer's raw reply.
        valid_ids: The open task ids the summarizer was shown.
        context: The prepared turn.
    """
    if context.curator is None:
        return
    completed, new_tasks = compaction_window.parse_checkoff(summary_text)
    completed = [cid for cid in completed if cid in valid_ids]  # ignore hallucinated ids
    if not completed and not new_tasks:
        return
    passed = queued = 0
    # One try per write: a refusal or a write error skips that item, never the rest.
    for cid in completed:
        try:
            context.curator.update_status(
                models.UpdateStatusIntent(id=cid, new_status="passed", note="compaction check-off")
            )
        except (graph_curator.CuratorError, OSError, pydantic.ValidationError) as exc:
            context.log(f"LOOP: compaction check-off skipped {cid} ({exc})")
            continue
        passed += 1
    for title in new_tasks[:8]:  # cap: a runaway summary can't flood the DAG
        try:
            context.curator.add_subtask(
                models.AddSubtaskIntent(
                    parent_id=context.root_task_id,
                    draft=models.TaskNodeDraft(title=title, created_by="planner"),
                )
            )
        except (graph_curator.CuratorError, OSError, pydantic.ValidationError) as exc:
            broken = isinstance(exc, pydantic.ValidationError)
            why = errors.validation_words(exc) if broken else exc
            context.log(f"LOOP: compaction check-off could not queue {title[:60]!r} ({why})")
            continue
        queued += 1
    if passed or queued:
        # Record successful writes, not requested writes.
        context.log(f"LOOP: compaction check-off -- passed {passed}, queued {queued}")
        context.emit_graph_snapshot()


def default_strategy(endpoint: provider_types.EndpointCompaction) -> strategy.Strategy:
    """Create the built-in strategy for one harness execution.

    Args:
        endpoint: The history operations of the driving route.

    Returns:
        A strategy with a fresh restart floor.
    """
    return Endpoint() if endpoint.writes_summary else Tiered()
