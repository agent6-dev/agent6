# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Read logs.jsonl rows into the journal's records, with the coercions old session dirs need.

The catalogue is `agent6.sessions.journal_types`; this module is its tolerant reader. Each
family keeps the exact coercion old session dirs were written against (`str()`, `int()`,
`bool()` with per-field defaults, `as_int`'s swallow-to-zero, the isinstance guards), so a
session dir folds without a crash whatever it holds. Every other row is a `RawEvent`, which
the fold drops.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import math
from collections.abc import Iterable, Mapping
from typing import Any, cast, get_args

from agent6 import child_records, evidence, json_shape, kinds
from agent6.sessions import (
    ipc_approvals,
    journal,
    journal_context,
    journal_gates,
    journal_model,
    journal_operator,
    journal_tools,
    journal_types,
)

# The calls that end a session rather than work on it; literals, so no tools import.
FINISH_TOOLS = frozenset({"finish_session", "finish_planning"})

# The rows that end a retry's wait. A `claude` process journals no request, only words and outcome.
_RETRY_WAIT_ENDS = journal_types.SESSION_START_EVENTS | {
    "model.attempt",
    "model.call",
    "model.result",
    "model.text_delta",
    "model.thinking_delta",
    "provider.request",
    "session.stop",
}


def verification_word(value: object) -> kinds.Verification | None:
    """Return the verification word a journal row carries, or None for anything else."""
    if value in ("passed", "failed", "unverified", "not_applicable"):
        return value
    return None


def event_epoch(value: object) -> float | None:
    """Return a row's `ts` as epoch seconds: ISO 8601 text or a number; None otherwise.

    Args:
        value: The envelope's timestamp as read.

    Returns:
        The epoch seconds, or None for a value no clock wrote.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return datetime.datetime.fromisoformat(value).timestamp()
        except ValueError:
            return None
    return None


def retry_delay(event: Mapping[str, Any]) -> float:
    """Return the seconds agent6 waits after a `provider.retry` row.

    Args:
        event: The row.

    Returns:
        Its `delay_s`; 0 when agent6 retries at once, or when the row predates the field.
    """
    delay = event.get("delay_s")
    if isinstance(delay, bool) or not isinstance(delay, int | float) or not math.isfinite(delay):
        return 0.0
    return max(0.0, float(delay))


def retry_at(event: Mapping[str, Any], waiting: float | None) -> float | None:
    """Return when agent6 calls the provider again, as of a row.

    Args:
        event: The row.
        waiting: The time as of the row before it.

    Returns:
        The epoch seconds; None when no retry waits.
    """
    etype = event.get("type")
    if etype == "provider.retry":
        failed, delay = event_epoch(event.get("ts")), retry_delay(event)
        return failed + delay if failed is not None and delay > 0 else None
    return None if etype in _RETRY_WAIT_ENDS else waiting


def summary_calls(event: Mapping[str, Any]) -> frozenset[str]:
    """Return the model call that a row says writes a compaction's summary.

    The one rule by which each fold leaves that call's words out. The call's own rows do not tell:
    the worker or its endpoint can write the summary, and the rows then name the worker.

    Args:
        event: The row as read from the journal.

    Returns:
        The call's id; empty for a row of any other type.
    """
    call = event.get("model_call_id") if event.get("type") == "compact.summarize.call" else None
    return frozenset({call}) if isinstance(call, str) and call else frozenset()


def tool_result_ok(value: Any) -> bool:
    """Return the persisted `tool.result.ok` flag, tolerating the stringified form.

    Both folds use this one coercion, so a run-state surface and the conversation
    never disagree on a tool's verdict.

    Args:
        value: The raw `ok` field.

    Returns:
        True for True or "True"; False for everything else.
    """
    return value in (True, "True")


def readable_summary(value: Any) -> str:
    """Return a tool result's `summary` as text.

    Args:
        value: The raw `summary` field.

    Returns:
        The string as is; a dict or list as JSON rather than a Python repr; anything
        else through `str()`.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        try:
            return json.dumps(value, default=str)
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def as_int(value: object) -> int:
    """Return an event field as an int, 0 for anything unusable."""
    try:
        return int(value)  # pyrefly: ignore[bad-argument-type]  # int() rejects bad types itself
    except (TypeError, ValueError):
        return 0


def verify_limit_hit(outcome: str | None, timeout_s: object) -> float:
    """Return the limit a verify.end's fields say the gate ran out.

    The one rule the listing scan, the typed fold and the transcript fold share.

    Args:
        outcome: The recorded verification outcome.
        timeout_s: The event's wall-clock limit.

    Returns:
        The positive limit for a recorded timeout, else 0.0.
    """
    if (
        outcome == "timed_out"
        and isinstance(timeout_s, (int, float))
        and not isinstance(timeout_s, bool)
        and timeout_s > 0
    ):
        return float(timeout_s)
    return 0.0


@dataclasses.dataclass(frozen=True, slots=True)
class EventQuestion:
    """One question of a question.prompt, with its offered options."""

    question: str
    options: tuple[str, ...]


def question_rows(questions: object) -> tuple[EventQuestion, ...]:
    """Return a question.prompt's questions as typed rows; a malformed entry is skipped."""
    if not json_shape.is_sequence(questions):
        return ()
    rows: list[EventQuestion] = []
    for q in questions:
        if not json_shape.is_object(q):
            continue
        raw = q.get("options")
        options: Iterable[object] = raw if isinstance(raw, Iterable) else ()
        rows.append(EventQuestion(str(q.get("question", "")), tuple(str(o) for o in options)))
    return tuple(rows)


@dataclasses.dataclass(frozen=True, slots=True)
class RawEvent:
    """Any event the fold does not consume: telemetry, unknown types, a line with no type.

    Carries the raw dict so the log-line renderer still reads it; the fold drops it.
    """

    type: str
    raw: dict[str, Any] = dataclasses.field(default_factory=dict)


Event = journal.Event | RawEvent


def _text(raw: dict[str, Any], key: str) -> str:
    return str(raw.get(key, "") or "")


def _strings(value: object) -> tuple[str, ...]:
    return tuple(str(x) for x in value) if json_shape.is_array(value) else ()


def _integer(raw: dict[str, Any], key: str) -> int | None:
    """Return the event's field when it is an int, else None."""
    value = raw.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def network_lines(raw: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the connections a command's `tool.result` says the proxy refused; () for none."""
    return _strings(raw.get("network"))


def merged_children(raw: Mapping[str, Any]) -> dict[str, str]:
    """Return the children whose work a row says the run's chain took, in merge order.

    A requested merge reports one child at the top level, a completed dispatch each of its own.

    Args:
        raw: The row as read from the journal.

    Returns:
        The merge commit by child's session id; empty for a row of any other type.
    """
    merges: list[tuple[object, Mapping[str, object]]] = []
    children = raw.get("children")
    if raw.get("type") == "parallel.child_merged":
        merges.append((raw.get("child"), raw))
    elif raw.get("type") == "parallel.returned" and json_shape.is_array(children):
        for child in children:
            if json_shape.is_object(child) and json_shape.is_object(merge := child.get("merge")):
                merges.append((child.get("session_id"), merge))
    return {
        who: str(merge.get("sha") or "")
        for who, merge in merges
        if isinstance(who, str) and merge.get("status") == "merged"
    }


def call_args(raw: Mapping[str, object]) -> dict[str, object]:
    """Return a tool.call row's argument preview; an older journal keys it `args`."""
    args = raw.get("args_preview", raw.get("args"))
    return args if json_shape.is_object(args) else {}


_OUTCOME_KEYS = (
    "exit_code",
    "duration_s",
    "timed_out",
    "exec_failed",
    "background_id",
    "paths",
    "changes",
    "stdout_tail",
    "stderr_tail",
    "stdout_truncated",
    "stderr_truncated",
    "stopped_by_operator",
    "network",
    "attachment",
    "head_tail",
    "lines_total",
)


_IDENTITY_KEYS = ("execution_id", "model_call_id", "panel_id", "provider_tool_call_id")


def _call_identity(raw: dict[str, Any]) -> dict[str, Any]:
    """Return a row's model-call identity fields, each when present."""
    fields: dict[str, Any] = {key: raw[key] for key in _IDENTITY_KEYS if key in raw}
    if "reviewer_index" in raw:
        fields["reviewer_index"] = _integer(raw, "reviewer_index")
    return fields


def _count(value: object) -> int | None:
    """Return a recorded token counter; None when the row carries none.

    Args:
        value: The row's value.

    Returns:
        The counter.

    Raises:
        ValueError: The value is not an integer, so the row degrades to `RawEvent`.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"not a counter: {value!r}")
    return value


def _amount(value: object) -> float:
    """Return a recorded money figure.

    Args:
        value: The row's value.

    Returns:
        The figure.

    Raises:
        ValueError: The value is not a number (a torn or hand-edited row), so the row degrades
            to `RawEvent` and the fold keeps its last good figure.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"not an amount: {value!r}")
    return float(value)


def _cap(value: object) -> float | None:
    """Return a recorded cap; None when the row carries none."""
    return None if value is None else float(value)  # pyrefly: ignore[bad-argument-type]


def _account_reading(raw: dict[str, Any]) -> journal_model.AccountReading | None:
    """Return a budget row's account reading; a journal written before the record keys it flat."""
    nested = raw.get("account")
    if json_shape.is_object(nested):
        return journal_model.AccountReading.model_validate(nested)
    windows = [
        journal_model.AccountWindow.model_validate(w)
        for w in raw.get("plan_windows") or ()
        if json_shape.is_object(w)
    ]
    used = float(raw.get("plan_used_percent") or 0.0)
    if not windows and used <= 0:
        return None
    return journal_model.AccountReading(
        provider="",
        used_percent=used,
        resets_at=float(raw.get("plan_resets_at") or 0.0),
        windows=windows,
        credits_has=bool(raw.get("credits_has", False)),
        credits_unlimited=bool(raw.get("credits_unlimited", False)),
        credits_balance=str(raw.get("credits_balance") or ""),
    )


def _approval_sandbox(value: object) -> kinds.ApprovalSandbox | None:
    """Return the child's sandbox a relayed approval names, or None unless it names both words."""
    if not json_shape.is_object(value):
        return None
    isolation, network = value.get("isolation"), value.get("network")
    if not isinstance(isolation, str) or not isinstance(network, str):
        return None
    return kinds.ApprovalSandbox(isolation, network)


def parse_event(raw: dict[str, Any]) -> Event:
    """Parse one raw logs.jsonl row into its journal record.

    A malformed field inside a known family (a torn numeric in `verify.end`) degrades
    to `RawEvent` like an unknown type: the fold runs unwrapped inside live tails, so
    it never raises on a line an interrupted writer left behind.

    Args:
        raw: The row as read from the journal.

    Returns:
        The record, or `RawEvent` for every other type.
    """
    try:
        return _parse_known(raw)
    except (ValueError, TypeError, AttributeError, KeyError, IndexError):
        return RawEvent(type=str(raw.get("type", "")), raw=raw)


def _parse_known(raw: dict[str, Any]) -> Event:  # noqa: C901, PLR0911, PLR0912  # one branch per event type
    """Parse a row by type, one coercion per family.

    Args:
        raw: The row as read from the journal.

    Returns:
        The record, or `RawEvent` for an unknown type.

    Raises:
        ValueError: A known family's field cannot be coerced.
        TypeError: A known family's field has an unusable type.
    """
    match raw.get("type", ""):
        case "session.start":
            return journal.SessionStart(
                task_source=_text(raw, "task_source"),
                user_task=_text(raw, "user_task"),
                mode=_text(raw, "mode"),
                execution_id=_text(raw, "execution_id"),
            )
        case "session.resume":
            return journal.SessionResume(
                session_id=_text(raw, "session_id"),
                user_task=_text(raw, "user_task"),
                steer=_text(raw, "steer"),
                mode=_text(raw, "mode"),
                turn=as_int(raw.get("turn")),
                messages=as_int(raw.get("messages")),
                execution_id=_text(raw, "execution_id"),
            )
        case "graph.update":
            nodes = raw.get("nodes", {}) or {}
            if not json_shape.is_object(nodes):
                # An empty-dict fold would replace the task tree; RawEvent keeps the last one.
                raise ValueError("graph.update nodes must be an object")
            cursor = raw.get("cursor")
            return journal_operator.GraphUpdate(
                # A node that is not an object is skipped, so the rest of the tree still shows.
                nodes={nid: node for nid, node in nodes.items() if json_shape.is_object(node)},
                cursor=cursor if isinstance(cursor, str) else None,
            )
        case "diff.updated":
            cut = raw.get("truncated")
            return journal_tools.DiffUpdated(
                patch=_text(raw, "patch"),
                sha=_text(raw, "sha"),
                truncated=cut if isinstance(cut, bool) else None,
                error=_text(raw, "error"),
                additions=_integer(raw, "additions"),
                deletions=_integer(raw, "deletions"),
            )
        case "checkpoint.committed":
            return journal_tools.CheckpointCommitted(
                # Journals written before the turn rename stamp `iteration`.
                turn=as_int(raw.get("turn", raw.get("iteration"))),
                sha=_text(raw, "sha"),
                subject=_text(raw, "subject"),
            )
        case "command.ended":
            return journal_tools.CommandEnded(
                background_id=_text(raw, "background_id"),
                state=raw["state"],
                exit_code=raw.get("exit_code"),
                duration_s=raw.get("duration_s"),
                detail=_text(raw, "detail"),
            )
        case "model.call":
            return journal_model.ModelCall(
                actor=_text(raw, "actor"),
                model=_text(raw, "model"),
                provider=_text(raw, "provider"),
                model_call_id=_text(raw, "model_call_id"),
                reviewer_index=_integer(raw, "reviewer_index"),
                execution_id=raw.get("execution_id"),
            )
        case "model.attempt":
            return journal_model.ModelAttempt(
                actor=_text(raw, "actor"),
                model=_text(raw, "model"),
                requested_service_tier=raw.get("requested_service_tier"),
                served_service_tier=raw.get("served_service_tier"),
                served_model=raw.get("served_model"),
                provider=_text(raw, "provider"),
                model_call_id=_text(raw, "model_call_id"),
                reviewer_index=_integer(raw, "reviewer_index"),
                execution_id=raw.get("execution_id"),
                attempt=as_int(raw.get("attempt")) or 1,
                request_id=raw.get("request_id"),
                ok=raw.get("ok") is not False,
                process_reply=raw.get("process_reply") is True,
                input_tokens=as_int(raw.get("input_tokens")),
                output_tokens=as_int(raw.get("output_tokens")),
                cache_read_tokens=as_int(raw.get("cache_read_tokens")),
                cache_write_tokens=as_int(raw.get("cache_write_tokens")),
            )
        case "model.result":
            return journal_model.ModelResult(
                actor=_text(raw, "actor"),
                model=_text(raw, "model"),
                requested_service_tier=raw.get("requested_service_tier"),
                served_service_tier=raw.get("served_service_tier"),
                served_model=raw.get("served_model"),
                provider=_text(raw, "provider"),
                model_call_id=_text(raw, "model_call_id"),
                reviewer_index=_integer(raw, "reviewer_index"),
                execution_id=raw.get("execution_id"),
                ok=raw.get("ok") is not False,
                input_tokens=as_int(raw.get("input_tokens")),
                output_tokens=as_int(raw.get("output_tokens")),
                cache_read_tokens=as_int(raw.get("cache_read_tokens")),
                cache_write_tokens=as_int(raw.get("cache_write_tokens")),
                last_prompt_tokens=as_int(raw.get("last_prompt_tokens")),
                error=str(raw["error"]) if raw.get("error") else None,
            )
        case "model.text_delta":
            return journal_model.ModelTextDelta(
                actor=_text(raw, "actor"), text=_text(raw, "text"), **_call_identity(raw)
            )
        case "model.thinking_delta":
            return journal_model.ModelThinkingDelta(
                actor=_text(raw, "actor"), text=_text(raw, "text"), **_call_identity(raw)
            )
        case "tool.call":
            # The call happened even with garbled args, and the preview is display-only downstream.
            return journal_tools.ToolCall(
                name=_text(raw, "name"),
                args_preview=call_args(raw),
                call_id=_integer(raw, "call_id"),
                turn=_integer(raw, "turn"),
                **_call_identity(raw),
            )
        case "tool.result":
            return journal_tools.ToolResult(
                name=_text(raw, "name"),
                ok=tool_result_ok(raw.get("ok")),
                summary=readable_summary(raw.get("summary", "")),
                call_id=_integer(raw, "call_id"),
                turn=_integer(raw, "turn"),
                **_call_identity(raw),
                **{key: raw[key] for key in _OUTCOME_KEYS if key in raw},
            )
        case "verify.start":
            return journal_gates.VerifyStart(
                command=_strings(raw.get("command", []) or []),
                scoped=bool(raw.get("scoped", False)),
                selected_paths=_strings(raw.get("selected_paths", []) or []),
                timeout_s=float(raw.get("timeout_s", 0.0) or 0.0),
            )
        case "verify.end":
            return journal_gates.VerifyEnd(
                command=_strings(raw.get("command", []) or []),
                scoped=bool(raw.get("scoped", False)),
                selected_paths=_strings(raw.get("selected_paths", []) or []),
                exit_code=int(raw["exit_code"]) if raw.get("exit_code") is not None else None,
                duration_s=float(raw.get("duration_s", 0.0)),
                stdout_tail=_text(raw, "stdout_tail"),
                stderr_tail=_text(raw, "stderr_tail"),
                timeout_s=float(raw.get("timeout_s", 0.0) or 0.0),
                outcome=evidence.outcome(raw),
                reason=_text(raw, "reason"),
                baseline=bool(raw.get("baseline", False)),
            )
        case "budget.update":
            return journal_model.BudgetUpdate(
                settled_children=_strings(raw.get("settled_children")),
                input_settled_children=_count(raw.get("input_settled_children")),
                output_settled_children=_count(raw.get("output_settled_children")),
                # A counter the row lacks stays unknown.
                input_total=_count(raw.get("input_total")),
                output_total=_count(raw.get("output_total")),
                cache_read_total=_count(raw.get("cache_read_total")),
                cache_write_total=_count(raw.get("cache_write_total")),
                usd_total=_amount(raw.get("usd_total", 0.0)),
                usd_own_calls=_cap(raw.get("usd_own_calls")),
                usd_observed_credits=_amount(raw.get("usd_observed_credits", 0.0)),
                credit_readings=raw.get("credit_readings", ()),
                credit_origins=raw.get("credit_origins", {}),
                usd_partial=bool(raw.get("usd_partial", False)),
                # A row without a cap leaves it unknown; a recorded 0 (refuse) or -1 stays.
                usd_cap=_cap(raw.get("usd_cap")),
                usd_running_children=_amount(raw.get("usd_running_children", 0.0)),
                usd_settled_children=_amount(raw.get("usd_settled_children", 0.0)),
                tokens_unmetered=int(raw.get("tokens_unmetered", 0)),
                tokens_running_children=int(raw.get("tokens_running_children", 0)),
                tokens_fallback_cap=(
                    None
                    if raw.get("tokens_fallback_cap") is None
                    else int(raw["tokens_fallback_cap"])
                ),
                # Journals written before the rename stamp `plan_consumed`.
                plan_observed_points=float(
                    raw.get("plan_observed_points", raw.get("plan_consumed", 0.0))
                ),
                plan_cap=_cap(raw.get("plan_cap")),
                account=_account_reading(raw),
                web_searches=_count(raw.get("web_searches")) or 0,
            )
        case "environment.starting":
            return journal.EnvironmentStarting(
                execution_id=raw.get("execution_id"),
                command=_strings(raw.get("command", []) or []),
            )
        case "environment.acquired":
            return journal.EnvironmentAcquired(
                execution_id=raw.get("execution_id"),
                lifecycle_ref=_text(raw, "lifecycle_ref"),
                role=_text(raw, "role"),
                reason=_text(raw, "reason"),
                started=bool(raw.get("started", False)),
                start_s=_cap(raw.get("start_s")),
            )
        case "execution.environment":
            return journal.ExecutionEnvironment(
                execution_id=raw.get("execution_id"),
                target_id=raw.get("target_id"),
                outcome=_text(raw, "outcome"),
                reason=_text(raw, "reason"),
            )
        case "approval.prompt":
            return journal_operator.ApprovalPrompt(
                id=_text(raw, "id"),
                prompt=_text(raw, "prompt"),
                # A row that lists no answers offers one call's.
                answers=_strings(raw.get("answers")) or ipc_approvals.ONE_CALL_ANSWERS,
                scope=raw["scope"] if isinstance(raw.get("scope"), str) else None,
                call_id=_integer(raw, "call_id"),
                sandbox=_approval_sandbox(raw.get("sandbox")),
            )
        case "approval.answer":
            return journal_operator.ApprovalAnswer(
                id=_text(raw, "id"),
                approved=bool(raw.get("approved", False)),
                standing=raw.get("standing") is True,
                source=_text(raw, "source"),
                call_id=_integer(raw, "call_id"),
            )
        case "question.prompt":
            questions = raw.get("questions", ()) or ()
            return journal_operator.QuestionPrompt(
                id=_text(raw, "id"),
                questions=[q for q in questions if json_shape.is_object(q)]
                if json_shape.is_array(questions)
                else (),
                call_id=_integer(raw, "call_id"),
                wait=raw.get("wait") is not False,
            )
        case "question.answer":
            return journal_operator.QuestionAnswer(
                id=_text(raw, "id"),
                answers=_strings(raw.get("answers", ()) or ()),
                unseen=raw.get("unseen") is True,
                source=_text(raw, "source"),
                answered_by=raw["answered_by"] if isinstance(raw.get("answered_by"), str) else None,
            )
        case "pin.added":
            return journal_context.PinAdded(
                text=_text(raw, "text"),
                chars=as_int(raw.get("chars")),
                count=as_int(raw.get("count")),
            )
        case "pin.restored":
            return journal_context.PinRestored(
                pins=_strings(raw.get("pins", ()) or ()), count=as_int(raw.get("count"))
            )
        case "compact.cleared":
            return journal_context.CompactCleared(
                reason=raw["reason"],
                task_id=_text(raw, "task_id"),
                dropped_messages=as_int(raw.get("dropped_messages")),
                dropped_chars=as_int(raw.get("dropped_chars")),
                kept_messages=as_int(raw.get("kept_messages")),
            )
        case "compact.restored":
            return journal_context.CompactRestored(
                elided=as_int(raw.get("elided")), gists=as_int(raw.get("gists"))
            )
        case "compact.dropped":
            return journal_context.CompactDropped(
                count=as_int(raw.get("count")), calls=_strings(raw.get("calls", ()) or ())
            )
        case "compact.gist.done":
            return journal_context.CompactGistDone(
                gisted=as_int(raw.get("gisted")),
                demoted=as_int(raw.get("demoted")),
                paths=_strings(raw.get("paths", ()) or ()),
                demoted_paths=_strings(raw.get("demoted_paths", ()) or ()),
            )
        case "compact.too_long":
            return journal_context.CompactTooLong(
                error=_text(raw, "error"), compacted=raw.get("compacted") is True
            )
        case "compact.summarize.done":
            return journal_context.CompactSummarizeDone(
                reason=raw.get("reason", ""),
                writer="worker" if raw.get("writer") == "worker" else "helper",
                fallback_reason=_text(raw, "fallback_reason"),
                summary_chars=as_int(raw.get("summary_chars")),
                summary=_text(raw, "summary"),
                kept_messages=as_int(raw.get("kept_messages")),
            )
        case "steer.signalled":
            return journal_operator.SteerSignalled(source=_text(raw, "source"))
        case "session.replaced":
            return journal.SessionReplaced(new_session_id=_text(raw, "new_session_id"))
        case "session.undone":
            return journal.SessionUndone(
                new_session_id=_text(raw, "new_session_id"), undone_text=_text(raw, "undone_text")
            )
        case "session.stranded":
            return journal.SessionStranded()
        case "session.stop":
            by = _text(raw, "stopped_by")
            return journal.SessionStop(
                stopped_by=cast(child_records.StoppedBy, by)
                if by in get_args(child_records.StoppedBy)
                else "",
                execution_id=_text(raw, "execution_id"),
                reason=_text(raw, "reason"),
                last_turn=as_int(raw.get("last_turn")),
                verification=verification_word(raw.get("verification")),
                summary=_text(raw, "summary"),
                scoped=bool(raw.get("scoped", False)),
            )
        case other:
            return RawEvent(type=str(other), raw=raw)
