# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Fold a session's event stream into the ordered conversation items every front-end paints.

`TranscriptFold` walks the events in emission order and yields what is worth showing
as plain data: a reasoning block, an assistant message, a tool call (in flight, then
settled with its result), a commit, the final verdict. An item lands when it
completes, so a settled tool call lands after anything that landed during the call;
until then the call shows in flight. `fold_transcript` folds a whole stream; the
live tailers feed the same fold one event at a time.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from agent6 import budget_usage, evidence, grammar, json_shape, kinds
from agent6.sessions import journal_model, journal_types
from agent6.viewmodel import events as viewmodel_events
from agent6.viewmodel import format, log_line, review, transcript_items, transcript_text
from agent6.viewmodel.session import status as session_status

# Text characters, not graphics, so every terminal font renders them.
CALL = "→"
RESULT = "└"
COMMIT = "✎"
THINK = "·"
DONE = "●"
OPERATOR = "❯"  # noqa: RUF001  # a prompt glyph, not a mistyped >

# Events that render between turns: type -> (kind, the field holding the text).
_BETWEEN_TURNS: dict[str, tuple[transcript_items.ItemKind, str]] = {
    "steer.feedback": ("marker", "text"),
    "steer.injected": ("operator", "text"),
    "btw.answered": ("marker", "block"),
}

# Where the operator's own words live in the journal; `tools.sessions._SPEAKER` quotes them.
_OPERATOR_TEXT = {"session.start": "user_task", "steer.injected": "text"}

# An execution's spend before its first budget row: it made no model call, so nothing.
_NOTHING_SPENT = journal_model.BudgetUpdate(usd_total=0.0)


def worker_models(events: Iterable[dict[str, Any]]) -> tuple[str, ...]:
    """Return the models that wrote code in a session, in first-seen order.

    Commit trailers read this; a message-writing model never joins the list.

    Args:
        events: The raw events, in order.

    Returns:
        Every `model.call` worker model once, the primary worker first.
    """
    seen: dict[str, None] = {}
    for event in events:
        if event.get("type") == "model.call" and event.get("actor") == "worker":
            model = str(event.get("model", "")).strip()
            if model:
                seen.setdefault(model, None)
    return tuple(seen)


def operator_inputs(events: Iterable[dict[str, Any]]) -> list[str]:
    """Return the operator's typed messages, oldest first, consecutive repeats collapsed.

    Args:
        events: The raw events, in order; the journal spans every execution and surface.

    Returns:
        The opening task, then every steer.
    """
    out: list[str] = []
    for event in events:
        field = _OPERATOR_TEXT.get(str(event.get("type", "")))
        if field is None:
            continue
        text = str(event.get(field, ""))
        if text.strip() and (not out or out[-1] != text):
            out.append(text)
    return out


class TranscriptFold:
    """Fold events one at a time into conversation items.

    A tool call is several items under one `call_id`, each superseding the last: in
    flight at `tool.call`, marked awaiting while the prompt naming it is open,
    settled at `tool.result`. A consumer keeping a list drops the superseded one, as
    `fold_transcript` does. An execution boundary settles every call still open; a
    reader that knows the worker died calls `settle_open_calls` itself.
    """

    def __init__(self, *, escape_questions: bool = False, replaces_markers: bool = False) -> None:
        """Start a conversation for one kind of view.

        Args:
            escape_questions: Escape question text, for a terminal.
            replaces_markers: The view drops a marker for a later one under its `call_id`; for
                one that only appends, a repeated provider error is short.
        """
        self._replaces_markers = replaces_markers
        # The provider error the call in flight last retried, and its number, which names it.
        self._retried: str | None = None
        self._retries = 0
        self._thinking: list[str] = []
        self._text: list[str] = []
        # The call in flight already emitted streamed text, so its result adds none.
        self._spoke = False
        self._summary_calls: set[str] = set()  # the calls that write a compaction's summary
        # The texts this execution emitted since its last tool call, and the one before that call.
        self._last_texts: list[str] = []
        self._calls = transcript_items.PendingItems(escape_questions=escape_questions)
        # The last gate verdict (ok, timed out), kept past the tool result that consumed it.
        self._gate: tuple[bool, bool] | None = None
        self._stranded = False
        self._ended = False
        # Items a receipt event produced, handed out with the next feed.
        self._deferred: list[transcript_items.TranscriptItem] = []
        self._finish = ""
        self._provider_error = ""
        self._tools = 0
        self._commits = 0
        self._merged: set[str] = set()  # the children merged into the run's chain
        self._mode = ""
        self._panel = review.ReviewView()
        self._review_reason: str | None = None
        # The execution's last budget row: its spend and the plan's reading.
        self._budget = _NOTHING_SPENT
        self._first_ep: float | None = None
        self._last_ep: float | None = None
        # A pin renders once, where it enters the conversation, never again at a resume.
        self._pins_shown: set[str] = set()

    def _fold_review(self, event: dict[str, Any], etype: str) -> None:
        """Keep just the current roster and the last completed panel's launch failures."""
        if etype == "review.start":
            self._panel = review.ReviewView()
        self._panel = review.apply_event(self._panel, event)
        if etype == "review.panel":
            last = self._panel.panels[-1] if self._panel.panels else None
            self._review_reason = last.reason if last and last.result else None

    def _fold_receipt(self, event: dict[str, Any], etype: str) -> bool:
        """Track the execution time, spending and verdict for the end of the run.

        Args:
            event: The raw event.
            etype: Its type.

        Returns:
            True when the event carried only receipt state.
        """
        if (ep := viewmodel_events.event_epoch(event.get("ts"))) is not None:
            self._last_ep = ep
            if self._first_ep is None:
                self._first_ep = ep
        if etype in journal_types.SESSION_START_EVENTS:
            self._mode = str(event.get("mode", "")) or self._mode
            # The receipt is the execution's own.
            self._first_ep = ep
            self._tools = 0
            self._commits = 0
            self._merged.clear()
            self._budget = _NOTHING_SPENT
            self._gate = None
            self._stranded = False
            self._ended = False
            self._last_texts.clear()
            self._finish = ""
            self._provider_error = ""
            self._panel = review.ReviewView()
            self._review_reason = None
        self._merged.update(viewmodel_events.merged_children(event))
        if etype in {"review.start", "review.verdict", "review.panel"}:
            self._fold_review(event, etype)
        if notices := review.notices(event, reason=self._review_reason):
            self._deferred.extend(self._flush_message())
            self._deferred.extend(
                transcript_items.TranscriptItem(
                    "marker", body=notice.text, finding_spans=notice.finding_spans
                )
                for notice in notices
            )
            return True
        if etype == "budget.update":
            row = viewmodel_events.parse_event(event)
            if isinstance(row, journal_model.BudgetUpdate):
                self._budget = row
            return True
        if etype == "verify.start":
            self._gate = None
        if etype == "verify.end":
            self._gate = (
                event.get("exit_code") == 0,
                viewmodel_events.verify_limit_hit(evidence.outcome(event), event.get("timeout_s"))
                > 0,
            )
        if etype == "session.stranded":
            self._stranded = True
            if self._ended:
                # The end line is out: the stranded fact, journaled after it, gets its own.
                self._deferred.append(
                    transcript_items.TranscriptItem(
                        "marker",
                        body="no commit: the edits sit uncommitted (not committed)",
                    )
                )
            return True
        return False

    def end_status(self, event: dict[str, Any]) -> tuple[str, format.StatusReason]:
        """Read the stop with this execution's gate evidence.

        Args:
            event: The session.stop row.

        Returns:
            The word and detail for the transcript and desktop notice.
        """
        return session_status.status_word(
            finished=True,
            verification=viewmodel_events.verification_word(event.get("verification")),
            stop_reason=str(event.get("reason", "")),
            scoped=bool(event.get("scoped", False)),
            gate_red=self._gate is not None and not self._gate[0],
            gate_timed_out=self._gate is not None and self._gate[1],
            stranded=self._stranded,
        )

    def _receipt_detail(self) -> str:
        """Return the execution's spending, recorded duration and counts."""
        row = self._budget
        # A term that is zero stays: an explicit 0 says the value was read.
        points = row.plan_observed_points or 0.0
        dollars = budget_usage.format_usd(row.usd_total, partial=bool(row.usd_partial))
        parts = [f"{points:g}pt + {dollars}"]
        if self._first_ep is not None and self._last_ep is not None:
            parts.append(f"{max(0, round(self._last_ep - self._first_ep))}s")
        parts.append(grammar.plural(self._tools, "tool call"))
        commits = grammar.plural(self._commits, "commit")
        if merged := len(self._merged):
            # The row of a requested merge holds no count of the child's commits.
            commits += f" + {grammar.plural(merged, 'merged child', 'merged children')}"
        parts.append(commits)
        if self._review_reason:
            parts.append(f"last review panel: {self._review_reason}")
        return " · ".join(parts)

    def _pin_items(
        self, event: dict[str, Any], etype: str
    ) -> list[transcript_items.TranscriptItem]:
        """Return the pins this fold has not shown yet as one marker.

        Args:
            event: The pin event.
            etype: Its type, `pin.added` or `pin.restored`.

        Returns:
            The flushed message, then the pins item; nothing when every pin was shown.
        """
        raw = [event.get("text", "")] if etype == "pin.added" else event.get("pins") or ()
        texts = [str(t).strip() for t in raw] if json_shape.is_array(raw) else []
        fresh = [t for t in texts if t and t not in self._pins_shown]
        if not fresh:
            return []
        self._pins_shown.update(fresh)
        out = self._flush_message()
        out.append(transcript_items.TranscriptItem("marker", body="pinned: " + " | ".join(fresh)))
        return out

    def feed(self, event: dict[str, Any]) -> list[transcript_items.TranscriptItem]:  # noqa: PLR0911, PLR0912  # one branch per event type
        """Fold one event.

        Args:
            event: The raw event.

        Returns:
            The items the event produced, usually none or one.
        """
        etype = event.get("type", "")
        self._summary_calls |= viewmodel_events.summary_calls(event)
        if self._fold_receipt(event, etype):
            deferred = self._deferred
            self._deferred = []
            return deferred
        if etype == "model.call":
            self._thinking.clear()
            self._text.clear()
            self._spoke = False
            self._retried = None
            if self._is_side_call(event):
                return []
            return self._calls.settle_finish("the session went on", ok=True)
        if etype == "provider.retry":
            return self._retry(event)
        if etype in ("model.thinking_delta", "model.text_delta") and self.speaks(event):
            buffer = self._thinking if etype == "model.thinking_delta" else self._text
            buffer.append(str(event.get("text", "")))
            return []
        if etype == "model.result":
            return self._model_result(event)
        if etype == "tool.call":
            return self._tool_call(event)
        if (about_call := self._calls.call_items(etype, event)) is not None:
            return about_call
        if etype in ("verify.start", "verify.end"):
            return [*self._flush_message(), self._calls.verification(event)]
        if etype == "tool.result":
            return self._calls.complete_tool(event)
        if etype == "diff.updated":
            self._commits += 1
            sha = str(event.get("sha", ""))
            return [
                transcript_items.TranscriptItem(
                    "commit",
                    detail=" · ".join(filter(None, (sha[:12], log_line.diff_summary(event)))),
                    # An older journal may hold the hash abbreviated: then nothing copies it.
                    sha=sha if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", sha) else "",
                )
            ]
        build = transcript_text.MARKER_BODIES.get(etype)
        if build is not None:
            body = build(event)
            if body is None:
                return []
            out = self._flush_message()
            out.append(transcript_items.TranscriptItem("marker", body=body))
            return out
        if etype in ("pin.added", "pin.restored"):
            return self._pin_items(event, etype)
        aside = _BETWEEN_TURNS.get(etype)
        if aside is not None:
            kind, field = aside
            out = self._flush_message()
            body = str(event.get(field, ""))
            if body:
                out.append(transcript_items.TranscriptItem(kind, body=body))
            return out
        if etype in journal_types.SESSION_START_EVENTS:
            out = self.settle_open_calls("the execution ended")
            if etype == "session.start":
                task = str(event.get("user_task", ""))
                if task:
                    out.append(transcript_items.TranscriptItem("task", body=task))
            return out
        return self._stop(event) if etype == "session.stop" else []

    def _stop(self, event: dict[str, Any]) -> list[transcript_items.TranscriptItem]:
        """Return the calls and the speech still open at `session.stop`, then the end line."""
        out = self.settle_open_calls("the execution ended")
        out.extend(self._flush_message())
        counts = self._receipt_detail()
        reason = str(event.get("reason", ""))
        verification = viewmodel_events.verification_word(event.get("verification"))
        word, detail = self.end_status(event)
        said = session_status.end_text(reason, str(event.get("summary", "")), self._finish)
        body = session_status.display_end(reason, said, self._provider_error)
        self._ended = True
        out.append(
            transcript_items.TranscriptItem(
                "done",
                body=body,
                # The gate's tri-state: a stop or a gateless finish is neither pass nor fail.
                ok=(verification == "passed") if verification in ("passed", "failed") else None,
                detail=counts,
                name=format.status_label(word, detail),
                arg=reason,
                said=self._already_said(body),
            )
        )
        return out

    def _already_said(self, body: str) -> bool:
        """Return whether the execution's last texts are the end line's body.

        Args:
            body: The body; the harness joins the texts of cut replies to the last one in it.

        Returns:
            True for the last text alone, or for the last few with a blank line between them.
        """
        for text in reversed(self._last_texts):
            if body == text:
                return True
            rest = body.removesuffix(f"\n\n{text}")
            if rest == body:
                return False
            body = rest
        return False

    def _tool_call(self, event: dict[str, Any]) -> list[transcript_items.TranscriptItem]:
        """Return the speech before a call, then the call in flight; a finish call is kept back."""
        out = self._flush_message()
        del self._last_texts[:-1]
        if str(event.get("name", "")) in viewmodel_events.FINISH_TOOLS:
            args = viewmodel_events.call_args(event)
            self._finish = str(args.get("summary", "")).strip()
        else:
            self._tools += 1
        out.extend(self._calls.start_tool(event))
        return out

    def _retry(self, event: dict[str, Any]) -> list[transcript_items.TranscriptItem]:
        """Return what the failed attempt streamed, then the marker naming its error.

        Args:
            event: The `provider.retry` event.

        Returns:
            The items; the marker of an error that repeats keeps the `call_id` of the one before.
        """
        out = self._flush_message()
        self._spoke = False  # the next attempt starts its reply over
        _attempt, error = transcript_text.failed_attempt(event)
        repeats = not out and error == self._retried
        if not repeats:
            self._retried = error
            self._retries += 1
        body = transcript_text.provider_retry_body(
            event, repeats=repeats and not self._replaces_markers
        )
        return [
            *out,
            transcript_items.TranscriptItem("marker", body=body, call_id=f"retry:{self._retries}"),
        ]

    def _model_result(self, event: dict[str, Any]) -> list[transcript_items.TranscriptItem]:
        # The worker's failed summary can end the run, so its error counts though its words do not.
        if event.get("ok") is False and not self._is_side_call(event):
            self._provider_error = str(event.get("error") or "")
        # A marker inside the stream already flushed the speech this result repeats.
        unspoken = self.speaks(event) and not self._spoke
        return self._flush_message(settled=str(event.get("text", "")) if unspoken else "")

    def speaks(self, event: dict[str, Any]) -> bool:
        """Return whether a model row belongs to a reply of the driving model.

        Every view that streams or picks words itself asks here. A side call's answer would read
        as the agent's, and so would a compaction's summary, whoever writes it.

        Args:
            event: A `model.*` row; the fold has read the rows before it.

        Returns:
            False for a side call's row and for one of a call that writes a summary.
        """
        summarizes = event.get("model_call_id") in self._summary_calls
        return not (summarizes or self._is_side_call(event))

    def _is_side_call(self, event: dict[str, Any]) -> bool:
        """Return whether the result is a side call's."""
        return kinds.is_side_actor(str(event.get("actor", "")), mode=self._mode)

    def _flush_message(self, *, settled: str = "") -> list[transcript_items.TranscriptItem]:
        """Emit the buffered thinking and text as items.

        Args:
            settled: The result's text, used only when no deltas arrived.

        Returns:
            A thinking item and a text item, each only when non-empty.
        """
        out: list[transcript_items.TranscriptItem] = []
        thinking = "".join(self._thinking).strip()
        self._thinking.clear()
        if thinking:
            out.append(transcript_items.TranscriptItem("thinking", body=thinking))
        streamed = "".join(self._text).strip()
        self._text.clear()
        self._spoke = self._spoke or bool(streamed)
        if text := streamed or settled.strip():
            self._last_texts.append(text)
            out.append(transcript_items.TranscriptItem("text", body=text))
        return out

    def settle_open_calls(self, why: str) -> list[transcript_items.TranscriptItem]:
        """Return the settled tools and verification attempts that did not return."""
        return self._calls.settle_open_calls(why)


def _land(
    out: list[transcript_items.TranscriptItem], item: transcript_items.TranscriptItem
) -> None:
    """Replace a verification in place, or append an item after dropping the one it supersedes."""
    if item.call_id:
        for i in range(len(out) - 1, -1, -1):
            earlier = out[i]
            if earlier.ok is None and earlier.call_id == item.call_id:
                if item.kind == "verify":
                    out[i] = item
                    return
                del out[i]
                break
    out.append(item)


def fold_transcript(
    events: list[dict[str, Any]], *, worker_dead: bool = False
) -> list[transcript_items.TranscriptItem]:
    """Fold a whole event stream into its conversation items, one per tool call.

    Args:
        events: The raw events, in order.
        worker_dead: The caller probed the worker and it is gone, so the calls still
            open at the end are settled as never returning.

    Returns:
        The items, in landing order.
    """
    fold = TranscriptFold(replaces_markers=True)
    out: list[transcript_items.TranscriptItem] = []
    for event in events:
        for item in fold.feed(event):
            _land(out, item)
    if worker_dead:
        for item in fold.settle_open_calls("the execution died"):
            _land(out, item)
    return out


def _outcome_word(item: transcript_items.TranscriptItem) -> str:
    """Return a tool item's bracket word: its verdict, or why it waits, else "running"."""
    if item.ok is None:
        return item.detail or "running"
    return "ok" if item.ok else "FAILED"


def restate(events: list[dict[str, Any]], *, worker_dead: bool = False) -> str:
    """Restate the conversation since the operator's last prompt or steer.

    Rendered from the journal, never a model call, so every surface answers
    `/restate` locally and free.

    Args:
        events: The raw events, in order.
        worker_dead: The caller probed the worker and it is gone.

    Returns:
        The operator's words, then assistant prose kept whole with tool calls and
        markers one line each; a notice when there is no operator input yet.
    """
    last: int | None = None
    for i, event in enumerate(events):
        if str(event.get("type", "")) in _OPERATOR_TEXT:
            last = i
    if last is None:
        return "nothing to restate: this session has no operator input yet"
    anchor = events[last]
    said = str(anchor.get(_OPERATOR_TEXT[str(anchor["type"])], "")).strip()
    lines = [f"you said: {transcript_text.clip(said, 200)}"]
    for item in fold_transcript(events[last:], worker_dead=worker_dead):
        if item.kind in ("thinking", "operator"):
            continue
        if item.kind == "text":
            body = item.body.strip()
            if body:
                lines.extend(("", body))
        elif item.kind == "tool":
            arg = f" {item.arg}" if item.arg else ""
            detail = f": {transcript_text.clip(item.detail, 80)}" if item.detail else ""
            lines.append(f"  [{_outcome_word(item)}] {item.name}{arg}{detail}")
        else:
            body = (item.detail if item.said else item.body or item.detail).strip()
            if body:
                lines.append(f"  {body}")
    if len(lines) == 1:
        lines.append("(nothing has happened since)")
    return "\n".join(lines)
