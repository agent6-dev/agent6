"""Pair the transcript's tool calls, verification attempts and approval prompts."""

from __future__ import annotations

import dataclasses
import pathlib
import shlex
from collections.abc import Mapping
from typing import Any, Literal

from agent6 import grammar, json_shape, terminal
from agent6.sessions import ipc_questions, journal_tools, objects
from agent6.viewmodel import events as viewmodel_events
from agent6.viewmodel import format, log_line, transcript_text

ItemKind = Literal[
    "thinking", "text", "tool", "verify", "commit", "marker", "done", "operator", "task"
]


@dataclasses.dataclass(frozen=True, slots=True)
class StoredChange:
    """One file a tool call wrote, naming the session objects that hold its text.

    Attributes:
        path: The workspace-relative path; absolute for a file outside the workspace.
        before: The object holding the text before the call; None for a created file.
        after: The object holding the text after the call; None for a deleted file.
    """

    path: str
    before: str | None
    after: str | None


def stored_changes(raw: object) -> tuple[StoredChange, ...]:
    """Return the file changes a `tool.result` journaled.

    Args:
        raw: The event's `changes`.

    Returns:
        One entry per well-formed change; none for a journal written before the field.
    """
    out: list[StoredChange] = []
    for entry in raw if json_shape.is_array(raw) else ():
        if not json_shape.is_object(entry) or not isinstance(path := entry.get("path"), str):
            continue
        ids: list[str | None] = []
        for side in (entry.get("before"), entry.get("after")):
            if side is None:
                ids.append(None)
            elif json_shape.is_object(side) and isinstance(ref := side.get("$object"), str):
                ids.append(ref)
            else:
                # A malformed side must not read as a create or a delete.
                break
        else:
            out.append(StoredChange(path, ids[0], ids[1]))
    return tuple(out)


def change_texts(
    change: StoredChange, objects_dir: pathlib.Path
) -> tuple[str | None, str | None] | None:
    """Return a file's text before and after the call, read from the session's objects.

    Args:
        change: The stored change.
        objects_dir: The session's object directory.

    Returns:
        The two texts, each None where the change names no object; None in place of both
        when a named object is missing, unreadable or not text (pruned history).
    """
    texts: list[str | None] = []
    for object_id in (change.before, change.after):
        stored = None
        if object_id is not None:
            try:
                stored = objects.materialize({"$object": object_id}, objects_dir)
            except objects.ObjectStoreError:
                return None
            if not isinstance(stored, str):
                return None
        texts.append(stored)
    return texts[0], texts[1]


@dataclasses.dataclass(frozen=True, slots=True)
class TranscriptItem:
    """One rendered conversation step; only the fields its `kind` needs are set.

    Attributes:
        kind: The item's kind.
        body: The thinking, text or marker prose; the final summary for `done`.
        name: The tool's name; the status label for `done`.
        arg: The tool's salient argument (a path, a pattern, a command); the end reason
            for `done`, which says whose sentence the body is.
        args_detail: The journaled argument preview for the expanded item. Empty when `arg`
            shows the whole preview.
        ok: The tool or run outcome; None while in flight or when not applicable.
        detail: The tool result's summary, the verify badge or the commit and done
            metadata; for a call in flight, why it waits ("awaiting approval").
        tail: A tool's captured output tail.
        network: The connections a command's proxy refused, as its result names them.
        call_id: The tool call or verification attempt identity, retained through its result; a
            retried provider error's identity, retained while the error repeats.
        changes: The files a settled edit or patch wrote, with references to their text.
        sha: A commit's full hash, which `detail` shows cut; empty when the journal holds it cut.
        finding_spans: Ordered half-open ranges of finding IDs in a review marker's body.
        said: For `done`: the execution's last texts are the body, so a view that shows both leaves
            the body out of the end line.
    """

    kind: ItemKind
    body: str = ""
    name: str = ""
    arg: str = ""
    ok: bool | None = None
    detail: str = ""
    tail: str = ""
    network: tuple[str, ...] = ()
    call_id: str = ""
    args_detail: str = ""
    changes: tuple[StoredChange, ...] = ()
    sha: str = ""
    finding_spans: tuple[tuple[int, int], ...] = ()
    said: bool = False


def _pending_key(event: dict[str, Any], name: str) -> int | str:
    """Return the pairing key of a tool event: the stamped call id, else the name."""
    cid = event.get("call_id")
    return cid if isinstance(cid, int) else name


def _error_tail(event: Mapping[str, Any]) -> str:
    """Return why a command or gate failed: its stderr tail, else its stdout tail."""
    tails = (str(event.get(key) or "").strip() for key in ("stderr_tail", "stdout_tail"))
    return next((tail for tail in tails if tail), "")


def queued_question_line(event: Mapping[str, Any]) -> str:
    """Return the line naming a question the model queued: its id, each question, its options."""
    asked = "; ".join(
        q.question + (f" (options: {', '.join(q.options)})" if q.options else "")
        for q in viewmodel_events.question_rows(event.get("questions"))
    )
    return f"{event.get('id', '')} queued: {asked}"


class PendingItems:
    """Pair tool calls, verification attempts and the prompts that gate them."""

    def __init__(self, *, escape_questions: bool = False) -> None:
        """Keep question text verbatim except in a terminal view."""
        self._escape_questions = escape_questions
        # Each call in flight, with the tail it settles with: an edit's hunk, a question's answers.
        self._pending: dict[int | str, tuple[TranscriptItem, str]] = {}
        # A finish call, kept back: the one that ends the session shows as the end line alone.
        self._finish: TranscriptItem | None = None
        self._gated: dict[str, int | str] = {}
        self._verifications: dict[str, int | str] = {}
        self._next_verify = 0

    def _question_text(self, text: str) -> str:
        """Return a question or its answer as this view shows it."""
        return terminal.escape_unprintable(text) if self._escape_questions else text

    def start_tool(self, event: dict[str, Any]) -> list[TranscriptItem]:
        """Start a dispatched call's in-flight item, kept until its result.

        Args:
            event: The `tool.call` event.

        Returns:
            The in-flight item, after a superseded same-key call's settled item when an
            id-less journal pairs by name; nothing for a finish tool, whose call is kept back.
        """
        name = str(event.get("name", ""))
        args = viewmodel_events.call_args(event)
        key = _pending_key(event, name)
        arg = transcript_text.salient_arg(args)
        detail = (
            ""
            if transcript_text.head_shows_every_arg(args)
            else terminal.scrub_terminal_controls(log_line.render_args_detail(args))
        )
        if name == "ask_user":
            arg, detail = self._question_text(arg), self._question_text(detail)
        pending = TranscriptItem("tool", name=name, arg=arg, call_id=str(key), args_detail=detail)
        if name in viewmodel_events.FINISH_TOOLS:
            self._finish = pending
            return []
        out: list[TranscriptItem] = []
        if key in self._pending:
            first, _tail = self._pending.pop(key)
            out.append(dataclasses.replace(first, ok=False, detail="no result (superseded)"))
        self._pending[key] = (pending, transcript_text.call_preview(name, args))
        out.append(pending)
        return out

    def settle_finish(self, detail: str, *, ok: bool) -> list[TranscriptItem]:
        """Settle the finish call kept back, which did not end the session.

        Args:
            detail: Why the session goes on.
            ok: Whether the finish was accepted.

        Returns:
            The settled call; nothing when none is kept back.
        """
        call, self._finish = self._finish, None
        return [dataclasses.replace(call, ok=ok, detail=detail)] if call is not None else []

    def call_items(self, etype: str, event: dict[str, Any]) -> list[TranscriptItem] | None:
        """Return the items for an event about a call in flight; None for any other event.

        A waiting prompt marks the call it gates and its answer releases it; a queued question
        gates nothing, so it and its late answer read as markers naming them. A refusal settles
        the finish call it answers.

        Args:
            etype: The event type.
            event: The event.

        Returns:
            The items, or None when the event is about no call.
        """
        if self._finish is not None and (refusal := transcript_text.end_refusal(event)):
            return self.settle_finish(refusal, ok=False)
        if etype == "question.prompt" and event.get("wait") is False:
            body = self._question_text(queued_question_line(event))
            return [TranscriptItem("marker", body=body)]
        if etype == "question.answer" and event.get("source") == "late":
            given = ", ".join(str(a) for a in (event.get("answers") or []))
            by = " by parent" if event.get("answered_by") == ipc_questions.PARENT else ""
            body = self._question_text(f"{event.get('id', '')} answered{by}: {given}")
            return [TranscriptItem("marker", body=body)]
        if etype in ("approval.prompt", "question.prompt"):
            why = "awaiting approval" if etype == "approval.prompt" else "awaiting answer"
            return self._mark_gated_call(event, why)
        if etype in ("approval.answer", "question.answer"):
            return self._release_gated_call(event)
        return None

    def _mark_gated_call(self, event: dict[str, Any], why: str) -> list[TranscriptItem]:
        """Re-emit the call a prompt gates, marked with why it waits.

        Args:
            event: The prompt event.
            why: The waiting detail.

        Returns:
            The marked item when the prompt changes a pending call.
        """
        key = event.get("call_id")
        if key is None:
            # The harness gate's prompt names no call: it gates the verification waiting on it.
            key = next(
                (
                    k
                    for k, (item, _) in reversed(self._pending.items())
                    if item.kind == "verify" and item.detail == "waiting for approval"
                ),
                None,
            )
        if not isinstance(key, (int, str)) or key not in self._pending:
            return []
        self._gated[str(event.get("id", ""))] = key
        previous, _ = self._pending[key]
        marked = self._redetail(key, why)
        return [] if marked == previous else [marked]

    def _release_gated_call(self, event: dict[str, Any]) -> list[TranscriptItem]:
        """Return an answered prompt's call re-emitted as running, nothing when none is gated."""
        key = self._gated.pop(str(event.get("id", "")), None)
        if key is None or key not in self._pending:
            return []
        raw = event.get("answers")
        answers = [str(a) for a in raw] if json_shape.is_array(raw) else []
        if any(a.strip() for a in answers):
            shown = [self._question_text(a) if a.strip() else "(no answer)" for a in answers]
            tail = "\n".join(format.numbered_answers(shown))
            self._pending[key] = (self._pending[key][0], tail)
        detail = "denied" if event.get("approved") is False else ""
        return [self._redetail(key, detail)]

    def _redetail(self, key: int | str, detail: str) -> TranscriptItem:
        """Return the pending call's item with a new detail, kept as the pending one."""
        pending, tail = self._pending[key]
        body = pending.body
        if pending.kind == "verify":
            detail = "waiting for approval" if detail == "awaiting approval" else detail
            body = transcript_text.verify_body(pending.arg, detail)
        marked = dataclasses.replace(pending, detail=detail, body=body)
        self._pending[key] = (marked, tail)
        return marked

    def verification(self, event: dict[str, Any]) -> TranscriptItem:
        """Return a verification item, replacing its model tool item when present."""
        starting = event.get("type") == "verify.start"
        verify_id = str(event.get("verify_id", ""))
        key: int | str | None = None
        if not starting:
            if verify_id:
                key = self._verifications.pop(verify_id, None)
            elif self._verifications:
                _, key = self._verifications.popitem()
        if key is None:
            cid = event.get("call_id")
            if isinstance(cid, int):
                key = cid
            elif "call_id" not in event:
                key = next(
                    (
                        k
                        for k, (it, _) in self._pending.items()
                        if it.kind == "tool" and it.name == "run_verify_command"
                    ),
                    None,
                )
        if key is None:
            self._next_verify += 1
            key = f"verify:{verify_id or self._next_verify}"
        previous = self._pending.pop(key, (TranscriptItem("verify", call_id=str(key)), ""))[0]
        cmd = event.get("command")
        command = shlex.join(str(a) for a in cmd) if json_shape.is_array(cmd) else previous.arg
        command = terminal.scrub_terminal_controls(command)
        if starting:
            detail = "waiting for approval" if event.get("approval_required") else ""
        elif previous.detail == "waiting for approval" and event.get("outcome") == "interrupted":
            detail = "approval interrupted, command did not run"
        else:
            detail = transcript_text.verify_result(event)
        item = dataclasses.replace(
            previous,
            kind="verify",
            name="run_verify_command",
            arg=command,
            body=transcript_text.verify_body(command, detail),
            detail=detail,
            ok=None if starting else event.get("exit_code") == 0,
            tail=terminal.scrub_terminal_controls(_error_tail(event))
            if not starting and event.get("exit_code") != 0
            else "",
        )
        if starting:
            self._verifications[verify_id or str(key)] = key
            self._pending[key] = (item, "")
        return item

    def complete_tool(self, event: dict[str, Any]) -> list[TranscriptItem]:
        """Settle a call with its result.

        Args:
            event: The `tool.result` event.

        Returns:
            The settled item; nothing for a finish that took effect or an unmatched result.
        """
        name = str(event.get("name", ""))
        ok = viewmodel_events.tool_result_ok(event.get("ok"))
        detail = str(event.get("summary", "")).strip()
        if name in viewmodel_events.FINISH_TOOLS:
            # A later row says whether the finish ends the session or went back to the model.
            error = terminal.scrub_terminal_controls(detail)
            return [] if ok else self.settle_finish(error, ok=False)
        key = _pending_key(event, name)
        if key not in self._pending:
            return []
        pending, substance = self._pending.pop(key)
        # A failure's tail is why; `ok` says only that the command ran. A pass's is its substance.
        if not ok or event.get("exit_code") not in (None, 0):
            tail = _error_tail(event)
        elif name in ("run_command", "run_metric_command"):
            tail = str(event.get("stdout_tail") or "").strip()
        elif name == "read_file":
            head = str(event.get("head_tail") or "")
            total = event.get("lines_total")
            tail = head.strip("\n")
            # At the cap the journal cannot say whether the last line was cut.
            cut = len(head) >= journal_tools.ToolResult.HEAD_MAX_CHARS
            if tail and total and (cut or head.count("\n") + 1 != total):
                tail += f"\n…({grammar.plural(total, 'line')})"
        else:
            tail = substance
        return [
            dataclasses.replace(
                pending,
                ok=ok,
                detail=terminal.scrub_terminal_controls(detail),
                tail=terminal.scrub_terminal_controls(tail),
                network=tuple(
                    terminal.scrub_terminal_controls(line)
                    for line in viewmodel_events.network_lines(event)
                ),
                changes=stored_changes(event.get("changes")),
            )
        ]

    def settle_open_calls(self, why: str) -> list[TranscriptItem]:
        """Settle every call still in flight as one that never returned.

        Args:
            why: The reason, "the execution ended" at an execution boundary or "the execution
                died" from a reader whose probe found the worker gone.

        Returns:
            The settled items.
        """
        out = [
            dataclasses.replace(
                pending,
                ok=False,
                detail=f"no result ({why})",
                body=transcript_text.verify_body(pending.arg, f"no result ({why})")
                if pending.kind == "verify"
                else pending.body,
            )
            for pending, _tail in self._pending.values()
        ]
        self._pending.clear()
        self._finish = None
        self._gated.clear()
        self._verifications.clear()
        return out
