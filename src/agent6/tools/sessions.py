# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Read this project's other sessions.

A run, a plan and an ask are all sessions, and their journals sit side by side under the
project's state dir. Read-only, and confined to the state dir by construction: a session is
named by id, resolved against the buckets on disk, so no path from the model reaches the
filesystem. Entry reads open the journal, not provider transcripts or credentials.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import itertools
import json
import os
import pathlib
from collections.abc import Generator, Iterator
from typing import TYPE_CHECKING, Any

import pydantic

from agent6 import json_shape, kinds, path_safety, terminal
from agent6.sandbox import ripgrep
from agent6.sessions import ipc_questions, manifest, shells
from agent6.sessions import layout as sessions_layout
from agent6.tools import results, schema, session_search, tool_errors

if TYPE_CHECKING:
    from agent6.tools import dispatch

# Who said what, from which field; settled events only (deltas repeat them), and every steer.
_SPEAKER = {
    "model.result": ("assistant", "text"),
    "session.start": ("user", "user_task"),
    "steer.injected": ("user", "text"),
    "steer.parent": ("parent", "text"),
}

_PREVIEW_CHARS = 200
_MAX_ROW_BYTES = 1 << 20
_OVERSIZE_NOTE = "(scan incomplete: one or more journal records over 1 MiB omitted)"


@dataclasses.dataclass(frozen=True, slots=True)
class Roster:
    """The sessions `read_session` lists, newest first.

    The roster is capped at `ROSTER_MAX`: uncapped, 2000 sessions render about 70k tokens.

    Attributes:
        briefs: The sessions shown.
        more: Whether older sessions were left out; `query` reaches them.
        incomplete: A skipped record could have matched the query.
    """

    briefs: tuple[SessionBrief, ...]
    more: bool
    incomplete: bool = False

    def page(
        self, max_chars: int, *, facts: session_search.Groups | None = None
    ) -> results.SessionsResult:
        """Return a bounded page, spending space on matching facts before sessions."""
        sessions = session_search.Groups(
            tuple("\n".join((b.line(), *b.entries)) for b in self.briefs),
            "newest",
            self.more,
            _OVERSIZE_NOTE if self.incomplete else "",
        )
        memory_lines: tuple[str, ...] = ()
        memory_count = 0
        if facts and facts.blocks:
            # Keep the first session identifiable even on a page filled by facts.
            reserve = sessions.first_line_cost()
            room = max_chars - reserve - bool(reserve)
            memory_lines, memory_count = facts.page(max(room, facts.notice_cost() + 1))
            max_chars -= len("\n".join(memory_lines)) + bool(reserve)
        lines, count = sessions.page(max_chars)
        return results.SessionsResult(lines, count, memory_lines, memory_count)


@dataclasses.dataclass(frozen=True, slots=True)
class SessionBrief:
    """One session as the roster shows it.

    Attributes:
        id: The session id.
        mode: The session's mode.
        task: The task on one line, cut at 120 characters with `…` marking the cut.
        started: The start timestamp.
        bucket: The bucket the session lives in; re-resolving it per brief makes a query O(N^2).
        entries: Matching journal lines and the fourth match's number, if any.
    """

    id: str
    mode: str
    task: str
    started: str
    bucket: str
    entries: tuple[str, ...] = ()

    def line(self) -> str:
        """Return the brief's roster line."""
        when = f" · {self.started[:16]}" if self.started else ""
        return f"[{self.id}] {self.mode}{when}: {self.task}"


@contextlib.contextmanager
def _state_fd(
    state_dir: pathlib.Path, path: pathlib.Path, *, directory: bool = False
) -> Generator[int]:
    """Open a record or bucket below the project state root without following links.

    Args:
        state_dir: The project's state root.
        path: The record or bucket below it.
        directory: Whether to open a directory instead of a regular file.

    Yields:
        The descriptor, valid until the context exits.
    """
    fd = path_safety.open_contained(
        path_safety.contain(state_dir, path.relative_to(state_dir)),
        os.O_RDONLY | (os.O_DIRECTORY if directory else 0),
    )
    try:
        yield fd
    finally:
        os.close(fd)


def _directories(state_dir: pathlib.Path) -> Iterator[tuple[sessions_layout.SessionLayout, float]]:
    """Yield session directories and their modification times without following links."""
    for bucket in sessions_layout.SESSION_BUCKETS:
        root = sessions_layout.bucket_dir(state_dir, bucket)
        try:
            with _state_fd(state_dir, root, directory=True) as fd, os.scandir(fd) as entries:
                dirs = [
                    (e.name, e.stat(follow_symlinks=False).st_mtime)
                    for e in entries
                    if e.is_dir(follow_symlinks=False)
                ]
        except (OSError, path_safety.ContainmentError):
            continue
        for sid, mtime in dirs:
            yield sessions_layout.SessionLayout(state_dir, sid, subdir=bucket), mtime


def resolve_reader_id(
    state_dir: pathlib.Path, session_id: str
) -> sessions_layout.SessionLayout | None:
    """Resolve an exact id or an unambiguous prefix inside the reader's project.

    Args:
        state_dir: The project state directory.
        session_id: The id or prefix supplied to the tool.

    Returns:
        The one matching session, or None.
    """
    matches = [
        layout for layout, _ in _directories(state_dir) if layout.session_id.startswith(session_id)
    ]
    matches = [layout for layout in matches if layout.session_id == session_id] or matches
    return matches[0] if len(matches) == 1 else None


def _visible_manifest(
    layout: sessions_layout.SessionLayout, family: sessions_layout.SessionLayout | None
) -> manifest.SessionManifest | None:
    """Return a readable manifest in scope, using recorded lineage rather than the id's shape."""
    try:
        with (
            _state_fd(layout.state_dir, layout.manifest_path) as fd,
            os.fdopen(fd, "rb", closefd=False) as record,
        ):
            m = manifest.SessionManifest.model_validate_json(record.read())
    except (OSError, path_safety.ContainmentError, pydantic.ValidationError):
        return None
    if m.version > manifest.MANIFEST_VERSION:
        return None
    if (
        family is not None
        and layout != family
        and (not m.parallel or m.parallel.parent != family.session_id)
    ):
        return None
    return m


def session_briefs(
    state_dir: pathlib.Path, *, family: sessions_layout.SessionLayout | None = None
) -> list[SessionBrief]:
    """Return visible sessions in this project, newest first."""
    found: list[tuple[float, SessionBrief]] = []
    for layout, mtime in _directories(state_dir):
        if (m := _visible_manifest(layout, family)) is None:
            continue
        found.append(
            (
                mtime,
                SessionBrief(
                    id=layout.session_id,
                    mode=m.mode or "?",
                    task=terminal.line_preview(" ".join(m.user_task.split()), limit=120),
                    started=m.start_ts,
                    bucket=layout.subdir,
                ),
            )
        )
    return [brief for _mtime, brief in sorted(found, key=lambda pair: -pair[0])]


def _journal(layout: sessions_layout.SessionLayout) -> Iterator[dict[str, object] | None]:
    """Yield journal objects in append order, or None for a record too large to inspect."""
    with (
        _state_fd(layout.state_dir, layout.logs_path) as fd,
        os.fdopen(fd, "rb", closefd=False) as rows,
    ):
        while row := rows.readline(_MAX_ROW_BYTES + 1):
            if len(row) > _MAX_ROW_BYTES:
                # Skip the whole row. Its prefix is not a record the reader can project.
                while row and not row.endswith(b"\n"):
                    row = rows.readline(_MAX_ROW_BYTES)
                yield None
                continue
            try:
                event: object = json.loads(row.decode("utf-8", errors="replace"))
            except (ValueError, RecursionError):
                continue  # a malformed record or a torn line in a live journal
            if json_shape.is_object(event):
                yield event


@dataclasses.dataclass(slots=True)
class Speech:
    """A journal's settled speech, read row by row in order.

    An answer's row holds only the id of its prompt, so the reader keeps the questions.

    Attributes:
        mode: The session's mode.
        asked: Each prompt's questions by its id; the latest prompt of an id wins.
    """

    mode: str
    asked: dict[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)

    def read(self, event: dict[str, object]) -> tuple[str, str] | None:
        """Return the next row's speaker and text, excluding side calls and streaming deltas."""
        etype = str(event.get("type", ""))
        if etype == "question.prompt":
            rows = event.get("questions")
            self.asked[str(event.get("id"))] = tuple(
                " ".join(str(row.get("question", "")).split())
                for row in (rows if json_shape.is_array(rows) else [])
                if json_shape.is_object(row)
            )
        elif etype == "question.answer":
            given = self.answers(event)
            return None if given is None else (given[0], "\n".join(given[1]))
        elif said := _SPEAKER.get(etype):
            speaker, field = said
            if etype == "model.result" and kinds.is_side_actor(
                str(event.get("actor", "")), mode=self.mode
            ):
                return None
            body = event.get(field)
            if isinstance(body, str) and body.strip():
                return speaker, body.strip()
        return None

    def answers(self, event: dict[str, object]) -> tuple[str, tuple[str, ...]] | None:
        """Return who answered a prompt and a line for each question, or None if nobody did."""
        rows = event.get("answers")
        answers = [str(row) for row in rows] if json_shape.is_array(rows) else []
        if event.get("unseen") is True or not any(answer.strip() for answer in answers):
            return None
        prompt_id = str(event.get("id"))
        lines: list[str] = []
        for question, answer in itertools.zip_longest(self.asked.get(prompt_id, ()), answers):
            asked = prompt_id if question is None else f'"{question}"'
            given = answer if answer and answer.strip() else "(no answer)"
            lines.append(f"answer to {asked}: {given}")
        speaker = "parent" if event.get("answered_by") == ipc_questions.PARENT else "user"
        return speaker, tuple(lines)


def conversation(layout: sessions_layout.SessionLayout, *, max_chars: int) -> str:
    """Return a session's conversation as plain text, oldest first.

    Truncation keeps the tail: the conclusion is what a later session wants, and the head is
    the task the roster already carries.

    Args:
        layout: The session's layout on disk.
        max_chars: The cap on the returned text, header included.

    Returns:
        The conversation, or a note when the journal is unreadable or empty.
    """
    lines: list[str] = []
    speech = Speech(kinds.bucket_mode(layout.subdir))
    incomplete = False
    try:
        for event in _journal(layout):
            if event is None:
                incomplete = True
                continue
            if said := speech.read(event):
                lines.append(f"{said[0]}: {said[1]}")
            elif tool := _tool_text(event):
                lines.append(f"[tool] {tool}")
                job = event.get("background_id")
                if event.get("type") == "tool.result" and isinstance(job, str):
                    record = shells.result_record(layout.session_dir / shells.SHELLS_DIR, job) or {}
                    if type(code := record.get("returncode")) is int:
                        lines.append(f"[shell] {job}: exit {code}")
    except (OSError, path_safety.ContainmentError) as exc:
        return f"(no readable journal: {exc})"
    if incomplete:
        lines.append(_OVERSIZE_NOTE)
    text = "\n\n".join(lines)
    if len(text) > max_chars:
        # The header counts against the cap.
        header = "... {cut} earlier characters elided ...\n\n"
        kept = max(max_chars - len(header.format(cut=len(text))), 0)
        text = header.format(cut=len(text) - kept) + text[-kept:] if kept else ""
    return text or "(this session recorded no conversation)"


def _value_text(value: object) -> str:
    """Return one bounded line of a recorded argument or summary."""
    try:
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    except RecursionError:
        return "(value too deeply nested)"
    return terminal.line_preview(text.replace("\n", r"\n"), limit=_PREVIEW_CHARS)


def _tool_text(event: dict[str, object]) -> str | None:
    """Return a journaled tool call, configured command or result for both readers."""
    etype = event.get("type")
    if etype == "metric.start" or (etype == "verify.start" and type(event.get("call_id")) is int):
        name = "run_metric_command" if etype == "metric.start" else "run_verify_command"
        return f"{name} argv={_value_text(event['command'])}" if "command" in event else name
    name = event.get("name")
    if not isinstance(name, str):
        return None
    label = _value_text(name)
    if etype == "tool.call":
        args = event.get("args_preview")
        if json_shape.is_object(args):
            return " ".join(
                [label, *(f"{_value_text(k)}={_value_text(v)}" for k, v in args.items())]
            )
        return label
    if etype == "tool.result":
        return f"{label} result: {_value_text(event.get('summary', '(no recorded summary)'))}"
    return None


def _entry(event: dict[str, object], speech: Speech) -> tuple[str, str] | None:
    """Return the kind and visible text of one numbered journal entry.

    The run that started a session is its `parent`: a steer it sent, an answer its model gave,
    and a task its model gave, which the dispatching run's own record calls `model`.

    Args:
        event: The journal row.
        speech: The journal's reader, which has read every earlier row.

    Returns:
        The entry, or None for a row that is no entry.
    """
    if said := speech.read(event):
        speaker, body = said
        kind = {"user": "operator", "parent": "parent"}.get(speaker, "model")
        if event.get("type") == "session.start":
            source = event.get("task_source")
            kind = {"operator": "operator", "model": "parent", "panel": "panel"}.get(
                str(source), "task"
            )
        return kind, body
    # The lookup is journaled before it runs. Its own traffic is never a lookup target.
    if event.get("name") != "read_session" and (tool := _tool_text(event)):
        return "tool", tool
    return None


def _matches(text: str, words: list[str]) -> bool:
    """Return whether the text holds every casefolded query word."""
    folded = text.casefold()
    return all(word in folded for word in words)


@dataclasses.dataclass(frozen=True, slots=True)
class _NumberedEntry:
    number: int
    when: str
    kind: str
    body: str

    @property
    def prefix(self) -> str:
        return f"#{self.number} {self.when} {self.kind}: "


@dataclasses.dataclass(slots=True)
class _Scan:
    """A journal's numbered entries, and the place of its first skipped record.

    A regex search reads a batch ahead of its page, so the reader keeps where the record lies.
    """

    layout: sessions_layout.SessionLayout
    gap: int | None = None  # the number of the last entry before the first skipped record

    def entries(self) -> Iterator[_NumberedEntry]:
        """Yield the entries, numbered before filtering."""
        speech = Speech(kinds.bucket_mode(self.layout.subdir))
        number = 0
        for event in _journal(self.layout):
            if event is None:
                if self.gap is None:
                    self.gap = number
            elif entry := _entry(event, speech):
                number += 1
                try:
                    ts = datetime.datetime.fromisoformat(str(event.get("ts", "")))
                    when = ts.strftime("%H:%M")
                except ValueError:
                    when = "--:--"
                yield _NumberedEntry(number, when, *entry)

    def incomplete(self, end: int | None) -> bool:
        """Return whether a record was skipped before entry `end`, or anywhere with no end."""
        return self.gap is not None and (end is None or self.gap < end)


def read_entries(
    layout: sessions_layout.SessionLayout,
    args: schema.ReadSessionInput,
    regex: session_search.Regex | None = None,
) -> results.SessionEntriesResult:
    """Read a bounded page, numbering the entries before filtering.

    Args:
        layout: The session resolved from the project's roster of ids.
        args: The entry range, filters and character budget.
        regex: The call's pattern, matched in an entry's body; None matches the query's words.

    Returns:
        The page, plus the first omitted match's number when there is another page.
    """
    matches: list[tuple[int, str]] = []
    used = 0
    next_start = None
    words: list[str] = [] if regex is not None else args.query.casefold().split()
    scan = _Scan(layout)
    found = (
        entry
        for entry in scan.entries()
        if entry.number >= args.start and (not args.kinds or entry.kind in args.kinds)
    )
    if regex is not None:
        found = (entry for entry, _ in regex.find(found, lambda entry: entry.body))
    try:
        for entry in found:
            line = entry.prefix + entry.body
            if words and not _matches(line, words):
                continue
            cost = len(line) + bool(matches)
            if len(matches) == args.limit or (matches and used + cost > args.max_chars):
                next_start = entry.number
                break
            matches.append((entry.number, line))
            used += cost
    except (OSError, path_safety.ContainmentError) as exc:
        return results.SessionEntriesResult(f"(no readable journal: {exc})"[: args.max_chars])
    incomplete = scan.incomplete(next_start)
    if not matches:
        return results.SessionEntriesResult(
            _OVERSIZE_NOTE if incomplete else "(no matching entries)"
        )
    prefix = _OVERSIZE_NOTE + "\n" if incomplete else ""
    # A late notice may displace matches. Put whole entries on the next page when possible.
    while len(matches) > 1 and used + len(prefix) > args.max_chars:
        next_start, last = matches.pop()
        used -= len(last) + 1
    text = prefix + "\n".join(line for _, line in matches)
    if len(text) > args.max_chars:
        text = text[: args.max_chars - 1] + "…"
    return results.SessionEntriesResult(text, next_start)


def roster(
    state_dir: pathlib.Path,
    query: str,
    *,
    family: sessions_layout.SessionLayout | None = None,
    regex: session_search.Regex | None = None,
) -> Roster:
    """Return the sessions to show, newest first: every one, or those matching a query.

    Args:
        state_dir: The project's state dir.
        query: Words matched against the task or one visible entry.
        family: Limit the roster to this session and its direct children.
        regex: The call's pattern, matched in place of the words.

    Returns:
        The roster, cut at `ROSTER_MAX`.
    """
    briefs = session_briefs(state_dir, family=family)
    words = query.casefold().split()
    if not words and regex is None:
        return Roster(
            briefs=tuple(briefs[: schema.ROSTER_MAX]), more=len(briefs) > schema.ROSTER_MAX
        )
    hits: list[SessionBrief] = []
    incomplete = False
    for brief in briefs:
        if len(hits) > schema.ROSTER_MAX:
            break  # one past the cap: enough to know there are more
        layout = sessions_layout.SessionLayout(state_dir, brief.id, subdir=brief.bucket)
        entries, skipped = _journal_matches(layout, brief.task, words, regex)
        incomplete |= skipped
        if entries is not None:
            hits.append(dataclasses.replace(brief, entries=entries))
    return Roster(tuple(hits[: schema.ROSTER_MAX]), len(hits) > schema.ROSTER_MAX, incomplete)


def _match_window(body: str, words: list[str], offset: int | None = None) -> str:
    """Return one line around a regex match at `offset`, else around the earliest query word."""
    text = " ".join(body.split())
    if len(text) <= _PREVIEW_CHARS:
        return text
    if offset is not None:
        # Joining runs of whitespace moves the match: a mark put at its offset moves with it.
        pos = len(" ".join(f"{body[:offset]}x".split())) - 1
    else:
        folded = text.casefold()
        pos = min(folded.index(word) for word in words)
        if len(folded) != len(text):
            # A casefold can expand a character. Slice the original at its own offset.
            folded_end = 0
            for index, char in enumerate(text):
                folded_end += len(char.casefold())
                if folded_end > pos:
                    pos = index
                    break
    start = min(max(0, pos - _PREVIEW_CHARS // 2), len(text) - _PREVIEW_CHARS)
    end = start + _PREVIEW_CHARS
    return ("… " if start else "") + text[start:end] + (" …" if end < len(text) else "")


def _journal_matches(
    layout: sessions_layout.SessionLayout,
    task: str,
    words: list[str],
    regex: session_search.Regex | None,
) -> tuple[tuple[str, ...] | None, bool]:
    """Search one session's task, then its journal.

    Args:
        layout: The session searched.
        task: The session's task, the first text read.
        words: Casefolded words, all in one text for a match.
        regex: The call's pattern, matched in place of the words.

    Returns:
        The first three previews and the fourth match's number, or None without a match;
        then whether a record was skipped before the search ended.
    """
    scan = _Scan(layout)

    def texts() -> Iterator[_NumberedEntry | None]:
        yield None  # the task
        # A task can still match without a readable journal.
        with contextlib.suppress(OSError, path_safety.ContainmentError):
            yield from scan.entries()

    def text(item: _NumberedEntry | None) -> str:
        return task if item is None else item.body

    found: Iterator[tuple[_NumberedEntry | None, int | None]] = (
        ((item, None) for item in texts() if _matches(text(item), words))
        if regex is None
        else regex.find(texts(), text)
    )
    lines: list[str] = []
    matched = False
    end = None
    for item, offset in found:
        matched = True
        if item is None:
            continue  # The task's own line shows it: it takes none of the three previews.
        if len(lines) == 3:
            lines.append(f"  more matches from #{item.number}")
            end = item.number
            break
        lines.append(f"  {item.prefix}{_match_window(item.body, words, offset)}")
    return (tuple(lines) if matched else None), scan.incomplete(end)


def _family_page(
    bound: sessions_layout.SessionLayout | None,
    args: schema.ReadSessionInput,
    regex: session_search.Regex | None,
    *,
    local: pathlib.Path,
) -> results.SessionsResult | results.SessionEntriesResult:
    """Read records in the same store as this run's bound journal.

    Args:
        bound: The run's own session, when one is bound.
        args: The tool's input.
        regex: The call's pattern, matched in place of the query's words.
        local: The project's state dir; an id prefix resolves only in a store that is local.

    Returns:
        The family roster or one member's page.

    Raises:
        ToolError: The id names no readable member of the family.
    """
    if not args.id:
        if bound is None:
            return results.SessionsResult((), 0)
        listed = roster(bound.state_dir, args.query, family=bound, regex=regex)
        return listed.page(args.max_chars)
    if bound is not None:
        target = resolve_reader_id(bound.state_dir, args.id)
        if (
            target
            and (local == bound.state_dir or target.session_id == args.id)
            and (target == bound or _visible_manifest(target, bound) is not None)
        ):
            return read_entries(target, args, regex)
    raise tool_errors.ToolError(
        f'session {args.id!r} is not readable in this run (harness.memory = "off")'
    )


def read_session(
    ctx: dispatch.ToolContext, raw: dict[str, Any]
) -> results.SessionsResult | results.SessionEntriesResult:
    """List the project's sessions or read entries from one journal.

    Args:
        ctx: The project state directory and the current session.
        raw: The tool call's arguments.

    Returns:
        The roster or the selected page.

    Raises:
        ToolError: No state dir was wired, or the session does not exist.
    """
    args = schema.ReadSessionInput.model_validate(raw)
    if ctx.state_dir is None:
        raise tool_errors.ToolError("read_session needs the project state dir; none was wired")
    regex = None
    if args.regex:
        if (rg := ripgrep.path()) is None:
            raise tool_errors.ToolError(
                "regex needs ripgrep: this install bundles no rg and PATH holds none;"
                " without regex, query matches words"
            )
        regex = session_search.Regex(args.query, rg)
    bound = sessions_layout.layout_of(ctx.session_dir) if ctx.session_dir is not None else None
    if bound and (bound.session_dir != ctx.session_dir or bound.session_id != ctx.session_id):
        bound = None
    if args.id and bound and args.id == bound.session_id:
        return read_entries(bound, args, regex)
    if ctx.config.harness.memory == "off":
        return _family_page(bound, args, regex, local=ctx.state_dir)
    if not args.id:
        listed = roster(ctx.state_dir, args.query, regex=regex)
        facts = session_search.memory_matches(ctx.state_dir, args.query, regex)
        return listed.page(args.max_chars, facts=facts)
    if bound and bound.state_dir != ctx.state_dir:
        origin = resolve_reader_id(bound.state_dir, args.id)
        if origin is not None and origin.session_id == args.id:
            return read_entries(origin, args, regex)
    layout = resolve_reader_id(ctx.state_dir, args.id)
    if layout is None:
        raise tool_errors.ToolError(f"no session {args.id!r} in this project")
    return read_entries(layout, args, regex)


def list_findings(ctx: dispatch.ToolContext, raw: dict[str, Any]) -> results.FindingsResult:
    """List the session's findings: the open ones, or every one with `all`.

    Args:
        ctx: The session id and its findings reader.
        raw: The tool call's arguments.

    Returns:
        The findings.

    Raises:
        ToolError: No reader was wired, or the journal is unreadable.
    """
    args = schema.ListFindingsInput.model_validate(raw)
    if ctx.findings is None:
        raise tool_errors.ToolError("list_findings needs the session's journal; none was wired")
    listed = dataclasses.replace(
        ctx.findings(),
        session_id=ctx.session_id,
    )
    if args.all:
        return listed
    return dataclasses.replace(
        listed, findings=tuple(f for f in listed.findings if f.status == "open")
    )
