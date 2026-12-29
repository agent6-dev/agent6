"""Render materialized session transcripts as Markdown or JSON."""

from __future__ import annotations

import json
import pathlib
import sys

from agent6 import kinds, paths
from agent6.sessions import id, journal_context, journal_model, objects, retention
from agent6.sessions import layout as sessions_layout
from agent6.ui.cli import common
from agent6.viewmodel import events, tail, transcript_render


def parse_seq_window(spec: str) -> tuple[int, int] | None:
    """Parse a `--seq` window: "" for all, "5" for one call, "3-7" for a range.

    Args:
        spec: The `--seq` value.

    Returns:
        `(first, last)`, or None for all.

    Raises:
        ValueError: The spec is junk or reversed.
    """
    spec = spec.strip()
    if not spec:
        return None
    if "-" in spec:
        a, b = spec.split("-", 1)
        lo, hi = int(a), int(b)
        if lo > hi:
            raise ValueError(f"reversed window {spec!r}")
        return lo, hi
    n = int(spec)
    return n, n


def transcript_layout(
    cwd: pathlib.Path, session_id: str, *, as_json: bool
) -> sessions_layout.SessionLayout | int:
    """Resolve the session whose transcripts to render.

    Args:
        cwd: The repo.
        session_id: The id, or "" for the newest session with transcripts or a prune receipt.
        as_json: The caller prints JSON, so finding no transcript is an error.

    Returns:
        The layout, or the exit code after a printed error or the line that there is none.
    """
    if session_id:
        try:
            return common.resolve_session_layout(cwd, session_id)
        except id.SessionIdError as exc:
            common.error(f"{exc}")
            return 2
    found = common.newest_layout_holding(cwd, "transcripts", "pruned.json")
    if found is None:
        if common.resolve_target("") is None:
            return 2
        if as_json:
            common.error(f"no sessions with transcripts under {paths.state_dir(cwd)}")
            return 2
        print(common.nothing_yet("sessions with transcripts"))
        return 0
    print(f"[agent6] transcript for most recent session: {found.session_id}", file=sys.stderr)
    return found


def _journaled_calls(logs: pathlib.Path, mode: str) -> tuple[dict[str, list[str]], set[str]]:
    """Read which calls follow a restart and which write a compaction's summary.

    A restart matches the next driving call, even if that call's transcript is lost.

    Args:
        logs: The event journal.
        mode: The session mode used to identify driving actors.

    Returns:
        Restart labels in journal order, keyed by model call id, then the ids of the calls that
        write a summary.
    """
    restarts: dict[str, list[str]] = {}
    summaries: set[str] = set()
    labels: list[str] = []
    for event in tail.tail_events(logs, follow=False):
        kind = event.get("type")
        summaries |= events.summary_calls(event)
        if kind == journal_context.CompactCleared.TYPE:
            labels.append("context cleared")
        elif kind == journal_context.CompactSummarizeDone.TYPE:
            labels.append("context summarized")
        elif kind == journal_context.CompactColdStart.TYPE and event.get("action") == "truncate":
            labels.append("context truncated")
        elif kind == journal_model.ModelCall.TYPE and transcript_render.drives_conversation(
            event, mode=mode, summaries=summaries
        ):
            if labels and isinstance(identity := event.get("model_call_id"), str):
                restarts[identity] = labels
            labels = []
    return restarts, summaries


def _say_none(layout: sessions_layout.SessionLayout, *, as_json: bool, pruned: bool) -> int:
    """Say that no transcript of the session loaded.

    Args:
        layout: The session.
        as_json: The caller prints JSON, so having none is an error.
        pruned: A printed notice already says that they were pruned.

    Returns:
        The exit code: 0 when the session holds none and the caller prints text, else 2.
    """
    if as_json:
        if not pruned:
            common.error(f"session {layout.session_id} has no transcripts")
        return 2
    # The load skips a file it cannot read, and that is not an absent transcript.
    if any(layout.transcripts_dir.glob("*.json")):
        common.error(f"no transcript in session {layout.session_id} could be read")
        return 2
    print(f"no transcripts in session {layout.session_id}.")
    return 0


def cmd_transcript(
    session_id: str, *, as_json: bool, no_thinking: bool, tools: str, seq: str
) -> int:
    """Render a session's full LLM conversation from its lossless per-call transcripts.

    The transcripts supply the requests, responses and attempt outcomes.
    Markdown adds recorded context clears, summaries and cold-start truncations from logs.jsonl.
    `agent6 attach` and `history search` are the terse event timeline.

    Args:
        session_id: The session, or "" for the newest with transcripts.
        as_json: Print materialized attempt records as JSON.
        no_thinking: Leave the thinking blocks out.
        tools: How much of each tool call to show.
        seq: The `--seq` call window.

    Returns:
        The exit code; 2 for a bad window or one that holds no call, a session that cannot be
        resolved, transcripts that cannot be read, or no transcripts with `as_json`.
    """
    try:
        window = parse_seq_window(seq)
        layout = transcript_layout(pathlib.Path.cwd(), session_id, as_json=as_json)
        if isinstance(layout, int):
            return layout
        pruned = retention.read_pruned(layout.session_dir)
        if pruned is not None:
            common.note(pruned.notice(layout.session_id))
        transcripts = transcript_render.load_transcripts(layout.transcripts_dir)
    except ValueError as exc:
        common.error(
            str(exc)
            if isinstance(exc, (objects.ObjectStoreError, retention.RetentionError))
            else f"--seq expects N or N-M with N <= M, got {seq!r}"
        )
        return 2
    if not transcripts:
        return _say_none(layout, as_json=as_json, pruned=pruned is not None)

    # Fold the full set (the per-seq walk needs every call), then window the messages.
    mode = kinds.bucket_mode(layout.subdir)
    messages: list[transcript_render.Message] = []
    calls = {transcript_render.transcript_seq(t) for t in transcripts}
    if not as_json:
        restarts, summaries = _journaled_calls(layout.logs_path, mode)
        messages = transcript_render.fold_conversation(
            transcripts, mode=mode, restarts=restarts, summaries=summaries
        )
        calls = {t.seq for t in messages} | {
            transcript_render.transcript_seq(t)
            for t in transcripts
            if transcript_render.drives_conversation(t, mode=mode, summaries=summaries)
        }
    if not calls:
        # A review-only dir: every round-trip is a side-call reviewer, so the fold prints nothing.
        print(
            f"session {layout.session_id} has only side-call transcripts (reviewers /"
            " compaction); --json dumps their materialized records.",
            file=sys.stderr,
        )
        return 2
    first, last = min(calls), max(calls)
    lo, hi = window or (first, last)
    if not any(lo <= call <= hi for call in calls):
        asked = f"call {lo}" if lo == hi else f"calls {lo}-{hi}"
        common.error(
            f"no {asked} in session {layout.session_id}; its calls run from {first} to {last}"
        )
        return 2
    if as_json:
        records = [t for t in transcripts if lo <= transcript_render.transcript_seq(t) <= hi]
        print(json.dumps(records, indent=2, ensure_ascii=False))
    else:
        print(
            transcript_render.render_markdown(
                [t for t in messages if lo <= t.seq <= hi],
                session_id=layout.session_id,
                show_thinking=not no_thinking,
                tools=tools,
            ),
            end="",
        )
    return 0
