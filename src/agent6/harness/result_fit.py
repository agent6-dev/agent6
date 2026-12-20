"""Fit tool results and verify notices to their wire limits and save the text behind each cut."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
from collections.abc import Callable
from typing import Literal

from agent6 import unicode_text
from agent6.harness.review import panel as review_panel
from agent6.prompts import notices
from agent6.providers import claude_code_wire
from agent6.sessions import journal, outputs
from agent6.tools import result_format, results

TOOL_RESULT_CAP_BYTES = 60_000
STREAM_CHARS = 20_000
VERIFY_OUTPUT_CHARS = 2_000

# Claude Code persists the result together with the turn's trailing notices.
CLAUDE_CODE_NOTICE_ROOM_BYTES = 4 * VERIFY_OUTPUT_CHARS + review_panel.REVIEW_NOTICE_BYTES + 4_000
CLAUDE_CODE_RESULT_CAP_BYTES = (
    claude_code_wire.CLAUDE_CODE_PERSIST_BYTES - CLAUDE_CODE_NOTICE_ROOM_BYTES
)

Stream = Literal["stdout", "stderr"]
STREAMS: tuple[Stream, Stream] = ("stdout", "stderr")
type Fitted = tuple[str, tuple[outputs.OutputRef, ...]]


@dataclasses.dataclass(frozen=True, slots=True)
class OutputStore:
    """Save text in one session and report failures to its journal."""

    session_dir: pathlib.Path | None = None
    emit: Callable[[journal.Event], None] | None = None

    def save(
        self, call_id: str, part: outputs.Part, text: str, *, complete: bool = True
    ) -> outputs.OutputRef | str:
        """Return the reference on success, or the reason without a host path on failure."""
        if self.session_dir is None:
            path = ""
            reason = error = "no session folder"
        else:
            try:
                digest = outputs.store(self.session_dir, text)
            except OSError as exc:
                digest = hashlib.sha256(text.encode()).hexdigest()
                path = str(self.session_dir / outputs.DIR_NAME / f"{digest}.txt")
                error = str(exc)
                reason = exc.strerror or error
            else:
                return outputs.OutputRef(
                    sha256=digest,
                    path=f"/agent6-outputs/{digest}.txt",
                    part=part,
                    unit="bytes" if part == "result" else "characters",
                    total=len(text.encode()) if part == "result" else len(text),
                    complete=complete,
                )
        if self.emit is not None:
            self.emit(
                journal.OutputWriteFailed(provider_tool_call_id=call_id, path=path, error=error)
            )
        return reason


NO_SESSION = OutputStore()


def _cut_line(total: int, kept: int, unit: str, saved: outputs.OutputRef | str) -> str:
    if isinstance(saved, str):
        where = f"full text not saved: {saved}"
    else:
        where = f"{'full' if saved.complete else 'partial'} text: {saved.path}"
    return f"... {total - kept} of {total} {unit} omitted; {where} ..."


def _json_bytes(text: str) -> int:
    return len(json.dumps(text, ensure_ascii=False).encode()) - 2


def _longest(limit: int, fits: Callable[[int], bool]) -> int:
    """Return the longest run of whole characters that fits."""
    lo, hi = 0, limit
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def cap_tool_result(
    content: str,
    *,
    tool_name: str,
    cap: int = TOOL_RESULT_CAP_BYTES,
    store: OutputStore = NO_SESSION,
    call_id: str = "",
) -> Fitted:
    """Return an envelope with three quarters of the available bytes at the head."""
    total = len(content.encode())
    if total <= cap:
        return content, ()
    saved = store.save(call_id, "result", content)

    def envelope(head: str, tail: str) -> str:
        kept = len(head.encode()) + len(tail.encode())
        return json.dumps(
            {
                "_tool_result_truncated": True,
                "tool": tool_name,
                "head": head,
                "cut": _cut_line(total, kept, "bytes", saved),
                "tail": tail,
            },
            ensure_ascii=False,
        )

    available = cap - len(envelope("", "").encode())
    prefix = available * 3 // 4
    suffix = available - prefix
    head = _longest(prefix, lambda n: _json_bytes(content[:n]) <= prefix)
    tail = _longest(suffix, lambda n: _json_bytes(content[-n:]) <= suffix)
    refs = () if isinstance(saved, str) else (saved,)
    return envelope(content[:head], content[len(content) - tail :]), refs


def _cut_text(text: str, saved: outputs.OutputRef | str, n: int) -> str:
    head = n // 4
    line = _cut_line(len(text), n, "characters", saved)
    return f"{text[:head]}\n{line}\n{text[len(text) - (n - head) :]}"


def verify_output(result: results.ExecResult, store: OutputStore) -> str:
    """Return joined output that fits after quoting, saving the text before quoting."""
    text = unicode_text.valid_unicode(f"{result.stdout}\n{result.stderr}".strip())
    if len(text) <= VERIFY_OUTPUT_CHARS and notices.body_chars(text) <= VERIFY_OUTPUT_CHARS:
        return text
    complete = all(
        result_format.capture_truncated(stream, result.stderr) is False
        for stream in (result.stdout, result.stderr)
    )
    saved = store.save("", "stdout", text, complete=complete)
    kept = _longest(
        min(len(text), VERIFY_OUTPUT_CHARS),
        lambda n: notices.body_chars(_cut_text(text, saved, n)) <= VERIFY_OUTPUT_CHARS,
    )
    return _cut_text(text, saved, kept)


def _shares(room: int, needs: dict[Stream, int]) -> dict[Stream, int]:
    """Return equal byte budgets, giving unused bytes to the other stream."""
    stdout = min(needs["stdout"], max(room // 2, room - needs["stderr"]))
    return {"stdout": stdout, "stderr": room - stdout}


def _fit_stream(text: str, source: outputs.OutputRef | str, share: int) -> str | None:
    """Return both ends of the stream, or None if even the cut line does not fit."""
    if _json_bytes(_cut_text(text, source, 0)) > share:
        return None
    n = _longest(
        min(len(text) - 1, STREAM_CHARS),
        lambda n: _json_bytes(_cut_text(text, source, n)) <= share,
    )
    return _cut_text(text, source, n)


def fit(
    content: str,
    result: results.ToolResult | None,
    *,
    tool_name: str,
    call_id: str,
    cap: int,
    store: OutputStore,
) -> Fitted:
    """Return the bounded text and its references, reserving non-stream fields first."""
    if not isinstance(result, results.ExecResult | results.MetricResult):
        return cap_tool_result(content, tool_name=tool_name, cap=cap, store=store, call_id=call_id)
    if max(len(result.stdout), len(result.stderr)) <= STREAM_CHARS and len(content.encode()) <= cap:
        return content, ()

    # Use the serialized values: the loop already repaired lone surrogates and added any note.
    wire = json.loads(content)
    streams: dict[Stream, str] = {part: wire[part] for part in STREAMS}
    wire.update(stdout="", stderr="")
    saved: dict[Stream, outputs.OutputRef | str] = {}
    # Apply the character limit first: even a cut stream can donate unused bytes.
    cuts = [part for part in STREAMS if len(streams[part]) > STREAM_CHARS]
    needs = {part: _json_bytes(text) for part, text in streams.items() if part not in cuts}
    if len(json.dumps(wire, ensure_ascii=False).encode()) >= cap:
        return cap_tool_result(content, tool_name=tool_name, cap=cap, store=store, call_id=call_id)
    while True:
        for part in cuts:
            text = streams[part]
            complete = result_format.capture_truncated(text, streams["stderr"]) is False
            saved[part] = store.save(call_id, part, text, complete=complete)
            wire[f"{part}_truncated"] = True
            needs[part] = _json_bytes(
                _cut_text(text, saved[part], min(len(text) - 1, STREAM_CHARS))
            )
        # Each cut can add a flag to the reservation once.
        shares = _shares(cap - len(json.dumps(wire, ensure_ascii=False).encode()), needs)
        cuts = [part for part in STREAMS if part not in saved and needs[part] > shares[part]]
        if not cuts:
            break

    for part, text in streams.items():
        if part not in saved:
            wire[part] = text
            continue
        wire[part] = _fit_stream(text, saved[part], shares[part])
        if wire[part] is None:
            return cap_tool_result(
                content, tool_name=tool_name, cap=cap, store=store, call_id=call_id
            )
    refs = tuple(ref for part in STREAMS if isinstance(ref := saved.get(part), outputs.OutputRef))
    return json.dumps(wire, ensure_ascii=False), refs
