# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for the stdlib JSONL tail-follower."""

from __future__ import annotations

import json
import pathlib
import threading
import time

import pytest

from agent6.sessions import event_log, journal
from agent6.viewmodel import tail as viewmodel_tail


def test_tail_yields_existing_lines_in_non_follow_mode(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "logs.jsonl"
    p.write_text(
        json.dumps({"type": "session.start"}) + "\n" + json.dumps({"type": "session.stop"}) + "\n",
        encoding="utf-8",
    )
    out = list(viewmodel_tail.tail_events(p, follow=False))
    assert [e["type"] for e in out] == ["session.start", "session.stop"]


def test_tail_yields_final_line_without_trailing_newline(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "logs.jsonl"
    p.write_text(
        json.dumps({"type": "session.start"}) + "\n" + json.dumps({"type": "session.stop"})
    )
    out = list(viewmodel_tail.tail_events(p, follow=False))
    assert [e["type"] for e in out] == ["session.start", "session.stop"]


def test_tail_skips_malformed_lines(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "logs.jsonl"
    p.write_text(
        json.dumps({"type": "a"}) + "\n" + "{not json\n" + json.dumps({"type": "b"}) + "\n",
        encoding="utf-8",
    )
    out = list(viewmodel_tail.tail_events(p, follow=False))
    assert [e["type"] for e in out] == ["a", "b"]


def test_tail_skips_non_dict_json(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "logs.jsonl"
    p.write_text("[]\n" + json.dumps({"type": "x"}) + "\n", encoding="utf-8")
    out = list(viewmodel_tail.tail_events(p, follow=False))
    assert [e["type"] for e in out] == ["x"]


def test_tail_returns_when_file_missing_and_not_follow(tmp_path: pathlib.Path) -> None:
    out = list(viewmodel_tail.tail_events(tmp_path / "missing", follow=False))
    assert out == []


def test_tail_does_not_stop_at_a_run_end_a_resume_superseded(tmp_path: pathlib.Path) -> None:
    # A resume appends events AFTER session.stop (no second end yet while it runs).
    # A watcher opening the log mid-resume must stream past the stale end, not
    # close on it and show the run as finished while it is live again.
    p = tmp_path / "logs.jsonl"
    p.write_text(
        json.dumps({"type": "session.start"})
        + "\n"
        + json.dumps({"type": "session.stop", "reason": "steer_abort"})
        + "\n"
        + json.dumps({"type": "session.resume"})
        + "\n"
        + json.dumps({"type": "model.call"})
        + "\n",
        encoding="utf-8",
    )
    out = list(viewmodel_tail.tail_events(p, follow=False, stop_when_finished=True))
    assert [e["type"] for e in out] == [
        "session.start",
        "session.stop",
        "session.resume",
        "model.call",
    ]


def _torn_utf8_line() -> tuple[bytes, bytes]:
    """A JSON line split in the middle of a multibyte UTF-8 sequence."""
    full = json.dumps({"type": "model.text_delta", "text": "café"}, ensure_ascii=False).encode()
    cut = full.rindex(b"\xc3\xa9") + 1
    return full[:cut], full[cut:]


def test_tail_survives_torn_utf8_tail(tmp_path: pathlib.Path) -> None:
    # Writers flush >8KB lines in multiple syscalls, so a poll can hit EOF in
    # the middle of a multibyte UTF-8 sequence. The complete lines must come
    # through and the torn tail must not raise UnicodeDecodeError.
    p = tmp_path / "logs.jsonl"
    head, _rest = _torn_utf8_line()
    p.write_bytes(json.dumps({"type": "session.start"}).encode() + b"\n" + head)
    out = list(viewmodel_tail.tail_events(p, follow=False))
    assert [e["type"] for e in out] == ["session.start"]


def test_tail_completes_torn_utf8_line_across_polls(tmp_path: pathlib.Path) -> None:
    # Follow mode: the torn byte tail stays pending and yields once the rest of
    # the line (including the newline) arrives.
    p = tmp_path / "logs.jsonl"
    head, rest = _torn_utf8_line()
    p.write_bytes(json.dumps({"type": "first"}).encode() + b"\n" + head)

    def writer() -> None:
        time.sleep(0.3)
        with p.open("ab") as fh:
            fh.write(rest + b"\n")
            fh.write(json.dumps({"type": "session.stop"}).encode() + b"\n")
            fh.flush()

    t = threading.Thread(target=writer, daemon=True)
    t.start()
    out = list(viewmodel_tail.tail_events(p, follow=True, poll_s=0.05, stop_when_finished=True))
    t.join(timeout=2)
    assert [e["type"] for e in out] == ["first", "model.text_delta", "session.stop"]
    assert out[1]["text"] == "café"


def test_follow_cancels_via_should_stop(tmp_path: pathlib.Path) -> None:
    """The consumer thread joins promptly once should_stop flips, on a run that never ends."""
    p = tmp_path / "logs.jsonl"
    p.write_text(json.dumps({"type": "first"}) + "\n", encoding="utf-8")
    flag = threading.Event()
    seen: list[str] = []

    def consume() -> None:
        for e in viewmodel_tail.tail_events(p, follow=True, poll_s=0.05, should_stop=flag.is_set):
            seen.append(str(e["type"]))

    t = threading.Thread(target=consume, daemon=True)
    t.start()
    time.sleep(0.3)
    assert t.is_alive()  # idle-following, not terminated
    flag.set()
    t.join(timeout=2)
    assert not t.is_alive()
    assert seen == ["first"]


def test_should_stop_still_hands_over_what_was_appended(tmp_path: pathlib.Path) -> None:
    """The follow drains the last events of a worker that exited within one poll, then returns."""
    p = tmp_path / "logs.jsonl"
    p.write_text(json.dumps({"type": "first"}) + "\n", encoding="utf-8")
    polls = {"n": 0}

    def _dead_after_writing_the_end() -> bool:
        polls["n"] += 1
        if polls["n"] == 2:  # between polls: the worker's last events land, then it exits
            with p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"type": "done"}) + "\n")
                fh.write(json.dumps({"type": "session.stop"}) + "\n")
            return True
        return polls["n"] > 2

    got = [
        e["type"]
        for e in viewmodel_tail.tail_events(
            p, follow=True, poll_s=0.01, should_stop=_dead_after_writing_the_end
        )
    ]
    assert got == ["first", "done", "session.stop"]


def test_tail_follows_appended_lines(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "logs.jsonl"
    p.write_text(json.dumps({"type": "first"}) + "\n", encoding="utf-8")

    def writer() -> None:
        time.sleep(0.3)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"type": "second"}) + "\n")
            fh.flush()
        time.sleep(0.2)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"type": "session.stop"}) + "\n")
            fh.flush()

    t = threading.Thread(target=writer, daemon=True)
    t.start()
    out = list(viewmodel_tail.tail_events(p, follow=True, poll_s=0.05, stop_when_finished=True))
    t.join(timeout=2)
    assert [e["type"] for e in out] == ["first", "second", "session.stop"]


def test_logtail_reads_only_new_events_incrementally(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "logs.jsonl"
    p.write_text(json.dumps({"type": "a"}) + "\n", encoding="utf-8")
    tail = viewmodel_tail.LogTail(p)
    assert [e["type"] for e in tail.read()] == ["a"]
    assert tail.read() == []  # nothing new
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "b"}) + "\n")
    assert [e["type"] for e in tail.read()] == ["b"]  # only the appended event


def test_logtail_holds_a_partial_line_until_its_newline(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "logs.jsonl"
    p.write_bytes(b'{"type": "a"}\n{"type": "b"')  # second line has no newline yet
    tail = viewmodel_tail.LogTail(p)
    assert [e["type"] for e in tail.read()] == ["a"]  # the torn line is withheld
    with p.open("a", encoding="utf-8") as fh:
        fh.write("}\n")
    assert [e["type"] for e in tail.read()] == ["b"]  # completed on the next read


@pytest.mark.parametrize("fragment_size", [1, 4096])
def test_logtail_rereads_a_healed_fragment_without_replaying_complete_lines(
    tmp_path: pathlib.Path, fragment_size: int
) -> None:
    """A heal can shrink or regrow past the pending bytes without losing the next event."""
    path = tmp_path / "logs.jsonl"
    event_log.EventSink(path).emit(journal.LoopNote(text="old"))
    with path.open("ab") as fh:
        fh.write(b"x" * fragment_size)
    reader = viewmodel_tail.LogTail(path)
    assert [event["text"] for event in reader.read()] == ["old"]

    resumed = event_log.EventSink(path)
    resumed.emit(journal.LoopNote(text="new"))
    resumed.emit(
        journal.SessionStop(
            execution_id="execution",
            reason="finish_session",
            last_turn=1,
            verification="passed",
        )
    )

    events = reader.read()
    assert [event["type"] for event in events] == ["loop.note", "session.stop"]
    assert events[0]["text"] == "new"
    assert not reader.rewound
    assert reader.read() == []


@pytest.mark.parametrize("fragment_size", [1, 4096])
def test_follow_rereads_a_healed_fragment_from_the_last_complete_line(
    tmp_path: pathlib.Path, fragment_size: int
) -> None:
    """The follow reader drops stale partial bytes and reports repaired event offsets."""
    path = tmp_path / "logs.jsonl"
    event_log.EventSink(path).emit(journal.LoopNote(text="old"))
    first_end = path.stat().st_size
    with path.open("ab") as fh:
        fh.write(b"x" * fragment_size)
    stop = threading.Event()
    positions: list[int] = []
    reader = viewmodel_tail.tail_events(
        path, poll_s=0, should_stop=stop.is_set, on_position=positions.append
    )
    assert next(reader)["text"] == "old"

    resumed = event_log.EventSink(path)
    resumed.emit(journal.LoopNote(text="new"))
    second_end = path.stat().st_size
    resumed.emit(
        journal.SessionStop(
            execution_id="execution",
            reason="finish_session",
            last_turn=1,
            verification="passed",
        )
    )
    stop.set()

    events = list(reader)
    assert [event["type"] for event in events] == ["loop.note", "session.stop"]
    assert events[0]["text"] == "new"
    assert positions == [first_end, second_end, path.stat().st_size]


def test_logtail_missing_file_is_empty(tmp_path: pathlib.Path) -> None:
    assert viewmodel_tail.LogTail(tmp_path / "nope.jsonl").read() == []


def test_stop_when_finished_stops_at_a_lone_run_end(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "logs.jsonl"
    p.write_text(
        '{"type": "session.start"}\n'
        '{"type": "tool.call", "name": "x"}\n'
        '{"type": "session.stop", "reason": "finish_session"}\n',
        encoding="utf-8",
    )
    out = list(viewmodel_tail.tail_events(p, follow=True, stop_when_finished=True))
    assert [e["type"] for e in out] == ["session.start", "tool.call", "session.stop"]


def test_stop_when_finished_follows_through_a_resumed_run(tmp_path: pathlib.Path) -> None:
    # A stop then resume shares one log: two session.stop events. stop_when_finished must
    # follow past the intermediate one (steer_abort) to the final one, not halt at
    # the stop -- else a watcher of a resumed run wrongly shows "stopped".
    p = tmp_path / "logs.jsonl"
    p.write_text(
        '{"type": "session.start"}\n'
        '{"type": "session.stop", "reason": "steer_abort"}\n'
        '{"type": "model.call"}\n'
        '{"type": "session.stop", "reason": "finish_session"}\n',
        encoding="utf-8",
    )
    out = list(viewmodel_tail.tail_events(p, follow=True, stop_when_finished=True))
    assert [e.get("reason") for e in out if e["type"] == "session.stop"] == [
        "steer_abort",
        "finish_session",
    ]
    assert out[-1]["reason"] == "finish_session"  # stopped at the final end, not the stop


def test_start_at_yields_a_line_appended_before_the_tail_attached(tmp_path: pathlib.Path) -> None:
    """A line appended between the caller's offset measure and the tail's open is yielded.

    Measured at attach time, a resumed ACP turn's first tool call never reached the editor.
    """
    path = tmp_path / "logs.jsonl"
    path.write_text(
        '{"type": "session.start"}\n{"type": "tool.call", "call_id": 1}\n', encoding="utf-8"
    )
    offset = viewmodel_tail.journal_size(path)
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"type": "session.resume"}\n{"type": "tool.call", "call_id": 2}\n')

    events = list(viewmodel_tail.tail_events(path, follow=False, start_at=offset))

    assert [e["type"] for e in events] == ["session.resume", "tool.call"]
    assert events[1]["call_id"] == 2


def test_start_at_skips_the_lines_before_the_offset(tmp_path: pathlib.Path) -> None:
    """start_at yields only what follows the offset, past a prior execution's session.stop."""
    path = tmp_path / "logs.jsonl"
    path.write_text(
        '{"type": "old"}\n{"type": "session.stop"}\n',
        encoding="utf-8",
    )
    stop = {"n": 0}

    def _should_stop() -> bool:
        stop["n"] += 1
        if stop["n"] == 2:  # first poll found nothing new; append the new execution
            with path.open("a", encoding="utf-8") as fh:
                fh.write('{"type": "fresh"}\n{"type": "session.stop"}\n')
        return stop["n"] > 10

    got = list(
        viewmodel_tail.tail_events(
            path,
            poll_s=0.01,
            stop_when_finished=True,
            should_stop=_should_stop,
            start_at=viewmodel_tail.journal_size(path),
        )
    )
    assert [e["type"] for e in got] == ["fresh", "session.stop"]


def test_tail_reports_an_events_offset_before_yielding_it(tmp_path: pathlib.Path) -> None:
    """The position is reported while handling the event, not after the yield.

    Reported after, it lagged one event behind; a non-follow drain's trailing fragment is
    reported the same way.
    """
    path = tmp_path / "logs.jsonl"
    first = json.dumps({"type": "a"}) + "\n"
    last = json.dumps({"type": "b"})  # no trailing newline: the drained fragment
    path.write_text(first + last, encoding="utf-8")
    positions: list[int] = []
    seen: list[tuple[str, int | None]] = []
    for evt in viewmodel_tail.tail_events(path, follow=False, on_position=positions.append):
        seen.append((evt["type"], positions[-1] if positions else None))
    assert seen == [("a", len(first)), ("b", len(first) + len(last))]


def test_follow_starts_over_when_the_file_shrinks(tmp_path: pathlib.Path) -> None:
    """A follow cursor past a rewritten journal's EOF reads its replacement events."""
    path = tmp_path / "logs.jsonl"
    path.write_text('{"type":"old","text":"a long prior event"}\n', encoding="utf-8")
    stop = threading.Event()
    reader = viewmodel_tail.tail_events(path, poll_s=0, should_stop=stop.is_set)
    assert next(reader)["type"] == "old"

    path.write_text('{"type":"session.stop"}\n', encoding="utf-8")
    stop.set()
    assert [event["type"] for event in reader] == ["session.stop"]


def test_log_tail_starts_over_when_the_file_shrinks(tmp_path: pathlib.Path) -> None:
    """A rewritten log shorter than the last read position starts over from the head and says so."""
    log = tmp_path / "logs.jsonl"
    log.write_text('{"type":"a"}\n{"type":"b"}\n', encoding="utf-8")
    tail = viewmodel_tail.LogTail(log)
    assert [e["type"] for e in tail.read()] == ["a", "b"]
    log.write_text('{"type":"c"}\n', encoding="utf-8")
    assert [e["type"] for e in tail.read()] == ["c"]
    assert tail.rewound is True
    with log.open("a", encoding="utf-8") as fh:
        fh.write('{"type":"d"}\n')
    assert [e["type"] for e in tail.read()] == ["d"]
    assert not tail.rewound


def test_rows_before_reads_the_complete_rows_of_a_prefix(tmp_path: pathlib.Path) -> None:
    """A line cut at the end, a malformed line and a missing file each give no row."""
    path = tmp_path / "logs.jsonl"
    first, bad, last = '{"type":"a","text":"é"}\n', '{"type":\n[1]\n\n', '{"type":"b"}\n'
    path.write_text(first + bad + last, encoding="utf-8")
    whole = len((first + bad + last).encode())
    ends = (0, len(first.encode()) - 1, len(first.encode()), whole - 1, whole, whole + 99)
    read = ["".join(e["type"] for e in viewmodel_tail.rows_before(path, end)) for end in ends]
    assert read == ["", "", "a", "a", "ab", "ab"]
    assert not viewmodel_tail.rows_before(tmp_path / "missing", 10)


def test_tail_lines_hands_over_malformed_lines_raw_and_withholds_a_torn_tail(
    tmp_path: pathlib.Path,
) -> None:
    """The raw reader shares the framing, not the decoding: the watch prints what the file holds."""
    p = tmp_path / "logs.jsonl"
    p.write_bytes(b'{"type":"a"}\nnot json\n{"type":"b"')
    out = list(viewmodel_tail.tail_lines(p, should_stop=lambda: True))
    assert out == [b'{"type":"a"}', b"not json"]
