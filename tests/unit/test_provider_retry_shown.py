# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Every conversation view shows a provider's error while the run retries it."""

from __future__ import annotations

import io
import pathlib
from typing import Any

from agent6.ui.acp import model as acp_model
from agent6.ui.acp import updates
from agent6.ui.cli import console_render
from agent6.ui.web import model as web_model
from agent6.viewmodel import log_line, transcript

_REFUSED = (
    "HTTP error streaming from http://127.0.0.1:9/v1/chat/completions (openai format):"
    " [Errno 111] Connection refused"
)
_START: dict[str, Any] = {"type": "session.start", "user_task": "t", "mode": "run"}
_CALL: dict[str, Any] = {"type": "model.call", "actor": "worker"}


def _retry(attempt: int, error: str = _REFUSED, *, took: int = 0) -> dict[str, Any]:
    return {"type": "provider.retry", "attempt": attempt, "error": f"after {took} s: {error}"}


def _waits(attempt: int, delay_s: float, error: str = _REFUSED) -> dict[str, Any]:
    """Return the row of a failed attempt that says how long the next one waits."""
    return {**_retry(attempt, error), "delay_s": delay_s}


def _web(events: list[dict[str, Any]]) -> list[str]:
    """Return each marker the web conversation lists, one line each."""
    return [
        "\n".join("".join(text for text, _ in line) for line in entry["lines"])
        for entry in web_model.conversation_items(events)
        if entry["kind"] == "marker"
    ]


def _cli(events: list[dict[str, Any]]) -> list[str]:
    """Return the lines the command line prints that name an attempt."""
    out = io.StringIO()
    view = console_render.ConsoleView(out, color=False)
    for event in events:
        view.feed(event)
    return [line for line in out.getvalue().splitlines() if "attempt" in line]


def _acp(events: list[dict[str, Any]]) -> list[str]:
    """Return the agent messages an editor's replay sends."""
    sent: list[acp_model.Update] = []
    here = pathlib.Path()
    updates.replay(events, session_id="s", cwd=here, objects_dir=here, notify=sent.append)
    return [u.text for u in sent if isinstance(u, acp_model.Message) and u.role == "agent"]


def test_a_retry_shows_the_error_and_the_attempt_on_every_surface() -> None:
    """A provider that refused every connection read as a bare `working…` for ten minutes."""
    events = [_START, _CALL, _retry(1)]
    for shown in (_web(events), _cli(events), _acp(events)):
        (line,) = shown
        assert "attempt 1" in line and "Connection refused" in line


def test_a_retry_line_says_the_attempt_failed_after_its_seconds() -> None:
    """`(attempt 5): after 0 s` read as a wait of 0 s; it is how long the attempt took."""
    events = [_START, _CALL, _retry(5), _retry(6, took=900)]
    for shown in (_cli(events), _acp(events)):
        first, repeat = shown
        assert "(attempt 5 failed after 0 s): HTTP error streaming" in first
        assert "attempt 6 failed after 900 s: same error" in repeat
    assert "(attempt 6 failed after 900 s): HTTP error streaming" in _web(events)[0]
    assert "attempt 5 failed after 0 s: HTTP error streaming" in log_line.format_log_line(_retry(5))
    # The output cap's respelling records no duration.
    respelled = {"type": "provider.retry", "attempt": 1, "error": "HTTP 400: retrying with x"}
    assert "(attempt 1 failed): HTTP 400" in _web([_START, _CALL, respelled])[0]
    assert "attempt 1 failed: HTTP 400" in log_line.format_log_line(respelled)


def test_a_retry_line_ends_with_the_wait_for_the_next_attempt() -> None:
    """A line that names the failed attempt alone left the next one a surprise, 30 s later."""
    events = [_START, _CALL, _waits(5, 0.4), _waits(6, 29.2)]
    for shown in (_cli(events), _acp(events)):
        first, repeat = shown
        assert "Connection refused; next attempt in 1 s" in first
        assert "attempt 6 failed after 0 s: same error; next attempt in 30 s" in repeat
    (line,) = _web(events)
    assert "(attempt 6 failed after 0 s): HTTP error" in line
    assert "Connection refused; next attempt in 30 s" in line
    # The log view cuts a long error, never the wait.
    row = log_line.format_log_line(_waits(5, 12, "x" * 200))
    assert row.endswith("…; next attempt in 12 s")


def test_a_retry_line_names_no_wait_where_there_is_none() -> None:
    """A retry at once has no second half, nor has one of a journal that holds no delay."""
    for row in (_waits(1, 0), _retry(1)):
        events = [_START, _CALL, row]
        for line in (*_web(events), *_cli(events), *_acp(events), log_line.format_log_line(row)):
            assert "Connection refused" in line and "next attempt" not in line


def test_a_repeated_error_keeps_one_line_where_a_view_can_replace_it() -> None:
    """Thirty refusals would push the conversation off the screen; the line counts on instead."""
    events = [_START, _CALL, *(_retry(n, took=n % 2) for n in range(1, 31))]
    (line,) = _web(events)
    assert "attempt 30" in line and "Connection refused" in line
    assert transcript.restate(events).count("Connection refused") == 1


def test_a_repeated_error_is_short_where_a_view_only_appends() -> None:
    """A terminal and an editor cannot take a line back, so a repeat names the attempt alone."""
    events = [_START, _CALL, _retry(1), _retry(2), _retry(3)]
    for shown in (_cli(events), _acp(events)):
        first, *repeats = shown
        assert "Connection refused" in first
        assert ["attempt 2" in repeats[0], "attempt 3" in repeats[1]] == [True, True]
        assert all("same error" in line and "Connection refused" not in line for line in repeats)


def test_another_error_and_another_call_each_get_their_own_line() -> None:
    """An outage that changes its error, or comes back in a later call, is told again."""
    done = {"type": "model.result", "actor": "worker", "text": "ok"}
    events = [_START, _CALL, _retry(1), _retry(2, "HTTP 503"), done, _CALL, _retry(1, "HTTP 503")]
    first, second, later = _web(events)
    assert "Connection refused" in first and "HTTP 503" in second and "HTTP 503" in later
    assert [line.count("HTTP 503") for line in _cli(events)] == [0, 1, 1]


def test_a_retry_after_streamed_words_does_not_join_them_to_the_next_attempts() -> None:
    """A cut attempt's half sentence ran into the words of the attempt that replaced it."""
    says = {"type": "model.text_delta", "actor": "worker"}
    events = [_START, _CALL, {**says, "text": "Two chil"}, _retry(1)]
    streamed = [*events, {**says, "text": "Two children."}]
    # A reply that streamed nothing has its words in the result alone.
    for rows in (streamed, events):
        done = {"type": "model.result", "actor": "worker", "text": "Two children."}
        items = transcript.fold_transcript([*rows, done])
        assert [i.body for i in items if i.kind == "text"] == ["Two chil", "Two children."]


def test_a_retrys_error_is_one_line_without_terminal_controls() -> None:
    """A gateway's error page reached the terminal raw, line breaks and escapes included."""
    events = [_START, _CALL, _retry(1, "HTTP 502\n<html>\x1b[2J\n</html>")]
    (line,) = _web(events)
    assert "HTTP 502 <html>" in line and "\x1b" not in line and "\n" not in line
    (line,) = _cli(events)
    assert "HTTP 502 <html>" in line and "</html>" in line
