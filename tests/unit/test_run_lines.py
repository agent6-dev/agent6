# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A reply that made the harness ask the model again is a line in every conversation view."""

from __future__ import annotations

import pathlib
from typing import Any

import pytest

from agent6.app import execution_harness
from agent6.sessions import journal_context
from agent6.viewmodel import log_line, transcript
from tests.unit import test_cut_replies as cut_env
from tests.unit import test_went_quiet_nudge as quiet_env

_SETTING = "providers.anthropic.extra_body.max_tokens"


def _shown(row: dict[str, Any]) -> tuple[list[str], str]:
    """Return a row's lines in the fold of the terminal UI, the web and ACP, and in the event log.

    Args:
        row: The journal row.

    Returns:
        The marker lines, and what the event log says after the row's type.
    """
    fold = transcript.TranscriptFold()
    markers = [item.body for item in fold.feed(row) if item.kind == "marker"]
    return markers, log_line.format_log_line(row).partition("nudge.went_quiet")[2].strip()


@pytest.mark.parametrize(
    ("fields", "line"),
    [
        (
            {"starved": True, "cut": "output_cap", "setting": _SETTING},
            "the model's reply ended on the output cap after 24,576 output tokens, with no text and"
            f" no tool call; asked again (1 of 4). {_SETTING} sets the cap.",
        ),
        (
            {"starved": True, "cut": "output_cap"},
            "the model's reply ended on the output cap after 24,576 output tokens, with no text and"
            " no tool call; asked again (1 of 4)",
        ),
        (
            {"cut": "output_cap", "setting": _SETTING},
            "the model's reply ended on the output cap after 24,576 output tokens, with no complete"
            f" tool call; asked again (1 of 4). {_SETTING} sets the cap.",
        ),
        (
            {"cut": "output_cap"},
            "the model's reply ended on the output cap after 24,576 output tokens, with no complete"
            " tool call; asked again (1 of 4)",
        ),
        (
            {"cut": "context_window"},
            "the model's reply ended at the end of the context window after 24,576 output tokens,"
            " with no complete tool call; asked again (1 of 4)",
        ),
        ({}, "the model's reply was empty; asked again (1 of 4)"),
    ],
    ids=[
        "starved",
        "starved, no setting",
        "the output cap",
        "the output cap, no setting",
        "the context window",
        "empty",
    ],
)
def test_a_reply_that_is_asked_again_is_one_line_on_every_surface(
    fields: dict[str, Any], line: str
) -> None:
    """A turn spent minutes and its whole cap on thinking, and no view said a word of it."""
    event = journal_context.NudgeWentQuiet(
        turn=1, nudges_used=1, nudges_max=4, output_tokens=24_576, **fields
    )
    assert _shown({"type": event.TYPE, **event.model_dump(mode="json")}) == ([line], line)


def test_a_row_of_an_older_journal_reads_as_an_empty_reply() -> None:
    """A row written before the three fields says neither what cut the reply nor that it starved."""
    row = {
        "type": "nudge.went_quiet",
        "turn": 3,
        "nudges_used": 2,
        "nudges_max": 4,
        "output_tokens": 32_000,
    }
    line = "the model's reply was empty; asked again (2 of 4)"
    assert _shown(row) == ([line], line)


def test_a_run_without_a_console_view_does_not_say_it_twice() -> None:
    """Such a run prints the `LOOP:` line of the same turn."""
    logged: list[str] = []
    row = {"type": "nudge.went_quiet", "turn": 1, "nudges_used": 1, "nudges_max": 4}
    execution_harness.headless_marker(row, log=logged.append)
    assert logged == []


def test_a_session_says_each_time_why_it_asked_again(tmp_path: pathlib.Path) -> None:
    """The setting stands where the output cap cut the reply, and nowhere else."""
    replies = [
        quiet_env._starved_resp(),
        cut_env._cut("Half of"),
        cut_env._cut("more", "model_context_window_exceeded"),
        quiet_env._empty_resp(),
        quiet_env._resp_text("Done."),
    ]
    ran = cut_env._run(tmp_path, *replies, nudges=4, mode="ask", output_cap_setting=_SETTING)
    fold = transcript.TranscriptFold()
    items = [item for row in ran.rows for item in fold.feed(row)]
    assert [item.body for item in items if "asked again" in item.body] == [
        "the model's reply ended on the output cap after 32,768 output tokens, with no text and no"
        f" tool call; asked again (1 of 4). {_SETTING} sets the cap.",
        "the model's reply ended on the output cap after 900 output tokens, with no complete tool"
        f" call; asked again (2 of 4). {_SETTING} sets the cap.",
        "the model's reply ended at the end of the context window after 900 output tokens, with no"
        " complete tool call; asked again (3 of 4)",
        "the model's reply was empty; asked again (4 of 4)",
    ]


def test_a_cut_reply_with_a_complete_call_has_no_line(tmp_path: pathlib.Path) -> None:
    """Its call runs, so nothing is asked again."""
    call = cut_env._call("read_file", "length", path="x.txt")
    ran = cut_env._run(tmp_path, call, quiet_env._resp_text("Done."), mode="ask")
    assert not [row for row in ran.rows if row["type"] == "nudge.went_quiet"]
