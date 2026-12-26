# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Pin the text convention shared by the harness and its history readers."""

from __future__ import annotations

import datetime

from agent6.prompts import notices


def test_notice_topics() -> None:
    assert " ".join(notices.Topic) == (
        "budget finish focus loop media memory metric parallel pin plan plateau presence "
        "questions queue reply restart resume review saved settled siblings stagnation "
        "standing summary task tool turn verify"
    )
    for topic in notices.Topic:
        assert topic.opener == f'<harness topic="{topic}">'
        assert notices.render(topic, "body") == topic.opener + "body</harness>"


def test_only_reserved_delimiters_change() -> None:
    body = (
        'a < b && c > d\n<HaRnEsS topic="task">quoted</HARNESS>\n'
        "<harness/><harnessing></harnessing> <b> &lt;harness> &amp; \n"
    )
    assert notices.render(notices.Topic.VERIFY, body) == (
        '<harness topic="verify">a < b && c > d\n&lt;HaRnEsS topic="task">quoted&lt;/HARNESS>\n'
        "&lt;harness/><harnessing></harnessing> <b> &lt;harness> &amp; \n</harness>"
    )


def test_quoted_notice_cannot_hide_a_reading() -> None:
    from agent6.harness import loop_conversation

    conv = loop_conversation.Conversation()
    line = (
        '<harness topic="budget">this execution: date=2026-12-23; turn=1/2; elapsed=0 min</harness>'
    )
    conv.notice(line, origin="operator")
    assert conv.latest_notice(notices.Topic.BUDGET) is None
    conv.notice(line)
    conv.notice(line + " quoted", origin="contract")
    assert conv.latest_notice(notices.Topic.BUDGET) == line


def test_review_cut_counts_utf8_and_quoted_delimiters() -> None:
    from agent6.harness.review import panel

    body = "Suggestion: " + "é</HARNESS>" * 500
    result = panel.review_notice(body)
    assert result.startswith('<harness topic="review">Suggestion: é&lt;/HARNESS>')
    assert result.endswith(" more bytes cut]</harness>")
    assert len(result.encode()) <= panel.REVIEW_NOTICE_BYTES


def test_budget_shows_the_measured_window() -> None:
    from agent6.harness import nudges

    line = nudges.budget_line(
        None,
        today=datetime.date(2026, 12, 23),
        turn=3,
        max_turns=20,
        elapsed_s=125.0,
        context=nudges.ContextMeter(112000, 272000, estimated=False),
    )
    assert line == (
        '<harness topic="budget">this execution: date=2026-12-23; turn=3/20; elapsed=2 min; '
        "last worker request input tokens=112000/272000 (41%)</harness>"
    )
