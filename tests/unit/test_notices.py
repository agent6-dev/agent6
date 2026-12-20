# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Pin the text convention shared by the harness and its history readers."""

from __future__ import annotations

from agent6.prompts import notices


def test_notice_topics() -> None:
    assert " ".join(notices.Topic) == (
        "budget finish focus loop media memory metric parallel pin plan plateau presence "
        "questions queue reply restart resume review settled siblings stagnation standing "
        "summary task tool turn verify"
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
