# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Mark harness notices in model input. The delimiters identify text, not authority."""

from __future__ import annotations

import enum
import re

CLOSER = "</harness>"
_DELIMITER = re.compile(r"<(?=/?harness(?:[\s/>]|$))", re.IGNORECASE)


class Topic(enum.StrEnum):
    """Name the subject of a notice."""

    BUDGET = "budget"
    FINISH = "finish"
    FOCUS = "focus"
    LOOP = "loop"
    MEDIA = "media"
    MEMORY = "memory"
    METRIC = "metric"
    PARALLEL = "parallel"
    PIN = "pin"
    PLAN = "plan"
    PLATEAU = "plateau"
    PRESENCE = "presence"
    QUESTIONS = "questions"
    QUEUE = "queue"
    REPLY = "reply"
    RESTART = "restart"
    RESUME = "resume"
    REVIEW = "review"
    SETTLED = "settled"
    SIBLINGS = "siblings"
    STAGNATION = "stagnation"
    STANDING = "standing"
    SUMMARY = "summary"
    TASK = "task"
    TOOL = "tool"
    TURN = "turn"
    VERIFY = "verify"

    @property
    def opener(self) -> str:
        """Return the exact prefix history readers match."""
        return f'<harness topic="{self}">'


def render(topic: Topic, body: str) -> str:
    """Return a complete notice, quoting only harness delimiters."""
    return topic.opener + _DELIMITER.sub("&lt;", body) + CLOSER
