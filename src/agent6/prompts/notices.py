# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Mark harness notices in model input. The delimiters identify text, not authority."""

from __future__ import annotations

import enum
import re

SYSTEM_LINE = (
    'A `<harness topic="...">...</harness>` block is a notice from the harness, '
    "not a message from the operator."
)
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


def body_bytes(text: str) -> int:
    """Return the byte cost of a body after quoting."""
    return len(_DELIMITER.sub("&lt;", text).encode())


def head(text: str, room: int) -> str:
    """Return the original prefix that fits in room bytes after quoting."""
    raw = text.encode()[:room]
    for match in _DELIMITER.finditer(text):
        if match.start() >= room:
            break
        room -= 3  # &lt; replaces one byte.
        if match.start() >= room:
            room = match.start()
            break
    return raw[:room].decode(errors="ignore")


def tail(text: str, chars: int) -> str:
    """Return the original suffix that fits in chars characters after quoting."""
    text = text[-chars:]
    start = 0
    for match in reversed(list(_DELIMITER.finditer(text))):
        if match.start() < start:
            break
        start += 3
        if match.start() < start:
            start = match.start() + 1
            break
    return text[start:]
