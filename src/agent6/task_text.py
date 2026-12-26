# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Find the operator's own words inside a composed task.

`agent6 run` may prepend context blocks (`<prior-run>`, `<file>`, `<skill>`
behind a preamble and a rule) to what the operator typed; a headline shows the
operator's part alone.
"""

from __future__ import annotations

import re

TASK_DISPLAY_CHARS = 200
# The longest start that ends a word: the text up to its last whitespace.
_WORD_END = re.compile(r"(.*\S)\s", re.DOTALL)


def clip_title(text: str, limit: int = TASK_DISPLAY_CHARS) -> str:
    """Return the text in at most `limit` characters, a cut ending a word and marked `…`.

    A first word longer than the limit is cut inside it.

    Args:
        text: The title.
        limit: The most characters returned, the `…` included.

    Returns:
        The text, or its cut.
    """
    if len(text) <= limit:
        return text
    found = _WORD_END.match(text[:limit])
    return (found.group(1) if found else text[: limit - 1]) + "…"


_BLOCK_RE = re.compile(r"<(prior-run|file|skill|plan)\b[^>]*>.*?</\1>\s*", re.DOTALL)
_OPEN_BLOCK_RE = re.compile(r"<(prior-run|file|skill|plan)\b[^>]*>.*\Z", re.DOTALL)
SKILLS_PREAMBLE = "Apply the operator-installed skill(s) below to this task."
# Opens a message sent to a child, so that its first word is never a steer verb or a directive.
MESSAGE_PREAMBLE = "Message from the operator:"
# The lines agent6 writes around the operator's words; the rule ends the context blocks.
_FRAME_LINES = frozenset({SKILLS_PREAMBLE, MESSAGE_PREAMBLE, "---"})
# An ask transcript's headers: `## Question` and `## Answer`, or numbered `## Q1` and `## A1`.
_ASK_QUESTION_HEADER = re.compile(r"^## (Question|Q\d+)$")
_ASK_ANSWER_HEADER = re.compile(r"^## (Answer|A\d+)$")
_HEADING_MARK = re.compile(r"^#{1,6}\s+")


def operator_task_text(text: str) -> str:
    """Return the text minus every context block, the preambles and the rule.

    An unclosed block drops from its opener to the end.

    Args:
        text: A composed task or steer.

    Returns:
        The operator's words, with surrounding whitespace stripped.
    """
    out = _BLOCK_RE.sub("", text)
    out = _OPEN_BLOCK_RE.sub("", out)
    lines = [line for line in out.splitlines() if line.strip() not in _FRAME_LINES]
    return "\n".join(lines).strip()


def task_headline(text: str) -> str:
    """Return the first line in the operator's words, heading marks dropped; "" when none."""
    for line in operator_task_text(text).splitlines():
        s = line.strip()
        if s.startswith("# agent6 ask") or _ASK_QUESTION_HEADER.match(s):
            continue
        if _ASK_ANSWER_HEADER.match(s):
            break
        if s and not s.startswith("<"):
            return _HEADING_MARK.sub("", s)
    return ""
