# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Compose commit messages.

The trailer line, the condensed message a squash carries, and a checkpoint's
subject in the agent6 or the Conventional Commits style. Pure string work;
`git_ops` runs git.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re
from collections.abc import Sequence

from agent6 import task_text


def render_commit_trailer(fmt: str, *, models: Sequence[str]) -> str | None:
    """Render the `[git.commit].trailer` format as a trailer line.

    Args:
        fmt: The format; the config validator pins its placeholders and shape.
        models: The models that wrote the code, first seen first; the model that wrote
            a commit message never appears.

    Returns:
        The line, or None when the format is unset.
    """
    if not fmt:
        return None
    return fmt.format(model=", ".join(dict.fromkeys(m for m in models if m)))


@dataclasses.dataclass(frozen=True, slots=True)
class CommitRow:
    """One commit on a run branch.

    Attributes:
        sha: The commit.
        subject: Its subject line.
        message: Its whole message.
    """

    sha: str
    subject: str
    message: str


_TURN_SUBJECT_RE = re.compile(r"^agent6 turn \d+:\s*", re.IGNORECASE)


def condense_commit_message(
    rows: tuple[CommitRow, ...],
    *,
    subject: str,
    summary: str = "",
    continued: tuple[str, ...] = (),
    fit: bool = True,
) -> str:
    """Fold per-turn commits into one message that reads as a single authored commit.

    Args:
        rows: The commits, oldest first.
        subject: The run's task, headlined to its first clause.
        summary: The worker's last closing statement, "" when it made none.
        continued: The follow-up instructions in order.
        fit: Cut the headline to the subject limit; False leaves the cut to the caller.

    Returns:
        The headline, a `continued: <steer>` paragraph per follow-up, then the summary
        whole, else the distinct commit subjects as bullets with the `agent6 turn N:`
        prefix and checkpoint noise stripped.
    """
    bullets: list[str] = []
    seen: set[str] = set()
    for row in rows:
        s = _TURN_SUBJECT_RE.sub("", row.subject).strip()
        if not s or s.lower().startswith("checkpoint") or s.lower() in seen:
            continue
        seen.add(s.lower())
        bullets.append(s)
    clause = _first_clause(subject)
    headline = (_fit(clause) if fit else clause) or (bullets[0] if bullets else "agent6 run")
    parts = [headline]
    for steer in continued:
        if steer.strip():
            parts += ["", f"continued: {steer.strip()}"]
    if summary.strip():
        parts += ["", summary.strip()]
    elif bullets:
        parts.append("")
        parts.extend(f"- {b}" for b in bullets)
    return "\n".join(parts)


_SUBJECT_LIMIT = 72  # git's soft subject cap


def _clause_end(text: str, limit: int) -> int:
    """Return where the last clause inside the limit ends, -1 for none.

    A clause ends at a `;` or `,` followed by a space, outside brackets and backticks.

    Args:
        text: The text.
        limit: The length the clause ends within.

    Returns:
        The index of the clause's `;` or `,`; -1 for none.
    """
    depth, code, end = 0, False, -1
    for i, ch in enumerate(text[:limit]):
        if ch == "`":
            code = not code
        elif code:
            continue
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(depth - 1, 0)
        elif ch in ";," and not depth and text[i + 1 : i + 2] == " ":
            end = i
    return end


def _fit(text: str, limit: int = _SUBJECT_LIMIT) -> str:
    """Return the text within the limit: its last whole clause, else whole words then `…`.

    A clause shorter than half the limit says too little, so the word cut serves it.

    Args:
        text: The text.
        limit: The most characters returned, the `…` included.

    Returns:
        The text, or its cut.
    """
    if len(text) <= limit:
        return text
    if (end := _clause_end(text, limit)) >= limit // 2:
        return text[:end]
    return task_text.clip_title(text, limit)


def first_prose_line(text: str, *, fallback: str) -> str:
    """Return the agent's first prose line, thinking blocks and markers dropped, or the fallback."""
    cleaned = text
    while cleaned.lstrip().startswith("<thinking>"):
        end = cleaned.find("</thinking>")
        if end == -1:
            cleaned = ""
            break
        cleaned = cleaned[end + len("</thinking>") :]
    for raw_line in cleaned.splitlines():
        line = raw_line.strip().lstrip("#").lstrip("-*").strip()
        if line:
            return line
    return fallback


def agent6_subject(text: str, turn: int, *, fallback: str = "verify passed") -> str:
    """Return `agent6 turn N: <first line>`, the line fitted to the subject limit.

    Args:
        text: The agent's response; its first prose line is `<first line>`.
        turn: The loop turn, `N`.
        fallback: The `<first line>` when the text holds no prose.

    Returns:
        The subject line.
    """
    return f"agent6 turn {turn}: {_fit(first_prose_line(text, fallback=fallback))}"


def _is_testish(p: str) -> bool:
    """Return whether a path is a test file."""
    parts = pathlib.PurePosixPath(p).parts
    name = parts[-1] if parts else ""
    return parts[:1] == ("tests",) or name.startswith("test_") or name == "conftest.py"


def _is_docish(p: str) -> bool:
    """Return whether a path is documentation."""
    pp = pathlib.PurePosixPath(p)
    return pp.suffix.lower() in (".md", ".rst") or pp.parts[:1] == ("docs",)


def _conventional_scope(paths: Sequence[str]) -> str:
    """Return the one area every path shares, or "".

    Args:
        paths: The changed paths, repo-relative; when any is under `src/<pkg>/`, only
            those count.

    Returns:
        The package dir under `src/<pkg>/`, the module stem for a file directly under the
        package, else a second-level dir every path shares.
    """
    parts = [pathlib.PurePosixPath(p).parts for p in paths if p]
    if not parts:
        return ""
    src_pkgs = [pp for pp in parts if len(pp) >= 3 and pp[0] == "src"]
    if src_pkgs:
        names = {pp[2] if len(pp) > 3 else pathlib.PurePosixPath(pp[2]).stem for pp in src_pkgs}
        return names.pop() if len(names) == 1 else ""
    tops = {pp[0] for pp in parts}
    if len(tops) != 1 or any(len(pp) < 3 for pp in parts):
        return ""
    seconds = {pp[1] for pp in parts}
    return seconds.pop() if len(seconds) == 1 else ""


def conventional_commit_subject(changes: Sequence[tuple[str, str]], *, summary: str) -> str:
    """Derive a Conventional Commits subject from status and path pairs, with no model call.

    Pure renames are `refactor`, all tests is `test`, all docs is `docs`, any added
    file is `feat`, else `fix`; `chore` when nothing changed.

    Args:
        changes: The (status, path) pairs.
        summary: The change's summary; its head is lowercased and a trailing period dropped.

    Returns:
        The subject, fitted to the subject limit.
    """
    paths = [p for _, p in changes]
    if not paths:
        ctype = "chore"
    elif all(status == "R100" for status, _ in changes):
        ctype = "refactor"
    elif all(_is_testish(p) for p in paths):
        ctype = "test"
    elif all(_is_docish(p) for p in paths):
        ctype = "docs"
    elif any(status.startswith("A") for status, _ in changes):
        ctype = "feat"
    else:
        ctype = "fix"
    scope = _conventional_scope(paths)
    head = f"{ctype}({scope}): " if scope else f"{ctype}: "
    subject = " ".join(summary.split()).rstrip(".")
    subject = (subject[:1].lower() + subject[1:]) if subject else "update"
    return _fit(head + subject)


def _first_clause(task: str) -> str:
    """Return the task's first clause on one line, uncut."""
    first_line = _TURN_SUBJECT_RE.sub("", task_text.task_headline(task)).strip()
    match = re.search(r"[.!?](?:\s|$)", first_line)
    clause = first_line[: match.start()] if match else first_line
    return " ".join(clause.split())
