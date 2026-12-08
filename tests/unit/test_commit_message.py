# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The agent6-style checkpoint subject, and the commit identity."""

from __future__ import annotations

import pathlib

import pytest

from agent6.config import model as config_model
from agent6.harness import run_chain
from agent6.vcs import commit_message


@pytest.mark.parametrize(
    ("changes", "prefix"),
    [
        ([("R100", "new.py")], "refactor:"),
        ([("R090", "new.py")], "fix:"),
        ([("R", "new.py")], "fix:"),
        ([("D", "old.py"), ("A", "new.py")], "feat:"),
        ([("R100", "new.py"), ("M", "other.py")], "fix:"),
    ],
)
def test_only_proven_pure_renames_are_refactors(
    changes: list[tuple[str, str]], prefix: str
) -> None:
    """A delete and add, unknown similarity or changed content never proves a pure rename."""
    assert commit_message.conventional_commit_subject(changes, summary="Move code").startswith(
        prefix
    )


def test_empty_text_falls_back() -> None:
    assert commit_message.agent6_subject("", 3) == "agent6 turn 3: verify passed"


def test_whitespace_only_text_falls_back() -> None:
    assert commit_message.agent6_subject("\n  \n\t\n", 1) == "agent6 turn 1: verify passed"


def test_takes_first_non_empty_line() -> None:
    text = "\n\nAdded a failing test for the parser bug.\nThen fixed the parser.\n"
    out = commit_message.agent6_subject(text, 7)
    assert out == "agent6 turn 7: Added a failing test for the parser bug."


def test_strips_markdown_heading_and_bullets() -> None:
    text = "# Plan\n- step one\n- step two"
    out = commit_message.agent6_subject(text, 2)
    assert out == "agent6 turn 2: Plan"


def test_strips_leading_thinking_block() -> None:
    text = "<thinking>internal monologue here</thinking>\nFix the off-by-one in foo()."
    out = commit_message.agent6_subject(text, 4)
    assert out == "agent6 turn 4: Fix the off-by-one in foo()."


def test_a_long_first_line_is_cut_at_a_word_boundary() -> None:
    """A step subject over the limit keeps whole words and ends with the ellipsis.

    The cut fell at character 72, mid-word and unmarked.
    """
    line = (
        "Implemented the append path for the journal and kept the existing rotation keeping"
        " the newest three files"
    )
    body = commit_message.agent6_subject(line, 3).removeprefix("agent6 turn 3: ")
    assert len(body) <= 72 and body.endswith("…")
    assert line.startswith(body[:-1] + " ")


def test_a_quoted_open_bracket_does_not_hide_the_clause_end() -> None:
    """A literal opening bracket in inline code left the outer clause open."""
    clause = "Report the unmatched `(` in the input expression"
    text = clause + ", then print the line number and the remaining input"
    assert commit_message.agent6_subject(text, 1) == f"agent6 turn 1: {clause}"


def test_truncates_long_subject() -> None:
    long = "x" * 200
    out = commit_message.agent6_subject(long, 5)
    # "agent6 turn 5: " prefix + 72 chars of body.
    assert out.startswith("agent6 turn 5: ")
    assert len(out) - len("agent6 turn 5: ") == 72


def test_unclosed_thinking_block_falls_back() -> None:
    out = commit_message.agent6_subject("<thinking>oops never closed", 9)
    assert out == "agent6 turn 9: verify passed"


def test_the_configured_identity_reaches_the_commit(tmp_path: pathlib.Path) -> None:
    """`[git.commit].name` and `.email` reach the chain commit where git has no identity."""
    cfg = config_model.Config.model_validate(
        {"git": {"commit": {"name": "Agent Six", "email": "agent6@example.com"}}}
    )
    identity = run_chain.commit_identity(cfg.git.commit, "Assisted-by: agent6:m1")
    assert identity is not None
    assert (identity.name, identity.email) == ("Agent Six", "agent6@example.com")
    assert identity.trailer == "Assisted-by: agent6:m1"
    assert run_chain.commit_identity(config_model.Config().git.commit, None) is None


def test_a_shared_second_level_dir_needs_every_path_under_it() -> None:
    """`docs/a.md` beside `docs/x/b.md` scoped as `x`, a dir the first path is not under."""
    scope = commit_message._conventional_scope
    assert scope(["docs/x/a.md", "docs/x/b.md"]) == "x"
    assert scope(["docs/a.md", "docs/x/b.md"]) == ""
