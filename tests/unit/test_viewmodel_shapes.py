# SPDX-License-Identifier: Apache-2.0
"""Keep journal lists distinct from the tuples the session fold supplies."""

from __future__ import annotations

from agent6.viewmodel import config_view, format, log_line, transcript_items
from agent6.viewmodel.session import state


def test_only_a_list_populates_a_journal_prompt_but_queued_text_also_reads_tuples() -> None:
    questions = ({"question": "Which?", "options": ("left", "right")}, None)
    raw = {"type": "question.prompt", "id": "q", "questions": questions}
    (prompt,) = state.fold_session([raw]).questions
    assert not prompt.questions
    assert format.attention_line(raw) == "question"
    assert format.attention_line({**raw, "questions": list(questions)}) == "Which?"
    assert transcript_items.queued_question_line(raw) == "q queued: Which? (options: left, right)"


def test_a_whole_command_needs_an_unclipped_list() -> None:
    assert log_line.whole_command_line({"argv": ["echo", "two words"]}) == "echo 'two words'"
    assert log_line.whole_command_line({"argv": ("echo", "two words")}) == ""
    assert log_line.whole_command_line({"argv": ["echo", "cut… (250 chars)"]}) == ""


def test_tuple_children_and_holders_keep_order_but_mixed_holders_do_not_hide_focus() -> None:
    nodes = {
        "1": {"children": ("3", "2")},
        "2": {"parent_id": "1", "held_by": ["worker", None]},
        "3": {"parent_id": "1", "held_by": ("b", "a"), "queued": ("a",)},
    }
    root, held, focused = state.task_tree_views(nodes, cursor="2")
    assert (root.id, held.id, focused.id) == ("1", "3", "2")
    assert held.note == "held by b, a (queued)"
    assert focused.is_cursor and not focused.note


def test_a_non_text_config_key_does_not_expose_the_other_values() -> None:
    entries = ({1: "private", "token": "secret"},)
    assert config_view.display_mapping(entries) == [{1: "***", "token": "***"}]
