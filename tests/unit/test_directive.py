# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The unified `/parallel` grammar shared by the parent + the composers."""

from __future__ import annotations

import pytest

from agent6 import directive


def _segs(text: str) -> list[tuple[str, str]]:
    parsed = directive.parse_directive(text)
    assert parsed is not None
    return [(s.spec, s.task) for s in parsed]


# --- spec grammar (single source, shared with `run --parallel <spec>`) --------


def test_parse_spec_omitted_is_one_default_child() -> None:
    assert directive.parse_spec("", limit=4) == [None]
    assert directive.parse_spec("   ", limit=4) == [None]


def test_parse_spec_int_is_n_default_children() -> None:
    assert directive.parse_spec("3", limit=4) == [None, None, None]
    assert directive.parse_spec("1", limit=4) == [None]


def test_counts_in_selector_lists_choose_default_children() -> None:
    assert directive.parse_spec("1,worker,2", limit=4) == [None, "worker", None, None]
    with pytest.raises(directive.DirectiveError, match="max_children = 3"):
        directive.parse_spec("2,worker,2", limit=3)


def test_parse_spec_model_list_is_one_child_per_model() -> None:
    assert directive.parse_spec("gpt-5,opus", limit=4) == ["gpt-5", "opus"]
    assert directive.parse_spec("kimi, glm ", limit=4) == ["kimi", "glm"]


def test_parse_spec_slash_model_id_is_one_child() -> None:
    # provider/model ids pass through whole; the CLI --parallel value shares this
    assert directive.parse_spec("moonshotai/kimi-k2.6", limit=4) == ["moonshotai/kimi-k2.6"]
    assert directive.parse_spec("a/b,c/d", limit=4) == ["a/b", "c/d"]


def test_parse_spec_zero_and_empty_models_raise() -> None:
    with pytest.raises(directive.DirectiveError):
        directive.parse_spec("0", limit=4)
    with pytest.raises(directive.DirectiveError):
        directive.parse_spec(",", limit=4)


def test_parse_spec_over_limit_refuses_before_allocating() -> None:
    """`/parallel N -- task` refuses an oversized count before building the list.

    Pinned with small values: a test that proves the bound by allocating past it is the bug it tests
    for.
    """
    with pytest.raises(directive.DirectiveError, match=r"max_children = 4"):
        directive.parse_spec("9", limit=4)
    with pytest.raises(directive.DirectiveError, match=r"max_children = 2"):
        directive.parse_spec("a,b,c", limit=2)
    assert directive.parse_spec("4", limit=4) == [None] * 4  # the bound is inclusive


# --- directive gate: only a leading exact /parallel token -----------------


def test_non_directive_returns_none() -> None:
    assert directive.parse_directive("just fix the bug") is None
    # a /parallel that is not at the start is ordinary text, not a directive
    assert directive.parse_directive("do this\n/parallel nope") is None


def test_prefix_lookalike_is_not_a_directive() -> None:
    # byte-for-byte: /parallelfoo is not the exact token
    assert directive.parse_directive("/parallelfoo do x") is None
    assert directive.parse_directive("/parallelize the loop") is None


def test_leading_whitespace_before_the_token_is_allowed() -> None:
    assert _segs("  /parallel 2 -- do it") == [("2", "do it")]


# --- spec is optional; omitted = one child ---------------------------------


def test_omitted_spec_is_one_child_task_is_whole_segment() -> None:
    assert _segs("/parallel refactor the parser") == [("", "refactor the parser")]
    # a bare word first token is task text, never a single-model spec
    assert _segs("/parallel do it now") == [("", "do it now")]


@pytest.mark.parametrize(
    ("text", "spec", "task", "models"),
    [
        ("/parallel src/x.py: add a test", "", "src/x.py: add a test", [None]),
        ("/parallel 2 -- task", "2", "task", [None, None]),
        ("/parallel a/b,c -- task", "a/b,c", "task", ["a/b", "c"]),
        ("/parallel 2 task", "", "2 task", [None]),
        ("/parallel 2", "", "2", [None]),
        ("/parallel a/b,c task", "", "a/b,c task", [None]),
        ("/parallel opus -- task", "opus", "task", ["opus"]),
        ("/parallel a/b, c -- task", "a/b, c", "task", ["a/b", "c"]),
    ],
)
def test_only_an_explicit_separator_introduces_a_spec(
    text: str, spec: str, task: str, models: list[str | None]
) -> None:
    """Paths, counts and model lists stay task text without `--`."""
    (seg,) = directive.parse_directive(text) or []
    assert (seg.spec, seg.task) == (spec, task)
    assert directive.parse_spec(seg.spec, limit=4) == models


def test_bare_model_name_stays_task_text() -> None:
    assert _segs("/parallel opus fix the bug") == [("", "opus fix the bug")]


def test_task_keeps_internal_spacing() -> None:
    assert _segs("/parallel 2 -- fix  the   bug") == [("2", "fix  the   bug")]


def test_multiline_task_body() -> None:
    assert _segs("/parallel 2 -- line one\n  line two\n\n\tline three -- literal") == [
        ("2", "line one\n  line two\n\n\tline three -- literal")
    ]


def test_separator_is_a_whitespace_delimited_token() -> None:
    assert _segs("/parallel a--b needs a test") == [("", "a--b needs a test")]
    assert _segs("/parallel 2 --task") == [("", "2 --task")]
    assert _segs("/parallel\t2\n--\ntask") == [("2", "task")]


# --- the /parallel token separates tasks within one message ---------------


def test_separator_splits_segments() -> None:
    assert _segs("/parallel 2 -- task A /parallel gpt-5,opus -- task B") == [
        ("2", "task A"),
        ("gpt-5,opus", "task B"),
    ]


def test_separator_splits_multiline_segments() -> None:
    parsed = _segs("/parallel implement X\nwith care\n/parallel 2 -- implement Y\nkeep it small")
    assert parsed == [("", "implement X\nwith care"), ("2", "implement Y\nkeep it small")]


def test_mid_task_slash_parallel_in_a_path_is_not_a_separator() -> None:
    # /parallel inside a word or path (not whitespace-delimited) stays task text
    assert _segs("/parallel 2 -- edit src/parallel/loop.py now") == [
        ("2", "edit src/parallel/loop.py now")
    ]
    assert _segs("/parallel touch a/parallel.txt") == [("", "touch a/parallel.txt")]


def test_whitespace_delimited_mid_message_slash_parallel_is_a_separator() -> None:
    # a bare, whitespace-delimited /parallel DOES separate, by design
    assert _segs("/parallel a /parallel b") == [("", "a"), ("", "b")]


# --- malformed: an empty task after removing the spec -----------------


def test_bare_directive_raises() -> None:
    for bad in ("/parallel", "/parallel   ", "  /parallel  "):
        with pytest.raises(directive.DirectiveError):
            directive.parse_directive(bad)


@pytest.mark.parametrize(
    "text",
    ["/parallel -- task", "/parallel --", "/parallel \n--\t task"],
)
def test_bare_separator_refuses_with_the_reason(text: str) -> None:
    with pytest.raises(directive.DirectiveError, match="needs a spec before --"):
        directive.parse_directive(text)


@pytest.mark.parametrize(
    "text",
    ["/parallel 2 --", "/parallel a/b,c --", "/parallel 2 -- \n\t"],
)
def test_spec_without_task_refuses_with_the_reason(text: str) -> None:
    with pytest.raises(directive.DirectiveError, match="needs a task after --"):
        directive.parse_directive(text)


def test_child_limit_applies_only_to_an_explicit_spec() -> None:
    (seg,) = directive.parse_directive("/parallel 5 -- task") or []
    with pytest.raises(directive.DirectiveError, match=r"requests 5 children.*max_children = 4"):
        directive.parse_spec(seg.spec, limit=4)
    (seg,) = directive.parse_directive("/parallel 5 task") or []
    assert directive.parse_spec(seg.spec, limit=4) == [None]
    assert seg.task == "5 task"


def test_empty_segment_mid_message_raises() -> None:
    # all-or-nothing: a later empty segment fails the whole parse
    with pytest.raises(directive.DirectiveError):
        directive.parse_directive("/parallel 2 -- good task /parallel")


def test_segment_is_a_frozen_dataclass() -> None:
    (seg,) = directive.parse_directive("/parallel 2 -- x")  # pyrefly: ignore[not-iterable]
    assert isinstance(seg, directive.Segment)
    with pytest.raises(AttributeError):
        seg.spec = "3"  # pyrefly: ignore[read-only]


def test_superscript_digit_is_not_a_child_count() -> None:
    """A count is parsed with `isdecimal()`, exactly `int()`'s accepted set.

    `isdigit()` accepts superscripts `int()` rejects, so `/parallel ²` raised a bare ValueError past
    every DirectiveError-catching caller.
    """
    assert directive.parse_spec("\u00b2", limit=4) == ["\u00b2"]  # a (bogus) model token, no raise
    assert _segs("/parallel \u00b2 fix the bug") == [("", "\u00b2 fix the bug")]
    # A genuine Unicode decimal digit still counts as a child count (int('٢')==2).
    assert directive.parse_spec("\u0662", limit=4) == [None, None]


# --- /pin steer directive ------------------------------------------------------


def test_parse_pin_returns_instruction_text() -> None:
    assert directive.parse_pin("/pin always run the full suite") == "always run the full suite"
    assert directive.parse_pin("  /pin keep the API stable  ") == "keep the API stable"


def test_parse_pin_none_unless_leading_exact_token() -> None:
    assert directive.parse_pin("please /pin this") is None  # mid-text, not a directive
    assert directive.parse_pin("/pinfoo bar") is None  # prefix lookalike
    assert directive.parse_pin("src//pin/x is a path") is None
    assert directive.parse_pin("ordinary steer text") is None


def test_parse_pin_multiline_instruction_preserved() -> None:
    assert (
        directive.parse_pin("/pin goal:\n- ship X\n- keep Y green")
        == "goal:\n- ship X\n- keep Y green"
    )


def test_parse_pin_bare_token_raises() -> None:
    with pytest.raises(directive.DirectiveError):
        directive.parse_pin("/pin")
    with pytest.raises(directive.DirectiveError):
        directive.parse_pin("  /pin   ")


# --- /compact composer directive ----------------------------------------------


def test_parse_compact_returns_focus() -> None:
    assert directive.parse_compact("/compact keep the auth decisions") == "keep the auth decisions"
    assert directive.parse_compact("  /compact   focus on tests ") == "focus on tests"
    assert directive.parse_compact("/compact") == ""  # bare = plain compact
    assert directive.parse_compact("   /compact   ") == ""


def test_parse_compact_none_unless_leading_exact_token() -> None:
    assert directive.parse_compact("please /compact this") is None
    assert directive.parse_compact("/compaction is neat") is None
    assert directive.parse_compact("ordinary steer") is None


def test_steer_problem_names_a_malformed_directive_and_passes_the_rest() -> None:
    """The steer-text check names a bare `/pin` or an empty `/parallel`; text and directives pass.

    The refusal states the problem; the caller supplies any surface-specific advice.
    """
    assert directive.steer_problem("/pin") is not None and "pin needs an instruction" in (
        directive.steer_problem("/pin") or ""
    )
    assert "needs a task after --" in (directive.steer_problem("/parallel 2 --") or "")
    # /now included: the composers parse it and the loop never does.
    for live_only in (
        "/compact",
        "/compact keep the auth work",
        "/btw why?",
        "/restate",
        "/shells",
        "/now hurry up",
        "/now",
        "/stop",
    ):
        problem = directive.steer_problem(live_only) or ""
        assert "not an instruction" in problem, live_only
        assert problem == f"{live_only.split()[0]} is a composer command, not an instruction"
    assert directive.steer_problem("/pin keep the API stable") is None
    assert directive.steer_problem("/parallel 2 -- try the other design") is None
    assert directive.steer_problem("focus on the parser") is None


# --- spec_fragment: the /parallel autocomplete key --------------------------


def test_spec_fragment_first_segment() -> None:
    assert directive.spec_fragment("/parallel gp") == "gp"
    assert directive.spec_fragment("/parallel ") == ""
    assert (
        directive.spec_fragment("/parallel 2") is None
    )  # a bare child count, not a model fragment


def test_spec_fragment_later_segment_under_construction() -> None:
    """A later `/parallel` segment's spec fragment completes like the first one's."""
    assert directive.spec_fragment("/parallel 2 -- task A /parallel gp") == "gp"
    assert directive.spec_fragment("/parallel 2 -- task A /parallel gpt-5,op") == "op"
    assert directive.spec_fragment("/parallel low:helper,max:p/model:free") == "p/model:free"
    assert directive.spec_fragment("/parallel p/a,off:rev") == "rev"


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("/parallel gp ", "gp"),
        ("  /PARALLEL gp", "gp"),
        ("/parallel gpt-5, ", ""),
        ("/parallel gpt-5,\n op", "op"),
        ("/parallel 2 -- task A /parallel gpt-5, op ", "op"),
    ],
)
def test_spec_fragment_keeps_completing_until_separator(text: str, fragment: str) -> None:
    """Spaces in a comma-separated spec do not end model completion."""
    assert directive.spec_fragment(text) == fragment


@pytest.mark.parametrize(
    "text",
    [
        "/parallel gp --",
        "/parallel gp -- op",
        "/parallel 2 -- task A /parallel 3 -- fix it",
        "/parallel --",
        "/parallel 2 ",
    ],
)
def test_spec_fragment_none_after_separator_or_for_child_count(text: str) -> None:
    assert directive.spec_fragment(text) is None


def test_spec_fragment_none_without_a_leading_directive() -> None:
    # a message not starting with /parallel is not a directive at all
    assert directive.spec_fragment("do this /parallel 2") is None
    # /parallel embedded in a path is not whitespace-delimited: not a directive
    assert directive.spec_fragment("edit src/parallel foo") is None


def test_parse_now_carries_the_steer_and_the_urgency() -> None:
    """`steer --now` was a CLI-only word; the composers say `/now <text>`."""
    assert directive.parse_now("/now focus on the tests") == "focus on the tests"
    assert directive.parse_now("  /now\tstop touching config") == "stop touching config"
    assert directive.parse_now("/now") == ""  # bare: nothing to steer with, the caller says so
    assert directive.parse_now("/nowhere") is None and directive.parse_now("now please") is None
    assert "/now" in {c.name for c in directive.commands_for("steer")}


def test_directive_words_fold_case_once() -> None:
    """The pause menu and the composers fold case the same way: `/Pin x` pins everywhere."""
    assert directive.parse_pin("/Pin keep the tests green") == "keep the tests green"
    assert directive.parse_task("/TASK add a flag") == "add a flag"
    assert directive.parse_compact("/Compact") == ""
