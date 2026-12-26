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
    assert directive.parse_spec("") == [None]
    assert directive.parse_spec("   ") == [None]


def test_parse_spec_int_is_n_default_children() -> None:
    assert directive.parse_spec("3") == [None, None, None]
    assert directive.parse_spec("1") == [None]


def test_counts_in_selector_lists_choose_default_children() -> None:
    assert directive.parse_spec("1,worker,2") == [None, "worker", None, None]
    with pytest.raises(directive.DirectiveError, match="1024"):
        directive.parse_spec("512,worker,512")


def test_parse_spec_model_list_is_one_child_per_model() -> None:
    assert directive.parse_spec("gpt-5,opus") == ["gpt-5", "opus"]
    assert directive.parse_spec("kimi, glm ") == ["kimi", "glm"]


def test_parse_spec_slash_model_id_is_one_child() -> None:
    # provider/model ids pass through whole; the CLI --parallel value shares this
    assert directive.parse_spec("moonshotai/kimi-k2.6") == ["moonshotai/kimi-k2.6"]
    assert directive.parse_spec("a/b,c/d") == ["a/b", "c/d"]


def test_parse_spec_zero_and_empty_models_raise() -> None:
    with pytest.raises(directive.DirectiveError):
        directive.parse_spec("0")
    with pytest.raises(directive.DirectiveError):
        directive.parse_spec(",")


def test_parse_spec_over_limit_refuses_before_allocating() -> None:
    """`/parallel N -- task` refuses an oversized count before building the list.

    Pinned with small values: a test that proves the bound by allocating past it is the bug it tests
    for.
    """
    with pytest.raises(directive.DirectiveError, match=r"1024"):
        directive.parse_spec("1025")
    with pytest.raises(directive.DirectiveError, match=r"1024"):
        directive.parse_specs(["1023", "a,b,c"])
    with pytest.raises(directive.DirectiveError, match="includes at least 1200 children"):
        directive.parse_specs(["600", "600", "5"])
    assert directive.parse_spec("1024") == [None] * 1024  # the bound is inclusive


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
        ("/parallel fix 2 bugs", "", "fix 2 bugs", [None]),
        ("/parallel 2nd item", "", "2nd item", [None]),
        ("/parallel 2,3 compare", "", "2,3 compare", [None]),
        ("/parallel 3: rename it", "", "3: rename it", [None]),
        ("/parallel src/2.py", "", "src/2.py", [None]),
        ("/parallel a/b,c task", "", "a/b,c task", [None]),
        ("/parallel opus -- task", "opus", "task", ["opus"]),
        ("/parallel a/b, c -- task", "a/b, c", "task", ["a/b", "c"]),
    ],
)
def test_only_an_explicit_separator_introduces_a_spec(
    text: str, spec: str, task: str, models: list[str | None]
) -> None:
    """Paths, model lists and a first word that only starts with digits stay task text."""
    (seg,) = directive.parse_directive(text) or []
    assert (seg.spec, seg.task) == (spec, task)
    assert directive.parse_spec(seg.spec) == models


_LONG = "rename every helper of the parser module and update each of its callers in the tests"
_CUT = "rename every helper of the parser module and update each of…"


@pytest.mark.parametrize(
    ("text", "counted", "number", "task"),
    [
        ("/parallel 2 fix it", "starts 2 children", "2", "fix it"),
        ("/parallel 1 fix it", "starts one child", "1", "fix it"),
        ("/parallel 1024 fix it", "starts 1024 children", "1024", "fix it"),
        ("/parallel ٢ fix it", "starts 2 children", "٢", "fix it"),
        ("/parallel 2 --task", "starts 2 children", "2", "--task"),
        ("/parallel\t2\nfix it \n\nand its test", "starts 2 children", "2", "fix it"),
        (f"/parallel 2 {_LONG}", "starts 2 children", "2", _CUT),
        ("/parallel a /parallel 2 fix it", "starts 2 children", "2", "fix it"),
        ("/parallel 0 fix it", "", "0", "fix it"),
        ("/parallel 1025 fix it", "", "1025", "fix it"),
        ("/parallel 2025 report", "", "2025", "report"),
        (f"/parallel {'9' * 5000} fix it", "", "9" * 5000, "fix it"),
    ],
)
def test_a_number_without_a_separator_is_refused_with_each_reading_that_works(
    text: str, counted: str, number: str, task: str
) -> None:
    """`/parallel 2 fix it` started one child on `2 fix it`.

    The refusal gives both readings in the operator's words, and a form it gives does what it says.
    A number a spec refuses as a count leaves the second reading alone.
    """
    first = f'`/parallel {number} -- {task}` {counted} on "{task}"; ' if counted else ""
    second = f'`/parallel 1 -- {number} {task}` starts one child on "{number} {task}".'
    with pytest.raises(directive.DirectiveError) as refused:
        directive.parse_directive(text)
    assert str(refused.value) == f"/parallel needs `--` after a number: {first}{second}"

    if counted:
        assert _segs(f"/parallel {number} -- {task}") == [(number, task)]
        assert directive.parse_spec(number) == [None] * int(number)
    assert _segs(f"/parallel 1 -- {number} {task}") == [("1", f"{number} {task}")]


def test_a_number_without_a_separator_is_text_where_the_command_is() -> None:
    """In a plan, an ask and a child's task neither form of the refusal starts a child."""
    text: list[directive.Surface] = ["plan/ask", "child"]
    acts: list[directive.Surface] = ["start", "acp start", "acp", "next"]
    for surface in text:
        assert directive.steer_problem("/parallel 2 fix it", surface) is None
        assert "needs a task after --" in (directive.steer_problem("/parallel 2 --", surface) or "")
    for surface in acts:
        problem = directive.steer_problem("/parallel 2 fix it", surface) or ""
        assert 'starts 2 children on "fix it"' in problem, surface


@pytest.mark.parametrize("number", ["2", "0", "2025"])
def test_a_number_alone_is_refused_as_a_spec_without_a_task(number: str) -> None:
    """`/parallel 2` started one child on the task `2`."""
    with pytest.raises(directive.DirectiveError) as refused:
        directive.parse_directive(f"/parallel {number}")
    example = f"e.g. `/parallel {number} -- fix the bug`"
    assert str(refused.value) == f"/parallel {number} needs a task after --, {example}"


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
    assert _segs("/parallel a --task") == [("", "a --task")]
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


def test_child_limit_applies_to_an_explicit_spec() -> None:
    (seg,) = directive.parse_directive("/parallel 1025 -- task") or []
    with pytest.raises(directive.DirectiveError, match=r"1025 children.*1024"):
        directive.parse_spec(seg.spec)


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
    assert directive.parse_spec("\u00b2") == ["\u00b2"]  # a (bogus) model token, no raise
    assert _segs("/parallel \u00b2 fix the bug") == [("", "\u00b2 fix the bug")]
    # A genuine Unicode decimal digit still counts as a child count (int('٢')==2).
    assert directive.parse_spec("\u0662") == [None, None]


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
    assert "pin needs an instruction" in (directive.steer_problem("/pin", "next") or "")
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
    assert directive.steer_problem("/pin keep the API stable", "next") is None
    assert directive.steer_problem("/parallel 2 -- try the other design") is None
    assert directive.steer_problem("focus on the parser") is None


@pytest.mark.parametrize("surface", ["start", "next", "acp"])
@pytest.mark.parametrize(
    "text",
    ["/Clear", "/COMPACT keep the auth work", "/Btw why?", "/Now hurry up", "/STOP", "/Shells"],
)
def test_steer_problem_refuses_a_composer_command_in_any_letter_case(
    text: str, surface: directive.Surface
) -> None:
    """The parsers fold case and the refusal did not, so `/Clear` passed as an instruction."""
    word = text.split(maxsplit=1)[0].lower()
    assert directive.steer_problem(text, surface) == (
        f"{word} is a composer command, not an instruction"
    )
    assert directive.steer_problem("/Task queue this", "next") is None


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
