from __future__ import annotations

import inspect

import pytest

from agent6 import directive
from agent6.ui import directive_completion
from agent6.ui.cli import menu_input, steer_menu
from agent6.ui.tui import composer
from agent6.ui.web import page


def test_argument_completers_never_name_a_command() -> None:
    """Only the registry maps a command word to a completion kind."""
    js = (
        page.client_script("client_completions.js")
        .split("function attachDirectiveCompletion(", 1)[1]
        .split("\n}", 1)[0]
    )
    for source in (
        inspect.getsource(directive_completion),
        inspect.getsource(composer.SteerInput.argument_completions),
        inspect.getsource(composer.SteerInput._complete_argument),
        inspect.getsource(composer.SteerInput.argument_hint),
        inspect.getsource(menu_input._Reader.open_menu),
        inspect.getsource(steer_menu._line_reader),
        js,
    ):
        for row in directive.COMMANDS:
            assert row.name not in source


def _fragment(text: str, caret: int | None = None) -> str | None:
    at = len(text) if caret is None else caret
    fragment = directive_completion.argument_fragment(text, at, "steer")
    return fragment.text if fragment else None


def test_argument_fragment_first_segment() -> None:
    assert _fragment("/parallel gp") == "gp"
    assert _fragment("/parallel ") == ""
    assert _fragment("/parallel 2") is None  # a bare child count, not a model fragment


def test_argument_fragment_later_segment_under_construction() -> None:
    """A later `/parallel` segment's spec fragment completes like the first one's."""
    assert _fragment("/parallel 2 -- task A /parallel gp") == "gp"
    assert _fragment("/parallel 2 -- task A /parallel gpt-5,op") == "op"
    assert _fragment("/parallel low:helper,max:p/model:free") == "p/model:free"
    assert _fragment("/parallel p/a,off:rev") == "rev"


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
def test_argument_fragment_keeps_completing_until_separator(text: str, fragment: str) -> None:
    """Spaces in a comma-separated spec do not end model completion."""
    assert _fragment(text) == fragment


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
def test_argument_fragment_none_after_separator_or_for_child_count(text: str) -> None:
    assert _fragment(text) is None


@pytest.mark.parametrize(
    ("text", "caret"),
    [
        ("/parallel fix the parser in foo.py", len("/parallel ")),
        ("/parallel fix the bug", None),
        ("/parallel fix the login, then test", None),
        ("/parallel fix the login, then", None),
        ("/parallel fix the bug -- now", len("/parallel fix")),
    ],
)
def test_argument_fragment_none_in_task_text(text: str, caret: int | None) -> None:
    """Words a space separates are task text: Tab before a task replaced it with a model."""
    assert _fragment(text, caret) is None


@pytest.mark.parametrize(
    "text",
    [
        "/parallel 2|,o/alpha -- fix",
        "/parallel o/a,2|,o/b -- fix",
        "/parallel o/alpha,2| -- fix",
        "/parallel o/alpha, 2|",
    ],
)
def test_argument_fragment_none_for_a_count_beside_models(text: str) -> None:
    """A count is no model fragment: Tab after `2` in `o/alpha,2` put a route there."""
    assert _fragment(text.replace("|", ""), text.index("|")) is None
    assert _fragment("/parallel 2, o/") == "o/"


def test_argument_fragment_none_without_a_leading_directive() -> None:
    # a message not starting with /parallel is not a directive at all
    assert _fragment("do this /parallel 2") is None
    # /parallel embedded in a path is not whitespace-delimited: not a directive
    assert _fragment("edit src/parallel foo") is None
