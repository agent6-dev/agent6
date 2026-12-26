# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A CLI prompt with a closed set of answers asks again at a word that names none of them.

`Execute it now?` has its own tests beside the plan it executes.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Callable, Iterator, Mapping

import pytest

from agent6.config import model as config_model
from agent6.config import provider_templates
from agent6.ui.cli import (
    connect_entry,
    connect_oauth,
    init_wizard,
    mcp_add,
    mcp_sign_in_flow,
    preflight_prompts,
    steer_tty,
)

_BACKENDS = "(anthropic/openai/chatgpt/responses/claude_code)"
_NOTHING = connect_entry.Leaves("", "")


@dataclasses.dataclass(frozen=True, slots=True)
class _Prompt:
    """One prompt, and what the function that asks it returns.

    Attributes:
        ask: Asks and returns the outcome.
        first: The first line asked.
        hint: What follows `give one option: ` when it asks again.
        outcomes: The outcome of each answer, the empty line among them.
        end: The outcome at the end of input; an exception class when it leaves as one.
        interrupt: The outcome at Ctrl-C, in the same form.
        terminal: The prompt reads the controlling terminal rather than standard input.
    """

    ask: Callable[[], object]
    first: str
    hint: str
    outcomes: Mapping[str, object]
    end: object = False
    interrupt: object = KeyboardInterrupt
    terminal: bool = False


def _unconfined() -> bool:
    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": "allow"}})
    return preflight_prompts.confirm_unconfined_autorun("none", cfg)


def _token_command() -> int:
    return connect_entry.write_shown_values(
        "ant",
        "anthropic",
        connect_entry.Current(_NOTHING, _NOTHING, {}),
        provider_templates.PROVIDER_TEMPLATES["ant"],
        pathlib.Path("config.toml"),
        to_repo=False,
        config_paths=(),
    )


_NO = {"y": True, "yes": True, "n": False, "no": False, "": False}
_YES = _NO | {"": True}
_PROMPTS = {
    "run branch": _Prompt(
        lambda: preflight_prompts.confirm_run_on_run_branch("agent6/r"),
        "  Start a new run here anyway? [y/N]: ",
        "[y/N]: ",
        _NO,
        interrupt=False,
    ),
    "unsandboxed run": _Prompt(_unconfined, "Continue? [y/N]: ", "[y/N]: ", _NO, terminal=True),
    "mcp token": _Prompt(
        lambda: mcp_add._cleartext_token_go_ahead("http://mcp.corp.internal/mcp", "TOK"),
        "Add anyway? [y/N]: ",
        "[y/N]: ",
        _NO,
        end=EOFError,
    ),
    "mcp sign-in": _Prompt(mcp_sign_in_flow._go_ahead, "Continue? [y/N] ", "[y/N]: ", _NO),
    "token command": _Prompt(
        _token_command, "Write it? [y/N]: ", "[y/N]: ", {"y": 0, "yes": 0, "n": 2, "": 2}, end=2
    ),
    "init, yes": _Prompt(
        lambda: init_wizard._ask("Create it?", True),
        "Create it? [Y/n]: ",
        "[Y/n]: ",
        _YES,
        end=True,
    ),
    "init, no": _Prompt(
        lambda: init_wizard._ask("Append it?", False), "Append it? [y/N]: ", "[y/N]: ", _NO
    ),
    "credential": _Prompt(
        lambda: connect_oauth.prompt_credential("work", to_repo=False),
        "Credential for work (key/oauth/none) [key]: ",
        "(key/oauth/none) [key]: ",
        {"none": "none", "key": "key", "": "key"},
        end="key",
    ),
    "backend": _Prompt(
        lambda: connect_entry.prompt_backend("work", "", "openai"),
        f"Backend for 'work' {_BACKENDS} [openai]: ",
        f"{_BACKENDS} [openai]: ",
        {"anthropic": "anthropic", "claude_code": "claude_code", "": "openai"},
        end=None,
    ),
}


@pytest.fixture(params=_PROMPTS)
def prompt(
    request: pytest.FixtureRequest, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> _Prompt:
    """Return each prompt in turn, at a terminal and with an empty home."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    return _PROMPTS[request.param]


def _type(
    monkeypatch: pytest.MonkeyPatch, prompt: _Prompt, *lines: str | type[BaseException]
) -> list[str]:
    """Type the lines at the prompt's own source and return the list its questions join."""
    asked: list[str] = []
    typed: Iterator[str | type[BaseException]] = iter(lines)

    def read(text: str) -> str:
        asked.append(text)
        line = next(typed)
        if isinstance(line, str):
            return line
        raise line

    def read_terminal(text: str) -> str | None:
        try:
            return read(text)
        except EOFError:
            return None

    def unread(text: str) -> str:
        pytest.fail(f"{text!r} read the other source")

    monkeypatch.setattr("builtins.input", unread if prompt.terminal else read)
    monkeypatch.setattr(steer_tty, "tty_prompt", read_terminal if prompt.terminal else unread)
    return asked


def _outcome(prompt: _Prompt) -> object:
    try:
        return prompt.ask()
    except (EOFError, KeyboardInterrupt) as exc:
        return type(exc)


def test_a_word_that_names_no_answer_is_asked_about_again(
    prompt: _Prompt, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`yse` counted as no at six prompts, and ended `connect` with an error at two."""
    for answer, outcome in prompt.outcomes.items():
        for typed in (answer, f" {answer.upper()} "):
            asked = _type(monkeypatch, prompt, "yse", typed)
            assert _outcome(prompt) == outcome, typed
            assert asked == [prompt.first, f"give one option: {prompt.hint}"]


def test_the_end_of_input_ends_a_prompt_that_asks_again(
    prompt: _Prompt, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second line ends as the first does, so a closed input never loops."""
    for typed, outcome in ((EOFError, prompt.end), (KeyboardInterrupt, prompt.interrupt)):
        asked = _type(monkeypatch, prompt, "yse", typed)
        assert _outcome(prompt) == outcome, typed
        assert len(asked) == 2


def test_the_first_line_and_what_ends_it_stay(
    prompt: _Prompt, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An answer, an empty line, the end of input and Ctrl-C each decide at the first line."""
    ends = ((EOFError, prompt.end), (KeyboardInterrupt, prompt.interrupt))
    for typed, outcome in (*prompt.outcomes.items(), *ends):
        asked = _type(monkeypatch, prompt, typed)
        assert _outcome(prompt) == outcome, typed
        assert asked == [prompt.first]
