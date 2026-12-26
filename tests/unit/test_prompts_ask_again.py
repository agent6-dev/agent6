# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What a CLI prompt makes of each answer, of Enter, of the end of input and of Ctrl-C.

One with a closed set of answers asks again at a word that names none of them.
`Execute it now?` has its own tests beside the plan it executes.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Callable, Iterator, Mapping
from unittest import mock

import pytest

from agent6 import errors, paths
from agent6.config import model as config_model
from agent6.config import provider_templates
from agent6.ui.cli import (
    answer_cmd,
    common,
    connect,
    connect_entry,
    connect_oauth,
    init_wizard,
    mcp_add,
    mcp_sign_in_flow,
    model,
    preflight_prompts,
    steer_tty,
)

_BACKENDS = "(anthropic/openai/chatgpt/responses/claude_code)"
_NOTHING = connect_entry.Leaves("", "")
_NO_INPUT = "ERROR: no input."


@dataclasses.dataclass(frozen=True, slots=True)
class _Prompt:
    """One prompt, and what the function that asks it returns.

    Attributes:
        ask: Asks and returns the outcome.
        first: The first line asked.
        hint: What follows `give one option: ` when it asks again; "" for a free text.
        outcomes: The outcome of each answer, the empty line among them.
        end: The outcome at the end of input; an `OperatorError` as the line it prints.
        interrupt: The outcome at Ctrl-C; an exception class when it leaves as one.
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


def _model_provider() -> str:
    path = paths.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '[providers.p]\nbackend = "openai"\nbase_url = "http://localhost:1/v1"\n',
        encoding="utf-8",
    )
    return model._prompt_for_provider(())


def _model(options: list[str]) -> str | None:
    with (
        mock.patch.object(model, "_models_for", return_value=options),
        mock.patch.object(model, "_no_models_text", return_value="none known"),
    ):
        return model._prompt_for_model((), "p")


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
    ),
    "init, no": _Prompt(
        lambda: init_wizard._ask("Append it?", False), "Append it? [y/N]: ", "[y/N]: ", _NO
    ),
    "credential": _Prompt(
        lambda: connect_oauth.prompt_credential("work", to_repo=False),
        "Credential for work (key/oauth/none) [key]: ",
        "(key/oauth/none) [key]: ",
        {"none": "none", "key": "key", "": "key"},
        end=_NO_INPUT,
    ),
    "backend": _Prompt(
        lambda: connect_entry.prompt_backend("work", "", "openai"),
        f"Backend for 'work' {_BACKENDS} [openai]: ",
        f"{_BACKENDS} [openai]: ",
        {"anthropic": "anthropic", "claude_code": "claude_code", "": "openai"},
        end=_NO_INPUT,
    ),
    "unpack": _Prompt(
        lambda: steer_tty.tty_confirm("Install them?"),
        "Install them? [y/N]: ",
        "[y/N]: ",
        _NO,
        end=None,
        terminal=True,
    ),
}
_LINES = {
    "provider name": _Prompt(
        lambda: connect._resolve_provider_name(""),
        "Provider name [anthropic]: ",
        "",
        {"": "anthropic", "work": "work"},
        end=_NO_INPUT,
    ),
    "base url": _Prompt(
        lambda: connect_entry._prompt_base_url("https://a.example/v1"),
        "Base URL [https://a.example/v1]: ",
        "",
        {
            "": ("https://a.example/v1", False),
            "https://b.example/v1": ("https://b.example/v1", True),
        },
        end=_NO_INPUT,
    ),
    "model provider": _Prompt(
        _model_provider, "Provider [p]: ", "", {"": "p", "q": "q"}, end=_NO_INPUT
    ),
    "listed model": _Prompt(
        lambda: _model(["big", "tiny"]),
        "Model (name or number): ",
        "",
        {"": "", "2": "tiny", "own": "own"},
        end=_NO_INPUT,
    ),
    "unlisted model": _Prompt(
        lambda: _model([]), "Model: ", "", {"": "", "own": "own"}, end=_NO_INPUT
    ),
    "open question set": _Prompt(
        lambda: answer_cmd._answer_picked((mock.Mock(),)),
        "Answer which set? 1-1, Enter for none: ",
        "",
        {"": 0, "9": 2},
        end=_NO_INPUT,
        terminal=True,
    ),
}


@pytest.fixture(params=_PROMPTS)
def prompt(
    request: pytest.FixtureRequest, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> _Prompt:
    """Return each prompt in turn, at a terminal and with an empty home."""
    return _at_a_terminal(_PROMPTS[request.param], tmp_path, monkeypatch)


@pytest.fixture(params=[*_PROMPTS, *_LINES])
def any_prompt(
    request: pytest.FixtureRequest, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> _Prompt:
    """Return each prompt in turn, the free texts too, as `prompt` does."""
    return _at_a_terminal((_PROMPTS | _LINES)[request.param], tmp_path, monkeypatch)


def _at_a_terminal(
    prompt: _Prompt, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> _Prompt:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    return prompt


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

    def read_terminal(text: str, **_how: object) -> str | None:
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
    except errors.OperatorError as exc:
        return f"ERROR: {exc}"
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


def test_each_first_line_decides_and_its_end_takes_no_default(
    any_prompt: _Prompt, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The end of input was a yes at a `[Y/n]`, and Enter at five free texts."""
    prompt = any_prompt
    ends = ((EOFError, prompt.end), (KeyboardInterrupt, prompt.interrupt))
    for typed, outcome in (*prompt.outcomes.items(), *ends):
        asked = _type(monkeypatch, prompt, typed)
        assert _outcome(prompt) == outcome, typed
        assert asked == [prompt.first]


@pytest.mark.parametrize(
    ("name", "template"), [("work", ""), ("anthropic", "anthropic")], ids=["custom", "template"]
)
def test_an_unknown_stored_backend_is_offered_as_no_default(
    monkeypatch: pytest.MonkeyPatch, name: str, template: str
) -> None:
    """The prompt ended in `[bogus]: `, and Enter only asked again with the same offer."""
    asking = _Prompt(lambda: connect_entry.prompt_backend(name, template, "bogus"), "", "", {})
    asked = _type(monkeypatch, asking, "", "bogus", "openai")
    assert _outcome(asking) == "openai"
    assert asked == [
        f"Backend for {name!r} {_BACKENDS}: ",
        *[f"give one option: {_BACKENDS}: "] * 2,
    ]


def test_an_empty_line_is_no_answer_where_the_prompt_has_no_default() -> None:
    """`answer_for` reads an empty line as a no, so it must not reach it."""
    asked: list[str] = []
    typed = iter(["", " ", "n"])

    def read(prompt: str) -> str:
        asked.append(prompt)
        return next(typed)

    assert common.prompt_choice("Sure? [y/n]: ", read=read, default=None) == "no"
    assert asked == ["Sure? [y/n]: ", *["give one option: [y/n]: "] * 2]


@pytest.mark.parametrize("end", [None, EOFError], ids=["returns None", "raises"])
@pytest.mark.parametrize(("default", "words"), [("no", ()), ("yes", ()), ("a", ("a", "b"))])
def test_a_reader_that_raises_and_one_that_returns_none_end_alike(
    end: type[EOFError] | None, default: str, words: tuple[str, ...]
) -> None:
    """An `EOFError` passed through, and each caller made its own of it."""

    def read(_prompt: str) -> str | None:
        if end is None:
            return None
        raise end

    assert common.prompt_choice("? ", read=read, default=default, words=words) is None
