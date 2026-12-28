# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`/model`, `/effort` and `/preset` do what their flags and their pickers do.

In a running session the first two queue the pick that the loop takes before its next model call.
Tests of the terminal UI's composer are in tests/tui, of the editor's prompt in tests/acp.
"""

from __future__ import annotations

import os
import pathlib
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from agent6 import directive, kinds, paths
from agent6.config import model as config_model
from agent6.models import validate
from agent6.sessions import ipc_requests, ipc_steer, process
from agent6.ui import directive_actions, spawn
from agent6.ui.cli import repl, session_prompt, steer_menu
from agent6.ui.cli import resume as cli_resume
from agent6.ui.cli import run as cli_run
from agent6.ui.web import actions
from tests import launch_env
from tests.unit import test_interactive_repl
from tests.unit import test_session_role as roles
from tests.unit.test_driver_change import Endpoint, endpoint, run  # noqa: F401  # fixture
from tests.unit.test_session_role import repo  # noqa: F401  # fixture

_PRESET = (
    '[presets.quick.models.brief]\nmodel = "chatgpt/gpt-6.1-terra"\n'
    "[presets.quick.harness]\nmax_turns = 3\n"
)
_AT_NEXT = "applies before the next model call"
_LEVELS = "auto, off, low, medium, high, xhigh or max"


def _made_live(session_id: str = "s-AAAAAA") -> pathlib.Path:
    """Put an ended session back in its start, with this process as its worker."""
    session_dir = roles.directory(session_id)
    (session_dir / "logs.jsonl").write_text('{"type": "session.start", "mode": "run"}\n')
    process.write_worker_pid(session_dir, os.getpid())
    return session_dir


@pytest.fixture
def live(endpoint: Endpoint) -> pathlib.Path:  # noqa: F811
    """Return a running session that a start recorded as `deep`, under the preset `quick`."""
    endpoint.write(_PRESET)
    assert run("s-AAAAAA", "--model", "deep", "--preset", "quick") == 0
    return _made_live()


Typed = Callable[[str], str]


def _pause_menu(line: str, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> str:
    lines = iter([line, "/continue"])
    directory = roles.directory()
    assert steer_menu.pause_menu(directory, input_fn=lambda _prompt: next(lines)) == ""
    return capsys.readouterr().out


def _commit_prompt(line: str, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> str:
    lines = iter([line, "/continue"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(lines))
    tracker = test_interactive_repl._budget()
    hook = repl.build_repl_hook(pathlib.Path.cwd(), tracker, session_id="s-AAAAAA")
    capsys.readouterr()
    assert hook(1, "abc") == "continue"
    return capsys.readouterr().err


def _steer_command(line: str, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> str:
    roles.cli("steer", "s-AAAAAA", line)
    captured = capsys.readouterr()
    return captured.out + captured.err


def _web_steer(line: str, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> str:
    return actions.steer(pathlib.Path.cwd(), "s-AAAAAA", line)[1]


_LIVE_SURFACES = [_pause_menu, _commit_prompt, _steer_command, _web_steer]


@pytest.fixture(params=_LIVE_SURFACES, ids=lambda surface: surface.__name__.strip("_"))
def typed(
    request: pytest.FixtureRequest,
    live: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> Iterator[Typed]:
    """Return a function that types a line at one surface of the running session."""

    def submit(line: str) -> str:
        assert ipc_requests.waiting_driver_pick(live) is None, line
        assert not ipc_steer.steer_request_pending(live), line
        capsys.readouterr()
        printed = request.param(line, monkeypatch, capsys)
        assert not ipc_steer.steer_request_pending(live), line
        return printed

    yield submit
    assert not ipc_steer.steer_request_pending(live), "the line reached the model"


def test_a_live_line_queues_the_pick(typed: Typed, live: pathlib.Path) -> None:
    for line, (model, effort, words) in [
        ("/model small", ("small", "", ("model small",))),
        ("/Model chatgpt/gpt-6.3-astra", ("chatgpt/gpt-6.3-astra", "", ())),
        # A role of the preset that the session recorded.
        ("/model brief", ("brief", "", ())),
        ("/effort max", ("", "max", ("effort max",))),
        ("/EFFORT auto", ("", "auto", ())),
    ]:
        name, value = line[1:].split()
        assert f"{name.lower()} {value}: {_AT_NEXT}" in typed(line), line
        queued = ipc_requests.take_driver_pick(live)
        assert queued is not None, line
        assert (queued.model, queued.effort) == (model, effort), line
        assert not words or queued.typed == words, line


_STOP_FIRST = (
    "/preset applies at a start, and the session is running: stop it, then resume it with"
    " --preset {0}, or type /preset {0} before its next message"
)


def test_a_live_line_refuses_what_needs_no_loop(typed: Typed, live: pathlib.Path) -> None:
    for line, said in [
        (
            "/model high:small",
            "'high:small': /model takes a role or provider/model; set the effort with /effort",
        ),
        (
            "/model max:chatgpt/gpt-6.1-terra",
            "'max:chatgpt/gpt-6.1-terra': /model takes a role or provider/model;"
            " set the effort with /effort",
        ),
        ("/effort hi", f"'hi': /effort takes {_LEVELS}"),
        # The flag takes no `inherit` and one letter case.
        ("/effort inherit", f"'inherit': /effort takes {_LEVELS}"),
        ("/effort HIGH", f"'HIGH': /effort takes {_LEVELS}"),
        ("/effort high please", f"'high please': /effort takes {_LEVELS}"),
        ("/preset quick", _STOP_FIRST.format("quick")),
        ("/Preset nosuch", _STOP_FIRST.format("nosuch")),
    ]:
        assert said in typed(line), line
        assert ipc_requests.take_driver_pick(live) is None, line


def test_an_unknown_role_reads_as_the_flag_does(
    typed: Typed, live: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The roles are those of the config under the session's recorded preset."""
    said = typed("/model tiny")
    capsys.readouterr()
    assert roles.cli("run", "--preset", "quick", "--model", "tiny", "Inspect it") == 2
    flag = capsys.readouterr().err.strip().splitlines()[-1].partition('"tiny": ')[2]
    assert flag.startswith("no such role (roles: brief, deep, default, ")
    assert f'"tiny": {flag}' in said
    assert ipc_requests.take_driver_pick(live) is None


def test_a_word_alone_shows_what_the_session_recorded(typed: Typed, live: pathlib.Path) -> None:
    for line, said in [
        ("/model", "model: anthropic/claude-opus-5-6 (deep)"),
        ("/effort", "effort: high"),
        ("/Preset", "preset: quick"),
    ]:
        printed = typed(line)
        assert said in printed, line
        assert "still queued" not in printed and "stays queued" not in printed, line
        assert ipc_requests.take_driver_pick(live) is None, line


def test_the_values_without_a_role_an_effort_or_a_preset(
    endpoint: Endpoint,  # noqa: F811
) -> None:
    """The mode's own role goes without saying; no effort sent is `auto`, no preset `none`."""
    assert run() == 0
    session_dir = _made_live()
    shown = [
        directive_actions.act_on_directive(session_dir, f"/{name}")
        for name in ("model", "effort", "preset")
    ]
    assert shown == [
        (True, "model: anthropic/claude-base"),
        (True, "effort: auto"),
        (True, "preset: none"),
    ]


def test_now_cuts_no_call_for_a_pick(
    live: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The pick waits for the next call, so `/now` before it asks for nothing more."""
    assert directive_actions.submit_composer_line(live, "/now /model small") == (
        True,
        f"model small: {_AT_NEXT}",
    )
    assert roles.cli("steer", "s-AAAAAA", "--now", "/effort low") == 0
    assert not ipc_steer.steer_interrupt_pending(live)
    queued = ipc_requests.take_driver_pick(live)
    assert queued is not None and queued.typed == ("model small", "effort low")


def test_a_role_of_the_front_ends_config_file_is_known(
    live: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pause menu read the config without the invocation's `--config`."""
    over = tmp_path / "over.toml"
    over.write_text('[models.extra]\nmodel = "chatgpt/gpt-6.1-terra"\n')
    lines = iter(["/model extra", "/continue"])
    steer_menu.pause_menu(live, input_fn=lambda _prompt: next(lines), config_paths=(over,))
    hook_lines = iter(["/model extra", "/continue"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(hook_lines))
    tracker = test_interactive_repl._budget()
    root = pathlib.Path.cwd()
    repl.build_repl_hook(root, tracker, session_id="s-AAAAAA", config_paths=(over,))(1, "abc")
    queued = ipc_requests.take_driver_pick(live)
    assert queued is not None and queued.typed == ("model extra", "model extra")


def test_a_skill_of_the_name_is_not_reached_by_its_slash_word(
    live: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The table wins over a skill, for `/preset` too, which the menu does not offer."""
    named = {f"/{name}": ("A skill.", "Do it.") for name in ("model", "effort", "preset")}
    # The menu offers no skill of these names, and `agent6 skills install` says why.
    assert named.keys() <= steer_menu.BARE_MENU_COMMANDS
    monkeypatch.setattr(steer_menu, "menu_choices", lambda _paths=(): (named, ()))
    lines = iter(["/preset", "/preset quick", "/effort", "/model small", "/continue"])
    assert steer_menu.pause_menu(live, input_fn=lambda _prompt: next(lines)) == ""
    said = capsys.readouterr().out
    assert "preset: quick" in said and _STOP_FIRST.format("quick") in said
    assert "effort: high" in said and f"model small: {_AT_NEXT}" in said


def test_two_typed_picks_are_one_change_of_the_running_session(
    endpoint: Endpoint,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A model and an effort typed during one call reach the next call together."""

    def typing(_request: dict[str, Any]) -> launch_env.Reply:
        for line in ("/model deep", "/effort max"):
            assert directive_actions.submit_composer_line(roles.directory(), line)[0]
        return ("read_file", {"path": "."})

    endpoint.script.append(typing)
    assert run() == 0
    assert roles.ran(endpoint.calls) == [("claude-base", None), ("claude-opus-5-6", "max")]
    captured = capsys.readouterr()
    now = (
        "now anthropic/claude-opus-5-6 (deep), effort max (was anthropic/claude-base, effort auto)"
    )
    assert (captured.out + captured.err).count(now) == 1


def test_a_steer_of_a_session_that_is_not_running_names_the_flag(
    live: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (live / "worker.pid").unlink()
    capsys.readouterr()
    for name in ("model", "effort", "preset"):
        for line in (f"/{name}", f"/{name} x"):
            assert roles.cli("steer", "s-AAAAAA", line) == 2, line
            said = capsys.readouterr().err.strip()
            assert said.endswith(
                f"session s-AAAAAA is not running: pass --{name} to agent6 resume s-AAAAAA"
            ), line
            assert ipc_requests.take_driver_pick(live) is None, line
            assert not ipc_steer.steer_request_pending(live), line


@pytest.mark.parametrize(
    "argv",
    [
        ["run"],
        ["plan"],
        ["ask"],
        ["resume", "s-AAAAAA", "--steer"],
        ["fork", "s-AAAAAA", "--steer"],
    ],
    ids=lambda argv: argv[0],
)
def test_the_words_are_no_task_and_no_steer(
    endpoint: Endpoint,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> None:
    """A task or a steer has the flag, and no composer of its own to type the line in."""
    assert run() == 0
    before = len(endpoint.calls)
    sessions = paths.state_dir(pathlib.Path.cwd()) / "sessions"
    for name in ("model", "effort", "preset"):
        for line in (f"/{name}", f"/{name.upper()} small"):
            capsys.readouterr()
            assert roles.cli(*argv, line) == 2, line
            said = capsys.readouterr().err.strip().splitlines()[-1]
            assert said.endswith(f"/{name} is not an instruction: pass --{name} instead"), line
            assert len(endpoint.calls) == before, line
            assert {d for d in sessions.glob("*/*") if d.is_dir()} == {roles.directory()}, line


@pytest.mark.usefixtures("live")
def test_the_spawners_refuse_the_words_before_a_process_starts() -> None:
    """The web and the terminal UI start work through these two."""
    cwd, said = pathlib.Path.cwd(), "/model is not an instruction: pass --model instead"
    assert spawn.spawn_new_work(cwd, "run", "/model small") == (None, said)
    assert spawn.spawn_detached_resume(cwd, "s-AAAAAA", steer="/model small") == said


def test_help_of_a_first_task_leaves_out_the_words_that_it_refuses(
    capsys: pytest.CaptureFixture[str],
    endpoint: Endpoint,  # noqa: F811
) -> None:
    """`agent6 run /help` lists what a first task runs, and there the three have their flags."""
    assert roles.cli("run", "/help") == 0
    shown = {line.split()[0] for line in capsys.readouterr().out.splitlines()}
    assert shown == {row.name for row in directive.commands_for("start")} - {
        "/effort",
        "/model",
        "/preset",
    }
    assert not (paths.state_dir(pathlib.Path.cwd()) / "sessions").exists()


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Return the flags of each start and resume that a prompt between executions makes."""
    flags: list[dict[str, Any]] = []

    def recording(command: Callable[..., int]) -> Callable[..., int]:
        def run_it(*args: Any, **kwargs: Any) -> int:
            flags.append({name: kwargs[name] for name in ("preset", "model", "effort")})
            return command(*args, **kwargs)

        return run_it

    monkeypatch.setattr(cli_run, "_cmd_run", recording(cli_run._cmd_run))
    monkeypatch.setattr(cli_resume, "_cmd_resume", recording(cli_resume._cmd_resume))
    return flags


_NONE = {"preset": "", "model": "", "effort": None}
_GOES = "goes out with the next message"


def _at_next(*lines: str, session_id: str = "s-AAAAAA") -> int:
    """Type lines at the `next` prompt of an ended session, then leave it."""
    answers = iter([*lines, "/exit"])
    return session_prompt.end_of_session_prompt(
        rc=0,
        session_id=session_id,
        session_dir=roles.directory(session_id),
        ask=lambda _prompt: next(answers),
    )


def test_picks_typed_at_next_go_out_with_one_message(
    endpoint: Endpoint,  # noqa: F811
    sent: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The prompt took each word for a typo, and had no way to change the model or the effort."""
    endpoint.write(_PRESET)
    assert run() == 0
    endpoint.calls.clear()
    sent.clear()
    capsys.readouterr()
    lines = ["/model", "/model small", "/Effort max", "/preset quick", "/model", "/effort"]
    assert _at_next(*lines, "/preset", "Go on", "/model", "/preset", "And again") == 0
    said = [line for line in capsys.readouterr().err.splitlines() if " is not sent" in line]
    assert said == [], "the sentence for a lone slash word"
    assert roles.ran(endpoint.calls) == [("gpt-6.1-terra", "max")] * 2
    # One start for every pick, and no flag at the message after it: the session keeps them.
    assert sent == [{"preset": "quick", "model": "small", "effort": "max"}, _NONE]


def test_next_says_what_the_pickers_show(
    endpoint: Endpoint,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    endpoint.write(_PRESET)
    assert run() == 0
    capsys.readouterr()
    words = ["/model", "/effort", "/preset"]
    _at_next(*words, "/model small", "/effort", "/effort max", "/preset quick", *words)
    said = [line.removeprefix("[agent6] ") for line in capsys.readouterr().err.splitlines()]
    assert said == [
        "model: anthropic/claude-base (as recorded)",
        "effort: auto (as recorded)",
        "preset: none (as recorded)",
        f"model small: {_GOES}",
        "effort: low (config default)",  # the picked role brings its own
        f"effort max: {_GOES}",
        f"preset quick: {_GOES}",
        "model: small (chatgpt/gpt-6.1-terra)",
        "effort: max",
        "preset: quick",
    ]


@pytest.mark.parametrize("prompt", ["next", "ask"])
def test_a_pick_that_a_start_refuses_is_refused_at_once(
    endpoint: Endpoint,  # noqa: F811
    sent: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    prompt: str,
) -> None:
    """The refusal came with the next message, and took the message with it."""
    assert run() == 0
    endpoint.calls.clear()
    sent.clear()
    checked = validate.validate_configured_model

    def listed(cfg: config_model.Config, role: kinds.BuiltinRole) -> validate.ModelValidation:
        """Answer for one id as a provider does whose listing lacks it."""
        if cfg.models.effective(role).model != "clade":
            return checked(cfg, role)
        return validate.ModelValidation(("clade",), {"clade": ("claude-base",)}, True)

    monkeypatch.setattr(validate, "validate_configured_model", listed)
    for line, said in [
        (
            "/model high:small",
            "'high:small': /model takes a role or provider/model; set the effort with /effort",
        ),
        ("/model tiny", roles._NO_TINY),
        ("/effort hi", f"'hi': /effort takes {_LEVELS}"),
        ("/preset nosuch", "unknown preset 'nosuch'. Known presets: "),
        (
            "/model anthropic/clade",
            "--model 'anthropic/clade' is not in anthropic's model listing (checked live)."
            " Closest: claude-base. Pass an id as provider/model.",
        ),
    ]:
        capsys.readouterr()
        if prompt == "next":
            assert _at_next(line) == 0, line
        else:
            answers = iter([line, "/exit"])
            monkeypatch.setattr("builtins.input", lambda _prompt="", it=answers: next(it))
            assert session_prompt.ask_prompt((), None) == 0, line
        assert said in capsys.readouterr().err, line
        assert (sent, endpoint.calls) == ([], []), line


def test_picks_typed_at_ask_stand_over_the_flags_of_the_command(
    endpoint: Endpoint,  # noqa: F811
    sent: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A start takes them over `--model`; the follow-up after it and a new session do not."""
    lines = ["/model", "/model small", "/effort max", "One?", "/model", "Two?", "/reset"]
    answers = iter([*lines, "/model", "Three?", "/effort low", "Four?", "Five?", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    assert session_prompt.ask_prompt((), None, model="deep") == 0
    shown = [line for line in capsys.readouterr().err.splitlines() if " model: " in line]
    assert shown == [
        "[agent6] model: deep (anthropic/claude-opus-5-6)",
        "[agent6] model: small (chatgpt/gpt-6.1-terra, as recorded)",
        "[agent6] model: deep (anthropic/claude-opus-5-6)",
    ]
    assert roles.ran(endpoint.calls) == [
        ("gpt-6.1-terra", "max"),
        ("gpt-6.1-terra", "max"),
        ("claude-opus-5-6", "high"),
        ("claude-opus-5-6", "low"),
        ("claude-opus-5-6", "low"),
    ]
    assert sent == [
        {"preset": "", "model": "small", "effort": "max"},
        _NONE,
        {"preset": "", "model": "deep", "effort": None},
        {"preset": "", "model": "", "effort": "low"},
        _NONE,
    ]


def test_a_pick_stays_when_no_execution_took_it(
    endpoint: Endpoint,  # noqa: F811
    sent: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A question that starts nothing leaves the picks for the one after it."""
    answers = iter(["/model small", "/compact now", "One?", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    assert session_prompt.ask_prompt((), None) == 0
    assert [flags["model"] for flags in sent] == ["small", "small"]
    assert roles.ran(endpoint.calls) == [("gpt-6.1-terra", "low")]


def test_a_question_of_the_command_line_has_the_flag(
    endpoint: Endpoint,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`agent6 ask -i "/model small"` types nothing at the prompt."""
    monkeypatch.setattr("builtins.input", lambda _prompt="": "/exit")
    assert session_prompt.ask_prompt((), "/model small") == 2
    assert "/model is not an instruction: pass --model instead" in capsys.readouterr().err
    assert endpoint.calls == []
