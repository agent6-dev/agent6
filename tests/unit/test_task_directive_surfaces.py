# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`/task` writes the queue, never the steer channel, wherever it is typed.

One owner parses a composer line (`ui.directives`), so the web composer, the
pause menu and `agent6 steer` all act on the same words the same way. The TUI
composer is covered by tests/tui/test_tui_task_directive.py, which needs a
running app.
"""

from __future__ import annotations

import json
import os
import pathlib
from collections.abc import Callable

import pytest

from agent6 import directive, paths
from agent6.app.parallel import launch as child_launch
from agent6.sessions import ipc_requests, ipc_steer, process
from agent6.ui.cli import child_agent, entry
from agent6.ui.web import actions
from tests import child_env, launch_env


def _live_run(tmp_path: pathlib.Path) -> pathlib.Path:
    d = paths.state_dir(tmp_path) / "sessions" / "runs" / "live-one-AAAAAA"
    d.mkdir(parents=True, exist_ok=True)
    (d / "logs.jsonl").write_text('{"type": "session.start", "mode": "run"}\n', encoding="utf-8")
    process.write_worker_pid(d, os.getpid())
    return d


def test_parse_task_takes_the_text_and_leaves_other_lines_alone() -> None:
    assert directive.parse_task("/task add a --json flag") == "add a --json flag"
    assert directive.parse_task("/task") == ""  # a bare directive: the caller says so
    assert directive.parse_task("/taskfoo bar") is None
    assert directive.parse_task("mention /task in a sentence") is None
    assert directive.parse_task("/task first line\nsecond line") == "first line\nsecond line"


def test_the_directive_is_offered_on_a_live_or_ended_run() -> None:
    assert "/task" in {c.name for c in directive.commands_for("steer")}
    assert "/task" in {c.name for c in directive.commands_for("resume")}
    assert "/task" in {c.name for c in directive.commands_for("next")}
    assert directive.steer_problem("/task", "next") == "/task needs the work: /task <text>"
    for text in ("/standing keep testing", "/retire 0001", "/metric off"):
        assert directive.steer_problem(text, "next") == directive.steer_problem(text)


def test_the_web_composer_queues_instead_of_steering(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    d = _live_run(tmp_path)

    ok, msg = actions.steer(tmp_path, "live-one-AAAAAA", "/task add a --json flag")

    assert ok and msg.startswith("task queued")
    assert [r.text for r in ipc_requests.drain_requests(d)] == ["add a --json flag"]
    assert not ipc_steer.steer_request_pending(d)


def test_the_web_composer_refuses_a_bare_directive(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    d = _live_run(tmp_path)

    ok, msg = actions.steer(tmp_path, "live-one-AAAAAA", "/task")

    assert not ok
    assert "/task needs the work" in msg
    assert [r.text for r in ipc_requests.drain_requests(d)] == []


def _paused(tmp_path: pathlib.Path) -> pathlib.Path:
    """A session dir mid-pause: the menu reads its state off disk."""
    (tmp_path / "logs.jsonl").write_text(
        '{"type": "session.start", "user_task": "t", "mode": "run"}\n', encoding="utf-8"
    )
    process.write_worker_pid(tmp_path, os.getpid())
    return tmp_path


def _feed(lines: list[str]) -> Callable[[str], str]:
    it = iter(lines)
    return lambda _prompt: next(it)


def test_the_pause_menu_queues_and_re_prompts(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`/task <text>` through the real prompt reaches the queue, not the model as steer text.

    `/task` shares a prefix with `/tasks` and the argument branch listed its own commands.
    """
    from agent6.ui.cli import steer_menu

    d = _paused(tmp_path)

    assert steer_menu.pause_menu(d, input_fn=_feed(["/task ship the changelog", "/continue"])) == ""

    assert "task queued" in capsys.readouterr().out
    assert [r.text for r in ipc_requests.drain_requests(d)] == ["ship the changelog"]


def test_the_pause_menu_refuses_a_bare_directive(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from agent6.ui.cli import steer_menu

    d = _paused(tmp_path)

    assert steer_menu.pause_menu(d, input_fn=_feed(["/task", "/continue"])) == ""

    assert "/task needs the work" in capsys.readouterr().out
    assert [r.text for r in ipc_requests.drain_requests(d)] == []


def test_a_partial_command_never_fires(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A prefix drives Tab completion, never an action.

    `/stat` fired `/status` until `/standing` made it ambiguous.
    """
    from agent6.ui.cli import steer_menu

    d = _paused(tmp_path)

    assert steer_menu.pause_menu(d, input_fn=_feed(["/stat", "/continue"])) == ""

    out = capsys.readouterr().out
    assert "unknown command '/stat'" in out and "/status" in out


def test_agent6_steer_acts_on_the_directive_instead_of_sending_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`agent6 steer ID "/task ..."` queues the task instead of sending the text to the model."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    monkeypatch.chdir(tmp_path)
    d = paths.state_dir(tmp_path) / "sessions" / "runs" / "tiny-run-AAAA11"
    d.mkdir(parents=True)
    (d / "logs.jsonl").write_text("", encoding="utf-8")
    process.write_worker_pid(d, os.getpid())

    assert entry.main(["steer", "tiny-run", "/task add a --json flag"]) == 0

    assert "task queued" in capsys.readouterr().out
    assert [r.text for r in ipc_requests.drain_requests(d)] == ["add a --json flag"]
    assert not ipc_steer.steer_request_pending(d)


@pytest.mark.parametrize("prefix", ["", "/now "])
def test_agent6_steer_sends_the_typed_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    """An ordinary or urgent steer carries the filename without the file contents."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    monkeypatch.chdir(tmp_path)
    d = paths.state_dir(tmp_path) / "sessions" / "runs" / "tiny-run-BBBB22"
    d.mkdir(parents=True)
    (d / "logs.jsonl").write_text("", encoding="utf-8")
    process.write_worker_pid(d, os.getpid())

    (tmp_path / "notes.md").write_text("from disk", encoding="utf-8")
    assert entry.main(["steer", "tiny-run", prefix + "read @notes.md"]) == 0

    assert ipc_steer.steer_interrupt_pending(d) == bool(prefix)
    assert ipc_steer.take_steer_answer(d) == "read @notes.md"


def test_now_acts_the_same_wherever_it_is_typed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One submitter carries `/now`'s urgency on every surface, and `--now` says the same thing."""
    from agent6.ui import directive_actions

    monkeypatch.chdir(tmp_path)
    for text, flag in (("/now wrap up", False), ("wrap up", True)):
        d = _live_run(tmp_path / text.replace("/", "").replace(" ", "-"))

        did, said = directive_actions.submit_composer_line(d, text, now=flag)

        assert did and said == (
            "steering now, interrupting the model call or moving the running command to the"
            " background"
        )
        assert ipc_steer.steer_interrupt_pending(d)
        assert ipc_steer.take_steer_answer(d) == "wrap up"


def test_a_bare_now_refuses_everywhere(tmp_path: pathlib.Path) -> None:
    from agent6.ui import directive_actions

    did, said = directive_actions.submit_composer_line(tmp_path, "/now")

    assert not did and "/now needs the instruction" in said


def test_a_directive_typed_mid_line_is_named_in_the_reply(tmp_path: pathlib.Path) -> None:
    """A directive is only a leading token; a later one travels as text, and the hint says so."""
    from agent6.ui import directive_actions

    d = _live_run(tmp_path)

    did, said = directive_actions.submit_composer_line(d, "carry on, then /task add a --json flag")

    assert did and "`/task` mid-line is text" in said
    assert ipc_steer.take_steer_answer(d) == "carry on, then /task add a --json flag"


@pytest.mark.parametrize("word", ["/pin", "/PIN", "/Pin"])
def test_a_mid_line_directive_is_named_in_any_letter_case(
    tmp_path: pathlib.Path, word: str
) -> None:
    """`fix it /PIN` got no hint, though a leading `/PIN` acts as `/pin`."""
    from agent6.ui import directive_actions

    did, said = directive_actions.submit_composer_line(_live_run(tmp_path), f"fix it {word}")

    assert did and "`/pin` mid-line is text" in said
    assert directive.stray_directive("fix it /PARALLEL") is None


def test_a_directive_behind_leading_space_is_not_called_text(tmp_path: pathlib.Path) -> None:
    """Every directive acts through leading whitespace, and the hint reads the text sent."""
    from agent6.ui import directive_actions

    d = _live_run(tmp_path)

    did, said = directive_actions.submit_composer_line(d, "  /now hurry")

    assert did and "mid-line" not in said
    assert ipc_steer.steer_interrupt_pending(d)
    assert ipc_steer.take_steer_answer(d) == "hurry"


def test_an_ordinary_line_and_a_real_directive_say_nothing_extra(tmp_path: pathlib.Path) -> None:
    from agent6.ui import directive_actions

    d = _live_run(tmp_path / "plain")
    assert directive_actions.submit_composer_line(d, "focus on the parser") == (
        True,
        "steer queued, not yet delivered",
    )
    # `/parallel` separates tasks by design, so a later one is meant; it waits in the inbox.
    assert (
        directive_actions.submit_composer_line(d, "/parallel a /parallel b")[1]
        == "steer queued behind 1 other; not yet delivered"
    )


def test_a_composer_command_cannot_be_a_fresh_runs_task(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A run's first prompt refuses `/task`, for `agent6 run` and the ACP bridge alike.

    It is not a composer, so the text would have become the literal task.
    """
    import time
    from unittest import mock

    from agent6.app import run
    from agent6.config import layer

    rc = run.run_task(
        layer.load_effective(pathlib.Path.cwd(), ()).config,
        "/task fix the parser",
        started_at=time.time(),
        frontend=mock.MagicMock(),
        session_id="run-REFUSED-AAAAAA",
        mode="run",
    )

    assert rc == 2
    assert "composer command" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "surface"), [("run", "start"), ("plan", "plan/ask"), ("ask", "plan/ask")]
)
def test_help_as_a_first_task_lists_its_commands_and_starts_nothing(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    surface: directive.Surface,
) -> None:
    """`agent6 run /help` sent `/help` to the model as the task, though a first task runs it."""
    from tests.unit import test_run_from_session

    repo, provider = test_run_from_session._setup(tmp_path, monkeypatch)
    assert entry.cli_main([command, "/help"]) == 0
    shown = [line.split()[0] for line in capsys.readouterr().out.splitlines()]
    offered = [row.name for row in directive.commands_for(surface)]
    assert shown == [name for name in offered if directive.parse_pick(name) is None]
    assert provider.messages == []
    assert not list((paths.state_dir(repo) / "sessions").glob("*/*"))


@pytest.mark.parametrize("command", ["plan", "ask"])
def test_a_number_after_parallel_is_a_plans_and_an_asks_first_task(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """The refusal said that a form starts children, and `/parallel` is text in both."""
    from tests.unit import test_run_from_session

    _repo, provider = test_run_from_session._setup(tmp_path, monkeypatch)
    provider.answer_ask = True
    entry.cli_main([command, "/parallel 2 fix it"])
    assert "/parallel 2 fix it" in json.dumps(provider.messages[:1])


def test_a_number_after_parallel_is_a_childs_task(
    short_repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child never started, and its parent's model read that a form starts 2 children."""
    repo, clone = short_repo / "origin", short_repo / "clone"
    child_env.init_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "deny")
    with launch_env.scripted_provider() as (url, calls):
        path, launch = child_env.launch_worker(repo, clone, child_env.config(url), monkeypatch)
        child_launch.write(path.parent, launch.model_copy(update={"task": "/parallel 2 fix it"}))
        assert child_agent.main() == 0
    assert "/parallel 2 fix it" in json.dumps(calls[0]["messages"])


@pytest.mark.parametrize("command", ["run", "plan", "ask"])
@pytest.mark.parametrize("task", ["/undo", "/pin keep it short"])
def test_a_command_for_a_session_is_refused_as_a_first_task(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    task: str,
) -> None:
    """`agent6 run /undo` started a session whose task was `/undo`, and `/pin TEXT` one too."""
    from tests.unit import test_run_from_session

    repo, provider = test_run_from_session._setup(tmp_path, monkeypatch)
    assert entry.cli_main([command, task]) == 2
    refusal = f"ERROR: {task.split(maxsplit=1)[0]} is a composer command, not an instruction"
    assert refusal in capsys.readouterr().err
    assert provider.messages == []
    assert not list((paths.state_dir(repo) / "sessions").glob("*/*"))


@pytest.mark.parametrize("followup", [False, True])
def test_cli_composer_refusal_keeps_its_remedy(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], followup: bool
) -> None:
    """The CLI owns composer advice and the resume flag prefix, not the shared lifecycle."""
    from agent6.app.session import setup as session_setup
    from agent6.ui.cli import resume, run
    from tests.acp import test_runner

    monkeypatch.setattr(session_setup, "load_session_config", test_runner._loaded)
    if followup:
        rc = resume._cmd_resume((), "run-AAAAAA", force=False, steer="/compact")
    else:
        rc = run._cmd_run((), "/compact", mode="ask")
    assert rc == 2
    expected = "ERROR: " + ("--steer: " if followup else "")
    expected += "/compact is a composer command, not an instruction;"
    expected += " start this session, then type it in the composer"
    assert expected in capsys.readouterr().err


@pytest.mark.parametrize("followup", [False, True])
def test_cli_refuses_a_composer_command_in_any_letter_case(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], followup: bool
) -> None:
    """`/Clear` started or resumed an execution as an instruction; only `/clear` was refused."""
    from agent6.app.session import setup as session_setup
    from agent6.ui.cli import resume, run
    from tests.acp import test_runner

    monkeypatch.setattr(session_setup, "load_session_config", test_runner._loaded)
    if followup:
        rc = resume._cmd_resume((), "run-AAAAAA", force=False, steer="/Clear")
    else:
        rc = run._cmd_run((), "/Clear", mode="ask")
    assert rc == 2
    assert "/clear is a composer command, not an instruction;" in capsys.readouterr().err
