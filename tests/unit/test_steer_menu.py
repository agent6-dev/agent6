# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The mid-run Ctrl-C menu maps operator input to a canonical steer action."""

from __future__ import annotations

import json
import os
import pathlib
from collections.abc import Callable
from typing import Any

import pytest

from agent6.sessions import ipc, ipc_questions, ipc_steer, process
from agent6.ui import steer
from agent6.ui.cli import menu_input, steer_menu


@pytest.mark.parametrize(
    ("line", "steer"),
    [
        ("/pin\ttext", "/pin text"),
        ("/PIN\n\ttext", "/pin text"),
        ("/now\tgo", "go"),
    ],
    ids=["tab", "break-and-tab", "now"],
)
def test_a_tab_after_the_command_word_starts_its_text(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], line: str, steer: str
) -> None:
    """A pasted tab stays a tab, and `/pin<tab>text` was an unknown command without a space."""
    assert steer_menu.pause_line(line, tmp_path) == steer
    assert "unknown command" not in capsys.readouterr().out


def test_the_pause_menu_recalls_a_recorded_message_with_its_tabs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recall turned each tab of a recorded message into a space, so Up gave another text."""
    recipe = "all:\n\tgo build ./...\n\t\t@echo ok"
    start = {"type": "session.start", "user_task": "polish", "mode": "run"}
    steered = {"type": "steer.injected", "chars": len(recipe), "text": recipe}
    (tmp_path / "logs.jsonl").write_text(
        json.dumps(start) + "\n" + json.dumps(steered) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(steer_menu, "_RECALL", steer_menu._Recall())
    keys = iter(["up", "enter"])
    output: list[str] = []
    read = menu_input.read_line

    def scripted(*args: Any, **kwargs: Any) -> str:
        return read(*args, **kwargs, read_key=lambda: next(keys), write=output.append)

    monkeypatch.setattr(menu_input, "read_line", scripted)
    assert steer_menu.pause_menu(tmp_path) == recipe
    assert "↵⇥⇥@echo ok" in "".join(output)


@pytest.mark.parametrize("text", ["/review", "/review feature-x", "/REVIEW main...HEAD"])
def test_review_passes_through_the_pause_menu(tmp_path: pathlib.Path, text: str) -> None:
    """Bare review is a complete directive, not an unknown command or a help request."""
    assert steer_menu.pause_line(text, tmp_path) == text.replace("/REVIEW", "/review")


def test_both_prompts_answer_a_line_the_same_way(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One dispatcher answers a typed line at both prompts.

    The plain prompt took bare words the rich menu had dropped, then its own slash table that
    swallowed `/parallel` and sent `/shells` to the model; it continues where the menu asks again.
    """
    process.write_worker_pid(tmp_path, os.getpid(), "turn")
    assert steer_menu.pause_line("/stop", tmp_path) == ""
    assert ipc.worker_stop(tmp_path)() == ipc.StopRequest(execution="turn", now=True)
    assert not ipc_steer.steer_answer_written(tmp_path)
    assert steer_menu.pause_line(" /EXIT ", tmp_path) == "exit"
    assert steer_menu.pause_line("/detach", tmp_path) == "detach"
    assert steer_menu.pause_line("/continue", tmp_path) == ""
    assert steer_menu.pause_line("/undo", tmp_path) == "/undo"
    # The loop's directives travel verbatim, arguments and all, the word
    # lowercased for its case-sensitive parsers.
    assert (
        steer_menu.pause_line("/parallel 2 -- fix the tests", tmp_path)
        == "/parallel 2 -- fix the tests"
    )
    assert steer_menu.pause_line("/PIN always gate", tmp_path) == "/pin always gate"
    # Any other line with spaces travels verbatim, case and spacing included.
    assert (
        steer_menu.pause_line("/Users/eric/Notes.md   has it", tmp_path)
        == "/Users/eric/Notes.md   has it"
    )
    assert steer_menu.pause_line("/h check the logs", tmp_path) == "/h check the logs"
    # A command that prints continues the run; an unknown one says so.
    assert steer_menu.pause_line("/shells", tmp_path) == ""
    assert steer_menu.pause_line("/statsu", tmp_path) == ""
    out = capsys.readouterr().out
    assert "background commands" in out and "unknown command '/statsu'" in out
    for word in ("q", "Q", "quit", "stop", "d", "detach", "exit"):
        assert steer_menu.pause_line(word, tmp_path) == word


def test_blank_continues(tmp_path: pathlib.Path) -> None:
    assert steer_menu.pause_line("", tmp_path) == ""
    assert steer_menu.pause_line("   ", tmp_path) == ""


def test_none_stays_none(tmp_path: pathlib.Path) -> None:
    assert steer_menu.pause_line(None, tmp_path) is None


def test_instruction_passes_through(tmp_path: pathlib.Path) -> None:
    assert steer_menu.pause_line("focus on the parser", tmp_path) == "focus on the parser"
    # a sentence that merely starts with a keyword is an instruction, not a command
    assert steer_menu.pause_line("abort the current plan", tmp_path) == "abort the current plan"


def _feed(lines: list[str]) -> Callable[[str], str]:
    """An input_fn that replays *lines* then raises EOF (menu -> continue)."""
    it = iter(lines)

    def fn(_prompt: str) -> str:
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None

    return fn


def test_pause_menu_slash_commands(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Info commands re-prompt, action commands return canonical values, text passes through."""
    import json
    import os

    # The menu IS Ctrl-C on a live attach, so the worker is alive: without its
    # pid on disk the status line reads the run as one that exited.
    (tmp_path / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    (tmp_path / "logs.jsonl").write_text(
        "".join(
            json.dumps(e) + "\n"
            for e in (
                {"type": "session.start", "user_task": "polish the TUI", "mode": "run"},
                {
                    "type": "graph.update",
                    "cursor": "t1",
                    "nodes": {
                        "t1": {
                            "title": "fix the bars",
                            "parent_id": None,
                            "status": "in_progress",
                            "children": list[str](),
                        }
                    },
                },
                {"type": "tool.call", "name": "read_file", "args_preview": {"path": "a.py"}},
                {"type": "tool.result", "name": "read_file", "ok": True, "summary": "12 bytes"},
            )
        ),
        encoding="utf-8",
    )
    # /help + /status + /tasks print, then the free text is the steer.
    out = steer_menu.pause_menu(
        tmp_path, input_fn=_feed(["/help", "/status", "/tasks", "focus on tests"])
    )
    assert out == "focus on tests"
    printed = capsys.readouterr().out
    assert "/detach" in printed  # help listed the commands
    assert "running" in printed and "1 tool " in printed  # status line, singular at 1
    assert "t1  ▸ fix the bars" in printed

    process.write_worker_pid(tmp_path, os.getpid(), "turn")
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/stop"])) == ""
    assert ipc.worker_stop(tmp_path)() == ipc.StopRequest(execution="turn", now=True)
    assert not ipc_steer.steer_answer_written(tmp_path)
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/detach"])) == "detach"
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/continue"])) == ""
    # Bare keywords are gone: a plain word is a steering instruction now.
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["q"])) == "q"
    # Unknown slash command re-prompts (does not steer with a typo).
    out = steer_menu.pause_menu(tmp_path, input_fn=_feed(["/statsu", "real steer"]))
    assert out == "real steer"
    assert "unknown command" in capsys.readouterr().out
    # EOF (Ctrl-D) means continue.
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed([])) is None


def test_status_counts_a_retired_task_as_done(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """/status counts an obsolete task as done, like a skipped one."""
    import json

    (tmp_path / "logs.jsonl").write_text(
        "\n".join(
            json.dumps(e)
            for e in (
                {"type": "session.start", "user_task": "t", "mode": "run"},
                {
                    "type": "graph.update",
                    "cursor": "t3",
                    "nodes": {
                        "t1": {
                            "title": "first",
                            "parent_id": None,
                            "status": "obsolete",
                            "children": list[str](),
                        },
                        "t2": {
                            "title": "second",
                            "parent_id": None,
                            "status": "passed",
                            "children": list[str](),
                        },
                        "t3": {
                            "title": "third",
                            "parent_id": None,
                            "status": "pending",
                            "children": list[str](),
                        },
                    },
                },
            )
        )
        + "\n",
        encoding="utf-8",
    )

    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/status", "/continue"])) == ""

    assert "tasks 2/3" in capsys.readouterr().out


def test_pause_menu_status_clips_the_task_like_every_listing(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """/status ends a long task with an ellipsis and skips a seeded run's `<prior-run>` block.

    A bare 80-char slice cut mid-word and read as the whole task.
    """
    import json
    import os

    (tmp_path / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    task = "<prior-run>\nseeded context\n</prior-run>\n" + "add a function " * 12
    (tmp_path / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "user_task": task, "mode": "run"}) + "\n",
        encoding="utf-8",
    )
    steer_menu.pause_menu(tmp_path, input_fn=_feed(["/status"]))
    status = next(ln for ln in capsys.readouterr().out.splitlines() if "task:" in ln)
    shown = status.split("task: ", 1)[1]
    assert shown.endswith("…") and len(shown) == 80
    assert shown.startswith("add a function") and "<prior-run" not in shown


def test_pause_menu_help_names_parallel(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The mid-run steer help names `/parallel`, the directive the loop dispatches children for."""
    (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/help", "go"])) == "go"
    assert "/parallel" in capsys.readouterr().out


def test_pause_menu_bare_parallel_explains_and_reprompts(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`/parallel` is a menu command; bare, it names the missing task and re-prompts."""
    assert "/parallel" in steer_menu.MENU_COMMANDS
    (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/parallel", "go"])) == "go"
    assert "needs a task" in capsys.readouterr().out


def test_pause_menu_parallel_directive_passes_through_verbatim(tmp_path: pathlib.Path) -> None:
    """`/parallel <task>` has a space, so the pause menu sends it to the run verbatim.

    The loop parses it, which is why mid-run `/parallel` needs no composer change.
    """
    (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/parallel 2 -- add a greeting"])) == (
        "/parallel 2 -- add a greeting"
    )


def test_pause_menu_prefixes_and_word_rule(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A prefix never fires. Only a command that takes an argument owns the rest of the line."""
    import json

    # A run mid-pause has session.start AND a live worker.pid on disk (the menu
    # is Ctrl-C on a live attach), which is what reads "running".
    import os

    (tmp_path / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    (tmp_path / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "user_task": "t", "mode": "run"}) + "\n",
        encoding="utf-8",
    )
    # A command is typed in full; a prefix is for Tab, so it never fires and
    # says what it was near.
    process.write_worker_pid(tmp_path, os.getpid(), "turn")
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/status", "/stat", "/stop"])) == ""
    assert ipc.worker_stop(tmp_path)() == ipc.StopRequest(execution="turn", now=True)
    assert not ipc_steer.steer_answer_written(tmp_path)
    printed = capsys.readouterr().out
    assert "running" in printed  # /status printed the status line
    assert "unknown command '/stat'" in printed
    assert "/status" in printed  # the did-you-mean names what it was near
    from tests import stop_env

    lines = _feed(["/stop hammering the API", "/status hammering the API"])
    assert steer_menu.pause_menu(tmp_path, input_fn=lines) == "/status hammering the API"
    assert stop_env.refusal("hammering the API") in capsys.readouterr().out
    # /h is the /help alias.
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/h", "go"])) == "go"
    assert "/detach" in capsys.readouterr().out


def test_pause_menu_clear_prompts_again(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from agent6.sessions import ipc

    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "logs.jsonl").write_text("")
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/help", "/clear", "go"])) == "go"
    out = capsys.readouterr().out
    assert "/clear" in out and "clear requested" in out
    assert ipc.take_clear_request(tmp_path)


def test_pause_menu_compact_requests_compaction(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from agent6.sessions import ipc

    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/compact"])) is None  # EOF -> continue
    assert ipc.read_compact_request(tmp_path) == ""  # marker pending, no focus
    assert "compaction requested" in capsys.readouterr().out


def test_pause_menu_status_tells_the_truth_about_a_dead_worker(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """/status on an attached run whose worker died prints the hub's word, 'dead'.

    The fold-only label sent the operator back to waiting on a run nothing was executing.
    """
    import json

    (tmp_path / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "user_task": "t", "mode": "run"}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "worker.pid").write_text("999999999", encoding="utf-8")  # dead
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/status", "/continue"])) == ""
    printed = capsys.readouterr().out
    assert "dead" in printed
    assert "running" not in printed


def test_pause_menu_status_shows_ctx_and_profile(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """/status includes the context fill and the sandbox profile the run started with."""
    import json

    (tmp_path / "logs.jsonl").write_text(
        "".join(
            json.dumps(e) + "\n"
            for e in (
                {"type": "session.start", "user_task": "polish", "mode": "run"},
                {
                    "type": "model.call",
                    "actor": "worker",
                    "provider": "anthropic",
                    "model": "claude-sonnet-4-5",
                },
                {
                    "type": "model.result",
                    "actor": "worker",
                    "input_tokens": 90_000,
                    "output_tokens": 10,
                },
            )
        ),
        encoding="utf-8",
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps({"harness": {"preset": "deep_review"}}), encoding="utf-8"
    )
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/status"])) is None
    printed = capsys.readouterr().out
    assert "ctx 90,000 tok" in printed
    assert "(45%)" in printed  # 90k of the 200k sonnet window
    assert "preset deep_review" in printed
    assert "elided" not in printed  # no compaction yet: no elision suffix


def test_pause_menu_status_spells_a_plan_runs_points(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A plan run's /status read `cost $0`, against the `2pt` its listing row shows."""
    (tmp_path / "logs.jsonl").write_text(
        "".join(
            json.dumps(e) + "\n"
            for e in (
                {"type": "session.start", "user_task": "polish", "mode": "run"},
                {
                    "type": "budget.update",
                    "usd_total": 0.0,
                    "plan_consumed": 2.0,
                    "plan_used_percent": 57.0,
                },
            )
        ),
        encoding="utf-8",
    )
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/status"])) is None
    assert " · cost 2pt" in capsys.readouterr().out


def test_the_pause_banner_spells_a_plan_runs_points() -> None:
    """A plan run's pause banner and Ctrl-Z line led with `$0`, a spend of nothing."""
    from agent6 import budget, budget_usage, kinds
    from agent6.app.session import runtime
    from agent6.ui.cli import steer_tty

    tracker = budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)
    route = kinds.ModelRoute("chatgpt", "gpt-6-astra")
    for used in (55.0, 57.0):
        tracker.record(
            route=route,
            input_tokens=10,
            output_tokens=1,
            cache_read_tokens=0,
            cache_write_tokens=0,
            plan_usage=budget_usage.PlanUsage.single(used, 10080, 0.0),
        )
    facts = runtime.session_facts_provider(
        tracker, lambda: "gpt-6-astra", "ask", "full", "session"
    )()
    assert steer_tty.format_session_facts(facts).startswith("2pt · gpt-6-astra · ")


def test_pause_menu_status_shows_compaction_truth(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Once compaction has elided results, /status counts them and the surviving gists."""
    import json

    (tmp_path / "logs.jsonl").write_text(
        "".join(
            json.dumps(e) + "\n"
            for e in (
                {"type": "session.start", "user_task": "polish", "mode": "run"},
                {"type": "compact.dropped", "count": 9, "calls": ["read_file a.py"]},
                {
                    "type": "compact.gist.done",
                    "gisted": 3,
                    "demoted": 0,
                    "paths": ["a.py", "b.py", "c.py"],
                    "demoted_paths": list[str](),
                },
            )
        ),
        encoding="utf-8",
    )
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/status"])) is None
    printed = capsys.readouterr().out
    assert "elided 9 (3 gists)" in printed


# --- skill slash commands ----------------------------------------------------


def _skill_env(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    """Install fake skills into an isolated data dir and chdir to tmp."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)
    for name in names:
        d = tmp_path / "data" / "agent6" / "skills" / name
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Use when testing {name}.\n---\n\nGRUNT {name}\n",
            encoding="utf-8",
        )


def test_skill_command_whole_line(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _skill_env(tmp_path, monkeypatch, "caveman")
    # The menu passes a skill command through as typed; the loop expands it
    # (one owner for every composer).
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/caveman"])) == "/caveman"


def test_skill_command_with_args(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _skill_env(tmp_path, monkeypatch, "caveman")
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/caveman lite"])) == "/caveman lite"


def test_non_skill_line_with_spaces_stays_verbatim(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _skill_env(tmp_path, monkeypatch, "caveman")
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/focus on tests"])) == "/focus on tests"
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["fix the parser"])) == "fix the parser"


def test_builtin_wins_name_collision(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _skill_env(tmp_path, monkeypatch, "status")
    # /status must still be the built-in info command (prints, re-prompts, EOF)
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/status"])) is None


def test_disabled_skill_absent(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _skill_env(tmp_path, monkeypatch, "caveman")
    (tmp_path / "config" / "agent6").mkdir(parents=True, exist_ok=True)
    (tmp_path / "config" / "agent6" / "config.toml").write_text(
        '[skills.state]\ncaveman = "disabled"\n', encoding="utf-8"
    )
    out = steer_menu.pause_menu(tmp_path, input_fn=_feed(["/caveman", "steer text"]))
    # unknown command message printed, then the steer line is returned
    assert out == "steer text"


def test_menu_choices_list_enabled_skills(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _skill_env(tmp_path, monkeypatch, "caveman", "tidy")
    table, _ = steer_menu.menu_choices()
    assert set(table) == {"/caveman", "/tidy"}
    assert table["/caveman"][0] == "Use when testing caveman."


def test_pause_menu_status_and_bare_pin_list_pins(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """/status counts pins and a bare /pin lists them; `/pin <text>` stays a verbatim steer."""
    import json

    (tmp_path / "logs.jsonl").write_text(
        "".join(
            json.dumps(e) + "\n"
            for e in (
                {"type": "session.start", "user_task": "polish", "mode": "run"},
                {"type": "pin.added", "text": "never touch schema", "chars": 18, "count": 1},
                {"type": "pin.added", "text": "goal:\nship X", "chars": 12, "count": 2},
            )
        ),
        encoding="utf-8",
    )
    process.write_worker_pid(tmp_path, os.getpid(), "turn")
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/status", "/pin", "/stop"])) == ""
    assert ipc.worker_stop(tmp_path)() == ipc.StopRequest(execution="turn", now=True)
    assert not ipc_steer.steer_answer_written(tmp_path)
    printed = capsys.readouterr().out
    assert "pins 2" in printed  # /status
    assert "1. never touch schema" in printed  # bare /pin lists them
    assert "2. goal:" in printed
    assert "[agent6] 2 pinned:\n" in printed  # the count alone; `/help` says what a pin is
    # /pin with text stays a verbatim steer for the loop's parser
    assert (
        steer_menu.pause_menu(tmp_path, input_fn=_feed(["/pin keep the API stable"]))
        == "/pin keep the API stable"
    )


def test_pause_menu_compact_accepts_focus(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`/compact <focus>` routes to the compact request; an ambiguous prefix stays a steer."""
    from agent6.sessions import ipc

    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "logs.jsonl").write_text("", encoding="utf-8")
    assert (
        steer_menu.pause_menu(tmp_path, input_fn=_feed(["/compact keep the auth decisions"]))
        is None
    )
    assert ipc.read_compact_request(tmp_path) == "keep the auth decisions"
    assert "compaction requested" in capsys.readouterr().out
    # A prefix with args is not the command: it stays a steer, so adding a
    # command can never re-point a line the operator has typed for months.
    assert (
        steer_menu.pause_menu(tmp_path, input_fn=_feed(["/comp focus on the parser"]))
        == "/comp focus on the parser"
    )
    assert ipc.read_compact_request(tmp_path) == "keep the auth decisions"  # unchanged
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/c keep it"])) == "/c keep it"
    # /pin with args is the loop's directive, never a menu route
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/pin keep it"])) == "/pin keep it"


def test_pause_menu_seeds_recall_from_the_journal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Up/Ctrl-R history is seeded once per session from logs.jsonl.

    Recall spans process exits and other surfaces' steers; lines accepted in this process
    survive a later pause, and a different session reseeds.
    """
    import json

    from agent6.ui.cli import steer_menu

    (tmp_path / "logs.jsonl").write_text(
        "".join(
            json.dumps(e) + "\n"
            for e in (
                {"type": "session.start", "user_task": "polish the\nTUI", "mode": "run"},
                {"type": "steer.injected", "chars": 14, "text": "focus on tests"},
            )
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(steer_menu, "_RECALL", steer_menu._Recall())
    seen: list[list[str]] = []

    def fake_menu_input(
        prompt: str, commands: dict[str, str], history: list[str], **_kw: object
    ) -> str:
        seen.append(list(history))
        history.append("/status")  # what accepting a line does
        return "go"

    monkeypatch.setattr(menu_input, "read_line", fake_menu_input)
    assert steer_menu.pause_menu(tmp_path) == "go"
    assert seen[0] == ["polish the\nTUI", "focus on tests"]
    # A later pause of the same session must not reseed away in-process lines.
    assert steer_menu.pause_menu(tmp_path) == "go"
    assert seen[1][-1] == "/status"
    # A different session dir reseeds.
    other = tmp_path / "other"
    other.mkdir()
    (other / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "user_task": "other task", "mode": "run"}) + "\n",
        encoding="utf-8",
    )
    assert steer_menu.pause_menu(other) == "go"
    assert seen[2] == ["other task"]


def test_ctrl_z_shows_status_and_cancels_an_armed_pause(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C's first stage prints the run's facts; Ctrl-Z prints the same line and disarms.

    Checking on a run costs it nothing; Ctrl-Z also replaces SIGTSTP's default, since a
    suspended run would freeze holding its worker lock and its egress broker.
    """
    import signal

    from agent6.app import frontend
    from agent6.sessions import event_log
    from agent6.ui.cli import steer_tty

    printed: list[str] = []
    monkeypatch.setattr(steer_tty, "tty_message", printed.append)
    monkeypatch.setattr(process, "frontend_is_live", lambda _d: False)  # pyrefly: ignore[implicit-any-lambda]

    facts = frontend.SessionFacts(
        spend="$1.42",
        model="claude-sonnet-4-6",
        run_commands="ask",
        isolation="full",
        network="session",
    )
    state = steer_tty.install_steer_sigint(
        event_log.EventSink(tmp_path / "logs.jsonl"), tmp_path, None, lambda: facts
    )
    try:
        sigint = signal.getsignal(signal.SIGINT)
        sigtstp = signal.getsignal(signal.SIGTSTP)
        assert callable(sigint) and callable(sigtstp)

        sigint(signal.SIGINT, None)  # first Ctrl-C: arm + show the facts
        assert state.requested() is True
        assert (
            "$1.42 · claude-sonnet-4-6 · isolation full · network session · run_commands ask"
            in printed[0]
        )

        sigtstp(signal.SIGTSTP, None)  # Ctrl-Z: same facts, and stand down
        assert "$1.42" in printed[1] and "pause cancelled" in printed[1]

        # Disarmed: the next Ctrl-C arms again rather than escalating to an
        # interrupt the operator never asked for.
        printed.clear()
        sigint(signal.SIGINT, None)
        said = printed[0].splitlines()
        assert said[1] == "[agent6] pausing after this turn; Ctrl-C again interrupts now"
        assert "$1.42" in said[2]
    finally:
        state.restore()


def test_exit_maps_to_exit_and_stop_publishes_a_request(tmp_path: pathlib.Path) -> None:
    """`/exit` leaves the terminal and `/stop` stops the execution.

    The loop ends the run `steer_exit` and the CLI skips the follow-up prompt.
    """
    assert steer_menu.pause_line("/exit", tmp_path) == "exit"
    # a sentence starting with the word stays an instruction
    assert (
        steer_menu.pause_line("exit the retry loop early", tmp_path) == "exit the retry loop early"
    )
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/exit"])) == "exit"
    process.write_worker_pid(tmp_path, os.getpid(), "turn")
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/stop"])) == ""
    assert ipc.worker_stop(tmp_path)() == ipc.StopRequest(execution="turn", now=True)
    assert not ipc_steer.steer_answer_written(tmp_path)


def test_ctrl_z_does_not_stand_down_the_stage_an_open_pause_menu_needs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-Z stands an armed pause down, but not the stage an open pause menu stands on.

    The menu is open, so Ctrl-Z must not say that the pause is cancelled; the action is filed
    and `requested()` holds.
    """
    import signal

    from agent6.sessions import event_log
    from agent6.ui.cli import steer_tty

    monkeypatch.setattr(steer_tty, "tty_message", lambda _t: None)  # pyrefly: ignore[implicit-any-lambda]
    monkeypatch.setattr(process, "frontend_is_live", lambda _d: False)  # pyrefly: ignore[implicit-any-lambda]
    monkeypatch.setattr(menu_input, "menu_capable", lambda: False)

    def at_the_open_menu(_text: str, **_kw: object) -> str:
        handler = signal.getsignal(signal.SIGTSTP)
        assert callable(handler)
        handler(signal.SIGTSTP, None)  # Ctrl-Z, menu still open
        return "focus on the failing test"

    monkeypatch.setattr(steer_tty, "tty_prompt", at_the_open_menu)

    state = steer_tty.install_steer_sigint(event_log.EventSink(tmp_path / "logs.jsonl"), tmp_path)
    try:
        sigint = signal.getsignal(signal.SIGINT)
        assert callable(sigint)
        sigint(signal.SIGINT, None)  # one Ctrl-C arms the pause
        state.prompt_now()  # the menu an approval prompt opens after its answer
        assert (tmp_path / "steer.answer").read_text(encoding="utf-8") == (
            "focus on the failing test"
        )
        assert state.requested() is True
    finally:
        state.restore()


def test_ctrl_z_after_the_pause_menu_keeps_the_typed_steer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The action `prompt_now` files rides the steer request marker, not the in-memory stage.

    A Ctrl-Z between the menu closing and the next boundary stood the stage down, and the
    next Ctrl-C deleted the operator's typed steer as stale.
    """
    import signal

    from agent6.sessions import event_log
    from agent6.ui.cli import steer_tty

    def typed(_text: str, **_kw: object) -> str:
        return "focus on the failing test"

    monkeypatch.setattr(steer_tty, "tty_message", lambda _t: None)  # pyrefly: ignore[implicit-any-lambda]
    monkeypatch.setattr(process, "frontend_is_live", lambda _d: False)  # pyrefly: ignore[implicit-any-lambda]
    monkeypatch.setattr(menu_input, "menu_capable", lambda: False)
    monkeypatch.setattr(steer_tty, "tty_prompt", typed)

    state = steer_tty.install_steer_sigint(event_log.EventSink(tmp_path / "logs.jsonl"), tmp_path)
    try:
        sigint = signal.getsignal(signal.SIGINT)
        sigtstp = signal.getsignal(signal.SIGTSTP)
        assert callable(sigint) and callable(sigtstp)
        sigint(signal.SIGINT, None)  # one Ctrl-C arms the pause
        state.prompt_now()  # the menu after an approval's answer; the action is filed
        sigtstp(signal.SIGTSTP, None)  # Ctrl-Z with the menu closed, before the boundary
        assert state.requested() is True
        sigint(signal.SIGINT, None)  # a later Ctrl-C must not drop the filed steer
        assert (tmp_path / "steer.answer").read_text(encoding="utf-8") == (
            "focus on the failing test"
        )
    finally:
        state.restore()


def test_an_action_typed_in_the_menu_ends_the_pause(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The filed action waits for the boundary; the pause that asked for it is over."""
    import signal

    from agent6.sessions import event_log
    from agent6.ui.cli import steer_tty

    asked: list[str] = []

    def typed(text: str, **_kw: object) -> str:
        asked.append(text)
        return "/detach"

    monkeypatch.setattr(steer_tty, "tty_message", lambda _t: None)  # pyrefly: ignore[implicit-any-lambda]
    monkeypatch.setattr(process, "frontend_is_live", lambda _d: False)  # pyrefly: ignore[implicit-any-lambda]
    monkeypatch.setattr(menu_input, "menu_capable", lambda: False)
    monkeypatch.setattr(steer_tty, "tty_prompt", typed)

    state = steer_tty.install_steer_sigint(event_log.EventSink(tmp_path / "logs.jsonl"), tmp_path)
    try:
        sigint = signal.getsignal(signal.SIGINT)
        assert callable(sigint)
        sigint(signal.SIGINT, None)
        state.prompt_now()
        assert state.armed() is False
        assert state.requested() is True
        assert state.interrupt() is False
        assert state.prompt() == "detach"
        assert len(asked) == 1
    finally:
        state.restore()


def test_the_next_approval_of_the_turn_opens_no_second_menu(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second approval took the operator's own action for a steer from a front-end."""
    import signal

    from agent6 import portable
    from agent6.sessions import event_log
    from agent6.tools import operator_prompts
    from agent6.ui.cli import interact, steer_tty

    asked: list[str] = []
    said: list[str] = []

    def typed(text: str, **_kw: object) -> str | None:
        asked.append(text)
        # The real prompt ends without a line where an answer is already on disk.
        return None if ipc_steer.steer_answer_written(tmp_path) else "/detach"

    def approved(_prompt: str, _choices: object, **_kw: object) -> str:
        return "yes"

    monkeypatch.setattr(steer_tty, "tty_message", said.append)
    monkeypatch.setattr(process, "frontend_is_live", lambda _d: False)  # pyrefly: ignore[implicit-any-lambda]
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: True)
    monkeypatch.setattr(menu_input, "menu_capable", lambda: False)
    monkeypatch.setattr(steer_tty, "tty_prompt", typed)
    monkeypatch.setattr(interact, "default_stdin_approver", approved)

    events = event_log.EventSink(tmp_path / "logs.jsonl")
    state = steer_tty.install_steer_sigint(events, tmp_path)
    prompts = operator_prompts.OperatorPrompts(
        approver=interact.build_approver(tmp_path, None, [state]),
        journal=events.emit,
        session_dir=tmp_path,
    )
    try:
        sigint = signal.getsignal(signal.SIGINT)
        assert callable(sigint)
        sigint(signal.SIGINT, None)
        assert prompts.approve("Allow run_command: ls", scope="command").approved is True
        assert prompts.approve("Allow run_command: pwd", scope="command").approved is True
    finally:
        state.restore()
    assert sum("pause armed" in line for line in said) == 1
    assert len(asked) == 1
    assert not any("a steer arrived from a front-end" in line for line in said)


def _pause_at_an_approval(
    session_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch, typed: Callable[[], str | None]
) -> tuple[steer.SteerState, list[str]]:
    """One Ctrl-C and the menu after the approval's answer, its line read by the stand-in.

    The caller restores the state; the list holds one entry for each menu opened.
    """
    import signal

    from agent6.sessions import event_log
    from agent6.ui.cli import steer_tty

    opened: list[str] = []

    def prompt(text: str, **_kw: object) -> str | None:
        opened.append(text)
        return typed()

    def rich(_session_dir: pathlib.Path, **_kw: object) -> str | None:
        opened.append("rich")
        return typed()

    monkeypatch.setattr(steer_tty, "tty_message", lambda _t: None)  # pyrefly: ignore[implicit-any-lambda]
    monkeypatch.setattr(process, "frontend_is_live", lambda _d: False)  # pyrefly: ignore[implicit-any-lambda]
    monkeypatch.setattr(steer_tty, "tty_prompt", prompt)
    monkeypatch.setattr(steer_menu, "pause_menu", rich)
    state = steer_tty.install_steer_sigint(
        event_log.EventSink(session_dir / "logs.jsonl"), session_dir
    )
    sigint = signal.getsignal(signal.SIGINT)
    assert callable(sigint)
    sigint(signal.SIGINT, None)
    state.prompt_now()
    return state, opened


def _boundary(session_dir: pathlib.Path, state: steer.SteerState) -> str | None:
    """Take the steer as the loop does at a boundary."""
    ipc_steer.promote_queued_steer(session_dir)
    assert state.requested() is True
    said = state.prompt()
    state.clear()
    return said


@pytest.mark.parametrize("now", [False, True], ids=["plain", "now"])
@pytest.mark.parametrize("rich", [False, True], ids=["line", "menu"])
def test_a_front_ends_steer_in_the_menu_reaches_the_next_boundary(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, rich: bool, now: bool
) -> None:
    """The steer went behind its own marker, so the next boundary opened the menu again."""
    monkeypatch.setattr(menu_input, "menu_capable", lambda: rich)

    def steered() -> str | None:
        assert ipc_steer.submit_steer(tmp_path, "focus on the parser", now=now)
        return ipc_steer.take_steer_answer(tmp_path) if rich else None

    state, opened = _pause_at_an_approval(tmp_path, monkeypatch, steered)
    try:
        assert state.interrupt() is now
        assert _boundary(tmp_path, state) == "focus on the parser"
        assert len(opened) == 1
        assert ipc_steer.queued_steers(tmp_path) == ()
        assert state.requested() is False and state.interrupt() is False
    finally:
        state.restore()


def test_two_steers_sent_to_the_open_menu_reach_two_boundaries_in_order(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(menu_input, "menu_capable", lambda: False)

    def steered() -> None:
        assert ipc_steer.submit_steer(tmp_path, "focus on the parser")
        assert ipc_steer.submit_steer(tmp_path, "then the lexer")

    state, opened = _pause_at_an_approval(tmp_path, monkeypatch, steered)
    try:
        assert _boundary(tmp_path, state) == "focus on the parser"
        assert _boundary(tmp_path, state) == "then the lexer"
        assert len(opened) == 1
        assert ipc_steer.promote_queued_steer(tmp_path) is False and state.requested() is False
    finally:
        state.restore()


def test_a_front_ends_steer_goes_before_the_line_typed_in_the_same_menu(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(menu_input, "menu_capable", lambda: False)

    def typed() -> str:
        assert ipc_steer.submit_steer(tmp_path, "focus on the parser")
        return "my own words"

    state, opened = _pause_at_an_approval(tmp_path, monkeypatch, typed)
    try:
        assert _boundary(tmp_path, state) == "focus on the parser"
        assert _boundary(tmp_path, state) == "my own words"
        assert len(opened) == 1
        assert ipc_steer.promote_queued_steer(tmp_path) is False and state.requested() is False
    finally:
        state.restore()


def test_a_front_ends_steer_that_cannot_go_back_to_the_slot_says_so(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A full disk at the write back is told, as a typed action's is."""
    from agent6.ui.cli import steer_tty

    monkeypatch.setattr(menu_input, "menu_capable", lambda: False)
    said: list[str] = []

    def full(_target: pathlib.Path, _content: str) -> bool:
        raise OSError(28, "No space left on device")

    def steered() -> None:
        assert ipc_steer.submit_steer(tmp_path, "focus on the parser")
        monkeypatch.setattr(ipc, "publish_answer", full)
        monkeypatch.setattr(steer_tty, "tty_message", said.append)

    state, _opened = _pause_at_an_approval(tmp_path, monkeypatch, steered)
    state.restore()
    assert said[-1] == "[agent6] could not write the steer request\n"
    assert ipc_steer.queued_steers(tmp_path) == ()


def test_pause_help_lists_the_registered_commands(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from agent6 import directive

    (tmp_path / "manifest.json").write_text("{}")
    steer_menu.pause_menu(tmp_path, input_fn=_feed(["/help", ""]), btw_runner=lambda *_: (True, ""))
    offered = dict(
        line.strip().split(maxsplit=1)
        for line in capsys.readouterr().out.splitlines()
        if line.lstrip().startswith("/")
    )
    assert offered == {c.name: c.help for c in directive.commands_for("pause")}
    assert "/now" in offered


def test_now_needs_text_or_a_skill_of_that_name(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert steer_menu.pause_line("/now", tmp_path) == ""
    assert "unknown command '/now'" in capsys.readouterr().out
    assert steer_menu.pause_line("/now go", tmp_path) == "go"
    _skill_env(tmp_path, monkeypatch, "now")
    assert steer_menu.pause_line("/now", tmp_path) == "/now"
    assert steer_menu.pause_line("/now go", tmp_path) == "/now go"


def test_the_pause_of_a_command_files_now_with_its_urgency(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/now TEXT` typed while a command ran reached the steer slot without its urgency."""
    from agent6.ui.cli import steer_tty

    _skill_env(tmp_path, monkeypatch)
    tty = tmp_path / "tty"
    monkeypatch.setattr(steer_tty, "TTY_PATH", str(tty))
    moves = "[agent6] your steer moves the running command to the background\n"
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/now go"]), during_command=True) == ""
    assert capsys.readouterr().out == moves
    assert ipc_steer.slot_instruction(tmp_path) == "go"
    assert ipc_steer.steer_interrupt_pending(tmp_path)
    # A second one takes the slot, as an urgent steer from any surface does.
    assert steer_menu.pause_line("/now stop there", tmp_path, during_command=True) == ""
    assert capsys.readouterr().out == ""
    assert tty.read_text(encoding="utf-8") == moves
    assert ipc_steer.slot_instruction(tmp_path) == "stop there"
    assert [(steer.text, steer.now) for steer in ipc_steer.queued_steers(tmp_path)] == [
        ("go", True)
    ]

    def unwritable(*_args: object, **_kwargs: object) -> bool:
        return False

    # A steer that cannot be written is said to be lost.
    monkeypatch.setattr(ipc_steer, "submit_steer", unwritable)
    assert steer_menu.pause_line("/now go", tmp_path, during_command=True) == ""
    assert capsys.readouterr().out == ""
    assert tty.read_text(encoding="utf-8") == "[agent6] could not write the steer request\n"
    # A skill of that name keeps its word, as at the menu after a turn.
    _skill_env(tmp_path, monkeypatch, "now")
    assert steer_menu.pause_line("/now go", tmp_path, during_command=True) == "/now go"
    assert capsys.readouterr().out == ""


def test_pause_menu_continuation_aligns_with_task(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The continuation begins in the same column as the original task."""
    import json

    journal = [
        {"type": "session.start", "mode": "run", "user_task": "original task"},
        {"type": "session.stop", "verification": "passed"},
        {"type": "session.resume", "steer": "write docs"},
    ]
    (tmp_path / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in journal))
    steer_menu.pause_menu(tmp_path, input_fn=_feed(["/status"]))
    lines = capsys.readouterr().out.splitlines()
    original = next(line for line in lines if "task: original task" in line)
    continued = next(line for line in lines if "continued: write docs" in line)
    assert original.index("original task") == continued.index("continued:")


def test_pause_menu_of_a_parent_holds_no_question_its_model_answers(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The parent's journal names the child's question; `/answer` offers the run's own alone."""
    asked = {"type": "parallel.child_activity", "child": "c", "activity": "asked"}
    rows = [{"type": "session.start", "mode": "run"}, {**asked, "detail": "question-1"}]
    (tmp_path / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/answer", ""])) == ""
    assert capsys.readouterr().out == "[agent6] no pending question\n"


def test_pause_menu_answer_asks_a_pending_question_on_the_terminal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`/answer` lists the pending questions; `/answer ID` asks that set and writes the answer."""
    from agent6.ui.cli import interact

    (tmp_path / "logs.jsonl").write_text(
        "".join(
            json.dumps(e) + "\n"
            for e in (
                {"type": "session.start", "mode": "run", "user_task": "t"},
                {
                    "type": "question.prompt",
                    "id": "question-2",
                    "questions": [{"question": "Which DB?", "options": ["pg", "sqlite"]}],
                    "wait": False,
                },
            )
        ),
        encoding="utf-8",
    )
    asked: list[tuple[str, ...]] = []

    def _pick(questions: tuple[Any, ...], **_kw: Any) -> tuple[str, ...]:
        asked.append(tuple(q.question for q in questions))
        return ("pg",)

    monkeypatch.setattr(interact, "default_stdin_questioner", _pick)
    out = steer_menu.pause_menu(
        tmp_path, input_fn=_feed(["/answer", "/answer question-9", "/answer question-2", ""])
    )
    assert out == ""
    printed = capsys.readouterr().out
    assert "question-2" in printed and "Which DB?" in printed
    assert "no pending question 'question-9'" in printed
    assert asked == [("Which DB?",)]
    assert ipc_questions.read_question_answers(tmp_path, "question-2", timeout_s=1.0) == ("pg",)
    assert "answered question-2; the session reads it at its next turn\n  1. pg\n" in printed


def test_terminal_questions_in_the_pause_menu_keep_the_original_pick(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The menu listed the raw question and echoed the raw choice after sending it."""
    from agent6.ui.cli import steer_tty

    event = {
        "type": "question.prompt",
        "id": "question-1",
        "wait": False,
        "questions": [{"question": "A\u202eB?", "options": ["p\u200bg"]}],
    }
    start = {"type": "session.start", "mode": "run", "user_task": "t"}
    (tmp_path / "logs.jsonl").write_text(json.dumps(start) + "\n" + json.dumps(event) + "\n")
    ipc_questions.write_question_draft(tmp_path, "question-1", ["p\u200bg"])

    def pick(prompt: str, **_kwargs: object) -> str:
        print(prompt)
        return "1"

    monkeypatch.setattr(steer_tty, "tty_prompt", pick)
    steer_menu.pause_menu(tmp_path, input_fn=_feed(["/answer", "/answer question-1", ""]))
    shown = capsys.readouterr().out
    assert shown.count(r"A\u202eB?") == 2 and shown.count(r"p\u200bg") == 3
    assert "\u202e" not in shown and "\u200b" not in shown
    assert ipc_questions.peek_question_answers(tmp_path, "question-1") == ("p\u200bg",)


def test_pause_menu_answer_marks_a_draft_and_keeps_one_left_early(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`/answer` marks a set with a draft; a dialog left early keeps it and says so."""
    from agent6.ui.cli import interact

    (tmp_path / "logs.jsonl").write_text(
        "".join(
            json.dumps(e) + "\n"
            for e in (
                {"type": "session.start", "mode": "run", "user_task": "t"},
                {
                    "type": "question.prompt",
                    "id": "question-2",
                    "questions": [{"question": "Which DB?"}],
                    "wait": False,
                },
            )
        ),
        encoding="utf-8",
    )
    ipc_questions.write_question_draft(tmp_path, "question-2", ["pg"])
    given: list[dict[str, Any]] = []

    def _left(_questions: tuple[Any, ...], **kw: Any) -> None:
        given.append(kw)

    monkeypatch.setattr(interact, "default_stdin_questioner", _left)
    out = steer_menu.pause_menu(tmp_path, input_fn=_feed(["/answer", "/answer question-2", ""]))
    assert out == ""
    printed = capsys.readouterr().out
    assert "  question-2 (queued; draft saved): Which DB?" in printed
    assert "[agent6] question-2 left unanswered; draft saved" in printed
    assert given == [{"session_dir": tmp_path, "question_id": "question-2"}]
    assert not ipc_questions.question_answers_written(tmp_path, "question-2")


def test_child_pause_menu_hides_context_commands(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "manifest.json").write_text('{"parallel":{"parent":"source-AAAA11"}}')
    assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/help", "go"])) == "go"
    help_text = capsys.readouterr().out
    assert "/clear" not in help_text and "/compact" not in help_text


def _tab_in_menu(monkeypatch: pytest.MonkeyPatch, text: str, *extra: str) -> list[str]:
    """Drive the real menu with scripted keys."""
    keys = iter([*(f"char:{ch}" for ch in text), "tab", *extra, "enter"])
    output: list[str] = []
    read = menu_input.read_line

    def scripted(*args: Any, **kwargs: Any) -> str:
        return read(*args, **kwargs, read_key=lambda: next(keys), write=output.append)

    monkeypatch.setattr(menu_input, "read_line", scripted)
    return output


def test_pause_tab_completes_models(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The invocation's roles, then its routes, complete a comma item, not a count or task."""
    config = tmp_path / "config.toml"
    config.write_text(
        '[providers.o]\nbackend="openai"\nbase_url="http://localhost"\n'
        '[models.worker]\nmodel="o/alpha"\n[models.helper]\nmodel="o/beta"\n'
        '[models.small]\nmodel="o/smart"\n'
    )
    for text, result in (
        ("/parallel ", "/parallel default"),
        ("/parallel sm", "/parallel small"),
        ("/parallel o/alpha, low:sm", "/parallel o/alpha, low:small"),
        ("/parallel o/a", "/parallel o/alpha"),
        ("/parallel o/alpha, low:o/b", "/parallel o/alpha, low:o/beta"),
        ("/parallel 2", "/parallel 2"),
        ("/parallel -- o/b", "/parallel -- o/b"),
    ):
        with monkeypatch.context() as patch:
            out = _tab_in_menu(patch, text)
            assert steer_menu.pause_menu(tmp_path, config_paths=(config,)) == result
            if text == "/parallel ":
                assert "small" in "".join(out)


def test_pause_tab_offers_only_the_ids_stop_takes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests import stop_env

    run = stop_env.family(tmp_path)
    out = _tab_in_menu(monkeypatch, "/stop ", *["tab"] * stop_env.IDS.index("bg2"), "enter")
    assert steer_menu.pause_menu(run) == ""
    assert all(value in "".join(out) for value in stop_env.IDS)
    assert "bg1" not in "".join(out).replace("bg10", "")
    assert ipc.read_background_stops(run) == {"bg2"}


@pytest.mark.parametrize("menu", [True, False])
def test_background_leaves_the_pause_without_another_line(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], menu: bool
) -> None:
    process.write_worker_pid(tmp_path, os.getpid(), "here")
    command = ipc.ForegroundCommand(execution="here", call_id=1)
    command.publish(tmp_path)
    if menu:
        assert steer_menu.pause_menu(tmp_path, input_fn=_feed(["/background", "wrong"])) == ""
    else:
        assert steer_menu.pause_line("/background", tmp_path) == ""
    assert "Background requested for the running command." in capsys.readouterr().out
    assert command.pending(tmp_path) and not ipc_steer.steer_request_pending(tmp_path)
