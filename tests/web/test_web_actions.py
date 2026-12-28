# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Unit tests for the web write side's argv building and spawn wiring (no HTTP)."""

from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import os
import pathlib
import pty
import re
from collections.abc import Callable
from typing import Any

import pytest

import agent6
from agent6 import directive, paths
from agent6.app import merge, merge_plan
from agent6.machine import installed
from agent6.sessions import ipc, ipc_approvals, ipc_questions, ipc_steer, layout, process
from agent6.ui import spawn
from agent6.ui.cli import parser
from agent6.ui.web import actions
from agent6.vcs.git import policy as git_policy
from tests.unit import test_sessions_remove_confirm as pty_cli

TINY = """
machine = "tiny"
version = 1
initial = "route"

[budget]
max_transitions = 10

[vars.code]
n = { type = "int", default = 0 }

[states.route]
kind = "branch"
when = [
  { if = "n == 0", goto = "done" },
  { else = true, goto = "done" },
]

[states.done]
kind = "terminal"
status = "ok"
reason = "routed"
"""


# --- body-derived strings ride behind `--`, never parsed as flags -------------


def test_spawn_machine_create_argv_ends_options_before_task(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[list[str]] = []

    def _fake_locate(
        argv: list[str], cwd: pathlib.Path, **_k: object
    ) -> tuple[pathlib.Path | None, str]:
        captured.append(list(argv))
        return None, "not started"

    monkeypatch.setattr(spawn, "spawn_and_locate", _fake_locate)
    actions.spawn_machine_create(tmp_path, "-dashy task")
    assert captured[-1][1:] == ["machine", "create", "--", "-dashy task"]


@pytest.mark.parametrize("repo", [False, True])
def test_model_section_write_preserves_the_target_layers_siblings(
    tmp_path: pathlib.Path, repo: bool
) -> None:
    """The paired web save preserves effort and temperature from its own target layer."""
    from agent6.config import io

    global_path = paths.global_config_path()
    global_path.parent.mkdir(parents=True, exist_ok=True)
    global_path.write_text(
        '[providers.a]\nbackend = "openai"\nbase_url = "http://localhost:1"\n'
        '[providers.b]\nbackend = "openai"\nbase_url = "http://localhost:2"\n'
        '[models.worker]\nmodel = "a/old"\neffort = "high"\n'
        "temperature = 0.4\n"
    )
    repo_path = paths.repo_config_path(tmp_path)
    repo_path.parent.mkdir(parents=True, exist_ok=True)
    repo_path.write_text('[models.worker]\neffort = "low"\ntemperature = 0.8\n')
    target = repo_path if repo else global_path
    ok, message = actions.set_config(
        tmp_path, "models.worker", '{model = "b/not-in-catalog"}', repo=repo
    )
    assert ok, message
    assert io.read_toml_file(target)["models"]["worker"] == {
        "model": "b/not-in-catalog",
        "effort": "low" if repo else "high",
        "temperature": 0.8 if repo else 0.4,
    }
    before = target.read_text()
    ok, message = actions.set_config(
        tmp_path, "models.worker", '{model = "a/bad", effort = "invalid"}', repo=repo
    )
    assert not ok and "effort" in message
    assert target.read_text() == before


def test_config_argv_ends_options_before_values(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[list[str]] = []

    def _fake_capture(argv: list[str], cwd: pathlib.Path, **_k: object) -> tuple[bool, str]:
        captured.append(list(argv))
        return True, "ok"

    monkeypatch.setattr(spawn, "run_cli_capture", _fake_capture)
    actions.set_config(tmp_path, "sandbox.protect_git", "-1", repo=True)
    assert captured[-1][1:] == ["config", "set", "--repo", "--", "sandbox.protect_git", "-1"]


def test_the_web_merge_runs_in_this_process_under_the_requests_git_policy(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A merge that set the server's git policy would run every later request under it."""
    from tests.unit import test_cli_sessions_merge as merge_tests

    repo = tmp_path / "repo"
    repo.mkdir()
    merge_tests._setup_run(repo, "run-WEB111", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    overlay = tmp_path / "hooks.toml"
    overlay.write_text("[git]\nrun_repo_hooks = true\n", encoding="utf-8")

    def _no_child(*_a: object, **_k: object) -> tuple[bool, str]:
        raise AssertionError("the web merge spawned a child")

    monkeypatch.setattr(spawn, "run_cli_capture", _no_child)
    during: list[git_policy.GitPolicy] = []
    real_dispatch = merge.dispatch_merge

    def _dispatch(*args: Any, **kwargs: Any) -> Any:
        during.append(git_policy.current_policy())
        return real_dispatch(*args, **kwargs)

    monkeypatch.setattr(merge, "dispatch_merge", _dispatch)
    before = git_policy.current_policy()

    end, message = actions.merge_run(repo, "run-WEB111", "squash", config_paths=(overlay,))

    assert end == merge_plan.MergeEnd(0), message
    assert message.startswith("merged agent6/run-WEB111 into main (squash) -> ")
    assert merge_tests._git(repo, "show", "main:a.txt") == "a"
    # The policy also carries the config's git jails for a recorded checkout.
    assert [dataclasses.replace(policy, jail=None) for policy in during] == [
        git_policy.GitPolicy(honor_repo_hooks=True, honor_repo_drivers=False)
    ]
    assert all(policy.jail is not None for policy in during)
    assert git_policy.current_policy() == before == git_policy.GitPolicy()


def test_the_web_merge_reports_a_refusal_as_the_cli_words_it(tmp_path: pathlib.Path) -> None:
    """A refused merge reaches the page with its reason, not as a bare exit code."""
    from tests.unit import test_cli_sessions_merge as merge_tests

    merge_tests._setup_run(
        tmp_path, "run-WEB222", commits=[("a.txt", "a\n", "agent6 turn 1: add a")]
    )
    merge_tests._git(tmp_path, "checkout", "-q", "-b", "side")
    merge_tests._git(tmp_path, "branch", "-D", "main")

    end, message = actions.merge_run(tmp_path, "run-WEB222", "squash")

    assert end == merge_plan.MergeEnd(2)
    assert message == (
        "REFUSING: target branch 'main' does not exist; pass --into <existing-branch>."
    )
    assert actions.merge_run(tmp_path, "run-NOPE00", "") == (
        merge_plan.MergeEnd(2),
        "no session 'run-NOPE00'",
    )


@pytest.mark.parametrize("worktree", [True, False])
def test_a_web_merge_conflict_names_the_branch_a_resume_merges_in(
    tmp_path: pathlib.Path, worktree: bool
) -> None:
    """A conflict answered the page with a terminal command and nothing it could act on."""
    from tests.unit import test_cli_sessions_merge as merge_tests

    merge_tests._setup_run(
        tmp_path, "run-WEB333", commits=[("README.md", "theirs\n", "agent6 turn 1")]
    )
    run = layout.SessionLayout(state_dir=paths.state_dir(tmp_path), session_id="run-WEB333")
    if worktree:
        recorded = json.loads(run.manifest_path.read_text(encoding="utf-8"))
        recorded["worktree"] = str(tmp_path / "worktrees" / "run-WEB333")
        recorded["worktree_git_dir"] = str(tmp_path / ".git")
        run.manifest_path.write_text(json.dumps(recorded), encoding="utf-8")
    (tmp_path / "README.md").write_text("ours\n", encoding="utf-8")
    merge_tests._git(tmp_path, "commit", "-qam", "main moved")

    end, message = actions.merge_run(tmp_path, "run-WEB333", "")

    assert end == merge_plan.MergeEnd(1, resolve_with="main" if worktree else "")
    assert message.startswith("CONFLICT: merging agent6/run-WEB333 into main")


@pytest.mark.parametrize("asks", [False, True])
@pytest.mark.needs_dev_tty
@pytest.mark.filterwarnings("ignore:This process.*multi-threaded, use of fork:DeprecationWarning")
def test_removal_actions_delete_records_through_the_cli(tmp_path: pathlib.Path, asks: bool) -> None:
    """Web removal invokes the installed CLI without relying on an obsolete verb alias.

    On the terminal `agent6 web` ran in, `sessions remove` asked again after the page's confirm.
    """
    from tests.unit import test_git_history

    test_git_history._git(tmp_path, "init", "-q", "-b", "main")
    session_id = "remove-run-AAAAAA"
    mode = "ask" if asks else "run"
    bucket = paths.state_dir(tmp_path) / "sessions" / ("asks" if asks else "runs")
    session = bucket / session_id
    session.mkdir(parents=True)
    (session / "logs.jsonl").write_text(
        f'{{"type": "session.start", "mode": "{mode}"}}\n'
        '{"type": "session.stop", "reason": "finish_session", "verification": "passed"}\n'
    )
    said = tmp_path / "said"

    pid, master = pty.fork()  # the server, on its own terminal
    if pid == 0:  # pragma: no cover - child process
        code = 1
        try:
            ok, message = (
                actions.remove_asks(tmp_path)
                if asks
                else actions.remove_session(tmp_path, session_id)
            )
            said.write_text(json.dumps([ok, message]))
            code = 0
        finally:
            os._exit(code)
    try:
        shown = pty_cli.read_pty(master, b"[y/N]", seconds=60.0)
        if "[y/N]" in shown:
            os.write(master, b"n\n")  # unanswered, the question holds the page for 120 s
        assert pty_cli.reap(pid) == 0
    finally:
        os.close(master)

    assert shown == ""
    ok, message = json.loads(said.read_text())
    assert ok, message
    assert "removed" in message
    assert not session.exists()


def _imported_trees(*packages: pathlib.Path) -> list[ast.Module]:
    """Return the syntax trees of the packages' modules and every agent6 module they import."""
    src = pathlib.Path(agent6.__file__).resolve().parent.parent

    def file_of(name: str) -> pathlib.Path | None:
        base = src.joinpath(*name.split("."))
        files = [base.with_suffix(".py"), base / "__init__.py"]
        return next((path for path in files if path.is_file()), None)

    trees: dict[pathlib.Path, ast.Module] = {}
    todo = sorted(path.resolve() for package in packages for path in package.glob("*.py"))
    while todo:
        path = todo.pop()
        if path in trees:
            continue
        trees[path] = tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("agent6"):
                module = node.module or ""
                for alias in node.names:
                    found = file_of(f"{module}.{alias.name}") or file_of(module)
                    todo += [found] if found else []
    return list(trees.values())


def _agent6_commands(tree: ast.Module) -> list[list[str]]:
    """Return the literal words of every `agent6` argv a module builds."""
    commands: list[list[str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.List) or not node.elts:
            continue
        head = node.elts[0]
        if isinstance(head, ast.Starred) and "agent6_argv(" in ast.unparse(head.value):
            values = [element.value for element in node.elts if isinstance(element, ast.Constant)]
            commands.append([value for value in values if isinstance(value, str)])
    return commands


def _command_options(found: argparse.ArgumentParser, words: list[str]) -> set[str]:
    """Return the option strings of the subcommand the leading words name."""
    for word in words:
        subs = [a for a in found._actions if isinstance(a, argparse._SubParsersAction)]
        if not subs or word not in subs[0].choices:
            break
        found = subs[0].choices[word]
    return set(found._option_string_actions)


def test_no_front_end_action_starts_a_command_that_can_ask_on_the_terminal() -> None:
    """A web or TUI action's command could ask on the terminal the front-end ran in, and wait.

    Each module the web or TUI package imports, directly or through others, that starts the
    agent6 binary runs it in a new session, which has no controlling terminal, with stdin from
    /dev/null. Every `agent6` command those modules build passes `--yes` where it takes it.
    """
    web = pathlib.Path(actions.__file__).parent
    trees = _imported_trees(web, web.parent / "tui")
    starts = [
        node
        for tree in trees
        if re.search(r"agent6_(exe|argv)\(", ast.unparse(tree))
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) in {"subprocess.run", "subprocess.Popen"}
    ]
    assert starts  # the quick commands, the detached runs and `/btw`
    for call in starts:
        given = {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords}
        assert given.get("start_new_session") == "True", ast.unparse(call)
        assert given.get("stdin") == "subprocess.DEVNULL", ast.unparse(call)
    commands = [words for tree in trees for words in _agent6_commands(tree)]
    root = parser.build_parser()
    asking = [words for words in commands if "--yes" in _command_options(root, words)]
    assert asking, commands  # one takes --yes, so the check below bites
    for words in asking:
        assert "--yes" in words, words


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--preset", "no_review", "--", "-dashy task"],
        ["run", "--parallel", "2", "--", "-dashy task"],
        ["run", "--preset", "no_review", "--parallel", "gpt-5,opus", "--", "-dashy task"],
        ["plan", "--", "-dashy task"],
        ["ask", "--", "-dashy question"],
        ["machine", "create", "--", "-dashy task"],
        ["sessions", "merge", "--method", "squash", "--", "-rid"],
        ["config", "set", "--repo", "--", "sandbox.protect_git", "-1"],
    ],
)
def test_cli_parser_accepts_double_dash_before_positionals(argv: list[str]) -> None:
    # `--` ends options, so a dashy value lands in the positional.
    ns = parser.build_parser().parse_args(parser._inject_default_verb(argv))
    positional = ns.task if hasattr(ns, "task") else getattr(ns, "session_id", None) or ns.value
    assert str(positional).startswith("-")


# --- machine run: refusals surface instead of a false "started" ---------------


def test_spawn_machine_run_propagates_refusal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mf = tmp_path / "tiny.asm.toml"
    mf.write_text(TINY, encoding="utf-8")

    def _refuse(*_a: object, **_k: object) -> str:
        return "agent6 machine exited (1):\nlock held"

    monkeypatch.setattr(spawn, "spawn_and_confirm", _refuse)
    ok, msg = actions.spawn_machine_run(tmp_path, str(mf))
    assert ok is False
    assert "lock held" in msg


def test_spawn_machine_run_started_signal_is_child_worker_pid(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # started(pid) fires only when worker.pid holds the child's own pid, never a running machine's.
    mf = tmp_path / "tiny.asm.toml"
    mf.write_text(TINY, encoding="utf-8")
    captured_argv: list[list[str]] = []
    started_fns: list[Callable[[int], bool]] = []

    def _fake_confirm(
        argv: list[str],
        cwd: pathlib.Path,
        *,
        started: Callable[[int], bool],
        timeout_s: float = 25.0,
    ) -> str:
        captured_argv.append(list(argv))
        started_fns.append(started)
        return ""

    monkeypatch.setattr(spawn, "spawn_and_confirm", _fake_confirm)
    ok, msg = actions.spawn_machine_run(tmp_path, str(mf))
    assert ok is True and msg == "started"
    assert captured_argv[-1][1:] == ["machine", "run", str(mf)]
    started = started_fns[-1]
    instance = layout.machines_root(paths.state_dir(tmp_path)) / "tiny"
    instance.mkdir(parents=True)
    assert started(4242) is False  # no worker.pid yet
    process.write_worker_pid(instance, 4242)
    assert started(4242) is True  # the child owns the instance
    assert started(4243) is False  # someone else's pid (a prior runner)


# --- ended machines take no input ---------------------------------------------


def _ended_machine(cwd: pathlib.Path, name: str) -> pathlib.Path:
    """An instance whose journal records a MachineEnd, with one state-log dir."""
    inst = paths.state_dir(cwd) / "machines" / name
    (inst / "states" / "0000-route").mkdir(parents=True)
    (inst / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    (inst / "states" / "0000-route" / "logs.jsonl").write_text("", encoding="utf-8")
    (inst / "journal.jsonl").write_text(
        '{"type":"machine.begin","ts":"2026-07-12T00:00:00+00:00","machine":"tiny","version":1}\n'
        '{"type":"machine.end","ts":"2026-07-12T00:00:01+00:00","status":"ok",'
        '"reason":"routed","state":"done","transitions":1}\n',
        encoding="utf-8",
    )
    return inst


def test_machine_poke_refuses_ended_machine(tmp_path: pathlib.Path) -> None:
    inst = _ended_machine(tmp_path, "tiny")
    ok, msg = actions.machine_poke(tmp_path, "tiny", message="wake up")
    assert not ok
    assert "ended" in msg
    assert not (inst / "signal").exists()  # nothing pretends to be delivered


def test_machine_approve_refuses_ended_machine(tmp_path: pathlib.Path) -> None:
    inst = _ended_machine(tmp_path, "tiny")
    ok, msg = actions.machine_approve(tmp_path, "tiny", "approval-1", "yes")
    assert not ok
    assert "ended" in msg
    assert not list((inst / "states" / "0000-route").glob("**/*.answer"))


def test_machine_answer_refuses_ended_machine(tmp_path: pathlib.Path) -> None:
    inst = _ended_machine(tmp_path, "tiny")
    ok, msg = actions.machine_answer(tmp_path, "tiny", "question-1", ["yes"])
    assert not ok
    assert "ended" in msg
    assert not list((inst / "states" / "0000-route").glob("**/*.answer"))


def test_machine_steer_refuses_ended_machine(tmp_path: pathlib.Path) -> None:
    inst = _ended_machine(tmp_path, "tiny")
    ok, msg = actions.machine_steer(tmp_path, "tiny", "do more")
    assert not ok
    assert "ended" in msg
    assert not list((inst / "states" / "0000-route").glob("*.answer"))


def _parked_machine(cwd: pathlib.Path, name: str) -> pathlib.Path:
    """An instance parked on an armed wait whose newest state dir is a completed agent state."""
    inst = paths.state_dir(cwd) / "machines" / name
    (inst / "states" / "0001-work").mkdir(parents=True)
    (inst / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    (inst / "states" / "0001-work" / "logs.jsonl").write_text("", encoding="utf-8")
    (inst / "journal.jsonl").write_text(
        '{"type":"machine.begin","ts":"2026-07-12T00:00:00+00:00","machine":"tiny","version":1}\n',
        encoding="utf-8",
    )
    (inst / "wait.json").write_text(
        '{"state":"idle","wake_epoch":9999999999.0}\n', encoding="utf-8"
    )
    return inst


def test_machine_steer_refuses_when_no_state_is_executing(tmp_path: pathlib.Path) -> None:
    """Steering a parked or stopped machine is refused, as the run steer refuses a dead run.

    Its newest state dir is a finished agent state whose loop has exited, so nothing polls the
    steer marker; "steer requested" dropped the course-correction on the floor.
    """
    inst = _parked_machine(tmp_path, "tiny")
    ok, msg = actions.machine_steer(tmp_path, "tiny", "skip the deploy this cycle")
    assert not ok
    assert "not" in msg  # names the reason rather than claiming success
    assert not list((inst / "states" / "0001-work").glob("*.answer"))
    assert not (inst / "states" / "0001-work" / "steer.request").exists()


def test_approve_and_answer_refuse_a_dead_run(tmp_path: pathlib.Path) -> None:
    """Answering a run killed while blocked on a prompt is refused, like every sibling action.

    The client filters the prompt box on `answered`, not liveness, so the box still renders;
    writing the answer reported success with no worker left to consume it.
    """
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "dead-run-A1"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        '{"version":0,"session_id":"dead-run-A1","mode":"run","user_task":"t"}', encoding="utf-8"
    )
    (session_dir / "logs.jsonl").write_text(
        '{"type":"session.start","mode":"run","user_task":"t"}\n'
        '{"type":"approval.prompt","id":"approval-1","prompt":"ok?"}\n',
        encoding="utf-8",
    )
    (session_dir / "worker.pid").write_text("999999999", encoding="utf-8")  # never alive
    before = sorted(p.name for p in session_dir.iterdir())

    ok, msg = actions.approve(tmp_path, "dead-run-A1", "approval-1", "yes")
    assert ok is False and "not live" in msg
    ok2, msg2 = actions.answer_question(tmp_path, "dead-run-A1", "q-1", ["yes"])
    assert ok2 is False and "no longer open" in msg2
    assert sorted(p.name for p in session_dir.iterdir()) == before, "nothing may be written"


def test_a_pending_question_on_an_ended_run_takes_an_answer_for_the_resume(
    tmp_path: pathlib.Path,
) -> None:
    """An ended run's question stays answerable; the answer waits for the resume."""
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "ended-run-A1"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        '{"version":0,"session_id":"ended-run-A1","mode":"run","user_task":"t"}',
        encoding="utf-8",
    )
    (session_dir / "logs.jsonl").write_text(
        '{"type":"session.start","mode":"run","user_task":"t"}\n'
        '{"type":"question.prompt","id":"question-1","questions":[{"question":"port?"}],'
        '"wait":false}\n'
        '{"type":"question.prompt","id":"question-2","questions":[{"question":"db?"}],'
        '"wait":false}\n'
        '{"type":"session.stop","reason":"finish_session","verification":"passed"}\n',
        encoding="utf-8",
    )
    (session_dir / "worker.pid").write_text("999999999", encoding="utf-8")  # never alive

    ok, msg = actions.answer_question(tmp_path, "ended-run-A1", "question-2", ["pg"])
    assert (ok, msg) == (True, "saved; the resume delivers it")
    assert ipc_questions.read_question_answers(session_dir, "question-2", timeout_s=1.0) == ("pg",)
    assert not ipc_questions.question_answers_written(session_dir, "question-1")
    assert actions.answer_question(tmp_path, "ended-run-A1", "question-9", ["x"]) == (
        False,
        "that question is no longer open",
    )


def test_a_queued_question_on_a_live_run_names_the_next_turn(tmp_path: pathlib.Path) -> None:
    """A live run reads a queued question's answer at its next turn, and the note says so."""
    import os

    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "queued-run-A1"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        '{"version":0,"session_id":"queued-run-A1","mode":"run","user_task":"t"}',
        encoding="utf-8",
    )
    (session_dir / "logs.jsonl").write_text(
        '{"type":"session.start","mode":"run","user_task":"t"}\n'
        '{"type":"question.prompt","id":"question-1","questions":[{"question":"port?"}],'
        '"wait":false}\n',
        encoding="utf-8",
    )
    (session_dir / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")  # live

    assert actions.answer_question(tmp_path, "queued-run-A1", "question-1", ["9090"]) == (
        True,
        "answered; the session reads it at its next turn",
    )


def test_approve_and_answer_reach_a_run_waiting_at_its_own_terminal(tmp_path: pathlib.Path) -> None:
    """A live run with no away mode and no front-end claim takes the web's answer.

    Its terminal prompt reads the answer file while it waits; refusing it as "waiting at its own
    terminal" left the operator with no way to answer.
    """
    import os

    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "tty-run-A1"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        '{"version":0,"session_id":"tty-run-A1","mode":"run","user_task":"t"}', encoding="utf-8"
    )
    (session_dir / "logs.jsonl").write_text(
        '{"type":"session.start","mode":"run","user_task":"t"}\n'
        '{"type":"approval.prompt","id":"approval-1","prompt":"ok?"}\n'
        '{"type":"question.prompt","id":"question-1","questions":[{"question":"port?"}]}\n',
        encoding="utf-8",
    )
    (session_dir / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")  # live

    assert actions.approve(tmp_path, "tty-run-A1", "approval-1", "yes") == (True, "answered")
    assert actions.answer_question(tmp_path, "tty-run-A1", "question-1", ["9090"]) == (
        True,
        "answered",
    )

    assert ipc_approvals.read_answer(session_dir, "approval-1", timeout_s=1.0) == "yes"
    assert ipc_questions.read_question_answers(session_dir, "question-1", timeout_s=1.0) == (
        "9090",
    )


def test_an_approval_the_run_already_journaled_is_refused(tmp_path: pathlib.Path) -> None:
    """Once the worker journals an approval, a stale prompt box cannot recreate its answer file.

    Another prompt may be opening under the same path.
    """
    import os

    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "approved-A1"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        '{"version":0,"session_id":"approved-A1","mode":"run","user_task":"t"}',
        encoding="utf-8",
    )
    (session_dir / "logs.jsonl").write_text(
        '{"type":"session.start","mode":"run","user_task":"t"}\n'
        '{"type":"approval.prompt","id":"approval-1","prompt":"Allow it?"}\n'
        '{"type":"approval.answer","id":"approval-1","answer":"yes"}\n',
        encoding="utf-8",
    )
    (session_dir / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")

    ok, reason = actions.approve(tmp_path, "approved-A1", "approval-1", "no")

    assert not ok
    assert reason == "that approval is no longer open"
    assert not (session_dir / "approvals" / "approval-1.answer").exists()


def test_an_approval_answer_already_on_disk_is_refused(tmp_path: pathlib.Path) -> None:
    """A repeated approval POST before the worker consumes the first keeps the operator's choice."""
    import os

    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "approving-A1"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        '{"version":0,"session_id":"approving-A1","mode":"run","user_task":"t"}',
        encoding="utf-8",
    )
    (session_dir / "logs.jsonl").write_text(
        '{"type":"session.start","mode":"run","user_task":"t"}\n'
        '{"type":"approval.prompt","id":"approval-1","prompt":"Allow it?"}\n',
        encoding="utf-8",
    )
    (session_dir / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")

    assert actions.approve(tmp_path, "approving-A1", "approval-1", "yes") == (
        True,
        "answered",
    )
    ok, reason = actions.approve(tmp_path, "approving-A1", "approval-1", "no")

    assert not ok
    assert reason == ipc.ANSWERED_ELSEWHERE
    assert (session_dir / "approvals" / "approval-1.answer").read_text(encoding="utf-8") == "yes"


def test_a_question_answer_already_on_disk_is_refused(tmp_path: pathlib.Path) -> None:
    """A repeated answer POST before the worker consumes the first keeps the operator's answer."""
    import json
    import os

    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "asking-A1"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        '{"version":0,"session_id":"asking-A1","mode":"run","user_task":"t"}',
        encoding="utf-8",
    )
    (session_dir / "logs.jsonl").write_text(
        '{"type":"session.start","mode":"run","user_task":"t"}\n'
        '{"type":"question.prompt","id":"question-1",'
        '"questions":[{"question":"port?"}]}\n',
        encoding="utf-8",
    )
    (session_dir / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")

    assert actions.answer_question(tmp_path, "asking-A1", "question-1", ["8080"]) == (
        True,
        "answered",
    )
    ok, reason = actions.answer_question(tmp_path, "asking-A1", "question-1", ["9090"])

    assert not ok
    assert reason == ipc.ANSWERED_ELSEWHERE
    assert json.loads(
        (session_dir / "questions" / "question-1.answer").read_text(encoding="utf-8")
    ) == ["8080"]


def test_machine_prompt_answers_already_on_disk_are_refused(tmp_path: pathlib.Path) -> None:
    """Repeated machine prompt POSTs keep the first answers until the state worker journals them."""
    import json
    import os

    inst = paths.state_dir(tmp_path) / "machines" / "asking-machine"
    state = inst / "states" / "0001-work"
    state.mkdir(parents=True)
    (inst / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    (inst / "journal.jsonl").write_text("", encoding="utf-8")
    for owner in (inst, state):
        (owner / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    (state / "logs.jsonl").write_text(
        '{"type":"session.start","mode":"run","user_task":"t"}\n'
        '{"type":"approval.prompt","id":"approval-1","prompt":"Allow it?"}\n'
        '{"type":"question.prompt","id":"question-1",'
        '"questions":[{"question":"port?"}]}\n',
        encoding="utf-8",
    )

    assert actions.machine_approve(tmp_path, "asking-machine", "approval-1", "yes") == (
        True,
        "answered",
    )
    assert actions.machine_approve(tmp_path, "asking-machine", "approval-1", "no") == (
        False,
        ipc.ANSWERED_ELSEWHERE,
    )
    assert (state / "approvals" / "approval-1.answer").read_text(encoding="utf-8") == "yes"

    assert actions.machine_answer(tmp_path, "asking-machine", "question-1", ["8080"]) == (
        True,
        "answered",
    )
    assert actions.machine_answer(tmp_path, "asking-machine", "question-1", ["9090"]) == (
        False,
        ipc.ANSWERED_ELSEWHERE,
    )
    assert json.loads((state / "questions" / "question-1.answer").read_text(encoding="utf-8")) == [
        "8080"
    ]


def test_machine_prompt_answers_must_match_the_open_prompt(tmp_path: pathlib.Path) -> None:
    """A stale prompt id or a mis-sized answer list is refused before it creates files.

    Machine question ids reset in each state.
    """
    import os

    inst = paths.state_dir(tmp_path) / "machines" / "open-prompts"
    state = inst / "states" / "0001-work"
    state.mkdir(parents=True)
    (inst / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    (inst / "journal.jsonl").write_text("", encoding="utf-8")
    for owner in (inst, state):
        (owner / "worker.pid").write_text(f"{os.getpid()}\nturn", encoding="utf-8")
    (state / "logs.jsonl").write_text(
        '{"type":"session.start","mode":"run","user_task":"t"}\n'
        '{"type":"approval.prompt","id":"approval-2","prompt":"Allow it?"}\n'
        '{"type":"question.prompt","id":"question-2",'
        '"questions":[{"question":"host?"},{"question":"port?"}]}\n',
        encoding="utf-8",
    )

    assert actions.machine_approve(tmp_path, "open-prompts", "approval-1", "yes") == (
        False,
        "that approval is no longer open",
    )
    assert actions.machine_answer(tmp_path, "open-prompts", "question-1", ["localhost"]) == (
        False,
        "that question is no longer open",
    )
    assert actions.machine_answer(tmp_path, "open-prompts", "question-2", ["localhost"]) == (
        False,
        "that prompt has 2 questions",
    )
    assert not list(state.glob("**/*.answer"))


def test_machine_prompt_answers_refuse_a_machine_that_is_not_running(
    tmp_path: pathlib.Path,
) -> None:
    """Approving or answering a parked or dead machine is refused, as steer is.

    The newest state dir is a finished agent state whose loop has exited, so a marker written
    there is polled by nobody; reporting "answered" left the prompt box open and the operator
    sure it landed.
    """
    from agent6.ui.web import actions

    inst = paths.state_dir(tmp_path) / "machines" / "dead"
    (inst / "states" / "0001-work").mkdir(parents=True)
    (inst / "machine.asm.toml").write_text(TINY, encoding="utf-8")
    (inst / "journal.jsonl").write_text("", encoding="utf-8")
    (inst / "states" / "0001-work" / "logs.jsonl").write_text("", encoding="utf-8")
    (inst / "worker.pid").write_text("999999999", encoding="utf-8")  # dead

    ok, msg = actions.machine_approve(tmp_path, "dead", "approval-1", "yes")
    assert ok is False and "not running" in msg
    ok, msg = actions.machine_answer(tmp_path, "dead", "q-1", ["yes"])
    assert ok is False and "not running" in msg


_UNKNOWN_MACHINE_CALLS: list[tuple[Callable[[pathlib.Path], tuple[bool, str]], str]] = [
    (lambda cwd: actions.machine_approve(cwd, "ghost", "approval-1", "yes"), "approve"),
    (lambda cwd: actions.machine_answer(cwd, "ghost", "question-1", ["yes"]), "answer"),
    (lambda cwd: actions.machine_steer(cwd, "ghost", "do more"), "steer"),
]


@pytest.mark.parametrize(("call", "label"), _UNKNOWN_MACHINE_CALLS)
def test_an_unknown_machine_is_named_as_unknown_not_as_stopped(
    tmp_path: pathlib.Path, call: Callable[[pathlib.Path], tuple[bool, str]], label: str
) -> None:
    """A machine that does not exist must not be described as one that stopped.

    The liveness gate read a missing instance dir as LIVE, so the action sailed
    past it and failed one step later with "no active agent state", telling
    the operator to go looking for a state belonging to a machine that was
    never there.
    """
    ok, msg = call(tmp_path)
    assert not ok
    assert "no machine 'ghost'" in msg, f"{label} misdescribed an unknown machine: {msg!r}"
    assert "not running" not in msg, f"{label} implied the machine exists: {msg!r}"
    assert "agent state" not in msg, f"{label} pointed at a state that never existed: {msg!r}"


def test_the_composer_refuses_an_empty_resume_of_a_finished_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Continuing a run the agent ended is refused here, naming the composer.

    The web spawn is detached, so the same refusal from `agent6 resume` would land on a process
    nobody reads and the composer would report "resuming". An instruction still goes straight
    through, and so does a branch to merge in, which is new work with no words.
    """
    import json

    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "done-WEB111"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        json.dumps({"version": 0, "session_id": "done-WEB111", "mode": "run", "user_task": "t"}),
        encoding="utf-8",
    )
    (session_dir / "logs.jsonl").write_text(
        json.dumps({"type": "session.stop", "reason": "finish_session", "verification": "passed"})
        + "\n",
        encoding="utf-8",
    )
    spawned: list[tuple[str, tuple[str, ...]]] = []

    def _spawn(
        _cwd: pathlib.Path,
        _session_id: str,
        *,
        steer: str = "",
        preset: str = "",
        model: str = "",
        effort: str = "",
        config_paths: object = (),
        flags: tuple[str, ...] = (),
        images: object = (),
    ) -> str:
        spawned.append((steer, flags))
        return ""

    monkeypatch.setattr(spawn, "spawn_detached_resume", _spawn)

    ok, msg = actions.resume_run(tmp_path, "done-WEB111")
    assert ok is False
    assert "already finished" in msg
    assert msg.endswith("; type what to do next")  # on a touch screen, Enter types a new line
    assert spawned == []

    ok, _ = actions.resume_run(tmp_path, "done-WEB111", "do more")
    assert ok is True
    assert spawned == [("do more", ())]

    assert actions.resume_run(tmp_path, "done-WEB111", merge="main") == (True, "resuming")
    assert spawned[-1] == ("", ("--merge=main",))


def test_resume_refuses_an_ended_child_without_spawning(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The action spawned a resume that `agent6 resume` refuses for a child's record."""
    from agent6.viewmodel import listing
    from tests.unit import test_viewmodel_listing

    session = paths.state_dir(tmp_path) / "sessions" / "runs" / "child-AAA111"
    test_viewmodel_listing.ended_record(session, child_of="parent-BBB222")
    spawned: list[str] = []

    def _spawn(_cwd: pathlib.Path, session_id: str, **_kw: object) -> str:
        spawned.append(session_id)
        return ""

    monkeypatch.setattr(spawn, "spawn_detached_resume", _spawn)

    ok, msg = actions.resume_run(tmp_path, "child-AAA111", "carry on")

    assert (ok, spawned) == (False, [])
    assert msg == f"cannot resume child-AAA111: {listing.resume_blocker(session)}"
    assert "agent6 fork child-AAA111" in msg


def test_machine_stop_notes_ended_and_marks_a_live_one(tmp_path: pathlib.Path) -> None:
    """The stop verb plants a marker only for a live worker.

    An ended or dead instance would trip over a marker planted for it later.
    """
    from unittest import mock

    inst = _ended_machine(tmp_path, "tiny")
    ok, msg = actions.machine_stop(tmp_path, "tiny")
    assert ok and "ended" in msg and "nothing to stop" in msg  # done, as the CLI answers
    assert not (inst / "stop").exists()

    begin = (
        '{"type":"machine.begin","ts":"2026-07-12T00:00:00+00:00","machine":"tiny","version":1}\n'
    )
    (inst / "journal.jsonl").write_text("{not json\n" + begin, encoding="utf-8")
    ok, msg = actions.machine_stop(tmp_path, "tiny")
    assert not ok and "journal" in msg  # unreadable: the refusal, not the note
    assert not (inst / "stop").exists()
    ok, msg = actions.machine_poke(tmp_path, "tiny")
    assert not ok and "journal" in msg  # every verb reads the whole journal first

    (inst / "journal.jsonl").write_text(begin, encoding="utf-8")
    ok, msg = actions.machine_stop(tmp_path, "tiny")
    assert ok and "not running" in msg
    with mock.patch.object(process, "worker_is_alive", return_value=True):  # the gate's owner
        ok, msg = actions.machine_stop(tmp_path, "tiny")
    assert ok and "stop requested" in msg
    assert (inst / "stop").is_file()


def test_spawn_machine_run_takes_the_listed_name_or_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hub lists a file by path and by the machine's name; both name it.

    An installed machine starts by its name too, and an unknown value is refused.
    """
    mf = tmp_path / "tiny.asm.toml"
    mf.write_text(TINY, encoding="utf-8")
    home = installed.root() / "other"
    home.mkdir(parents=True)
    (home / installed.FILE).write_text(TINY.replace('"tiny"', '"other"'), encoding="utf-8")
    spawned: list[list[str]] = []

    def _record(argv: list[str], *_a: object, **_k: object) -> str:
        spawned.append(argv)
        return ""

    monkeypatch.setattr(spawn, "spawn_and_confirm", _record)
    assert actions.spawn_machine_run(tmp_path, "tiny") == (True, "started")
    assert spawned[-1][-1] == str(mf)
    assert actions.spawn_machine_run(tmp_path, str(mf), restart=True) == (True, "started")
    assert spawned[-1][-4:] == ["machine", "run", str(mf), "--restart"]
    assert actions.spawn_machine_run(tmp_path, "other") == (True, "started")
    assert spawned[-1][-1] == str(home / installed.FILE)
    ok, msg = actions.spawn_machine_run(tmp_path, "/elsewhere/tiny.asm.toml")
    assert ok is False and "listed path or name" in msg
    ok, msg = actions.spawn_machine_run(tmp_path, "nope")
    assert ok is False and "machines: other, tiny" in msg


def test_prune_carries_the_squash_opt_in_only_when_asked(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hub's prune passes the squash flag, or under the default method it deletes nothing.

    Every merged run's branch is unreachable from the bare verb and kept.
    """
    captured: list[list[str]] = []

    def _fake_capture(argv: list[str], cwd: pathlib.Path, **_k: object) -> tuple[bool, str]:
        captured.append(list(argv))
        return True, "ok"

    monkeypatch.setattr(spawn, "run_cli_capture", _fake_capture)

    actions.prune_sessions(tmp_path)
    assert captured[-1][1:] == ["sessions", "prune"]
    actions.prune_sessions(tmp_path, delete_squashed=True)
    assert captured[-1][1:] == ["sessions", "prune", "--delete-squashed"]


def test_abort_bypasses_the_web_steer_slot(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An urgent web steer could displace an abort into the next execution's inbox."""
    import os

    from agent6.ui.web import actions

    monkeypatch.chdir(tmp_path)
    d = paths.state_dir(tmp_path) / "sessions" / "runs" / "live-one-AAAAAA"
    d.mkdir(parents=True)
    (d / "logs.jsonl").write_text('{"type": "session.start", "mode": "run"}\n')
    process.write_worker_pid(d, os.getpid(), "turn")
    ok, _ = actions.steer(tmp_path, d.name, "abort")
    assert ok and ipc.worker_stop(d)() == ipc.StopRequest(execution="turn", now=True)
    assert not ipc_steer.steer_request_pending(d) and not ipc_steer.steer_answer_written(d)


def test_a_now_steer_writes_the_urgent_marker(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/now <text>` on the web composer is the CLI's `steer --now`.

    The answer is the text alone and the request marker carries the urgency.
    """
    import os

    from agent6.ui.web import actions

    monkeypatch.chdir(tmp_path)
    d = paths.state_dir(tmp_path) / "sessions" / "runs" / "live-one-AAAAAA"
    d.mkdir(parents=True)
    (d / "logs.jsonl").write_text('{"type": "session.start", "mode": "run"}\n', encoding="utf-8")
    process.write_worker_pid(d, os.getpid())
    ok, msg = actions.steer(tmp_path, "live-one-AAAAAA", "/now stop and report")
    assert ok and msg.startswith("urgent steer queued:")
    assert next(c.help for c in directive.COMMANDS if c.name == "/now") in msg
    assert (d / ipc_steer.STEER_REQUEST_FILE).read_text(encoding="utf-8") == "now"
    assert (d / ipc_steer.STEER_ANSWER_FILE).read_text(encoding="utf-8") == "stop and report"
    ok, msg = actions.steer(tmp_path, "live-one-AAAAAA", "/now")
    assert not ok and "needs the instruction" in msg


def test_undo_hands_the_page_the_rewind_notice(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The paths put back and the commit that keeps the earlier tree reach the page's toast."""
    from agent6.app import reporter, undo

    run = layout.SessionLayout(state_dir=paths.state_dir(tmp_path), session_id="done-AAAA11")
    run.ensure()
    run.logs_path.write_text(
        '{"type": "session.start", "session_id": "done-AAAA11", "mode": "run", "user_task": "t"}\n'
        '{"type": "session.stop", "reason": "finish_session", "verification": "passed"}\n',
        encoding="utf-8",
    )

    def _fake_undo_fork(
        _config: object, _sid: str, *, cwd: pathlib.Path, reporter: reporter.Reporter
    ) -> tuple[str, str]:
        reporter.note(
            "put 1 path back to turn 1 (abc123): a.txt (HEAD and the index are untouched)"
        )
        return "fork-BBBB22", "again"

    monkeypatch.setattr(undo, "undo_fork", _fake_undo_fork)
    payload, err = actions.undo_session(tmp_path, "done-AAAA11", (tmp_path / "custom.toml",))
    assert err == "" and payload is not None
    assert payload["new_session_id"] == "fork-BBBB22" and payload["undone_text"] == "again"
    assert payload["notice"].startswith("put 1 path back to turn 1")
