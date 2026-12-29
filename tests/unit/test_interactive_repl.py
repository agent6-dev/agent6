# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The interactive REPL's hook and the harness's answers to it.

Empty input and `/continue` continue, `/quit` and EOF stop, `/cost` prints the budget summary,
`/undo` takes the fork-back undo, an unknown command re-prompts; the harness exits
`interactive_stop` when the hook stops after an auto-commit.
"""

from __future__ import annotations

import functools
import pathlib
import subprocess
from typing import Any
from unittest import mock

import pytest

from agent6 import budget, directive, paths
from agent6.harness import driver_parts, operator_bridge, run_chain
from agent6.sessions import ipc, ipc_steer, process
from agent6.ui import steer
from agent6.ui.cli import entry, repl
from tests.unit import turn_context


def _init_repo(path: pathlib.Path) -> None:
    subprocess.run(["git", "init", "-q", "-b", "main", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "t"], check=True)
    (path / "a.txt").write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-q", "-m", "init"], check=True)


def _commit(path: pathlib.Path, name: str, body: str, msg: str) -> str:
    (path / name).write_text(body, encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-q", "-m", msg], check=True)
    out = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()


# --- _build_repl_hook dispatch -------------------------------------------


def _budget() -> budget.BudgetTracker:
    return budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)


def test_hook_pauses_the_console_heartbeat_while_prompting(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The REPL prompt sits inside the console view's pause(), or the heartbeat erases it."""
    states: list[str] = []

    class _FakePause:
        def __enter__(self) -> None:
            states.append("paused")

        def __exit__(self, *exc: object) -> None:
            states.append("resumed")

    class _FakeConsole:
        def pause(self) -> _FakePause:
            return _FakePause()

    def _input(_p: str = "") -> str:
        assert states == ["paused"], "input() ran outside the console pause"
        return ""

    monkeypatch.setattr("builtins.input", _input)
    hook = repl.build_repl_hook(tmp_path, _budget(), console_view=_FakeConsole())  # pyrefly: ignore[bad-argument-type]
    assert hook(1, "a" * 40) == "continue"
    assert states == ["paused", "resumed"]


def test_hook_empty_input_continues(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("builtins.input", lambda _p="": "")
    hook = repl.build_repl_hook(tmp_path, _budget())
    assert hook(1, "deadbeefcafe1234") == "continue"


def _steer(*, armed: bool) -> steer.SteerState:
    return steer.SteerState(
        requested=lambda: False,
        clear=lambda: None,
        prompt=lambda: None,
        restore=lambda: None,
        interrupt=lambda: False,
        reset_stage=lambda: None,
        armed=lambda: armed,
    )


def test_the_banner_names_a_ctrl_c_pause_armed_during_the_commit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A Ctrl-C during the committing step arms a pause whose menu opens after this prompt.

    The banner says so, and says nothing when no pause is armed.
    """
    monkeypatch.setattr("builtins.input", lambda _p="": "/continue")
    assert (
        repl.build_repl_hook(tmp_path, _budget(), steer_cell=[_steer(armed=True)])(2, "abc")
        == "continue"
    )
    assert "Ctrl-C pause armed: the steer menu opens after /continue" in capsys.readouterr().err
    assert (
        repl.build_repl_hook(tmp_path, _budget(), steer_cell=[_steer(armed=False)])(3, "abc")
        == "continue"
    )
    assert "pause armed" not in capsys.readouterr().err


def test_commit_prompt_advertises_its_registered_commands(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    commands = iter(["/help", "/continue"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(commands))
    repl.build_repl_hook(tmp_path, _budget())(1, "abc")
    output = capsys.readouterr().err
    rows = directive.commands_for("run -i")
    assert output.split("Commands: ")[1].splitlines()[0].split() == [c.name for c in rows]
    assert [line.split()[0] for line in output.splitlines() if line.lstrip().startswith("/")] == [
        c.name for c in rows
    ]


def test_hook_slash_continue(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("builtins.input", lambda _p="": "/continue")
    hook = repl.build_repl_hook(tmp_path, _budget())
    assert hook(2, "abc") == "continue"


def test_hook_quit_stops(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("builtins.input", lambda _p="": "/quit")
    hook = repl.build_repl_hook(tmp_path, _budget())
    assert hook(3, "abc") == "stop"


def test_hook_exit_is_the_loops_exit_directive(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/exit` stops and leaves: the run ends `steer_exit`, which the follow-up prompt skips."""
    monkeypatch.setattr("builtins.input", lambda _p="": "/exit")
    hook = repl.build_repl_hook(tmp_path, _budget())
    assert hook(3, "abc") == "exit"
    assert "/exit" in repl.REPL_HELP


def test_hook_eof_stops(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise(_p: str = "") -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", _raise)
    hook = repl.build_repl_hook(tmp_path, _budget())
    assert hook(1, "abc") == "stop"


def test_hook_ctrl_c_stops_without_calling_it_eof(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def _raise(_p: str = "") -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", _raise)
    hook = repl.build_repl_hook(tmp_path, _budget())
    assert hook(1, "abc") == "stop"
    err = capsys.readouterr().err
    assert "Ctrl-C - stopping interactively" in err
    assert "EOF" not in err


def test_hook_cost_reprompts_then_continues(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers = iter(["/cost", ""])
    monkeypatch.setattr("builtins.input", lambda _p="": next(answers))
    hook = repl.build_repl_hook(tmp_path, _budget())
    assert hook(1, "abc") == "continue"


def test_hook_unknown_reprompts(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    answers = iter(["/wat", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(answers))
    hook = repl.build_repl_hook(tmp_path, _budget())
    assert hook(1, "abc") == "stop"


def test_hook_undo_is_the_loops_undo_directive(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/undo` hands the loop its own undo (fork back before the last message), touching no git.

    The chain never moves HEAD, so reverting HEAD would revert the checkout's own commit.
    """
    _init_repo(tmp_path)
    head = _commit(tmp_path, "b.txt", "theirs\n", "the operator's commit")
    answers = iter(["/undo"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(answers))
    hook = repl.build_repl_hook(tmp_path, _budget())
    assert hook(1, "abc") == "undo"
    assert (tmp_path / "b.txt").exists()
    argv = ["git", "-C", str(tmp_path), "rev-parse", "HEAD"]
    assert subprocess.run(argv, check=True, capture_output=True, text=True).stdout.strip() == head


# --- Harness integration ----------------------------------------------


def test_after_auto_commit_default_continues() -> None:
    """Default hook is a no-op lambda returning "continue"."""
    from agent6.harness import loop

    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(pathlib.Path("/tmp")),
            config=mock.MagicMock(
                models=turn_context.role_models(),
                harness=mock.MagicMock(
                    standing_patience=-1,
                    **turn_context.GUARD_DEFAULTS,
                    verify=mock.MagicMock(command=(), at_start=True, retries=2),
                    prompt=mock.MagicMock(system_prompt_file=""),
                ),
            ),
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=lambda _m: None,
    )
    # Field exists and defaults to the no-op shape.
    assert wf.bridge.after_auto_commit(1, "abc") == "continue"


def test_after_auto_commit_field_is_overridable() -> None:
    """Custom hook is honoured (called with turn + sha)."""
    from agent6.harness import loop

    calls: list[tuple[int, str]] = []

    def hook(it: int, sha: str) -> Any:
        calls.append((it, sha))
        return "stop"

    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(pathlib.Path("/tmp")),
            config=mock.MagicMock(
                models=turn_context.role_models(),
                harness=mock.MagicMock(
                    standing_patience=-1,
                    **turn_context.GUARD_DEFAULTS,
                    verify=mock.MagicMock(command=(), at_start=True, retries=2),
                    prompt=mock.MagicMock(system_prompt_file=""),
                ),
            ),
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=lambda _m: None,
        bridge=operator_bridge.OperatorBridge(after_auto_commit=hook),
    )
    assert wf.bridge.after_auto_commit(7, "deadbeef") == "stop"
    assert calls == [(7, "deadbeef")]


# --- steer marker self-heals on a dismissed/timed-out TUI modal ------------


def _tui_live(_session_dir: pathlib.Path) -> bool:
    return True


def _answer_none(_session_dir: pathlib.Path) -> str | None:
    return None  # modal dismissed / read_steer_answer timed out


def _answer_text(_session_dir: pathlib.Path) -> str | None:
    return "do the thing"


def test_steer_prompt_clears_request_marker_on_no_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dismissed steer modal clears the `steer.request` marker; no later boundary re-blocks."""
    from agent6.ui.cli import steer_tty

    session_dir = tmp_path
    ipc_steer.request_steer(session_dir)  # TUI `s`-key dropped the marker
    assert ipc_steer.steer_request_pending(session_dir)

    # TUI is live but the modal yields no answer (dismissed / 600s timeout).
    monkeypatch.setattr(process, "frontend_is_live", _tui_live)
    monkeypatch.setattr(ipc_steer, "read_steer_answer", _answer_none)

    state = steer_tty.install_steer_sigint(mock.MagicMock(), session_dir)
    try:
        assert state.requested() is True  # marker seen -> would prompt
        assert state.prompt() is None  # dismissed modal
        # The marker is gone, so the next boundary does NOT re-trigger a steer.
        assert not ipc_steer.steer_request_pending(session_dir)
        assert state.requested() is False
    finally:
        state.restore()


def test_steer_prompt_keeps_marker_on_real_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An answered steer returns the answer and leaves clearing to the caller's clear()."""
    from agent6.ui.cli import steer_tty

    session_dir = tmp_path
    ipc_steer.request_steer(session_dir)
    monkeypatch.setattr(process, "frontend_is_live", _tui_live)
    monkeypatch.setattr(ipc_steer, "read_steer_answer", _answer_text)

    state = steer_tty.install_steer_sigint(mock.MagicMock(), session_dir)
    try:
        assert state.prompt() == "do the thing"
        # prompt() must NOT clear on the answered path (caller's clear() owns it).
        assert ipc_steer.steer_request_pending(session_dir)
        state.clear()  # caller clears after consuming the answer
        assert not ipc_steer.steer_request_pending(session_dir)
    finally:
        state.restore()


def test_mcp_lists_a_running_server_that_exposes_no_tools(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from agent6.tools import mcp_client

    repl.repl_list_mcp(mcp_client.MCPManager(networks={"empty-server": "full"}))

    out = capsys.readouterr()
    assert out.out.splitlines() == [
        "[agent6] /mcp: 0 tools across 1 server",
        "  empty-server: 0 tools",
    ]
    assert not out.err


def test_mcp_counts_one_tool_as_one_tool(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The `/mcp` heading read `1 tools`."""
    from agent6.tools import mcp_catalog, mcp_client

    manager = mcp_client.MCPManager(networks={"files": "full"})
    one = (mcp_catalog.MCPToolDescriptor("files", "read", "", {}),)
    monkeypatch.setattr(manager, "descriptors", lambda: one)
    repl.repl_list_mcp(manager)

    assert capsys.readouterr().out.splitlines() == [
        "[agent6] /mcp: 1 tool across 1 server",
        "  files: 1 tool",
        "    - read",
    ]


def test_mcp_lists_a_server_that_failed_to_start(capsys: pytest.CaptureFixture[str]) -> None:
    """The MCP listing names every configured server, a failed start included."""
    from agent6.tools import mcp_client

    repl.repl_list_mcp(
        mcp_client.MCPManager(
            failures=(mcp_client.MCPStartFailure(name="browser", error="no such binary"),)
        )
    )

    assert "browser: failed to start (no such binary)" in capsys.readouterr().out


def test_watch_shows_audit_events_not_streaming_fragments(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`/watch` shows the audit lines every other log view shows, not raw delta fragments."""
    import json

    from agent6.sessions import layout as sessions_layout

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="watchy-run-AAAAAA", subdir="runs"
    )
    layout.session_dir.mkdir(parents=True)
    events: list[dict[str, object]] = [
        {"type": "session.start", "ts": "2026-01-01T00:00:00Z", "user_task": "t"},
        {
            "type": "tool.call",
            "ts": "2026-01-01T00:00:01Z",
            "name": "read_file",
            "args_preview": {},
        },
        {"type": "budget.turn", "ts": "2026-01-01T00:00:01Z", "turn": 1},
        *(
            {"type": "model.thinking_delta", "ts": "2026-01-01T00:00:02Z", "text": f"w{i}"}
            for i in range(30)
        ),
        {"type": "tool.result", "ts": "2026-01-01T00:00:03Z", "name": "read_file", "ok": True},
    ]
    layout.logs_path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    repl.repl_show_recent_events(tmp_path, "watchy-run-AAAAAA", n=20)
    out = capsys.readouterr()
    assert "thinking_delta" not in out.out and "budget.turn" not in out.out
    assert "tool.call" in out.out and "tool.result" in out.out and "session.start" in out.out
    assert "last 3 events" in out.err


def test_i_on_a_pipe_refuses_up_front(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """-i on a pipe refuses before anything runs, for run, resume and ask alike: it needs a TTY."""
    monkeypatch.setattr(entry.sys.stdin, "isatty", lambda: False)

    def _must_not_run(*_a: object, **_k: object) -> int:
        pytest.fail("the run must not start")

    monkeypatch.setattr("agent6.ui.cli.run._cmd_run", _must_not_run)
    monkeypatch.setattr("agent6.ui.cli.resume._cmd_resume", _must_not_run)
    assert entry.main(["run", "-i", "do the thing"]) == 2
    assert "-i needs a TTY" in capsys.readouterr().err
    assert entry.main(["resume", "some-run-AAAAAA", "-i"]) == 2
    assert "-i needs a TTY" in capsys.readouterr().err
    assert entry.main(["ask", "-i", "why?"]) == 2
    assert "-i needs a TTY" in capsys.readouterr().err


def _other_group(_fd: int) -> int:
    return 1717


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "-i", "do the thing"],
        ["resume", "some-run-AAAAAA", "-i"],
        ["ask", "-i", "why?"],
    ],
)
def test_i_from_a_background_process_group_refuses_before_start(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> None:
    """A background job with a TTY on stdin cannot read it, so no interactive execution starts."""
    from agent6.ui.cli import session_prompt

    monkeypatch.setattr(session_prompt.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(session_prompt.sys.stdin, "fileno", lambda: 0)
    monkeypatch.setattr(session_prompt.os, "getpgrp", lambda: 4242)
    monkeypatch.setattr(session_prompt.os, "tcgetpgrp", _other_group)

    def _must_not_run(*_args: object, **_kwargs: object) -> int:
        pytest.fail("the interactive execution must not start")

    monkeypatch.setattr("agent6.ui.cli.run._cmd_run", _must_not_run)
    monkeypatch.setattr("agent6.ui.cli.resume._cmd_resume", _must_not_run)
    assert entry.main(argv) == 2
    assert "-i needs a TTY" in capsys.readouterr().err


def test_bare_ask_from_a_background_process_group_refuses(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bare ask defaults to its REPL only when the TTY belongs to this job."""
    from agent6.ui.cli import session_prompt

    monkeypatch.setattr(session_prompt.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(session_prompt.sys.stdin, "fileno", lambda: 0)
    monkeypatch.setattr(session_prompt.os, "getpgrp", lambda: 4242)
    monkeypatch.setattr(session_prompt.os, "tcgetpgrp", _other_group)

    def _must_not_run(*_args: object, **_kwargs: object) -> int:
        pytest.fail("the ask REPL must not start")

    monkeypatch.setattr("agent6.ui.cli.run._cmd_run", _must_not_run)
    assert entry.main(["ask"]) == 2
    assert ("or -i for a conversation on a foreground terminal.\n") in capsys.readouterr().err


def test_init_wizard_ctrl_c_aborts_init_not_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ctrl-C at an /init wizard question aborts /init and returns to the REPL.

    The steer handler must not own SIGINT inside the wizard's nested input().
    """
    import os
    import signal

    seen: dict[str, Any] = {}

    def _execution_handler(_signum: int, _frame: Any) -> None:
        seen["execution_handler_ran"] = True

    def _wizard(*_a: Any, **_kw: Any) -> int:
        os.kill(os.getpid(), signal.SIGINT)  # the operator's Ctrl-C at the y/n question
        return 0

    monkeypatch.setattr("agent6.ui.cli.init_wizard.init_workspace", _wizard)
    answers = iter(["/init", "/continue"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(answers))

    previous = signal.signal(signal.SIGINT, _execution_handler)
    try:
        directive = repl.build_repl_hook(tmp_path, _budget())(1, "a" * 40)
    except KeyboardInterrupt:
        pytest.fail("Ctrl-C in the /init wizard escaped the REPL hook: the run ends")
    finally:
        signal.signal(signal.SIGINT, previous)
    assert directive == "continue"
    assert "execution_handler_ran" not in seen
    assert "/init cancelled." in capsys.readouterr().err


def test_diff_ctrl_c_aborts_diff_not_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ctrl-C while /diff prints aborts /diff and returns to the REPL, never past the hook."""
    import signal

    def _diff(**_kw: Any) -> int:
        raise KeyboardInterrupt  # the operator's Ctrl-C while the patch prints

    monkeypatch.setattr("agent6.ui.cli.sessions_cmds._cmd_diff", _diff)
    answers = iter(["/diff", "/continue"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(answers))

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        directive = repl.build_repl_hook(tmp_path, _budget(), session_id="run-AAAAAA")(1, "a" * 40)
    except KeyboardInterrupt:
        pytest.fail("Ctrl-C during /diff escaped the REPL hook: the run ends interrupted")
    finally:
        signal.signal(signal.SIGINT, previous)
    assert directive == "continue"
    assert "/diff cancelled." in capsys.readouterr().err


def test_parallel_previews_before_the_repeated_line_sends(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A changed draft replaces the preview without sending the old line."""
    config = paths.global_config_dir() / "config.toml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text('[providers.p]\nbackend = "openai"\nbase_url = "http://127.0.0.1:1/v1"\n')
    run = paths.state_dir(tmp_path) / "sessions" / "runs" / "r"
    run.mkdir(parents=True)
    line = "/parallel 2 -- fix parser /parallel p/m -- test CLI"
    answers = iter(["/parallel old task", line, line, "/quit"])

    def answer(_prompt: str) -> str:
        value = next(answers)
        assert not ipc_steer.steer_request_pending(run)
        if value == line:
            output = capsys.readouterr().err
            assert "1 child for 1 task" in output or "3 children for 2 tasks" in output, output
            if "3 children" in output:
                assert "2 attempts (2): fix parser" in output
                assert "1 attempt (p/m): test CLI" in output
        return value

    monkeypatch.setattr("builtins.input", answer)
    hook = repl.build_repl_hook(tmp_path, _budget(), session_id="r")
    assert hook(2, "abc") == "continue"
    assert ipc_steer.take_steer_answer(run) == line


def test_stop_with_an_id_stops_that_target_and_reprompts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The commit prompt refused every id, a running one too, while its help offered /stop [ID]."""
    from tests import stop_env

    run = stop_env.family(tmp_path)
    child = run.parent / stop_env.IDS[0]
    lines = iter(["/stop nonsense", "/stop bg1", "/stop bg2", f"/stop {child.name}", "/stop"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(lines))
    assert repl.build_repl_hook(tmp_path, _budget(), session_id=run.name)(3, "abc") == "stop"
    errors = capsys.readouterr().err
    assert all(stop_env.refusal(typed) in errors for typed in ("nonsense", "bg1"))
    assert "[agent6] stop requested for background command bg2" in errors
    assert ipc.read_background_stops(run) == {"bg2"}
    assert f"[agent6] {child.name} stop requested" in errors
    assert (request := ipc.read_stop_request(child)) and request.now
    assert ipc.read_stop_request(run) is None
