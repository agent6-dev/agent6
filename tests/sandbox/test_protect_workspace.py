# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""An `ask` and a `plan` under `sandbox.protect_workspace`, end to end.

Every command here writes a file of its own name: the tests assert that a write the jail allows
lands, and that one it does not allow is refused in the kernel's words.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable

import pytest

from agent6 import kinds
from agent6.app import preflight
from agent6.app.session import runtime as session_runtime
from agent6.config import model as config_model
from agent6.sessions import manifest
from agent6.tools import policy as tools_policy
from tests import child_env
from tests.sandbox.test_run_commands_auto import (
    _REMEDIES,
    _WAITS,
    _rows,
    _session,
    start,  # noqa: F401  # fixture
)

_FULL = pytest.mark.needs_namespaces
_READ_ONLY = "Read-only file system"
# A write into the workspace, one into its `.git`, one into the jail's own /tmp.
_PROBES = (
    ["sh", "-c", "echo probe > probe.txt"],
    ["sh", "-c", "echo probe > .git/probe"],
    ["sh", "-c", "echo probe > /tmp/probe && cat /tmp/probe"],
)
_CLAMPED = (
    "REFUSING: sandbox.run_commands = 'auto' asks in ask and plan modes where commands can write"
    " the workspace. That needs someone to answer, and this run has no TUI and no away-mode."
    " Every command would wait forever.\n"
    "  - unattended: --auto-approve (plan and ask treat sandbox.run_commands = 'allow' as 'ask'"
    f" where commands can write the workspace)\n{_REMEDIES}\n"
)


# A worktree's setup command, in the config and as AGENTS.md states it.
_SETUP = '[git.worktree]\nsetup_command = ["sh", "-c", "echo built > built.txt"]\n'
_NO_SETUP = "[git.worktree]\nsetup_command = []\n"
_SETUP_BLOCK = "## Setup command\n\n```sh\necho built > built.txt\n```\n"
# The one start that gives an `ask` or a `plan` a worktree: a head that is not checked out.
_REVIEW = "/review feature"


def _approvals(mode: str) -> list[str]:
    return [row["type"] for row in _rows(mode) if row["type"].startswith("approval.")]


def _commit_feature(agents_md: str = "") -> None:
    """Put one commit on a branch `feature`, with an AGENTS.md when given, and return to main."""
    repo = pathlib.Path.cwd()
    child_env.git(repo, "switch", "-qc", "feature")
    (repo / "change.txt").write_text("change\n")
    if agents_md:
        (repo / "AGENTS.md").write_text(agents_md)
    child_env.git(repo, "add", ".")
    child_env.git(repo, "commit", "-qm", "change")
    child_env.git(repo, "switch", "-q", "main")


def _worktree(mode: str) -> pathlib.Path:
    """Return the session's own worktree."""
    worktree = manifest.read_manifest(_session(mode)).worktree
    assert worktree is not None
    return worktree


@_FULL
@pytest.mark.parametrize("verb", ["ask", "plan"])
@pytest.mark.parametrize("word", ["auto", "on"])
def test_a_headless_ask_or_plan_at_full_runs_commands_unasked_in_a_read_only_workspace(
    start: Callable[..., int],  # noqa: F811
    verb: str,
    word: str,
) -> None:
    """With the defaults the session starts, asks for no command, and cannot write the workspace."""
    assert start(f'isolation = "full"\nprotect_workspace = "{word}"\n', verb, commands=_PROBES) == 0
    assert _approvals(verb) == []
    workspace, git, tmp = start.results  # type: ignore[attr-defined]
    assert _READ_ONLY in workspace and _READ_ONLY in git
    assert _READ_ONLY not in tmp and "probe" in tmp
    assert not pathlib.Path("probe.txt").exists()
    assert not pathlib.Path(".git", "probe").exists()
    assert manifest.read_manifest(_session(verb)).policy.run_commands == "allow"


@pytest.mark.parametrize("verb", ["ask", "plan"])
@pytest.mark.parametrize(
    "sandbox",
    [
        pytest.param('isolation = "partial"\n', id="partial"),
        pytest.param('isolation = "full"\nprotect_workspace = "off"\n', marks=_FULL, id="off"),
    ],
)
def test_an_ask_or_a_plan_asks_where_commands_can_write_the_workspace(
    start: Callable[..., int],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sandbox: str,
    verb: str,
) -> None:
    """Below `full`, and under `off`, the clamp stays: headless it refuses, approved it writes."""
    assert start(sandbox, verb) == 2
    assert _CLAMPED in capsys.readouterr().err
    assert not _session(verb).exists()
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "approve")
    assert start(sandbox, verb, commands=_PROBES[:1]) == 0
    assert "approval.answer" in _approvals(verb)
    assert pathlib.Path("probe.txt").read_text() == "probe\n"
    assert manifest.read_manifest(_session(verb)).policy.run_commands == "ask"


def test_disable_sandbox_brings_the_clamp_back(
    start: Callable[..., int],  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The level the flags leave is `none`: nothing is bound read-only, so `auto` asks."""
    assert start('isolation = "auto"\n', "ask", "--disable-sandbox") == 2
    assert _CLAMPED in capsys.readouterr().err


@_FULL
def test_a_configured_ask_still_asks_in_a_read_only_workspace(
    start: Callable[..., int],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`ask` holds everywhere: headless it refuses in a run's words, approved it cannot write."""
    sandbox = 'isolation = "full"\nrun_commands = "ask"\n'
    assert start(sandbox, "ask") == 2
    assert f"REFUSING: sandbox.run_commands = 'ask' {_WAITS}\n" in capsys.readouterr().err
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "approve")
    assert start(sandbox, "ask", commands=_PROBES[:1]) == 0
    assert "approval.answer" in _approvals("ask")
    assert _READ_ONLY in start.results[0]  # type: ignore[attr-defined]
    assert not pathlib.Path("probe.txt").exists()


@pytest.mark.parametrize(
    "sandbox",
    [
        pytest.param('isolation = "partial"\nrun_commands = "deny"\n', id="partial"),
        pytest.param('isolation = "full"\nrun_commands = "deny"\n', marks=_FULL, id="full"),
    ],
)
def test_deny_withholds_the_command_tools_from_an_ask(
    start: Callable[..., int],  # noqa: F811
    sandbox: str,
) -> None:
    assert start(sandbox, "ask") == 0
    assert not [row for row in _rows("ask") if row["type"] == "tool.result"]
    assert manifest.read_manifest(_session("ask")).policy.run_commands == "deny"


@pytest.mark.parametrize("verb", ["run", "ask", "plan"])
@pytest.mark.parametrize(
    ("sandbox", "flags", "where"),
    [
        ('isolation = "partial"\n', (), "'partial'"),
        ('isolation = "auto"\n', ("--disable-sandbox",), "'none'"),
    ],
    ids=["partial", "none"],
)
def test_on_refuses_a_start_below_full_in_every_mode(
    start: Callable[..., int],  # noqa: F811
    capsys: pytest.CaptureFixture[str],
    verb: str,
    sandbox: str,
    flags: tuple[str, ...],
    where: str,
) -> None:
    """`on` is a requirement, as `protect_git = "on"` is: a `run` refuses too."""
    code = start(f'{sandbox}protect_workspace = "on"\n', verb, "--auto-approve", *flags)
    assert code == 2
    assert (
        "REFUSING: sandbox.protect_workspace = 'on' requires sandbox.isolation = 'full' to"
        " bind-remount the workspace read-only in ask and plan modes, but this run resolved to"
        f" {where}. Set sandbox.protect_workspace = 'auto' to run without it where 'full' is"
        " unavailable, or sandbox.isolation = 'full'.\n"
    ) in capsys.readouterr().err


@pytest.mark.parametrize(
    "sandbox",
    [
        pytest.param('isolation = "full"\nprotect_workspace = "auto"\n', marks=_FULL, id="auto"),
        pytest.param('isolation = "full"\nprotect_workspace = "on"\n', marks=_FULL, id="on"),
        pytest.param('isolation = "full"\nprotect_workspace = "off"\n', marks=_FULL, id="off"),
        pytest.param('isolation = "partial"\nrun_commands = "allow"\n', id="partial"),
    ],
)
def test_a_run_writes_its_workspace_under_every_value(
    start: Callable[..., int],  # noqa: F811
    sandbox: str,
) -> None:
    """The key bounds `ask` and `plan` alone."""
    assert start(sandbox, "run", commands=_PROBES[:1]) == 0
    assert _READ_ONLY not in start.results[0]  # type: ignore[attr-defined]
    assert pathlib.Path("probe.txt").read_text() == "probe\n"


# --- an execution with a setup command to run --------------------------------------------------


@_FULL
@pytest.mark.parametrize(
    ("verb", "setup", "agents_md"),
    [("ask", _SETUP, ""), ("plan", _SETUP, ""), ("ask", "", _SETUP_BLOCK)],
    ids=["ask", "plan", "agents-md"],
)
def test_an_execution_that_sets_up_its_worktree_writes_it_and_asks_for_every_command(
    start: Callable[..., int],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    verb: str,
    setup: str,
    agents_md: str,
) -> None:
    """Under `auto` the setup command can write, and it and each later command are asked for."""
    _commit_feature(agents_md)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "approve")
    assert start(f'isolation = "full"\n{setup}', verb, commands=_PROBES[:1], task=_REVIEW) == 0
    assert (_worktree(verb) / "built.txt").read_text() == "built\n"
    assert (_worktree(verb) / "probe.txt").read_text() == "probe\n"
    # One answer for the setup command, one for the model's own.
    assert _approvals(verb) == ["approval.answer", "approval.answer"]
    assert manifest.read_manifest(_session(verb)).policy.run_commands == "ask"
    (settings,) = [row["settings"] for row in _rows(verb) if row["type"] == "execution.settings"]
    shown = {row["key"]: (row["value"], row["source"]) for row in settings}
    assert shown["sandbox.protect_workspace"] == ("off", "execution")
    assert shown["sandbox.run_commands"] == ("ask", "execution")


@_FULL
def test_an_execution_that_sets_up_its_worktree_is_refused_where_nobody_answers(
    start: Callable[..., int],  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Refused before anything is created, in the words of every other clamped start."""
    _commit_feature()
    assert start(f'isolation = "full"\n{_SETUP}', "ask", task=_REVIEW) == 2
    assert _CLAMPED in capsys.readouterr().err
    assert not _session("ask").exists()


@_FULL
def test_auto_approve_answers_for_an_execution_that_sets_up_its_worktree(
    start: Callable[..., int],  # noqa: F811
) -> None:
    _commit_feature()
    sandbox = f'isolation = "full"\n{_SETUP}'
    assert start(sandbox, "ask", "--auto-approve", commands=_PROBES[:1], task=_REVIEW) == 0
    assert (_worktree("ask") / "built.txt").read_text() == "built\n"
    assert (_worktree("ask") / "probe.txt").read_text() == "probe\n"
    assert _approvals("ask") == []


@_FULL
def test_the_execution_after_the_setup_is_protected_again(
    start: Callable[..., int],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The next execution has no setup command to run: its commands run unasked and cannot write."""
    _commit_feature()
    sandbox = f'isolation = "full"\n{_SETUP}'
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "approve")
    assert start(sandbox, "ask", commands=_PROBES[:1], task=_REVIEW) == 0
    asked = _approvals("ask")
    monkeypatch.delenv("AGENT6_DETACHED_AWAY")
    again = ["sh", "-c", "echo again > again.txt"]
    assert start(sandbox, "resume", "--steer", "again", commands=[_PROBES[0], again]) == 0
    first, second = start.results  # type: ignore[attr-defined]
    assert _READ_ONLY not in first and _READ_ONLY in second
    assert not (_worktree("ask") / "again.txt").exists()
    assert _approvals("ask") == asked
    assert manifest.read_manifest(_session("ask")).policy.run_commands == "allow"


@_FULL
def test_a_resume_that_has_the_setup_left_to_run_writes_the_worktree_and_asks(
    start: Callable[..., int],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--no-commands` skips the setup, so it is still due at the resume."""
    _commit_feature()
    sandbox = f'isolation = "full"\n{_SETUP}'
    assert start(sandbox, "ask", "--no-commands", task=_REVIEW) == 0
    assert not (_worktree("ask") / "built.txt").exists()
    capsys.readouterr()
    assert start(sandbox, "resume", "--steer", "again") == 2
    assert _CLAMPED in capsys.readouterr().err
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "approve")
    assert start(sandbox, "resume", "--steer", "again", commands=_PROBES[:1]) == 0
    assert (_worktree("ask") / "built.txt").read_text() == "built\n"
    assert (_worktree("ask") / "probe.txt").read_text() == "probe\n"
    assert _approvals("ask") == ["approval.answer", "approval.answer"]
    assert manifest.read_manifest(_session("ask")).policy.run_commands == "ask"


@_FULL
def test_on_protects_an_execution_that_has_a_setup_command_to_run(
    start: Callable[..., int],  # noqa: F811
) -> None:
    """`on` holds in every execution, so a setup command that writes the worktree fails."""
    _commit_feature()
    sandbox = f'isolation = "full"\nprotect_workspace = "on"\n{_SETUP}'
    assert start(sandbox, "ask", task=_REVIEW) == 1
    (stop,) = [row for row in _rows("ask") if row["type"] == "session.stop"]
    assert stop["reason"] == "setup_command_failed" and _READ_ONLY in stop["summary"]
    assert not (_worktree("ask") / "built.txt").exists()


@_FULL
@pytest.mark.parametrize(
    ("setup", "reviewed", "checkout"),
    [(_NO_SETUP, _SETUP_BLOCK, ""), ("", "", _SETUP_BLOCK)],
    ids=["empty", "not-stated-at-the-reviewed-commit"],
)
def test_a_worktree_with_no_setup_command_to_run_is_protected(
    start: Callable[..., int],  # noqa: F811
    setup: str,
    reviewed: str,
    checkout: str,
) -> None:
    """`[]` runs none, and a block that only the operator's checkout holds is not the worktree's."""
    _commit_feature(reviewed)
    if checkout:
        pathlib.Path("AGENTS.md").write_text(checkout)
    assert start(f'isolation = "full"\n{setup}', "ask", commands=_PROBES[:1], task=_REVIEW) == 0
    assert _READ_ONLY in start.results[0]  # type: ignore[attr-defined]
    assert not (_worktree("ask") / "probe.txt").exists()
    assert _approvals("ask") == []
    assert manifest.read_manifest(_session("ask")).policy.run_commands == "allow"


def _end_where_the_level_is_selected(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Make a start read `full` before it selects its level, and end it where it selects one.

    The config names `partial`, which agent6's own git can run under on a host without `full`.

    Returns:
        What each start brought there: its `protect_workspace` and its `run_commands`.
    """
    reached: list[tuple[str, str]] = []

    def full(_requested: str) -> kinds.IsolationLevel:
        return "full"

    def end(cfg: config_model.Config, **_kwargs: object) -> kinds.IsolationLevel:
        reached.append((cfg.sandbox.protect_workspace, cfg.sandbox.run_commands))
        raise preflight.SessionRefusedError(2)

    monkeypatch.setattr(tools_policy, "startup_isolation", full)
    monkeypatch.setattr(session_runtime, "select_isolation", end)
    return reached


@pytest.mark.parametrize(
    ("verb", "setup", "reviewed", "checkout", "words"),
    [
        ("ask", _SETUP, "", "", ("off", "ask")),
        ("plan", _SETUP, "", "", ("off", "ask")),
        ("ask", "", _SETUP_BLOCK, "", ("off", "ask")),
        ("ask", _NO_SETUP, _SETUP_BLOCK, "", ("auto", "auto")),
        ("ask", "", "", _SETUP_BLOCK, ("auto", "auto")),
        ("run", _SETUP, "", "", ("auto", "auto")),
    ],
    ids=["ask", "plan", "agents-md", "empty", "not-stated-at-the-reviewed-commit", "run"],
)
def test_a_first_execution_at_full_looks_for_the_setup_command_before_its_level_is_selected(
    start: Callable[..., int],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    verb: str,
    setup: str,
    reviewed: str,
    checkout: str,
    words: tuple[str, str],
) -> None:
    """The decision itself, where no `full` jail can start; the look adds no second note."""
    _commit_feature(reviewed)
    if checkout:
        pathlib.Path("AGENTS.md").write_text(checkout)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "approve")
    reached = _end_where_the_level_is_selected(monkeypatch)
    assert start(f'isolation = "partial"\n{setup}', verb, task=_REVIEW) == 2
    assert reached == [words]
    noted = capsys.readouterr().err.count("setup_command not set; read from AGENTS.md")
    assert noted == (1 if reviewed and not setup else 0)


@pytest.mark.parametrize(
    ("flag", "setup", "reviewed", "words"),
    [
        ("--no-commands", _SETUP, "", ("off", "ask")),
        ("--no-commands", "", _SETUP_BLOCK, ("off", "ask")),
        ("--no-commands", "", "", ("auto", "auto")),
        ("--auto-approve", _SETUP, "", ("auto", "auto")),
    ],
    ids=["skipped", "skipped-agents-md", "none-stated", "done"],
)
def test_a_resume_at_full_looks_for_a_setup_command_left_to_run(
    start: Callable[..., int],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    flag: str,
    setup: str,
    reviewed: str,
    words: tuple[str, str],
) -> None:
    """The first execution, below `full`, skipped the setup, had none to run, or ran it."""
    _commit_feature(reviewed)
    sandbox = f'isolation = "partial"\n{setup}'
    assert start(sandbox, "ask", flag, task=_REVIEW) == 0
    reached = _end_where_the_level_is_selected(monkeypatch)
    assert start(sandbox, "resume", "--steer", "again") == 2
    assert reached == [words]
