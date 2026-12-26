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

from agent6.sessions import manifest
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


def _approvals(mode: str) -> list[str]:
    return [row["type"] for row in _rows(mode) if row["type"].startswith("approval.")]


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
