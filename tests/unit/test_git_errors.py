# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A git command of agent6 that exits 0 and prints errors is a warning the operator reads."""

from __future__ import annotations

import contextlib
import json
import pathlib
import subprocess
from typing import Any
from unittest import mock

import pytest

from agent6 import errors
from agent6.app import execution_harness
from agent6.app import fork as fork_app
from agent6.app import reporter as app_reporter
from agent6.app.session import prepare
from agent6.harness import loop
from agent6.sessions import journal_tools
from agent6.sessions import layout as sessions_layout
from agent6.vcs.git import command as git_command
from agent6.vcs.git import policy
from agent6.viewmodel import transcript
from tests import launch_env
from tests.unit import test_session_role as roles
from tests.unit.test_driver_change import (  # noqa: F401  # fixtures
    Endpoint,
    endpoint,
    run,
    said,
)
from tests.unit.test_driver_change import journal as rows
from tests.unit.test_session_role import repo  # noqa: F401  # fixture

_FAILED = ("external filter 'exit 1' failed 1", "external filter 'exit 1' failed")


def _filtered(root: pathlib.Path, clean: str, *, required: bool = False) -> None:
    """Give a repository a clean filter for its text files."""
    for key, value in (("clean", clean), ("required", "true" if required else "false")):
        subprocess.run(["git", "-C", str(root), "config", f"filter.bad.{key}", value], check=True)
    (root / ".gitattributes").write_text("*.txt filter=bad\n")


def test_each_distinct_error_line_reaches_the_sink_once_in_gits_order() -> None:
    """The sink takes the `error: ` lines alone, and a pair of command and errors once."""
    got: list[tuple[str, tuple[str, ...]]] = []
    restore = policy.report_errors(lambda command, found: got.append((command, found)))
    try:
        stderr = b"error: b failed\nwarning: w\nhint: h\nerror: a\x07 failed\nerror: b failed\n"
        policy.note_errors(("add", "-A"), stderr)
        policy.note_errors(("add", "--", "x"), stderr)
        policy.note_errors(("status",), stderr)
        policy.note_errors(("add",), b"error: another\n")
        policy.note_errors(("add",), b"warning: no error here\n")
    finally:
        restore()
    assert got == [
        ("git add", ("b failed", "a\\x07 failed")),
        ("git status", ("b failed", "a\\x07 failed")),
        ("git add", ("another",)),
    ]


def test_the_restore_puts_the_previous_sink_back_with_its_own_record() -> None:
    """A pair that an outer installation reported still reaches an inner one, and back."""
    outer: list[str] = []
    inner: list[str] = []
    assert policy._ERRORS_SINK[0] is None
    restore_outer = policy.report_errors(lambda command, _found: outer.append(command))
    policy.note_errors(("add",), b"error: x\n")
    restore_inner = policy.report_errors(lambda command, _found: inner.append(command))
    policy.note_errors(("add",), b"error: x\n")
    restore_inner()
    policy.note_errors(("add",), b"error: x\n")
    policy.note_errors(("status",), b"error: x\n")
    restore_outer()
    policy.note_errors(("add",), b"error: y\n")
    assert (outer, inner) == (["git add", "git status"], ["git add"])
    assert policy._ERRORS_SINK[0] is None


@pytest.mark.parametrize(
    ("clean", "required", "expected"),
    [("exit 1", False, [("git add", _FAILED)]), ("cat", False, []), ("exit 1", True, [])],
    ids=["fails", "works", "required"],
)
def test_git_add_under_a_clean_filter(
    tmp_path: pathlib.Path, clean: str, required: bool, expected: list[Any]
) -> None:
    """Only a filter that fails without `required` makes git exit 0 with errors."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    _filtered(tmp_path, clean, required=required)
    (tmp_path / "a.txt").write_text("a\n")
    got: list[tuple[str, tuple[str, ...]]] = []
    restore = policy.report_errors(lambda command, found: got.append((command, found)))
    try:
        with policy.use(policy.GitPolicy(honor_repo_drivers=True)):
            added = git_command.run(tmp_path, "add", "-A", check=False)
    finally:
        restore()
    assert added.ok is not required
    assert got == expected


def test_the_row_is_one_warning_on_every_surface() -> None:
    """The conversation views and the plain log print the same line."""
    event = journal_tools.GitErrors(command="git add", errors=_FAILED)
    row = {"type": event.TYPE, **event.model_dump(mode="json")}
    line = f"WARNING: git add succeeded with errors: {_FAILED[0]}; {_FAILED[1]}"
    fold = transcript.TranscriptFold()
    assert [item.body for item in fold.feed(row) if item.kind == "marker"] == [line]
    logged: list[str] = []
    execution_harness.headless_marker(row, log=logged.append)
    assert logged == [f"[agent6] {line}"]


def test_a_run_under_a_failing_clean_filter_says_so_once_for_each_command(
    endpoint: Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The run stored the unfiltered content, and no surface said a word."""
    endpoint.write("[git]\nrun_repo_drivers = true\n")
    _filtered(repo, "exit 1")
    subprocess.run(["git", "-C", str(repo), "add", ".gitattributes"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "attributes"], check=True)
    edit: launch_env.Reply = ("apply_edit", {"path": "new.txt", "new_string": "x\n"})
    endpoint.script.append(lambda _request: edit)
    assert run("s-AAAAAA") == 0
    found = [row for row in rows("s-AAAAAA") if row["type"] == "git.errors"]
    assert {row["command"] for row in found} >= {"git add"}
    assert all(tuple(row["errors"]) == _FAILED for row in found)
    assert len(found) == len({row["command"] for row in found})  # once for each command
    line = f"WARNING: git add succeeded with errors: {_FAILED[0]}; {_FAILED[1]}"
    assert said(capsys).count(line) == 1
    # The model is never sent these lines.
    assert "external filter" not in json.dumps(endpoint.calls)
    assert policy._ERRORS_SINK[0] is None
    assert roles.directory("s-AAAAAA").is_dir()


@pytest.mark.parametrize("raises", [False, True])
def test_a_lifecycle_warns_of_gits_errors_and_puts_the_sink_back(
    tmp_path: pathlib.Path, raises: bool
) -> None:
    """The worktree of a start is made before a journal exists: its warning is the start's."""
    warned: list[str] = []
    reporter = app_reporter.Reporter(out=warned.append, err=warned.append)
    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="s-AAAAAA")
    try:
        with prepare.hold(layout, frontend=mock.MagicMock(), reporter=reporter):
            policy.note_errors(("checkout", "x"), b"error: external filter 'exit 1' failed\n")
            policy.note_errors(("checkout", "y"), b"error: external filter 'exit 1' failed\n")
            if raises:
                raise KeyboardInterrupt
    except KeyboardInterrupt:
        assert raises
    (line,) = warned
    assert line.endswith(
        "WARNING: git checkout succeeded with errors: external filter 'exit 1' failed"
    )
    assert policy._ERRORS_SINK[0] is None


def _commit_smudged(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Commit a text file under a filter of the operator's own git config, which clones read too.

    Args:
        root: The repository.
        monkeypatch: Gives the operator a home of the test's own.

    Returns:
        The config file, whose filter works.
    """
    home = root.parent / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("GIT_CONFIG_GLOBAL", raising=False)
    own = home / ".gitconfig"
    own.write_text(_BAD.format("cat"))
    (root / ".gitattributes").write_text("*.txt filter=bad\n")
    (root / "note.txt").write_text("note\n")
    subprocess.run(["git", "-C", str(root), "add", ".gitattributes", "note.txt"], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "filtered"], check=True)
    return own


_BAD = '[filter "bad"]\nclean = cat\nsmudge = {}\n'
_WORKTREE = "git clone succeeded with errors: external filter 'exit 1' failed"


def test_a_smudge_filter_that_fails_is_one_warning_of_the_start(
    endpoint: Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The checkout of `run --worktree` holds the file unsmudged, and the start says why."""
    endpoint.write("[git]\nrun_repo_drivers = true\n")
    _commit_smudged(repo, monkeypatch).write_text(_BAD.format('"exit 1"'))
    before = policy._ERRORS_SINK[0]
    assert run("s-AAAAAA", "--worktree") == 0
    assert said(capsys).count(_WORKTREE) == 1
    assert policy._ERRORS_SINK[0] is before


@pytest.mark.parametrize("fails", [False, True])
def test_a_fork_warns_the_same_and_puts_the_sink_back(
    endpoint: Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fails: bool,
) -> None:
    endpoint.write("[git]\nrun_repo_drivers = true\n")
    own = _commit_smudged(repo, monkeypatch)
    assert run("s-AAAAAA") == 0
    own.write_text(_BAD.format('"exit 1"'))
    capsys.readouterr()
    before = policy._ERRORS_SINK[0]
    if fails:

        def broken(*_a: object, **_k: object) -> None:
            raise errors.GitError("no fork today")

        monkeypatch.setattr(fork_app.fork_worktrees, "add_session_worktree", broken)
    assert (roles.cli("fork", "s-AAAAAA", "--no-run") == 0) is not fails
    assert said(capsys).count(_WORKTREE) == (0 if fails else 1)
    assert policy._ERRORS_SINK[0] is before


def test_a_required_filter_that_fails_is_gits_error_and_no_warning(
    endpoint: Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Git refuses the commit there: nothing succeeded, so no row says that it did."""
    endpoint.write("[git]\nrun_repo_drivers = true\n")
    _filtered(repo, "exit 1", required=True)
    subprocess.run(["git", "-C", str(repo), "add", ".gitattributes"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "attributes"], check=True)
    edit = ("apply_edit", {"path": "made.txt", "new_string": "made\n"})
    endpoint.script.append(lambda _request: edit)
    run("s-AAAAAA")
    printed = said(capsys)
    assert "clean filter 'bad' failed" in printed and "succeeded with errors" not in printed
    rows = (roles.directory("s-AAAAAA") / "logs.jsonl").read_text()
    assert '"git.errors"' not in rows


@pytest.mark.parametrize(
    "escape", [RuntimeError("broken"), KeyboardInterrupt()], ids=["raise", "stop"]
)
def test_an_execution_that_escapes_puts_the_sink_back(
    endpoint: Endpoint,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    escape: BaseException,
) -> None:
    before = policy._ERRORS_SINK[0]
    held: list[object] = []

    def leave(*_a: object, **_k: object) -> None:
        held.append(policy._ERRORS_SINK[0])
        raise escape

    monkeypatch.setattr(loop.Harness, "run", leave)
    with contextlib.suppress(RuntimeError, KeyboardInterrupt):
        run("s-AAAAAA")
    assert held and held[0] is not before, "the execution had a sink of its own"
    assert policy._ERRORS_SINK[0] is before
    assert endpoint.calls == []
