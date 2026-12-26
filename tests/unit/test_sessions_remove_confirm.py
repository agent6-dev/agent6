# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 sessions remove` confirms on a terminal or requires an id or `--yes` without one."""

from __future__ import annotations

import json
import os
import pathlib
import pty
import select
import signal
import subprocess
import sys
import time

import pytest

from agent6 import paths, portable
from agent6.sessions import layout as sessions_layout
from agent6.sessions import process
from agent6.ui.cli import entry, sessions_cmds, steer_tty
from agent6.vcs.git import ref_read

pytestmark = pytest.mark.usefixtures("linked_worktrees")

_ID = "dead-run-BBBB22"


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _ended_unmerged_run(repo: pathlib.Path) -> sessions_layout.SessionLayout:
    """Seed one ended run whose chain holds a commit its base lacks, with no visible branch."""
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-q", "-m", "init")
    base = _git(repo, "rev-parse", "HEAD")
    work = _git(repo, "commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "the run's work")
    _git(repo, "update-ref", ref_read.chain_ref_for(_ID), work)
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id=_ID)
    layout.ensure()
    layout.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": _ID,
                "mode": "run",
                "base_sha": base,
                "base_branch": "main",
                "user_task": "Fix the parser bug",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    layout.logs_path.write_text(
        '{"type": "session.start", "mode": "run"}\n'
        '{"type": "session.stop", "reason": "finish_session", "verification": "passed"}\n',
        encoding="utf-8",
    )
    return layout


def cli_under_pty(argv: list[str], *, stdout: pathlib.Path | None = None) -> tuple[int, int]:
    """Fork a child under a fresh pty that runs `agent6 <argv>` on that terminal.

    Args:
        argv: The arguments after `agent6`.
        stdout: A file the child's stdout goes to in place of the pty, as `> file` does.
    """
    pid, master = pty.fork()
    if pid == 0:  # pragma: no cover - child process
        code = 1
        try:
            if stdout is not None:
                os.dup2(os.open(stdout, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644), 1)
            steer_tty.TTY_PATH = os.ttyname(0)  # a jail has no /dev/tty node
            # The pty, in place of the streams pytest captured.
            sys.stdin = open(0, closefd=False)  # noqa: SIM115  # held until the child exits
            sys.stdout = open(1, "w", closefd=False)  # noqa: SIM115  # held until the child exits
            sys.stderr = open(2, "w", closefd=False)  # noqa: SIM115  # held until the child exits
            code = entry.main(argv)
            sys.stdout.flush()
        finally:
            os._exit(code)
    return pid, master


def read_pty(master: int, until: bytes, seconds: float = 15.0) -> str:
    """Return the pty's output up to `until`, or what arrived before the deadline or EOF."""
    buf = b""
    deadline = time.monotonic() + seconds
    while until not in buf and time.monotonic() < deadline:
        if select.select([master], [], [], 0.2)[0]:
            try:
                chunk = os.read(master, 4096)
            except OSError:  # the child exited and the pty closed
                break
            if not chunk:
                break
            buf += chunk
    return buf.decode(errors="replace")


def reap(pid: int) -> int:
    """Return the child's exit code, killing it when it is still at its prompt after 5 s."""
    deadline = time.monotonic() + 5.0
    done, status = os.waitpid(pid, os.WNOHANG)
    while done == 0 and time.monotonic() < deadline:
        time.sleep(0.05)
        done, status = os.waitpid(pid, os.WNOHANG)
    if done == 0:
        os.kill(pid, signal.SIGKILL)
        _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


@pytest.mark.parametrize(("typed", "deleted"), [(b"n\n", False), (b"\n", False), (b"y\n", True)])
@pytest.mark.needs_dev_tty
def test_a_bare_remove_on_a_terminal_names_the_session_and_asks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, typed: bytes, deleted: bool
) -> None:
    """A bare `sessions remove` on a terminal deleted the newest session with no question.

    It names the session it resolved to, its task, its state and its unmerged commits, and
    deletes on `y` alone.
    """
    monkeypatch.chdir(tmp_path)
    layout = _ended_unmerged_run(tmp_path)
    pid, master = cli_under_pty(["sessions", "remove"])
    try:
        asked = read_pty(master, b"[y/N]: ")
        assert asked.endswith("[y/N]: "), asked
        for shown in (_ID, "Fix the parser bug", "passed", "not merged"):
            assert shown in asked, asked
        os.write(master, typed)
        after = read_pty(master, b"\x00", seconds=10.0)  # drain to the child's exit
        assert reap(pid) == 0
    finally:
        os.close(master)
    assert layout.session_dir.exists() is not deleted
    assert bool(ref_read.chain_tip(tmp_path, ref_read.chain_ref_for(_ID))) is not deleted
    assert (f"removed {_ID}" in after) is deleted
    assert ("nothing was deleted" in after) is not deleted


@pytest.mark.parametrize(("last", "deleted"), [(b"\n", False), (b"y\n", True)])
@pytest.mark.needs_pty
def test_remove_asks_again_at_a_word_that_is_no_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, last: bytes, deleted: bool
) -> None:
    """`yse` at `Delete it? [y/N]` read as a no."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: True)
    layout = _ended_unmerged_run(tmp_path)
    pid, master = cli_under_pty(["sessions", "remove"])
    try:
        assert read_pty(master, b"[y/N]: ").endswith("Delete it? [y/N]: ")
        os.write(master, b"yse\n")
        again = read_pty(master, b"[y/N]: ")
        assert again == "yse\r\ngive one option: [y/N]: "
        assert layout.session_dir.exists()
        os.write(master, last)
        after = read_pty(master, b"\x00", seconds=10.0)  # drain to the child's exit
        assert reap(pid) == 0
    finally:
        os.close(master)
    assert layout.session_dir.exists() is not deleted
    assert ("nothing was deleted" in after) is not deleted


@pytest.mark.parametrize("flag", ["--yes", "-y"])
@pytest.mark.needs_dev_tty
def test_remove_yes_deletes_on_a_terminal_without_asking(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    """`--yes` and `-y` skip the question."""
    monkeypatch.chdir(tmp_path)
    layout = _ended_unmerged_run(tmp_path)
    pid, master = cli_under_pty(["sessions", "remove", flag, _ID])
    try:
        out = read_pty(master, b"\x00", seconds=10.0)
        assert reap(pid) == 0
    finally:
        os.close(master)
    assert "[y/N]" not in out
    assert f"removed {_ID}" in out
    assert not layout.session_dir.exists()


@pytest.mark.needs_dev_tty
def test_remove_asks_on_a_terminal_before_clearing_the_asks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`sessions remove --asks` on a terminal names how many asks go and where from, then asks."""
    monkeypatch.chdir(tmp_path)
    asks = paths.state_dir(tmp_path) / "sessions" / "asks"
    for name in ("ask-one", "ask-two"):
        (asks / name).mkdir(parents=True)
    pid, master = cli_under_pty(["sessions", "remove", "--asks"])
    try:
        asked = read_pty(master, b"[y/N]: ")
        assert "2 asks" in asked and str(tmp_path) in asked, asked
        os.write(master, b"n\n")
        read_pty(master, b"\x00", seconds=10.0)
        assert reap(pid) == 0
    finally:
        os.close(master)
    assert asks.is_dir()


@pytest.mark.needs_dev_tty
def test_a_redirected_stdout_does_not_skip_the_question(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`sessions remove > log` at a terminal deleted the newest session with no question.

    The question goes to the terminal itself, whatever stdin and stdout are.
    """
    monkeypatch.chdir(tmp_path)
    layout = _ended_unmerged_run(tmp_path)
    log = tmp_path / "out.log"
    pid, master = cli_under_pty(["sessions", "remove"], stdout=log)
    try:
        asked = read_pty(master, b"[y/N]: ")
        assert asked.endswith("[y/N]: "), asked
        os.write(master, b"n\n")
        read_pty(master, b"\x00", seconds=10.0)
        assert reap(pid) == 0
    finally:
        os.close(master)
    assert layout.session_dir.exists()
    assert "nothing was deleted" in log.read_text(encoding="utf-8")


def test_remove_without_a_terminal_refuses_without_an_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bare `sessions remove` without a terminal must not delete an unnamed session."""
    monkeypatch.chdir(tmp_path)
    layout = _ended_unmerged_run(tmp_path)
    chain_tip = ref_read.chain_tip(tmp_path, ref_read.chain_ref_for(_ID))
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: False)

    def never(*_args: object, **_kwargs: object) -> str | None:
        raise AssertionError("remove asked with no terminal")

    monkeypatch.setattr(steer_tty, "tty_prompt", never)
    assert entry.main(["sessions", "remove"]) == 2
    out = capsys.readouterr()
    assert "no controlling terminal" in out.err
    assert f"agent6 sessions remove {_ID}" in out.err
    assert "--yes" in out.err
    assert "removed" not in out.out
    assert layout.session_dir.exists()
    assert ref_read.chain_tip(tmp_path, ref_read.chain_ref_for(_ID)) == chain_tip


def test_remove_with_an_id_without_a_terminal_deletes_without_asking(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An explicit session id allows scripts to delete without a terminal or a question."""
    monkeypatch.chdir(tmp_path)
    layout = _ended_unmerged_run(tmp_path)
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: False)

    def never(*_args: object, **_kwargs: object) -> str | None:
        raise AssertionError("remove asked with no terminal")

    monkeypatch.setattr(steer_tty, "tty_prompt", never)
    assert entry.main(["sessions", "remove", _ID]) == 0
    assert f"removed {_ID}" in capsys.readouterr().out
    assert not layout.session_dir.exists()
    assert ref_read.chain_tip(tmp_path, ref_read.chain_ref_for(_ID)) is None


@pytest.mark.parametrize("flag", ["--yes", "-y"])
def test_remove_yes_without_a_terminal_deletes_without_asking(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    """`--yes` and `-y` allow a bare delete without a terminal or a question."""
    monkeypatch.chdir(tmp_path)
    layout = _ended_unmerged_run(tmp_path)
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: False)

    def never(*_args: object, **_kwargs: object) -> str | None:
        raise AssertionError("remove asked with no terminal")

    monkeypatch.setattr(steer_tty, "tty_prompt", never)
    assert entry.main(["sessions", "remove", flag]) == 0
    assert f"removed {_ID}" in capsys.readouterr().out
    assert not layout.session_dir.exists()
    assert ref_read.chain_tip(tmp_path, ref_read.chain_ref_for(_ID)) is None


def test_remove_asks_without_a_terminal_refuses_without_yes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions remove --asks` names no session, so a script must say `--yes` to clear them."""
    monkeypatch.chdir(tmp_path)
    asks = paths.state_dir(tmp_path) / "sessions" / "asks"
    for name in ("ask-one", "ask-two"):
        (asks / name).mkdir(parents=True)
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: False)

    def never(*_args: object, **_kwargs: object) -> str | None:
        raise AssertionError("remove asked with no terminal")

    monkeypatch.setattr(steer_tty, "tty_prompt", never)
    assert entry.main(["sessions", "remove", "--asks"]) == 2
    err = capsys.readouterr().err
    assert "no controlling terminal" in err and "2 asks" in err and "--yes" in err
    assert asks.is_dir()
    assert entry.main(["sessions", "remove", "--asks", "--yes"]) == 0
    assert not asks.exists()


def test_remove_refuses_a_session_that_went_live_while_the_question_stood(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A resume from another terminal during the `[y/N]` question makes the session live again."""
    monkeypatch.chdir(tmp_path)
    layout = _ended_unmerged_run(tmp_path)
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: True)

    def _resumed_meanwhile(_what: str, _question: str) -> bool:

        process.write_worker_pid(layout.session_dir, os.getpid())
        return True

    monkeypatch.setattr(steer_tty, "delete_confirmed", _resumed_meanwhile)
    assert entry.main(["sessions", "remove", _ID]) == 2
    assert "still live" in capsys.readouterr().err
    assert layout.session_dir.exists()


@pytest.mark.parametrize("failure", [False, True])
def test_remove_owns_review_snapshots_only_after_the_record_goes(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: bool,
) -> None:
    """Removing a session drops its evidence refs, but a partial record delete retains them."""
    monkeypatch.chdir(tmp_path)
    saved = _ended_unmerged_run(tmp_path)
    ref = f"refs/agent6/{_ID}/review/tree"
    other = f"refs/agent6/{_ID}-other/review/tree"
    for name in (ref, other):
        _git(tmp_path, "update-ref", name, "HEAD")
    if failure:

        def refuse(_path: pathlib.Path) -> None:
            raise PermissionError("record stays")

        monkeypatch.setattr(sessions_cmds.shutil, "rmtree", refuse)
    assert entry.main(["sessions", "remove", _ID]) == int(failure)
    assert saved.session_dir.exists() is failure
    assert bool(ref_read.chain_tip(tmp_path, ref)) is failure
    assert ref_read.chain_tip(tmp_path, other)
    if not failure:
        assert "1 review snapshot" in capsys.readouterr().out


def test_remove_asks_removes_their_review_snapshots(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A /review ask owns its snapshots even when the whole asks bucket is removed."""
    monkeypatch.chdir(tmp_path)
    _ended_unmerged_run(tmp_path)
    asks = paths.state_dir(tmp_path) / "sessions" / "asks"
    (asks / "review-ask").mkdir(parents=True)
    ref = "refs/agent6/review-ask/review/tree"
    _git(tmp_path, "update-ref", ref, "HEAD")
    assert entry.main(["sessions", "remove", "--asks", "--yes"]) == 0
    assert not asks.exists()
    assert ref_read.chain_tip(tmp_path, ref) is None
    assert ref_read.chain_tip(tmp_path, ref_read.chain_ref_for(_ID))


def _reviewer(state: pathlib.Path, reviewer_id: str, parent: str) -> pathlib.Path:
    reviewer = state / "sessions" / "reviewers" / reviewer_id
    reviewer.mkdir(parents=True)
    (reviewer / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": reviewer_id,
                "mode": "reviewer",
                "user_task": "Review: security",
                "parallel": {"group": f"{parent}-rpanel", "number": 1, "parent": parent},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return reviewer


def test_remove_takes_the_review_reviewer_records_no_listing_shows(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A removed run left its panel's reviewer sessions behind, where nothing lists them."""
    monkeypatch.chdir(tmp_path)
    _ended_unmerged_run(tmp_path)
    state = paths.state_dir(tmp_path)
    mine = _reviewer(state, f"{_ID}-rpanel-l1", _ID)
    theirs = _reviewer(state, "other-rpanel-l1", "other")
    ref = f"refs/agent6/{mine.name}/review/tree"
    _git(tmp_path, "update-ref", ref, "HEAD")
    assert entry.main(["sessions", "remove", _ID]) == 0
    assert not mine.exists() and theirs.exists()
    assert ref_read.chain_tip(tmp_path, ref) is None
    assert "1 reviewer record" in capsys.readouterr().out


def test_remove_asks_takes_their_review_reviewer_records(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A /review ask's reviewers go with the asks; a run's reviewers stay with the run."""
    monkeypatch.chdir(tmp_path)
    _ended_unmerged_run(tmp_path)
    state = paths.state_dir(tmp_path)
    (state / "sessions" / "asks" / "review-ask").mkdir(parents=True)
    asked = _reviewer(state, "review-ask-rpanel-l1", "review-ask")
    kept = _reviewer(state, f"{_ID}-rpanel-l1", _ID)
    assert entry.main(["sessions", "remove", "--asks", "--yes"]) == 0
    assert not asked.exists() and kept.exists()


def _child(state: pathlib.Path, child_id: str, parent: str) -> pathlib.Path:
    child = state / "sessions" / "runs" / child_id
    child.mkdir(parents=True)
    (child / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": child_id,
                "mode": "run",
                "user_task": "t",
                "parallel": {"group": f"{parent}-p1", "number": 1, "parent": parent},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (child / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"})
        + "\n"
        + json.dumps({"type": "session.stop", "reason": "finish_session"})
        + "\n",
        encoding="utf-8",
    )
    return child


def test_remove_takes_the_runs_children_with_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A removed run left its children's records; a run reusing its id then failed to dispatch."""
    monkeypatch.chdir(tmp_path)
    _ended_unmerged_run(tmp_path)
    state = paths.state_dir(tmp_path)
    child = _child(state, f"{_ID}-p1-l1", _ID)
    child_reviewer = _reviewer(state, f"{child.name}-rpanel-l1", child.name)
    other = _child(state, "other-p1-l1", "other")
    chain = ref_read.chain_ref_for(child.name)
    _git(tmp_path, "update-ref", chain, "HEAD")
    _git(tmp_path, "branch", f"agent6/{child.name}", "HEAD")

    assert entry.main(["sessions", "remove", _ID]) == 0

    assert not child.exists() and not child_reviewer.exists() and other.exists()
    assert ref_read.chain_tip(tmp_path, chain) is None
    # A child's branch is git's, as a run's is: prune is the branch verb.
    assert ref_read.branch_exists(tmp_path, f"agent6/{child.name}")
    out = capsys.readouterr().out
    assert "1 child" in out and "1 reviewer record" in out


def test_remove_refuses_while_a_child_of_the_run_is_live(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A dead run's live child keeps its record: removing the run would orphan it."""
    monkeypatch.chdir(tmp_path)
    layout = _ended_unmerged_run(tmp_path)
    child = _child(paths.state_dir(tmp_path), f"{_ID}-p1-l1", _ID)
    process.write_worker_pid(child, os.getpid())

    assert entry.main(["sessions", "remove", _ID]) == 2

    assert layout.session_dir.exists() and child.exists()
    assert f"{child.name} is still live" in capsys.readouterr().err
