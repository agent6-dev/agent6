# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 ps` lists every live session machine-wide, machine instances included.

Their worker.pid sits at the instance root, not under a bucket.
"""

from __future__ import annotations

import json
import os
import pathlib
import time

import pytest

from agent6 import paths
from agent6.sessions import process
from agent6.ui.cli import entry, ps_cmd

WAITER = """
machine = "waiter-demo"
version = 1
initial = "poll"

[budget]
max_usd = 1.0
max_transitions = 100

[vars.operator]
secs = { type = "int", value = 3600 }

[states.poll]
kind = "wait"
delay_s = "{{ secs }}"
on = { tick = "done", signal = "woken" }

[states.done]
kind = "terminal"
status = "ok"
reason = "ticked"

[states.woken]
kind = "terminal"
status = "ok"
reason = "signalled"
"""


def test_ps_reads_a_live_machine_through_the_shared_status_word(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`ps` reads a live machine through the shared status word.

    A live worker in a wait state is "waiting" on every other surface (`machine_word_for_dir`), not
    a hardcoded "running". The repo has run only a machine, so its state dir holds no sessions/ at
    all: ps must still list it.
    """
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "waiter.asm.toml"
    f.write_text(WAITER, encoding="utf-8")
    assert entry.main(["machine", "run", str(f), "--exit-on-wait"]) == 0
    capsys.readouterr()
    assert not (paths.state_dir(tmp_path) / "sessions").exists()
    instance = paths.state_dir(tmp_path) / "machines" / "waiter-demo"
    # this process: alive by the pid rule
    process.write_worker_pid(instance, os.getpid())
    assert ps_cmd.cmd_ps() == 0
    out = capsys.readouterr().out
    row = next(line for line in out.splitlines() if "waiter-demo" in line)
    assert "machine" in row and "waiting" in row and str(os.getpid()) in row, row
    assert "running" not in row


def test_ps_lists_a_linked_child_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A child's session dir is linked under the parent repo as well as its own state dir.

    One live session, one row.
    """
    base = tmp_path / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(base))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    child = base / "agent6" / "child-repo-000000" / "sessions" / "runs" / "fan-l1"
    child.mkdir(parents=True)
    (child / "manifest.json").write_text(json.dumps({"mode": "run"}), encoding="utf-8")
    (child / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )
    process.write_worker_pid(child, os.getpid())
    parent = base / "agent6" / "parent-repo-111111" / "sessions" / "runs"
    parent.mkdir(parents=True)
    (parent / "fan-l1").symlink_to(child, target_is_directory=True)
    assert ps_cmd.cmd_ps() == 0
    assert capsys.readouterr().out.count("fan-l1") == 1


def test_ps_lists_same_named_live_sessions_from_different_repositories(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    base = tmp_path / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(base))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    repo_ids = ("first-repo-111111", "second-repo-222222")
    for repo_id in repo_ids:
        session = base / "agent6" / repo_id / "sessions" / "runs" / "same-run"
        session.mkdir(parents=True)
        (session / "logs.jsonl").write_text(
            json.dumps({"type": "session.start", "mode": "run", "user_task": repo_id}) + "\n",
            encoding="utf-8",
        )
        process.write_worker_pid(session, os.getpid())

    assert ps_cmd.cmd_ps(as_json=True) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {(row["repo_id"], row["id"]) for row in rows} == {
        ("first-repo-111111", "same-run"),
        ("second-repo-222222", "same-run"),
    }


def test_ps_json_carries_the_row_facts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`ps --json` carries the row facts.

    Without it the cross-repo view cannot be read by a script.
    """
    base = tmp_path / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(base))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    child = base / "agent6" / "child-repo-000000" / "sessions" / "runs" / "fan-l1"
    child.mkdir(parents=True)
    (child / "manifest.json").write_text(json.dumps({"mode": "run"}), encoding="utf-8")
    (child / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )
    process.write_worker_pid(child, os.getpid())
    assert entry.main(["ps", "--json"]) == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert row["id"] == "fan-l1" and row["mode"] == "run" and row["pid"] == os.getpid()
    assert row["attached"] is False and row["repo_id"] == "child-repo-000000"
    assert row["directory"] is None  # a state-dir id with no checkout behind it


def test_ps_json_waiting_facts(
    tmp_path: pathlib.Path,
    short_repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """JSON keeps the absolute directory and the separate status and detail of a waiting session."""
    home = short_repo
    repo = home / "repo"
    repo.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setattr(time, "time", lambda: 1767225600.0)
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "waiting-run"
    _live(session_dir, {"mode": "run"})
    with (session_dir / "logs.jsonl").open("a", encoding="utf-8") as log:
        log.write(
            json.dumps(
                {"type": "approval.prompt", "id": "approval-1", "ts": "2026-01-01T00:00:00Z"}
            )
            + "\n"
        )

    assert entry.main(["ps", "--json"]) == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert row == {
        "directory": str(repo),
        "repo_id": paths.repo_id(repo),
        "id": "waiting-run",
        "mode": "run",
        "status": "waiting",
        "status_detail": "approval <1m",
        "pid": os.getpid(),
        "attached": False,
        "parent": "",
        "children": [],
        "worktree": None,
    }

    assert entry.main(["ps"]) == 0
    line = next(line for line in capsys.readouterr().out.splitlines() if "waiting-run" in line)
    assert line.startswith("~/repo ")
    assert "waiting · approval <1m" in line
    assert str(home) not in line


def _live(
    session_dir: pathlib.Path, manifest: dict[str, object], ts: str = "2026-01-01T00:00:00Z"
) -> None:
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (session_dir / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "ts": ts, "mode": "run", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )
    process.write_worker_pid(session_dir, os.getpid())


def test_ps_lists_rows_by_directory_then_id(
    tmp_path: pathlib.Path,
    short_repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`ps` listed the latest activity first, so its rows changed places between two calls.

    A machine sorts among the sessions, a group's children keep their numbers' order, and a row
    with an unknown directory is last. That row ends the table; a blank line and a hint followed.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    near, far = paths.state_dir(short_repo / "a"), paths.state_dir(short_repo / "b")
    lost = paths.state_base() / "a-lost-000000"  # no directory encodes to this name
    _live(near / "sessions/runs/zeta", {"mode": "run"}, "2026-01-05T00:00:00Z")
    _live(near / "sessions/asks/alpha", {"mode": "ask"}, "2026-01-01T00:00:00Z")
    for number, ts in ((1, "2026-01-02T00:00:00Z"), (2, "2026-01-03T00:00:00Z")):
        lineage = {"group": "g", "number": number, "parent": "zeta"}
        child = near / f"sessions/runs/zeta-l{number}"
        _live(child, {"mode": "run", "parallel": lineage}, ts)
    machine = near / "machines/mid"
    machine.mkdir(parents=True)
    process.write_worker_pid(machine, os.getpid())
    _live(far / "sessions/runs/beta", {"mode": "run"}, "2026-01-06T00:00:00Z")
    _live(lost / "sessions/runs/aaa", {"mode": "run"}, "2026-01-07T00:00:00Z")

    assert entry.main(["ps", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [(row["directory"], row["id"]) for row in rows] == [
        (str(short_repo / "a"), "alpha"),
        (str(short_repo / "a"), "mid"),
        (str(short_repo / "a"), "zeta"),
        (str(short_repo / "b"), "beta"),
        (None, "aaa"),
    ]
    assert [child["id"] for child in rows[2]["children"]] == ["zeta-l1", "zeta-l2"]
    assert entry.main(["ps", "--children"]) == 0
    table = capsys.readouterr().out.splitlines()[1:]
    ids = (" alpha ", " mid ", " zeta ", " zeta-l1 ", " zeta-l2 ", " beta ", " aaa ")
    assert len(table) == len(ids)
    assert all(cell in line for cell, line in zip(ids, table, strict=True))
    assert table[-1].startswith("unknown (a-lost-000000)")


def test_a_row_words_what_it_does_not_know() -> None:
    """A `?` stood for the directory and the pid, two marks the reader had to work out."""
    row = ps_cmd._Row(None, "a-lost-000000", "aaa", "run", "running", "", None, False)
    assert row.cells("aaa") == (
        "unknown (a-lost-000000)",
        "aaa",
        "run",
        "running",
        "unknown",
        "",
        "",
    )


ELSEWHERE = "brave-otter-AAAAAA"


@pytest.mark.parametrize(
    "argv",
    [
        ["answer", ELSEWHERE],
        ["ask", "--from", ELSEWHERE, "why"],
        ["attach", ELSEWHERE],
        ["attach", "brave"],
        ["exec", ELSEWHERE, "--", "true"],
        ["fork", ELSEWHERE],
        ["plan", "show", ELSEWHERE],
        ["resume", ELSEWHERE],
        ["run", "--from", ELSEWHERE],
        ["sessions", "show", ELSEWHERE],
        ["steer", ELSEWHERE, "focus"],
        ["stop", ELSEWHERE],
        ["web", ELSEWHERE],
    ],
    ids=" ".join,
)
def test_a_live_session_of_another_directory_is_refused_with_its_directory(
    tmp_path: pathlib.Path,
    short_repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> None:
    """The refusal named the state folder searched, not the directory the session is in."""
    monkeypatch.setenv("HOME", str(short_repo))
    monkeypatch.chdir(tmp_path)
    _live(paths.state_dir(short_repo / "b") / "sessions/runs" / ELSEWHERE, {"mode": "run"})

    assert entry.main(argv) == 2

    typed = "brave" if "brave" in argv else ELSEWHERE
    err = capsys.readouterr().err
    assert err == f"ERROR: session {typed!r} is live in ~/b: run this command there\n"


def test_a_refused_id_names_no_directory_that_has_nothing_live(
    tmp_path: pathlib.Path,
    short_repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An ended session, or a live one whose directory is unknown, reads as no match."""
    monkeypatch.chdir(tmp_path)
    ended = paths.state_dir(short_repo / "b") / "sessions/runs/ended-AAAAAA"
    _live(ended, {"mode": "run"})
    process.clear_worker_pid(ended)
    _live(paths.state_base() / "a-lost-000000/sessions/runs/lost-AAAAAA", {"mode": "run"})

    for typed in ("ended-AAAAAA", "lost-AAAAAA"):
        assert entry.main(["attach", typed]) == 2
        assert capsys.readouterr().err == (
            f"ERROR: no session or machine matches {typed!r} (looked under"
            f" {paths.state_dir(tmp_path)}). `agent6 sessions` lists this repository's sessions,"
            " and `agent6 machine` its machines.\n"
        )


def test_an_id_live_in_several_directories_is_refused_with_each_of_them(
    tmp_path: pathlib.Path,
    short_repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """It read as an id that no session has.

    A full id names its own directory, though a longer id elsewhere starts with it.
    """
    monkeypatch.setenv("HOME", str(short_repo))
    monkeypatch.chdir(tmp_path)
    for name, session in (("b", "same"), ("a", "same"), ("a", "one"), ("b", "one-more")):
        _live(paths.state_dir(short_repo / name) / "sessions/runs" / session, {"mode": "run"})

    both = "is live in ~/a, ~/b: run this command in one of them"
    for argv, said in (
        (["stop", "same"], f"session 'same' {both}"),
        (["attach", "sa"], f"session 'sa' {both}"),
        (["resume", "one"], "session 'one' is live in ~/a: run this command there"),
    ):
        assert entry.main(argv) == 2
        assert capsys.readouterr().err == f"ERROR: {said}\n"


@pytest.mark.parametrize(
    "argv",
    [["attach"], *(["machine", verb] for verb in ("poke", "replay", "status", "stop"))],
    ids=" ".join,
)
def test_a_live_machine_of_another_directory_is_refused_with_its_directory(
    tmp_path: pathlib.Path,
    short_repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> None:
    """`attach` and the machine commands said only that nothing matched the name."""
    monkeypatch.setenv("HOME", str(short_repo))
    monkeypatch.chdir(tmp_path)
    there = paths.state_dir(short_repo / "b") / "machines/waiter-demo"
    there.mkdir(parents=True)
    process.write_worker_pid(there, os.getpid())

    assert entry.main([*argv, "waiter-demo"]) == 2
    err = capsys.readouterr().err
    assert err == "ERROR: machine 'waiter-demo' is live in ~/b: run this command there\n"

    # A second live one of that name, then none.
    other = paths.state_dir(short_repo / "a") / "machines/waiter-demo"
    other.mkdir(parents=True)
    process.write_worker_pid(other, os.getpid())
    assert entry.main([*argv, "waiter-demo"]) == 2
    several = "machine 'waiter-demo' is live in ~/a, ~/b: run this command in one of them"
    assert capsys.readouterr().err == f"ERROR: {several}\n"
    process.clear_worker_pid(there)
    process.clear_worker_pid(other)
    assert entry.main([*argv, "waiter-demo"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("ERROR: no ") and "waiter-demo" in err


def test_a_session_command_names_no_live_machine(
    tmp_path: pathlib.Path,
    short_repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The command would not find the machine in its directory either."""
    monkeypatch.chdir(tmp_path)
    there = paths.state_dir(short_repo / "b") / "machines/waiter-demo"
    there.mkdir(parents=True)
    process.write_worker_pid(there, os.getpid())
    assert entry.main(["resume", "waiter-demo"]) == 2
    assert "no session matches 'waiter-demo'" in capsys.readouterr().err


def test_stop_of_a_machine_here_names_machine_stop(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """It said only that no session matches; a prefix of the name still does."""
    monkeypatch.chdir(tmp_path)
    (paths.state_dir(tmp_path) / "machines/waiter-demo").mkdir(parents=True)
    assert entry.main(["stop", "waiter-demo"]) == 2
    assert capsys.readouterr().err == (
        "ERROR: waiter-demo is a machine, not a session:"
        " `agent6 machine stop waiter-demo` parks it after its current state\n"
    )
    assert entry.main(["stop", "waiter"]) == 2
    assert "no session matches 'waiter'" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args",
    [["sessions"], ["sessions", "show", "step-AAAAAA"], ["ps"]],
)
def test_pending_step_stop_is_visible_on_cli_listings(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
) -> None:
    """A stop after the turn must not stay plain running on sessions, show or ps."""
    monkeypatch.chdir(tmp_path)
    session_dir = paths.state_dir(tmp_path) / "sessions" / "runs" / "step-AAAAAA"
    _live(session_dir, {"mode": "run", "session_id": "step-AAAAAA", "user_task": "t"})
    assert entry.main(["stop", "step-AAAAAA", "--after-turn"]) == 0
    assert "stops after its current turn" in capsys.readouterr().out
    assert entry.main(args) == 0
    assert "running · stopping after this turn" in capsys.readouterr().out


def test_ps_folds_a_live_child_under_its_live_parent(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`ps` folds a live child under its live parent.

    A group in flight is one row with its live child count; `--children` lists them under it; a
    child whose parent is not live stays a row of its own.
    """
    base = tmp_path / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(base))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    runs = base / "agent6" / "parent-repo-111111" / "sessions" / "runs"
    _live(runs / "fan", {"mode": "run"})
    _live(
        runs / "fan-l1",
        {"mode": "run", "parallel": {"group": "fan", "number": 1, "parent": "fan"}},
    )
    _live(
        runs / "old-l1",
        {"mode": "run", "parallel": {"group": "old", "number": 1, "parent": "old"}},
    )

    assert ps_cmd.cmd_ps() == 0
    out = capsys.readouterr().out
    assert "fan (1 child)" in out and "fan-l1" not in out and "old-l1" in out
    assert ps_cmd.cmd_ps(children=True) == 0
    assert "└ fan-l1" in capsys.readouterr().out
    assert ps_cmd.cmd_ps(as_json=True) == 0
    rows = {r["id"]: r for r in json.loads(capsys.readouterr().out)}
    assert set(rows) == {"fan", "old-l1"}
    assert [ln["id"] for ln in rows["fan"]["children"]] == ["fan-l1"]


def test_ps_names_the_worktree_a_run_works_in(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every live run of one repository showed the checkout, whichever tree it worked in."""
    base = tmp_path / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(base))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv(
        "HOME", str(tmp_path)
    )  # the table contracts a path under HOME; JSON does not
    runs = base / "agent6" / "some-repo-000000" / "sessions" / "runs"
    worktree = tmp_path / "cache" / "apart"
    _live(runs / "apart", {"mode": "run", "worktree": str(worktree)})
    _live(runs / "inplace", {"mode": "run"})

    assert ps_cmd.cmd_ps() == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["directory", "id", "mode", "status", "pid", "front-end", "worktree"]
    assert next(line for line in lines if " apart " in line).endswith("  ~/cache/apart")
    assert str(worktree) not in next(line for line in lines if " inplace " in line)

    assert ps_cmd.cmd_ps(as_json=True) == 0
    rows = {row["id"]: row for row in json.loads(capsys.readouterr().out)}
    assert rows["apart"]["worktree"] == str(worktree) and rows["inplace"]["worktree"] is None
