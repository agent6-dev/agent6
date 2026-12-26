# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""An edit the run's commits leave out says so: at the edit, and in the end summary."""

from __future__ import annotations

import json
import pathlib
import subprocess
from typing import Any
from unittest import mock

import pytest

from agent6 import budget
from agent6.app import finalize, reporter
from agent6.config import model as config_model
from agent6.context import memory
from agent6.harness import (
    loop_conversation,
    loop_snapshot,
    loop_state,
    loop_tools,
    run_chain,
    tool_effects,
)
from agent6.sessions import journal
from agent6.sessions import layout as sessions_layout
from agent6.tools import dispatch, results
from agent6.vcs.git import command as git_command
from agent6.vcs.git import ref_read
from tests import harness_env
from tests.unit import test_harness
from tests.unit.turn_context import turn_context


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def _repo(tmp_path: pathlib.Path) -> pathlib.Path:
    """Return a repo ignoring `data/`, with `data/units.json` tracked all the same."""
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / ".gitignore").write_text("data/\n", encoding="utf-8")
    (repo / "data" / "units.json").write_text("{}\n", encoding="utf-8")
    _git(repo, "add", ".gitignore")
    _git(repo, "add", "-f", "data/units.json")
    _git(repo, "commit", "-qm", "seed")
    return repo


class _Events:
    def __init__(self, path: pathlib.Path) -> None:
        self.path = path
        self.events: list[dict[str, Any]] = []

    def emit(self, event: journal.Event) -> None:
        self.events.append(
            {"type": event.TYPE, **event.model_dump(mode="json", exclude_unset=True)}
        )


def test_run_chain_left_out_names_ignored_and_start_untracked_paths(
    tmp_path: pathlib.Path,
) -> None:
    """A new ignored file and a start-untracked file are named; tracked and new files are not."""
    repo = _repo(tmp_path)
    for rel in ("data/rates.json", "notes.txt", "new.py"):
        (repo / rel).write_text("x\n", encoding="utf-8")
    chain = run_chain.RunChain(
        repo, ref="refs/agent6/t/head", untracked_at_start=frozenset({"notes.txt"})
    )
    paths = ("data/rates.json", "data/units.json", "notes.txt", "new.py")
    assert chain.left_out(paths) == (("data/rates.json",), ("notes.txt",), ())
    # A run that never commits leaves nothing out of its commits.
    assert run_chain.RunChain(repo).left_out(paths) == ((), (), ())


def _dispatch_edit(
    repo: pathlib.Path,
    result: results.ToolResult,
    *,
    untracked: frozenset[str] = frozenset(),
    tool_path: str = "x",
    state_dir: pathlib.Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Dispatch one edit call whose result is `result`; return its wire content and the events.

    Args:
        repo: The workspace.
        result: What the dispatcher returns for the call.
        untracked: The run's untracked-at-start set.
        tool_path: The path the model gave the edit tool.
        state_dir: The run's state directory, whose memory store a write may address.
    """
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.dispatch.return_value = result
    events = _Events(repo.parent / "events.jsonl")
    wf = test_harness._wf(repo, mode="run", dispatcher=dispatcher, events=events)
    harness_env.rebuild(
        wf,
        chain=run_chain.RunChain(
            repo, ref="refs/agent6/t/head", fallback_parent="HEAD", untracked_at_start=untracked
        ),
    )
    wf.state_dir = state_dir
    turn = loop_state.TurnState(
        number=3,
        resp=test_harness._resp(""),
        assistant=loop_conversation.AssistantMessage(
            raw_content=(),
            tool_uses=(
                loop_conversation.ToolUse(id="tu1", name="apply_edit", input={"path": tool_path}),
            ),
        ),
    )
    loop_tools.turn_dispatch_tools(
        wf,
        test_harness._state(),
        turn,
        turn_context(),
    )
    item = turn.tool_results[0]
    assert isinstance(item, loop_conversation.ToolResultItem)
    return json.loads(item.content), events.events


def test_an_edit_to_a_gitignored_path_says_so_in_its_tool_result(tmp_path: pathlib.Path) -> None:
    """An edit to an ignored path was applied with no word that the commits leave it out."""
    repo = _repo(tmp_path)
    (repo / "data" / "rates.json").write_text("{}\n", encoding="utf-8")
    wire, events = _dispatch_edit(
        repo, results.EditResult(applied=("create",), path="data/rates.json", created=True)
    )
    assert wire["note"] == (
        "data/rates.json is ignored by git: the edit is on disk, and this run's commits"
        " leave it out."
    )
    left_out = [e for e in events if e["type"] == "checkpoint.left_out"]
    assert left_out == [
        {
            "type": "checkpoint.left_out",
            "turn": 3,
            "ignored": ["data/rates.json"],
            "untracked": [],
        }
    ]


def test_an_edit_to_a_start_untracked_file_says_so_in_its_tool_result(
    tmp_path: pathlib.Path,
) -> None:
    """An edit to a file untracked at run start was applied with no word either."""
    repo = _repo(tmp_path)
    (repo / "notes.txt").write_text("x\n", encoding="utf-8")
    (repo / "new.py").write_text("x\n", encoding="utf-8")
    patch = results.PatchResult(
        path="notes.txt", bytes_written=4, files=(("notes.txt", 2), ("new.py", 2))
    )
    wire, events = _dispatch_edit(repo, patch, untracked=frozenset({"notes.txt"}))
    assert wire["note"] == (
        "notes.txt was untracked when the run started: the edit is on disk, and this run's"
        " commits leave it out."
    )
    assert [e["untracked"] for e in events if e["type"] == "checkpoint.left_out"] == [["notes.txt"]]


def test_an_edit_whose_ignore_check_fails_says_so_and_the_run_goes_on(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The left-out check swallowed git's failure: an ignored edit went by without a word."""
    repo = _repo(tmp_path)
    for rel in ("data/rates.json", "notes.txt"):
        (repo / rel).write_text("x\n", encoding="utf-8")
    spawn = git_command.spawn

    def refused(cwd: pathlib.Path, args: tuple[str, ...], *rest: Any, **kwargs: Any) -> Any:
        if args[:1] == ("check-ignore",):
            return ("git", *args), 128, b"", b"fatal: the ignore rules do not read"
        return spawn(cwd, args, *rest, **kwargs)

    monkeypatch.setattr(git_command, "spawn", refused)
    logged: list[str] = []
    events = _Events(repo.parent / "events.jsonl")
    wf = test_harness._wf(repo, mode="run", events=events, logger=logged.append)
    harness_env.rebuild(
        wf,
        chain=run_chain.RunChain(
            repo,
            ref="refs/agent6/t/head",
            fallback_parent="HEAD",
            untracked_at_start=frozenset({"notes.txt"}),
        ),
    )
    turn = loop_state.TurnState(
        number=3, resp=test_harness._resp(""), assistant=loop_conversation.AssistantMessage((), ())
    )
    patch = results.PatchResult(
        path="data/rates.json", bytes_written=4, files=(("data/rates.json", 2), ("notes.txt", 2))
    )
    assert tool_effects.left_out_note(wf, turn, patch) == (
        "notes.txt was untracked when the run started: the edit is on disk, and this run's"
        " commits leave it out."
    )
    assert [line for line in logged if "ignore check" in line] == [
        "[agent6]   ignore check failed: git check-ignore -z --stdin failed:"
        " fatal: the ignore rules do not read"
    ]
    (failed,) = [e for e in events.events if e["type"] == "checkpoint.failed"]
    assert failed["turn"] == 3 and failed["commit_subject"] == ""
    assert "the ignore rules do not read" in failed["error"]


def test_a_memory_store_write_carries_no_note(tmp_path: pathlib.Path) -> None:
    """A memory write's result names its file by absolute path and carries no note."""
    repo = _repo(tmp_path)
    (repo / "notes.md").write_text("the operator's\n", encoding="utf-8")
    state = tmp_path / "state"
    store = memory.memory_dir(state)
    store.mkdir(parents=True)
    target = str(store / "notes.md")
    wire, events = _dispatch_edit(
        repo,
        results.EditResult(applied=("create",), path=target, created=True),
        untracked=frozenset({"notes.md"}),
        tool_path=target,
        state_dir=state,
    )
    assert "note" not in wire
    assert not [e for e in events if e["type"] == "checkpoint.left_out"]


def test_a_write_under_a_grant_carries_no_note(tmp_path: pathlib.Path) -> None:
    """A write under a write grant is no path of the repository.

    Named relative to the grant, its `notes.md` matched the operator's untracked `notes.md`
    and the result said the run's commits leave it out.
    """
    repo = _repo(tmp_path)
    (repo / "notes.md").write_text("the operator's\n", encoding="utf-8")
    granted = tmp_path / "granted"
    granted.mkdir()
    config = config_model.Config.model_validate({"sandbox": {"extra_write_paths": [str(granted)]}})
    target = str(granted / "notes.md")
    result = dispatch.ToolDispatcher(root=repo, config=config).dispatch(
        "apply_edit", {"path": target, "edits": [{"kind": "create", "new_string": "x"}]}
    )
    wire, events = _dispatch_edit(repo, result, untracked=frozenset({"notes.md"}), tool_path=target)
    assert wire == {"applied": ["create"], "path": target}
    assert not [e for e in events if e["type"] == "checkpoint.left_out"]


def test_an_edit_the_commits_hold_carries_no_note(tmp_path: pathlib.Path) -> None:
    """A tracked path and a new unignored path get the plain result and no event."""
    repo = _repo(tmp_path)
    (repo / "new.py").write_text("x\n", encoding="utf-8")
    for rel in ("new.py", "data/units.json"):
        wire, events = _dispatch_edit(repo, results.EditResult(applied=("replace",), path=rel))
        assert wire == {"applied": ["replace"], "path": rel}
        assert not [e for e in events if e["type"] == "checkpoint.left_out"]


def test_an_edit_in_a_submodule_says_so_and_the_turns_other_paths_are_checked(
    tmp_path: pathlib.Path,
) -> None:
    """One path in a submodule failed the ignore check of every path, with git's own error.

    The parent repository commits which commit a submodule is at, never the submodule's files.
    """
    repo = _repo(tmp_path)
    nested = repo / "vendor" / "lib"
    nested.mkdir(parents=True)
    _git(nested, "init", "-q", "-b", "main")
    _git(nested, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x", "--allow-empty")
    _git(repo, "add", "vendor/lib")
    _git(repo, "commit", "-qm", "vendor")
    written = ("vendor/lib/lib.py", "data/rates.json", "new.py")
    for rel in written:
        (repo / rel).write_text("x\n", encoding="utf-8")
    patched = results.PatchResult(
        path=written[0], bytes_written=6, files=tuple((rel, 2) for rel in written)
    )

    wire, events = _dispatch_edit(repo, patched)

    tail = ": the edit is on disk, and this run's commits leave it out."
    assert wire["note"] == (
        f"data/rates.json is ignored by git{tail} vendor/lib/lib.py is in a submodule{tail}"
    )
    assert [e["type"] for e in events] == ["checkpoint.left_out"], "no failed check is logged"
    assert (events[0]["ignored"], events[0]["untracked"]) == (["data/rates.json"], [])
    # The journal's event has no field for the submodule's path, so it records none alone.
    alone = results.EditResult(applied=("replace",), path="vendor/lib/lib.py")
    wire, events = _dispatch_edit(repo, alone)
    assert wire["note"] == f"vendor/lib/lib.py is in a submodule{tail}"
    assert events == []


def _end_footer(
    tmp_path: pathlib.Path,
    repo: pathlib.Path,
    session_id: str,
    left_out: dict[str, object],
    capsys: pytest.CaptureFixture[str],
) -> str:
    """Print the end block of a finished run whose journal holds one left-out event."""
    session_dir = tmp_path / "sessions" / "runs" / session_id
    session_dir.mkdir(parents=True)
    events: list[dict[str, object]] = [
        {"type": "session.start", "session_id": session_id, "user_task": "t"},
        {"type": "checkpoint.left_out", "turn": 1, **left_out},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    (session_dir / "logs.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
    )
    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id=session_id)
    manifest = {
        "mode": "run",
        "session_id": session_id,
        "run_branch": f"agent6/{session_id}",
        "base_branch": "main",
    }
    layout.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    finalize.print_session_end(
        loop_snapshot.SessionResult(
            completed=True, reason="finish_session", summary="done", turns=1, tool_calls=1
        ),
        layout=layout,
        cwd=repo,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.STDIO_REPORTER,
    )
    return capsys.readouterr().out


def _commit_run_branch(repo: pathlib.Path, session_id: str, *force: str) -> None:
    """Commit `work.py`, and the `force` paths past the ignore rules, on the run's branch."""
    (repo / "work.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "switch", "-q", "-c", f"agent6/{session_id}")
    _git(repo, "add", "work.py")
    for rel in force:
        _git(repo, "add", "-f", rel)
    _git(repo, "commit", "-qm", "agent6 turn 1")
    _git(repo, "update-ref", ref_read.chain_ref_for(session_id), "HEAD")
    _git(repo, "switch", "-q", "main")
    # The run's work stays in the checkout, as a run leaves it.
    _git(repo, "checkout", f"agent6/{session_id}", "--", ".")


def test_end_summary_lists_the_edits_the_branch_leaves_out(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The footer said the changes are on the branch and named no edit the branch lacks."""
    repo = _repo(tmp_path)
    monkeypatch.chdir(repo)
    (repo / "data" / "rates.json").write_text("{}\n", encoding="utf-8")
    (repo / "notes.txt").write_text("x\n", encoding="utf-8")
    _commit_run_branch(repo, "s1")
    out = _end_footer(
        tmp_path,
        repo,
        "s1",
        {"ignored": ["data/rates.json", "data/gone.json"], "untracked": ["notes.txt"]},
        capsys,
    )
    assert "changes are on agent6/s1" in out
    # `data/gone.json` is no longer on disk, so it is not listed.
    assert (
        "  not in the session's commits: data/rates.json (ignored by git),"
        " notes.txt (untracked before the run)\n"
    ) in out


def test_end_summary_drops_a_left_out_path_that_reached_the_branch(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A path the run's later commits hold is not reported as left out."""
    repo = _repo(tmp_path)
    monkeypatch.chdir(repo)
    (repo / "data" / "rates.json").write_text("{}\n", encoding="utf-8")
    _commit_run_branch(repo, "s2", "data/rates.json")
    out = _end_footer(tmp_path, repo, "s2", {"ignored": ["data/rates.json"]}, capsys)
    assert "changes are on agent6/s2" in out
    assert "not in the session's commits" not in out


def test_end_summary_with_only_left_out_edits_lists_them(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run whose only edit is ignored read as recording nothing, with no word of the edit."""
    repo = _repo(tmp_path)
    monkeypatch.chdir(repo)
    (repo / "data" / "rates.json").write_text("{}\n", encoding="utf-8")
    out = _end_footer(tmp_path, repo, "s3", {"ignored": ["data/rates.json"]}, capsys)
    assert "changes are on" not in out
    assert "  not in the session's commits: data/rates.json (ignored by git)\n" in out
