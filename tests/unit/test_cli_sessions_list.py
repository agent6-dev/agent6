# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 sessions` (list): the winner marker on compare winners."""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

from agent6 import paths
from agent6.app import merge_plan
from agent6.ui.cli import common, entry, sessions_cmds, sessions_list, sessions_show
from agent6.ui.web import model as web_model


def _run(runs: pathlib.Path, session_id: str, *, winner: bool | None = None) -> None:
    d = runs / session_id
    d.mkdir(parents=True)
    manifest: dict[str, object] = {"mode": "run"}
    if winner is not None:
        rank = 1 if winner else 2
        manifest["placement"] = {"group": "fan", "rank": rank, "of": 2, "winner": winner}
    (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (d / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": session_id})
        + "\n"
        + json.dumps({"type": "session.stop", "verification": "passed", "reason": "finish_session"})
        + "\n",
        encoding="utf-8",
    )


def _close_git_jail(
    repo: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> pathlib.Path:
    """Leave agent6's git no jail to run in for the checkout; return the record that asks for one.

    No launcher: `auto` resolves `none`, below the record's `partial`, so agent6's git refuses.
    """
    record = paths.git_exposure_record(repo)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text("partial\n", encoding="utf-8")
    monkeypatch.setenv("AGENT6_JAIL_BIN", str(tmp_path / "missing"))
    return record


def test_runs_list_marks_the_group_winner(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    runs = common._runs_dir(repo)
    _run(runs, "fan-l1", winner=False)
    _run(runs, "fan-l2", winner=True)
    _run(runs, "solo")  # a run outside any group: no marker

    assert sessions_list.cmd_list() == 0
    out = capsys.readouterr().out
    assert "fan-l2 ★" in out  # the winner id carries the ★
    assert "fan-l1 ★" not in out and "solo ★" not in out  # losers / non-children do not


def test_runs_list_lists_a_checkout_whose_git_jail_cannot_open(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The list refused when agent6's git could not run in the checkout's jail.

    Only the unmerged marks need git, so the list leaves them out and says why.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    monkeypatch.chdir(repo)
    _run(common._runs_dir(repo), "solo")
    _close_git_jail(repo, tmp_path, monkeypatch)

    assert entry.main(["sessions", "list"]) == 0

    out = capsys.readouterr()
    assert "solo" in out.out
    assert "The list leaves out the unmerged marks: agent6's git cannot run" in out.err


def test_runs_list_json_carries_the_row_facts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions list --json` is the table's rows as data: the listing facts.

    The winner is a boolean; no styling.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    assert sessions_list.cmd_list(as_json=True) == 0
    assert json.loads(capsys.readouterr().out) == []  # the empty listing is data too
    runs = common._runs_dir(repo)
    _run(runs, "fan-l2", winner=True)
    assert sessions_list.cmd_list(as_json=True) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["session_id"] for r in rows] == ["fan-l2"]
    row = rows[0]
    assert row["winner"] is True
    assert (row["mode"], row["status"], row["task"]) == ("run", "passed", "fan-l2")
    assert row["stop_reason"] == "finish_session"
    # The one listing row shape, shared with `/api/hub` (viewmodel.summary_row).
    assert set(row) == {
        "session_id",
        "mode",
        "status",
        "status_detail",
        "stop_reason",
        "status_label",
        "status_level",
        "unmerged",
        "retained_ref",
        "verification",
        "cost_usd",
        "usage",
        "id_cell",
        "usd_partial",
        "plan_observed_points",
        "plan_cap",
        "model",
        "role",
        "model_from_flag",
        "last_activity",
        "when",
        "winner",
        "task",
        "task_line",
        "continued_task",
        "children",
        "number",
        "parent",
        "worktree",
        "branch",
        "open_findings",
        "merge_note",
    }


def test_the_list_marks_a_run_that_works_in_its_own_worktree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A `run --worktree` run and the checkout's run read the same in the listing."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    runs = common._runs_dir(repo)
    _run(runs, "apart")
    _run(runs, "inplace")
    worktree = tmp_path / "cache" / "apart"
    worktree.mkdir(parents=True)
    (worktree / ".git").write_text("gitdir: elsewhere")
    (runs / "apart" / "manifest.json").write_text(
        json.dumps({"mode": "run", "worktree": str(worktree)}), encoding="utf-8"
    )

    assert sessions_list.cmd_list() == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0].split() == ["updated", "status", "usage", "id", "task"]
    assert "apart (worktree)" in out and "inplace (worktree)" not in out

    assert sessions_list.cmd_list(as_json=True) == 0
    rows = {row["session_id"]: row for row in json.loads(capsys.readouterr().out)}
    assert rows["apart"]["worktree"] == str(worktree)
    assert rows["apart"]["id_cell"] == "apart (worktree)"
    assert rows["inplace"]["worktree"] is None and rows["inplace"]["id_cell"] == "inplace"


def test_sessions_dir_names_a_sessions_own_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions dir <id>` prints the session's directory; an unknown id is an error.

    An unknown id never resolves to the repo root.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    runs = common._runs_dir(repo)
    _run(runs, "solo-ABC123")
    assert sessions_cmds._cmd_sessions_dir("solo") == 0
    assert capsys.readouterr().out.strip() == str(runs / "solo-ABC123")
    assert sessions_cmds._cmd_sessions_dir("nope") == 2
    assert "ERROR" in capsys.readouterr().err


def test_runs_list_uses_plan_points_for_a_plan_metered_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    runs = common._runs_dir(repo)
    _run(runs, "plan-metered")
    log = runs / "plan-metered" / "logs.jsonl"
    lines = log.read_text(encoding="utf-8").splitlines()
    budget = {
        "type": "budget.update",
        "usd_total": 0.0,
        "plan_observed_points": 2.5,
        "plan_cap": 6.0,
    }
    log.write_text("\n".join([lines[0], json.dumps(budget), *lines[1:]]) + "\n", encoding="utf-8")

    assert sessions_list.cmd_list() == 0
    row = next(line for line in capsys.readouterr().out.splitlines() if "plan-metered" in line)
    assert "2.5pt" in row
    assert "$" not in row

    assert sessions_list.cmd_list(as_json=True) == 0
    (data,) = json.loads(capsys.readouterr().out)
    assert (data["plan_observed_points"], data["plan_cap"], data["usage"]) == (2.5, 6.0, "2.5pt")


def test_runs_list_marks_a_partial_cost(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A cost the scanner knows is a lower bound renders with the '~' marker.

    `sessions show` renders it the same way.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    runs = common._runs_dir(repo)
    d = runs / "unpriced"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"mode": "run"}), encoding="utf-8")
    (d / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"})
        + "\n"
        + json.dumps({"type": "budget.update", "usd_total": 0.0123, "usd_partial": True})
        + "\n"
        + json.dumps({"type": "session.stop", "verification": "passed", "reason": "finish_session"})
        + "\n",
        encoding="utf-8",
    )
    assert sessions_list.cmd_list() == 0
    assert "~$0.01" in capsys.readouterr().out


def test_styled_status_colors_dead_red_and_parked_yellow() -> None:
    """The CLI status colors mirror the TUI and web: a lost worker is red.

    A parked submission is yellow.
    """
    dead, _ = common.styled_status("dead", "", color=True)
    assert "\x1b[1;31m" in dead  # the error level, like failed: the run header + web pill agree
    parked, _ = common.styled_status("parked", "resume to start", color=True)
    assert "\x1b[33m" in parked  # yellow: attention, not a neutral done
    assert common.styled_status("passed", "", color=True) == ("passed", "passed")


def test_runs_list_columns_stay_aligned_with_a_machine_draft(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every row's cost column starts where the header's does.

    A `machine create` draft's mode cell is wider than the fixed four-column cell.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _run(common._runs_dir(repo), "runny-one-AAAAAA")
    draft = common._runs_dir(repo).parent / "machines" / "drafty-two-BBBBBB"
    draft.mkdir(parents=True)
    (draft / "manifest.json").write_text(json.dumps({"mode": "machine"}), encoding="utf-8")
    (draft / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "machine", "user_task": "draft it"})
        + "\n"
        + json.dumps({"type": "session.stop", "verification": "passed", "reason": "finish_session"})
        + "\n",
        encoding="utf-8",
    )
    assert sessions_list.cmd_list() == 0
    lines = capsys.readouterr().out.splitlines()
    id_col = lines[0].index("  id  ") + 2
    assert lines[1].index("drafty-two-BBBBBB") == id_col
    assert lines[2].index("runny-one-AAAAAA") == id_col


def test_listing_status_label_folds_mode_reason_and_unmerged() -> None:
    """One status cell folds the mode, the reason and the unmerged mark.

    The mode shows when the word does not imply it; the unmerged mark on ended runs only.
    """
    from agent6.viewmodel import format

    assert format.listing_status_label("run", "passed") == "passed"
    assert format.listing_status_label("run", "passed", unmerged=True) == "passed · unmerged"
    assert format.listing_status_label("plan", "planned") == "planned"
    assert format.listing_status_label("plan", "running") == "plan · running"
    assert format.listing_status_label("ask", "answered") == "answered"
    assert format.listing_status_label("machine", "finished") == "machine · finished"
    assert (
        format.listing_status_label(
            "run", "failed", format.StopCode("provider_error"), unmerged=True
        )
        == "failed · provider error · unmerged"
    )
    # A live run's branch is unmerged by definition: no mark.
    assert format.listing_status_label("run", "running", unmerged=True) == "running"


def test_runs_list_marks_an_unmerged_run_and_drops_the_mark_after_merge(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A finished run whose branch holds commits reads `unmerged`.

    A merge or a zero-commit branch drops it.

    Merged means stamp tip == branch tip; zero commits means tip == base.
    """
    import subprocess

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (repo / "a.txt").write_text("a\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "init")
    base = git("rev-parse", "HEAD")
    git("checkout", "-qb", "agent6/unmerged-run-AAAAAA")
    (repo / "b.txt").write_text("b\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "work")
    tip = git("rev-parse", "HEAD")
    git("checkout", "-q", "main")

    runs = common._runs_dir(repo)
    for sid, branch, merged in (
        ("unmerged-run-AAAAAA", "agent6/unmerged-run-AAAAAA", None),
        (
            "merged-run-BBBBBB",
            "agent6/unmerged-run-AAAAAA",
            {"into": "main", "sha": tip, "tip": tip},
        ),
    ):
        d = runs / sid
        d.mkdir(parents=True)
        manifest: dict[str, object] = {
            "version": 0,
            "session_id": sid,
            "mode": "run",
            "user_task": "t",
            "base_sha": base,
            "run_branch": branch,
        }
        if merged:
            manifest["merged"] = merged
        (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (d / "logs.jsonl").write_text(
            json.dumps({"type": "session.start", "mode": "run", "user_task": "t"})
            + "\n"
            + json.dumps(
                {"type": "session.stop", "reason": "finish_session", "verification": "passed"}
            )
            + "\n",
            encoding="utf-8",
        )
    assert sessions_list.cmd_list() == 0
    out = capsys.readouterr().out
    unmerged_row = next(line for line in out.splitlines() if "unmerged-run-AAAAAA" in line)
    merged_row = next(line for line in out.splitlines() if "merged-run-BBBBBB" in line)
    assert "passed · unmerged" in unmerged_row
    assert "unmerged" not in merged_row.replace("unmerged-run", "")
    assert "mode" not in out.splitlines()[0]  # the column folded into status


def test_runs_list_marks_a_branchless_chain_unmerged(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A branch_per_run-off run's hidden chain carries the unmerged mark like a visible branch."""
    import subprocess

    from agent6.vcs.git import merge_ops, ref_read

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (repo / "a.txt").write_text("a\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "init")
    base = git("rev-parse", "HEAD")
    session_id = "branchless-run-AAAAAA"
    (repo / "b.txt").write_text("b\n", encoding="utf-8")
    merge_ops.chain_commit(
        repo,
        "agent6 turn 1: work",
        ref=ref_read.chain_ref_for(session_id),
        fallback_parent=base,
    )

    _run(common._runs_dir(repo), session_id)
    manifest = common._runs_dir(repo) / session_id / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "session_id": session_id,
                "mode": "run",
                "base_sha": base,
                "run_branch": None,
            }
        ),
        encoding="utf-8",
    )

    assert sessions_list.cmd_list() == 0
    row = next(line for line in capsys.readouterr().out.splitlines() if session_id in line)
    assert "passed · unmerged" in row


def test_a_merge_names_the_unmerged_runs_that_changed_the_same_paths(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A merged run names the ended, unmerged runs over its paths; a listing names none.

    A listing flagged every such pair on every read, at one tree diff per unmerged run.
    """
    from agent6.vcs.git import merge_ops, ref_read
    from tests import review_helpers

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (repo / "a.txt").write_text("a\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "init")
    base = git("rev-parse", "HEAD")

    def ended_run(session_id: str, files: dict[str, str], *, block: int = 0) -> None:
        branch = f"agent6/{session_id}"
        for name, body in files.items():
            (repo / name).write_text(body, encoding="utf-8")
        sha = merge_ops.chain_commit(
            repo,
            f"agent6 turn 1: {session_id}",
            ref=ref_read.chain_ref_for(session_id),
            fallback_parent=base,
            also_branch=branch,
        )
        git("checkout", "-q", base)  # the next run starts from the same base, its tree clean
        git("clean", "-fdq")
        d = common._runs_dir(repo) / session_id
        d.mkdir(parents=True)
        manifest = {
            "version": 0,
            "session_id": session_id,
            "mode": "run",
            "user_task": session_id,
            "base_sha": base,
            "base_branch": "main",
            "run_branch": branch,
        }
        (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        rows = [
            review_helpers.START,
            *review_helpers.verify_rows(),
            {"type": "diff.updated", "sha": sha},
            *review_helpers.panel_rows(block=block),
            review_helpers.END,
        ]
        (d / "logs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    git("checkout", "-q", "--detach")
    ended_run("run-one-AAAAAA", {"b.txt": "one\n", "c.txt": "c\n"})
    ended_run("run-two-BBBBBB", {"b.txt": "two\n"}, block=2)
    ended_run("run-far-CCCCCC", {"d.txt": "d\n"})
    assert sessions_list.cmd_list(as_json=True) == 0
    rows = {row["session_id"]: row for row in json.loads(capsys.readouterr().out)}
    assert all("overlaps" not in row for row in rows.values())
    assert rows["run-one-AAAAAA"]["merge_note"] == ""
    assert rows["run-two-BBBBBB"]["open_findings"] == {"block": 2, "warn": 0, "nit": 0}
    assert rows["run-two-BBBBBB"]["merge_note"] == "open findings: 2 block"
    assert sessions_list.cmd_list() == 0
    text = capsys.readouterr().out
    assert re.search(r"passed · unmerged\s+\$0\s+run-one-AAAAAA", text), text
    assert re.search(r"unmerged · open findings: 2 block\s+\$0\s+run-two-BBBBBB", text), text
    assert "same paths" not in text

    # A front-end's confirm states the line before the click; the merge prints the same one.
    same = "unmerged sessions that changed some of the same paths: run-two-BBBBBB (b.txt)"
    run_one = common._runs_dir(repo) / "run-one-AAAAAA"
    assert merge_plan.same_paths_note(repo, run_one) == same
    assert web_model.merge_preview_payload(repo, run_one)["same_paths"] == same
    assert merge_plan.same_paths_note(repo, common._runs_dir(repo) / "run-far-CCCCCC") == ""
    assert entry.main(["sessions", "merge", "run-one-AAAAAA"]) == 0
    merged = capsys.readouterr().out
    assert f"[agent6] {same}\n" in merged, merged
    assert "run-far-CCCCCC" not in merged
    # The last unmerged run over those paths has nobody left to name.
    assert entry.main(["sessions", "merge", "run-far-CCCCCC"]) == 0
    assert "same paths" not in capsys.readouterr().out


@pytest.mark.parametrize("sibling", ["none", "unrelated_rank", "unreadable_dispatch"])
def test_a_merge_note_leaves_out_the_runs_own_ranked_out_attempt(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, sibling: str
) -> None:
    """A run's merge note leaves out the attempt its own ranking left unmerged.

    The note named the run's second-ranked attempt as an unmerged run over the same paths.
    A child whose merge into the run failed holds work the merge will meet, and stays named.
    """
    from agent6 import child_records
    from agent6.sessions import child_dispatch
    from agent6.vcs.git import merge_ops, ref_read
    from tests import review_helpers

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (repo / "b.txt").write_text("base\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "init")
    base = git("rev-parse", "HEAD")
    git("checkout", "-q", "--detach")
    parent = "par-run-AAAAAA"

    def session(session_id: str, tip: str, lineage: dict[str, object] | None) -> pathlib.Path:
        d = common._runs_dir(repo) / session_id
        d.mkdir(parents=True)
        manifest = {
            "version": 0,
            "session_id": session_id,
            "mode": "run",
            "user_task": session_id,
            "base_sha": base,
            "run_branch": f"agent6/{session_id}",
            "parallel": lineage,
        }
        (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        rows = [review_helpers.START, {"type": "diff.updated", "sha": tip}, review_helpers.END]
        (d / "logs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return d

    def child(
        group: int,
        number: int,
        status: child_records.MergeStatus,
        *,
        owner: str = parent,
    ) -> child_dispatch.ChildRecord:
        """Commit a child's b.txt on its own chain and branch, as the parent's import leaves it."""
        session_id = f"{owner}-p{group}-l{number}"
        (repo / "b.txt").write_text(f"{session_id}\n", encoding="utf-8")
        tip = merge_ops.chain_commit(
            repo,
            f"agent6 turn 1: {session_id}",
            ref=ref_read.chain_ref_for(session_id),
            fallback_parent=base,
            also_branch=f"agent6/{session_id}",
        )
        assert tip is not None
        git("checkout", "-q", base)
        session(session_id, tip, {"group": f"{owner}-p{group}", "number": number, "parent": owner})
        end = child_records.ChildEnd("finished", ref=f"agent6/{session_id}", commits=1)
        merge = child_records.ChildMerge(
            status,
            sha=tip if status == "merged" else "",
            conflicts=("b.txt",) if status == "conflict" else (),
        )
        return child_dispatch.ChildRecord(
            session_id=session_id, number=number, task="t", end=end, merge=merge
        )

    def dispatch(
        directory: pathlib.Path,
        group: int,
        policy: child_records.MergePolicy,
        *children: child_dispatch.ChildRecord,
        winner: str = "",
    ) -> None:
        order = tuple(c.session_id for c in children)
        record = child_dispatch.DispatchRecord(
            identity=f"{directory.name}-p{group}",
            source="operator",
            merge_policy=policy,
            owner="execution",
            turn=1,
            base=base,
            children=children,
            ranking=child_dispatch.RankRecord(order=order, winner=winner)
            if policy == "rank"
            else None,
            state="complete",
        )
        child_dispatch.write_record(directory, record, now=0.0)

    first = child(1, 1, "merged")
    ranked_out = child(1, 2, "retained")
    conflicted = child(2, 1, "conflict")
    # The run's chain holds the first-ranked attempt's commit, as a fast-forward merge leaves it.
    assert first.merge is not None
    git("update-ref", ref_read.chain_ref_for(parent), first.merge.sha)
    git("branch", f"agent6/{parent}", first.merge.sha)
    run = session(parent, first.merge.sha, None)
    dispatch(run, 1, "rank", first, ranked_out, winner=first.session_id)
    dispatch(run, 2, "merge", conflicted)

    same = f"unmerged sessions that changed some of the same paths: {conflicted.session_id} (b.txt)"
    if sibling == "unrelated_rank":
        other = session("other-run-AAAAAA", base, None)
        alternative = child(1, 2, "retained", owner=other.name)
        dispatch(other, 1, "rank", alternative)
        note = merge_plan.same_paths_note(repo, run)
        assert f"{alternative.session_id} (b.txt)" in note
        assert f"{conflicted.session_id} (b.txt)" in note and ranked_out.session_id not in note
    else:
        if sibling == "unreadable_dispatch":
            child_dispatch.record_path(run, "broken").write_bytes(b"{\xff")
            same += "\nRank exclusions may be incomplete. Unreadable dispatch records: broken"
        assert merge_plan.same_paths_note(repo, run) == same


def test_a_merge_stamped_on_a_diverged_branch_reads_merged_everywhere(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A merge stamped on a diverged branch reads merged everywhere.

    The operator's own commit on the run branch moves the branch and not the chain.
    """
    import subprocess

    from agent6.vcs.git import merge_ops, ref_read
    from agent6.viewmodel import listing

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (repo / "a.txt").write_text("a\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "init")
    base = git("rev-parse", "HEAD")
    session_id = "diverged-run-AAAAAA"
    branch = f"agent6/{session_id}"
    (repo / "b.txt").write_text("b\n", encoding="utf-8")
    chain = merge_ops.chain_commit(
        repo,
        "agent6 turn 1: work",
        ref=ref_read.chain_ref_for(session_id),
        fallback_parent=base,
        also_branch=branch,
    )
    assert chain is not None
    own = git("commit-tree", f"{chain}^{{tree}}", "-p", chain, "-m", "operator")
    git("update-ref", f"refs/heads/{branch}", own)

    _run(common._runs_dir(repo), session_id)
    session_dir = common._runs_dir(repo) / session_id
    manifest: dict[str, object] = {
        "session_id": session_id,
        "mode": "run",
        "base_sha": base,
        "run_branch": branch,
    }
    (session_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert (
        listing.summarize_session_dir(session_dir, branch_tips=ref_read.run_ref_tips(repo)).unmerged
        is True
    )
    manifest["merged"] = {"into": "main", "sha": own, "tip": own}
    (session_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert (
        listing.summarize_session_dir(session_dir, branch_tips=ref_read.run_ref_tips(repo)).unmerged
        is False
    )

    from agent6.ui.cli import sessions_show

    assert sessions_show._cmd_status(session_id) == 0
    out = capsys.readouterr().out
    assert f"changes:    {branch} (merged into main)" in out
    assert "merge with:" not in out


def test_model_controlled_run_refuses_the_git_surfaces() -> None:
    """A git_control = "model" manifest turns the git surfaces away with one message.

    sessions diff, merge, commits and fork: the record is the model's own commits.
    """
    from agent6.sessions import manifest as sessions_manifest

    agent6_run = sessions_manifest.SessionManifest(mode="run", session_id="x1")
    assert sessions_manifest.model_git_refusal(agent6_run, "sessions") is None
    model_run = sessions_manifest.SessionManifest(mode="run", session_id="x2", git_control="model")
    msg = sessions_manifest.model_git_refusal(model_run, "sessions diff")
    assert msg is not None and "model" in msg and "x2" in msg


def test_the_json_row_carries_the_journal_task(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The `--json` row preserves embedded newlines in the clipped journal task."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    from agent6.sessions import layout as sessions_layout

    task = "fix the parser bug\nsecond line of the task\nthird line"
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id="run-TASK11")
    layout.ensure()
    layout.logs_path.write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": task}) + "\n",
        encoding="utf-8",
    )

    from agent6.ui.cli import entry

    assert entry.main(["sessions", "list", "--json"]) == 0

    (row,) = json.loads(capsys.readouterr().out)
    assert row["task"] == task


def _group(runs: pathlib.Path) -> None:
    """A `run --parallel` group as it lands: the parent's record and two children naming it."""
    _run(runs, "fan")
    (runs / "fan" / "manifest.json").write_text(json.dumps({"mode": "run"}), encoding="utf-8")
    for child in (1, 2):
        _run(runs, f"fan-l{child}", winner=child == 2)
        (runs / f"fan-l{child}" / "manifest.json").write_text(
            json.dumps(
                {
                    "mode": "run",
                    "models": {
                        "driver": {"provider": "openai", "model": f"child-{child}"},
                        "driver_from_flag": True,
                    },
                    "parallel": {"group": "fan", "number": child, "parent": "fan"},
                    "placement": {"rank": 3 - child, "of": 2, "winner": child == 2},
                }
            ),
            encoding="utf-8",
        )


def test_runs_list_folds_a_groups_children_under_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A group is one row with its child count; `--children` indents the children under it.

    The JSON row nests them always.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _group(common._runs_dir(repo))

    assert sessions_list.cmd_list() == 0
    out = capsys.readouterr().out
    assert "fan (2 children)" in out and "fan-l1" not in out
    assert sessions_list.cmd_list(children=True) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "fan " in lines[1] and "(2 children)" not in lines[1]
    first, second = [line for line in lines if "└ " in line]
    assert "└ fan-l1" in first and "└ fan-l2 ★" in second
    assert sessions_list.cmd_list(as_json=True) == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert row["session_id"] == "fan"
    assert [ln["session_id"] for ln in row["children"]] == ["fan-l1", "fan-l2"]
    assert row["children"][1]["winner"] is True
    assert [child["model"] for child in row["children"]] == ["openai/child-1", "openai/child-2"]
    assert all(child["model_from_flag"] is True for child in row["children"])


def test_a_folded_group_shows_its_latest_activity(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A folded group sorts by and shows its group's latest activity.

    The parent's own journal is quiet for the whole group.
    """
    import os

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    runs = common._runs_dir(repo)
    _group(runs)
    _run(runs, "solo")
    old, mid, new = 1_700_000_000, 1_700_003_600, 1_700_007_200
    os.utime(runs / "fan" / "logs.jsonl", (old, old))
    os.utime(runs / "solo" / "logs.jsonl", (mid, mid))
    for child in (1, 2):
        os.utime(runs / f"fan-l{child}" / "logs.jsonl", (new, new))

    assert sessions_list.cmd_list(as_json=True) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["session_id"] for r in rows] == ["fan", "solo"]
    assert rows[0]["group_last_activity"] == new
    assert sessions_list.cmd_list() == 0
    lines = capsys.readouterr().out.splitlines()
    from agent6.viewmodel import format

    assert lines[1].startswith(format.format_when(new)) and "fan (2 children)" in lines[1]


def test_show_names_no_commit_for_a_fork_sitting_on_its_base(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A fork cut before its source's first commit has a branch on the base and nothing to merge."""
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (repo / "a.txt").write_text("a\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "init")
    base = git("rev-parse", "HEAD")
    session_id = "forked-run-AAAAAA"
    branch = f"agent6/{session_id}"
    git("branch", branch, base)
    _run(common._runs_dir(repo), session_id)
    (common._runs_dir(repo) / session_id / "manifest.json").write_text(
        json.dumps(
            {"session_id": session_id, "mode": "run", "base_sha": base, "run_branch": branch}
        ),
        encoding="utf-8",
    )

    from agent6.ui.cli import sessions_show

    assert sessions_show._cmd_status(session_id) == 0
    out = capsys.readouterr().out
    assert "changes:    none (the session made no commit)" in out
    assert "merge with:" not in out


@pytest.mark.parametrize("show", [False, True])
def test_continued_run_keeps_its_label(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *,
    show: bool,
) -> None:
    """Both CLI task lines retain the original task above the latest continuation."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)
    runs = common._runs_dir(tmp_path)
    _run(runs, "original-task")
    d = runs / "original-task"
    (d / "manifest.json").write_text(
        json.dumps({"version": 0, "session_id": d.name, "mode": "run", "user_task": "do more"})
    )
    with (d / "logs.jsonl").open("a") as f:
        f.write(json.dumps({"type": "session.resume", "steer": "do more"}) + "\n")
        f.write(json.dumps({"type": "session.stop", "verification": "passed"}) + "\n")
    assert (sessions_show._cmd_status(d.name) if show else sessions_list.cmd_list()) == 0
    out = capsys.readouterr().out
    assert "continued: do more" in out
    assert "original-task" in out.split("continued:")[0]
    original_line = next(
        line
        for line in out.splitlines()
        if "original-task" in line and not line.startswith("session:")
    )
    continued_line = next(line for line in out.splitlines() if "continued:" in line)
    assert continued_line.index("continued:") == original_line.rindex("original-task")

    assert (
        sessions_show._cmd_status(d.name, as_json=True)
        if show
        else sessions_list.cmd_list(as_json=True)
    ) == 0
    data = json.loads(capsys.readouterr().out)
    payload = data if show else data[0]
    assert payload["task"] == "original-task"
    assert payload["task_line"] == "original-task\ncontinued: do more"


def test_listing_does_not_start_the_run_engine(tmp_path: pathlib.Path) -> None:
    """Cold listing time must not include importing the worker or its providers."""
    import sys

    script = """\
import sys
from agent6.ui.cli import entry
assert entry.cli_main(['sessions', 'list', '--children']) == 0
assert 'agent6.app.execution' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)


@pytest.mark.parametrize("columns", [80, 120, 140])
def test_a_long_cell_leaves_the_task_on_its_line_of_a_terminal(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    columns: int,
) -> None:
    """One missing worktree made the id column 150 characters wide, for every session.

    A queued steer did the same to the status column. An id stays whole: it is typed.
    """
    from agent6.sessions import ipc_steer, process

    monkeypatch.chdir(tmp_path)
    runs = common._runs_dir(tmp_path)
    for sid in ("orphan-badger-BBBBBB", "steered-otter-AAAAAA"):
        _run(runs, sid)
    gone = tmp_path / ("deep" * 20) / "gone"
    (runs / "orphan-badger-BBBBBB" / "manifest.json").write_text(
        json.dumps({"mode": "run", "worktree": str(gone)}), encoding="utf-8"
    )
    steered = runs / "steered-otter-AAAAAA"
    start = {"type": "session.start", "mode": "run", "user_task": "Round the totals of every cart"}
    (steered / "logs.jsonl").write_text(json.dumps(start) + "\n", encoding="utf-8")
    process.write_worker_pid(steered, os.getpid())
    assert ipc_steer.submit_steer(steered, "Then check the tax.\n" + "Mind the rounding. " * 9)
    monkeypatch.setenv("COLUMNS", str(columns))

    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    assert sessions_list.cmd_list() == 0
    shown = [re.sub(r"\x1b\[[0-9;]*m", "", ln) for ln in capsys.readouterr().out.splitlines()]
    head, *rows = shown
    assert len(rows) == 2 and all(len(row) <= columns for row in rows), shown
    for sid, task in (("steered-otter-AAAAAA", "Round the totals"), ("orphan-badger-BBBBBB",) * 2):
        (row,) = [line for line in rows if f" {sid} " in line]
        assert row[head.index("  task") + 2 :].startswith(task[:16]), row
    assert "(worktree not found)" in "\n".join(rows) or columns == 80

    # Off a terminal nothing is cut, and a steer of several lines still makes one row.
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    assert sessions_list.cmd_list() == 0
    _head, *piped = capsys.readouterr().out.splitlines()
    assert len(piped) == 2
    assert any("Then check the tax. Mind the rounding." in row for row in piped)
    # The session's own view says what the missing worktree stops.
    assert sessions_show._cmd_status("orphan-badger-BBBBBB") == 0
    assert f"worktree {gone} not found; resume needs it" in capsys.readouterr().out


def test_long_usage_keeps_the_id_under_its_heading(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    runs = common._runs_dir(tmp_path)
    _run(runs, "metered")
    log = runs / "metered" / "logs.jsonl"
    start, stop = log.read_text().splitlines()
    usage = json.dumps({"type": "budget.update", "plan_observed_points": 2.5, "usd_total": 1.0})
    log.write_text(f"{start}\n{usage}\n{stop}\n")
    assert sessions_list.cmd_list() == 0
    head, row = capsys.readouterr().out.splitlines()
    assert "2.5pt + $1.00" in row
    assert row.index("metered") == head.index("  id  ") + 2
