# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A parent and the operator read what a child left that no commit holds."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import threading
from typing import Any

import pytest

from agent6 import child_records, paths
from agent6.app.parallel import child_results, trees
from agent6.config import layer
from agent6.config import model as config_model
from agent6.harness.parallel import merge as parallel_merge
from agent6.sessions import child_dispatch
from agent6.ui.cli import entry
from tests import child_env, launch_env
from tests.unit import test_children_background as background
from tests.unit import test_children_cli as cli

SID = "run-p1-l1"
REF = f"refs/agent6/{SID}/head"
KEPT = f"3 files uncommitted, kept in its end tree for a continuation (steer_child {SID})"


def _end(status: child_records.EndStatus = "finished", **over: Any) -> child_records.ChildEnd:
    fields: dict[str, Any] = {"ref": REF, "commits": 0, "uncommitted_files": 3}
    return child_records.ChildEnd(status, **{**fields, **over})


def _returned(
    end: child_records.ChildEnd, merge: child_records.MergeStatus = "retained"
) -> child_records.ReturnedChild:
    return child_records.ReturnedChild(SID, end, child_records.ChildMerge(merge))


def _record(
    end: child_records.ChildEnd, merge: child_records.MergeStatus = "retained"
) -> child_dispatch.DispatchRecord:
    return child_dispatch.DispatchRecord(
        identity="run-p1",
        source="model",
        owner="e",
        turn=1,
        base="a" * 40,
        children=(
            child_dispatch.ChildRecord(
                session_id=SID,
                number=1,
                task="t",
                end=end,
                merge=child_records.ChildMerge(merge),
            ),
        ),
    )


def _line(returned: child_records.ReturnedChild) -> str:
    """Return the child's line of the notice that completes its dispatch."""
    assert returned.end is not None
    return parallel_merge.summary_text(_record(returned.end), [returned]).splitlines()[1]


def _notice(end: child_records.ChildEnd) -> str:
    spec = child_records.ChildSpec(1, SID, pathlib.Path("/nowhere"), None)
    return parallel_merge.end_notice(
        child_records.ChildResult(spec, pathlib.Path("/nowhere"), "", end)
    )


@pytest.mark.parametrize(
    ("commits", "ref", "words"),
    [
        (0, REF, f"retained on {REF} (0 commits); {KEPT}"),
        (2, REF, f"retained on {REF} (2 commits); {KEPT}; merge unknown"),
        (None, REF, f"retained on {REF}; {KEPT}; merge unknown"),
        (2, f"agent6/{SID}", f"retained on agent6/{SID} (2 commits); {KEPT}"),
    ],
)
def test_a_retained_childs_words_count_the_files_no_commit_holds(
    commits: int | None, ref: str, words: str
) -> None:
    """The parent read `retained on REF (0 commits)` over three edits only the end tree held."""
    returned = _returned(_end(ref=ref, commits=commits))
    assert parallel_merge.merge_words(returned) == words
    assert parallel_merge.child_note(returned) == f"{SID} finished; {words}"
    assert _line(returned) == f"  - {SID}: {words}."


def test_one_file_reads_as_one() -> None:
    words = parallel_merge.merge_words(_returned(_end(uncommitted_files=1)))
    assert "; 1 file uncommitted, kept in its end tree for a continuation" in words


def test_a_finished_childs_notice_says_it_after_what_its_ref_holds() -> None:
    assert _notice(_end()) == f"[parallel] child {SID} finished. {KEPT}."
    assert _notice(_end(commits=2)) == (
        f"[parallel] child {SID} finished. {REF} holds 2 commits. {KEPT}."
    )


def test_a_failed_child_says_it_at_every_place() -> None:
    end = _end("failed", error="stopped · max turns")
    assert _notice(end) == (
        f"[parallel] child {SID} ended without a result (stopped · max turns);"
        f" {REF} holds 0 commits. {KEPT}."
    )
    assert _line(_returned(end)) == (
        f"  - {SID} ({REF}): FAILED -- no result (stopped · max turns); nothing merged. {KEPT}."
    )
    assert parallel_merge.merge_words(_returned(end)) == (
        f"no result (stopped · max turns); {REF} holds 0 commits; {KEPT}"
    )


def test_a_stopped_child_says_it_after_its_kept_clone() -> None:
    end = _end("stopped", stopped_by="parent", commits=2, kept_clone="/clones/child-1")
    words = (
        f"stopped by its parent, not merged; {REF} holds 2 commits; kept clone: /clones/child-1;"
        f" {KEPT}; input of its last request: unknown; last ran: unknown"
    )
    assert _notice(end) == f"[parallel] child {SID} {words}."
    assert _line(_returned(end)) == f"  - {SID}: {words}."
    assert parallel_merge.merge_words(_returned(end)) == words


def test_a_child_with_no_changes_to_merge_says_it() -> None:
    returned = _returned(_end(ref=""), "no_changes")
    assert _line(returned) == f"  - {SID}: finished with no changes to merge; {KEPT}."
    assert parallel_merge.merge_words(returned) == f"no changes to merge; {KEPT}"


@pytest.mark.parametrize(
    ("end", "merge", "what"),
    [
        (_end(), "retained", f"retained on {REF} (0 commits); "),
        (_end(ref=""), "no_changes", "first; "),
        (_end("failed", error="x"), "retained", f"no result (x); {REF} holds 0 commits; "),
    ],
    ids=["retained", "no changes", "failed"],
)
def test_the_operators_summary_of_a_group_names_no_tool(
    end: child_records.ChildEnd, merge: child_records.MergeStatus, what: str
) -> None:
    """A child with uncommitted edits also read `it changed nothing`."""
    line = parallel_merge.rank_summary(_record(end, merge)).splitlines()[1]
    assert line == f"  {SID}: {what}3 files uncommitted, kept in its end tree"


def test_an_end_without_the_field_reads_zero_and_says_nothing() -> None:
    """A dispatch record written before the field still reads."""
    data = json.loads(_record(_end()).model_dump_json())
    del data["children"][0]["end"]["uncommitted_files"]
    (child,) = child_dispatch.DispatchRecord.model_validate(data).children
    assert child.end is not None and child.end.uncommitted_files == 0
    assert parallel_merge.merge_words(child.returned) == f"retained on {REF} (0 commits)"
    assert _notice(child.end) == f"[parallel] child {SID} finished."


def _measured(repo: pathlib.Path, tree: str, *, pinned: bool) -> tuple[pathlib.Path, str]:
    """Write a child's record whose end names the tree, and pin the tree when asked."""
    directory = child_env.create_record(repo, SID, parent="run")
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["base_sha"] = background._git(repo, "rev-parse", "HEAD")
    (directory / "manifest.json").write_text(json.dumps(manifest))
    rows = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "session.stop", "reason": "finish_session", "tree": tree},
    ]
    (directory / "logs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ref = trees.pin(SID, tree)
    if pinned:
        background._git(repo, "update-ref", ref, tree)
    return directory, ref


@pytest.mark.parametrize("pinned", [True, False])
def test_only_a_tree_the_repository_holds_is_counted(tmp_path: pathlib.Path, pinned: bool) -> None:
    """After an import that failed early no ref keeps the tree, so no text names one."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    (repo / "README.md").write_text("changed\n")
    background._git(repo, "add", "-A")
    tree = background._git(repo, "write-tree")
    directory, _ = _measured(repo, tree, pinned=pinned)
    spec = child_records.ChildSpec(1, SID, tmp_path / "gone", None)
    imported = child_records.Imported(directory)
    result = child_results.recorded_result(spec, "", directory, imported, origin=repo)
    assert result.end.uncommitted_files == int(pinned)
    # A clone that holds the only copy of the work is named instead.
    kept = child_results.unimported(
        child_records.Launched(spec, directory, ""), repo, "its work is kept in /clone"
    )
    assert kept.end.uncommitted_files == 0


@pytest.mark.parametrize(
    ("since", "loose"),
    [("imported", False), ("branch gone", False), ("operator committed", False), ("none", True)],
)
def test_the_status_counts_from_the_childs_own_last_commit(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    since: str,
    loose: bool,
) -> None:
    """Neither a deleted branch nor the operator's later commit turns committed work loose."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    monkeypatch.chdir(repo)
    base, branch = background._git(repo, "rev-parse", "HEAD"), f"agent6/{SID}"
    background._git(repo, "checkout", "-qb", branch)
    (repo / "README.md").write_text("the child's\n")
    background._git(repo, "commit", "-qam", "work")
    tip = background._git(repo, "rev-parse", "HEAD")
    directory, ref = _measured(repo, background._git(repo, "write-tree"), pinned=True)
    if since == "operator committed":
        (repo / "README.md").write_text("the operator's\n")
        background._git(repo, "commit", "-qam", "mine")
    background._git(repo, "checkout", "-q", "main")
    if since in ("branch gone", "none"):
        background._git(repo, "branch", "-qD", branch)
    path = directory / "manifest.json"
    manifest = {**json.loads(path.read_text()), "base_sha": base, "run_branch": branch}
    path.write_text(json.dumps(manifest))
    if since != "none":
        start, stop = (directory / "logs.jsonl").read_text().splitlines()
        made = json.dumps({"type": "diff.updated", "sha": tip, "patch": ""})
        (directory / "logs.jsonl").write_text(f"{start}\n{made}\n{stop}\n")
    assert entry.cli_main(["sessions", "show", SID]) == 0
    out = capsys.readouterr().out
    assert ("uncommitted" in out) is loose
    if loose:
        # With no ref the clause stands alone.
        assert f"\nchanges:    1 file uncommitted, kept in its end tree ({ref})\n" in out


# One new file and two changed ones, none of them committed.
_EDITS = ["sh", "-c", "echo x > a.txt; echo x > b.txt; echo x > new.txt"]


@pytest.mark.parametrize("ending", ["finished", "max turns", "stopped", "clean"])
def test_a_parents_model_reads_what_its_real_child_left_uncommitted(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ending: str,
) -> None:
    """Under model-owned git the clone went with the edits, and nothing said that they exist."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    for name in ("a.txt", "b.txt"):
        (repo / name).write_text("base\n")
    background._git(repo, "add", "-A")
    background._git(repo, "commit", "-qm", "files")
    monkeypatch.chdir(repo)
    edited, stopped, listed = threading.Event(), threading.Event(), threading.Event()
    parent: list[dict[str, Any]] = []

    def child_reply(turn: int) -> launch_env.Reply:
        if turn == 0 and ending != "clean":
            return "run_command", {"argv": _EDITS}
        edited.set()
        if ending == "stopped":
            stopped.wait(60)
        if ending in ("max turns", "stopped"):
            return "read_file", {"path": "a.txt"}
        return launch_env.FINISH

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        if "PARENT:" not in cli._first_task(body):
            return child_reply(cli._turn(body))
        parent.append(body)
        (sid,) = cli._started(body) or ("",)
        if not sid:
            return "parallel", {"task": "CHILD: edit"}
        if ending == "stopped" and not stopped.is_set():
            assert edited.wait(60)
            stopped.set()
            return "stop_background", {"id": sid}
        if "complete (1 child(ren))" not in json.dumps(body["messages"]):
            return "read_background", {"id": sid, "wait_s": 60}
        if not listed.is_set():
            listed.set()
            return "read_background", {}
        return [("update_task", {"id": "0002", "status": "passed"}), launch_env.FINISH]

    with launch_env.scripted_provider(reply_for=reply) as (url, _calls):
        cfg = config_model.Config.model_validate(
            {
                "providers": {"p": {"backend": "openai", "base_url": url}},
                "models": {"default": {"model": "p/m"}},
                "git": {"control": "model", "worktree": {"base_dir": str(tmp_path / "clones")}},
                "sandbox": {"isolation": "none", "run_commands": "allow"},
                "harness": {
                    "max_turns": 6,
                    "parallel": {"tool": True},
                    "verify": {"command": []},
                },
                "review": {"when": "never"},
            }
        )
        config = tmp_path / "config.toml"
        config.write_text(layer.materialize(cfg, explicit_leaves=frozenset()))
        entry.cli_main(["--config", str(config), "run", "--auto-approve", "PARENT: hand it over"])

    said = capsys.readouterr()
    (sid,) = cli._started(parent[-1]) or ("",)
    read = json.dumps(parent[-1]["messages"], ensure_ascii=False)
    runs = paths.state_dir(repo) / "sessions" / "runs"
    (record,) = child_dispatch.read_records(runs / sid.removesuffix("-p1-l1"))
    end = record.children[0].end
    assert end is not None, said.out[-2000:] + said.err[-2000:]
    ref = f"refs/agent6/{sid}/head"
    pins = background._git(
        repo, "for-each-ref", "--format=%(refname)", f"refs/agent6/{sid}/trees/"
    ).splitlines()
    assert entry.cli_main(["sessions", "show", sid]) == 0
    row = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("changes:"))
    if ending == "clean":
        assert (end.status, end.uncommitted_files) == ("finished", 0)
        assert "uncommitted, kept" not in read
        assert row == f"changes:    work is on {ref}"
        return
    clause = f"3 files uncommitted, kept in its end tree for a continuation (steer_child {sid})"
    assert (end.uncommitted_files, end.commits) == (3, 0), dataclasses.asdict(end)
    assert background._git(repo, "show", f"{pins[0]}:new.txt") == "x"
    assert row == (
        f"changes:    work is on {ref}; 3 files uncommitted, kept in its end tree ({pins[0]})"
    )
    how = {
        "finished": f"child {sid} finished. {clause}.",
        "max turns": f"child {sid} ended without a result (stopped · max turns);"
        f" {ref} holds 0 commits. {clause}.",
        "stopped": f"child {sid} stopped by its parent, not merged; {ref} holds 0 commits;"
        f" kept clone: {end.kept_clone}; {clause}; input of its last request: ",
    }[ending]
    assert how in read
    group = next(m for m in parent[-1]["messages"] if "complete (1 child(ren))" in cli._text(m))
    assert f"  - {sid}" in cli._text(group) and clause in cli._text(group).split(f"  - {sid}")[1]
    answer = next(m for m in reversed(parent[-1]["messages"]) if m["role"] == "tool")
    (roster,) = json.loads(cli._text(answer))["children"]
    assert roster.startswith(f"[{sid}] ") and clause in roster


_PLAIN = "3 files uncommitted, kept in its end tree"


@pytest.mark.parametrize("steers", [True, False])
def test_the_texts_name_steer_child_only_where_the_model_is_offered_it(steers: bool) -> None:
    """With `harness.parallel.tool = false` the texts told the model of a tool it did not have."""
    kept = KEPT if steers else _PLAIN
    spec = child_records.ChildSpec(1, SID, pathlib.Path("/nowhere"), None)
    failed, stopped = _end("failed", error="boom"), _end("stopped", stopped_by="parent")
    retained = _returned(_end(commits=2))
    # The end notice.
    assert parallel_merge.end_notice(
        child_records.ChildResult(spec, pathlib.Path("/nowhere"), "", _end()), None, steers
    ) == (f"[parallel] child {SID} finished. {kept}.")
    assert kept in parallel_merge.end_notice(
        child_records.ChildResult(spec, pathlib.Path("/nowhere"), "", failed), None, steers
    )
    # The dispatch's summary.
    for returned in (retained, _returned(failed), _returned(stopped)):
        assert returned.end is not None
        text = parallel_merge.summary_text(_record(returned.end), [returned], steers=steers)
        assert kept in text and ("steer_child" in text) is steers
    # The task's note, and the roster's words.
    note = parallel_merge.child_note(retained, steers=steers)
    assert note == f"{SID} finished; retained on {REF} (2 commits); {kept}; merge unknown"
    words = parallel_merge.merge_words(_returned(stopped), steers=steers)
    assert kept in words and ("steer_child" in words) is steers
    roster = parallel_merge.stopped_words(stopped, SID if steers else "")
    assert kept in roster and ("steer_child" in roster) is steers


@pytest.mark.parametrize("steers", [True, False])
def test_the_tasks_note_counts_the_files_of_a_child_that_merged_nothing(steers: bool) -> None:
    """The note of a failed, a stopped and an unchanged child left its uncommitted files out."""
    kept = KEPT if steers else _PLAIN
    failed = _returned(_end("failed", error="boom"))
    stopped = _returned(_end("stopped", stopped_by="parent", commits=2))
    unchanged = _returned(_end(ref=""), "no_changes")
    assert parallel_merge.child_note(failed, steers=steers) == (
        f"{SID} ended; {REF} not merged: no result (boom); {kept}"
    )
    assert parallel_merge.child_note(stopped, steers=steers) == (
        f"{SID} stopped by its parent; not merged; {REF} holds 2 commits; {kept}"
    )
    assert parallel_merge.child_note(unchanged, "rank 2 of 3", steers=steers) == (
        f"{SID} finished with no changes to merge (rank 2 of 3); {kept}"
    )


def test_a_note_without_an_uncommitted_file_reads_as_before() -> None:
    """With nothing left uncommitted the three lines keep today's words."""
    clean = {"uncommitted_files": 0}
    failed = _returned(_end("failed", error="boom", **clean))
    stopped = _returned(_end("stopped", stopped_by="parent", commits=2, **clean))
    merged = _returned(_end(commits=1), "merged")
    assert parallel_merge.child_note(failed) == f"{SID} ended; {REF} not merged: no result (boom)"
    assert parallel_merge.child_note(stopped) == (
        f"{SID} stopped by its parent; not merged; {REF} holds 2 commits"
    )
    assert parallel_merge.child_note(_returned(_end(ref="", **clean), "no_changes")) == (
        f"{SID} finished with no changes to merge"
    )
    # A merged child's line stays as it is.
    assert parallel_merge.child_note(merged) == f"{SID} finished; merged into parent chain at "
