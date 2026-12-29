# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Every session's children, from lineage and the dispatch records, as the surfaces read them."""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import re
import shutil
import subprocess
import time

import pytest

from agent6 import budget_usage, child_records, credit_usage, kinds, paths, token_usage
from agent6.app.parallel import children as app_children
from agent6.sessions import child_dispatch, completion, process
from agent6.ui.cli import entry, ps_cmd, sessions_children
from agent6.ui.tui import dashboard_children
from agent6.vcs.git import ref_read
from agent6.viewmodel import children as vm_children
from agent6.viewmodel import listing, receipt, transcript_text, wire


def _session(
    state: pathlib.Path,
    session_id: str,
    *,
    parent: str = "",
    number: int = 0,
    group: str = "",
    usd: float = 0.0,
    finished: bool = True,
) -> pathlib.Path:
    d = state / "sessions" / "runs" / session_id
    d.mkdir(parents=True)
    manifest: dict[str, object] = {
        "version": 0,
        "session_id": session_id,
        "mode": "run",
        "user_task": "t",
        "models": {"driver": {"provider": "p", "model": "m"}},
    }
    if parent:
        manifest["parallel"] = {
            "group": group or parent,
            "number": number,
            "parent": parent,
        }
    (d / "manifest.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    rows = [
        {"type": "session.start", "mode": "run", "user_task": "t", "session_id": session_id},
        {"type": "budget.update", "usd_total": usd, "turn": 1},
    ]
    if finished:
        rows.append(
            {"type": "session.stop", "reason": "finish_session", "verification": "unverified"}
        )
    (d / "logs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return d


_Outcome = tuple[child_records.ChildEnd, child_records.ChildMerge | None] | None


def _record(
    identity: str,
    children: list[tuple[str, _Outcome, float | None]],
    *,
    turn: int = 2,
    ranking: child_dispatch.RankRecord | None = None,
) -> child_dispatch.DispatchRecord:
    return child_dispatch.DispatchRecord(
        identity=identity,
        source="model",
        owner="exec-1",
        turn=turn,
        base="a" * 40,
        spec=str(len(children)),
        children=tuple(
            child_dispatch.ChildRecord(
                session_id=sid,
                number=i,
                task="audit",
                model="reviewer" if i == 1 else None,
                end=outcome[0] if outcome else None,
                merge=outcome[1] if outcome else None,
                usage=child_dispatch.UsageRecord(usd=usd) if usd is not None else None,
                settled=usd is not None,
            )
            for i, (sid, outcome, usd) in enumerate(children, start=1)
        ),
        ranking=ranking,
        state="complete",
        message=f"[parallel] group {identity} complete",
        delivered=True,
    )


def _merged(sha: str = "b" * 40) -> _Outcome:
    return (
        child_records.ChildEnd("finished", ref="agent6/x", commits=1),
        child_records.ChildMerge("merged", sha=sha),
    )


_NEVER: _Outcome = (child_records.ChildEnd("never_started"), child_records.ChildMerge("no_changes"))


def _checkpoint(sha: str) -> dict[str, object]:
    return {"type": "diff.updated", "sha": sha * 40, "patch": ""}


def _requested(child: str, sha: str) -> dict[str, object]:
    row = {"type": "parallel.child_merged", "group": "g", "child": child, "ref": "agent6/x"}
    return {**row, "status": "merged" if sha else "conflict", "sha": sha * 40}


def _returned(**children: tuple[str, str] | None) -> dict[str, object]:
    """Return a dispatch's row; each child has its merge's status and commit, or no merge."""
    rows = [
        {"session_id": sid, "end": None, "merge": m and {"status": m[0], "sha": m[1] * 40}}
        for sid, m in children.items()
    ]
    return {"type": "parallel.returned", "group": "g", "children": rows}


@pytest.mark.parametrize(
    ("rows", "tip"),
    [
        ([_returned(kid=("merged", "b"))], "b" * 40),
        ([_requested("kid", "b")], "b" * 40),
        ([_checkpoint("a"), _returned(one=("merged", "b"), two=("merged", "c"))], "c" * 40),
        ([_returned(kid=("merged", "b")), _checkpoint("c")], "c" * 40),
        # A merge recorded again names its old commit.
        ([_requested("kid", "b"), _checkpoint("c"), _returned(kid=("merged", "b"))], "c" * 40),
        (
            [_requested("two", "b"), _returned(one=("merged", "c"), two=("merged", "b"))],
            "c" * 40,
        ),
        (
            [_requested("kid", ""), _returned(kid=("conflict", ""), two=("no_changes", ""))],
            "unknown",
        ),
        ([_returned(reviewer=None)], "unknown"),
    ],
    ids=["returned", "requested", "two", "checkpoint", "again", "earlier", "none", "panel"],
)
def test_a_receipts_source_tip_counts_a_merged_childs_commit(
    tmp_path: pathlib.Path, rows: list[dict[str, object]], tip: str
) -> None:
    """A run whose only work was a merged child read `Source tip: unknown`."""
    parent = _session(tmp_path, "parent", finished=False)
    with (parent / "logs.jsonl").open("a", encoding="utf-8") as log:
        log.writelines(json.dumps(row) + "\n" for row in rows)
    text = receipt.render(receipt.read_receipt(parent, tmp_path))
    assert f"\nSource tip: {tip}\n" in text


@pytest.mark.parametrize(
    ("saved", "shown"),
    [
        ("stale", "dead"),
        ("stale · died launching", "dead · died launching"),
        ("stale · 1 question pending", "dead · 1 question pending"),
        ("stale · 2 answers saved for the resume", "dead · 2 answers saved for the resume"),
        (
            "stale · 2 questions pending · 1 answer saved for the resume",
            "dead · 2 questions pending · 1 answer saved for the resume",
        ),
        ("stale · build cache", "stale · build cache"),
        ("gate stale", "gate stale"),
    ],
)
def test_old_child_status_labels(tmp_path: pathlib.Path, saved: str, shown: str) -> None:
    """Only a failed child's generated worker label changes on read."""
    parent = _session(tmp_path, "parent")
    sid = "parent-p1-l1"
    end = child_records.ChildEnd("failed", error=saved)
    record = _record("parent-p1", [(sid, None, None)])
    path = child_dispatch.record_path(parent, record.identity)
    path.parent.mkdir()
    data = record.model_dump()
    data["children"][0]["end"] = dataclasses.asdict(end)
    original = json.dumps(data).encode()
    path.write_bytes(original)
    (row,) = vm_children.children_of(parent)
    assert row.error == shown
    assert row.end and row.end.words == f"no result ({shown})"
    assert path.read_bytes() == original
    event = {
        "group": "parent-p1",
        "children": [{"session_id": sid, "end": dataclasses.asdict(end)}],
    }
    assert transcript_text.parallel_returned_body(event).endswith(shown)
    activity = {"child": sid, "activity": "failed", "detail": f"no result ({saved})"}
    assert transcript_text.child_activity_body(activity).endswith(f"no result ({shown})")
    activity["activity"] = "finished"
    assert transcript_text.child_activity_body(activity).endswith(f"no result ({saved})")


@pytest.mark.parametrize("surface", ["cli", "tui", "json"])
def test_the_child_keeps_the_requested_selector_and_the_recorded_effort(
    tmp_path: pathlib.Path, surface: str
) -> None:
    parent = _session(tmp_path, "parent")
    sid = "parent-p1-l1"
    directory = _session(tmp_path, sid, parent="parent", number=1, group="parent-p1")
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    source = "providers.p.extra_body.reasoning.effort (configured)"
    manifest["models"]["driver"].update(effort="low", effort_source=source)
    path.write_text(json.dumps(manifest))
    record = _record("parent-p1", [(sid, _merged(), 0.5)])
    child = record.child(sid).model_copy(update={"model": "max:reviewer"})
    child_dispatch.write_record(parent, record.model_copy(update={"children": (child,)}), now=1.0)
    (row,) = vm_children.children_of(parent)
    cli = sessions_children.ChildRow(row, None, None)
    if surface == "json":
        assert cli.as_dict()["route"] == "p/m"
        assert cli.as_dict()["effort"] == f"low from {source}"
        return
    line = cli.lines()[0] if surface == "cli" else dashboard_children.child_cells(row)[-2].plain
    assert "max:reviewer" in line and "p/m" in line
    assert f"effort low from {source}" in line


def test_children_come_from_the_records_in_dispatch_then_child_order(
    tmp_path: pathlib.Path,
) -> None:
    """Two groups: a finished child, one that never launched, a no-change child; each truthful."""
    state = tmp_path / "state"
    parent = _session(state, "run-abc")
    _session(state, "run-abc-p1-l1", parent="run-abc", number=1, group="run-abc-p1", usd=0.5)
    _session(state, "run-abc-p2-l1", parent="run-abc", number=1, group="run-abc-p2", usd=0.25)
    child_dispatch.write_record(
        parent,
        _record("run-abc-p1", [("run-abc-p1-l1", _merged(), 0.5), ("run-abc-p1-l2", _NEVER, None)]),
        now=1.0,
    )
    no_change = (child_records.ChildEnd("finished"), child_records.ChildMerge("no_changes"))
    child_dispatch.write_record(
        parent, _record("run-abc-p2", [("run-abc-p2-l1", no_change, 0.25)], turn=5), now=2.0
    )

    children = vm_children.children_of(parent)
    assert [c.session_id for c in children] == ["run-abc-p1-l1", "run-abc-p1-l2", "run-abc-p2-l1"]
    first, missing, quiet = children
    assert (first.group, first.source, first.number, first.model) == (
        "run-abc-p1",
        "model",
        1,
        "reviewer",
    )
    assert (
        first.launched
        and first.status == "finished"
        and first.merged_into_parent == "run-abc"
        and first.merge == child_records.ChildMerge("merged", sha="b" * 40)
    )
    assert first.end is not None and first.end.ref == "agent6/x"
    assert first.spend_usd == 0.5 and first.settled
    assert first.route == "p/m"
    assert not missing.launched and missing.status == "never started"
    assert missing.end == child_records.ChildEnd("never_started")
    assert missing.error == "" and not missing.settled and missing.spend_usd == 0.0
    assert quiet.merge == child_records.ChildMerge("no_changes") and quiet.spend_usd == 0.25
    dispatches = vm_children.dispatches_of(parent)
    assert [d.identity for d in dispatches] == ["run-abc-p1", "run-abc-p2"]
    assert dispatches[0].state == "complete" and dispatches[1].turn == 5
    assert len(dispatches[0].children) == 2


def test_every_command_lists_the_children_in_dispatch_order(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Three panels printed as 2, 1, 3, since a panel's id is random."""
    monkeypatch.chdir(tmp_path)
    parent = _session(paths.state_dir(tmp_path), "run-abc")
    order = ["run-abc-rf0", "run-abc-ra0", "run-abc-p1", "run-abc-rp1", "run-abc-rc0"]
    for identity, turn in zip(order, (1, 2, 3, 3, 4), strict=True):
        record = _record(identity, [(f"{identity}-l1", _merged(), 0.5)], turn=turn)
        source = "model" if identity == "run-abc-p1" else "panel"
        record = record.model_copy(update={"source": source})
        child_dispatch.write_record(parent, record, now=1.0)
    for unread in ("run-abc-p0", "run-abc-r00"):
        child_dispatch.record_path(parent, unread).write_text("{")
    seen = [d.identity for d in vm_children.dispatches_of(parent)]
    assert seen == [*order, "run-abc-p0", "run-abc-r00"]
    for args in (["list", "--children"], ["show", "run-abc"], ["receipt", "run-abc"]):
        assert entry.main(["sessions", *args]) == 0
        found = re.findall(r"(run-abc-r?\w+)-l1\b", capsys.readouterr().out)
        assert list(dict.fromkeys(found)) == order, args


_FINISHED = child_records.ChildEnd("finished", ref="agent6/root-p1-l1", commits=1)
_STOPPED = child_records.ChildEnd("stopped", ref="agent6/root-p1-l1", commits=1)
_PROVIDER = child_records.ChildEnd("failed", error="failed · provider error")


@pytest.mark.parametrize(
    ("stop", "verify", "end", "merge", "word", "label", "error"),
    [
        (
            "gate_stale",
            "failed",
            _FINISHED,
            "retained",
            "finished",
            "finished · gate stale · retained",
            "",
        ),
        (
            "finish_session",
            "failed",
            _FINISHED,
            "retained",
            "finished",
            "finished · gate red · retained",
            "",
        ),
        (
            "finish_session",
            "unverified",
            _FINISHED,
            "retained",
            "finished",
            "finished · unverified · retained",
            "",
        ),
        (
            "finish_session",
            "passed",
            _FINISHED,
            "conflict",
            "passed",
            "passed · conflict",
            "merge conflict in a.py",
        ),
        (
            "answered",
            None,
            child_records.ChildEnd("finished"),
            "no_changes",
            "answered",
            "answered · no changes",
            "",
        ),
        # A child that left no result shows its end, not a merge of nothing.
        (
            "provider_error",
            None,
            _PROVIDER,
            "no_changes",
            "failed",
            "failed · provider error",
            "failed · provider error",
        ),
        (
            "steer_abort",
            None,
            _STOPPED,
            "retained",
            "stopped",
            "stopped · not merged; retained",
            "",
        ),
        # The cause's phrase stands in for the bare `stopped`.
        (
            "steer_abort",
            None,
            dataclasses.replace(_STOPPED, stopped_by="parent"),
            "retained",
            "stopped",
            "stopped on request · not merged; retained",
            "",
        ),
        (
            "steer_abort",
            None,
            dataclasses.replace(_STOPPED, stopped_by="deadline"),
            "retained",
            "stopped",
            "ended at its deadline · not merged; retained",
            "",
        ),
    ],
)
def test_parent_outcome_does_not_replace_the_childs_gate_or_stop_reason(
    tmp_path: pathlib.Path,
    stop: str,
    verify: str | None,
    end: child_records.ChildEnd,
    merge: child_records.MergeStatus,
    word: str,
    label: str,
    error: str,
) -> None:
    parent = _session(tmp_path, "root")
    child = _session(tmp_path, "root-p1-l1", parent="root", finished=False)
    with (child / "logs.jsonl").open("a") as log:
        log.write(
            json.dumps({"type": "session.stop", "reason": stop, "verification": verify}) + "\n"
        )
    conflicts = ("a.py",) if merge == "conflict" else ()
    outcome = (end, child_records.ChildMerge(merge, conflicts=conflicts))
    child_dispatch.write_record(parent, _record("root-p1", [(child.name, outcome, 0.0)]), now=1)
    (row,) = wire.manifest_header(parent)["children"]
    assert (row["status"], row["merge"]["status"], row["status_label"]) == (word, merge, label)
    assert row["end"]["status"] == end.status and row["error"] == error
    assert label in receipt.render(receipt.read_receipt(parent, tmp_path))


@pytest.mark.parametrize(
    ("stamped", "ref_there", "label"),
    [
        (None, True, "finished · unverified · retained"),
        ("tip", True, "finished · unverified · merged into main"),
        ("tip", False, "finished · unverified · merged into main"),
        ("earlier", True, "finished · unverified · retained"),
    ],
    ids=["unmerged", "merged", "pruned", "committed-past-its-merge"],
)
def test_every_surface_reads_a_retained_childs_later_merge_and_its_ref(
    tmp_path: pathlib.Path, stamped: str | None, ref_there: bool, label: str
) -> None:
    """The label and the ref came from the parent's record alone, which no later merge changes."""
    repo = tmp_path / "repo"
    git = ["git", "-C", str(repo)]
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "work"], check=True)
    tip = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    parent = _session(tmp_path, "root")
    child = _session(tmp_path, "root-p1-l1", parent="root", number=1, group="root-p1")
    ref = f"refs/agent6/{child.name}/head"
    if ref_there:
        subprocess.run([*git, "update-ref", ref, tip], check=True)
    if stamped is not None:
        path = child / "manifest.json"
        merged = {"into": "main", "sha": "0" * 40, "tip": tip if stamped == "tip" else "c" * 40}
        path.write_text(json.dumps({**json.loads(path.read_text()), "merged": merged}))
    end = child_records.ChildEnd("finished", ref=ref, commits=1)
    outcome = (end, child_records.ChildMerge("retained"))
    child_dispatch.write_record(parent, _record("root-p1", [(child.name, outcome, 0.0)]), now=1)

    (web,) = wire.manifest_header(parent, repo=repo)["children"]
    assert web["status_label"] == label and web["end"]["ref"] == (ref if ref_there else "")
    assert web["merge"]["status"] == "retained"
    tips = ref_read.run_ref_tips(repo)
    (row,) = sessions_children.read_children(parent, tips=tips)
    listed = "\n".join(row.lines())
    assert f"  {label}  " in listed and (f"ref: {ref}" in listed) is ref_there
    cells = [cell.plain for cell in dashboard_children.child_cells(row.view)]
    assert label in cells and (ref in cells[-1]) is ref_there
    shown = receipt.render(receipt.read_receipt(parent, repo))
    assert f"{child.name} (reviewer): {label}{f'; ref: {ref}' if ref_there else ''}, $0" in shown
    # Without a snapshot of the refs, the records' word stands.
    (unread,) = vm_children.children_of(parent)
    assert unread.end == end


def _in_worktree(parent: pathlib.Path, worktree: pathlib.Path) -> None:
    """Record that the session works in its own worktree."""
    path = parent / "manifest.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "worktree": str(worktree)}))


@pytest.mark.parametrize("case", ["clone", "repository too", "clone gone", "linked"])
def test_every_surface_names_the_worktree_that_alone_holds_a_childs_ref(
    tmp_path: pathlib.Path, case: str
) -> None:
    """A child of a session in its own clone read `retained`, with no ref and no place.

    The import puts the ref in the clone alone. A linked worktree has the repository's refs, so
    one missing there is gone.
    """
    repo, worktree = tmp_path / "repo", tmp_path / "worktrees" / "root"
    git = ["git", "-C", str(repo)]
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "work"], check=True)
    parent = _session(tmp_path, "root")
    _in_worktree(parent, worktree)
    child = _session(tmp_path, "root-p1-l1", parent="root", number=1, group="root-p1")
    ref = f"refs/agent6/{child.name}/head"
    if case == "linked":
        subprocess.run([*git, "worktree", "add", "-q", "--detach", str(worktree)], check=True)
    else:
        subprocess.run(["git", "clone", "-q", str(repo), str(worktree)], check=True)
        subprocess.run(["git", "-C", str(worktree), "update-ref", ref, "HEAD"], check=True)
    if case == "repository too":
        subprocess.run([*git, "update-ref", ref, "HEAD"], check=True)
    if case == "clone gone":
        shutil.rmtree(worktree)
    outcome = (
        child_records.ChildEnd("finished", ref=ref, commits=1),
        child_records.ChildMerge("retained"),
    )
    child_dispatch.write_record(parent, _record("root-p1", [(child.name, outcome, 0.0)]), now=1)
    label = "finished · unverified · retained"
    if case == "clone":
        label += f" · ref in its parent's worktree {worktree}"
    ref_named = case in ("clone", "repository too")

    (web,) = wire.manifest_header(parent, repo=repo)["children"]
    assert (web["status_label"], web["end"]["ref"]) == (label, ref if ref_named else "")
    (row,) = sessions_children.read_children(parent, tips=ref_read.run_ref_tips(repo))
    listed = "\n".join(row.lines())
    assert f"  {label}  " in listed and (f"ref: {ref}" in listed) is ref_named
    cells = [cell.plain for cell in dashboard_children.child_cells(row.view)]
    assert label in cells and (ref in cells[-1]) is ref_named
    shown = receipt.render(receipt.read_receipt(parent, repo))
    assert f"{child.name} (reviewer): {label}{f'; ref: {ref}' if ref_named else ''}, $0" in shown


_PLACE = " · ref in its parent's worktree "


@pytest.mark.parametrize(
    ("end", "merge", "label", "placed"),
    [
        (child_records.ChildEnd("finished"), None, "finished · unverified", True),
        (
            child_records.ChildEnd("stopped", stopped_by="parent", kept_clone="/clone"),
            child_records.ChildMerge("retained"),
            "stopped on request · not merged; retained; clone kept at child exit: /clone",
            True,
        ),
        (
            child_records.ChildEnd("finished"),
            child_records.ChildMerge("conflict", conflicts=("a.py",)),
            "finished · unverified · conflict",
            True,
        ),
        (
            child_records.ChildEnd("finished"),
            child_records.ChildMerge("merged", sha="b" * 40),
            f"finished · unverified · merged into root's chain at {'b' * 12}",
            False,
        ),
        (
            child_records.ChildEnd("finished"),
            child_records.ChildMerge("no_changes"),
            "finished · unverified · no changes",
            False,
        ),
    ],
    ids=["no merge yet", "stopped", "conflict", "merged", "no changes"],
)
@pytest.mark.parametrize("tips", [{}, None], ids=["refs read", "refs unread"])
def test_only_unmerged_work_names_the_parents_worktree(
    tmp_path: pathlib.Path,
    end: child_records.ChildEnd,
    merge: child_records.ChildMerge | None,
    label: str,
    placed: bool,
    tips: dict[str, str] | None,
) -> None:
    """The parent's chain holds merged work, so its child's row names no ref in the clone.

    A path with a newline is quoted, so the label stays one line.
    """
    parent, worktree = _session(tmp_path, "root"), tmp_path / "work\ntree"
    (worktree / ".git").mkdir(parents=True)
    _in_worktree(parent, worktree)
    child = _session(tmp_path, "root-p1-l1", parent="root", finished=end.status != "stopped")
    if end.status == "stopped":
        with (child / "logs.jsonl").open("a") as log:
            log.write('{"type":"session.stop","reason":"steer_abort"}\n')
    outcome = (dataclasses.replace(end, ref="agent6/root-p1-l1"), merge)
    child_dispatch.write_record(parent, _record("root-p1", [(child.name, outcome, 0.0)]), now=1)

    (row,) = vm_children.children_of(parent, branch_tips=tips)

    assert row.status_label == label + (f"{_PLACE}{json.dumps(str(worktree))}" if placed else "")
    assert row.end is not None and row.end.ref == ("agent6/root-p1-l1" if placed else "")


def test_a_child_merged_by_hand_names_no_ref_in_the_parents_worktree(
    tmp_path: pathlib.Path,
) -> None:
    """`sessions merge` in the worktree stamps a retained child: a branch then holds its work."""
    parent, worktree = _session(tmp_path, "root"), tmp_path / "worktree"
    (worktree / ".git").mkdir(parents=True)
    _in_worktree(parent, worktree)
    child = _session(tmp_path, "root-p1-l1", parent="root")
    path = child / "manifest.json"
    merged = {"into": "main", "sha": "0" * 40, "tip": "c" * 40}
    path.write_text(json.dumps({**json.loads(path.read_text()), "merged": merged}))
    end = child_records.ChildEnd("finished", ref="agent6/root-p1-l1")
    outcome = (end, child_records.ChildMerge("retained"))
    child_dispatch.write_record(parent, _record("root-p1", [(child.name, outcome, 0.0)]), now=1)

    (row,) = vm_children.children_of(parent, branch_tips={})

    assert row.status_label == "finished · unverified · merged into main"
    assert row.end is not None and row.end.ref == ""


@pytest.mark.parametrize("merge", [None, child_records.ChildMerge("no_changes")])
def test_a_reviewer_names_no_ref_in_the_parents_worktree(
    tmp_path: pathlib.Path, merge: child_records.ChildMerge | None
) -> None:
    """Under model-controlled git a reviewer's end names a ref too, and it holds no work."""
    parent, worktree = _session(tmp_path, "root"), tmp_path / "worktree"
    (worktree / ".git").mkdir(parents=True)
    _in_worktree(parent, worktree)
    reviewer = _session(tmp_path, "root-rpanel-l1", parent="root", number=1, group="root-rpanel")
    bucket = tmp_path / "sessions" / "reviewers"
    bucket.mkdir()
    reviewer.rename(bucket / reviewer.name)
    end = child_records.ChildEnd("finished", ref=f"refs/agent6/{reviewer.name}/head")
    record = _record("root-rpanel", [(reviewer.name, (end, merge), 0.0)])
    child_dispatch.write_record(parent, record.model_copy(update={"source": "panel"}), now=1)

    (row,) = vm_children.children_of(parent, branch_tips={})

    assert "worktree" not in row.status_label
    assert row.end is not None and row.end.ref == ""


@pytest.mark.parametrize(
    ("end", "merge", "import_error", "label", "error"),
    [
        (
            child_records.ChildEnd("stopped", stopped_by="parent", kept_clone="/clone"),
            child_records.ChildMerge("retained"),
            "",
            "stopped on request · merged into main; clone kept at child exit: /clone",
            "",
        ),
        (
            child_records.ChildEnd("finished"),
            child_records.ChildMerge("conflict", conflicts=("a.py",)),
            "",
            "finished · unverified · merged into main",
            "",
        ),
        (
            child_records.ChildEnd("finished"),
            child_records.ChildMerge("merged", sha="b" * 40),
            "",
            "finished · unverified · merged into main",
            "",
        ),
        # The stamp is an earlier execution's: this one's work is in the clone, or never began.
        (
            child_records.ChildEnd("finished"),
            child_records.ChildMerge("failed", error="not imported"),
            "fetch failed",
            "finished · unverified · failed",
            "fetch failed",
        ),
        (
            child_records.ChildEnd("never_started", error="no clone"),
            None,
            "",
            "never started",
            "no clone",
        ),
    ],
    ids=["stopped", "conflict", "parent-chain", "not-imported", "never-started"],
)
def test_a_merge_stamp_replaces_what_the_parent_did_with_the_work_it_covers(
    tmp_path: pathlib.Path,
    end: child_records.ChildEnd,
    merge: child_records.ChildMerge | None,
    import_error: str,
    label: str,
    error: str,
) -> None:
    """A conflict merged by hand kept reading `conflict`, with its files."""
    parent = _session(tmp_path, "root")
    child = _session(tmp_path, "root-p1-l1", parent="root", finished=end.status != "stopped")
    if end.status == "stopped":
        with (child / "logs.jsonl").open("a") as log:
            log.write('{"type":"session.stop","reason":"steer_abort"}\n')
    path = child / "manifest.json"
    merged = {"into": "main", "sha": "0" * 40}
    path.write_text(json.dumps({**json.loads(path.read_text()), "merged": merged}))
    record = _record("root-p1", [(child.name, (end, merge), 0.0)])
    stored = record.children[0].model_copy(update={"import_error": import_error})
    child_dispatch.write_record(parent, record.with_child(stored), now=1)
    (row,) = vm_children.children_of(parent, branch_tips={})
    assert (row.status_label, row.error, row.merge) == (label, error, merge)
    assert row.merged_into_parent == ("root" if merge and merge.status == "merged" else "")


def test_a_stopped_child_names_its_clone_before_the_group_settles(tmp_path: pathlib.Path) -> None:
    """A sibling still running hid the clone until the whole group returned."""
    parent = _session(tmp_path, "root")
    child = _session(tmp_path, "root-p1-l1", parent="root", finished=False)
    with (child / "logs.jsonl").open("a") as log:
        log.write('{"type":"session.stop","reason":"steer_abort"}\n')
    record = _record("root-p1", [(child.name, None, None), ("root-p1-l2", None, None)])
    end = child_records.ChildEnd("stopped", kept_clone="/checkout")
    record = record.with_child(record.children[0].model_copy(update={"end": end}))
    child_dispatch.write_record(parent, record.advanced("running"), now=1)
    stopped, _ = wire.manifest_header(parent)["children"]
    assert (
        stopped["status_label"]
        == "stopped · not merged; no commit imported; clone kept at child exit: /checkout"
    )


def test_an_ended_child_whose_usage_is_unknown_reads_unknown(tmp_path: pathlib.Path) -> None:
    """A child cut off in its first model call read the live scan's `$0`, as if it spent nothing."""
    parent = _session(tmp_path, "root")
    cut = _session(tmp_path, "root-p1-l1", parent="root", finished=False)
    idle = _session(tmp_path, "root-p1-l2", parent="root")
    stopped = dataclasses.replace(_STOPPED, stopped_by="parent")
    outcomes: list[tuple[str, _Outcome, float | None]] = [
        (cut.name, (stopped, child_records.ChildMerge("retained")), None),
        (idle.name, (_FINISHED, child_records.ChildMerge("no_changes")), 0.0),
    ]
    child_dispatch.write_record(parent, _record("root-p1", outcomes), now=1)
    rows = wire.manifest_header(parent)["children"]
    spend = {
        r["session_id"]: budget_usage.format_usd(r["spend_usd"], partial=r["usd_partial"])
        for r in rows
    }
    assert spend == {cut.name: "$?", idle.name: "$0"}
    shown = receipt.render(receipt.read_receipt(parent, tmp_path))
    assert "(settled; usage unknown for 1 child)" in shown


def test_an_outranked_attempt_names_its_place_from_the_ranking(tmp_path: pathlib.Path) -> None:
    """The place reads `rank 2 of 2`, from the dispatch's ranking."""
    parent = _session(tmp_path, "root")
    child = _session(tmp_path, "root-p1-l1", parent="root")
    ranking = child_dispatch.RankRecord(order=("root-p1-l2", child.name), winner="root-p1-l2")
    outcome = (_FINISHED, child_records.ChildMerge("retained"))
    record = _record("root-p1", [(child.name, outcome, 0.0)], ranking=ranking)
    child_dispatch.write_record(parent, record, now=1)
    (row,) = wire.manifest_header(parent)["children"]
    assert row["status_label"] == "finished · unverified · retained (rank 2 of 2)"


@pytest.mark.parametrize("usd", [0.5, None])
def test_a_missing_session_does_not_turn_a_failed_merge_into_a_launch_refusal(
    tmp_path: pathlib.Path,
    usd: float | None,
) -> None:
    """A failed merge does not establish the child's exit status, even with unknown usage."""
    parent = _session(tmp_path, "root")
    outcome = (
        child_records.ChildEnd("finished", ref="agent6/root-p1-l1", commits=1),
        child_records.ChildMerge("failed", error="could not lock parent ref"),
    )
    child_dispatch.write_record(parent, _record("root-p1", [("root-p1-l1", outcome, usd)]), now=1)
    (row,) = wire.manifest_header(parent)["children"]
    assert not row["launched"] and row["settled"] is (usd is not None)
    assert row["spend_usd"] == (usd or 0.0)
    assert (row["status"], row["merge"]["status"], row["status_label"]) == (
        "unreported",
        "failed",
        "unreported · failed",
    )
    assert row["error"] == "could not lock parent ref"


@pytest.mark.parametrize(
    "usage",
    [
        child_dispatch.UsageRecord(usd=0, model_tokens=token_usage.ZERO),
        child_dispatch.UsageRecord(usd=0, tokens=8),
        child_dispatch.UsageRecord(usd=0, model_tokens=token_usage.TokenCounts(8, None)),
        child_dispatch.UsageRecord(usd=0, model_tokens=token_usage.TokenCounts(None, 3)),
        child_dispatch.UsageRecord(usd=0, usd_partial=True),
        child_dispatch.UsageRecord(usd=0, credit_readings=(credit_usage.Reading("p", 2, 8),)),
    ],
    ids=[
        "nothing-ran",
        "fallback-tokens",
        "input-tokens",
        "output-tokens",
        "unpriced-call",
        "credit-reading",
    ],
)
def test_a_child_without_an_end_is_never_read_as_never_started(
    tmp_path: pathlib.Path, usage: child_dispatch.UsageRecord
) -> None:
    """Only a recorded end says a child never started; its usage, zero or not, does not."""
    parent = _session(tmp_path, "root")
    record = _record("root-p1", [("root-p1-l1", None, 0.0)])
    child = record.children[0].model_copy(update={"usage": usage})
    child_dispatch.write_record(parent, record.with_child(child), now=1)
    (row,) = vm_children.children_of(parent)
    assert (row.status, row.status_label, row.end, row.merge) == (
        "unreported",
        "unreported",
        None,
        None,
    )
    assert not row.launched and row.settled and row.error == record.message


def test_a_group_without_records_reads_its_children_from_lineage(tmp_path: pathlib.Path) -> None:
    """A group predating dispatch records still shows its children, with no merge to report."""
    state = tmp_path / "state"
    parent = _session(state, "fan")
    _session(state, "fan-l2", parent="fan", number=2, usd=1.0)
    _session(state, "fan-l1", parent="fan", number=1, usd=2.0)
    children = vm_children.children_of(parent)
    assert [c.session_id for c in children] == ["fan-l1", "fan-l2"]
    assert all(
        c.end is None and c.merge is None and c.launched and c.group == "fan" and c.source == ""
        for c in children
    )
    assert [c.spend_usd for c in children] == [2.0, 1.0]
    assert vm_children.dispatches_of(parent) == ()


def test_a_receipt_without_dispatch_records_lists_reviewers_from_lineage(
    tmp_path: pathlib.Path,
) -> None:
    parent = _session(tmp_path, "root")
    child = _session(tmp_path, "old-reviewer", parent="root", number=1, group="old-panel")
    reviewers = parent.parent.parent / "reviewers"
    reviewers.mkdir()
    manifest = child / "manifest.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "mode": "reviewer"}))
    child.rename(reviewers / child.name)
    text = receipt.render(receipt.read_receipt(parent, tmp_path))
    assert "old-panel reviewer 1: old-reviewer" in text


def test_a_session_with_neither_records_nor_children_has_no_children(
    tmp_path: pathlib.Path,
) -> None:
    parent = _session(tmp_path / "state", "alone")
    assert vm_children.children_of(parent) == ()
    assert vm_children.dispatches_of(parent) == ()


def test_an_unreadable_record_is_reported_not_hidden(tmp_path: pathlib.Path) -> None:
    state = tmp_path / "state"
    parent = _session(state, "run-abc")
    child_dispatch.write_record(
        parent, _record("run-abc-p1", [("run-abc-p1-l1", _merged(), 0.5)]), now=1.0
    )
    child_dispatch.record_path(parent, "run-abc-p1").write_text("{broken", encoding="utf-8")
    (view,) = vm_children.dispatches_of(parent)
    assert view.state == "unreadable" and "invalid dispatch record" in view.message
    assert vm_children.children_of(parent) == ()


def test_the_header_carries_children_and_dispatches_for_an_ordinary_parent(
    tmp_path: pathlib.Path,
) -> None:
    """No group stamp is invented: the parent keeps its actions and gains its children."""
    state = tmp_path / "state"
    parent = _session(state, "run-abc")
    _session(state, "run-abc-p1-l1", parent="run-abc", number=1, group="run-abc-p1", usd=0.5)
    child_dispatch.write_record(
        parent, _record("run-abc-p1", [("run-abc-p1-l1", _merged(), 0.5)]), now=1.0
    )
    header = wire.manifest_header(parent)
    assert [row["session_id"] for row in header["children"]] == ["run-abc-p1-l1"]
    (dispatch,) = header["dispatches"]
    assert dispatch["identity"] == "run-abc-p1"
    assert dispatch["children"][0]["merge"]["status"] == "merged"
    assert header["session_actions"]["fork"] is True and header["session_actions"]["merge"] is True
    assert "children" not in wire.manifest_header(_session(state, "alone"))


def test_the_receipt_lists_its_children_and_labels_the_inclusive_spend(
    tmp_path: pathlib.Path,
) -> None:
    state = tmp_path / "state"
    parent = _session(state, "run-abc", usd=3.0)
    _session(state, "run-abc-p1-l1", parent="run-abc", number=1, group="run-abc-p1", usd=0.5)
    child_dispatch.write_record(
        parent,
        _record("run-abc-p1", [("run-abc-p1-l1", _merged(), 0.5), ("run-abc-p1-l2", _NEVER, None)]),
        now=1.0,
    )
    view = receipt.read_receipt(parent, tmp_path)
    assert [c.session_id for c in view.children] == ["run-abc-p1-l1", "run-abc-p1-l2"]
    payload = receipt.as_dict(view)
    assert (
        payload["children"][0]["spend_usd"] == 0.5 and payload["children"][1]["launched"] is False
    )
    text = receipt.render(view)
    assert "Children" in text.splitlines()
    assert (
        "run-abc-p1 attempt 1: run-abc-p1-l1 (reviewer): "
        "finished · unverified · merged into run-abc's chain at bbbbbbbbbbbb, $0.50" in text
    )
    assert "run-abc-p1 attempt 2: run-abc-p1-l2: never started" in text
    assert "spend includes the children's $0.50" in text
    # A session with no children reports its counters but has no roster section.
    alone = receipt.read_receipt(_session(state, "alone"), tmp_path)
    assert alone.children == () and "Children" not in receipt.render(alone).splitlines()


def test_an_unpriced_childs_spend_reads_unknown_on_the_receipt(tmp_path: pathlib.Path) -> None:
    """A settled child whose calls were all unpriced read `$0.0000` on the receipt."""
    state = tmp_path / "state"
    parent = _session(state, "run-abc", usd=0.2)
    _session(state, "run-abc-p1-l1", parent="run-abc", number=1, group="run-abc-p1")
    _session(state, "run-abc-p1-l2", parent="run-abc", number=2, group="run-abc-p1", usd=0.2)
    record = _record(
        "run-abc-p1", [("run-abc-p1-l1", _merged(), 0.0), ("run-abc-p1-l2", _merged(), 0.2)]
    )
    unpriced = record.children[0].model_copy(
        update={"usage": child_dispatch.UsageRecord(usd=0.0, usd_partial=True)}
    )
    child_dispatch.write_record(
        parent, record.model_copy(update={"children": (unpriced, record.children[1])}), now=1.0
    )
    text = receipt.render(receipt.read_receipt(parent, tmp_path))
    assert (
        "run-abc-p1 attempt 1: run-abc-p1-l1 (reviewer): "
        "finished · unverified · merged into run-abc's chain at bbbbbbbbbbbb, $?" in text
    )
    assert (
        "run-abc-p1 attempt 2: run-abc-p1-l2: finished · unverified · "
        "merged into run-abc's chain at bbbbbbbbbbbb, $0.20" in text
    )
    assert "spend includes the children's ~$0.20" in text


def test_a_running_panel_does_not_start_its_later_batches(tmp_path: pathlib.Path) -> None:
    """The whole panel is announced while only the first batch has workers."""
    parent = _session(tmp_path, "root", finished=False)
    process.write_worker_pid(parent, os.getpid())
    first, later = "root-panel-b1-l1", "root-panel-b2-l1"
    record = _record("root-panel", [(first, None, None), (later, None, None)])
    child_dispatch.write_record(
        parent,
        record.model_copy(
            update={"state": "running", "source": "panel", "merge_policy": "record_only"}
        ),
        now=1.0,
    )
    directory = parent.parent.parent / "reviewers" / first
    directory.mkdir(parents=True)
    process.write_worker_pid(directory, os.getpid())
    (directory / "logs.jsonl").write_text(
        '{"type":"approval.prompt","id":"approval-1","prompt":"Setup?","answers":["yes","no"]}\n'
    )
    rows = vm_children.children_of(parent)
    assert [(r.status, r.launched) for r in rows] == [("starting", True), ("not started", False)]


def test_a_reviewer_has_a_child_row_and_its_verdict(tmp_path: pathlib.Path) -> None:
    """A reviewed run read `(2 children)` and listed its passing reviewers as unchanged children."""
    state = tmp_path / "state"
    parent = _session(state, "run-abc", usd=1.0)
    reviewer_id = "run-abc-rpanel-l1"
    runs_dir = _session(state, reviewer_id, parent="run-abc", number=1, group="run-abc-rpanel")
    reviewer_dir = state / "sessions" / "reviewers" / reviewer_id
    reviewer_dir.parent.mkdir()
    runs_dir.rename(reviewer_dir)
    for name in ("manifest.json", "logs.jsonl"):
        text = (reviewer_dir / name).read_text(encoding="utf-8")
        (reviewer_dir / name).write_text(
            text.replace('"mode": "run"', '"mode": "reviewer"'), encoding="utf-8"
        )
    record = _record("run-abc-rpanel", [(reviewer_id, None, 0.25)])
    child_dispatch.write_record(
        parent,
        record.model_copy(update={"source": "panel", "merge_policy": "record_only"}),
        now=1.0,
    )
    summaries = [listing.summarize_session_dir(d) for d in (parent, reviewer_dir)]
    (row,) = listing.nested_rows(summaries)
    assert row.summary.session_id == "run-abc" and row.children == ()
    assert listing.children_of(state, "run-abc") == []
    completion.write_completion(
        reviewer_dir,
        completion.CompletionRecord(
            text='```json\n{"order":["b","a"],"summary":"b covers both cases"}\n```',
            stop_reason="answered",
            output_tokens=10,
            calls=1,
        ),
    )
    (row,) = wire.manifest_header(parent)["children"]
    assert tuple(row["verdict_order"]) == ("b", "a")
    assert row["verdict_summary"] == "b covers both cases"
    # The record still names the reviewer, found in its own bucket, for the panel's surfaces.
    (child,) = vm_children.children_of(parent)
    assert child.source == "panel" and child.launched and child.settled
    # A judge's cut reply ranks nothing, so the row shows no order of it.
    completion.write_completion(
        reviewer_dir,
        completion.CompletionRecord(
            text='{"order":["b","a"],"summary":"b covers both cases"}',
            stop_reason="reply_cut",
            output_tokens=10,
            calls=1,
        ),
    )
    (row,) = wire.manifest_header(parent)["children"]
    assert (tuple(row["verdict_order"]), row["verdict_summary"]) == ((), "")
    text = receipt.render(receipt.read_receipt(parent, tmp_path))
    roster = text.partition("\nChildren\n")[2].partition("\nHow to revert")[0]
    assert f"run-abc-rpanel reviewer 1: {reviewer_id}" in roster
    assert "spend includes the children's $0.25" in roster


def test_the_children_section_names_each_group_and_its_ranking_reviewer(
    tmp_path: pathlib.Path,
) -> None:
    """Attempt numbers restart in each dispatch; the reviewer is not another attempt 1."""
    parent = _session(tmp_path, "root")
    for group in ("root-p1", "root-p2", "root-rp2"):
        record = _record(group, [(f"{group}-l1", None, 0.25)])
        if group == "root-rp2":
            record = record.model_copy(update={"source": "panel", "merge_policy": "record_only"})
        child_dispatch.write_record(parent, record, now=1)
    text = receipt.render(receipt.read_receipt(parent, tmp_path))
    roster = text.partition("\nChildren\n")[2].partition("\nHow to revert")[0]
    assert "root-p1 attempt 1: root-p1-l1" in roster
    assert "root-p2 attempt 1: root-p2-l1" in roster
    assert "root-rp2 reviewer 1: root-rp2-l1" in roster
    assert "spend includes the children's $0.75" in roster


def test_receipt_distinguishes_legacy_child_usage_from_zero(tmp_path: pathlib.Path) -> None:
    """A settled dollar amount in an older record does not prove any token count."""
    parent = _session(tmp_path, "root")
    child_dispatch.write_record(parent, _record("g", [("child", None, 0.25)]), now=1)
    (parent / "logs.jsonl").write_text(
        json.dumps(
            {
                "type": "budget.update",
                "usd_total": 0.25,
                "settled_children": ["child"],
                "input_total": 0,
                "output_total": 0,
            }
        )
        + "\n"
    )
    text = receipt.render(receipt.read_receipt(parent, tmp_path))
    assert "Parent: in=0 out=0" in text
    assert "Children: in=unreported out=unreported" in text
    assert "Total: in=unreported out=unreported" in text


def test_receipt_keeps_settlements_without_the_roster_across_resume(tmp_path: pathlib.Path) -> None:
    """The journal proves the charge even after the child records have gone."""
    parent = _session(tmp_path, "root")
    update = {
        "type": "budget.update",
        "usd_total": 0.25,
        "settled_children": ["old-child"],
        "input_total": 9,
        "output_total": 3,
        "input_settled_children": 27,
        "output_settled_children": 9,
    }
    rows = [
        {"type": "session.start"},
        update,
        update,
        {"type": "session.resume"},
        {**update, "input_settled_children": 0, "output_settled_children": 0},
    ]
    (parent / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    text = receipt.render(receipt.read_receipt(parent, tmp_path))
    assert "Parent: in=18 out=6" in text
    assert "Children: in=27 out=9" in text
    assert "Total: in=45 out=15" in text


def test_the_parent_header_reads_a_live_tool_and_usage_from_the_child(
    tmp_path: pathlib.Path,
) -> None:
    """Unsettled spend and a tool still running come from the child's journal."""
    state = tmp_path / "state"
    parent = _session(state, "root")
    sid = "root-p1-l1"
    child = _session(state, sid, parent="root", finished=False)
    process.write_worker_pid(child, os.getpid())
    start = time.time() - 40
    rows = [
        {"type": "session.start", "user_task": "audit", "ts": start},
        {"type": "budget.update", "input_total": 10, "output_total": 2, "usd_total": 0.2},
        {"type": "tool.call", "name": "read_file", "call_id": 1, "turn": 2},
        {"type": "tool.call", "name": "run_command", "call_id": 2, "turn": 2},
        {"type": "tool.result", "name": "read_file", "call_id": 1},
    ]
    (child / "logs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    rec = _record("root-p1", [(sid, None, None)]).advanced("running")
    child_dispatch.write_record(parent, rec, now=start)
    (row,) = wire.manifest_header(parent)["children"]
    assert row["status"] == "running" and row["spend_usd"] == 0.2
    assert row["turn"] == 2 and row["tokens"] == 12 and row["current_tool"] == "run_command"
    assert 40 <= row["elapsed_s"] < 60
    with (child / "logs.jsonl").open("a") as log:
        log.write(
            json.dumps({"type": "session.stop", "reason": "finish_session", "ts": start + 12})
            + "\n"
        )
    child_dispatch.write_record(parent, rec.advanced("ranking"), now=start + 12)
    (ended,) = vm_children.children_of(parent)
    assert (ended.status, ended.elapsed_s, ended.current_tool) == ("finished", 12, "")


def test_queued_sibling_has_no_process_or_spend(tmp_path: pathlib.Path) -> None:
    parent = _session(tmp_path, "root", finished=False)
    process.write_worker_pid(parent, os.getpid())
    one, two = "root-p1-l1", "root-p1-l2"
    running = _session(tmp_path, one, parent="root", number=1, finished=False)
    record = _record("root-p1", [(one, None, None), (two, None, None)]).advanced("running")
    for child in record.children:
        record = record.with_child(
            child.model_copy(update={"queue_order": child.number, "submitted": child.number == 1})
        )
    child_dispatch.write_record(parent, record, now=1)
    views = vm_children.children_of(parent)
    queued = views[1]
    assert queued.status == queued.status_label == "queued"
    assert not queued.launched and queued.spend_usd is None and queued.tokens is None
    assert dashboard_children.actions_of(queued) == ("stop_child",)
    assert "queued" in [cell.plain for cell in dashboard_children.child_cells(queued)]
    assert "queued" in receipt.children_section(views)[-1]
    assert wire.manifest_header(parent)["children"][1]["status"] == "queued"
    cli = sessions_children.read_children(parent)[1]
    assert cli.as_dict()["spend_usd"] is None and "queued" in cli.lines()[0]
    assert "$" not in str(cli.lines())
    summaries = {d: listing.summarize_session_dir(d) for d in (parent, running)}
    (row,) = listing.nested_rows(summaries.values())
    assert [r.summary.session_id for r in row.children] == [one, two]
    listed = listing.row_json(row, winners=set())["children"][1]
    assert listed["status"] == "queued" and listed["cost_usd"] is None and not listed["usage"]
    live = ps_cmd._Live(
        {
            d: ps_cmd._Row(None, "repo", d.name, "run", "running", "", 10, True, parent=s.parent)
            for d, s in summaries.items()
        },
        summaries,
        [],
    )
    wait = live.nested()[0].children[1]
    assert (wait.id, wait.status, wait.attached, wait.pid) == (two, "queued", False, None)
    (spec,) = app_children._specs_with_siblings(
        parent,
        [child_records.ChildSpec(1, one, tmp_path, None)],
        [child_records.ChildTask("audit", None)],
    )
    assert f"[{two}] queued:" in spec.sibling_notice


@pytest.mark.parametrize(
    ("selector", "settings", "worker", "manifest", "shown"),
    [
        (
            "reviewer",
            kinds.ModelSettings(kinds.ModelRoute("p", "r")),
            False,
            None,
            "p/r (reviewer)",
        ),
        ("reviewer", kinds.ModelSettings(kinds.ModelRoute("p", "r")), True, None, "p/r (reviewer)"),
        (None, None, True, {"provider": "p", "model": "m"}, "p/m"),
        (
            "reviewer",
            kinds.ModelSettings(kinds.ModelRoute("p", "r")),
            True,
            {"provider": "p", "model": "r2", "effort": "high", "effort_source": "launch"},
            "p/r2 (reviewer) effort high from launch",
        ),
    ],
    ids=["submitted", "before-its-manifest", "by-count-in-setup", "by-selector-in-setup"],
)
def test_a_starting_child_shows_the_route_known_so_far(
    tmp_path: pathlib.Path,
    selector: str | None,
    settings: kinds.ModelSettings | None,
    worker: bool,
    manifest: dict[str, str] | None,
    shown: str,
) -> None:
    """A child read `?` for its model while its setup command ran, its manifest already written."""
    parent = _session(tmp_path, "root", finished=False)
    process.write_worker_pid(parent, os.getpid())
    sid = "root-p1-l1"
    record = _record("root-p1", [(sid, None, None)]).advanced("running")
    child = record.children[0].model_copy(
        update={"queue_order": 1, "submitted": True, "model": selector, "settings": settings}
    )
    child_dispatch.write_record(parent, record.with_child(child), now=1)
    if worker:
        directory = parent.parent / sid
        directory.mkdir()
        process.write_worker_pid(directory, os.getpid())
        if manifest is not None:
            models = {"models": {"driver": manifest}, "session_id": sid, "mode": "run"}
            (directory / "manifest.json").write_text(json.dumps(models))
    (row,) = vm_children.children_of(parent)
    assert (row.status, row.launched, row.model_text) == ("starting", worker, shown)
    (listed,) = sessions_children.read_children(parent)
    assert listed.lines()[0].endswith(f"  starting  {shown}")
    assert dashboard_children.child_cells(row)[-2].plain == shown
    (web,) = wire.manifest_header(parent)["children"]
    assert (web["route"], web["effort"]) == (row.route, row.effort)


def test_only_a_live_parent_shadows_its_queued_children(tmp_path: pathlib.Path) -> None:
    """A dead parent's reservations listed "queued" rows that never launch.

    The reservation also hid the continued session's own row, its status and cost.
    """
    parent = _session(tmp_path, "root", finished=False)
    continued, fresh = "root-p1-l1", "root-p1-l2"
    child_dir = _session(tmp_path, continued, parent="root", number=1, usd=0.5)
    record = _record("root-p1", [(continued, None, None), (fresh, None, None)]).advanced("running")
    for child in record.children:
        record = record.with_child(child.model_copy(update={"queue_order": child.number}))
    child_dispatch.write_record(parent, record, now=1)

    def listed() -> list[tuple[str, str, float]]:
        summaries = [listing.summarize_session_dir(d) for d in (parent, child_dir)]
        (row,) = listing.nested_rows(summaries)
        return [(r.summary.session_id, r.summary.status, r.summary.cost_usd) for r in row.children]

    assert listing.summarize_session_dir(parent).status == "dead"
    assert listed() == [(continued, "finished", 0.5)]
    process.write_worker_pid(parent, os.getpid())
    assert listed() == [(continued, "queued", 0), (fresh, "queued", 0)]
