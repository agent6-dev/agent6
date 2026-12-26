# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The Harness-free child bookkeeping behind `/parallel` dispatch (`harness/parallel/dispatch`)."""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Any

import pytest

from agent6 import budget, budget_usage, child_records, directive, errors, kinds
from agent6.app.parallel import child_results
from agent6.harness.parallel import dispatch as parallel_dispatch
from agent6.harness.parallel import merge as parallel_merge
from agent6.sessions import child_dispatch
from agent6.vcs.git import merge_ops


def _res(
    status: child_records.EndStatus = "finished",
    *,
    error: str = "",
    ref: str = "agent6/child-1",
    commits: int = 1,
    stopped_by: child_records.StoppedBy = "",
) -> child_records.ChildResult:
    spec = child_records.ChildSpec(
        number=1,
        session_id="child-1",
        worktree=pathlib.Path("/nowhere"),
        settings=None,
    )
    return child_records.ChildResult(
        spec=spec,
        session_dir=pathlib.Path("/nowhere"),
        branch="agent6/child-1",
        end=child_records.ChildEnd(
            status, stopped_by=stopped_by, error=error, ref=ref, commits=commits
        ),
    )


def _dispatch(*children: str, ranked: tuple[str, ...] = ()) -> child_dispatch.DispatchRecord:
    return child_dispatch.DispatchRecord(
        identity="p1",
        source="model",
        owner="e",
        turn=1,
        base="a" * 40,
        children=tuple(
            child_dispatch.ChildRecord(session_id=sid, number=n, task="t")
            for n, sid in enumerate(children, 1)
        ),
        ranking=child_dispatch.RankRecord(order=ranked, winner=ranked[0]) if ranked else None,
    )


def test_segment_children_expands_counts_and_models() -> None:
    three = parallel_dispatch.segment_children([directive.Segment(task="t", spec="3")])[0]
    assert [lt.model for lt in three] == [None, None, None]
    children = parallel_dispatch.segment_children([directive.Segment(task="t", spec="m1,m2")])[0]
    assert [lt.model for lt in children] == ["m1", "m2"]
    assert all(lt.task == "t" for lt in children)
    with pytest.raises(directive.DirectiveError):
        parallel_dispatch.segment_children([directive.Segment(task="t", spec="0")])[0]


def test_merge_ref_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A conflicted merge and a GitError each become a merge that is not `merged`."""
    kw: dict[str, Any] = {
        "ref": "refs/agent6/run",
        "fallback_parent": None,
        "identity": None,
        "also_branch": None,
    }
    merges: list[str] = []

    def _conflict(_root: pathlib.Path, work: str, *_a: Any, **_k: Any) -> str | None:
        merges.append(work)
        return None

    monkeypatch.setattr(merge_ops, "chain_merge", _conflict)
    work = "refs/agent6/child-1"
    assert parallel_merge.merge_ref(pathlib.Path("/r"), work, **kw).status == "conflict"
    assert merges == [work]

    def _boom(*_a: Any, **_k: Any) -> str | None:
        raise errors.GitError("fetch failed")

    monkeypatch.setattr(merge_ops, "chain_merge", _boom)
    merge = parallel_merge.merge_ref(pathlib.Path("/r"), work, **kw)
    assert (merge.status, merge.error) == ("failed", "fetch failed")

    def _clean(*_a: Any, **_k: Any) -> str | None:
        return "a" * 40

    monkeypatch.setattr(merge_ops, "chain_merge", _clean)
    assert parallel_merge.merge_ref(pathlib.Path("/r"), work, **kw) == child_records.ChildMerge(
        "merged", sha="a" * 40
    )


def _merge(
    status: child_records.MergeStatus, session_id: str = "child-1", sha: str = ""
) -> child_records.ReturnedChild:
    merged = status in ("merged", "conflict", "failed")
    return child_records.ReturnedChild(
        session_id,
        child_records.ChildEnd(
            "finished", ref=f"agent6/{session_id}" if merged else "", commits=int(merged)
        ),
        child_records.ChildMerge(status, sha=sha, error="boom" if status == "failed" else ""),
    )


@pytest.mark.parametrize("count, total", [(1, "1 child"), (3, "3 children")])
def test_group_and_rank_headers_count_all_children(count: int, total: str) -> None:
    """One ranked child does not make a group of three singular."""
    ids = ("a", "b", "c")[:count]
    record = _dispatch(*ids, ranked=("a",))
    for child in record.children:
        end = child_records.ChildEnd("finished" if child.session_id == "a" else "stopped")
        record = record.with_child(child.model_copy(update={"end": end}))
    group = parallel_merge.summary_text(record, [child.returned for child in record.children])
    rank = parallel_merge.rank_summary(record)
    assert (group.splitlines()[0], rank.splitlines()[0]) == (
        f"[parallel] group p1 complete ({total}):",
        f"1 of {total} ranked:",
    )


def test_summary_text_names_every_outcome() -> None:
    text = parallel_merge.summary_text(
        _dispatch(),
        [
            _merge("merged", "a", sha="abc123def4567"),
            _merge("conflict", "b"),
            _merge("failed", "c"),
            _merge("no_changes", "d"),
        ],
    )
    assert text == (
        "[parallel] group p1 complete (4 children):\n"
        "  - a (agent6/a): merged into parent chain at abc123def456\n"
        "  - b (agent6/b): CONFLICT -- merge conflict; nothing merged. The branch holds its"
        " work (`git merge agent6/b` for the operator); continue without it.\n"
        "  - c (agent6/c): FAILED -- boom; nothing merged.\n"
        "  - d: finished with no changes to merge."
    )


@pytest.mark.parametrize(
    ("commits", "work"),
    [(1, " (1 commit); merge unknown"), (None, "; merge unknown"), (0, " (0 commits)")],
)
def test_retained_notice_names_the_ref_without_claiming_a_merge(
    commits: int | None, work: str
) -> None:
    """The recorded ref says where the work is, not what the model must do next.

    A child that committed nothing read "merge unknown", with nothing to merge.
    """
    retained = child_records.ReturnedChild(
        "one",
        child_records.ChildEnd("finished", ref="refs/agent6/one/head", commits=commits),
        child_records.ChildMerge("retained"),
    )
    notice = parallel_merge.summary_text(_dispatch(), [retained])
    assert notice.splitlines()[1:] == [
        f"  - one: retained on refs/agent6/one/head{work}.",
        "Agent6 made no merge.",
    ]


def test_child_note_wordings() -> None:
    assert (
        parallel_merge.child_note(_merge("merged", sha="abc123def4567"))
        == "child-1 finished; merged into parent chain at abc123def456"
    )
    assert (
        parallel_merge.child_note(_merge("conflict"))
        == "child-1 finished; merge conflict; agent6/child-1 holds its work"
    )
    assert parallel_merge.child_note(_merge("failed")) == "child-1 finished; not merged: boom"
    # A child that left no result: its end's words, and what holds its work if anything does.
    failed = child_records.ChildEnd("failed", error="boom", ref="agent6/child-1", commits=1)
    no_merge = child_records.ChildMerge("no_changes")
    assert (
        parallel_merge.child_note(child_records.ReturnedChild("child-1", failed, no_merge))
        == "child-1 ended; agent6/child-1 not merged: no result (boom)"
    )
    unstarted = child_records.ChildEnd("never_started", error="no clone")
    assert (
        parallel_merge.child_note(child_records.ReturnedChild("child-1", unstarted, no_merge))
        == "child-1 ended; no work imported: never started: no clone"
    )
    unmerged = "child-1 finished with no changes to merge"
    assert parallel_merge.child_note(_merge("no_changes")) == unmerged
    ranked = parallel_merge.child_note(_merge("no_changes"), "rank 2 of 3")
    assert ranked == f"{unmerged} (rank 2 of 3)"


def test_segment_children_carry_the_operator_pins_out_of_band() -> None:
    """Segment children carry the operator pins out of band.

    `/pin` tells the worker an instruction "stays binding for the rest of the run", and a child's
    branch is merged back into the parent's, so a child that never saw the pin could violate a
    standing instruction and have that work merge. A pin folded into the task text is the child's
    manifest user_task, so every listing and the judge's CandidateBrief lead with "PINNED operator
    instructions (verbatim):" instead of the work. Pins ride the ChildTask; the task text stays the
    task.
    """
    children = parallel_dispatch.segment_children(
        [directive.Segment(spec="2", task="refactor the model layer")],
        ["never touch schema files"],
    )[0]
    assert len(children) == 2
    for child in children:
        assert child.task == "refactor the model layer"
        assert child.pins == ("never touch schema files",)

    # No pins: nothing rides along.
    plain = parallel_dispatch.segment_children([directive.Segment(spec="", task="do it")])[0]
    assert plain[0].task == "do it" and plain[0].pins == ()


def test_the_end_notice_gives_the_childs_report_and_the_merge_notice_gives_its_outcome() -> None:
    """The parent gets the child's report at its end and the merge outcome at task completion.

    The parent read only "finished with no changes to merge." for a child sent to find
    something out, and went through the child's transcript for the answer.
    """
    said = "The suite passes as it is.\n3 tests, exit 0."
    ended = dataclasses.replace(_res(ref="", commits=0), report=said)
    assert parallel_merge.end_notice(ended).splitlines() == [
        "[parallel] child child-1 finished.",
        "summary: The suite passes as it is.",
        "  3 tests, exit 0.",
    ]
    stopped = _res("stopped", stopped_by="budget", commits=2)
    assert parallel_merge.end_notice(stopped) == (
        "[parallel] child child-1 stopped at the run's budget, not merged;"
        " agent6/child-1 holds 2 commits; input of its last request: unknown; last ran: unknown."
    )
    assert parallel_merge.end_notice(_res("failed", error="failed", ref="", commits=0)) == (
        "[parallel] child child-1 ended without a result (failed);"
        " no branch (the run made no commit)"
    )
    assert parallel_merge.end_notice(_res("failed", error="boom", stopped_by="parent")) == (
        "[parallel] child child-1 ended without a result, stopped by its parent (boom);"
        " agent6/child-1 holds 1 commit"
    )
    assert parallel_merge.end_notice(_res("never_started", error="no API key", ref="")) == (
        "[parallel] child child-1 ended without a result: never started: no API key"
    )
    text = parallel_merge.summary_text(
        _dispatch(),
        [
            _merge("no_changes", "a"),
            _merge("merged", "b", sha="abc123def4567"),
            _merge("failed", "c"),
        ],
        task_id="0002",
    )
    assert text.splitlines() == [
        "[parallel] group p1 complete (3 children):",
        "  - a: finished with no changes to merge.",
        "  - b (agent6/b): merged into parent chain at abc123def456",
        "  - c (agent6/c): FAILED -- boom; nothing merged.",
        "Task 0002 awaits your mark.",
    ]


def test_started_text_tells_one_child_from_attempts() -> None:
    """The line a dispatch answers with names each child's id, the handle the tools take."""
    assert parallel_merge.started_text(["run-p1-l1"], states=["failed"]).startswith(
        "[parallel] dispatched child run-p1-l1 (failed). "
    )
    assert parallel_merge.started_text(
        ["run-p1-l1", "run-p1-l2"], states=["starting", "queued"]
    ).startswith(
        "[parallel] dispatched 2 attempts at one task: run-p1-l1 (starting), run-p1-l2 (queued). "
    )


def test_an_operators_dispatch_says_who_asked_and_what() -> None:
    """A model that read neither called the operator's task a stray and stopped its children."""
    task = "fix the parser\nand its tests"
    closing = "A notice arrives when the dispatch completes."
    assert parallel_merge.started_text(["A", "B"], states=["queued", "queued"], task=task) == (
        "[parallel] the operator dispatched 2 attempts at one task: A (queued), B (queued)."
        f" {closing}\ntask: fix the parser\n  and its tests"
    )
    assert parallel_merge.started_text(["A"], states=["queued"], task="fix it") == (
        f"[parallel] the operator dispatched child A (queued). {closing}\ntask: fix it"
    )


def test_the_budget_comes_before_the_closing_sentence_and_the_task_after() -> None:
    """One sentence serves every child of the dispatch, the operator's too."""
    left = budget_usage.BudgetAllowance(usd=2.5, tokens=-1, plan_points=1)
    assert parallel_merge.started_text(
        ["A", "B"], states=["starting", "queued"], task="fix it", allowance=left
    ) == (
        "[parallel] the operator dispatched 2 attempts at one task: A (starting), B (queued)."
        " The budget of a started child is what this session had left: max_plan_points 1,"
        " max_usd $2.50. A notice arrives when the dispatch completes.\ntask: fix it"
    )
    for state in ("queued", "never_started"):
        assert "budget" not in parallel_merge.started_text(["A"], states=[state], allowance=left)


def _spent(currency: str) -> str:
    """Return the end sentence of a run whose own meter refused its next call."""
    if currency == "plan":
        tracker = budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=1)
        for used in (29.0, 30.0):
            reading = budget_usage.PlanUsage.single(used, 10080, 2e9)
            tracker.record_plan_preflight("claude", reading)
    elif currency == "overage":
        tracker = budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=0)
        tracker.record_plan_preflight("claude", budget_usage.PlanUsage.single(9.0, 10080, 2e9))
    else:
        tracker = budget.BudgetTracker(max_usd=2.5, max_tokens_fallback=-1, max_plan_points=-1)
        tracker.record(
            route=kinds.ModelRoute("p", "m"),
            input_tokens=1,
            output_tokens=1,
            cache_read_tokens=0,
            cache_write_tokens=0,
            cost_usd=2.75,
        )
    with pytest.raises(budget.BudgetExceededError) as refused:
        tracker.check()
    return f"{refused.value} (at turn 12)"


@pytest.mark.parametrize(
    ("currency", "cap"),
    [
        (
            "plan",
            "the plan moved ~1.0 percentage points >= max_plan_points 1"
            " (claude: account at 30% on its 7-day window) (at turn 12)",
        ),
        (
            "usd",
            "~$2.75 >= $2.50 (includes cache_read/cache_write cost and purchased credits)"
            " (at turn 12)",
        ),
        ("overage", "percent budget is 0: "),
    ],
)
def test_a_child_that_passed_its_own_cap_names_the_cap(
    tmp_path: pathlib.Path, currency: str, cap: str
) -> None:
    """The parent read `budget exhausted` and not which cap, or how high it was."""
    record = tmp_path / "spent"
    sentence = _spent(currency)
    _ended_child(record, reason="budget_exhausted", verification="unverified", summary=sentence)
    spec = child_records.ChildSpec(1, "A", tmp_path / "gone", None)
    res = child_results.recorded_result(
        spec, "", record, child_records.Imported(record), origin=tmp_path
    )
    assert res.end.status == "failed"
    named = f"stopped · budget exhausted: {cap}"
    if currency == "overage":
        # A refusal without those opening words is named whole.
        assert (
            sentence.startswith(cap) and res.end.error == f"stopped · budget exhausted: {sentence}"
        )
        return
    assert res.end.error == named
    held = dataclasses.replace(res.end, ref="agent6/A", commits=3)
    assert parallel_merge.end_notice(dataclasses.replace(res, end=held)) == (
        f"[parallel] child A ended without a result ({named}); agent6/A holds 3 commits"
    )


def test_summary_text_says_a_stopped_child_did_not_merge() -> None:
    """A stopped child's line says what stopped it, that nothing merged, and what holds its work.

    The parent mistook a stop for a request to merge the child's commits.
    """
    idle = child_records.ReturnedChild(
        "a",
        child_records.ChildEnd("stopped", stopped_by="budget"),
        child_records.ChildMerge("no_changes"),
    )
    busy = child_records.ReturnedChild(
        "b",
        child_records.ChildEnd("stopped", stopped_by="parent", ref="agent6/b", commits=3),
        child_records.ChildMerge("retained"),
    )
    text = parallel_merge.summary_text(_dispatch(), [idle, busy])
    assert text.splitlines() == [
        "[parallel] group p1 complete (2 children):",
        "  - a: stopped at the run's budget, not merged; no commit imported;"
        " input of its last request: unknown; last ran: unknown.",
        "  - b: stopped by its parent, not merged; agent6/b holds 3 commits;"
        " input of its last request: unknown; last ran: unknown.",
        "Every child stopped: nothing merged.",
    ]
    merged = _merge("merged", "c", sha="abc123def4567")
    assert parallel_merge.summary_text(_dispatch(), [busy, merged]).endswith(
        "\n  - c (agent6/c): merged into parent chain at abc123def456"
    )
    assert parallel_merge.merge_words(busy) == (
        "stopped by its parent, not merged; agent6/b holds 3 commits;"
        " input of its last request: unknown; last ran: unknown"
    )


def test_summary_hands_a_conflicted_child_to_the_operator() -> None:
    """The summary hands a conflicted child to the operator.

    Git is agent6's in a run and `.git` is read-only in the jail, so the line names the operator and
    tells the model to continue rather than run `git merge` itself.
    """
    text = parallel_merge.summary_text(_dispatch(), [_merge("conflict")])
    assert "(`git merge agent6/child-1` for the operator)" in text
    assert "nothing merged" in text and text.endswith("continue without it.\nNothing merged.")
    assert "resolve" not in text
    conflict = child_records.ChildMerge("conflict", conflicts=("a.py", "b.py"))
    named = dataclasses.replace(_merge("conflict"), merge=conflict)
    assert "CONFLICT -- merge conflict in a.py, b.py; nothing merged." in (
        parallel_merge.summary_text(_dispatch(), [named])
    )


def _ended_child(
    dest: pathlib.Path,
    *,
    reason: str,
    verification: str,
    stopped_by: child_records.StoppedBy = "",
    summary: str = "",
) -> None:
    dest.mkdir()
    (dest / "manifest.json").write_text(json.dumps({"mode": "run", "session_id": dest.name}))
    rows = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {
            "type": "tool.call",
            "name": "finish_session",
            "args_preview": {"summary": "The suite passes: 3 tests, exit 0."},
        },
        {
            "type": "session.stop",
            "reason": reason,
            "verification": verification,
            "stopped_by": stopped_by,
            "summary": summary,
        },
    ]
    (dest / "logs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_a_children_result_carries_its_finish_summary(tmp_path: pathlib.Path) -> None:
    """A child that finished hands its parent the summary it finished with; another end, none."""
    spec = child_records.ChildSpec(number=1, session_id="done", worktree=tmp_path, settings=None)
    done = tmp_path / "done"
    _ended_child(done, reason="finish_session", verification="not_applicable")
    res = child_results.recorded_result(
        spec, "", done, child_records.Imported(done), origin=tmp_path
    )
    assert res.end.status == "finished" and res.report == "The suite passes: 3 tests, exit 0."

    # A stopped child keeps its result and reports why it stopped.
    halted = tmp_path / "halted"
    _ended_child(halted, reason="steer_abort", verification="unverified", stopped_by="budget")
    res = child_results.recorded_result(
        spec,
        "",
        halted,
        child_records.Imported(halted),
        origin=tmp_path,
    )
    assert (res.end.status, res.end.stopped_by, res.end.ref, res.end.commits) == (
        "stopped",
        "budget",
        "",
        0,
    )

    # A child the operator stopped, or a resume found stopped, reads stopped, not finished.
    halted = tmp_path / "direct"
    _ended_child(halted, reason="steer_abort", verification="unverified")
    res = child_results.recorded_result(
        spec, "", halted, child_records.Imported(halted), origin=tmp_path
    )
    assert (res.end.status, res.end.stopped_by) == ("stopped", "")
    assert parallel_merge.end_notice(res).splitlines()[0] == (
        "[parallel] child done stopped, not merged; no commit imported;"
        f" kept clone: {tmp_path};"
        " input of its last request: unknown; last ran: unknown."
    )
    returned = child_records.ReturnedChild("done", res.end, child_records.ChildMerge("no_changes"))
    assert parallel_merge.summary_text(_dispatch(), [returned]).splitlines()[1:] == [
        f"  - done: stopped, not merged; no commit imported; kept clone: {tmp_path};"
        " input of its last request: unknown; last ran: unknown.",
        "Every child stopped: nothing merged.",
    ]

    cut = tmp_path / "cut"
    _ended_child(cut, reason="max_turns", verification="unverified")
    res = child_results.recorded_result(spec, "", cut, child_records.Imported(cut), origin=tmp_path)
    # Its session reads stopped, and its parent holds no result: nothing stopped it from outside.
    assert (res.end.status, res.end.stopped_by, res.end.kept_clone) == ("failed", "", "")
    assert res.report == "" and res.end.words == "no result (stopped · max turns)"
