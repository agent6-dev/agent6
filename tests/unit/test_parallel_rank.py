# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Attempts at one task are ranked by reviewer children in the background, or mechanically."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import pathlib
import subprocess
from collections.abc import Sequence
from typing import Any

import pytest

from agent6 import budget, budget_usage, child_records, directive, kinds, paths
from agent6.app import reporter as app_reporter
from agent6.app.parallel import child_results
from agent6.config import model as config_model
from agent6.harness import loop_conversation, loop_state, run_chain
from agent6.harness.parallel import dispatch as parallel_dispatch
from agent6.harness.parallel import merge as parallel_merge
from agent6.harness.parallel import rank as parallel_rank
from agent6.harness.parallel import recovery as parallel_recovery
from agent6.harness.parallel import work as child_work
from agent6.sessions import child_dispatch, completion, event_log
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.vcs.git import ref_read
from agent6.viewmodel import transcript
from tests.acp import v1

ONE, TWO, THREE = "root-p1-l1", "root-p1-l2", "root-p1-l3"
JUDGE = "root-rp1-l1"


def _noop(*_args: object, **_kwargs: object) -> None:
    """Accept any call and do nothing."""


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: pathlib.Path) -> pathlib.Path:
    """A repository whose three attempt branches each rewrite the same file."""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "t")
    (root / "a.txt").write_text("base\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    for child in (1, 2, 3):
        _git(root, "checkout", "-q", "-b", f"agent6/root-p1-l{child}", "main")
        (root / "a.txt").write_text(f"child {child}\n", encoding="utf-8")
        _git(root, "commit", "-qam", f"child {child}")
    _git(root, "checkout", "-q", "main")
    return root


def _brief(
    sid: str,
    verification: kinds.Verification | None = "passed",
    cost: float | child_records.Cost | None = 0.0,
    **kw: Any,
) -> child_records.CandidateBrief:
    kw.setdefault("diff", "")
    return child_records.CandidateBrief(
        session_id=sid,
        task="rewrite a.txt",
        verification=verification,
        cost=child_records.Cost(cost) if isinstance(cost, float) else cost,
        **kw,
    )


def _said(text: str, **kw: Any) -> completion.CompletionRecord:
    return completion.CompletionRecord(
        text=text, stop_reason="answered", output_tokens=1, calls=1, **kw
    )


# ---- the pure half: the mechanical order, a judge's reply, the fold, the winner ------------------


def test_the_mechanical_order_is_verify_pass_first_then_the_cheaper_stable_in_ties() -> None:
    briefs = [
        _brief("failed-cheap", "failed", 0.01),
        _brief("passed-dear", "passed", 0.50),
        _brief("unknown", None, 0.02),
        _brief("passed-cheap", "passed", 0.10),
    ]
    assert parallel_rank.mechanical_ranking(briefs) == (
        "passed-cheap",
        "passed-dear",
        "failed-cheap",
        "unknown",
    )
    tied = [_brief("first"), _brief("second"), _brief("third")]
    assert parallel_rank.mechanical_ranking(tied) == ("first", "second", "third")


def test_a_cost_that_is_unknown_or_a_lower_bound_follows_the_known_costs_in_start_order() -> None:
    """An unknown cost ranked as $0 and a lower bound as exact, ahead of known dearer costs."""
    at_least = child_records.Cost(0.001, lower_bound=True)
    briefs = [
        _brief("unknown", cost=None),
        _brief("at-least", cost=at_least),
        _brief("dear", cost=0.5),
        _brief("failed-unknown", "failed", None),
        _brief("cheap", cost=0.1),
        _brief("failed-cheap", "failed", 0.2),
    ]
    assert parallel_rank.mechanical_ranking(briefs) == (
        "cheap",
        "dear",
        "unknown",
        "at-least",
        "failed-cheap",
        "failed-unknown",
    )


def test_a_judges_reply_is_an_order_of_every_attempt_with_its_reason() -> None:
    """The verdict is JSON with `order` and `summary`; prose or a fence around it is read past."""
    ids = ("a", "b")
    plain = _said('{"order": ["b", "a"], "summary": "b is  tidier\\nand passes"}')
    assert parallel_rank.reply_of("reviewer", plain, ids, max_turns=20) == parallel_rank.JudgeReply(
        "reviewer", ("b", "a"), "b is tidier and passes"
    )
    fenced = _said('I compared them.\n```json\n{"order": ["a", "b"], "summary": "a"}\n```')
    assert parallel_rank.reply_of("reviewer", fenced, ids, max_turns=20).order == ("a", "b")


@pytest.mark.parametrize(
    ("record", "why"),
    [
        (None, "it left no verdict"),
        (_said('{"order": ["a", "ghost"], "summary": "x"}'), "did not name every attempt"),
        (_said('{"order": ["a"], "summary": "x"}'), "did not name every attempt"),
        (_said('{"order": ["a", "a"], "summary": "x"}'), "did not name every attempt"),
        (_said("still reading", asked_for_tools=True), "no verdict within 20 replies"),
        (_said('{"order": ["a", "b"]}', asked_for_tools=True), "no verdict within 20 replies"),
        (
            _said('{"order": ["a", "b"]}').model_copy(update={"stop_reason": "max_turns"}),
            "no verdict within 20 replies",
        ),
        (_said("I prefer the second one."), "unparseable reviewer output"),
        # An integer past 4,300 digits raised ValueError out of the reply parse.
        (_said('{"order": ["a", "b"], "n": ' + "1" * 5000 + "}"), "unparseable reviewer output"),
        (_said('{"order": ' + "[" * 100_000 + "]" * 100_000 + "}"), "unparseable reviewer output"),
        (
            _said("").model_copy(
                update={"stop_reason": "provider_error", "diagnostics": ("boom",)}
            ),
            "boom",
        ),
    ],
)
def test_a_reply_with_no_usable_order_says_why(
    record: completion.CompletionRecord | None, why: str
) -> None:
    reply = parallel_rank.reply_of("reviewer", record, ("a", "b"), max_turns=20)
    assert reply.order is None and why in reply.said


@pytest.mark.parametrize(
    ("stop_reason", "why"),
    [
        (
            "length",
            "output hit the cap mid-answer (stop_reason=length, 900 output tokens);"
            " raise max_tokens or use a model with more output headroom",
        ),
        (
            "model_context_window_exceeded",
            "output hit the end of the context window mid-answer"
            " (stop_reason=model_context_window_exceeded, 900 output tokens);"
            " use a model with a larger context window",
        ),
    ],
)
def test_a_judges_cut_reply_ranks_nothing(
    tmp_path: pathlib.Path, stop_reason: str, why: str
) -> None:
    """An order that closes before the cut ranked the attempts without the judge's reason."""
    record = _said(
        '{"order": ["b", "a"], "summary": "b"}',
        response_stop_reason=stop_reason,
        response_output_tokens=900,
    )
    unranked = parallel_rank.JudgeReply("reviewer", None, why)
    assert parallel_rank.reply_of("reviewer", record, ("a", "b"), max_turns=20) == unranked
    # The session of a cut reply fails, and the judge's record says more than its end does.
    completion.write_completion(tmp_path, record.model_copy(update={"stop_reason": "reply_cut"}))
    read = parallel_rank.read_reply(
        "reviewer", tmp_path, ("a", "b"), max_turns=20, failed="failed · reply cut"
    )
    assert read == unranked
    failed = parallel_rank.reply_of("reviewer", record, ("a", "b"), max_turns=20, error="it died")
    assert (failed.order, failed.said) == (None, "it died")


def test_one_order_ranks_several_are_summed_and_a_tie_goes_to_the_mechanical_order() -> None:
    briefs = [_brief("a", cost=0.3), _brief("b", cost=0.2), _brief("c", cost=0.1)]
    reply = parallel_rank.JudgeReply
    single = parallel_rank.combined(briefs, [reply("reviewer", ("b", "c", "a"), "b reads best")])
    assert (single.order, single.ranked_by, single.rationale, single.fallback) == (
        ("b", "c", "a"),
        "judge",
        "b reads best",
        "",
    )
    summed = parallel_rank.combined(
        briefs, [reply("x", ("a", "b", "c"), "a"), reply("y", ("b", "a", "c"), "b")]
    )
    # a and b tie at one place each: the cheaper, b, is first.
    assert summed.order == ("b", "a", "c")
    assert summed.rationale == "lowest sum of ranks over 2 judges\n  x: a\n  y: b"
    partly = parallel_rank.combined(
        briefs, [reply("x", None, "no verdict within 20 replies"), reply("y", ("a", "b", "c"), "a")]
    )
    assert partly.order == ("a", "b", "c") and partly.ranked_by == "judge"
    assert partly.rationale == "a", "the judges' words are the judges' that ranked"


def test_with_no_usable_order_the_mechanical_order_ranks_and_says_why() -> None:
    briefs = [_brief("a", cost=0.3), _brief("b", cost=0.2)]
    none = parallel_rank.combined(
        briefs, [parallel_rank.JudgeReply("reviewer", None, "no verdict within 20 replies")]
    )
    assert (none.order, none.ranked_by, none.rationale) == (("b", "a"), "mechanical", "")
    assert none.fallback == (
        "no judge gave a usable order (reviewer: no verdict within 20 replies)"
    )
    unasked = parallel_rank.combined(briefs, [], unasked="no judge is configured")
    assert (unasked.order, unasked.fallback) == (("b", "a"), "no judge is configured")


@pytest.mark.parametrize(
    ("gates", "order", "gated", "crowned"),
    [
        (("passed", "failed"), ("a", "b"), (True, True), "a"),
        (("passed", "failed"), ("b", "a"), (True, True), ""),
        (("failed", "failed"), ("a", "b"), (True, True), ""),
        (("unverified", "unverified"), ("a", "b"), (True, True), ""),
        (("unverified", "unverified"), ("a", "b"), (False, False), "a"),
        (("not_applicable", "not_applicable"), ("b", "a"), (True, True), "b"),
        (("failed", "unverified"), ("b", "a"), (False, False), ""),
        # Each attempt's own gate decides: `a` owes no verdict, `b` does.
        (("unverified", "unverified"), ("a", "b"), (False, True), ""),
        (("unverified", "unverified"), ("b", "a"), (False, True), ""),
        (("unverified", "passed"), ("a", "b"), (False, True), ""),
        (("unverified", "passed"), ("b", "a"), (False, True), "b"),
        (("unverified", "not_applicable"), ("a", "b"), (False, True), "a"),
    ],
)
def test_the_winner_is_a_verified_attempt_or_nobody(
    gates: tuple[kinds.Verification, kinds.Verification],
    order: tuple[str, ...],
    gated: tuple[bool, bool],
    crowned: str,
) -> None:
    """A judge's order is model output: it cannot crown a red attempt over a green one."""
    briefs = [
        _brief(sid, gate, gated=own) for sid, gate, own in zip("ab", gates, gated, strict=True)
    ]
    assert parallel_rank.winner(briefs, order) == crowned
    assert parallel_rank.winner(briefs, ()) == ""


@pytest.mark.parametrize("worker_verify", ["never", "finish"])
def test_an_attempt_is_judged_by_the_gate_its_record_holds(
    tmp_path: pathlib.Path, worker_verify: kinds.VerifyWhen
) -> None:
    """The parent's gate judged them all; a result recovered after a restart has no settings."""
    route = kinds.ModelRoute("p", "m")
    recorded = {
        "small": kinds.ModelSettings(route, verify="finish"),
        "quick": kinds.ModelSettings(route),
        "worker": None,
    }
    end = child_records.ChildEnd("finished")
    ended = [
        (
            child_dispatch.ChildRecord(session_id=sid, number=i, task="t", settings=settings),
            child_records.ChildResult(
                child_records.ChildSpec(i, sid, tmp_path, None), tmp_path, "", end
            ),
        )
        for i, (sid, settings) in enumerate(recorded.items(), 1)
    ]
    briefs = parallel_rank.candidates(
        tmp_path, ended, base="", task="t", worker_verify=worker_verify
    )
    assert {brief.session_id: brief.gated for brief in briefs} == {
        "small": True,
        "quick": False,
        "worker": worker_verify == "finish",
    }


def test_a_judges_opening_lists_each_attempt_with_its_verify_result_cost_and_diff() -> None:
    briefs = [
        _brief(
            "run-p1-l1",
            "passed",
            0.0312,
            ref="agent6/run-p1-l1",
            tip="1" * 40,
            summary="rewrote it\nin one pass",
            diff="+one\n",
        ),
        _brief(
            "run-p1-l2", None, 0.5, ref="refs/agent6/run-p1-l2", tip="2" * 40, diff="x" * 70_000
        ),
    ]
    text = parallel_rank.opening(briefs, base="b" * 40)
    assert text.startswith("TASK:\nrewrite a.txt\n\nBASE: bbbbbbbbbbbb (your checkout)\n\n")
    assert (
        "ATTEMPT run-p1-l1\n"
        "branch: origin/agent6/run-p1-l1 at 111111111111\n"
        "verify: passed\n"
        "cost: $0.0312\n"
        "summary: rewrote it\n  in one pass\n"
        "DIFF:\n+one\n"
    ) in text
    # A ref that is no branch is not in a clone by name: the tip alone names it.
    assert (
        "ATTEMPT run-p1-l2\nbranch: 222222222222\nverify: unknown\ncost: $0.5000\nDIFF:\n" in text
    )
    assert text.endswith(
        "\n[diff cut at 60,000 characters; `git diff bbbbbbbbbbbb 222222222222` shows all of it]"
    )
    assert "x" * parallel_rank.DIFF_CAP + "\n[diff cut" in text
    # Runs picked by hand may not share a task or a base: each then gives its own.
    mixed = [_brief("a"), dataclasses.replace(_brief("b"), task="another task")]
    alone = parallel_rank.opening(mixed, base="")
    assert not alone.startswith("TASK:") and "BASE" not in alone
    assert "ATTEMPT b\ntask: another task\nverify: passed" in alone


def test_a_judge_is_a_reviewer_child_with_the_tools_a_reviewer_is_handed() -> None:
    """One contract per judge: the rank prompt, the reply cap, the reviewer's share of the tools."""
    cfg = config_model.Config.model_validate(
        {
            "providers": {"p": {"backend": "openai", "base_url": "http://localhost:1/v1"}},
            "models": {
                "default": {"model": "p/base"},
                "reviewer": {"model": "p/critic", "temperature": 0.2},
            },
            "harness": {"parallel": {"judges": ["2", "p/second", "helper"]}},
        }
    )
    judges = parallel_rank.configured_judges(cfg, log=lambda _m: None)
    assert [(j.selector, j.settings.route.model) for j in judges] == [
        ("reviewer", "critic"),
        ("reviewer", "critic"),
        ("p/second", "second"),
        ("helper", "base"),
    ]
    offered = (
        "apply_edit",
        "finish_session",
        "parallel",
        "read_file",
        "run_command",
        "steer_child",
    )
    tasks = parallel_rank.judge_tasks(
        judges, [_brief("a"), _brief("b")], base="", max_turns=7, tools=offered
    )
    assert [(t.model, t.settings) for t in tasks] == [(j.selector, j.settings) for j in judges]
    contract = tasks[0].contract
    assert contract is not None and contract.review_binding is None
    assert contract.max_turns == 7
    assert tasks[0].settings is not None and tasks[0].settings.temperature == 0.2
    assert contract.allowed_tools == ("read_file", "run_command")
    assert contract.opening == parallel_rank.opening([_brief("a"), _brief("b")], base="")
    assert "ranking attempts at the SAME task" in contract.system
    assert "You have at most 7 replies" in contract.system
    assert '{"order": ["<attempt id>", "..."]' in contract.system
    # The tool list says whether a judge has commands; its prompt names none.
    assert "command" not in contract.system.replace("verify/test command", "")
    quiet = parallel_rank.judge_tasks(judges[:1], [_brief("a")], base="", max_turns=7, tools=())
    assert quiet[0].contract is not None and quiet[0].contract.system == contract.system
    # A host with no model of its own hands down the whole reviewer surface.
    whole = parallel_rank.judge_tasks(judges[:1], [_brief("a")], base="", max_turns=7, tools=None)
    assert whole[0].contract is not None
    assert "run_command" in whole[0].contract.allowed_tools
    assert "apply_edit" not in whole[0].contract.allowed_tools
    # A role with no route, and no judge at all, rank nothing.
    bare = config_model.Config.model_validate({"harness": {"parallel": {"judges": []}}})
    assert parallel_rank.configured_judges(bare, log=lambda _m: None) == ()
    assert parallel_rank.configured_judges(config_model.Config(), log=lambda _m: None) == ()


def test_judge_roster_survives_a_lower_concurrency_limit() -> None:
    """Reducing concurrency keeps every judge."""
    cfg = config_model.Config.model_validate(
        {
            "providers": {"p": {"backend": "openai"}},
            "models": {"default": {"model": "p/base"}},
            "harness": {"parallel": {"judges": ["2", "2"]}},
        }
    )
    parallel = cfg.harness.parallel.model_copy(update={"concurrency": 3})
    narrowed = cfg.model_copy(
        update={"harness": cfg.harness.model_copy(update={"parallel": parallel})}
    )
    assert len(parallel_rank.configured_judges(narrowed, log=lambda _m: None)) == 4


# ---- the dispatcher: judges in the background of the run -----------------------------------------


class _Run:
    """A group spawner over the fixture's branches: attempts end at once, judges when told."""

    def __init__(self, repo: pathlib.Path, state_dir: pathlib.Path) -> None:
        self.repo = repo
        self.state_dir = state_dir
        self.calls: list[tuple[str, list[child_records.ChildTask]]] = []
        self.judges: dict[str, concurrent.futures.Future[child_records.ChildResult]] = {}
        self.stopped: list[str] = []
        self.gates: dict[int, kinds.Verification | None] = {}
        self.stopped_by: dict[int, child_records.StoppedBy] = {}
        self.usage: dict[int, budget_usage.UsageSettlement | None] = {}
        self.tips: dict[int, str] = {}
        self.commits: dict[int, int] = {}

    def __call__(
        self, children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.StartedChild]:
        self.calls.append((group, list(children)))
        started: list[child_records.StartedChild] = []
        for child in children:
            number = child.number
            sid = f"root-{group}-l{number}"
            result: concurrent.futures.Future[child_records.ChildResult] = (
                concurrent.futures.Future()
            )
            if group.startswith("r"):
                self.judges[sid] = result
            else:
                result.set_result(self.attempt(number))
            started.append(child_records.StartedChild(sid, result, lambda sid=sid: self.stop(sid)))
        return started

    def attempt(self, number: int) -> child_records.ChildResult:
        sid = f"root-p1-l{number}"
        branch = f"agent6/{sid}"
        return child_records.ChildResult(
            spec=child_records.ChildSpec(number, sid, pathlib.Path("/nowhere"), None),
            session_dir=sessions_layout.bucket_dir(self.state_dir, "runs") / sid,
            branch=branch,
            end=child_records.ChildEnd(
                "stopped" if number in self.stopped_by else "finished",
                stopped_by=self.stopped_by.get(number, ""),
                ref=branch,
                commits=self.commits.get(number, 1),
            ),
            imported_tip=self.tips.get(number) or _git(self.repo, "rev-parse", branch),
            verification=self.gates.get(number, "passed"),
            usage=self.usage.get(
                number, budget_usage.UsageSettlement(usd=0.25, usd_partial=False, tokens=0)
            ),
            report=f"child {number} finished",
        )

    def judge_ends(self, sid: str, text: str, *, asked_for_tools: bool = False) -> None:
        """End a judge with this last reply, as its session would record it."""
        session_dir = sessions_layout.bucket_dir(self.state_dir, "reviewers") / sid
        session_dir.mkdir(parents=True)
        completion.write_completion(
            session_dir,
            completion.CompletionRecord(
                text=text,
                stop_reason="max_turns" if asked_for_tools else "answered",
                output_tokens=1,
                calls=1,
                session_id=sid,
                asked_for_tools=asked_for_tools,
            ),
        )
        self.judges[sid].set_result(
            child_records.ChildResult(
                spec=child_records.ChildSpec(1, sid, session_dir, None, mode="reviewer"),
                session_dir=session_dir,
                branch="",
                end=child_records.ChildEnd("failed", error="max turns")
                if asked_for_tools
                else child_records.ChildEnd("finished"),
                usage=budget_usage.UsageSettlement(usd=0.1, usd_partial=False, tokens=0),
            )
        )

    def stop(self, sid: str) -> None:
        self.stopped.append(sid)
        if sid in self.judges and not self.judges[sid].done():
            self.judges[sid].set_result(
                child_records.ChildResult(
                    spec=child_records.ChildSpec(1, sid, pathlib.Path("/nowhere"), None),
                    session_dir=pathlib.Path("/nowhere"),
                    branch="",
                    end=child_records.ChildEnd("failed", stopped_by="parent", error="stopped"),
                    usage=budget_usage.UsageSettlement(usd=0.05, usd_partial=False, tokens=0),
                )
            )


def _judge(selector: str = "reviewer") -> parallel_rank.Judge:
    return parallel_rank.Judge(
        selector, kinds.ModelSettings(kinds.ModelRoute("p", "critic")), "reviewer"
    )


def _dispatcher(
    repo: pathlib.Path,
    run: _Run,
    events: list[Any],
    *,
    judges: Sequence[parallel_rank.Judge] = (),
    recorder: child_records.RankRecorder | None = None,
) -> parallel_dispatch.ParallelDispatcher:
    session_dir = sessions_layout.bucket_dir(run.state_dir, "runs") / "root"
    session_dir.mkdir(parents=True, exist_ok=True)
    return parallel_dispatch.ParallelDispatcher(
        chain=run_chain.RunChain(
            repo,
            ref=ref_read.chain_ref_for("root"),
            fallback_parent=_git(repo, "rev-parse", "main"),
        ),
        curator=None,
        concurrency=4,
        child_spawner=run,
        save_snapshot=_noop,
        log=lambda _m: None,
        emit=events.append,
        emit_graph_snapshot=lambda: None,
        session_id="root",
        execution_id="exec-1",
        session_dir=session_dir,
        budget=budget.BudgetTracker(max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1),
        judges=lambda: judges,
        reviewer_turns=20,
        reviewer_tools=lambda: ("read_file", "run_command", "apply_edit"),
        rank_recorder=recorder,
    )


def _start(
    dispatcher: parallel_dispatch.ParallelDispatcher, spec: str = "3"
) -> loop_conversation.Conversation:
    conversation = loop_conversation.Conversation()
    state = loop_state.LoopState(original_task="t", execution_id="exec-1", tool_calls=0)
    dispatcher.dispatch(
        conversation, 1, state, [directive.Segment(spec=spec, task="rewrite a.txt")]
    )
    return conversation


def _records(run: _Run) -> dict[str, child_dispatch.DispatchRecord]:
    session_dir = sessions_layout.bucket_dir(run.state_dir, "runs") / "root"
    return {r.identity: r for r in child_dispatch.read_records(session_dir)}


def test_dispatch_journals_the_work_task_once_but_lists_each_reviewer(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """Two attempts share a task; two reviewers with the same brief each get a line."""
    run = _Run(repo, tmp_path / "state")
    dispatcher = _dispatcher(repo, run, [], judges=(_judge(), _judge()))
    assert dispatcher.session_dir is not None
    sink = event_log.EventSink(dispatcher.session_dir / "logs.jsonl")
    dispatcher.emit = sink.emit
    conversation = _start(dispatcher, "2")
    dispatcher.settle(conversation, 2)

    rows = [json.loads(line) for line in sink.path.read_text().splitlines()]
    work, panel = [row for row in rows if row["type"] == "parallel.dispatched"]
    assert (work["child_count"], work["tasks"]) == (2, ["rewrite a.txt"])
    assert (panel["child_count"], panel["tasks"]) == (2, ["Rank 2 attempts", "Rank 2 attempts"])
    dispatched, reviewers = transcript.fold_transcript([work, panel])
    assert dispatched.body.splitlines() == [
        "dispatched 2 children (group root-p1); children run detached, listed under this session",
        "• rewrite a.txt",
    ]
    assert reviewers.body.splitlines() == [
        "dispatched 2 reviewers (group root-rp1)",
        "• Rank 2 attempts",
        "• Rank 2 attempts",
    ]


def test_a_wait_for_any_child_ends_once_a_tasks_last_judge_has(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """A judge that ended between two waits left the second one waiting for another task's child."""
    run = _Run(repo, tmp_path / "state")
    dispatcher = _dispatcher(repo, run, [], judges=(_judge(),))
    conversation = _start(dispatcher, "2")
    dispatcher.settle(conversation, 2)
    running: concurrent.futures.Future[child_records.ChildResult] = concurrent.futures.Future()

    def one_that_runs(
        children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.StartedChild]:
        return [child_records.StartedChild(f"root-{group}-l1", running)]

    dispatcher.child_spawner = one_that_runs
    _start(dispatcher, "")
    run.judge_ends(JUDGE, json.dumps({"order": [TWO, ONE], "summary": "two"}))

    assert child_work.wait_for(dispatcher, "", 0.3, lambda: False)
    assert dispatcher.settle(conversation, 3), "the task ranks at the boundary after the wait"
    assert not child_work.wait_for(dispatcher, "", 0.3, lambda: False)


def test_judges_share_one_place_and_one_ranking(repo: pathlib.Path, tmp_path: pathlib.Path) -> None:
    run = _Run(repo, tmp_path / "state")
    dispatcher = _dispatcher(repo, run, [], judges=(_judge(), _judge()))
    dispatcher.concurrency = 1
    assert dispatcher.session_dir is not None
    sink = event_log.EventSink(dispatcher.session_dir / "logs.jsonl")
    dispatcher.emit = sink.emit
    conversation = _start(dispatcher, "2")
    assert dispatcher.settle(conversation, 2)
    assert list(run.judges) == [JUDGE]
    first, second = dispatcher.record("root-rp1").children
    assert first.submitted and second.queued and second.limits is None
    rows = [json.loads(line) for line in sink.path.read_text().splitlines()]
    queued = transcript.fold_transcript([r for r in rows if r.get("activity") == "queued"])
    assert [
        frame["params"]["update"]["content"]["text"]
        for item in queued
        for frame in v1.updates_for(item, acp_session_id="editor")
    ] == [f"[agent6] child {second.session_id} queued\n"]
    run.judge_ends(JUDGE, json.dumps({"order": [TWO, ONE], "summary": "two"}))
    dispatcher.settle(conversation, 3)
    assert dispatcher.running() == 1 and dispatcher.record("root-p1").ranking is None
    run.judge_ends(second.session_id, json.dumps({"order": [TWO, ONE], "summary": "two"}))
    assert dispatcher.settle(conversation, 4)
    rank = dispatcher.record("root-p1").ranking
    assert rank and rank.winner == TWO and rank.ranked_by == "judge"
    assert not dispatcher.open and len(run.calls) == 4


def test_attempts_are_ranked_by_a_reviewer_in_the_background_and_merge_after_it_ends(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """The judges start when the attempts have ended; the task merges a boundary after they end.

    The ranking was one model call made inside the merge, with no tools, and the parent's
    turn waited for it.
    """
    run = _Run(repo, tmp_path / "state")
    events: list[Any] = []
    recorded: list[tuple[list[str], child_records.Ranking, str]] = []

    def recorder(
        candidates: Sequence[child_records.CandidateBrief],
        results: Sequence[child_records.ChildResult],
        ranking: child_records.Ranking,
        *,
        group: str,
    ) -> None:
        del results
        recorded.append(([c.session_id for c in candidates], ranking, group))

    dispatcher = _dispatcher(repo, run, events, judges=(_judge(),), recorder=recorder)
    conversation = _start(dispatcher)

    assert dispatcher.settle(conversation, 2), "the attempts' ends are told"

    # The judges are reviewer children of the run, cut at the attempts' base, in a group of theirs.
    (attempts, (group, (judge,))) = run.calls
    assert (attempts[0], group) == ("p1", "rp1")
    assert judge.contract is not None and judge.contract.allowed_tools == (
        "read_file",
        "run_command",
    )
    assert judge.limits is not None and judge.limits.max_turns == 20
    for sid in (ONE, TWO, THREE):
        assert f"ATTEMPT {sid}\nbranch: origin/agent6/{sid} at " in judge.contract.opening
    assert "+child 2" in judge.contract.opening and "verify: passed" in judge.contract.opening
    # Meanwhile nothing has merged, the task reads as being ranked, and it holds the end.
    records = _records(run)
    assert (records["root-p1"].state, records["root-p1"].ranking) == ("ranking", None)
    assert (records["root-rp1"].source, records["root-rp1"].delivered) == ("panel", True)
    roster = child_work.roster(dispatcher)
    assert [(line.id, line.state, line.running) for line in roster] == [
        (sid, "being ranked", True) for sid in (ONE, TWO, THREE)
    ]
    assert child_work.unmerged(dispatcher) == tuple(
        (sid, "being ranked") for sid in (ONE, TWO, THREE)
    )
    assert dispatcher.running() == 1 and ref_read.chain_tip(repo, "refs/agent6/root") is None
    assert not dispatcher.settle(conversation, 3), "a boundary while the judge runs changes nothing"
    assert len(run.calls) == 2, "the judges are started once"

    run.judge_ends(JUDGE, json.dumps({"order": [TWO, THREE, ONE], "summary": "two is tidier"}))
    assert dispatcher.settle(conversation, 4)

    record = dispatcher.record("root-p1")
    assert [(c.session_id, c.merge and c.merge.status) for c in record.children] == [
        (ONE, "retained"),
        (TWO, "merged"),
        (THREE, "retained"),
    ]
    assert [record.place(sid) for sid in (ONE, TWO, THREE)] == [
        "rank 3 of 3",
        "rank 1 of 3",
        "rank 2 of 3",
    ]
    assert (repo / "a.txt").read_text(encoding="utf-8") == "child 2\n"
    records = _records(run)
    assert records["root-p1"].ranking == child_dispatch.RankRecord(
        order=(TWO, THREE, ONE), ranked_by="judge", rationale="two is tidier", winner=TWO
    )
    assert (records["root-rp1"].state, records["root-rp1"].children[0].settled) == (
        "complete",
        True,
    )
    said = json.dumps(conversation.to_wire())
    assert "\\nRanked by the judges: two is tidier</harness>" in said
    assert "root-rp1" not in said, "a judge's own record is never a notice"
    assert dispatcher.open == {} and dispatcher.running() == 0
    # The judge's spend is the run's: three attempts and one reviewer.
    assert dispatcher.budget is not None
    assert dispatcher.budget.estimate_usd()[0] == pytest.approx(0.85)
    ((briefed, ranking, group),) = recorded
    assert (briefed, group) == ([ONE, TWO, THREE], "root-p1")
    assert (ranking.winner, ranking.judge_cost_usd, ranking.judge_cost_partial) == (TWO, 0.1, False)


def test_a_judge_with_no_usable_order_leaves_the_mechanical_order_and_the_notice_says_so(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """A judge that spends its last reply on a tool call ranks nothing: verify, then cost."""
    run = _Run(repo, tmp_path / "state")
    run.gates = {1: "failed"}
    dispatcher = _dispatcher(repo, run, [], judges=(_judge(),))
    conversation = _start(dispatcher)
    dispatcher.settle(conversation, 2)
    run.judge_ends(JUDGE, json.dumps({"order": [THREE, TWO, ONE]}), asked_for_tools=True)

    assert dispatcher.settle(conversation, 3)

    ranking = _records(run)["root-p1"].ranking
    assert ranking is not None
    assert (ranking.order, ranking.ranked_by, ranking.winner) == (
        (TWO, THREE, ONE),
        "mechanical",
        TWO,
    )
    assert ranking.fallback == (
        "no judge gave a usable order (reviewer: no verdict within 20 replies)"
    )
    assert (
        "\\nRanked by verify result, then cost: no judge gave a usable order (reviewer: no verdict"
        " within 20 replies).</harness>"
    ) in json.dumps(conversation.to_wire())
    assert (repo / "a.txt").read_text(encoding="utf-8") == "child 2\n"


def test_without_a_judge_or_with_one_candidate_the_mechanical_order_ranks_at_once(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """No reviewer is started where there is nothing for one to decide."""
    run = _Run(repo, tmp_path / "state")
    dispatcher = _dispatcher(repo, run, [])
    conversation = _start(dispatcher, "2")

    assert dispatcher.settle(conversation, 2)

    assert [group for group, _children in run.calls] == ["p1"]
    ranking = _records(run)["root-p1"].ranking
    assert ranking is not None
    assert (ranking.order, ranking.fallback) == ((ONE, TWO), "no judge is configured")
    assert "Ranked by verify result, then cost: no judge is configured." in json.dumps(
        conversation.to_wire()
    )

    alone = _Run(repo, tmp_path / "other")
    alone.stopped_by = {2: "parent", 3: ""}
    judged = _dispatcher(repo, alone, [], judges=(_judge(),))
    judged.chain = run_chain.RunChain(
        repo, ref="refs/agent6/other", fallback_parent=_git(repo, "rev-parse", "main")
    )
    conversation = _start(judged)
    assert judged.settle(conversation, 2)
    assert [group for group, _children in alone.calls] == ["p1"], "one candidate needs no judge"
    ranking = _records(alone)["root-p1"].ranking
    assert ranking is not None and (ranking.order, ranking.fallback) == ((ONE,), "one candidate")


def test_an_outranked_attempt_with_no_commits_reads_as_an_end_with_its_place(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """The notice printed the place as the way it ended: `3 of 3 with no changes to merge`."""
    # The import counts 0 only for a tip at the base: the third branch holds no commit of its own.
    _git(repo, "branch", "-f", f"agent6/{THREE}", "main")
    run = _Run(repo, tmp_path / "state")
    run.commits = {3: 0}
    dispatcher = _dispatcher(repo, run, [])
    conversation = _start(dispatcher)
    assert dispatcher.settle(conversation, 2)
    record = _records(run)["root-p1"]
    assert record.ranking is not None and record.ranking.order == (ONE, TWO, THREE)
    (third,) = [c for c in record.children if c.session_id == THREE]
    assert third.merge == child_records.ChildMerge("no_changes")
    wire = json.dumps(conversation.to_wire())
    assert f"{THREE}: finished with no changes to merge (rank 3 of 3)." in wire
    assert "3 of 3 with no changes" not in wire


def test_an_unknown_or_lower_bound_cost_follows_the_known_costs_and_the_judge_reads_it(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """A missing usage record ranked as $0 and a lower bound as exact, so either ranked first.

    The judge read `cost: $0.0000` for both, and `DIFF: none` for a diff git could not read.
    """
    run = _Run(repo, tmp_path / "state")
    run.usage = {1: None, 2: budget_usage.UsageSettlement(usd=0.001, usd_partial=True, tokens=0)}
    dispatcher = _dispatcher(repo, run, [])
    assert dispatcher.settle(_start(dispatcher), 2)
    ranking = _records(run)["root-p1"].ranking
    assert ranking is not None and ranking.order == (THREE, ONE, TWO)

    judged = _Run(repo, tmp_path / "judged")
    judged.usage = run.usage
    judged.tips = {3: "0" * 40}
    with_judge = _dispatcher(repo, judged, [], judges=(_judge(),))
    with_judge.settle(_start(with_judge), 2)
    (_attempts, (_group, (judge,))) = judged.calls
    assert judge.contract is not None
    opening = judge.contract.opening
    assert f"ATTEMPT {ONE}\nbranch: origin/agent6/{ONE} at " in opening
    assert "verify: passed\ncost: unknown\n" in opening
    assert "verify: passed\ncost: at least $0.0010\n" in opening
    assert "verify: passed\ncost: $0.2500\n" in opening
    assert "DIFF: could not be read: git diff failed (exit 128);" in opening
    assert "DIFF: none" not in opening


def _journal(directory: pathlib.Path, *rows: dict[str, Any]) -> pathlib.Path:
    directory.mkdir()
    start = {"type": "session.start", "mode": "run", "user_task": "t"}
    stop = {"type": "session.stop", "reason": "finish_session", "verification": "passed"}
    lines = (json.dumps(r) + "\n" for r in (start, *rows, stop))
    (directory / sessions_layout.LOGS_NAME).write_text("".join(lines), encoding="utf-8")
    return directory


def test_an_attempt_whose_journal_has_no_spend_reading_ranks_as_unknown(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """A journal whose model call left no spend reading settled at $0 and outranked priced work."""
    call = {"type": "model.call", "actor": "agent", "model": "m", "provider": "p"}
    unread = _journal(tmp_path / "unread", {**call, "model_call_id": "c1"})
    run = _Run(repo, tmp_path / "state")
    run.usage = {1: child_results.child_usage(unread)}
    dispatcher = _dispatcher(repo, run, [])
    assert dispatcher.settle(_start(dispatcher), 2)
    ranking = _records(run)["root-p1"].ranking
    assert ranking is not None and ranking.order == (TWO, THREE, ONE)


def test_a_child_killed_mid_call_settles_at_its_last_reading_as_a_lower_bound(
    tmp_path: pathlib.Path,
) -> None:
    """A model call cut off after an earlier reading settled at that reading as an exact cost."""
    call = {"type": "model.call", "actor": "agent", "model": "m", "provider": "p"}
    killed = _journal(
        tmp_path / "killed",
        {**call, "model_call_id": "c1"},
        {"type": "budget.update", "usd_total": 0.5},
        {**call, "model_call_id": "c2"},
    )
    usage = child_results.child_usage(killed)
    assert usage is not None and (usage.usd, usage.usd_partial) == (0.5, True)


def test_an_attempt_that_made_no_model_call_spent_nothing(tmp_path: pathlib.Path) -> None:
    """A child that made no model call spent nothing; one with no journal is unknown."""
    usage = child_results.child_usage(_journal(tmp_path / "idle"))
    assert usage is not None and (usage.usd, usage.usd_partial) == (0.0, False)
    assert child_results.child_usage(tmp_path / "missing") is None


def test_the_executions_end_stops_its_judges_and_a_resume_ranks_from_what_they_left(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """Judges end with the execution that started them and are never started twice."""
    run = _Run(repo, tmp_path / "state")
    dispatcher = _dispatcher(repo, run, [], judges=(_judge(), _judge("p/second")))
    conversation = _start(dispatcher, "2")
    dispatcher.settle(conversation, 2)
    first, second = "root-rp1-l1", "root-rp1-l2"
    run.judge_ends(first, json.dumps({"order": [TWO, ONE], "summary": "two"}))

    stopped, ended = dispatcher.close(3)

    assert (stopped, ended) == ((), (ONE, TWO)) and run.stopped == [second]
    assert dispatcher.budget is not None
    assert dispatcher.budget.estimate_usd()[0] == pytest.approx(0.5 + 0.1 + 0.05)
    records = _records(run)
    # Both are charged and neither is complete: no judge runs, so the task is not being ranked.
    assert (records["root-p1"].state, records["root-rp1"].state) == ("settling", "settling")

    attempts = {res.spec.session_id: res for res in (run.attempt(1), run.attempt(2))}
    judged = {sid: run.judges[sid].result() for sid in (first, second)}

    def recoverer(group: str, children: Sequence[str]) -> list[child_records.ChildResult]:
        del group
        return [{**attempts, **judged}[sid] for sid in children]

    again = _Run(repo, tmp_path / "state")
    resumed = _dispatcher(repo, again, [], judges=(_judge(), _judge("p/second")))
    resumed.child_recoverer = recoverer
    conversation = loop_conversation.Conversation()
    state = loop_state.LoopState(original_task="t", execution_id="exec-2", tool_calls=0)

    parallel_recovery.reconcile(resumed, state, conversation, turn=3)

    assert again.calls == [], "no judge is started for a task an earlier execution's judges ranked"
    records = _records(again)
    ranking = records["root-p1"].ranking
    assert ranking is not None and (ranking.order, ranking.ranked_by) == ((TWO, ONE), "judge")
    assert ranking.rationale == "two", "the judge that was stopped ranked nothing"
    assert (records["root-p1"].state, records["root-rp1"].state) == ("complete", "complete")
    assert (repo / "a.txt").read_text(encoding="utf-8") == "child 2\n"
    said = json.dumps(conversation.to_wire())
    assert '<harness topic=\\"parallel\\">group root-p1 complete' in said
    assert "root-rp1" not in said


def test_a_task_with_one_child_merges_without_a_ranking(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    run = _Run(repo, tmp_path / "state")
    dispatcher = _dispatcher(repo, run, [], judges=(_judge(),))
    conversation = _start(dispatcher, "")

    assert dispatcher.settle(conversation, 2)

    record = _records(run)["root-p1"]
    assert (record.merge_policy, record.ranking, record.state) == ("merge", None, "complete")
    assert "Ranked by" not in json.dumps(conversation.to_wire())


def test_a_ranked_child_reads_as_its_place_in_the_task_graph_note() -> None:
    """The DAG note says where the child placed, not that it failed."""
    child = child_records.ReturnedChild(
        ONE,
        child_records.ChildEnd("finished", ref=f"agent6/{ONE}", commits=1),
        child_records.ChildMerge("retained"),
    )
    assert parallel_merge.child_note(child, "rank 3 of 3") == (
        f"{ONE} finished; rank 3 of 3; retained on agent6/{ONE} (1 commit)"
    )


def test_the_rank_summary_states_a_failed_childs_reason_once() -> None:
    """A failed child's line read `no result: no result (...)`."""
    record = child_dispatch.DispatchRecord(
        identity="root-p1",
        source="model",
        owner="e",
        turn=1,
        base="a" * 40,
        children=(
            child_dispatch.ChildRecord(
                session_id=ONE,
                number=1,
                task="t",
                end=child_records.ChildEnd("failed", error="failed · crashed"),
                merge=child_records.ChildMerge("no_changes"),
            ),
        ),
    )
    text = parallel_merge.rank_summary(record)
    assert text.splitlines() == [
        "0 of 1 child(ren) ranked:",
        f"  {ONE}: no result (failed · crashed); no branch (the run made no commit)",
    ]


def test_the_rank_summary_lists_the_children_by_rank_then_the_unranked() -> None:
    """The end of a `--parallel` run listed rank 3, first, rank 2, by child number."""
    ids = [f"root-p1-l{number}" for number in range(1, 6)]
    record = child_dispatch.DispatchRecord(
        identity="root-p1",
        source="model",
        owner="e",
        turn=1,
        base="a" * 40,
        ranking=child_dispatch.RankRecord(order=(ids[3], ids[4], ids[1])),
        children=tuple(
            child_dispatch.ChildRecord(
                session_id=sid,
                number=number,
                task="t",
                end=child_records.ChildEnd("finished" if number in (2, 4, 5) else "failed"),
                merge=child_records.ChildMerge("no_changes"),
            )
            for number, sid in enumerate(ids, 1)
        ),
    )
    lines = parallel_merge.rank_summary(record).splitlines()
    listed = [line.split(":")[0].strip() for line in lines[1:]]
    assert listed == [ids[3], ids[4], ids[1], ids[0], ids[2]]


# ---- the app's side: the ranking's record outside the dispatch record ----------------------------


def _child_record(repo: pathlib.Path, sid: str, verification: str) -> pathlib.Path:
    """Write an imported child's record: a manifest and a journal that ends with a verdict."""
    dest = sessions_layout.bucket_dir(paths.state_dir(repo), "runs") / sid
    dest.mkdir(parents=True)
    manifest = {"version": 0, "session_id": sid, "mode": "run", "user_task": "rewrite a.txt"}
    (dest / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    rows = [
        {"type": "session.start", "mode": "run", "user_task": "rewrite a.txt"},
        {"type": "session.stop", "reason": "finish_session", "verification": verification},
    ]
    (dest / "logs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    return dest


def test_the_compared_event_writes_an_unknown_cost_as_the_table_prints_it(
    repo: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The table printed `$?` for a candidate with unknown spend; its journal row wrote `$0`."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    origin_state = paths.state_dir(repo)
    root = _child_record(repo, "root", "not_applicable")
    _child_record(repo, ONE, "passed")
    _child_record(repo, TWO, "passed")
    run = _Run(repo, origin_state)
    run.usage = {1: None}
    said: list[str] = []
    recorder = child_results.build_rank_recorder(
        repo,
        origin_state,
        parent_dir=root,
        events=event_log.EventSink(root / "logs.jsonl"),
        reporter=app_reporter.Reporter(out=said.append, err=said.append),
    )
    dispatcher = _dispatcher(repo, run, [], recorder=recorder)
    assert dispatcher.settle(_start(dispatcher, "2"), 2)
    journaled = [json.loads(line) for line in (root / "logs.jsonl").read_text().splitlines()]
    (compared,) = [row for row in journaled if row["type"] == "parallel.compared"]
    assert [(row["session_id"], row["cost"]) for row in compared["ranking"]] == [
        (TWO, "$0"),
        (ONE, "$?"),
    ]
    (second,) = [line for line in said if line.startswith("  2. ")]
    assert second.startswith(f"  2. {ONE}  passed  $?  ")


@pytest.mark.parametrize("top_gate", ["passed", "failed"])
def test_the_apps_recorder_stamps_journals_and_prints_a_ranking_the_harness_made(
    repo: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    top_gate: kinds.Verification,
) -> None:
    """A winner's row reports selection even when its merge conflicts; a ranking can crown none."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    origin_state = paths.state_dir(repo)
    root = _child_record(repo, "root", "not_applicable")
    _child_record(repo, ONE, "passed")
    _child_record(repo, TWO, top_gate)
    run = _Run(repo, origin_state)
    run.gates[2] = top_gate
    said: list[str] = []
    recorder = child_results.build_rank_recorder(
        repo,
        origin_state,
        parent_dir=root,
        events=event_log.EventSink(root / "logs.jsonl"),
        reporter=app_reporter.Reporter(out=said.append, err=said.append),
    )
    dispatcher = _dispatcher(repo, run, [], judges=(_judge(),), recorder=recorder)
    conversation = _start(dispatcher, "2")
    assert dispatcher.settle(conversation, 2)
    (repo / "a.txt").write_text("parent\n", encoding="utf-8")
    parent_tip = dispatcher.chain.commit("parent edit")
    run.judge_ends(JUDGE, json.dumps({"order": [TWO, ONE], "summary": "two is tidier"}))

    assert dispatcher.settle(conversation, 3)

    record = _records(run)["root-p1"]
    merge = record.child(TWO).merge
    assert merge == (
        child_records.ChildMerge("conflict", conflicts=("a.txt",))
        if top_gate == "passed"
        else child_records.ChildMerge("retained")
    )
    assert record.outranked(TWO) is (top_gate != "passed")
    assert dispatcher.chain.tip() == parent_tip
    assert (repo / "a.txt").read_text(encoding="utf-8") == "parent\n"

    placements = {
        sid: sessions_manifest.read_manifest(origin_state / "sessions" / "runs" / sid).placement
        for sid in (ONE, TWO)
    }
    assert placements[TWO] == sessions_manifest.PlacementStamp(
        rank=1, of=2, winner=top_gate == "passed", group="root-p1"
    )
    assert placements[ONE] == sessions_manifest.PlacementStamp(
        rank=2, of=2, winner=False, group="root-p1"
    )
    comparison = sessions_manifest.read_manifest(root).comparison
    assert comparison is not None and comparison.ranking == (TWO, ONE)
    assert (comparison.ranked_by, comparison.judge_cost_usd) == ("judge", 0.1)
    journaled = [json.loads(line) for line in (root / "logs.jsonl").read_text().splitlines()]
    (compared,) = [row for row in journaled if row["type"] == "parallel.compared"]
    assert [child["session_id"] for child in compared["ranking"]] == [TWO, ONE]
    assert (compared["rationale"], compared["judge_cost_usd"]) == ("two is tidier", 0.1)
    assert said[0] == "ranked candidates (best first):"
    assert said[1].startswith(f"  1. {TWO}  ")
    assert said[1].rsplit("   ", 1)[-1] == (
        "selected for root's chain (merge pending)" if top_gate == "passed" else "not merged"
    )
    assert said[2].startswith(f"  2. {ONE}  passed  ")
    assert said[2].endswith("   not merged")
    assert said[-1] == "\njudge: two is tidier"
