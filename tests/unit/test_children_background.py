# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Children run in the background of their parent and merge at its turn boundaries.

A scripted provider drives the parent's turns and a fake spawner's children end when the
script says, so the order of ends, notices and merges is the test's own.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import functools
import json
import pathlib
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any
from unittest import mock

import pytest

from agent6 import budget as agent6_budget
from agent6 import budget_summary, budget_usage, child_records, directive, token_usage
from agent6.app.parallel import child_results
from agent6.app.parallel import children as app_children
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.graph import curator as graph_curator
from agent6.graph import models
from agent6.harness import (
    driver_parts,
    guards,
    loop,
    loop_conversation,
    loop_state,
    operator_bridge,
    provider_call,
    run_chain,
)
from agent6.harness.parallel import admission, merge_request
from agent6.harness.parallel import dispatch as parallel_dispatch
from agent6.harness.parallel import merge as parallel_merge
from agent6.harness.parallel import recovery as parallel_recovery
from agent6.harness.parallel import repo as child_repo
from agent6.harness.parallel import work as child_work
from agent6.harness.tasks import focus as dag_focus
from agent6.providers import provider_types
from agent6.sessions import child_dispatch, event_log, ipc, ipc_steer, journal_operator
from agent6.sessions import layout as sessions_layout
from agent6.tools import child_tools, dispatch, schema, tool_errors
from agent6.ui.cli import parallel as cli_parallel
from tests import child_env


def _noop(*_args: object, **_kwargs: object) -> None:
    """Accept any call and do nothing."""


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _init_repo(repo: pathlib.Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "README.md").write_text("hi\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")


class _Children:
    """A group spawner whose children run until the test ends them, each on a real branch."""

    def __init__(self, repo: pathlib.Path, parent: str) -> None:
        self.repo = repo
        self.parent = parent
        self.base = _git(repo, "rev-parse", "HEAD")
        self.results: dict[str, concurrent.futures.Future[child_records.ChildResult]] = {}
        self.tasks: dict[str, str] = {}
        self.stopped: list[str] = []

    def __call__(
        self, children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.StartedChild]:
        started: list[child_records.StartedChild] = []
        for number, child in enumerate(children, start=1):
            sid = f"{self.parent}-{group}-l{child.number or number}"
            self.results[sid] = concurrent.futures.Future()
            self.tasks[sid] = child.task
            started.append(
                child_records.StartedChild(sid, self.results[sid], lambda sid=sid: self.stop(sid))
            )
        return started

    def running(self) -> list[str]:
        return [sid for sid, result in self.results.items() if not result.done()]

    def end(
        self,
        sid: str,
        *,
        path: str = "",
        text: str = "",
        report: str = "",
        stopped_by: child_records.StoppedBy | None = None,
        base_recorded: bool = True,
        usage_known: bool = True,
    ) -> None:
        """End a child: with a commit of `path` on its branch, or with no change."""
        branch = f"agent6/{sid}"
        session_dir = self.repo.parent / sid
        tip = ""
        if path:
            tree = self.repo.parent / f"wt-{sid}"
            _git(self.repo, "worktree", "add", "-q", "-b", branch, str(tree), self.base)
            (tree / path).write_text(text or f"{sid}\n", encoding="utf-8")
            _git(tree, "add", "-A")
            _git(tree, "commit", "-q", "-m", f"{sid} work")
            _git(self.repo, "worktree", "remove", "--force", str(tree))
            tip = _git(self.repo, "rev-parse", branch)
        commits = 1 if tip else 0
        if tip and not base_recorded:
            # The count an import reads for a child whose manifest recorded no base.
            session_dir.mkdir(exist_ok=True)
            manifest = {"version": 0, "session_id": sid, "mode": "run"}
            (session_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            imported = child_records.Imported(session_dir, ref=branch, tip=tip)
            commits = child_results.child_commits(self.repo, session_dir, imported)
        number = int(sid.rsplit("-l", 1)[1])
        self.results[sid].set_result(
            child_records.ChildResult(
                spec=child_records.ChildSpec(number, sid, session_dir, None),
                session_dir=session_dir,
                branch=branch,
                end=child_records.ChildEnd(
                    "finished" if stopped_by is None else "stopped",
                    stopped_by=stopped_by or "",
                    ref=branch if tip else "",
                    commits=commits,
                ),
                imported_tip=tip,
                usage=budget_usage.UsageSettlement(usd=0.25, usd_partial=False, tokens=0)
                if usage_known
                else None,
                report=report,
            )
        )

    def stop(self, sid: str, *, path: str | None = None) -> None:
        """Stand in for the watch: a stopped child ends with what it had committed."""
        self.stopped.append(sid)
        self.end(sid, path=f"{sid}.txt" if path is None else path, stopped_by="parent")


def _calls(*uses: tuple[str, dict[str, Any]]) -> provider_types.ProviderResponse:
    """A model turn that makes these tool calls, in order."""
    blocks = [
        {"type": "tool_use", "id": f"call-{name}-{i}", "name": name, "input": args}
        for i, (name, args) in enumerate(uses)
    ]
    return provider_types.ProviderResponse(
        text="",
        tool_uses=tuple({k: b[k] for k in ("id", "name", "input")} for b in blocks),
        stop_reason="tool_use",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": blocks},
    )


READ = ("read_file", {"path": "README.md"})


class _Script:
    """A provider that answers each call with the next scripted turn, after its step."""

    def __init__(
        self, *turns: tuple[Callable[[], None] | None, provider_types.ProviderResponse]
    ) -> None:
        self.turns = list(turns)
        self.seen: list[str] = []

    def call(self, *args: Any, **kwargs: Any) -> provider_types.ProviderResponse:
        self.seen.append(json.dumps(kwargs.get("messages") or args[1]))
        step, response = self.turns[len(self.seen) - 1]
        if step is not None:
            step()
        return response


def _config(judges: Sequence[str] = ()) -> config_model.Config:
    return config_model.Config.model_validate(
        {
            "providers": {"p": {"backend": "openai", "base_url": "http://localhost:1/v1"}},
            "models": {"default": {"model": "p/base", "verify": "never"}},
            "harness": {
                "parallel": {"tool": True, "judges": list(judges)},
            },
            "review": {"when": "never"},
        }
    )


def _harness(
    repo: pathlib.Path,
    session_dir: pathlib.Path,
    provider: Any,
    children: _Children,
    *,
    max_turns: int,
    recoverer: Any = None,
    curator: graph_curator.GraphCurator | None = None,
    judges: Sequence[str] = (),
    commands: bool = False,
) -> loop.Harness:
    session_dir.mkdir(exist_ok=True)
    cfg = _config(judges)
    if commands:
        cfg = cfg.model_copy(
            update={"sandbox": cfg.sandbox.model_copy(update={"run_commands": "allow"})}
        )
        session_setup.apply_git_ops_policy(cfg)
    events = event_log.EventSink(session_dir / "logs.jsonl")
    return loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(
                repo, ref="refs/agent6/parent", fallback_parent=_git(repo, "rev-parse", "HEAD")
            ),
            config=cfg,
            provider=provider,
            call=provider_call.CallSettings(retry_count=0, retry_delay_s=0.0),
        ),
        dispatcher=dispatch.ToolDispatcher(
            root=repo,
            config=cfg,
            isolation="none",
            session_dir=session_dir,
            events=events,
            curator=curator,
            command_access=session_runtime.prepare_local_execution(cfg, repo, "none")
            if commands
            else None,
        ),
        logger=lambda _m: None,
        events=events,
        curator=curator,
        budget=agent6_budget.BudgetTracker(
            max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1
        ),
        resume_state_path=session_dir / "loop_state.json",
        bridge=operator_bridge.OperatorBridge(child_spawner=children, child_recoverer=recoverer),
        max_turns=max_turns,
    )


def _events(session_dir: pathlib.Path, event_type: str) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in (session_dir / "logs.jsonl").read_text().splitlines()]
    return [row for row in rows if row["type"] == event_type]


def test_a_finished_task_merges_at_the_next_boundary_while_an_earlier_one_still_runs(
    tmp_path: pathlib.Path,
) -> None:
    """The `parallel` tool returns at once; each task merges at the boundary after its child ends.

    A finished task waited for every task started before it: a slow child held the work of
    every later one.
    """
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "run")
    one, two = "run-p1-l1", "run-p2-l1"
    provider = _Script(
        (None, _calls(("parallel", {"task": "write a"}), ("parallel", {"task": "write b"}))),
        (None, _calls(READ)),
        (lambda: children.end(two, path="b.txt", report="wrote b"), _calls(READ)),
        (lambda: children.end(one, path="a.txt", report="wrote a"), _calls(READ)),
        (None, _calls(READ)),
    )
    wf = _harness(repo, tmp_path / "run", provider, children, max_turns=5)

    wf.run("start")

    # Turn 2 read both handles as tool results while both children ran.
    assert children.tasks == {one: "write a", two: "write b"}
    for sid in (one, two):
        assert f"[parallel] dispatched child {sid} (starting)." in provider.seen[1]
    assert '<harness topic=\\"parallel\\">child' not in provider.seen[2]
    # Turn 4 read the second task's end and its merge, while the first task still ran.
    assert (
        f'<harness topic=\\"parallel\\">child {two} finished. agent6/{two}'
        " holds 1 commit.\\nsummary: wrote b" in provider.seen[3]
    )
    assert '<harness topic=\\"parallel\\">group run-p2 complete (1 child)' in provider.seen[3]
    assert '<harness topic=\\"parallel\\">group run-p1' not in provider.seen[3]
    # Turn 5 read the first task's end and its merge.
    last = provider.seen[4]
    assert (
        f'<harness topic=\\"parallel\\">child {one} finished. agent6/{one}'
        " holds 1 commit.\\nsummary: wrote a" in last
    )
    assert '<harness topic=\\"parallel\\">group run-p1 complete (1 child)' in last
    assert (repo / "a.txt").exists() and (repo / "b.txt").exists()
    records = child_dispatch.read_records(tmp_path / "run")
    assert [(r.identity, r.state, r.delivered, r.source) for r in records] == [
        ("run-p1", "complete", True, "model"),
        ("run-p2", "complete", True, "model"),
    ]
    first, second = (record.children[0].merge for record in records)
    assert first is not None and second is not None
    assert (first.status, second.status) == ("merged", "merged")
    # The first task merged onto the tip the second left: it merged a boundary later.
    assert _git(repo, "rev-parse", f"{first.sha}^1") == second.sha
    assert [row["group"] for row in _events(tmp_path / "run", "parallel.returned")] == [
        "run-p2",
        "run-p1",
    ]
    # A merge's rows carry the turn they are written at: the views read the turn off any row.
    turns = [row["turn"] for row in _events(tmp_path / "run", "budget.turn")]
    assert turns == sorted(turns) and turns[-1] == 5


def test_tasks_that_end_before_one_boundary_merge_in_the_order_written(
    tmp_path: pathlib.Path,
) -> None:
    """Several finished tasks merge at one boundary oldest first; the later gets a conflict."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    dispatcher = _dispatcher(repo, children)
    conversation = loop_conversation.Conversation()
    started = _start(dispatcher, ("", "slow"), ("", "write x"), ("", "write x too"))
    children.end("root-p3-l1", path="x.txt", text="third\n")
    children.end("root-p2-l1", path="x.txt", text="second\n")

    assert dispatcher.settle(conversation, 2)

    assert _merged(dispatcher, started.groups[0]) == []
    (second,) = [c.merge for c in _merged(dispatcher, started.groups[1])]
    (third,) = [c.merge for c in _merged(dispatcher, started.groups[2])]
    assert second is not None and third is not None
    assert (second.status, third.status) == ("merged", "conflict")
    assert third.conflicts == ("x.txt",)
    assert (repo / "x.txt").read_text(encoding="utf-8") == "second\n"
    assert list(dispatcher.open) == ["root-p1"]


def test_the_stop_sentence_does_not_claim_a_missing_branch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "run")
    stop = children.stop
    monkeypatch.setattr(children, "stop", functools.partial(stop, path=""))
    script = _Script((None, _calls(("parallel", {"task": "write a"}))), (None, _calls(READ)))
    result = _harness(repo, tmp_path / "run", script, children, max_turns=2).run("start")
    assert not _git(repo, "branch", "--list", "agent6/run-p1-l1")
    assert result.summary.endswith("; stopped with the run: run-p1-l1")


def test_an_end_stops_the_children_still_running_and_a_resume_merges_nothing_of_theirs(
    tmp_path: pathlib.Path,
) -> None:
    """Children end with the execution that started them; a stopped child never merges.

    The resume merged the commits of a child the run's end had stopped before its first call.
    """
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "run")
    child = "run-p1-l1"
    provider = _Script(
        (None, _calls(("parallel", {"task": "write a"}))),
        (None, _calls(READ)),
    )
    wf = _harness(repo, tmp_path / "run", provider, children, max_turns=2)

    result = wf.run("start")

    assert result.reason == "max_turns"
    assert children.stopped == [child]
    assert result.summary.endswith(f"; stopped with the run: {child}")
    (record,) = child_dispatch.read_records(tmp_path / "run")
    # Charged, not merged: the chain holds none of its work.
    assert (record.state, record.delivered, record.children[0].settled) == (
        "settling",
        False,
        True,
    )
    assert not (repo / f"{child}.txt").exists()

    def recoverer(group: str, ids: Sequence[str]) -> list[child_records.ChildResult]:
        assert (group, list(ids)) == ("run-p1", [child])
        return [children.results[child].result()]

    resumed = _Script((None, _calls(READ)), (None, _calls(READ)))
    _harness(
        repo, tmp_path / "run", resumed, _Children(repo, "run"), max_turns=2, recoverer=recoverer
    ).resume()

    # The resumed model reads what it resumed into: the child, its branch, its commits.
    assert (
        f'<harness topic=\\"parallel\\">child {child} stopped by its parent, not merged;'
        f" agent6/{child} holds 1 commit; input of its last request: unknown; last ran: unknown."
        in resumed.seen[0]
    )
    assert (
        '<harness topic=\\"parallel\\">group run-p1 complete (1 child):\\n'
        f"  - {child}: stopped by its parent, not merged; agent6/{child} holds"
        " 1 commit; input of its last request: unknown; last ran: unknown."
        "\\nEvery child stopped: nothing merged." in resumed.seen[0]
    )
    assert not (repo / f"{child}.txt").exists()
    assert _git(repo, "rev-parse", "--verify", f"agent6/{child}")
    (record,) = child_dispatch.read_records(tmp_path / "run")
    assert (record.state, record.delivered, record.children[0].reported) == ("complete", True, True)
    end, merge = record.children[0].end, record.children[0].merge
    assert end is not None and merge is not None
    assert (end.status, end.stopped_by, end.commits, end.ref, merge) == (
        "stopped",
        "parent",
        1,
        f"agent6/{child}",
        child_records.ChildMerge("retained"),
    )


def _merged(
    dispatcher: parallel_dispatch.ParallelDispatcher, group: str
) -> list[child_dispatch.ChildRecord]:
    """Return the children of a dispatch the merge step has handled."""
    return [c for c in dispatcher.record(group).children if c.merge is not None]


def _dispatcher(
    repo: pathlib.Path,
    children: _Children,
    *,
    per_turn: bool = True,
    budget: agent6_budget.BudgetTracker | None = None,
) -> parallel_dispatch.ParallelDispatcher:
    session_dir = repo.parent / "root"
    session_dir.mkdir(exist_ok=True)
    return parallel_dispatch.ParallelDispatcher(
        chain=run_chain.RunChain(
            repo,
            ref="refs/agent6/root",
            fallback_parent=_git(repo, "rev-parse", "HEAD"),
            per_turn=per_turn,
        ),
        curator=None,
        concurrency=4,
        child_spawner=children,
        save_snapshot=_noop,
        log=lambda _m: None,
        emit=_noop,
        emit_graph_snapshot=lambda: None,
        session_id="root",
        execution_id="exec-1",
        session_dir=session_dir,
        budget=budget,
    )


def _start(
    dispatcher: parallel_dispatch.ParallelDispatcher,
    *segments: tuple[str, str],
    state: loop_state.LoopState | None = None,
) -> child_records.Started:
    return dispatcher.dispatch(
        loop_conversation.Conversation(),
        1,
        state or loop_state.LoopState(original_task="t", execution_id="exec-1", tool_calls=0),
        [directive.Segment(spec=spec, task=task) for spec, task in segments],
    )


@pytest.mark.parametrize("source", ["model", "operator"])
def test_dirty_model_git_dispatch_names_the_caller_and_leaves_the_tree_alone(
    tmp_path: pathlib.Path, source: child_records.DispatchSource
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    d = _dispatcher(repo, children)
    d.chain = dataclasses.replace(d.chain, ref=None)
    (repo / "wip").write_text("uncommitted")
    answer = d.dispatch(
        loop_conversation.Conversation(),
        1,
        loop_state.LoopState(original_task="t", execution_id="exec", tool_calls=0),
        [directive.Segment(spec="", task="work")],
        source=source,
    )
    assert not answer.children and not children.results
    assert d.chain.head_sha() == children.base and d.chain.is_dirty()
    entry = "the parallel tool" if source == "model" else "/parallel"
    assert answer.message == (
        f"[parallel] {entry} requires a committed working tree under git.control = "
        '"model". Nothing dispatched.'
    )


def test_a_long_task_is_cut_with_the_cut_marked(tmp_path: pathlib.Path) -> None:
    """The roster row, the dispatch event and the task node each mark where a long task is cut."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    dispatcher = _dispatcher(repo, _Children(repo, "root"))
    events: list[Any] = []
    dispatcher.emit = events.append
    task = "x" * 300 + "\nthe second line"
    assert _start(dispatcher, ("", task)).children
    (line,) = child_work.roster(dispatcher)
    assert line.task == "x" * 79 + "…"
    (dispatched,) = [e for e in events if isinstance(e, journal_operator.ParallelDispatched)]
    assert dispatched.tasks == ("x" * 199 + "…",)
    curator = mock.MagicMock()
    parallel_merge.add_parallel_node(curator, task, None, log=_noop)
    assert curator.add_subtask.call_args.args[0].draft.title == "x" * 199 + "…"


@pytest.mark.parametrize("width", [1, 2])
def test_fifo_across_submissions(tmp_path: pathlib.Path, width: int) -> None:
    """A full run reserves stable attempts and refills oldest first after charging ends."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    budget = agent6_budget.BudgetTracker(max_usd=8, max_tokens_fallback=-1, max_plan_points=-1)
    dispatcher = _dispatcher(repo, children, budget=budget)
    dispatcher.concurrency = width
    state = loop_state.LoopState(original_task="t", execution_id="exec-1", tool_calls=0)
    state.pins.append("keep this")
    first = _start(dispatcher, ("5", "attempt it"), state=state)
    assert len(first.children) == 5 and first.message.count("queued") == 5 - width
    state.pins.clear()
    second = _start(dispatcher, ("", "one more"), ("", "and another"), state=state)
    ids = first.children + second.children
    assert ids == (*(f"root-p1-l{i}" for i in range(1, 6)), "root-p2-l1", "root-p3-l1")
    assert [line.state for line in child_work.roster(dispatcher)] == ["starting"] * width + [
        "queued"
    ] * (7 - width)
    assert len(child_work.unmerged(dispatcher)) == 7
    assert all(c.pins == ("keep this",) for c in dispatcher.record("root-p1").children)
    assert [
        c.queue_order for r in child_dispatch.read_records(repo.parent / "root") for c in r.children
    ] == list(range(1, 8))
    conversation = loop_conversation.Conversation()
    for n, sid in enumerate(ids):
        assert tuple(children.results) == ids[: n + width]
        assert len(children.running()) == dispatcher.running() == min(width, len(ids) - n)
        children.end(sid)
        dispatcher.settle(conversation, n + 2)
        assert budget.estimate_usd()[0] == (n + 1) * 0.25
    assert not dispatcher.open


def test_cancel_queued_and_close_without_refilling(tmp_path: pathlib.Path) -> None:
    wf, children, graph = _listed_task(tmp_path)
    wf.parallel.concurrency = 1
    work = child_work.ChildWork(wf)
    first, waiting, last = work.start("write tests", "3").children
    node = next(n for n in graph.nodes().values() if n.title == "write tests")
    assert node.held_by == (first, waiting, last)
    assert node.queued == (waiting, last)
    assert not work.roster()[1].running and not work.roster()[1].mergeable
    with pytest.raises(tool_errors.ToolError, match="queued"):
        work.steer(waiting, "change")
    with pytest.raises(tool_errors.ToolError):
        work.merge(waiting)
    work.stop(waiting)
    assert "never started" in work.roster()[1].state
    wf.parallel.close(2)
    assert list(children.results) == [first]
    record = wf.parallel.record("run-p1")
    assert all(
        c.end and c.end.status == "never_started" and c.end.error for c in record.children[1:]
    )
    assert not graph.nodes()[node.id].held_by


def test_cancel_only_queued_attempt_leaves_task_available(tmp_path: pathlib.Path) -> None:
    """A cancelled reservation asked for a mark even though the task remained available."""
    wf, _, graph = _listed_task(tmp_path)
    wf.parallel.concurrency = 1
    work = child_work.ChildWork(wf)
    work.start("busy", "")
    (waiting,) = work.start("waiting", "").children
    node_id = next(n.id for n in graph.nodes().values() if n.title == "waiting")
    assert graph.nodes()[node_id].queued == (waiting,)
    work.stop(waiting)
    assert wf.tool_turn
    conversation, _, _ = wf.tool_turn
    assert wf.parallel.settle(conversation, 2)
    node = graph.nodes()[node_id]
    assert (node.status, node.held_by, node.awaiting_mark) == ("pending", (), False)
    assert "awaits your mark" not in str(conversation.to_wire())
    wf.parallel.close(3)


def test_cancel_waiting_continuation_restores_result(tmp_path: pathlib.Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    dispatcher = _dispatcher(repo, children)
    dispatcher.concurrency = 1
    (sid,) = _start(dispatcher, ("", "first")).children
    children.stop(sid)
    dispatcher.settle(loop_conversation.Conversation(), 2)
    prior = dispatcher.record("root-p1")
    _start(dispatcher, ("", "busy"))
    assert "queued" in child_work.steer(dispatcher, sid, "try again")
    admission.stop(dispatcher, sid, "cancelled by parent")
    assert dispatcher.record("root-p1").children == prior.children
    dispatcher.close(3)


@pytest.mark.parametrize("queued", [False, True])
def test_refused_continuation_tells_the_parent(tmp_path: pathlib.Path, queued: bool) -> None:
    """A deferred refusal restored the earlier result without telling the worker."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    dispatcher = _dispatcher(repo, children)
    dispatcher.concurrency = 1
    conversation = loop_conversation.Conversation()
    (sid,) = _start(dispatcher, ("", "first")).children
    children.stop(sid)
    dispatcher.settle(conversation, 2)
    prior = dispatcher.record("root-p1")
    if queued:
        (busy,) = _start(dispatcher, ("", "busy")).children
        assert "queued" in child_work.steer(dispatcher, sid, "try again")
        children.end(busy)
    dispatcher.child_spawner = mock.Mock(spec=children, side_effect=OSError("clone missing"))
    if not queued:
        with pytest.raises(tool_errors.ToolError, match="could not continue: clone missing"):
            child_work.steer(dispatcher, sid, "try again")
        assert not dispatcher.open
    dispatcher.wait()
    dispatcher.settle(conversation, 3)
    assert dispatcher.record("root-p1").children == prior.children
    assert not dispatcher.open and not dispatcher.settle(conversation, 4)
    notice = f"child {sid} could not continue: clone missing. Its earlier result stands."
    assert str(conversation.to_wire()).count(notice) == int(queued)


def test_wait_accepts_queued_child_after_the_last_watch_ends(tmp_path: pathlib.Path) -> None:
    wf, children, graph = _listed_task(tmp_path)
    wf.parallel.concurrency = 1
    work = child_work.ChildWork(wf)
    first, waiting = work.start("write tests", "2").children
    args = schema.ReadBackgroundInput(id=waiting, wait_s=0)
    with mock.patch.object(child_tools, "_transcript", return_value="old execution"):
        row = child_tools.read(
            args,
            work,
            shells=(),
            wait_s=0,
            interrupted=lambda: False,
            state_dir=graph.layout.state_dir,
        ).to_wire()
    assert row["state"] == "queued" and not row["running"]
    assert row["output"] == "(no transcript yet)"
    children.end(first)
    assert child_tools.addressed(schema.ReadBackgroundInput(wait_s=1), work.roster())
    wf.parallel.close(2)


def test_invalid_last_segment_prevents_the_first_clone(tmp_path: pathlib.Path) -> None:
    wf, _, graph = _listed_task(tmp_path)
    repo = tmp_path / "repo"
    wf.parallel.child_spawner = app_children.build_child_spawner(
        child_env.config(),
        repo,
        graph.layout.state_dir,
        explicit_leaves=frozenset(),
        parent_session_id="run",
        runtime=cli_parallel.child_runtime(),
    )
    result = _start(wf.parallel, ("", "first"), ("unknown/no", "second"))
    assert not result.children and "unknown" in result.message
    assert not child_dispatch.read_records(graph.layout.session_dir)


@pytest.mark.parametrize("ids", [(1, 9), (1, 1), (2, 1)], ids=["foreign", "duplicate", "reversed"])
def test_mismatched_submission_stops_the_batch(
    tmp_path: pathlib.Path, ids: tuple[int, int]
) -> None:
    """A spawner returning unexpected ids must not leave unwatched children running."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    spawn = _Children(repo, "root")
    dispatcher = _dispatcher(repo, spawn)

    def mismatched(
        children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.StartedChild]:
        watches = spawn(children, group, at=at)
        return [
            dataclasses.replace(watch, session_id=f"root-{group}-l{number}")
            for watch, number in zip(watches, ids, strict=True)
        ]

    dispatcher.child_spawner = mismatched
    result = _start(dispatcher, ("2", "work"))
    assert not result.children and "mismatched ids" in result.message
    assert spawn.stopped == ["root-p1-l1", "root-p1-l2"] and not spawn.running()
    assert not dispatcher.open
    record = dispatcher.record("root-p1")
    assert record.state == "complete"
    assert all(c.end and c.end.status == "never_started" for c in record.children)


def test_partial_submission_keeps_the_submitted_watch(tmp_path: pathlib.Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    spawn = _Children(repo, "root")
    dispatcher = _dispatcher(repo, spawn)
    dispatcher.concurrency = 2

    def partial(
        children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.StartedChild]:
        record = dispatcher.record(f"root-{group}")
        assert all(record.children[c.number - 1].submitted for c in children)
        return spawn(children[:1], group, at=at)

    dispatcher.child_spawner = partial
    one, two, three = _start(dispatcher, ("3", "work")).children
    assert spawn.running() == [one, three] and not spawn.stopped
    assert dispatcher.record("root-p1").child(two).end is not None
    spawn.end(three)
    spawn.end(one)
    dispatcher.settle(loop_conversation.Conversation(), 2)
    assert dispatcher.record("root-p1").state == "complete"


def test_completion_between_polls_charges_before_refill(tmp_path: pathlib.Path) -> None:
    """Reporting a child after admission polled it hid its final spend from the next poll."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    budget = agent6_budget.BudgetTracker(max_usd=0.25, max_tokens_fallback=-1, max_plan_points=-1)
    dispatcher = _dispatcher(repo, children, budget=budget)
    dispatcher.concurrency = 2
    first, sibling, waiting = _start(dispatcher, ("3", "work")).children

    def after_poll() -> bool:
        children.end(first)
        return False

    conversation = loop_conversation.Conversation()
    dispatcher.stop_pending = after_poll
    dispatcher.settle(conversation, 2)
    assert dispatcher.record("root-p1").child(first).reported
    dispatcher.stop_pending = lambda: False
    dispatcher.settle(conversation, 3)
    assert budget.estimate_usd()[0] == 0.25
    assert list(children.results) == [first, sibling]
    end = dispatcher.record("root-p1").child(waiting).end
    assert end and end.status == "never_started" and "budget" in end.error


@pytest.mark.parametrize(
    "cause", ["parent budget exhausted", "parent stop requested", "parent deadline reached"]
)
def test_no_launch_after_parent_limit(tmp_path: pathlib.Path, cause: str) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    budget = agent6_budget.BudgetTracker(
        max_usd=0.25 if "budget" in cause else -1, max_tokens_fallback=-1, max_plan_points=-1
    )
    dispatcher = _dispatcher(repo, children, budget=budget)
    dispatcher.concurrency = 1
    dispatcher.clock = lambda: 1.0
    dispatcher.authority = child_records.DispatchAuthority(deadline_at=2.0)
    one, two = _start(dispatcher, ("2", "work")).children
    dispatcher.stop_pending = lambda: "stop" in cause
    if "deadline" in cause:
        dispatcher.clock = lambda: 2.0
    children.end(one)
    dispatcher.settle(loop_conversation.Conversation(), 2)
    end = dispatcher.record("root-p1").child(two).end
    assert end and end.status == "never_started" and end.error == cause
    dispatcher.stop_pending = lambda: True
    refused = _start(dispatcher, ("", "new"))
    assert refused.message == f"[parallel] {cause}; nothing dispatched."
    assert not refused.children and list(children.results) == [one]


def test_child_deadline_cancels_only_the_expired_start(tmp_path: pathlib.Path) -> None:
    """A child's deadline expires in the queue without closing admission."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    dispatcher = _dispatcher(repo, children)
    dispatcher.concurrency = 1
    dispatcher.clock = lambda: 1.0
    (one,) = _start(dispatcher, ("", "busy")).children
    limits = child_records.ChildLimits(deadline_at=2.0)
    with mock.patch.object(
        admission,
        "resolve",
        return_value=[child_records.ChildTask("expires", None, limits=limits)],
    ):
        (two,) = _start(dispatcher, ("", "expires")).children
    (three,) = _start(dispatcher, ("", "next")).children
    dispatcher.clock = lambda: 2.0
    children.end(one)
    dispatcher.settle(loop_conversation.Conversation(), 2)
    end = dispatcher.record("root-p2").child(two).end
    assert end and end.status == "never_started" and end.error == "child deadline reached"
    assert list(children.results) == [one, three]
    dispatcher.close(3)


def test_resume_keeps_import_failure_without_child_journal(tmp_path: pathlib.Path) -> None:
    """A missing journal turned a recorded import failure into a successful empty merge."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    spawn = _Children(repo, "root")
    dispatcher = _dispatcher(repo, spawn)
    (sid,) = _start(dispatcher, ("", "work")).children
    spawn.end(sid, report="Added tests")
    error = "Import failed. Work kept in the child clone."
    result = dataclasses.replace(spawn.results[sid].result(), import_error=error)
    dispatcher.settled(dispatcher.record("root-p1"), {sid: result})

    resumed = _dispatcher(repo, spawn)
    resumed.child_recoverer = lambda group, children: []
    conversation = loop_conversation.Conversation()
    parallel_recovery.reconcile(
        resumed, loop_state.LoopState(original_task="t", tool_calls=0), conversation, turn=2
    )
    child = resumed.record("root-p1").child(sid)
    assert (child.report, child.import_error) == (result.report, error)
    assert child.merge == child_records.ChildMerge("failed", error=error)
    assert error in str(conversation.to_wire())


def test_interrupted_queue_reconciles_twice_without_launch(tmp_path: pathlib.Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    spawn = _Children(repo, "root")
    dispatcher = _dispatcher(repo, spawn)
    dispatcher.concurrency = 1
    one, two = _start(dispatcher, ("2", "work")).children
    spawn.end(one)
    recovered: list[str] = []

    def recover(group: str, children: Sequence[str]) -> list[child_records.ChildResult]:
        recovered.extend(children)
        return [spawn.results[one].result()]

    for turn in (2, 3):
        resumed = _dispatcher(repo, spawn)
        resumed.child_recoverer = recover
        parallel_recovery.reconcile(
            resumed,
            loop_state.LoopState(original_task="t", tool_calls=0),
            loop_conversation.Conversation(),
            turn=turn,
        )
        record = resumed.record("root-p1")
        end = record.child(two).end
        assert record.state == "complete" and end and end.status == "never_started" and end.error
        assert recovered == [one] and list(spawn.results) == [one]


def test_a_tree_that_cannot_be_committed_merges_nothing_and_keeps_the_branch(
    tmp_path: pathlib.Path,
) -> None:
    """With `git.commit_per_turn` off, uncommitted work in the parent's tree holds a merge back."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    dispatcher = _dispatcher(repo, children, per_turn=False)
    conversation = loop_conversation.Conversation()
    started = _start(dispatcher, ("", "write a"))
    (repo / "README.md").write_text("the parent's own edit\n", encoding="utf-8")
    children.end("root-p1-l1", path="a.txt")

    assert dispatcher.settle(conversation, 2)

    (child,) = _merged(dispatcher, started.groups[0])
    assert child.merge is not None and child.end is not None
    assert (child.merge.status, child.end.ref) == ("failed", "agent6/root-p1-l1")
    assert "uncommitted work that could not be committed" in child.merge.error
    assert not (repo / "a.txt").exists()
    assert _git(repo, "rev-parse", "--verify", "agent6/root-p1-l1")


@pytest.mark.parametrize(("stopped_by", "status"), [(None, "merged"), ("parent", "retained")])
def test_a_child_whose_base_went_unrecorded_keeps_its_work(
    tmp_path: pathlib.Path, stopped_by: child_records.StoppedBy | None, status: str
) -> None:
    """An uncounted child recorded `no_changes`: its commits never merged, nor were offered."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    dispatcher = _dispatcher(repo, children)
    started = _start(dispatcher, ("", "write a"))
    children.end("root-p1-l1", path="a.txt", stopped_by=stopped_by, base_recorded=False)

    assert dispatcher.settle(loop_conversation.Conversation(), 2)

    (child,) = _merged(dispatcher, started.groups[0])
    assert child.end is not None and child.merge is not None
    assert (child.end.commits, child.merge.status) == (None, status)
    assert (repo / "a.txt").exists() == (status == "merged")
    assert merge_request.available(child, model_git=False) == (status == "retained")


def test_the_run_summary_counts_a_child_whose_usage_is_unknown(tmp_path: pathlib.Path) -> None:
    """The summary's `Children:` line said `(settled)` while a child's usage was unknown."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    meter = agent6_budget.BudgetTracker(max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1)
    dispatcher = _dispatcher(repo, children, budget=meter)
    _start(dispatcher, ("", "write a"), ("", "write b"))
    children.end("root-p1-l1", path="a.txt")
    children.end("root-p2-l1", path="b.txt", usage_known=False)

    assert dispatcher.settle(loop_conversation.Conversation(), 2)

    (line,) = [ln for ln in budget_summary.format_summary(meter).splitlines() if "Children:" in ln]
    assert line.endswith(" (settled; usage unknown for 1 child)")


@pytest.mark.parametrize("requested", [False, True], ids=["automatic", "requested"])
def test_a_child_merge_reports_why_git_could_not_read_the_worktree(
    tmp_path: pathlib.Path, requested: bool
) -> None:
    """A failed read of the receiving tree was reported to the parent as uncommitted work."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    dispatcher = _dispatcher(repo, children)
    conversation = loop_conversation.Conversation()
    _start(dispatcher, ("", "write a"))
    sid = "root-p1-l1"
    children.end(sid, path="a.txt", stopped_by="parent" if requested else None)
    if requested:
        dispatcher.settle(conversation, 2)
        merge_request.request(dispatcher, sid)

    _git(repo, "config", "filter.rig.required", "true")
    _git(repo, "config", "filter.rig.clean", "cat")
    (repo / ".gitattributes").write_text("*.bin filter=rig\n", encoding="utf-8")
    (repo / "data.bin").write_bytes(b"data")
    assert dispatcher.settle(conversation, 3)
    notice = json.dumps(conversation.to_wire())
    assert "git could not read the working tree: " in notice
    assert "filter 'rig' is marked required" in notice
    assert "fatal:" not in notice
    assert not (repo / "a.txt").exists()


def test_a_parents_uncommitted_work_is_committed_before_a_child_merges(
    tmp_path: pathlib.Path,
) -> None:
    """A merge starts from a clean tree: the parent's edit becomes a checkpoint first."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    dispatcher = _dispatcher(repo, children)
    started = _start(dispatcher, ("", "write a"))
    (repo / "notes.txt").write_text("the parent's own edit\n", encoding="utf-8")
    children.end("root-p1-l1", path="a.txt")

    assert dispatcher.settle(loop_conversation.Conversation(), 2)

    (child,) = _merged(dispatcher, started.groups[0])
    assert child.merge is not None and child.merge.status == "merged"
    subjects = _git(repo, "log", "--format=%s", "refs/agent6/root").splitlines()
    assert subjects[:2] == [
        "merge agent6/root-p1-l1",
        "checkpoint before merging children (turn 2)",
    ]
    assert _git(repo, "show", "refs/agent6/root:notes.txt") == "the parent's own edit"


def test_attempts_are_told_as_each_ends_and_merge_once_all_have(tmp_path: pathlib.Path) -> None:
    """A task's attempts are ranked together: one still running holds the task's merge."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    dispatcher = _dispatcher(repo, children)
    conversation = loop_conversation.Conversation()
    started = _start(dispatcher, ("2", "rewrite it"))
    children.end("root-p1-l2", path="x.txt", text="second\n", report="took the short way")

    assert dispatcher.settle(conversation, 2)
    assert not dispatcher.settle(conversation, 3), "an end is told once"
    assert _merged(dispatcher, started.groups[0]) == []
    children.end("root-p1-l1", path="x.txt", text="first\n")
    assert dispatcher.settle(conversation, 4)

    assert [(c.session_id, c.merge) for c in _merged(dispatcher, started.groups[0])] == [
        (
            "root-p1-l1",
            child_records.ChildMerge("merged", sha=_git(repo, "rev-parse", "refs/agent6/root")),
        ),
        ("root-p1-l2", child_records.ChildMerge("retained")),
    ]
    assert (repo / "x.txt").read_text(encoding="utf-8") == "first\n"
    said = json.dumps(conversation.to_wire())
    assert said.count('<harness topic=\\"parallel\\">child root-p1-l2 finished.') == 1
    assert dispatcher.open == {}


def test_a_stopped_attempt_is_no_candidate_and_the_others_are_ranked(
    tmp_path: pathlib.Path,
) -> None:
    """Among attempts a stopped child is not ranked: the first of the others merges."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    dispatcher = _dispatcher(repo, children)
    conversation = loop_conversation.Conversation()
    started = _start(dispatcher, ("3", "rewrite it"))
    admission.stop(dispatcher, "root-p1-l1", "cancelled by parent")
    children.end("root-p1-l2", path="x.txt", text="second\n")
    children.end("root-p1-l3", path="x.txt", text="third\n")

    assert dispatcher.settle(conversation, 2)

    merges = _merged(dispatcher, started.groups[0])
    assert [
        (
            c.session_id,
            c.end and c.end.status,
            c.end and c.end.stopped_by,
            c.merge and c.merge.status,
        )
        for c in merges
    ] == [
        ("root-p1-l1", "stopped", "parent", "retained"),
        ("root-p1-l2", "finished", "", "merged"),
        ("root-p1-l3", "finished", "", "retained"),
    ]
    assert (repo / "x.txt").read_text(encoding="utf-8") == "second\n"
    assert not (repo / "root-p1-l1.txt").exists()
    (record,) = child_dispatch.read_records(repo.parent / "root")
    assert record.ranking is not None
    assert record.ranking.order == ("root-p1-l2", "root-p1-l3")
    sha = _git(repo, "rev-parse", "refs/agent6/root")
    notice = (
        '<harness topic="parallel">group root-p1 complete (3 children):\n'
        "  - root-p1-l1: stopped by its parent, not merged; agent6/root-p1-l1"
        " holds 1 commit; input of its last request: unknown; last ran: unknown.\n"
        f"  - root-p1-l2 (agent6/root-p1-l2): merged into parent chain at {sha[:12]}\n"
        "  - root-p1-l3: rank 2 of 2; retained on agent6/root-p1-l3 (1 commit).\n"
        "Ranked by verify result, then cost: no judge is configured.</harness>"
    )
    assert json.dumps(notice) in json.dumps(conversation.to_wire())


def test_a_task_whose_every_child_stopped_merges_nothing_and_says_so(
    tmp_path: pathlib.Path,
) -> None:
    """Every attempt stopped: no ranking, no merge, and one notice that nothing merged."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    dispatcher = _dispatcher(repo, children)
    conversation = loop_conversation.Conversation()
    started = _start(dispatcher, ("2", "rewrite it"))
    admission.stop(dispatcher, "root-p1-l1", "cancelled by parent")
    children.stop("root-p1-l2", path="")
    before = _git(repo, "rev-parse", "HEAD")

    assert dispatcher.settle(conversation, 2)

    assert [
        (c.end and c.end.status, c.end and c.end.commits, c.merge and c.merge.status)
        for c in _merged(dispatcher, started.groups[0])
    ] == [("stopped", 1, "retained"), ("stopped", 0, "no_changes")]
    (record,) = child_dispatch.read_records(repo.parent / "root")
    assert record.ranking is not None and record.ranking.order == ()
    assert record.message == (
        "[parallel] group root-p1 complete (2 children):\n"
        "  - root-p1-l1: stopped by its parent, not merged; agent6/root-p1-l1"
        " holds 1 commit; input of its last request: unknown; last ran: unknown.\n"
        "  - root-p1-l2: stopped by its parent, not merged; no commit imported;"
        " input of its last request: unknown; last ran: unknown.\n"
        "Every child stopped: nothing merged."
    )
    assert _git(repo, "rev-parse", "HEAD") == before and dispatcher.open == {}
    said = json.dumps(conversation.to_wire())
    assert (
        '<harness topic=\\"parallel\\">child root-p1-l2 stopped by its'
        " parent, not merged; no commit imported;"
        " input of its last request: unknown; last ran: unknown." in said
    )


def test_a_resume_merges_the_task_of_a_child_that_ended_by_itself(tmp_path: pathlib.Path) -> None:
    """A finished child merges at resume if its execution ended before the boundary."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    dispatcher = _dispatcher(repo, children)
    _start(dispatcher, ("", "write a"), ("", "write b"))
    children.end("root-p1-l1", path="a.txt", report="wrote a")

    # The execution ends before the boundary: the second task's child is stopped with it.
    assert dispatcher.close(3) == (("root-p2-l1",), ("root-p1-l1",))

    ended = children.results

    def recoverer(group: str, children: Sequence[str]) -> list[child_records.ChildResult]:
        del group
        return [ended[sid].result() for sid in children]

    resumed = _dispatcher(repo, _Children(repo, "root"))
    resumed.child_recoverer = recoverer
    conversation = loop_conversation.Conversation()
    state = loop_state.LoopState(original_task="t", execution_id="exec-2", tool_calls=0)

    parallel_recovery.reconcile(resumed, state, conversation, turn=3)

    first, second = child_dispatch.read_records(repo.parent / "root")
    assert first.children[0].merge is not None and second.children[0].end is not None
    assert (first.children[0].merge.status, second.children[0].end.status) == (
        "merged",
        "stopped",
    )
    assert (repo / "a.txt").exists() and not (repo / "root-p2-l1.txt").exists()
    assert (first.state, second.state, first.delivered, second.delivered) == (
        "complete",
        "complete",
        True,
        True,
    )
    assert resumed.open == {}


def test_close_stops_what_runs_charges_each_child_once_and_forgets_it(
    tmp_path: pathlib.Path,
) -> None:
    """The execution's end settles what its children used; a second close has nothing left."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    dispatcher = _dispatcher(repo, children)
    dispatcher.budget = agent6_budget.BudgetTracker(
        max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1
    )
    _start(dispatcher, ("", "write a"), ("", "write b"))
    children.end("root-p2-l1", path="b.txt")

    # The first task's child was stopped; the second's had ended and merges at a resume.
    assert dispatcher.close(3) == (("root-p1-l1",), ("root-p2-l1",))

    assert children.stopped == ["root-p1-l1"]
    assert dispatcher.budget.estimate_usd()[0] == pytest.approx(0.5)
    assert dispatcher.close(3) == ((), ())
    assert dispatcher.budget.estimate_usd()[0] == pytest.approx(0.5)
    assert [r.state for r in child_dispatch.read_records(repo.parent / "root")] == ["settling"] * 2


def _tool_answers(seen: str) -> list[dict[str, Any]]:
    return [
        json.loads(block["content"])
        for message in json.loads(seen)
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") == "tool_result"
    ]


def test_the_model_reads_a_running_child_waits_for_it_and_stops_another(
    tmp_path: pathlib.Path,
) -> None:
    """`read_background` and `stop_background` take a child's session id beside a `bg<N>`."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "run")
    one, two = "run-p1-l1", "run-p2-l1"
    provider = _Script(
        (None, _calls(("parallel", {"task": "write a\nand test it"}), ("parallel", {"task": "b"}))),
        (None, _calls(("read_background", {"id": one, "wait_s": 0}))),
        (None, _calls(("stop_background", {"id": two}))),
        (
            lambda: children.end(one, path="a.txt", report="wrote a"),
            _calls(("read_background", {"wait_s": 30})),
        ),
        (None, _calls(READ)),
    )
    wf = _harness(repo, tmp_path / "run", provider, children, max_turns=5)

    wf.run("start")

    # Only the requested child and its transcript are in this read.
    read = _tool_answers(provider.seen[2])[-1]
    assert read == {
        "id": one,
        "attempt": 1,
        "state": "starting",
        "task": "write a",
        "running": True,
        "mergeable": False,
        "commits": None,
        "output": "(no transcript yet)",
    }
    # The stop answers at once; the child ends in the background and never merges.
    assert children.stopped == [two]
    stopped = _tool_answers(provider.seen[3])[-1]
    words = (
        f"stopped by its parent, not merged; agent6/{two} holds 1 commit;"
        " input of its last request: unknown; last ran: unknown"
    )
    # The stop names one child, so its answer carries that child's row alone.
    (row,) = stopped["children"]
    assert row in (
        f"[{two}] attempt 1 · stopping: b",
        f"[{two}] attempt 1 · {words}: b",
    )
    assert f'<harness topic=\\"parallel\\">child {two} {words}.' in provider.seen[3]
    assert "Every child stopped: nothing merged." in provider.seen[3]
    # The wait for the next child to end returned with the first task's child ended.
    waited = _tool_answers(provider.seen[4])[-1]
    assert waited["children"] == [
        f"[{one}] attempt 1 · ended, task pending: write a",
        f"[{two}] attempt 1 · {words} · 1 commit beyond start: b",
    ]
    assert '<harness topic=\\"parallel\\">group run-p1 complete' in provider.seen[4]
    assert (repo / "a.txt").exists() and not (repo / f"{two}.txt").exists()
    assert _git(repo, "rev-parse", "--verify", f"agent6/{two}")
    roster = child_work.roster(wf.parallel)
    assert [(line.id, line.running) for line in roster] == [(one, False), (two, False)]
    assert roster[0].state.startswith("merged into parent chain at ") and roster[1].state == words
    (failed,) = [list[Any](), *(_events(tmp_path / "run", "parallel.failed"))][-1:]
    assert failed == [], "a stopped child is no failed merge"
    rows = _events(tmp_path / "run", "parallel.returned")
    assert rows[0]["children"][0]["end"]["status"] == "stopped"
    assert rows[0]["children"][0]["end"]["commits"] == 1


def test_a_stopped_child_does_not_hold_the_end(tmp_path: pathlib.Path) -> None:
    """A finish in the turn that stopped the last child goes through: its task will not merge."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "run")
    child = "run-p1-l1"
    provider = _Script(
        (None, _calls(("parallel", {"task": "write a"}))),
        (
            None,
            _calls(("stop_background", {"id": child}), ("finish_session", {"summary": "done"})),
        ),
    )
    wf = _harness(repo, tmp_path / "run", provider, children, max_turns=4)

    result = wf.run("start")

    assert (result.reason, result.turns) == ("finish_session", 2)
    assert _events(tmp_path / "run", "finish.refused.children") == []
    assert not (repo / f"{child}.txt").exists()


def test_wait_for_returns_when_the_child_ends_the_wait_runs_out_or_a_stop_cuts_it(
    tmp_path: pathlib.Path,
) -> None:
    """A read's wait ends with the child, at `wait_s`, or when the operator wants out."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    dispatcher = _dispatcher(repo, children)
    _start(dispatcher, ("", "write a"))

    started = time.monotonic()
    child_work.wait_for(dispatcher, "root-p1-l1", 0.2, lambda: False)
    assert 0.15 < time.monotonic() - started < 2.0
    started = time.monotonic()
    child_work.wait_for(dispatcher, "", 30.0, lambda: True)
    assert time.monotonic() - started < 2.0
    timer = threading.Timer(0.1, lambda: children.end("root-p1-l1"))
    timer.start()
    started = time.monotonic()
    child_work.wait_for(dispatcher, "", 30.0, lambda: False)
    timer.join()
    assert time.monotonic() - started < 5.0
    assert [(line.state, line.running) for line in child_work.roster(dispatcher)] == [
        ("ended, task pending", False)
    ]
    admission.stop(dispatcher, "root-p1-l1", "cancelled by parent")
    assert children.stopped == [], "an ended child is left as it is"


def test_a_wait_for_any_child_ends_for_an_end_the_model_has_no_notice_of(
    tmp_path: pathlib.Path,
) -> None:
    """A child that ended between two waits was missed: the second wait ran for its whole time."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    dispatcher = _dispatcher(repo, children)
    _start(dispatcher, ("2", "write a"))
    children.end("root-p1-l1")

    started = time.monotonic()
    assert child_work.wait_for(dispatcher, "", 30.0, lambda: False)
    assert time.monotonic() - started < 2.0

    assert dispatcher.settle(loop_conversation.Conversation(), 2)
    started = time.monotonic()
    assert not child_work.wait_for(dispatcher, "", 0.3, lambda: False), "it was told of this end"
    assert time.monotonic() - started >= 0.3


@pytest.mark.parametrize("now", [False, True])
@pytest.mark.parametrize("child_id", ["run-p1-l1", ""])
def test_a_pending_steer_ends_a_child_wait_without_consuming_it(
    tmp_path: pathlib.Path, now: bool, child_id: str
) -> None:
    """Plain and immediate steers end child waits without stopping the child or losing the steer."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    session_dir = tmp_path / "run"
    children = _Children(repo, "run")
    started = 0.0

    def steer() -> None:
        nonlocal started
        ipc_steer.submit_steer(session_dir, "inspect the output", now=now)
        started = time.monotonic()

    def check_wait() -> None:
        assert time.monotonic() - started < 2.0, "the pending steer did not end the 4s wait"
        assert ipc_steer.steer_request_pending(session_dir)
        assert ipc_steer.steer_interrupt_pending(session_dir) is now
        assert children.running() == ["run-p1-l1"] and children.stopped == []

    provider = _Script(
        (None, _calls(("parallel", {"task": "write a"}))),
        (steer, _calls(("read_background", {"id": child_id, "wait_s": 4}))),
        (check_wait, _calls(READ)),
    )
    wf = _harness(repo, session_dir, provider, children, max_turns=3)

    wf.run("start")

    read = _tool_answers(provider.seen[2])[-1]
    if child_id:
        assert read["id"] == child_id and read["state"] == "starting"
    else:
        assert read["children"] == ["[run-p1-l1] attempt 1 · starting: write a"]
    assert ipc_steer.read_steer_answer(session_dir) == "inspect the output"


def _say(text: str) -> provider_types.ProviderResponse:
    """A model turn of prose, with no tool call."""
    return provider_types.ProviderResponse(
        text=text,
        tool_uses=(),
        stop_reason="end_turn",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": [{"type": "text", "text": text}]},
    )


def test_finish_session_is_refused_until_every_task_has_merged(tmp_path: pathlib.Path) -> None:
    """A finish while a child runs comes back naming the child and what to do with it."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "run")
    child = "run-p1-l1"
    provider = _Script(
        (None, _calls(("parallel", {"task": "write a"}))),
        (None, _calls(("finish_session", {"summary": "done"}))),
        (lambda: children.end(child, path="a.txt"), _calls(("read_background", {"wait_s": 30}))),
        (None, _calls(("finish_session", {"summary": "done, with a.txt"}))),
    )
    wf = _harness(repo, tmp_path / "run", provider, children, max_turns=6)

    result = wf.run("start")

    assert (result.reason, result.turns) == ("finish_session", 4)
    refusal = (
        '<harness topic=\\"finish\\">finish_session refused: 1 child has pending work:\\n'
        f"- {child}: starting\\n"
        "read_background with a child's id reads it, read_background with wait_s and no id"
        " waits for the next to end, and stop_background stops one, whose work then does not"
        " merge. Tasks complete at a turn boundary after their children end, and attempts"
        " once their judges have ranked them."
    )
    assert refusal in provider.seen[2]
    assert '<harness topic=\\"parallel\\">group run-p1 complete' in provider.seen[3]
    assert (repo / "a.txt").exists() and children.stopped == []
    (refused,) = _events(tmp_path / "run", "finish.refused.children")
    assert (refused["turn"], refused["children"], refused["trigger"]) == (
        2,
        [child],
        "finish_session",
    )
    assert result.summary == "done, with a.txt"


def test_a_finish_in_the_turn_a_child_ended_waits_for_its_work_to_merge(
    tmp_path: pathlib.Path,
) -> None:
    """An ended child's work merges at the boundary: the finish before it comes back once."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "run")
    child = "run-p1-l1"
    provider = _Script(
        (None, _calls(("parallel", {"task": "write a"}))),
        (
            lambda: children.end(child, path="a.txt"),
            _calls(("read_background", {"id": child}), ("finish_session", {"summary": "early"})),
        ),
        (None, _calls(("finish_session", {"summary": "after the merge"}))),
    )
    wf = _harness(repo, tmp_path / "run", provider, children, max_turns=5)

    result = wf.run("start")

    assert (result.reason, result.summary) == ("finish_session", "after the merge")
    assert f"- {child}: ended, task pending" in provider.seen[2]
    assert '<harness topic=\\"parallel\\">group run-p1 complete' in provider.seen[2]


def test_a_prose_only_turn_does_not_end_a_run_whose_children_run(tmp_path: pathlib.Path) -> None:
    """A turn with no tool call is an end too: it is held like `finish_session`."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "run")
    child = "run-p1-l1"
    provider = _Script(
        (None, _calls(("parallel", {"task": "write a"}))),
        (None, _calls(READ)),
        (None, _calls(READ)),
        (None, _say("Waiting for the child to finish.")),
        (lambda: children.end(child, path="a.txt"), _calls(("read_background", {"wait_s": 30}))),
        (None, _calls(("finish_session", {"summary": "done"}))),
    )
    wf = _harness(repo, tmp_path / "run", provider, children, max_turns=8)

    result = wf.run("start")

    assert (result.reason, result.turns) == ("finish_session", 6)
    assert (
        '<harness topic=\\"finish\\">the run cannot end yet: 1 child has pending work:'
        in provider.seen[4]
    )
    assert f"- {child}: starting" in provider.seen[4]
    (refused,) = _events(tmp_path / "run", "finish.refused.children")
    assert (refused["turn"], refused["trigger"]) == (4, "silent_finish")


def test_a_dispatched_task_joins_the_task_graph_when_its_work_merges(
    tmp_path: pathlib.Path,
) -> None:
    """While a child works a task the graph holds no open node for it.

    An open node read as the parent's own next work: the focus banner named the child's task,
    and a second task dispatched in the same turn hung under the first.
    """
    repo = tmp_path / "repo"
    _init_repo(repo)
    layout = sessions_layout.SessionLayout(state_dir=tmp_path / "state", session_id="run")
    curator = graph_curator.GraphCurator(layout)
    children = _Children(repo, "run")

    def end_both() -> None:
        children.end("run-p1-l1", path="a.txt")
        children.end("run-p2-l1", path="b.txt")

    provider = _Script(
        (None, _calls(("parallel", {"task": "write a"}), ("parallel", {"task": "write b"}))),
        (None, _calls(READ)),
        (end_both, _calls(READ)),
        (
            None,
            _calls(*[("update_task", {"id": nid, "status": "passed"}) for nid in ("0002", "0003")]),
        ),
        (None, _calls(("finish_session", {"summary": "done"}))),
    )
    wf = _harness(repo, layout.session_dir, provider, children, max_turns=5, curator=curator)

    result = wf.run("start")

    assert result.reason == "finish_session"
    assert not any('<harness topic=\\"focus\\">Current task' in seen for seen in provider.seen[:3])
    nodes = curator.nodes()
    (root,) = [node for node in nodes.values() if node.parent_id is None]
    tasks = {node.title: node for node in nodes.values() if node.parent_id is not None}
    assert sorted(tasks) == ["write a", "write b"]
    assert all(
        (node.status, node.parent_id, bool(node.commit_sha)) == ("passed", root.id, True)
        for node in tasks.values()
    )
    records = child_dispatch.read_records(layout.session_dir)
    assert [record.node_id for record in records] == [tasks["write a"].id, tasks["write b"].id]
    assert [record.parent_node for record in records] == [root.id, root.id]


def test_the_operators_dispatch_is_a_task_only_the_operator_retires(
    tmp_path: pathlib.Path,
) -> None:
    """After a `/parallel` the model marked the task obsolete, and the run read `passed`.

    The model reads who asked and the whole task, can stop a child, and cannot retire the
    task; the dispatch still settles it when its children have ended.
    """
    repo = tmp_path / "repo"
    _init_repo(repo)
    layout = sessions_layout.SessionLayout(state_dir=tmp_path / "state", session_id="run")
    graph = graph_curator.GraphCurator(layout)
    children = _Children(repo, "run")
    child = "run-p1-l1"
    task = f"fix the parser {'x' * 400}\nand its tests"
    retire = ("update_task", {"id": "0002", "status": "obsolete", "note": "outside this request"})
    provider = _Script(
        (None, _calls(READ)),
        (None, _calls(retire, ("stop_background", {"id": child}))),
        (None, _calls(READ)),
        (None, _calls(retire, ("update_task", {"id": "0002", "status": "failed"}))),
        (None, _calls(("finish_session", {"summary": "done"}))),
    )
    wf = _harness(repo, layout.session_dir, provider, children, max_turns=5, curator=graph)
    asked = [f"/parallel {task}"]
    wf.bridge = dataclasses.replace(
        wf.bridge,
        steer_requested=lambda: bool(asked),
        steer_prompt=lambda: asked[0],
        steer_clear=asked.clear,
    )

    result = wf.run("start")

    told = json.dumps(
        '<harness topic="parallel">the operator dispatched child run-p1-l1 (starting).'
        " The budget of a started child is what this session had left: max_usd $10.00."
        " A notice arrives when the dispatch completes.\ntask: " + task.replace("\n", "\n  ")
    )
    assert told[1:-1] in provider.seen[1]
    refusal = "0002 was queued by the operator, so it is not yours to retire"
    assert provider.seen[2].count(refusal) == 1 and provider.seen[4].count(refusal) == 2
    assert children.stopped == [child]
    assert "Task 0002 awaits your mark." in provider.seen[3]
    node = graph.nodes()["0002"]
    assert (node.status, node.created_by) == ("failed", "user")
    assert f"{child} stopped by its parent" in node.notes
    # The focus banner quotes an operator task's rationale as the operator's words.
    assert node.title.startswith("fix the parser") and node.rationale == task
    assert result.reason == "finish_session"


@pytest.mark.parametrize(
    ("caps", "first", "later"),
    [
        ((-1.0, -1, 1.0), "max_plan_points 1", "max_plan_points 1"),
        (
            (2.5, 5000, 0.5),
            "max_plan_points 0.5, max_usd $2.50, max_tokens_fallback 5000",
            "max_plan_points 0.5, max_usd $2.00, max_tokens_fallback 5000",
        ),
        ((0.0, 5000, -1.0), "max_tokens_fallback 5000", "max_tokens_fallback 5000"),
        ((-1.0, -1, -1.0), "", ""),
        (None, "", ""),
    ],
    ids=["plan", "every cap", "a cap of 0", "uncapped", "no meter"],
)
def test_a_parent_reads_the_budget_of_each_child_it_starts(
    tmp_path: pathlib.Path, caps: tuple[float, int, float] | None, first: str, later: str
) -> None:
    """Two children ended `budget exhausted` under a cap of 1 point that nothing had named.

    A queued child gets its caps when it starts, so the call that queues it names none.
    """
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "root")
    meter = None
    if caps is not None:
        meter = agent6_budget.BudgetTracker(
            max_usd=caps[0], max_tokens_fallback=caps[1], max_plan_points=caps[2]
        )
    dispatcher = _dispatcher(repo, children, budget=meter)
    dispatcher.concurrency = 1
    conversation = loop_conversation.Conversation()

    def start(task: str) -> child_records.Started:
        return dispatcher.dispatch(
            conversation,
            1,
            loop_state.LoopState(original_task="t", execution_id="exec-1", tool_calls=0),
            [directive.Segment(spec="", task=task)],
            source="model",
        )

    left = "is what this session had left"
    stated = f" The budget of a started child {left}: {first}." if first else ""
    closing = "A notice arrives when the dispatch completes."
    one, two = "root-p1-l1", "root-p2-l1"
    assert start("count").message == (
        f"[parallel] dispatched child {one} (starting).{stated} {closing}"
    )
    assert start("sort").message == f"[parallel] dispatched child {two} (queued). {closing}"
    children.stop(one)
    dispatcher.settle(conversation, 2)
    children.end(two)
    dispatcher.settle(conversation, 3)
    # Each of the two spent a quarter of a dollar.
    stated = f" Its budget {left}: {later}." if later else ""
    assert child_work.steer(dispatcher, one, "count again") == (
        f"[parallel] child {one} is starting in its kept clone.{stated} A notice arrives if the"
        " child cannot start. read_background shows the child's state."
    )
    children.end(one)
    dispatcher.close(4)


def _listed_task(
    tmp_path: pathlib.Path,
) -> tuple[loop.Harness, _Children, graph_curator.GraphCurator]:
    repo = tmp_path / "repo"
    _init_repo(repo)
    layout = sessions_layout.SessionLayout(state_dir=tmp_path / "state", session_id="run")
    graph = graph_curator.GraphCurator(layout)
    for parent, title in ((None, "Root"), ("0001", "Listed task")):
        graph.add_subtask(
            models.AddSubtaskIntent(
                parent_id=parent, draft=models.TaskNodeDraft(title=title, created_by="worker")
            )
        )
    children = _Children(repo, "run")
    wf = _harness(repo, layout.session_dir, _Script(), children, curator=graph, max_turns=2)
    wf.tool_turn = (
        loop_conversation.Conversation(),
        loop_state.LoopState(original_task="t", tool_calls=0, root_task_id="0001"),
        1,
    )
    return wf, children, graph


def test_a_child_whose_clone_failed_leaves_its_task_available(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The watch's launch failure left the task awaiting a mark; a refused group left it free.

    Both launch failures start nothing, so both leave the task available.
    """
    wf, _children, graph = _listed_task(tmp_path)
    repo = tmp_path / "repo"

    def no_clone(
        origin: pathlib.Path, worktree: pathlib.Path, *, holding: str | None, copy_objects: bool
    ) -> None:
        raise child_repo.ChildRepoError("git clone failed: disk full")

    monkeypatch.setattr(child_repo, "clone_worktree", no_clone)
    wf.parallel.child_spawner = app_children.build_child_spawner(
        child_env.config(),
        repo,
        graph.layout.state_dir,
        explicit_leaves=frozenset(),
        parent_session_id="run",
        runtime=cli_parallel.child_runtime(),
    )
    work = child_work.ChildWork(wf)
    result = work.start("", "", task_id="0002")
    assert result.children == ("run-p1-l1",)
    assert wf.tool_turn
    conversation, _, _ = wf.tool_turn
    work.wait("run-p1-l1", 10, lambda: False)
    assert wf.parallel.settle(conversation, 2)
    (child,) = child_dispatch.read_records(graph.layout.session_dir)[0].children
    assert child.end == child_records.ChildEnd("never_started", error="git clone failed: disk full")
    assert "awaits your mark" not in str(conversation.to_wire())
    assert "Task 0002 stays open." in str(conversation.to_wire())
    # The watch can report the clone failure before dispatch reads the child's state.
    assert result.message.startswith(
        (
            "[parallel] dispatched child run-p1-l1 (starting).",
            "[parallel] dispatched child run-p1-l1 (never_started).",
        )
    )
    assert result.summary() == "dispatched 1"
    assert [line.state for line in work.roster()] == ["never started: git clone failed: disk full"]
    node = graph.nodes()["0002"]
    assert (node.status, node.held_by, node.awaiting_mark) == ("pending", (), False)


def test_a_listed_task_is_held_before_launch_and_free_after_a_refusal(
    tmp_path: pathlib.Path,
) -> None:
    wf, children, graph = _listed_task(tmp_path)
    work = child_work.ChildWork(wf)
    seen: list[tuple[str, ...]] = []

    def refuse(
        children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.StartedChild]:
        seen.append(graph.nodes()["0002"].held_by)
        raise OSError("no clone")

    for invalid in ("0001", "unknown"):
        assert not work.start("", "", task_id=invalid).children
    wf.parallel.child_spawner = refuse
    assert not work.start("", "", task_id="0002").children
    node = graph.nodes()["0002"]
    assert (seen, node.status, node.held_by) == ([("run-p1-l1",)], "pending", ())
    # The refused child read `ended, task pending`, and its record stayed unsettled.
    assert [line.state for line in work.roster()] == ["never started: no clone"]
    (refused,) = child_dispatch.read_records(graph.layout.session_dir)[0].children
    assert refused.settled and refused.usage == child_dispatch.UsageRecord(
        usd=0.0, model_tokens=token_usage.ZERO
    )
    wf.parallel.child_spawner = children
    assert work.start("", "2", task_id="0002").children == ("run-p2-l1", "run-p2-l2")
    assert "held by run-p2-l1, run-p2-l2" in work.start("", "", task_id="0002").message
    with pytest.raises(graph_curator.CuratorError, match="held by"):
        graph.update_status(models.UpdateStatusIntent(id="0002", new_status="passed"))
    assert work.roster()[0].holds_task is None
    assert [(line.id, line.holds_task) for line in work.roster()[1:]] == [
        ("run-p2-l1", "0002"),
        ("run-p2-l2", "0002"),
    ]
    wf.parallel.close(2)
    node = graph.nodes()["0002"]
    assert (node.held_by, node.status, node.awaiting_mark) == ((), "pending", True)


def test_resume_releases_a_prelaunch_hold_without_reusing_its_child_id(
    tmp_path: pathlib.Path,
) -> None:
    wf, children, graph = _listed_task(tmp_path)
    work = child_work.ChildWork(wf)

    class Crash(BaseException):
        pass

    def crash(*args: Any, **kwargs: Any) -> None:
        raise Crash

    wf.parallel.save_snapshot = crash
    with pytest.raises(Crash):
        work.start("", "", task_id="0002")
    assert graph.nodes()["0002"].held_by == ("run-p1-l1",)
    # Resume from the snapshot preceding the prepared record.
    conversation = loop_conversation.Conversation()
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    wf.tool_turn = conversation, state, 2
    wf.parallel.child_recoverer = lambda group, children: []
    parallel_recovery.reconcile(wf.parallel, state, conversation, turn=1)
    assert not children.tasks
    node = graph.nodes()["0002"]
    assert (node.status, node.held_by) == ("pending", ())
    wf.parallel.save_snapshot = _noop
    assert work.start("", "", task_id="0002").children == ("run-p2-l1",)
    children.stop("run-p2-l1")
    wf.parallel.settle(conversation, 3)
    assert graph.nodes()["0002"].status == "pending" and graph.nodes()["0002"].awaiting_mark


def test_handing_off_the_only_ready_task_clears_the_parent_cursor_and_checkpoint(
    tmp_path: pathlib.Path,
) -> None:
    """The parent's graph and its later edit do not name the task its child holds."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    layout = sessions_layout.SessionLayout(state_dir=tmp_path / "state", session_id="run")
    graph = graph_curator.GraphCurator(layout)
    children = _Children(repo, "run")
    cursors: list[str | None] = []
    provider = _Script(
        (None, _calls(("add_task", {"title": "Count pears"}))),
        (None, _calls(("parallel", {"task_id": "0002"}))),
        (
            lambda: cursors.append(graph.cursor()),
            _calls(("apply_edit", {"path": "basket", "new_string": "label"})),
        ),
        (lambda: children.end("run-p1-l1"), _calls(READ)),
        (
            None,
            _calls(
                ("update_task", {"id": "0002", "status": "passed"}),
                ("finish_session", {"summary": "Counted"}),
            ),
        ),
    )
    wf = _harness(repo, layout.session_dir, provider, children, max_turns=5, curator=graph)
    assert wf.run("Inventory").reason == "finish_session"
    held = [
        row
        for row in _events(layout.session_dir, "graph.update")
        if row["nodes"].get("0002", {}).get("held_by") == ["run-p1-l1"]
    ]
    (checkpoint,) = _events(layout.session_dir, "checkpoint.committed")
    assert held and all(row["cursor"] is None for row in held)
    assert cursors == [None]
    assert not checkpoint["task_id"]
    assert "Agent6-Task:" not in _git(repo, "show", "-s", "--format=%B", checkpoint["sha"])


def test_handoff_resets_the_stuck_count_and_refuses_a_second_owner(tmp_path: pathlib.Path) -> None:
    wf, children, graph = _listed_task(tmp_path)
    work = child_work.ChildWork(wf)
    assert wf.tool_turn
    conversation, state, turn = wf.tool_turn
    for title, deps in (("Next", ()), ("Blocked", ("0002",))):
        graph.add_subtask(
            models.AddSubtaskIntent(
                parent_id="0001",
                draft=models.TaskNodeDraft(title=title, created_by="worker", depends_on=deps),
            )
        )
    assert not work.start("", "", task_id="0004").children
    state.focus.last_focus_id = "0002"
    interval = 20  # the notice is off by default
    state.focus.turns_on_task = interval - 1
    (child,) = work.start("", "", task_id="0002").children
    nodes = graph.nodes()
    assert dag_focus.current_task_id(nodes, "0002") == "0003"
    assert guards.stuck_on_task(state, "0003", nodes["0003"], nodes, interval) is None
    assert state.focus.turns_on_task == 0
    children.stop(child)
    wf.parallel.settle(conversation, turn)
    graph.update_status(models.UpdateStatusIntent(id="0002", new_status="pending"))
    (retry,) = work.start("", "", task_id="0002").children
    with pytest.raises(tool_errors.ToolError, match=f"held by {retry}"):
        work.steer(child, "Continue the old attempt")
    assert graph.nodes()["0002"].held_by == (retry,)


def test_unwritable_attached_dispatch_refuses_before_launch(tmp_path: pathlib.Path) -> None:
    """An error writing the node id escaped the refusal path."""
    wf, children, graph = _listed_task(tmp_path)
    write = child_dispatch.write_record

    def refuse(
        directory: pathlib.Path, record: child_dispatch.DispatchRecord, *, now: float
    ) -> None:
        if record.node_id:
            raise OSError("disk full")
        write(directory, record, now=now)

    with mock.patch.object(child_dispatch, "write_record", refuse):
        result = child_work.ChildWork(wf).start("Inventory", "")
    assert not result.children and not children.tasks
    assert "disk full" in result.message and "Task 0003 stays open." in result.message
    assert not child_dispatch.read_records(graph.layout.session_dir)


@pytest.mark.parametrize("interrupted", [False, True])
def test_unstarted_text_dispatch_names_its_open_task(
    tmp_path: pathlib.Path, interrupted: bool
) -> None:
    """A launch failure left an unnamed open node blocking finish."""
    wf, _, graph = _listed_task(tmp_path)
    work = child_work.ChildWork(wf)
    if interrupted:
        wf.parallel.save_snapshot = mock.Mock(side_effect=InterruptedError)
        with pytest.raises(InterruptedError):
            work.start("Inventory", "")
        conversation = loop_conversation.Conversation()
        state = loop_state.LoopState(original_task="t", tool_calls=0)
        wf.parallel.child_recoverer = lambda group, children: []
        parallel_recovery.reconcile(wf.parallel, state, conversation, turn=1)
        message = str(conversation.to_wire())
    else:
        wf.parallel.child_spawner = mock.Mock(side_effect=OSError("no clone"))
        message = work.start("Inventory", "").message
    (task,) = graph.get("0002").children
    node = graph.nodes()[task]
    assert (node.status, node.held_by, node.awaiting_mark) == ("pending", (), False)
    notice = f"Task {task} stays open."
    assert notice in message and notice in wf.parallel.record("run-p1").message


def test_a_text_dispatch_keeps_its_place_under_an_unheld_parent(tmp_path: pathlib.Path) -> None:
    wf, children, graph = _listed_task(tmp_path)
    work = child_work.ChildWork(wf)
    (text,) = work.start("Read the inventory", "").children
    refused = work.start("", "", task_id="0002")
    children.end(text, path="inventory")
    assert wf.tool_turn
    wf.parallel.settle(wf.tool_turn[0], 2)
    (nested,) = graph.get("0002").children
    assert graph.nodes()[nested].awaiting_mark
    assert not work.start("", "", task_id="0002").children
    graph.update_status(models.UpdateStatusIntent(id=nested, new_status="passed"))
    assert not refused.children and "not a ready ordinary subtask" in refused.message
    assert work.start("", "", task_id="0002").children


def test_a_child_can_continue_without_reopening_its_passed_task(tmp_path: pathlib.Path) -> None:
    wf, children, graph = _listed_task(tmp_path)
    wf.parallel.chain = dataclasses.replace(wf.parallel.chain, ref=None, model_git=True)
    work = child_work.ChildWork(wf)
    assert wf.tool_turn
    conversation = wf.tool_turn[0]
    (sid,) = work.start("", "", task_id="0002").children
    children.end(sid, path="first")
    wf.parallel.settle(conversation, 2)
    graph.update_status(models.UpdateStatusIntent(id="0002", new_status="passed"))
    before = graph.nodes()["0002"]
    assert before.status == "passed"
    assert "is starting" in work.steer(sid, "Check the count again")
    assert graph.nodes()["0002"] == before and not work.roster()[0].holds_task
    children.stop(sid, path="")
    wf.parallel.settle(conversation, 3)
    assert graph.nodes()["0002"] == before


@pytest.mark.parametrize("stopped", [False, True])
def test_a_requested_merge_records_the_sha_only_on_an_open_task(
    tmp_path: pathlib.Path, stopped: bool
) -> None:
    """An open task records a merge. A merge after the parent marked the task stays detached."""
    wf, children, graph = _listed_task(tmp_path)
    work = child_work.ChildWork(wf)
    assert wf.tool_turn
    conversation = wf.tool_turn[0]
    (sid,) = work.start("", "", task_id="0002").children
    children.stop(sid, path="")
    wf.parallel.settle(conversation, 2)
    work.steer(sid, "Count the pears")
    if stopped:
        children.stop(sid, path="pears")
    else:
        children.end(sid, path="pears")
    wf.parallel.settle(conversation, 3)
    if stopped:
        graph.update_status(models.UpdateStatusIntent(id="0002", new_status="pending"))
        (retry,) = work.start("", "", task_id="0002").children
        children.end(retry, path="count")
        wf.parallel.settle(conversation, 4)
        graph.update_status(models.UpdateStatusIntent(id="0002", new_status="passed"))
    before = graph.get("0002")
    assert bool(before.commit_sha) is stopped
    work.merge(sid)
    wf.parallel.settle(conversation, 5)
    assert (children.repo / "pears").is_file()
    after = graph.get("0002")
    if stopped:
        assert after == before
    else:
        assert after.status == "pending" and after.commit_sha == wf.parallel.chain.tip()


def test_merging_a_stopped_attempt_preserves_its_siblings_task(tmp_path: pathlib.Path) -> None:
    """Neither a stopped attempt nor a retained continuation changes a passed task."""
    wf, children, graph = _listed_task(tmp_path)
    work = child_work.ChildWork(wf)
    assert wf.tool_turn
    conversation = wf.tool_turn[0]
    first, second = work.start("", "2", task_id="0002").children
    children.stop(first, path="")
    children.stop(second, path="basket")
    wf.parallel.settle(conversation, 2)
    assert graph.nodes()["0002"].awaiting_mark
    work.steer(first, "Count the pears")
    children.end(first, path="pears")
    wf.parallel.settle(conversation, 3)
    graph.update_status(models.UpdateStatusIntent(id="0002", new_status="passed"))
    passed = graph.nodes()["0002"]
    assert passed.status == "passed" and not passed.commit_sha

    work.merge(second)
    assert graph.nodes()["0002"] == passed
    wf.parallel.settle(conversation, 4)
    assert (children.repo / "basket").is_file() and graph.nodes()["0002"] == passed
    work.merge(first)
    wf.parallel.settle(conversation, 5)
    assert (children.repo / "pears").is_file()
    assert graph.nodes()["0002"] == passed


def test_close_reports_only_children_whose_tasks_await_resume(tmp_path: pathlib.Path) -> None:
    wf, children, graph = _listed_task(tmp_path)
    (sid,) = child_work.ChildWork(wf).start("", "", task_id="0002").children
    children.stop(sid)
    assert wf.parallel.close(1) == ((), ())
    assert graph.nodes()["0002"].awaiting_mark


def test_a_refusal_interrupted_before_return_can_be_retried(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wf, children, graph = _listed_task(tmp_path)
    work = child_work.ChildWork(wf)

    def refuse(
        children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.StartedChild]:
        raise OSError("no clone")

    def interrupt(*args: Any, **kwargs: Any) -> None:
        raise InterruptedError("before complete")

    wf.parallel.child_spawner = refuse
    with monkeypatch.context() as patch:
        patch.setattr(parallel_dispatch.ParallelDispatcher, "record_return", interrupt)
        with pytest.raises(InterruptedError):
            work.start("", "", task_id="0002")
    assert wf.tool_turn
    conversation, state, turn = wf.tool_turn
    wf.parallel.child_spawner = children
    wf.parallel.child_recoverer = lambda group, children: []
    parallel_recovery.reconcile(wf.parallel, state, conversation, turn=turn)
    assert not children.tasks
    assert graph.nodes()["0002"].status == "pending" and not graph.nodes()["0002"].held_by
    assert work.start("", "", task_id="0002").children == ("run-p2-l1",)


@pytest.mark.parametrize("merge_first", [False, True])
def test_a_retry_and_a_merge_cannot_own_one_task(tmp_path: pathlib.Path, merge_first: bool) -> None:
    wf, children, graph = _listed_task(tmp_path)
    work = child_work.ChildWork(wf)
    assert wf.tool_turn
    conversation = wf.tool_turn[0]
    (old,) = work.start("", "", task_id="0002").children
    children.stop(old)
    wf.parallel.settle(conversation, 2)
    graph.update_status(models.UpdateStatusIntent(id="0002", new_status="pending"))
    if merge_first:
        assert "next turn boundary" in work.merge(old)
        assert not work.start("", "", task_id="0002").children
        assert graph.nodes()["0002"].held_by == (old,)
        wf.parallel.settle(conversation, 3)
        node = graph.nodes()["0002"]
        assert node.awaiting_mark and node.status == "pending" and node.commit_sha
    else:
        (retry,) = work.start("", "", task_id="0002").children
        with pytest.raises(tool_errors.ToolError, match=f"held by {retry}"):
            work.merge(old)
        wf.parallel.settle(conversation, 3)
        node = graph.nodes()["0002"]
        assert node.held_by == (retry,) and not node.commit_sha


def test_a_merge_at_the_runs_last_boundary_is_in_the_snapshot_a_resume_reads(
    tmp_path: pathlib.Path,
) -> None:
    """A notice told at a boundary is in the resume snapshot, as its record says.

    The record said delivered while the snapshot predated the notice: a run that ended at
    that boundary resumed with a model that never heard its child's work had merged.
    """
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "run")
    child = "run-p1-l1"
    provider = _Script(
        (None, _calls(("parallel", {"task": "write a"}))),
        (lambda: children.end(child, path="a.txt", report="wrote a"), _calls(READ)),
    )
    wf = _harness(repo, tmp_path / "run", provider, children, max_turns=2)

    result = wf.run("start")

    assert result.reason == "max_turns"
    (record,) = child_dispatch.read_records(tmp_path / "run")
    assert (record.state, record.delivered, record.children[0].reported) == ("complete", True, True)
    resumed = _Script((None, _calls(("finish_session", {"summary": "done"}))))
    _harness(repo, tmp_path / "run", resumed, _Children(repo, "run"), max_turns=2).resume()
    assert (
        f'<harness topic=\\"parallel\\">child {child} finished.'
        f" agent6/{child} holds 1 commit.\\nsummary: wrote a" in resumed.seen[0]
    )
    assert resumed.seen[0].count('<harness topic=\\"parallel\\">group run-p1 complete') == 1


def test_an_end_is_held_while_attempts_are_ranked_and_a_wait_waits_for_their_judge(
    tmp_path: pathlib.Path,
) -> None:
    """The judges run while the parent takes turns; the task merges the boundary after they end.

    The parent's turn waited inside the merge for one model call that ranked the attempts.
    """
    repo = tmp_path / "repo"
    _init_repo(repo)
    children = _Children(repo, "run")
    one, two, judge = "run-p1-l1", "run-p1-l2", "run-rp1-l1"

    def end_attempts() -> None:
        children.end(one, path="x.txt", text="one\n")
        children.end(two, path="x.txt", text="two\n")

    def end_judge_soon() -> None:
        threading.Timer(0.3, lambda: children.end(judge)).start()

    provider = _Script(
        (None, _calls(("parallel", {"task": "rewrite it", "spec": "2"}))),
        (end_attempts, _calls(READ)),
        (None, _calls(("finish_session", {"summary": "too early"}))),
        (end_judge_soon, _calls(("read_background", {"wait_s": 30}))),
        (None, _calls(("finish_session", {"summary": "ranked and merged"}))),
    )
    wf = _harness(repo, tmp_path / "run", provider, children, max_turns=6, judges=("default",))

    started = time.monotonic()
    result = wf.run("start")

    assert (result.reason, result.turns, result.summary) == (
        "finish_session",
        5,
        "ranked and merged",
    )
    assert time.monotonic() - started < 20.0, "the wait ended with the judge, not at its 30 seconds"
    # The judge is a reviewer child the run started once both attempts had ended.
    assert children.tasks[judge] == "Rank 2 attempts"
    assert '<harness topic=\\"parallel\\">group' not in provider.seen[2]
    # The finish in the turn after came back: both attempts were being ranked.
    refusal = provider.seen[3]
    assert (
        '<harness topic=\\"finish\\">finish_session refused: 2 children have pending work:'
        in refusal
    )
    assert f"- {one}: being ranked" in refusal and f"- {two}: being ranked" in refusal
    assert "and attempts once their judges have ranked them." in refusal
    # The wait for the next to end waited for the judge; its end ranked and merged the task.
    last = provider.seen[4]
    assert '<harness topic=\\"parallel\\">group run-p1 complete (2 children)' in last
    assert (
        "Ranked by verify result, then cost: no judge gave a usable order (default: it left"
        " no verdict)." in last
    )
    assert (repo / "x.txt").read_text(encoding="utf-8") == "one\n"
    states = {
        record.identity: record.state for record in child_dispatch.read_records(tmp_path / "run")
    }
    assert states == {"run-p1": "complete", "run-rp1": "complete"}


def test_pause_stop_ends_a_live_child_with_the_parent(tmp_path: pathlib.Path) -> None:
    """The pause menu publishes only the parent's abort. Teardown must stop its child."""
    import os

    from agent6 import paths
    from agent6.sessions import process
    from agent6.ui.cli import steer_menu

    repo = tmp_path / "repo"
    _init_repo(repo)
    run = sessions_layout.SessionLayout(paths.state_dir(repo), "run")
    run.ensure()
    children = _Children(repo, run.session_id)

    def pause() -> None:
        assert children.running() == ["run-p1-l1"]
        assert steer_menu.pause_menu(run.session_dir, input_fn=lambda _: "/stop") == ""

    provider = _Script((None, _calls(("parallel", {"task": "write a"}))), (pause, _calls(READ)))
    wf = _harness(repo, run.session_dir, provider, children, max_turns=2)
    process.write_worker_pid(run.session_dir, os.getpid(), wf.execution_id)
    wf.bridge = dataclasses.replace(wf.bridge, stop=wf.dispatcher.stop)
    result = wf.run("start")
    assert result.reason == "steer_abort"
    assert children.stopped == ["run-p1-l1"] and not children.running()


def test_failed_background_stop_reaches_both_readers_and_allows_retry(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unconfirmed stop vanished and hid a live command from a second /stop."""
    import os

    from agent6 import kinds, paths
    from agent6.sandbox import jail_session
    from agent6.sessions import process
    from agent6.ui import directive_actions

    repo = tmp_path / "repo"
    _init_repo(repo)
    run = sessions_layout.SessionLayout(paths.state_dir(repo), "run")
    run.ensure()
    directory = run.session_dir
    failure = "Stop failed for background command bg1: cleanup unconfirmed"

    def request() -> None:
        assert directive_actions.submit_composer_line(directory, "/stop bg1")[0]

    def retry() -> None:
        assert failure in provider.seen[-1]
        assert "The operator stopped background command bg1" not in provider.seen[-1]
        rows = [json.loads(line) for line in run.logs_path.read_text().splitlines()]
        assert [r["text"] for r in rows if r["type"] == "steer.feedback"] == [failure]
        assert not ipc.read_background_stops(directory)
        assert wf.dispatcher.running_commands() == 1
        request()

    provider = _Script((request, _calls(READ)), (retry, _calls(READ)), (None, _calls(READ)))
    wf = _harness(repo, directory, provider, _Children(repo, "run"), max_turns=3)
    process.write_worker_pid(directory, os.getpid(), wf.execution_id)
    shells = wf.dispatcher.tool_context().get_background()
    stop = jail_session.JailSession.stop_background

    def fail_once(session: jail_session.JailSession, handle: str) -> jail_session.Stopped:
        monkeypatch.setattr(jail_session.JailSession, "stop_background", stop)
        return jail_session.Stopped(None, frozenset(), error="cleanup unconfirmed")

    try:
        shells.start(
            ("/bin/sleep", "60"),
            lambda argv, rw: kinds.JailPolicy(
                cwd=repo, argv=argv, isolation="none", extra_rw_paths=rw
            ),
        )
        monkeypatch.setattr(jail_session.JailSession, "stop_background", fail_once)
        wf.run("start")
        assert provider.seen[-1].count(failure) == 1
        assert provider.seen[-1].count("The operator stopped background command bg1.") == 1
        assert shells.roster()[0].state == "stopped"
    finally:
        wf.dispatcher.close()


def test_worker_stops_commands_before_the_next_request(tmp_path: pathlib.Path) -> None:
    """A stop during a reply waits for its boundary, never kills a sibling or repeats a notice."""
    import os

    from agent6 import kinds, paths
    from agent6.sessions import process
    from agent6.ui import directive_actions

    repo = tmp_path / "repo"
    _init_repo(repo)
    run = sessions_layout.SessionLayout(paths.state_dir(repo), "run")
    run.ensure()
    directory = run.session_dir

    def policy(argv: tuple[str, ...], rw: tuple[pathlib.Path, ...]) -> kinds.JailPolicy:
        return kinds.JailPolicy(cwd=repo, argv=argv, isolation="none", extra_rw_paths=rw)

    def request() -> None:
        for target in ("bg1", "bg2"):
            assert directive_actions.submit_composer_line(directory, f"/stop {target}")[0]
        assert ipc.request_background_stop(directory, "bg4")  # ended
        assert ipc.request_background_stop(directory, "bg5")  # absent
        assert wf.dispatcher.running_commands() == 3

    def check() -> None:
        assert [row.state for row in shells.roster()] == ["stopped", "stopped", "running", "exited"]
        assert not (directory / "background-stop.request").exists()

    provider = _Script((request, _calls(READ)), (check, _calls(READ)), (check, _calls(READ)))
    wf = _harness(repo, directory, provider, _Children(repo, "run"), max_turns=3)
    process.write_worker_pid(directory, os.getpid(), wf.execution_id)
    shells = wf.dispatcher.tool_context().get_background()
    try:
        for _ in range(3):
            shells.start(("/bin/sleep", "60"), policy)
        short = shells.start(("/bin/true",), policy)
        assert shells.read(short.id, tail_lines=1, wait_s=5)[0].state == "exited"
        wf.run("start")
        assert len(provider.seen) == 3
        for wire in provider.seen[1:]:
            assert wire.count("The operator stopped background command") == 2
            for target in ("bg1", "bg2"):
                notice = (
                    '<harness topic="tool">The operator stopped background command '
                    f"{target}.</harness>"
                )
                assert wire.count(json.dumps(notice)[1:-1]) == 1
            assert wire.rindex("The operator stopped") < wire.index(
                "running background commands=1;"
            )
    finally:
        wf.dispatcher.close()


@pytest.mark.parametrize(
    ("outcome", "notice"),
    [
        ("exit", "Background command bg1 exited with code 2."),
        ("signal", "Background command bg1 exited with code 143."),
        ("no code", "Background command bg1 died."),
        ("unknown", ""),
        ("stop", "Background command bg1 stopped."),
        ("operator", "The operator stopped background command bg1."),
        ("detached", ""),
    ],
)
def test_the_model_hears_the_observed_background_end_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, outcome: str, notice: str
) -> None:
    """Only the command the operator moved gets an end notice alongside the next turn's count."""
    import os

    from agent6.sandbox import jail_session
    from agent6.sessions import process
    from agent6.ui import directive_actions

    repo = tmp_path / "repo"
    _init_repo(repo)
    directory = tmp_path / "run"
    end = "kill -TERM $$" if outcome == "signal" else "exit 2"
    script = f"while [ ! -f release ]; do sleep 0.02; done; echo finished; {end}"

    def move() -> None:
        assert directive_actions.submit_composer_line(directory, "/background")[0]

    def finish() -> None:
        if outcome in ("no code", "unknown"):
            real_status = jail_session.JailSession.status_background

            def status(
                session: jail_session.JailSession, handle: str
            ) -> jail_session.BackgroundStatus:
                answer = real_status(session, handle)
                if answer.running:
                    return answer
                return jail_session.BackgroundStatus(
                    False, None, "lost" if outcome == "unknown" else ""
                )

            monkeypatch.setattr(jail_session.JailSession, "status_background", status)
        if outcome == "operator":
            assert directive_actions.submit_composer_line(directory, "/stop bg1")[0]
        elif outcome != "stop":
            (repo / "release").touch()

    action = ("read_background", {"id": "bg1", "wait_s": 5})
    if outcome == "stop":
        action = ("stop_background", {"id": "bg1"})
    elif outcome == "operator":
        action = READ
    provider = _Script(
        (
            None,
            _calls(
                (
                    "run_command",
                    {"argv": ["/bin/sh", "-c", script], "background": outcome == "detached"},
                )
            ),
        ),
        (finish, _calls(action)),
        (None, _calls(READ)),
        (None, _calls(READ)),
    )
    wf = _harness(repo, directory, provider, _Children(repo, "run"), max_turns=4, commands=True)
    process.write_worker_pid(directory, os.getpid(), wf.execution_id)
    wf.dispatcher.command_pause = move
    try:
        wf.run("start")
        assert len(_events(directory, "command.ended")) == int(outcome != "unknown")
    finally:
        wf.dispatcher.close()
    assert len(provider.seen) == 4
    assert "running background commands=1;" in provider.seen[1]
    assert "Background command bg1" not in provider.seen[1]
    for request in provider.seen[2:]:
        assert "running background commands=0;" in request
        assert request.count("Background command bg1") == int(notice.startswith("Background"))
        if notice:
            line = f'<harness topic="tool">{notice}</harness>'
            assert request.count(json.dumps(line)[1:-1]) == 1


def test_an_urgent_steer_during_a_command_is_in_the_next_request_after_its_result(
    tmp_path: pathlib.Path,
) -> None:
    """`/now TEXT` sent while a command ran reached the model when the command checked in.

    The command moves to the background as for `/background`: its result says who moved it,
    TEXT follows the result in the same request, and a later request holds the command's end.
    """
    from agent6.ui import directive_actions, steer

    repo = tmp_path / "repo"
    _init_repo(repo)
    directory = tmp_path / "run"
    script = "while [ ! -f release ]; do sleep 0.02; done; exit 2"
    filed: list[float] = []

    def steer_now() -> None:
        """Send the line at the first poll of the command's wait; end a wait that goes on."""
        if not filed:
            assert directive_actions.submit_composer_line(directory, "/now focus on the parser")[0]
            filed.append(time.monotonic())
        elif time.monotonic() - filed[0] > 5:
            (repo / "release").touch()

    provider = _Script(
        (None, _calls(("run_command", {"argv": ["/bin/sh", "-c", script]}))),
        ((repo / "release").touch, _calls(("read_background", {"id": "bg1", "wait_s": 5}))),
        (None, _calls(READ)),
    )
    wf = _harness(repo, directory, provider, _Children(repo, "run"), max_turns=3, commands=True)
    bridge = steer.file_bridge_steer(directory)
    wf.bridge = dataclasses.replace(
        wf.bridge,
        steer_requested=bridge.requested,
        steer_prompt=bridge.prompt,
        steer_clear=bridge.clear,
        should_interrupt=bridge.interrupt,
    )
    wf.dispatcher.command_pause = steer_now
    try:
        wf.run("start")
    finally:
        bridge.restore()
        wf.dispatcher.close()
    assert len(provider.seen) == 3
    blocks = [block for message in json.loads(provider.seen[1]) for block in message["content"]]
    (at,) = [i for i, block in enumerate(blocks) if block["type"] == "tool_result"]
    result = json.loads(blocks[at]["content"])
    assert result["returncode"] is None and result["still_running"] is True
    assert result["background_id"] == "bg1" and result["moved_by_operator"] is True
    said = "OPERATOR STEERING (a mid-run instruction from the operator):\nfocus on the parser"
    assert blocks[at + 1]["text"] == said
    assert not ipc_steer.steer_request_pending(directory)
    assert "Background command bg1" not in provider.seen[1]
    ended = '<harness topic="tool">Background command bg1 exited with code 2.</harness>'
    assert provider.seen[2].count(json.dumps(ended)[1:-1]) == 1
