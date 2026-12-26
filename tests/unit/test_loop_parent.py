# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Parent dispatch: `/parallel` steer dispatches children.

A fake provider fires the steer once, and a fake group spawner fabricates real mergeable branches in
the parent's tmp repo, so parse, the dirty-tree gate, the merge at the next turn boundary, DAG
notes, events and the notices run end-to-end. The fake's children have ended when it returns:
the steer merges at turn 1's boundary, their work at turn 2's, and turn 3's call reads the notices.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import datetime
import functools
import json
import pathlib
import subprocess
import threading
import types
from typing import Any
from unittest import mock

import pytest

from agent6 import budget_usage, child_records, directive, kinds
from agent6.app import finalize
from agent6.app.parallel import children, relay
from agent6.config import model as config_model
from agent6.graph import curator, models
from agent6.harness import driver_parts, loop, operator_bridge, provider_call, run_chain
from agent6.harness.parallel import merge as parallel_merge
from agent6.providers import provider_types
from agent6.sessions import child_dispatch, event_log, ipc, journal
from agent6.sessions import layout as sessions_layout
from agent6.tools import operator_prompts
from agent6.tools import results as tools_results
from agent6.ui import directive_actions, steer
from agent6.ui.cli import parallel as cli_parallel
from agent6.vcs.git import merge_ops, ref_read
from agent6.viewmodel import transcript as viewmodel_transcript
from tests import child_env, harness_env
from tests.unit import test_child_watch


def _silent(_msg: str) -> None:
    return None


# The `/parallel` grammar is covered in test_directive.py; this drives the dispatch phase.


# Loop-driving harness.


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


def _head(repo: pathlib.Path) -> str:
    return _git(repo, "rev-parse", "HEAD")


def _resp_tool(name: str, args: dict[str, Any], tu_id: str) -> provider_types.ProviderResponse:
    block = {"type": "tool_use", "id": tu_id, "name": name, "input": args}
    return provider_types.ProviderResponse(
        text="",
        tool_uses=({"id": tu_id, "name": name, "input": args},),
        stop_reason="tool_use",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": [block]},
    )


class _OneShotSteer:
    """Steer that fires exactly once (the first boundary poll), returning *text*."""

    def __init__(self, text: str) -> None:
        self.text = text
        self._fired = False

    def requested(self) -> bool:
        return not self._fired

    def prompt(self) -> str:
        return self.text

    def clear(self) -> None:
        self._fired = True


class _FakeGraph:
    """A minimal in-memory curator recording add, update and record_commit.

    It refuses an unknown parent and links a child into its parent, as the curator does.
    """

    def __init__(self) -> None:
        self._seq = 0
        self.entries: dict[str, models.TaskNode] = {}
        self.commit_calls: list[tuple[str, str]] = []
        self.graph_version = 0

    def nodes(self) -> dict[str, models.TaskNode]:
        return dict(self.entries)

    def get(self, node_id: str) -> models.TaskNode:
        return self.entries[node_id]

    def cursor(self) -> str | None:
        return None

    def set_cursor(self, node_id: str | None) -> None:
        del node_id

    def add_subtask(self, intent: Any) -> Any:
        parent = self.entries.get(intent.parent_id) if intent.parent_id else None
        if intent.parent_id and parent is None:
            raise curator.CuratorError(f"add_subtask: unknown parent {intent.parent_id!r}")
        self._seq += 1
        nid = f"N{self._seq:025d}"  # 26 chars, matches TaskNode.id width
        now = datetime.datetime.now(datetime.UTC)
        self.entries[nid] = models.TaskNode(
            id=nid,
            parent_id=intent.parent_id,
            title=intent.draft.title,
            created_at=now,
            updated_at=now,
            created_by=intent.draft.created_by,
            rationale=intent.draft.rationale,
        )
        if parent is not None:
            self.entries[parent.id] = parent.model_copy(
                update={"children": (*parent.children, nid)}
            )
        return types.SimpleNamespace(id=nid)

    def update_status(self, intent: Any) -> Any:
        node = self.entries[intent.id]
        self.entries[intent.id] = node.model_copy(update={"status": intent.new_status})
        return types.SimpleNamespace(id=intent.id)

    def append_note(self, node_id: str, note: str) -> None:
        node = self.entries[node_id]
        self.entries[node_id] = node.model_copy(update={"notes": note})

    def record_commit(self, intent: Any) -> Any:
        self.commit_calls.append((intent.id, intent.sha))
        node = self.entries[intent.id]
        self.entries[intent.id] = node.model_copy(update={"commit_sha": intent.sha})
        return types.SimpleNamespace(id=intent.id)


class _FakeEvents:
    def __init__(self, path: pathlib.Path) -> None:
        self.path = path
        self.emitted: list[tuple[str, dict[str, Any]]] = []

    def emit(self, event: journal.Event) -> None:
        self.emitted.append((event.TYPE, event.model_dump(mode="json", exclude_unset=True)))

    def of(self, event_type: str) -> list[dict[str, Any]]:
        return [f for t, f in self.emitted if t == event_type]


def _make_branch(
    repo: pathlib.Path, branch: str, base_sha: str, fname: str, content: str, wt_dir: pathlib.Path
) -> None:
    """Create *branch* at a divergent commit off *base_sha* via a throwaway worktree."""
    _git(repo, "worktree", "add", "-b", branch, str(wt_dir), base_sha)
    (wt_dir / fname).write_text(content, encoding="utf-8")
    _git(wt_dir, "add", "-A")
    _git(wt_dir, "commit", "-q", "-m", f"{branch} work")
    _git(repo, "worktree", "remove", "--force", str(wt_dir))


class _FakeGroupSpawner:
    """A GroupChildSpawner stand-in whose children have ended, a mergeable branch each.

    Records the (children, group) it was handed so a test can assert the parse and expansion.
    `fail`, `conflict`, `empty` and `base_by_child` name children by the order they started in,
    across groups: a task is its own group.
    """

    def __init__(
        self,
        repo: pathlib.Path,
        parent_id: str,
        wt_root: pathlib.Path,
        *,
        fail: set[int] | None = None,
        conflict: set[int] | None = None,
        base_by_child: dict[int, str] | None = None,
        empty: set[int] | None = None,
    ) -> None:
        self.repo = repo
        self.parent_id = parent_id
        self.wt_root = wt_root
        self.fail = fail or set()
        self.conflict = conflict or set()
        self.base_by_child = base_by_child or {}
        self.empty = empty or set()
        self.calls: list[tuple[list[child_records.ChildTask], str]] = []
        self.started = 0
        # What the mechanical order reads: each child's cost by number, and every gate's word.
        self.costs: dict[int, float] = {}
        self.verdict: kinds.Verification | None = None

    def tasks(self, call: int = 0) -> list[str]:
        return [child.task for child in self.calls[call][0]]

    def groups(self) -> list[tuple[str, list[str]]]:
        return [(group, [child.task for child in children]) for children, group in self.calls]

    def __call__(
        self, children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.StartedChild]:
        self.calls.append((list(children), group))
        results: list[child_records.ChildResult] = []
        for child in children:
            number = child.number
            self.started += 1
            i = self.started
            session_id = f"{self.parent_id}-{group}-l{number}"
            branch = f"agent6/{session_id}"
            spec = child_records.ChildSpec(
                number=number,
                session_id=session_id,
                worktree=self.wt_root / session_id,
                settings=None,
            )
            if i in self.fail:
                results.append(
                    child_records.ChildResult(
                        spec=spec,
                        session_dir=spec.worktree,
                        branch=branch,
                        end=child_records.ChildEnd("failed", error="child boom"),
                    )
                )
                continue
            base = self.base_by_child.get(i, _head(self.repo))
            if i in self.empty:
                # Ended with a result and committed nothing: the import merged only its record.
                results.append(
                    child_records.ChildResult(
                        spec=spec,
                        session_dir=spec.worktree,
                        branch=branch,
                        end=child_records.ChildEnd("finished"),
                        report=f"child {i} found nothing to change",
                    )
                )
                continue
            if i in self.conflict:
                _make_branch(
                    self.repo,
                    branch,
                    base,
                    "conflict.txt",
                    "child version",
                    self.wt_root / f"wt{i}",
                )
            else:
                _make_branch(
                    self.repo,
                    branch,
                    base,
                    f"child{i}.txt",
                    f"child {i}\n",
                    self.wt_root / f"wt{i}",
                )
            results.append(
                child_records.ChildResult(
                    spec=spec,
                    session_dir=spec.worktree,
                    branch=branch,
                    end=child_records.ChildEnd("finished", ref=branch, commits=1),
                    imported_tip=_git(self.repo, "rev-parse", branch).strip(),
                    verification=self.verdict,
                    usage=budget_usage.UsageSettlement(
                        usd=self.costs[number], usd_partial=False, tokens=0
                    )
                    if number in self.costs
                    else None,
                )
            )
        return child_env.ended(results)


def _build_wf(
    repo: pathlib.Path,
    provider: mock.MagicMock,
    *,
    steer_text: str,
    child_spawner: Any = None,
    graph: Any = None,
    events: Any = None,
    dispatcher: mock.MagicMock | None = None,
    verify_command: tuple[str, ...] = (),
    verify: str = "finish",
    max_turns: int = 3,
) -> loop.Harness:
    steer = _OneShotSteer(steer_text)
    disp = (
        dispatcher
        if dispatcher is not None
        else mock.MagicMock(execution_id="execution", last_verification=None)
    )
    if dispatcher is None:
        disp.dispatch.return_value = tools_results.RawResult({"content": "hi\n"})
    return loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(repo, ref="refs/agent6/parent", fallback_parent=_head(repo)),
            config=config_model.Config.model_validate(
                {
                    "models": {"default": {"verify": verify}},
                    "harness": {
                        "parallel": {"judges": []},
                        "verify": {"command": verify_command, "at_start": True},
                    },
                }
            ),
            provider=provider,
            call=provider_call.CallSettings(retry_count=0, retry_delay_s=0.0),
        ),
        dispatcher=disp,
        logger=_silent,
        events=events,
        curator=graph,
        bridge=operator_bridge.OperatorBridge(
            child_spawner=child_spawner,
            steer_requested=steer.requested,
            steer_prompt=steer.prompt,
            steer_clear=steer.clear,
        ),
        max_turns=max_turns,
        resume_state_path=(events.path.parent if events is not None else repo.parent / "session")
        / "loop_state.json",
    )


def _three_reads() -> list[provider_types.ProviderResponse]:
    """Three turns: the steer arrives after the first, the children merge after the second."""
    return [_resp_tool("read_file", {"path": "README.md"}, f"t{i}") for i in (1, 2, 3)]


def _rank_as(spawner: _FakeGroupSpawner, order: tuple[int, ...], *, crowns: bool = True) -> None:
    """Make the mechanical order rank a group's children in this order, by number.

    The cheaper child ranks first; with `crowns` off every gate ran red, so none wins.
    """
    spawner.costs = {number: place * 1e-6 for place, number in enumerate(order, start=1)}
    spawner.verdict = None if crowns else "failed"


def _user_texts(messages: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content", [])
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    out.append(str(block.get("text", "")))
    return out


def _final_messages(provider: mock.MagicMock) -> list[dict[str, Any]]:
    last = provider.call.call_args_list[-1]
    return last.kwargs.get("messages") or last.args[1]


# Dispatch behaviour.


def test_the_root_task_is_titled_by_the_headline_every_listing_shows(
    tmp_path: pathlib.Path,
) -> None:
    """The root's title drops a `<prior-run>` opener and a TASK.md task's `# `."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    graph = _FakeGraph()
    wf = _build_wf(repo, mock.MagicMock(), steer_text="", graph=graph)
    seeded = '<prior-run id="agile-echo-H2EWX5">\ndigest\n</prior-run>\n\n# Fix the parser\n\nbody'
    root_id = wf.operator_tasks.seed_root(seeded)
    assert root_id is not None
    assert graph.nodes()[root_id].title == "Fix the parser"
    assert wf.operator_tasks.seed_root("   ") is not None
    assert [n.title for n in graph.nodes().values()] == ["Fix the parser", "(run)"]


def test_a_root_title_cut_at_the_cap_ends_in_an_ellipsis(tmp_path: pathlib.Path) -> None:
    """A headline past 200 characters is stored cut at a word within 200, ending in `…`."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    graph = _FakeGraph()
    wf = _build_wf(repo, mock.MagicMock(), steer_text="", graph=graph)
    headline = ("fix the parser " * 17)[:250]
    root_id = wf.operator_tasks.seed_root(headline)
    assert root_id is not None
    title = graph.nodes()[root_id].title
    assert headline[:200].endswith("parser fix t")
    assert title == headline[:198] + "…"
    assert title.endswith("parser fix…")


def test_none_spawner_answers_with_feedback_and_continues(tmp_path: pathlib.Path) -> None:
    """Without a child spawner the directive is answered with a notice and the run continues."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    provider = mock.MagicMock()
    provider.call.side_effect = _three_reads()
    wf = _build_wf(repo, provider, steer_text="/parallel do a thing", child_spawner=None)
    result = wf.run("start")

    assert provider.call.call_count == 3  # ran to max_turns, no crash
    assert result.reason == "max_turns"
    texts = _user_texts(_final_messages(provider))
    assert any("parallel dispatch is not available" in t for t in texts)


def test_parallel_lookalike_steer_flows_through_as_plain_steer(tmp_path: pathlib.Path) -> None:
    """A steer beginning `/parallelfoo ...` is not a directive and reaches the model verbatim."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    spawner = _FakeGroupSpawner(repo, "run-lk", tmp_path / "wt")
    provider = mock.MagicMock()
    provider.call.side_effect = _three_reads()
    wf = _build_wf(repo, provider, steer_text="/parallelfoo do x", child_spawner=spawner)
    wf.run("start")

    assert spawner.calls == []  # never parsed as a directive
    texts = _user_texts(_final_messages(provider))
    assert any("OPERATOR STEERING" in t and "/parallelfoo do x" in t for t in texts)
    assert not any(t.startswith('<harness topic="parallel">') for t in texts)


def _queued(graph: _FakeGraph) -> list[models.TaskNode]:
    """Return the tasks of the operator's dispatches, which only the operator retires."""
    return [node for node in graph.entries.values() if models.queued_by_operator(node)]


def _merged(row: dict[str, Any]) -> list[str]:
    """Return each child's merge status in a `parallel.returned` row."""
    return [ln["merge"]["status"] for ln in row["children"]]


def _merges(provider: mock.MagicMock) -> list[str]:
    """Return the merge notices the last model call read, in the order they arrived."""
    texts = _user_texts(_final_messages(provider))
    return [t for t in texts if t.startswith('<harness topic="parallel">group')]


def test_two_tasks_merge_in_the_order_written_and_record_their_commits(
    tmp_path: pathlib.Path,
) -> None:
    """Each `/parallel` in a message is a task: its own group, one child, merged in turn."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    parent_id = "run-abc"
    events = _FakeEvents(tmp_path / parent_id / "logs.jsonl")
    graph = _FakeGraph()
    spawner = _FakeGroupSpawner(repo, parent_id, tmp_path / "wt")

    provider = mock.MagicMock()
    provider.call.side_effect = _three_reads()
    wf = _build_wf(
        repo,
        provider,
        steer_text="/parallel task one\n/parallel task two",
        child_spawner=spawner,
        graph=graph,
        events=events,
    )
    wf.run("start")

    assert spawner.groups() == [("p1", ["task one"]), ("p2", ["task two"])]
    # Both child branches merged onto the chain, in order; the operator's HEAD never moves.
    log = _git(repo, "log", "--oneline", "refs/agent6/parent")
    assert "agent6/run-abc-p1-l1" in log
    assert "agent6/run-abc-p2-l1" in log
    assert "p1-l1" not in _git(repo, "log", "--oneline")
    assert log.index("p1-l1") > log.index("p2-l1")  # p1 merged first => older => lower in log
    # Two of the operator's tasks beside the root, both open with a recorded commit sha.
    queued = _queued(graph)
    assert len(queued) == 2
    assert all(n.status in ("pending", "in_progress") and n.commit_sha for n in queued)
    assert not any(n.rationale for n in queued)  # each title is the whole task
    assert len(graph.commit_calls) == 2
    # The dispatch and merge rows name the same group.
    assert events.of("parallel.dispatched") == [
        {"group": "run-abc-p1", "child_count": 1, "tasks": ["task one"], "source": "operator"},
        {"group": "run-abc-p2", "child_count": 1, "tasks": ["task two"], "source": "operator"},
    ]
    merged = events.of("parallel.returned")
    assert [(row["group"], _merged(row)) for row in merged] == [
        ("run-abc-p1", ["merged"]),
        ("run-abc-p2", ["merged"]),
    ]
    assert not events.of("parallel.failed")
    texts = _user_texts(_final_messages(provider))
    # The steer's answer names the dispatch; each child's end and each task's merge follow.
    (started,) = [t for t in texts if "the operator dispatched" in t]
    assert started == "\n".join(
        parallel_merge.delivery(parallel_merge.started_text([sid], states=["finished"], task=task))
        for sid, task in (("run-abc-p1-l1", "task one"), ("run-abc-p2-l1", "task two"))
    )
    ends = [t for t in texts if t.startswith('<harness topic="parallel">child')]
    assert ends == [
        f'<harness topic="parallel">child {sid} finished. agent6/{sid} holds 1 commit.</harness>'
        for sid in ("run-abc-p1-l1", "run-abc-p2-l1")
    ]
    merges = _merges(provider)
    assert [t.splitlines()[0] for t in merges] == [
        '<harness topic="parallel">group run-abc-p1 complete (1 child(ren)):',
        '<harness topic="parallel">group run-abc-p2 complete (1 child(ren)):',
    ]
    assert all("merged into parent chain at" in t for t in merges)


def test_a_model_list_starts_one_attempt_per_model_and_merges_the_first_ranked(
    tmp_path: pathlib.Path,
) -> None:
    """Mixed efforts in a steer reach two attempts under a single node."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    parent_id = "run-mdl"
    events = _FakeEvents(tmp_path / parent_id / "logs.jsonl")
    graph = _FakeGraph()
    spawner = _FakeGroupSpawner(repo, parent_id, tmp_path / "wt")
    provider = mock.MagicMock()
    provider.call.side_effect = _three_reads()
    wf = _build_wf(
        repo,
        provider,
        steer_text="/parallel low:a/b,max:worker -- refactor the parser",
        child_spawner=spawner,
        graph=graph,
        events=events,
    )
    wf.run("start")

    # Two children, same task, one per model, in list order.
    children = spawner.calls[0][0]
    assert [(ln.task, ln.model) for ln in children] == [
        ("refactor the parser", "low:a/b"),
        ("refactor the parser", "max:worker"),
    ]
    cfg = config_model.Config.model_validate(
        {
            "providers": {"a": {"backend": "openai", "base_url": "https://a.example/v1"}},
            "models": {"default": {"model": "a/base"}},
        }
    )
    assert [cfg.child_settings(child.model) for child in children] == [
        kinds.ModelSettings(kinds.ModelRoute("a", "b"), "low", None),
        kinds.ModelSettings(kinds.ModelRoute("a", "base"), "max", None),
    ]
    # One DAG node for the task, open with a merge sha, its note naming both children.
    queued = _queued(graph)
    assert len(queued) == 1
    assert queued[0].status in ("pending", "in_progress") and queued[0].commit_sha
    note = queued[0].notes
    assert f"{parent_id}-p1-l1 finished; merged into parent chain at" in note
    assert f"{parent_id}-p1-l2 finished; rank 2 of 2; retained on agent6/" in note
    # The event names the winner and the attempt that kept its branch.
    (merged,) = events.of("parallel.returned")
    assert [(ln["session_id"], ln["merge"]["status"]) for ln in merged["children"]] == [
        (f"{parent_id}-p1-l1", "merged"),
        (f"{parent_id}-p1-l2", "retained"),
    ]


def test_a_count_above_one_ranks_its_children_and_merges_one(tmp_path: pathlib.Path) -> None:
    """`/parallel 3 -- task` is three attempts: one merges, the others keep their branches.

    A live steer merged all three, one after another, as if they were three tasks.
    """
    repo = tmp_path / "repo"
    _init_repo(repo)
    parent_id = "run-cnt"
    events = _FakeEvents(tmp_path / parent_id / "logs.jsonl")
    graph = _FakeGraph()
    spawner = _FakeGroupSpawner(repo, parent_id, tmp_path / "wt")
    provider = mock.MagicMock()
    provider.call.side_effect = _three_reads()
    wf = _build_wf(
        repo,
        provider,
        steer_text="/parallel 3 -- tidy the imports",
        child_spawner=spawner,
        graph=graph,
        events=events,
    )
    _rank_as(spawner, (2, 3, 1))
    wf.run("start")

    children = spawner.calls[0][0]
    assert [(ln.task, ln.model) for ln in children] == [("tidy the imports", None)] * 3
    queued = _queued(graph)
    assert len(queued) == 1  # one node for the task, not three
    (merged,) = events.of("parallel.returned")
    assert _merged(merged) == ["retained", "merged", "retained"]
    files = _git(repo, "ls-tree", "--name-only", "refs/agent6/parent").split()
    assert files == ["README.md", "child2.txt"]
    (record,) = child_dispatch.read_records(tmp_path / parent_id)
    assert (record.merge_policy, record.spec, len(record.children)) == ("rank", "3", 3)
    (merge,) = _merges(provider)
    assert "run-cnt-p1-l1: rank 3 of 3; retained on agent6/run-cnt-p1-l1 (1 commit)." in merge
    (started,) = [t for t in _user_texts(_final_messages(provider)) if "dispatched" in t]
    assert started.startswith(
        '<harness topic="parallel">the operator dispatched 3 attempts at one task:'
        " run-cnt-p1-l1 (finished), "
    )
    assert started.endswith("\ntask: tidy the imports</harness>")


@pytest.mark.parametrize("task", ["src/x.py: add a test", "2nd task", "5: a task"])
def test_task_without_separator_dispatches_one_default_child(
    tmp_path: pathlib.Path, task: str
) -> None:
    """A task's path or its first digits cannot select a child model or a child count."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    spawner = _FakeGroupSpawner(repo, "run-default", tmp_path / "wt")
    provider = mock.MagicMock()
    provider.call.side_effect = _three_reads()
    wf = _build_wf(
        repo,
        provider,
        steer_text=f"/parallel {task}",
        child_spawner=spawner,
        events=_FakeEvents(tmp_path / "run-default" / "logs.jsonl"),
    )
    wf.run("start")

    assert [(child.task, child.model) for child in spawner.calls[0][0]] == [(task, None)]


def test_a_conflict_merges_nothing_and_names_the_files_and_the_branch(
    tmp_path: pathlib.Path,
) -> None:
    """A conflicting child fails its node; the notice names the files and its branch."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    base = _head(repo)  # before conflict.txt exists
    (repo / "conflict.txt").write_text("main version", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "main adds conflict.txt")

    parent_id = "run-cf"
    events = _FakeEvents(tmp_path / parent_id / "logs.jsonl")
    graph = _FakeGraph()
    # Child 1 clean; child 2 conflicts (cut from `base`, before conflict.txt).
    spawner = _FakeGroupSpawner(
        repo, parent_id, tmp_path / "wt", conflict={2}, base_by_child={2: base}
    )
    provider = mock.MagicMock()
    provider.call.side_effect = _three_reads()
    wf = _build_wf(
        repo,
        provider,
        steer_text="/parallel clean child\n/parallel conflicting child",
        child_spawner=spawner,
        graph=graph,
        events=events,
    )
    result = wf.run("start")

    assert provider.call.call_count == 3  # run continued past the conflict
    assert result.reason == "max_turns"
    # The clean child's file reached the worktree; the conflicted merge touched nothing.
    assert (repo / "child1.txt").read_text(encoding="utf-8") == "child 1\n"
    assert (repo / "conflict.txt").read_text(encoding="utf-8") == "main version"
    merged = events.of("parallel.returned")
    assert [_merged(row) for row in merged] == [["merged"], ["conflict"]]
    assert merged[1]["children"][0]["merge"]["conflicts"] == ["conflict.txt"]
    (failed,) = events.of("parallel.failed")
    assert [ln["session_id"] for ln in failed["children"]] == [f"{parent_id}-p2-l1"]
    queued = _queued(graph)
    assert len(queued) == 2 and all(n.status in ("pending", "in_progress") for n in queued)
    _clean, conflicted = _merges(provider)
    assert conflicted.splitlines()[1] == (
        "  - run-cf-p2-l1 (agent6/run-cf-p2-l1): CONFLICT -- merge conflict in conflict.txt;"
        " nothing merged. The branch holds its work (`git merge agent6/run-cf-p2-l1` for the"
        " operator); continue without it."
    )


def test_tasks_whose_children_change_nothing_stay_open_without_merging(
    tmp_path: pathlib.Path,
) -> None:
    """Children that ended with a result and no commit leave their nodes open.

    The chain ref, HEAD and the index stay where they were, the merge names `no_changes`, no
    `parallel.failed` fires and each notice says so.
    """
    repo = tmp_path / "repo"
    _init_repo(repo)
    parent_id = "run-nc"
    events = _FakeEvents(tmp_path / parent_id / "logs.jsonl")
    graph = _FakeGraph()
    spawner = _FakeGroupSpawner(repo, parent_id, tmp_path / "wt", empty={1, 2})
    provider = mock.MagicMock()
    provider.call.side_effect = _three_reads()
    wf = _build_wf(
        repo,
        provider,
        steer_text="/parallel audit one\n/parallel audit two",
        child_spawner=spawner,
        graph=graph,
        events=events,
    )
    head_before = _head(repo)
    result = wf.run("start")

    assert result.reason == "max_turns"
    assert _head(repo) == head_before
    assert _git(repo, "log", "--merges", "--oneline", "--all") == ""  # no ref gained a merge
    assert _git(repo, "status", "--porcelain") == ""
    merged = events.of("parallel.returned")
    assert [_merged(row) for row in merged] == [["no_changes"], ["no_changes"]]
    assert not events.of("parallel.failed")
    queued = _queued(graph)
    assert len(queued) == 2 and all(n.status in ("pending", "in_progress") for n in queued)
    assert all(not n.commit_sha for n in queued)
    merges = _merges(provider)
    assert [t.count("finished with no changes to merge") for t in merges] == [1, 1]
    assert all("FAILED" not in t and "CONFLICT" not in t for t in merges)
    # Each child's finish summary reaches the conversation once, in the notice of its end.
    texts = _user_texts(_final_messages(provider))
    assert [t for t in texts if t.startswith('<harness topic="parallel">child')] == [
        f'<harness topic="parallel">child run-nc-p{i}-l1 finished.\n'
        f"summary: child {i} found nothing to change</harness>"
        for i in (1, 2)
    ]
    records = child_dispatch.read_records(tmp_path / parent_id)
    assert [(child.report, child.reported) for record in records for child in record.children] == [
        ("child 1 found nothing to change", True),
        ("child 2 found nothing to change", True),
    ]
    assert [parallel_merge.delivery(record.message) for record in records] == merges
    assert all(record.delivered for record in records)


def test_three_tasks_each_record_their_own_outcome(tmp_path: pathlib.Path) -> None:
    """One child committed, one ended clean and one failed. Only the first has a merge commit."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    parent_id = "run-mx"
    events = _FakeEvents(tmp_path / parent_id / "logs.jsonl")
    graph = _FakeGraph()
    spawner = _FakeGroupSpawner(repo, parent_id, tmp_path / "wt", empty={2}, fail={3})
    provider = mock.MagicMock()
    provider.call.side_effect = _three_reads()
    wf = _build_wf(
        repo,
        provider,
        steer_text="/parallel edit\n/parallel audit\n/parallel doomed",
        child_spawner=spawner,
        graph=graph,
        events=events,
    )
    wf.run("start")

    merged = events.of("parallel.returned")
    assert [
        (ln["end"]["status"], ln["merge"]["status"]) for r in merged for ln in r["children"]
    ] == [
        ("finished", "merged"),
        ("finished", "no_changes"),
        ("failed", "no_changes"),
    ]
    (failed,) = events.of("parallel.failed")
    assert [ln["session_id"] for ln in failed["children"]] == [f"{parent_id}-p3-l1"]
    assert (repo / "child1.txt").read_text(encoding="utf-8") == "child 1\n"
    assert "agent6/run-mx-p1-l1" in _git(repo, "log", "--oneline", "refs/agent6/parent")
    queued = _queued(graph)
    assert all(n.status in ("pending", "in_progress") for n in queued)
    assert [bool(n.commit_sha) for n in queued] == [True, False, False]


def test_the_cap_counts_every_child_a_message_asks_for(tmp_path: pathlib.Path) -> None:
    """The allocation bound covers all segments.

    The refusal comes before any clone, checkpoint or DAG node and names the total and the limit.
    """
    repo = tmp_path / "repo"
    _init_repo(repo)
    graph = _FakeGraph()
    spawner = _FakeGroupSpawner(repo, "run-cap", tmp_path / "wt")
    events = _FakeEvents(tmp_path / "run-cap" / "logs.jsonl")
    provider = mock.MagicMock()
    provider.call.side_effect = _three_reads()
    wf = _build_wf(
        repo,
        provider,
        steer_text="/parallel 512 -- a\n/parallel 512 -- b\n/parallel c",
        child_spawner=spawner,
        graph=graph,
        events=events,
    )
    wf.run("start")
    assert spawner.calls == []
    assert not _queued(graph)
    texts = _user_texts(_final_messages(provider))
    refusal = "1025 children"
    assert any(refusal in t and "nothing dispatched" in t for t in texts)
    # The operator who sent the steer reads the refusal in the run's journal.
    assert [refusal in f["text"] for f in events.of("steer.feedback")] == [True]


def test_a_partial_dispatch_reports_each_refused_task(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A started sibling must not hide a segment whose record could not be saved."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    events = _FakeEvents(tmp_path / "parent" / "logs.jsonl")
    spawner = _FakeGroupSpawner(repo, "parent", tmp_path / "wt")
    write = child_dispatch.write_record

    def selective_write(
        path: pathlib.Path, record: child_dispatch.DispatchRecord, *, now: float
    ) -> None:
        if record.children[0].task != "available":
            raise OSError("disk full")
        write(path, record, now=now)

    monkeypatch.setattr(child_dispatch, "write_record", selective_write)
    provider = mock.MagicMock()
    provider.call.side_effect = _three_reads()
    wf = _build_wf(
        repo,
        provider,
        steer_text="/parallel available\n/parallel second\n/parallel third",
        child_spawner=spawner,
        events=events,
    )
    wf.run("start")
    assert spawner.groups() == [("p1", ["available"])]
    feedback = events.of("steer.feedback")
    assert len(feedback) == 2
    for event, task in zip(feedback, ("second", "third"), strict=True):
        assert task in event["text"] and "disk full" in event["text"]


def test_failed_child_is_reported_truthfully(tmp_path: pathlib.Path) -> None:
    """A child the spawner could not run fails its node with the reason; the run continues."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    parent_id = "run-fl"
    events = _FakeEvents(tmp_path / parent_id / "logs.jsonl")
    graph = _FakeGraph()
    spawner = _FakeGroupSpawner(repo, parent_id, tmp_path / "wt", fail={1})
    provider = mock.MagicMock()
    provider.call.side_effect = _three_reads()
    wf = _build_wf(
        repo,
        provider,
        steer_text="/parallel doomed child\n/parallel good child",
        child_spawner=spawner,
        graph=graph,
        events=events,
    )
    result = wf.run("start")

    assert result.reason == "max_turns"  # did not crash
    merged = events.of("parallel.returned")
    assert [
        (ln["end"]["status"], ln["merge"]["status"]) for r in merged for ln in r["children"]
    ] == [
        ("failed", "no_changes"),
        ("finished", "merged"),
    ]
    assert merged[0]["children"][0]["end"]["error"] == "child boom"
    queued = _queued(graph)
    assert len(queued) == 2 and all(n.status in ("pending", "in_progress") for n in queued)
    assert "child boom" in queued[0].notes
    transcript = viewmodel_transcript.fold_transcript(
        [{"type": event_type, **fields} for event_type, fields in events.emitted]
    )
    assert any(item.kind == "marker" and "child boom" in item.body for item in transcript)
    texts = _user_texts(_final_messages(provider))
    assert (
        '<harness topic="parallel">child run-fl-p1-l1 ended without a result (child boom);'
        " no branch (the run made no commit)</harness>" in texts
    )
    assert "FAILED -- no result (child boom); nothing merged." in _merges(provider)[0]


def test_spawner_raising_never_aborts_the_run(tmp_path: pathlib.Path) -> None:
    """A raising group spawner does not abort the parent.

    The run continues, parallel.failed fires for each task, truthful feedback is injected, and
    no task of the dispatch is left pending.
    """
    repo = tmp_path / "repo"
    _init_repo(repo)
    parent_id = "run-boom"
    events = _FakeEvents(tmp_path / parent_id / "logs.jsonl")
    graph = _FakeGraph()

    calls: list[str] = []

    def exploding_spawner(
        children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.StartedChild]:
        calls.append(group)
        raise OSError("disk full while cloning child 1")

    provider = mock.MagicMock()
    provider.call.side_effect = _three_reads()
    wf = _build_wf(
        repo,
        provider,
        steer_text="/parallel task one\n/parallel task two",
        child_spawner=exploding_spawner,
        graph=graph,
        events=events,
    )
    result = wf.run("start")

    assert calls == ["p1", "p2"]  # each task's launch was attempted
    assert provider.call.call_count == 3  # the run CONTINUED past the fault
    assert result.reason == "max_turns"
    # The failure is rendered truthfully on every surface.
    failed = events.of("parallel.failed")
    assert [row["group"] for row in failed] == ["run-boom-p1", "run-boom-p2"]
    assert "disk full" in str(failed[0])
    assert events.of("parallel.returned") == [
        {"group": group, "source": "operator", "children": []}
        for group in ("run-boom-p1", "run-boom-p2")
    ]
    assert [(e["child"], e["activity"]) for e in events.of("parallel.child_activity")] == [
        ("run-boom-p1-l1", "never_started"),
        ("run-boom-p2-l1", "never_started"),
    ]
    texts = _user_texts(_final_messages(provider))
    assert any(t.count("disk full while cloning child 1") == 2 for t in texts)
    feedback = events.of("steer.feedback")
    assert len(feedback) == 2
    for i, event in enumerate(feedback, start=1):
        assert f"run-boom-p{i} dispatch failed: disk full" in event["text"]
    # Both accepted tasks are available to retry. Neither record waits on a delivery.
    queued = _queued(graph)
    assert len(queued) == 2 and all(not node.held_by for node in queued)
    records = child_dispatch.read_records(tmp_path / parent_id)
    assert [(record.state, record.delivered) for record in records] == [("complete", True)] * 2


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("/parallel", "needs a task"),
        ("/parallel -- task", "needs a spec before --"),
        ("/parallel 2 --", "needs a task after --"),
        ("/parallel 2 fix it", 'starts 2 children on "fix it"'),
        ("/parallel 1025 -- task", "1025 children"),
    ],
)
def test_invalid_parallel_directive_dispatches_nothing_and_names_the_reason(
    tmp_path: pathlib.Path, text: str, reason: str
) -> None:
    """A refused `/parallel` steer reaches the operator's journal with its reason."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    spawner = _FakeGroupSpawner(repo, "run-x", tmp_path / "wt")
    events = _FakeEvents(tmp_path / "run-x" / "logs.jsonl")
    provider = mock.MagicMock()
    provider.call.side_effect = _three_reads()
    wf = _build_wf(repo, provider, steer_text=text, child_spawner=spawner, events=events)
    wf.run("start")
    assert spawner.calls == []  # nothing dispatched
    texts = _user_texts(_final_messages(provider))
    assert any("nothing dispatched" in t and reason in t for t in texts)
    (feedback,) = events.of("steer.feedback")
    assert "nothing dispatched" in feedback["text"] and reason in feedback["text"]
    assert ".;" not in feedback["text"]


def test_dirty_tree_is_auto_committed_then_dispatched(tmp_path: pathlib.Path) -> None:
    """A changed worktree is chain-committed at its turn, and dispatch cuts the children from it."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    parent_id = "run-dirty"
    events = _FakeEvents(tmp_path / parent_id / "logs.jsonl")
    spawner = _FakeGroupSpawner(repo, parent_id, tmp_path / "wt")

    # The first turn's tool "edits" the tree (an uncommitted run_command write).
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )

    def dispatch(
        _name: str, _input: dict[str, Any], *, origin: object = None
    ) -> tools_results.RawResult:
        (repo / "wip.txt").write_text("uncommitted work\n", encoding="utf-8")
        return tools_results.RawResult({"content": "wrote wip.txt"})

    dispatcher.dispatch.side_effect = dispatch

    provider = mock.MagicMock()
    provider.call.side_effect = [
        _resp_tool("run_command", {"command": "echo hi > wip.txt"}, "t1"),
        _resp_tool("read_file", {"path": "README.md"}, "t2"),
        _resp_tool("read_file", {"path": "README.md"}, "t3"),
    ]
    wf = _build_wf(
        repo,
        provider,
        steer_text="/parallel keep going",
        child_spawner=spawner,
        events=events,
        dispatcher=dispatcher,
        # A model-run gate the model never ran: the editing turn is checkpointed all the same.
        verify_command=("true",),
        verify="never",
    )
    wf.run("start")

    assert spawner.calls and spawner.calls[0][1] == "p1"  # dispatched
    # The wip edit reached the chain before the children were cut from it.
    assert _git(repo, "show", "refs/agent6/parent:wip.txt") == "uncommitted work"
    commits = events.of("checkpoint.committed")
    diffs = events.of("diff.updated")
    assert commits  # the state fold sees the checkpoint step
    assert diffs and diffs[-1]["sha"] == commits[-1]["sha"]
    transcript = viewmodel_transcript.fold_transcript(
        [{"type": event_type, **fields} for event_type, fields in events.emitted]
    )
    shown = [item for item in transcript if item.kind == "commit"]
    assert shown and shown[-1].detail.startswith(commits[-1]["sha"][:12])


def test_dirty_tree_that_cannot_be_cleaned_refuses(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tree still dirty after the auto-commit refuses dispatch and the run continues."""

    # chain_commit becomes a no-op, so the tree stays dirty after the attempt.
    def _noop_commit(*_a: object, **_k: object) -> None:
        return None

    monkeypatch.setattr(merge_ops, "chain_commit", _noop_commit)

    repo = tmp_path / "repo"
    _init_repo(repo)
    spawner = _FakeGroupSpawner(repo, "run-nd", tmp_path / "wt")

    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )

    def dispatch(
        _name: str, _input: dict[str, Any], *, origin: object = None
    ) -> tools_results.RawResult:
        (repo / "wip.txt").write_text("uncommitted\n", encoding="utf-8")
        return tools_results.RawResult({"content": "ok"})

    dispatcher.dispatch.side_effect = dispatch

    provider = mock.MagicMock()
    provider.call.side_effect = [
        _resp_tool("run_command", {"command": "x"}, "t1"),
        _resp_tool("read_file", {"path": "README.md"}, "t2"),
        _resp_tool("read_file", {"path": "README.md"}, "t3"),
    ]
    wf = _build_wf(
        repo,
        provider,
        steer_text="/parallel keep going",
        child_spawner=spawner,
        dispatcher=dispatcher,
        verify_command=("true",),  # a model-run gate: the wip edit stays uncommitted
        verify="never",
    )
    wf.run("start")

    assert spawner.calls == []  # refused: nothing dispatched
    texts = _user_texts(_final_messages(provider))
    assert any(
        "/parallel could not checkpoint the working tree. Nothing dispatched." in t for t in texts
    )


# The run.py and resume.py wiring gate (depth 1 by construction).


def test_parent_spawner_gate_in_a_child(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = config_model.Config()
    monkeypatch.delenv("AGENT6_CHILD", raising=False)
    # A write run outside a child gets a real dispatcher.
    assert callable(
        children.build_parent_spawner(
            cfg,
            tmp_path,
            tmp_path,
            explicit_leaves=frozenset(),
            mode="run",
            session_id="r",
            execution_id="e",
            runtime=cli_parallel.child_runtime(),
        )
    )
    # plan/ask make no commits to clone -> no dispatcher.
    assert (
        children.build_parent_spawner(
            cfg,
            tmp_path,
            tmp_path,
            explicit_leaves=frozenset(),
            mode="plan",
            session_id="r",
            execution_id="e",
            runtime=cli_parallel.child_runtime(),
        )
        is None
    )
    # Inside a child -> no dispatcher (depth 1).
    monkeypatch.setenv("AGENT6_CHILD", "1")
    assert (
        children.build_parent_spawner(
            cfg,
            tmp_path,
            tmp_path,
            explicit_leaves=frozenset(),
            mode="run",
            session_id="r",
            execution_id="e",
            runtime=cli_parallel.child_runtime(),
        )
        is None
    )


# A run that opens with a ranked dispatch (`run --parallel`).


def _opening_wf(
    repo: pathlib.Path,
    spawner: _FakeGroupSpawner,
    events: _FakeEvents | event_log.EventSink,
    *,
    order: tuple[int, ...],
    verify_command: tuple[str, ...] = (),
    crowns: bool = True,
    steer_text: str = "",
    graph: curator.GraphCurator | None = None,
) -> tuple[loop.Harness, mock.MagicMock]:
    provider = mock.MagicMock()
    wf = _build_wf(
        repo,
        provider,
        steer_text=steer_text,
        graph=graph,
        child_spawner=spawner,
        events=events,
        verify_command=verify_command,
    )
    wf.opening = (directive.Segment(task="add a child file", spec="3"),)
    _rank_as(spawner, order, crowns=crowns)
    return wf, provider


@pytest.mark.parametrize("width", [1, 2, 4])
def test_a_run_that_opens_with_a_ranked_dispatch_merges_the_winner_and_calls_no_model(
    tmp_path: pathlib.Path,
    width: int,
) -> None:
    """`run --parallel` is a run: its chain holds the winner's work; it ends `children_ranked`."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    spawner = _FakeGroupSpawner(repo, "session", tmp_path / "wt")
    graph = curator.GraphCurator(sessions_layout.SessionLayout(tmp_path / "state", "session"))
    events = _FakeEvents(graph.layout.logs_path)
    wf, provider = _opening_wf(repo, spawner, events, order=(2, 1, 3), graph=graph)

    wf.parallel.concurrency = width
    result = wf.run("add a child file")

    assert provider.call.call_count == 0
    assert (result.reason, result.completed, result.turns) == ("children_ranked", True, 1)
    assert [c.number for batch, _ in spawner.calls for c in batch] == [1, 2, 3]
    assert max(len(batch) for batch, _ in spawner.calls) == min(width, 3)
    files = _git(repo, "ls-tree", "--name-only", "refs/agent6/parent").split()
    assert files == ["README.md", "child2.txt"]
    (merged,) = events.of("parallel.returned")
    assert _merged(merged) == ["retained", "merged", "retained"]
    (stop,) = events.of("session.stop")
    assert stop["reason"] == "children_ranked"
    assert stop["summary"].splitlines() == [
        "3 of 3 child(ren) ranked:",
        "  session-p1-l2: first; merged into parent chain at "
        + _git(repo, "rev-parse", "refs/agent6/parent")[:12],
        "  session-p1-l1: rank 2 of 3; retained on agent6/session-p1-l1 (1 commit)",
        "  session-p1-l3: rank 3 of 3; retained on agent6/session-p1-l3 (1 commit)",
    ]


def _child_ended(graph: curator.GraphCurator, sid: str, verification: str) -> None:
    """Write a child's journal as its run ended, with its verify result."""
    child = graph.layout.session_dir.parent / sid
    child.mkdir(parents=True)
    rows = [
        {"type": "session.start", "mode": "run", "user_task": "add a child file"},
        {"type": "session.stop", "reason": "finish_session", "verification": verification},
    ]
    (child / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize(
    ("crowns", "verification", "status", "why"),
    [
        (True, "passed", "passed", "session-p1-l2 merged, verify passed"),
        (True, "", "failed", "session-p1-l2 merged, verify unknown"),
        (False, "", "failed", "no attempt ranked first"),
    ],
)
def test_with_no_parent_model_agent6_marks_the_task_from_its_ranking_merge_and_verify(
    tmp_path: pathlib.Path, crowns: bool, verification: str, status: str, why: str
) -> None:
    """`run --parallel` has no model to mark its task, which ended awaiting a parent mark."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    spawner = _FakeGroupSpawner(repo, "session", tmp_path / "wt")
    graph = curator.GraphCurator(sessions_layout.SessionLayout(tmp_path / "state", "session"))
    events = _FakeEvents(graph.layout.logs_path)
    wf, _provider = _opening_wf(repo, spawner, events, order=(2, 1, 3), crowns=crowns, graph=graph)
    if verification:
        _child_ended(graph, "session-p1-l2", verification)

    result = wf.run("add a child file")

    (task,) = [node for node in graph.nodes().values() if node.parent_id is not None]
    note = f"marked {status} by agent6, as no parent model reviewed it: {why}"
    assert (task.status, task.awaiting_mark) == (status, False)
    assert note in task.notes
    assert "open task" not in result.summary


def test_a_steer_sent_while_the_opening_ran_is_the_runs_next_work(tmp_path: pathlib.Path) -> None:
    """The steer was accepted, the run ended without a step, and the next resume dropped it."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    spawner = _FakeGroupSpawner(repo, "session", tmp_path / "wt")
    events = _FakeEvents(tmp_path / "session" / "logs.jsonl")
    wf, provider = _opening_wf(
        repo, spawner, events, order=(2, 1, 3), steer_text="also add a changelog line"
    )
    provider.call.side_effect = [_resp_tool("finish_session", {"summary": "added it"}, "t1")]

    result = wf.run("add a child file")

    assert provider.call.call_count == 1 and result.reason == "finish_session"
    texts = _user_texts(_final_messages(provider))
    merged = next(
        i
        for i, t in enumerate(texts)
        if "session-p1-l2" in t and "merged into parent chain at" in t
    )
    steered = next(i for i, t in enumerate(texts) if "also add a changelog line" in t)
    assert merged < steered
    # The model works from the winner's tree.
    assert "child2.txt" in _git(repo, "ls-tree", "--name-only", "refs/agent6/parent").split()


def test_a_steer_to_an_opening_waits_behind_its_childs_question(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest
) -> None:
    """The run takes no turn until its children end, so it reads the steer after the answer.

    The reply read `steer queued, not yet delivered`, as for a parent that takes turns meanwhile.
    """
    repo, session = tmp_path / "repo", tmp_path / "session"
    _init_repo(repo)
    session.mkdir()
    asking = test_child_watch._child(tmp_path, test_child_watch._question())
    events = event_log.EventSink(session / "logs.jsonl")
    called = threading.Event()
    said: list[tuple[bool, str]] = []
    read_first: list[bool] = []

    def ask(_request: operator_prompts.QuestionRequest, /) -> operator_prompts.QuestionAnswer:
        said.append(directive_actions.submit_composer_line(session, "also add a changelog line"))
        read_first.append(called.wait(1.5))  # the run looks at its children each half second
        return operator_prompts.QuestionAnswer(("80", "here"), "frontend")

    prompts = operator_prompts.OperatorPrompts(
        questioner=ask, journal=events.emit, session_dir=session
    )

    class _AskingSpawner(_FakeGroupSpawner):
        """Its first child ends once the parent's operator has answered its question."""

        def __call__(
            self, children: list[child_records.ChildTask], group: str, *, at: str | None = None
        ) -> list[child_records.StartedChild]:
            first, *rest = super().__call__(children, group, at=at)
            if len(self.calls) > 1:
                return [first, *rest]
            running: concurrent.futures.Future[child_records.ChildResult] = (
                concurrent.futures.Future()
            )

            def watch() -> None:
                relay.ChildWatch(prompts, session)(asking, "attempt 1 child", "waiting")
                running.set_result(first.result.result())

            threading.Thread(target=watch, daemon=True).start()
            return [dataclasses.replace(first, result=running), *rest]

    spawner = _AskingSpawner(repo, "session", tmp_path / "wt")
    wf, provider = _opening_wf(repo, spawner, events, order=(1, 2, 3))
    hooks = steer.file_bridge_steer(session)
    request.addfinalizer(hooks.restore)
    wf.bridge = dataclasses.replace(
        wf.bridge,
        steer_requested=hooks.requested,
        steer_prompt=hooks.prompt,
        steer_clear=hooks.clear,
    )
    harness_env.rebuild(wf)

    def finish(*_args: Any, **_kwargs: Any) -> provider_types.ProviderResponse:
        called.set()
        return _resp_tool("finish_session", {"summary": "added it"}, "t1")

    provider.call.side_effect = finish
    result = wf.run("add a child file")

    assert (result.reason, provider.call.call_count) == ("finish_session", 1)
    assert read_first == [False]
    assert any("also add a changelog line" in t for t in _user_texts(_final_messages(provider)))
    assert said == [(True, "steer queued behind a waiting question; not yet delivered")]


def test_an_opening_whose_children_all_fail_ends_with_no_child_result(
    tmp_path: pathlib.Path,
) -> None:
    """Nothing is merged and nothing is passed off as a result."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    spawner = _FakeGroupSpawner(repo, "session", tmp_path / "wt", fail={1, 2, 3})
    events = _FakeEvents(tmp_path / "session" / "logs.jsonl")
    wf, provider = _opening_wf(repo, spawner, events, order=(1, 2, 3))

    result = wf.run("add a child file")

    assert provider.call.call_count == 0
    assert (result.reason, result.completed) == ("no_child_result", False)
    assert ref_read.chain_tip(repo, "refs/agent6/parent") is None


def test_each_opening_task_needs_a_result(tmp_path: pathlib.Path) -> None:
    """A successful first task cannot hide a failed second task."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    spawner = _FakeGroupSpawner(repo, "session", tmp_path / "wt", fail={2})
    events = _FakeEvents(tmp_path / "session" / "logs.jsonl")
    wf, provider = _opening_wf(repo, spawner, events, order=(1,))
    wf.opening = (directive.Segment("1", "first task"), directive.Segment("1", "second task"))

    result = wf.run("two tasks")

    assert provider.call.call_count == 0
    assert (result.reason, result.completed) == ("no_child_result", False)


def test_an_opening_the_budget_ended_reads_budget_exhausted(tmp_path: pathlib.Path) -> None:
    """Children all stopped at the run's budget end the run at exit 3, not `no_child_result`."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    spawner = _FakeGroupSpawner(repo, "session", tmp_path / "wt", fail={1, 2, 3})
    events = _FakeEvents(tmp_path / "session" / "logs.jsonl")
    wf, provider = _opening_wf(repo, spawner, events, order=(1, 2, 3))
    wf.budget = mock.MagicMock()
    wf.budget.is_exhausted.return_value = True

    result = wf.run("add a child file")

    assert provider.call.call_count == 0
    assert (result.reason, result.completed) == ("budget_exhausted", False)
    assert finalize.session_exit_code(result, harness_gate=False) == 3


def test_a_stop_asked_while_the_opening_ran_ends_the_run_as_a_stop(
    tmp_path: pathlib.Path,
) -> None:
    """The operator's stop outranks the ranking: the run reads stopped, not `children_ranked`."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    spawner = _FakeGroupSpawner(repo, "session", tmp_path / "wt")
    events = _FakeEvents(tmp_path / "session" / "logs.jsonl")
    wf, provider = _opening_wf(repo, spawner, events, order=(1, 2, 3))
    wf.bridge = dataclasses.replace(
        wf.bridge,
        stop=lambda: ipc.StopRequest(execution="turn", now=True) if spawner.calls else None,
    )
    harness_env.rebuild(wf)

    result = wf.run("add a child file")

    assert provider.call.call_count == 0
    assert (result.reason, result.completed) == ("steer_abort", False)
    assert [stop["reason"] for stop in events.of("session.stop")] == ["steer_abort"]
    # Nothing is ranked and nothing merges after the stop: a resume ranks from the record.
    assert ref_read.chain_tip(repo, "refs/agent6/parent") is None
    (record,) = child_dispatch.read_records(tmp_path / "session")
    assert (record.state, record.ranking, record.delivered) == ("settling", None, False)


def test_an_opening_whose_ranking_crowns_no_child_ends_no_child_passed(
    tmp_path: pathlib.Path,
) -> None:
    """Every child is placed, none is merged, and the run does not read as ranked work."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    spawner = _FakeGroupSpawner(repo, "session", tmp_path / "wt")
    events = _FakeEvents(tmp_path / "session" / "logs.jsonl")
    wf, provider = _opening_wf(repo, spawner, events, order=(1, 2, 3), crowns=False)

    result = wf.run("add a child file")

    assert provider.call.call_count == 0
    assert (result.reason, result.completed) == ("no_child_passed", False)
    assert ref_read.chain_tip(repo, "refs/agent6/parent") is None
    (merged,) = events.of("parallel.returned")
    assert _merged(merged) == ["retained", "retained", "retained"]
