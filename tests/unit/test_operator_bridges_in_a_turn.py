# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What the operator wrote reaches the graph from inside a running turn.

`/task`, `/retire` and `/standing` each write a file that the loop drains at
its pre-turn boundary, before the focus is computed. Every other test calls
those drains directly; this one runs the loop over a real curator and a real
journal, with the files written mid-run, so the hot path every turn takes is
exercised end to end.
"""

from __future__ import annotations

import functools
import json
import pathlib
import subprocess
import types
from typing import Any
from unittest import mock

from agent6.graph import curator as graph_curator
from agent6.harness import driver_parts, loop, operator_bridge, run_chain
from agent6.providers import provider_types
from agent6.sessions import event_log, ipc_requests
from agent6.sessions import layout as sessions_layout
from agent6.tools import results
from tests.unit import turn_context


def _repo(path: pathlib.Path) -> str:
    path.mkdir(parents=True, exist_ok=True)
    for args in (
        ("init", "-q", "-b", "main"),
        ("config", "user.email", "t@example.com"),
        ("config", "user.name", "t"),
    ):
        subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True)
    (path / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(path), "commit", "-q", "-m", "init"], check=True, capture_output=True
    )
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def _tool_call(name: str, args: dict[str, Any], call_id: str) -> provider_types.ProviderResponse:
    block = {"type": "tool_use", "id": call_id, "name": name, "input": args}
    return provider_types.ProviderResponse(
        text="",
        tool_uses=({"id": call_id, "name": name, "input": args},),
        stop_reason="tool_use",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": [block]},
    )


def test_a_running_turn_takes_the_task_the_retirement_and_the_goal(tmp_path: pathlib.Path) -> None:
    repo = tmp_path / "repo"
    head = _repo(repo)
    layout = sessions_layout.SessionLayout(
        state_dir=tmp_path / ".agent6", session_id="live-run-AAAAAA"
    )
    curator = graph_curator.GraphCurator(layout)
    session_dir = layout.session_dir
    events = event_log.EventSink(session_dir / "logs.jsonl")

    provider = mock.MagicMock()
    dispatcher = mock.MagicMock(
        last_verification=None, verify_withheld=False, execution_id="test-execution"
    )
    dispatcher.dispatch.return_value = results.RawResult({"content": "hi\n"})

    def _turn(*_args: Any, **_kwargs: Any) -> provider_types.ProviderResponse:
        """Between the turns the operator writes to all three bridges."""
        if provider.call.call_count == 1:
            assert curator.get("0001").status == "in_progress"
            assert curator.cursor() == "0001"
            ipc_requests.queue_request(session_dir, "task", "Add a --json flag to the stats report")
            ipc_requests.queue_request(session_dir, "standing", "keep the suite green")
        elif provider.call.call_count == 2:
            # The task queued above is 0002, the run's second node.
            ipc_requests.queue_request(session_dir, "retire", "0002")
        return _tool_call("read_file", {"path": "README.md"}, f"t{provider.call.call_count}")

    provider.call.side_effect = _turn

    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(repo, ref="refs/agent6/bridges", fallback_parent=head),
            config=mock.MagicMock(
                budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
                models=turn_context.role_models(),
                harness=mock.MagicMock(
                    standing_patience=-1,
                    **turn_context.GUARD_DEFAULTS,
                    verify=mock.MagicMock(command=(), at_start=True, retries=2),
                    prompt=mock.MagicMock(system_prompt_file="", decompose="off"),
                    parallel=types.SimpleNamespace(max_children=4),
                ),
            ),
            provider=provider,
        ),
        dispatcher=dispatcher,
        logger=lambda _m: None,
        events=events,
        curator=curator,
        bridge=operator_bridge.OperatorBridge(
            take_requests=lambda: ipc_requests.drain_requests(session_dir)
        ),
        max_turns=3,
    )

    wf.run("Implement parse_csv_row")

    nodes = curator.nodes()
    by_title = {n.title: n for n in nodes.values()}
    assert sorted(nodes) == ["0001", "0002", "0003"]
    assert nodes["0001"].status == "in_progress"  # The turn cap is not a finish.
    # The queued task landed under the root and was retired a turn later.
    queued = by_title["Add a --json flag to the stats report"]
    assert queued.created_by == "user" and queued.status == "obsolete"
    # The goal is the operator's, and it sorts last, after the ordinary work.
    goal = by_title["keep the suite green"]
    assert goal.standing and goal.created_by == "steering"
    assert curator.get("0001").children[-1] == goal.id

    kinds = [json.loads(line)["type"] for line in events.path.read_text().splitlines()]
    assert "task.queued" in kinds
    assert "task.retired" in kinds
    assert "standing.set" in kinds
