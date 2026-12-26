# SPDX-License-Identifier: Apache-2.0
"""Task starts on the real focus, dispatch and compaction paths."""

from __future__ import annotations

import dataclasses
import functools
import json
import pathlib
from unittest import mock

import pytest

from agent6 import kinds, media
from agent6.app import execution_harness
from agent6.config import child_snapshot, harness_config
from agent6.config import model as config_model
from agent6.graph import curator
from agent6.harness import loop_prepare, loop_state
from agent6.harness.compaction import driver
from agent6.providers import provider_types
from agent6.sessions import ipc_requests, layout
from tests import harness_env
from tests.unit import test_children_background as background
from tests.unit import test_claude_code_provider as claude
from tests.unit import test_cold_start_rule as cold
from tests.unit import test_endpoint_strategy as endpoint_strategy
from tests.unit import test_opening_task as opening
from tests.unit import test_operator_bridges_in_a_turn as bridges


def _add(number: int, parent: str = "0001") -> provider_types.ProviderResponse:
    return bridges._tool_call(
        "add_task", {"title": f"Write test {number}", "parent_id": parent}, f"add-{number}"
    )


def _run(tmp_path: pathlib.Path, trigger: str = "queued", **role: bool) -> opening._Run:
    run = opening._Run(tmp_path, **role)
    settings = harness_config.CompactionConfig.model_validate(
        {"clear_at_task_start": trigger, "keep_recent_turns": 1}
    )
    harness_env.rebuild(
        run.worker, config=run.worker.parts.config.model_copy(update={"compaction": settings})
    )
    helper = mock.MagicMock()
    helper.call.return_value = opening._prose()
    harness_env.rebuild(
        run.worker,
        compaction=dataclasses.replace(
            run.worker.parts.compaction,
            keep_recent_turns=settings.keep_recent_turns,
            summarizer="helper",
            helper=helper,
            helper_context_tokens=128000,
        ),
    )
    return run


def _starts(run: opening._Run) -> list[str]:
    """Read the focus at each clear, before any replay of the focus banner."""
    current = ""
    starts: list[str] = []
    for row in map(json.loads, run.session.logs_path.read_text().splitlines()):
        if row["type"] == "task.surfaced":
            current = row["task_id"]
        elif row["type"] == "compact.cleared":
            assert row["reason"] == "task"
            assert row["task_id"] == current
            starts.append(current)
    assert not run.events("compact.requested")
    assert not run.events("compact.summarize.call")
    assert not run.events("compact.summarize.done")
    return starts


@pytest.mark.parametrize(
    ("trigger", "expected"),
    [
        ("queued", ["0002", "0006"]),
        ("top_level", ["0002", "0006", "0008", "0010"]),
        ("all", ["0002", "0006", "0007", "0008", "0009", "0010"]),
    ],
)
def test_frontier(tmp_path: pathlib.Path, trigger: str, expected: list[str]) -> None:
    """Only the first leaf starts its ancestors. Claims start once, returns never do."""
    run = _run(tmp_path, trigger)
    ipc_requests.queue_request(run.session.session_dir, "task", "Write the parser")
    claim = bridges._tool_call("update_task", {"id": "0010", "status": "in_progress"}, "claim")
    run.play(
        opening._read(1),
        opening._read(2),
        _add(4),
        opening._pass("0004"),  # The opening job still owns the conversation.
        opening._finish(5),
        _add(5),
        _add(6, "0003"),
        _add(7, "0003"),
        _add(8, "0005"),
        _add(9, "0005"),
        opening._pass("0002"),
        opening._pass("0006"),
        opening._pass("0007"),
        opening._pass("0003"),
        opening._pass("0008"),
        opening._pass("0009"),
        _add(10),
        claim,
        opening._pass("0010"),
        opening._pass("0005"),
        queue_at=0,
    )
    assert "Current task (0004)" in run.calls[3]
    assert run.calls[5].count("Current task (0002)") == 1
    assert "Current task (0010)" in run.calls[-2]
    assert "Current task (0005)" in run.calls[-1]
    assert _starts(run) == expected
    request = str(run.provider.call.call_args_list[5].kwargs["messages"])
    assert "read-1" not in request
    assert "finish-5" in request
    assert "The earlier history was left out without a summary." in request


def test_task_clear_line(tmp_path: pathlib.Path) -> None:
    """The live line counts operator inputs, not tool messages and harness notices."""
    run = _run(tmp_path)
    lines: list[str] = []
    run.worker.logger = lines.append
    assert run.worker.events is not None
    run.worker.events.subscribe(
        functools.partial(execution_harness.headless_marker, log=lines.append)
    )
    run.play(opening._read(1), opening._read(2), opening._finish(3), opening._read(4), queue_at=0)
    (row,) = run.events("compact.cleared")
    assert [line for line in lines if "context cleared" in line] == [
        f"[agent6] context cleared at task start: {row['dropped_messages']} messages dropped; "
        "kept the task. The session continues."
    ]


def test_standing_and_resume(tmp_path: pathlib.Path) -> None:
    """A resume skips its first focus, then starts ordinary tasks but not the standing goal."""
    run = _run(tmp_path, "all")
    run.worker.resume_state_path = run.session.session_dir / "resume.json"
    run.worker.standing_goal = "Check the parser"
    run.play(opening._read(1), opening._read(2), opening._finish(3), queue_at=0)
    run.provider.call.side_effect = [
        _add(4),
        opening._pass("0003"),
        opening._pass("0004"),
        opening._read(7),
    ]
    run.worker.max_turns = 4
    run.worker.resume(steer="Keep going")
    assert "Current task (0002): Check the parser" in str(run.provider.call.call_args)
    assert _starts(run) == ["0004"]


@pytest.mark.parametrize("enabled", [False, True])
def test_task_checkoff(tmp_path: pathlib.Path, enabled: bool) -> None:
    """An unsolicited checkoff block cannot pass or add tasks when check-off is off."""
    run = _run(tmp_path) if enabled else _run(tmp_path, task_checkoff=False)
    helper = run.worker.parts.compaction.helper
    assert isinstance(helper, mock.MagicMock)
    helper.call.return_value = dataclasses.replace(
        opening._prose(),
        text='Progress.\n```checkoff\n{"completed_ids":["0002"],"new_tasks":["Review"]}\n```',
    )
    pending = {4: "parser"}
    run.worker.bridge = dataclasses.replace(
        run.worker.bridge,
        compact_requested=lambda: pending.get(len(run.calls)),
        compact_clear=pending.clear,
    )
    run.play(_add(1), *(opening._read(i) for i in range(2, 6)))
    assert run.events("compact.summarize.done")
    request = str(helper.call.call_args)
    assert ("```checkoff" in request) is enabled
    assert ("The worker is tracking these OPEN tasks:" in request) is enabled
    assert "Progress." in run.calls[-1] and "```checkoff" not in run.calls[-1]
    assert run.graph.get("0002").status == ("passed" if enabled else "in_progress")
    assert ("0003" in run.graph.nodes()) is enabled
    assert any("0003" in e["nodes"] for e in run.events("graph.update")) is enabled


def test_operator_first(tmp_path: pathlib.Path) -> None:
    """Manual requests win at handover, even an empty focus, and consume that start."""
    run = _run(tmp_path)
    # Clear, focused compact, both, plain compact, then automatic.
    for n in range(4):
        ipc_requests.queue_request(run.session.session_dir, "task", f"Work {n}")
    pending = {6: "parser", 8: "writer", 10: ""}
    clears = {4, 8}

    def take_clear() -> bool:
        if len(run.calls) in clears:
            clears.remove(len(run.calls))
            return True
        return False

    def compact_clear() -> None:
        del pending[len(run.calls)]

    run.worker.bridge = dataclasses.replace(
        run.worker.bridge,
        take_clear=take_clear,
        compact_requested=lambda: pending.get(len(run.calls)),
        compact_clear=compact_clear,
    )
    run.play(
        opening._read(1),
        opening._read(2),
        opening._read(3),
        opening._finish(4),
        opening._read(5),
        opening._pass("0002"),
        opening._read(7),
        opening._pass("0003"),
        opening._read(9),
        opening._pass("0004"),
        opening._read(11),
        opening._pass("0005"),
        opening._read(13),
        queue_at=0,
    )
    assert [r["reason"] for r in run.events("compact.cleared")] == ["operator", "operator", "task"]
    assert [r["reason"] for r in run.events("compact.summarize.done")] == ["requested", "requested"]
    assert [r["focus"] for r in run.events("compact.requested")] == ["parser", "writer", ""]
    assert [r["reason"] for r in run.events("compact.refused")] == ["/clear superseded /compact"]


def test_size_and_cold_resume(tmp_path: pathlib.Path) -> None:
    """The size checks yield this turn. A later cold resume sees the saved restart."""
    run = _run(tmp_path)
    run.worker.resume_state_path = run.session.session_dir / "resume.json"

    def take_requests() -> list[ipc_requests.OperatorRequest]:
        if len(run.calls) == 4:
            harness_env.rebuild(
                run.worker,
                compaction=dataclasses.replace(
                    run.worker.parts.compaction, drop_at_chars=1, summarize_at_chars=2
                ),
            )
        return ipc_requests.drain_requests(run.session.session_dir)

    run.worker.bridge = dataclasses.replace(run.worker.bridge, take_requests=take_requests)
    run.play(
        opening._read(1),
        opening._read(2),
        opening._read(3),
        opening._finish(4),
        opening._read(5),
        queue_at=0,
    )
    assert _starts(run) == ["0002"]
    assert not run.events("compact.dropped")
    with run.session.logs_path.open("a") as stream:
        print(json.dumps(cold.request()), file=stream)
    harness_env.rebuild(
        run.worker, media_input=media.InputCapabilities(kinds.ModelRoute("other", "route"))
    )
    harness_env.rebuild(
        run.worker,
        compaction=dataclasses.replace(run.worker.parts.compaction, cold_start="truncate"),
    )
    run.worker.max_turns = 1
    run.provider.call.side_effect = [opening._read(6)]
    run.worker.resume(steer="Continue")
    assert [r["action"] for r in run.events("compact.cold_start")] == ["truncate"]
    sent = str(run.provider.call.call_args.kwargs["messages"])
    assert "read-5" in sent and "read-1" not in sent


@pytest.mark.parametrize("endpoint", [False, True])
def test_refusal_keeps_history(tmp_path: pathlib.Path, endpoint: bool) -> None:
    """A refused task clear keeps the history without suppressing endpoint edits."""
    finish = opening._finish(4)
    run = _run(tmp_path)
    if endpoint:
        harness_env.rebuild(run.worker, compactor=driver.Endpoint())
        harness_env.rebuild(
            run.worker,
            compaction=dataclasses.replace(
                run.worker.parts.compaction,
                endpoint=provider_types.EndpointCompaction(True, True),
                drop_at_chars=1,
            ),
        )
    thinking = {"type": "thinking", "thinking": "Reasoning", "signature": "bound"}
    finish.raw["content"].insert(0, thinking)
    extra = {
        "thinking": {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}}
    }
    cfg = config_model.Config.model_validate(
        {"providers": {"p": {"backend": "anthropic", "extra_body": extra}}}
    )
    harness_env.rebuild(
        run.worker, config=run.worker.parts.config.model_copy(update={"providers": cfg.providers})
    )
    harness_env.rebuild(run.worker, media_input=media.InputCapabilities(kinds.ModelRoute("p", "m")))
    run.play(
        opening._read(1),
        opening._read(2),
        opening._read(3),
        finish,
        opening._read(5),
        opening._read(6),
        queue_at=0,
    )
    assert not run.events("compact.cleared") and not run.events("compact.summarize.done")
    (refusal,) = run.events("compact.refused")
    assert "prefix_mismatch_behavior" in refusal["reason"]
    assert "read-1" in str(run.provider.call.call_args.kwargs["messages"])
    if endpoint:
        first_on_task = run.provider.call.call_args_list[4].kwargs
        assert isinstance(first_on_task.get("compaction"), provider_types.ClearToolResults)


def test_empty_clear(tmp_path: pathlib.Path) -> None:
    """An endpoint retains the task and unread results. Nothing else means no marker."""
    run = _run(tmp_path, "all")
    harness_env.rebuild(
        run.worker,
        compaction=dataclasses.replace(
            run.worker.parts.compaction, endpoint=provider_types.EndpointCompaction(True, True)
        ),
    )
    harness_env.rebuild(run.worker, compactor=driver.Endpoint())
    conversation = endpoint_strategy._reads(1)
    state = loop_state.LoopState(original_task="task", tool_calls=1)
    context = loop_prepare.compaction_context(run.worker, conversation, state, [])
    before = conversation.to_wire()
    assert not loop_prepare.clear_context(run.worker, state, context, starting_task="0002")
    assert conversation.to_wire() == before
    endpoint_strategy._with_reads(conversation, 1)
    assert loop_prepare.clear_context(run.worker, state, context, starting_task="0003")
    assert not run.events("compact.refused")
    assert [e["task_id"] for e in run.events("compact.cleared")] == ["0003"]


def test_endpoint(tmp_path: pathlib.Path) -> None:
    """An endpoint must neither clear tools nor summarize for size in the clear turn."""
    run = _run(tmp_path)
    harness_env.rebuild(run.worker, compactor=driver.Endpoint())
    harness_env.rebuild(
        run.worker,
        compaction=dataclasses.replace(
            run.worker.parts.compaction, endpoint=provider_types.EndpointCompaction(True, True)
        ),
    )

    def take_requests() -> list[ipc_requests.OperatorRequest]:
        if run.provider.call.call_count == 4:
            harness_env.rebuild(
                run.worker,
                compaction=dataclasses.replace(
                    run.worker.parts.compaction, drop_at_chars=1, summarize_at_chars=2
                ),
            )
        return ipc_requests.drain_requests(run.session.session_dir)

    run.worker.bridge = dataclasses.replace(run.worker.bridge, take_requests=take_requests)
    run.worker.max_turns = 5
    ipc_requests.queue_request(run.session.session_dir, "task", "Write a test")
    run.provider.call.side_effect = [
        opening._read(1),
        opening._read(2),
        opening._read(3),
        opening._finish(4),
        opening._read(5),
        opening._prose(),
    ]
    run.worker.run(opening._OPENING)
    assert _starts(run) == ["0002"]
    assert run.provider.call.call_count == 5
    assert run.provider.call.call_args.kwargs.get("compaction") is None
    request = str(run.provider.call.call_args.kwargs["messages"])
    assert "read-1" not in request and "finish-4" in request


def test_delegated(tmp_path: pathlib.Path) -> None:
    """The parent acts for its own task but neither holds nor returns are starts."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    session = layout.SessionLayout(tmp_path / "state", "run")
    graph = curator.GraphCurator(session)
    children = background._Children(repo, "run")
    script = background._Script(
        (None, opening._read(1)),
        (None, opening._finish(2)),
        (
            None,
            background._calls(
                ("add_task", {"title": "Count pears"}), ("parallel", {"task_id": "0003"})
            ),
        ),
        (None, opening._read(4)),
        (lambda: children.end("run-p1-l1"), opening._read(5)),
        (None, opening._pass("0003")),
        (None, _add(4)),
        (None, opening._read(8)),
    )
    worker = background._harness(
        repo, session.session_dir, script, children, max_turns=8, curator=graph
    )
    settings = harness_config.CompactionConfig.model_validate({"clear_at_task_start": "all"})
    harness_env.rebuild(
        worker, config=worker.parts.config.model_copy(update={"compaction": settings})
    )
    worker.standing_goal = "Check the inventory"
    worker.run("Inventory")
    assert "A child returned. This task awaits a status from its parent." in script.seen[5]
    assert "Current task (0004)" in script.seen[-1]
    (clear,) = background._events(session.session_dir, "compact.cleared")
    assert clear["task_id"] == "0004"


@pytest.mark.parametrize("trigger", ["queued", "top_level", "all"])
def test_attempt(tmp_path: pathlib.Path, trigger: str) -> None:
    """A parallel attempt reads the child snapshot and starts only its own work."""
    run = _run(tmp_path, trigger)
    parent = background._config().model_copy(
        update={"compaction": run.worker.parts.config.compaction}
    )
    path = tmp_path / "child.toml"
    path.write_text(child_snapshot.build(parent, explicit_leaves=frozenset()))
    harness_env.rebuild(run.worker, config=child_snapshot.load(tmp_path / "repo", path).config)
    run.worker.task_source = "model"
    run.worker.standing_goal = "Check the parser"
    run.play(
        opening._read(1),
        _add(3),
        opening._pass("0003"),
        opening._finish(4),
        _add(4),
        _add(5, "0004"),
        opening._read(7),
    )
    assert "Current task (0005)" in run.calls[-1]
    assert _starts(run) == {"queued": [], "top_level": ["0004"], "all": ["0004", "0005"]}[trigger]


def _mode_starts(tmp_path: pathlib.Path, mode: str) -> list[str]:
    run = _run(tmp_path, "all")
    if mode == "run":
        run.play(opening._read(1), opening._finish(2), opening._read(3), queue_at=0)
        return _starts(run)
    if mode in ("judge", "reviewer"):
        run.worker.mode = "reviewer"
        run.worker.contract = kinds.ConversationContract(
            "Review", "Inspect", 3, actor=mode, allowed_tools=("read_file",)
        )
    elif mode == "plan":
        run.worker.mode = "plan"
        run.worker.plan_output_path = run.session.session_dir / "plan.md"
    else:
        run.worker.mode = "ask"
    run.play(opening._read(1), _add(2) if mode == "plan" else opening._read(2), opening._read(3))
    assert len(run.calls) == 3
    assert not run.events("task.surfaced")
    return _starts(run)


def test_only_run_has_focus(tmp_path: pathlib.Path) -> None:
    """Only a run can trigger a clear, even with a curator in every mode."""
    starts = {}
    for mode in ("ask", "plan", "judge", "reviewer", "run"):
        path = tmp_path / mode
        path.mkdir()
        starts[mode] = _mode_starts(path, mode)
    assert starts == {"ask": [], "plan": [], "judge": [], "reviewer": [], "run": ["0002"]}


def test_claude(tmp_path: pathlib.Path) -> None:
    """A clear must replace the live session before sending the next task."""
    run = _run(tmp_path)
    turns = [
        claude._round(tool_uses=list(reply.tool_uses))
        for reply in (opening._read(1), opening._read(2), opening._finish(3))
    ]
    binary, capture = claude._install(tmp_path, {"turns": [turns]})
    worker = claude._provider(binary)
    harness_env.rebuild(run.worker, provider=worker)
    harness_env.rebuild(
        run.worker,
        compaction=dataclasses.replace(
            run.worker.parts.compaction,
            summarizer="worker",
            endpoint=provider_types.EndpointCompaction(keeps_session=True),
        ),
    )
    ipc_requests.queue_request(run.session.session_dir, "task", "Write a test")
    run.worker.max_turns = 4
    try:
        run.worker.run(opening._OPENING)
        assert _starts(run) == ["0002"]
        first, second = claude._spawns(capture)
        assert not claude._alive(first["pid"]) and claude._alive(second["pid"])
        assert "Current task (0002)" in claude._user_texts(capture)[-1]
    finally:
        worker.close()
