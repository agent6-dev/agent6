"""Exercise a compaction strategy supplied by a harness caller."""

from __future__ import annotations

import functools
import json
import pathlib

from agent6.harness import driver_parts, loop, loop_conversation, loop_drive, run_chain
from agent6.harness.compaction import strategy
from tests.unit import test_loop_wire_golden as scripted


class KeepLastExchange:
    """Keep the newest complete tool exchange."""

    def __init__(self) -> None:
        self.turns = 0

    def compact(self, context: strategy.Context) -> bool:
        self.turns += 1
        messages = context.conversation.messages
        if len(messages) < 5:
            return False
        context.check_stop()
        context.conversation.restart(
            context.restart_notice((), summary="Kept the newest exchange."), keep=messages[-2:]
        )
        return True


def test_standalone_strategy_replaces_the_history_the_worker_receives(
    tmp_path: pathlib.Path,
) -> None:
    snap = tmp_path / "loop_state.json"
    worker = scripted._WorkerScript([scripted._RESPONSES[i] for i in (0, 2, 4)], snap)
    keep = KeepLastExchange()
    harness = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(tmp_path),
            config=scripted._config(),
            provider=worker,
            compactor=keep,
        ),
        dispatcher=scripted._Dispatcher([False]),  # pyrefly: ignore[bad-argument-type]
        logger=lambda _: None,
        resume_state_path=snap,
    )
    conversation = loop_conversation.Conversation()
    conversation.notice("TASK: keep the newest exchange")
    result = loop_drive.drive_loop(
        harness,
        system="SYSTEM",
        conversation=conversation,
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="keep the newest exchange",
    )
    assert result.completed and keep.turns == len(worker.captured) == 3
    last = json.loads(worker.captured[-1]["messages"])
    assert "TASK: keep the newest exchange" not in str(last)
    assert "Kept the newest exchange." in str(last)
    assert "tu-1a" not in str(last) and "tu-1b" not in str(last)
    call, answer, line = (message["content"][0] for message in last[-3:])
    assert call["id"] == answer["tool_use_id"] == "tu-3"
    assert line["text"].startswith('<harness topic="budget">')
