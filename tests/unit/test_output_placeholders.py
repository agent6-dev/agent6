"""Tool results remain readable by name after a local history rewrite."""

from __future__ import annotations

import hashlib
import json
import pathlib
from unittest import mock

import pytest

from agent6 import kinds
from agent6.harness import (
    loop_conversation,
    loop_drive,
    loop_resume,
    loop_snapshot,
    loop_state,
    result_fit,
    tool_effects,
)
from agent6.harness.compaction import rules
from agent6.sessions import event_log
from agent6.tools import result_format, results
from tests import harness_env
from tests.unit import (
    test_cold_start,
    test_cold_start_rule,
    test_fork_checkpoint,
    test_harness,
    turn_context,
)


def _path(text: str) -> str:
    return f"/agent6-outputs/{hashlib.sha256(text.encode()).hexdigest()}.txt"


def _first(conversation: loop_conversation.Conversation) -> loop_conversation.ToolResultItem:
    return next(
        item
        for message in conversation.messages
        if isinstance(message, loop_conversation.UserMessage)
        for item in message.items
        if isinstance(item, loop_conversation.ToolResultItem)
    )


def _exchange(
    conversation: loop_conversation.Conversation,
    store: result_fit.OutputStore,
    text: str,
    *,
    command: bool = False,
    repeat: bool = False,
) -> loop_conversation.ToolResultItem:
    name = "run_command" if command else "read_file"
    args = {"argv": ["test"]} if command else {"path": "doc"}
    assistant = conversation.assistant(
        [{"type": "tool_use", "name": name, "input": args, "id": f"t{len(conversation)}"}]
    )
    result = None
    if command:
        raw_command = kinds.CommandResult(("test",), 0, text, "warning", 1, False)
        result = result_format.exec_result(raw_command)
    raw = json.dumps(result.to_wire() if result else {"content": text})
    stub = "Repeated." if repeat else None
    item = tool_effects.bounded_result(
        assistant.tool_uses[0], raw, stub, (), result, result_fit.TOOL_RESULT_CAP, store
    )
    conversation.results([item])
    return item


def _replace(
    conversation: loop_conversation.Conversation, store: result_fit.OutputStore, kind: str
) -> loop_conversation.ToolResultItem:
    if kind == "repeat":
        return _first(conversation)
    conversation.assistant([{"type": "text", "text": "received"}])
    distill = kind in ("distilled", "demoted")
    stats = rules.compact_old_tool_results(
        conversation,
        store=store,
        max_total_bytes=None if kind == "cold" else 2000,
        keep_recent=0,
        gister=(lambda _: {"doc": "summary " * 25}) if distill else None,
    )
    if kind == "duplicate":
        assert stats.deduped_calls
    if distill:
        assert stats.gist_paths == ("doc",)
    if kind == "demoted":
        stats = rules.compact_old_tool_results(
            conversation, max_total_bytes=50, keep_recent=0, store=store
        )
        assert stats.demoted_paths == ("doc",)
    return _first(conversation)


@pytest.mark.parametrize("kind", ["bare", "distilled", "demoted", "duplicate", "cold", "repeat"])
@pytest.mark.parametrize("size", [5000, 100_000])
def test_placeholder_keeps_the_serialized_result(
    tmp_path: pathlib.Path, kind: str, size: int
) -> None:
    store = result_fit.OutputStore(tmp_path)
    conversation = loop_conversation.Conversation()
    text = "x" * size
    raw = json.dumps({"content": text})
    source = _exchange(conversation, store, text, repeat=kind == "repeat")
    if kind == "duplicate":
        _exchange(conversation, store, text)
    if size == 5000 and kind != "repeat":
        assert not source.outputs and not (tmp_path / "outputs").exists()
    item = _replace(conversation, store, kind)
    suffix = f" Full text: {_path(raw)}."
    if kind == "repeat":
        assert json.loads(item.content)["repeated"].endswith(suffix)
    else:
        assert item.content.endswith(suffix + ">")
    (ref,) = item.outputs
    assert ref.path == _path(raw)
    assert (tmp_path / "outputs" / f"{ref.sha256}.txt").read_text() == raw
    assert len(list((tmp_path / "outputs").iterdir())) == 1


@pytest.mark.parametrize("kind", ["bare", "duplicate", "cold", "repeat"])
@pytest.mark.parametrize("size", [5000, 100_000])
def test_command_placeholder_adds_each_missing_stream(
    tmp_path: pathlib.Path, kind: str, size: int
) -> None:
    store = result_fit.OutputStore(tmp_path)
    conversation = loop_conversation.Conversation()
    gap = "\n[agent6-jail] output over the retained cap; 12 bytes omitted here\n"
    text = "x" * size + gap
    _exchange(conversation, store, text, command=True, repeat=kind == "repeat")
    if kind == "duplicate":
        _exchange(conversation, store, text, command=True)
    item = _replace(conversation, store, kind)
    suffix = f" Partial stdout: {_path(text)}. Full stderr: {_path('warning')}."
    if kind == "repeat":
        assert json.loads(item.content)["repeated"].endswith(suffix)
    else:
        assert item.content.endswith(suffix + ">")
    assert [ref.part for ref in item.outputs] == ["stdout", "stderr"]
    for ref, original in zip(item.outputs, (text, "warning"), strict=True):
        assert (tmp_path / "outputs" / f"{ref.sha256}.txt").read_text() == original


@pytest.mark.parametrize("command", [False, True])
def test_placeholder_marks_a_fitted_excerpt_partial(tmp_path: pathlib.Path, command: bool) -> None:
    """After a failed save, compaction advertised the fitted excerpt as the full original."""
    store = result_fit.OutputStore(tmp_path)
    conversation = loop_conversation.Conversation()
    blocked = tmp_path / "outputs"
    blocked.touch()
    source = _exchange(conversation, store, "x" * 70_000, command=command)
    assert not source.outputs and "full text not saved" in source.content
    blocked.unlink()
    item = _replace(conversation, store, "bare")
    excerpt = json.loads(source.content)["stdout"] if command else source.content
    assert not item.outputs[0].complete
    assert f"Partial {'stdout' if command else 'text'}: {_path(excerpt)}." in item.content
    if command:
        assert item.outputs[1].complete and "Full stderr:" in item.content


def test_failed_placeholder_save_reports_the_tool_call(tmp_path: pathlib.Path) -> None:
    (tmp_path / "outputs").touch()
    log = tmp_path / "logs.jsonl"
    store = result_fit.OutputStore(tmp_path, event_log.EventSink(log).emit)
    conversation = loop_conversation.Conversation()
    source = _exchange(conversation, store, "x" * 5000)
    item = _replace(conversation, store, "bare")
    assert item.content.endswith(" Full text not saved: File exists.>") and not item.outputs
    event = json.loads(log.read_text())
    assert event["type"] == "output.write_failed"
    assert event["provider_tool_call_id"] == source.tool_use_id


@pytest.mark.parametrize(
    "name", ["run_verify_command", "run_command", "run_metric_command", "fetch"]
)
def test_placeholder_saves_an_error_as_the_serialized_result(
    tmp_path: pathlib.Path, name: str
) -> None:
    conversation = loop_conversation.Conversation()
    turn = conversation.assistant([{"type": "tool_use", "id": "t", "name": name, "input": {}}])
    text = json.dumps({"error": "message" * 1000})
    conversation.results([loop_conversation.ToolResultItem("t", text, turn.tool_uses[0])])
    item = _replace(conversation, result_fit.OutputStore(tmp_path), "bare")
    assert item.content.endswith(f" Full text: {_path(text)}.>")


def test_cold_resume_saves_just_the_results_it_drops(tmp_path: pathlib.Path) -> None:
    wire, _, _, _ = test_cold_start._resume(
        tmp_path, "drop", [test_cold_start_rule.request(model="other")]
    )
    old = "Old evidence." * 500
    more = "More evidence." * 500
    assert f" Full text: {_path(old)}.>" in str(wire)
    assert {path.read_text() for path in (tmp_path / "outputs").iterdir()} == {old, more}


def test_small_result_is_not_saved_when_its_marker_would_be_larger(tmp_path: pathlib.Path) -> None:
    conversation = loop_conversation.Conversation()
    store = result_fit.OutputStore(tmp_path)
    item = _exchange(conversation, store, "x" * 180)
    assert _replace(conversation, store, "cold") == item
    assert not (tmp_path / "outputs").exists()


def test_a_checkpoint_names_the_joined_output_of_a_failed_baseline(tmp_path: pathlib.Path) -> None:
    conversation = loop_conversation.Conversation()
    harness = test_harness._wf(mode="run", events=event_log.EventSink(tmp_path / "logs.jsonl"))
    harness.parts.config.models = turn_context.role_models(verify="finish")
    harness.parts.config.harness.verify.command = ("check",)
    harness_env.rebuild(harness)
    command = results.ExecResult(1, "begin", "end" * 2000, 4, False)
    with mock.patch.object(harness.dispatcher, "run_verify", return_value=command):
        loop_drive.start_fresh(harness, test_harness._state(), conversation, start_turn=1)
    text = f"{command.stdout}\n{command.stderr}"
    assert _path(text) in str(conversation.to_wire())
    assert "outputs" not in conversation.to_wire()[0]["content"][0]
    saved = conversation.to_wire(snapshot=True)
    (ref,) = loop_conversation.referenced_outputs(saved)
    assert ref.path == _path(text) and ref.total == len(text) and ref.unit == "characters"
    assert loop_conversation.Conversation.from_wire(saved).to_wire(snapshot=True) == saved


def test_summary_restart_keeps_references_off_the_provider_wire(tmp_path: pathlib.Path) -> None:
    store = result_fit.OutputStore(tmp_path)
    conversation = loop_conversation.Conversation()
    _exchange(conversation, store, "old" * 30_000)
    recent = _exchange(conversation, store, "new" * 30_000)
    conversation.restart("summary", keep=conversation.messages[-2:])
    assert _first(conversation).outputs == recent.outputs
    assert "outputs" not in conversation.to_wire()[-1]["content"][0]
    saved = conversation.to_wire(snapshot=True)
    assert _first(loop_conversation.Conversation.from_wire(saved)).outputs == recent.outputs
    del saved[-1]["content"][0]["outputs"]
    assert not _first(loop_conversation.Conversation.from_wire(saved)).outputs


def test_checkpoint_and_resume_load_the_same_references(tmp_path: pathlib.Path) -> None:
    conversation = loop_conversation.Conversation()
    result = _exchange(conversation, result_fit.OutputStore(tmp_path), "x" * 100_000, command=True)
    snapshot = loop_snapshot.SessionSnapshot(
        observed=None,
        messages=conversation.to_wire(snapshot=True),
        tool_calls=1,
        next_turn=2,
        original_task="t",
        root_task_id=None,
        verify_command=(),
    )
    cp = tmp_path / "checkpoints" / "0002.json"
    cp.parent.mkdir()
    loop_snapshot.write_checkpoint(cp, snapshot)
    resume = tmp_path / "loop_state.json"
    resume.write_text(snapshot.model_dump_json())
    for path in (resume, cp):
        loaded = loop_snapshot.load_session_snapshot(path)
        restored = loop_conversation.Conversation.from_wire(loaded.messages)
        assert _first(restored).outputs == result.outputs


def test_recovery_restores_a_returned_result_before_resuming(tmp_path: pathlib.Path) -> None:
    conversation = loop_conversation.Conversation()
    conversation.notice("task")
    snapshot = loop_snapshot.SessionSnapshot(
        observed=None,
        messages=conversation.to_wire(snapshot=True),
        tool_calls=0,
        next_turn=1,
        original_task="t",
        root_task_id=None,
        verify_command=(),
    )
    result = _exchange(conversation, result_fit.OutputStore(tmp_path), "x" * 100_000)
    assistant = conversation.messages[-2]
    assert isinstance(assistant, loop_conversation.AssistantMessage)
    turn = loop_state.TurnState(1, mock.MagicMock(), assistant, tool_results=[result])
    harness = test_fork_checkpoint._wf(resume_state_path=tmp_path / "loop_state.json")
    loop_resume.mark_turn(harness, test_harness._state(), turn)
    folded, missing = loop_resume.fold_interrupted_turn(harness, snapshot)
    assert not missing and folded.next_turn == 2
    assert (
        _first(loop_conversation.Conversation.from_wire(folded.messages)).outputs == result.outputs
    )
    assert not loop_snapshot.InFlightResult.model_validate({"content": "old"}).outputs
