# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What an editor is told a run did.

Projected from the SAME fold the CLI, TUI and web render, so a fourth surface
cannot disagree with the other three about what happened.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, cast

import pytest

from agent6 import directive
from agent6.ui.acp import model as acp_model
from agent6.ui.acp import updates as acp_updates
from agent6.ui.acp import wire
from agent6.viewmodel import transcript, transcript_items
from tests import marker_rows
from tests.acp import v1


def updates_for_events(
    events: list[dict[str, Any]], *, acp_session_id: str
) -> list[dict[str, Any]]:
    """One fold across the sequence; fresh folds per event emit each partial message as whole."""
    fold = transcript.TranscriptFold()
    out: list[dict[str, Any]] = []
    announced: set[str] = set()
    for event in events:
        for item in fold.feed(event):
            out.extend(
                v1.updates_for(
                    item, acp_session_id=acp_session_id, announced=item.call_id in announced
                )
            )
            if item.kind in ("tool", "verify"):
                announced.add(item.call_id)
    return out


def _kinds(updates: list[dict[str, Any]]) -> list[str]:
    return [u["params"]["update"]["sessionUpdate"] for u in updates]


def test_verification_settles_the_same_editor_call() -> None:
    """Changing a tool item into a verification cannot strand the editor's pending call."""
    from tests.unit import test_transcript_verify

    for model in (False, True):
        updates = updates_for_events(
            test_transcript_verify.attempt(model=model), acp_session_id="s"
        )
        assert _kinds(updates).count("tool_call") == 1
        assert _kinds(updates)[-1] == "tool_call_update"
        rows = [u["params"]["update"] for u in updates]
        assert len({row["toolCallId"] for row in rows}) == 1
        assert rows[-1]["status"] == "completed"


def test_reasoning_and_answer_are_different_channels() -> None:
    """Thinking is its own delta; conflated, the model's scratch work reads as its answer."""
    thinking = v1.updates_for(
        transcript_items.TranscriptItem("thinking", body="let me look"), acp_session_id="s"
    )
    text = v1.updates_for(
        transcript_items.TranscriptItem("text", body="the answer"), acp_session_id="s"
    )
    assert _kinds(thinking) == ["agent_thought_chunk"]
    assert _kinds(text) == ["agent_message_chunk"]


def test_the_operators_own_words_echo_back_as_theirs() -> None:
    """A steer is the human speaking.

    Attributing it to the agent would make the transcript lie about who said what.
    """
    updates = v1.updates_for(
        transcript_items.TranscriptItem("operator", body="also add a flag"), acp_session_id="s"
    )
    assert _kinds(updates) == ["user_message_chunk"]


def test_an_unmapped_item_names_its_kind_in_an_agent_message() -> None:
    """A fold extension remains visible even before ACP gains a native mapping."""
    (notification,) = v1.updates_for(
        transcript_items.TranscriptItem(
            cast("transcript_items.ItemKind", "future_kind"), body="Recorded detail"
        ),
        acp_session_id="s",
    )
    update = notification["params"]["update"]
    assert update["sessionUpdate"] == "agent_message_chunk"
    assert update["content"]["text"] == "[agent6] future_kind: Recorded detail\n"


def test_a_tool_is_a_call_and_then_an_outcome() -> None:
    """A tool call goes out when the fold sees it and its outcome when the result lands.

    An editor that only saw the finished pair could not show a long verify in progress.
    """
    call: dict[str, Any] = {
        "type": "tool.call",
        "name": "run_verify_command",
        "args_preview": {},
        "call_id": 1,
    }
    result = {"type": "tool.result", "name": "run_verify_command", "ok": True, "call_id": 1}
    updates = updates_for_events([call, result], acp_session_id="s")
    assert _kinds(updates) == ["tool_call", "tool_call_update"]
    announced, done = (u["params"]["update"] for u in updates)
    assert announced["toolCallId"] == done["toolCallId"], "the update must pair with its call"
    assert announced["status"] == "in_progress"
    assert done["status"] == "completed"


def test_known_tools_carry_their_acp_kinds() -> None:
    expected = {
        "read_file": "read",
        "apply_edit": "edit",
        "merge_child": "execute",
        "run_command": "execute",
        "fetch": "fetch",
    }
    for name, kind in expected.items():
        (notification,) = v1.updates_for(
            transcript_items.TranscriptItem("tool", name=name), acp_session_id="s"
        )
        assert notification["params"]["update"]["kind"] == kind


def test_journaled_tool_paths_reach_the_editor_as_absolute_locations() -> None:
    """An edit's journaled paths reach the editor, so it follows the files the run changed."""
    fold = transcript.TranscriptFold()
    fold.feed(
        {
            "type": "tool.call",
            "name": "apply_edit",
            "args_preview": {"path": "src/agent6/ui/acp/updates.py"},
            "call_id": 1,
        }
    )
    (item,) = fold.feed(
        {
            "type": "tool.result",
            "name": "apply_edit",
            "ok": True,
            "paths": ["src/agent6/ui/acp/updates.py"],
            "call_id": 1,
        }
    )

    (notification,) = v1.updates_for(
        item,
        acp_session_id="s",
        cwd=pathlib.Path("/repo"),
        paths=("src/agent6/ui/acp/updates.py",),
    )

    assert notification["params"]["update"]["locations"] == [
        {"path": "/repo/src/agent6/ui/acp/updates.py"}
    ]


def test_an_approval_wait_reads_pending_then_in_progress() -> None:
    """A call awaiting approval reads `pending`, updating the call already announced."""
    call = {
        "type": "tool.call",
        "name": "run_command",
        "args_preview": {"argv": ["ls"]},
        "call_id": 1,
    }
    prompt = {
        "type": "approval.prompt",
        "id": "approval-1",
        "prompt": "Allow run_command: ls",
        "call_id": 1,
    }
    answer = {"type": "approval.answer", "id": "approval-1", "approved": True}
    result = {"type": "tool.result", "name": "run_command", "ok": True, "call_id": 1}
    updates = updates_for_events([call, prompt, answer, result], acp_session_id="s")
    assert _kinds(updates) == ["tool_call"] + ["tool_call_update"] * 3
    assert [u["params"]["update"]["status"] for u in updates] == [
        "in_progress",
        "pending",
        "in_progress",
        "completed",
    ]
    assert len({u["params"]["update"]["toolCallId"] for u in updates}) == 1


def test_a_denied_call_stays_pending_until_its_failed_result() -> None:
    """A denied call never runs: it keeps `pending`, never `in_progress`, then fails."""
    call = {"type": "tool.call", "name": "run_command", "args_preview": {"argv": ["ls"]}}
    prompt = {"type": "approval.prompt", "id": "approval-1", "prompt": "Allow", "call_id": 1}
    answer = {"type": "approval.answer", "id": "approval-1", "approved": False}
    result = {"type": "tool.result", "name": "run_command", "ok": False, "call_id": 1}
    updates = updates_for_events(
        [{**call, "call_id": 1}, prompt, answer, result], acp_session_id="s"
    )
    statuses = [u["params"]["update"]["status"] for u in updates]
    assert statuses == ["in_progress", "pending", "pending", "failed"]
    assert updates[2]["params"]["update"]["content"][0]["content"]["text"] == "denied"


def test_a_row_between_an_answer_and_its_result_shows_no_early_denial() -> None:
    """Another writer's row can land there: the wait's end is still read from the call's result."""
    call = {"type": "tool.call", "name": "run_command", "args_preview": {"argv": ["ls"]}}
    rows = [
        {**call, "call_id": 1},
        {"type": "approval.prompt", "id": "approval-1", "prompt": "Allow", "call_id": 1},
        {"type": "approval.answer", "id": "approval-1", "approved": False},
        {**call, "call_id": 2},
        {"type": "tool.result", "name": "run_command", "ok": False, "call_id": 1},
    ]
    stopped = [*rows[:-1], {**rows[-1], "stopped_by_operator": True}]

    def shown(events: list[dict[str, Any]]) -> list[str]:
        sent: list[dict[str, Any]] = []
        notify = v1.collector("s", sent)
        here = pathlib.Path("/repo")
        acp_updates.replay(events, session_id="s", cwd=here, objects_dir=here, notify=notify)
        calls = [u["params"]["update"] for u in sent if "toolCallId" in u["params"]["update"]]
        return [call["status"] for call in calls if call["toolCallId"].endswith(":1")]

    assert shown(rows) == ["in_progress", "pending", "pending", "failed"]
    assert shown(stopped) == ["in_progress", "pending", "failed"]


def test_a_failed_tool_says_so() -> None:
    (outcome,) = v1.updates_for(
        transcript_items.TranscriptItem("tool", name="run_command", arg="ls", ok=False),
        acp_session_id="s",
    )
    assert outcome["params"]["update"]["status"] == "failed"


def test_a_tool_still_running_is_not_reported_failed() -> None:
    """`ok=None` is no outcome yet: the call is announced, in progress, and nothing closes it."""
    updates = v1.updates_for(
        transcript_items.TranscriptItem("tool", name="grep", arg="x"), acp_session_id="s"
    )
    assert _kinds(updates) == ["tool_call"]
    assert updates[0]["params"]["update"]["status"] == "in_progress"


def test_an_empty_body_produces_nothing() -> None:
    """A blank chunk renders as an empty bubble in the editor."""
    assert (
        v1.updates_for(transcript_items.TranscriptItem("text", body="   "), acp_session_id="s")
        == []
    )


def test_every_notification_is_addressed_and_well_formed() -> None:
    updates = v1.updates_for(
        transcript_items.TranscriptItem("text", body="hi"), acp_session_id="sess-1"
    )
    (one,) = updates
    assert one["jsonrpc"] == "2.0"
    assert one["method"] == "session/update"
    assert one["params"]["sessionId"] == "sess-1"
    assert "id" not in one, "a notification expects no reply"
    json.dumps(one)  # it has to survive the wire


def test_deltas_are_folded_once_across_the_whole_run() -> None:
    """The fold is stateful: deltas accumulate and flush at a turn boundary.

    A fresh fold per event would emit every partial message as if it were whole.
    """
    events: list[dict[str, Any]] = [
        {"type": "model.text_delta", "text": "the "},
        {"type": "model.text_delta", "text": "answer"},
        {"type": "model.result", "actor": "worker", "ok": True},
    ]
    updates = updates_for_events(events, acp_session_id="s")
    assert _kinds(updates) == ["agent_message_chunk"]
    assert updates[0]["params"]["update"]["content"]["text"] == "the answer"


def test_a_headless_run_still_has_something_to_show() -> None:
    """Without streaming, the settled text on model.result reaches the editor."""
    events: list[dict[str, Any]] = [
        {"type": "model.result", "actor": "worker", "ok": True, "text": "done it"}
    ]
    updates = updates_for_events(events, acp_session_id="s")
    assert updates[0]["params"]["update"]["content"]["text"] == "done it"


def test_a_run_that_failed_does_not_render_as_silence() -> None:
    """The fold sets `body` only for a clean finish, carrying everything else in ok/name/detail.

    Reading body alone made a provider error, a budget stop and a turn cap produce ZERO
    notifications: an editor watching a run that simply stops.
    """
    labels = {
        "provider_error": "failed · provider error",
        "budget_exhausted": "stopped · budget exhausted",
        "max_turns": "stopped · max turns",
        "steer_abort": "stopped",
    }
    for reason, label in labels.items():
        events = [{"type": "session.stop", "reason": reason, "verification": "unverified"}]
        updates = updates_for_events(events, acp_session_id="s")
        assert updates, f"{reason} rendered as nothing"
        text = updates[-1]["params"]["update"]["content"]["text"]
        # The same status label as every header and listing.
        assert f"Session {label}" in text


def test_a_done_summary_is_bare_and_precedes_the_labelled_status() -> None:
    """Only the status carries [agent6], with one paragraph break after the summary."""
    item = transcript_items.TranscriptItem(
        "done", body=" \nThe model's summary.\n\n\n", name="finished", detail="1s"
    )
    updates = v1.updates_for(item, acp_session_id="s")
    assert _kinds(updates) == ["agent_message_chunk", "agent_message_chunk"]
    assert [u["params"]["update"]["content"]["text"] for u in updates] == [
        "The model's summary.\n\n",
        "[agent6] Session finished - 1s\n",
    ]


def test_a_done_without_a_summary_emits_only_the_status() -> None:
    """A blank summary produces no chunk or dangling punctuation in the ending."""
    for body in ("", " \n\n"):
        item = transcript_items.TranscriptItem("done", body=body)
        updates = v1.updates_for(item, acp_session_id="s")
        assert _kinds(updates) == ["agent_message_chunk"]
        assert updates[0]["params"]["update"]["content"]["text"] == "[agent6] Session ended\n"


def test_a_red_gate_does_not_look_like_a_green_one() -> None:
    """`finish_session` with verification="unverified" is a finish over a RED verify."""
    red = updates_for_events(
        [{"type": "session.stop", "reason": "finish_session", "verification": "unverified"}],
        acp_session_id="s",
    )
    green = updates_for_events(
        [{"type": "session.stop", "reason": "finish_session", "verification": "passed"}],
        acp_session_id="s",
    )
    assert (
        red[-1]["params"]["update"]["content"]["text"]
        != green[-1]["params"]["update"]["content"]["text"]
    )


def test_a_commit_is_not_dropped() -> None:
    """An auto-commit's sha and line count live in `detail`; keying on `body` dropped it."""
    updates = v1.updates_for(
        transcript_items.TranscriptItem("commit", arg="abc1234", detail="3 lines"),
        acp_session_id="s",
    )
    text = updates[0]["params"]["update"]["content"]["text"]
    assert text == "[agent6] committed abc1234 3 lines\n"


def test_journal_notices_are_labelled_as_agent6_prose() -> None:
    """A sandbox warning is not presented as the model's words."""
    updates = updates_for_events(
        [{"type": "jail.degraded", "detail": "user namespaces unavailable"}],
        acp_session_id="s",
    )
    assert updates[0]["params"]["update"]["content"]["text"] == (
        "[agent6] sandbox degraded: user namespaces unavailable\n"
    )


def test_two_identical_tool_calls_do_not_share_an_id() -> None:
    """ACP models a tool call as ONE thing with a lifecycle.

    Sharing an id made an editor overwrite the first call's failure with the second's success, the
    red run vanished from view.
    """
    events: list[dict[str, Any]] = [
        {
            "type": "tool.call",
            "name": "run_command",
            "args_preview": {"argv": ["pytest"]},
            "call_id": 1,
        },
        {"type": "tool.result", "name": "run_command", "call_id": 1, "ok": False},
        {
            "type": "tool.call",
            "name": "run_command",
            "args_preview": {"argv": ["pytest"]},
            "call_id": 2,
        },
        {"type": "tool.result", "name": "run_command", "call_id": 2, "ok": True},
    ]
    ids = {
        u["params"]["update"]["toolCallId"]
        for u in updates_for_events(events, acp_session_id="s")
        if "toolCallId" in u["params"]["update"]
    }
    assert len(ids) == 2, f"the two calls collided on {ids}"


def test_a_tool_call_id_is_unique_across_a_runs_executions() -> None:
    """The tool call id carries the execution, since a resumed dispatcher restarts its ids at 1.

    Keyed on the run id alone, execution 2's first call overwrote execution 1's in the editor.
    """
    item = transcript_items.TranscriptItem(
        kind="tool", name="run_command", arg="ls", ok=True, call_id="1"
    )
    first = acp_updates.tool_call_id(item, "brave-oak-AAAAAA", "a")
    second = acp_updates.tool_call_id(item, "brave-oak-AAAAAA", "b")
    assert first != second
    assert first.startswith("brave-oak-AAAAAA:")
    (announced,) = v1.updates_for(item, acp_session_id="s", wire_id=first)
    assert announced["params"]["update"]["toolCallId"] == first


@pytest.mark.parametrize("version", [1, 2])
def test_tool_frames_withhold_raw_arguments_and_output(
    version: int, tmp_path: pathlib.Path
) -> None:
    frames: list[dict[str, Any] | None] = []
    rows = [
        {
            "type": "tool.call",
            "call_id": 1,
            "name": "read_file",
            "args_preview": {"path": "a"},
            "args": {"path": "withheld-in"},
        },
        {
            "type": "tool.result",
            "call_id": 1,
            "name": "read_file",
            "summary": "ok",
            "ok": True,
            "output": "withheld-out",
        },
    ]
    acp_updates.replay(
        rows,
        session_id="s",
        cwd=tmp_path,
        objects_dir=tmp_path,
        notify=lambda u: frames.append(wire.render(version, u)),
    )
    assert len(frames) == 2 and "completed" in json.dumps(frames)
    assert not any(key in json.dumps(frames) for key in ("rawInput", "rawOutput", "withheld"))


def test_a_tools_output_is_wrapped_in_acps_tagged_content() -> None:
    """`ToolCallContent` is a discriminated union, not a ContentBlock array.

    From the published schema: `oneOf` [{type: "content", ...Content}, {type:
    "diff", ...}, {type: "terminal", ...}] with `discriminator.propertyName =
    "type"`. Sending the bare array made a strict client reject the whole
    notification, so the `completed`/`failed` it carried never arrived and
    the call announced one line earlier stayed `pending` for the rest of the
    session.
    """
    item = transcript_items.TranscriptItem(
        kind="tool", name="run_verify", arg="", ok=False, detail="exit 1"
    )
    (outcome,) = v1.updates_for(item, acp_session_id="s")
    content = outcome["params"]["update"]["content"]
    assert content == [{"type": "content", "content": {"type": "text", "text": "exit 1"}}]


def test_a_failed_tool_carries_the_output_that_explains_it() -> None:
    """The fold fills `tail` with the stderr/stdout of a failure for exactly this.

    Sending only `detail` left an editor showing "failed" and the word "exit 1", with the test log
    that says WHY nowhere on the wire.
    """
    item = transcript_items.TranscriptItem(
        kind="tool", name="run_verify", arg="", ok=False, detail="exit 1", tail="E   assert 1 == 2"
    )
    (outcome,) = v1.updates_for(item, acp_session_id="s")
    text = outcome["params"]["update"]["content"][0]["content"]["text"]
    assert "assert 1 == 2" in text


def test_model_text_cannot_carry_a_terminal_escape_to_the_editor() -> None:
    """OSC and CSI escapes are scrubbed from every text field; newlines and tabs stay.

    The renderer is a third party, so agent6 cannot assume it treats an escape as inert.
    """
    hostile = "hi\x1b]0;pwned\x07 there\x1b[2J\nsecond\tline"
    (update,) = v1.updates_for(
        transcript_items.TranscriptItem(kind="text", body=hostile), acp_session_id="s"
    )
    text = update["params"]["update"]["content"]["text"]
    assert "\x1b" not in text and "\x07" not in text
    assert "\nsecond\tline" in text, "real whitespace is content, not an escape"


def test_a_tool_call_title_is_scrubbed_like_its_content() -> None:
    """The `title` is scrubbed like `content`; it is the model's own argv, path or pattern."""
    hostile = "sh -c '\x1b]0;PWNED\x07'"
    (call,) = v1.updates_for(
        transcript_items.TranscriptItem(kind="tool", name="run_command", arg=hostile),
        acp_session_id="s",
    )
    assert "\x1b" not in call["params"]["update"]["title"]
    assert "\x07" not in call["params"]["update"]["title"]


def test_a_gateless_finish_never_reads_as_a_failed_check() -> None:
    """A deliberate finish that verified nothing is "finished", not "did not pass"."""
    updates = updates_for_events(
        [{"type": "session.stop", "reason": "finish_session", "verification": "unverified"}],
        acp_session_id="s",
    )
    text = updates[-1]["params"]["update"]["content"]["text"]
    assert "Session finished" in text
    assert "did not pass" not in text


def test_every_built_in_tool_names_its_acp_kind() -> None:
    """Every fixed tool maps to an ACP kind; only an MCP tool reads `other`."""
    from agent6.tools import schema

    registries = (
        schema.ALL_TOOLS,
        schema.LOOP_EXTRA_TOOLS,
        schema.PLAN_EXTRA_TOOLS,
        schema.ASK_EXTRA_TOOLS,
        schema.MACHINE_EXTRA_TOOLS,
    )
    names = {tool.TOOL_NAME for registry in registries for tool in registry}
    assert names == set(acp_updates._TOOL_KINDS), names ^ set(acp_updates._TOOL_KINDS)
    # A word to a child or to the operator is no read, edit or command.
    assert {acp_updates._TOOL_KINDS[name] for name in ("answer_child", "steer_child")} == {"other"}


def test_a_whitespace_delta_reaches_the_editor() -> None:
    """A paragraph-break delta reaches the editor; dropped, two paragraphs ran together."""
    (update,) = v1.updates_for(
        transcript_items.TranscriptItem("text", body="\n\n"), acp_session_id="s", streamed=True
    )
    assert update["params"]["update"]["content"]["text"] == "\n\n"
    assert (
        v1.updates_for(
            transcript_items.TranscriptItem("text", body=""), acp_session_id="s", streamed=True
        )
        == []
    )


def test_a_tool_call_carries_the_tools_name() -> None:
    """An editor keys icons and filters on `name`; the title is one invocation's words."""
    call = {
        "type": "tool.call",
        "name": "read_file",
        "args_preview": {"path": "a.py"},
        "call_id": 1,
    }
    (announced,) = updates_for_events([call], acp_session_id="s")
    assert announced["params"]["update"]["name"] == "read_file"


def _info(**kw: float) -> acp_updates.RunInfo:
    return acp_updates.RunInfo(window=lambda _p, m: 200_000 if m == "big" else None, **kw)


def _updates_of(info: acp_updates.RunInfo, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [u["params"]["update"] for ev in events for u in v1.frames("s", info.feed(ev))]


def test_the_session_is_titled_by_the_tasks_headline() -> None:
    """The headline `sessions list` shows, so the editor's thread and the listing agree."""
    start = {"type": "session.start", "user_task": "# Fix the bug\n\nRestore it.", "mode": "run"}
    titles = [
        u for u in _updates_of(_info(), [start]) if u["sessionUpdate"] == "session_info_update"
    ]
    assert titles == [{"sessionUpdate": "session_info_update", "title": "Fix the bug"}]


def test_available_commands_match_the_registered_editor_commands() -> None:
    start = {"type": "session.start", "user_task": "x", "mode": "run"}
    (commands,) = [u for u in _updates_of(_info(), [start]) if "availableCommands" in u]
    offered = {
        f"/{cmd['name']}": (cmd["description"], cmd.get("input", {}).get("hint", ""))
        for cmd in commands["availableCommands"]
    }
    assert offered == {
        c.name: (c.help, c.usage.partition(" ")[2]) for c in directive.commands_for("acp")
    }


def test_the_pin_directive_is_advertised_when_the_run_starts() -> None:
    """The one directive a later prompt carries into the run; the others are a front-end's."""
    start = {"type": "session.start", "user_task": "x", "mode": "run"}
    (commands,) = [
        u
        for u in _updates_of(_info(), [start])
        if u["sessionUpdate"] == "available_commands_update"
    ]
    (pin,) = [c for c in commands["availableCommands"] if c["name"] == "pin"]
    assert pin["name"] == "pin"
    assert pin["input"] == {"type": "text", "hint": "<text>"}


def test_an_editor_cannot_offer_work_dispatch_from_a_child(monkeypatch: pytest.MonkeyPatch) -> None:
    """A child cannot dispatch operator work even when its config permits a review panel."""
    monkeypatch.setenv("AGENT6_CHILD", "1")
    start = {"type": "session.start", "user_task": "x", "mode": "run"}
    commands = next(
        u
        for u in _updates_of(_info(), [start])
        if u["sessionUpdate"] == "available_commands_update"
    )
    assert all(c["name"] != "parallel" for c in commands["availableCommands"])


def test_review_is_advertised_as_a_session_directive() -> None:
    """Editors can complete review without confusing it with stored finding actions."""
    start = {"type": "session.start", "user_task": "x", "mode": "run"}
    commands = next(
        u
        for u in _updates_of(_info(), [start])
        if u["sessionUpdate"] == "available_commands_update"
    )
    review = next(c for c in commands["availableCommands"] if c["name"] == "review")
    assert review["input"]["hint"] == "[TARGET]"


def test_context_use_and_spend_follow_each_budget_update() -> None:
    """`used` is the last call's whole prompt over the model's window, the `ctx N%` rule.

    The cost is the run's, so an earlier execution's spend is added to this one's.
    """
    events = [
        {"type": "model.call", "actor": "worker", "model": "big", "provider": "p"},
        {
            "type": "model.result",
            "actor": "worker",
            "ok": True,
            "input_tokens": 100,
            "cache_read_tokens": 40,
            "cache_write_tokens": 10,
        },
        {"type": "budget.update", "usd_total": 0.5, "usd_partial": False},
    ]
    assert _updates_of(_info(banked_usd=1.0), events) == [
        {
            "sessionUpdate": "usage_update",
            "used": 150,
            "size": 200_000,
            "cost": {"amount": 1.5, "currency": "USD"},
        }
    ]


def test_usage_is_silent_without_a_window_and_costless_while_unpriced() -> None:
    """A required field nobody knows is not invented; a lower bound is not a total.

    A plan-metered run spends no dollars, so it carries no cost, as in the listing's cost cell.
    """
    result = {
        "type": "model.result",
        "actor": "worker",
        "ok": True,
        "input_tokens": 5,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
    }
    unknown = [
        {"type": "model.call", "actor": "worker", "model": "tiny", "provider": "p"},
        result,
        {"type": "budget.update", "usd_total": 0.1, "usd_partial": False},
    ]
    assert _updates_of(_info(), unknown) == []
    partial = [
        {"type": "model.call", "actor": "worker", "model": "big", "provider": "p"},
        result,
        {"type": "budget.update", "usd_total": 0.1, "usd_partial": True},
    ]
    assert _updates_of(_info(), partial) == [
        {"sessionUpdate": "usage_update", "used": 5, "size": 200_000}
    ]
    plan = [
        {"type": "model.call", "actor": "worker", "model": "big", "provider": "p"},
        result,
        {
            "type": "budget.update",
            "usd_total": 0.0,
            "usd_partial": False,
            "plan_observed_points": 3.0,
        },
    ]
    assert _updates_of(_info(), plan) == [
        {"sessionUpdate": "usage_update", "used": 5, "size": 200_000}
    ]


def test_a_run_that_spent_nothing_carries_a_zero_cost() -> None:
    """A priced run that spent nothing carried no cost, as the listing's cell left it blank.

    A plan's account reading alone still makes points the spend, as its cell shows them.
    """
    result = {
        "type": "model.result",
        "actor": "worker",
        "ok": True,
        "input_tokens": 5,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
    }
    call = {"type": "model.call", "actor": "worker", "model": "big", "provider": "p"}
    free = [call, result, {"type": "budget.update", "usd_total": 0.0, "usd_partial": False}]
    assert _updates_of(_info(), free) == [
        {
            "sessionUpdate": "usage_update",
            "used": 5,
            "size": 200_000,
            "cost": {"amount": 0.0, "currency": "USD"},
        }
    ]
    account = {
        "provider": "chatgpt",
        "used_percent": 40.0,
        "resets_at": 0.0,
        "windows": [],
        "credits_has": False,
        "credits_unlimited": False,
        "credits_balance": "",
    }
    plan = {"type": "budget.update", "usd_total": 0.0, "account": account}
    assert _updates_of(_info(), [call, result, plan]) == [
        {"sessionUpdate": "usage_update", "used": 5, "size": 200_000}
    ]


def test_a_plan_row_written_before_the_account_record_keeps_its_points_the_spend() -> None:
    """A plan run's row in the older shape, the points keyed `plan_consumed`, sent a `$0` cost."""
    result = {"type": "model.result", "actor": "worker", "ok": True, "input_tokens": 5}
    call = {"type": "model.call", "actor": "worker", "model": "big", "provider": "p"}
    plan = {
        "type": "budget.update",
        "usd_total": 0.0,
        "plan_consumed": 2.0,
        "plan_used_percent": 57.0,
    }
    assert _updates_of(_info(), [call, result, plan]) == [
        {"sessionUpdate": "usage_update", "used": 5, "size": 200_000}
    ]


def test_operator_stop_names_the_reason_on_the_status_line() -> None:
    """The editor's stop line lost the reason from the preceding notice."""
    stopped = transcript_items.TranscriptItem(
        "done", body="operator stopped the run during turn 3", name="stopped", arg="steer_abort"
    )
    texts = [
        u["params"]["update"]["content"]["text"]
        for u in v1.updates_for(stopped, acp_session_id="s")
    ]
    assert texts == ["[agent6] Session stopped  operator stopped the run during turn 3\n"]


def test_a_stops_sentence_is_agent6s_line_and_a_finish_summary_the_models() -> None:
    """A harness-written end sentence is not sent in the model's voice.

    A spend ceiling's sentence went out as an `agent_message_chunk`, the model's voice, with
    agent6's status line one chunk later; the end reason says whose words the sentence is.
    """
    stopped = transcript_items.TranscriptItem(
        "done", body="budget exhausted", name="stopped", arg="budget_exhausted"
    )
    texts = [
        u["params"]["update"]["content"]["text"]
        for u in v1.updates_for(stopped, acp_session_id="s")
    ]
    assert texts == [
        "[agent6] budget exhausted\n",
        "[agent6] Session stopped\n",
    ]
    finished = transcript_items.TranscriptItem(
        "done", body="Fixed it.", name="finished", arg="finish_session"
    )
    texts = [
        u["params"]["update"]["content"]["text"]
        for u in v1.updates_for(finished, acp_session_id="s")
    ]
    assert texts == ["Fixed it.\n\n", "[agent6] Session finished\n"]


def test_journal_end_leaves_the_receipt_pointer_to_the_footer() -> None:
    """Evidence and done updates do not duplicate the shared footer's receipt command."""
    rows = [
        {
            "type": "verify.end",
            "verify_id": "v",
            "exit_code": 0,
            "command": ["true"],
            "tree_before": "t",
            "tree_after": "t",
        },
        {"type": "session.stop", "final_verify_id": "v", "tree": "t", "reason": "finish_session"},
    ]
    info = _info()
    messages = updates_for_events(rows, acp_session_id="s")
    messages += [message for row in rows for message in v1.frames("s", info.feed(row))]
    assert "receipt" not in json.dumps(messages)


def test_a_wire_id_carries_the_execution_id_from_the_start_row() -> None:
    """`<run>:<execution id>:<call>`; a bare stamp when the run has no id."""
    assert acp_updates.wire_call_id("run-x", "exec-a", "7") == "run-x:exec-a:7"
    assert acp_updates.wire_call_id("", "exec-a", "7") == "7"


def test_a_replayed_end_does_not_repeat_the_answer_above_it(tmp_path: pathlib.Path) -> None:
    """A loaded session showed its last answer twice; the status keeps its own paragraph."""
    rows: list[dict[str, Any]] = [
        {"type": "session.start", "user_task": "Is the parser fine?", "mode": "ask"},
        {"type": "model.call", "actor": "worker", "event_id": "c1"},
        {"type": "model.result", "actor": "worker", "ok": True, "text": "It is fine."},
        {"type": "session.stop", "reason": "answered", "summary": "It is fine."},
    ]
    sent: list[acp_model.Update] = []
    acp_updates.replay(rows, session_id="s", cwd=tmp_path, objects_dir=tmp_path, notify=sent.append)
    said = [
        (update.message_id, update.text)
        for update in sent
        if isinstance(update, acp_model.Message | acp_model.MessageChunk) and update.role == "agent"
    ]
    assert said[:2] == [("c1", "It is fine."), ("c1", "\n\n")]
    assert [text.split(" - ")[0] for _id, text in said[2:]] == ["[agent6] Session answered"]


@pytest.mark.parametrize(("row", "line"), marker_rows.ROWS, ids=marker_rows.IDS)
def test_an_editor_gets_each_line_whole(row: dict[str, Any], line: str) -> None:
    """The rows were pinned through the shared fold alone, not as an editor gets them."""
    (sent,) = updates_for_events([row], acp_session_id="s")
    update = sent["params"]["update"]
    assert update["sessionUpdate"] == "agent_message_chunk"
    assert update["content"]["text"].strip() == f"[agent6] {line}"
